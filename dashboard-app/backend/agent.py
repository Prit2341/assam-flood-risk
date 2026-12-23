"""
Assistant for the dashboard: a language model picks tools, the tools run this project's own models.

One question = at most 2 model calls (OpenRouter free models: 50 requests a day, failed ones count):
  call 1  the model reads the question and asks for all the tools it needs at once
  (tools run here, no model involved)
  call 2  the model writes the answer from the tool results; if this call fails, a plain summary is built instead
The model never computes a flood number itself. The page shows the tool results next to the model's text.

Simulator rain = 0.30 x basin rain (scripts/hecras_*/23_run_batch.py, RATIO), so real rainfall is multiplied by RUNOFF here.
"""
import json
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from dotenv import dotenv_values
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

import live_rain as live
import risk
import forecast_map
import susceptibility as susc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
USAGE = HERE / ".agent_usage.json"
SIM = os.environ.get("SIM_URL", "http://127.0.0.1:8092")
DAILY_LIMIT = 50
RUNOFF = 0.30
T = 97  # hours 0..96, the only storm length the student was trained on
MAX_TOOLS = 6
REGION = {"Sivasagar": "sivasagar", "Nagaon": "kopili", "Morigaon": "kopili", "Karimganj": "karimganj"}
PAGE_ID = {"Sivasagar": "sivasagar", "Nagaon": "nagaon", "Morigaon": "marigaon", "Karimganj": "karimganj"}
TOWN = {"Morigaon": (26.25, 92.345), "Nagaon": (26.348, 92.69), "Sivasagar": (26.985, 94.635), "Karimganj": (24.868, 92.36)}  # lat, lon
SIM_NAME = {"Morigaon": "Marigaon"}  # spelling in the simulator's district outlines

router = APIRouter(prefix="/api/agent")


class ToolError(Exception):
    """A problem the user should read (missing data, bad input, simulator not running)."""


# ------------------------------------------------------------------ tools
def _district(name):
    d = susc.ID2D.get(str(name).strip().lower())
    if d is None:
        raise ToolError(f"Unknown district '{name}'. Available: {', '.join(REGION)}.")
    return d


def _date(s):
    try:
        return datetime.strptime(str(s).strip(), "%Y-%m-%d").strftime("%Y-%m-%d")
    except ValueError:
        raise ToolError(f"'{s}' is not a date in YYYY-MM-DD form.")


def _long(date):
    t = pd.Timestamp(date)
    return f"{t.day} {t:%B %Y}"


def flood_susceptibility(district, date):
    d, date = _district(district), _date(date)
    try:
        info = susc.map_meta(d, date)
        p = susc._h6_map(d, date)
    except HTTPException as e:
        raise ToolError(f"No flood likelihood map for {d} on {_long(date)}: {e.detail}.")
    p = p[~np.isnan(p)]
    facts = {"Average flood likelihood": f"{p.mean() * 100:.1f}%",
             "Area with likelihood above 50%": f"{(p > 0.5).mean() * 100:.1f}% of the district",
             "Area with likelihood above 10%": f"{(p > 0.1).mean() * 100:.1f}% of the district",
             "Rain in the 5 days before": f"{info['r5_mean_mm']:.0f} mm"}
    if "observed_flood_pct" in info:
        facts["Flooded in the satellite image"] = f"{info['observed_flood_pct']}% of the area it could see"
    return dict(title=f"Flood likelihood, {d}, {_long(date)}", facts=facts, notes=[],
                action=dict(type="susc", district=PAGE_ID[d], date=date))


def likelihood_forecast(district, days_ahead):
    d = _district(district)
    try:
        _, x = forecast_map.live_map(d, int(days_ahead))
    except HTTPException as e:
        raise ToolError(f"No likelihood map for {d}: {e.detail}.")
    except (TypeError, ValueError):
        raise ToolError("days_ahead must be 1, 2 or 3.")
    facts = {"Average flood likelihood": f"{x['mean_prob_pct']}%", "Rain in the 5 days before today": f"{x['rain_past5_mm']} mm"}
    if x["lead"]:
        facts["Rain expected before that day"] = f"{x['rain_coming_mm']} mm"
    notes = [f"Test on 2024-2026 monsoon images: the predicted flooded area is typically off by {x['test']['typical_factor']} times.",
             f"Large floods come out too low, typically {round(x['test']['big_share_of_seen'] * 100)}% of the area the satellite saw."]
    if x["out_of_season"]:
        notes.append("The model was trained on April to October; this date is outside that season, so read it with care.")
    return dict(title=f"Flood likelihood forecast, {d}, {_long(x['date'])}", facts=facts, notes=notes,
                action=dict(type="forecast", district=PAGE_ID[d], lead=x["lead"]))


@lru_cache(maxsize=3)
def _era5(region):
    files = sorted((ROOT / "digital_twin" / region / "data").glob("era5land_domain_hourly_*.csv"))
    s = pd.concat([pd.read_csv(f, parse_dates=["timestamp"]) for f in files]).drop_duplicates("timestamp")
    return s.set_index("timestamp").tp_mm.sort_index()


def _where(d, lat, lon):
    """Position in words, from the district town (same coordinates as the 3D page)."""
    la, lo = TOWN[d]
    dy, dx = (lat - la) * 111.2, (lon - lo) * 111.2 * np.cos(np.radians(la))
    km = float(np.hypot(dx, dy))
    side = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"][int(round(np.degrees(np.arctan2(dx, dy)) / 45)) % 8]
    return f"within 3 km of {d} town" if km < 3 else f"{km:.0f} km {side} of {d} town"


@lru_cache(maxsize=16)
def _run(region, net):
    """Kept, because Nagaon and Morigaon share one basin and people ask again about the same storm. Failures are not kept."""
    r = httpx.post(f"{SIM}/api/run", json=dict(region=region, rain=list(net)), timeout=180)
    r.raise_for_status()
    return r.json()


def _simulate(d, gross, title, label, rain_facts, notes, report="peak"):
    """gross: 97 hourly basin rainfall values (mm). report: 'peak' or 'end' of the 96 h."""
    net = np.round(np.asarray(gross, float) * RUNOFF, 4)
    net[0] = 0
    if net.max() > 50:
        raise ToolError(f"{net.max() / RUNOFF:.0f} mm of rain in one hour is above what the simulator accepts ({50 / RUNOFF:.0f} mm/h).")
    try:
        r = _run(REGION[d], tuple(net.tolist()))
    except httpx.ConnectError:
        raise ToolError("The flood simulator is not running. Start it with: python twin_viewer/server.py")
    except httpx.HTTPError as e:
        raise ToolError(f"The flood simulator failed ({e}).")
    name = SIM_NAME.get(d, d)
    a, size = r["flooded_km2"][name], r["size_km2"][name]
    hour = int(np.argmax(a)) if report == "peak" else T - 1
    facts = dict(rain_facts)
    facts["Peak flooded area" if report == "peak" else "Flooded area at the end of the day"] = f"{a[hour]:.0f} km² of {size} km² in {d} ({a[hour] / size * 100:.1f}%)"
    if report == "peak":
        facts["When it peaks"] = f"{hour} h after the rain starts"
        facts["Flooded area after 96 h"] = f"{a[-1]:.0f} km²"
    facts["Same hour, whole river basin"] = f"{r['flooded_km2']['model_area'][hour]:.0f} km² (the figure shown on the 2D and 3D pages)"
    if r["out_of_range"]:
        notes = [f"Outside the storms the model was trained on in this basin ({', '.join(r['out_of_range'])}). Treat this result as a rough guess. "
                 f"Its heaviest training storms had {r['train_max_hour'] / RUNOFF:.0f} mm in one hour and {r['train_max_total'] / RUNOFF:.0f} mm in total."] + notes
    when = "peak" if report == "peak" else "end"
    places = [dict(rank=i + 1, place=(f"{w['circle']} circle, " if w["circle"] else "") + _where(d, w["lat"], w["lon"]), **w) for i, w in enumerate(r["worst"][name][when])]
    circles = r["circles"][name][when]
    return dict(title=title, facts=facts, notes=notes, circles=circles, worst_places=places,
                action=dict(type="sim", district=PAGE_ID[d], region=REGION[d], rain=net.tolist(), hour=hour, label=label, places=places))


def simulate_date(district, date):
    d, date = _district(district), _date(date)
    end = pd.Timestamp(date) + pd.Timedelta(hours=23)
    hours = pd.date_range(end - pd.Timedelta(hours=T - 1), end, freq="h")
    rain, notes = _era5(REGION[d]).reindex(hours), ["The simulation starts dry 4 days before, so earlier flooding is not included."]
    source = "ERA5-Land hourly basin rain"
    if rain.isna().any():
        daily = susc._daily_rain(d).reindex(hours.normalize())
        if daily.isna().any():
            raise ToolError(f"No rainfall data for the 4 days up to {_long(date)}.")
        rain, source = pd.Series(daily.values / 24, hours), "IMERG daily rain"
        notes.insert(0, "No hourly rain is stored for this date, so daily rain was spread evenly over each day. Short heavy bursts are missing.")
    g = rain.values
    return _simulate(d, g, f"Simulation, {d}, {_long(date)}", f"{d}: rain of the 4 days up to {_long(date)}",
                     {"Rain over the 4 days": f"{g[1:].sum():.0f} mm ({source})", "Heaviest hour": f"{g[1:].max():.1f} mm"}, notes, report="end")


def simulate_what_if(district, rain_mm, hours):
    d = _district(district)
    try:
        mm, h = float(rain_mm), int(round(float(hours)))
    except (TypeError, ValueError):
        raise ToolError("Rain (mm) and duration (hours) must be numbers.")
    if not (0 < mm <= 2000 and 1 <= h <= T - 1):
        raise ToolError("Rain must be above 0 mm and the duration between 1 and 96 hours.")
    g = np.zeros(T)
    g[1:h + 1] = mm / h
    return _simulate(d, g, f"What if: {mm:g} mm of rain in {h} h, {d}", f"What if in {d}: {mm:g} mm in {h} h",
                     {"Rainfall": f"{mm:g} mm in {h} h ({mm / h:.1f} mm/h, even over the basin)"}, ["The ground starts dry and no rain falls afterwards."])


def flood_risk(district, date=""):
    d = _district(district)
    date = _date(date) if date else None
    try:
        rows = risk.circles(d, date)
    except HTTPException as e:
        raise ToolError(f"No flood risk for {d}{' on ' + _long(date) if date else ''}: {e.detail}.")
    what = "average flood likelihood" if date else "of its area usually flooded in the monsoon"
    facts = {r["circle"]: f"{r['label']} ({r['hazard_pct']}% {what}, vulnerability {r['vulnerability']}, {r['people_per_km2']} people per km²)" + (f"; satellite saw {r['observed_pct']}% flooded" if r["observed_pct"] is not None else "") for r in rows}
    low = risk.missed(rows)
    return dict(title=f"Flood risk, {d}, " + (_long(date) if date else "long-term"), facts=facts,
                notes=["Risk is hazard x vulnerability, with published AHP weights and Census 2011. The classes rank the 21 circles of the four districts against each other; very low does not mean safe."]
                + ([f"The prediction was too low on this day: the satellite saw at least twice as much water in {', '.join(low)}. Trust the satellite figure."] if low else []),
                action=dict(type="risk", district=PAGE_ID[d], date=date))


def simulate_live(district):
    d = _district(district)
    try:
        g, start, _ = live.window(REGION[d], "ecmwf")
        gfs = live.window(REGION[d], "gfs")[0]
        o = live.overview(d)
    except live.LiveError as e:
        raise ToolError(str(e))
    ist = lambda h: f"{start + live.IST + pd.Timedelta(hours=int(h)):%d %b, %H:%M} IST"
    n = live.PAST_H + 1  # first hour still to come
    b = o["imd"]
    ranges = [f"{pd.Timestamp(x['date']):%d %b}: {x['imd']} mm" for x in o["days"] if x["imd"]]
    facts = {"Rain in the next 3 days": f"{g[n:].sum():.1f} mm (ECMWF), {gfs[n:].sum():.1f} mm (GFS)", "Rain in the last 24 hours": f"{g[1:n].sum():.1f} mm (ECMWF)",
             "Heaviest hour": f"{g[1:].max():.1f} mm" + (f", {ist(g[1:].argmax() + 1)}" if g.max() > 0 else ""),
             "IMD forecast": "; ".join(ranges) + f" ({b['basin']})" if ranges else f"No current bulletin (last one: {b['issued'] or 'not readable'})"}
    notes = ["The rain is a forecast, not a measurement. Checked on June to September 2024-2026, ECMWF gave about 40 to 50% more rain than the satellite estimate on average over the four districts, and heavy days were often missed or falsely predicted.",
             "The simulation starts dry 24 hours ago, so water already standing is not included."]
    if g.sum() < 5:
        notes.insert(0, "Almost no rain is forecast. The model shows a few km² of water even with no rain at all, so read this result as no flooding.")
    if ranges and not b["same_basin"]:
        notes.append(f"IMD has no forecast for exactly this basin; {b['basin']} is the nearest one.")
    r = _simulate(d, g, f"Live forecast, {d}", f"Live forecast in {d}, {ist(0)} to {ist(T - 1)}", facts, notes)
    if g.sum() < 5:  # that water is model noise: name no worst-hit places
        r["circles"], r["worst_places"], r["action"]["places"] = [], [], []
    r["facts"]["When it peaks"] = ist(r["action"]["hour"])
    r["facts"]["Flooded area at the end"] = r["facts"].pop("Flooded area after 96 h") + f", {ist(T - 1)}"
    return r


_D = {"type": "string", "enum": list(REGION)}
_DATE = {"type": "string", "description": "YYYY-MM-DD"}
TOOLS = {
    "flood_susceptibility": (flood_susceptibility, "Flood likelihood map of a district for a date, from the trained susceptibility model and that day's weather.",
                             {"district": _D, "date": _DATE}),
    "likelihood_forecast": (likelihood_forecast, "Flood likelihood map of a district for the next 1 to 3 days, from the latest satellite, weather and river data. For where flooding is likely in the coming days.",
                            {"district": _D, "days_ahead": {"type": "integer", "description": "1 tomorrow, 2 or 3 days ahead"}}),
    "flood_risk": (flood_risk, "Flood risk class of every revenue circle of a district: flood hazard combined with how many and how vulnerable the people are. For questions about risk, vulnerable people or where help is needed most.",
                   {"district": _D, "date": {"type": "string", "description": "YYYY-MM-DD, or an empty string for the long-term risk"}}),
    "simulate_date": (simulate_date, "Simulate the flooding caused by the real rain of the 4 days up to and including a date. Gives flooded area and the 2D and 3D views.",
                      {"district": _D, "date": _DATE}),
    "simulate_live": (simulate_live, "Simulate the flooding expected from the live rain forecast: the last 24 hours and the next 3 days. For questions about now, today, tomorrow or the coming days.", {"district": _D}),
    "simulate_what_if": (simulate_what_if, "Simulate an imagined storm: a total rainfall in mm falling evenly over a number of hours. Gives peak flooded area and the 2D and 3D views.",
                         {"district": _D, "rain_mm": {"type": "number", "description": "Total rainfall in mm. If the user gives mm per hour, multiply by the hours."},
                          "hours": {"type": "integer", "description": "How long the rain lasts, 1 to 96"}}),
}
TOOL_SPEC = [{"type": "function", "function": {"name": n, "description": desc,
              "parameters": {"type": "object", "properties": props, "required": list(props)}}} for n, (_, desc, props) in TOOLS.items()]

SYSTEM = """You are the assistant of a flood risk dashboard for four districts of Assam, India: Sivasagar, Nagaon, Morigaon and Karimganj.

Tools
- Call every tool you need in one go; you get only one round of tool calls.
- Take a missing district or date from the earlier conversation, or else from the dashboard selection below. "This date" and "here" mean the dashboard selection.
- If a what-if question lacks the rainfall amount or the duration, ask for it and call no tool.
- "Which area is worst hit": within one district, the simulation tools return circles (revenue circles, largest flooded share first) and worst_places; to compare districts, call the tool for each district.
- When the user asks for a 2D or 3D simulation of a date, use simulate_date. The page itself shows the maps, with 2D and 3D buttons under your answer.
- For the coming days: use simulate_live for rain, whether it will flood and how much area; use likelihood_forecast when the user asks where flooding is likely or for a likelihood map (1 to 3 days ahead). Both reach 3 days ahead. You cannot forecast later dates. Questions unrelated to floods, rain or this dashboard: say briefly what you can do.

Answer
- For a live forecast, give the forecast rain, what IMD says, and whether flooding is expected. Say it is a forecast.
- Likelihood is where water may be; risk also counts the people there. For risk, name the circles in the highest classes and say what drives them (hazard or vulnerability).
- Use only numbers found in the tool results. Never estimate, calculate or invent a number. If a tool failed, say why.
- When comparing districts, give flooded area and share of the district, and say if the shares are close.
- For the worst-hit area, name the first two or three circles with their flooded share and flooded area. If the first ones are within 1 percentage point, say they are close. Then name the first one or two worst_places by their "place" text; these are 5 km squares ranked by standing water, numbered on the maps.
- Repeat every note that says a result is outside the training range or uses rougher data.
- If the satellite image shows much more or much less flooding than the likelihood map suggests, say so.
- The simulation is a fast AI copy of a HEC-RAS model, not an official warning. For questions about safety, point to ASDMA.
- Plain, short sentences, at most 150 words, no markdown, headings or tables. Reply in the user's language.

Dashboard selection: district {district}, date {date}."""


# ------------------------------------------------------------------ language model
def _config():
    e = {**dotenv_values(HERE / ".env"), **{k: v for k, v in os.environ.items() if k.startswith("OPENROUTER_")}}  # read every time: no restart after pasting the key
    models = [m.strip() for m in (e.get("OPENROUTER_MODELS") or "openrouter/free").split(",") if m.strip()][:3]
    return (e.get("OPENROUTER_API_KEY") or "").strip(), models, e.get("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1"


def _used(add=0):
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    try:
        u = json.loads(USAGE.read_text())
    except (OSError, ValueError):
        u = {}
    n = (u.get("count", 0) if u.get("day") == day else 0) + add
    if add:
        USAGE.write_text(json.dumps(dict(day=day, count=n)))
    return n


def _ask(messages, tool_choice):
    """One OpenRouter request. The 'models' list lets OpenRouter switch model itself, inside the same request. No retries: they cost quota."""
    key, models, base = _config()
    if not key:
        raise HTTPException(503, "No OpenRouter key yet. Paste it into dashboard-app/backend/.env and ask again.")
    _used(1)
    try:
        r = httpx.post(f"{base}/chat/completions", headers={"Authorization": f"Bearer {key}"}, timeout=120,
                       json=dict(models=models, messages=messages, tools=TOOL_SPEC, tool_choice=tool_choice, temperature=0.2, max_tokens=4000))
        body = r.json()
    except (httpx.HTTPError, ValueError):
        raise HTTPException(502, "Could not reach OpenRouter. Check the internet connection.")
    err = body.get("error") if isinstance(body, dict) else {"message": "unexpected reply"}
    if err or not body.get("choices"):
        msg, code = str((err or {}).get("message", "empty reply")), (err or {}).get("code", r.status_code)
        if code == 401:
            msg = "OpenRouter rejected the key. Check it in dashboard-app/backend/.env."
        elif code == 429 and "per-day" in msg:
            msg = "The free limit of 50 requests for today is used up. It resets at 00:00 UTC (05:30 IST)."
            _used(DAILY_LIMIT - _used())  # OpenRouter counts more than this app saw: show what it says
        elif code == 429:
            msg = "The free models are busy right now. Try again in a minute."
        elif "provider returned error" in msg.lower() or code in (500, 502, 503, 504):
            print("OpenRouter provider error:", json.dumps(err)[:600], flush=True)
            msg = "The free model failed to answer. Ask again; if it keeps failing, change the order of OPENROUTER_MODELS in dashboard-app/backend/.env."
        elif "data policy" in msg.lower():
            msg = "Your OpenRouter privacy settings block free models. Allow them at https://openrouter.ai/settings/privacy."
        raise HTTPException(502, msg)
    return body["choices"][0]["message"], body.get("model")


# ------------------------------------------------------------------ chat
class Msg(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=4000)


class Chat(BaseModel):
    messages: list[Msg] = Field(min_length=1, max_length=40)
    district: str = "Morigaon"
    date: str = ""


def _run_tool(call):
    f = call.get("function", {})
    try:
        if f.get("name") not in TOOLS:
            raise ToolError(f"There is no tool called {f.get('name')}.")
        fn, _, props = TOOLS[f["name"]]
        try:
            args = json.loads(f.get("arguments") or "{}")
            args = {k: args[k] for k in props}
        except (ValueError, KeyError, TypeError):
            raise ToolError(f"{f['name']} needs: {', '.join(props)}.")
        return fn(**args)
    except ToolError as e:
        return dict(title="Could not do this", error=str(e))
    except Exception as e:  # one broken tool must not lose the others' results
        import traceback
        traceback.print_exc()
        return dict(title="Could not do this", error=f"Unexpected error in {f.get('name')} ({type(e).__name__}).")


def _plain(cards):
    out = []
    for c in cards:
        out.append(f"{c['title']}: {c['error']}" if "error" in c else
                   f"{c['title']}. " + "; ".join(f"{k}: {v}" for k, v in c["facts"].items()) + ". " + " ".join(c["notes"]))
    return "\n\n".join(out)


def _live_district(district):
    try:
        return _district(district)
    except ToolError as e:
        raise HTTPException(404, str(e))


@live.router.get("/{district}")
def live_overview(district: str):
    """Daily forecast rain (ECMWF, GFS, IMD) for the page."""
    try:
        return live.overview(_live_district(district))
    except live.LiveError as e:
        raise HTTPException(502, str(e))


@live.router.get("/{district}/run")
def live_run(district: str):
    """The live forecast through the simulator, as an assistant card. No language model involved."""
    try:
        return simulate_live(_live_district(district))
    except ToolError as e:
        raise HTTPException(502, str(e))


@router.get("/status")
def agent_status():
    key, models, _ = _config()
    return dict(ready=bool(key), models=models, used_today=_used(), daily_limit=DAILY_LIMIT)


@router.post("/chat")
def chat(q: Chat):
    if q.messages[-1].role != "user":
        raise HTTPException(400, "The last message must come from the user.")
    d = susc.ID2D.get(q.district.lower(), q.district)
    msgs = [dict(role="system", content=SYSTEM.format(district=d, date=q.date or "not selected"))] + [m.model_dump() for m in q.messages[-8:]]
    m, model = _ask(msgs, "auto")
    calls = (m.get("tool_calls") or [])[:MAX_TOOLS]
    cards, text = [], (m.get("content") or "").strip()
    if calls:
        cards = [_run_tool(c) for c in calls]
        msgs.append(dict(role="assistant", content=m.get("content") or "", tool_calls=calls))
        for c, r in zip(calls, cards):
            seen = {k: v for k, v in r.items() if k != "action"}  # the model does not need the 97 rain values
            msgs.append(dict(role="tool", tool_call_id=c.get("id", ""), content=json.dumps(seen, ensure_ascii=False)))
        try:
            m2, model = _ask(msgs, "none")
            text = (m2.get("content") or "").strip()
        except HTTPException as e:
            text = _plain(cards) + f"\n\n(Written without the language model: {e.detail})"
        text = text or _plain(cards)
    text = text.replace("**", "")
    return dict(text=text or "I could not work out an answer. Please rephrase the question.", cards=cards, model=model,
                used_today=_used(), daily_limit=DAILY_LIMIT)
