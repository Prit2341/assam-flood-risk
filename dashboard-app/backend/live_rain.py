"""
Live rain for the three model basins: Open-Meteo hourly forecasts (no key; ECMWF drives the simulator, GFS is shown for comparison)
and, beside them, IMD's river sub-basin rainfall forecast read from the public bulletin of the Flood Met Office Guwahati (a PDF of daily ranges in mm).

ECMWF was chosen because it agreed best with GPM IMERG daily rain 1, 2 and 3 days ahead (June-September 2024-2026, scripts/196_live_rain_skill.py).
Days run 08:30 to 08:30 IST, as in the IMD bulletin. IMD's API (api.imd.gov.in) needs a registered key and is not used.
"""
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from fastapi import APIRouter

ROOT = Path(__file__).resolve().parents[2]
REGION = {"Sivasagar": "sivasagar", "Nagaon": "kopili", "Morigaon": "kopili", "Karimganj": "karimganj"}
MODELS = {"ecmwf": "ecmwf_ifs025", "gfs": "gfs_seamless"}
PAST_H, AHEAD_H = 24, 72  # the simulator takes 96 h: the last day, so the ground is not dry, and the next three
KEEP_S, OLD_S = 3600, 12 * 3600  # ask again after 1 h; if that fails, use the last forecast for up to 12 h
IST = timedelta(hours=5, minutes=30)
QPF_URL = "https://mausam.imd.gov.in/guwahati/mcdata/qpf_bulletin.pdf"
# region: text that finds the row in the bulletin, name to show, is it the same basin as ours
IMD_BASIN = {"kopili": ("Kapili", "Kapili at Kampur", True), "sivasagar": ("Neamati", "Brahmaputra at Neamatighat", False), "karimganj": ("Badarpur", "Barak at Badarpurghat", False)}
RANGE = r"(?:>\s?100|51-100|26-50|11-25|0\.1-10|0)"

router = APIRouter(prefix="/api/live")
_lock = threading.Lock()
_rain, _imd = {}, {}


class LiveError(Exception):
    """The live forecast cannot be shown; the text is for the user."""


@lru_cache(maxsize=3)
def _points(region):
    """Points every 0.25 degrees inside the model basin, about the grid size of both forecast models."""
    import geopandas as gpd
    from shapely.geometry import Point
    p = gpd.read_file(ROOT / "digital_twin" / region / "data" / "boundary_utm46n.gpkg").to_crs(4326).geometry.iloc[0]
    x0, y0, x1, y1 = p.bounds
    return [(y, x) for y in np.arange(y0, y1, 0.25) for x in np.arange(x0, x1, 0.25) if p.contains(Point(x, y))]


def rain(region):
    """Basin-mean hourly rain (mm, UTC, value = rain of the hour ending then), one column per model, and the time it was fetched."""
    with _lock:
        old = _rain.get(region)
        if old and time.time() - old[1] < KEEP_S:
            return old
        P = _points(region)
        try:
            r = httpx.get("https://api.open-meteo.com/v1/forecast", timeout=30, params=dict(
                latitude=",".join(f"{a:.3f}" for a, _ in P), longitude=",".join(f"{b:.3f}" for _, b in P), hourly="precipitation",
                models=",".join(MODELS.values()), past_days=2, forecast_days=7, timezone="UTC"))
            r.raise_for_status()
            j = r.json()
            j = j if isinstance(j, list) else [j]
            t = pd.to_datetime(j[0]["hourly"]["time"])
            df = pd.DataFrame({k: np.mean([np.array(p["hourly"][f"precipitation_{m}"], float) for p in j], axis=0) for k, m in MODELS.items()}, index=t).clip(lower=0).round(3) + 0.0
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
            if old and time.time() - old[1] < OLD_S:
                return old
            raise LiveError(f"The live rain forecast could not be fetched from Open-Meteo ({type(e).__name__}). Try again in a few minutes.")
        _rain[region] = df, time.time()
        return _rain[region]


def window(region, model="ecmwf"):
    """97 hourly values for the simulator (the first is 0) and the time of the first one: the last 24 h and the next 72 h."""
    df, fetched = rain(region)
    start = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None)).floor("h") - pd.Timedelta(hours=PAST_H)
    g = df[model].reindex(pd.date_range(start, periods=PAST_H + AHEAD_H + 1, freq="h")).to_numpy(copy=True)
    g[0] = 0
    if np.isnan(g).any():
        raise LiveError(f"The {model.upper()} forecast has gaps in the next {AHEAD_H} hours. Try again later.")
    return g, start, fetched


def read_bulletin(text):
    """Bulletin text -> (issue date, forecast dates, {region: ranges for Day 1 to 7})."""
    text = re.sub(r"\s+", " ", text)
    d = re.search(r"Dated\s*:\s*(\d{2}/\d{2}/\d{4})", text)
    days = re.findall(r"(\d{2}/\d{2}/\d{4})\s?\*", text)[:7]
    if not d or len(days) < 5:
        raise ValueError("unknown bulletin layout")
    iso = lambda s: datetime.strptime(s, "%d/%m/%Y").strftime("%Y-%m-%d")
    rows = {}
    for region, (key, _, _) in IMD_BASIN.items():
        m = re.search(key + r"[A-Za-z ]*?((?:\s" + RANGE + r"(?=\s|$)){" + str(len(days)) + "})", text)
        if m:
            rows[region] = re.findall(RANGE, m.group(1))
    return iso(d.group(1)), [iso(x) for x in days], rows


def imd(region):
    _, name, same = IMD_BASIN[region]
    base = dict(basin=name, same_basin=same, url=QPF_URL)
    with _lock:
        if time.time() - _imd.get("at", 0) > KEEP_S:
            try:
                import fitz
                r = httpx.get(QPF_URL, timeout=20, follow_redirects=True)
                r.raise_for_status()
                if len(r.content) > 10_000_000:
                    raise ValueError("bulletin too large")
                with fitz.open(stream=r.content, filetype="pdf") as doc:
                    _imd.update(data=read_bulletin(" ".join(p.get_text() for p in doc)))
            except Exception as e:  # an unreadable bulletin must not hide the rain forecast
                print("IMD bulletin:", type(e).__name__, e, flush=True)
            _imd["at"] = time.time()
        data = _imd.get("data")
    if not data or region not in data[2]:
        return dict(base, available=False, issued=None, current=False, days={})
    issued, days, rows = data
    return dict(base, available=True, issued=issued, current=days[-1] >= today(), days=dict(zip(days, rows[region])))


def _day(t):
    """Forecast day (starting 08:30 IST) of an hour that ends at UTC time t."""
    return (t + IST - pd.Timedelta(hours=9, minutes=30)).normalize()


def today():
    return _day(pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None)) + pd.Timedelta(hours=1)).strftime("%Y-%m-%d")


def overview(district):
    region = REGION[district]
    df, fetched = rain(region)
    s = df.groupby(_day(df.index)).sum(min_count=24)
    b = imd(region)
    days = []
    for d in pd.date_range(today(), periods=5):
        k = d.strftime("%Y-%m-%d")
        v = s.loc[d] if d in s.index else pd.Series(np.nan, s.columns)
        days.append(dict(date=k, **{m: None if np.isnan(v[m]) else round(float(v[m]), 1) for m in MODELS}, imd=b["days"].get(k)))
    b = {k: v for k, v in b.items() if k != "days"}
    return dict(district=district, region=region, fetched_at=datetime.fromtimestamp(fetched, timezone.utc).isoformat(), days=days, imd=b)
