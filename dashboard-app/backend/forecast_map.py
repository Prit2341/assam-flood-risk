"""
H6 flood likelihood for today and the next days (method and pass rules: docs/forecast_map_method.md).

The model is not changed. For day t = issue day + lead, inputs that do not exist yet are filled in:
forecast rain, soil moisture held from 8 days before the issue day, river flow held from the day before it,
and the last satellite scene seen before the issue day.
"""
import importlib.util
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

import susceptibility as sus

SOIL_LAG = 8          # days: ERA5-Land's usual delay
MAX_LEAD = 3
DAY = pd.Timedelta(days=1)


def cells(d, step=1):
    """Flat indices of the valid map cells (every `step`-th one)."""
    S, usable, _ = sus._static(d)
    valid = usable & np.all([~np.isnan(S[k]) for k in sus.dyn.STATIC_RAW], axis=0)
    return np.flatnonzero(valid.ravel())[::step]


def q90(tag):
    s = pd.read_csv(sus.dyn.os.path.join(sus.dyn.dc.DATA, "glofas_dyn", f"{tag}.csv"), parse_dates=["date"])
    return float(s.set_index("date")["discharge_m3s"].asfreq("D")["2015":"2024"].quantile(0.9))


def predict(d, t, issue, rain, soil, flow, ii, soil_lag=SOIL_LAG, more=None):
    """Probability for cells `ii` on day t, using nothing observed on or after `issue`.
    rain: days x met points (mm), complete up to t-1. soil: days x met points (volumetric).
    flow: {glofas tag: daily discharge in m3/s}. Met point columns follow sus._near(d)."""
    S, usable, _ = sus._static(d)
    _, near = sus._near(d)
    year = min(t.year, max(json.load(open(sus.H6_DIR / "meta.json"))["years"]))
    X = pd.DataFrame({k: S[k].ravel()[ii] for k in sus.dyn.STATIC_RAW})
    past = rain.reindex(pd.date_range(t - 30 * DAY, t - DAY))
    for k in (1, 3, 5, 10, 30):
        X[f"r{k}"] = past.tail(k).sum(min_count=k).values[near[ii]]
    sm = soil.loc[:min(issue - soil_lag * DAY, t - DAY)].ffill()
    X["sm1"] = sm.iloc[-1].values[near[ii]] if len(sm) else np.nan
    for name, tag in zip(("q_trib", "q_main"), sus.GLOFAS_H2[d]):
        q = q7 = np.nan
        if tag:
            s = flow[tag].loc[:min(issue, t) - DAY]
            if len(s) and (issue - s.index[-1]).days <= 10:
                held = s.reindex(pd.date_range(t - 7 * DAY, t - DAY), method="ffill") / q90(tag)
                q, q7 = held.iloc[-1], held.max() if held.count() >= 4 else np.nan
        X[name], X[f"{name}_max7"] = q, q7
    z = np.load(sus.H5_HIST / f"{d}_{year}.npz")
    thr, drv, nobs = z["thr"].ravel()[ii], z["drv"].ravel()[ii], z["nobs"].ravel()[ii]
    q = np.where(drv == 1, X["q_main"].values, X["q_trib"].values)
    inf = np.isinf(thr)
    b0s = np.where(inf, 0.0, q / np.where(inf, 1, thr))
    b0s[(nobs < sus.B0_MIN_HIST) | np.isnan(q)] = np.nan
    state, gap, pf, pfg = sus._prev_scene(d, t, before=issue, more=more)
    X = X.assign(ff=z["ff"].ravel()[ii], b0s=b0s, prev_wet=state.ravel()[ii], prev_gap=gap.ravel()[ii],
                 prev_frac=pf, prev_frac_gap=pfg)
    feats = json.load(open(sus.H6_DIR / "meta.json"))["features"]
    return sus._h6_model(year).predict_proba(X[feats])[:, 1]


def saved_inputs(d):
    """Rain, soil moisture and river flow as saved for training, as predict() wants them."""
    pts, _ = sus._near(d)
    met = pd.read_parquet(sus.DYN / "met" / f"{d}_daily_met.parquet")
    met["date"] = pd.to_datetime(met["date"])
    cols = pd.MultiIndex.from_tuples([tuple(p) for p in pts], names=["lat", "lon"])
    wide = lambda c: met.pivot_table(index="date", columns=["lat", "lon"], values=c).reindex(columns=cols).asfreq("D")
    flow = {tag: pd.read_csv(sus.dyn.os.path.join(sus.dyn.dc.DATA, "glofas_dyn", f"{tag}.csv"), parse_dates=["date"])
                   .set_index("date")["discharge_m3s"].asfreq("D") for tag in sus.GLOFAS_H2[d] if tag}
    return wide("rain_mm"), wide("swvl1"), flow


# ------------------------------------------------------------------ today's inputs
router = APIRouter(prefix="/api/forecastmap")
LIVE = sus.ROOT / "data" / "forecast_map" / "live"
VERDICT = sus.ROOT / "data" / "forecast_map" / "test_verdict.json"
KEEP_S = 6 * 3600
# Open-Meteo river-flow cells that reproduce the GloFAS series used in training (chosen on 2024, checked on 2025)
FLOW_CELLS = {"nagaon_kopili": (26.175, 92.475), "morigaon_kopili": (26.175, 92.325), "sivasagar_dikhow": (27.075, 94.625),
              "karimganj_kushiyara": (24.875, 92.275), "morigaon_brahmaputra": (26.425, 92.125),
              "nagaon_brahmaputra": (26.575, 92.775), "sivasagar_brahmaputra": (26.975, 94.325), "karimganj_barak": (24.825, 92.575)}
_cache, _lock = {}, threading.Lock()


def _script(name):
    spec = importlib.util.spec_from_file_location(name[:3], sus.ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get(url, **params):
    r = httpx.get(url, params=params, timeout=60)
    r.raise_for_status()
    j = r.json()
    return j if isinstance(j, list) else [j]


def _observed(d, pts, today):
    """IMERG daily rain (complete days only) and ERA5-Land soil moisture for the last 45 days, from Earth Engine."""
    s150 = _script("150_pull_daily_met.py")
    ee = s150.ee
    start = today - 45 * DAY
    cols = pd.MultiIndex.from_tuples(pts, names=["lat", "lon"])
    half_hours = ee.ImageCollection("NASA/GPM_L3/IMERG_V07").filterDate(str(start.date()), str(today.date()))
    newest = pd.to_datetime(half_hours.aggregate_max("system:time_start").getInfo(), unit="ms")
    end = min(today, (newest + pd.Timedelta(minutes=30)).normalize())
    wide = lambda df, c: df.groupby(["date", "lat", "lon"])[c].mean().unstack([1, 2]).reindex(columns=cols)
    rain = wide(s150.snap(s150.region_df(s150.imerg_daily(str(start.date()), str(end.date())), pts, 11000), pts), "rain_mm")
    sm = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").filterDate(str(start.date()), str(today.date())) \
        .select("volumetric_soil_water_layer_1")
    soil = wide(s150.snap(s150.region_df(sm, pts, 11000), pts), "volumetric_soil_water_layer_1")
    return rain, soil


def _forecast_rain(pts, today):
    """ECMWF daily rain (UTC days) on the model's met points, from 10 days back to 4 days ahead."""
    cell = [(round(float(np.round(a * 4) / 4), 2), round(float(np.round(b * 4) / 4), 2)) for a, b in pts]
    grid = sorted(set(cell))
    j = _get("https://api.open-meteo.com/v1/forecast", latitude=",".join(str(a) for a, _ in grid),
             longitude=",".join(str(b) for _, b in grid), hourly="precipitation", models="ecmwf_ifs025",
             past_days=10, forecast_days=5, timezone="UTC")
    day = {g: pd.Series(x["hourly"]["precipitation"], index=pd.to_datetime(x["hourly"]["time"]), dtype=float)
           .resample("D").sum(min_count=24) for g, x in zip(grid, j)}
    return pd.DataFrame(np.column_stack([day[c].values for c in cell]), index=day[cell[0]].index,
                        columns=pd.MultiIndex.from_tuples(pts, names=["lat", "lon"]))


def _flow(d, today):
    out = {}
    for tag in [t for t in sus.GLOFAS_H2[d] if t]:
        a, b = FLOW_CELLS[tag]
        x = _get("https://flood-api.open-meteo.com/v1/flood", latitude=a, longitude=b, daily="river_discharge",
                 past_days=45, forecast_days=1)[0]["daily"]
        s = pd.Series(x["river_discharge"], index=pd.to_datetime(x["time"]), dtype=float)
        out[tag] = s[s.index < today].dropna()
    return out


def _scenes(d, today):
    """Satellite flood scenes of the last 30 days, made with scripts/130 and kept apart from the training labels."""
    s130 = _script("130_pull_gfm_timeseries.py")
    dc = sus.dyn.dc
    tr, shape, inside, bad = dc.grid(d)
    usable = inside & ~bad
    folder = LIVE / "labels" / d
    folder.mkdir(parents=True, exist_ok=True)
    index = folder / "labels_index.csv"
    done = pd.read_csv(index) if index.exists() else pd.DataFrame(columns=["date", "obs_frac", "flood_frac_obs"])
    have = set(done["date"]) | set(pd.read_csv(sus.DYN / "labels" / d / "labels_index.csv")["date"])
    poly = dc.district_polygon(d)
    feats = []
    for month in sorted({(x.year, x.month) for x in pd.date_range(today - 30 * DAY, today)}):
        found = s130.search(list(poly.bounds), *month)
        if found is None:
            raise HTTPException(503, "The satellite flood scenes could not be fetched. Try again in a few minutes.")
        feats += found
    by_date = {}
    for f in feats:
        day = f["properties"]["datetime"][:10]
        if (str((today - 30 * DAY).date()) <= day < str(today.date()) and day not in have and f.get("geometry")
                and s130.geom_shape(f["geometry"]).intersection(poly).area > 0.01 * poly.area):
            by_date.setdefault(day, []).append(f)

    def work(day):
        lab = s130.scene_label(by_date[day], tr, shape, usable)
        seen = int((lab != 255).sum())
        if seen:
            np.savez_compressed(folder / f"{day}.npz", label=lab)
        return dict(date=day, obs_frac=seen / usable.sum(), flood_frac_obs=float((lab == 1).sum() / seen) if seen else np.nan)

    with ThreadPoolExecutor(4) as ex:
        new = list(ex.map(work, sorted(by_date)))
    if new:
        done = pd.concat([done, pd.DataFrame(new)]) if len(done) else pd.DataFrame(new)
        done.to_csv(index, index=False)
    return folder


def live_inputs(d):
    """Everything predict() needs for today's and the coming days' maps; kept for 6 hours."""
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    with _lock:
        old = _cache.get(d)
        if old and old["today"] == today and time.time() - old["made"] < KEEP_S:
            return old
        pts = [tuple(float(v) for v in p) for p in sus._near(d)[0]]
        try:
            rain, soil = _observed(d, pts, today)
            model = _forecast_rain(pts, today)
            flow = _flow(d, today)
            more = _scenes(d, today)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(503, f"Today's inputs could not be fetched ({type(e).__name__}). Try again in a few minutes.")
        satellite_to = rain.index.max()
        rain = rain.reindex(model.index.union(rain.index)).fillna(model)     # days IMERG does not have yet, and ahead
        _cache[d] = dict(today=today, made=time.time(), rain=rain, soil=soil, flow=flow, more=more,
                         satellite_to=satellite_to, soil_to=soil.dropna(how="all").index.max())
        return _cache[d]


def verdict():
    if not VERDICT.exists():
        raise HTTPException(404, "run scripts/199_forecast_susceptibility.py")
    return {int(k): v for k, v in json.loads(VERDICT.read_text()).items()}


def live_map(d, lead):
    """(2-D probability map, information) for today + lead days."""
    v = verdict().get(lead)
    if v is None or not v["shown"]:
        raise HTTPException(404, f"a map {lead} days ahead did not pass the test, so it is not shown")
    x = live_inputs(d)
    today = x["today"]
    rain = x["rain"]
    if v["rain"] == "repeat" and lead:
        rain = rain.copy()
        rain.loc[pd.date_range(today, today + (lead - 1) * DAY)] = np.repeat(rain.loc[[today - DAY]].values, lead, axis=0)
    t = today + lead * DAY
    ii = cells(d)
    p = predict(d, t, today, rain, x["soil"], x["flow"], ii, more=x["more"])
    _, usable, tr = sus._static(d)
    a = np.full(usable.size, np.nan)
    a[ii] = p
    w = rain.loc[today - 5 * DAY: t - DAY].mean(axis=1)
    seen = sus._prev_scene(d, t, before=today, more=x["more"])
    age = None if np.isnan(seen[3]) else int(seen[3]) - lead
    flow_to = max(s.index[-1] for s in x["flow"].values())
    info = dict(district=d, date=str(t.date()), issued=str(today.date()), lead=lead, bounds=sus._bounds(tr, usable.shape),
                mean_prob_pct=round(float(p.mean() * 100), 2), rain_source=v["rain"], test=v,
                rain_coming_mm=round(float(w.loc[today:].sum()), 1), rain_past5_mm=round(float(w.loc[:today - DAY].sum()), 1),
                satellite_rain_to=str(x["satellite_to"].date()), soil_to=str(x["soil_to"].date()), river_to=str(flow_to.date()),
                scene_age_days=age, out_of_season=not 4 <= t.month <= 10)
    return a.reshape(usable.shape), info


@router.get("/{district}.png")
def forecast_png(district: str, lead: int = 0):
    a = live_map(sus._d(district), lead)[0]
    return Response(sus._png(np.log10(np.clip(a, 1e-4, 0.5)), "susc", -4, np.log10(0.5)), media_type="image/png")


@router.get("/{district}")
def forecast_map(district: str, lead: int = 0):
    return live_map(sus._d(district), lead)[1]


@router.get("")
def leads():
    return {k: dict(shown=v["shown"], **{n: v[n] for n in ("typical_factor", "factor_observed", "within_2x")}) for k, v in verdict().items()}
