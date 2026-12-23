"""Test of the flood likelihood map for coming days (docs/forecast_map_method.md, pass rules written first).

  python scripts/199_forecast_susceptibility.py rain    download archived ECMWF forecasts (Open-Meteo previous runs)
  python scripts/199_forecast_susceptibility.py test    score leads 0-3 on 2024-2026 satellite scenes
"""
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard-app" / "backend"))
import forecast_map as fm          # noqa: E402
import susceptibility as sus       # noqa: E402

OUT = ROOT / "data" / "forecast_map"
DISTRICTS = sus.dyn.dc.DISTRICTS
YEARS = (2024, 2025, 2026)
DAY = fm.DAY
BINS = np.r_[0, np.logspace(-7, 0, 1400)]      # probability bins for the pooled AUC


def pooled_auc(h):
    neg, pos = h
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


def rain():
    OUT.mkdir(exist_ok=True)
    for d in DISTRICTS:
        f = OUT / f"{d}_forecast_rain.parquet"
        if f.exists():
            continue
        pts, _ = sus._near(d)
        grid = sorted({(round(float(np.round(a * 4) / 4), 2), round(float(np.round(b * 4) / 4), 2)) for a, b in pts})
        rows = []
        for y in YEARS:
            for attempt in range(8):
                r = httpx.get("https://previous-runs-api.open-meteo.com/v1/forecast", timeout=180, params=dict(
                    latitude=",".join(str(a) for a, _ in grid), longitude=",".join(str(b) for _, b in grid),
                    hourly=",".join(f"precipitation_previous_day{k}" for k in (1, 2, 3)), models="ecmwf_ifs025",
                    start_date=f"{y}-03-25", end_date=f"{y}-11-03", timezone="UTC"))
                if r.status_code != 429:
                    break
                print("  rate limit, waiting", flush=True)
                time.sleep(65)
            r.raise_for_status()
            j = r.json()
            for (a, b), x in zip(grid, j if isinstance(j, list) else [j]):
                h = pd.DataFrame(x["hourly"])
                h.index = pd.to_datetime(h.pop("time"))
                day = h.astype(float).resample("D").sum(min_count=24)
                day.columns = [int(c[-1]) for c in day.columns]
                rows.append(day.stack().rename("mm").rename_axis(["date", "k"]).reset_index().assign(lat=a, lon=b))
            print(d, y, len(grid), "points", flush=True)
            time.sleep(20)
        pd.concat(rows).to_parquet(f, index=False)


def forecast_rain(d):
    """{k: days x met points} of rain forecast k days ahead, on the training met points."""
    pts, _ = sus._near(d)
    F = pd.read_parquet(OUT / f"{d}_forecast_rain.parquet")
    cell = [(round(float(np.round(a * 4) / 4), 2), round(float(np.round(b * 4) / 4), 2)) for a, b in pts]
    out = {}
    for k, g in F.groupby("k"):
        w = g.pivot_table(index="date", columns=["lat", "lon"], values="mm")
        out[int(k)] = pd.DataFrame(w[cell].values, index=w.index,
                                   columns=pd.MultiIndex.from_tuples([tuple(p) for p in pts], names=["lat", "lon"]))
    return out


def test():
    rows, hist = [], {}
    for d in DISTRICTS:
        obs_rain, soil, flow = fm.saved_inputs(d)
        fc = forecast_rain(d)
        ii = fm.cells(d, step=4)
        idx = pd.read_csv(sus.DYN / "labels" / d / "labels_index.csv", parse_dates=["date"])
        S = idx[(idx.obs_frac >= sus.dyn.MIN_OBS_FRAC) & idx.date.dt.year.isin(YEARS) & idx.date.dt.month.between(4, 10)]
        for n, t in enumerate(S.date):
            lab = np.load(sus.DYN / "labels" / d / f"{t:%Y-%m-%d}.npz")["label"].ravel()[ii]
            seen = lab != 255
            if not seen.any() or t - DAY > obs_rain.index[-1]:
                continue
            y = lab[seen] == 1
            base = dict(district=d, date=t, seen=y.mean() * 100)
            O = fm.predict(d, t, t, obs_rain, soil, flow, ii, soil_lag=1)[seen]
            for k in range(fm.MAX_LEAD + 1):
                issue = t - k * DAY
                F = R = obs_rain
                if k:
                    days = pd.date_range(issue, t - DAY)
                    F, R = obs_rain.copy(), obs_rain.copy()
                    for j, day in enumerate(days):
                        F.loc[day] = fc[j + 1].loc[day].values       # run made j+1 days before the valid day
                    R.loc[days] = np.repeat(obs_rain.loc[[issue - DAY]].values, k, axis=0)
                prev = sus._prev_scene(d, t, before=issue)[0].ravel()[ii]
                ff = np.load(sus.H5_HIST / f"{d}_{t.year}.npz")["ff"].ravel()[ii]
                arms = {"O": O, "F": fm.predict(d, t, issue, F, soil, flow, ii)[seen],
                        "P0": np.where(np.isnan(prev), ff, prev)[seen]}
                arms["R"] = fm.predict(d, t, issue, R, soil, flow, ii)[seen] if k else arms["F"]
                for a, p in arms.items():
                    p = np.nan_to_num(p)
                    rows.append(dict(base, lead=k, arm=a, pred=p.mean() * 100))
                    h = hist.setdefault((k, a), np.zeros((2, len(BINS) - 1)))
                    h[0] += np.histogram(p[~y], BINS)[0]
                    h[1] += np.histogram(p[y], BINS)[0]
            if n % 15 == 0:
                print(d, n + 1, "of", len(S), flush=True)
    E = pd.DataFrame(rows)
    E.to_csv(OUT / "test_by_scene.csv", index=False)
    pd.DataFrame([dict(lead=k, arm=a, auc=pooled_auc(h)) for (k, a), h in hist.items()]).to_csv(OUT / "test_auc.csv", index=False)
    score(E)


def score(E):
    E["err"] = np.abs(np.log10((E.pred + 0.5) / (E.seen + 0.5)))
    o = E[(E.lead == 0) & (E.arm == "O")].set_index(["district", "date"])
    keep = o[(o.seen >= 2) | (o.pred >= 2)].index
    K = E.set_index(["district", "date"]).loc[keep].reset_index()
    T = K.groupby(["lead", "arm"]).err.median().unstack()
    A = pd.read_csv(OUT / "test_auc.csv").set_index(["lead", "arm"]).auc.unstack()
    verdict = {}
    for k in T.index:
        v = dict(R1=bool(T.F[k] <= 1.25 * T.O[k]), R2=bool(T.F[k] < T.P0[k]), R3=bool(A.F[k] >= A.O[k] - 0.02),
                 R4=bool(T.F[k] <= T.R[k]))
        v["shown"] = v["R1"] and v["R2"] and v["R3"]
        v["rain"] = "ecmwf" if v["R4"] else "repeat"
        arm = "F" if v["R4"] else "R"
        m = K[(K.lead == k) & (K.arm == arm)]
        v.update(typical_factor=round(float(10 ** T[arm][k]), 2), factor_observed=round(float(10 ** T.O[k]), 2),
                 within_2x=round(float((m.err <= np.log10(2)).mean()), 2), auc=round(float(A[arm][k]), 3), scenes=int(len(m)))
        big = m[m.seen >= 10]
        v.update(big_scenes=int(len(big)), big_share_of_seen=round(float((big.pred / big.seen).median()), 2))
        verdict[int(k)] = v
    print("median |log10 ratio|\n", T.round(3), "\nAUC\n", A.round(3), "\n", pd.DataFrame(verdict).T)
    print("by district, F\n", K[K.arm == "F"].groupby(["district", "lead"]).err.median().unstack().round(3))
    json.dump(verdict, open(OUT / "test_verdict.json", "w"), indent=1)


if __name__ == "__main__":
    {"rain": rain, "test": test, "score": lambda: score(pd.read_csv(OUT / "test_by_scene.csv", parse_dates=["date"]))}[sys.argv[1]]()
