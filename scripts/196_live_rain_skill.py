"""How good are the live rain forecasts here? Open-Meteo archived runs (GFS, ECMWF) issued 1, 2 and 3 days ahead against GPM IMERG V07 daily rain,
district means, June to September 2024-2026 (UTC days). Persistence (the rain k days earlier) is the baseline to beat.
IMERG is itself an estimate, so this measures agreement with the satellite product, not with gauges.
  python scripts/196_live_rain_skill.py   -> data/rainfall_nowcast/live_forecast_skill.csv"""
from pathlib import Path
import time, httpx, numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; MODELS = ["gfs_seamless", "ecmwf_ifs025"]; LEADS = [1, 2, 3]
met = {d: pd.read_parquet(ROOT / f"data/dynamic_susceptibility/met/{d}_daily_met.parquet") for d in ("Sivasagar", "Nagaon", "Morigaon", "Karimganj")}

def pull(job):
    d, y = job; P = met[d][["lat", "lon"]].drop_duplicates().sort_values(["lat", "lon"]).values; P = P[np.linspace(0, len(P) - 1, 5).astype(int)]   # 5 points spread over the district (the free service limits request size)
    r = httpx.get("https://previous-runs-api.open-meteo.com/v1/forecast", timeout=90, params=dict(latitude=",".join(f"{a:.2f}" for a, _ in P), longitude=",".join(f"{b:.2f}" for _, b in P),
                  hourly=",".join(f"precipitation_previous_day{k}" for k in LEADS), models=",".join(MODELS), start_date=f"{y}-06-01", end_date=f"{y}-09-30", timezone="UTC"))
    r.raise_for_status(); j = r.json(); j = j if isinstance(j, list) else [j]; t = pd.to_datetime(j[0]["hourly"]["time"])
    out = {(m, k): pd.Series(np.mean([np.array(p["hourly"][f"precipitation_previous_day{k}_{m}"], float) for p in j], axis=0), t).resample("D").sum(min_count=24) for m in MODELS for k in LEADS}
    return d, pd.DataFrame(out)

got = []
for job in [(d, y) for d in met for y in (2024, 2025, 2026)]: got.append(pull(job)); time.sleep(3)
rows = []
for d in met:
    F = pd.concat([f for k, f in got if k == d]); s = met[d].assign(date=pd.to_datetime(met[d].date)).groupby("date").rain_mm.mean(); obs = s.reindex(F.index)
    cand = {**{(m, k): F[(m, k)] for m in MODELS for k in LEADS}, **{("persistence", k): s.shift(k).reindex(F.index) for k in LEADS}}
    for (m, k), p in cand.items():
        ok = obs.notna() & p.notna(); o, q = obs[ok], p[ok]; hit = ((o >= 20) & (q >= 20)).sum()
        rows.append(dict(district=d, model=m, days_ahead=k, days=int(ok.sum()), corr=o.corr(q), mae=(q - o).abs().mean(), bias_pct=(q.sum() / o.sum() - 1) * 100, wet_days=int((o >= 20).sum()),
                         POD20=hit / max((o >= 20).sum(), 1), FAR20=1 - hit / max((q >= 20).sum(), 1), CSI20=hit / max(((o >= 20) | (q >= 20)).sum(), 1)))
R = pd.DataFrame(rows).round(3); R.to_csv(ROOT / "data/rainfall_nowcast/live_forecast_skill.csv", index=False)
print(R[R.days_ahead == 1].to_string(index=False)); print(R.groupby(["model", "days_ahead"])[["days", "corr", "mae", "bias_pct", "POD20", "FAR20", "CSI20"]].mean().round(2).to_string())
