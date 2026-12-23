"""AHP flood risk per revenue circle: hazard x vulnerability. Method, sources and pass rules: docs/risk_layer_method.md (written before the test).
  python scripts/198_risk_layer.py build   -> data/risk/circles.csv, hazard_by_year.csv, <district>_circle_grid.npz (read by the dashboard backend)
  python scripts/198_risk_layer.py test    -> comparison with ASDMA affected population (needs scripts/197)"""
from pathlib import Path
import sys, numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.features import geometry_mask
from concurrent.futures import ThreadPoolExecutor
ROOT = Path(__file__).resolve().parents[1]; DYN = ROOT / "data/dynamic_susceptibility"; OUT = ROOT / "data/risk"; OUT.mkdir(exist_ok=True)
LAYER = {"Sivasagar": "Sivasagar", "Nagaon": "Nagaon", "Morigaon": "Marigaon", "Karimganj": "Sribhumi"}   # our district: name in the circle file
# Ghosh & Prakasam 2025, Table 4: AHP weight (%), limits of classes 1..5
T4 = {"pop_density": (32.35, (200, 400, 600, 800)), "household_density": (24.31, (50, 100, 150, 200)), "child_density": (17.5, (100, 200, 300, 400)),
      "illiteracy_pct": (12.0, (15, 25, 35, 45)), "farm_worker_density": (8.12, (50, 100, 150, 200)), "marginal_worker_density": (5.72, (40, 80, 120, 160))}
MIN_OBS = 0.2


def indicators(g):
    km2 = g.to_crs(32646).area / 1e6; farm = g[["main_cl_p_2011", "main_al_p_2011", "marg_cl_p_2011", "marg_al_p_2011"]].sum(axis=1)
    return pd.DataFrame(dict(circle=g.circle, area_km2=km2.round(1), population=g.tot_p_2011, pop_density=g.tot_p_2011 / km2, household_density=g.no_hh_2011 / km2, child_density=g.p_06_2011 / km2,
                             illiteracy_pct=g.p_ill_2011 / g.tot_p_2011 * 100, farm_worker_density=farm / km2, marginal_worker_density=g.margwork_p_2011 / km2)).reset_index(drop=True)


def vulnerability(I, w=None):
    w = w or {k: v[0] for k, v in T4.items()}
    return sum(w[k] * (1 + np.digitize(I[k], T4[k][1])) for k in T4) / sum(w.values()) / 5


def build():
    G = gpd.read_file(ROOT / "data/boundaries/circles.geojson"); rows, haz = [], []
    for d, name in LAYER.items():
        g = G[G.district == name].reset_index(drop=True); grid = np.load(DYN / f"labels/{d}/_grid.npz"); tr = rasterio.Affine(*grid["transform"]); shape = grid["usable"].shape
        cid = np.full(shape, -1, "int16")
        for i, geom in enumerate(g.geometry): cid[geometry_mask([geom], shape, tr, invert=True)] = i
        cid[~grid["usable"]] = -1; np.savez_compressed(OUT / f"{d}_circle_grid.npz", cid=cid, circles=np.array(list(g.circle)))
        ix = pd.read_csv(DYN / f"labels/{d}/labels_index.csv"); t = pd.to_datetime(ix.date); ix = ix[(ix.obs_frac >= MIN_OBS) & t.dt.month.between(6, 9)]
        c = cid.ravel(); ok = c >= 0; n = len(g)
        def one(day):
            lab = np.load(DYN / f"labels/{d}/{day}.npz")["label"].ravel()
            return np.bincount(c[ok & (lab == 1)], minlength=n), np.bincount(c[ok & (lab != 255)], minlength=n)
        with ThreadPoolExecutor(4) as ex: r = list(ex.map(one, ix.date))
        wet, obs = np.array([a for a, _ in r], float), np.array([b for _, b in r], float); y = pd.to_datetime(ix.date).dt.year.values; cells = np.bincount(c[ok], minlength=n)
        share = np.where(obs >= MIN_OBS * cells, wet / np.maximum(obs, 1), np.nan)   # a circle counts in a scene only if the scene saw enough of it
        for yr in np.unique(y):
            for i in range(n): haz.append((d, g.circle[i], yr, np.nanmean(share[y == yr, i]), int(np.isfinite(share[y == yr, i]).sum())))
        I = indicators(g); I.insert(0, "district", d); rows.append(I)
    H = pd.DataFrame(haz, columns=["district", "circle", "year", "flooded_share", "scenes"]); H.to_csv(OUT / "hazard_by_year.csv", index=False)
    R = pd.concat(rows, ignore_index=True); R["vulnerability"] = vulnerability(R)
    R["hazard"] = R.set_index(["district", "circle"]).index.map(H.groupby(["district", "circle"]).flooded_share.mean()); R["risk"] = R.hazard * R.vulnerability
    R["risk_class"] = pd.qcut(R.risk, 5, labels=False) + 1
    R.round(4).to_csv(OUT / "circles.csv", index=False)
    print(R.sort_values("risk", ascending=False)[["district", "circle", "hazard", "vulnerability", "risk", "risk_class", "pop_density", "illiteracy_pct"]].round(3).to_string(index=False)); print("years", H.year.min(), H.year.max(), "scenes per circle-year", H.scenes.min(), H.scenes.max())


def test():
    from scipy.stats import spearmanr
    R = pd.read_csv(OUT / "circles.csv"); H = pd.read_csv(OUT / "hazard_by_year.csv"); A = pd.read_csv(ROOT / "data/asdma/affected_by_circle.csv", keep_default_na=False)
    ALIAS = {"sivsagar": "Sivasagar", "sibsagar": "Sivasagar", "marigaon": "Morigaon", "morigaon": "Morigaon", "dimow": "Demow", "rk nagar": "Ramkrishna Nagar", "r.k. nagar": "Ramkrishna Nagar", "ramkrishnanagar": "Ramkrishna Nagar",
             "ramkrishna nagar": "Ramkrishna Nagar", "mikirbheta": "Mikirbheta", "laharighat": "Laharighat", "rupohi": "Rupahi", "rupahihat": "Rupahi", "kaliabar": "Kaliabor", "mayang": "Mayong", "mayong": "Mayong", "patherkandi": "Patharkandi", "sribhumi sadar": "Karimganj"}
    low = {c.lower(): c for c in R.circle}; A["c"] = [low.get(ALIAS.get(x.strip().lower(), x).lower()) for x in A.circle]
    withc = A[A.circle != ""]; days = withc.groupby(withc.date.str[:4]).date.nunique(); print("report days with circle figures", days.to_dict()); print("not matched (other districts expected):", sorted(set(withc[withc.c.isna()].circle))[:400])
    A = withc.dropna(subset=["c"]).groupby(["c", "date"]).affected.max().reset_index(); A["year"] = A.date.str[:4].astype(int); mx = A.groupby(["c", "year"]).affected.max(); years = [int(y) for y in days.index if int(y) in set(H.year)]
    P = []
    for y in years:
        hz = H[H.year != y].groupby(["district", "circle"]).flooded_share.mean()
        for r in R.itertuples(): P.append((y, r.district, r.circle, hz[(r.district, r.circle)], r.vulnerability, r.pop_density, mx.get((r.circle, y), 0) / r.area_km2, mx.get((r.circle, y), 0)))
    P = pd.DataFrame(P, columns=["year", "district", "circle", "hazard", "vulnerability", "pop_density", "target", "people"]); P["risk"] = P.hazard * P.vulnerability; P.to_csv(OUT / "test_by_year.csv", index=False)
    M = P.groupby(["district", "circle"]).mean(numeric_only=True); rho = {k: spearmanr(M[k], M.target) for k in ("risk", "hazard", "vulnerability", "pop_density")}
    print(M.sort_values("target", ascending=False)[["hazard", "vulnerability", "risk", "target", "people"]].round(3).to_string())
    for k, v in rho.items(): print(f"Spearman {k} vs affected per km2: {v.statistic:.3f} (two-sided p {v.pvalue:.3f})")
    for y, q in P.groupby("year"): print(y, "reports", days[str(y)], "circles hit", int((q.target > 0).sum()), "risk rho %.2f hazard rho %.2f" % (q.risk.corr(q.target, "spearman"), q.hazard.corr(q.target, "spearman")))
    base = R.risk; w0 = {k: v[0] for k, v in T4.items()}; s = {"equal weights": spearmanr(base, R.hazard * vulnerability(R, dict.fromkeys(T4, 1))).statistic}
    for k in T4:
        for f in (.8, 1.2): s[f"{k} x{f}"] = spearmanr(base, R.hazard * vulnerability(R, {**w0, k: w0[k] * f})).statistic
    r = rho["risk"].statistic; print("weight sensitivity: equal %.3f, worst of +-20%% %.3f" % (s["equal weights"], min(v for k, v in s.items() if k != "equal weights")))
    for n, ok in (("P1 risk rho >= 0.40", r >= .4), ("P2 better than hazard alone", r > rho["hazard"].statistic), ("P3 better than population density alone", r > rho["pop_density"].statistic), ("P4 ranking stable >= 0.90", min(s.values()) >= .9)): print("PASS" if ok else "FAIL", n)


if __name__ == "__main__": {"build": build, "test": test}[sys.argv[1]]()
