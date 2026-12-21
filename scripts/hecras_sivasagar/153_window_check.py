"""Window check for the live page (registered TASK.md 18 Dec 2026, before running): does the student with a fixed 96 h rain window
follow HEC-RAS past hour 96? Sivasagar only (the only district with a teacher run longer than 96 h): frozen E7, July 2026, 432 h.
Student input = area-weighted domain-mean hourly applied rain of that run (E7 used gridded rain; the student was trained on uniform rain).
Hours <= 96: normal input. Hours > 96: only the last 96 h of rain, as if the storm began 96 h earlier (as the page does).
Wet cell = depth > 0.1 m (cell level, not the pixel scorer). Output: digital_twin/sivasagar/results/window_check/.
  python -u scripts/hecras_sivasagar/153_window_check.py"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
src = (ROOT / "twin_viewer/server.py").read_text()
G = {"__file__": str(ROOT / "twin_viewer/server.py"), "__name__": "window_check"}
sys.argv = ["x", "--check"]
exec(compile(src[:src.index("if CHECK:")], "server.py", "exec"), G)
R = G["use"]("sivasagar")
import numpy as np, pandas as pd, h5py

E7 = ROOT / "digital_twin/sivasagar/results/c600_d4_gridlandcoverroughness_faces_r30_0705_432h.p01.hdf"
B = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/2D Flow Areas/Sivasagar_Domain/"
N = R.N; area = R.area
with h5py.File(E7) as f:
    cp = f[B + "Cell Cumulative Precipitation Depth"][:, :N]; ws = f[B + "Water Surface"][:, :N]
cum = (cp * area).sum(1) / area.sum()
r = np.r_[0.0, np.diff(cum)].astype("float32")  # r[h] = rain in hour h (mm), r[0] = 0
print("hours", len(r) - 1, "total applied rain", round(float(r.sum()), 1), "mm, max hour", round(float(r.max()), 2), flush=True)
# post-hoc addition (18 Dec, after the cell-level result came out uninformative: ~8,000 of 9,455 km2 'wet' at every hour because nearly
# every cell's lowest point holds water): the project's pixel scorer, wet = cell water surface - pixel terrain (dem_filled) > 0.1 m, 20 m GFM-grid pixels
pm = np.load(ROOT / "digital_twin/sivasagar/data/pixmap_Sivasagar_2026_near_peak_a_2026-07-17_flood_26814.npz")
cid, zp, dom = pm["cid"], pm["z"], pm["dom"]; okp = (cid < N) & dom & np.isfinite(zp); cc = np.clip(cid, 0, N - 1); zc = R.zmin.astype("float32")
rows = []
for H in range(24, len(r), 24):
    if H <= 96: rain = r[:97].copy(); t = H
    else: rain = np.r_[0.0, r[H - 95:H + 1]].astype("float32"); t = 96
    c = np.cumsum(rain) - rain[0]
    p, bad = R.student(rain, c, t); p = p * (p > R.TAU)
    d7 = np.maximum(ws[H] - R.zmin, 0)
    a, b = p > 0.1, d7 > 0.1
    hit = int((a & b).sum())
    pa = (((p + zc)[cc] - zp) > 0.1) & okp; pb = (((d7 + zc)[cc] - zp) > 0.1) & okp; ph = int((pa & pb).sum())
    rows.append(dict(hour=H, window=H > 96, cell_CSI=hit / max(int((a | b).sum()), 1),
                     pix_student_km2=pa.sum() * 4e-4, pix_hecras_km2=pb.sum() * 4e-4, pix_POD=ph / max(int(pb.sum()), 1),
                     pix_CSI=ph / max(int((pa | pb).sum()), 1), out_of_range=", ".join(bad)))
df = pd.DataFrame(rows); print(df.round(3).to_string(index=False))
res = {}
for k in ("cell_CSI", "pix_CSI"):
    pre, post = df[~df.window][k].mean(), df[df.window][k].mean()
    res[k] = dict(mean_hours_24_96=round(float(pre), 3), mean_hours_120_432=round(float(post), 3), ratio=round(float(post / pre), 3), window_holds=bool(post >= 0.8 * pre))
res["rule"] = "window holds if mean after 96 h >= 0.8 x mean up to 96 h; cell_CSI registered (uninformative), pix_CSI added post hoc"

out = ROOT / "digital_twin/sivasagar/results/window_check"; out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "by_hour.csv", index=False); (out / "result.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))
