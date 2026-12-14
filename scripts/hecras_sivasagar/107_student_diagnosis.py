"""READ-ONLY diagnosis of why the GNN student's flood EXTENT is weak (no training, no HEC-RAS runs). Loads a trained student + its teacher runs and decomposes the error.
  GNN_* env as in the queue scripts;  python -u 107_student_diagnosis.py direct_cont_e7"""
import sys
tag = sys.argv[1]; sys.argv = ["x", "0", "999", "0", "20", "cont"]
from pathlib import Path
src = open(Path(__file__).with_name("26_train_direct.py")).read(); src = src[:src.index("train_ids = list")]
exec(compile(src, "26_train_direct", "exec"))
net.load_state_dict(torch.load(D / f"gnn_{tag}.pt", map_location=dev)); net.eval()
pm = np.load(ROOT / "digital_twin/sivasagar/data/pixmap_Sivasagar_2026_near_peak_a_2026-07-17_flood_26814.npz"); cid, z, dom = pm["cid"], pm["z"], pm["dom"]
okc = (cid < N) & dom & np.isfinite(z); cidc = np.clip(cid, 0, N - 1)
print("pixels", cid.size, "valid", int(okc.sum()), "valid km2", okc.sum() * 4e-4)
zc = torch.tensor(zmin, dtype=torch.float32)
# ---- A. pixel terrain vs cell minimum elevation
rel = (z - zmin[cidc])[okc]
print("A. pixel z - cell zmin (m): quantiles 1,5,25,50,75,95,99:", np.percentile(rel, [1, 5, 25, 50, 75, 95, 99]).round(2), " frac pixels below zmin:", round(float((rel < 0).mean()), 4))
print("   mean wet-pixel fraction (valid pixels) if EVERY cell had depth d:", {d: round(float((rel < d - 0.1).mean()), 3) for d in (0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0)})
cnt = np.bincount(cidc[okc], minlength=N); print("   pixels per cell: median", int(np.median(cnt[cnt > 0])), "cells with pixels", int((cnt > 0).sum()), "of", N)

def ext(p_h, y_h):   # p_h, y_h: (N,) depth -> POD, prec, CSI, ratio at 20 m pixels
    mp = ((p_h + zc).numpy()[cidc] - z) > 0.1; mt = ((y_h + zc).numpy()[cidc] - z) > 0.1; v = okc
    hit = (mp & mt & v).sum(); T = (mt & v).sum(); S_ = (mp & v).sum()
    return hit / max(T, 1), hit / max(S_, 1), hit / max(T + S_ - hit, 1), S_ / max(T, 1), T * 4e-4
R = {i: rollout(i) for i in ev[ev.split == "test"].id}
# ---- B. error by teacher depth class
bins = [(-1, 0.0), (0.0, 0.1), (0.1, 0.3), (0.3, 1.0), (1.0, 99)]; names = ["dry(0)", "0-0.1", "0.1-0.3", "0.3-1", ">1"]
cells = {n: [0, 0.0, 0.0, 0.0] for n in names}; sse_tot = 0.0; tot = 0
for i, (p, y) in R.items():
    p = p[24:]; y = y[24:]; e = p - y
    for (lo, hi), n in zip(bins, names):
        m = (y > lo) & (y <= hi) if lo >= 0 else (y == 0)
        c = cells[n]; c[0] += int(m.sum()); c[1] += float(e[m].sum()); c[2] += float((e[m] ** 2).sum())
    sse_tot += float((e ** 2).sum()); tot += e.numel()
print("B. error by TEACHER depth class (test events, hours 24-96)  [class: share of cell-hours | mean signed err (student-teacher) m | RMSE m | share of total SSE]")
for n in names:
    c = cells[n]; print(f"   {n:8s} {c[0]/tot:7.4f} | {c[1]/max(c[0],1):+.3f} | {np.sqrt(c[2]/max(c[0],1)):.3f} | {c[2]/sse_tot:.3f}")
print("   overall RMSE", round(np.sqrt(sse_tot / tot), 4))
fw = np.mean([float(((p[24:] > 0.1) & (y[24:] <= 0.1)).float().mean()) for p, y in R.values()]); mi = np.mean([float(((p[24:] <= 0.1) & (y[24:] > 0.1)).float().mean()) for p, y in R.values()])
tw = np.mean([float((y[24:] > 0.1).float().mean()) for p, y in R.values()])
print(f"   cell level (>0.1 m): teacher wet share {tw:.4f}  student-wet-teacher-dry share {fw:.4f}  student-dry-teacher-wet share {mi:.4f}")
# ---- C. extent at 20 m by event/hour + synthetic depth noise on the TEACHER itself
rows = []
for i, (p, y) in R.items():
    for h in (48, 72, 96): rows.append((i, h) + tuple(ext(p[h], y[h])))
df = pd.DataFrame(rows, columns=["id", "h", "POD", "prec", "CSI", "ratio", "teacher_km2"]); print("C. extent per event (mean over h48/72/96):"); print(df.groupby("id")[["POD", "prec", "CSI", "ratio", "teacher_km2"]].mean().round(3).to_string())
print("   corr(CSI, log teacher_km2) over event-hours:", round(float(np.corrcoef(df.CSI, np.log(df.teacher_km2 + 1e-3))[0, 1]), 3))
g = torch.Generator().manual_seed(0)
print("   SYNTHETIC: teacher depth + noise on teacher-wet cells (sigma m) -> extent vs teacher (mean h48/72/96, test events)")
for sig in (0.02, 0.05, 0.10, 0.15):
    out = []
    for i, (p, y) in R.items():
        for h in (48, 72, 96):
            q = (y[h] + sig * torch.randn(y[h].shape, generator=g) * (y[h] > 0)).clamp_min(0); out.append(ext(q, y[h]))
    o = np.mean(out, 0); print(f"     sigma {sig:.2f}: POD {o[0]:.3f} prec {o[1]:.3f} CSI {o[2]:.3f} ratio {o[3]:.3f}")
print("   SYNTHETIC: constant bias on teacher-wet cells")
for b in (-0.1, -0.05, 0.05, 0.1):
    out = []
    for i, (p, y) in R.items():
        for h in (48, 72, 96): out.append(ext((y[h] + b * (y[h] > 0)).clamp_min(0), y[h]))
    o = np.mean(out, 0); print(f"     bias {b:+.2f}: POD {o[0]:.3f} prec {o[1]:.3f} CSI {o[2]:.3f} ratio {o[3]:.3f}")
# ---- D. where is the error: by cell properties (test, h48-96)
sse = np.zeros(N); sy = np.zeros(N); sp = np.zeros(N); cntc = 0
for i, (p, y) in R.items():
    e = (p[48:] - y[48:]).numpy(); sse += (e ** 2).sum(0); sy += y[48:].numpy().sum(0); sp += p[48:].numpy().sum(0); cntc += e.shape[0]
o = np.argsort(-sse); cs = np.cumsum(sse[o]) / sse.sum(); print("D. share of total SSE carried by top 1/5/10/20% of cells:", [round(float(cs[int(N * f)]), 3) for f in (0.01, 0.05, 0.10, 0.20)])
ever = sy > 0; print("   cells wet at any test hour (teacher):", round(float(ever.mean()), 3), " student ever-wet:", round(float((sp > 0).mean()), 3), " SSE share in teacher-never-wet cells:", round(float(sse[~ever].sum() / sse.sum()), 3))
zq = np.quantile(zmin, [0, 0.2, 0.4, 0.6, 0.8, 1.0]); print("   by cell elevation quintile [lo-hi m | RMSE | SSE share | mean teacher depth | mean student depth]")
for a_, b_ in zip(zq[:-1], zq[1:]):
    m = (zmin >= a_) & (zmin <= b_); print(f"     {a_:6.1f}-{b_:6.1f} | {np.sqrt(sse[m].sum()/(m.sum()*cntc)):.3f} | {sse[m].sum()/sse.sum():.3f} | {sy[m].sum()/(m.sum()*cntc):.3f} | {sp[m].sum()/(m.sum()*cntc):.3f}")
mn = S["mann"][:N]; print("   by Manning n class [n | cells | RMSE | SSE share | mean teacher depth | mean student depth]")
for v in np.unique(np.round(mn, 3)):
    m = np.round(mn, 3) == v
    if m.sum() > 100: print(f"     {v:.3f} | {m.sum():6d} | {np.sqrt(sse[m].sum()/(m.sum()*cntc)):.3f} | {sse[m].sum()/sse.sum():.3f} | {sy[m].sum()/(m.sum()*cntc):.3f} | {sp[m].sum()/(m.sum()*cntc):.3f}")
e_cell = np.mean([(p[48:] - y[48:]).numpy().mean(0) for p, y in R.values()], 0)
print("   neighbour correlation of mean signed error (graph edges):", round(float(np.corrcoef(e_cell[a], e_cell[b])[0, 1]), 3))
# ---- E. time structure
print("E. test by hour: hour | RMSE | teacher mean depth | student mean depth | share>0.1 teacher | student")
for h in range(0, 97, 12):
    es = np.mean([float(((p[h] - y[h]) ** 2).mean()) for p, y in R.values()]) ** 0.5; ty = np.mean([float(y[h].mean()) for p, y in R.values()]); sy_ = np.mean([float(p[h].mean()) for p, y in R.values()])
    ta = np.mean([float((y[h] > 0.1).float().mean()) for p, y in R.values()]); sa = np.mean([float((p[h] > 0.1).float().mean()) for p, y in R.values()])
    print(f"     {h:3d} | {es:.3f} | {ty:.4f} | {sy_:.4f} | {ta:.4f} | {sa:.4f}")
