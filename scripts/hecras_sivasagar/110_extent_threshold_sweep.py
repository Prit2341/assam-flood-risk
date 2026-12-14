"""READ-ONLY: how does student-vs-teacher extent change if the wet threshold (default 0.1 m) is relaxed? python 110_extent_threshold_sweep.py direct_cont_e7"""
import sys
tag = sys.argv[1]; sys.argv = ["x", "0", "999", "0", "20", "cont"]
from pathlib import Path
c = open(Path(__file__).with_name("26_train_direct.py")).read(); c = c[:c.index("train_ids = list")]; exec(compile(c, "26", "exec"))
net.load_state_dict(torch.load(D / f"gnn_{tag}.pt", map_location=dev)); net.eval()
pm = np.load(ROOT / "digital_twin/sivasagar/data/pixmap_Sivasagar_2026_near_peak_a_2026-07-17_flood_26814.npz"); cid, z, dom = pm["cid"], pm["z"], pm["dom"]
okc = (cid < N) & dom & np.isfinite(z); cidc = np.clip(cid, 0, N - 1); zc = torch.tensor(zmin, dtype=torch.float32)
R = {i: rollout(i) for i in ev[ev.split == "test"].id}
print("threshold (m) | POD prec CSI area-ratio | teacher flooded km2 (mean)")
for th in (0.1, 0.2, 0.3, 0.5, 1.0):
    out = []; ta = []
    for i, (p, y) in R.items():
        for h in (48, 72, 96):
            mp = ((p[h] + zc).numpy()[cidc] - z) > th; mt = ((y[h] + zc).numpy()[cidc] - z) > th
            hit = (mp & mt & okc).sum(); T = (mt & okc).sum(); S_ = (mp & okc).sum(); out.append((hit / max(T, 1), hit / max(S_, 1), hit / max(T + S_ - hit, 1), S_ / max(T, 1))); ta.append(T * 4e-4)
    o = np.mean(out, 0); print(f"  {th:4.2f} | {o[0]:.3f} {o[1]:.3f} {o[2]:.3f} {o[3]:.2f} | {np.mean(ta):.0f}")
