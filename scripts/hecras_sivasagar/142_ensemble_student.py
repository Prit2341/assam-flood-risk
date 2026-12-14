"""S-ENS (registered TASK.md 10 Dec 2026): mean depth of several student checkpoints, scored with 49_tau_fine rules.
  python -u scripts/hecras_sivasagar/142_ensemble_student.py direct_cont_e7x_10ep direct_cont_e7x_s12 ..."""
import sys
tags = sys.argv[1:]
sys.argv = ["x", "0", "999", "0", "20"]
from pathlib import Path
src = open(Path(__file__).with_name("26_train_direct.py")).read(); src = src[:src.index("train_ids = list")]
exec(compile(src, "26_train_direct", "exec"))
pm = np.load(ROOT / "digital_twin/sivasagar/data/pixmap_Sivasagar_2026_near_peak_a_2026-07-17_flood_26814.npz"); cid, z, dom = pm["cid"], pm["z"], pm["dom"]
okc = (cid < N) & dom & np.isfinite(z); cidc = np.clip(cid, 0, N - 1); zc = torch.tensor(zmin, dtype=torch.float32)
TAUS = [0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.20]
def stats(split, tau, R):
    out = []
    for i in ev[ev.split == split].id:
        p, y = R[i]; p = p * (p > tau)
        for h in (24, 48, 72, 96):
            mp = ((p[h] + zc).numpy()[cidc] - z) > 0.1; mt = ((y[h] + zc).numpy()[cidc] - z) > 0.1; v = okc
            hit = (mp & mt & v).sum(); T = (mt & v).sum(); Sx = (mp & v).sum()
            out.append((hit / max(T, 1), hit / max(Sx, 1), hit / max(T + Sx - hit, 1), Sx / max(T, 1)))
    return np.mean(out, 0)
ids = list(ev[ev.split.isin(["val", "test"])].id); acc = {}
for tag in tags:
    net.load_state_dict(torch.load(D / f"gnn_{tag}.pt", map_location=dev)); net.eval()
    for i in ids:
        p, y = rollout(i); p = torch.as_tensor(p).float()
        acc[i] = (acc[i][0] + p, y) if i in acc else (p, y)
    print("loaded", tag, flush=True)
R = {i: (s / len(tags), y) for i, (s, y) in acc.items()}
val = {t: stats("val", t, R) for t in TAUS}; test = {t: stats("test", t, R) for t in TAUS}
prim = min(TAUS, key=lambda t: abs(np.log(max(val[t][3], 1e-6)))); post = max(TAUS, key=lambda t: val[t][2])
print("  tau   VAL POD/prec/CSI/ratio            TEST POD/prec/CSI/ratio")
for t in TAUS:
    mark = (" <== primary" if t == prim else "") + (" <== max-VAL-CSI (post hoc)" if t == post else "")
    print(f"  {t:4.2f}  " + " ".join(f"{x:.3f}" for x in val[t]) + "     " + " ".join(f"{x:.3f}" for x in test[t]) + mark, flush=True)
import json
res = dict(members=tags, primary=dict(tau=prim, POD=test[prim][0], precision=test[prim][1], CSI=test[prim][2], ratio=test[prim][3]),
           posthoc_maxvalcsi=dict(tau=post, POD=test[post][0], precision=test[post][1], CSI=test[post][2], ratio=test[post][3]))
res["PASS"] = bool(res["primary"]["POD"] >= .70 and res["primary"]["ratio"] <= 1.5)
(D / "ensemble_e7x.json").write_text(json.dumps(res, indent=2, default=float)); print(json.dumps(res, indent=2, default=float))
