"""PER-DISTRICT version (Nagaon, Morigaon masks): tau chosen on VAL inside each district, TEST scored inside it. Fine depth-cutoff calibration for the student (pre-registered in Chroma, 2026-11-06). Chooses tau on VAL (closest mean area ratio to 1), reports TEST.
  python -u scripts/hecras_kopili/49_tau_fine.py direct_cont [direct_cont_s1b ...]"""
import sys
tags = sys.argv[1:]
sys.argv = ["x", "0", "999", "0", "20"]
from pathlib import Path
src = open(Path(__file__).with_name("26_train_direct.py")).read(); src = src[:src.index("train_ids = list")]
exec(compile(src, "26_train_direct", "exec"))
pm = np.load(ROOT / "digital_twin/kopili/data/pixmap_Kopili_2026_near_peak_a_2026-07-17_flood_26814.npz"); cid, z, dom = pm["cid"], pm["z"], pm["dom"]; DM = np.load(ROOT / "digital_twin/kopili/data/district_masks.npz")
okc = (cid < N) & dom & np.isfinite(z); cidc = np.clip(cid, 0, N - 1); zc = torch.tensor(zmin, dtype=torch.float32)
TAUS = [0, 0.10, 0.12, 0.14, 0.15, 0.16, 0.18, 0.20, 0.22, 0.25]
def stats(split, tau, R, dm):
    out = []
    for i in ev[ev.split == split].id:
        p, y = R[i]; p = p * (p > tau)
        for h in (24, 48, 72, 96):
            mp = ((p[h] + zc).numpy()[cidc] - z) > 0.1; mt = ((y[h] + zc).numpy()[cidc] - z) > 0.1; v = okc & dm
            hit = (mp & mt & v).sum(); T = (mt & v).sum(); Sx = (mp & v).sum()
            out.append((hit / max(T, 1), hit / max(Sx, 1), hit / max(T + Sx - hit, 1), Sx / max(T, 1)))
    return np.mean(out, 0)       # POD, precision, CSI, area ratio
rows = []
for tag in tags:
    net.load_state_dict(torch.load(D / f"gnn_{tag}.pt", map_location=dev)); net.eval()
    R = {i: rollout(i) for i in ev[ev.split.isin(["val", "test"])].id}
    for dn in ("nagaon", "morigaon"):
        dm = DM[dn]; val = {t: stats("val", t, R, dm) for t in TAUS}; test = {t: stats("test", t, R, dm) for t in TAUS}
        best = min(TAUS, key=lambda t: abs(np.log(max(val[t][3], 1e-6))))
        print(f"{tag} {dn}: tau {best}  VAL POD/prec/CSI/ratio " + " ".join(f"{x:.3f}" for x in val[best]) + "  TEST " + " ".join(f"{x:.3f}" for x in test[best]), flush=True)
        rows.append(dict(tag=tag, district=dn, tau=best, POD=test[best][0], precision=test[best][1], CSI=test[best][2], ratio=test[best][3], meets=bool(test[best][0] >= 0.60 and test[best][3] <= 1.5)))
df = pd.DataFrame(rows).round(3); print("TEST per district at chosen tau (meets = POD>=0.60 and ratio<=1.5):"); print(df.to_string(index=False)); df.to_csv(D / "tau_fine_districts_test.csv", index=False)
