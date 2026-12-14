"""READ-ONLY diagnosis part 3: generalisation gap (train vs val vs test extent), spatial structure of the error. python 109_student_diagnosis3.py direct_cont_e7"""
import sys
tag = sys.argv[1]; sys.argv = ["x", "0", "999", "0", "20", "cont"]
from pathlib import Path
c = open(Path(__file__).with_name("26_train_direct.py")).read(); c = c[:c.index("train_ids = list")]; exec(compile(c, "26", "exec"))
net.load_state_dict(torch.load(D / f"gnn_{tag}.pt", map_location=dev)); net.eval()
pm = np.load(ROOT / "digital_twin/sivasagar/data/pixmap_Sivasagar_2026_near_peak_a_2026-07-17_flood_26814.npz"); cid, z, dom = pm["cid"], pm["z"], pm["dom"]
okc = (cid < N) & dom & np.isfinite(z); cidc = np.clip(cid, 0, N - 1); zc = torch.tensor(zmin, dtype=torch.float32)
scored = np.zeros(N, bool); scored[np.unique(cidc[okc])] = True
def ext(p_h, y_h):
    mp = ((p_h + zc).numpy()[cidc] - z) > 0.1; mt = ((y_h + zc).numpy()[cidc] - z) > 0.1; v = okc
    hit = (mp & mt & v).sum(); T = (mt & v).sum(); S_ = (mp & v).sum(); return hit / max(T, 1), hit / max(S_, 1), hit / max(T + S_ - hit, 1), S_ / max(T, 1)
print("generalisation: split | n events | depth RMSE h24-96 | scored-cell RMSE | extent POD prec CSI ratio (h48/72/96, tau 0)")
for sp in ("train", "val", "test"):
    ids = list(ev[ev.split == sp].id); ids = ids[::4] if sp == "train" else ids; er = []; es = []; out = []
    for i in ids:
        p, y = rollout(i); e = (p[24:] - y[24:]); er.append(float((e ** 2).mean())); es.append(float((e[:, torch.tensor(scored)] ** 2).mean()))
        for h in (48, 72, 96): out.append(ext(p[h], y[h]))
    o = np.mean(out, 0); print(f"  {sp:5s} | {len(ids)} | {np.sqrt(np.mean(er)):.3f} | {np.sqrt(np.mean(es)):.3f} | {o[0]:.3f} {o[1]:.3f} {o[2]:.3f} {o[3]:.2f}")
R = {i: rollout(i) for i in ev[ev.split == "test"].id}
e_cell = np.mean([(p[48:] - y[48:]).numpy().mean(0) for p, y in R.values()], 0)
print("neighbour correlation of mean signed error over graph edges (all cells):", round(float(np.corrcoef(e_cell[src], e_cell[dst])[0, 1]), 3))
m = scored[src] & scored[dst]; print("   scored cells only:", round(float(np.corrcoef(e_cell[src][m], e_cell[dst][m])[0, 1]), 3))
# does error vary systematically with event size? (student mean depth vs teacher mean depth per event, scored cells)
print("per test event: teacher mean depth | student mean depth (scored cells, h48-96)")
for i, (p, y) in R.items(): print(f"   {i}: {float(y[48:][:, torch.tensor(scored)].mean()):.3f} | {float(p[48:][:, torch.tensor(scored)].mean()):.3f}")
