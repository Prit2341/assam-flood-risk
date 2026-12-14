"""S-HYB (registered TASK.md 10 Dec 2026): w*GNN-ensemble + (1-w)*kNN-3 rain-analogue depth; w and cutoff chosen on VAL.
  GNN_* env as 113; python -u 143_hybrid_student.py tag1 tag2 ..."""
import sys, json
tags = sys.argv[1:]
sys.argv = ["x", "0", "999", "0", "20"]
from pathlib import Path
src = open(Path(__file__).with_name("26_train_direct.py")).read(); src = src[:src.index("train_ids = list")]
exec(compile(src, "26_train_direct", "exec"))
pm = np.load(ROOT / "digital_twin/sivasagar/data/pixmap_Sivasagar_2026_near_peak_a_2026-07-17_flood_26814.npz"); cid, z, dom = pm["cid"], pm["z"], pm["dom"]
okc = (cid < N) & dom & np.isfinite(z); cidc = np.clip(cid, 0, N - 1); zc = torch.tensor(zmin, dtype=torch.float32)
TAUS = [0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.20]; WS = [0, .25, .5, .75, 1]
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
        p, y = rollout(i); p = torch.as_tensor(p).float(); acc[i] = (acc[i][0] + p, y) if i in acc else (p, y)
G = {i: (s / len(tags), y) for i, (s, y) in acc.items()}
def fvec(i, t):
    d, r = DATA[i]; return feats(r.numpy(), CUM[i], t, d.shape[0]).cpu().numpy()
X = []; Y = []
for i in ev[ev.split == "train"].id:
    d = DATA[i][0]
    for t in range(d.shape[0]): X.append(fvec(i, t)); Y.append(d[t].numpy().astype("float16"))
X = np.array(X); Y = np.stack(Y); mu, sd = X.mean(0), X.std(0) + 1e-6; Xn = (X - mu) / sd
K = {}
for i in ids:
    y = G[i][1]; Xt = (np.array([fvec(i, t) for t in range(y.shape[0])]) - mu) / sd
    idx = np.argsort(((Xt[:, None, :] - Xn[None]) ** 2).sum(-1), 1)[:, :3]; K[i] = torch.tensor(Y[idx].astype("float32").mean(1))
print("knn ready", flush=True)
res = {}
for w in WS:
    R = {i: (w * G[i][0] + (1 - w) * K[i], G[i][1]) for i in ids}
    val = {t: stats("val", t, R) for t in TAUS}; test = {t: stats("test", t, R) for t in TAUS}
    tau = min(TAUS, key=lambda t: abs(np.log(max(val[t][3], 1e-6))))
    res[w] = dict(tau=tau, val=val[tau].tolist(), test=test[tau].tolist())
    print(f"w={w}: tau {tau} VAL POD/prec/CSI/ratio {np.round(val[tau],3)}  TEST {np.round(test[tau],3)}", flush=True)
wb = max(WS, key=lambda w: res[w]["val"][2]); t = res[wb]["test"]
out = dict(members=tags, by_w={str(k): v for k, v in res.items()}, chosen_w=wb, chosen_tau=res[wb]["tau"],
           TEST=dict(POD=t[0], precision=t[1], CSI=t[2], ratio=t[3]), PASS=bool(t[0] >= .70 and t[3] <= 1.5))
(D / "hybrid_e7x.json").write_text(json.dumps(out, indent=2, default=float)); print(json.dumps(out, indent=2, default=float))
