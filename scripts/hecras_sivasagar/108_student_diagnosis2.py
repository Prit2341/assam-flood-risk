"""READ-ONLY diagnosis part 2 (no training, no HEC-RAS runs): loss domain vs scored domain, shallow-cell accuracy, kNN-on-rain-features baseline, rain/time alignment.
  GNN_* env as for 107;  python -u 108_student_diagnosis2.py direct_cont_e7"""
import sys
tag = sys.argv[1]; sys.argv = ["x", "0", "999", "0", "20", "cont"]
from pathlib import Path
src_code = open(Path(__file__).with_name("26_train_direct.py")).read(); src_code = src_code[:src_code.index("train_ids = list")]
exec(compile(src_code, "26_train_direct", "exec"))
net.load_state_dict(torch.load(D / f"gnn_{tag}.pt", map_location=dev)); net.eval()
pm = np.load(ROOT / "digital_twin/sivasagar/data/pixmap_Sivasagar_2026_near_peak_a_2026-07-17_flood_26814.npz"); cid, z, dom = pm["cid"], pm["z"], pm["dom"]
okc = (cid < N) & dom & np.isfinite(z); cidc = np.clip(cid, 0, N - 1); zc = torch.tensor(zmin, dtype=torch.float32)
scored = np.zeros(N, bool); scored[np.unique(cidc[okc])] = True
print("scored cells (have valid pixels):", int(scored.sum()), "of", N, f"= {scored.mean():.3f}")

def ext(p_h, y_h):
    mp = ((p_h + zc).numpy()[cidc] - z) > 0.1; mt = ((y_h + zc).numpy()[cidc] - z) > 0.1; v = okc
    hit = (mp & mt & v).sum(); T = (mt & v).sum(); S_ = (mp & v).sum()
    return hit / max(T, 1), hit / max(S_, 1), hit / max(T + S_ - hit, 1), S_ / max(T, 1)
R = {i: rollout(i) for i in ev[ev.split == "test"].id}

# F. loss domain vs scored domain
sse = np.zeros(N); cnt = 0; sy = np.zeros(N)
for i, (p, y) in R.items():
    e = (p[24:] - y[24:]).numpy(); sse += (e ** 2).sum(0); sy += y[24:].numpy().sum(0); cnt += e.shape[0]
print("F. test hours 24-96. share of total SSE in SCORED cells: %.3f; RMSE scored %.3f vs unscored %.3f; mean teacher depth scored %.3f unscored %.3f" % (
    sse[scored].sum() / sse.sum(), np.sqrt(sse[scored].sum() / (scored.sum() * cnt)), np.sqrt(sse[~scored].sum() / ((~scored).sum() * cnt)), sy[scored].sum() / (scored.sum() * cnt), sy[~scored].sum() / ((~scored).sum() * cnt)))
# training-loss weight share by domain (teacher depth classes, f1/e7 weights wet 1+4, shallow +6 in cont), using the train events at hours sampled uniformly
w_sc = 0.0; w_un = 0.0
for i in ev[ev.split == "train"].id:
    y = DATA[i][0][1:]; w = 1.0 + WW[0] * (y > 0.1).float() + WW[1] * ((y > 0) & (y <= 0.5)).float()
    w_sc += float(w[:, torch.tensor(scored)].sum()); w_un += float(w[:, torch.tensor(~scored)].sum())
print("   training loss weight (sum of cell weights, train events): scored %.3f unscored %.3f; but squared depth error is what is summed - see SSE share above" % (w_sc / (w_sc + w_un), w_un / (w_sc + w_un)))

# G. shallow-cell accuracy inside the scored domain, h48-96
cls = [(0, 0.1), (0.1, 0.15), (0.15, 0.3), (0.3, 1.0), (1.0, 99)]
print("G. SCORED cells, teacher depth class [share | mean err | RMSE | |err|<0.02 share | |err|<0.05 share]")
acc = {c: [0, 0.0, 0.0, 0, 0] for c in cls}
for i, (p, y) in R.items():
    pp = p[48:][:, torch.tensor(scored)]; yy = y[48:][:, torch.tensor(scored)]; e = pp - yy
    for c in cls:
        m = (yy > c[0]) & (yy <= c[1]) if c[0] > 0 else (yy >= 0) & (yy <= c[1]); a = acc[c]; a[0] += int(m.sum()); a[1] += float(e[m].sum()); a[2] += float((e[m] ** 2).sum()); a[3] += int((e[m].abs() < 0.02).sum()); a[4] += int((e[m].abs() < 0.05).sum())
tt = sum(a[0] for a in acc.values())
for c, a in acc.items(): print(f"   {c[0]:.2f}-{c[1]:.2f} | {a[0]/tt:.3f} | {a[1]/max(a[0],1):+.3f} | {np.sqrt(a[2]/max(a[0],1)):.3f} | {a[3]/max(a[0],1):.3f} | {a[4]/max(a[0],1):.3f}")

# H. kNN baseline: predict the depth field of the training (event,hour) whose 8 rain features are nearest (k=3 mean). Same features the GNN sees; no spatial learning at all.
def fvec(i, t):
    d, r = DATA[i]; return feats(r.numpy(), CUM[i], t, d.shape[0]).cpu().numpy()
trn = list(ev[ev.split == "train"].id); X = []; Y = []
for i in trn:
    d = DATA[i][0]
    for t in range(0, d.shape[0]): X.append(fvec(i, t)); Y.append(d[t].numpy().astype("float16"))
X = np.array(X); Y = np.stack(Y); mu, sd = X.mean(0), X.std(0) + 1e-6; Xn = (X - mu) / sd
print("H. kNN lookup baseline on the same 8 rain features: train samples", X.shape[0])
for K_ in (1, 3, 8):
    out = []; er = []
    for i, (p, y) in R.items():
        Xt = (np.array([fvec(i, t) for t in range(y.shape[0])]) - mu) / sd
        dist = ((Xt[:, None, :] - Xn[None]) ** 2).sum(-1); idx = np.argsort(dist, 1)[:, :K_]
        q = torch.tensor(Y[idx].astype("float32").mean(1))
        er.append(float(((q[24:] - y[24:]) ** 2).mean()))
        for h in (48, 72, 96): out.append(ext(q[h], y[h]))
    o = np.mean(out, 0); print(f"   k={K_}: RMSE(24-96) {np.sqrt(np.mean(er)):.3f}  extent POD {o[0]:.3f} prec {o[1]:.3f} CSI {o[2]:.3f} ratio {o[3]:.3f}")
out = []; er = []
for i, (p, y) in R.items():
    er.append(float(((p[24:] - y[24:]) ** 2).mean()))
    for h in (48, 72, 96): out.append(ext(p[h], y[h]))
o = np.mean(out, 0); print(f"   GNN (tau 0): RMSE(24-96) {np.sqrt(np.mean(er)):.3f}  extent POD {o[0]:.3f} prec {o[1]:.3f} CSI {o[2]:.3f} ratio {o[3]:.3f}")
# per-cell constant-in-time-of-day mean over training at same hour (ignores rain)
Ym = np.stack([DATA[i][0].numpy() for i in trn]).mean(0); out = []; er = []
for i, (p, y) in R.items():
    q = torch.tensor(Ym); er.append(float(((q[24:] - y[24:]) ** 2).mean()))
    for h in (48, 72, 96): out.append(ext(q[h], y[h]))
o = np.mean(out, 0); print(f"   same-hour mean of training events (no rain info): RMSE {np.sqrt(np.mean(er)):.3f} extent POD {o[0]:.3f} prec {o[1]:.3f} CSI {o[2]:.3f} ratio {o[3]:.3f}")

# I. which pixels are wrong: cell depth error size for cells that produce misses / false alarms (extent, h48-96)
fa_e = []; mi_e = []; hit_e = []
for i, (p, y) in R.items():
    for h in (48, 72, 96):
        wp = (p[h] + zc).numpy()[cidc]; wt = (y[h] + zc).numpy()[cidc]; mp = (wp - z) > 0.1; mt = (wt - z) > 0.1; err = (p[h] - y[h]).numpy()[cidc]
        fa_e.append(np.abs(err[mp & ~mt & okc])); mi_e.append(np.abs(err[~mp & mt & okc])); hit_e.append(np.abs(err[mp & mt & okc]))
fa_e, mi_e, hit_e = np.concatenate(fa_e), np.concatenate(mi_e), np.concatenate(hit_e)
for n_, v in (("false alarms", fa_e), ("misses", mi_e), ("hits", hit_e)):
    print(f"I. {n_}: pixels {len(v)}  |cell depth error| quantiles 10/50/90 %: {np.percentile(v, [10, 50, 90]).round(3)}  share with |err|<0.05 m: {np.mean(v < 0.05):.3f}  <0.10 m: {np.mean(v < 0.10):.3f}")

# J. alignment of rain index and depth response (is rain[t] already inside depth[t]?)
i0 = list(ev[ev.split == "train"].id)[:12]
print("J. lag correlation: corr(meandepth[k+1]-meandepth[k], rain[k+1+lag]) over 12 train events")
for lag in range(-2, 3):
    A = []; B = []
    for i in i0:
        d, r = DATA[i]; md = np.diff(d.mean(1).numpy()); rr = r.numpy(); T = len(rr)
        for k in range(T - 1):
            j = k + 1 + lag
            if 0 <= j < T: A.append(md[k]); B.append(rr[j])
    print(f"   lag {lag:+d}: n={len(A)} corr={np.corrcoef(A, B)[0, 1]:.3f}")
