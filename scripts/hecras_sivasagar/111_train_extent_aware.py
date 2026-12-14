"""S-E7x: fine-tune the E7 student so it learns the shallow floodplain (registered TASK.md 20 Nov 2026, before running).
Warm start from gnn_direct_cont_e7.pt, same data (runs_e7), same sampling (20 random hours per event per epoch), same shallow weights.
  XMODE=aware : (1) squared-depth loss weight x1.0 on cells that have scored pixels, x0.2 on the others (hills);
                (2) + EXTENT TERM lam*mean_scored( px_weight * (F_c(pred-0.1) - F_c(y-0.1))^2 ), F_c = share of cell c's 20 m pixels with terrain-zmin < t
                    (per-cell 33-point quantile table of pixel terrain, linear interpolation, 2 cm smoothing) = exactly the wet-pixel share the extent score counts.
  XMODE=control: unchanged loss (continued training only) - isolates the effect of the change from extra epochs.
Epoch picked on VAL extent CSI (tau 0, h48/72/96). Test is not used for any choice.
  python -u 111_train_extent_aware.py aware|control epochs"""
import sys
mode = sys.argv[1]; EP = int(sys.argv[2]); sys.argv = ["x", "0", "999", "0", "20", "cont"]
from pathlib import Path
src_code = open(Path(__file__).with_name("26_train_direct.py")).read(); src_code = src_code[:src_code.index("train_ids = list")]
exec(compile(src_code, "26_train_direct", "exec"))
import os; XS = int(os.environ.get('XSEED', 11)); torch.manual_seed(XS); np.random.seed(XS)
net.load_state_dict(torch.load(D / "gnn_direct_cont_e7.pt", map_location=dev)); opt = torch.optim.Adam(net.parameters(), 3e-4)
pm = np.load(ROOT / "digital_twin/sivasagar/data/pixmap_Sivasagar_2026_near_peak_a_2026-07-17_flood_26814.npz"); cid, z, dom = pm["cid"], pm["z"], pm["dom"]
okc = (cid < N) & dom & np.isfinite(z); cidc = np.clip(cid, 0, N - 1); zc = torch.tensor(zmin, dtype=torch.float32)
scored = np.zeros(N, bool); scored[np.unique(cidc[okc])] = True; sc_idx = np.where(scored)[0]; scored_t = torch.tensor(scored, device=dev)
# per-cell quantile table of pixel terrain relative to the cell minimum
K_Q = 33; rel = (z - zmin[cidc]).astype("float32"); cc = cidc[okc]; rr = rel[okc]; o = np.lexsort((rr, cc)); cc, rr = cc[o], rr[o]
starts = np.searchsorted(cc, sc_idx); ends = np.searchsorted(cc, sc_idx, side="right"); cntp = (ends - starts).astype("float32")
Q = np.stack([np.interp(np.linspace(0, 1, K_Q), np.linspace(0, 1, e - s) if e - s > 1 else [0, 1], rr[s:e] if e - s > 1 else [rr[s]] * 2) for s, e in zip(starts, ends)]).astype("float32")
Q_t = torch.tensor(Q, device=dev).contiguous(); pw = torch.tensor(cntp / cntp.mean(), device=dev); sc_t = torch.tensor(sc_idx, device=dev)
def wetfrac(t):   # t (Ns,) = depth - 0.1  -> share of the cell's pixels with rel < t
    idx = torch.searchsorted(Q_t, t[:, None].contiguous())[:, 0].clamp(1, K_Q - 1); ar = torch.arange(len(t), device=dev)
    e0 = Q_t[ar, idx - 1]; e1 = Q_t[ar, idx]; fr = ((t - e0) / (e1 - e0).clamp_min(0.02)).clamp(0, 1); return (idx - 1 + fr) / (K_Q - 1)
cellw = torch.where(scored_t, 1.0, 0.2) if mode == "aware" else torch.ones(N, device=dev)
LAM = 1.0
def ext_csi(p_h, y_h):
    mp = ((p_h + zc).numpy()[cidc] - z) > 0.1; mt = ((y_h + zc).numpy()[cidc] - z) > 0.1; v = okc
    hit = (mp & mt & v).sum(); T = (mt & v).sum(); S_ = (mp & v).sum(); return hit / max(T + S_ - hit, 1), S_ / max(T, 1)
def val_ext(split="val"):
    r = []
    for i in ev[ev.split == split].id:
        p, y = rollout(i)
        for h in (48, 72, 96): r.append(ext_csi(p[h], y[h]))
    return np.mean(r, 0)
v0 = val_ext(); print(f"start (e7 warm start) val extent CSI {v0[0]:.4f} ratio {v0[1]:.3f}", flush=True)
best = (v0[0], {k: v.clone() for k, v in net.state_dict().items()}); TAGO = ("direct_cont_e7x" if mode == "aware" else "direct_cont_e7c") + (f"_s{XS}" if XS != 11 else "_10ep"); torch.save(best[1], D / f"gnn_{TAGO}.pt")
train_ids = list(ev[ev.split == "train"].id); t0 = time.time()
for epoch in range(EP):
    net.train(); tot = 0; n = 0
    for i in np.random.permutation(train_ids):
        depth, rain = DATA[i]; depth = depth.to(dev); T = depth.shape[0]; rn = rain.numpy()
        for t in np.random.permutation(T)[:20]:
            pred = net(feats(rn, CUM[i], t, T)); w = 1.0 + WW[0] * (depth[t] > 0.1).float() + WW[1] * ((depth[t] > 0) & (depth[t] <= 0.5)).float()
            loss = (cellw * w * ((pred - depth[t]) / DS) ** 2).mean()
            if mode == "aware":
                fp = wetfrac(pred[sc_t] - 0.1); ft = wetfrac(depth[t][sc_t] - 0.1); loss = loss + LAM * (pw * (fp - ft) ** 2).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); tot += float(loss); n += 1
    net.eval(); v = val_ext(); mv = metrics("val")
    print(f"epoch {epoch+1} loss {tot/max(n,1):.5f} val extent CSI {v[0]:.4f} ratio {v[1]:.3f} | depth rmse {mv['rmse']:.4f} cellCSI {mv['csi']:.3f} t={time.time()-t0:.0f}s", flush=True)
    if v[0] > best[0]: best = (v[0], {k: x.clone() for k, x in net.state_dict().items()}); torch.save(best[1], D / f"gnn_{TAGO}.pt")
print("best val extent CSI", round(best[0], 4), "saved", f"gnn_{TAGO}.pt")
