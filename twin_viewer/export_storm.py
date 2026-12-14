"""Export Sivasagar teacher (HEC-RAS E7) and student (GNN e7x) hourly depths for the Cesium viewer.
Rebuilds the student exactly as trained by exec'ing the 26_train_direct.py preamble with the 112_queue_e7x.sh env.
  VIEW_TAG=direct_cont_e7x_10ep python -u twin_viewer/export_storm.py   (default = extent-aware student, seed 11)"""
import os, sys, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.update(GNN_SUFFIX="_e7", GNN_SEED="5", GNN_W="4,6", GNN_DECBIAS="0.05", GNN_FEATS="1", GNN_RUNS="runs_e7", GNN_STATIC="static_graph_e7.npz")
TRAIN = ROOT / "scripts/hecras_sivasagar/26_train_direct.py"
code = TRAIN.read_text(); code = code[:code.index("train_ids = list")]
sys.argv = ["x", "0", "999", "0", "20", "cont"]
G = {"__file__": str(TRAIN), "__name__": "student_preamble"}
exec(compile(code, str(TRAIN), "exec"), G)
import numpy as np, pandas as pd, torch, h5py
from pyproj import Transformer
net, rollout, metrics, D, N = G["net"], G["rollout"], G["metrics"], G["D"], G["N"]
OUT = ROOT / "twin_viewer/web/data"; OUT.mkdir(parents=True, exist_ok=True)
STORMS = ["e037", "e051", "e057"]

# 1. pipeline check: the base E7 student must reproduce its logged test scores
net.load_state_dict(torch.load(D / "gnn_direct_cont_e7.pt", map_location="cpu")); net.eval()
logged = pd.read_csv(D / "per_event_direct_cont_e7_test.csv").set_index("id")
for i in STORMS:
    p, y = rollout(i); w = y > 0.1; q = p > 0.1
    rmse = float(((p - y) ** 2).mean().sqrt()); csi = float((w & q).sum() / max((w | q).sum(), 1))
    print(f"check {i}: rmse {rmse:.5f} (logged {logged.loc[i,'rmse']:.5f})  csi {csi:.4f} (logged {logged.loc[i,'csi']:.4f})", flush=True)
    assert abs(rmse - logged.loc[i, "rmse"]) < 1e-3 and abs(csi - logged.loc[i, "csi"]) < 1e-3, "student rebuild does not match training"

# 2. the viewer's student
tag = os.environ.get("VIEW_TAG", "direct_cont_e7x_10ep")
net.load_state_dict(torch.load(D / f"gnn_{tag}.pt", map_location="cpu")); net.eval()

# 3. mesh geometry, index order checked against the graph the student uses
S = np.load(D / "static_graph_e7.npz"); xy = S["xy"][:N]; zmin = S["zmin"][:N]
with h5py.File(ROOT / "digital_twin/sivasagar/hecras_c600_d4_e7n/Sivasagar_2D.g01.hdf") as f:
    g = f["Geometry/2D Flow Areas/Sivasagar_Domain"]
    cc = g["Cells Center Coordinate"][:N]; fpi = g["Cells FacePoint Indexes"][:N]; fp = g["FacePoints Coordinate"][:]
assert np.allclose(cc, xy, atol=0.01), "cell order differs between geometry HDF and student graph"
tr = Transformer.from_crs(32646, 4326, always_xy=True)
lon, lat = tr.transform(fp[:, 0], fp[:, 1])
polys = []
for row in fpi:
    idx = [int(k) for k in row if k >= 0]
    polys.append([round(v, 6) for k in idx for v in (lon[k], lat[k])])
clon, clat = tr.transform(xy[:, 0], xy[:, 1])
(OUT / "cells.json").write_text(json.dumps(dict(n=int(N), zmin=[round(float(z), 2) for z in zmin], poly=polys,
                                               center=[float(np.mean(clon)), float(np.mean(clat))])))

# 4. per storm: teacher + student depth, uint16 mm, hour-major
ev = pd.read_csv(D / "events.csv").set_index("id"); meta = []
log = {l.split()[0]: int(l.split("wall")[1].split()[0]) for l in open(D / "batch_e7.log") if " wall " in l}
for i in STORMS:
    depth, rain = G["DATA"][i]; T = depth.shape[0]
    t0 = time.perf_counter()
    with torch.no_grad():
        pred = torch.stack([net(G["feats"](rain.numpy(), G["CUM"][i], t, T)) for t in range(T)]).cpu()
    sec = time.perf_counter() - t0
    arr = np.stack([depth.numpy(), pred.numpy()])            # (2, T, N) metres
    np.clip(np.round(arr * 1000), 0, 65535).astype("<u2").tofile(OUT / f"{i}.bin")
    # share of each cell under water = dV/dWSE / cell area from the HEC-RAS volume-elevation table (same as the GNN_FEATS features)
    z64, area = G["zmin64"], torch.tensor(S["area"][:N], dtype=torch.float64, device=G["dev"])
    def share(d):
        w = z64 + torch.as_tensor(d, dtype=torch.float64, device=G["dev"])
        return ((G["_vol_at"](w + 0.05) - G["_vol_at"](w - 0.05)) / 0.1 / area).clamp(0, 1).cpu().numpy()
    sh = np.stack([[share(arr[k, t]) for t in range(T)] for k in range(2)])
    np.round(sh * 255).astype("u1").tofile(OUT / f"{i}_share.bin")
    w = depth.numpy() > 0.1
    meta.append(dict(id=i, start=ev.loc[i, "start"], scale=float(ev.loc[i, "scale"]), split=ev.loc[i, "split"], hours=int(T),
                     rain_mm=[round(float(r), 2) for r in rain.numpy()], student_sec=round(sec, 2), hecras_sec=log.get(i),
                     peak_wet_cells=int(w.sum(1).max()),
                     peak_flooded_km2=[round(float((sh[k] * S["area"][:N]).sum(1).max()) / 1e6, 1) for k in range(2)]))
    print(f"{i}: scale {ev.loc[i,'scale']} peak wet cells {w.sum(1).max()} / {N}, student {sec:.2f}s for {T} h, HEC-RAS {log.get(i)} s", flush=True)
(OUT / "storms.json").write_text(json.dumps(dict(student=tag, device=str(G["dev"]), cpu=os.environ.get("PROCESSOR_IDENTIFIER", ""), storms=meta), indent=1))
print("wrote", OUT)
