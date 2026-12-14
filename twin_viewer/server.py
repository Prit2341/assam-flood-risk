"""Live flood page for Sivasagar: the student (S-HYB, 143_hybrid_student.py) computes the water, the browser draws it.
    python -u twin_viewer/server.py [port]        (default 8092, then open http://localhost:8092)
    python -u twin_viewer/server.py --check       (reproduce the logged S-HYB test scores, then exit)
Student = 0.5 * mean of 5 GNN seeds + 0.5 * mean teacher depth of the 3 nearest training rain histories; cells <= 0.10 m set to dry.
The student is direct (no hour-to-hour state): depth at hour t depends on the mesh and the rain up to t. It was trained on 96 h windows only."""
import os, sys, json, time, gzip
from pathlib import Path
from http.server import HTTPServer, SimpleHTTPRequestHandler

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "twin_viewer/web"
CHECK = "--check" in sys.argv
PORT = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8092

# the model, features and data exactly as trained: run the training script up to (not including) its training loop
os.environ.update(GNN_SUFFIX="_e7", GNN_SEED="5", GNN_W="4,6", GNN_DECBIAS="0.05", GNN_FEATS="1", GNN_RUNS="runs_e7", GNN_STATIC="static_graph_e7.npz")
TRAIN = ROOT / "scripts/hecras_sivasagar/26_train_direct.py"
code = TRAIN.read_text()
sys.argv = ["x", "0", "999", "0", "20", "cont"]
G = {"__file__": str(TRAIN), "__name__": "student_preamble"}
exec(compile(code[:code.index("train_ids = list")], str(TRAIN), "exec"), G)

import numpy as np, torch, h5py, rasterio, geopandas as gpd
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from pyproj import Transformer
from scipy.spatial import cKDTree, Delaunay

Net, DATA, CUM, ev, feats, D, N, dev = (G[k] for k in ("Net", "DATA", "CUM", "ev", "feats", "D", "N", "dev"))
zmin, xy = G["zmin"], G["xy"]
HYB = json.loads((D / "hybrid_e7x.json").read_text())
W, TAU = float(HYB["chosen_w"]), float(HYB["chosen_tau"])
T = 97  # hour 0 .. 96, the only window length the student has seen

nets = []
for tag in HYB["members"]:
    m = Net().to(dev); m.load_state_dict(torch.load(D / f"gnn_{tag}.pt", map_location=dev)); m.eval(); nets.append(m)

# analogue library: every (training event, hour)
X, Y = [], []
for i in ev[ev.split == "train"].id:
    depth, rain = DATA[i]
    for t in range(depth.shape[0]):
        X.append(feats(rain.numpy(), CUM[i], t, depth.shape[0]).cpu().numpy()); Y.append(depth[t].numpy().astype("float16"))
X = np.array(X); Y = np.stack(Y)
MU, SD = X.mean(0), X.std(0) + 1e-6; XN = (X - MU) / SD
LO, HI = X.min(0), X.max(0)
NAMES = ["total rain so far", "rain this hour", "rain in last 3 h", "rain in last 6 h", "rain in last 12 h", "rain in last 24 h", "time", "heaviest hour so far"]


@torch.no_grad()
def student(rain, cum, t):
    """rain: array of length T (hourly basin-average mm). Returns (depth m per cell before the cutoff, names of inputs outside the training range)."""
    f = feats(rain, cum, t, T)
    gnn = sum(m(f) for m in nets).cpu().numpy() / len(nets)
    v = f.cpu().numpy()
    near = np.argsort((((v - MU) / SD - XN) ** 2).sum(1))[:3]
    knn = Y[near].astype("float32").mean(0)
    out_of_range = [NAMES[k] for k in range(8) if v[k] > HI[k] + 1e-4 or v[k] < LO[k] - 1e-4]
    return W * gnn + (1 - W) * knn, out_of_range


def check():
    """Same scoring as 143_hybrid_student.py, test split. Must reproduce the logged numbers."""
    pm = np.load(ROOT / "digital_twin/sivasagar/data/pixmap_Sivasagar_2026_near_peak_a_2026-07-17_flood_26814.npz")
    cid, z, dom = pm["cid"], pm["z"], pm["dom"]
    ok = (cid < N) & dom & np.isfinite(z); c = np.clip(cid, 0, N - 1); zc = zmin.astype("float32")
    rows = []
    for i in ev[ev.split == "test"].id:
        depth, rain = DATA[i]
        for h in (24, 48, 72, 96):
            p, _ = student(rain.numpy(), CUM[i], h); p = p * (p > TAU)
            mp = ((p + zc)[c] - z) > 0.1; mt = ((depth[h].numpy() + zc)[c] - z) > 0.1
            hit = (mp & mt & ok).sum(); nt = (mt & ok).sum(); np_ = (mp & ok).sum()
            rows.append((hit / max(nt, 1), hit / max(np_, 1), hit / max(nt + np_ - hit, 1), np_ / max(nt, 1)))
    got = np.mean(rows, 0); want = [HYB["TEST"][k] for k in ("POD", "precision", "CSI", "ratio")]
    print("POD / precision / CSI / area ratio")
    print("  this server", np.round(got, 4)); print("  logged     ", np.round(want, 4))
    assert np.allclose(got, want, atol=0.005), "server does not reproduce the logged student"
    print("CHECK PASS")


if CHECK:
    check(); sys.exit(0)

# ---- display grid (Web Mercator, about 150 m on the ground): which mesh cell each pixel belongs to, and its height on dem_filled.tif, the terrain the student is scored on (05_score.py)
data = ROOT / "digital_twin/sivasagar/data"
poly = gpd.read_file(data / "boundary_utm46n.gpkg").to_crs(3857).geometry.iloc[0]
x0, y0, x1, y1 = poly.bounds
lat_mid = Transformer.from_crs(3857, 4326, always_xy=True).transform((x0 + x1) / 2, (y0 + y1) / 2)[1]
res = 150 / np.cos(np.radians(lat_mid))
nx, ny = int(np.ceil((x1 - x0) / res)), int(np.ceil((y1 - y0) / res))
tf = from_origin(x0, y1, res, res)
zpix = np.full((ny, nx), np.nan, "float32")
with rasterio.open(data / "dem_filled.tif") as r:
    reproject(rasterio.band(r, 1), zpix, src_nodata=r.nodata, dst_transform=tf, dst_crs="EPSG:3857", dst_nodata=np.nan, resampling=Resampling.nearest)  # sample real heights, no smoothing
inside = geometry_mask([poly], out_shape=(ny, nx), transform=tf, invert=True) & np.isfinite(zpix)
rows_, cols_ = np.nonzero(inside)
mx, my = tf * (cols_ + 0.5, rows_ + 0.5)
ux, uy = Transformer.from_crs(3857, 32646, always_xy=True).transform(mx, my)
_, nearest = cKDTree(xy).query(np.c_[ux, uy])
cell = np.full((ny, nx), -1, "int32"); cell[rows_, cols_] = nearest
west, south, east, north = transform_bounds(3857, 4326, x0, y1 - ny * res, x0 + nx * res, y1)

wall = {l.split()[0]: int(l.split("wall")[1].split()[0]) for l in open(D / "batch_e7.log") if " wall " in l}
STORMS = {}
for sid, label in (("e037", "Test storm 1 (2025 rain)"), ("e051", "Test storm 2 (same rain x1.5)"), ("e057", "Test storm 3 (same rain x2)")):
    STORMS[sid] = dict(label=label, rain=[round(float(v), 3) for v in DATA[sid][1].numpy()], hecras_sec=wall.get(sid))
META = dict(nx=nx, ny=ny, n=N, bounds=[[south, west], [north, east]], pixel_km2=(150 / 1000) ** 2,
            zmin=[round(float(v), 3) for v in zmin], storms=STORMS, cutoff=TAU, weight=W, test=HYB["TEST"], hours=T - 1,
            train_max_hour=4.4, train_max_total=84)
GRID = gzip.compress(cell.tobytes() + zpix.tobytes(), 5)


# ---- Hatton-style map: smooth grid (about 250 m) interpolated between cell centres
res2 = 250 / np.cos(np.radians(lat_mid))
nx2, ny2 = int(np.ceil((x1 - x0) / res2)), int(np.ceil((y1 - y0) / res2))
tf2 = from_origin(x0, y1, res2, res2)
in2 = geometry_mask([poly], out_shape=(ny2, nx2), transform=tf2, invert=True)
r2, c2 = np.nonzero(in2)
px, py = Transformer.from_crs(3857, 32646, always_xy=True).transform(*(tf2 * (c2 + 0.5, r2 + 0.5)))
pts = np.c_[px, py]
tri = Delaunay(xy)
simp = tri.find_simplex(pts)
T_ = tri.transform[simp]
bary = np.einsum("ijk,ik->ij", T_[:, :2], pts - T_[:, 2])
bw = np.c_[bary, 1 - bary.sum(1)]
verts = tri.simplices[simp]
out_hull = simp < 0
_, nn_ = cKDTree(xy).query(pts[out_hull])
verts[out_hull] = nn_[:, None]; bw[out_hull] = [1, 0, 0]
idx2 = np.full((ny2, nx2, 3), -1, "<i4"); idx2[r2, c2] = verts
w2 = np.zeros((ny2, nx2, 3), "<f4"); w2[r2, c2] = bw
GRID2 = gzip.compress(idx2.tobytes() + w2.tobytes(), 5)

# ---- water speed: Manning on the water-surface slope between neighbouring cells, flow depth = mean depth of the upstream cell
# (on E7's own water surface this gave the same flow direction as HEC-RAS and a median speed of 0.25 against 0.27 m/s)
S = np.load(D / "static_graph_e7.npz")
fc = S["face_cells"]; inner = (fc[:, 0] >= 0) & (fc[:, 1] >= 0) & (fc[:, 0] < N) & (fc[:, 1] < N)
fa, fb = fc[inner].T
dvec = xy[fb] - xy[fa]; dist = np.hypot(*dvec.T); e = dvec / dist[:, None]
mann = S["mann"][:N].astype(float); nface = 0.5 * (mann[fa] + mann[fb])
area = S["area"][:N].astype(float)
M_ = np.zeros((N, 2, 2))
for side in (fa, fb):
    np.add.at(M_, side, e[:, :, None] * e[:, None, :])
Minv = np.linalg.inv(M_ + np.eye(2) * 1e-3)


@torch.no_grad()
def volume(depth):
    """m3 of water in each cell, from the HEC-RAS cell volume-elevation tables."""
    w = G["zmin64"] + torch.as_tensor(depth, dtype=torch.float64, device=dev)
    v = G["_vol_at"](w).cpu().numpy()
    return np.where(depth > 0, np.maximum(v, 0), 0)


def velocity(depth, h):
    wse = zmin + depth
    slope = (wse[fa] - wse[fb]) / dist
    flow_depth = h[np.where(slope > 0, fa, fb)]
    vface = np.sign(slope) * flow_depth ** (2 / 3) * np.sqrt(np.abs(slope)) / nface
    rhs = np.zeros((N, 2))
    for side in (fa, fb):
        np.add.at(rhs, side, e * vface[:, None])
    return np.einsum("ijk,ik->ij", Minv, rhs)  # east, north in m/s


def pack(raw, scored):
    """Per cell: depth used for the flooded-area score (mm), mean water depth for drawing (mm), speed east and north (cm/s)."""
    v = volume(raw)
    h = v / area
    uv = velocity(raw, h)
    u16 = lambda a: np.clip(np.round(a * 1000), 0, 65535).astype("<u2").tobytes()
    i16 = lambda a: np.clip(np.round(a * 100), -32000, 32000).astype("<i2").tobytes()
    return u16(scored) + u16(h) + i16(uv[:, 0]) + i16(uv[:, 1]), v.sum()


# ---- rivers: the channels cut into the model terrain (stream_mask.tif), drawn as lines from each pixel to its D8 downstream neighbour
D8 = {1: (-1, 1), 2: (0, 1), 4: (1, 1), 8: (1, 0), 16: (1, -1), 32: (0, -1), 64: (-1, -1), 128: (-1, 0)}


def river_lines():
    with rasterio.open(data / "stream_mask.tif") as r:
        stream = r.read(1) > 0; stf = r.transform
    with rasterio.open(data / "d8_pointer_full.tif") as r:
        ptr = r.read(1); ptf = r.transform
    dr, dc = int(round((stf.f - ptf.f) / ptf.e)), int(round((stf.c - ptf.c) / ptf.a))
    cells = set(zip(*[v.tolist() for v in np.nonzero(stream)]))
    down = {}
    for r_, c_ in cells:
        step_ = D8.get(int(ptr[r_ + dr, c_ + dc]))
        if step_ and (r_ + step_[0], c_ + step_[1]) in cells:
            down[(r_, c_)] = (r_ + step_[0], c_ + step_[1])
    fed = set(down.values())
    starts = [k for k in down if k not in fed]
    seen, lines = set(), []
    for k in starts:
        line = [k]
        while k in down and k not in seen:
            seen.add(k); k = down[k]; line.append(k)
        if len(line) > 1:
            lines.append(line)
    to_ll = Transformer.from_crs(32646, 4326, always_xy=True)
    out = []
    for line in lines:
        keep = line[::4] + ([line[-1]] if (len(line) - 1) % 4 else [])
        lon, lat = to_ll.transform(*(stf * (np.array([c_ for _, c_ in keep]) + 0.5, np.array([r_ for r_, _ in keep]) + 0.5)))
        out.append([[round(float(a_), 5), round(float(o_), 5)] for o_, a_ in zip(lon, lat)])
    return out


ll = gpd.GeoSeries([poly], crs=3857).to_crs(4326).iloc[0]
RIVERS = river_lines()
OUTLINE = [[round(y_, 5), round(x_, 5)] for x_, y_ in ll.exterior.coords]
META.update(nx2=nx2, ny2=ny2, merc=[x0, y1, res2], rivers=RIVERS, outline=OUTLINE)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(WEB), **k)

    def log_message(self, *a):
        pass

    def send(self, body, ctype, extra=()):
        self.send_response(200)
        self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/meta":
            return self.send(json.dumps(META).encode(), "application/json")
        if self.path == "/api/grid2":
            return self.send(GRID2, "application/octet-stream", [("Content-Encoding", "gzip")])
        if self.path == "/api/grid":
            return self.send(GRID, "application/octet-stream", [("Content-Encoding", "gzip")])
        return super().do_GET()

    def do_POST(self):
        if self.path != "/api/step":
            return self.send_error(404)
        try:
            q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            sid, t = q.get("storm"), int(q["hour"])
            assert 0 <= t < T
            if sid:
                depth, r = DATA[sid]; rain, cum = r.numpy(), CUM[sid]
            else:
                rain = np.zeros(T, "float32")
                given = np.asarray(q["rain"], "float32")[:T]
                rain[:len(given)] = np.clip(given, 0, 50)
                rain[0] = 0
                cum = np.cumsum(rain)
        except (KeyError, ValueError, AssertionError, TypeError):
            return self.send_error(400)
        t0 = time.perf_counter()
        p, bad = student(rain, cum, t)
        ms = (time.perf_counter() - t0) * 1000
        p = np.maximum(p, 0)
        body, stored = pack(p, p * (p > TAU))
        extra = [("X-Ms", f"{ms:.0f}"), ("X-Out-Of-Range", ", ".join(bad)), ("X-Stored", f"{stored:.0f}")]
        if sid:  # HEC-RAS for the same storm and hour
            teacher = depth[t].numpy()
            tbody, tstored = pack(teacher, teacher)
            body += tbody
            extra.append(("X-Stored-Teacher", f"{tstored:.0f}"))
        self.send(body, "application/octet-stream", extra)


print(f"display grid {nx} x {ny}, device {dev}, {len(nets)} networks + {len(X)} analogue hours")
print(f"open http://localhost:{PORT}", flush=True)
HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
