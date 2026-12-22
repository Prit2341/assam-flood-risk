"""Live flood page for the four districts: the student computes the water, the browser draws it.
    python -u twin_viewer/server.py [port]                    (default 8092, then open http://localhost:8092)
    python -u twin_viewer/server.py --check [region]          (score the student on its test storms, then exit; default sivasagar)
Regions (one in memory at a time, switched from the page):
  sivasagar  S-HYB = 0.5 * mean of 5 GNN seeds + 0.5 * mean teacher depth of the 3 nearest training rain histories; cells <= 0.10 m dry.
             --check must reproduce the logged S-HYB test scores (143_hybrid_student.py).
  kopili     Nagaon + Morigaon (one Kopili-basin model). Mean depth of the 3 extent-aware GNN seeds, cutoff 0 (chosen on VAL in the logs).
  karimganj  Same as kopili.
The student is direct (no hour-to-hour state): depth at hour t depends on the mesh and the rain up to t. It was trained on 96 h windows only.
Past hour 96 the page sends only the last 96 h of rain (fixed input window, TASK.md 18 Dec 2026)."""
import os, sys, json, time, gzip, gc, threading, traceback, contextlib
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "twin_viewer/web"
CHECK = "--check" in sys.argv
ARGS = [a for a in sys.argv[1:] if a != "--check"]
PORT = int(ARGS[0]) if ARGS and ARGS[0].isdigit() else 8092

import numpy as np, torch
# the map libraries are imported only after the first model is loaded (late_imports): importing them first made the
# training preamble crash with a segmentation fault on this machine (18 Dec 2026); the old server had the same order


def late_imports():
    global rasterio, gpd, reproject, Resampling, transform_bounds, geometry_mask, from_origin, Transformer, cKDTree, Delaunay
    import rasterio, geopandas as gpd
    from rasterio.warp import reproject, Resampling, transform_bounds
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin
    from pyproj import Transformer
    from scipy.spatial import cKDTree, Delaunay

REGIONS = {
    "sivasagar": dict(label="Sivasagar", dir="sivasagar", script="hecras_sivasagar", tables=None, districts=["Sivasagar"], found="82% of the area HEC-RAS floods", ntest=10,
                      storms=(("e037", "Test storm 1 (2025 rain)"), ("e051", "Test storm 2 (same rain x1.5)"), ("e057", "Test storm 3 (same rain x2)"))),
    "kopili": dict(label="Nagaon and Morigaon", dir="kopili", script="hecras_kopili", tables="../hecras_c1000_d4_e7n/Kopili_2D.g01.hdf",
                   districts=["Nagaon", "Marigaon"], found="95% of the area HEC-RAS floods over the whole model basin (single models inside the districts: about 97% in Nagaon, 95% in Morigaon)", ntest=5, members=["direct_cont_e7x_10ep", "direct_cont_e7x_s12", "direct_cont_e7x_s13"], tau=0.0,
                   storms=(("e044", "Test storm 1 (Jun 2025 rain)"), ("e045", "Test storm 2 (Aug 2025 rain)"), ("e047", "Test storm 3 (Sep 2025 rain)"))),
    "karimganj": dict(label="Karimganj", dir="karimganj", script="hecras_karimganj", tables="../hecras_c600_d4_e7n/Karimganj_2D.g01.hdf",
                      districts=["Karimganj"], found="98% of the area HEC-RAS floods", ntest=4, members=["direct_cont_e7x_10ep", "direct_cont_e7x_s12", "direct_cont_e7x_s13"], tau=0.0,
                      storms=(("e046", "Test storm 1 (Jul 2025 rain)"), ("e047", "Test storm 2 (Sep 2025 rain)"), ("e048", "Test storm 3 (Jul 2025 rain x1.5)"))),
}
T = 97  # hour 0 .. 96, the only window length the student has seen
NAMES = ["total rain so far", "rain this hour", "rain in last 3 h", "rain in last 6 h", "rain in last 12 h", "rain in last 24 h", "time", "heaviest hour so far"]
D8 = {1: (-1, 1), 2: (0, 1), 4: (1, 1), 8: (1, 0), 16: (1, -1), 32: (0, -1), 64: (-1, -1), 128: (-1, 0)}


class Region:
    def __init__(self, key):
        cfg = REGIONS[key]; self.key, self.cfg = key, cfg; t_load = time.time()
        # the model, features and data exactly as trained: run the training script up to (not including) its training loop
        os.environ.update(GNN_SUFFIX="_e7", GNN_SEED="5", GNN_W="4,6", GNN_DECBIAS="0.05", GNN_FEATS="1", GNN_RUNS="runs_e7", GNN_STATIC="static_graph_e7.npz")
        if cfg["tables"]: os.environ["GNN_TABLES_HDF"] = cfg["tables"]
        else: os.environ.pop("GNN_TABLES_HDF", None)
        cache_dir = ROOT / "twin_viewer/cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        train = ROOT / "scripts" / cfg["script"] / "26_train_direct.py"
        self.drop_old_cache(cache_dir, train)
        feat_cache = cache_dir / f"{key}_feats_v1.npz"
        disp_cached = all((cache_dir / f"{key}_{suf}").exists() for suf in ("meta_v1.json", "disp_v1.npz", "grid_v1.gz", "grid2_v1.gz"))
        code = train.read_text(); pre = code[:code.index("train_ids = list")]
        if not CHECK and feat_cache.exists() and disp_cached:
            keep_ids = repr({sid for sid, _ in cfg["storms"]})
            pre = pre.replace("ev = ev[ev.id.isin(have)].head(maxev)", f"ev = ev[ev.id.isin({keep_ids})]")
            pre = pre.replace("if CONT:\n", "if False:\n")
        argv = sys.argv; sys.argv = ["x", "0", "999", "0", "20", "cont"]
        G = {"__file__": str(train), "__name__": "student_preamble"}
        exec(compile(pre, str(train), "exec"), G)
        sys.argv = argv; self.G = G; late_imports()
        Net, self.DATA, self.CUM, self.ev, self.feats, D, N, self.dev = (G[k] for k in ("Net", "DATA", "CUM", "ev", "feats", "D", "N", "dev"))
        self.D, self.N, self.zmin, self.xy = D, N, G["zmin"], G["xy"]
        self.hybrid = key == "sivasagar"
        if self.hybrid:
            HYB = json.loads((D / "hybrid_e7x.json").read_text())
            self.W, self.TAU, members, self.test_logged = float(HYB["chosen_w"]), float(HYB["chosen_tau"]), HYB["members"], HYB["TEST"]
        else:
            self.W, self.TAU, members, self.test_logged = 1.0, cfg["tau"], cfg["members"], None
        self.nets = []
        for tag in members:
            m = Net().to(self.dev); m.load_state_dict(torch.load(D / f"gnn_{tag}.pt", map_location=self.dev, weights_only=True)); m.eval(); self.nets.append(m)
        if feat_cache.exists():
            fc = np.load(feat_cache)
            self.LO, self.HI = fc["LO"], fc["HI"]
            if self.hybrid:
                self.Y, self.MU, self.SD, self.XN = fc["Y"], fc["MU"], fc["SD"], fc["XN"]
            n_analogue = len(self.XN) if self.hybrid else 0
        else:
            # training range of every rain input (used for the out-of-range warning); analogue library only for the hybrid
            X, Y = [], []
            for i in self.ev[self.ev.split == "train"].id:
                depth, rain = self.DATA[i]
                for t in range(depth.shape[0]):
                    X.append(self.feats(rain.numpy(), self.CUM[i], t, depth.shape[0]).cpu().numpy())
                    if self.hybrid: Y.append(depth[t].numpy().astype("float16"))
            X = np.array(X); self.LO, self.HI = X.min(0), X.max(0)
            if self.hybrid:
                self.Y = np.stack(Y); self.MU, self.SD = X.mean(0), X.std(0) + 1e-6; self.XN = (X - self.MU) / self.SD
                np.savez(feat_cache, LO=self.LO, HI=self.HI, Y=self.Y, MU=self.MU, SD=self.SD, XN=self.XN)
            else:
                np.savez(feat_cache, LO=self.LO, HI=self.HI)
            n_analogue = len(X)
        self.build_display(cache_dir)
        print(f"[{key}] loaded in {time.time() - t_load:.1f} s: {N} cells, {len(self.nets)} networks" + (f" + {n_analogue} analogue hours" if self.hybrid else ""), flush=True)

    def drop_old_cache(self, cache_dir, train):
        """Delete this region's cached files if any file they are built from (terrain, mesh, storms, outlines) is newer; they are rebuilt on this load."""
        made = list(cache_dir.glob(f"{self.key}_*_v1.*"))
        if not made: return
        base = ROOT / "digital_twin" / self.cfg["dir"]; sur, data = base / "surrogate", base / "data"
        src = [train, ROOT / "data/boundaries/assam_districts.geojson", *(sur / "runs_e7").glob("*.npz"), *(sur / n for n in ("events.csv", "static_graph_e7.npz", "batch_e7.log")),
               *(data / n for n in ("boundary_utm46n.gpkg", "dem_filled.tif", "stream_mask.tif", "d8_pointer_full.tif"))]
        oldest = min(f.stat().st_mtime for f in made); newer = [f.name for f in src if f.exists() and f.stat().st_mtime > oldest]
        if newer:
            print(f"[{self.key}] cache is older than {', '.join(newer[:3])}: rebuilding it", flush=True)
            for f in made: f.unlink()

    @torch.no_grad()
    def student(self, rain, cum, t):
        """rain: array of length T (hourly basin-average mm). Returns (depth m per cell before the cutoff, names of inputs outside the training range)."""
        f = self.feats(rain, cum, t, T)
        out = sum(m(f) for m in self.nets).cpu().numpy() / len(self.nets)
        v = f.cpu().numpy()
        if self.hybrid:
            near = np.argsort((((v - self.MU) / self.SD - self.XN) ** 2).sum(1))[:3]
            out = self.W * out + (1 - self.W) * self.Y[near].astype("float32").mean(0)
        bad = [NAMES[k] for k in range(8) if v[k] > self.HI[k] + 1e-4 or v[k] < self.LO[k] - 1e-4]
        return out, bad

    def check(self):
        """Pixel scoring as 143_hybrid_student.py / 49_tau_fine (test split, hours 24/48/72/96, wet = water surface - pixel terrain > 0.1 m)."""
        data = ROOT / "digital_twin" / self.cfg["dir"] / "data"
        pm = np.load(sorted(data.glob("pixmap_*near_peak_a*_26814.npz"))[0])
        cid, z, dom = pm["cid"], pm["z"], pm["dom"]
        N = self.N; ok = (cid < N) & dom & np.isfinite(z); c = np.clip(cid, 0, N - 1); zc = self.zmin.astype("float32")
        rows = []
        for i in self.ev[self.ev.split == "test"].id:
            depth, rain = self.DATA[i]
            for h in (24, 48, 72, 96):
                p, _ = self.student(rain.numpy(), self.CUM[i], h); p = p * (p > self.TAU)
                mp = ((p + zc)[c] - z) > 0.1; mt = ((depth[h].numpy() + zc)[c] - z) > 0.1
                hit = (mp & mt & ok).sum(); nt = (mt & ok).sum(); np_ = (mp & ok).sum()
                rows.append((hit / max(nt, 1), hit / max(np_, 1), hit / max(nt + np_ - hit, 1), np_ / max(nt, 1)))
        got = np.mean(rows, 0)
        print(f"[{self.key}] TEST POD / precision / CSI / area ratio:", np.round(got, 4))
        if self.test_logged:
            want = [self.test_logged[k] for k in ("POD", "precision", "CSI", "ratio")]
            print("  logged", np.round(want, 4))
            assert np.allclose(got, want, atol=0.005), "server does not reproduce the logged student"
            print("CHECK PASS")
        return dict(zip(("POD", "precision", "CSI", "ratio"), [float(x) for x in got]))

    def build_display(self, cache_dir=None):
        if cache_dir is not None:
            meta_p = cache_dir / f"{self.key}_meta_v1.json"
            disp_p = cache_dir / f"{self.key}_disp_v1.npz"
            grid_p = cache_dir / f"{self.key}_grid_v1.gz"
            grid2_p = cache_dir / f"{self.key}_grid2_v1.gz"
            if meta_p.exists() and disp_p.exists() and grid_p.exists() and grid2_p.exists():
                self.META = json.loads(meta_p.read_text(encoding="utf-8"))
                self.META.update(label=self.cfg["label"], regions={k: v["label"] for k, v in REGIONS.items()}, cutoff=self.TAU, weight=self.W, found=self.cfg["found"], ntest=self.cfg["ntest"])   # settings, not cached data
                self.GRID = grid_p.read_bytes()
                self.GRID2 = grid2_p.read_bytes()
                dp = np.load(disp_p)
                self.fa, self.fb, self.dist, self.e, self.nface, self.area, self.Minv = (
                    dp["fa"], dp["fb"], dp["dist"], dp["e"], dp["nface"], dp["area"], dp["Minv"]
                )
                return
        cfg, N, xy, zmin, D = self.cfg, self.N, self.xy, self.zmin, self.D
        data = ROOT / "digital_twin" / cfg["dir"] / "data"
        # ---- display grid (Web Mercator, about 150 m on the ground): mesh cell of each pixel and its height on dem_filled.tif (the scoring terrain)
        poly = gpd.read_file(data / "boundary_utm46n.gpkg").to_crs(3857).geometry.iloc[0]
        x0, y0, x1, y1 = poly.bounds
        lat_mid = Transformer.from_crs(3857, 4326, always_xy=True).transform((x0 + x1) / 2, (y0 + y1) / 2)[1]
        res = 150 / np.cos(np.radians(lat_mid))
        nx, ny = int(np.ceil((x1 - x0) / res)), int(np.ceil((y1 - y0) / res))
        tf = from_origin(x0, y1, res, res)
        zpix = np.full((ny, nx), np.nan, "float32")
        with rasterio.open(data / "dem_filled.tif") as r:
            reproject(rasterio.band(r, 1), zpix, src_nodata=r.nodata, dst_transform=tf, dst_crs="EPSG:3857", dst_nodata=np.nan, resampling=Resampling.nearest)
        inside = geometry_mask([poly], out_shape=(ny, nx), transform=tf, invert=True) & np.isfinite(zpix)
        rows_, cols_ = np.nonzero(inside)
        mx, my = tf * (cols_ + 0.5, rows_ + 0.5)
        ux, uy = Transformer.from_crs(3857, 32646, always_xy=True).transform(mx, my)
        _, nearest = cKDTree(xy).query(np.c_[ux, uy])
        cell = np.full((ny, nx), -1, "int32"); cell[rows_, cols_] = nearest
        west, south, east, north = transform_bounds(3857, 4326, x0, y1 - ny * res, x0 + nx * res, y1)
        wall = {l.split()[0]: int(l.split("wall")[1].split()[0]) for l in open(D / "batch_e7.log", encoding="utf-8", errors="replace") if " wall " in l}
        storms = {sid: dict(label=label, rain=[round(float(v), 3) for v in self.DATA[sid][1].numpy()], hecras_sec=wall.get(sid))
                  for sid, label in cfg["storms"] if sid in self.DATA}
        tr = self.ev[self.ev.split == "train"]
        maxh = max(float(self.DATA[i][1].numpy()[1:].max()) for i in tr.id); maxtot = max(float(self.DATA[i][1].numpy()[1:].sum()) for i in tr.id)
        self.META = dict(region=self.key, label=cfg["label"], regions={k: v["label"] for k, v in REGIONS.items()},
                         nx=nx, ny=ny, n=N, bounds=[[south, west], [north, east]], pixel_km2=(150 / 1000) ** 2,
                         zmin=[round(float(v), 3) for v in zmin], storms=storms, cutoff=self.TAU, weight=self.W, hours=T - 1,
                         train_max_hour=round(maxh, 1), train_max_total=round(maxtot), hybrid=self.hybrid,
                         found=cfg["found"], ntest=cfg["ntest"], window_checked=self.key == "sivasagar")
        self.GRID = gzip.compress(cell.tobytes() + zpix.tobytes(), 5)
        # ---- Hatton-style map: smooth grid (about 250 m) interpolated between cell centres
        res2 = 250 / np.cos(np.radians(lat_mid))
        nx2, ny2 = int(np.ceil((x1 - x0) / res2)), int(np.ceil((y1 - y0) / res2))
        tf2 = from_origin(x0, y1, res2, res2)
        in2 = geometry_mask([poly], out_shape=(ny2, nx2), transform=tf2, invert=True)
        r2, c2 = np.nonzero(in2)
        px, py = Transformer.from_crs(3857, 32646, always_xy=True).transform(*(tf2 * (c2 + 0.5, r2 + 0.5)))
        pts = np.c_[px, py]
        tri = Delaunay(xy); simp = tri.find_simplex(pts); T_ = tri.transform[simp]
        bary = np.einsum("ijk,ik->ij", T_[:, :2], pts - T_[:, 2]); bw = np.c_[bary, 1 - bary.sum(1)]
        verts = tri.simplices[simp]; out_hull = simp < 0
        _, nn_ = cKDTree(xy).query(pts[out_hull]); verts[out_hull] = nn_[:, None]; bw[out_hull] = [1, 0, 0]
        idx2 = np.full((ny2, nx2, 3), -1, "<i4"); idx2[r2, c2] = verts
        w2 = np.zeros((ny2, nx2, 3), "<f4"); w2[r2, c2] = bw
        self.GRID2 = gzip.compress(idx2.tobytes() + w2.tobytes(), 5)
        # ---- water speed: Manning on the water-surface slope between neighbouring cells, flow depth = mean depth of the upstream cell
        S = np.load(D / "static_graph_e7.npz")
        fc = S["face_cells"]; inner = (fc[:, 0] >= 0) & (fc[:, 1] >= 0) & (fc[:, 0] < N) & (fc[:, 1] < N)
        self.fa, self.fb = fc[inner].T
        dvec = xy[self.fb] - xy[self.fa]; self.dist = np.hypot(*dvec.T); self.e = dvec / self.dist[:, None]
        mann = S["mann"][:N].astype(float); self.nface = 0.5 * (mann[self.fa] + mann[self.fb])
        self.area = S["area"][:N].astype(float)
        M_ = np.zeros((N, 2, 2))
        for side in (self.fa, self.fb): np.add.at(M_, side, self.e[:, :, None] * self.e[:, None, :])
        self.Minv = np.linalg.inv(M_ + np.eye(2) * 1e-3)
        # ---- rivers (channels cut into the model terrain) and outlines
        ll = gpd.GeoSeries([poly], crs=3857).to_crs(4326).iloc[0]
        outline = [[round(y_, 5), round(x_, 5)] for x_, y_ in ll.exterior.coords]
        dist_ = gpd.read_file(ROOT / "data/boundaries/assam_districts.geojson").to_crs(4326)
        dlines = []
        for name in cfg["districts"]:
            g = dist_[dist_.dtname == name].geometry.union_all().simplify(0.002)
            for part in getattr(g, "geoms", [g]):
                dlines.append(dict(name=name, line=[[round(y_, 5), round(x_, 5)] for x_, y_ in part.exterior.coords]))
        self.META.update(nx2=nx2, ny2=ny2, merc=[x0, y1, res2], rivers=self.river_lines(data), outline=outline, districts=dlines)
        if cache_dir is not None:
            (cache_dir / f"{self.key}_meta_v1.json").write_text(json.dumps(self.META), encoding="utf-8")
            (cache_dir / f"{self.key}_grid_v1.gz").write_bytes(self.GRID)
            (cache_dir / f"{self.key}_grid2_v1.gz").write_bytes(self.GRID2)
            np.savez(cache_dir / f"{self.key}_disp_v1.npz", fa=self.fa, fb=self.fb, dist=self.dist, e=self.e, nface=self.nface, area=self.area, Minv=self.Minv)

    def river_lines(self, data):
        with rasterio.open(data / "stream_mask.tif") as r:
            stream = r.read(1) > 0; stf = r.transform
        with rasterio.open(data / "d8_pointer_full.tif") as r:
            ptr = r.read(1); ptf = r.transform
        dr, dc = int(round((stf.f - ptf.f) / ptf.e)), int(round((stf.c - ptf.c) / ptf.a))
        cells = set(zip(*[v.tolist() for v in np.nonzero(stream)]))
        down = {}
        for r_, c_ in cells:
            if not (0 <= r_ + dr < ptr.shape[0] and 0 <= c_ + dc < ptr.shape[1]): continue
            step_ = D8.get(int(ptr[r_ + dr, c_ + dc]))
            if step_ and (r_ + step_[0], c_ + step_[1]) in cells: down[(r_, c_)] = (r_ + step_[0], c_ + step_[1])
        fed = set(down.values()); seen, lines = set(), []
        for k in [k for k in down if k not in fed]:
            line = [k]
            while k in down and k not in seen: seen.add(k); k = down[k]; line.append(k)
            if len(line) > 1: lines.append(line)
        to_ll = Transformer.from_crs(32646, 4326, always_xy=True); out = []
        for line in lines:
            keep = line[::4] + ([line[-1]] if (len(line) - 1) % 4 else [])
            lon, lat = to_ll.transform(*(stf * (np.array([c_ for _, c_ in keep]) + 0.5, np.array([r_ for r_, _ in keep]) + 0.5)))
            out.append([[round(float(a_), 5), round(float(o_), 5)] for o_, a_ in zip(lon, lat)])
        return out

    @torch.no_grad()
    def volume(self, depth):
        """m3 of water in each cell, from the HEC-RAS cell volume-elevation tables."""
        w = self.G["zmin64"] + torch.as_tensor(depth, dtype=torch.float64, device=self.dev)
        v = self.G["_vol_at"](w).cpu().numpy()
        return np.where(depth > 0, np.maximum(v, 0), 0)

    def velocity(self, depth, h):
        wse = self.zmin + depth; fa, fb = self.fa, self.fb
        slope = (wse[fa] - wse[fb]) / self.dist
        flow_depth = h[np.where(slope > 0, fa, fb)]
        vface = np.sign(slope) * flow_depth ** (2 / 3) * np.sqrt(np.abs(slope)) / self.nface
        rhs = np.zeros((self.N, 2))
        for side in (fa, fb): np.add.at(rhs, side, self.e * vface[:, None])
        return np.einsum("ijk,ik->ij", self.Minv, rhs)  # east, north in m/s

    def pack(self, raw, scored):
        """Per cell: depth used for the flooded-area score (mm), mean water depth for drawing (mm), speed east and north (cm/s)."""
        v = self.volume(raw); h = v / self.area; uv = self.velocity(raw, h)
        u16 = lambda a: np.clip(np.round(a * 1000), 0, 65535).astype("<u2").tobytes()
        i16 = lambda a: np.clip(np.round(a * 100), -32000, 32000).astype("<i2").tobytes()
        return u16(scored) + u16(h) + i16(uv[:, 0]) + i16(uv[:, 1]), v.sum()


    def fine(self, district, step=0.0003):
        """About 30 m grid of one district for the 3D view, regular in longitude/latitude: mesh cell and terrain height (cm) of each pixel, so the page can draw
        water surface minus terrain. Same terrain and nearest-cell rule as the flooded-area score. Returns (header, gzipped body)."""
        if not hasattr(self, "fines"): self.fines = {}
        if district in self.fines: return self.fines[district]
        f = ROOT / f"twin_viewer/cache/{self.key}_{district}_fine_v1.npz"
        if f.exists():
            d = np.load(f); out = json.loads(str(d["head"])), d["body"].tobytes()
        else:
            rings = [[(lo, la) for la, lo in d["line"]] for d in self.META["districts"] if d["name"] == district]
            x, y = np.concatenate(rings).T
            west, north = x.min(), y.max(); nx, ny = int(np.ceil((x.max() - west) / step)), int(np.ceil((north - y.min()) / step)); tf = from_origin(west, north, step, step)
            data = ROOT / "digital_twin" / self.cfg["dir"] / "data"
            z = np.full((ny, nx), np.nan, "float32")
            with rasterio.open(data / "dem_filled.tif") as r:
                reproject(rasterio.band(r, 1), z, src_nodata=r.nodata, dst_transform=tf, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.bilinear)
            basin = gpd.read_file(data / "boundary_utm46n.gpkg").to_crs(4326).geometry.iloc[0]
            shapes = [dict(type="Polygon", coordinates=[r]) for r in rings]
            ok = geometry_mask(shapes, out_shape=(ny, nx), transform=tf, invert=True) & geometry_mask([basin], out_shape=(ny, nx), transform=tf, invert=True) & np.isfinite(z)
            rr, cc = np.nonzero(ok); ux, uy = Transformer.from_crs(4326, 32646, always_xy=True).transform(west + (cc + 0.5) * step, north - (rr + 0.5) * step)
            cell = np.full((ny, nx), 65535, "<u2"); cell[rr, cc] = cKDTree(self.xy).query(np.c_[ux, uy], workers=-1)[1]
            zcm = np.where(ok, np.clip(np.round(np.nan_to_num(z) * 100), 0, 65535), 0).astype("<u2")
            head = dict(west=float(west), north=float(north), step=step, nx=nx, ny=ny); out = head, gzip.compress(cell.tobytes() + zcm.tobytes(), 3)
            np.savez(f, head=json.dumps(head), body=np.frombuffer(out[1], "u1"))
        self.fines[district] = out
        return out

    def worst(self, p, inside, n=5, block=33):
        """The n worst 5 km squares inside a district, ranked by the water standing on them (mean depth over the whole square, only pixels deeper than 10 cm counted)."""
        c, z, _ = self.pix; m = self.META; dep = (p[c] + self.zmin[c].astype("float32") - z) * (p[c] > 0); dep = np.where(dep > 0.1, dep, 0)
        by, bx = self.pix_rc[0] // block, self.pix_rc[1] // block; key = (by * 10000 + bx)[inside]; u, inv = np.unique(key, return_inverse=True)
        tot = np.bincount(inv, dep[inside]); wet = np.bincount(inv, dep[inside] > 0); cnt = np.bincount(inv)
        x0, y1, res2 = m["merc"]; res = res2 * 150 / 250; ll = Transformer.from_crs(3857, 4326, always_xy=True); out = []
        for i in np.argsort(-tot)[:n]:
            if wet[i] == 0: break
            row, col = self.pix_rc[0][inside][inv == i], self.pix_rc[1][inside][inv == i]; w = dep[inside][inv == i]   # marker at the centre of the water, not of the square
            lon, lat = ll.transform(x0 + (np.average(col, weights=w) + 0.5) * res, y1 - (np.average(row, weights=w) + 0.5) * res)
            near = self.circ[inside][inv == i]; near = near[(near >= 0) & (w > 0)]; circle = self.circ_names[np.bincount(near).argmax()] if len(near) else None
            out.append(dict(circle=circle, lat=round(lat, 5), lon=round(lon, 5), flooded_km2=round(float(wet[i] * m["pixel_km2"]), 1), size_km2=round(float(cnt[i] * m["pixel_km2"]), 1),
                            mean_depth_m=round(float(tot[i] / wet[i]), 2)))
        return out

    def circles(self, p, inside, min_km2=20):
        """Flooding of every revenue circle inside a district, the largest flooded share first. Slivers of neighbouring circles (< min_km2) are left out."""
        c, z, _ = self.pix; km2 = self.META["pixel_km2"]; dep = (p[c] + self.zmin[c].astype("float32") - z) * (p[c] > 0); wet = dep > 0.1; out = []
        for i, name in enumerate(self.circ_names):
            a = inside & (self.circ == i); size = a.sum() * km2
            if size < min_km2: continue
            w = wet & a; f = w.sum() * km2
            out.append(dict(circle=name, flooded_km2=round(float(f), 1), size_km2=round(float(size)), flooded_pct=round(float(f / size * 100), 1), mean_depth_m=round(float(dep[w].mean()), 2) if w.any() else 0.0))
        return sorted(out, key=lambda x: -x["flooded_pct"])

    def run(self, rain):
        """Flooded area (km2, pixels with more than 10 cm of water, same rule as the page) for every hour 0..96, per district and for the whole model area."""
        m = self.META; nx, ny, zmin = m["nx"], m["ny"], self.zmin.astype("float32")
        if not hasattr(self, "pix"):
            raw = gzip.decompress(self.GRID); cell = np.frombuffer(raw, "<i4", nx * ny).reshape(ny, nx); z = np.frombuffer(raw, "<f4", nx * ny, nx * ny * 4).reshape(ny, nx)
            x0, y1, res2 = m["merc"]; tf = from_origin(x0, y1, res2 * 150 / 250, res2 * 150 / 250); ok = cell >= 0
            merc = Transformer.from_crs(4326, 3857, always_xy=True); masks = {}
            for d in m["districts"]:
                ring = [merc.transform(lo, la) for la, lo in d["line"]]
                a = geometry_mask([dict(type="Polygon", coordinates=[ring])], out_shape=(ny, nx), transform=tf, invert=True)[ok]
                masks[d["name"]] = masks.get(d["name"], False) | a
            self.pix = cell[ok], z[ok], masks; self.pix_rc = np.nonzero(ok)
            g = gpd.read_file(ROOT / "data/boundaries/circles.geojson").to_crs(3857); self.circ_names = list(g.circle); self.circ = np.full(int(ok.sum()), -1, "int16")   # revenue circle of each pixel
            for i, geom in enumerate(g.geometry): self.circ[geometry_mask([geom], out_shape=(ny, nx), transform=tf, invert=True)[ok]] = i
        c, z, masks = self.pix; cum = np.cumsum(rain); km2 = m["pixel_km2"]
        area = {k: [] for k in (*masks, "model_area")}; bad = {}; top = {}
        for t in range(T):
            p, b = self.student(rain, cum, t); p = np.maximum(p, 0); p = p * (p > self.TAU)
            wet = (p[c] > 0) & (p[c] + zmin[c] - z > 0.1)
            for k, a in masks.items():
                area[k].append(round(float((wet & a).sum() * km2), 1))
                if area[k][-1] > max(area[k][:-1], default=0): top[k] = p
            area["model_area"].append(round(float(wet.sum() * km2), 1))
            if t:
                for k in b: bad.setdefault(k, []).append(t)
        return dict(region=self.key, flooded_km2=area, size_km2={**{k: round(float(a.sum() * km2)) for k, a in masks.items()}, "model_area": round(len(c) * km2)},
                    worst={k: dict(peak=self.worst(top[k], a) if k in top else [], end=self.worst(p, a)) for k, a in masks.items()},
                    circles={k: dict(peak=self.circles(top[k], a) if k in top else [], end=self.circles(p, a)) for k, a in masks.items()}, out_of_range=bad, train_max_hour=m["train_max_hour"], train_max_total=m["train_max_total"])


REG = None
REG_LOCK = threading.Lock()  # held while an area loads and while a step is computed: requests wait for a switch, and the old area is free before the new one loads


def use(key, locked=False):
    """Load a region, dropping the previous one first (memory). locked=True: the caller already holds REG_LOCK."""
    global REG
    with contextlib.nullcontext() if locked else REG_LOCK:
        if REG is not None and REG.key == key: return REG
        REG = None; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        REG = Region(key); return REG


if __name__ == "__main__":
    if CHECK:
        use(ARGS[0] if ARGS and ARGS[0] in REGIONS else "sivasagar").check(); sys.exit(0)
    use("sivasagar")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(WEB), **k)

    def log_message(self, *a):
        pass

    def send(self, body, ctype, extra=()):
        self.send_response(200)
        self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store")
        for k, v in extra: self.send_header(k, v)
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path not in ("/api/meta", "/api/grid", "/api/grid2"): return super().do_GET()
        with REG_LOCK:
            if REG is None: body = None  # the last load failed
            else: body = dict(meta=REG.META, grid=REG.GRID, grid2=REG.GRID2)[self.path[5:]]
        if body is None: return self.send_error(503)
        if self.path == "/api/meta": return self.send(json.dumps(body).encode(), "application/json")
        self.send(body, "application/octet-stream", [("Content-Encoding", "gzip")])

    def do_POST(self):
        try:
            q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        except (KeyError, ValueError, TypeError):
            return self.send_error(400)
        if self.path == "/api/fine":
            try:
                with REG_LOCK:
                    if REG is None or q.get("region") != REG.key: return self.send_error(409)
                    if q.get("district") not in [d["name"] for d in REG.META["districts"]]: return self.send_error(400)
                    head, body = REG.fine(q["district"])
            except Exception:
                traceback.print_exc(); return self.send_error(503)
            return self.send(body, "application/octet-stream", [("Content-Encoding", "gzip"), ("X-Grid", json.dumps(head))])
        if self.path == "/api/region":
            if q.get("region") not in REGIONS: return self.send_error(400)
            try: use(q["region"])
            except Exception:
                traceback.print_exc(); return self.send_error(503)
            return self.send(json.dumps(dict(ok=True, region=q["region"])).encode(), "application/json")
        if self.path == "/api/run":  # whole 96 h scenario in one call (used by the assistant); leaves the asked area loaded
            try:
                rain = np.asarray(q["rain"], "float32")
                assert q["region"] in REGIONS and rain.shape == (T,) and np.isfinite(rain).all()
            except (KeyError, ValueError, AssertionError, TypeError): return self.send_error(400)
            rain = np.clip(rain, 0, 50); rain[0] = 0
            try:
                with REG_LOCK: out = use(q["region"], locked=True).run(rain)
            except Exception:
                traceback.print_exc(); return self.send_error(503)
            return self.send(json.dumps(out).encode(), "application/json")
        if self.path != "/api/step": return self.send_error(404)
        with REG_LOCK: code, body, extra = self.step(q)
        if code != 200: return self.send_error(code)
        self.send(body, "application/octet-stream", extra)

    def step(self, q):
        """One student step for the loaded area: status, body, extra headers. Call with REG_LOCK held."""
        R = REG
        if R is None: return 503, None, None  # the last load failed
        try:
            if q.get("region") and q["region"] != R.key: return 409, None, None  # page and server disagree on the region
            sid, t = q.get("storm"), int(q["hour"])
            assert 0 <= t < T
            if sid:
                depth, r = R.DATA[sid]; rain, cum = r.numpy(), R.CUM[sid]
            else:
                rain = np.zeros(T, "float32")
                given = np.asarray(q["rain"], "float32")[:T]
                rain[:len(given)] = np.clip(given, 0, 50)
                rain[0] = 0
                cum = np.cumsum(rain)
        except (KeyError, ValueError, AssertionError, TypeError):
            return 400, None, None
        t0 = time.perf_counter()
        p, bad = R.student(rain, cum, t)
        ms = (time.perf_counter() - t0) * 1000
        p = np.maximum(p, 0)
        body, stored = R.pack(p, p * (p > R.TAU))
        extra = [("X-Ms", f"{ms:.0f}"), ("X-Out-Of-Range", ", ".join(bad)), ("X-Stored", f"{stored:.0f}")]
        if sid:  # HEC-RAS for the same storm and hour
            teacher = depth[t].numpy(); tbody, tstored = R.pack(teacher, teacher)
            body += tbody; extra.append(("X-Stored-Teacher", f"{tstored:.0f}"))
        return 200, body, extra


if __name__ == "__main__":
    print(f"open http://localhost:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
