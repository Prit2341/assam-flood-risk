"""F2R4 = F2R3 with the lateral weir starting 1,500 m below the head. F2R3 = F2R2 + 115 m end walls on every XS (TASK.md F2R3 REGISTRATION 8 Dec)."""
"""F2R2 (registered TASK.md 8 Dec 2026): F2R with the perimeter widened where the Dikhow left it, so the 1D reach runs to the real outlet.
F2R (registered TASK.md 21 Nov 14:40): F1 build with reach extended to 89 km, zero rain, ramp inflow into the 1D head. Derived from F1:
F1: 1D-2D teacher pilot (registered in TASK.md 19 Nov 2026 before build/results).

Lower Dikhow (last ~60 km to the Brahmaputra) as a 1D HEC-RAS reach inside a 300 m corridor cut out of the
frozen E7 2D area; both banks linked to the 2D area by lateral weirs; downstream 1D boundary = stage hydrograph
from CWC Neamatighat (019-UBDDIB) + constant offset; everything else identical to E7 (_faces).
Cross-sections are INFERRED: raw FABDEM across the corridor, channel of GRWL width carved to (min DEM in channel band
- IWAI 2015 observed Class-I max depth median). Not surveyed sections.
  python scripts/hecras_sivasagar/94_build_1d2d.py build      # copy, cut perimeter, remesh, add 1D, BCs
"""
import json, shutil, sys, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, rasterio, h5py
from shapely.geometry import LineString, Point, Polygon, MultiPolygon
from shapely.ops import substring

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ROOT = HERE.parents[1]; BASE = ROOT / 'digital_twin/sivasagar'; D = BASE / 'data'
SRC = BASE / 'hecras_c600_d4_grid_landcoverroughness_faces'
DST = BASE / 'hecras_c600_d4_grid_1d2d_f2r4'
OUT = BASE / 'results/onedtwod_f2r4'; OUT.mkdir(exist_ok=True)
NAME = 'Sivasagar_2D'; AREA = 'Sivasagar_Domain'
REACH_KM, HALF, XS_DX = 89.0, 300.0, 500.0     # reach length, corridor half-width, XS spacing (m)
SEEDS = True
WSTART = 1500.0   # F2R4: weir starts 1,500 m below the head (TASK.md F2R4 REGISTRATION)
import os; WEIR_STOP = float(os.environ.get('WEIR_STOP', '12000'))
BULGE = HALF + 500.0   # F2R2: perimeter widened around where the Dikhow centreline leaves the old perimeter
CELLMIN = None   # set by --f1b from the compiled F1 mesh
RIVER, REACH = 'Dikhow', 'Lower'
OFFSET = 84.12 - 84.42   # SWOT smoothed node 40 m from outlet (15 Aug 2026) minus Neamatighat HHS at that pass
CRLF = chr(10)
IGNORE = shutil.ignore_patterns('*.p01.hdf', '*.tmp.hdf', '*.b01', '*.bco01', '*.ic.o01', '*.x01', '*.log', '*.bak')


def f16(v): return f'{v:16.6f}'[:16].rjust(16)
def f8(v):
    s = f'{v:8.2f}'
    return s if len(s) <= 8 else f'{v:8.1f}'[:8]


def centerline():
    pts = pd.read_csv(BASE / 'results/routing_audit/dikhow_model_to_grwl.csv')[['x', 'y']].to_numpy()
    cand = gpd.read_file(BASE / 'results/landcover_roughness/outlet_alignment/candidate_alignment.gpkg', layer='lines')
    grwl = cand[cand.feature == 'GRWL candidate corridor'].geometry.iloc[0]
    p = gpd.read_file(BASE / 'results/landcover_roughness/outlet_alignment/candidate_alignment.gpkg', layer='points').set_index('feature').geometry
    join, cross = p['existing D8 upstream join'], p['GRWL mesh crossing']
    k = int(np.argmin(np.hypot(pts[:, 0] - join.x, pts[:, 1] - join.y)))
    trunk = LineString(pts[:k + 1])
    g = list(grwl.coords)
    if Point(g[0]).distance(join) > Point(g[-1]).distance(join): g = g[::-1]
    full = LineString(list(trunk.coords) + g)
    # extend 800 m past the mesh crossing (outside the perimeter) along last segment
    (x0, y0), (x1, y1) = full.coords[-2], full.coords[-1]; d = np.hypot(x1 - x0, y1 - y0)
    full = LineString(list(full.coords) + [(x1 + (x1 - x0) / d * 800, y1 + (y1 - y0) / d * 800)])
    L = full.length
    return substring(full, L - REACH_KM * 1000 - 800, L).simplify(5), cross


def main():
    from ras_commander import init_ras_project
    from ras_commander.geom import GeomMesh
    if DST.exists(): shutil.rmtree(DST)   # only ever this pilot's own folder
    shutil.copytree(SRC, DST, ignore=IGNORE)
    import hecras_io as hio, xarray as xr
    from ras_commander.RasUnsteady import RasUnsteady
    hio.set_simulation_window(DST / f'{NAME}.p01', pd.Timestamp('2026-07-05'), pd.Timestamp('2026-07-11'))   # F2R: 144 h ramp window
    e7 = xr.open_dataset(SRC / 'rain_grid.nc').load(); e7['APCP_surface'].values[:] = 0; e7.close(); (DST / 'rain_grid.nc').unlink(); e7.to_netcdf(DST / 'rain_grid.nc')   # zero rain
    RasUnsteady._update_precipitation_hdf(DST / f'{NAME}.u01.hdf', DST / 'rain_grid.nc', '.' + chr(92) + 'rain_grid.nc', 'Bilinear', 'APCP_surface')
    h_ = np.arange(145); QR = 20.0 + np.where(h_ <= 72, 6000.0 * h_ / 72, 6000.0 * (144 - h_) / 72).clip(0)
    ras = init_ras_project(str(DST), '7.0.1')
    gtxt, ghdf = DST / f'{NAME}.g01', DST / f'{NAME}.g01.hdf'
    cl, cross = centerline()
    with h5py.File(ghdf) as f: perim = Polygon(f[f'Geometry/2D Flow Areas/{AREA}/Perimeter'][:])
    perim_old = perim
    cl_main = substring(cl, 0, cl.project(cross))          # F2R2: centreline up to the real outlet crossing
    # F2R2: where the corridor (HALF) would touch the old perimeter upstream of the last 300 m, widen the perimeter
    # by BULGE around that stretch, clipped to the terrain/WorldCover extent (x >= 644,400 m) and kept 500 m off the Outlet_West BC.
    from shapely.geometry import box
    outlet_bc0 = LineString([(646510.24, 2982251.52), (645769.00, 2982995.13), (644948.06, 2982914.50), (644687.09, 2983160.50), (645356.04, 2984557.10), (646152.44, 2984705.66), (645495.11, 2985656.59)])
    body_cl = substring(cl_main, 0, cl_main.length - 300)
    pts_ = [body_cl.interpolate(d_) for d_ in np.arange(0, body_cl.length, 50.0)]
    close = [q for q in pts_ if q.distance(perim.exterior) < HALF + 150 or not perim.contains(q)]
    print('F2R2 centreline points within HALF+150 m of / outside the old perimeter:', len(close), flush=True)
    if close and False:   # bulge disabled: replaced by sliver removal below
        from shapely.geometry import MultiPoint
        bul = MultiPoint(close).buffer(BULGE).intersection(box(644400, 2880000, 760000, 3020000)).difference(outlet_bc0.buffer(500))
        perim = perim.union(bul)
        if isinstance(perim, MultiPolygon): perim = max(perim.geoms, key=lambda q: q.area)
        perim = Polygon(perim.exterior)
    assert body_cl.difference(perim).length < 1.0, 'centreline still leaves the perimeter'
    corridor = cl.simplify(400).buffer(HALF, cap_style=2, join_style=1).simplify(50)
    newp = perim.difference(corridor)
    # F2R2: drop 2D slivers narrower than ~900 m left between the corridor and the perimeter (mesh face errors otherwise)
    op_ = newp.buffer(-450, join_style=2).buffer(450, join_style=2).intersection(newp)
    if isinstance(op_, MultiPolygon): op_ = max(op_.geoms, key=lambda q: q.area)
    print('F2R2 sliver area removed km2', round((newp.area - op_.area) / 1e6, 2), flush=True)
    newp = Polygon(op_.exterior) if op_.geom_type == 'Polygon' else op_
    if isinstance(newp, MultiPolygon): newp = max(newp.geoms, key=lambda q: q.area)
    from shapely.geometry.polygon import orient
    ring = list(newp.exterior.coords)[:-1]; kept = [ring[0]]
    for q in ring[1:]:
        if np.hypot(q[0] - kept[-1][0], q[1] - kept[-1][1]) >= 300: kept.append(q)
    if np.hypot(kept[-1][0] - kept[0][0], kept[-1][1] - kept[0][1]) < 300: kept.pop()
    newp = orient(Polygon(kept), 1.0)                     # CCW like the original, segments >= 200 m
    assert newp.is_valid, 'thinned perimeter invalid'
    inside = cl_main   # F2R2: whole reach to the outlet crossing (F2R took the longest inside piece, 9 km short)
    gpd.GeoDataFrame(dict(name=['centerline', 'corridor', 'new_perimeter', 'old_perimeter']), geometry=[cl, corridor, newp, perim_old], crs=32646).to_file(OUT / 'geometry.gpkg')
    # 1) perimeter -> text, recompile, remesh (same 600 m generator as the frozen teacher)
    g = GeomMesh.generate.__wrapped__.__globals__
    t = gtxt.read_text().splitlines(); k = next(i for i, l in enumerate(t) if l.startswith('Storage Area Surface Line='))
    n_old = int(t[k].split('=')[1]); coords = list(newp.exterior.coords)
    t = t[:k] + [f'Storage Area Surface Line= {len(coords)}'] + [f16(x) + f16(y) for x, y in coords] + t[k + 1 + n_old:]
    gtxt.write_bytes((chr(13) + chr(10)).join(t).encode() + bytes([13, 10]))
    # keep the frozen E7 600 m cell centres, drop those within the corridor (+100 m); HEC-RAS builds cells at compile
    t = gtxt.read_text().splitlines(); k = next(i for i, l in enumerate(t) if l.startswith('Storage Area 2D Points='))
    n_pts = int(t[k].split('=')[1]); rows = t[k + 1:k + 1 + (n_pts + 1) // 2]
    xy = [(float(r[i:i + 16]), float(r[i + 16:i + 32])) for r in rows for i in (0, 32) if len(r) >= i + 32]
    assert len(xy) == n_pts, (len(xy), n_pts)
    zone = corridor.buffer(300); keep = [q for q in xy if not zone.contains(Point(q)) and newp.contains(Point(q))]
    cls = cl.simplify(150); seeds = []
    for d_ in np.arange(0, cls.length, 300.0):
        a, b = cls.interpolate(max(d_ - 20, 0)), cls.interpolate(min(d_ + 20, cls.length))
        vx, vy = b.x - a.x, b.y - a.y; nn = np.hypot(vx, vy); c_ = cls.interpolate(d_)
        for sg in (1, -1):
            q = (c_.x - vy / nn * sg * (HALF + 150), c_.y + vx / nn * sg * (HALF + 150))
            if newp.buffer(-100).contains(Point(q)) and corridor.distance(Point(q)) > 100: seeds.append(q)
    keep = keep + (seeds if SEEDS else [])
    # F2R2: fill cells where the perimeter changed (bulge) and the cut zone: 600 m grid + a row 200 m inside the new perimeter
    from scipy.spatial import cKDTree as _KD
    changed = newp.symmetric_difference(perim_old.difference(corridor)).buffer(1200).intersection(newp.buffer(-150))
    if not changed.is_empty and os.environ.get('FILL', '0') == '1':
        tr_ = _KD(np.array(keep)); fill = []
        x0_, y0_, x1_, y1_ = changed.bounds
        for gx in np.arange(x0_, x1_, 600.0):
            for gy in np.arange(y0_, y1_, 600.0):
                q = Point(gx, gy)
                if changed.contains(q) and corridor.distance(q) > 250 and tr_.query((gx, gy))[0] > 420: fill.append((gx, gy))
        ring_ = newp.exterior
        for d_ in np.arange(0, ring_.length, 300.0):
            a_, b_ = ring_.interpolate(d_ - 5), ring_.interpolate(d_ + 5); c_ = ring_.interpolate(d_)
            vx, vy = b_.x - a_.x, b_.y - a_.y; nn = np.hypot(vx, vy) or 1.0
            q = (c_.x - vy / nn * 200, c_.y + vx / nn * 200)   # CCW ring: left normal points inward
            if changed.buffer(600).contains(Point(q)) and newp.contains(Point(q)) and corridor.distance(Point(q)) > 150 and                min([np.hypot(q[0] - f[0], q[1] - f[1]) for f in fill] + [tr_.query(q)[0]]) > 250: fill.append(q)
        print('F2R2 fill seeds', len(fill), flush=True); keep = keep + fill
    import shapely
    for it in range(6):                                   # seed every piece of a cell split by the perimeter
        vor = shapely.voronoi_polygons(shapely.MultiPoint(keep), extend_to=newp.buffer(5000))
        cells = {i: v for v in vor.geoms for i in [None]}
        mp = shapely.MultiPoint(keep); add = []
        for v in vor.geoms:
            c = v.intersection(newp)
            if c.geom_type in ('MultiPolygon', 'GeometryCollection'):
                parts = sorted([g_ for g_ in getattr(c, 'geoms', []) if g_.geom_type == 'Polygon'], key=lambda q: -q.area)
                ctr = [q for q in keep if v.contains(Point(q))]
                for part in parts:
                    if not any(part.contains(Point(q)) for q in ctr) and part.area > 1:
                        pt = part.representative_point(); add.append((pt.x, pt.y))
        print('split-cell seeds added', it, len(add), flush=True)
        if not add: break
        keep = keep + add
    g_ = GeomMesh.generate.__wrapped__.__globals__; g_['_load_dlls'](None); ns = g_['_imports'](); import RasMapperLib as RML
    def net_mesh(seeds_):
        P = ns['PointMs'](); [P.Add(RML.PointM(x_, y_)) for x_, y_ in list(newp.exterior.coords)[:-1]]
        S_ = ns['PointMs'](); [S_.Add(RML.PointM(x_, y_)) for x_, y_ in seeds_]
        return g_['_compute_mesh'](ns['Polygon'](P), S_, None, 0.05, ns)
    for it in range(15):
        mesh = net_mesh(keep); bad = set()
        try:
            bi = mesh.BadIndexes; bad = {int(bi[i]) for i in range(bi.Count) if int(bi[i]) >= 0}
        except Exception: pass
        print('net mesh check', it, 'bad cells', len(bad), flush=True)
        if not bad: break
        bxy = [(float(mesh.Cell(i).Point.X), float(mesh.Cell(i).Point.Y)) for i in bad]
        keep = [q for q in keep if min(np.hypot(q[0] - bx, q[1] - by) for bx, by in bxy) > 1.0]
    vals = [f16(v) for q in keep for v in q]
    t = t[:k] + [f'Storage Area 2D Points= {len(keep)} '] + [''.join(vals[i:i + 4]) for i in range(0, len(vals), 4)] + t[k + 1 + (n_pts + 1) // 2:]
    gtxt.write_bytes((chr(13) + chr(10)).join(t).encode() + bytes([13, 10]))
    (DST / f'{NAME}.g01.hdf').unlink()
    print('cell centres kept', len(keep), 'of', n_pts, flush=True)
    # 2) 1D reach text: reach runs upstream -> downstream; RS = distance to downstream end
    reach = inside if inside.length > 1000 else cl
    reach = LineString(list(reach.coords))           # ends at the perimeter crossing
    Lr = reach.length
    with rasterio.open(D / 'dem_raw.tif') as r: dem, T = r.read(1).astype(float), r.transform; nod = r.nodata
    def z(x, y):
        rr, cc = rasterio.transform.rowcol(T, np.atleast_1d(x), np.atleast_1d(y)); v = dem[np.array(rr), np.array(cc)]
        return np.where(v == nod, np.nan, v)
    gw = pd.read_csv(D / 'grwl_segments_domain.csv')
    iw = pd.read_csv(ROOT / 'docs/research/2026-11-18/iwai_dikhu_200m_depths_2015.csv')
    depth = float(iw.loc[~iw.observed_reversed_min_max.fillna(False).astype(bool), 'observed_class_i_max_m'].median())
    width = float(np.clip(gw.width_mean.median(), 40, 120))
    def side(sign):
        out = []
        for d_ in np.arange(0, reach.length + 1, 100.0):
            a, b = reach.interpolate(max(d_ - 5, 0)), reach.interpolate(min(d_ + 5, reach.length))
            vx, vy = b.x - a.x, b.y - a.y; nn = np.hypot(vx, vy); c_ = reach.interpolate(d_)
            out.append((c_.x - vy / nn * sign * (HALF - 5), c_.y + vx / nn * sign * (HALF - 5)))
        return LineString(out)
    left_line, right_line = side(1), side(-1)
    nm0 = pd.read_csv(ROOT / 'docs/research/2026-11-18/cwc_primary_neamatighat_july2026_stage.csv')
    BED_DN = float(nm0.value_m.min() + OFFSET - depth); SLOPE = 0.122e-3   # IWAI NW-32 Table 6 lower-section gradient (m/m)
    lines = []
    stations = np.arange(0, Lr - 1, XS_DX).tolist() + [Lr - 1]
    xs_rs = []
    for s in stations:                                   # s from upstream
        p0, p1 = reach.interpolate(max(s - 5, 0)), reach.interpolate(min(s + 5, Lr))
        tx, ty = p1.x - p0.x, p1.y - p0.y; n = np.hypot(tx, ty); tx, ty = tx / n, ty / n
        nx, ny = -ty, tx                                  # left normal looking downstream
        c = reach.interpolate(s); off = np.arange(-(HALF - 5), HALF - 5 + 0.1, 10.0)   # left (+) to right (-)
        st = off[::-1]                                    # station 0 at left bank
        xs_x, xs_y = c.x + nx * st, c.y + ny * st
        e = z(xs_x, xs_y); e = np.where(np.isfinite(e), e, np.nanmedian(e))
        sta = (HALF - 5) - st
        mid = sta.max() / 2; ch = np.abs(sta - mid) <= width / 2
        bed = min(np.nanmin(e[ch]) - depth, BED_DN + SLOPE * (Lr - s))   # IWAI-slope profile from below Brahmaputra low stage
        e = np.where(ch, bed, e)
        sta = np.r_[0.0, sta + 1.0, sta[-1] + 2.0]; e = np.r_[115.0, e, 115.0]; ch = np.r_[False, ch, False]   # F2R3: 115 m end walls so property tables cover the stage range
        rs = round(Lr - s, 1); xs_rs.append(rs)
        nxt = stations[stations.index(s) + 1] - s if s != stations[-1] else 0
        lines.append(f'Type RM Length L Ch R = 1 ,{rs:<8},{nxt:.1f},{nxt:.1f},{nxt:.1f}')
        lines.append('XS GIS Cut Line=2')
        lines.append(f16(xs_x[0]) + f16(xs_y[0]) + f16(xs_x[-1]) + f16(xs_y[-1]))
        lines.append(f'#Sta/Elev= {len(sta)} ')
        vals = [f8(v) for pair in zip(sta, e) for v in pair]
        lines += [''.join(vals[i:i + 10]) for i in range(0, len(vals), 10)]
        bl, br = float(sta[ch].min()), float(sta[ch].max())   # banks on existing station points
        lines.append('#Mann= 3 , 0 , 0 ')
        lines.append(''.join(f8(v) for v in (0, .06, 0, bl, .035, 0, br, .06, 0)))
        lines.append(f'Bank Sta={bl:.2f},{br:.2f}')
        lines.append('Exp/Cntr=0.3,0.1'); lines.append('')
    # lateral weirs, one per bank, from just below the first XS to the last XS
    lw = []
    for pos, bank, rs_lw in ((0, left_line, round(Lr - WSTART - 1, 1)),):   # north-bank weir dropped: maps onto the outlet BC face (see TASK.md)
        bank = bank if Point(bank.coords[0]).distance(reach.interpolate(0)) < Point(bank.coords[-1]).distance(reach.interpolate(0)) else LineString(bank.coords[::-1])
        outlet_bc = LineString([(646510.24, 2982251.52), (645769.00, 2982995.13), (644948.06, 2982914.50), (644687.09, 2983160.50), (645356.04, 2984557.10), (646152.44, 2984705.66), (645495.11, 2985656.59)])
        dd = np.arange(WSTART + 1, 100 + (Lr - 4000), 50.0); near = [d_ for d_ in dd if bank.interpolate(d_).distance(outlet_bc) < 1500 or bank.interpolate(d_).distance(perim.exterior) < 700]
        end_ = min(near) - 100 if near else 100 + (Lr - 4000)
        end_ = min(end_, 100 + (Lr - WEIR_STOP))   # F2R: weir stops 12 km before the reach end (face overlap with Outlet_West BC at 4 km)
        bank = substring(bank, WSTART + 1, end_).simplify(5)          # weir length = reach length after the start offset minus 2.1 km (clear of outlet BC faces / last XS)
        nb = min(int(bank.length // 150) + 1, 400); ds = np.linspace(0, bank.length, nb)
        pts = [bank.interpolate(d) for d in ds]
        crest = np.array([np.nanmax(z([p.x + dx for dx in (-30, 0, 30)], [p.y + dy for dy in (-30, 0, 30)])) for p in pts])
        crest = np.where(np.isfinite(crest), crest, np.nanmedian(crest))
        with rasterio.open(next(p_ for p_ in (SRC / 'Terrain').glob('*.tif'))) as tr:
            zt = []
            for p in pts:
                n_ = reach.interpolate(reach.project(p)); ux, uy = p.x - n_.x, p.y - n_.y; nn = np.hypot(ux, uy) or 1.0
                smp = [(p.x + ux / nn * d_, p.y + uy / nn * d_) for d_ in (0, 20, 60, 120, 200, 300)]
                zt.append(np.nanmax([v[0] for v in tr.sample(smp)]))
            zt = np.array(zt, float)
        if CELLMIN is not None:                                                     # F1b: connected-cell minimum (HEC-RAS rule) instead of local max
            cxy, cmin = CELLMIN; from scipy.spatial import cKDTree
            out_pts = []
            for p in pts:
                n_ = reach.interpolate(reach.project(p)); ux, uy = p.x - n_.x, p.y - n_.y; nn = np.hypot(ux, uy) or 1.0
                out_pts.append((p.x + ux / nn * 80, p.y + uy / nn * 80))
            _, ci = cKDTree(cxy).query(out_pts, k=3)
            crest = np.maximum(crest, cmin[ci].max(axis=1) + 0.05)
        else:
            crest = np.maximum(crest, np.where(np.isfinite(zt), zt, crest) + 0.05)   # F1: never below the 2D model terrain
        stn = ds
        se = [f8(v) for pair in zip(stn, crest) for v in pair]
        cl_pts = list(bank.coords)
        lw += [f'Type RM Length L Ch R = 6 ,{rs_lw:<8},,,', 'Node Last Edited Time=Nov/19/2026 15:00:00',
               f'Lateral Weir Pos= {pos} ', f'Lateral Weir End=                ,                ,        ,{AREA}',
               'Lateral Weir Distance=1', 'Lateral Weir TW Multiple XS=0', 'Lateral Weir WD=10', 'Lateral Weir Coef=1',
               'LW OverFlow Method 2D=0', 'LW OverFlow Use Velocity Into 2D=0', 'Lateral Weir WSCriteria=-1 ',
               'Lateral Weir Flap Gates= 0 ', 'Lateral Weir Hagers EQN= 0 ,,,,,', 'Lateral Weir SS=0.05,0.05,',
               'Lateral Weir Type= 0 ', 'Lateral Weir Connection Pos and Dist= 0 ,', f'Lateral Weir SE= {len(stn)} ']
        lw += [''.join(se[i:i + 10]) for i in range(0, len(se), 10)]
        cc = [f16(v) for xy in cl_pts for v in xy]
        lw += [f'Lateral Weir Centerline= {len(cl_pts)} '] + [''.join(cc[i:i + 4]) for i in range(0, len(cc), 4)]
        lw += ['LW Div RC= 0 ,False,,', '']
    # insert lateral weirs right after the first XS block (they sit at RS Lr-1, just below XS RS Lr)
    blanks = [i_ for i_, l_ in enumerate(lines) if l_ == '']; first_end = blanks[int(WSTART // XS_DX)] + 1   # F2R4: after the XS at s=WSTART
    body = lines[:first_end] + lw + lines[first_end:]
    rxy = [f16(v) for xy in reach.coords for v in xy]
    head = [f'River Reach={RIVER:<16},{REACH:<16}', f'Reach XY= {len(reach.coords)} '] + [''.join(rxy[i:i + 4]) for i in range(0, len(rxy), 4)]
    mid_pt = reach.interpolate(0.5, normalized=True)
    head += [f'Rch Text X Y={mid_pt.x:.4f},{mid_pt.y:.4f}', 'Reverse River Text= 0 ', '']
    t = gtxt.read_text().splitlines()
    i = next(k for k, l in enumerate(t) if l.startswith('Viewing Rectangle')) + 1
    gtxt.write_bytes((chr(13) + chr(10)).join(t[:i] + [''] + head + body + t[i:]).encode() + bytes([13, 10]))
    # 3) flow file: upstream constant base flow, downstream stage hydrograph (hourly, IST->UTC) over the plan window
    up = DST / f'{NAME}.u01'; u = up.read_text().splitlines()
    nm = pd.read_csv(ROOT / 'docs/research/2026-11-18/cwc_primary_neamatighat_july2026_stage.csv', parse_dates=['datetime_ist'])
    nm['utc'] = nm.datetime_ist - pd.Timedelta(hours=5, minutes=30)
    s = nm.set_index('utc').value_m.resample('h').mean().interpolate()
    plan = (DST / f'{NAME}.p01').read_text()
    import re
    m = re.search(r'Simulation Date=(\w+),(\d+),(\w+),(\d+)', plan)
    t0 = pd.to_datetime(m.group(1) + ' ' + m.group(2)[:2] + ':' + m.group(2)[2:]); t1 = pd.to_datetime(m.group(3) + ' ' + m.group(4)[:2] + ':' + m.group(4)[2:])
    stage = (s.reindex(pd.date_range(t0, t1, freq='h')).interpolate().bfill().ffill() + OFFSET).to_numpy()
    rs_up, rs_dn = xs_rs[0], xs_rs[-1]
    bl = lambda rs: f'Boundary Location={RIVER:<16},{REACH:<16},{rs:<8},        ,                ,                ,                ,                                ,                                '
    vals = [f8(v) for v in stage]
    blk = [f'Initial Flow Loc={RIVER:<16},{REACH:<16},{rs_up},20',
           bl(rs_up), 'Interval=1HOUR', f'Flow Hydrograph= {len(vals)} '] + [''.join(f8(v) for v in QR[i:i + 10]) for i in range(0, len(vals), 10)] + [ 'Stage Hydrograph TW Check=0', 'DSS Path=', 'Use DSS=False',
           'Use Fixed Start Time=False', 'Fixed Start Date/Time=,', 'Is Critical Boundary=False', 'Critical Boundary Flow=',
           bl(rs_dn), 'Interval=1HOUR', f'Stage Hydrograph= {len(vals)} '] + [''.join(vals[i:i + 10]) for i in range(0, len(vals), 10)] + \
          ['DSS Path=', 'Use DSS=False', 'Use Fixed Start Time=False', 'Fixed Start Date/Time=,', 'Is Critical Boundary=False', 'Critical Boundary Flow=']
    j = next(k for k, l in enumerate(u) if l.startswith('Boundary Location='))
    up.write_bytes((chr(13) + chr(10)).join(u[:j] + blk + u[j:]).encode() + bytes([13, 10]))
    info = dict(reach_m=Lr, n_xs=len(stations), xs_dx=XS_DX, corridor_half_m=HALF, channel_width_m=width, carve_depth_m=depth, bed_downstream_m=BED_DN, bed_slope=SLOPE,
                stage_offset_m=OFFSET, stage_range=[float(stage.min()), float(stage.max())], window=[str(t0), str(t1)],
                weir_coef=1.0, new_perimeter_area_km2=newp.area / 1e6, old_perimeter_area_km2=perim_old.area / 1e6)
    (OUT / 'build.json').write_text(json.dumps(info, indent=2)); print(json.dumps(info, indent=2))


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[2] == '--f1b':
        with h5py.File(DST / f'{NAME}.g01.hdf') as f_:
            g_ = f_[f'Geometry/2D Flow Areas/{AREA}']; real_ = (g_['Cells FacePoint Indexes'][:] >= 0).sum(axis=1) >= 3
            CELLMIN = (g_['Cells Center Coordinate'][:][real_], g_['Cells Minimum Elevation'][:][real_])
        OUT = BASE / 'results/onedtwod_f1b'; OUT.mkdir(exist_ok=True)
        import shutil as _sh; F1_KEEP = BASE / 'results/onedtwod_f1/f1_project_g01_backup'; F1_KEEP.mkdir(exist_ok=True)
        for fn in ('Sivasagar_2D.g01', 'Sivasagar_2D.u01'): _sh.copy(DST / fn, F1_KEEP / fn)
        _sh.copy(DST / 'Sivasagar_2D.p01.hdf', BASE / 'results/onedtwod_f1/f1_full_432h.p01.hdf')
    main()
