"""Observation noise floor for the 17/22 Jul 2026 scenes (registered TASK.md 16 Dec 2026, before any map was made). Evaluation only.
M2 = own Sentinel-1 VV map from the same passes GFM used, split-based Otsu (Chini et al. 2017 IEEE TGRS; Otsu 1979).
  python 152_noise_floor.py pull     # GEE: VV linear mean at 20 m UTM 46N -> results/noise_floor/vv_<scene>_utm20.tif
  python 152_noise_floor.py score    # M2 on the GFM grid, CSI(M2 vs GFM), CSI(E7 vs M2), +/-1 dB sensitivity
"""
import sys, os, json, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, h5py, rasterio
from rasterio.warp import reproject, Resampling
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; BASE = ROOT / 'digital_twin/sivasagar'; DATA = BASE / 'data'
OUT = BASE / 'results/noise_floor'; OUT.mkdir(parents=True, exist_ok=True)
E7 = BASE / 'results/c600_d4_gridlandcoverroughness_faces_r30_0705_432h.p01.hdf'; GEO = 'Geometry/2D Flow Areas/Sivasagar_Domain'
TS = 'Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series'
WIN = {'2026-07-17': ('2026-07-17T18:00:00', '2026-07-18T06:00:00'), '2026-07-22': ('2026-07-22T06:00:00', '2026-07-22T18:00:00')}
def mod(f, n):
    s = importlib.util.spec_from_file_location(n, HERE / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
mode = sys.argv[1]
SPLIT = sys.argv[2] if len(sys.argv) > 2 else 'chini'   # 'otsu_split' reproduces the v1 run

if mode == 'pull':
    import ee, requests, geopandas as gpd
    from rasterio.merge import merge
    sys.path.insert(0, str(ROOT / 'scripts')); from pull_era5_gee_longrecord import PROJECT_ID
    ee.Initialize(project=PROJECT_ID)
    score = mod('05_score.py', 'score')
    PULL = {**WIN, '2026-07-05': ('2026-07-05T18:00:00', '2026-07-06T06:00:00')}  # 05 Jul = same-track (orbit 4) reference for 17 Jul
    for scene, (a, b) in [(k, v) for k, v in PULL.items() if len(sys.argv) < 3 or k in sys.argv[2:]]:
        tif = next(score.GFM.glob(f'*{score.SCENES[scene][0]}*_flood.tif'))
        with rasterio.open(tif) as g:
            from rasterio.warp import transform_bounds
            bb = transform_bounds(g.crs, 'EPSG:32646', *g.bounds); bb = [bb[0] - 500, bb[1] - 500, bb[2] + 500, bb[3] + 500]
        col = ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(ee.Geometry.Rectangle(bb, 'EPSG:32646', False)).filterDate(a, b) \
            .filter(ee.Filter.eq('instrumentMode', 'IW')).filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
        ids = col.aggregate_array('system:index').getInfo(); print(scene, 'S1 images:', ids, flush=True)
        proj = col.first().select('VV').projection()
        lin = col.select('VV').map(lambda i: ee.Image(10).pow(i.divide(10))).mosaic().setDefaultProjection(proj) \
            .reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject('EPSG:32646', None, 20).float()
        nx = ny = 4; xs = np.linspace(bb[0], bb[2], nx + 1); ys = np.linspace(bb[1], bb[3], ny + 1); parts = []
        for ix in range(nx):
            for iy in range(ny):
                reg = ee.Geometry.Rectangle([float(xs[ix]), float(ys[iy]), float(xs[ix + 1]), float(ys[iy + 1])], 'EPSG:32646', False)
                rr = requests.get(lin.getDownloadURL(dict(region=reg, scale=20, crs='EPSG:32646', format='GEO_TIFF')), timeout=600)
                if rr.status_code != 200: raise SystemExit(f'tile fail {ix}{iy}: {rr.text[:300]}')
                fn = OUT / f'_t_{scene}_{ix}{iy}.tif'; fn.write_bytes(rr.content); parts.append(fn)
        srcs = [rasterio.open(f) for f in parts]; arr, tr = merge(srcs, nodata=np.nan)
        meta = srcs[0].meta.copy(); meta.update(height=arr.shape[1], width=arr.shape[2], transform=tr, count=1, nodata=np.nan, dtype='float32')
        with rasterio.open(OUT / f'vv_{scene}_utm20.tif', 'w', **meta) as d: d.write(arr[:1].astype('float32'))
        [s.close() for s in srcs]; [os.remove(f) for f in parts]
        (OUT / f'vv_{scene}_ids.json').write_text(json.dumps(ids)); print(scene, 'saved', arr.shape, flush=True)

elif mode == 'score':
    from scipy.ndimage import uniform_filter
    from sklearn.mixture import GaussianMixture
    OUT = OUT / SPLIT; OUT.mkdir(exist_ok=True); SRC = OUT.parent
    from rasterio.features import rasterize
    from pyproj import Transformer
    from shapely.geometry import Polygon
    score = mod('05_score.py', 'score')
    def otsu(x, bins=512):
        h, e = np.histogram(x, bins=bins); c = (e[:-1] + e[1:]) / 2; w = np.cumsum(h); w2 = w[-1] - w
        m = np.cumsum(h * c); mu1 = m / np.maximum(w, 1); mu2 = (m[-1] - m) / np.maximum(w2, 1)
        k = np.argmax(w * w2 * (mu1 - mu2) ** 2); return float(c[k])
    def ashman(a, b): return np.sqrt(2) * abs(a.mean() - b.mean()) / np.sqrt(a.var() + b.var() + 1e-12)
    rows, rep = [], {}
    for scene in WIN:
        tif = next(score.GFM.glob(f'*{score.SCENES[scene][0]}*_flood.tif')); when = score.SCENES[scene][1]
        with rasterio.open(tif) as g: obs2 = g.read(1); shape, tr, crs = g.shape, g.transform, g.crs
        obs = obs2.ravel()
        with rasterio.open(next(score.GFM.glob('*pre_2026-07-05*_flood.tif'))) as s_: pre = s_.read(1).ravel()
        lin = np.full(shape, np.nan, 'float32')
        with rasterio.open(SRC / f'vv_{scene}_utm20.tif') as s:
            reproject(rasterio.band(s, 1), lin, dst_transform=tr, dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.bilinear)
        fin = np.isfinite(lin); l0 = np.where(fin, lin, 0)
        box = uniform_filter(l0, 3) / np.maximum(uniform_filter(fin.astype('float32'), 3), 1e-6)
        vv = np.where(fin & (box > 0), 10 * np.log10(np.maximum(box, 1e-10)), np.nan).ravel()
        z = score.raw_z(tif, 0)
        with h5py.File(E7) as f:
            g = f[GEO]; ids = g['Cells FacePoint Indexes'][:]; real = np.flatnonzero((ids >= 0).sum(axis=1) >= 3)
            xy = g['FacePoints Coordinate'][:]; x, y = Transformer.from_crs(32646, crs, always_xy=True).transform(xy[:, 0], xy[:, 1]); xy = np.c_[x, y]
            own = rasterize([(Polygon(xy[ids[c][ids[c] >= 0]]), int(c)) for c in real], out_shape=shape, transform=tr, fill=-1, dtype='int32').ravel()
            times = score.hdf_times(f); i = int(np.argmin(abs(times - pd.Timestamp(when))))
            e7 = f[f'{TS}/2D Flow Areas/Sivasagar_Domain/Water Surface'][i][np.maximum(own, 0)] - z > .1
        # frozen scorer valid mask, plus finite VV (reported)
        valid0 = (obs != 255) & (pre != 1) & np.isfinite(z) & (own >= 0)
        valid = valid0 & np.isfinite(vv)
        # split-based Otsu on 200x200 px tiles
        V = np.where(valid, vv, np.nan).reshape(shape); sel = []; nt = 0
        for r0 in range(0, shape[0], 200):
            for c0 in range(0, shape[1], 200):
                t = V[r0:r0 + 200, c0:c0 + 200].ravel(); t = t[np.isfinite(t)]
                if t.size < 4000: continue
                nt += 1
                if SPLIT == 'otsu_split':  # v1 (bug: Ashman D on the two halves of an Otsu split is > 2 even for one Gaussian)
                    th = otsu(t); a, b = t[t < th], t[t >= th]
                    if min(a.size, b.size) >= .10 * t.size and ashman(a, b) > 2: sel.append(t)
                else:  # v2 = Chini et al. 2017: Ashman D on a fitted 2-Gaussian mixture, smaller component weight >= 0.1
                    gm = GaussianMixture(2, random_state=0).fit(t[::4, None]); mu = gm.means_.ravel(); sd = np.sqrt(gm.covariances_.ravel())
                    D = np.sqrt(2) * abs(mu[0] - mu[1]) / np.sqrt(sd[0] ** 2 + sd[1] ** 2)
                    if D > 2 and gm.weights_.min() >= .10: sel.append(t)
        pool = np.concatenate(sel) if sel else vv[valid]; T = otsu(pool)
        rep[scene] = dict(s1_ids=json.loads((SRC / f'vv_{scene}_ids.json').read_text()), tiles_scored=nt, tiles_qualified=len(sel),
                          fallback=not sel, threshold_dB=round(T, 2), valid_km2_scorer=round(valid0.sum() * .0004, 1),
                          valid_km2_with_vv=round(valid.sum() * .0004, 1))
        def csi(m, ref):
            h, mi, fa = [int(np.count_nonzero(v)) for v in [valid & ref & m, valid & ref & ~m, valid & ~ref & m]]
            return dict(hits_km2=h * .0004, misses_km2=mi * .0004, false_alarms_km2=fa * .0004, CSI=h / max(h + mi + fa, 1),
                        area_ratio=(h + fa) / max(h + mi, 1))
        g_ = obs == 1
        for dT in (0.0, -1.0, 1.0):
            m2 = np.nan_to_num(vv, nan=99) < T + dT
            rows.append(dict(scene=scene, compare='M2 vs GFM', thr_shift_dB=dT, **csi(m2, g_)))
            rows.append(dict(scene=scene, compare='E7 vs M2', thr_shift_dB=dT, **csi(e7, m2)))
        rows.append(dict(scene=scene, compare='E7 vs GFM (same mask)', thr_shift_dB=np.nan, **csi(e7, g_)))
        m2 = np.nan_to_num(vv, nan=99) < T
        # where do E7's false alarms sit in the raw radar? (median VV dB)
        fa_px = valid & e7 & ~g_; tn_px = valid & ~e7 & ~g_; hit_px = valid & e7 & g_
        rep[scene].update(median_VV_dB=dict(E7_false_alarm=float(np.nanmedian(vv[fa_px])), true_negative=float(np.nanmedian(vv[tn_px])),
                                            hits=float(np.nanmedian(vv[hit_px]))),
                          E7_false_alarm_km2_M2_wet=round(float((fa_px & m2).sum() * .0004), 1))
        prof = dict(driver='GTiff', height=shape[0], width=shape[1], count=1, dtype='uint8', crs=crs, transform=tr, nodata=255, compress='deflate')
        with rasterio.open(OUT / f'm2_{scene}.tif', 'w', **prof) as d: d.write(np.where(valid, m2, 255).reshape(shape).astype('uint8'), 1)
    df = pd.DataFrame(rows); df.to_csv(OUT / 'scores.csv', index=False); print(df.round(4).to_string(index=False))
    (OUT / 'report.json').write_text(json.dumps(rep, indent=2)); print(json.dumps(rep, indent=2))

elif mode == 'change':  # registered 16 Dec (post-hoc, evaluation only): is the M2-only area new water or persistent dark land?
    from scipy.ndimage import uniform_filter
    score = mod('05_score.py', 'score'); D = OUT / 'chini'
    tif = next(score.GFM.glob(f"*{score.SCENES['2026-07-17'][0]}*_flood.tif"))
    with rasterio.open(tif) as g: obs = g.read(1); shape, tr, crs = g.shape, g.transform, g.crs
    def vvdb(scene):
        lin = np.full(shape, np.nan, 'float32')
        with rasterio.open(OUT / f'vv_{scene}_utm20.tif') as s:
            reproject(rasterio.band(s, 1), lin, dst_transform=tr, dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.bilinear)
        fin = np.isfinite(lin); l0 = np.where(fin, lin, 0)
        box = uniform_filter(l0, 3) / np.maximum(uniform_filter(fin.astype('float32'), 3), 1e-6)
        return np.where(fin & (box > 0), 10 * np.log10(np.maximum(box, 1e-10)), np.nan)
    d = vvdb('2026-07-17') - vvdb('2026-07-05')
    m2 = rasterio.open(D / 'm2_2026-07-17.tif').read(1); valid = m2 != 255
    sets = dict(M2_only=valid & (m2 == 1) & (obs == 0), both_wet=valid & (m2 == 1) & (obs == 1), both_dry=valid & (m2 == 0) & (obs == 0))
    rep = {}
    for k, m in sets.items():
        x = d[m]; x = x[np.isfinite(x)]
        rep[k] = dict(km2=round(m.sum() * .0004, 1), median_dVV_dB=round(float(np.median(x)), 2),
                      share_dVV_le_minus3=round(float((x <= -3).mean()), 3))
    s = rep['M2_only']['share_dVV_le_minus3']
    rep['verdict'] = 'persistent dark land: claim dropped' if s < .5 else 'new water: noise-floor reading stands'
    (D / 'change_check.json').write_text(json.dumps(rep, indent=2)); print(json.dumps(rep, indent=2))
