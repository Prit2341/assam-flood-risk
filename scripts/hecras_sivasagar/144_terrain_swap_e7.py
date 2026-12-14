"""E7 terrain-swap test (registered TASK.md 10 Dec 2026). Same mesh, roughness, rain, loss, outlet as frozen E7; ONLY the terrain changes.
Terrain recipe = 01_prep_domain.py: source DEM on the dem_mosaic grid -> Whitebox fill_depressions(fix_flats) -> clip to the
dem_filled window -> stream_mask cells lowered 4 m.
  python 144_terrain_swap_e7.py terrain <tag> <source_dem.tif>   # -> data/dem_burn_4m_<tag>.tif (+ equality check vs E7 for tag fabdem)
  python 144_terrain_swap_e7.py build <tag>                      # clone E7 project, swap Terrain.hdf
  python 144_terrain_swap_e7.py compile <tag>                    # 1 h run with HTab=-1 to rebuild tables, then patch E7 face roughness
  python 144_terrain_swap_e7.py run <tag> <hours>                # HTab=0 run, mass, post-run face n
  python 144_terrain_swap_e7.py score <tag>                      # 17/22 Jul CSI vs E7 (same mesh, same valid mask)
"""
import sys, os, json, time, shutil, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, h5py, rasterio
from rasterio.warp import reproject, Resampling
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ROOT = HERE.parents[1]; BASE = ROOT / 'digital_twin/sivasagar'; DATA = BASE / 'data'
SRC = Path(os.environ['SWAP_SRC']) if os.environ.get('SWAP_SRC') else BASE / 'hecras_c600_d4_grid_landcoverroughness_faces'; E7 = BASE / 'results/c600_d4_gridlandcoverroughness_faces_r30_0705_432h.p01.hdf'
NAME = 'Sivasagar_2D'; GEO = 'Geometry/2D Flow Areas/Sivasagar_Domain'; T0 = pd.Timestamp('2026-07-05 00:00')
mode, tag = sys.argv[1], sys.argv[2]
DST = BASE / f'hecras_c600_d4_e7_terrain_{tag}'; OUT = BASE / f'results/terrain_swap_{tag}'; OUT.mkdir(parents=True, exist_ok=True)
def mod(f, n):
    s = importlib.util.spec_from_file_location(n, HERE / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

if mode == 'terrain':
    from whitebox import WhiteboxTools
    srcdem = Path(sys.argv[3]); work = OUT / 'work'; work.mkdir(exist_ok=True)
    with rasterio.open(DATA / 'dem_mosaic.tif') as m: prof = m.profile.copy(); grid = m.read(1); mask = grid > -1000
    out = np.full(grid.shape, np.nan, 'float32')
    with rasterio.open(srcdem) as s:
        reproject(rasterio.band(s, 1), out, dst_transform=prof['transform'], dst_crs=prof['crs'], dst_nodata=np.nan,
                  resampling=Resampling.bilinear if s.crs != prof['crs'] or s.transform != prof['transform'] else Resampling.nearest)
    out = np.where(mask & np.isfinite(out), out, grid if tag == 'fabdem' else -9999).astype('float32')
    out[~mask] = grid[~mask]
    prof.update(dtype='float32')
    with rasterio.open(work / 'mosaic.tif', 'w', **prof) as o: o.write(out, 1)
    wbt = WhiteboxTools(); wbt.set_working_dir(str(work)); wbt.verbose = False
    wbt.fill_depressions('mosaic.tif', 'filled_full.tif', fix_flats=True)
    with rasterio.open(DATA / 'dem_filled.tif') as f: fprof = f.profile.copy(); ftr = f.transform; fshape = f.shape
    with rasterio.open(work / 'filled_full.tif') as r:
        c0, r0 = [int(round(v)) for v in ~r.transform * (ftr.c, ftr.f)]
        zc = r.read(1)[r0:r0 + fshape[0], c0:c0 + fshape[1]].astype('float32')
    stream = rasterio.open(DATA / 'stream_mask.tif').read(1) == 1
    zz = zc.copy(); zz[stream] -= 4
    fprof.update(dtype='float32', nodata=-9999)
    dst = DATA / f'dem_burn_4m_{tag}.tif'
    with rasterio.open(dst, 'w', **fprof) as o: o.write(zz, 1)
    ref = rasterio.open(DATA / 'dem_burn_4m.tif').read(1)
    ok = (ref > -1000) & (zz > -1000); d = zz[ok] - ref[ok]
    rep = dict(source=str(srcdem), out=str(dst), window=[r0, c0], diff_vs_E7_terrain=dict(mean=float(d.mean()), absmax=float(abs(d).max()),
               p05=float(np.percentile(d, 5)), p50=float(np.median(d)), p95=float(np.percentile(d, 95)), frac_identical=float((abs(d) < 1e-3).mean())))
    (OUT / 'terrain.json').write_text(json.dumps(rep, indent=2)); print(json.dumps(rep, indent=2))

elif mode == 'build':
    from ras_commander.terrain.RasTerrain import RasTerrain
    if DST.exists(): shutil.rmtree(DST)
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns('*.p01.hdf', '*.tmp.hdf', '*.b01', '*.bco01', '*.ic.o01', '*.x01', '*.log'))
    for f in (DST / 'Terrain').glob('*'): f.unlink()
    hdf = RasTerrain.create_terrain_from_rasters(input_rasters=[DATA / f'dem_burn_4m_{tag}.tif'], output_folder=DST / 'Terrain',
                                                 terrain_name='Terrain', units='Meters', hecras_version='7.0.1')
    time.sleep(1); os.utime(hdf); print('built', DST, sorted(p.name for p in (DST / 'Terrain').iterdir()))

elif mode in ('compile', 'run'):
    from hecras_io import set_simulation_window
    from ras_commander import init_ras_project, RasCmdr
    r86 = mod('86_build_landcover_roughness.py', 'r86'); pf = DST / f'{NAME}.p01'
    def compute(hours):
        set_simulation_window(pf, T0, T0 + pd.Timedelta(hours=hours)); ras = init_ras_project(str(DST), '7.0.1'); t = time.time()
        ok = RasCmdr.compute_plan('01', ras_object=ras, verify=True, dialog_watchdog=True); print('compute', hours, 'h ->', ok, round(time.time() - t), 's', flush=True); return ok
    if mode == 'compile':
        pf.write_text(pf.read_text().replace('Run HTab= 0', 'Run HTab= -1')); compute(1)
        with h5py.File(DST / f'{NAME}.g01.hdf', 'r+') as hdf:
            g = hdf[GEO]; real, internal, face_n, cell_n = r86.native_roughness(g)
            g['Faces Area Elevation Values'][:, 3] = r86.replaced_face_values(g, internal, face_n)
            c = g["Cells Center Manning's n"][:]; c[real] = cell_n; g["Cells Center Manning's n"][:] = c
            zmin = g['Cells Minimum Elevation'][:]
        with h5py.File(E7) as f: z7 = f[GEO]['Cells Minimum Elevation'][:]
        ok = np.isfinite(zmin) & np.isfinite(z7); dz = zmin[ok] - z7[ok]
        info = dict(face_n=dict(zip(*[a.tolist() for a in np.unique(np.round(face_n, 3), return_counts=True)])),
                    cell_zmin_diff_vs_E7=dict(mean=float(dz.mean()), absmax=float(abs(dz).max()), frac_identical=float((abs(dz) < 1e-3).mean())))
        (OUT / 'compile.json').write_text(json.dumps(info, indent=1)); print(json.dumps(info, indent=1))
    else:
        pf.write_text(pf.read_text().replace('Run HTab= -1', 'Run HTab= 0'))
        try: compute(int(sys.argv[3]))
        finally: pf.write_text(pf.read_text().replace('Run HTab= 0', 'Run HTab= -1'))
        with h5py.File(DST / f'{NAME}.p01.hdf') as f, h5py.File(E7) as e:
            va = dict(f['Results/Unsteady/Summary/Volume Accounting'].attrs)
            # per-face n = first table row of each face (table lengths differ when terrain differs, so compare per face, fixed 10 Dec)
            fn_ = lambda g: np.round(g['Faces Area Elevation Values'][:, 3][g['Faces Area Elevation Info'][:, 0]], 3)
            n, n7 = fn_(f[GEO]), fn_(e[GEO])
            info = dict(mass_error_percent=float(va.get('Error Percent', np.nan)), face_n_equal_E7=bool(np.array_equal(n, n7)))
        (OUT / 'run.json').write_text(json.dumps(info, indent=1)); print(json.dumps(info, indent=1))

elif mode == 'score':
    from rasterio.features import rasterize
    from pyproj import Transformer
    from shapely.geometry import Polygon
    score = mod('05_score.py', 'score'); TS = 'Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series'
    arms = dict(E7=E7, swap=DST / f'{NAME}.p01.hdf'); rows = []
    for scene in ['2026-07-17', '2026-07-22']:
        t_, when = score.SCENES[scene]; tif = next(score.GFM.glob(f'*{t_}*_flood.tif'))
        with rasterio.open(tif) as s_: obs, shape, tr, crs = s_.read(1).ravel(), s_.shape, s_.transform, s_.crs
        with rasterio.open(next(score.GFM.glob('*pre_2026-07-05*_flood.tif'))) as s_: pre = s_.read(1).ravel()
        z = score.raw_z(tif, 0); valid = (obs != 255) & (pre != 1) & np.isfinite(z); wet = {}
        for arm, path in arms.items():
            with h5py.File(path) as f:
                g = f[GEO]; ids = g['Cells FacePoint Indexes'][:]; real = np.flatnonzero((ids >= 0).sum(axis=1) >= 3)
                xy = g['FacePoints Coordinate'][:]; x, y = Transformer.from_crs(32646, crs, always_xy=True).transform(xy[:, 0], xy[:, 1]); xy = np.c_[x, y]
                own = rasterize([(Polygon(xy[ids[c][ids[c] >= 0]]), int(c)) for c in real], out_shape=shape, transform=tr, fill=-1, dtype='int32').ravel()
                times = score.hdf_times(f); i = int(np.argmin(abs(times - pd.Timestamp(when))))
                valid &= own >= 0; wet[arm] = f[f'{TS}/2D Flow Areas/Sivasagar_Domain/Water Surface'][i][np.maximum(own, 0)] - z > .1
        for arm, m in wet.items():
            h, mi, fa = [int(np.count_nonzero(v)) for v in [valid & (obs == 1) & m, valid & (obs == 1) & ~m, valid & (obs == 0) & m]]
            rows.append(dict(scene=scene, arm=arm, hits_km2=h * .0004, misses_km2=mi * .0004, false_alarms_km2=fa * .0004,
                             CSI=h / max(h + mi + fa, 1), area_ratio=(h + fa) / max(h + mi, 1)))
    df = pd.DataFrame(rows); df.to_csv(OUT / 'scores.csv', index=False); print(df.round(4).to_string(index=False))
    p = df.pivot(index='scene', columns='arm', values='CSI'); gain = p.swap - p.E7
    fa = df.pivot(index='scene', columns='arm', values='false_alarms_km2')
    checks = dict(mean_CSI_gain_001=bool(gain.mean() >= .01), neither_scene_loses_over001=bool((gain >= -.01).all()),
                  fa17_drop_15pct=bool(fa.loc['2026-07-17', 'swap'] <= .85 * fa.loc['2026-07-17', 'E7']))
    res = dict(tag=tag, CSI=p.to_dict(), gain=gain.to_dict(), checks=checks, PASS=all(checks.values()))
    (OUT / 'verdict.json').write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))
