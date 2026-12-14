"""1 Jul 2024 independent check for a terrain-swap arm (registered rule: run only if gates a-e pass; CSI must not drop vs E7 0.2172).
Clones the frozen E7 2024 project (hecras_c600_d4_grid_landcoverroughness_2024), swaps in data/dem_burn_4m_<tag>.tif, re-patches the
WorldCover face n after compile, runs 15 Jun - 6 Jul 2024, scores with 87_validate_roughness_2024.extent (same scene, pre mask, raw FABDEM).
  python 151_check_2024.py build <tag> [hillcn] [loss=<mm/h>]   # hillcn: H1 SCS-CN AMC III net rain in the Dikhow/Desang hill basins (as 98, from 2024 gross IMERG)
  python 151_check_2024.py compile <tag>
  python 151_check_2024.py run <tag>
  python 151_check_2024.py score <tag>
"""
import sys, os, json, time, shutil, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, h5py
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ROOT = HERE.parents[1]; BASE = ROOT / 'digital_twin/sivasagar'; DATA = BASE / 'data'
SRC = BASE / 'hecras_c600_d4_grid_landcoverroughness_2024'; NAME = 'Sivasagar_2D'; GEO = 'Geometry/2D Flow Areas/Sivasagar_Domain'
START, END = pd.Timestamp('2024-06-15 00:00'), pd.Timestamp('2024-07-06 00:00')
E7_2024 = BASE / 'results/landcover_roughness/independent_2024/holdout_verdict.json'
LOSS = 2.6761007686
mode, tag = sys.argv[1], sys.argv[2]
DST = BASE / f'hecras_c600_d4_2024_terrain_{tag}'; OUT = BASE / f'results/check_2024_{tag}'; OUT.mkdir(parents=True, exist_ok=True)
def mod(f, n):
    s = importlib.util.spec_from_file_location(n, HERE / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

if mode == 'build':
    from ras_commander.terrain.RasTerrain import RasTerrain
    if DST.exists(): shutil.rmtree(DST)
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns('*.p01.hdf', '*.tmp.hdf', '*.b01', '*.bco01', '*.ic.o01', '*.x01', '*.log', '*.bak'))
    for f in (DST / 'Terrain').glob('*'): f.unlink()
    hdf = RasTerrain.create_terrain_from_rasters(input_rasters=[DATA / f'dem_burn_4m_{tag}.tif'], output_folder=DST / 'Terrain',
                                                 terrain_name='Terrain', units='Meters', hecras_version='7.0.1')
    time.sleep(1); os.utime(hdf)
    extra = sys.argv[3:]; LOSS_ARM = next((float(x.split('=')[1]) for x in extra if x.startswith('loss=')), None)
    info = dict(terrain=f'dem_burn_4m_{tag}.tif', hillcn='hillcn' in extra, loss=LOSS_ARM)
    if LOSS_ARM is not None:
        import xarray as xr
        from ras_commander.RasUnsteady import RasUnsteady
        with xr.open_dataset(DATA / 'imerg_2024_holdout/gross_imerg_2024_grid.nc') as g: G = g.load()['APCP_surface'].values
        rg = xr.open_dataset(DST / 'rain_grid.nc').load()
        assert np.allclose(np.maximum(G - LOSS, 0), rg['APCP_surface'].values, atol=1e-4), 'E7 2024 net rain is not gross - loss'
        rg['APCP_surface'].values[:] = np.maximum(G - LOSS_ARM, 0).astype('float32'); rg.close()
        (DST / 'rain_grid.nc').unlink(); rg.to_netcdf(DST / 'rain_grid.nc')
        RasUnsteady._update_precipitation_hdf(DST / f'{NAME}.u01.hdf', DST / 'rain_grid.nc', '.' + chr(92) + 'rain_grid.nc', 'Bilinear', 'APCP_surface')
        info.update(applied_mean_mm=float(np.maximum(G - LOSS_ARM, 0).sum(0).mean()), e7_applied_mean_mm=float(np.maximum(G - LOSS, 0).sum(0).mean()))
    if info['hillcn']:
        import xarray as xr, geopandas as gpd, shapely
        from scipy.spatial import cKDTree
        from ras_commander.RasUnsteady import RasUnsteady
        with xr.open_dataset(DATA / 'imerg_2024_holdout/gross_imerg_2024_grid.nc') as g: gross = g.load()
        rg = xr.open_dataset(DST / 'rain_grid.nc').load(); net = rg['APCP_surface'].values.copy()
        G = gross['APCP_surface'].values
        assert G.shape == net.shape and np.allclose(np.maximum(G - LOSS, 0), net, atol=1e-4), 'E7 2024 net rain is not gross - loss'
        x, y = np.meshgrid(rg.x.values, rg.y.values); pts = shapely.points(x, y)
        bas = gpd.read_file(ROOT / 'data/basin_delineation/sivasagar/basins_traced.gpkg', layer='basins').to_crs(32646)
        m = shapely.contains(shapely.union_all(bas[bas.gauge.isin(['Sivasagar', 'Nanglamoraghat'])].geometry.values), pts)
        s = np.load(DATA / 'gcn250_cells_sample.npz')
        with h5py.File(SRC / f'{NAME}.g01.hdf') as g: cc = g[f'{GEO}/Cells Center Coordinate'][:][s['i']]
        ok = np.isfinite(s['cn']) & (s['cn'] > 0)
        _, j = cKDTree(cc[ok]).query(np.c_[x[m], y[m]]); cn2 = s['cn'][ok][j]
        cn3 = 23 * cn2 / (10 + 0.13 * cn2); S = 25400 / cn3 - 254; Ia = 0.2 * S
        P = np.cumsum(G[:, m], axis=0); Q = np.where(P > Ia, (P - Ia) ** 2 / (P - Ia + S), 0.0)
        net[:, m] = np.diff(np.vstack([np.zeros((1, m.sum())), Q]), axis=0)
        rg['APCP_surface'].values[:] = net.astype('float32'); rg.close()
        (DST / 'rain_grid.nc').unlink(); rg.to_netcdf(DST / 'rain_grid.nc')
        RasUnsteady._update_precipitation_hdf(DST / f'{NAME}.u01.hdf', DST / 'rain_grid.nc', '.' + chr(92) + 'rain_grid.nc', 'Bilinear', 'APCP_surface')
        info.update(hill_pixels=int(m.sum()), hill_gross_mm=float(G[:, m].sum(0).mean()), hill_net_mm=float(net[:, m].sum(0).mean()),
                    lowland_net_mm=float(net[:, ~m].sum(0).mean()))
    (OUT / 'build.json').write_text(json.dumps(info, indent=1)); print('built', DST, json.dumps(info))

elif mode in ('compile', 'run'):
    from hecras_io import set_simulation_window
    from ras_commander import init_ras_project, RasCmdr
    r86 = mod('86_build_landcover_roughness.py', 'r86'); pf = DST / f'{NAME}.p01'
    def compute(end):
        set_simulation_window(pf, START, end); ras = init_ras_project(str(DST), '7.0.1'); t = time.time()
        ok = RasCmdr.compute_plan('01', ras_object=ras, verify=True, dialog_watchdog=True); print('compute ->', ok, round(time.time() - t), 's', flush=True); return ok
    if mode == 'compile':
        pf.write_text(pf.read_text().replace('Run HTab= 0', 'Run HTab= -1')); compute(START + pd.Timedelta(hours=1))
        with h5py.File(DST / f'{NAME}.g01.hdf', 'r+') as hdf:
            g = hdf[GEO]; real, internal, face_n, cell_n = r86.native_roughness(g)
            g['Faces Area Elevation Values'][:, 3] = r86.replaced_face_values(g, internal, face_n)
            c = g["Cells Center Manning's n"][:]; c[real] = cell_n; g["Cells Center Manning's n"][:] = c
        print('compiled + face n patched')
    else:
        pf.write_text(pf.read_text().replace('Run HTab= -1', 'Run HTab= 0'))
        try: compute(END)
        finally: pf.write_text(pf.read_text().replace('Run HTab= 0', 'Run HTab= -1'))

elif mode == 'score':
    v87 = mod('87_validate_roughness_2024.py', 'v87'); score = v87.score
    with h5py.File(DST / f'{NAME}.p01.hdf') as hdf:
        times = score.hdf_times(hdf); geometry = hdf[GEO]
        wse = hdf[f'{score.TS}/2D Flow Areas/{score.AREA}/Water Surface'][:]
        i = int(np.argmin(abs(times - v87.SCENE_TIME)))
        ext = v87.extent(wse[i], geometry)
        mass = float(hdf['Results/Unsteady/Summary/Volume Accounting'].attrs['Error Percent'])
    e7 = json.loads(E7_2024.read_text())['extent']
    res = dict(tag=tag, output_time=str(times[i]), hourly_outputs=len(times), mass_error_pct=mass, arm=ext, E7=e7,
               CSI_change=ext['CSI'] - e7['CSI'], CSI_not_lower_than_E7=bool(ext['CSI'] >= e7['CSI']))
    (OUT / 'verdict_2024.json').write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))
