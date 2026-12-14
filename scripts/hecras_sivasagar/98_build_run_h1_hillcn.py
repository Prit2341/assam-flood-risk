"""H1 (registered TASK.md 19 Nov 16:29): E7 with SCS-CN (GCN250 Average -> AMC III, Ia=0.2S) net rain inside the
Dikhow (Sivasagar gauge) and Desang (Nanglamoraghat) upstream basins; E7 constant loss 2.6761 mm/h elsewhere.
  python scripts/hecras_sivasagar/98_build_run_h1_hillcn.py build|run
"""
import sys, shutil, json, time
from pathlib import Path
import numpy as np, xarray as xr, geopandas as gpd, shapely, h5py
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[2]; B = ROOT / 'digital_twin/sivasagar'
SRC = B / 'hecras_c600_d4_grid_landcoverroughness_faces'; DST = B / 'hecras_c600_d4_grid_hillcn_h1'; OUT = B / 'results/hillcn_h1'
LOSS = 2.6761007686
if sys.argv[1] == 'build':
    if DST.exists(): shutil.rmtree(DST)
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns('*.p01.hdf', '*.tmp.hdf', '*.b01', '*.bco01', '*.ic.o01', '*.x01', '*.log', '*.bak'))
    OUT.mkdir(exist_ok=True)
    gross = xr.open_dataset(B / 'hecras_c600_d4_grid_imerg/rain_grid.nc')['APCP_surface'] / 0.3
    e7 = xr.open_dataset(SRC / 'rain_grid.nc'); net = e7['APCP_surface'].values.copy()
    assert np.allclose(np.maximum(gross.values - LOSS, 0), net, atol=1e-4)
    x, y = np.meshgrid(e7.x.values, e7.y.values); pts = shapely.points(x, y)
    bas = gpd.read_file(B.parents[1] / 'data/basin_delineation/sivasagar/basins_traced.gpkg', layer='basins').to_crs(32646)
    hill = shapely.union_all(bas[bas.gauge.isin(['Sivasagar', 'Nanglamoraghat'])].geometry.values)
    m = shapely.contains(hill, pts)
    s = np.load(B / 'data/gcn250_cells_sample.npz')
    with h5py.File(SRC / 'Sivasagar_2D.g01.hdf') as g: cc = g['Geometry/2D Flow Areas/Sivasagar_Domain/Cells Center Coordinate'][:][s['i']]
    ok = np.isfinite(s['cn']) & (s['cn'] > 0)
    _, j = cKDTree(cc[ok]).query(np.c_[x[m], y[m]]); cn2 = s['cn'][ok][j]
    cn3 = 23 * cn2 / (10 + 0.13 * cn2); S = 25400 / cn3 - 254; Ia = 0.2 * S
    P = np.cumsum(gross.values[:, m], axis=0)
    Q = np.where(P > Ia, (P - Ia) ** 2 / (P - Ia + S), 0.0)
    net[:, m] = np.diff(np.vstack([np.zeros((1, m.sum())), Q]), axis=0)
    e7['APCP_surface'].values[:] = net.astype('float32'); e7.load(); e7.close()
    (DST / 'rain_grid.nc').unlink(); e7.to_netcdf(DST / 'rain_grid.nc')
    from ras_commander.RasUnsteady import RasUnsteady  # as in 85_build_intensity_loss.py: HEC-RAS reads precip from u01.hdf
    RasUnsteady._update_precipitation_hdf(DST / 'Sivasagar_2D.u01.hdf', DST / 'rain_grid.nc', '.' + chr(92) + 'rain_grid.nc', 'Bilinear', 'APCP_surface')
    info = dict(hill_pixels=int(m.sum()), cn2_median=float(np.median(cn2)), cn3_median=float(np.median(cn3)),
                hill_gross_mm=float(gross.values[:, m].sum(0).mean()), hill_net_e7_mm=float(np.maximum(gross.values[:, m] - LOSS, 0).sum(0).mean()),
                hill_net_h1_mm=float(net[:, m].sum(0).mean()), lowland_net_mm=float(net[:, ~m].sum(0).mean()))
    print(json.dumps(info, indent=1)); (OUT / 'build.json').write_text(json.dumps(info, indent=1))
else:
    from ras_commander import init_ras_project, RasCmdr
    ras = init_ras_project(str(DST), '7.0.1'); t = time.time()
    ok = RasCmdr.compute_plan('01', ras_object=ras, verify=True, dialog_watchdog=True)
    with h5py.File(DST / 'Sivasagar_2D.p01.hdf') as f:
        va = f['Results/Unsteady/Summary/Volume Accounting'].attrs
        n = np.unique(np.round(f['Geometry/2D Flow Areas/Sivasagar_Domain/Faces Area Elevation Values'][:, 3], 3))
        print('ok', ok, round(time.time() - t), 's mass%', va['Error Percent'], 'precip excess mm', va['Precipitation Excess (mm)'], 'face n', n[:8])
