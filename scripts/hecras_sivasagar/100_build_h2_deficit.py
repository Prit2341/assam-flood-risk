"""H2 (registered TASK.md 19 Nov 17:40): E7 with a deficit-and-constant loss (HEC-HMS method; soil deficit
recovers between storms) inside the Dikhow (Sivasagar gauge) and Desang (Nanglamoraghat) hill basins; E7
constant loss 2.6761 mm/h elsewhere. Two pre-registered rates bracket TR-55 HSG C minimum infiltration
(0.05-0.15 in/h): fc = 1.27 and 2.54 mm/h. Max deficit = SCS S from GCN250 CN (AMC II); initial deficit 0.
Hourly per pixel: rain fills the deficit first; once the deficit is 0, loss = fc and the rest is runoff;
in dry hours (rain 0) the deficit recovers by fc, capped at the max deficit.
  python scripts/hecras_sivasagar/100_build_h2_deficit.py      # builds both projects, no run
"""
import shutil, json
from pathlib import Path
import numpy as np, xarray as xr, geopandas as gpd, shapely, h5py
from scipy.spatial import cKDTree
from ras_commander.RasUnsteady import RasUnsteady
ROOT = Path(__file__).resolve().parents[2]; B = ROOT / 'digital_twin/sivasagar'
SRC = B / 'hecras_c600_d4_grid_landcoverroughness_faces'; LOSS = 2.6761007686
gross = xr.open_dataset(B / 'hecras_c600_d4_grid_imerg/rain_grid.nc')['APCP_surface'].values / 0.3
with xr.open_dataset(SRC / 'rain_grid.nc') as e: base = e.load()
x, y = np.meshgrid(base.x.values, base.y.values); pts = shapely.points(x, y)
bas = gpd.read_file(ROOT / 'data/basin_delineation/sivasagar/basins_traced.gpkg', layer='basins').to_crs(32646)
m = shapely.contains(shapely.union_all(bas[bas.gauge.isin(['Sivasagar', 'Nanglamoraghat'])].geometry.values), pts)
s = np.load(B / 'data/gcn250_cells_sample.npz'); ok = np.isfinite(s['cn']) & (s['cn'] > 0)
with h5py.File(SRC / 'Sivasagar_2D.g01.hdf') as g: cc = g['Geometry/2D Flow Areas/Sivasagar_Domain/Cells Center Coordinate'][:][s['i']]
_, j = cKDTree(cc[ok]).query(np.c_[x[m], y[m]]); dmax = 25400 / s['cn'][ok][j] - 254
P = gross[:, m]
for fc in (1.27, 2.54):
    D = np.zeros(P.shape[1]); Q = np.zeros_like(P)
    for t in range(P.shape[0]):
        p = P[t]; fill = np.minimum(p, D); D -= fill; r = p - fill
        Q[t] = np.where(D <= 0, np.maximum(r - fc, 0), 0)
        D = np.where(p <= 0, np.minimum(D + fc, dmax), D)
    net = np.maximum(gross - LOSS, 0); net[:, m] = Q
    assert np.allclose(np.maximum(gross - LOSS, 0)[:, ~m], base['APCP_surface'].values[:, ~m], atol=1e-4)
    tag = f'h2_fc{int(round(fc * 100)):03d}'; DST = B / f'hecras_c600_d4_grid_{tag}'; OUT = B / f'results/{tag}'
    if DST.exists(): shutil.rmtree(DST)
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns('*.p01.hdf', '*.tmp.hdf', '*.b01', '*.bco01', '*.ic.o01', '*.x01', '*.log', '*.bak', 'rain_grid.nc'))
    ds = base.copy(deep=True); ds['APCP_surface'].values[:] = net.astype('float32'); ds.to_netcdf(DST / 'rain_grid.nc')
    RasUnsteady._update_precipitation_hdf(DST / 'Sivasagar_2D.u01.hdf', DST / 'rain_grid.nc', '.' + chr(92) + 'rain_grid.nc', 'Bilinear', 'APCP_surface')
    with h5py.File(DST / 'Sivasagar_2D.u01.hdf') as u: usum = float(u['Event Conditions/Meteorology/Precipitation/Imported Raster Data/Values'][()].sum())
    OUT.mkdir(exist_ok=True)
    info = dict(fc_mm_h=fc, hill_pixels=int(m.sum()), dmax_median_mm=float(np.median(dmax)), hill_gross_mm=float(P.sum(0).mean()),
                hill_net_e7_mm=float(np.maximum(P - LOSS, 0).sum(0).mean()), hill_net_h2_mm=float(Q.sum(0).mean()),
                hill_net_before_jul18_mm=float(Q[:312].sum(0).mean()), hill_net_jul18_20_mm=float(Q[312:363].sum(0).mean()), u01_precip_sum=usum)
    print(tag, json.dumps(info)); (OUT / 'build.json').write_text(json.dumps(info, indent=1))
