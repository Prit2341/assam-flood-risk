"""Score F2R (registered TASK.md 21 Nov 14:40): 1D water-surface rise at the XS nearest Bihubar vs inflow on the rising limb.
Rise = WS(t) - WS(t=0). Inflow at hour h = 20 + 6000*h/72 (h<=72). Writes results/onedtwod_f2r/f2r_scores.json."""
import json
from pathlib import Path
import numpy as np, geopandas as gpd, h5py
from shapely.geometry import Point

B = Path(__file__).resolve().parents[2] / 'digital_twin/sivasagar'
DST = B / 'hecras_c600_d4_grid_1d2d_f2r'; OUT = B / 'results/onedtwod_f2r'
cl = gpd.read_file(OUT / 'geometry.gpkg').set_index('name').geometry['centerline']
info = json.loads((OUT / 'build.json').read_text()); Lr = info['reach_m']
s_bih = cl.project(Point(678891, 2971461)); rs_bih = Lr - s_bih
P = 'Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Cross Sections/'
with h5py.File(DST / 'Sivasagar_2D.p01.hdf') as f:
    ws = f[P + 'Water Surface'][:]; q = f[P + 'Flow'][:]
    att = f[P + 'Cross Section Attributes'][:]
    names = [a['Station'].decode() if isinstance(a['Station'], bytes) else str(a['Station']) for a in att]
    va = f['Results/Unsteady/Summary/Volume Accounting'].attrs
    mass = {k: float(va[k]) for k in va.keys() if 'Error' in k}
rs = np.array([float(n) for n in names]); k = int(np.argmin(abs(rs - rs_bih)))
rise = ws[:, k] - ws[0, k]
res = dict(bihubar_rs=rs_bih, nearest_xs_rs=float(rs[k]), dist_m=float(abs(rs[k] - rs_bih)), mass=mass, rise_at_Q={}, max_rise=float(rise.max()), max_Q_at_xs=float(q[:, k].max()))
for tgt in (500, 1000, 2000, 3000, 4000, 6000):
    h = int(round(tgt / 6000 * 72)); res['rise_at_Q'][str(tgt)] = dict(hour=h, rise_m=float(rise[min(h, len(rise) - 1)]), Q_xs=float(q[min(h, len(q) - 1), k]))
(OUT / 'f2r_scores.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
