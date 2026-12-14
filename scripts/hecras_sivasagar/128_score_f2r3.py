"""Score F2R (registered TASK.md 21 Nov 14:40): 1D water-surface rise at the XS nearest Bihubar vs inflow on the rising limb.
Rise = WS(t) - WS(t=0). Inflow at hour h = 20 + 6000*h/72 (h<=72). Writes results/onedtwod_f2r/f2r3_scores.json."""
import json
from pathlib import Path
import numpy as np, geopandas as gpd, h5py
from shapely.geometry import Point

B = Path(__file__).resolve().parents[2] / 'digital_twin/sivasagar'
DST = B / 'hecras_c600_d4_grid_1d2d_f2r3'; OUT = B / 'results/onedtwod_f2r3'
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
QIN = 20 + 6000 * np.arange(len(q)) / 72
rising = [h for h in range(1, min(73, len(q)))]
ratio = q[rising, k] / QIN[rising]
# routing lag: compare XS flow with inflow lagged by the best lag 0-12 h on the rising limb
best = min(range(0, 13), key=lambda L: np.nanmean(np.abs(q[[h for h in rising if h - L >= 0], k] / QIN[[h - L for h in rising if h - L >= 0]] - 1)))
lagged = q[[h for h in rising if h - best >= 0], k] / QIN[[h - best for h in rising if h - best >= 0]]
res['flow_check'] = dict(best_lag_h=best, max_abs_dev_lagged=float(np.max(np.abs(lagged[lagged == lagged][5:] - 1))) if len(lagged) > 5 else None,
                         ratio_at_Q={str(t): float(q[int(round(t / 6000 * 72)) , k] / QIN[int(round(t / 6000 * 72))]) for t in (500, 1000, 2000, 3000)},
                         any_negative_rising=bool((q[rising, k] < 0).any()))
m = res['mass'].get('Error Percent', 99)
r3 = max([res['rise_at_Q'][str(t)]['rise_m'] for t in (500, 1000, 2000, 3000)])
res['verdict'] = dict(rise_ge8_at_le3000=bool(r3 >= 8.0), mass_lt_0p1=bool(abs(m) < 0.1),
                      flow_within_10pct=bool(res['flow_check']['max_abs_dev_lagged'] is not None and res['flow_check']['max_abs_dev_lagged'] <= 0.10))
res['verdict']['PASS'] = all(res['verdict'].values())
# diagnostic only (never used to pass): 1D balance above Bihubar, and table-extrapolation warning count
with h5py.File(DST / 'Sivasagar_2D.p01.hdf') as f:
    ql = f[P + 'Flow Lateral'][:]
    msg = f['Results/Summary/Compute Messages (text)'][()][0].decode(errors='ignore')
i0 = int(np.argmax(rs)); up = rs >= rs[k]
res['diag_balance_above_bihubar'] = {str(h): dict(Q_head=float(q[h, i0]), Q_bihubar=float(q[h, k]), lateral_sum_up=float(ql[h, up].sum()))
                                     for h in (6, 12, 24, 36, 48, 72) if h < len(q)}
res['diag_extrapolation_warning_block'] = msg[msg.find('Extrapolated above'):msg.find('Extrapolated above') + 400] if 'Extrapolated above' in msg else 'none'
(OUT / 'f2r3_scores.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
