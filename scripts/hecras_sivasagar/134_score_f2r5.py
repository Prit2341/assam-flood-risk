"""Score F2R (registered TASK.md 21 Nov 14:40): 1D water-surface rise at the XS nearest Bihubar vs inflow on the rising limb.
Rise = WS(t) - WS(t=0). Inflow at hour h = 20 + 6000*h/72 (h<=72). Writes results/onedtwod_f2r/f2r5_scores.json."""
import json
from pathlib import Path
import numpy as np, geopandas as gpd, h5py
from shapely.geometry import Point

B = Path(__file__).resolve().parents[2] / 'digital_twin/sivasagar'
DST = B / 'hecras_c600_d4_grid_1d2d_f2r5'; OUT = B / 'results/onedtwod_f2r5'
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
# F2R4 (c), conservation form (TASK.md F2R4 REGISTRATION): rising limb 0-72 h, head..Bihubar control volume
import re as _re
def _xs_geom(gfile):
    t = gfile.read_text().splitlines(); out = {}; i = 0
    while i < len(t):
        mm = _re.match(r"Type RM Length L Ch R = 1 ,\s*([\d.]+)", t[i])
        if mm:
            r_ = float(mm.group(1)); j = i
            while not t[j].startswith("#Sta/Elev="): j += 1
            n_ = int(t[j].split("=")[1]); v_ = []; kk = j + 1
            while len(v_) < 2 * n_:
                row = t[kk]; v_ += [float(row[p_:p_ + 8]) for p_ in range(0, len(row), 8) if row[p_:p_ + 8].strip()]; kk += 1
            out[r_] = np.array(v_[:2 * n_]).reshape(-1, 2); i = kk
        i += 1
    return out
def _area(se, wl):
    x, z = se[:, 0], se[:, 1]; d = np.clip(wl - z, 0, None)
    # wetted area with linear interpolation of partially wet segments
    A = 0.0
    for a in range(len(x) - 1):
        d0, d1, dx = wl - z[a], wl - z[a + 1], x[a + 1] - x[a]
        if d0 <= 0 and d1 <= 0: continue
        if d0 > 0 and d1 > 0: A += 0.5 * (d0 + d1) * dx
        else: A += 0.5 * max(d0, d1) * dx * max(d0, d1) / (abs(d0) + abs(d1))
    return A
geo = _xs_geom(DST / 'Sivasagar_2D.g01')
cv = np.where(rs >= rs[k])[0]; cv = cv[np.argsort(-rs[cv])]          # head .. Bihubar, upstream first
rr = rs[cv]; w = np.zeros(len(cv)); dxs = -np.diff(rr); w[:-1] += dxs / 2; w[1:] += dxs / 2
S = np.array([sum(w[j] * _area(geo[min(geo, key=lambda g_: abs(g_ - rr[j]))], ws[h, cv[j]]) for j in range(len(cv))) for h in range(min(73, len(q)))])
with h5py.File(DST / 'Sivasagar_2D.p01.hdf') as f:
    qlat = f[P + 'Flow Lateral'][:]
H = min(73, len(q)); ii = int(np.argmax(rs)); upl = np.where(rs > rs[k])[0]
cum = lambda y: float(np.trapezoid(y[:H], dx=3600.0))
Vin, Vb, Vlat, dS = cum(q[:, ii]), cum(q[:, k]), cum(qlat[:, upl].sum(axis=1)), float(S[H - 1] - S[0])
resid = Vin - Vb + Vlat - dS
res['conservation_c'] = dict(V_head_in_Mm3=Vin / 1e6, V_bihubar_Mm3=Vb / 1e6, V_lateral_above_Mm3=Vlat / 1e6, dStorage_Mm3=dS / 1e6,
                             residual_Mm3=resid / 1e6, residual_frac=abs(resid) / Vin, alt_sign_residual_frac=abs(Vin - Vb - Vlat - dS) / Vin,
                             neg_bihubar_rising=bool((q[1:H, k] < 0).any()))
res['verdict'] = dict(rise_ge8_at_le3000=bool(r3 >= 8.0), mass_lt_0p1=bool(abs(m) < 0.1),
                      conservation_within_10pct=bool(res['conservation_c']['residual_frac'] <= 0.10 and not res['conservation_c']['neg_bihubar_rising']))
res['verdict']['PASS'] = all(res['verdict'].values())
# diagnostic only (never used to pass): 1D balance above Bihubar, and table-extrapolation warning count
with h5py.File(DST / 'Sivasagar_2D.p01.hdf') as f:
    ql = f[P + 'Flow Lateral'][:]
    msg = f['Results/Summary/Compute Messages (text)'][()][0].decode(errors='ignore')
i0 = int(np.argmax(rs)); up = rs >= rs[k]
res['diag_balance_above_bihubar'] = {str(h): dict(Q_head=float(q[h, i0]), Q_bihubar=float(q[h, k]), lateral_sum_up=float(ql[h, up].sum()))
                                     for h in (6, 12, 24, 36, 48, 72) if h < len(q)}
res['diag_extrapolation_warning_block'] = msg[msg.find('Extrapolated above'):msg.find('Extrapolated above') + 400] if 'Extrapolated above' in msg else 'none'
(OUT / 'f2r5_scores.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
