"""Score the C3R ramp (registered TASK.md 21 Nov): stage rise vs inflow at the Bihubar / Desangpani gauge locations on the 100 m corridor mesh.
Gauge location = centre of the 600 m cell used in H3 (12119, 5965); on the c3fast mesh report (a) nearest cell and (b) lowest-bed cell within 300 m (channel proxy)."""
import numpy as np, h5py, json
from pathlib import Path
B = Path(__file__).resolve().parents[2] / 'digital_twin/sivasagar'
A = 'Geometry/2D Flow Areas/Sivasagar_Domain'; TS = 'Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/2D Flow Areas/Sivasagar_Domain/Water Surface'
g7 = h5py.File(B / 'hecras_c600_d4_grid_landcoverroughness_faces/Sivasagar_2D.g01.hdf'); c7 = g7[A + '/Cells Center Coordinate'][:]
r = h5py.File(B / 'hecras_c600_d4_grid_c3r_ramp/Sivasagar_2D.p01.hdf'); cc = r[A + '/Cells Center Coordinate'][:]; zmin = r[A + '/Cells Minimum Elevation'][:]; ws = r[TS][:]
n = min(len(cc), ws.shape[1]); h = np.arange(ws.shape[0]); Q = np.where(h <= 72, 6000 * h / 72, 6000 * (144 - h) / 72); out = {}
for nm, c600, obs in (('Bihubar', 12119, 9.67), ('Desangpani', 5965, 5.78)):
    p = c7[c600]; d = np.hypot(cc[:n, 0] - p[0], cc[:n, 1] - p[1]); near = int(np.argmin(d)); win = np.where(d < 300)[0]; chan = int(win[np.argmin(zmin[win])])
    res = {}
    for lab, c in (('nearest', near), ('lowest_within_300m', chan)):
        s = ws[:73, c]; res[lab] = dict(cell=c, dist_m=float(d[c]), zmin=float(zmin[c]), rise_at_Q={q: round(float(np.interp(q, Q[:73], s) - s[0]), 2) for q in (500, 1000, 2000, 3000, 4000, 6000)})
    out[nm] = dict(obs_peak_anomaly_m=obs, **res); print(nm, json.dumps(out[nm]))
va = r['Results/Unsteady/Summary/Volume Accounting'].attrs; out['mass_error_percent'] = float(va['Error Percent']); print('mass %', out['mass_error_percent'])
(B / 'results/h3_hybrid/c3r_ramp_scores.json').write_text(json.dumps(out, indent=1))
