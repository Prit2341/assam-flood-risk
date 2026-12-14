"""H4 step 1 (registered TASK.md 9 Dec 2026): refit the H3 lumped hill model for the Dikhow basin on July 2026 Bihubar stage
ANOMALIES, through the F2R5 model's own 1D rating (Bihubar XS RS 83999.5, ramp 20 + 6000*h/72 into the 1D head).
Same model, bounds, objective and optimiser settings as 103_h3_calibrate.py. 2024 is held out (reported, never fitted).
Writes results/h4/{calibration.json, fit_Dikhow.csv, Q26_Dikhow.npy, Q24_Dikhow.npy}.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, h5py
from scipy.optimize import differential_evolution
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; B = ROOT / 'digital_twin/sivasagar'; R = B / 'results'
OUT = R / 'h4'; OUT.mkdir(exist_ok=True)
src = (HERE / '103_h3_calibrate.py').read_text()
# reuse lumped(), kge(), obs_anom() verbatim from H3 without running its main loop
ns = dict(np=np, pd=pd, R=R)
code_lines = src.splitlines()
def grab(name):
    i = next(j for j, l in enumerate(code_lines) if l.startswith(f'def {name}'))
    out = [code_lines[i]]
    for l in code_lines[i + 1:]:
        if l.startswith(' ') or l.strip() == '': out.append(l)
        else: break
    return '\n'.join(out)
for n in ('lumped', 'kge', 'obs_anom'): exec(grab(n), ns)
lumped, kge, obs_anom = ns['lumped'], ns['kge'], ns['obs_anom']
rain = np.load(R / 'h3_hybrid/basin_rain.npz')
A = 3006.9324; CODE = '017-UBDDIB'

# F2R5 rating at the Bihubar 1D cross-section
P = 'Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Cross Sections/'
with h5py.File(B / 'hecras_c600_d4_grid_1d2d_f2r5/Sivasagar_2D.p01.hdf') as f:
    ws = f[P + 'Water Surface'][:]
    names = [a['Station'].decode() if isinstance(a['Station'], bytes) else str(a['Station']) for a in f[P + 'Cross Section Attributes'][:]]
rs = np.array([float(n) for n in names]); k = int(np.argmin(abs(rs - 83999.5))); assert abs(rs[k] - 83999.5) < 1
h = np.arange(ws.shape[0]); Qr = 20.0 + np.where(h <= 72, 6000.0 * h / 72, 6000.0 * (144 - h) / 72).clip(0)
qg = np.linspace(20, 6020, 1201)
up = np.interp(qg, Qr[:73], ws[:73, k]); dn = np.interp(qg, Qr[72:][::-1], ws[72:, k][::-1])
s = np.maximum.accumulate((up + dn) / 2); hyst = float(np.abs(up - dn).max())
def S_of_Q(q):   # linear extrapolation beyond the ramp range from the top 1000 m3/s
    slope = (s[-1] - s[-201]) / (qg[-1] - qg[-201])
    return np.interp(q, qg, s) + np.where(q > qg[-1], (q - qg[-1]) * slope, 0) + np.where(q < qg[0], 0, 0)

t26 = pd.to_datetime(rain['t26'] * 3600 * 10**9); Pr = rain['gross26_Dikhow']
oa = obs_anom(CODE, pd.Timestamp('2026-07-05'), t26)
def loss(p):
    q, _ = lumped(Pr, A, *p); sim = S_of_Q(q) - S_of_Q(q[:1])[0]; m = slice(24, None)
    return 1 - kge(sim[m], oa[m]) if np.isfinite(sim).all() and sim[m].std() > 0 else 9
bounds = [(5, 400), (0.05, 3.0), (6, 200), (5, 1500)]
best = differential_evolution(loss, bounds, seed=1, maxiter=60, popsize=20, tol=1e-6, polish=False)
p = best.x; q, Rr = lumped(Pr, A, *p); sim = S_of_Q(q) - S_of_Q(q[:1])[0]
res = dict(gauge='Bihubar', rating_xs_rs=float(rs[k]), rating_hysteresis_max_m=hyst,
           rating_stage_at=dict({str(v): float(np.interp(v, qg, s) - s[0]) for v in (500, 1000, 2000, 3000, 4000, 6000)}),
           params=dict(Smax_mm=p[0], fc_mm_h=p[1], K_h=p[2], Q0=p[3]), KGE=1 - best.fun,
           runoff_mm=float(Rr.sum()), gross_mm=float(Pr.sum()), runoff_coeff=float(Rr.sum() / Pr.sum()),
           peak_Q=float(q.max()), peak_hour=str(t26[int(q.argmax())]), sim_peak_anom_m=float(sim.max()), obs_peak_anom_m=float(oa.max()),
           params_at_bound=[bool(np.isclose(v, lo) or np.isclose(v, hi)) for v, (lo, hi) in zip(p, bounds)],
           h3_for_reference=json.loads((R / 'h3_hybrid/calibration.json').read_text())['Dikhow']['params'])
# 2024 held out: same parameters; anomaly 28 Jun 00:00 -> 5 Jul 18:00 vs the 2024 Bihubar gauge
P24 = rain['gross24_Dikhow']; t24 = pd.to_datetime(rain['t24'] * 3600 * 10**9); q24, R24 = lumped(P24, A, *p)
g = pd.read_csv(R / f'intensity_loss/independent_2024_cwc_{CODE}.csv', parse_dates=['datetime'])
gx = (g.datetime - pd.Timedelta(hours=5.5)).astype('datetime64[ns]').astype('int64').to_numpy()
m24 = (t24 >= pd.Timestamp('2024-06-28 00:00')) & (t24 <= pd.Timestamp('2024-07-05 18:00'))
ob = np.interp(t24[m24].astype('datetime64[ns]').astype('int64'), gx, g.primary_m.to_numpy()); ob = ob - ob[0]
s24 = S_of_Q(q24[m24]); s24 = s24 - s24[0]
res['holdout2024'] = dict(KGE_anom=float(kge(s24, ob)), corr=float(np.corrcoef(s24, ob)[0, 1]), sim_peak_anom_m=float(s24.max()),
                          obs_peak_anom_m=float(ob.max()), peak_Q=float(q24.max()), runoff_mm=float(R24.sum()), gross_mm=float(P24.sum()))
pd.DataFrame(dict(utc=t26, Q=q, obs_anom=oa, sim_anom=sim)).to_csv(OUT / 'fit_Dikhow.csv', index=False)
np.save(OUT / 'Q26_Dikhow.npy', q); np.save(OUT / 'Q24_Dikhow.npy', q24)
(OUT / 'calibration.json').write_text(json.dumps(res, indent=2, default=float)); print(json.dumps(res, indent=1, default=float))
