"""H3 step 3 (registered 20 Nov): fit a lumped deficit-constant + linear-reservoir model per hill basin to stage ANOMALIES at the upstream gauge
(Bihubar for Dikhow, Desangpani for Desang) through the 2D model's own stage-inflow rating (ramp run). July 2026 only; 2024 is held out."""
import json, numpy as np, pandas as pd, h5py
from pathlib import Path
from scipy.optimize import differential_evolution
ROOT = Path(__file__).resolve().parents[2]; B = ROOT / 'digital_twin/sivasagar'; R = B / 'results'; OUT = R / 'h3_hybrid'
TS = 'Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/2D Flow Areas/Sivasagar_Domain/Water Surface'
AREAKM2 = dict(Dikhow=3006.9324, Desang=2436.9696); GAUGE = dict(Dikhow=('Bihubar', 12119, '017-UBDDIB'), Desang=('Desangpani', 5965, '015-UBDDIB'))
rain = np.load(OUT / 'basin_rain.npz'); h = np.arange(241); Qr = np.where(h <= 120, 10000 * h / 120, 10000 * (240 - h) / 120)
with h5py.File(B / 'hecras_c600_d4_grid_h3_ramp/Sivasagar_2D.p01.hdf') as f: ws = f[TS][:]
def rating(cell):   # mean of rising and falling limb stage at the same inflow; monotone, linear extrapolation above 4000
    qg = np.linspace(0, 10000, 1001); up = np.interp(qg, Qr[:121], ws[:121, cell]); dn = np.interp(qg, Qr[120:][::-1], ws[120:, cell][::-1])
    s = np.maximum.accumulate((up + dn) / 2); return qg, s, np.abs(up - dn).max()
def S_of_Q(q, qg, s): return np.interp(q, qg, s) + np.where(q > 10000, (q - 10000) * (s[-1] - s[-101]) / 1000, 0)
def lumped(P, A, Smax, fc, K, Q0):
    # soil bucket: deficit D changes by (fc - p) per hour, clipped to [0, Smax]; runoff only once the deficit is gone (HEC-HMS deficit-constant form, recovery at fc)
    D = Smax; R = np.zeros(len(P))
    for i, p in enumerate(P):
        net = p - fc
        if net > 0: R[i] = max(net - D, 0.0)
        D = min(max(D - net, 0.0), Smax)
    Rq = R * A * 1000 / 3600; a = np.exp(-1 / K); q = np.empty(len(P)); st = Q0
    for i in range(len(P)): st = st * a + Rq[i] * (1 - a); q[i] = st
    return Q0 + q, R
def obs_anom(code, t0, idx):
    o = pd.read_csv(R / 'cwc_four_gauges_july2026.csv'); o['utc'] = pd.to_datetime(o.utc); o = o[(o.station_code == code) & (o.datatype_code == 'HHS')].sort_values('utc')
    x = o.utc.astype('datetime64[ns]').astype('int64').to_numpy(); v = o.value.to_numpy(); return np.interp(idx.astype('datetime64[ns]').astype('int64'), x, v) - np.interp(pd.Timestamp(t0).as_unit('ns').value, x, v)
def kge(sim, obs):
    r = np.corrcoef(sim, obs)[0, 1]; return 1 - np.sqrt((r - 1) ** 2 + (sim.std() / obs.std() - 1) ** 2 + ((sim.mean() - obs.mean()) / obs.std()) ** 2)
t26 = pd.to_datetime(rain['t26'] * 3600 * 10**9); res = {}
for k in AREAKM2:
    name, cell, code = GAUGE[k]; qg, s, hyst = rating(cell); P = rain[f'gross26_{k}']; A = AREAKM2[k]
    oa = obs_anom(code, pd.Timestamp('2026-07-05'), t26)
    def model(p, P=P): q, R = lumped(P, A, *p); return q, R
    def loss(p):
        q, _ = model(p); sim = S_of_Q(q, qg, s) - S_of_Q(q[:1], qg, s)[0]; m = slice(24, None)
        return 1 - kge(sim[m], oa[m]) if np.isfinite(sim).all() and sim[m].std() > 0 else 9
    bounds = [(5, 400), (0.05, 3.0), (6, 200), (5, 1500)]
    best = differential_evolution(loss, bounds, seed=1, maxiter=60, popsize=20, tol=1e-6, polish=False)
    p = best.x; q, Rr = model(p); sim = S_of_Q(q, qg, s) - S_of_Q(q[:1], qg, s)[0]
    res[k] = dict(gauge=name, params=dict(Smax_mm=p[0], fc_mm_h=p[1], K_h=p[2], Q0=p[3]), KGE=1 - best.fun, rating_hysteresis_max_m=float(hyst),
                  runoff_mm=float(Rr.sum()), gross_mm=float(P.sum()), runoff_coeff=float(Rr.sum() / P.sum()), peak_Q=float(q.max()), peak_hour=str(t26[int(q.argmax())]),
                  sim_peak_anom_m=float(sim.max()), obs_peak_anom_m=float(oa.max()), obs_range=[float(oa.min()), float(oa.max())])
    pd.DataFrame(dict(utc=t26, Q=q, obs_anom=oa, sim_anom=sim)).to_csv(OUT / f'fit_{k}.csv', index=False)
    # 2024 held-out: same parameters, 15 Jun spin-up, compare anomaly 28 Jun 00:00 -> 5 Jul with the 2024 gauge
    P24 = rain[f'gross24_{k}']; t24 = pd.to_datetime(rain['t24'] * 3600 * 10**9); q24, R24 = lumped(P24, A, *p)
    g = pd.read_csv(R / f'intensity_loss/independent_2024_cwc_{code}.csv', parse_dates=['datetime']); gx = (g.datetime - pd.Timedelta(hours=5.5)).astype('datetime64[ns]').astype('int64').to_numpy()  # IST -> UTC
    m24 = (t24 >= pd.Timestamp('2024-06-28 00:00')) & (t24 <= pd.Timestamp('2024-07-05 18:00')); ob = np.interp(t24[m24].astype('datetime64[ns]').astype('int64'), gx, g.primary_m.to_numpy()); ob = ob - ob[0]
    s24 = S_of_Q(q24[m24], qg, s); s24 = s24 - s24[0]
    res[k].update(holdout2024=dict(KGE_anom=float(kge(s24, ob)), corr=float(np.corrcoef(s24, ob)[0, 1]), sim_peak_anom_m=float(s24.max()), obs_peak_anom_m=float(ob.max()), peak_Q=float(q24.max()), runoff_mm=float(R24.sum()), gross_mm=float(P24.sum())))
    np.save(OUT / f'Q26_{k}.npy', q); np.save(OUT / f'Q24_{k}.npy', q24); print(k, json.dumps(res[k], indent=1, default=float))
(OUT / 'calibration.json').write_text(json.dumps(res, indent=2, default=float))
