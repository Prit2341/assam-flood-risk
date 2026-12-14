"""Arms P / PH (registered TASK.md 13 Dec 2026 20:20): E7 terrain with plain depressions left unfilled.
plain depression pixel = (dem_filled - dem_raw) > 0.05 m AND dem_filled < 100 m -> dem_rawburn_4m; else dem_burn_4m (E7).
  python 150_plain_unfill.py terrain     # -> data/dem_burn_4m_p.tif and dem_burn_4m_ph.tif (identical terrain) + results/plain_unfill/terrain.json
  python 150_plain_unfill.py verdict <tag>   # after 144 run/score <tag>: registered gates a-e vs E7
"""
import json, sys
from pathlib import Path
import numpy as np, rasterio
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; DATA = ROOT / 'digital_twin/sivasagar/data'
OUT = ROOT / 'digital_twin/sivasagar/results/plain_unfill'; OUT.mkdir(parents=True, exist_ok=True)
if sys.argv[1] == 'verdict':
    import pandas as pd
    tag = sys.argv[2]; SW = ROOT / f'digital_twin/sivasagar/results/terrain_swap_{tag}'
    df = pd.read_csv(SW / 'scores.csv').set_index(['scene', 'arm']); run = json.loads((SW / 'run.json').read_text())
    gain = {s_: float(df.loc[(s_, 'swap'), 'CSI'] - df.loc[(s_, 'E7'), 'CSI']) for s_ in ['2026-07-17', '2026-07-22']}
    fa17, h22 = float(df.loc[('2026-07-17', 'swap'), 'false_alarms_km2']), float(df.loc[('2026-07-22', 'swap'), 'hits_km2'])
    gates = dict(a_mean_gain_ge_001=bool(np.mean(list(gain.values())) >= .01), a_no_scene_loses_over_001=bool(min(gain.values()) >= -.01),
                 b_fa17_le_276p7=bool(fa17 <= 276.7), c_hits22_ge_95p59=bool(h22 >= 95.59),
                 d_mass_lt_0p1=bool(abs(run['mass_error_percent']) < .1), e_face_n_equal_E7=bool(run['face_n_equal_E7']))
    res = dict(tag=tag, CSI={s_: float(df.loc[(s_, 'swap'), 'CSI']) for s_ in gain}, gain=gain, mean_gain=float(np.mean(list(gain.values()))),
               fa17_km2=fa17, hits22_km2=h22, mass_error_percent=run['mass_error_percent'], gates=gates, PASS=all(gates.values()))
    (SW / 'verdict_all_gates.json').write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2)); sys.exit()
rd = lambda n: rasterio.open(DATA / f'{n}.tif').read(1).astype('float64')
burn, rawburn, filled, raw = rd('dem_burn_4m'), rd('dem_rawburn_4m'), rd('dem_filled'), rd('dem_raw')
ok = (burn > -1000) & (rawburn > -1000) & (filled > -1000) & (raw > -1000)
fill = np.where(ok, filled - raw, 0)
plain = ok & (fill > 0.05) & (filled < 100)
hill = ok & (fill > 0.05) & (filled >= 100)
z = np.where(plain, rawburn, burn)
d = np.where(ok, z - burn, 0)
prof = rasterio.open(DATA / 'dem_burn_4m.tif').profile.copy(); prof.update(dtype='float32', nodata=-9999)
for tag in ('p', 'ph'):
    with rasterio.open(DATA / f'dem_burn_4m_{tag}.tif', 'w', **prof) as o: o.write(z.astype('float32'), 1)
rep = dict(plain_depression_km2=round(float(plain.sum()) * 9e-4, 1), plain_storage_restored_Mm3=round(float(-d[plain].sum()) * 900 / 1e6, 1),
           hill_depression_km2_kept_filled=round(float(hill.sum()) * 9e-4, 1), hill_fill_kept_Mm3=round(float(fill[hill].sum()) * 900 / 1e6, 1),
           max_lowering_m=round(float(-d.min()), 2), raised_px=int((d > 1e-6).sum()),
           check_rawburn_minus_raw_equals_burn_minus_filled_on_plain=round(float(np.nanmax(abs((rawburn - raw) - (burn - filled))[plain])), 3))
(OUT / 'terrain.json').write_text(json.dumps(rep, indent=2)); print(json.dumps(rep, indent=2))
