"""Teacher freeze decision (registered in TASK.md, 19 Nov 2026 13:25 IST, before scoring).

Scores two saved 2024 HEC-RAS runs with ONE scorer (87_validate_roughness_2024.extent: containing-cell
ownership, raw DEM, > 0.1 m, 2024-06-14 prewater excluded) on the two GFM scenes both runs cover:
  2024-06-24 11:49:09 UTC and 2024-07-01 11:40:56 UTC (nearest hourly output).
  original = hecras_c600_d4_grid_outlet_e8_2024_control (IMERG grid x 0.3, uniform n 0.04, filled+burn terrain)
  E7       = hecras_c600_d4_grid_landcoverroughness_2024 (WorldCover n applied + constant loss)
Rule: adopt E7 only if pooled CSI(E7) >= pooled CSI(original) AND |log pooled area ratio(E7)| <= |log ratio(original)|.
  python scripts/hecras_sivasagar/93_freeze_teacher.py
"""
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('v87', HERE / '87_validate_roughness_2024.py')
v87 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v87)
BASE, R = v87.BASE, v87.RESULTS
RUNS = {'original': BASE / 'hecras_c600_d4_grid_outlet_e8_2024_control/Sivasagar_2D.p01.hdf',
        'E7': BASE / 'hecras_c600_d4_grid_landcoverroughness_2024/Sivasagar_2D.p01.hdf'}
SCENES = {'2024-06-24 11:49:09': R / 'outlet_e8/candidate_coverage_2024-06-24.tif',
          '2024-07-01 11:40:56': R / 'intensity_loss/independent_2024_sivasagar_2024-07-01_flood.tif'}
OUT = R / 'teacher_freeze'; OUT.mkdir(exist_ok=True)

rows = []
for run, hdf_path in RUNS.items():
    with h5py.File(hdf_path) as hdf:
        times = v87.score.hdf_times(hdf).as_unit('ns')
        geometry = hdf[v87.roughness.GEO]
        wse = hdf[f'{v87.score.TS}/2D Flow Areas/{v87.score.AREA}']['Water Surface'][:]
        mass = float(hdf['Results/Unsteady/Summary/Volume Accounting'].attrs['Error Percent'])
        for when, tif in SCENES.items():
            t = pd.Timestamp(when); i = int(np.argmin(abs(times - t)))
            if abs(times[i] - t) > pd.Timedelta(minutes=31):
                raise ValueError(f'{run}: no output within 31 min of {when}')
            v87.SCENE = tif
            e = v87.extent(wse[i], geometry)
            rows.append(dict(run=run, scene=when, output_utc=str(times[i]), mass_error_pct=mass, **e))
df = pd.DataFrame(rows); print(df.round(4).to_string(index=False))
pool = df.groupby('run')[['hits_km2', 'misses_km2', 'false_alarms_km2']].sum()
pool['CSI'] = pool.hits_km2 / pool.sum(axis=1)
pool['area_ratio'] = (pool.hits_km2 + pool.false_alarms_km2) / (pool.hits_km2 + pool.misses_km2)
pool['abs_log_ratio'] = np.abs(np.log(pool.area_ratio)); print(pool.round(4))
adopt_e7 = bool(pool.loc['E7', 'CSI'] >= pool.loc['original', 'CSI'] and
                pool.loc['E7', 'abs_log_ratio'] <= pool.loc['original', 'abs_log_ratio'])
verdict = dict(rule='adopt E7 only if pooled CSI >= original and |log area ratio| <= original',
               frozen_teacher='E7' if adopt_e7 else 'original', pooled=pool.reset_index().to_dict('records'),
               per_scene=rows, G1_pass=False)
df.to_csv(OUT / 'freeze_scores_2024.csv', index=False)
(OUT / 'freeze_verdict.json').write_text(json.dumps(verdict, indent=2, default=str), encoding='utf-8')
print('FROZEN TEACHER:', verdict['frozen_teacher'])
