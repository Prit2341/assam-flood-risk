"""Arm PW (registered TASK.md 13 Dec 2026 20:33): P terrain + constant loss refitted so applied July rain = 0.5 x gross IMERG.
Uses 85_build_intensity_loss.mesh_weights and the same volume definition. Run AFTER `144 build pw` (needs the cloned project).
  python 154_pw_build.py   # -> rain_grid.nc + u01.hdf of hecras_c600_d4_e7_terrain_pw, results/terrain_swap_pw/rain.json
"""
import json, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr, h5py
from scipy.optimize import brentq
HERE = Path(__file__).resolve().parent; BASE = HERE.parents[1] / 'digital_twin/sivasagar'
s = importlib.util.spec_from_file_location('m85', HERE / '85_build_intensity_loss.py'); m85 = importlib.util.module_from_spec(s); s.loader.exec_module(m85)
DST = BASE / 'hecras_c600_d4_e7_terrain_pw'; OUT = BASE / 'results/terrain_swap_pw'; OUT.mkdir(parents=True, exist_ok=True)
RATIO = 0.5; E7LOSS = 2.6761007686209126
with xr.open_dataset(m85.SOURCE / 'rain_grid.nc') as d: grid = d.load()
original = grid.APCP_surface.values; gross = original.astype(float) / .30
with h5py.File(m85.CONTROL) as f:
    g = f[m85.GEO]; real = (g['Cells FacePoint Indexes'][:] >= 0).sum(axis=1) >= 3
    areas = g['Cells Surface Area'][:][real].astype(float); centers = g['Cells Center Coordinate'][:][real]
w = m85.mesh_weights(grid.x.values, grid.y.values, centers, areas)
vol = lambda r: float(np.sum(r * w) / 1000)
assert abs(brentq(lambda L: vol(np.maximum(gross - L, 0)) - vol(original), 0, float(gross.max())) - E7LOSS) < 1e-6, 'cannot reproduce E7 loss'
target = RATIO * vol(gross)
loss = brentq(lambda L: vol(np.maximum(gross - L, 0)) - target, 0, float(gross.max()))
eff = np.maximum(gross - loss, 0).astype(original.dtype)
with xr.open_dataset(DST / 'rain_grid.nc') as d: e7 = d.load()
assert np.allclose(e7.APCP_surface.values, np.maximum(gross - E7LOSS, 0), atol=1e-3), 'clone rain is not E7 rain'
e7['APCP_surface'].values = eff
(DST / 'rain_grid.nc').unlink(); e7.to_netcdf(DST / 'rain_grid.nc')
from ras_commander.RasUnsteady import RasUnsteady
RasUnsteady._update_precipitation_hdf(DST / 'Sivasagar_2D.u01.hdf', DST / 'rain_grid.nc', '.' + chr(92) + 'rain_grid.nc', 'Bilinear', 'APCP_surface')
times = pd.DatetimeIndex(grid.time.values)
sel = (times > pd.Timestamp('2026-07-05')) & (times <= pd.Timestamp('2026-07-18'))
rep = dict(ratio=RATIO, loss_mm_per_hour=loss, E7_loss_mm_per_hour=E7LOSS, gross_Mm3=vol(gross) / 1e6, E7_applied_Mm3=vol(original) / 1e6,
           PW_applied_Mm3=vol(eff) / 1e6, before_17Jul_E7_Mm3=vol(original[sel]) / 1e6, before_17Jul_PW_Mm3=vol(eff[sel]) / 1e6)
(OUT / 'rain.json').write_text(json.dumps(rep, indent=2)); print(json.dumps(rep, indent=2))
