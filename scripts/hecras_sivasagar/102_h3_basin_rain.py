"""H3 step 2: basin-mean gross IMERG (mm/h) and pixel coverage fractions for the two traced inflow basins (see 101_h3_lines_ramp.py).
Saves results/h3_hybrid/basin_rain.npz (gross 2026 + 2024, fractions on the 2 km IMERG grid)."""
import numpy as np, xarray as xr, rasterio
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; B = ROOT / 'digital_twin/sivasagar'; OUT = B / 'results/h3_hybrid'
g26 = xr.open_dataset(B / 'hecras_c600_d4_grid_imerg/rain_grid.nc')['APCP_surface'] / 0.3
g24 = xr.open_dataset(B / 'data/imerg_2024_holdout/gross_imerg_2024_grid_through_july06.nc'); print(list(g24.data_vars), dict(g24.sizes))
g24 = g24[list(g24.data_vars)[0]]
x, y = g26.x.values, g26.y.values; assert np.allclose(x, g24.x.values) and np.allclose(y, g24.y.values)
t = rasterio.open(B / 'data/d8_accum_full.tif').transform
res = {}
for k in ['Dikhow', 'Desang']:
    rc = np.load(OUT / f'basin_{k}.npy'); X = t.c + (rc[:, 1] + .5) * t.a; Y = t.f + (rc[:, 0] + .5) * t.e
    ix = np.clip(np.round((X - x[0]) / (x[1] - x[0])).astype(int), 0, len(x) - 1); iy = np.clip(np.round((Y - y[0]) / (y[1] - y[0])).astype(int), 0, len(y) - 1)
    frac = np.zeros((len(y), len(x))); np.add.at(frac, (iy, ix), 1); frac /= (2000 / 30) ** 2   # share of each 2 km pixel inside the basin
    w = frac / frac.sum()
    res[f'frac_{k}'] = frac
    res[f'gross26_{k}'] = np.nan_to_num(g26.values) @ w.ravel() if False else (np.nan_to_num(g26.values).reshape(len(g26.time), -1) @ w.ravel())
    res[f'gross24_{k}'] = np.nan_to_num(g24.values).reshape(g24.shape[0], -1) @ w.ravel()
    print(k, 'pixels', int((frac > 0).sum()), 'basin km2 by frac', frac.sum() * 4, '2026 mean total mm', res[f'gross26_{k}'].sum(), '2024 total mm', res[f'gross24_{k}'].sum())
res['t26'] = g26.time.values.astype('datetime64[h]').astype('int64'); res['t24'] = g24.time.values.astype('datetime64[h]').astype('int64')
np.savez(OUT / 'basin_rain.npz', **res)
