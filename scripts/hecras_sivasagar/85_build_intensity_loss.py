"""Build the E6 constant-rate rainfall-loss pilot from the saved IMERG control."""

import hashlib
import json
from pathlib import Path
import shutil

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import brentq
import xarray as xr
from ras_commander.RasUnsteady import RasUnsteady


BASE = Path(__file__).resolve().parents[2] / 'digital_twin/sivasagar'
SOURCE = BASE / 'hecras_c600_d4_grid_imerg'
DEST = BASE / 'hecras_c600_d4_grid_intensityloss'
RESULTS = BASE / 'results'
OUT = RESULTS / 'intensity_loss'
CONTROL = RESULTS / 'c600_d4_gridimerg_r30_0705_432h.p01.hdf'
GEO = 'Geometry/2D Flow Areas/Sivasagar_Domain'
TS = 'Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/2D Flow Areas/Sivasagar_Domain'


def mesh_weights(x, y, centers, areas):
    """Sum each real cell's contribution to the four bilinear grid neighbors."""
    dx = (centers[:, 0] - x[0]) / (x[1] - x[0])
    dy = (centers[:, 1] - y[0]) / (y[1] - y[0])
    ix, iy = np.floor(dx).astype(int), np.floor(dy).astype(int)
    if (ix < 0).any() or (iy < 0).any() or (ix + 1 >= len(x)).any() or (iy + 1 >= len(y)).any():
        raise ValueError('Real mesh extends outside the bilinear rain grid')
    if not (np.allclose(np.diff(x), x[1] - x[0]) and np.allclose(np.diff(y), y[1] - y[0])):
        raise ValueError('Expected a regular rainfall grid')
    fx, fy = dx - ix, dy - iy
    weights = np.zeros((len(y), len(x)))
    for a, wx in enumerate((1 - fx, fx)):
        for b, wy in enumerate((1 - fy, fy)):
            np.add.at(weights, (iy + b, ix + a), areas * wx * wy)
    np.testing.assert_allclose(weights.sum(), areas.sum())
    return weights


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    if DEST.exists():
        raise FileExistsError(f'Refusing to overwrite {DEST}')
    with xr.open_dataset(SOURCE / 'rain_grid.nc') as dataset:
        grid = dataset.load()
    times = pd.DatetimeIndex(grid.time.values).as_unit('ns')
    if not times.equals(pd.date_range('2026-07-05 01:00', '2026-07-23 00:00', freq='h')):
        raise ValueError('The control forcing timeline does not match the registered 432 hours')
    original = grid.APCP_surface.values
    if grid.APCP_surface.dims != ('time', 'y', 'x') or not np.isfinite(original).all() or (original < 0).any():
        raise ValueError('Unexpected control rainfall grid')

    with h5py.File(CONTROL) as saved:
        geometry = saved[GEO]
        real = (geometry['Cells FacePoint Indexes'][:] >= 0).sum(axis=1) >= 3
        areas = geometry['Cells Surface Area'][:][real].astype(float)
        centers = geometry['Cells Center Coordinate'][:][real]
        native_volume = areas @ saved[TS]['Cell Cumulative Precipitation Depth'][-1, real] / 1000
    weights = mesh_weights(grid.x.values, grid.y.values, centers, areas)

    def volume(rain):
        return float(np.sum(rain * weights) / 1000)

    target = volume(original)
    if abs(target - native_volume) > .005 * native_volume:
        raise ValueError('Grid reconstruction does not reproduce original native rainfall volume')
    gross = original.astype(float) / .30
    loss = brentq(lambda rate: volume(np.maximum(gross - rate, 0)) - target, 0, float(gross.max()))
    effective = np.maximum(gross - loss, 0).astype(original.dtype)
    np.testing.assert_allclose(volume(effective), target, rtol=1e-6)
    if np.array_equal(effective, original):
        raise ValueError('Rainfall loss produced no change')

    shutil.copytree(SOURCE, DEST, ignore=shutil.ignore_patterns(
        '*.p01.hdf', '*.tmp.hdf', '*.b01', '*.bco01', '*.ic.o01', '*.x01', '_compute_p01.log', 'rain_grid.nc'))
    grid['APCP_surface'].values = effective
    rain_path = DEST / 'rain_grid.nc'
    grid.to_netcdf(rain_path)
    RasUnsteady._update_precipitation_hdf(
        DEST / 'Sivasagar_2D.u01.hdf', rain_path, r'.\rain_grid.nc', 'Bilinear', 'APCP_surface')
    fixed = [Path('Sivasagar_2D.g01'), Path('Sivasagar_2D.g01.hdf'),
             Path('Sivasagar_2D.p01'), Path('Sivasagar_2D.u01')]
    fixed.extend(p.relative_to(SOURCE) for p in (SOURCE / 'Terrain').rglob('*') if p.is_file())
    verified = {p.as_posix(): sha256(SOURCE / p) for p in fixed}
    if any(verified[p.as_posix()] != sha256(DEST / p) for p in fixed):
        raise ValueError('A fixed geometry, terrain or textual run input changed in the clone')

    report = dict(loss_mm_per_hour=loss, control_native_m3=float(native_volume),
                  control_grid_m3=target, candidate_grid_m3=volume(effective), fixed_inputs_sha256=verified)
    for name, start, end in [
        ('before_july17_scene', '2026-07-05 00:00', '2026-07-18 00:00'),
        ('gauge_rise_hourly_window', '2026-07-18 00:00', '2026-07-20 04:00'),
    ]:
        selected = (times > pd.Timestamp(start)) & (times <= pd.Timestamp(end))
        report[name] = dict(control_m3=volume(original[selected]), candidate_m3=volume(effective[selected]))
    OUT.mkdir(exist_ok=True)
    (OUT / 'build.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
