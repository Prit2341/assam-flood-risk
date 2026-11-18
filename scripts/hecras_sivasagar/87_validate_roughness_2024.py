"""Run frozen E7 on the independently observed July 2024 Sivasagar flood."""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import time

import h5py
import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio
from rasterio.features import rasterize
from shapely.geometry import Polygon
import xarray as xr


HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / 'digital_twin/sivasagar'
RESULTS = BASE / 'results'
PREP = RESULTS / 'intensity_loss'
OUT = RESULTS / 'landcover_roughness/independent_2024'
DEST = BASE / 'hecras_c600_d4_grid_landcoverroughness_2024'
START, END = pd.Timestamp('2024-06-15 00:00'), pd.Timestamp('2024-07-06 00:00')
SCENE_TIME = pd.Timestamp('2024-07-01 11:40:56')
SCENE = PREP / 'independent_2024_sivasagar_2024-07-01_flood.tif'
PRE = PREP / 'independent_2024_sivasagar_2024-06-14_flood.tif'


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


score = load('score', '05_score.py')
roughness = load('roughness', '86_build_landcover_roughness.py')


def run():
    from hecras_io import set_simulation_window
    from ras_commander import RasCmdr, init_ras_project
    from ras_commander.RasUnsteady import RasUnsteady

    if DEST.exists():
        raise FileExistsError(f'Refusing to replace {DEST}')
    if not json.loads((OUT.parent / 'hydraulic_verdict.json').read_text())['pilot_pass']:
        raise ValueError('July screening must pass before opening the independent test')
    loss = json.loads((PREP / 'build.json').read_text())['loss_mm_per_hour']
    with xr.open_dataset(BASE / 'data/imerg_2024_holdout/gross_imerg_2024_grid.nc') as src:
        grid = src.load()
    expected = pd.date_range(START + pd.Timedelta(hours=1), END, freq='h')
    if not pd.DatetimeIndex(grid.time.values).as_unit('ns').equals(expected):
        raise ValueError('Incomplete 2024 hourly rainfall input')
    gross = grid.APCP_surface.values
    if not np.isfinite(gross).all() or (gross < 0).any():
        raise ValueError('Invalid gross rain')
    grid.APCP_surface.values = np.maximum(gross - loss, 0).astype(gross.dtype)
    shutil.copytree(roughness.DEST, DEST, ignore=roughness.IGNORE)
    name = roughness.NAME
    roughness.verify_geometry(roughness.E6_HDF, DEST / f'{name}.g01.hdf')
    rain = DEST / 'rain_grid.nc'
    grid.to_netcdf(rain, mode='w')
    RasUnsteady._update_precipitation_hdf(DEST / f'{name}.u01.hdf', rain, r'.\rain_grid.nc', 'Bilinear', 'APCP_surface')
    set_simulation_window(DEST / f'{name}.p01', START, END)
    expected_volume = json.loads((BASE / 'data/imerg_2024_holdout/resample_qa.json').read_text())['fixed_loss_Mm3']
    (OUT / 'build.json').write_text(json.dumps(dict(frozen_loss_mm_per_hour=loss,
        expected_applied_rain_Mm3=expected_volume, source_project=roughness.DEST.name,
        imerg_v07_status='permanent'), indent=2), encoding='utf-8')

    project = init_ras_project(str(DEST), '7.0.1')
    before = time.monotonic()
    completed = RasCmdr.compute_plan('01', ras_object=project, verify=True, dialog_watchdog=False)
    if not completed:
        raise RuntimeError('Independent HEC-RAS run did not finish')
    print(f'Independent run completed in {time.monotonic() - before:.1f} seconds', flush=True)


def extent(model, geometry):
    with rasterio.open(SCENE) as scene, rasterio.open(PRE) as pre:
        if (pre.crs, pre.transform, pre.shape) != (scene.crs, scene.transform, scene.shape):
            raise ValueError('Pre-flood and flood scene grids differ')
        observed, first = scene.read(1), pre.read(1)
        coord = geometry['FacePoints Coordinate'][:]
        east, north = Transformer.from_crs(32646, scene.crs, always_xy=True).transform(*coord.T)
        projected = np.c_[east, north]
        edges = geometry['Cells FacePoint Indexes'][:]
        real = np.flatnonzero((edges >= 0).sum(axis=1) >= 3)
        polygons = [(Polygon(projected[edges[i][edges[i] >= 0]]), int(i)) for i in real]
        owner = rasterize(polygons, out_shape=scene.shape, transform=scene.transform, fill=-1, dtype='int32')
        valid = (owner >= 0) & (observed != 255) & (first != 1)
        row, col = np.nonzero(valid)
        x, y = rasterio.transform.xy(scene.transform, row, col)
        gx, gy = Transformer.from_crs(scene.crs, 32646, always_xy=True).transform(x, y)
    with rasterio.open(BASE / 'data/dem_raw.tif') as terrain:
        ty, tx = rasterio.transform.rowcol(terrain.transform, gx, gy)
        inside = (tx >= 0) & (tx < terrain.width) & (ty >= 0) & (ty < terrain.height)
        elev = terrain.read(1, masked=True)[ty[inside], tx[inside]]
    has_elevation = ~np.ma.getmaskarray(elev) & np.isfinite(elev.data)
    row, col = row[inside][has_elevation], col[inside][has_elevation]
    model_wet = model[owner[row, col]] - elev.data[has_elevation] > .1
    observed_wet = observed[row, col] == 1
    hit = np.count_nonzero(model_wet & observed_wet)
    miss = np.count_nonzero(~model_wet & observed_wet)
    false = np.count_nonzero(model_wet & ~observed_wet)
    return dict(valid_km2=len(row) * .0004, hits_km2=hit * .0004, misses_km2=miss * .0004,
                false_alarms_km2=false * .0004, CSI=float(hit / (hit + miss + false)),
                area_ratio=float((hit + false) / (hit + miss)))


def gauge_rises(times, surfaces):
    mapping = pd.read_csv(RESULTS / 'gauge_mapping_audit.csv')
    names = {'018-UBDDIB': 'Sivasagar', '017-UBDDIB': 'Bihubar',
             '016-UBDDIB': 'Nanglamoraghat', '015-UBDDIB': 'Desangpani'}
    values = []
    for code, name in names.items():
        obs = pd.read_csv(PREP / f'independent_2024_cwc_{code}.csv', parse_dates=['datetime']).sort_values('datetime')
        if len(obs) != 192 or obs.datetime.iloc[0] != pd.Timestamp('2024-06-28'):
            raise ValueError(f'Incomplete 2024 gauge record for {name}')
        peak = obs.loc[obs.primary_m.idxmax()]
        start, peak_utc = (date - pd.Timedelta(hours=5, minutes=30)
                           for date in (obs.datetime.iloc[0], peak.datetime))
        cell = int(mapping.loc[(mapping.station == name) & (mapping.run == 'IMERG_grid'), 'containing_cell'].item())
        model_levels = np.interp([start.value, peak_utc.value], times.as_unit('ns').asi8, surfaces[:, cell])
        observed = float(peak.primary_m - obs.primary_m.iloc[0])
        model = float(model_levels[1] - model_levels[0])
        values.append(dict(station=name, baseline_utc=str(start), observed_peak_utc=str(peak_utc),
                           observed_rise_m=observed, model_rise_m=model, absolute_error_m=abs(model - observed)))
    return pd.DataFrame(values)


def evaluate():
    result = DEST / f'{roughness.NAME}.p01.hdf'
    native = roughness.verify_geometry(roughness.E6_HDF, result)
    with h5py.File(result) as hdf:
        times = score.hdf_times(hdf).as_unit('ns')
        if not times.equals(pd.date_range(START, END, freq='h')):
            raise ValueError('Independent result has an incomplete hourly timeline')
        geometry = hdf[roughness.GEO]
        real = (geometry['Cells FacePoint Indexes'][:] >= 0).sum(axis=1) >= 3
        series = hdf[f'{score.TS}/2D Flow Areas/{score.AREA}']
        wse = series['Water Surface'][:]
        if len(wse) != len(times) or not np.isfinite(wse[:, real]).all():
            raise ValueError('Incomplete or nonfinite model water levels')
        area = geometry['Cells Surface Area'][:][real].astype(float)
        rain = series['Cell Cumulative Precipitation Depth'][-1, :][real]
        rain_Mm3 = float(area @ rain / 1e9)
        expected = json.loads((OUT / 'build.json').read_text())['expected_applied_rain_Mm3']
        if abs(rain_Mm3 / expected - 1) > .005:
            raise ValueError(f'Native independent rainfall is {rain_Mm3:.3f} Mm3, expected {expected:.3f}')
        mass = float(hdf['Results/Unsteady/Summary/Volume Accounting'].attrs['Error Percent'])
        index = int(np.argmin(abs(times - SCENE_TIME)))
        result_extent = extent(wse[index], geometry)
        stages = gauge_rises(times, wse)
    checks = dict(CSI_at_least_030=result_extent['CSI'] >= .30,
                  area_ratio_05_to_20=.5 <= result_extent['area_ratio'] <= 2,
                  mass_error_below_01pct=abs(mass) < .1)
    verdict = dict(scene_utc=str(SCENE_TIME), output_time_utc=str(times[index]), hourly_outputs=len(times),
                   applied_rain_Mm3=rain_Mm3, mass_error_pct=mass, roughness=native,
                   extent=result_extent, mean_absolute_gauge_rise_error_m=float(stages.absolute_error_m.mean()),
                   checks=checks, independent_scene_pass=all(checks.values()), full_G1_evaluated=False)
    stages.to_csv(OUT / 'stage_rise_scores.csv', index=False)
    (OUT / 'holdout_verdict.json').write_text(json.dumps(verdict, indent=2), encoding='utf-8')
    print(json.dumps(verdict, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score-only', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if not args.score_only:
        run()
    evaluate()
