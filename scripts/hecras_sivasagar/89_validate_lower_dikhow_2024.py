"""Run the paired 2024 independent check for the August lower-Dikhow pilot."""

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import shutil
import threading
import time

import h5py
import numpy as np
import pandas as pd
import xarray as xr


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('pilot', HERE / '88_test_lower_dikhow_outlet.py')
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)
OUT = pilot.OUT / 'independent_2024'
START, END = pd.Timestamp('2024-06-15'), pd.Timestamp('2024-07-07')
ARMS = {arm: pilot.BASE / f'hecras_c600_d4_grid_outlet_e8_2024_{arm}' for arm in ('control', 'outlet')}
SOURCE = dict(control=pilot.SOURCE, outlet=pilot.DEST)
FORCING = pilot.DATA / 'imerg_2024_holdout/gross_imerg_2024_grid_through_july06.nc'
PREWATER = pilot.RESULTS / 'intensity_loss/independent_2024_sivasagar_2024-06-14_flood.tif'
SCENES = {'2024-06-24': '2024-06-24 11:49:09', '2024-07-06': '2024-07-06 11:49:08'}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def build():
    from hecras_io import set_simulation_window
    from ras_commander.RasUnsteady import RasUnsteady

    if not json.loads((pilot.OUT / 'hydraulic_verdict.json').read_text())['pilot_pass']:
        raise RuntimeError('August pilot did not pass the preregistered screen')
    for path in ARMS.values():
        if path.exists():
            raise FileExistsError(f'Refusing to overwrite {path}')
    with xr.open_dataset(FORCING) as original:
        grid = original.load()
    expected = pd.date_range(START + pd.Timedelta(hours=1), END, freq='h')
    if not pd.DatetimeIndex(grid.time.values).as_unit('ns').equals(expected):
        raise ValueError('Incomplete gridded forcing')
    gross = grid.APCP_surface.values
    if not np.isfinite(gross).all() or (gross < 0).any():
        raise ValueError('Invalid gridded forcing')
    grid.APCP_surface.values = (gross * .30).astype(gross.dtype)
    rain = OUT / 'rain_grid_2024_paired.nc'
    grid.to_netcdf(rain)
    ignore = shutil.ignore_patterns('*.p01.hdf', '*.tmp.hdf', '*.log', '*.x01', '*.b01', '*.bco01', '*.ic.o01')
    for arm, path in ARMS.items():
        shutil.copytree(SOURCE[arm], path, ignore=ignore)
        shutil.copyfile(rain, path / 'rain_grid.nc')
        RasUnsteady._update_precipitation_hdf(path / f'{pilot.NAME}.u01.hdf', path / 'rain_grid.nc',
                                              r'.\rain_grid.nc', 'Bilinear', 'APCP_surface')
        set_simulation_window(path / f'{pilot.NAME}.p01', START, END)
    write_json(OUT / 'build.json', dict(hours=len(expected), proportional_runoff=.30, projects={k: str(v) for k, v in ARMS.items()}))


def run(arm):
    from ras_commander import RasCmdr, init_ras_project

    if (pilot.STOP_AT - datetime.now(timezone.utc)).total_seconds() < 28 * 60:
        raise RuntimeError('Less than 28 minutes remain for the 528-hour run')
    project = init_ras_project(str(ARMS[arm]), '7.0.1')
    result = ARMS[arm] / f'{pilot.NAME}.p01.hdf'
    if result.exists():
        raise FileExistsError(f'Refusing to overwrite existing run {result}')
    stopped = threading.Event()
    timer = threading.Timer((pilot.STOP_AT - datetime.now(timezone.utc)).total_seconds(),
                            pilot.cutoff, args=(project, stopped))
    timer.daemon = True
    timer.start()
    try:
        start = time.monotonic()
        if not RasCmdr.compute_plan('01', ras_object=project, verify=True, dialog_watchdog=False) or stopped.is_set():
            raise RuntimeError(f'Independent run {arm} did not complete')
        write_json(OUT / f'{arm}_compute.json', dict(seconds=time.monotonic() - start, complete=True))
    finally:
        timer.cancel()
        if stopped.is_set():
            timer.join(timeout=15)


def score():
    scorer = pilot.load_score()
    plan = {arm: path / f'{pilot.NAME}.p01.hdf' for arm, path in ARMS.items()}
    geometry = pilot.verify_geometry(plan['outlet'])
    hourly = pd.date_range(START, END, freq='h')
    gauge_spec = importlib.util.spec_from_file_location('gauge_holdout', HERE / '87_validate_roughness_2024.py')
    gauge_holdout = importlib.util.module_from_spec(gauge_spec)
    gauge_spec.loader.exec_module(gauge_holdout)
    rows, series, native, gauge_frames = {}, {}, {}, []
    with h5py.File(pilot.CONTROL) as original, h5py.File(plan['control']) as control:
        for key in ('Cells FacePoint Indexes', 'FacePoints Coordinate', 'Cells Surface Area'):
            np.testing.assert_array_equal(original[pilot.GEO][key][:], control[pilot.GEO][key][:], err_msg=key)
    for day, timestamp in SCENES.items():
        inputs = pilot.scene_inputs(pilot.OUT / f'candidate_coverage_{day}.tif', PREWATER, scorer)
        real = inputs['real']
        scene_index = int(np.argmin(abs(hourly - pd.Timestamp(timestamp))))
        scores = rows[day] = {}
        for arm, path in plan.items():
            with h5py.File(path) as f:
                if not scorer.hdf_times(f).as_unit('ns').equals(hourly):
                    raise ValueError(f'Incomplete 2024 times for {arm}')
                block = f[f'{pilot.SERIES}/2D Flow Areas/{pilot.AREA}']
                if arm not in native:
                    stage = block['Water Surface'][:]
                    if not np.isfinite(stage[:, real]).all():
                        raise ValueError(f'Invalid 2024 water levels in {arm}')
                    gauge_frames.append(gauge_holdout.gauge_rises(hourly, stage).assign(arm=arm))
                    series[arm] = block['Cell Cumulative Precipitation Depth'][:, real]
                    volume = f['Results/Unsteady/Summary/Volume Accounting'].attrs
                    native[arm] = dict(mass_error_pct=float(volume['Error Percent']), hours=len(hourly)-1)
                scores[arm] = pilot.extent_scores(block['Water Surface'][scene_index], *inputs['score_inputs'])
    np.testing.assert_array_equal(series['control'], series['outlet'])
    peak = rows['2024-07-06']
    extent = peak['outlet']['scene']
    gain = peak['outlet']['local_10km']['CSI'] - peak['control']['local_10km']['CSI']
    checks = dict(local_CSI_gain_at_least_002=gain >= .02, full_scene_CSI_at_least_030=extent['CSI'] >= .30,
                  full_scene_area_ratio_05_to_2=.5 <= extent['area_ratio'] <= 2,
                  both_mass_errors_below_01pct=all(abs(x['mass_error_pct']) < .1 for x in native.values()))
    gauge_scores = pd.concat(gauge_frames, ignore_index=True)
    gauge_scores.to_csv(OUT / 'stage_rise_scores.csv', index=False)
    verdict = dict(paired_scores=rows, primary_scene_utc=SCENES['2024-07-06'], primary_local_CSI_gain=gain,
                   checks=checks, independent_check_pass=all(checks.values()), outlet_geometry=geometry, native=native,
                   mean_absolute_gauge_rise_error_m=gauge_scores.groupby('arm').absolute_error_m.mean().to_dict(),
                   near_outlet_observation_diagnostics=outlet_diagnostics(plan['outlet']))
    write_json(OUT / 'holdout_verdict.json', verdict)
    print(json.dumps(verdict, indent=2), flush=True)


def outlet_diagnostics(path):
    with h5py.File(path) as f:
        data = f[f'{pilot.SERIES}/Boundary Conditions/Outlet_West']
        columns = list(data.attrs['Columns'])
        flow, stage = data[:, columns.index(b'Flow')], data[:, columns.index(b'Stage')]
    hours = np.arange(len(flow))
    stage_checks = []
    for timestamp, satellite in [('2024-06-26 06:13:47', 84.29156), ('2024-07-04 17:42:25', 85.16005)]:
        i = (pd.Timestamp(timestamp) - START).total_seconds() / 3600
        stage_checks.append(dict(utc=timestamp, SWOT_smoothed_node_m=satellite, model_outlet_m=float(np.interp(i, hours, stage))))
    timestamp = '2024-07-06 04:35:43'
    i = (pd.Timestamp(timestamp) - START).total_seconds() / 3600
    return dict(stage=stage_checks, flow=dict(utc=timestamp, model_outlet_m3s=float(np.interp(i, hours, flow)),
                SWOT_Level4_model_derived_reach_estimate_m3s=2033.6951,
                note='The modeled Level 4 estimate and native outlet flow have different spatial support.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['build', 'control', 'outlet', 'score'])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage == 'build':
        build()
    elif args.stage == 'score':
        score()
    else:
        run(args.stage)
