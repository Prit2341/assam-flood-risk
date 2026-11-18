"""Test a stage hydrograph at the relocated lower-Dikhow boundary."""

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


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('pilot', HERE / '88_test_lower_dikhow_outlet.py')
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)
OUT = pilot.RESULTS / 'outlet_stage_e9'
DEST = pilot.BASE / 'hecras_c600_d4_grid_outlet_stage_e9'
SCRATCH = DEST.with_name(DEST.name + '_preflight')
NORMAL_REPLAY = pilot.BASE / 'hecras_c600_d4_grid_outlet_e8_face_replay'
ANCHOR = pd.Timestamp('2026-08-15 17:30:21')
NATIVE_DIAGNOSTICS = ('Face Flow', 'Face Cumulative Volume')


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2), encoding='utf-8')


def load_stage():
    data = pd.read_csv(pilot.OUT / 'august_cwc_hourly.csv', parse_dates=['utc'])
    levels = data.loc[data.gauge == 'neamatighat'].set_index('utc').stage_m.sort_index()
    if len(levels) != 360 or levels.index.has_duplicates or not np.isfinite(levels).all():
        raise ValueError('Neamatighat hourly observations are incomplete')
    hours = pd.date_range(pilot.START, pilot.END, freq='h')
    time = levels.index.as_unit('ns').asi8
    shifted = np.interp(hours.as_unit('ns').asi8, time, levels.to_numpy())
    value_at_anchor = np.interp(ANCHOR.value, time, levels.to_numpy())
    shifted += pilot.SNAPSHOT_M - value_at_anchor
    return pd.DataFrame(dict(utc=hours, hour=np.arange(len(hours)), value=np.round(shifted, 2)))


def configure_exports(folder=DEST):
    from ras_commander import RasPlan, init_ras_project

    project = init_ras_project(str(folder), '7.0.1')
    for field in NATIVE_DIAGNOSTICS:
        if not RasPlan.add_hdf_output_variable('01', field, ras_object=project):
            raise RuntimeError(f'Could not request native diagnostic {field}')


def build():
    from ras_commander.RasUnsteady import RasUnsteady

    if DEST.exists():
        raise FileExistsError(f'Refusing to overwrite {DEST}')
    ignore = shutil.ignore_patterns('*.p01.hdf', '*.tmp.hdf', '*.log', '*.x01', '*.b01', '*.bco01', '*.ic.o01')
    shutil.copytree(pilot.DEST, DEST, ignore=ignore)
    stage = load_stage()
    if len(stage) != 361:
        raise ValueError('Expected stage for all 361 hourly timestamps')
    flow = DEST / f'{pilot.NAME}.u01'
    original = flow.read_bytes()
    prefix = b'Friction Slope=0.000313984\r\n'
    if original.count(prefix) != 1 or original.count(b'Boundary Location=') != 1 or b'Outlet_West' not in original:
        raise ValueError('Expected the one normal-depth boundary on Outlet_West')
    placeholder = b'Stage Hydrograph=0\r\nUse DSS=False\r\nUse Fixed Start Time=False\r\n'
    flow.write_bytes(original.replace(prefix, placeholder))
    if not RasUnsteady.set_boundary_inline_hydrograph(flow, stage, bc_type='Stage Hydrograph'):
        raise RuntimeError('RAS Commander could not write the stage hydrograph')
    text = flow.read_text()
    if text.count('Stage Hydrograph= 361') != 1 or 'Friction Slope=' in text or 'Interval=1HOUR' not in text:
        raise ValueError('Unexpected saved outlet stage block')
    old_met = original.split(b'Met Point Raster Parameters=', 1)[1]
    if flow.read_bytes().split(b'Met Point Raster Parameters=', 1)[1] != old_met:
        raise ValueError('RAS Commander changed unrelated meteorology settings')
    configure_exports()
    stage.to_csv(OUT / 'boundary_stage_input.csv', index=False)
    save('build.json', dict(utc_anchor=str(ANCHOR), snapshot_m=pilot.SNAPSHOT_M, hours=len(stage),
                            min_m=float(stage.value.min()), max_m=float(stage.value.max())))


def read_native(path):
    with h5py.File(path) as hdf:
        result = hdf[f'{pilot.SERIES}/Boundary Conditions/Outlet_West']
        cols = list(result.attrs['Columns'])
        flow, stage = result[:, cols.index(b'Flow')], result[:, cols.index(b'Stage')]
    expected = pd.read_csv(OUT / 'boundary_stage_input.csv').value.iloc[:len(stage)].to_numpy()
    if len(stage) < 2 or not np.isfinite(stage).all():
        raise ValueError('Missing native stage output')
    error = float(np.max(abs(stage[1:] - expected[1:])))
    return flow, stage, error


def compute(short, normal_replay=False):
    from hecras_io import set_simulation_window
    from ras_commander import RasCmdr, init_ras_project

    if (pilot.STOP_AT - datetime.now(timezone.utc)).total_seconds() < (120 if short else 23*60):
        raise RuntimeError('Insufficient time before cutoff for this computation')
    target = NORMAL_REPLAY if normal_replay else SCRATCH if short else DEST
    if normal_replay:
        omit = shutil.ignore_patterns('*.p01.hdf', '*.tmp.hdf', '*.log', '*.x01', '*.b01', '*.bco01', '*.ic.o01')
        shutil.copytree(pilot.DEST, target, ignore=omit)
        configure_exports(target)
        old = (pilot.DEST / f'{pilot.NAME}.p01').read_text().splitlines()
        new = (target / f'{pilot.NAME}.p01').read_text().splitlines()
        if old != [line for line in new if not line.startswith('HDF Additional Output Variable=')]:
            raise ValueError('The output-only replay has an unexpected plan change')
    elif short:
        shutil.copytree(DEST, SCRATCH, ignore=shutil.ignore_patterns('*.p01.hdf', '*.tmp.hdf', '*.log'))
        set_simulation_window(target / f'{pilot.NAME}.p01', pilot.START, pilot.START + pd.Timedelta(hours=4))
    elif not (OUT / 'preflight.json').is_file():
        raise RuntimeError('Run the native preflight first')
    result = target / f'{pilot.NAME}.p01.hdf'
    if result.exists():
        raise FileExistsError(f'Refusing to overwrite {result}')
    project = init_ras_project(str(target), '7.0.1')
    stopped = threading.Event()
    timer = threading.Timer((pilot.STOP_AT - datetime.now(timezone.utc)).total_seconds(), pilot.cutoff,
                            args=(project, stopped))
    timer.daemon = True
    timer.start()
    try:
        begin = time.monotonic()
        ok = RasCmdr.compute_plan('01', ras_object=project, verify=True, dialog_watchdog=False)
        if not ok or stopped.is_set():
            raise RuntimeError('Stage-boundary run did not finish')
        tag = 'Normal-depth native output replay' if normal_replay else 'Stage-boundary execution'
        print(f'{tag} took {time.monotonic()-begin:.1f} seconds', flush=True)
        if short:
            pilot.verify_geometry(result)
            flow, _, error = read_native(result)
            if len(flow) != 5 or error > .02:
                raise ValueError(f'Unexpected native stage in scratch run, max error {error:.4f} m')
            with h5py.File(result) as f:
                block = f[f'{pilot.SERIES}/2D Flow Areas/{pilot.AREA}']
                outputs = {field: field in block for field in NATIVE_DIAGNOSTICS}
            save('preflight.json', dict(stage_max_error_m=error, hourly_outputs=len(flow), requested_diagnostic_outputs=outputs))
    finally:
        timer.cancel()
        if stopped.is_set():
            timer.join(timeout=15)


def score():
    scorer = pilot.load_score()
    token, when = scorer.SCENES['2026-08-20']
    tif = next(scorer.GFM.glob(f'*{token}*_flood.tif'))
    pre = next(scorer.GFM.glob('*pre_2026-07-05*_flood.tif'))
    inputs = pilot.scene_inputs(tif, pre, scorer)
    result = DEST / f'{pilot.NAME}.p01.hdf'
    native = pilot.verify_geometry(result)
    old_path = pilot.DEST / f'{pilot.NAME}.p01.hdf'
    with h5py.File(result) as f, h5py.File(old_path) as old:
        times = scorer.hdf_times(f).as_unit('ns')
        if not times.equals(pd.date_range(pilot.START, pilot.END, freq='h')):
            raise ValueError('Native stage simulation output is incomplete')
        block = f[f'{pilot.SERIES}/2D Flow Areas/{pilot.AREA}']
        old_block = old[f'{pilot.SERIES}/2D Flow Areas/{pilot.AREA}']
        np.testing.assert_array_equal(block['Cell Cumulative Precipitation Depth'][:, inputs['real']],
                                      old_block['Cell Cumulative Precipitation Depth'][:, inputs['real']])
        surface = block['Water Surface'][:]
        if not np.isfinite(surface[:, inputs['real']]).all():
            raise ValueError('Nonfinite water levels')
        index = int(np.argmin(abs(times - pd.Timestamp(when))))
        metrics = pilot.extent_scores(surface[index], *inputs['score_inputs'])
        volume = f['Results/Unsteady/Summary/Volume Accounting'].attrs
        native.update(dict(mass_error_pct=float(volume['Error Percent']),
                           total_outflow_Mm3=float(volume['Total Boundary Flux of Water Out']) / 1000,
                           boundary_water_in_Mm3=(float(volume['Total Boundary Flux of Water In']) -
                                                  float(volume['Precipitation Excess (1000 m^3)'])) / 1000))
    flow, stages, _ = read_native(result)
    expected = pd.read_csv(OUT / 'boundary_stage_input.csv').value.to_numpy()
    native.update(stage_max_error_after_four_hours_m=float(np.max(abs(stages[4:] - expected[4:]))),
                  signed_flow_min_m3s=float(flow.min()), signed_flow_max_m3s=float(flow.max()))
    previous = json.loads((pilot.OUT / 'hydraulic_verdict.json').read_text())['comparison']
    local_gain = {arm: metrics['local_10km']['CSI'] - values['local_10km']['CSI'] for arm, values in previous.items()}
    scene_gain = {arm: metrics['scene']['CSI'] - values['scene']['CSI'] for arm, values in previous.items()}
    checks = dict(local_gain_at_least_002=min(local_gain.values()) >= .02,
                  scene_CSI_decline_no_more_than_001=min(scene_gain.values()) >= -.01,
                  mass_error_below_01pct=abs(native['mass_error_pct']) < .1,
                  stage_retained=native['stage_max_error_after_four_hours_m'] <= .02)
    verdict = dict(scene_utc=when, stage_arm_scores=metrics, local_CSI_gain=local_gain, scene_CSI_gain=scene_gain,
                   native=native, checks=checks, pilot_pass=all(checks.values()))
    save('hydraulic_verdict.json', verdict)
    print(json.dumps(verdict, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['build', 'preflight', 'run', 'score', 'repeat-normal'])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage == 'build':
        build()
    elif args.stage == 'score':
        score()
    else:
        compute(short=args.stage == 'preflight', normal_replay=args.stage == 'repeat-normal')
