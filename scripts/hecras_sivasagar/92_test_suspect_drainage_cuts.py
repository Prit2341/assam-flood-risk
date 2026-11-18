"""Repair two unsupported cuts and compare to the August E8 normal-depth run."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import sys
import time
from datetime import datetime, timezone

import h5py
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from shapely.geometry import LineString

from hecras_io import set_simulation_window

spec = importlib.util.spec_from_file_location('outlet_e8', Path(__file__).with_name('88_test_lower_dikhow_outlet.py'))
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)

DEST = pilot.BASE / 'hecras_c600_d4_grid_outlet_e10'
SCRATCH = pilot.BASE / 'hecras_c600_d4_grid_outlet_e10_preflight'
OUT = pilot.RESULTS / 'outlet_e10'
HDF = f'{pilot.NAME}.p01.hdf'
OLD = pilot.DEST / HDF
FACES = [19352, 20083]
DIAGNOSTICS = ('Face Flow', 'Face Cumulative Volume')


def save(name, payload):
    (OUT / name).write_text(json.dumps(payload, indent=2), encoding='utf-8')


def available_seconds():
    return (pilot.STOP_AT - datetime.now(timezone.utc)).total_seconds()


def repair_dem():
    with h5py.File(OLD) as hdf:
        mesh = hdf[pilot.GEO]
        points = mesh['FacePoints Coordinate'][:]
        edges = mesh['Faces FacePoint Indexes'][FACES]
    patches = [LineString(points[edge]).buffer(15) for edge in edges]
    product = OUT / 'restored_two_cuts_dem.tif'
    with rasterio.open(pilot.OUT / 'lower_dikhow_dem.tif') as e8, rasterio.open(pilot.DATA / 'dem_filled.tif') as filled:
        if (e8.crs, e8.transform, e8.shape) != (filled.crs, filled.transform, filled.shape):
            raise ValueError('Terrain grids do not match')
        previous, restored = e8.read(1), filled.read(1)
        masks = [rasterize([(patch, 1)], out_shape=e8.shape, transform=e8.transform,
                           all_touched=True).astype(bool) for patch in patches]
        repairs = [mask & (previous < restored) for mask in masks]
        counts = [int(mask.sum()) for mask in repairs]
        if min(counts) == 0:
            raise ValueError('One target has no lowered pixels')
        changed = np.logical_or.reduce(repairs)
        candidate = previous.copy()
        candidate[changed] = restored[changed]
        with rasterio.open(product, 'w', **e8.profile) as dst:
            dst.write(candidate, 1)
    save('terrain_repair.json', dict(faces=FACES, restored_pixels=counts, total_restored=int(changed.sum()),
                                    restored_area_m2=float(changed.sum() * abs(e8.transform.a * e8.transform.e)),
                                    maximum_raise_m=float((candidate[changed] - previous[changed]).max())))
    return product


def build():
    from ras_commander import RasPlan, init_ras_project
    from ras_commander.RasMap import RasMap
    from ras_commander.geom.GeomPreprocessor import GeomPreprocessor
    from ras_commander.terrain.RasTerrain import RasTerrain

    OUT.mkdir(exist_ok=True)
    resume = "--resume-build" in sys.argv
    dem = OUT / 'restored_two_cuts_dem.tif' if resume else repair_dem()
    ignore = shutil.ignore_patterns('Terrain', '*.p01.hdf', '*.tmp.hdf', '*.b01', '*.bco01', '*.ic.o01', '*.x01', '*.log')
    if not resume:
        shutil.copytree(pilot.DEST, DEST, ignore=ignore)
    project = init_ras_project(str(DEST), '7.0.1')
    terrain = DEST / 'Terrain' / 'Terrain.hdf'
    if not resume:
        terrain = RasTerrain.create_terrain_from_rasters([dem], DEST / 'Terrain', 'Terrain',
                                                        units='Meters', hecras_version='7.0.1')
    if not terrain.is_file():
        raise FileNotFoundError(terrain)
    RasMap.set_geometry_association('01', terrain_hdf_path=terrain, ras_object=project, validate=False)
    prepared = GeomPreprocessor.run_geometry_preprocessor('01', ras_object=project, clear_geompre=True,
                                                          force=True, geometry_only=True)
    if not prepared.success:
        raise RuntimeError(f'Native geometry preprocessing failed: {prepared.error or prepared.first_error_line}')
    for field in DIAGNOSTICS:
        RasPlan.add_hdf_output_variable('01', field, ras_object=project)
    for name in ('rain_grid.nc', f'{pilot.NAME}.u01', f'{pilot.NAME}.g01'):
        if hashlib.sha256((pilot.DEST / name).read_bytes()).digest() != hashlib.sha256((DEST / name).read_bytes()).digest():
            raise ValueError(f'Fixed input {name} changed')
    name = f'{pilot.NAME}.p01'
    old = (pilot.DEST / name).read_text().splitlines()
    candidate = (DEST / name).read_text().splitlines()
    if old != [line for line in candidate if not line.startswith('HDF Additional Output Variable=')]:
        raise ValueError('Unexpected change to the native plan')


def verify_faces(path):
    native = pilot.verify_geometry(path)
    with h5py.File(OLD) as old, h5py.File(path) as new:
        key = f'{pilot.GEO}/Faces Minimum Elevation'
        baseline = old[key][:]
        updated = new[key][:]
        np.testing.assert_array_equal(baseline[native['outlet_face_ids']], updated[native['outlet_face_ids']])
        gain = updated[FACES] - baseline[FACES]
        if min(gain) < 1.5:
            raise ValueError(f'Native cut elevations increased by only {gain.tolist()}')
    native['repaired_faces'] = [dict(face=face, before_m=float(baseline[face]), after_m=float(updated[face]))
                                for face in FACES]
    return native


def compute(folder):
    from ras_commander import RasCmdr, init_ras_project

    project = init_ras_project(str(folder), '7.0.1')
    stopped = threading.Event()

    def cancel():
        stopped.set()
        try:
            cancelled = RasCmdr.cancel_plan('01', ras_object=project, timeout_seconds=3)
        except Exception as error:
            save('cutoff_status.json', dict(project=folder.name, error=repr(error)))
        else:
            save('cutoff_status.json', dict(project=folder.name, native_cancel_result=bool(cancelled)))

    timer = threading.Timer(available_seconds(), cancel)
    timer.daemon = True
    timer.start()
    try:
        started = time.monotonic()
        ok = RasCmdr.compute_plan('01', ras_object=project, verify=True, dialog_watchdog=False)
        if not ok or stopped.is_set():
            raise RuntimeError(f'Native simulation did not finish at {folder}')
        return time.monotonic() - started
    finally:
        timer.cancel()
        if stopped.is_set():
            timer.join(timeout=10)


def score(seconds):
    scorer = pilot.load_score()
    token, when = scorer.SCENES['2026-08-20']
    tif = next(scorer.GFM.glob(f'*{token}*_flood.tif'))
    pre = next(scorer.GFM.glob('*pre_2026-07-05*_flood.tif'))
    inputs = pilot.scene_inputs(tif, pre, scorer)
    path = DEST / HDF
    native = verify_faces(path)
    with h5py.File(path) as f, h5py.File(OLD) as old:
        times = scorer.hdf_times(f).as_unit('ns')
        if not times.equals(pd.date_range(pilot.START, pilot.END, freq='h')):
            raise ValueError('Expected all 361 hourly outputs')
        key = f'{pilot.SERIES}/2D Flow Areas/{pilot.AREA}'
        block = f[key]
        precip = 'Cell Cumulative Precipitation Depth'
        np.testing.assert_array_equal(block[precip][:, inputs['real']], old[key][precip][:, inputs['real']])
        surface = block['Water Surface'][:]
        if not np.isfinite(surface[:, inputs['real']]).all():
            raise ValueError('Nonfinite water levels')
        index = int(np.argmin(abs(times - pd.Timestamp(when))))
        metrics = pilot.extent_scores(surface[index], *inputs['score_inputs'])
        volume = f['Results/Unsteady/Summary/Volume Accounting'].attrs
        native.update(outputs=len(times), exact_cumulative_precipitation=True, mass_error_pct=float(volume['Error Percent']),
                      repaired_faces_signed_Mm3=(block['Face Cumulative Volume'][index, FACES] / 1e6).tolist())
    reference = json.loads((pilot.OUT / 'hydraulic_verdict.json').read_text())['comparison']['outlet']
    local, old_local = metrics['local_10km'], reference['local_10km']
    delta = dict(local_CSI=local['CSI'] - old_local['CSI'], scene_CSI=metrics['scene']['CSI'] - reference['scene']['CSI'],
                 local_false_alarm_reduction=float(1 - local['false_alarms_km2'] / old_local['false_alarms_km2']),
                 local_true_detection_retained=float(local['hits_km2'] / old_local['hits_km2']))
    checks = dict(local_CSI_gain=delta['local_CSI'] >= .02, scene_CSI_decline=delta['scene_CSI'] >= -.01,
                  fewer_false_alarms=delta['local_false_alarm_reduction'] >= .10,
                  retained_true_detections=delta['local_true_detection_retained'] >= .95,
                  mass_error=abs(native['mass_error_pct']) < .1)
    save('hydraulic_verdict.json', dict(screen_passed=all(checks.values()), checks=checks, native=native,
                                       results=metrics, baseline=reference, changes=delta, runtime_seconds=seconds,
                                       scope='August diagnostic only; independent flood validation required.'))


def main():
    if '--score-only' in sys.argv:
        status = json.loads((OUT / 'run_status.json').read_text())
        if status['status'] != 'native_full_run_finished':
            raise RuntimeError('A completed native run is required for scoring')
        score(status['compute_seconds'])
        return
    if available_seconds() < 120:
        raise RuntimeError('Insufficient time for preflight')
    scoring_environment = os.environ.copy()
    build()
    shutil.copytree(DEST, SCRATCH, ignore=shutil.ignore_patterns('*.p01.hdf', '*.tmp.hdf', '*.log'))
    set_simulation_window(SCRATCH / f'{pilot.NAME}.p01', pilot.START, pilot.START + pd.Timedelta(hours=4))
    compute(SCRATCH)
    path = SCRATCH / HDF
    native = verify_faces(path)
    with h5py.File(path) as hdf:
        block = hdf[f'{pilot.SERIES}/2D Flow Areas/{pilot.AREA}']
        if block['Water Surface'].shape[0] != 5 or not all(field in block for field in DIAGNOSTICS):
            raise ValueError('Expected five native outputs with both face-flow datasets')
    save('preflight.json', native)
    if available_seconds() < 18 * 60:
        save('run_status.json', dict(status='verified_preflight_only', reason='Less than 18 minutes before hard cutoff'))
        return
    save('run_status.json', dict(status='native_full_run_started', started_utc=datetime.now(timezone.utc).isoformat()))
    seconds = compute(DEST)
    save('run_status.json', dict(status='native_full_run_finished', compute_seconds=seconds))
    if available_seconds() > 25:
        # HEC-RAS configures its own PROJ database during native execution.
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--score-only'],
                       env=scoring_environment, check=True, timeout=available_seconds())


if __name__ == '__main__':
    main()
