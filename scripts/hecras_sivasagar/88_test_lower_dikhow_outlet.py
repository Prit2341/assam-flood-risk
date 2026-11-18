"""Run the preregistered August 2026 lower-Dikhow outlet sensitivity test."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import threading
import time

import geopandas as gpd
import h5py
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from shapely import LineString, Point, Polygon, line_locate_point, points
from shapely.ops import substring


HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / 'digital_twin/sivasagar'
DATA = BASE / 'data'
RESULTS = BASE / 'results'
SOURCE = BASE / 'hecras_c600_d4_grid_imerg0808'
DEST = BASE / 'hecras_c600_d4_grid_outlet_e8'
SCRATCH = BASE / 'hecras_c600_d4_grid_outlet_e8_preflight'
OUT = RESULTS / 'outlet_e8'
ALIGNMENT = RESULTS / 'landcover_roughness/outlet_alignment/candidate_alignment.gpkg'
CONTROL = RESULTS / 'c600_d4_gridimerg0808_r30_0808_360h.p01.hdf'
NAME = 'Sivasagar_2D'
AREA = 'Sivasagar_Domain'
GEO = f'Geometry/2D Flow Areas/{AREA}'
BOUNDARY = 'Geometry/Boundary Condition Lines'
SERIES = 'Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series'
START, END = pd.Timestamp('2026-08-08'), pd.Timestamp('2026-08-23')
STOP_AT = datetime.fromisoformat('2026-11-18T17:54:25+05:30')
SNAPSHOT_M = 84.11838
NOMINAL_DEPTH_M = 4.0
WIDTH_M = 90.0
TARGET_FACE = 14794


def save(filename, payload):
    (OUT / filename).write_text(json.dumps(payload, indent=2), encoding='utf-8')


def load_score():
    spec = importlib.util.spec_from_file_location('sivasagar_score', HERE / '05_score.py')
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    return scorer


def alignment():
    layer = gpd.read_file(ALIGNMENT, layer='lines').set_index('feature')
    return layer.loc['GRWL candidate corridor', 'geometry']


def make_dem(product, corridor):
    with (RESULTS / 'routing_audit/dikhow_model_to_grwl.csv').open(newline='') as stream:
        trace = LineString([(float(row['x']), float(row['y'])) for row in csv.DictReader(stream)])
    past = substring(trace, trace.length - 7000, trace.length)
    upstream = Point(past.coords[0])
    if upstream.distance(Point(corridor.coords[-1])) > 3:
        raise ValueError('The replacement misses the existing upstream alignment')

    with rasterio.open(DATA / 'dem_burn_4m.tif') as burn, rasterio.open(DATA / 'dem_filled.tif') as fill:
        if (burn.transform, burn.crs, burn.shape, burn.nodata) != (fill.transform, fill.crs, fill.shape, fill.nodata):
            raise ValueError('Channel and underlying terrain grids differ')
        original, underlying = burn.read(1), fill.read(1)
        profile = burn.profile
        bed_upstream = float(next(burn.sample([upstream.coords[0]]))[0])
        new_mask = rasterize([(corridor.buffer(WIDTH_M / 2), 1)], out_shape=burn.shape,
                             transform=burn.transform, dtype='uint8').astype(bool)
        old_mask = rasterize([(past, 1)], out_shape=burn.shape,
                             transform=burn.transform, dtype='uint8').astype(bool)
        old_mask &= original < underlying
        # Preserve the upstream connection when the two paths meet.
        old_mask[burn.index(upstream.x, upstream.y)] = False
        if not old_mask.any() or not new_mask.any() or (underlying[new_mask] == fill.nodata).any():
            raise ValueError('Incomplete valid terrain at the relocated channel')
        rows, cols = np.nonzero(new_mask)
        east, north = rasterio.transform.xy(burn.transform, rows, cols)
        fractions = line_locate_point(corridor, points(east, north), normalized=True)
        bed_outlet = SNAPSHOT_M - NOMINAL_DEPTH_M
        if bed_upstream <= bed_outlet:
            raise ValueError('The preserved upstream bed would create an adverse outlet slope')
        target = bed_outlet + fractions * (bed_upstream - bed_outlet)
        updated = original.copy()
        updated[old_mask] = underlying[old_mask]
        updated[new_mask] = np.minimum(updated[new_mask], target)
        if np.any((updated != original) & ~(old_mask | new_mask)):
            raise AssertionError('Unexpected terrain changes outside the tested corridor')
    if product is not None:
        with rasterio.open(product, 'w', **profile) as dest:
            dest.write(updated, 1)
    return dict(upstream_bed_m=bed_upstream, synthetic_outlet_bed_m=bed_outlet,
                relocated_reach_m=corridor.length, nominal_width_m=WIDTH_M,
                original_burn_pixels_restored=int(old_mask.sum()), affected_pixels=int(np.count_nonzero(updated != original)))


def verify_geometry(path):
    with h5py.File(CONTROL) as reference, h5py.File(path) as changed:
        original, native = reference[GEO], changed[GEO]
        vertex = original['Cells FacePoint Indexes'][:]
        real = (vertex >= 0).sum(axis=1) >= 3
        for key in ('Cells FacePoint Indexes', 'Cells Center Coordinate', 'Cells Surface Area'):
            np.testing.assert_array_equal(original[key][:][real], native[key][:][real], err_msg=key)
        for key in ('FacePoints Coordinate', 'Faces FacePoint Indexes', 'Faces Cell Indexes'):
            np.testing.assert_array_equal(original[key][:], native[key][:], err_msg=key)
        np.testing.assert_array_equal(original["Cells Center Manning's n"][:][real],
                                      native["Cells Center Manning's n"][:][real])
        np.testing.assert_array_equal(np.unique(original['Faces Area Elevation Values'][:, 3]),
                                      np.unique(native['Faces Area Elevation Values'][:, 3]))
        boundary = changed[BOUNDARY]
        faces = boundary['External Faces'][:]
        face_ids = faces[faces.dtype.names[1]].astype(int).tolist()
        attributes = boundary['Attributes'][:]
        if len(attributes) != 1 or TARGET_FACE not in face_ids:
            raise ValueError(f'Wrong native outlet face association: {face_ids}')
        if attributes[0][0] != b'Outlet_West':
            raise ValueError(f'Unexpected native outlet name {attributes[0][0]!r}')
        minimum = float(native['Faces Minimum Elevation'][TARGET_FACE])
        if minimum >= SNAPSHOT_M:
            raise ValueError(f'Outlet sill remains too high at {minimum:.3f} m')
    return dict(outlet_face_ids=face_ids, outlet_face_minimum_m=minimum, real_cells=int(real.sum()))


def cutoff(project, stopped):
    from ras_commander import RasCmdr

    stopped.set()
    began = datetime.now(timezone.utc).isoformat()
    result = dict(status='cutoff', cancellation_started_utc=began)
    try:
        result['native_cancel_result'] = bool(RasCmdr.cancel_plan('01', ras_object=project, timeout_seconds=3))
    except Exception as err:
        result['native_cancel_error'] = repr(err)
    result['cancellation_finished_utc'] = datetime.now(timezone.utc).isoformat()
    save('cutoff_status.json', result)


def native_work(stage):
    from ras_commander import RasCmdr, init_ras_project
    from ras_commander.geom import GeomBcLines
    from ras_commander.geom.GeomPreprocessor import GeomPreprocessor
    from ras_commander.RasMap import RasMap
    from ras_commander.terrain.RasTerrain import RasTerrain

    available = (STOP_AT - datetime.now(timezone.utc)).total_seconds()
    if available < 60:
        raise RuntimeError('Insufficient time before deadline')
    if stage == 'build':
        if DEST.exists():
            raise FileExistsError(f'Refusing to overwrite {DEST}')
        ignore = shutil.ignore_patterns('Terrain', '*.p01.hdf', '*.tmp.hdf', '*.b01', '*.bco01', '*.ic.o01', '*.x01', '*.log')
        shutil.copytree(SOURCE, DEST, ignore=ignore)
    elif stage == 'preflight':
        from hecras_io import set_simulation_window

        if SCRATCH.exists():
            raise FileExistsError(f'Refusing to overwrite {SCRATCH}')
        shutil.copytree(DEST, SCRATCH, ignore=shutil.ignore_patterns('*.p01.hdf', '*.tmp.hdf', '*.log'))
        set_simulation_window(SCRATCH / f'{NAME}.p01', START, START + pd.Timedelta(hours=4))
    elif not (OUT / 'build.json').is_file() or (DEST / f'{NAME}.p01.hdf').exists():
        raise RuntimeError('A verified, uncomputed build is required')
    project_path = SCRATCH if stage == 'preflight' else DEST
    project = init_ras_project(str(project_path), '7.0.1')
    stopped = threading.Event()
    timer = threading.Timer((STOP_AT - datetime.now(timezone.utc)).total_seconds(), cutoff, args=(project, stopped))
    timer.daemon = True
    timer.start()
    try:
        if stage == 'build':
            corridor = alignment()
            dem = OUT / 'lower_dikhow_dem.tif'
            info = make_dem(dem, corridor)
            terrain = RasTerrain.create_terrain_from_rasters([dem], DEST / 'Terrain', 'Terrain',
                                                             units='Meters', hecras_version='7.0.1')
            layers = gpd.read_file(ALIGNMENT, layer='lines').set_index('feature')
            face = layers.loc['candidate existing external mesh face', 'geometry']
            bc = [p.coords[0] for p in (face.interpolate(.05, normalized=True), face.interpolate(.95, normalized=True))]
            GeomBcLines.add_bc_lines(DEST / f'{NAME}.g01', [dict(name='Outlet_West', storage_area=AREA, coordinates=bc)],
                                     replace_existing=True)
            RasMap.set_geometry_association('01', terrain_hdf_path=terrain, ras_object=project, validate=False)
            pre = GeomPreprocessor.run_geometry_preprocessor('01', ras_object=project, clear_geompre=True,
                                                              force=True, geometry_only=True)
            if not pre.success:
                raise RuntimeError(f'Native preprocessing failed: {pre.error or pre.first_error_line}')
            save('design.json', info)
            print(json.dumps(info, indent=2), flush=True)
        elif stage == 'preflight':
            completed = RasCmdr.compute_plan('01', ras_object=project, verify=True, dialog_watchdog=False)
            if not completed or stopped.is_set():
                raise RuntimeError('Native scratch simulation did not complete')
            info = make_dem(None, alignment())
            info.update(verify_geometry(SCRATCH / f'{NAME}.p01.hdf'))
            for name in ('rain_grid.nc', f'{NAME}.p01', f'{NAME}.u01'):
                if hashlib.sha256((SOURCE / name).read_bytes()).digest() != hashlib.sha256((DEST / name).read_bytes()).digest():
                    raise ValueError(f'Fixed input {name} changed')
            if not stopped.is_set():
                save('build.json', info)
                print(json.dumps(info, indent=2), flush=True)
        else:
            started = time.monotonic()
            computed = RasCmdr.compute_plan('01', ras_object=project, verify=True, dialog_watchdog=False)
            if not computed or stopped.is_set():
                raise RuntimeError('August outlet run did not complete')
            print(f'August outlet run finished in {time.monotonic() - started:.1f}s', flush=True)
    finally:
        timer.cancel()
        if stopped.is_set():
            timer.join(timeout=15)
    if stage == 'run' and not stopped.is_set() and datetime.now(timezone.utc) < STOP_AT:
        evaluate()


def scene_inputs(tif, pre_tif, scorer):
    with rasterio.open(tif) as src, rasterio.open(pre_tif) as pre:
        if (src.shape, src.crs, src.transform) != (pre.shape, pre.crs, pre.transform):
            raise ValueError('GFM grids differ')
        observed, prewater, crs = src.read(1), pre.read(1), src.crs
        shape, transform = src.shape, src.transform
    with h5py.File(CONTROL) as f:
        mesh = f[GEO]
        bounds = mesh['Cells FacePoint Indexes'][:]
        vertices = mesh['FacePoints Coordinate'][:]
    real = (bounds >= 0).sum(axis=1) >= 3
    from pyproj import Transformer
    east, north = Transformer.from_crs(32646, crs, always_xy=True).transform(*vertices.T)
    projected = np.c_[east, north]
    polygons = [(Polygon(projected[bounds[cell][bounds[cell] >= 0]]), int(cell)) for cell in np.flatnonzero(real)]
    owner = rasterize(polygons, out_shape=shape, transform=transform, fill=-1, dtype='int32')
    local = gpd.GeoSeries([alignment().buffer(10000)], crs=32646).to_crs(crs).iloc[0]
    within = rasterize([(local, 1)], out_shape=shape, transform=transform, dtype='uint8').astype(bool)
    z = scorer.raw_z(tif, 0).reshape(shape)
    valid = (owner >= 0) & (observed != 255) & (prewater != 1) & np.isfinite(z)
    return dict(real=real, score_inputs=(owner, z, observed, valid, within))


def extent_scores(wse, owner, z, observed, valid, within):
    wet = wse[np.maximum(owner, 0)] - z > .1
    scores = {}
    for region, select in [('scene', valid), ('local_10km', valid & within)]:
        h = np.count_nonzero(select & (observed == 1) & wet)
        m = np.count_nonzero(select & (observed == 1) & ~wet)
        fa = np.count_nonzero(select & (observed == 0) & wet)
        if h + m == 0:
            raise ValueError(f'No observed flooded pixels in the {region} mask')
        scores[region] = dict(CSI=float(h / (h + m + fa)), area_ratio=float((h + fa) / (h + m)),
                              valid_km2=int(select.sum()) * .0004, hits_km2=h * .0004,
                              misses_km2=m * .0004, false_alarms_km2=fa * .0004)
    return scores


def august_gauge_rises(surfaces):
    readings = pd.read_csv(OUT / 'august_cwc_hourly.csv', parse_dates=['utc'])
    mapping = pd.read_csv(RESULTS / 'gauge_mapping_audit.csv')
    mapping = mapping[mapping.run == 'IMERG_grid'].set_index('station').containing_cell
    start = pd.Timestamp('2026-08-15 00:30')
    rows = []
    for station, cell in mapping.items():
        observed = readings[(readings.gauge == station.lower()) & (readings.utc >= start)].set_index('utc').stage_m
        stop = observed.idxmax()
        rise = float(observed.loc[stop] - observed.loc[start])
        times = [(stamp - START).total_seconds() / 3600 for stamp in (start, stop)]
        for arm, wse in surfaces.items():
            levels = np.interp(times, np.arange(len(wse)), wse[:, int(cell)])
            simulated = float(levels[1] - levels[0])
            rows.append(dict(station=station, arm=arm, baseline_utc=start, observed_peak_utc=stop,
                             observed_rise_m=rise, modeled_rise_m=simulated, absolute_rise_error_m=abs(simulated-rise)))
    if len(rows) != 4 * len(surfaces):
        raise ValueError('Expected the four fixed August gauge comparisons')
    result = pd.DataFrame(rows)
    result.to_csv(OUT / 'august_gauge_rise_scores.csv', index=False)
    return result.groupby('arm').absolute_rise_error_m.mean().to_dict()


def evaluate():
    scorer = load_score()
    scene, scene_time = scorer.SCENES['2026-08-20']
    tif = next(scorer.GFM.glob(f'*{scene}*_flood.tif'))
    pre_tif = next(scorer.GFM.glob('*pre_2026-07-05*_flood.tif'))
    candidate = DEST / f'{NAME}.p01.hdf'
    native = verify_geometry(candidate)
    inputs = scene_inputs(tif, pre_tif, scorer)
    real = inputs['real']
    comparisons, native_rain, metrics, surfaces = {}, {}, {}, {}
    for arm, path in [('control', CONTROL), ('outlet', candidate)]:
        with h5py.File(path) as f:
            times = scorer.hdf_times(f).as_unit('ns')
            if not times.equals(pd.date_range(START, END, freq='h')):
                raise ValueError(f'{arm} has incomplete outputs')
            series = f[f'{SERIES}/2D Flow Areas/{AREA}']
            surface = series['Water Surface'][:]
            if not np.isfinite(surface[:, real]).all():
                raise ValueError(f'{arm} has invalid water levels')
            surfaces[arm] = surface
            native_rain[arm] = series['Cell Cumulative Precipitation Depth'][:, real]
            boundary = f[f'{SERIES}/Boundary Conditions/Outlet_West']
            flow = boundary[:, list(boundary.attrs['Columns']).index(b'Flow')]
            volume = f['Results/Unsteady/Summary/Volume Accounting'].attrs
            metrics[arm] = dict(mass_error_pct=float(volume['Error Percent']),
                                outlet_peak_abs_m3s=float(np.max(abs(flow))), hourly_outputs=len(times),
                                total_outflow_Mm3=float(volume['Total Boundary Flux of Water Out']) / 1000,
                                ending_storage_Mm3=float(volume['Volume Ending']) / 1000)
            index = int(np.argmin(abs(times - pd.Timestamp(scene_time))))
        comparisons[arm] = extent_scores(surface[index], *inputs['score_inputs'])
    np.testing.assert_array_equal(native_rain['control'], native_rain['outlet'])
    gain = {r: comparisons['outlet'][r]['CSI'] - comparisons['control'][r]['CSI'] for r in ('scene', 'local_10km')}
    metrics['outlet'].update(native)
    checks = dict(local_CSI_gain_at_least_002=gain['local_10km'] >= .02, scene_CSI_decline_no_more_than_001=gain['scene'] >= -.01,
                  mass_error_below_01pct=abs(metrics['outlet']['mass_error_pct']) < .1,
                  nonzero_native_outlet_flow=metrics['outlet']['outlet_peak_abs_m3s'] > 0)
    gate = comparisons['outlet']['scene']
    verdict = dict(scene_utc=scene_time, comparison=comparisons, CSI_gain=gain, native=metrics, checks=checks,
                   pilot_pass=all(checks.values()), original_extent_thresholds_met=gate['CSI'] >= .30 and .5 <= gate['area_ratio'] <= 2.)
    if (OUT / 'august_cwc_hourly.csv').is_file():
        verdict['mean_absolute_gauge_rise_error_m'] = august_gauge_rises(surfaces)
    save('hydraulic_verdict.json', verdict)
    print(json.dumps(verdict, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['build', 'preflight', 'run', 'score'])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage == 'score':
        evaluate()
    else:
        native_work(args.stage)
