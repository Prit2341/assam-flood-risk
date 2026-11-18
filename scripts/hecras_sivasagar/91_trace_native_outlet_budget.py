"""Trace saved native face volumes across the August model's tributary and lowland cells."""

import argparse
import importlib.util
import json
from pathlib import Path

import geopandas as gpd
import h5py
import numpy as np
import pandas as pd
from shapely import contains_xy


spec = importlib.util.spec_from_file_location('stage_trial', Path(__file__).with_name('90_test_dikhow_stage.py'))
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)
pilot = trial.pilot
STORAGE = ('Dikhow surveyed bridge', 'Disang SWORD 45270000171', 'outside both upstream masks', 'external boundary')


def reconstruct_volumes(geometry, water, real):
    area = geometry['Cells Surface Area'][:].astype(float)
    entries = geometry['Cells Volume Elevation Info'][:]
    values = geometry['Cells Volume Elevation Values'][:]
    result = np.zeros((len(water), len(area)))
    for cell in np.flatnonzero(real):
        start, count = entries[cell]
        table = values[start:start + count]
        level = water[:, cell]
        result[:, cell] = (np.interp(level, table[:, 0], table[:, 1], left=0)
                           + np.maximum(level - table[-1, 0], 0) * area[cell])
    return result, area


def trace(path, scratch):
    scorer = pilot.load_score()
    with h5py.File(path) as hdf:
        geo = hdf[pilot.GEO]
        base = hdf[f'{pilot.SERIES}/2D Flow Areas/{pilot.AREA}']
        times = scorer.hdf_times(hdf).as_unit('ns')
        expected = pd.date_range(pilot.START, pilot.START + pd.Timedelta(hours=4) if scratch else pilot.END, freq='h')
        if not times.equals(expected):
            raise ValueError('Native results have an incomplete hourly timeline')
        token, scene_time = scorer.SCENES['2026-08-20']
        index = len(times) - 1 if scratch else int(np.argmin(abs(times - pd.Timestamp(scene_time))))
        cumulative = base['Face Cumulative Volume']
        if cumulative.attrs['Units'] != b'm^3' or cumulative.attrs['Orientation'] != b'Normal':
            raise ValueError('Unexpected face transport units or orientation')
        face = cumulative[index, :].astype(float) - cumulative[0, :].astype(float)
        surface = base['Water Surface'][[0, index], :]
        real = (geo['Cells FacePoint Indexes'][:] >= 0).sum(axis=1) >= 3
        volume, area = reconstruct_volumes(geo, surface, real)
        rain_table = base['Cell Cumulative Precipitation Depth']
        rain = (rain_table[index, :].astype(float) - rain_table[0, :].astype(float)) * area / 1000
        xy = geo['Cells Center Coordinate'][:]
        edges = np.where(geo['Faces Cell Indexes'][:] < 0, len(real), geo['Faces Cell Indexes'][:])
        reported_volume = float(base['Computations/Volume'][index, 0]) * 1000
        accounting = hdf['Results/Unsteady/Summary/Volume Accounting'].attrs
        boundary_net_Mm3 = (float(accounting['Total Boundary Flux of Water Out'])
                            - float(accounting['Total Boundary Flux of Water In'])
                            + float(accounting['Precipitation Excess (1000 m^3)'])) / 1000
        end_face = float(cumulative[-1, pilot.TARGET_FACE] - cumulative[0, pilot.TARGET_FACE]) / 1e6

    left, right = edges.T
    inbound = (np.bincount(right, weights=face, minlength=len(real) + 1)
               - np.bincount(left, weights=face, minlength=len(real) + 1))[:-1]
    delta = volume[1] - volume[0]
    residual = (delta - rain - inbound)[real]
    if abs(end_face - boundary_net_Mm3) > .0001:
        raise ValueError('Native outlet face does not match the reported water balance')
    if abs(volume[1].sum() - reported_volume) > max(reported_volume * .01, 1):
        raise ValueError('Reconstructed cell volumes differ from native volume')
    if abs(residual).sum() > max(.02 * (volume[0].sum() + rain[real].sum()), 1):
        raise ValueError('Face signs and reconstructed volume do not close the cell budget')

    report = dict(model_time_utc=str(times[index]), maximum_cell_balance_error_m3=float(abs(residual).max()),
                  aggregate_cell_balance_error_Mm3=float(residual.sum() / 1e6),
                  summed_absolute_cell_balance_error_Mm3=float(abs(residual).sum() / 1e6),
                  reconstructed_initial_storage_Mm3=float(volume[0].sum() / 1e6),
                  reconstructed_storage_Mm3=float(volume[1].sum() / 1e6),
                  native_storage_Mm3=reported_volume / 1e6,
                  final_outlet_face_volume_Mm3=end_face, final_reported_net_outlet_volume_Mm3=boundary_net_Mm3)
    if not scratch:
        polygons = gpd.read_file(pilot.OUT / 'merit_basin_comparison.gpkg').set_index('outlet')
        zone = np.full(len(real) + 1, 3)
        zone[np.flatnonzero(real)] = 2
        for i, name in enumerate(STORAGE[:2]):
            code = contains_xy(polygons.loc[name, 'geometry'], *xy.T) & real
            zone[np.flatnonzero(code)] = i
        crossings = np.zeros((4, 4))
        np.add.at(crossings, (zone[left], zone[right]), face / 1e6)
        net = crossings - crossings.T
        report['net_from_row_to_column_Mm3'] = {
            name: dict(zip(STORAGE, row.tolist())) for name, row in zip(STORAGE, net)
        }

        tif = next(scorer.GFM.glob(f'*{token}*_flood.tif'))
        pre = next(scorer.GFM.glob('*pre_2026-07-05*_flood.tif'))
        owner, land, observed, valid, near = pilot.scene_inputs(tif, pre, scorer)['score_inputs']
        extra = valid & near & (observed == 0) & ((surface[1, np.maximum(owner, 0)] - land) > .1)
        target = np.zeros(len(real) + 1, dtype=bool)
        target[np.unique(owner[extra])] = True
        entering = ~target[left] & target[right]
        leaving = target[left] & ~target[right]
        source = (np.bincount(zone[left][entering], weights=face[entering], minlength=4)
                  - np.bincount(zone[right][leaving], weights=face[leaving], minlength=4)) / 1e6
        if abs(source.sum() - inbound[target[:-1]].sum() / 1e6) > .000001:
            raise ValueError('Model-only region net influx does not match cell sum')
        report['local_model_only_cells'] = dict(cells=int(target.sum()), valid_model_only_area_km2=int(extra.sum()) * .0004,
                                                net_inflow_at_target_face_by_source_region_Mm3=dict(zip(STORAGE, source.tolist())),
                                                storage_change_Mm3=float(delta[target[:-1]].sum() / 1e6),
                                                direct_rain_Mm3=float(rain[target[:-1]].sum() / 1e6))
    return report


def verify_replay(path):
    pilot.verify_geometry(path)
    reference = pilot.DEST / f'{pilot.NAME}.p01.hdf'
    block = f'{pilot.SERIES}/2D Flow Areas/{pilot.AREA}'
    with h5py.File(reference) as original, h5py.File(path) as replay:
        old, new = original[block], replay[block]
        real = (original[pilot.GEO]['Cells FacePoint Indexes'][:] >= 0).sum(axis=1) >= 3
        np.testing.assert_array_equal(old['Cell Cumulative Precipitation Depth'][:][:, real],
                                      new['Cell Cumulative Precipitation Depth'][:][:, real])
        difference = float(np.max(abs(old['Water Surface'][:][:, real] - new['Water Surface'][:][:, real])))
    if not np.isfinite(difference) or difference > .001:
        raise ValueError(f'Water surface changed by {difference:.6f} m in the output-only repeat')
    return difference


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument('--scratch', action='store_true')
    stage.add_argument('--normal-replay', action='store_true')
    args = parser.parse_args()
    folder = trial.SCRATCH if args.scratch else trial.NORMAL_REPLAY if args.normal_replay else trial.DEST
    path = folder / f'{pilot.NAME}.p01.hdf'
    data = trace(path, args.scratch)
    if args.normal_replay:
        data['maximum_water_surface_difference_vs_normal_control_m'] = verify_replay(path)
    filename = ('face_budget_preflight.json' if args.scratch else 'face_budget_normal_replay.json'
                if args.normal_replay else 'face_budget_august.json')
    output = json.dumps(data, indent=2)
    (trial.OUT / filename).write_text(output, encoding='utf-8')
    print(output, flush=True)
