"""Check the official Jhanji breach location against saved meshes and July 22 GFM."""

import json
from pathlib import Path

import geopandas as gpd
import h5py
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree


ROOT = Path(__file__).resolve().parents[3]
TWIN = ROOT / 'digital_twin/sivasagar'
GFM = ROOT / 'data/gfm_validation/Sivasagar'
GEO = 'Geometry/2D Flow Areas/Sivasagar_Domain'
LAT = 26 + 52 / 60 + 55.89 / 3600
LON = 94 + 29 / 60 + 17.98 / 3600
RADII_M = [250, 500, 1000, 2000]


def mesh_polygons(case):
    path = TWIN / f'hecras_c600_d4_grid_{case}/Sivasagar_2D.p01.hdf'
    with h5py.File(path) as output:
        mesh = output[GEO]
        face_indices = mesh['Cells FacePoint Indexes'][:]
        xy = mesh['FacePoints Coordinate'][:]
    return [Polygon(xy[row[row >= 0]]) for row in face_indices if (row >= 0).sum() >= 3]


def main():
    point = Point(*Transformer.from_crs(4326, 32646, always_xy=True).transform(LON, LAT))
    domain = gpd.read_file(TWIN / 'data/boundary_utm46n.gpkg').to_crs(32646).geometry.union_all()
    result = {
        'reported_breach': {'lat': LAT, 'lon': LON, 'width_m': 50, 'time_ist': '2026-07-20T19:30:00+05:30'},
        'prep_watershed_covers_point': bool(domain.covers(point)),
        'distance_to_prep_watershed_boundary_m': domain.boundary.distance(point),
        'meshes': {},
    }
    for case in ['imerg', 'channelc3fast', 'rawimergd1']:
        cells = mesh_polygons(case)
        tree = STRtree(cells)
        nearest = cells[tree.nearest(point)]
        result['meshes'][case] = {
            'polygon_count': len(cells),
            'mesh_covers_point': bool(nearest.covers(point)),
            'distance_to_nearest_cell_m': nearest.distance(point),
        }
        if case == 'imerg':
            local_cells = [cells[i] for i in tree.query(point.buffer(max(RADII_M)))]

    scene = next(GFM.glob('*near_peak_b_2026-07-22*_flood.tif'))
    prewater = next(GFM.glob('*pre_2026-07-05*_flood.tif'))
    # Reproject native vertices before rasterizing, as in the registered scorer.
    with rasterio.open(scene) as obs, rasterio.open(prewater) as pre:
        assert (obs.crs, obs.transform, obs.shape) == (pre.crs, pre.transform, pre.shape)
        to_scene = Transformer.from_crs(32646, obs.crs, always_xy=True)
        sx, sy = to_scene.transform(point.x, point.y)
        window = rasterio.windows.from_bounds(sx - 2200, sy - 2200, sx + 2200, sy + 2200, obs.transform)
        window = window.round_offsets().round_lengths().intersection(rasterio.windows.Window(0, 0, obs.width, obs.height))
        observed = obs.read(1, window=window)
        exclude = pre.read(1, window=window) == 1
        transform = obs.window_transform(window)
        polygons = [Polygon(np.column_stack(to_scene.transform(*np.asarray(cell.exterior.coords).T))) for cell in local_cells]
        covered = rasterize(polygons, out_shape=observed.shape, transform=transform, dtype='uint8').astype(bool)
        rows, cols = np.indices(observed.shape)
        x, y = rasterio.transform.xy(transform, rows, cols)
        px, py = Transformer.from_crs(obs.crs, 32646, always_xy=True).transform(x, y)
        distance = np.hypot(px - point.x, py - point.y).reshape(observed.shape)
        result['gfm_neighborhood'] = []
        for radius in RADII_M:
            valid = (distance <= radius) & (observed != 255) & ~exclude
            flooded = valid & (observed == 1)
            result['gfm_neighborhood'].append({
                'radius_m': radius,
                'valid_pixels': int(valid.sum()),
                'flood_pixels_in_control_mesh': int((flooded & covered).sum()),
                'flood_pixels_outside_control_mesh': int((flooded & ~covered).sum()),
            })
    result['gfm_limit'] = 'Proximity only. Counts do not assign flood source or change registered score masks.'
    payload = json.dumps(result, indent=2) + '\n'
    Path(__file__).with_name('jhanji_breach_mesh_check.json').write_text(payload, encoding='utf-8')
    print(payload)


if __name__ == '__main__':
    main()
