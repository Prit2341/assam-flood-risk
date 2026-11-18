"""Preflight centroid-sampled roughness in the compiled face tables of an E6 clone."""

import hashlib
import json
from pathlib import Path
import shutil

import h5py
import numpy as np
import pandas as pd
import rasterio


BASE = Path(__file__).resolve().parents[2] / 'digital_twin/sivasagar'
SOURCE = BASE / 'hecras_c600_d4_grid_intensityloss'
DEST = BASE / 'hecras_c600_d4_grid_landcoverroughness_faces'
OUT = BASE / 'results/landcover_roughness'
GEO = 'Geometry/2D Flow Areas/Sivasagar_Domain'
NAME = 'Sivasagar_2D'
E6_HDF = BASE / 'results/c600_d4_gridintensityloss_r30_0705_432h.p01.hdf'
IGNORE = shutil.ignore_patterns('*.p01.hdf', '*.tmp.hdf', '*.b01', '*.bco01', '*.ic.o01', '*.x01', '*.log')


def native_roughness(geometry):
    """Resolve WorldCover category values at real cell centers and internal face midpoints."""
    adjacent = geometry['Faces Cell Indexes'][:]
    real = (geometry['Cells FacePoint Indexes'][:] >= 0).sum(axis=1) >= 3
    internal = (adjacent >= 0).all(axis=1) & real[np.maximum(adjacent, 0)].all(axis=1)
    points = geometry['FacePoints Coordinate'][:][geometry['Faces FacePoint Indexes'][:][internal]].mean(axis=1)
    centers = geometry['Cells Center Coordinate'][:][real]
    with h5py.File(BASE / 'hecras_c600_d4_lcn/LandCover/LandCover.hdf') as table:
        values = {row['Name']: row['ManningsN'] for row in table['Variables'][:]}
        classes = {int(row['ID']): values[row['Name']] for row in table['Raster Map'][:]}
    classes[0] = .04
    with rasterio.open(BASE / 'data/worldcover_100m.tif') as raster:
        if raster.crs.to_epsg() != 32646:
            raise ValueError('WorldCover and the control mesh must both use UTM zone 46N')
        row, col = rasterio.transform.rowcol(raster.transform, *np.concatenate((points, centers)).T)
        if row.min() < 0 or col.min() < 0 or row.max() >= raster.height or col.max() >= raster.width:
            raise ValueError('The WorldCover raster does not cover the internal mesh')
        coefficients = np.array([classes[int(code)] for code in raster.read(1)[row, col]], dtype='float32')
    return real, internal, coefficients[:len(points)], coefficients[len(points):]


def replaced_face_values(geometry, internal, face_n):
    original = geometry['Faces Area Elevation Values']
    if original.attrs['Column'][3] != b"Manning's n":
        raise ValueError('Unexpected native face-table roughness column')
    result = original[:, 3]
    info = geometry['Faces Area Elevation Info'][:][internal]
    if (info[:, 1] <= 0).any():
        raise ValueError('An internal face is missing its hydraulic property table')
    for (start, count), coefficient in zip(info, face_n):
        result[start:start + count] = coefficient
    return result


def verify_geometry(reference, candidate):
    with h5py.File(reference) as base, h5py.File(candidate) as changed:
        original, native = base[GEO], changed[GEO]
        for key in ('Cells FacePoint Indexes', 'FacePoints Coordinate', 'Faces Cell Indexes', 'Faces FacePoint Indexes',
                    'Cells Minimum Elevation', 'Faces Minimum Elevation', 'Cells Volume Elevation Info',
                    'Cells Volume Elevation Values', 'Faces Area Elevation Info'):
            np.testing.assert_array_equal(original[key][:], native[key][:], err_msg=key)
        np.testing.assert_array_equal(original['Faces Area Elevation Values'][:, :3],
                                      native['Faces Area Elevation Values'][:, :3])
        real, internal, face_n, cell_n = native_roughness(original)
        np.testing.assert_array_equal(native['Faces Area Elevation Values'][:, 3],
                                      replaced_face_values(original, internal, face_n))
        np.testing.assert_array_equal(native["Cells Center Manning's n"][:][real], cell_n)
        unique, counts = np.unique(np.round(face_n, 6), return_counts=True)
        if len(unique) < 3 or unique[0] >= .04 or unique[-1] <= .04:
            raise ValueError('Expected both lower and higher Manning roughness on internal faces')
        return dict(real_cells=int(real.sum()), real_internal_faces=int(internal.sum()),
                    native_faces_by_n={f'{n:.6g}': int(count) for n, count in zip(unique, counts)})


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    from hecras_io import set_simulation_window
    from ras_commander import RasCmdr, init_ras_project

    scratch = DEST.with_name(f'{DEST.name}_preflight')
    if DEST.exists() or scratch.exists():
        raise FileExistsError('Refusing to replace an existing roughness pilot project')
    shutil.copytree(SOURCE, DEST, ignore=IGNORE)
    with h5py.File(DEST / f'{NAME}.g01.hdf', 'r+') as hdf:
        native = hdf[GEO]
        real, internal, face_n, cell_n = native_roughness(native)
        native['Faces Area Elevation Values'][:, 3] = replaced_face_values(native, internal, face_n)
        centers = native["Cells Center Manning's n"][:]
        centers[real] = cell_n
        native["Cells Center Manning's n"][:] = centers
    fixed = [Path('rain_grid.nc'), Path(f'{NAME}.g01'), Path(f'{NAME}.u01'),
             Path(f'{NAME}.u01.hdf'), Path(f'{NAME}.p01')]
    fixed.extend(p.relative_to(SOURCE) for p in (SOURCE / 'Terrain').rglob('*') if p.is_file())
    if any(sha256(SOURCE / p) != sha256(DEST / p) for p in fixed):
        raise ValueError('A fixed rainfall, terrain, flow or plan input changed')
    verify_geometry(E6_HDF, DEST / f'{NAME}.g01.hdf')
    shutil.copytree(DEST, scratch, ignore=IGNORE)
    start = pd.Timestamp('2026-07-05 00:00')
    set_simulation_window(scratch / f'{NAME}.p01', start, start + pd.Timedelta(hours=4))
    ras = init_ras_project(str(scratch), '7.0.1')
    completed = RasCmdr.compute_plan('01', ras_object=ras, verify=True, dialog_watchdog=False)
    if not completed:
        raise RuntimeError('Roughness preflight did not finish')
    summary = verify_geometry(E6_HDF, scratch / f'{NAME}.p01.hdf')
    OUT.mkdir(exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
