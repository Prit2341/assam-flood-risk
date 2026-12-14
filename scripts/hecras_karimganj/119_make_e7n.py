"""District E7 teacher: copy hecras_c600_d4 -> hecras_c600_d4_e7n and write E7 WorldCover roughness (same method as Sivasagar E7: face n at internal face midpoints
and cell-centre n from ESA WorldCover 100 m, Manning table from the Sivasagar land-cover layer) into g01.hdf. No calibration.
  python scripts/hecras_karimganj/119_make_e7n.py [district]"""
import shutil, sys
from pathlib import Path
import h5py, numpy as np, rasterio
D = sys.argv[1] if len(sys.argv) > 1 else 'karimganj'; DC = D.capitalize()
BASE = Path(__file__).resolve().parents[2] / f'digital_twin/{D}'; SIV = BASE.parent / 'sivasagar'
SRC, DST = BASE / 'hecras_c600_d4', BASE / 'hecras_c600_d4_e7n'; GEO = f'Geometry/2D Flow Areas/{DC}_Domain'
if DST.exists(): shutil.rmtree(DST)
shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns('*.p01.hdf', '*.u01.hdf', '*.tmp.hdf', '*.b01', '*.bco01', '*.ic.o01', '*.x01', '*.log', '*.bak'))
with h5py.File(SIV / 'hecras_c600_d4_lcn/LandCover/LandCover.hdf') as t:
    values = {r['Name']: r['ManningsN'] for r in t['Variables'][:]}; classes = {int(r['ID']): values[r['Name']] for r in t['Raster Map'][:]}
classes[0] = .04
with h5py.File(DST / f'{DC}_2D.g01.hdf', 'r+') as hdf:
    g = hdf[GEO]; adj = g['Faces Cell Indexes'][:]
    real = (g['Cells FacePoint Indexes'][:] >= 0).sum(axis=1) >= 3
    internal = (adj >= 0).all(axis=1) & real[np.maximum(adj, 0)].all(axis=1)
    pts = g['FacePoints Coordinate'][:][g['Faces FacePoint Indexes'][:][internal]].mean(axis=1); ctr = g['Cells Center Coordinate'][:][real]
    with rasterio.open(BASE / 'data/worldcover_100m.tif') as r:
        rr, cc = rasterio.transform.rowcol(r.transform, *np.concatenate((pts, ctr)).T)
        assert min(rr) >= 0 and min(cc) >= 0 and max(rr) < r.height and max(cc) < r.width, 'WorldCover does not cover the mesh'
        coef = np.array([classes[int(v)] for v in r.read(1)[rr, cc]], dtype='float32')
    face_n, cell_n = coef[:len(pts)], coef[len(pts):]
    orig = g['Faces Area Elevation Values']
    assert orig.attrs['Column'][3] == b"Manning's n"
    res = orig[:, 3]; info = g['Faces Area Elevation Info'][:][internal]
    assert (info[:, 1] > 0).all(), 'internal face without property table'
    for (s, n), c in zip(info, face_n): res[s:s + n] = c
    g['Faces Area Elevation Values'][:, 3] = res
    c = g["Cells Center Manning's n"][:]; c[real] = cell_n; g["Cells Center Manning's n"][:] = c
    u, n = np.unique(np.round(face_n, 3), return_counts=True); print('real cells', int(real.sum()), 'internal faces', int(internal.sum()), dict(zip(map(float, u), map(int, n))))
