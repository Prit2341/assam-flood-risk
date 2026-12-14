"""Pixel map for student scoring (replaces the satellite-scene cache of 05_score.py): 30 m FABDEM pixels over the model domain; cid = nearest real HEC-RAS cell centre,
z = raw (unburned) FABDEM terrain, dom = inside the domain polygon. python 121_make_pixmap.py <district> <Name> <project_dir>"""
import sys
from pathlib import Path
import numpy as np, rasterio, h5py, geopandas as gpd
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from scipy.spatial import cKDTree
d, N, proj = sys.argv[1:4]; B = Path(__file__).resolve().parents[2] / f'digital_twin/{d}'
poly = gpd.read_file(B / 'data/boundary_utm46n.gpkg').geometry.iloc[0]
with h5py.File(B / proj / f'{N}_2D.g01.hdf') as f:
    g = f[f'Geometry/2D Flow Areas/{N}_Domain']; real = (g['Cells FacePoint Indexes'][:] >= 0).sum(axis=1) >= 3; xy = g['Cells Center Coordinate'][:][real]
print('real cells', len(xy))
with rasterio.open(B / 'data/dem_mosaic.tif') as r:
    w = from_bounds(*poly.bounds, transform=r.transform).round_offsets().round_lengths(); z = r.read(1, window=w).astype('float32'); T = r.window_transform(w); nod = r.nodata
dom = geometry_mask([poly], out_shape=z.shape, transform=T, invert=True)
z = np.where((z == nod) | (z < -1000), np.nan, z)
rows, cols = np.nonzero(dom); X, Y = T * (cols + .5, rows + .5)
_, idx = cKDTree(xy).query(np.c_[X, Y], workers=4)
cid = np.full(z.shape, len(xy), dtype='int32'); cid[rows, cols] = idx
out = B / f'data/pixmap_{N}_2026_near_peak_a_2026-07-17_flood_26814.npz'
np.savez_compressed(out, cid=cid, z=z, dom=dom); print(out.name, z.shape, 'domain px', int(dom.sum()), 'valid z', int(np.isfinite(z[dom]).sum()))
