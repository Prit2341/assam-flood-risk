"""District masks on the Kopili pixel map grid (same window/transform as 121_make_pixmap.py). Nagaon and Marigaon (= Morigaon) polygons from data/boundaries/assam_districts.geojson.
Writes digital_twin/kopili/data/district_masks.npz (bool arrays nagaon, morigaon, same shape as the pixmap)."""
from pathlib import Path
import numpy as np, rasterio, geopandas as gpd
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
R = Path(__file__).resolve().parents[2]; B = R / 'digital_twin/kopili'
poly = gpd.read_file(B / 'data/boundary_utm46n.gpkg').geometry.iloc[0]
with rasterio.open(B / 'data/dem_mosaic.tif') as r:
    w = from_bounds(*poly.bounds, transform=r.transform).round_offsets().round_lengths(); T = r.window_transform(w); crs = r.crs
shape = (int(w.height), int(w.width))
g = gpd.read_file(R / 'data/boundaries/assam_districts.geojson').to_crs(crs); out = {}
for key, nm in (('nagaon', 'Nagaon'), ('morigaon', 'Marigaon')):
    p = g[g.dtname == nm].geometry.unary_union
    out[key] = geometry_mask([p], out_shape=shape, transform=T, invert=True); print(key, shape, 'px', int(out[key].sum()), 'approx km2 (30 m)', round(out[key].sum() * 9e-4))
np.savez_compressed(B / 'data/district_masks.npz', **out)
