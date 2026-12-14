"""Diagnostic only (no run, no verdict change): where do the 17/22 Jul false alarms sit, E7 vs H4?
Splits model-wet/GFM-dry pixels by MERIT catchment part (Dikhow bridge, Disang SWORD, rest) and by distance to
HydroRIVERS reaches (Brahmaputra = largest upland area; other rivers >= 500 km2 upland).
  python scripts/hecras_sivasagar/138_fa_anatomy_h4.py
"""
from pathlib import Path
import importlib.util, json
import h5py, numpy as np, pandas as pd, rasterio, geopandas as gpd
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt
from pyproj import Transformer
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[2]; B = ROOT / 'digital_twin/sivasagar'; R = B / 'results'; OUT = R / 'h4'
TS = 'Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series'; GEO = 'Geometry/2D Flow Areas/Sivasagar_Domain'
def module(f, n):
    s = importlib.util.spec_from_file_location(n, Path(__file__).with_name(f)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
score = module('05_score.py', 'score')
files = dict(control=R / 'c600_d4_gridlandcoverroughness_faces_r30_0705_432h.p01.hdf', h4=B / 'hecras_c600_d4_grid_1d2d_h4/Sivasagar_2D.p01.hdf')
basins = gpd.read_file(R / 'outlet_e8/merit_basin_comparison.gpkg')
riv = gpd.read_file(ROOT / 'data/hydrorivers/HydroRIVERS_v10_as_shp/HydroRIVERS_v10_as/HydroRIVERS_v10_as.shp', bbox=(93.8, 26.4, 95.6, 27.6)) \
    if (ROOT / 'data/hydrorivers/HydroRIVERS_v10_as_shp/HydroRIVERS_v10_as').exists() else \
    gpd.read_file(next((ROOT / 'data/hydrorivers/HydroRIVERS_v10_as_shp').rglob('*.shp')), bbox=(93.8, 26.4, 95.6, 27.6))
rows = []
for scene in ['2026-07-17', '2026-07-22']:
    tag, when = score.SCENES[scene]; tif = next(score.GFM.glob(f'*{tag}*_flood.tif'))
    with rasterio.open(tif) as src: obs, shape, tr, crs = src.read(1).ravel(), src.shape, src.transform, src.crs
    with rasterio.open(next(score.GFM.glob('*pre_2026-07-05*_flood.tif'))) as src: pre = src.read(1).ravel()
    z = score.raw_z(tif, 0); valid = (obs != 255) & (pre != 1) & np.isfinite(z)
    part = np.zeros(shape, 'int8')
    for k, geom in enumerate(basins.to_crs(crs).geometry, 1): part = np.maximum(part, rasterize([(geom, k)], out_shape=shape, transform=tr, fill=0, dtype='int8'))
    part = part.ravel(); names = {0: 'rest', 1: 'Dikhow bridge basin', 2: 'Disang SWORD basin', 3: 'Dehing north'}
    r = riv.to_crs(crs); big = r[r.UPLAND_SKM >= r.UPLAND_SKM.max() * .5]; oth = r[(r.UPLAND_SKM >= 500) & ~r.index.isin(big.index)]
    px = abs(tr.a)
    dist = {}
    for lab, sub in [('brahmaputra', big), ('river500', oth)]:
        m = rasterize([(g, 1) for g in sub.geometry], out_shape=shape, transform=tr, fill=0, dtype='uint8', all_touched=True)
        dist[lab] = (distance_transform_edt(m == 0) * px).ravel()  # crs units
    outputs = {}
    for arm, path in files.items():
        with h5py.File(path) as f:
            g = f[GEO]; ids = g['Cells FacePoint Indexes'][:]; real = np.flatnonzero((ids >= 0).sum(axis=1) >= 3)
            xy = g['FacePoints Coordinate'][:]; x, y = Transformer.from_crs(32646, crs, always_xy=True).transform(xy[:, 0], xy[:, 1]); xy = np.c_[x, y]
            owner = rasterize([(Polygon(xy[ids[c][ids[c] >= 0]]), int(c)) for c in real], out_shape=shape, transform=tr, fill=-1, dtype='int32').ravel()
            times = score.hdf_times(f); i = int(np.argmin(abs(times - pd.Timestamp(when))))
            wse = f[f'{TS}/2D Flow Areas/Sivasagar_Domain/Water Surface'][i]
            valid &= owner >= 0; outputs[arm] = wse[np.maximum(owner, 0)] - z
    deg = 'deg' in str(crs).lower() or crs.is_geographic
    to_km = 111.0 if deg else 1e-3
    for arm, d in outputs.items():
        wet = d > .1; fa = valid & (obs == 0) & wet; hit = valid & (obs == 1) & wet
        for k, nm in names.items():
            sel = part == k
            rows.append(dict(scene=scene, arm=arm, split='basin', group=nm, fa_km2=fa[sel].sum() * .0004, hit_km2=hit[sel].sum() * .0004,
                             obs_km2=(valid & (obs == 1) & sel).sum() * .0004, fa_median_depth=float(np.median(d[fa & sel])) if (fa & sel).any() else None))
        for lab in ['brahmaputra', 'river500']:
            km = dist[lab] * to_km
            for lo, hi in [(0, 2), (2, 5), (5, 10), (10, 99)]:
                sel = (km >= lo) & (km < hi)
                rows.append(dict(scene=scene, arm=arm, split=f'dist_{lab}_km', group=f'{lo}-{hi}', fa_km2=fa[sel].sum() * .0004, hit_km2=hit[sel].sum() * .0004,
                                 obs_km2=(valid & (obs == 1) & sel).sum() * .0004, fa_median_depth=float(np.median(d[fa & sel])) if (fa & sel).any() else None))
df = pd.DataFrame(rows); df.to_csv(OUT / 'fa_anatomy.csv', index=False)
pd.set_option('display.width', 200); print(df.round(2).to_string(index=False))
