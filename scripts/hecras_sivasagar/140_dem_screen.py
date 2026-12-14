"""DEM go/no-go screen (registered TASK.md 10 Dec 2026). d = FABDEM - Copernicus GLO-30 on the 17 Jul GFM grid,
compared between E7 false-alarm, hit, miss and true-negative pixels.
  python scripts/hecras_sivasagar/140_dem_screen.py
"""
from pathlib import Path
import importlib.util, json
import h5py, numpy as np, pandas as pd, rasterio
from rasterio.merge import merge
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize
from pyproj import Transformer
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[2]; B = ROOT / 'digital_twin/sivasagar'; R = B / 'results'; OUT = R / 'dem_screen'; OUT.mkdir(exist_ok=True)
TS = 'Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series'; GEO = 'Geometry/2D Flow Areas/Sivasagar_Domain'
def module(f, n):
    s = importlib.util.spec_from_file_location(n, Path(__file__).with_name(f)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
score = module('05_score.py', 'score')
E7 = R / 'c600_d4_gridlandcoverroughness_faces_r30_0705_432h.p01.hdf'
tag, when = score.SCENES['2026-07-17']; tif = next(score.GFM.glob(f'*{tag}*_flood.tif'))
with rasterio.open(tif) as src: obs, shape, tr, crs = src.read(1).ravel(), src.shape, src.transform, src.crs
with rasterio.open(next(score.GFM.glob('*pre_2026-07-05*_flood.tif'))) as src: pre = src.read(1).ravel()
z = score.raw_z(tif, 0); valid = (obs != 255) & (pre != 1) & np.isfinite(z)

def onto_grid(paths):
    srcs = [rasterio.open(p) for p in paths]; arr, t = merge(srcs); c = srcs[0].crs; nod = srcs[0].nodata
    out = np.full(shape, np.nan, 'float32')
    reproject(arr[0].astype('float32'), out, src_transform=t, src_crs=c, dst_transform=tr, dst_crs=crs, src_nodata=nod, dst_nodata=np.nan, resampling=Resampling.bilinear)
    return out.ravel()
cop = onto_grid(sorted((ROOT / 'data/dem_upstream_sivasagar').glob('Copernicus_DSM*.tif')))
fab = onto_grid(sorted((ROOT / 'data/dem_fabdem_upstream_sivasagar').glob('fabdem_piece_*.tif')))
d = fab - cop
with h5py.File(E7) as f:
    g = f[GEO]; ids = g['Cells FacePoint Indexes'][:]; real = np.flatnonzero((ids >= 0).sum(axis=1) >= 3)
    xy = g['FacePoints Coordinate'][:]; x, y = Transformer.from_crs(32646, crs, always_xy=True).transform(xy[:, 0], xy[:, 1]); xy = np.c_[x, y]
    owner = rasterize([(Polygon(xy[ids[c][ids[c] >= 0]]), int(c)) for c in real], out_shape=shape, transform=tr, fill=-1, dtype='int32').ravel()
    times = score.hdf_times(f); i = int(np.argmin(abs(times - pd.Timestamp(when))))
    wse = f[f'{TS}/2D Flow Areas/Sivasagar_Domain/Water Surface'][i]
valid &= (owner >= 0) & np.isfinite(d)
wet = wse[np.maximum(owner, 0)] - z > .1
cls = dict(false_alarm=valid & (obs == 0) & wet, hit=valid & (obs == 1) & wet, miss=valid & (obs == 1) & ~wet, true_negative=valid & (obs == 0) & ~wet)
# Plain only (raw terrain < 110 m) as a second view, because the false alarms sit on the plain.
plain = z < 110
rows = []
for view, m in [('all', np.ones_like(valid)), ('plain_z_lt_110', plain)]:
    for k, s in cls.items():
        v = d[s & m]
        rows.append(dict(view=view, cls=k, km2=v.size * .0004, median_d=float(np.median(v)) if v.size else None,
                         p25=float(np.percentile(v, 25)) if v.size else None, p75=float(np.percentile(v, 75)) if v.size else None,
                         frac_lowered_gt1m=float((v < -1).mean()) if v.size else None))
df = pd.DataFrame(rows); df.to_csv(OUT / 'dem_screen.csv', index=False)
a = df[df.view == 'all'].set_index('cls').median_d; gap = a.false_alarm - a.true_negative
verdict = dict(median_gap_FA_minus_TN_m=gap, kill=bool(abs(gap) <= .5), lead=bool(gap <= -1.0))
(OUT / 'dem_screen_verdict.json').write_text(json.dumps(verdict, indent=2))
print(df.round(3).to_string(index=False)); print(json.dumps(verdict, indent=2))
