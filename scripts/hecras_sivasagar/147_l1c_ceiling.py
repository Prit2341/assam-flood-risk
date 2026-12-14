"""L1-C ceiling screen (registered TASK.md 13 Dec 2026, before computing). No HEC-RAS.
How much of E7's 17 Jul false alarm lies on ground flooded in an August 2026 GFM scene (the only ground Mason et al. 2016
rule (2) can raise), versus the 48.8 km2 gate b needs. Also: a looser 250 m band around August waterlines, and E7 22 Jul hits
inside the August union.
  python 147_l1c_ceiling.py
"""
import json, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, h5py, rasterio
from rasterio.features import rasterize
from rasterio.warp import reproject, Resampling
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt
from pyproj import Transformer
from shapely.geometry import Polygon

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; BASE = ROOT / 'digital_twin/sivasagar'
OUT = BASE / 'results/l1c'; OUT.mkdir(parents=True, exist_ok=True)
E7 = BASE / 'results/c600_d4_gridlandcoverroughness_faces_r30_0705_432h.p01.hdf'
GEO = 'Geometry/2D Flow Areas/Sivasagar_Domain'
TS = 'Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/2D Flow Areas/Sivasagar_Domain/Water Surface'
AUG = [BASE / 'data/gfm_domain' / f'gfm_{k}.tif' for k in ['20260810T2337', '20260815T1139', '20260822T2337']] + \
      [ROOT / 'data/gfm_validation/Sivasagar/Sivasagar_2026_peak_2026-08-20_flood.tif']
sp = importlib.util.spec_from_file_location('score', HERE / '05_score.py'); score = importlib.util.module_from_spec(sp); sp.loader.exec_module(score)

def e7_masks(scene):
    """Frozen scorer masks, exactly as 144 score: valid, obs, E7 wet, on the scene's GFM grid."""
    t_, when = score.SCENES[scene]; tif = next(score.GFM.glob(f'*{t_}*_flood.tif'))
    with rasterio.open(tif) as s: obs, shape, tr, crs = s.read(1), s.shape, s.transform, s.crs
    with rasterio.open(next(score.GFM.glob('*pre_2026-07-05*_flood.tif'))) as s: pre = s.read(1)
    z = score.raw_z(tif, 0).reshape(shape)
    with h5py.File(E7) as f:
        g = f[GEO]; ids = g['Cells FacePoint Indexes'][:]; real = np.flatnonzero((ids >= 0).sum(axis=1) >= 3)
        xy = g['FacePoints Coordinate'][:]; x, y = Transformer.from_crs(32646, crs, always_xy=True).transform(xy[:, 0], xy[:, 1]); xy = np.c_[x, y]
        own = rasterize([(Polygon(xy[ids[c][ids[c] >= 0]]), int(c)) for c in real], out_shape=shape, transform=tr, fill=-1, dtype='int32')
        i = int(np.argmin(abs(score.hdf_times(f) - pd.Timestamp(when))))
        wet = f[TS][i][np.maximum(own, 0)] - z > .1
    valid = (obs != 255) & (pre != 1) & np.isfinite(z) & (own >= 0)
    return valid, obs, wet, shape, tr, crs

def on_grid(path, shape, tr, crs):
    out = np.full(shape, 255, 'uint8')
    with rasterio.open(path) as s:
        reproject(rasterio.band(s, 1), out, dst_transform=tr, dst_crs=crs, dst_nodata=255, resampling=Resampling.nearest)
    return out

rep = {}
for scene in ['2026-07-17', '2026-07-22']:
    valid, obs, wet, shape, tr, crs = e7_masks(scene)
    px = abs(tr.a * tr.e) / 1e6
    aug = np.stack([on_grid(p, shape, tr, crs) for p in AUG])
    union = (aug == 1).any(0)
    # waterline = external edge pixels of each August extent (Sobel-like: flood pixel touching a valid dry pixel)
    wl = np.zeros(shape, bool)
    for a in aug:
        fl = a == 1; dry = a == 0
        wl |= fl & binary_dilation(dry, np.ones((3, 3), bool))
    band250 = distance_transform_edt(~wl, sampling=(abs(tr.e), tr.a)) <= 250 if wl.any() else np.zeros(shape, bool)
    fa = valid & (obs == 0) & wet; hit = valid & (obs == 1) & wet
    r = dict(pixel_km2=px, E7_false_alarm_km2=fa.sum() * px, E7_hits_km2=hit.sum() * px,
             aug_union_flood_km2_in_valid=(union & valid).sum() * px,
             fa_inside_aug_union_km2=(fa & union).sum() * px,
             fa_within_250m_of_aug_waterline_km2=(fa & band250).sum() * px,
             hits_inside_aug_union_km2=(hit & union).sum() * px,
             hits_within_250m_of_aug_waterline_km2=(hit & band250).sum() * px,
             aug_scene_flood_km2={p.name: float((a == 1).sum() * px) for p, a in zip(AUG, aug)})
    rep[scene] = {k: (round(float(v), 2) if not isinstance(v, dict) else {kk: round(vv, 2) for kk, vv in v.items()}) for k, v in r.items()}
need = 48.8
s17 = rep['2026-07-17']
rep['gate_b_needed_km2'] = need
rep['published_method_ceiling_km2'] = s17['fa_inside_aug_union_km2']
rep['CAN_PASS_gate_b'] = bool(s17['fa_inside_aug_union_km2'] >= need)
rep['looser_band_could_reach'] = bool(s17['fa_within_250m_of_aug_waterline_km2'] >= need)
(OUT / 'ceiling.json').write_text(json.dumps(rep, indent=2)); print(json.dumps(rep, indent=2))
