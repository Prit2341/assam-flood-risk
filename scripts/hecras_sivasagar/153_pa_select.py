"""Arm PA (registered TASK.md 13 Dec 2026 20:27): unfill only plain depressions that were DRY in August 2026 GFM.
component = 8-connected plain-depression pixels (dem_filled - dem_raw > 0.05 m, dem_filled < 100 m);
unfill (dem_rawburn_4m) iff observed >= 50% of its area in some August scene AND flooded < 10% of its observed area in every/any August scene (union).
  python 153_pa_select.py   # -> data/dem_burn_4m_pa.tif + results/pa/select.json
"""
import json
from pathlib import Path
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; DATA = ROOT / 'digital_twin/sivasagar/data'
OUT = ROOT / 'digital_twin/sivasagar/results/pa'; OUT.mkdir(parents=True, exist_ok=True)
G = DATA / 'gfm_l1c'; SEQ = ['20260810T2337', '20260815T1139', '20260820T1148', '20260822T2337']
OBS_MIN, FLOOD_MAX = 0.5, 0.10
rd = lambda n: rasterio.open(DATA / f'{n}.tif').read(1).astype('float64')
burn, rawburn, filled, raw = rd('dem_burn_4m'), rd('dem_rawburn_4m'), rd('dem_filled'), rd('dem_raw')
prof = rasterio.open(DATA / 'dem_burn_4m.tif').profile.copy()
ok = (burn > -1000) & (rawburn > -1000) & (filled > -1000) & (raw > -1000)
plain = ok & ((filled - raw) > 0.05) & (filled < 100)
lab, n = ndi.label(plain, np.ones((3, 3), bool))
def grid(path):
    out = np.full(burn.shape, 255, 'uint8')
    with rasterio.open(path) as s:
        reproject(rasterio.band(s, 1), out, dst_transform=prof['transform'], dst_crs=prof['crs'], dst_nodata=255, resampling=Resampling.nearest)
    return out
obs_any = np.zeros(burn.shape, bool); fl_any = np.zeros(burn.shape, bool)
for k in SEQ:
    fl, ex, rw = [grid(G / f'{k}_{x}.tif') for x in ('flood', 'excl', 'refw')]
    obs = (fl != 255) & ~((ex != 0) & (ex != 255)) & ~np.isin(rw, (1, 2))
    obs_any |= obs; fl_any |= obs & (fl == 1)
idx = np.arange(1, n + 1)
area = ndi.sum(np.ones_like(lab), lab, idx); obsn = ndi.sum(obs_any, lab, idx); fln = ndi.sum(fl_any, lab, idx)
sel = (obsn >= OBS_MIN * area) & (fln < FLOOD_MAX * np.maximum(obsn, 1))
keep_ids = idx[sel]
m = np.isin(lab, keep_ids)
z = np.where(m, rawburn, burn)
p2 = prof.copy(); p2.update(dtype='float32', nodata=-9999)
with rasterio.open(DATA / 'dem_burn_4m_pa.tif', 'w', **p2) as o: o.write(z.astype('float32'), 1)
d = z - burn
big = np.argsort(-area)[:10]
rep = dict(components=int(n), plain_km2=round(float(plain.sum()) * 9e-4, 1),
           unfilled_components=int(sel.sum()), unfilled_km2=round(float(m.sum()) * 9e-4, 1),
           unfilled_storage_Mm3=round(float(-d[m].sum()) * 900 / 1e6, 1),
           kept_filled_km2=round(float((plain & ~m).sum()) * 9e-4, 1),
           not_observed_enough_km2=round(float(area[obsn < OBS_MIN * area].sum()) * 9e-4, 1),
           flooded_in_august_km2=round(float(area[(obsn >= OBS_MIN * area) & ~sel].sum()) * 9e-4, 1),
           largest10=[dict(id=int(idx[i]), km2=round(float(area[i]) * 9e-4, 1), obs_frac=round(float(obsn[i] / area[i]), 3),
                           aug_flood_frac=round(float(fln[i] / max(obsn[i], 1)), 3), unfilled=bool(sel[i])) for i in big])
(OUT / 'select.json').write_text(json.dumps(rep, indent=2)); print(json.dumps(rep, indent=2))
