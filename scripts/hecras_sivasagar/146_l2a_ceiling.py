"""L2-A ceiling screen (registered TASK.md 11 Dec 2026): could Brahmaputra stage at E7's one outlet ever pass? No HEC-RAS run.
  python 146_l2a_ceiling.py
"""
import json, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, h5py, rasterio
from rasterio.features import rasterize
from pyproj import Transformer
from shapely.geometry import Polygon
from scipy import ndimage

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; BASE = ROOT / 'digital_twin/sivasagar'; DATA = BASE / 'data'
OUT = BASE / 'results/l2a_ceiling'; OUT.mkdir(parents=True, exist_ok=True)
E7 = BASE / 'results/c600_d4_gridlandcoverroughness_faces_r30_0705_432h.p01.hdf'
GEO = 'Geometry/2D Flow Areas/Sivasagar_Domain'
SERIES = 'Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series'
SNAPSHOT_M, ANCHOR = 84.11838, pd.Timestamp('2026-08-15 17:30:21')
sp = importlib.util.spec_from_file_location('score', HERE / '05_score.py'); score = importlib.util.module_from_spec(sp); sp.loader.exec_module(score)

aug = pd.read_csv(BASE / 'results/outlet_e8/august_cwc_hourly.csv', parse_dates=['utc'])
aug = aug[aug.gauge == 'neamatighat'].set_index('utc').stage_m.sort_index()
offset = SNAPSHOT_M - float(np.interp(ANCHOR.value, aug.index.as_unit('ns').asi8, aug.to_numpy()))
jul = pd.read_csv(ROOT / 'docs/research/2026-11-18/cwc_primary_neamatighat_july2026_stage.csv', parse_dates=['datetime_ist'])
level = pd.Series(jul.value_m.to_numpy() + offset, index=jul.datetime_ist - pd.Timedelta(hours=5, minutes=30)).sort_index()

with rasterio.open(DATA / 'dem_rawburn_4m.tif') as r: z = r.read(1); T = r.transform; zcrs = r.crs
o = json.loads((DATA / 'outlet.json').read_text())
seeds = [(o['outlet_x'], o['outlet_y']), (644167.15, 2987940.49)]
yy, xx = np.ogrid[-34:35, -34:35]; disk = xx * xx + yy * yy <= 34 * 34   # 1 km at 30 m

def zone_for(h):
    below = (z > -1000) & (z < h)
    lab, _ = ndimage.label(below, structure=np.ones((3, 3)))
    ids = set()
    for x, y in seeds:
        c, rr = [int(np.floor(v)) for v in ~T * (x, y)]
        r0, r1, c0, c1 = max(rr - 34, 0), min(rr + 35, z.shape[0]), max(c - 34, 0), min(c + 35, z.shape[1])
        win = lab[r0:r1, c0:c1][disk[r0 - rr + 34:r1 - rr + 34, c0 - c + 34:c1 - c + 34]]
        ids |= set(np.unique(win[win > 0]).tolist())
    return np.isin(lab, list(ids)) if ids else np.zeros(z.shape, bool)

rows = []
for scene in ['2026-07-17', '2026-07-22']:
    token, when = score.SCENES[scene]; tif = next(score.GFM.glob(f'*{token}*_flood.tif'))
    with rasterio.open(tif) as s: obs, shape, tr, crs = s.read(1).ravel(), s.shape, s.transform, s.crs
    with rasterio.open(next(score.GFM.glob('*pre_2026-07-05*_flood.tif'))) as s: pre = s.read(1).ravel()
    zpix = score.raw_z(tif, 0); valid = (obs != 255) & (pre != 1) & np.isfinite(zpix)
    peak = float(level.loc['2026-07-05':pd.Timestamp(when)].max())
    zone = zone_for(peak)
    cols, rws = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    gx, gy = tr * (cols.ravel() + .5, rws.ravel() + .5)
    ux, uy = Transformer.from_crs(crs, zcrs, always_xy=True).transform(gx, gy)
    c = np.floor((ux - T.c) / T.a).astype(int); rr = np.floor((uy - T.f) / T.e).astype(int)
    inb = (c >= 0) & (c < z.shape[1]) & (rr >= 0) & (rr < z.shape[0])
    inz = np.zeros(obs.size, bool); inz[inb] = zone[rr[inb], c[inb]]
    with h5py.File(E7) as f:
        g = f[GEO]; ids = g['Cells FacePoint Indexes'][:]; real = np.flatnonzero((ids >= 0).sum(axis=1) >= 3)
        xy = g['FacePoints Coordinate'][:]; x, y = Transformer.from_crs(32646, crs, always_xy=True).transform(xy[:, 0], xy[:, 1]); xy = np.c_[x, y]
        own = rasterize([(Polygon(xy[ids[k][ids[k] >= 0]]), int(k)) for k in real], out_shape=shape, transform=tr, fill=-1, dtype='int32').ravel()
        i = int(np.argmin(abs(score.hdf_times(f) - pd.Timestamp(when))))
        wet = f[f'{SERIES}/2D Flow Areas/Sivasagar_Domain/Water Surface'][i][np.maximum(own, 0)] - zpix > .1
    valid &= own >= 0
    cnt = lambda m: np.count_nonzero(m) * .0004
    H, M, F = cnt(valid & (obs == 1) & wet), cnt(valid & (obs == 1) & ~wet), cnt(valid & (obs == 0) & wet)
    h, m, fa = cnt(valid & inz & (obs == 1) & wet), cnt(valid & inz & (obs == 1) & ~wet), cnt(valid & inz & (obs == 0) & wet)
    zcsi = h / max(h + m + fa, 1e-9)
    rows.append(dict(scene=scene, outlet_peak_level_m=round(peak, 2), zone_area_km2=round(float(zone.sum()) * 9e-4, 1),
                     scene_hits=round(H, 2), scene_misses=round(M, 2), scene_false=round(F, 2),
                     zone_hits=round(h, 2), zone_misses=round(m, 2), zone_false=round(fa, 2),
                     zone_CSI=round(zcsi, 4), zone_best_case_gain=round(m / max(h + m + fa, 1e-9), 4),
                     scene_CSI=round(H / (H + M + F), 4), scene_best_case_gain=round(m / (H + M + F), 4)))
mean_gain = float(np.mean([r['scene_best_case_gain'] for r in rows]))
z22 = rows[1]['zone_best_case_gain']
res = dict(gauge_to_outlet_offset_m=round(offset, 3), rows=rows, mean_scene_best_case_gain=round(mean_gain, 4),
           zone22_best_case_gain=z22, can_pass=bool(z22 >= .02 and mean_gain >= .01))
(OUT / 'verdict.json').write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))
