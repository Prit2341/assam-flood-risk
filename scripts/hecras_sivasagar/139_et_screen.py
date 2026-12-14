"""ET go/no-go screen (registered TASK.md 10 Dec 2026). No HEC-RAS run.
Lower each E7 cell's water surface at scene time by ERA5-Land evaporation summed over the hours the cell was wet
(cell WSE > cell minimum elevation + 0.01 m), floor at cell minimum. Rescore 17/22 Jul with the 137 rules.
  python scripts/hecras_sivasagar/139_et_screen.py
"""
from pathlib import Path
import importlib.util, json
import h5py, numpy as np, pandas as pd, rasterio
from rasterio.features import rasterize
from pyproj import Transformer
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[2]; B = ROOT / 'digital_twin/sivasagar'; R = B / 'results'; OUT = R / 'et_screen'; OUT.mkdir(exist_ok=True)
TS = 'Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series'; GEO = 'Geometry/2D Flow Areas/Sivasagar_Domain'
def module(f, n):
    s = importlib.util.spec_from_file_location(n, Path(__file__).with_name(f)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
score = module('05_score.py', 'score')
E7 = R / 'c600_d4_gridlandcoverroughness_faces_r30_0705_432h.p01.hdf'
et = pd.read_csv(B / 'data/era5land_evap_0705_0723.csv', index_col=0, parse_dates=True)
rows = []
with h5py.File(E7) as f:
    g = f[GEO]; ids = g['Cells FacePoint Indexes'][:]; real = np.flatnonzero((ids >= 0).sum(axis=1) >= 3)
    zmin = g['Cells Minimum Elevation'][:]; times = score.hdf_times(f)
    W = f[f'{TS}/2D Flow Areas/Sivasagar_Domain/Water Surface'][:]
    fpxy = g['FacePoints Coordinate'][:]
wet = W > (zmin + .01)[None, :]
for scene in ['2026-07-17', '2026-07-22']:
    tag, when = score.SCENES[scene]; tif = next(score.GFM.glob(f'*{tag}*_flood.tif'))
    with rasterio.open(tif) as src: obs, shape, tr, crs = src.read(1).ravel(), src.shape, src.transform, src.crs
    with rasterio.open(next(score.GFM.glob('*pre_2026-07-05*_flood.tif'))) as src: pre = src.read(1).ravel()
    z = score.raw_z(tif, 0); valid = (obs != 255) & (pre != 1) & np.isfinite(z)
    x, y = Transformer.from_crs(32646, crs, always_xy=True).transform(fpxy[:, 0], fpxy[:, 1]); xy = np.c_[x, y]
    owner = rasterize([(Polygon(xy[ids[c][ids[c] >= 0]]), int(c)) for c in real], out_shape=shape, transform=tr, fill=-1, dtype='int32').ravel()
    valid &= owner >= 0
    i = int(np.argmin(abs(times - pd.Timestamp(when))))
    for arm in ['none', 'total_evaporation_hourly', 'potential_evaporation_hourly']:
        if arm == 'none': wse = W[i]
        else:
            e = et[arm].reindex(times[:i + 1], method='nearest').to_numpy() / 1000.0  # m per hour
            cum = (wet[:i + 1] * e[:, None]).sum(axis=0)
            wse = np.maximum(W[i] - cum, zmin)
        m = wse[np.maximum(owner, 0)] - z > .1
        h, mi, fa = [int(np.count_nonzero(v)) for v in [valid & (obs == 1) & m, valid & (obs == 1) & ~m, valid & (obs == 0) & m]]
        rows.append(dict(scene=scene, arm=arm, hits_km2=h * .0004, misses_km2=mi * .0004, false_alarms_km2=fa * .0004,
                         CSI=h / max(h + mi + fa, 1), area_ratio=(h + fa) / max(h + mi, 1)))
df = pd.DataFrame(rows); df.to_csv(OUT / 'et_screen.csv', index=False)
p = df.pivot(index='scene', columns='arm', values='CSI'); fa = df.pivot(index='scene', columns='arm', values='false_alarms_km2')
a = 'total_evaporation_hourly'; gain = p[a] - p['none']
checks = dict(fa17_drop_15pct=bool(fa.loc['2026-07-17', a] <= .85 * fa.loc['2026-07-17', 'none']),
              mean_CSI_gain_001=bool(gain.mean() >= .01), csi22_not_down_001=bool(gain['2026-07-22'] >= -.01))
res = dict(CSI=p.to_dict(), false_alarms_km2=fa.to_dict(), gain_actual_ET=gain.to_dict(), checks=checks, go=all(checks.values()))
(OUT / 'et_screen_verdict.json').write_text(json.dumps(res, indent=2))
print(df.round(4).to_string(index=False)); print(json.dumps(res, indent=2))
