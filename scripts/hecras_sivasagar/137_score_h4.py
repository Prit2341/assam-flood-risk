"""Registered paired checks for F1 (1D-2D) vs frozen E7, same scenes/rules as 69_score_channel_c3.py.
Valid pixels = owned by a real 2D cell in BOTH meshes (so the 1D corridor is excluded from both arms), raw DEM,
> 0.1 m, 2026-07-05 prewater excluded. Gauge rise 18 Jul 00:00 -> 20 Jul 03:30 UTC; candidate reads the nearest
1D cross-section when the gauge lies in the 1D corridor.
  python scripts/hecras_sivasagar/97_score_1d2d.py
"""
from pathlib import Path
import importlib.util, json
import h5py, numpy as np, pandas as pd, rasterio, geopandas as gpd
from rasterio.features import rasterize
from pyproj import Transformer
from shapely.geometry import Polygon, Point, LineString

ROOT = Path(__file__).resolve().parents[2]; B = ROOT / 'digital_twin/sivasagar'; R = B / 'results'; OUT = R / 'h4'; OUT.mkdir(exist_ok=True)
TS = 'Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series'; GEO = 'Geometry/2D Flow Areas/Sivasagar_Domain'
def module(f, n):
    s = importlib.util.spec_from_file_location(n, Path(__file__).with_name(f)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
score = module('05_score.py', 'score'); ownership = module('52_audit_map_ownership.py', 'ownership')
files = dict(control=R / 'c600_d4_gridlandcoverroughness_faces_r30_0705_432h.p01.hdf', h4=B / 'hecras_c600_d4_grid_1d2d_h4/Sivasagar_2D.p01.hdf')
corr = gpd.read_file(R / 'onedtwod_f2r5/geometry.gpkg'); corridor = corr[corr.name == 'corridor'].geometry.iloc[0]
meta = {}
for arm, path in files.items():
    with h5py.File(path) as f:
        times = score.hdf_times(f); assert times.equals(pd.date_range('2026-07-05', '2026-07-23', freq='h')), f'incomplete {arm}'
        g = f[GEO]; real = np.flatnonzero((g['Cells FacePoint Indexes'][:] >= 0).sum(axis=1) >= 3)
        meta[arm] = dict(real_cells=len(real), mass_error_percent=float(f['Results/Unsteady/Summary/Volume Accounting'].attrs['Error Percent']),
                         face_n=sorted(set(np.round(g['Faces Area Elevation Values'][:, 3], 3).tolist())))
rows = []
for scene in ['2026-07-17', '2026-07-22']:
    tag, when = score.SCENES[scene]; tif = next(score.GFM.glob(f'*{tag}*_flood.tif'))
    with rasterio.open(tif) as src: obs, shape, tr, crs = src.read(1).ravel(), src.shape, src.transform, src.crs
    with rasterio.open(next(score.GFM.glob('*pre_2026-07-05*_flood.tif'))) as src: pre = src.read(1).ravel()
    z = score.raw_z(tif, 0); valid = (obs != 255) & (pre != 1) & np.isfinite(z); outputs = {}
    for arm, path in files.items():
        with h5py.File(path) as f:
            g = f[GEO]; ids = g['Cells FacePoint Indexes'][:]; real = np.flatnonzero((ids >= 0).sum(axis=1) >= 3)
            xy = g['FacePoints Coordinate'][:]; x, y = Transformer.from_crs(32646, crs, always_xy=True).transform(xy[:, 0], xy[:, 1]); xy = np.c_[x, y]
            owner = rasterize([(Polygon(xy[ids[c][ids[c] >= 0]]), int(c)) for c in real], out_shape=shape, transform=tr, fill=-1, dtype='int32').ravel()
            times = score.hdf_times(f); i = int(np.argmin(abs(times - pd.Timestamp(when))))
            wse = f[f'{TS}/2D Flow Areas/Sivasagar_Domain/Water Surface'][i]
            valid &= owner >= 0; outputs[arm] = wse[np.maximum(owner, 0)] - z > .1
    for arm, wet in outputs.items():
        h, mi, fa = [int(np.count_nonzero(v)) for v in [valid & (obs == 1) & wet, valid & (obs == 1) & ~wet, valid & (obs == 0) & wet]]
        rows.append(dict(scene=scene, arm=arm, valid_km2=valid.sum() * .0004, hits_km2=h * .0004, misses_km2=mi * .0004, false_alarms_km2=fa * .0004,
                         CSI=h / max(h + mi + fa, 1), area_ratio=(h + fa) / max(h + mi, 1)))
extent = pd.DataFrame(rows); extent.to_csv(OUT / 'extent_scores.csv', index=False)
obs = pd.read_csv(R / 'cwc_four_gauges_july2026.csv'); obs['utc'] = pd.to_datetime(obs.utc)
stations = [('Sivasagar', '018-UBDDIB', 26 + 58 / 60 + 54 / 3600, 94 + 34 / 60 + 44 / 3600), ('Bihubar', '017-UBDDIB', 26.853333, 94.800556),
            ('Nanglamoraghat', '016-UBDDIB', 26.985, 94.776667), ('Desangpani', '015-UBDDIB', 27.046667, 94.912222)]
start, end = pd.Timestamp('2026-07-18 00:00'), pd.Timestamp('2026-07-20 03:30')
gxy = np.array([Transformer.from_crs(4326, 32646, always_xy=True).transform(lon, lat) for _, _, lat, lon in stations])
grows = []
for arm, path in files.items():
    with h5py.File(path) as f:
        tx = score.hdf_times(f).as_unit('ns').astype('int64').to_numpy()
        owners, _ = ownership.mesh_owners(f[GEO], gxy[:, 0], gxy[:, 1])
        xs_ws = xs_mid = None
        if arm == 'h4':
            with h5py.File(B / 'hecras_c600_d4_grid_1d2d_h4/Sivasagar_2D.g01.hdf') as gg: pp = gg['Geometry/Cross Sections/Polyline Points'][:]; pi = gg['Geometry/Cross Sections/Polyline Info'][:]
            xs_mid = np.array([pp[a:a + n].mean(axis=0) for a, n in pi[:, :2]])
            xs_ws = f[f'{TS}/Cross Sections/Water Surface'][:]
        for k, (name, code, _, _) in enumerate(stations):
            o = obs[(obs.station_code == code) & (obs.datatype_code == 'HHS')].sort_values('utc')
            ox = pd.DatetimeIndex(o.utc).as_unit('ns').astype('int64').to_numpy()
            observed = float(np.interp(end.value, ox, o.value) - np.interp(start.value, ox, o.value))
            src = '2D cell'
            # Scorer correction 10 Dec 2026: a gauge reads the 1D river when the nearest 1D XS midpoint is within one
            # mesh cell (600 m), not only when inside the corridor polygon (Bihubar lay 274 m from its XS but outside).
            dxs = np.hypot(*(xs_mid - gxy[k]).T) if xs_mid is not None else None
            if arm == 'h4' and xs_ws is not None and (owners[k] < 0 or corridor.contains(Point(gxy[k])) or dxs.min() <= 600):
                j = int(np.argmin(dxs)); series = xs_ws[:, j]; src = f'1D XS idx {j} ({dxs[j]:.0f} m)'
            else:
                series = f[f'{TS}/2D Flow Areas/Sivasagar_Domain/Water Surface'][:, int(owners[k])]
            rise = float(np.interp(end.value, tx, series) - np.interp(start.value, tx, series))
            grows.append(dict(station=name, arm=arm, source=src, observed_rise_m=observed, model_rise_m=rise, absolute_rise_error_m=abs(rise - observed)))
gauges = pd.DataFrame(grows); gauges.to_csv(OUT / 'stage_rise_scores.csv', index=False)
p = extent.pivot(index='scene', columns='arm', values='CSI'); gain = p.h4 - p.control
e4 = gauges.groupby('arm').absolute_rise_error_m.mean()
eo = gauges[gauges.station.isin(['Sivasagar', 'Nanglamoraghat'])].groupby('arm').absolute_rise_error_m.mean()
checks = dict(mean_CSI_gain_001=bool(gain.mean() >= .01), neither_scene_loses_over001=bool((gain >= -.01).all()),
              mass_error_below01pct=bool(abs(meta['h4']['mass_error_percent']) < .1),
              four_gauge_rise_error_10pct_lower=bool(e4.h4 <= .9 * e4.control), out_of_sample_gauges_lower=bool(eo.h4 < eo.control))
ar = extent.pivot(index='scene', columns='arm', values='area_ratio')
report = dict(metadata=meta, CSI_by_scene=p.to_dict(), CSI_gain_by_scene=gain.to_dict(), mean_CSI_gain=float(gain.mean()), area_ratio_by_scene=ar.to_dict(),
              four_gauge_mean_rise_error_m=e4.to_dict(), out_of_sample_mean_rise_error_m=eo.to_dict(), checks=checks, H4_pass=all(checks.values()),
              note='H4 (registered TASK.md 9 Dec 2026). Bihubar is in-sample (calibration gauge). Inferred, not surveyed, cross-sections; 1D corridor excluded from both arms.')
(OUT / 'hydraulic_verdict.json').write_text(json.dumps(report, indent=2))
print(extent.round(4).to_string(index=False)); print(gauges.round(3).to_string(index=False)); print(json.dumps(report, indent=2))
