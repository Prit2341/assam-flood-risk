"""L1-A: open mapped road/rail crossings before depression filling (registered in TASK.md 11 Dec 2026, before any run).
Only the terrain differs from frozen E7. Build/compile/run/score are done by the unchanged 144_terrain_swap_e7.py with tag l1a.
  python 145_l1a_breach.py osm        # Overpass pull of roads + rail -> data/osm_roads_rail_domain.json
  python 145_l1a_breach.py terrain    # breach near lines, fill, burn -> data/dem_burn_4m_l1a.tif + terrain report
  python 145_l1a_breach.py nullcheck  # after 144 compile: how many cells/faces changed vs E7
  python 145_l1a_breach.py verdict    # after 144 score: all registered gates
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, h5py, rasterio

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]; BASE = ROOT / 'digital_twin/sivasagar'; DATA = BASE / 'data'
OUT = BASE / 'results/terrain_swap_l1a'; OUT.mkdir(parents=True, exist_ok=True)
E7 = BASE / 'results/c600_d4_gridlandcoverroughness_faces_r30_0705_432h.p01.hdf'
DST = BASE / 'hecras_c600_d4_e7_terrain_l1a'
GEO = 'Geometry/2D Flow Areas/Sivasagar_Domain'
OSM = DATA / 'osm_roads_rail_domain.json'
CLASSES = 'motorway|trunk|primary|secondary|tertiary|unclassified'
DIST_CELLS, BUFFER_M = 10, 60.0
mode = sys.argv[1]

if mode == 'osm':
    import geopandas as gpd, requests
    w, s, e, n = gpd.read_file(DATA / 'boundary_utm46n.gpkg').to_crs(4326).total_bounds
    bb = f'{s:.4f},{w:.4f},{n:.4f},{e:.4f}'
    q = (f'[out:json][timeout:180];(way["highway"~"^({CLASSES})(_link)?$"]({bb});way["railway"="rail"]({bb}););out tags geom;')
    r = requests.post('https://overpass-api.de/api/interpreter', data={'data': q}, headers={'User-Agent': 'gis-client'}, timeout=240)
    r.raise_for_status(); OSM.write_text(r.text, encoding='utf-8')
    d = r.json(); print('ways', len(d['elements']), 'osm timestamp', d.get('osm3s', {}).get('timestamp_osm_base'))

elif mode == 'terrain':
    import geopandas as gpd
    from shapely.geometry import LineString
    from rasterio.features import rasterize
    from whitebox import WhiteboxTools
    from pyproj import Transformer
    els = json.loads(OSM.read_text(encoding='utf-8'))['elements']
    lines = gpd.GeoDataFrame([dict(kind='rail' if 'railway' in e['tags'] else e['tags']['highway'],
                                   geometry=LineString([(p['lon'], p['lat']) for p in e['geometry']]))
                              for e in els if len(e.get('geometry', [])) > 1], crs=4326).to_crs(32646)
    dom = gpd.read_file(DATA / 'boundary_utm46n.gpkg').geometry.iloc[0]
    inside = lines.geometry.intersection(dom).length / 1000
    km = inside.groupby(lines.kind).sum().round(1).to_dict()
    work = OUT / 'work'; work.mkdir(exist_ok=True)
    with rasterio.open(DATA / 'dem_mosaic.tif') as m:
        prof = m.profile.copy(); raw = m.read(1); tr = m.transform
    valid = raw > -1000
    wbt = WhiteboxTools(); wbt.set_working_dir(str(work)); wbt.verbose = False
    wbt.breach_depressions_least_cost(str(DATA / 'dem_mosaic.tif'), str(work / 'breached_all.tif'), dist=DIST_CELLS, min_dist=True, fill=False)
    br = rasterio.open(work / 'breached_all.tif').read(1)
    near = rasterize([(g, 1) for g in lines.geometry.buffer(BUFFER_M)], out_shape=raw.shape, transform=tr, fill=0, dtype='uint8') == 1
    cut = np.where(valid & (br > -1000), np.maximum(raw - br, 0), 0)
    kept = np.where(near, cut, 0)
    prof.update(dtype='float32')
    with rasterio.open(work / 'mosaic.tif', 'w', **prof) as o: o.write((raw - kept).astype('float32'), 1)
    wbt.fill_depressions('mosaic.tif', 'filled_full.tif', fix_flats=True)
    with rasterio.open(DATA / 'dem_filled.tif') as f: fprof = f.profile.copy(); ftr = f.transform; shp = f.shape
    with rasterio.open(work / 'filled_full.tif') as r:
        c0, r0 = [int(round(v)) for v in ~r.transform * (ftr.c, ftr.f)]
        zz = r.read(1)[r0:r0 + shp[0], c0:c0 + shp[1]].astype('float32')
    zz[rasterio.open(DATA / 'stream_mask.tif').read(1) == 1] -= 4
    fprof.update(dtype='float32', nodata=-9999)
    with rasterio.open(DATA / 'dem_burn_4m_l1a.tif', 'w', **fprof) as o: o.write(zz, 1)
    ref = rasterio.open(DATA / 'dem_burn_4m.tif').read(1)
    domain = rasterize([(dom, 1)], out_shape=shp, transform=ftr, fill=0, dtype='uint8') == 1
    ok = domain & (ref > -1000) & (zz > -1000); d = np.where(ok, zz - ref, 0)
    lower, higher = d < -0.1, d > 0.1
    # how much of the lowered ground sits inside E7's 17 Jul false-alarm pixels
    tif = next((ROOT / 'data/gfm_validation/Sivasagar').glob('*near_peak_a_2026-07-17*_flood.tif'))
    rr, cc = np.nonzero(lower); x, y = ftr * (cc + .5, rr + .5)
    with rasterio.open(tif) as s: obs = s.read(1); gtr, gcrs = s.transform, s.crs
    gx, gy = Transformer.from_crs(32646, gcrs, always_xy=True).transform(x, y)
    gc, gr = [np.floor(v).astype(int) for v in ~gtr * (gx, gy)]
    inb = (gr >= 0) & (gr < obs.shape[0]) & (gc >= 0) & (gc < obs.shape[1])
    import importlib.util
    sp = importlib.util.spec_from_file_location('score', HERE / '05_score.py'); score = importlib.util.module_from_spec(sp); sp.loader.exec_module(score)
    z = score.raw_z(tif, 0)
    from shapely.geometry import Polygon
    with h5py.File(E7) as f:
        g = f[GEO]; ids = g['Cells FacePoint Indexes'][:]; real = np.flatnonzero((ids >= 0).sum(axis=1) >= 3)
        xy = g['FacePoints Coordinate'][:]; px, py = Transformer.from_crs(32646, gcrs, always_xy=True).transform(xy[:, 0], xy[:, 1]); xy = np.c_[px, py]
        own = rasterize([(Polygon(xy[ids[c][ids[c] >= 0]]), int(c)) for c in real], out_shape=obs.shape, transform=gtr, fill=-1, dtype='int32').ravel()
        i = int(np.argmin(abs(score.hdf_times(f) - pd.Timestamp(score.SCENES['2026-07-17'][1]))))
        wet = f['Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/2D Flow Areas/Sivasagar_Domain/Water Surface'][i][np.maximum(own, 0)] - z > .1
    fa = ((own >= 0) & (obs.ravel() == 0) & wet).reshape(obs.shape)
    rep = dict(road_rail_km_in_domain=km, total_km=round(float(inside.sum()), 1),
               breach_pixels_all=int(((cut > .1) & valid).sum()), breach_pixels_kept=int((kept > .1).sum()),
               pixels_lower_than_E7_by_over_0p1m=int(lower.sum()), area_lower_km2=round(float(lower.sum()) * 9e-4, 2),
               pixels_higher_than_E7_by_over_0p1m=int(higher.sum()),
               terrain_volume_below_E7_Mm3=round(float(-d[d < 0].sum()) * 900 / 1e6, 2),
               share_of_lowered_pixels_in_E7_17Jul_false_alarms=round(float(fa[gr[inb], gc[inb]].mean()) if inb.any() else 0.0, 3),
               max_lowering_m=round(float(-d.min()), 2))
    (OUT / 'terrain.json').write_text(json.dumps(rep, indent=2)); print(json.dumps(rep, indent=2))

elif mode == 'nullcheck':
    with h5py.File(DST / 'Sivasagar_2D.g01.hdf') as f, h5py.File(E7) as e:
        out = {}
        for key, name in [('cells', 'Cells Minimum Elevation'), ('faces', 'Faces Minimum Elevation')]:
            a, b = f[GEO][name][:], e[GEO][name][:]
            assert a.shape == b.shape
            ok = np.isfinite(a) & np.isfinite(b); dz = a[ok] - b[ok]
            out[key] = dict(total=int(ok.sum()), changed_over_0p1m=int((abs(dz) > .1).sum()), lowered=int((dz < -.1).sum()), raised=int((dz > .1).sum()))
    out['resolvable'] = not (out['cells']['changed_over_0p1m'] < 50 and out['faces']['changed_over_0p1m'] < 50)
    (OUT / 'nullcheck.json').write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=2))

elif mode == 'verdict':
    df = pd.read_csv(OUT / 'scores.csv').set_index(['scene', 'arm'])
    run = json.loads((OUT / 'run.json').read_text())
    gain = {s: float(df.loc[(s, 'swap'), 'CSI'] - df.loc[(s, 'E7'), 'CSI']) for s in ['2026-07-17', '2026-07-22']}
    fa17, h22 = float(df.loc[('2026-07-17', 'swap'), 'false_alarms_km2']), float(df.loc[('2026-07-22', 'swap'), 'hits_km2'])
    gates = dict(a_mean_gain_ge_001=bool(np.mean(list(gain.values())) >= .01), a_no_scene_loses_over_001=bool(min(gain.values()) >= -.01),
                 b_fa17_le_276p7=bool(fa17 <= 276.7), c_hits22_ge_95p59=bool(h22 >= 95.59),
                 d_mass_lt_0p1=bool(abs(run['mass_error_percent']) < .1), e_face_n_equal_E7=bool(run['face_n_equal_E7']))
    res = dict(gain=gain, fa17_km2=fa17, hits22_km2=h22, mass_error_percent=run['mass_error_percent'], gates=gates, PASS=all(gates.values()))
    (OUT / 'verdict_all_gates.json').write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))
