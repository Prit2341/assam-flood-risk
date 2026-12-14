"""L1-C data (registered TASK.md 13 Dec 2026): the four August 2026 GFM passes on ONE 20 m grid (domain bbox, EPSG:27703),
same mosaic rule as 40_pull_gfm_domain.py (first valid wins), with four layers per pass:
  flood (ensemble_flood_extent), lik (ensemble_likelihood), excl (exclusion_mask), refw (reference_water_mask).
  python 148_l1c_pull_gfm.py
Out: digital_twin/sivasagar/data/gfm_l1c/<key>_<layer>.tif + passes.csv
"""
from pathlib import Path
import numpy as np, pandas as pd, requests, rasterio, geopandas as gpd
from rasterio.windows import from_bounds
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[2]; D = ROOT / 'digital_twin/sivasagar/data'; OUT = D / 'gfm_l1c'; OUT.mkdir(exist_ok=True)
bd = gpd.read_file(D / 'boundary_utm46n.gpkg'); bb = [float(x) for x in bd.to_crs(4326).total_bounds]
x0, y0, x1, y1 = bd.to_crs(27703).total_bounds
x0, y1 = np.floor(x0 / 20) * 20, np.ceil(y1 / 20) * 20; W = int(np.ceil((x1 - x0) / 20)); H = int(np.ceil((y1 - y0) / 20))
T = from_origin(x0, y1, 20, 20)
PASSES = ['2026-08-10T23:37', '2026-08-15T11:39', '2026-08-20T11:48', '2026-08-22T23:37']
LAYERS = dict(flood='ensemble_flood_extent', lik='ensemble_likelihood', excl='exclusion_mask', refw='reference_water_mask')
rows = []
for p in PASSES:
    t0 = pd.Timestamp(p, tz='UTC')
    r = requests.post('https://stac.eodc.eu/api/v1/search', headers={'User-Agent': 'gis-client'}, timeout=120,
                      json={'collections': ['GFM'], 'bbox': bb, 'limit': 100,
                            'datetime': f'{(t0 - pd.Timedelta(minutes=15)).isoformat()}/{(t0 + pd.Timedelta(minutes=15)).isoformat()}'})
    r.raise_for_status(); feats = sorted(r.json()['features'], key=lambda f: f['properties']['datetime'])
    key = t0.strftime('%Y%m%dT%H%M'); mos = {k: np.full((H, W), 255, np.uint8) for k in LAYERS}
    for f in feats:
        arr = {}
        try:
            for k, a in LAYERS.items():
                with rasterio.open(f['assets'][a]['href']) as s:
                    arr[k] = s.read(1, window=from_bounds(x0, y1 - H * 20, x0 + W * 20, y1, transform=s.transform), boundless=True,
                                    fill_value=255, out_shape=(H, W))
        except Exception as ex:
            print('  read fail', f['id'], ex); continue
        put = (mos['flood'] == 255) & (arr['flood'] != 255)
        for k in LAYERS: mos[k][put] = arr[k][put]
    for k in LAYERS:
        with rasterio.open(OUT / f'{key}_{k}.tif', 'w', driver='GTiff', height=H, width=W, count=1, dtype='uint8', crs='EPSG:27703',
                           transform=T, nodata=255, compress='deflate') as o: o.write(mos[k], 1)
    fl, ex, rw, lk = mos['flood'], mos['excl'], mos['refw'], mos['lik']
    ok = (fl != 255) & ~((ex != 0) & (ex != 255))
    rows.append(dict(key=key, n_items=len(feats), valid_km2=round(ok.sum() * 4e-4, 1), flood_km2=round((ok & (fl == 1)).sum() * 4e-4, 1),
                     flood_lik_ge75_km2=round((ok & (fl == 1) & (lk >= 75) & (lk != 255)).sum() * 4e-4, 1),
                     refw_values=str(np.unique(rw).tolist()), lik_range=[int(lk[lk != 255].min()) if (lk != 255).any() else None,
                                                                          int(lk[lk != 255].max()) if (lk != 255).any() else None]))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(OUT / 'passes.csv', index=False)
