"""Screen JAXA GSMaP against the same CWC gauge days as the IMERG control."""

import json
from pathlib import Path
import urllib.request

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio


ROOT = Path(__file__).resolve().parents[2]
TWIN = ROOT / 'digital_twin/sivasagar'
OUT = TWIN / 'data/gsmap'
COLLECTION = 'JAXA/GPM_L3/GSMaP/v8/operational'
START = pd.Timestamp('2026-07-05 00:00')
END = pd.Timestamp('2026-07-23 00:00')


def pull(stations):
    ee.Initialize(project='assamflood-508209')
    collection = ee.ImageCollection(COLLECTION).filterDate(START.isoformat(), END.isoformat())
    collection = collection.select('hourlyPrecipRate').sort('system:time_start')
    source_times = pd.to_datetime(collection.aggregate_array('system:time_start').getInfo(), unit='ms')
    expected = pd.date_range(START, END, inclusive='left', freq='h')
    if not source_times.equals(expected):
        raise RuntimeError(f'Expected all {len(expected)} hourly periods, got {len(source_times)}')
    times = source_times + pd.Timedelta(hours=1)
    x0, y0, x1, y1 = gpd.read_file(TWIN / 'data/boundary_utm46n.gpkg').to_crs(4326).total_bounds
    extent = [min(x0, stations.lon.min()) - .15, min(y0, stations.lat.min()) - .15,
              max(x1, stations.lon.max()) + .15, max(y1, stations.lat.max()) + .15]
    region = ee.Geometry.Rectangle(extent, geodesic=False)
    projection = collection.first().projection().getInfo()
    combined = collection.toBands()
    names = combined.bandNames().getInfo()
    if len(names) != len(times):
        raise RuntimeError('GSMaP band count does not match source time count')
    paths = []
    for start in range(0, len(times), 120):
        path = OUT / f'_gsmap_part{start}.tif'
        url = combined.select(names[start:start + 120]).getDownloadURL(dict(
            region=region, crs=projection['crs'], crs_transform=projection['transform'], format='GEO_TIFF'))
        urllib.request.urlretrieve(url, path)
        paths.append(path)
        print(f'Downloaded {path.name}', flush=True)
    (OUT / 'gsmap_grid_070500_072300.json').write_text(json.dumps(dict(
        collection=COLLECTION, band='hourlyPrecipRate', stamps=times.strftime('%Y-%m-%d %H:%M').tolist(),
        parts=[p.name for p in paths])), encoding='utf-8')
    return times, paths


def compare(stations, times, paths):
    samples = []
    for path in paths:
        with rasterio.open(path) as raster:
            rain = raster.read(masked=True)
            rows, cols = rasterio.transform.rowcol(raster.transform, stations.lon, stations.lat)
            if raster.crs.to_epsg() != 4326 or not (
                (np.array(rows) >= 0).all() and (np.array(rows) < raster.height).all()
                and (np.array(cols) >= 0).all() and (np.array(cols) < raster.width).all()
            ):
                raise ValueError('GSMaP download does not cover all station coordinates in EPSG:4326')
            if np.ma.getmaskarray(rain).any() or not np.isfinite(rain).all() or (rain < 0).any():
                raise ValueError('Invalid rainfall pixels in GSMaP grid')
            samples.append(np.asarray(rain[:, rows, cols], dtype=float))
    hourly = pd.DataFrame(np.vstack(samples), index=times, columns=stations.index)
    prior = pd.read_csv(TWIN / 'results/rain_b1/daily_gauge_residuals.csv')
    prior['day_end_utc'] = pd.to_datetime(prior.day_end_utc)
    candidate = hourly.resample('24h', offset='3h', label='right', closed='right').sum()
    daily = prior.assign(gsmap_mm=[candidate.at[r.day_end_utc, r.code] for r in prior.itertuples()])

    def metrics(rows):
        if rows.empty:
            raise ValueError('Required observation group is empty')
        return dict(n=len(rows), imerg_rmse_mm=float(np.sqrt(np.mean((rows.sat_mm - rows.obs_mm) ** 2))),
                    gsmap_rmse_mm=float(np.sqrt(np.mean((rows.gsmap_mm - rows.obs_mm) ** 2))))

    all_days = metrics(daily)
    wet_days = metrics(daily[daily.obs_mm >= 20])
    in_domain = metrics(daily[daily.inside_domain])
    checks = dict(
        pooled_rmse_improved_10pct=all_days['gsmap_rmse_mm'] <= .9 * all_days['imerg_rmse_mm'],
        wet_days_no_worse=wet_days['gsmap_rmse_mm'] <= wet_days['imerg_rmse_mm'],
        in_domain_no_worse=in_domain['gsmap_rmse_mm'] <= in_domain['imerg_rmse_mm'])
    verdict = dict(all_days=all_days, wet_days=wet_days, in_domain=in_domain,
                   checks=checks, hydraulic_pilot_allowed=all(checks.values()))
    daily.to_csv(OUT / 'gsmap_gauge_comparison.csv', index=False)
    (OUT / 'gsmap_gauge_verdict.json').write_text(json.dumps(verdict, indent=2), encoding='utf-8')
    print(json.dumps(verdict, indent=2), flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    prior = pd.read_csv(TWIN / 'results/rain_b1/daily_gauge_residuals.csv')
    inventory = pd.read_csv(ROOT / 'docs/research/2026-11-16/cwc_archive_stations.csv').set_index('station_code')
    stations = inventory.loc[sorted(prior.code.unique())]
    times, paths = pull(stations)
    compare(stations, times, paths)


if __name__ == '__main__':
    main()
