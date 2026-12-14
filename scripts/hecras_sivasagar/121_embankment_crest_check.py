"""Are the flood embankments visible in the terrain the teacher uses?
Read-only.  The 16 official sluices (Sivasagar Flood Contingency Plan 2026)
sit on named embankments, so the sluice point marks an embankment location.
For each, sample FABDEM (model terrain, dem_raw.tif) and Copernicus GLO-30 DSM
along a 3 km line perpendicular to the nearest D8 river trunk direction and report
the local crest relief: max elevation within 150 m of the sluice minus the
median of the landward 300-1500 m segment.
"""
import json, os, glob
import numpy as np, geopandas as gpd, rasterio
from rasterio.merge import merge
from rasterio.warp import reproject, Resampling

ROOT = "D:/BISAG-N/India/Assam"
D = f"{ROOT}/digital_twin/sivasagar"
OUT = f"{D}/results/embankment_check"; os.makedirs(OUT, exist_ok=True)
s = gpd.read_file(f"{D}/results/gauge_geometry_audit/official_structure_locations.gpkg", layer="preseason_sluices")
s = s[s.inside_model].copy()

fab = rasterio.open(f"{D}/data/dem_raw.tif"); F = fab.read(1).astype("float64")
F[F == fab.nodata] = np.nan if fab.nodata is not None else F[F == fab.nodata]
tiles = [rasterio.open(p) for p in glob.glob(f"{ROOT}/data/dem_upstream_sivasagar/*.tif")]
mos, mt = merge(tiles)
C = np.full(F.shape, np.nan)
reproject(mos[0], C, src_transform=mt, src_crs=tiles[0].crs, dst_transform=fab.transform,
          dst_crs=fab.crs, resampling=Resampling.bilinear)

def samp(A, x, y):
    r, c = rasterio.transform.rowcol(fab.transform, x, y)
    r, c = np.asarray(r), np.asarray(c)
    ok = (r >= 0) & (r < A.shape[0]) & (c >= 0) & (c < A.shape[1])
    v = np.full(r.shape, np.nan); v[ok] = A[r[ok], c[ok]]; return v

rows = []
for _, p in s.iterrows():
    x0, y0 = p.geometry.x, p.geometry.y
    best = None
    # try 36 directions; embankment line = direction where the profile is a ridge
    for ang in np.deg2rad(np.arange(0, 180, 5)):
        d = np.arange(-1500, 1501, 30.0)
        xs, ys = x0 + d * np.cos(ang), y0 + d * np.sin(ang)
        for name, A in [("fabdem", F), ("cop_dsm", C)]:
            pr = samp(A, xs, ys)
            crest = np.nanmax(pr[np.abs(d) <= 150])
            side = np.r_[pr[(d >= 300)], pr[(d <= -300)]]
            relief_both = crest - np.nanmedian(side)
            # landward side unknown: report the lower of the two side medians too
            lo = min(np.nanmedian(pr[d >= 300]), np.nanmedian(pr[d <= -300]))
            hi = max(np.nanmedian(pr[d >= 300]), np.nanmedian(pr[d <= -300]))
            key = (name, round(float(np.rad2deg(ang))))
            rows.append(dict(serial=int(p.serial), name=p["name"], river=p.river,
                             reach=p.published_embankment_reach, dem=name, angle=key[1],
                             crest=float(crest), relief_vs_higher_side=float(crest - hi),
                             relief_vs_lower_side=float(crest - lo)))
import pandas as pd
df = pd.DataFrame(rows)
# per sluice and DEM: the direction that maximises ridge relief against the HIGHER side
best = df.loc[df.groupby(["serial", "dem"]).relief_vs_higher_side.idxmax()]
best.to_csv(f"{OUT}/sluice_crest_relief.csv", index=False)
summ = best.groupby("dem")[["relief_vs_higher_side", "relief_vs_lower_side"]].describe().round(2)
print(best.sort_values(["serial", "dem"]).to_string(index=False))
print(summ.T)
json.dump({"n_sluices": int(len(s)), "summary": json.loads(summ.to_json())}, open(f"{OUT}/summary.json", "w"), indent=1)
