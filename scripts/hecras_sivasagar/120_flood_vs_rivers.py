"""Where does observed (GFM) flooding sit relative to the rivers that cross the
Sivasagar mesh perimeter?  Read-only diagnostic, no model run.

For every GFM domain pass with >=1000 km2 valid area, each flooded pixel is
assigned to its nearest SWORD river group (Brahmaputra main stem, Dehing,
Dikhu, other) and its distance to that river.  Output JSON + CSV in
digital_twin/sivasagar/results/flood_vs_rivers/.
"""
import json, os
import numpy as np, pandas as pd, rasterio, geopandas as gpd
from shapely import wkt
from scipy.spatial import cKDTree

ROOT = "D:/BISAG-N/India/Assam"
D = f"{ROOT}/digital_twin/sivasagar"
OUT = f"{D}/results/flood_vs_rivers"; os.makedirs(OUT, exist_ok=True)

rch = json.load(open(f"{ROOT}/docs/research/2026-11-18/swot_fts_452700.json"))
g = gpd.GeoDataFrame(rch, geometry=[wkt.loads(r["geometry"]) for r in rch], crs=4326)
def grp(r):
    if r["facc"] >= 200000: return "brahmaputra_main"
    if r["river_name"] and "Dehing" in r["river_name"]: return "dehing"
    if r["river_name"] and ("Dikhu" in r["river_name"] or "Dikhow" in r["river_name"]): return "dikhow"
    if r["facc"] >= 1000: return "other_ge1000km2"
    return "small"
g["grp"] = g.apply(grp, axis=1)
bnd = gpd.read_file(f"{D}/data/boundary_utm46n.gpkg")

passes = pd.read_csv(f"{D}/data/gfm_domain/passes.csv")
passes = passes[passes.valid_km2 >= 1000]
rows, summ = [], {}
tree = crs = None
for _, p in passes.iterrows():
    with rasterio.open(f"{D}/data/gfm_domain/{p.file}") as r:
        a = r.read(1); T = r.transform
        if tree is None:
            crs = r.crs
            gg = g.to_crs(crs)
            pts, lab = [], []
            for geom, k in zip(gg.geometry, gg.grp):
                L = geom.length
                for d in np.arange(0, L, 100.0):
                    q = geom.interpolate(d); pts.append((q.x, q.y)); lab.append(k)
            tree = cKDTree(np.array(pts)); lab = np.array(lab)
            dom = bnd.to_crs(crs).union_all()
    vals = np.unique(a)
    fl = np.argwhere(a == 1)
    px_km2 = abs(T.a * T.e) / 1e6
    xs = T.c + (fl[:, 1] + 0.5) * T.a; ys = T.f + (fl[:, 0] + 0.5) * T.e
    dist, idx = tree.query(np.c_[xs, ys])
    nl = lab[idx]
    s = {"valid_km2": float(p.valid_km2), "flood_km2": float(len(fl) * px_km2), "values": [int(v) for v in vals]}
    for k in ["brahmaputra_main", "dehing", "dikhow", "other_ge1000km2", "small"]:
        m = nl == k
        s[f"nearest_{k}_km2"] = float(m.sum() * px_km2)
    for cut in [2000, 5000, 10000]:
        s[f"within_{cut//1000}km_of_brahmaputra_or_dehing_km2"] = float(((dist <= cut) & np.isin(nl, ["brahmaputra_main", "dehing"])).sum() * px_km2)
    # distance to brahmaputra main specifically
    bm = np.argwhere(lab == "brahmaputra_main").ravel()
    tb = cKDTree(tree.data[bm]); db, _ = tb.query(np.c_[xs, ys])
    s["median_dist_to_brahmaputra_km"] = float(np.median(db) / 1000) if len(db) else None
    for cut in [5000, 10000, 20000]:
        s[f"within_{cut//1000}km_of_brahmaputra_km2"] = float((db <= cut).sum() * px_km2)
    summ[p.key] = s
json.dump(summ, open(f"{OUT}/gfm_flood_vs_rivers.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
