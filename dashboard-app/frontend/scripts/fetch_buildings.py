"""
Fetch OSM building footprints (Overpass API) and Google Open Buildings v3 +
2023 Temporal heights (Earth Engine, project assamflood-508209) for the main
flood-prone towns in each Assam simulation region, deduplicate Google against
OSM (>= 30% overlap dropped), and write compact JSON files into
public/buildings/<region>_osm.json and public/buildings/<region>_google.json.

Usage:
  python scripts/fetch_buildings.py
"""
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import ee
from shapely.geometry import Polygon, shape
from shapely.strtree import STRtree

PROJECT = "assamflood-508209"
OVERPASS_URLS = [
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
]
CONF_MIN = 0.75
OVERLAP_DROP = 0.30
MAX_GOOGLE_PER_REGION = 16000

OUT_DIR = Path(__file__).resolve().parents[1] / "public" / "buildings"

# Core urban / flood-prone town boxes [W, S, E, N] inside each simulation region
REGION_BOXES = {
    "sivasagar": [
        ("Sivasagar", [94.59, 26.95, 94.68, 27.02]),
        ("Nazira",    [94.70, 26.89, 94.77, 26.95]),
    ],
    "kopili": [
        ("Morigaon",  [92.30, 26.22, 92.38, 26.28]),
        ("Nagaon",    [92.65, 26.32, 92.73, 26.38]),
        ("Hojai",     [92.82, 25.98, 92.89, 26.04]),
    ],
    "karimganj": [
        ("Karimganj", [92.33, 24.84, 92.40, 24.89]),
        ("Badarpur",  [92.53, 24.84, 92.60, 24.90]),
    ],
}


def fetch_overpass(w: float, s: float, e: float, n: float, retries: int = 6):
    query = f'[out:json][timeout:45];way["building"]({s},{w},{n},{e});out geom qt;'
    for attempt in range(retries):
        url = OVERPASS_URLS[attempt % len(OVERPASS_URLS)]
        try:
            req = urllib.request.Request(
                url,
                data=query.encode(),
                headers={
                    "Content-Type": "application/x-www-form-urlencoded",
                    "User-Agent": "assam-flood-sim/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=50) as r:
                return json.loads(r.read()).get("elements", [])
        except urllib.error.HTTPError as err:
            print(f"  Overpass {url.split('/')[2]} HTTP {err.code} (attempt {attempt + 1})")
            time.sleep(3)
        except Exception as ex:
            print(f"  Overpass {url.split('/')[2]} error: {ex} (attempt {attempt + 1})")
            time.sleep(3)
    return []


def fetch_google_box(fc_all, hgt, w: float, s: float, e: float, n: float, limit: int):
    rect = ee.Geometry.Rectangle([w, s, e, n])
    fc = (
        fc_all.filterBounds(rect)
        .filter(ee.Filter.gte("confidence", CONF_MIN))
        .limit(limit)
    )
    fc = hgt.reduceRegions(
        collection=fc,
        reducer=ee.Reducer.mean().setOutputs(["h"]),
        scale=4,
        tileScale=4,
    )
    fc = fc.select(["confidence", "h", "full_plus_code"])
    url = fc.getDownloadURL(filetype="geojson")
    with urllib.request.urlopen(url, timeout=600) as r:
        return json.loads(r.read()).get("features", [])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ee.Initialize(project=PROJECT)
    fc_all = ee.FeatureCollection("GOOGLE/Research/open-buildings/v3/polygons")

    for region, boxes in REGION_BOXES.items():
        osm_path = OUT_DIR / f"{region}_osm.json"
        gob_path = OUT_DIR / f"{region}_google.json"
        if osm_path.exists() and gob_path.exists():
            print(f"\n=== {region} (already cached, skipping) ===")
            continue
        print(f"\n=== {region} ===")
        osm_seen = set()
        osm_centroids = []
        osm_polys = []

        for name, (w, s, e, n) in boxes:
            els = fetch_overpass(w, s, e, n)
            added = 0
            for el in els:
                eid = el.get("id")
                if eid in osm_seen:
                    continue
                g = el.get("geometry")
                if not g or len(g) < 4:
                    continue
                osm_seen.add(eid)
                ring = g[:-1]
                lon = sum(pt["lon"] for pt in ring) / len(ring)
                lat = sum(pt["lat"] for pt in ring) / len(ring)
                osm_centroids.append([round(lon, 6), round(lat, 6)])
                p = Polygon([(pt["lon"], pt["lat"]) for pt in g])
                osm_polys.append(p if p.is_valid else p.buffer(0))
                added += 1
            print(f"  OSM {name}: +{added} ways (total {len(osm_centroids)})")
            time.sleep(2)

        osm_path = OUT_DIR / f"{region}_osm.json"
        osm_path.write_text(json.dumps({"c": osm_centroids}, separators=(",", ":")), encoding="utf-8")

        tree = STRtree(osm_polys) if osm_polys else None
        per_box_limit = max(3000, MAX_GOOGLE_PER_REGION // len(boxes) + 2000)
        google_feats = {}

        for name, (w, s, e, n) in boxes:
            rect = ee.Geometry.Rectangle([w, s, e, n])
            hgt = (
                ee.ImageCollection("GOOGLE/Research/open-buildings-temporal/v1")
                .filterDate("2023-01-01", "2024-01-01")
                .filterBounds(rect)
                .mosaic()
                .select("building_height")
            )
            # Split each town box 2x2 to stay well under Earth Engine download limits
            mx, my = (w + e) / 2, (s + n) / 2
            sub_boxes = [
                (w, s, mx, my),
                (mx, s, e, my),
                (w, my, mx, n),
                (mx, my, e, n),
            ]
            sub_lim = max(1000, per_box_limit // 4)
            got_n = 0
            for sw, ss, se, sn in sub_boxes:
                feats = fetch_google_box(fc_all, hgt, sw, ss, se, sn, sub_lim)
                for f in feats:
                    google_feats[f["properties"]["full_plus_code"]] = f
                got_n += len(feats)
            print(f"  Google {name}: {got_n} fetched (unique {len(google_feats)})")

        all_w = min(b[1][0] for b in boxes)
        all_s = min(b[1][1] for b in boxes)
        q = 1_000_000
        out_rows = []
        dropped = 0
        for f in google_feats.values():
            if len(out_rows) >= MAX_GOOGLE_PER_REGION:
                break
            geom = shape(f["geometry"])
            if geom.geom_type == "MultiPolygon":
                geom = max(geom.geoms, key=lambda g: g.area)
            if not geom.is_valid:
                geom = geom.buffer(0)
            if geom.is_empty or geom.geom_type != "Polygon":
                continue
            if tree is not None:
                ov = sum(geom.intersection(osm_polys[k]).area for k in tree.query(geom))
                if ov >= OVERLAP_DROP * geom.area:
                    dropped += 1
                    continue
            h = f["properties"].get("h")
            h_val = round(float(h), 1) if h is not None else -1
            conf = round(float(f["properties"].get("confidence", CONF_MIN)), 2)
            ring = list(geom.exterior.coords)[:-1]
            if len(ring) < 3:
                continue
            row = [h_val, conf]
            for x, y in ring:
                row.append(round((x - all_w) * q))
                row.append(round((y - all_s) * q))
            out_rows.append(row)

        gob_path = OUT_DIR / f"{region}_google.json"
        gob_path.write_text(
            json.dumps(
                {
                    "source": f"Google Open Buildings v3 (conf>={CONF_MIN:.2f}) minus OSM duplicates; height = Open Buildings 2.5D Temporal 2023",
                    "lon0": all_w,
                    "lat0": all_s,
                    "q": q,
                    "b": out_rows,
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        print(
            f"  Saved {region}: {len(osm_centroids)} OSM centroids -> {osm_path.name} ({osm_path.stat().st_size // 1024} KB), "
            f"{len(out_rows)} Google footprints (dropped {dropped} OSM dupes) -> {gob_path.name} ({gob_path.stat().st_size // 1024} KB)"
        )


if __name__ == "__main__":
    main()
