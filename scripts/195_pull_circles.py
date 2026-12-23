"""Sub-district (revenue circle) boundaries of the four study districts and the districts split off from them (Hojai, Charaideo).
Source: Esri India Living Atlas, IAB2024/Sub_District_Demographics_2024 (Census of India, Local Government Directory). Karimganj is called Sribhumi there.
Writes data/boundaries/circles.geojson and a light copy for the dashboard maps.
  python scripts/195_pull_circles.py"""
from pathlib import Path
import httpx, geopandas as gpd, shapely
ROOT = Path(__file__).resolve().parents[1]
URL = "https://livingatlas.esri.in/server/rest/services/IAB2024/Sub_District_Demographics_2024/MapServer/0/query"
NAMES = {"Sibsagar": "Sivasagar", "Marigaon": "Morigaon", "Dimow": "Demow"}   # spelling used elsewhere in the project / by ASDMA
r = httpx.get(URL, timeout=120, params=dict(where="state='ASSAM' OR state='Assam'", outFields="name,district,lgd_subdistrictcode,censuscode2011,no_hh_2011,tot_p_2011,p_06_2011,p_ill_2011,main_cl_p_2011,main_al_p_2011,marg_cl_p_2011,marg_al_p_2011,margwork_p_2011", outSR=4326, f="geojson")); r.raise_for_status()
g = gpd.GeoDataFrame.from_features(r.json()["features"], crs=4326)
g = g[g.district.isin(["Sivasagar", "Charaideo", "Nagaon", "Hojai", "Marigaon", "Sribhumi"])].copy()
g["geometry"] = g.geometry.make_valid(); g["circle"] = g.name.replace(NAMES)
g = g.drop(columns="name").sort_values(["district", "circle"]).reset_index(drop=True)
g.to_file(ROOT / "data/boundaries/circles.geojson", driver="GeoJSON")
light = g[["circle", "district", "geometry"]].copy(); light["geometry"] = shapely.set_precision(shapely.coverage_simplify(light.geometry.values, 0.001), 1e-5)
out = ROOT / "dashboard-app/frontend/public/boundaries"; out.mkdir(parents=True, exist_ok=True)
(out / "circles.json").write_text(light.to_json(), encoding="utf-8")
u = g.to_crs(32646); d = gpd.read_file(ROOT / "data/boundaries/scope4_districts.geojson").to_crs(32646)
print(len(g), "circles")
for _, x in d.iterrows():
    a = u.intersection(x.geometry).area / 1e6
    print(x.dtname, "district km2", round(x.geometry.area / 1e6), "covered by circles", round(a.sum()), [(c, round(v)) for c, v in zip(u.circle, a) if v > 1])
