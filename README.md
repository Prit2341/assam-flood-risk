# Assam Flood Risk Digital Twin

A thesis project that predicts floods in Assam, India. It forecasts rain, estimates which areas are likely to flood, simulates how the water spreads, and runs a fast AI copy of that simulation so flood maps can be produced in seconds instead of minutes.

## How it works

The project has five parts.

1. **Rainfall forecast.** Predicts hourly rain up to 6 hours ahead from ERA5 weather data (XGBoost plus a small CNN).
2. **Flood susceptibility.** Gives every 90 m cell a flood probability for a given date. It is trained on 10 years of Sentinel-1 satellite flood maps.
3. **Flood simulation (the "teacher").** HEC-RAS 2D, a standard physics-based model, simulates where water goes after heavy rain. It is accurate in principle but takes minutes per run.
4. **Fast AI model (the "student").** A graph neural network (GNN) learns to copy the teacher. It produces a flood map in about 0.1 s, which makes a live simulator possible.
5. **Flood assistant.** A chat in the dashboard. A free language model reads the question and picks which of the models above to run, for example "what if 120 mm of rain falls in 24 hours in Nagaon?". The flood numbers come from this project's models, not from the language model.

## Study area

Four of the most flood-prone districts in Assam, picked from the NRSC/ISRO flood hazard atlas (1998–2023):

| District | River | Flood event used for checking |
|---|---|---|
| Sivasagar | Dikhow | July 2026 |
| Morigaon | Kopili | June 2022 |
| Nagaon | Kopili | June 2022 |
| Karimganj | Kushiyara / Barak | June 2022 and June 2024 |

Most of the simulation work is in **Sivasagar**.

## Current status (December 2026)

| Part | Status |
|---|---|
| Rainfall forecast | Done and frozen as v1 (`releases/rainfall_v1/`). Heavy-rain ranges get less reliable 4 to 6 hours ahead in Sivasagar and Karimganj. |
| Flood susceptibility | Done. Working model is "H6", with held-out AUC 0.94 to 0.97. |
| Teacher (HEC-RAS) | Final version **E7**. It catches the large late-July flood fairly well (CSI 0.38) but over-floods flat farmland in the small early flood (CSI 0.08). It did not reach the accuracy target (CSI 0.30); this is recorded as a limitation. |
| Student (GNN) | Done for all four districts. It reproduces at least 70% of the teacher's flooded area in every district. |
| Live simulator | Working for all four districts (Sivasagar, Nagaon and Morigaon, Karimganj; one area loaded at a time). Live rain runs without a time limit, but after 4 days (96 h) the student shows much less water than HEC-RAS, so that part is a low estimate. |
| Dashboard v2 | Working. Flood likelihood map, 2D simulation, 3D view on real terrain with buildings, and revenue circle names. |
| Flood risk (AHP) | Working. Hazard x vulnerability for the 21 revenue circles, long-term or for a date, with published weights. It agrees with official affected-people reports (rank correlation 0.64) but not better than flood hazard alone (0.71). Method and test: `docs/risk_layer_method.md`. |
| Likelihood map for coming days | Working for 1 to 3 days ahead; the map for today failed its test. Predicted flooded area is typically off by 1.6 to 1.9 times on 2024-2026 images, and large floods come out too low. Test: `scripts/199_forecast_susceptibility.py`. |
| Live rain forecast | Working. Hourly ECMWF rain (via Open-Meteo) for the last day and next 3 days drives the simulator; GFS and the IMD basin forecast are shown beside it. |
| Flood assistant | Working. Answers for a date or an imagined storm, and lists the worst-hit revenue circles. Uses OpenRouter free models (50 requests a day, at most 2 per question). |

**Teacher work closed (18 Dec 2026):** more than 15 changes were tested (finer mesh, river channel coupling, terrain fixes, drains, rain and loss changes, more hill runoff). None passed the accuracy checks fixed in advance, so E7 is the final teacher. Its over-flooding on 17 Jul was confirmed as a real model error by the satellite map, a radar before-and-after check and the official ASDMA flood bulletin. Full write-up: docs/teacher_limitation_2026-12-18.md.

**Why the teacher cannot be improved further with public data:** the floodplain is very flat, and the free terrain map's height error on farmland is larger than the depth of the wrongly placed water. Accurate heights (lidar), drain and culvert maps, river depth surveys and observed river discharge are not publicly available for this area.

## Honest limits

- The student is scored against the teacher, not against real floods. It can only be as good as the teacher.
- In Sivasagar the student is a mix of the GNN and a simple rain-pattern lookup, and the lookup does much of the work.
- In Morigaon, Nagaon and Karimganj the student scores very high, but a plain "average flood map" scores almost as well, so those numbers say little.
- The live forecast is only as good as the rain forecast. For June to September 2024-2026, one day ahead, ECMWF rain matched the satellite estimate with correlation 0.55 and was about 42% too high on average (`scripts/196_live_rain_skill.py`). It is not an official warning.
- The risk layer uses the 2011 census. Its vulnerability part did not improve agreement with the official records. On big flood days the likelihood map is often too low, so the page shows the satellite figure beside it and warns when they differ a lot.
- "What if" storms start from dry ground, spread the rain evenly and turn 30% of it into runoff. Use them to compare areas, not as a forecast.
- River discharge records (CWC) for the Brahmaputra and Barak are restricted, so the model cannot be calibrated on measured flow.

## Running things

**Live flood simulator** (student-driven, area selector, rain slider and replays of test storms; `--check <area>` scores an area):

```bash
python -u twin_viewer/server.py
# then open http://localhost:8092
```

**Dashboard v2** (map, 2D, 3D and assistant): run `dashboard-app\start-v2.bat`. It opens three windows: data backend (8000), simulator (8092) and page (5173). When all three are ready, open http://localhost:5173. Details, including the two keys it needs, are in `dashboard-app/README.md`.

**Requirements:** Python 3.10+, a Google Earth Engine login, a CDS/EWDS account (for GloFAS), and HEC-RAS 7.0.1 for simulation runs.

```bash
pip install earthengine-api geopandas rasterio xarray zarr icechunk cdsapi xgboost scikit-learn scipy torch h5py
pip install -r dashboard-app/backend/requirements.txt
```

The repository holds code only. Data, trained models and HEC-RAS results are not in git, so a fresh clone cannot run the dashboard or simulator without them.

## Data used

Everything is free and public.

| What | Source |
|---|---|
| Terrain | FABDEM 30 m |
| Weather | ERA5 (hourly and pressure levels), GPM IMERG rain |
| Land cover | ESA WorldCover, Dynamic World |
| Soil | SoilGrids |
| Satellite flood maps | Copernicus GFM (Sentinel-1) |
| River flow (modelled) | GloFAS |
| Live rain forecast | ECMWF and GFS through Open-Meteo (CC BY 4.0), IMD Flood Met Office Guwahati bulletin |
| River gauges | CWC water levels (public stage only, no discharge) |
| Revenue circles | Esri India Living Atlas (Census of India, Local Government Directory) |
| Buildings | OpenStreetMap, Google Open Buildings |
| 3D terrain and imagery | Cesium World Terrain, Esri World Imagery |

## Folder layout

| Folder | Holds |
|---|---|
| `dashboard-app/` | `backend/` (FastAPI), `frontend/` (the page), `start-v2.bat` |
| `twin_viewer/` | the flood simulator server |
| `scripts/` | all pipeline and experiment code, indexed in `scripts/README.md` |
| `data/`, `models/`, `digital_twin/` | inputs, trained models, HEC-RAS projects and students (not in git) |
| `releases/` | the frozen rainfall model |
| `docs/` | methods, tests and literature notes |
| `reports/` | reports and slides (not in git) |
| `archive/` | old or unused files set aside, listed in `archive/MOVES.md` (not in git) |
| `kb_chroma/` | the searchable project notes |

## More detail

- `TASK.md`: full log of every test, its pass rules and its result.
- `KNOWLEDGE_BASE.md` and `kb_chroma/`: standing decisions and detailed findings.
- `docs/`: method notes and literature reviews.

These notes are kept locally and are not all tracked in git.
