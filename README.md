# Assam Flood Risk Digital Twin

A thesis project that predicts floods in Assam, India. It forecasts rain, estimates which areas are likely to flood, simulates how the water spreads, and runs a fast AI copy of that simulation so flood maps can be produced in seconds instead of minutes.

This is Phase 3 of a series. Phase 1 developed the method on Sri Lanka, and Phase 2 tested it on Arunachal Pradesh.

## How it works

The project has four parts. Each one feeds the next.

1. **Rainfall forecast.** Predicts hourly rain up to 6 hours ahead from ERA5 weather data (XGBoost plus a small CNN).
2. **Flood susceptibility.** Gives every 90 m cell a flood probability for a given date. It is trained on 10 years of Sentinel-1 satellite flood maps.
3. **Flood simulation (the "teacher").** HEC-RAS 2D, a standard physics-based model, simulates where water goes after heavy rain. It is accurate in principle but takes minutes per run.
4. **Fast AI model (the "student").** A graph neural network (GNN) learns to copy the teacher. It produces a flood map in about 0.1 s, which makes a live simulator possible.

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
| Teacher (HEC-RAS) | Built and frozen as version **E7**. It catches the large late-July flood fairly well but over-floods the early days. It has not yet reached the accuracy target against real satellite flood maps (CSI 0.30). |
| Student (GNN) | Done for all four districts. It reproduces at least 70% of the teacher's flooded area in every district. |
| Live simulator | Working (see below). |

**What is being worked on now:** improving the teacher. Since November, more than ten changes have been tried (finer mesh, river channel coupling, terrain fixes, more hill runoff, wetter rain). None passed the accuracy checks fixed in advance, so E7 is still the teacher. Two tests are still to run: one that was stopped partway (L1-C), and a switch of HEC-RAS's equation set.

**Why the teacher is hard to improve:** the floodplain is very flat, so small terrain errors move water a long way. River depth surveys, drainage structure details and observed river discharge are not publicly available for this area.

## Honest limits

- The student is scored against the teacher, not against real floods. It can only be as good as the teacher.
- In Sivasagar the student is a mix of the GNN and a simple rain-pattern lookup, and the lookup does much of the work.
- In Morigaon, Nagaon and Karimganj the student scores very high, but a plain "average flood map" scores almost as well, so those numbers say little.
- River discharge records (CWC) for the Brahmaputra and Barak are restricted, so the model cannot be calibrated on measured flow.

## Running things

**Live flood simulator** (student-driven, rain slider and replays of test storms):

```bash
python -u twin_viewer/server.py
# then open http://localhost:8092
```

**Dashboard** (susceptibility map and rainfall per date): run `dashboard-app\start.bat`, then open http://localhost:5173. Details are in `dashboard-app/README.md`.

**Requirements:** Python 3.10+, a Google Earth Engine login, a CDS/EWDS account (for GloFAS), and HEC-RAS 7.0.1 for simulation runs.

```bash
pip install earthengine-api geopandas rasterio xarray zarr icechunk cdsapi xgboost scikit-learn scipy
```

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
| River gauges | CWC water levels (public stage only, no discharge) |

## Folder layout

```
scripts/                 data download, rainfall, susceptibility and HEC-RAS scripts
scripts/hecras_sivasagar/  teacher and student pipeline for Sivasagar
digital_twin/            HEC-RAS models and results per district (sivasagar, kopili, karimganj)
twin_viewer/             live flood simulator
dashboard-app/           React + FastAPI dashboard
releases/rainfall_v1/    frozen rainfall model
flood_susceptibility/    early susceptibility scripts
kb_chroma/               searchable project notes (ChromaDB)
```

## More detail

- `TASK.md`: full log of every test, its pass rules and its result.
- `KNOWLEDGE_BASE.md` and `kb_chroma/`: standing decisions and detailed findings.
- `docs/`: method notes and literature reviews.

These notes are kept locally and are not all tracked in git.
