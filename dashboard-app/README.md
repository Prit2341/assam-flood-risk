# Assam Flood Risk Dashboard

React + FastAPI full-stack app. Version 2 (`frontend-v2/`) has a flood likelihood map per date, a 2D simulation, a 3D view and a flood assistant. The first version (`frontend/`, started with `start.bat`) shows only the map and rainfall.

## Quick start (v2)

```bat
dashboard-app\start-v2.bat
```

It opens three windows. When all three are ready, open http://localhost:5173.

| Program | Port | Needed for |
|---|---|---|
| `backend/` (FastAPI) | 8000 | map, rainfall, assistant |
| `twin_viewer/server.py` | 8092 | 2D, 3D, assistant simulations |
| `frontend-v2/` (Vite) | 5173 | the page |

First time only: `pip install -r backend/requirements.txt`, and `npm install` in `frontend-v2/`.

## Keys (never commit these files)

- `backend/.env`: `OPENROUTER_API_KEY=...` for the assistant, and `OPENROUTER_MODELS=` with up to 3 model names, tried in order.
- `frontend-v2/.env.local`: `VITE_CESIUM_ION_TOKEN=...` for 3D terrain and buildings.

## Flood assistant

`backend/agent.py` gives the language model three tools: `flood_susceptibility` (district, date), `simulate_date` (district, date) and `simulate_what_if` (district, mm, hours). One question uses at most 2 model requests. The page shows the tool results next to the text, so the numbers can be checked.

## API endpoints

| Endpoint | Description |
|---|---|
| `GET /api/districts` | All 4 districts with h+1 metrics |
| `GET /api/performance/{district}` | Per-lead corr/rmse/heavy_cov |
| `GET /api/forecast/{district}?date=&hour=` | 6-horizon forecast (real if ≥2024) |
| `GET /api/daycomp/{district}?date=&lead=` | 24-hour observed vs. predicted |
| `GET /api/events` | Flood event windows |
| `GET /api/rain/evaluation` | Rainfall v1 vs persistence/climatology summary |
| `GET /api/rain/day/{district}?date=` | 24 hourly values: observed, v1 1-h-ahead, persistence |
| `GET /api/susc/status` | Label counts, AHP weights, pre-registered criteria and results |
| `GET /api/susc/dates/{district}` | Dates with a usable Sentinel-1 (GFM) scene |
| `GET /api/susc/map/{district}?date=` | Map bounds, layers available on that date, observed flood %, per-scene AUC and mean probability for H6 |
| `GET /api/susc/layer/{district}/{name}.png?date=` | Map overlay PNG (layers below) |
| `GET /api/susc/rain_window/{district}?date=` | IMERG daily rain for the 10 days up to the date |
| `GET /api/agent/status` | Key present, model names, requests used today |
| `POST /api/agent/chat` | One assistant question: text plus result cards |
| `GET /docs` | FastAPI auto-docs |

## Susceptibility layers

| Layer | What it is |
|---|---|
| `ml_h6` (default) | H6, the working model for the 4 districts (Amendment 6): H5 inputs plus what the most recent earlier Sentinel-1 scene (up to 30 days back) showed at each cell |
| `ml_h6_rel` | Rank of each cell within the date: where risk is highest, not how much floods |
| `observed` | GFM flooded / dry / not observed |
| static layers | HAND, elevation, slope, TWI, distance to major river, drainage density, NDVI, land cover |

Every ML map for a past date comes from the model trained **without that date's year**, so it is a held-out prediction. The H5/H6 per-pixel history is also built without that year. If the model is missing for a year, no map is shown.

Probability colour scale (log, same on every date): light blue 0.01%, very pale blue 0.1%, pale yellow 1%, orange 10%, dark red 50% or more.

Model files the backend reads (built by the scripts, not by the app):
- `data/dynamic_susceptibility/models_h2_loyo/` (scripts/171)
- `data/dynamic_susceptibility/models_h5_loyo/` and `h5_history/` (scripts/175)
- `data/dynamic_susceptibility/models_h6_loyo/` (scripts/180); previous-scene features are computed on request from the label rasters

The `.claude/launch.json` backend entry runs without `--reload`, so restart it after editing `backend/*.py`.

## Data

- Rainfall: real out-of-sample predictions from `data/rainfall_nowcast/` (test period 2024-01 to 2026-03). Dates without one show nothing; the earlier synthetic fill for the training period was removed.
- Susceptibility: `data/dynamic_susceptibility/` (static factors, GFM labels, met, GloFAS, models). Nothing is synthetic.
