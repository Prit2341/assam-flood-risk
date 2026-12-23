# Scripts

Numbered scripts follow the order the work was done. Most are one-off experiments, kept as the record behind the results; the running dashboard loads only `130`, `150`, `170`, `dyn_common.py` and each basin's `hecras_*/26_train_direct.py`. Do not move them: they find each other and the data by path.

The line beside each file is the first sentence of its own header (blank if it has none).

## Rainfall, susceptibility, risk and dashboard data (`scripts/`, 76 files)

| File | What it says it does |
|---|---|
| `20_base_rainfall.py` | Base rainfall model (step 1 of 4) -- Seychelles-architecture port, all districts. |
| `30_forecast_horizons.py` | Multi-horizon rainfall forecast (t+1h .. |
| `40_gfs_blend_nagaon.py` | GFS-blend layer for the Nagaon rainfall model -- point forecast AND heavy-rain coverage, with an out-of-sample fitting period. |
| `50_pinn_assam.py` | CNN leg on a 5x5 pressure-level ERA5 grid, with an attempted moisture physics penalty, ported from Seychelles' 3D_approach/10_pinn_26yr.py, as a FORECAST model. |
| `60_assembler_nagaon.py` | 4-member adaptive assembler for the heavy-rain interval (Nagaon), ported from Seychelles' approach_b_nwp/111_adaptive_ensemble_26yr.py with the problems found w |
| `70_stack_cnn_base_nagaon.py` | Feature-level stacking: the pressure-grid CNN forecast as an extra input to the base XGBoost/LightGBM rainfall model (Nagaon). |
| `80_heavy_detector_nagaon.py` | Heavy-hour DETECTOR comparison (Nagaon). |
| `90_distill_features.py` | Seychelles physics-based grid distillation as extra inputs to the rainfall base model. |
| `100_regional_gpd.py` | Regional GPD (index-flood Regional Frequency Analysis) as a third heavy-interval leg. |
| `110_recursive_rollout.py` | Recursive (roll-forward) whole-day rainfall prediction test. |
| `120_v1_rolling_daily.py` | Rainfall v1 (frozen, releases/rainfall_v1) evaluated as an HOURLY-UPDATED 1-hour-ahead prediction, scored hourly and aggregated to daily totals, against referen |
| `125_v1_1_heavy_threshold.py` | Rainfall v1.1 = v1 point forecast unchanged + a CALIBRATED heavy-hour alert threshold. |
| `130_pull_gfm_timeseries.py` | Multi-date flood labels: every GFM (Copernicus Global Flood Monitoring) Sentinel-1 scene over each district, monsoon months (Apr-Oct) 2016-2026, resampled to th |
| `140_static_factors.py` | Static flood-conditioning factors on the ~90 m analysis grid (dyn_common.grid), all 4 districts. |
| `145_pull_glofas_dynamic.py` | GloFAS v4 (LISFLOOD, ERA5-forced) daily discharge 2015-2026 for the dynamic susceptibility model. |
| `150_pull_daily_met.py` | Daily gridded meteorology for the dynamic susceptibility model, 2016-01-01 .. |
| `160_ahp_weights.py` | AHP weights from a PUBLISHED Assam pairwise-comparison matrix -- no pairwise judgements invented here. |
| `170_dynamic_susceptibility.py` | AHP-based dynamic flood susceptibility: build the space-time table, train/evaluate A1, A2, H1, H2, H3, H3-pure, H4 (+ RF-phase1 reference) under leave-one-year- |
| `171_amendment2.py` | Amendment 2 (exploratory, docs/dynamic_susceptibility_method.md): checks K, G, S and the slope sensitivity row. |
| `172_amendment3.py` | Amendment 3 (exploratory, registered 2026-10-15 in docs/dynamic_susceptibility_method.md before any run). |
| `172b_amend3_scene_reliability.py` | Amendment 3 (c), descriptive, added AFTER the results: scene-level reliability binned on a quantity that is not the outcome. |
| `173_amendment4.py` | Amendment 4 (exploratory, registered 2026-10-16 in docs/dynamic_susceptibility_method.md before any run). |
| `173b_amend4_forward.py` | Amendment 4, post-hoc forward-chaining check (added after the results; D1-D3 stay as registered). |
| `174_lodo_threshold.py` | Amendment 5: leave-one-district-out (LODO) threshold transfer. |
| `175_h5_dashboard.py` | H5 for the dashboard (Amendment 4 working model for labelled districts). |
| `176_heavy_rain_results.py` | Model results on heavy-rain days (IMD heavy >= 64.5 mm/day, district-mean IMERG; list from heavy_rain_days_imerg.csv). |
| `177_extent_error_diag.py` | Why does H5 over- (and under-) predict flooded extent on some dates? Descriptive diagnostic, no model change. |
| `178_independent_sensor_check.py` | Independent-physics check of H5 over-prediction (is C-band SAR missing water under crops?). |
| `179_amendment6.py` | Amendment 6 (registered 2026-10-20 in docs/dynamic_susceptibility_method.md before any run). |
| `180_h6_dashboard.py` | H6 for the dashboard (Amendment 6 working model). |
| `181_amendment7.py` | Amendment 7 (registered 2026-10-29 in docs/dynamic_susceptibility_method.md before any run). |
| `190_basin_map.py` | Build docs/site/basins.html: a self-contained map (inline SVG, no external libraries) of the HydroBASINS levels 6/7/8 basins that touch the 4 scope districts, t |
| `191_sivasagar_basins.py` | Pour-point basin delineation for Sivasagar with WhiteboxTools (the Arunachal Pradesh method: fill_depressions -> d8 pointer / accumulation -> basin above a gaug |
| `192_pull_fabdem_upstream.py` | FABDEM (V1-2, GEE community catalog projects/sat-io/open-datasets/FABDEM) for the area upstream of Sivasagar (Dikhow + Desang catchments traced in scripts/191), |
| `193_grass_check.py` | Run INSIDE a GRASS session (grass84.bat -c EPSG:32646 <location> --exec python scripts/193_grass_check.py). |
| `194_smooth_basins.py` | Sri Lanka step D boundary smoothing for the traced basins (buffer +100 m, -100 m, simplify 80 m, keep the largest polygon, fill holes) on the raw D8 traces from |
| `195_pull_circles.py` | Sub-district (revenue circle) boundaries of the four study districts and the districts split off from them (Hojai, Charaideo). |
| `196_live_rain_skill.py` | How good are the live rain forecasts here? Open-Meteo archived runs (GFS, ECMWF) issued 1, 2 and 3 days ahead against GPM IMERG V07 daily rain, district means,  |
| `197_pull_asdma_reports.py` | ASDMA daily flood reports (public PDFs, copies in the Internet Archive plus the 2026 ones already in docs/research) and the affected population per revenue circ |
| `198_risk_layer.py` | AHP flood risk per revenue circle: hazard x vulnerability. |
| `199_forecast_susceptibility.py` | Test of the flood likelihood map for coming days (docs/forecast_map_method.md, pass rules written first). |
| `200_assistant_test.py` | Fixed question set for the flood assistant (pass rules: docs/assistant_test.md, written before the first run). |
| `delineate_basins.py` | Basin delineation for the 4 current-scope districts (Morigaon, Sivasagar, Nagaon, Karimganj) using HydroSHEDS/HydroBASINS Asia tile (data/hydrobasins/). |
| `dyn_common.py` | Shared grid + masks for the dynamic flood susceptibility work (scripts 130-160). |
| `extract_scope_districts.py` | Extracts the current 4-district scope (Morigaon, Sivasagar, Nagaon, Karimganj) from the state-wide data/boundaries/assam_districts.geojson into its own file, th |
| `fetch_icechunk_pressure_assam.py` | Fetch 3D pressure-level ERA5 for a 5x5 regional grid around each of the 4 scope districts, from the same public AWS Icechunk ERA5 store Seychelles uses (s3://ea |
| `fetch_icechunk_regional_tp_assam.py` | Fetch hourly ERA5 total precipitation on the same 5x5 (0.25 deg) grid used by fetch_icechunk_pressure_assam.py, from the public AWS Icechunk ERA5 store's `singl |
| `gfm_full_season_scan.py` | Full-season GFM scan -- addresses a real gap in pull_gfm_validation.py: that script only checked a handful of HAND-PICKED dates (news-verified onset/peak +/- a  |
| `gfm_gap_years_scan.py` | Digs for Copernicus GFM (Sentinel-1) flood-extent coverage in the years the MODIS GFD scan (manual-0037) could NOT reach: 2019, 2020, 2021, 2023 (MODIS GFD v1 s |
| `gfs_vs_era5_check.py` | Does GFS forecast rain carry skill against ERA5 rain (the model's target) at leads 1-6h, and does it add information beyond the existing Nagaon model? |
| `parse_hysplit_trajectories.py` | Parse HYSPLIT tdump backward-trajectory files and summarize/plot moisture source endpoints, for all 3 validation events run so far (Morigaon 2022, Karimganj 202 |
| `pull_dynamicworld_latest.py` | Pulls the LATEST/current Dynamic World V1 composite for the 4 current-scope districts -- a present-day baseline LULC layer, separate from the event-window (pre/ |
| `pull_dynamicworld_lulc.py` | Pulls Dynamic World V1 (GOOGLE/DYNAMICWORLD/V1) 10m near-real-time LULC for the 4 current-scope districts (Morigaon, Sivasagar, Nagaon, Karimganj), clipped to e |
| `pull_era5_gee.py` | Pull 32 of the 33 A10-A42 forecasting variables (Arunachal Pradesh spec, reused here) for one Assam district, sourced entirely from GEE's ECMWF/ERA5/HOURLY coll |
| `pull_era5_gee_longrecord.py` | Full long-record pull: 32 of the 33 A10-A42 forecasting variables, for one or all 4 Assam districts (Cachar-era Barak Valley pick superseded - current scope is  |
| `pull_era5_interactive.py` | Interactive ERA5 puller - asks for district and year range, then downloads 32 of the 33 A10-A42 forecasting variables from GEE's ECMWF/ERA5/HOURLY collection, a |
| `pull_era5_karimganj.py` | Pilot pull: 32 of the 33 A10-A42 forecasting variables (AP spec) for Karimganj, sourced entirely from GEE's ECMWF/ERA5/HOURLY collection (single consistent sour |
| `pull_fabdem.py` | Pulls FABDEM (Forest And Buildings removed Copernicus DEM) for the current 4-district scope (Morigaon, Sivasagar, Nagaon, Karimganj), clipped to each district's |
| `pull_gfm_karimganj.py` | Pull dry-season non-flood rasters for Karimganj only. |
| `pull_gfm_nonflood.py` | Pull GFM dry-season (non-flood) rasters for RF susceptibility training. |
| `pull_gfm_validation.py` | Downloads real flood-extent validation data from Copernicus Global Flood Monitoring (GFM) for the 4 current-scope districts (Morigaon, Sivasagar, Nagaon, Karimg |
| `pull_gfs_nagaon.py` | Pull GFS forecast precipitation + precipitable water for Nagaon over a date range, all 6-hourly inits, lead 0..MAX_LEAD_H, spatial mean over a 3x3 (0.25 deg) bo |
| `pull_gfs_test.py` | GFS feasibility test pull (verification only, not production) -- Nagaon. |
| `pull_glofas_discharge.py` | Production GloFAS-ERA5 discharge pull for all 4 scope districts, at their verified flood-event dates, as a HEC-RAS inflow-boundary candidate. |
| `pull_glofas_hydrograph.py` | Production GloFAS-ERA5 discharge HYDROGRAPH pull (not just pre/during snapshots) for all 4 scope districts, as the real HEC-RAS unsteady inflow boundary conditi |
| `pull_glofas_q90.py` | Pull GloFAS-ERA5 daily discharge for 2015-2024 at all 4 gauge points and compute Q90 thresholds for Phase 2 dynamic susceptibility features. |
| `pull_glofas_test.py` | Verification pull only (not the production script): real GloFAS-ERA5 historical discharge near the Kampur/Kopili gauge (Nagaon district) for a pre-flood date an |
| `pull_modis_2004_morigaon.py` | Downloads the 2004-06-20 Morigaon MODIS flood event (GLOBAL_FLOOD_DB/ MODIS_EVENTS/V1, event id=2507) as a real local GeoTIFF, clipped to Morigaon's actual dist |
| `pull_soilgrids.py` | Pulls ISRIC SoilGrids topsoil (0-5cm) properties for the current 4-district scope (Morigaon, Sivasagar, Nagaon, Karimganj), clipped to each district's real poly |
| `pull_soilgrids_full_profile.py` | Pulls the FULL 6-depth SoilGrids profile (extends pull_soilgrids.py, which only pulled the 0-5cm topsoil layer) for the 4 current-scope districts, and converts  |
| `pull_worldpop.py` | Pulls WorldPop population-density data for the 4 current-scope districts, for exposure/damage-estimate use alongside the hazard-modeling data already pulled (FA |
| `rainfall_nowcast_pilot.py` | 0-6 hour precipitation nowcasting pilot (v0) -- our own version of the Seychelles project's ML approach, but literature-anchored to a specific method rather tha |
| `scan_modis_gfd_events.py` | Scans the MODIS Global Flood Database (Tellman et al. |
| `summarise_stack_runs.py` | Summarise the CNN-into-base stacking runs: seed-to-seed spread (Nagaon) and the control-vs-stacked gain for every district that finished. |
| `v2_10_pinn_diagnostic.py` | v2 step 1 -- the Seychelles "PINN" AS WRITTEN, ported to Assam. |
| `v2_20_seychelles_ensemble.py` | v2 step 2 -- the Seychelles production ensemble AS WRITTEN, evaluated against Assam v1. |

## Sivasagar: HEC-RAS teacher and GNN student (`scripts/hecras_sivasagar/`, 135 files)

| File | What it says it does |
|---|---|
| `01_prep_domain.py` | Sivasagar HEC-RAS teacher, step 1: hydrological domain, hydro-conditioned terrain, channel variants. |
| `02_pull_rain.py` | Sivasagar HEC-RAS teacher, step 2: hourly ERA5-Land precipitation averaged over the model DOMAIN (decision D3). |
| `03_setup_project.py` | Sivasagar HEC-RAS teacher, step 3: build a headless HEC-RAS 2D project (pattern of Arunachal setup_project_namsai.py). |
| `04_run_event.py` | Sivasagar HEC-RAS teacher, step 4: run one event on a finished project. |
| `05_score.py` | Sivasagar HEC-RAS teacher, step 5: score a result HDF against a GFM Sentinel-1 flood scene (rule in docs/sivasagar_teacher_spec.md s3). |
| `06_calibrate.py` | Calibration batch (rule s3): 3 channel depths x 3 runoff ratios, 2026-07-05 00:00 + 432 h, scored on the 2026-07-17 scene ONLY. |
| `07_pull_rain_grid.py` | Sivasagar HEC-RAS teacher v1 test, step 7: hourly ERA5-Land precipitation as a SPATIAL grid over the model domain (cause (a) test, spec s9). |
| `08_make_rain_netcdf.py` | Step 8: ERA5-Land hourly grid (07_pull_rain_grid.py) -> HEC-RAS GDAL-raster NetCDF in EPSG:32646, hourly depth in mm times RATIO, variable APCP_surface. |
| `09_run_grid.py` | Step 9: run the gridded-rain project (hecras_c600_d4_grid, built by hand from hecras_c600_d4 + set_gridded_precipitation) for N hours from 2026-07-05 00:00. |
| `10_run_slope_test.py` | Exit-boundary test: same model as c600_d4 / runoff 30%, normal-depth exit slope x10 (0.00314 instead of 0.000314), 5 Jul 00:00 + 312 h (to 18 Jul 00:00), unifor |
| `12_false_alarm_breakdown.py` | False-alarm anatomy (scoring-only, no HEC-RAS): where do model-flooded / GFM-dry pixels sit? python scripts/hecras_sivasagar/12_false_alarm_breakdown.py results |
| `13_pull_landcover.py` | ESA WorldCover v200 (class codes) and JRC GSW occurrence/seasonality at 100 m, EPSG:32646, over the model domain bbox. |
| `14_drims_check.py` | Compare model maximum flooded cropland inside Sivasagar district with the DRIMS cumulative figure (28,356 ha = 283.6 km2, 19 Jul-16 Aug 2026, Sentinel Assam 202 |
| `15_window_and_null.py` | (1) DRIMS comparison with the max taken only over 19 Jul 00:00 - 16 Aug 24:00 output hours. |
| `16_pull_s1.py` | Sentinel-1 GRD (IW) VV/VH backscatter, mean-aggregated to 100 m EPSG:32646 over the model domain bbox, for the GFM scene passes and the 07-05 pre-event pass. |
| `17_s1_signal_test.py` | Do model-flooded / GFM-dry ('false alarm') pixels carry a flood signal in the raw Sentinel-1 backscatter? On the 100 m grid of data/s1_*_100m.tif (16_pull_s1.py |
| `18_dense_burn.py` | Denser drainage network test: burn 4 m along every 30 m cell with >= THR km2 upstream (baseline THR = 10 km2). |
| `19_landcover_n.py` | Land-cover Manning's n test: copy hecras_c600_d4 -> hecras_c600_d4_lcn, add an ESA WorldCover (100 m) land-cover layer with the NLCD-style starter n table (ras_ |
| `21_static_graph.py` | Static mesh graph of the frozen teacher (c600 d4) for the GNN student: node features (cell x,y, min elevation, area, Manning n), edges = faces joining two cells |
| `22_make_events.py` | Training event list for the GNN student (decision 2026-11-04): 96 h windows of domain-mean ERA5-Land hourly rain from the monsoon seasons pulled by 20_pull_rain |
| `23_run_batch.py` | Run the surrogate training events on the frozen teacher (hecras_c600_d4, runoff 0.3, cold start) and keep compact outputs. |
| `24_train_gnn.py` | GNN student v1 (PHYS=0) / v2 (PHYS>0, adds domain mass-balance loss from the HEC-RAS cell volume-elevation tables): learns the HEC-RAS (frozen teacher) one-hour |
| `26_train_direct.py` | DIRECT (non-autoregressive) GNN student v3: the teacher is a cold-start, uniform-rain model, so depth at hour t is a function of the static mesh and the rain hi |
| `28_extent_eval.py` | Flood-EXTENT agreement of the GNN student with its HEC-RAS teacher on the held-out events, at the 20 m GFM pixel grid used for G1 scoring. |
| `30_timing_check.py` | H1b timing check (scoring-only, no HEC-RAS run). |
| `31_pull_s1_sameorbit.py` | Sentinel-1 GRD (IW) VV/VH backscatter, mean-aggregated to 100 m EPSG:32646 over the model domain bbox, for the GFM scene passes and the 07-05 pre-event pass. |
| `32_pull_imerg_grid.py` | H2b: GPM IMERG V07 (GEE NASA/GPM_L3/IMERG_V07, half-hourly 'precipitation' mm/hr, 0.1 deg) over the model domain, as an independent rain product to compare with |
| `33_grid_rain_project.py` | H2b test: clone the gridded-rain project (hecras_c600_d4_grid; u01 already has Met BC Gridded + ET Mode=None + CRLF, decision log Chroma 'HEC-RAS 7.0.1 gridded  |
| `34_run_grid_project.py` | Run a cloned gridded-rain project (33_grid_rain_project.py) from 2026-07-05 00:00 for N hours. |
| `35_wide_burn.py` | H5 under-conveyance test: burn the 4 m channel with a WIDTH that grows with upstream area, instead of one 30 m pixel. |
| `36_swap_terrain.py` | Clone a finished gridded-rain project and swap ONLY the terrain raster (03_setup_project.py --from-depth pattern; HEC-RAS recomputes the cell/face property tabl |
| `38_raw_burn.py` | H6 filled-DEM test: terrain = RAW FABDEM (no depression filling) with the same 4 m burn on the same >=10 km2 stream pixels (stream_mask.tif from the filled DEM) |
| `40_pull_gfm_domain.py` | Held-out GFM scenes clipped to the MODEL DOMAIN (pre-registered in Chroma manual-0238, 2026-11-05). |
| `42_score_heldout.py` | Score a configuration on the pre-registered HELD-OUT GFM set (Chroma manual-0238): all passes in data/gfm_domain/passes.csv (07-06..07-22 and 08-09..08-22, minu |
| `44_filter_test.py` | Puddle test (no HEC-RAS): does removing shallow / disconnected wet cells raise skill? (advisor 2026-11-05; Chroma manual-0243) Filters applied to model wet pixe |
| `45_export_viz.py` | (v2 2026-11-06: map layer = share of each 600 m cell under water, from the 20 m pixel terrain used for G1 scoring; cell-minimum depth > 0.1 m is NOT shown becau |
| `48_student_summary.py` | Student baseline summary vs the pre-registered rule (Chroma manual-0248/0252). |
| `49_tau_fine.py` | Fine depth-cutoff calibration for the student (pre-registered in Chroma, 2026-11-06). |
| `52_audit_map_ownership.py` | Audit nearest-centre flood mapping against actual HEC-RAS cell ownership. |
| `53_ridge_candidates.py` | Terrain-only ridge candidate screen for A2 (not a levee survey or LANDMARK). |
| `54_build_ridge_project.py` | Build isolated A2 ridge-aligned mesh; never overwrite baseline projects. |
| `55_score_ridge_pilot.py` | Full-grid paired calibration check for registered A2 ridge-alignment pilot. |
| `56_trace_excess_water.py` | Diagnostic only: trace July 17 false alarms through saved raw RAS output. |
| `57_check_local_vs_routed.py` | Bound routed water at false-alarm cells from saved HEC-RAS volume tables. |
| `58_trace_face_flux.py` | Reconstruct flux across boundary of July-17 false-alarm cell set. |
| `59_gauge_mapping_audit.py` | Read-only gauge/cell sensitivity audit of existing July teacher runs. |
| `60_verify_cwc_primary.py` | Verify archived hydrological observations against the public CWC API. |
| `61_gauge_rain_audit.py` | Compare stored model precipitation and CWC MPS point observations. |
| `62_validate_rain_correction.py` | B1: fixed daily IDW2 residual correction, leave-one-station-out validation. |
| `63_build_rain_b1.py` | Build isolated B1 project after registered withheld-rain checks pass. |
| `64_score_rain_b1.py` | Paired flood extent and four-gauge rise checks for same-mesh pilots. |
| `65_headwater_budget.py` | Saved-output elevation-band budgets; no hourly face-flux integration. |
| `66_channel_face_audit.py` | Trace two terrain-derived trunks and inspect saved channel-crossing faces. |
| `67_channel_alignment.py` | Compare modeled D8 burns with independent GRWL river centerlines. |
| `68_build_channel_c3.py` | Build the preregistered C3 channel-only mesh experiment using RAS Commander. |
| `69_score_channel_c3.py` | Registered paired checks for the C3 mesh or D1 raw-terrain experiment. |
| `70_run_channel_c3.py` | Run C3 through RAS Commander and score automatically after completion. |
| `71_catchment_pulses.py` | Net export pulses from fixed mesh-cell groups near delineated basins. |
| `72_audit_solver_diagnostics.py` | Audit saved solver diagnostics; hourly samples are not all solver steps. |
| `73_audit_rise_timing.py` | Descriptive timing/amplitude audit on saved July runs, no fitting. |
| `74_inventory_saved_inputs.py` | Inventory saved result fingerprints, avoiding filename-only assumptions. |
| `75_build_raw_imerg_d1.py` | D1: clone the IMERG control and substitute the existing raw-burn terrain. |
| `77_run_raw_imerg_d1.py` | Run registered D1 sequentially with project-specific cutoff cancellation. |
| `78_extract_gauge_profiles.py` | Read-only cross-section and gauge-placement diagnostics, not surveyed banks. |
| `79_audit_local_connections.py` | Lowest face-barrier paths from river cells towards nearby off-river cells. |
| `80_compare_terrain_connections.py` | Compare mesh connection thresholds to paths through the actual DEM. |
| `81_trace_instantaneous_connections.py` | Trace directed active face-velocity paths at two saved instants. |
| `82_map_official_structures.py` | Map visually checked facts from official local plans; no model changes. |
| `83_summarize_geometry_audit.py` | Summarize exploratory rise changes at fixed D8 river anchors. |
| `84_screen_gsmap.py` | Screen JAXA GSMaP against the same CWC gauge days as the IMERG control. |
| `85_build_intensity_loss.py` | Build the E6 constant-rate rainfall-loss pilot from the saved IMERG control. |
| `86_build_landcover_roughness.py` | Preflight centroid-sampled roughness in the compiled face tables of an E6 clone. |
| `87_validate_roughness_2024.py` | Run frozen E7 on the independently observed July 2024 Sivasagar flood. |
| `88_test_lower_dikhow_outlet.py` | Run the preregistered August 2026 lower-Dikhow outlet sensitivity test. |
| `89_validate_lower_dikhow_2024.py` | Run the paired 2024 independent check for the August lower-Dikhow pilot. |
| `90_test_dikhow_stage.py` | Test a stage hydrograph at the relocated lower-Dikhow boundary. |
| `91_trace_native_outlet_budget.py` | Trace saved native face volumes across the August model's tributary and lowland cells. |
| `92_test_suspect_drainage_cuts.py` | Repair two unsupported cuts and compare to the August E8 normal-depth run. |
| `93_freeze_teacher.py` | Teacher freeze decision (registered in TASK.md, 19 Nov 2026 13:25 IST, before scoring). |
| `94_build_1d2d.py` | F1: 1D-2D teacher pilot (registered in TASK.md 19 Nov 2026 before build/results). |
| `95_run_1d2d.py` | F1 1D-2D pilot: compile, patch E7 WorldCover face roughness, run (scratch or full), report. |
| `97_score_1d2d.py` | Registered paired checks for F1 (1D-2D) vs frozen E7, same scenes/rules as 69_score_channel_c3.py. |
| `98_build_run_h1_hillcn.py` | H1 (registered TASK.md 19 Nov 16:29): E7 with SCS-CN (GCN250 Average -> AMC III, Ia=0.2S) net rain inside the Dikhow (Sivasagar gauge) and Desang (Nanglamoragha |
| `99_score_h1.py` | H1 hill SCS-CN vs frozen E7 (adapted from 97_score_1d2d.py; same mesh, so no corridor exclusion). |
| `100_build_h2_deficit.py` | H2 (registered TASK.md 19 Nov 17:40): E7 with a deficit-and-constant loss (HEC-HMS method; soil deficit recovers between storms) inside the Dikhow (Sivasagar ga |
| `101_h3_lines_ramp.py` | H3 hybrid teacher, step 1 (registered TASK.md 20 Nov 2026): trace the two inflow lines + upstream basins from the D8 grid, then build/run the zero-rain 2D RAMP  |
| `102_h3_basin_rain.py` | H3 step 2: basin-mean gross IMERG (mm/h) and pixel coverage fractions for the two traced inflow basins (see 101_h3_lines_ramp.py). |
| `103_h3_calibrate.py` | H3 step 3 (registered 20 Nov): fit a lumped deficit-constant + linear-reservoir model per hill basin to stage ANOMALIES at the upstream gauge (Bihubar for Dikho |
| `104_build_run_h3.py` | H3 build/run (registered TASK.md 20 Nov): E7 with hill rain-on-grid removed inside the two traced inflow basins (pixel coverage share) and the fitted lumped-mod |
| `105_score_h3.py` | H1 hill SCS-CN vs frozen E7 (adapted from 97_score_1d2d.py; same mesh, so no corridor exclusion). |
| `107_student_diagnosis.py` | READ-ONLY diagnosis of why the GNN student's flood EXTENT is weak (no training, no HEC-RAS runs). |
| `108_student_diagnosis2.py` | READ-ONLY diagnosis part 2 (no training, no HEC-RAS runs): loss domain vs scored domain, shallow-cell accuracy, kNN-on-rain-features baseline, rain/time alignme |
| `109_student_diagnosis3.py` | READ-ONLY diagnosis part 3: generalisation gap (train vs val vs test extent), spatial structure of the error. |
| `110_extent_threshold_sweep.py` | READ-ONLY: how does student-vs-teacher extent change if the wet threshold (default 0.1 m) is relaxed? python 110_extent_threshold_sweep.py direct_cont_e7 |
| `111_train_extent_aware.py` | S-E7x: fine-tune the E7 student so it learns the shallow floodplain (registered TASK.md 20 Nov 2026, before running). |
| `114_c3_ramp.py` | H3 hybrid teacher, step 1 (registered TASK.md 20 Nov 2026): trace the two inflow lines + upstream basins from the D8 grid, then build/run the zero-rain 2D RAMP  |
| `115_c3_ramp_score.py` | Score the C3R ramp (registered TASK.md 21 Nov): stage rise vs inflow at the Bihubar / Desangpani gauge locations on the 100 m corridor mesh. |
| `116_build_f2r_ramp.py` | F2R (registered TASK.md 21 Nov 14:40): F1 build with reach extended to 89 km, zero rain, ramp inflow into the 1D head. |
| `117_run_f2r.py` | F1 1D-2D pilot: compile, patch E7 WorldCover face roughness, run (scratch or full), report. |
| `118_score_f2r.py` | Score F2R (registered TASK.md 21 Nov 14:40): 1D water-surface rise at the XS nearest Bihubar vs inflow on the rising limb. |
| `120_flood_vs_rivers.py` | Where does observed (GFM) flooding sit relative to the rivers that cross the Sivasagar mesh perimeter? Read-only diagnostic, no model run. |
| `121_embankment_crest_check.py` | Are the flood embankments visible in the terrain the teacher uses? Read-only. |
| `122_normal_depth_screen.py` | F2R2 pre-screen (cheap, no HEC-RAS run): Manning normal-depth rating at the Bihubar cross-section of the F2R 1D geometry. |
| `123_build_f2r2.py` | F2R2 (registered TASK.md 8 Dec 2026): F2R with the perimeter widened where the Dikhow left it, so the 1D reach runs to the real outlet. |
| `124_run_f2r2.py` | F1 1D-2D pilot: compile, patch E7 WorldCover face roughness, run (scratch or full), report. |
| `125_score_f2r2.py` | Score F2R (registered TASK.md 21 Nov 14:40): 1D water-surface rise at the XS nearest Bihubar vs inflow on the rising limb. |
| `126_build_f2r3.py` | F2R3 = F2R2 + 115 m end walls on every XS (TASK.md F2R3 REGISTRATION 8 Dec). |
| `127_run_f2r3.py` | F1 1D-2D pilot: compile, patch E7 WorldCover face roughness, run (scratch or full), report. |
| `128_score_f2r3.py` | Score F2R (registered TASK.md 21 Nov 14:40): 1D water-surface rise at the XS nearest Bihubar vs inflow on the rising limb. |
| `129_build_f2r4.py` | F2R4 = F2R3 with the lateral weir starting 1,500 m below the head. |
| `130_run_f2r4.py` | F1 1D-2D pilot: compile, patch E7 WorldCover face roughness, run (scratch or full), report. |
| `131_score_f2r4.py` | Score F2R (registered TASK.md 21 Nov 14:40): 1D water-surface rise at the XS nearest Bihubar vs inflow on the rising limb. |
| `133_run_f2r5.py` | F1 1D-2D pilot: compile, patch E7 WorldCover face roughness, run (scratch or full), report. |
| `134_score_f2r5.py` | Score F2R (registered TASK.md 21 Nov 14:40): 1D water-surface rise at the XS nearest Bihubar vs inflow on the rising limb. |
| `135_h4_calibrate.py` | H4 step 1 (registered TASK.md 9 Dec 2026): refit the H3 lumped hill model for the Dikhow basin on July 2026 Bihubar stage ANOMALIES, through the F2R5 model's ow |
| `136_build_run_h4.py` | H4 build/run (registered TASK.md 9 Dec 2026): F2R5 compiled geometry (1D Dikhow, Normal 2D lateral overflow, WorldCover n) + E7 net rain grid with the Dikhow hi |
| `137_score_h4.py` | Registered paired checks for F1 (1D-2D) vs frozen E7, same scenes/rules as 69_score_channel_c3.py. |
| `138_fa_anatomy_h4.py` | Diagnostic only (no run, no verdict change): where do the 17/22 Jul false alarms sit, E7 vs H4? Splits model-wet/GFM-dry pixels by MERIT catchment part (Dikhow  |
| `139_et_screen.py` | ET go/no-go screen (registered TASK.md 10 Dec 2026). |
| `140_dem_screen.py` | DEM go/no-go screen (registered TASK.md 10 Dec 2026). |
| `142_ensemble_student.py` | S-ENS (registered TASK.md 10 Dec 2026): mean depth of several student checkpoints, scored with 49_tau_fine rules. |
| `143_hybrid_student.py` | S-HYB (registered TASK.md 10 Dec 2026): w*GNN-ensemble + (1-w)*kNN-3 rain-analogue depth; w and cutoff chosen on VAL. |
| `144_terrain_swap_e7.py` | E7 terrain-swap test (registered TASK.md 10 Dec 2026). |
| `145_l1a_breach.py` | L1-A: open mapped road/rail crossings before depression filling (registered in TASK.md 11 Dec 2026, before any run). |
| `146_l2a_ceiling.py` | L2-A ceiling screen (registered TASK.md 11 Dec 2026): could Brahmaputra stage at E7's one outlet ever pass? No HEC-RAS run. |
| `147_l1c_ceiling.py` | L1-C ceiling screen (registered TASK.md 13 Dec 2026, before computing). |
| `148_l1c_pull_gfm.py` | L1-C data (registered TASK.md 13 Dec 2026): the four August 2026 GFM passes on ONE 20 m grid (domain bbox, EPSG:27703), same mosaic rule as 40_pull_gfm_domain.p |
| `149_l1c_mason.py` | L1-C: Mason et al. |
| `150_plain_unfill.py` | Arms P / PH (registered TASK.md 13 Dec 2026 20:20): E7 terrain with plain depressions left unfilled. |
| `151_check_2024.py` | 1 Jul 2024 independent check for a terrain-swap arm (registered rule: run only if gates a-e pass; CSI must not drop vs E7 0.2172). |
| `152_noise_floor.py` | Observation noise floor for the 17/22 Jul 2026 scenes (registered TASK.md 16 Dec 2026, before any map was made). |
| `153_pa_select.py` | Arm PA (registered TASK.md 13 Dec 2026 20:27): unfill only plain depressions that were DRY in August 2026 GFM. |
| `153_window_check.py` | Window check for the live page (registered TASK.md 18 Dec 2026, before running): does the student with a fixed 96 h rain window follow HEC-RAS past hour 96? Siv |
| `154_pw_build.py` | Arm PW (registered TASK.md 13 Dec 2026 20:33): P terrain + constant loss refitted so applied July rain = 0.5 x gross IMERG. |
| `hecras_io.py` | Small text-file helpers for the Namsai HEC-RAS project's .p01 (plan) and .u01 (unsteady flow) files. |

## Kopili basin (Nagaon, Morigaon) (`scripts/hecras_kopili/`, 17 files)

| File | What it says it does |
|---|---|
| `01_prep_domain.py` | Kopili HEC-RAS teacher, step 1: hydrological domain, hydro-conditioned terrain, channel variants. |
| `02_pull_rain.py` | Kopili HEC-RAS teacher, step 2: hourly ERA5-Land precipitation averaged over the model DOMAIN (decision D3). |
| `03_setup_project.py` | Kopili HEC-RAS teacher, step 3: build a headless HEC-RAS 2D project (pattern of Arunachal setup_project_namsai.py). |
| `13_pull_landcover.py` | ESA WorldCover v200 (class codes) and JRC GSW occurrence/seasonality at 100 m, EPSG:32646, over the model domain bbox. |
| `21_static_graph.py` | Static mesh graph of the frozen teacher (c600 d4) for the GNN student: node features (cell x,y, min elevation, area, Manning n), edges = faces joining two cells |
| `22_make_events.py` | Training event list for the GNN student (decision 2026-11-04): 96 h windows of domain-mean ERA5-Land hourly rain from the monsoon seasons pulled by 20_pull_rain |
| `23_run_batch.py` | Run the surrogate training events on the frozen teacher (hecras_c600_d4, runoff 0.3, cold start) and keep compact outputs. |
| `26_train_direct.py` | DIRECT (non-autoregressive) GNN student v3: the teacher is a cold-start, uniform-rain model, so depth at hour t is a function of the static mesh and the rain hi |
| `28_extent_eval.py` | Flood-EXTENT agreement of the GNN student with its HEC-RAS teacher on the held-out events, at the 20 m GFM pixel grid used for G1 scoring. |
| `49_tau_fine.py` | Fine depth-cutoff calibration for the student (pre-registered in Chroma, 2026-11-06). |
| `111_train_extent_aware.py` | S-E7x: fine-tune the E7 student so it learns the shallow floodplain (registered TASK.md 20 Nov 2026, before running). |
| `119_make_e7n.py` | District E7 teacher: copy hecras_c1000_d4 -> hecras_c1000_d4_e7n and write E7 WorldCover roughness (same method as Sivasagar E7: face n at internal face midpoin |
| `120_compile.py` | 2 h dry-ish compile run so g01.hdf gets hydraulic property tables. |
| `121_make_pixmap.py` | Pixel map for student scoring (replaces the satellite-scene cache of 05_score.py): 30 m FABDEM pixels over the model domain; cid = nearest real HEC-RAS cell cen |
| `140_district_masks.py` | District masks on the Kopili pixel map grid (same window/transform as 121_make_pixmap.py). |
| `141_tau_fine_districts.py` | PER-DISTRICT version (Nagaon, Morigaon masks): tau chosen on VAL inside each district, TEST scored inside it. |
| `hecras_io.py` | Small text-file helpers for the Namsai HEC-RAS project's .p01 (plan) and .u01 (unsteady flow) files. |

## Karimganj (`scripts/hecras_karimganj/`, 15 files)

| File | What it says it does |
|---|---|
| `01_prep_domain.py` | Karimganj HEC-RAS teacher, step 1: hydrological domain, hydro-conditioned terrain, channel variants. |
| `02_pull_rain.py` | Karimganj HEC-RAS teacher, step 2: hourly ERA5-Land precipitation averaged over the model DOMAIN (decision D3). |
| `03_setup_project.py` | Karimganj HEC-RAS teacher, step 3: build a headless HEC-RAS 2D project (pattern of Arunachal setup_project_namsai.py). |
| `13_pull_landcover.py` | ESA WorldCover v200 (class codes) and JRC GSW occurrence/seasonality at 100 m, EPSG:32646, over the model domain bbox. |
| `21_static_graph.py` | Static mesh graph of the frozen teacher (c600 d4) for the GNN student: node features (cell x,y, min elevation, area, Manning n), edges = faces joining two cells |
| `22_make_events.py` | Training event list for the GNN student (decision 2026-11-04): 96 h windows of domain-mean ERA5-Land hourly rain from the monsoon seasons pulled by 20_pull_rain |
| `23_run_batch.py` | Run the surrogate training events on the frozen teacher (hecras_c600_d4, runoff 0.3, cold start) and keep compact outputs. |
| `26_train_direct.py` | DIRECT (non-autoregressive) GNN student v3: the teacher is a cold-start, uniform-rain model, so depth at hour t is a function of the static mesh and the rain hi |
| `28_extent_eval.py` | Flood-EXTENT agreement of the GNN student with its HEC-RAS teacher on the held-out events, at the 20 m GFM pixel grid used for G1 scoring. |
| `49_tau_fine.py` | Fine depth-cutoff calibration for the student (pre-registered in Chroma, 2026-11-06). |
| `111_train_extent_aware.py` | S-E7x: fine-tune the E7 student so it learns the shallow floodplain (registered TASK.md 20 Nov 2026, before running). |
| `119_make_e7n.py` | District E7 teacher: copy hecras_c600_d4 -> hecras_c600_d4_e7n and write E7 WorldCover roughness (same method as Sivasagar E7: face n at internal face midpoints |
| `120_compile.py` | 2 h dry-ish compile run so g01.hdf gets hydraulic property tables. |
| `121_make_pixmap.py` | Pixel map for student scoring (replaces the satellite-scene cache of 05_score.py): 30 m FABDEM pixels over the model domain; cid = nearest real HEC-RAS cell cen |
| `hecras_io.py` | Small text-file helpers for the Namsai HEC-RAS project's .p01 (plan) and .u01 (unsteady flow) files. |

## Data preparation (`scripts/data_prep/`, 1 files)

| File | What it says it does |
|---|---|
| `s3_archive.py` | Archive of this project's data and code to S3 bucket assam-thesis. |
