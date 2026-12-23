export interface District {
  id: string
  label: string
  lat: number
  lon: number
  elev_m: number
  river: string
  h1_corr: number
  h1_heavy_cov: number
}

export interface ForecastResponse {
  district: string
  issue_dt: string
  in_test: boolean
  event: string | null
  horizons: {
    lead: number
    label: string
    target_dt: string
    q10: number
    q50: number
    q90: number
    is_real: boolean
  }[]
}

export interface DayCompResponse {
  district: string
  date: string
  lead: number
  in_test: boolean
  labels: string[]
  actual: (number | null)[]
  predicted: (number | null)[]
  q90: (number | null)[]
  model_corr: number
  model_heavy_cov: number
  rmse_day: number | null
  bias_day: number | null
  hits: number
  misses: number
  false_alarms: number
  available: boolean
  model: string
}

export interface SceneDate {
  date: string
  obs_frac: number
  flood_frac_obs: number | null
}

export interface MapMeta {
  district: string
  date: string
  bounds: [[number, number], [number, number]]
  r5_mean_mm: number
  amc_class: string
  model: string
  observed_available: boolean
  observed_flood_pct?: number
  h6_auc_this_scene?: number
  h6_mean_prob_pct?: number
  h6_available?: boolean
}

export interface SuscStatus {
  labels: Record<string, { scenes_checked: number; usable_scenes: number; latest_date: string }>
  ahp: { cr_10: number; weights_10: Record<string, number>; source: string } | null
  criteria: { criterion: string; districts_pass: number; pass: boolean }[] | null
  results: { district: string; arm: string; auc: number; within_auc: number; spearman: number; csi: number }[] | null
  results_final: boolean
  static_layers: Record<string, string>
}

export interface RainWindowData {
  date: string
  source: string
  days: string[]
  rain_mm: (number | null)[]
  in_r5: boolean[]
}

export interface RainEvalRow {
  district: string
  scale: string
  forecast: string
  corr: number
  SS_vs_persistence: number
  heavy_CSI: number | null
}

export const DISTRICT_DISPLAY: Record<string, string> = {
  marigaon: 'Morigaon',
  nagaon: 'Nagaon',
  karimganj: 'Karimganj',
  sivasagar: 'Sivasagar',
}

export const displayDistrict = (id: string, fallback?: string) =>
  DISTRICT_DISPLAY[id.toLowerCase()] ?? fallback ?? id

// Assistant (backend/agent.py)
export type SuscAction = { type: 'susc'; district: string; date: string }
/** rain: 97 hourly values as the simulator takes them (already reduced to the 30% that runs off) */
export type SimScenario = {
  type: 'sim'
  district: string
  region: 'sivasagar' | 'kopili' | 'karimganj'
  rain: number[]
  hour: number
  label: string
  places?: WorstPlace[]
}
/** one of the worst 5 km squares: marker position is the centre of its water */
export type WorstPlace = { rank: number; place: string; lat: number; lon: number; flooded_km2: number; size_km2: number; mean_depth_m: number }
export type CircleFlood = { circle: string; flooded_km2: number; size_km2: number; flooded_pct: number; mean_depth_m: number }
/** public/boundaries/circles.json (scripts/195_pull_circles.py) */
export type CircleShapes = GeoJSON.FeatureCollection<GeoJSON.Polygon | GeoJSON.MultiPolygon, { circle: string; district: string }>
/** backend/live_rain.py overview() */
export type LiveOverview = {
  fetched_at: string
  days: { date: string; ecmwf: number | null; gfs: number | null; imd: string | null }[]
  imd: { basin: string; same_basin: boolean; url: string; available: boolean; issued: string | null; current: boolean }
}
/** backend/risk.py */
export type RiskCircle = {
  circle: string
  hazard_pct: number
  vulnerability: number
  risk_class: number
  label: string
  long_term_label: string
  observed_pct: number | null
  population_2011: number
  people_per_km2: number
}
export type RiskData = { district: string; date: string | null; classes: string[]; circles: RiskCircle[]; missed: string[] }
export type RiskAction = { type: 'risk'; district: string; date: string | null }
export type MapFocus = { lat: number; lon: number }
export type ForecastAction = { type: 'forecast'; district: string; lead: number }
export type ForecastLeads = Record<string, { shown: boolean; typical_factor: number; within_2x: number }>
export interface ForecastMap {
  date: string
  lead: number
  bounds: [[number, number], [number, number]]
  mean_prob_pct: number
  rain_source: 'ecmwf' | 'repeat'
  test: { typical_factor: number; factor_observed: number; within_2x: number; big_share_of_seen: number }
  rain_coming_mm: number
  rain_past5_mm: number
  satellite_rain_to: string
  soil_to: string
  river_to: string
  scene_age_days: number | null
  out_of_season: boolean
}

export type AgentAction = SuscAction | RiskAction | ForecastAction | SimScenario
export type AgentCard = { title: string; facts?: Record<string, string>; notes?: string[]; error?: string; circles?: CircleFlood[]; action?: AgentAction }
