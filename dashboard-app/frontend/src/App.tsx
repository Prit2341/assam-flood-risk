import { useEffect, useState, Suspense, lazy } from 'react'
import { clsx } from 'clsx'
import Sidebar from './components/Sidebar'
import DatePicker from './components/DatePicker'
import MapPlate from './components/MapPlate'
import ModelNotesDrawer from './components/ModelNotesDrawer'
import LiveRain from './components/LiveRain'
import RiskPanel from './components/RiskPanel'
import ForecastPanel from './components/ForecastPanel'
import AssistantPanel from './components/AssistantPanel'
import {
  AgentAction,
  MapFocus,
  DayCompResponse,
  displayDistrict,
  District,
  MapMeta,
  RainWindowData,
  RiskData,
  ForecastLeads,
  ForecastMap,
  SceneDate,
  SimScenario,
  SuscStatus,
} from './types'

// Loaded only when first shown, so the page opens without the simulation and chart code
const SimulationView = lazy(() => import('./components/SimulationView'))
const CesiumSimView = lazy(() => import('./components/CesiumSimView'))
const RainfallCharts = lazy(() => import('./components/RainfallCharts'))
const Loading = () => <p className="sheet px-[18px] py-4 text-[13px] text-ink-muted">Loading&hellip;</p>

const DEFAULT_DATE = '2024-07-11'
const DEFAULT_DISTRICT = 'marigaon'

const formatLongDate = (iso: string) => {
  if (!iso) return ''
  const dt = new Date(`${iso}T00:00:00`)
  if (Number.isNaN(dt.getTime())) return iso
  return dt.toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' })
}

export default function App() {
  const [districts, setDistricts] = useState<District[]>([])
  const [active, setActive] = useState(DEFAULT_DISTRICT)
  const [mode, setMode] = useState<'susc' | 'sim' | 'sim3d'>('susc')
  const [simStatus, setSimStatus] = useState<{ text: string; tone: 'ok' | 'warn' | 'err' }>({
    text: 'Ready to load',
    tone: 'warn',
  })
  const [date, setDate] = useState(DEFAULT_DATE)
  const [lead, setLead] = useState(1)
  const [layer, setLayer] = useState('ml_h6')
  const [opacity, setOpacity] = useState(0.8)
  const [notesOpen, setNotesOpen] = useState(false)
  const [askOpen, setAskOpen] = useState(false)
  const [focus, setFocus] = useState<MapFocus | null>(null)
  const [scenario, setScenario] = useState<SimScenario | null>(null)
  const [mobileNavOpen, setMobileNavOpen] = useState(false)

  const [status, setStatus] = useState<SuscStatus | null>(null)
  const [scenes, setScenes] = useState<SceneDate[]>([])
  const [meta, setMeta] = useState<MapMeta | null>(null)
  const [metaErr, setMetaErr] = useState<string | null>(null)
  const [dayComp, setDayComp] = useState<DayCompResponse | null>(null)
  const [dayCompLoading, setDayCompLoading] = useState(true)
  const [rainWindow, setRainWindow] = useState<RainWindowData | null>(null)
  const [apiOffline, setApiOffline] = useState(false)
  const [risk, setRisk] = useState<RiskData | null>(null)
  const [riskErr, setRiskErr] = useState<string | null>(null)
  const [fcLead, setFcLead] = useState(1)
  const [fcLeads, setFcLeads] = useState<ForecastLeads | null>(null)
  const [fc, setFc] = useState<ForecastMap | null>(null)
  const [fcErr, setFcErr] = useState<string | null>(null)

  useEffect(() => {
    fetch('/api/districts')
      .then(r => {
        if (!r.ok) throw new Error('offline')
        return r.json()
      })
      .then((d: District[]) => {
        setDistricts(d)
        setApiOffline(false)
      })
      .catch(() => setApiOffline(true))

    fetch('/api/susc/status')
      .then(r => (r.ok ? r.json() : null))
      .then(setStatus)
      .catch(() => {})
  }, [])

  // Each request below is ignored once the district or date has changed again, so a slow old reply cannot replace a newer one
  useEffect(() => {
    let old = false
    fetch(`/api/susc/dates/${active}`)
      .then(r => (r.ok ? r.json() : []))
      .then((d: SceneDate[]) => { if (!old) setScenes(d) })
      .catch(() => { if (!old) setScenes([]) })
    return () => { old = true }
  }, [active])

  useEffect(() => {
    let old = false
    setMetaErr(null)
    fetch(`/api/susc/map/${active}?date=${date}`)
      .then(async r => {
        if (!r.ok) {
          const body = await r.json().catch(() => ({}))
          throw new Error(body.detail ?? 'No map metadata returned.')
        }
        return r.json()
      })
      .then((m: MapMeta) => {
        if (old) return
        setMeta(m)
        setApiOffline(false)
        if (layer.startsWith('ml_h6') && !m.h6_available && m.observed_available) {
          setLayer('observed')
        }
      })
      .catch(e => {
        if (old) return
        setMeta(null)
        setMetaErr(String(e.message ?? e))
      })
    return () => { old = true }
  }, [active, date])

  useEffect(() => {
    let old = false
    setDayCompLoading(true)
    fetch(`/api/daycomp/${active}?date=${date}&lead=${lead}`)
      .then(r => (r.ok ? r.json() : null))
      .then((d: DayCompResponse | null) => {
        if (old) return
        setDayComp(d)
        setDayCompLoading(false)
      })
      .catch(() => {
        if (old) return
        setDayComp(null)
        setDayCompLoading(false)
      })
    return () => { old = true }
  }, [active, date, lead])

  useEffect(() => {
    let old = false
    fetch(`/api/susc/rain_window/${active}?date=${date}`)
      .then(r => (r.ok ? r.json() : null))
      .then(d => { if (!old) setRainWindow(d) })
      .catch(() => { if (!old) setRainWindow(null) })
    return () => { old = true }
  }, [active, date])

  const riskDate = layer === 'risk_date' ? date : null
  const isRisk = layer.startsWith('risk')
  useEffect(() => {
    if (!isRisk) return
    let old = false
    setRisk(null)
    setRiskErr(null)
    fetch(`/api/risk/${active}${riskDate ? `?date=${riskDate}` : ''}`)
      .then(async r => {
        const d = await r.json().catch(() => null)
        if (!r.ok || !d) throw new Error(d?.detail ?? 'The risk layer could not be loaded.')
        if (!old) setRisk(d)
      })
      .catch(e => { if (!old) setRiskErr(String(e.message ?? e)) })
    return () => { old = true }
  }, [active, riskDate, isRisk])

  const isForecast = layer === 'forecast'
  useEffect(() => {
    if (!isForecast) return
    let old = false
    setFc(null)
    setFcErr(null)
    fetch('/api/forecastmap')
      .then(r => (r.ok ? r.json() : null))
      .then(d => { if (!old) setFcLeads(d) })
      .catch(() => {})
    fetch(`/api/forecastmap/${active}?lead=${fcLead}`)
      .then(async r => {
        const d = await r.json().catch(() => null)
        if (!r.ok || !d) throw new Error(d?.detail ?? 'The forecast map could not be made.')
        if (!old) setFc(d)
      })
      .catch(e => { if (!old) setFcErr(String(e.message ?? e)) })
    return () => { old = true }
  }, [active, fcLead, isForecast])

  const onAgentAction = (a: AgentAction, view: 'susc' | 'sim' | 'sim3d') => {
    setActive(a.district)
    if (a.type === 'susc') {
      setDate(a.date)
      setLayer('ml_h6')
    } else if (a.type === 'forecast') {
      setFcLead(a.lead)
      setLayer('forecast')
    } else if (a.type === 'risk') {
      if (a.date) setDate(a.date)
      setLayer(a.date ? 'risk_date' : 'risk')
    } else {
      setFocus(null)
      setScenario({ ...a }) // new object, so choosing the same storm again replays it
    }
    setMode(view)
  }

  const activeDistrict = districts.find(d => d.id === active) ?? null
  const dname = displayDistrict(active, activeDistrict?.label)
  const simRegion: 'sivasagar' | 'kopili' | 'karimganj' =
    active === 'sivasagar' ? 'sivasagar' : active === 'karimganj' ? 'karimganj' : 'kopili'
  // The summary of the previous district or date is not shown under the new name while the new one loads
  const metaNow = meta && meta.date === date && meta.district === dname ? meta : null
  const isSim = mode === 'sim' || mode === 'sim3d'
  const headerTitle =
    isSim
      ? simRegion === 'kopili'
        ? 'Nagaon & Morigaon'
        : `${dname} District`
      : `${dname} District`
  const headerSub =
    isSim
      ? simRegion === 'kopili'
        ? 'Shared Kopili basin'
        : simRegion === 'sivasagar'
        ? 'Dikhow basin'
        : 'Longai basin'
      : activeDistrict?.river ?? 'River floodplain'

  const layerOptions = [
    ...(meta?.h6_available !== false
      ? [
          { id: 'ml_h6', label: 'Flood likelihood (H6)' },
          { id: 'ml_h6_rel', label: 'Relative ranking' },
        ]
      : []),
    { id: 'forecast', label: 'Likelihood: coming days' },
    { id: 'risk', label: 'Flood risk (long-term)' },
    ...(meta?.h6_available !== false ? [{ id: 'risk_date', label: 'Flood risk on this date' }] : []),
    { id: 'observed', label: 'Satellite observed', disabled: meta ? !meta.observed_available : false },
    ...Object.entries(status?.static_layers ?? {}).map(([id, label]) => ({ id, label })),
  ]

  const recentScenes = scenes
    .filter(s => (s.flood_frac_obs ?? 0) >= 0.02)
    .slice(-8)
    .reverse()

  const hasForecast = Boolean(dayComp?.available)
  const hasSatellite = Boolean(meta?.observed_available)

  const statusText = apiOffline
    ? 'Backend offline (port 8000)'
    : hasSatellite && hasForecast
    ? 'Satellite & rain forecast ready'
    : hasSatellite
    ? 'Satellite scene available'
    : hasForecast
    ? 'Rain forecast available'
    : 'Model map only'

  const statusDot = apiOffline
    ? 'bg-[#B91C1C]'
    : hasSatellite && hasForecast
    ? 'bg-[#1B6E46]'
    : hasSatellite || hasForecast
    ? 'bg-[#C4841D]'
    : 'bg-[#7A8880]'

  return (
    <div className="min-h-screen bg-chalk p-3 flex gap-3.5">
      <Sidebar
        districts={districts}
        active={active}
        onDistrictChange={setActive}
        mode={isSim ? 'sim' : 'susc'}
        layers={layerOptions}
        activeLayer={layer}
        onLayerChange={setLayer}
        opacity={opacity}
        onOpacityChange={setOpacity}
        onOpenNotes={() => setNotesOpen(true)}
        mobileOpen={mobileNavOpen}
        onCloseMobile={() => setMobileNavOpen(false)}
      />

      <main className="flex-1 min-w-0 flex flex-col gap-3.5 pt-1">
        {/* Top bar — stays the same across both modes; DatePicker hides in 2D simulation */}
        <header className="flex flex-wrap items-center justify-between gap-3 px-1 pb-2.5 border-b border-[#DAD5C7]">
          <div className="flex items-start gap-2.5 min-w-0">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              className="lg:hidden mt-1 w-9 h-9 rounded-[10px] bg-spruce text-white flex items-center justify-center shrink-0"
              aria-label="Open districts and layers menu"
            >
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"><path d="M4 7h16M4 12h16M4 17h16" /></svg>
            </button>
            <div className="min-w-0">
              <h1 className="text-[22px] sm:text-[24px] font-bold tracking-[-0.015em] text-[#17241D] leading-tight">
                {headerTitle}{' '}
                <span className="font-normal text-ink-muted ml-1">
                  {mode === 'susc' ? (isForecast ? (fc ? formatLongDate(fc.date) : 'coming days') : formatLongDate(date)) : mode === 'sim3d' ? '3D terrain' : '2D simulation'}
                </span>
              </h1>
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[13px] text-ink-muted mt-0.5">
                <span>{headerSub}</span>
                <span className="inline-flex items-center gap-1.5 font-medium text-[#2E3E35]">
                  <i
                    className={clsx(
                      'w-2 h-2 rounded-[2px] inline-block',
                      isSim
                        ? simStatus.tone === 'ok'
                          ? 'bg-[#1B6E46]'
                          : simStatus.tone === 'err'
                          ? 'bg-[#B91C1C]'
                          : 'bg-[#C4841D]'
                        : statusDot,
                    )}
                  />
                  {isSim ? simStatus.text : statusText}
                </span>
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <div className="inline-flex bg-white border border-[#CFC9BA] rounded-[9px] p-0.5 shadow-sheet">
              <button
                type="button"
                onClick={() => setMode('susc')}
                className={clsx(
                  'px-3 py-1.5 rounded-[7px] text-[13px] font-semibold transition-colors',
                  mode === 'susc' ? 'bg-spruce text-white' : 'text-ink-muted hover:text-ink',
                )}
              >
                Susceptibility
              </button>
              <button
                type="button"
                onClick={() => setMode('sim')}
                className={clsx(
                  'px-3 py-1.5 rounded-[7px] text-[13px] font-semibold transition-colors',
                  mode === 'sim' ? 'bg-spruce text-white' : 'text-ink-muted hover:text-ink',
                )}
              >
                2D
              </button>
              <button
                type="button"
                onClick={() => setMode('sim3d')}
                className={clsx(
                  'px-3 py-1.5 rounded-[7px] text-[13px] font-semibold transition-colors',
                  mode === 'sim3d' ? 'bg-spruce text-white' : 'text-ink-muted hover:text-ink',
                )}
              >
                3D
              </button>
            </div>
            {mode === 'susc' && <DatePicker value={date} onChange={setDate} />}
            <button
              type="button"
              onClick={() => setAskOpen(o => !o)}
              aria-expanded={askOpen}
              className="bg-spruce hover:bg-spruce-mid text-white border border-spruce rounded-[9px] px-3.5 py-2 text-[13px] font-semibold shadow-sheet transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-sienna"
            >
              Ask
            </button>
            <button
              type="button"
              onClick={() => setNotesOpen(true)}
              className="inline-flex items-center gap-1.5 bg-sienna hover:bg-sienna-dk text-white border border-sienna rounded-[9px] px-3.5 py-2 text-[13px] font-semibold shadow-sheet transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-spruce"
            >
              Model Notes
            </button>
          </div>
        </header>

        {isSim && scenario?.region === simRegion && (
          <div className="flex flex-wrap items-center justify-between gap-2 bg-[#FEF3DC] border border-[#EED3A1] text-[#7D4E09] rounded-[9px] px-3.5 py-2 text-[12.5px]">
            <span>
              <strong>{scenario.label}.</strong> The model uses 30% of this rain as runoff, so the rain figures below are lower.
            </span>
            <button type="button" onClick={() => setScenario(null)} className="font-semibold underline">
              Clear
            </button>
            {scenario.district === active && Boolean(scenario.places?.length) && (
              <div className="basis-full flex flex-wrap items-center gap-1.5 text-ink">
                <span className="font-semibold">Worst-hit 5 km squares:</span>
                {scenario.places!.map(p => (
                  <button
                    key={p.rank}
                    type="button"
                    onClick={() => setFocus({ lat: p.lat, lon: p.lon })}
                    title={`${p.flooded_km2} of ${p.size_km2} km² flooded, ${p.mean_depth_m} m deep on average. Click to zoom.`}
                    className="px-2 py-0.5 rounded-[7px] border border-[#EED3A1] bg-white hover:border-spruce/50 font-medium tnum"
                  >
                    <strong className="text-[#B8222A]">{p.rank}</strong> {p.place}
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
        {isSim && <LiveRain key={active} district={active} name={dname} onRun={s => onAgentAction(s, mode)} />}
        {mode === 'sim' ? (
          <Suspense fallback={<Loading />}><SimulationView
            region={simRegion}
            onStatusChange={(text, tone) => setSimStatus({ text, tone })}
            scenario={scenario}
            focus={focus}
          /></Suspense>
        ) : mode === 'sim3d' ? (
          <Suspense fallback={<Loading />}><CesiumSimView
            region={simRegion}
            district={active}
            onStatusChange={(text, tone) => setSimStatus({ text, tone })}
            scenario={scenario}
            focus={focus}
          /></Suspense>
        ) : (
        <>
        {/* Map + Right column */}
        <section className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_312px] gap-3.5 items-stretch flex-1 min-h-0">
          <div className="flex flex-col gap-3.5 min-w-0">
          <MapPlate
            active={active}
            district={activeDistrict}
            date={date}
            meta={metaNow}
            metaErr={metaErr}
            layer={layer}
            risk={risk}
            forecast={fc}
            opacity={opacity}
            onOpacityChange={setOpacity}
          />
          {isRisk && <RiskPanel data={risk} err={riskErr} />}
          {isForecast && <ForecastPanel lead={fcLead} leads={fcLeads} data={fc} err={fcErr} onLead={setFcLead} />}
          </div>

          <div className="flex flex-col gap-3.5 min-w-0">
            {/* Conditions on Date */}
            <div className="sheet px-[18px] py-4">
              <div className="pb-2 mb-2 border-b border-line-soft">
                <h2 className="text-[14px] font-bold text-[#2E3E35]">Conditions on date</h2>
              </div>

              {metaNow ? (
                <dl className="space-y-1">
                  <div className="flex justify-between items-baseline py-1.5 text-[13px]">
                    <dt className="text-[#435249]">5-day rainfall</dt>
                    <dd className="tnum text-[15.5px] font-bold text-[#17241D]">
                      {metaNow.r5_mean_mm.toFixed(1)} mm
                    </dd>
                  </div>
                  <div className="flex justify-between items-baseline py-1.5 text-[13px]">
                    <dt className="text-[#435249]" title="Antecedent moisture class from 5-day rain">
                      Wetness class
                    </dt>
                    <dd className="tnum text-[15.5px] font-bold text-[#17241D]">{metaNow.amc_class}</dd>
                  </div>
                  <div className="flex justify-between items-baseline py-1.5 text-[13px]">
                    <dt className="text-[#435249]">Observed flooded</dt>
                    <dd className="tnum text-[15.5px] font-bold text-[#17241D]">
                      {metaNow.observed_flood_pct != null ? `${metaNow.observed_flood_pct}%` : 'No scene'}
                    </dd>
                  </div>
                  <div className="flex justify-between items-baseline py-1.5 text-[13px]">
                    <dt className="text-[#435249]" title="Area under ROC curve for H6 on this satellite scene">
                      Model AUC
                    </dt>
                    <dd className="tnum text-[15.5px] font-bold text-spruce">
                      {metaNow.h6_auc_this_scene != null ? metaNow.h6_auc_this_scene.toFixed(3) : '—'}
                    </dd>
                  </div>
                  {metaNow.h6_mean_prob_pct != null && (
                    <div className="flex justify-between items-baseline py-1.5 text-[13px] border-t border-line-soft mt-1 pt-2">
                      <dt className="text-[#435249]">Mean flood likelihood</dt>
                      <dd className="tnum text-[14px] font-semibold text-[#17241D]">
                        {metaNow.h6_mean_prob_pct.toFixed(1)}%
                      </dd>
                    </div>
                  )}
                </dl>
              ) : (
                <p className="text-[12.5px] text-ink-muted py-2">
                  {apiOffline
                    ? 'Waiting for backend API on port 8000.'
                    : metaErr
                    ? 'No map summary available for this date.'
                    : 'Loading…'}
                </p>
              )}
            </div>

            {/* Recent Flood Scenes */}
            <div className="sheet px-[18px] py-4 flex-1 flex flex-col">
              <div className="pb-2 mb-2.5 border-b border-line-soft">
                <h2 className="text-[14px] font-bold text-[#2E3E35]">Recent flood scenes</h2>
              </div>

              {recentScenes.length === 0 ? (
                <p className="text-[12.5px] text-ink-muted py-2">
                  No satellite flood scenes loaded for {dname}.
                </p>
              ) : (
                <div className="grid grid-cols-2 gap-1.5">
                  {recentScenes.map(s => {
                    const isSelected = s.date === date
                    const hasRain = s.date >= '2024-01-01' && s.date <= '2026-03-31'
                    return (
                      <button
                        key={s.date}
                        type="button"
                        onClick={() => {
                          setDate(s.date)
                          setLayer('observed')
                        }}
                        title={`${s.date} · ${((s.flood_frac_obs ?? 0) * 100).toFixed(1)}% flooded${hasRain ? ' · rainfall forecast available' : ''}`}
                        className={clsx(
                          'border rounded-[9px] px-2.5 py-2 text-[12px] text-center tnum transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-spruce',
                          isSelected
                            ? 'bg-spruce border-spruce text-white font-semibold'
                            : 'bg-paper border-[#D4CFC2] text-[#2B3931] font-medium hover:border-spruce/50',
                        )}
                      >
                        <div>{s.date}</div>
                        <div className={clsx('text-[10.5px] mt-0.5', isSelected ? 'text-[#CFE0D7]' : 'text-ink-muted')}>
                          {((s.flood_frac_obs ?? 0) * 100).toFixed(0)}% wet{hasRain ? ' · rain' : ''}
                        </div>
                      </button>
                    )
                  })}
                </div>
              )}

              <p className="text-[12px] text-ink-muted mt-3 leading-relaxed">
                Click any satellite scene date to jump straight to its map and rainfall history.
              </p>
            </div>
          </div>
        </section>

        {/* Bottom rainfall charts */}
        <Suspense fallback={<Loading />}>
        <RainfallCharts
          date={date}
          dayComp={dayComp}
          dayCompLoading={dayCompLoading}
          lead={lead}
          onLeadChange={setLead}
          rainWindow={rainWindow}
        />
        </Suspense>
        </>
        )}

        <footer className="text-center text-[12px] text-ink-muted py-1">
          Assam Flood Risk · Held-out year predictions from real satellite and weather data
        </footer>
      </main>

      <AssistantPanel
        open={askOpen}
        onClose={() => setAskOpen(false)}
        district={dname}
        date={date}
        onAction={onAgentAction}
      />

      <ModelNotesDrawer
        open={notesOpen}
        onClose={() => setNotesOpen(false)}
        activeDistrict={active}
        status={status}
      />
    </div>
  )
}
