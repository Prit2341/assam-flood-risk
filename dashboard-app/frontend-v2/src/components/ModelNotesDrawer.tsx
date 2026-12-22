import { useEffect, useState } from 'react'
import { clsx } from 'clsx'
import { displayDistrict, RainEvalRow, SuscStatus } from '../types'

interface Props {
  open: boolean
  onClose: () => void
  activeDistrict: string
  status: SuscStatus | null
}

const FACTOR_LABEL: Record<string, string> = {
  rainfall: 'Rainfall (5-day total)',
  lulc: 'Land cover',
  ndvi: 'Vegetation (NDVI)',
  drain_dens: 'Drainage density',
  tri: 'Terrain ruggedness',
  dist_river: 'Distance to major river',
  sti: 'Sediment transport index',
  soil: 'Soil hydrologic group',
  slope: 'Slope',
  elevation: 'Elevation',
}

const ARM_LABEL: Record<string, string> = {
  A1: 'AHP (fixed rain)',
  A2: 'AHP (daily rain)',
  H1: 'ML, terrain only',
  H2: 'ML, terrain + daily inputs',
  H3: 'ML on AHP ranks',
  H3pure: 'ML on AHP ranks only',
  H4: 'ML + AHP index',
}

const CROSS_DISTRICT = [
  { d: 'Nagaon', c1: 0.899, v1: 87.5, c6: 0.589, v6: 78.6, rmse6: 0.896, status: 'Best' },
  { d: 'Karimganj', c1: 0.879, v1: 79.7, c6: 0.489, v6: 62.7, rmse6: 0.937, status: 'Good' },
  { d: 'Morigaon', c1: 0.876, v1: 95.2, c6: 0.525, v6: 59.5, rmse6: 0.864, status: 'Good' },
  { d: 'Sivasagar', c1: 0.858, v1: 81.5, c6: 0.478, v6: 63.0, rmse6: 0.872, status: 'Limited' },
]

export default function ModelNotesDrawer({ open, onClose, activeDistrict, status }: Props) {
  const [rainRows, setRainRows] = useState<RainEvalRow[]>([])
  const [tab, setTab] = useState<'limits' | 'rainfall' | 'susceptibility'>('limits')

  useEffect(() => {
    if (!open || rainRows.length > 0) return
    fetch('/api/rain/evaluation')
      .then(r => (r.ok ? r.json() : null))
      .then(d => {
        if (d?.summary) setRainRows(d.summary)
      })
      .catch(() => {})
  }, [open, rainRows.length])

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [open, onClose])

  if (!open) return null

  const dname = displayDistrict(activeDistrict)
  const hourly = rainRows.filter(r => r.scale === 'hourly')
  const rainDistricts = [...new Set(hourly.map(r => r.district))]
  const getRain = (d: string, f: string) => hourly.find(r => r.district === d && r.forecast === f)

  const weights = status?.ahp?.weights_10
    ? Object.entries(status.ahp.weights_10).sort((a, b) => b[1] - a[1])
    : []
  const maxW = weights.length ? weights[0][1] : 1

  const suscRows = status?.results?.filter(
    r => r.district.toLowerCase() === dname.toLowerCase() || (activeDistrict === 'marigaon' && r.district.toLowerCase() === 'marigaon'),
  ) ?? []

  return (
    <div className="fixed inset-0 z-[1100] flex justify-end">
      <div className="fixed inset-0 bg-[#142019]/40" onClick={onClose} />
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Model notes and limits"
        className="relative z-10 w-full max-w-[600px] h-full bg-chalk border-l border-line shadow-pop flex flex-col"
      >
        <div className="bg-white border-b border-line px-6 py-4 flex items-center justify-between gap-4">
          <div>
            <h2 className="text-[18px] font-bold text-ink">Model Notes &amp; Limits</h2>
            <p className="text-[12.5px] text-ink-muted mt-0.5">
              Assam Flood Risk — held-out evaluation details and known boundaries
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="w-8 h-8 rounded-[9px] border border-line bg-paper hover:bg-chalk flex items-center justify-center text-ink"
            aria-label="Close model notes"
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"><path d="M18 6L6 18M6 6l12 12" /></svg>
          </button>
        </div>

        {/* Tabs */}
        <div className="px-6 pt-3 pb-2 bg-white border-b border-line-soft flex gap-1.5">
          {[
            ['limits', 'Key Limits'],
            ['rainfall', 'Rainfall Skill'],
            ['susceptibility', 'Susceptibility & AHP'],
          ].map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setTab(id as typeof tab)}
              className={clsx(
                'px-3 py-1.5 rounded-[9px] text-[13px] font-semibold transition-colors',
                tab === id
                  ? 'bg-spruce text-white'
                  : 'text-ink-muted hover:bg-paper hover:text-ink',
              )}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="flex-1 overflow-y-auto p-6 space-y-4">
          {tab === 'limits' && (
            <>
              <div className="sheet p-5 space-y-3">
                <h3 className="text-[14px] font-bold text-ink">How to read the map and scores</h3>
                <ul className="space-y-2.5 text-[13px] text-[#35443C] leading-relaxed">
                  <li>
                    <strong>Held-out predictions:</strong> For every past date, the H6 flood likelihood map comes from a model and flood-history table built <em>without</em> that date&rsquo;s year.
                  </li>
                  <li>
                    <strong>Probability scale:</strong> Colors use one fixed log scale (0.01% to 50%+) so dates can be compared directly. Switch to <em>Relative ranking</em> to see only which areas rank highest today.
                  </li>
                  <li>
                    <strong>Real data only:</strong> Out-of-sample hourly rainfall forecasts exist for Jan 2024 – Mar 2026. Older dates show satellite maps and 10-day rainfall without synthetic forecasts.
                  </li>
                </ul>
              </div>

              <div className="sheet p-5 space-y-3">
                <h3 className="text-[14px] font-bold text-ink">Known limits to keep in mind</h3>
                <ul className="space-y-2.5 text-[13px] text-[#35443C] leading-relaxed">
                  <li>
                    <strong>Rainfall forecast (frozen v1):</strong> Better than persistence for 1-hour-ahead amount in all four districts, but daily totals do not beat persistence. Heavy-rain interval coverage drops to ~60–79% by 6 hours ahead because of missing weather-model forecast inputs.
                  </li>
                  <li>
                    <strong>Sivasagar caution:</strong> Rainfall forecast error grows at 5–6 hours ahead, and the July 2026 flood event had weak upstream reanalysis signals.
                  </li>
                  <li>
                    <strong>No public river discharge:</strong> Central Water Commission discharge records for these rivers are restricted; only public water levels exist.
                  </li>
                  <li>
                    <strong>Hydraulic simulation (separate viewer):</strong> The physics teacher (E7) over-floods flat farmland during smaller floods (17 Jul CSI 0.08 vs 22 Jul CSI 0.38). Fast AI surrogates are scored against the teacher rather than observed floods.
                  </li>
                </ul>
              </div>
            </>
          )}

          {tab === 'rainfall' && (
            <>
              <div className="sheet p-5">
                <h3 className="text-[14px] font-bold text-ink">1-hour-ahead skill vs persistence</h3>
                <p className="text-[12px] text-ink-muted mt-1 mb-3">
                  Persistence assumes next hour equals this hour. Positive skill means lower squared error than persistence.
                </p>
                {rainDistricts.length === 0 ? (
                  <p className="text-[12.5px] text-ink-muted py-4">
                    Live evaluation table not loaded. Start the backend on port 8000 to view live API figures.
                  </p>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-[12.5px]">
                      <thead>
                        <tr className="text-[11px] uppercase tracking-wider text-ink-muted border-b border-line-soft">
                          <th className="text-left py-2">District</th>
                          <th className="text-right py-2 px-2">v1 corr</th>
                          <th className="text-right py-2 px-2">Persist.</th>
                          <th className="text-right py-2 px-2">Skill</th>
                          <th className="text-right py-2 px-2">Heavy CSI</th>
                        </tr>
                      </thead>
                      <tbody className="tnum">
                        {rainDistricts.map(d => {
                          const v = getRain(d, 'q50_final')
                          const p = getRain(d, 'persistence')
                          if (!v || !p) return null
                          const csiWin = (v.heavy_CSI ?? 0) >= (p.heavy_CSI ?? 0)
                          return (
                            <tr key={d} className="border-b border-line-soft last:border-0">
                              <td className="py-2 font-semibold text-ink">{displayDistrict(d, d)}</td>
                              <td className="py-2 px-2 text-right">{v.corr.toFixed(3)}</td>
                              <td className="py-2 px-2 text-right text-ink-muted">{p.corr.toFixed(3)}</td>
                              <td
                                className={clsx(
                                  'py-2 px-2 text-right font-semibold',
                                  v.SS_vs_persistence > 0 ? 'text-[#1B6E46]' : 'text-[#991B1B]',
                                )}
                              >
                                {v.SS_vs_persistence > 0 ? '+' : ''}
                                {(v.SS_vs_persistence * 100).toFixed(1)}%
                              </td>
                              <td
                                className={clsx(
                                  'py-2 px-2 text-right font-semibold',
                                  csiWin ? 'text-[#1B6E46]' : 'text-[#991B1B]',
                                )}
                              >
                                {v.heavy_CSI?.toFixed(3) ?? '—'}
                              </td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              <div className="sheet p-5">
                <h3 className="text-[14px] font-bold text-ink">Cross-district summary (+1h and +6h)</h3>
                <p className="text-[12px] text-ink-muted mt-1 mb-3">
                  Out-of-sample test window (Jan 2024 – Mar 2026), stacked forecast model.
                </p>
                <div className="overflow-x-auto">
                  <table className="w-full text-[12.5px]">
                    <thead>
                      <tr className="text-[11px] uppercase tracking-wider text-ink-muted border-b border-line-soft">
                        <th className="text-left py-2">District</th>
                        <th className="text-right py-2 px-2">+1h r</th>
                        <th className="text-right py-2 px-2">+1h cov.</th>
                        <th className="text-right py-2 px-2">+6h r</th>
                        <th className="text-right py-2 px-2">+6h cov.</th>
                        <th className="text-right py-2 px-2">Note</th>
                      </tr>
                    </thead>
                    <tbody className="tnum">
                      {CROSS_DISTRICT.map(r => (
                        <tr key={r.d} className="border-b border-line-soft last:border-0">
                          <td className="py-2 font-semibold text-ink">{r.d}</td>
                          <td className="py-2 px-2 text-right">{r.c1.toFixed(3)}</td>
                          <td className="py-2 px-2 text-right">{r.v1.toFixed(1)}%</td>
                          <td className="py-2 px-2 text-right">{r.c6.toFixed(3)}</td>
                          <td className="py-2 px-2 text-right">{r.v6.toFixed(1)}%</td>
                          <td className="py-2 px-2 text-right">
                            <span
                              className={clsx(
                                'inline-block px-2 py-0.5 rounded-full text-[11px] font-semibold',
                                r.status === 'Limited'
                                  ? 'bg-[#FEF3DC] text-[#9A5D00]'
                                  : 'bg-spruce-soft text-spruce',
                              )}
                            >
                              {r.status}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}

          {tab === 'susceptibility' && (
            <>
              <div className="sheet p-5">
                <h3 className="text-[14px] font-bold text-ink">AHP factor weights</h3>
                <p className="text-[12px] text-ink-muted mt-1 mb-3">
                  {status?.ahp
                    ? `${status.ahp.source} · consistency ratio ${status.ahp.cr_10.toFixed(3)}`
                    : 'Loaded from backend status API when connected.'}
                </p>
                {weights.length === 0 ? (
                  <p className="text-[12.5px] text-ink-muted">No AHP weights returned right now.</p>
                ) : (
                  <div className="space-y-2">
                    {weights.map(([k, v]) => (
                      <div key={k} className="grid grid-cols-[165px_1fr_44px] items-center gap-2.5 text-[12.5px]">
                        <span className="text-ink truncate">{FACTOR_LABEL[k] ?? k}</span>
                        <div className="h-2.5 bg-paper rounded-full overflow-hidden border border-line-soft">
                          <div
                            className={clsx('h-full rounded-full', k === 'rainfall' ? 'bg-river' : 'bg-spruce')}
                            style={{ width: `${(v / maxW) * 100}%` }}
                          />
                        </div>
                        <span className="tnum text-right text-ink-muted">{v.toFixed(3)}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="sheet p-5">
                <h3 className="text-[14px] font-bold text-ink">Held-out test results ({dname})</h3>
                {suscRows.length === 0 ? (
                  <div className="space-y-1.5 mt-3 text-[12.5px] text-ink-muted">
                    {Object.entries(status?.labels ?? {}).map(([d, l]) => (
                      <div key={d} className="flex justify-between py-1 border-b border-line-soft last:border-0">
                        <span className="text-ink font-medium">{displayDistrict(d, d)}</span>
                        <span className="tnum">
                          {l.usable_scenes} scenes &middot; through {l.latest_date}
                        </span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <table className="w-full text-[12.5px] mt-3">
                    <thead>
                      <tr className="text-[11px] uppercase tracking-wider text-ink-muted border-b border-line-soft">
                        <th className="text-left py-2">Model</th>
                        <th className="text-right py-2 px-2">AUC</th>
                        <th className="text-right py-2 px-2">Within-scene</th>
                        <th className="text-right py-2 px-2">Timing <span className="normal-case">(&rho;)</span></th>
                      </tr>
                    </thead>
                    <tbody className="tnum">
                      {suscRows.map(r => (
                        <tr key={r.arm} className="border-b border-line-soft last:border-0">
                          <td className="py-2 text-ink">{ARM_LABEL[r.arm] ?? r.arm}</td>
                          <td className="py-2 px-2 text-right">{r.auc?.toFixed(3)}</td>
                          <td className="py-2 px-2 text-right">{r.within_auc?.toFixed(3)}</td>
                          <td className="py-2 px-2 text-right">{r.spearman?.toFixed(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}

                {status?.criteria && (
                  <div className="mt-4 pt-3 border-t border-line-soft space-y-1.5">
                    {status.criteria.map(c => (
                      <div key={c.criterion} className="flex justify-between text-[12px] gap-3">
                        <span className="text-ink-muted">{c.criterion}</span>
                        <span
                          className={clsx(
                            'tnum font-semibold shrink-0',
                            c.pass ? 'text-[#1B6E46]' : 'text-[#991B1B]',
                          )}
                        >
                          {c.pass ? 'PASS' : 'FAIL'} {c.districts_pass}/4
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
