import { useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Line,
  Area,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { clsx } from 'clsx'
import { DayCompResponse, RainWindowData } from '../types'

interface Props {
  date: string
  dayComp: DayCompResponse | null
  dayCompLoading: boolean
  lead: number
  onLeadChange: (l: number) => void
  rainWindow: RainWindowData | null
}

const HEAVY_THRESHOLD = 6.5

const formatShortDate = (iso: string) => {
  if (!iso) return ''
  const dt = new Date(`${iso}T00:00:00`)
  if (Number.isNaN(dt.getTime())) return iso
  return dt.toLocaleDateString('en-GB', { day: 'numeric', month: 'short' })
}

export default function RainfallCharts({
  date,
  dayComp,
  dayCompLoading,
  lead,
  onLeadChange,
  rainWindow,
}: Props) {
  const [chartMode, setChartMode] = useState<'bars' | 'line'>('bars')

  const hourlyData = dayComp
    ? dayComp.labels.map((lbl, i) => ({
        time: lbl,
        actual: dayComp.actual[i] ?? null,
        predicted: dayComp.predicted[i] ?? null,
        q90: dayComp.q90[i] ?? null,
      }))
    : []

  const windowData = rainWindow
    ? rainWindow.days.map((d, i) => ({
        day: d.slice(5),
        full: d,
        rain: rainWindow.rain_mm[i] ?? 0,
        used: rainWindow.in_r5[i],
      }))
    : []

  const r5Total = rainWindow
    ? rainWindow.rain_mm
        .filter((_, i) => rainWindow.in_r5[i])
        .reduce<number>((sum, v) => sum + (v ?? 0), 0)
    : 0

  return (
    <div className="grid grid-cols-1 xl:grid-cols-[minmax(0,1.45fr)_minmax(0,1fr)] gap-3.5">
      {/* Left: Hourly rainfall */}
      <div className="sheet px-[18px] py-4 flex flex-col">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 mb-2 border-b border-line-soft">
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 className="text-[13.5px] font-bold text-ink">
              Rainfall on {formatShortDate(date)}: Actual vs {lead}h Forecast
            </h2>
            <div className="inline-flex bg-paper border border-line-soft rounded-[8px] p-0.5 text-[11px]">
              {[1, 3, 6].map(l => (
                <button
                  key={l}
                  type="button"
                  onClick={() => onLeadChange(l)}
                  className={clsx(
                    'px-2 py-0.5 rounded-[6px] font-semibold tnum transition-colors',
                    lead === l ? 'bg-spruce text-white' : 'text-ink-muted hover:text-ink',
                  )}
                >
                  +{l}h
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-3 text-[11.5px] text-ink-muted">
            <span className="inline-flex items-center gap-1.5">
              <i className="w-[9px] h-[9px] rounded-[3px] bg-river inline-block" />
              Actual
            </span>
            <span className="inline-flex items-center gap-1.5">
              <i className="w-[9px] h-[9px] rounded-[3px] bg-sienna inline-block" />
              Forecast
            </span>
            <div className="inline-flex bg-paper border border-line-soft rounded-[7px] p-0.5 text-[11px]">
              <button
                type="button"
                onClick={() => setChartMode('bars')}
                className={clsx(
                  'px-1.5 py-0.5 rounded-[5px] font-medium',
                  chartMode === 'bars' ? 'bg-white text-ink shadow-sm' : 'text-ink-muted',
                )}
              >
                Bars
              </button>
              <button
                type="button"
                onClick={() => setChartMode('line')}
                className={clsx(
                  'px-1.5 py-0.5 rounded-[5px] font-medium',
                  chartMode === 'line' ? 'bg-white text-ink shadow-sm' : 'text-ink-muted',
                )}
              >
                Line
              </button>
            </div>
          </div>
        </div>

        {dayCompLoading ? (
          <div className="h-[155px] rounded-[10px] bg-paper animate-pulse" />
        ) : !dayComp || !hourlyData.length || !dayComp.available ? (
          <div className="h-[155px] rounded-[10px] bg-paper border border-line-soft flex flex-col items-center justify-center px-4 text-center">
            <p className="text-[13px] font-semibold text-ink">No forecast data for {date}</p>
            <p className="text-[12px] text-ink-muted mt-1 max-w-[38ch]">
              Out-of-sample hourly forecasts cover Jan 2024 to Mar 2026. Pick a 2024 or 2025 flood scene to compare actual vs forecast.
            </p>
          </div>
        ) : chartMode === 'bars' ? (
          <div className="h-[155px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={hourlyData} margin={{ top: 8, right: 8, bottom: 0, left: 0 }} barGap={2}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E8E4D9" vertical={false} />
                <XAxis
                  dataKey="time"
                  tick={{ fontSize: 11, fill: '#526158' }}
                  tickLine={false}
                  axisLine={{ stroke: '#CFC9BA' }}
                  interval={3}
                />
                <YAxis
                  tick={{ fontSize: 11, fill: '#526158' }}
                  tickLine={false}
                  axisLine={false}
                  width={36}
                />
                <Tooltip
                  contentStyle={{
                    background: '#FFFFFF',
                    border: '1px solid #D9D4C6',
                    borderRadius: '10px',
                    fontSize: '12px',
                    boxShadow: '0 6px 18px rgba(27,67,50,0.1)',
                  }}
                  formatter={(value: number, name: string) => [
                    `${Number(value).toFixed(2)} mm/h`,
                    name === 'actual' ? 'Actual' : `Forecast (+${lead}h)`,
                  ]}
                />
                <Bar dataKey="actual" fill="#216583" radius={[2, 2, 0, 0]} maxBarSize={14} />
                <Bar dataKey="predicted" fill="#8C4A27" fillOpacity={0.85} radius={[2, 2, 0, 0]} maxBarSize={14} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <div className="h-[155px]">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={hourlyData} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E8E4D9" vertical={false} />
                <XAxis
                  dataKey="time"
                  tick={{ fontSize: 11, fill: '#526158' }}
                  tickLine={false}
                  axisLine={{ stroke: '#CFC9BA' }}
                  interval={3}
                />
                <YAxis
                  tick={{ fontSize: 11, fill: '#526158' }}
                  tickLine={false}
                  axisLine={false}
                  width={36}
                />
                <Tooltip
                  contentStyle={{
                    background: '#FFFFFF',
                    border: '1px solid #D9D4C6',
                    borderRadius: '10px',
                    fontSize: '12px',
                    boxShadow: '0 6px 18px rgba(27,67,50,0.1)',
                  }}
                  formatter={(value: number, name: string) => [
                    `${Number(value).toFixed(2)} mm/h`,
                    name === 'actual' ? 'Actual' : name === 'predicted' ? `Forecast (+${lead}h)` : 'Upper 90% range',
                  ]}
                />
                <ReferenceLine
                  y={HEAVY_THRESHOLD}
                  stroke="#B5741A"
                  strokeDasharray="4 4"
                  label={{ value: 'Heavy 6.5', position: 'insideTopRight', fontSize: 10.5, fill: '#8C5A0D' }}
                />
                <Area type="monotone" dataKey="q90" stroke="none" fill="#8C4A27" fillOpacity={0.12} />
                <Line type="monotone" dataKey="actual" stroke="#216583" strokeWidth={2.2} dot={false} />
                <Line type="monotone" dataKey="predicted" stroke="#8C4A27" strokeWidth={2.2} dot={false} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-2 mt-2 text-[11.5px] text-ink-muted tnum">
          <span>Units: mm/h</span>
          {dayComp?.available ? (
            <div className="flex flex-wrap gap-3">
              <span>
                RMSE <strong className="text-ink">{dayComp.rmse_day?.toFixed(2) ?? '—'}</strong> mm
              </span>
              <span>
                Bias{' '}
                <strong className="text-ink">
                  {dayComp.bias_day != null ? `${dayComp.bias_day >= 0 ? '+' : ''}${dayComp.bias_day.toFixed(2)}` : '—'}
                </strong>
              </span>
              <span>
                r <strong className="text-spruce">{dayComp.model_corr.toFixed(2)}</strong>
              </span>
            </div>
          ) : (
            <span>Jan 2024 – Mar 2026 test window</span>
          )}
        </div>
      </div>

      {/* Right: 10-day rain window */}
      <div className="sheet px-[18px] py-4 flex flex-col">
        <div className="pb-2.5 mb-2 border-b border-line-soft">
          <h2 className="text-[14px] font-bold text-ink">10-day rain before date</h2>
        </div>

        {!rainWindow || windowData.length === 0 ? (
          <div className="h-[155px] rounded-[10px] bg-paper border border-line-soft flex items-center justify-center px-4 text-center text-[12px] text-ink-muted">
            No 10-day rainfall record loaded for this date.
          </div>
        ) : (
          <div className="h-[155px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={windowData} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E8E4D9" vertical={false} />
                <XAxis
                  dataKey="day"
                  tick={{ fontSize: 10.5, fill: '#526158' }}
                  tickLine={false}
                  axisLine={{ stroke: '#CFC9BA' }}
                  interval={1}
                />
                <YAxis
                  tick={{ fontSize: 11, fill: '#526158' }}
                  tickLine={false}
                  axisLine={false}
                  width={34}
                />
                <Tooltip
                  contentStyle={{
                    background: '#FFFFFF',
                    border: '1px solid #D9D4C6',
                    borderRadius: '10px',
                    fontSize: '12px',
                    boxShadow: '0 6px 18px rgba(27,67,50,0.1)',
                  }}
                  formatter={(v: number) => [`${Number(v).toFixed(1)} mm`, 'Daily rain']}
                  labelFormatter={(_, payload) => payload?.[0]?.payload?.full ?? ''}
                />
                <Bar dataKey="rain" radius={[2, 2, 0, 0]} maxBarSize={26}>
                  {windowData.map((entry, idx) => (
                    <Cell key={idx} fill={entry.used ? '#216583' : '#BDD4E0'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}

        <div className="flex items-center justify-between text-[11.5px] text-ink-muted mt-2 tnum">
          <span>Earlier 5 days ({rainWindow?.source ?? 'GPM IMERG'})</span>
          <strong className="text-river font-semibold">5 days used: {r5Total.toFixed(1)} mm</strong>
        </div>
      </div>
    </div>
  )
}
