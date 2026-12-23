import type { ForecastLeads, ForecastMap } from '../types'

const DAYS = ['Today', 'Tomorrow', 'In 2 days', 'In 3 days']
const formatLongDate = (iso: string) => new Date(`${iso}T00:00:00`).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })

/** Day buttons and the facts behind the likelihood map for the coming days */
export default function ForecastPanel({ lead, leads, data, err, onLead }: {
  lead: number
  leads: ForecastLeads | null
  data: ForecastMap | null
  err: string | null
  onLead: (k: number) => void
}) {
  return (
    <section aria-label="Flood likelihood for the coming days" className="sheet px-[18px] py-4 text-[12.5px]">
      <div className="flex flex-wrap items-center justify-between gap-2 pb-2">
        <h2 className="text-[14px] font-bold text-[#2E3E35]">
          Flood likelihood for the coming days{data ? `, ${formatLongDate(data.date)}` : ''}
        </h2>
        <div className="inline-flex bg-white border border-[#CFC9BA] rounded-[9px] p-0.5">
          {DAYS.map((label, k) => (
            <button
              key={label}
              type="button"
              disabled={leads ? !leads[k]?.shown : false}
              title={leads && !leads[k]?.shown ? 'This distance ahead did not pass the test' : undefined}
              aria-pressed={lead === k}
              onClick={() => onLead(k)}
              className={`px-3 py-1 rounded-[7px] font-semibold disabled:opacity-40 ${lead === k ? 'bg-spruce text-white' : 'text-[#2E3E35]'}`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>
      {err ? (
        <p role="alert" className="text-[#8E1E1E]">{err}</p>
      ) : !data ? (
        <p className="text-ink-muted">Fetching today&rsquo;s satellite, weather and river data. The first time can take a few minutes&hellip;</p>
      ) : (
        <>
          {data.out_of_season && (
            <p role="alert" className="mb-2 rounded-[9px] bg-[#FBEDE3] border border-[#E3B594] px-3 py-2 text-[#6B2F12]">
              The model was trained on April to October. This date is outside that season, so read the map with care.
            </p>
          )}
          <p className="tnum">
            Average flood likelihood <strong>{data.mean_prob_pct}%</strong>. Rain in the last 5 days {data.rain_past5_mm} mm
            {data.lead > 0 && <>, expected before this day {data.rain_coming_mm} mm</>}.
          </p>
          <p className="text-ink-muted mt-1.5">
            Test on 2024&ndash;2026 monsoon images: the predicted flooded area is typically off by {data.test.typical_factor} times
            (the normal map with observed weather: {data.test.factor_observed} times), and within 2 times on {Math.round(data.test.within_2x * 100)}% of flood days.
            Large floods come out too low: typically {Math.round(data.test.big_share_of_seen * 100)}% of the area the satellite saw. There is no map for today because
            it did not pass the test.
          </p>
          <p className="text-ink-muted mt-1.5 tnum">
            Data used: satellite rain to {formatLongDate(data.satellite_rain_to)}
            {data.rain_source === 'ecmwf' ? ', then ECMWF forecast' : ', then the last day repeated'}; soil moisture to {formatLongDate(data.soil_to)};
            river flow to {formatLongDate(data.river_to)};{' '}
            {data.scene_age_days === null ? 'no satellite flood image in the last 30 days.' : `last satellite flood image ${data.scene_age_days} days ago.`}
          </p>
        </>
      )}
    </section>
  )
}
