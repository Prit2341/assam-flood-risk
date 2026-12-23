import type { RiskData } from '../types'

export const RISK_COLOURS = ['#527669', '#A9BF8F', '#E8C468', '#E0782E', '#80101E']

/** Circle table under the map while a risk layer is shown */
export default function RiskPanel({ data, err }: { data: RiskData | null; err: string | null }) {
  const scene = !!data?.circles.some(c => c.observed_pct !== null)
  return (
    <section aria-label="Flood risk by revenue circle" className="sheet px-[18px] py-4 text-[12.5px]">
      <h2 className="text-[14px] font-bold text-[#2E3E35] pb-2">
        Flood risk by revenue circle{data?.date ? `, ${data.date}` : ', long-term monsoon average'}
      </h2>
      {err ? (
        <p role="alert" className="text-[#8E1E1E]">{err}</p>
      ) : !data ? (
        <p className="text-ink-muted">Loading…</p>
      ) : (
        <>
          {data.missed.length > 0 && (
            <p role="alert" className="mb-2 rounded-[9px] bg-[#FBEDE3] border border-[#E3B594] px-3 py-2 text-[#6B2F12]">
              The prediction was too low on this day. The satellite saw at least twice as much water in {data.missed.join(', ')}, so the risk there is higher than shown.
            </p>
          )}
          <div className="overflow-x-auto">
            <table className="w-full tnum">
              <thead>
                <tr className="text-ink-muted text-right">
                  <th className="font-medium text-left py-1">Circle</th>
                  <th className="font-medium text-left px-2">Risk</th>
                  <th className="font-medium px-2">{data.date ? 'Flood likelihood' : 'Usually flooded'}</th>
                  {scene && <th className="font-medium px-2">Satellite saw</th>}
                  <th className="font-medium px-2">Vulnerability (0.2 to 1)</th>
                  <th className="font-medium px-2">People (2011)</th>
                  <th className="font-medium px-2">People per km&sup2;</th>
                </tr>
              </thead>
              <tbody className="text-right">
                {data.circles.map(c => (
                  <tr key={c.circle} className="border-t border-line-soft">
                    <td className="text-left py-1 font-semibold whitespace-nowrap">{c.circle}</td>
                    <td className="text-left px-2 whitespace-nowrap">
                      <i className="inline-block w-2.5 h-2.5 rounded-[3px] mr-1.5" style={{ background: RISK_COLOURS[c.risk_class - 1] }} />
                      {c.label}
                      {data.date && c.long_term_label !== c.label && <span className="text-ink-muted"> (usually {c.long_term_label.toLowerCase()})</span>}
                    </td>
                    <td className="px-2">{c.hazard_pct}%</td>
                    {scene && <td className="px-2">{c.observed_pct === null ? 'not seen' : `${c.observed_pct}%`}</td>}
                    <td className="px-2">{c.vulnerability.toFixed(2)}</td>
                    <td className="px-2">{c.population_2011.toLocaleString('en-IN')}</td>
                    <td className="px-2">{c.people_per_km2.toLocaleString('en-IN')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-[12px] text-ink-muted mt-2">
            Risk = flood hazard × vulnerability. Vulnerability uses Census 2011 and published AHP weights (Ghosh and Prakasam 2025). Classes compare the 21 circles of the four
            districts with each other; &ldquo;very low&rdquo; does not mean safe. Checked against official reports of affected people (2021 to 2026), the ranking agrees fairly well (0.64), but flood
            hazard alone agrees slightly better (0.71).
          </p>
        </>
      )}
    </section>
  )
}
