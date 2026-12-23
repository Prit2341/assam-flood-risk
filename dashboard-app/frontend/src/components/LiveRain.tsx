import { useEffect, useState } from 'react'
import type { AgentCard, LiveOverview, SimScenario } from '../types'

interface Props {
  district: string
  name: string
  /** play the forecast storm in the open 2D or 3D view */
  onRun: (s: SimScenario) => void
}

const day = (iso: string) => new Date(`${iso}T00:00:00`).toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short' })
const mm = (v: number | null) => (v == null ? '–' : v.toFixed(1))

async function getJson<T>(url: string): Promise<T> {
  const r = await fetch(url)
  const d = await r.json().catch(() => null)
  if (!r.ok || !d) throw new Error(typeof d?.detail === 'string' ? d.detail : 'The live rain service did not answer. Is the backend on port 8000 running?')
  return d as T
}

/** Forecast rain for the next 5 days (ECMWF, GFS, IMD) and a button that runs it through the simulator. Mount with key={district}. */
export default function LiveRain({ district, name, onRun }: Props) {
  const [data, setData] = useState<LiveOverview | null>(null)
  const [card, setCard] = useState<AgentCard | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)

  useEffect(() => {
    let old = false
    const load = () =>
      getJson<LiveOverview>(`/api/live/${district}`)
        .then(d => {
          if (old) return
          setData(d)
          setErr(null)
        })
        .catch(e => { if (!old) setErr(e.message) })
    load()
    const id = setInterval(load, 30 * 60 * 1000)
    return () => {
      old = true
      clearInterval(id)
    }
  }, [district])

  const run = async () => {
    setBusy(true)
    setErr(null)
    try {
      const c = await getJson<AgentCard>(`/api/live/${district}/run`)
      setCard(c)
      if (c.action?.type === 'sim') onRun(c.action)
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const imd = data?.imd
  return (
    <section aria-label="Live rain forecast" className="sheet px-[18px] py-3 text-[12.5px]">
      <div className="flex flex-wrap items-center justify-between gap-2 pb-2">
        <h2 className="text-[14px] font-bold text-[#2E3E35]">
          Live rain forecast, {name}
          {data && (
            <span className="font-normal text-[12px] text-ink-muted ml-2">
              updated {new Date(data.fetched_at).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })}
            </span>
          )}
        </h2>
        <button
          type="button"
          onClick={run}
          disabled={busy || !data}
          className="bg-sienna hover:bg-sienna-dk disabled:opacity-50 text-white rounded-[8px] px-3 py-1.5 text-[12.5px] font-semibold focus-visible:outline focus-visible:outline-2 focus-visible:outline-spruce"
        >
          {busy ? 'Simulating…' : 'Simulate next 3 days'}
        </button>
      </div>

      {data ? (
        <div className="overflow-x-auto">
          <table className="w-full tnum">
            <thead>
              <tr className="text-ink-muted text-right">
                <th className="font-medium text-left py-1">Rain per day, mm</th>
                {data.days.map(d => <th key={d.date} className="font-medium px-2 whitespace-nowrap">{day(d.date)}</th>)}
              </tr>
            </thead>
            <tbody className="text-right">
              <tr className="border-t border-line-soft">
                <td className="text-left py-1 whitespace-nowrap">ECMWF (used)</td>
                {data.days.map(d => <td key={d.date} className="px-2 font-semibold">{mm(d.ecmwf)}</td>)}
              </tr>
              <tr className="border-t border-line-soft">
                <td className="text-left py-1 whitespace-nowrap">GFS</td>
                {data.days.map(d => <td key={d.date} className="px-2">{mm(d.gfs)}</td>)}
              </tr>
              <tr className="border-t border-line-soft">
                <td className="text-left py-1 whitespace-nowrap" title={imd?.basin}>IMD</td>
                {imd?.current ? (
                  data.days.map(d => <td key={d.date} className="px-2 whitespace-nowrap">{d.imd ?? '–'}</td>)
                ) : (
                  <td colSpan={data.days.length} className="px-2 text-ink-muted">
                    {imd?.available ? `No current bulletin. The last one is from ${day(imd.issued!)}.` : 'The IMD bulletin could not be read.'}
                  </td>
                )}
              </tr>
            </tbody>
          </table>
        </div>
      ) : (
        !err && <p className="text-ink-muted">Loading forecast…</p>
      )}

      {err && <p role="alert" className="text-[#8E1E1E] mt-1">{err}</p>}
      {card?.facts && (
        <p className="mt-2 text-ink">
          <strong>Result:</strong> {card.facts['Peak flooded area']}, peak {card.facts['When it peaks']}. {card.notes?.[0]}
        </p>
      )}
      {data && (
        <p className="text-[12px] text-ink-muted mt-2">
          Average over the river basin, 08:30 to 08:30 IST. Hourly rain: <a className="underline" href="https://open-meteo.com/" target="_blank" rel="noreferrer">Open-Meteo</a>. IMD:{' '}
          <a className="underline" href={data.imd.url} target="_blank" rel="noreferrer">{data.imd.basin}</a>
          {data.imd.same_basin ? '' : ', the nearest basin IMD covers'}. ECMWF usually gives too much rain here in the monsoon.
        </p>
      )}
    </section>
  )
}
