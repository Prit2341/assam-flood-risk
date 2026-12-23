/** The bar of run totals under both the 2D and the 3D simulation */
export default function SimStats({ stats, peakDepthEver, drainingHours, hour }: {
  stats: { maxH: number; maxV: number; area: number; stored: number; totalRain: number; ms: number }
  peakDepthEver: number
  drainingHours: number | null
  hour: number
}) {
  return (
<section className="sheet px-5 py-3.5">
    <div className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-8 gap-x-4 gap-y-3 tnum">
      <div>
        <div className="text-[11.5px] text-ink-muted">Peak depth (run)</div>
        <div className="text-[17px] font-bold text-sienna">{peakDepthEver.toFixed(2)} m</div>
      </div>
      <div>
        <div className="text-[11.5px] text-ink-muted">Current max depth</div>
        <div className="text-[17px] font-bold text-[#17241D]">{stats.maxH.toFixed(2)} m</div>
      </div>
      <div>
        <div className="text-[11.5px] text-ink-muted">Max flow speed</div>
        <div className="text-[17px] font-bold text-[#17241D]">{stats.maxV.toFixed(2)} m/s</div>
      </div>
      <div>
        <div className="text-[11.5px] text-ink-muted">Flooded area (&gt;10 cm)</div>
        <div className="text-[17px] font-bold text-[#17241D]">{Math.round(stats.area).toLocaleString()} km&sup2;</div>
      </div>
      <div>
        <div className="text-[11.5px] text-ink-muted">Water stored</div>
        <div className="text-[17px] font-bold text-[#17241D]">{Math.round(stats.stored).toLocaleString()} M m&sup3;</div>
      </div>
      <div>
        <div className="text-[11.5px] text-ink-muted">Cumulative rain</div>
        <div className="text-[17px] font-bold text-river">{stats.totalRain.toFixed(0)} mm</div>
      </div>
      <div>
        <div className="text-[11.5px] text-ink-muted">
          {drainingHours !== null ? 'Drainage elapsed' : 'Sim time'}
        </div>
        <div className="text-[17px] font-bold text-[#17241D]">
          {drainingHours !== null ? `+${drainingHours} h` : `${hour} h`}
        </div>
      </div>
      <div>
        <div className="text-[11.5px] text-ink-muted">Student compute</div>
        <div className="text-[17px] font-bold text-spruce">{stats.ms ? `${stats.ms} ms` : '—'}</div>
      </div>
    </div>
  </section>
  )
}
