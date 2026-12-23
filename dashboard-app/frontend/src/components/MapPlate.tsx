import { useEffect, useRef, useState } from 'react'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import { CircleShapes, District, ForecastMap, MapMeta, RiskData } from '../types'
import { RISK_COLOURS } from './RiskPanel'

interface Props {
  active: string
  district: District | null
  date: string
  meta: MapMeta | null
  metaErr: string | null
  layer: string
  /** circle classes while a risk layer is chosen */
  risk: RiskData | null
  /** the map for a coming day while that layer is chosen */
  forecast: ForecastMap | null
  opacity: number
  onOpacityChange: (v: number) => void
}

// Backend colormap stops from dashboard-app/backend/susceptibility.py (_susc_cmap)
const SRC_STOPS: [number, [number, number, number]][] = [
  [0.0, [158, 202, 225]],   // #9ecae1
  [0.27, [222, 235, 247]],  // #deebf7 (too pale on OSM!)
  [0.54, [255, 255, 191]],  // #ffffbf (too pale on OSM!)
  [0.81, [253, 174, 97]],   // #fdae61
  [0.9, [244, 109, 67]],    // #f46d43
  [1.0, [165, 0, 38]],      // #a50026
]

// High-contrast scientific ramp where non-flood / low-risk areas clearly stand out
const DST_STOPS: [number, [number, number, number]][] = [
  [0.0, [82, 118, 105]],    // #527669 clear muted sage-slate (non-flood)
  [0.27, [132, 168, 152]],  // #84a898 dusty teal-sage (very low)
  [0.54, [232, 196, 104]],  // #e8c468 readable sand-gold (low-moderate)
  [0.81, [224, 120, 46]],   // #e0782e burnt orange (high)
  [0.9, [196, 62, 42]],     // #c43e2a deep vermilion
  [1.0, [128, 16, 30]],     // #80101e dark crimson (50%+)
]

function sampleRamp(stops: [number, [number, number, number]][], t: number): [number, number, number] {
  if (t <= stops[0][0]) return stops[0][1]
  for (let i = 1; i < stops.length; i++) {
    const [t0, c0] = stops[i - 1]
    const [t1, c1] = stops[i]
    if (t <= t1) {
      const f = (t - t0) / (t1 - t0)
      return [
        Math.round(c0[0] + (c1[0] - c0[0]) * f),
        Math.round(c0[1] + (c1[1] - c0[1]) * f),
        Math.round(c0[2] + (c1[2] - c0[2]) * f),
      ]
    }
  }
  return stops[stops.length - 1][1]
}

// Precompute LUT mapping 0..100 -> RGB of SRC_STOPS for fast nearest-stop matching
const SRC_LUT = Array.from({ length: 101 }, (_, i) => {
  const t = i / 100
  return { t, rgb: sampleRamp(SRC_STOPS, t) }
})

function matchSrcT(r: number, g: number, b: number): number {
  let bestT = 0
  let bestD = Infinity
  for (let i = 0; i < SRC_LUT.length; i++) {
    const [sr, sg, sb] = SRC_LUT[i].rgb
    const d = (r - sr) ** 2 + (g - sg) ** 2 + (b - sb) ** 2
    if (d < bestD) {
      bestD = d
      bestT = SRC_LUT[i].t
    }
  }
  return bestT
}

async function recolorOverlay(url: string, mode: 'susc' | 'observed'): Promise<string> {
  const img = new Image()
  img.crossOrigin = 'anonymous'
  await new Promise<void>((resolve, reject) => {
    img.onload = () => resolve()
    img.onerror = () => reject(new Error('image load failed'))
    img.src = url
  })

  const w = img.naturalWidth
  const h = img.naturalHeight
  const canvas = document.createElement('canvas')
  canvas.width = w
  canvas.height = h
  const ctx = canvas.getContext('2d')
  if (!ctx) return url
  ctx.drawImage(img, 0, 0)

  const imgData = ctx.getImageData(0, 0, w, h)
  const d = imgData.data
  const mask = new Uint8Array(w * h)

  for (let i = 0; i < w * h; i++) {
    const p = i * 4
    const a = d[p + 3]
    if (a < 20) continue
    mask[i] = 1
    const r = d[p]
    const g = d[p + 1]
    const b = d[p + 2]

    if (mode === 'susc') {
      const t = matchSrcT(r, g, b)
      const [nr, ng, nb] = sampleRamp(DST_STOPS, t)
      d[p] = nr
      d[p + 1] = ng
      d[p + 2] = nb
      d[p + 3] = 228
    } else {
      // Observed: keep flood crimson bold, darken dry pixels so non-flood land stands out cleanly
      if (r > g + 40 && r > b + 40) {
        d[p] = 180
        d[p + 1] = 28
        d[p + 2] = 32
        d[p + 3] = 235
      } else {
        d[p] = 92
        d[p + 1] = 110
        d[p + 2] = 104
        d[p + 3] = 205
      }
    }
  }

  // Crisp subtle boundary outline around valid district pixels
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x
      if (!mask[idx]) continue
      if (!mask[idx - 1] || !mask[idx + 1] || !mask[idx - w] || !mask[idx + w]) {
        const p = idx * 4
        d[p] = 27
        d[p + 1] = 67
        d[p + 2] = 50
        d[p + 3] = 230
      }
    }
  }

  ctx.putImageData(imgData, 0, 0)
  return canvas.toDataURL('image/png')
}

export default function MapPlate({
  active,
  district,
  date,
  meta,
  metaErr,
  layer,
  risk,
  forecast,
  opacity,
  onOpacityChange,
}: Props) {
  const mapEl = useRef<HTMLDivElement>(null)
  const map = useRef<L.Map | null>(null)
  const overlay = useRef<L.ImageOverlay | null>(null)
  const riskLayer = useRef<L.GeoJSON | null>(null)
  const recolorUrlRef = useRef<string | null>(null)
  const [layerLoading, setLayerLoading] = useState(false)
  const [layerErr, setLayerErr] = useState<string | null>(null)

  useEffect(() => {
    if (!mapEl.current || map.current) return
    const m = L.map(mapEl.current, {
      zoomControl: false,
      attributionControl: false,
      center: [26.25, 92.4],
      zoom: 8,
      zoomSnap: 0.25,
    })
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 15 }).addTo(m)
    L.control.zoom({ position: 'topright' }).addTo(m)
    L.control.attribution({ prefix: '&copy; OpenStreetMap', position: 'bottomleft' }).addTo(m)
    map.current = m

    const ro = new ResizeObserver(() => m.invalidateSize())
    ro.observe(mapEl.current)
    return () => {
      ro.disconnect()
      m.remove()
      map.current = null
    }
  }, [])

  useEffect(() => {
    const m = map.current
    if (!m) return
    let cancelled = false

    if (overlay.current) {
      m.removeLayer(overlay.current)
      overlay.current = null
    }
    setLayerErr(null)
    if (!meta) {
      setLayerLoading(!metaErr)
      return
    }

    if (layer.startsWith('risk') || (layer === 'observed' && !meta.observed_available)) {
      setLayerLoading(false)
      return
    }

    const coming = layer === 'forecast'
    if (coming && !forecast) {
      setLayerLoading(false)
      return
    }
    const rawUrl = coming
      ? `/api/forecastmap/${active}.png?lead=${forecast!.lead}`
      : `/api/susc/layer/${active}/${layer}.png?date=${date}`
    setLayerLoading(true)

    const needsRecolor = coming || layer === 'ml_h6' || layer === 'ml_h6_rel' || layer === 'observed'
    const load = async () => {
      try {
        const displayUrl = needsRecolor
          ? await recolorOverlay(rawUrl, layer === 'observed' ? 'observed' : 'susc')
          : rawUrl
        if (cancelled) return
        recolorUrlRef.current = displayUrl
        const img = L.imageOverlay(displayUrl, (coming ? forecast!.bounds : meta.bounds), { opacity, interactive: false })
          .on('load', () => {
            if (!cancelled) setLayerLoading(false)
          })
          .on('error', () => {
            if (!cancelled) {
              setLayerLoading(false)
              setLayerErr('Could not load this map layer for the selected date.')
            }
          })
          .addTo(m)
        overlay.current = img
        window.setTimeout(() => {
          if (!cancelled) {
            m.invalidateSize()
            m.fitBounds((coming ? forecast!.bounds : meta.bounds), { padding: [14, 14] })
          }
        }, 50)
      } catch {
        if (!cancelled) {
          setLayerLoading(false)
          setLayerErr('Could not load this map layer for the selected date.')
        }
      }
    }

    load()
    return () => {
      cancelled = true
    }
  }, [meta, metaErr, layer, active, date, forecast])

  useEffect(() => {
    overlay.current?.setOpacity(opacity)
    riskLayer.current?.setStyle({ fillOpacity: opacity })
  }, [opacity])

  // Risk layers: revenue circles coloured by class
  useEffect(() => {
    const m = map.current
    if (!m || !risk || !layer.startsWith('risk')) return
    let gone = false
    fetch('/boundaries/circles.json')
      .then(r => r.json())
      .then((g: CircleShapes) => {
        if (gone) return
        const by = new Map(risk.circles.map(c => [c.circle, c]))
        const district = { Morigaon: 'Marigaon', Karimganj: 'Sribhumi' }[risk.district] ?? risk.district
        const features = g.features.filter(f => f.properties.district === district && by.has(f.properties.circle))
        const l = L.geoJSON({ ...g, features } as CircleShapes, {
          style: f => ({ color: '#fff', weight: 1.5, fillColor: RISK_COLOURS[by.get(f!.properties.circle)!.risk_class - 1], fillOpacity: opacity }),
          onEachFeature: (f, s) => {
            const c = by.get(f.properties.circle)!
            s.bindTooltip(`${c.circle}<br>${c.label}`, { permanent: true, direction: 'center', className: 'circle-name on-risk' })
          },
        }).addTo(m)
        riskLayer.current = l
        m.invalidateSize()
        m.fitBounds(l.getBounds(), { padding: [14, 14] })
      })
      .catch(() => { if (!gone) setLayerErr('The circle boundaries could not be loaded.') })
    return () => {
      gone = true
      riskLayer.current?.remove()
      riskLayer.current = null
    }
  }, [risk, layer])

  const legend =
    layer.startsWith('risk')
      ? { left: 'Very low risk', mid: '', right: 'Very high risk', ramp: `linear-gradient(90deg, ${RISK_COLOURS.map((c, i) => `${c} ${i * 20}%, ${c} ${(i + 1) * 20}%`).join(', ')})` }
      : layer === 'ml_h6' || layer === 'forecast'
      ? {
          left: 'Low / non-flood',
          mid: 'Moderate',
          right: '50%+ likelihood',
          ramp: 'linear-gradient(90deg, #527669 0%, #84A898 27%, #E8C468 54%, #E0782E 81%, #80101E 100%)',
        }
      : layer === 'ml_h6_rel'
      ? {
          left: 'Lowest today',
          mid: 'Middle',
          right: 'Highest today',
          ramp: 'linear-gradient(90deg, #527669 0%, #84A898 27%, #E8C468 54%, #E0782E 81%, #80101E 100%)',
        }
      : layer === 'observed'
      ? {
          left: 'Observed dry',
          mid: '',
          right: 'Observed flooded',
          ramp: 'linear-gradient(90deg, #5C6E68 0%, #5C6E68 48%, #B41C20 52%, #B41C20 100%)',
        }
      : {
          left: 'Low value',
          mid: '',
          right: 'High value',
          ramp: 'linear-gradient(90deg, #527669 0%, #64A3BE 50%, #1B4332 100%)',
        }

  return (
    <div className="sheet p-2.5 flex flex-col min-h-[380px] h-full">
      <div className="relative flex-1 min-h-[340px] rounded-[9px] border border-[#C8C3B4] overflow-hidden bg-[#EBEAE0]">
        <div ref={mapEl} className="absolute inset-0 z-0" />

        {layerLoading && (
          <div className="absolute top-3 left-3 z-[400] bg-white/95 border border-line rounded-[8px] px-3 py-1.5 text-[12px] font-medium text-ink shadow-sheet">
            Loading layer…
          </div>
        )}

        {(metaErr || layerErr) && (
          <div className="absolute bottom-3 left-3 right-3 z-[400] bg-[#FEE8E8] border border-[#F5BDBD] rounded-[8px] px-3.5 py-2 text-[12px] text-[#8E1E1E]">
            {metaErr || layerErr}
          </div>
        )}

        {meta && layer === 'observed' && !meta.observed_available && (
          <div className="absolute inset-0 z-[350] flex items-center justify-center bg-[#EBEAE0]/70 p-4">
            <div className="bg-white border border-line rounded-[10px] px-4 py-3 text-center max-w-[300px] shadow-sheet">
              <div className="text-[13px] font-semibold text-ink">No satellite scene on {date}</div>
              <p className="text-[12px] text-ink-muted mt-1">
                Pick a date from Recent Flood Scenes or switch to the model likelihood layer.
              </p>
            </div>
          </div>
        )}
      </div>

      {/* Caption & legend strip */}
      <div className="flex flex-wrap items-center justify-between gap-3 pt-2.5 px-1 text-[12px] text-ink-muted">
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1 tnum">
          {district ? (
            <span>
              {district.lat.toFixed(2)}&deg;N, {district.lon.toFixed(2)}&deg;E
            </span>
          ) : (
            <span>Assam basin</span>
          )}
          <span aria-hidden="true">&middot;</span>
          <span>{layer.startsWith('risk') ? 'By revenue circle' : '90 m grid'}</span>
          <span aria-hidden="true">&middot;</span>
          <span>Opacity {Math.round(opacity * 100)}%</span>
          <input
            type="range"
            min={0.25}
            max={1}
            step={0.05}
            value={opacity}
            onChange={e => onOpacityChange(+e.target.value)}
            className="w-16 h-1 lg:hidden"
            aria-label="Overlay opacity"
          />
        </div>

        <div className="flex items-center gap-2">
          <span>{legend.left}</span>
          <div
            className="w-[140px] sm:w-[164px] h-[10px] rounded-[3px] border border-black/15"
            style={{ background: legend.ramp }}
          />
          <span>{legend.right}</span>
        </div>
      </div>
    </div>
  )
}
