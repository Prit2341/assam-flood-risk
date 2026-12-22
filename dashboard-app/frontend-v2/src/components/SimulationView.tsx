import { useEffect, useRef, useState } from 'react'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import { clsx } from 'clsx'
import type { CircleShapes, MapFocus, SimScenario } from '../types'

type SimMeta = {
  region: string
  label: string
  regions: Record<string, string>
  bounds: [[number, number], [number, number]]
  outline: [number, number][]
  districts: { name: string; line: [number, number][] }[]
  rivers: [number, number][][]
  merc: [number, number, number]
  nx: number
  ny: number
  nx2: number
  ny2: number
  n: number
  zmin: number[]
  pixel_km2: number
  storms: Record<string, { label: string; rain: number[]; hecras_sec: number }>
  ntest: number
  found: string
  window_checked: boolean
}

type ParsedStep = {
  depth: Uint16Array
  h: Uint16Array
  vx: Int16Array
  vy: Int16Array
}

interface Props {
  region: 'sivasagar' | 'kopili' | 'karimganj'
  onStatusChange?: (text: string, tone: 'ok' | 'warn' | 'err') => void
  /** storm chosen by the assistant; played when it belongs to the loaded area */
  scenario?: SimScenario | null
  /** place to zoom to (from the worst-hit list) */
  focus?: MapFocus | null
}

const CIRCLE_DISTRICTS = { sivasagar: ['Sivasagar'], kopili: ['Nagaon', 'Marigaon'], karimganj: ['Sribhumi'] }
const SHEET_MIN_M = 0.01
const STANDING_M = 0.05
const PARTICLES = 1400
const FADE = 0.11
const MAX_AGE = 95

const SPEED_STOPS: [number, [number, number, number]][] = [
  [0, [90, 170, 220]],
  [0.2, [90, 205, 150]],
  [0.5, [235, 205, 60]],
  [1.0, [235, 120, 40]],
  [1.6, [220, 50, 50]],
]

function hazardColour(d: number, v: number): [number, number, number] {
  const hr = d * (v + 0.5) + (d <= 0.25 ? 0.5 : 1.0)
  if (hr < 0.75) return [56, 158, 102]
  if (hr < 1.25) return [224, 188, 66]
  if (hr < 2.0) return [224, 122, 46]
  return [184, 34, 42]
}

function speedColour(v: number): [number, number, number] {
  for (let i = 0; i < SPEED_STOPS.length - 1; i++) {
    const [a, ca] = SPEED_STOPS[i]
    const [b, cb] = SPEED_STOPS[i + 1]
    if (v <= b) {
      const f = Math.max(0, (v - a) / (b - a))
      return [
        Math.round(ca[0] + f * (cb[0] - ca[0])),
        Math.round(ca[1] + f * (cb[1] - ca[1])),
        Math.round(ca[2] + f * (cb[2] - ca[2])),
      ]
    }
  }
  return SPEED_STOPS[SPEED_STOPS.length - 1][1]
}

const mercToLatLng = (x: number, y: number) => L.CRS.EPSG3857.unproject(L.point(x, y))

export default function SimulationView({ region, onStatusChange, scenario, focus }: Props) {
  const mapEl = useRef<HTMLDivElement>(null)
  const mapRef = useRef<L.Map | null>(null)
  const vectorLayerRef = useRef<L.LayerGroup | null>(null)
  const washRef = useRef<L.ImageOverlay | null>(null)
  const spotRef = useRef<L.ImageOverlay | null>(null)
  const flowCanvasRef = useRef<HTMLCanvasElement | null>(null)

  const [meta, setMeta] = useState<SimMeta | null>(null)
  const [loading, setLoading] = useState(true)
  const [err, setErr] = useState<string | null>(null)

  const [stormId, setStormId] = useState('')
  const [source, setSource] = useState<'student' | 'teacher'>('student')
  const [rainRate, setRainRate] = useState(1.5)
  const [savedRainRate, setSavedRainRate] = useState(1.5)
  const [rainStoppedAt, setRainStoppedAt] = useState<number | null>(null)
  const [peakDepthEver, setPeakDepthEver] = useState(0)
  const [speed, setSpeed] = useState(3)
  const [hour, setHour] = useState(0)
  const [jumpHour, setJumpHour] = useState('')
  const [playing, setPlaying] = useState(false)
  const [showFlow, setShowFlow] = useState(true)
  const [showScored, setShowScored] = useState(false)
  const [showModelRivers, setShowModelRivers] = useState(false)
  const riverLayerRef = useRef<L.LayerGroup | null>(null)
  const [warning, setWarning] = useState<string[]>([])
  const [matchInfo, setMatchInfo] = useState<{ student: number; teacher: number; found: number; hecSec: number } | null>(null)
  const [hasTeacher, setHasTeacher] = useState(false)
  const [stats, setStats] = useState({ maxH: 0, maxV: 0, area: 0, totalRain: 0, stored: 0, ms: 0 })

  // Mutable simulation state kept in refs for smooth 60fps canvas animation
  const loadIdRef = useRef(0)
  const regionRef = useRef(region)
  regionRef.current = region
  const scenarioRef = useRef(scenario)
  scenarioRef.current = scenario
  const metaLoadRef = useRef(-1) // the load whose metadata is in simRef; steps are skipped until it equals the current load
  const simRef = useRef({
    meta: null as SimMeta | null,
    cell: null as Int32Array | null,
    zpix: null as Float32Array | null,
    idx2: null as Int32Array | null,
    w2: null as Float32Array | null,
    hG: null as Float32Array | null,
    vxG: null as Float32Array | null,
    vyG: null as Float32Array | null,
    wetPixels: [] as number[],
    washCanvas: document.createElement('canvas'),
    spotCanvas: document.createElement('canvas'),
    washCtx: null as CanvasRenderingContext2D | null,
    washImg: null as ImageData | null,
    spotCtx: null as CanvasRenderingContext2D | null,
    spotImg: null as ImageData | null,
    reply: null as { student: ParsedStep; teacher: ParsedStep | null; stored: number; storedTeacher: number; hour: number } | null,
    from: null as { h: Float32Array; vx: Float32Array; vy: Float32Array } | null,
    to: null as { h: Float32Array; vx: Float32Array; vy: Float32Array } | null,
    blendStart: 0,
    dirty: false,
    busy: false,
    pending: false,
    liveRain: [0] as number[],
    scen: false, // liveRain holds the assistant's storm
    hour: 0,
    stormId: '',
    source: 'student' as 'student' | 'teacher',
    rainRate: 1.5,
    speed: 3,
    playing: false,
    showFlow: true,
    showScored: false,
    lastPaint: 0,
    lastHour: 0,
    particles: Array.from({ length: PARTICLES }, () => ({ alive: false, row: 0, col: 0, age: 0 })),
  })

  // Keep refs synced with React state
  useEffect(() => {
    const s = simRef.current
    s.stormId = stormId
    s.source = source
    s.rainRate = rainRate
    s.speed = speed
    s.playing = playing
    s.showFlow = showFlow
    s.showScored = showScored
    if (spotRef.current && washRef.current) {
      spotRef.current.setOpacity(showScored ? 0.92 : 0)
      washRef.current.setOpacity(showScored ? 0 : 0.85)
    }
  }, [stormId, source, rainRate, speed, playing, showFlow, showScored])

  useEffect(() => {
    const map = mapRef.current
    const rl = riverLayerRef.current
    if (!map || !rl) return
    if (showModelRivers) {
      if (!map.hasLayer(rl)) rl.addTo(map)
    } else {
      if (map.hasLayer(rl)) map.removeLayer(rl)
    }
  }, [showModelRivers])

  // Init Leaflet map once
  useEffect(() => {
    if (!mapEl.current || mapRef.current) return
    const m = L.map(mapEl.current, {
      zoomControl: false,
      attributionControl: false,
      zoomSnap: 0.25,
      preferCanvas: true,
      center: [26.7, 94.5],
      zoom: 8,
    })
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 18 }).addTo(m)
    L.control.zoom({ position: 'topright' }).addTo(m)
    L.control.attribution({ prefix: '&copy; OpenStreetMap', position: 'bottomleft' }).addTo(m)
    vectorLayerRef.current = L.layerGroup().addTo(m)
    riverLayerRef.current = L.layerGroup().addTo(m)

    const fc = document.createElement('canvas')
    Object.assign(fc.style, { position: 'absolute', top: '0', left: '0', pointerEvents: 'none', zIndex: '450' })
    m.getContainer().appendChild(fc)
    flowCanvasRef.current = fc

    const resize = () => {
      const sz = m.getSize()
      fc.width = sz.x
      fc.height = sz.y
    }
    resize()
    m.on('resize', resize)
    m.on('move zoom', () => fc.getContext('2d')?.clearRect(0, 0, fc.width, fc.height))
    m.on('moveend', () => {
      const st = simRef.current
      st.dirty = true
      st.lastPaint = 0
      st.particles.forEach(p => { p.alive = false })
    })

    const ro = new ResizeObserver(() => {
      m.invalidateSize()
      resize()
    })
    ro.observe(mapEl.current)
    mapRef.current = m

    return () => {
      ro.disconnect()
      m.remove()
      mapRef.current = null
    }
  }, [])

  const parseStep = (buf: ArrayBuffer, offset: number, n: number): ParsedStep => ({
    depth: new Uint16Array(buf, offset, n),
    h: new Uint16Array(buf, offset + 2 * n, n),
    vx: new Int16Array(buf, offset + 4 * n, n),
    vy: new Int16Array(buf, offset + 6 * n, n),
  })

  const blended = () => {
    const st = simRef.current
    if (!st.to || !st.from) return st.to
    const f = Math.min(1, (performance.now() - st.blendStart) / 320)
    if (f >= 1 || !st.meta) return st.to
    const n = st.meta.n
    const mix = (k: 'h' | 'vx' | 'vy') => {
      const o = new Float32Array(n)
      for (let c = 0; c < n; c++) o[c] = st.from![k][c] + (st.to![k][c] - st.from![k][c]) * f
      return o
    }
    return { h: mix('h'), vx: mix('vx'), vy: mix('vy') }
  }

  const paintSpots = (depth: Uint16Array, M: SimMeta) => {
    const st = simRef.current
    if (!st.cell || !st.zpix || !st.spotImg || !st.spotCtx || !spotRef.current) return 0
    const px = st.spotImg.data
    px.fill(0)
    let wet = 0
    for (let i = 0; i < st.cell.length; i++) {
      const c = st.cell[i]
      if (c < 0 || depth[c] <= 0) continue
      const d = M.zmin[c] + depth[c] / 1000 - st.zpix[i]
      if (d <= 0.1) continue
      wet++
      const col = d < 0.5 ? [44, 130, 175, 220] : d < 1 ? [25, 86, 132, 235] : [64, 34, 128, 245]
      px[i * 4] = col[0]
      px[i * 4 + 1] = col[1]
      px[i * 4 + 2] = col[2]
      px[i * 4 + 3] = col[3]
    }
    st.spotCtx.putImageData(st.spotImg, 0, 0)
    spotRef.current.setUrl(st.spotCanvas.toDataURL())
    return wet * M.pixel_km2
  }

  const showReply = () => {
    const st = simRef.current
    const M = st.meta
    const rep = st.reply
    if (!M || !rep) return
    const cur = st.source === 'teacher' && rep.teacher ? rep.teacher : rep.student
    const next = { h: new Float32Array(M.n), vx: new Float32Array(M.n), vy: new Float32Array(M.n) }
    let maxH = 0
    let maxV = 0
    for (let c = 0; c < M.n; c++) {
      next.h[c] = cur.h[c] / 1000
      next.vx[c] = cur.vx[c] / 100
      next.vy[c] = cur.vy[c] / 100
      if (next.h[c] > maxH) maxH = next.h[c]
      if (next.h[c] > STANDING_M) maxV = Math.max(maxV, Math.hypot(next.vx[c], next.vy[c]))
    }
    st.from = st.to ? blended() : next
    st.to = next
    st.blendStart = performance.now()
    st.dirty = true

    const area = paintSpots(cur.depth, M)
    const rainArr = st.stormId ? M.storms[st.stormId]?.rain ?? [0] : st.liveRain
    const totalRain = rainArr.slice(1, rep.hour + 1).reduce((a, b) => a + b, 0)
    const storedRaw = st.source === 'teacher' && rep.teacher ? rep.storedTeacher : rep.stored
    setStats(prev => ({ ...prev, maxH, maxV, area, totalRain, stored: storedRaw / 1e6 }))
    setPeakDepthEver(prev => Math.max(prev, maxH))
    setHour(rep.hour)
    setHasTeacher(Boolean(rep.teacher))

    if (rep.teacher && rep.hour > 0 && st.cell && st.zpix) {
      let hit = 0, ns = 0, nt = 0
      for (let i = 0; i < st.cell.length; i++) {
        const c = st.cell[i]
        if (c < 0) continue
        const a = rep.student.depth[c] > 0 && M.zmin[c] + rep.student.depth[c] / 1000 - st.zpix[i] > 0.1
        const b = rep.teacher.depth[c] > 0 && M.zmin[c] + rep.teacher.depth[c] / 1000 - st.zpix[i] > 0.1
        if (a) ns++
        if (b) nt++
        if (a && b) hit++
      }
      setMatchInfo({
        student: ns * M.pixel_km2,
        teacher: nt * M.pixel_km2,
        found: nt ? hit / nt : 0,
        hecSec: M.storms[st.stormId]?.hecras_sec ?? 0,
      })
    } else {
      setMatchInfo(null)
    }
  }

  // 409 = the simulator has another area loaded (the assistant or another tab switched it): load ours again, once
  const postStep = async (body: { region: string }) => {
    const post = (url: string, b: object) =>
      fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b) })
    const res = await post('/sim/api/step', body)
    if (res.status !== 409 || body.region !== regionRef.current) return res
    await post('/sim/api/region', { region: body.region })
    return post('/sim/api/step', body)
  }

  /** Put the assistant's storm into the live-rain mode at the hour it reported. The caller asks for the step. */
  const applyScenario = () => {
    const st = simRef.current
    const sc = scenarioRef.current
    if (!sc || !st.meta || st.meta.region !== sc.region) return false
    st.stormId = ''
    st.source = 'student'
    st.liveRain = [...sc.rain]
    st.scen = true
    st.hour = sc.hour
    st.rainRate = 0 // no rain after the storm's own 96 h
    st.playing = false
    setStormId('')
    setSource('student')
    setRainRate(0)
    setRainStoppedAt(null)
    setPeakDepthEver(0)
    setPlaying(false)
    setHour(sc.hour)
    return true
  }

  useEffect(() => {
    if (metaLoadRef.current === loadIdRef.current && applyScenario()) askStep()
    else if (!scenario && simRef.current.scen) {
      simRef.current.scen = false
      setRainRate(savedRainRate) // the storm had set it to 0
      restart()
    }
  }, [scenario])

  // Changing the rain by hand leaves the assistant's storm: keep what fell so far, then use the new rate
  useEffect(() => {
    const st = simRef.current
    if (st.scen && rainRate > 0) {
      st.scen = false
      st.liveRain.length = st.hour + 1
    }
  }, [rainRate])

  const askStep = async () => {
    const st = simRef.current
    if (!st.meta || metaLoadRef.current !== loadIdRef.current) return // area still loading
    if (st.busy) {
      st.pending = true
      return
    }
    st.busy = true
    do {
      st.pending = false
      const M = st.meta
      const loadId = loadIdRef.current
      const id = st.stormId
      const t = st.hour
      const body = id
        ? { region: M.region, storm: id, hour: t, rain: [] }
        : {
            region: M.region,
            storm: null,
            ...(t <= 96
              ? { hour: t, rain: st.liveRain.slice(0, t + 1) }
              : { hour: 96, rain: [0, ...st.liveRain.slice(t - 95, t + 1)] }),
          }
      try {
        const res = await postStep(body)
        if (loadId !== loadIdRef.current) continue // area switched mid-step
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        const buf = await res.arrayBuffer()
        if (loadId !== loadIdRef.current) continue
        const ms = Number(res.headers.get('X-Ms') ?? 0)
        const bad = res.headers.get('X-Out-Of-Range') || ''
        st.reply = {
          student: parseStep(buf, 0, M.n),
          teacher: buf.byteLength > 8 * M.n ? parseStep(buf, 8 * M.n, M.n) : null,
          stored: Number(res.headers.get('X-Stored') ?? 0),
          storedTeacher: Number(res.headers.get('X-Stored-Teacher') ?? 0),
          hour: t,
        }
        setErr(null)
        setStats(prev => ({ ...prev, ms }))
        const notes: string[] = []
        if (!id && t > 96) {
          notes.push(
            M.window_checked
              ? 'Past 96 h the model keeps only the last 4 days of rain. Checked on an 18-day HEC-RAS run, it under-estimates stored water (pixel match 0.19 vs 0.42 before 96 h).'
              : 'Past 96 h the model keeps only the last 4 days of rain. Not checked past 96 h for this region; treat as a low estimate.',
          )
        }
        if (bad && t > 0) notes.push(`Outside training rain range (${bad}).`)
        setWarning(notes)
        showReply()
      } catch {
        if (loadId !== loadIdRef.current) continue
        setErr('Could not reach the 2D simulator server (port 8092).')
        setPlaying(false)
        simRef.current.playing = false
        onStatusChange?.('Simulator offline (port 8092)', 'err')
      }
    } while (st.pending && metaLoadRef.current === loadIdRef.current)
    st.busy = false
  }

  // Paint flood wash canvas
  const paintWash = () => {
    const st = simRef.current
    const M = st.meta
    const map = mapRef.current
    if (!M || !map || !st.idx2 || !st.w2 || !st.hG || !st.vxG || !st.vyG || !st.washImg || !st.washCtx || !washRef.current) return
    const s = blended()
    if (!s) return
    const px = st.washImg.data
    st.wetPixels = []
    const [x0, y1, res] = M.merc
    const view = map.getBounds()
    const nw = L.CRS.EPSG3857.project(view.getNorthWest())
    const se = L.CRS.EPSG3857.project(view.getSouthEast())
    const c0 = (nw.x - x0) / res
    const c1 = (se.x - x0) / res
    const r0 = (y1 - nw.y) / res
    const r1 = (y1 - se.y) / res

    for (let i = 0, k = 0; i < st.hG.length; i++, k += 3) {
      const a = st.idx2[k]
      const p = i * 4
      if (a < 0) {
        st.hG[i] = 0
        px[p + 3] = 0
        continue
      }
      const b = st.idx2[k + 1]
      const c = st.idx2[k + 2]
      const wa = st.w2[k]
      const wb = st.w2[k + 1]
      const wc = st.w2[k + 2]
      const h = s.h[a] * wa + s.h[b] * wb + s.h[c] * wc
      const vx = s.vx[a] * wa + s.vx[b] * wb + s.vx[c] * wc
      const vy = s.vy[a] * wa + s.vy[b] * wb + s.vy[c] * wc
      st.hG[i] = h
      st.vxG[i] = vx
      st.vyG[i] = vy
      if (h <= SHEET_MIN_M) {
        px[p + 3] = 0
        continue
      }
      const v = Math.hypot(vx, vy)
      const col = hazardColour(h, v)
      px[p] = col[0]
      px[p + 1] = col[1]
      px[p + 2] = col[2]
      px[p + 3] =
        h <= STANDING_M
          ? 70 + 95 * ((h - SHEET_MIN_M) / (STANDING_M - SHEET_MIN_M))
          : Math.min(235, 180 + 55 * Math.min(1, h - STANDING_M))

      const colI = i % M.nx2
      const rowI = (i / M.nx2) | 0
      if (v > 0.03 && colI >= c0 && colI <= c1 && rowI >= r0 && rowI <= r1) {
        const copies = 1 + Math.min(3, Math.round((v / 0.5) * 3))
        for (let j = 0; j < copies; j++) st.wetPixels.push(i)
      }
    }
    st.washCtx.putImageData(st.washImg, 0, 0)
    washRef.current.setUrl(st.washCanvas.toDataURL())
  }

  // Load region metadata and grids when region prop changes
  useEffect(() => {
    let cancelled = false
    const loadId = ++loadIdRef.current
    const st = simRef.current
    setPlaying(false)
    st.playing = false
    setLoading(true)
    setErr(null)
    setWarning([])
    setMatchInfo(null)
    onStatusChange?.(`Loading ${region} model…`, 'warn')

    const loadRegion = async () => {
      try {
        const metaRes = await fetch('/sim/api/meta')
        if (!metaRes.ok) throw new Error('offline')
        let M: SimMeta = await metaRes.json()
        if (cancelled) return
        if (M.region !== region) {
          const sw = await fetch('/sim/api/region', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ region }),
          })
          if (!sw.ok) throw new Error(`switch failed (${sw.status})`)
          M = await (await fetch('/sim/api/meta')).json()
        }
        if (cancelled) return

        const [g1, g2] = await Promise.all([
          fetch('/sim/api/grid').then(r => r.arrayBuffer()),
          fetch('/sim/api/grid2').then(r => r.arrayBuffer()),
        ])
        if (cancelled) return

        const n2 = M.nx2 * M.ny2
        st.meta = M
        metaLoadRef.current = loadId
        st.cell = new Int32Array(g1, 0, M.nx * M.ny)
        st.zpix = new Float32Array(g1, M.nx * M.ny * 4, M.nx * M.ny)
        st.idx2 = new Int32Array(g2, 0, n2 * 3)
        st.w2 = new Float32Array(g2, n2 * 12, n2 * 3)
        st.hG = new Float32Array(n2)
        st.vxG = new Float32Array(n2)
        st.vyG = new Float32Array(n2)
        st.washCanvas.width = M.nx2
        st.washCanvas.height = M.ny2
        st.washCtx = st.washCanvas.getContext('2d')
        st.washImg = st.washCtx?.createImageData(M.nx2, M.ny2) ?? null
        st.spotCanvas.width = M.nx
        st.spotCanvas.height = M.ny
        st.spotCtx = st.spotCanvas.getContext('2d')
        st.spotImg = st.spotCtx?.createImageData(M.nx, M.ny) ?? null
        st.reply = null // it belongs to the previous area
        st.to = null
        st.from = null
        st.hour = 0
        st.liveRain = [0]
        st.scen = false
        st.stormId = ''
        st.source = 'student'
        st.particles.forEach(p => { p.alive = false })

        setMeta(M)
        setStormId('')
        setSource('student')
        setHour(0)

        const map = mapRef.current
        if (map && vectorLayerRef.current) {
          vectorLayerRef.current.clearLayers()
          if (washRef.current) map.removeLayer(washRef.current)
          if (spotRef.current) map.removeLayer(spotRef.current)

          const [x0, y1, res] = M.merc
          washRef.current = L.imageOverlay(
            st.washCanvas.toDataURL(),
            L.latLngBounds(mercToLatLng(x0, y1 - M.ny2 * res), mercToLatLng(x0 + M.nx2 * res, y1)),
            { opacity: showScored ? 0 : 0.85 },
          ).addTo(map)
          spotRef.current = L.imageOverlay(st.spotCanvas.toDataURL(), M.bounds, {
            opacity: showScored ? 0.92 : 0,
          }).addTo(map)

          if (riverLayerRef.current) {
            riverLayerRef.current.clearLayers()
            L.polyline(M.rivers, { color: '#1F78B4', weight: 1.2, opacity: 0.65, interactive: false }).addTo(riverLayerRef.current)
            if (!showModelRivers) map.removeLayer(riverLayerRef.current)
          }
          L.polyline(M.outline, { color: '#1B4332', weight: 2.2, interactive: false }).addTo(vectorLayerRef.current)
          for (const d of M.districts) {
            L.polyline(d.line, { color: '#2D3A33', weight: 1.8, dashArray: '6 5', opacity: 0.85, interactive: false })
              .bindTooltip(d.name, { sticky: true })
              .addTo(vectorLayerRef.current)
          }
          map.invalidateSize()
          map.fitBounds(L.latLngBounds(M.outline), { padding: [14, 14] })
        }

        setLoading(false)
        onStatusChange?.(`2D surrogate ready (${M.label})`, 'ok')
        applyScenario()
        await askStep()
      } catch {
        if (!cancelled) {
          setLoading(false)
          setErr('Could not reach the 2D flood simulator server on port 8092.')
          onStatusChange?.('Simulator offline (port 8092)', 'err')
        }
      }
    }

    loadRegion()
    return () => {
      cancelled = true
    }
  }, [region])

  // Revenue circle outlines with names
  useEffect(() => {
    const map = mapRef.current
    if (!map || !meta || meta.region !== region) return
    let layer: L.GeoJSON | null = null
    let gone = false
    fetch('/boundaries/circles.json')
      .then(r => (r.ok ? r.json() : null))
      .then((g: CircleShapes | null) => {
        if (!g || gone) return
        const features = g.features.filter(f => CIRCLE_DISTRICTS[region].includes(f.properties.district))
        layer = L.geoJSON({ ...g, features } as CircleShapes, {
          interactive: false,
          style: { color: '#5B4A3A', weight: 1, opacity: 0.6, fill: false },
          onEachFeature: (f, l) => l.bindTooltip(f.properties.circle, { permanent: true, direction: 'center', className: 'circle-name' }),
        }).addTo(map)
      })
      .catch(() => {})
    return () => {
      gone = true
      layer?.remove()
    }
  }, [meta, region])

  // Numbered markers on the assistant's worst-hit places
  useEffect(() => {
    const map = mapRef.current
    if (!map || !meta || meta.region !== region || scenario?.region !== region) return
    const layer = L.layerGroup(
      (scenario.places ?? []).map(p =>
        L.marker([p.lat, p.lon], {
          icon: L.divIcon({
            className: '',
            iconSize: [24, 24],
            html: `<div style="width:24px;height:24px;border-radius:50%;background:#B8222A;border:2px solid #fff;color:#fff;font:700 13px/20px 'Source Sans 3',sans-serif;text-align:center">${Number(p.rank)}</div>`,
          }),
        }).bindTooltip(p.place),
      ),
    ).addTo(map)
    return () => {
      layer.remove()
    }
  }, [scenario, meta, region])

  useEffect(() => {
    if (focus) mapRef.current?.setView([focus.lat, focus.lon], 13)
  }, [focus])

  // Animation loop
  useEffect(() => {
    let raf = 0
    const tick = (now: number) => {
      const st = simRef.current
      if (st.to && now - st.lastPaint > 110 && (st.dirty || now - st.blendStart < 450)) {
        paintWash()
        st.lastPaint = now
        st.dirty = now - st.blendStart < 340
      }

      const fc = flowCanvasRef.current
      const map = mapRef.current
      const M = st.meta
      if (fc && map && M && st.hG && st.vxG && st.vyG) {
        const ctx = fc.getContext('2d')
        if (ctx) {
          if (st.showFlow && !st.showScored && st.wetPixels.length > 0) {
            ctx.globalCompositeOperation = 'destination-out'
            ctx.fillStyle = `rgba(0,0,0,${FADE})`
            ctx.fillRect(0, 0, fc.width, fc.height)
            ctx.globalCompositeOperation = 'source-over'
            ctx.lineCap = 'round'
            const [x0, y1, res] = M.merc
            const pt = (r: number, c: number) => map.latLngToContainerPoint(mercToLatLng(x0 + c * res, y1 - r * res))
            for (const p of st.particles) {
              if (!p.alive || ++p.age > MAX_AGE) {
                const i = st.wetPixels[Math.floor(Math.random() * st.wetPixels.length)]
                p.row = Math.floor(i / M.nx2) + Math.random()
                p.col = (i % M.nx2) + Math.random()
                p.age = Math.floor(Math.random() * (MAX_AGE / 2))
                p.alive = true
                continue
              }
              const idx = Math.floor(p.row) * M.nx2 + Math.floor(p.col)
              if (!(st.hG[idx] > SHEET_MIN_M)) { p.alive = false; continue }
              const vx = st.vxG[idx], vy = st.vyG[idx], v = Math.hypot(vx, vy)
              if (v < 0.02) { p.alive = false; continue }
              const step = Math.min(1.2, 0.15 + v * 1.5)
              const nr = p.row - (vy / v) * step
              const nc = p.col + (vx / v) * step
              if (nr < 0 || nc < 0 || nr >= M.ny2 || nc >= M.nx2) { p.alive = false; continue }
              const a = pt(p.row, p.col), b = pt(nr, nc)
              const col = speedColour(v)
              const f = Math.min(1, v / 0.5)
              ctx.lineWidth = 1.3 + 1.6 * f
              ctx.strokeStyle = `rgba(${col[0]},${col[1]},${col[2]},${(0.45 + 0.5 * f).toFixed(2)})`
              ctx.beginPath()
              ctx.moveTo(a.x, a.y)
              ctx.lineTo(b.x, b.y)
              ctx.stroke()
              p.row = nr
              p.col = nc
            }
          } else {
            ctx.clearRect(0, 0, fc.width, fc.height)
          }
        }
      }

      if (st.playing && !st.busy && now - st.lastHour > 1000 / st.speed) {
        if (st.stormId && st.hour >= 96) {
          st.playing = false
          setPlaying(false)
        } else {
          st.hour += 1
          st.lastHour = now
          if (!st.stormId && st.hour >= st.liveRain.length) st.liveRain[st.hour] = st.rainRate
          askStep()
        }
      }

      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [])

  const restart = () => {
    const st = simRef.current
    st.hour = 0
    if (!st.scen) st.liveRain = [0]
    st.to = null
    setHour(0)
    setPeakDepthEver(0)
    setRainStoppedAt(null)
    setPlaying(false)
    st.playing = false
    askStep()
  }

  const onRun = () => {
    if (stormId && simRef.current.hour >= 96) {
      simRef.current.hour = 0
      simRef.current.to = null
      setHour(0)
    }
    simRef.current.playing = true
    setPlaying(true)
  }

  const onHourScrub = (t: number) => {
    const st = simRef.current
    st.playing = false
    setPlaying(false)
    if (!st.stormId) {
      for (let k = st.liveRain.length; k <= t; k++) st.liveRain[k] = st.rainRate
      if (!st.scen) st.liveRain.length = t + 1
    }
    st.hour = t
    setHour(t)
    askStep()
  }

  const onStormChange = (id: string) => {
    const st = simRef.current
    st.stormId = id
    st.scen = false
    setStormId(id)
    if (!id) {
      st.source = 'student'
      setSource('student')
    }
    st.hour = 0
    st.liveRain = [0]
    st.to = null
    setHour(0)
    setPeakDepthEver(0)
    setRainStoppedAt(null)
    setPlaying(false)
    st.playing = false
    askStep()
  }

  const onSourceChange = (src: 'student' | 'teacher') => {
    simRef.current.source = src
    setSource(src)
    showReply()
  }

  const maxHour = stormId ? 96 : Math.max(96, simRef.current.liveRain.length - 1)

  const drainingHours =
    !stormId && rainStoppedAt != null && rainRate === 0 && hour >= rainStoppedAt
      ? hour - rainStoppedAt
      : null

  return (
    <div className="flex flex-col gap-3.5 flex-1 min-h-0">
    <section className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_320px] gap-3.5 items-stretch flex-1 min-h-0">
      {/* Map plate matching Susceptibility view */}
      <div className="sheet p-2.5 flex flex-col min-h-[460px] h-full">
        <div className="relative flex-1 min-h-[410px] rounded-[9px] border border-[#C8C3B4] overflow-hidden bg-[#EBEAE0]">
          <div ref={mapEl} className="absolute inset-0 z-0" />

          {loading && (
            <div className="absolute inset-0 z-[500] bg-[#EBEAE0]/80 flex items-center justify-center p-4">
              <div className="bg-white border border-line rounded-[10px] px-5 py-3.5 shadow-sheet text-center max-w-[320px]">
                <div className="text-[14px] font-semibold text-ink">Loading {region} simulation model…</div>
                <p className="text-[12px] text-ink-muted mt-1">
                  Only one region stays in memory at a time. Switching usually takes 10–20 seconds.
                </p>
              </div>
            </div>
          )}

          {err && (
            <div className="absolute bottom-3 left-3 right-3 z-[500] bg-[#FEE8E8] border border-[#F5BDBD] rounded-[8px] px-3.5 py-2 text-[12.5px] text-[#8E1E1E]">
              {err}
            </div>
          )}
        </div>

        {/* Legend bar matching MapPlate */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-2.5 px-1 text-[12px] text-ink-muted">
          <div className="flex flex-wrap items-center gap-x-2 tnum">
            <span>{meta?.label ?? region} basin</span>
            <span>&middot;</span>
            <span>Solid outline = model boundary</span>
            <span>&middot;</span>
            <span>Dashed = district</span>
          </div>
          <div className="flex items-center gap-2">
            {showScored ? (
              <>
                <span>10 cm</span>
                <div
                  className="w-[140px] h-[10px] rounded-[3px] border border-black/15"
                  style={{ background: 'linear-gradient(90deg, #2C82AF 0%, #195684 55%, #402280 100%)' }}
                />
                <span>1 m+ depth</span>
              </>
            ) : (
              <>
                <span>Low hazard</span>
                <div
                  className="w-[140px] h-[10px] rounded-[3px] border border-black/15"
                  style={{ background: 'linear-gradient(90deg, #389E66 0%, #E0BC42 35%, #E07A2E 70%, #B8222A 100%)' }}
                />
                <span>Extreme</span>
              </>
            )}
          </div>
        </div>
      </div>

      {/* Right column: controls + live readouts */}
      <div className="flex flex-col gap-3.5 min-w-0">
        <div className="sheet px-[18px] py-4 space-y-3.5">
          <div className="pb-2 border-b border-line-soft">
            <h2 className="text-[14px] font-bold text-[#2E3E35]">Simulation controls</h2>
          </div>

          <div>
            <label htmlFor="sim-mode" className="block text-[12px] font-medium text-ink-muted mb-1">
              Scenario
            </label>
            <select
              id="sim-mode"
              value={stormId}
              onChange={e => onStormChange(e.target.value)}
              className="w-full bg-paper border border-line rounded-[8px] px-2.5 py-2 text-[13px] font-medium text-ink"
            >
              <option value="">Live rainfall (unlimited hours)</option>
              {meta &&
                Object.entries(meta.storms).map(([id, s]) => (
                  <option key={id} value={id}>
                    {s.label}
                  </option>
                ))}
            </select>
          </div>

          {stormId ? (
            <div className="flex bg-paper border border-line-soft rounded-[8px] p-0.5 text-[12px]">
              <button
                type="button"
                onClick={() => onSourceChange('student')}
                className={clsx(
                  'flex-1 py-1.5 rounded-[6px] font-semibold transition-colors',
                  source === 'student' ? 'bg-spruce text-white' : 'text-ink-muted hover:text-ink',
                )}
              >
                Student (AI)
              </button>
              <button
                type="button"
                onClick={() => onSourceChange('teacher')}
                disabled={!hasTeacher}
                className={clsx(
                  'flex-1 py-1.5 rounded-[6px] font-semibold transition-colors',
                  source === 'teacher' ? 'bg-spruce text-white' : 'text-ink-muted hover:text-ink',
                  !hasTeacher && 'opacity-40 cursor-not-allowed',
                )}
              >
                HEC-RAS
              </button>
            </div>
          ) : (
            <div>
              <div className="flex justify-between items-center text-[12.5px] mb-1 tnum">
                <span className="text-ink-muted">Hourly rain (max 50)</span>
                <div className="flex items-center gap-1">
                  <input
                    type="number"
                    min={0}
                    max={50}
                    step={0.5}
                    value={rainRate}
                    onChange={e => {
                      const v = Number(e.target.value)
                      if (!Number.isNaN(v)) {
                        const clamped = Math.min(50, Math.max(0, v))
                        setRainRate(clamped)
                        if (clamped > 0) {
                          setSavedRainRate(clamped)
                          setRainStoppedAt(null)
                        } else if (rainStoppedAt == null) {
                          setRainStoppedAt(hour)
                        }
                      }
                    }}
                    className="w-14 text-right font-semibold text-ink bg-paper border border-line rounded-[6px] px-1.5 py-0.5 text-[12px] tnum"
                    aria-label="Hourly rainfall in mm per hour"
                  />
                  <span className="text-[11.5px] text-ink-muted">mm/h</span>
                </div>
              </div>
              <input
                type="range"
                min={0}
                max={50}
                step={0.5}
                value={rainRate}
                onChange={e => {
                  const v = Number(e.target.value)
                  setRainRate(v)
                  if (v > 0) {
                    setSavedRainRate(v)
                    setRainStoppedAt(null)
                  } else if (rainStoppedAt == null) {
                    setRainStoppedAt(hour)
                  }
                }}
                className="w-full h-1.5 cursor-pointer"
                style={{ accentColor: '#216583' }}
              />
              <div className="flex gap-2 mt-2">
                <button
                  type="button"
                  onClick={() => {
                    if (rainRate > 0) {
                      setSavedRainRate(rainRate)
                      setRainRate(0)
                      setRainStoppedAt(hour)
                      if (!playing) {
                        simRef.current.playing = true
                        setPlaying(true)
                      }
                    } else {
                      const restore = savedRainRate > 0 ? savedRainRate : 1.5
                      setRainRate(restore)
                      setRainStoppedAt(null)
                    }
                  }}
                  className={clsx(
                    'flex-1 px-3 py-1.5 text-[12.5px] font-semibold rounded-[8px] border transition-colors',
                    rainRate > 0
                      ? 'bg-[#FEF3DC] border-[#EED3A1] text-[#7D4E09] hover:bg-[#FDE8BD]'
                      : 'bg-river text-white border-river hover:opacity-95',
                  )}
                >
                  {rainRate > 0 ? 'Stop rain (watch drainage)' : `Resume rain (${savedRainRate.toFixed(1)} mm/h)`}
                </button>
              </div>
              {drainingHours !== null && (
                <div className="mt-1.5 text-[11.5px] text-[#7D4E09] tnum">
                  Rain stopped at {rainStoppedAt} h &middot; draining for <strong>{drainingHours} h</strong>
                </div>
              )}
            </div>
          )}

          {stormId ? (
            <div>
              <div className="flex justify-between text-[12.5px] mb-1 tnum">
                <span className="text-ink-muted">Storm hour</span>
                <strong className="text-ink">{hour} of 96</strong>
              </div>
              <input
                type="range"
                min={0}
                max={maxHour}
                step={1}
                value={hour}
                onChange={e => onHourScrub(Number(e.target.value))}
                className="w-full h-1.5 cursor-pointer"
                style={{ accentColor: '#1B4332' }}
              />
            </div>
          ) : (
            <div className="flex items-center justify-between gap-2 py-2 px-3 rounded-[8px] bg-paper border border-line-soft tnum">
              <div>
                <div className="text-[11px] font-medium text-ink-muted">Elapsed time (no limit)</div>
                <div className="text-[15px] font-bold text-ink">
                  {hour} h <span className="font-normal text-[12.5px] text-ink-muted">· day {Math.floor(hour / 24) + 1}</span>
                </div>
              </div>
              <form
                onSubmit={e => {
                  e.preventDefault()
                  const v = Math.max(0, Math.floor(Number(jumpHour)))
                  if (Number.isFinite(v) && jumpHour.trim() !== '') {
                    onHourScrub(v)
                    setJumpHour('')
                  }
                }}
                className="flex items-center gap-1"
              >
                <input
                  type="number"
                  min={0}
                  step={1}
                  placeholder="Jump h"
                  value={jumpHour}
                  onChange={e => setJumpHour(e.target.value)}
                  className="w-[70px] bg-white border border-line rounded-[6px] px-2 py-1 text-[12px] text-ink tnum"
                  aria-label="Jump to hour"
                />
                <button
                  type="submit"
                  className="px-2 py-1 rounded-[6px] border border-line bg-white hover:bg-chalk text-[11.5px] font-semibold text-ink"
                >
                  Go
                </button>
              </form>
            </div>
          )}

          <div>
            <div className="flex justify-between text-[12.5px] mb-1 tnum">
              <span className="text-ink-muted">Playback speed</span>
              <strong className="text-ink">{speed} h/s</strong>
            </div>
            <input
              type="range"
              min={1}
              max={6}
              step={1}
              value={speed}
              onChange={e => setSpeed(Number(e.target.value))}
              className="w-full h-1.5 cursor-pointer"
              style={{ accentColor: '#1B4332' }}
            />
          </div>

          <div className="grid grid-cols-3 gap-2 pt-1">
            <button
              type="button"
              onClick={onRun}
              disabled={loading || playing}
              className="bg-sienna hover:bg-sienna-dk disabled:opacity-50 text-white rounded-[8px] py-2 text-[13px] font-semibold transition-colors"
            >
              Run
            </button>
            <button
              type="button"
              onClick={() => {
                simRef.current.playing = false
                setPlaying(false)
              }}
              disabled={!playing}
              className="bg-paper hover:bg-chalk disabled:opacity-50 border border-line text-ink rounded-[8px] py-2 text-[13px] font-semibold transition-colors"
            >
              Pause
            </button>
            <button
              type="button"
              onClick={restart}
              disabled={loading}
              className="bg-paper hover:bg-chalk disabled:opacity-50 border border-line text-ink rounded-[8px] py-2 text-[13px] font-semibold transition-colors"
            >
              Reset
            </button>
          </div>

          <div className="pt-2 border-t border-line-soft space-y-2 text-[12.5px] text-[#35443C]">
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={showFlow}
                onChange={e => setShowFlow(e.target.checked)}
                disabled={showScored}
              />
              <span>Show estimated flow lines</span>
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={showScored}
                onChange={e => setShowScored(e.target.checked)}
              />
              <span>Scored depth only (&gt;10 cm)</span>
            </label>
            <label className="flex items-center gap-2 cursor-pointer" title="Raw D8 flow-direction lines traced from the model terrain">
              <input
                type="checkbox"
                checked={showModelRivers}
                onChange={e => setShowModelRivers(e.target.checked)}
              />
              <span>Show model D8 channels</span>
            </label>
          </div>
        </div>

        <div className="sheet px-[18px] py-4 flex-1">
          <div className="pb-2 mb-2 border-b border-line-soft">
            <h2 className="text-[14px] font-bold text-[#2E3E35]">Live readouts</h2>
          </div>
          <dl className="space-y-1 tnum text-[13px]">
            <div className="flex justify-between py-1">
              <dt className="text-[#435249]">Flooded area (&gt;10 cm)</dt>
              <dd className="font-bold text-[#17241D]">{Math.round(stats.area).toLocaleString()} km&sup2;</dd>
            </div>
            <div className="flex justify-between py-1">
              <dt className="text-[#435249]">Water stored</dt>
              <dd className="font-bold text-[#17241D]">{Math.round(stats.stored).toLocaleString()} M m&sup3;</dd>
            </div>
            <div className="flex justify-between py-1">
              <dt className="text-[#435249]">Max depth</dt>
              <dd className="font-bold text-[#17241D]">{stats.maxH.toFixed(2)} m</dd>
            </div>
            <div className="flex justify-between py-1">
              <dt className="text-[#435249]">Max flow speed</dt>
              <dd className="font-bold text-[#17241D]">{stats.maxV.toFixed(2)} m/s</dd>
            </div>
            <div className="flex justify-between py-1">
              <dt className="text-[#435249]">Cumulative rain</dt>
              <dd className="font-bold text-[#17241D]">{stats.totalRain.toFixed(0)} mm</dd>
            </div>
            <div className="flex justify-between py-1 border-t border-line-soft mt-1 pt-2">
              <dt className="text-[#435249]">Student compute</dt>
              <dd className="font-semibold text-spruce">{stats.ms ? `${stats.ms} ms` : '—'}</dd>
            </div>
          </dl>

          {matchInfo && (
            <div className="mt-3 p-2.5 rounded-[8px] bg-paper border border-line-soft text-[12px] text-[#35443C] leading-relaxed">
              Student <strong>{Math.round(matchInfo.student)} km&sup2;</strong> vs HEC-RAS{' '}
              <strong>{Math.round(matchInfo.teacher)} km&sup2;</strong> ({Math.round(matchInfo.found * 100)}% overlap; HEC-RAS took {matchInfo.hecSec} s).
            </div>
          )}

          {warning.length > 0 && (
            <div className="mt-3 p-2.5 rounded-[8px] bg-[#FEF3DC] border border-[#EED3A1] text-[12px] text-[#7D4E09] leading-relaxed">
              {warning.join(' ')}
            </div>
          )}
        </div>
      </div>
    </section>

    {/* Bottom stats bar — peak depth, water depth, speed, drainage & basin totals */}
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
    </div>
  )
}
