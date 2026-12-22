import { useEffect, useRef, useState } from 'react'
import * as maplibregl from 'maplibre-gl'
import type { Map as MLMap, GeoJSONSource, ImageSource } from 'maplibre-gl'
import { MapboxOverlay } from '@deck.gl/mapbox'
import { ColumnLayer } from '@deck.gl/layers'
import 'maplibre-gl/dist/maplibre-gl.css'
import { clsx } from 'clsx'

type WaterPoint = {
  pos: [number, number]
  h: number
  v: number
  col: [number, number, number, number]
}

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
}

const SHEET_MIN_M = 0.01
const STANDING_M = 0.05

function hazardColour(d: number, v: number): [number, number, number] {
  const hr = d * (v + 0.5) + (d <= 0.25 ? 0.5 : 1.0)
  if (hr < 0.75) return [56, 158, 102]
  if (hr < 1.25) return [224, 188, 66]
  if (hr < 2.0) return [224, 122, 46]
  return [184, 34, 42]
}

// EPSG:3857 -> [lon, lat] for MapLibre ImageSource coordinates
function mercToLngLat(x: number, y: number): [number, number] {
  const R = 6378137
  const lon = (x / R) * (180 / Math.PI)
  const lat = (2 * Math.atan(Math.exp(y / R)) - Math.PI / 2) * (180 / Math.PI)
  return [lon, lat]
}

export default function Simulation3DView({ region, onStatusChange }: Props) {
  const mapEl = useRef<HTMLDivElement>(null)
  const mapRef = useRef<MLMap | null>(null)
  const deckRef = useRef<MapboxOverlay | null>(null)
  const mapReadyRef = useRef(false)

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
  const [showScored, setShowScored] = useState(false)
  const [render3DMode, setRender3DMode] = useState<'columns' | 'sheet'>('columns')
  const [waterScale, setWaterScale] = useState(180)
  const [basemap, setBasemap] = useState<'osm' | 'satellite'>('osm')
  const [exaggeration, setExaggeration] = useState(2.5)
  const [pitch, setPitch] = useState(55)
  const [warning, setWarning] = useState<string[]>([])
  const [matchInfo, setMatchInfo] = useState<{ student: number; teacher: number; found: number; hecSec: number } | null>(null)
  const [hasTeacher, setHasTeacher] = useState(false)
  const [stats, setStats] = useState({ maxH: 0, maxV: 0, area: 0, totalRain: 0, stored: 0, ms: 0 })

  const simRef = useRef({
    meta: null as SimMeta | null,
    cell: null as Int32Array | null,
    zpix: null as Float32Array | null,
    idx2: null as Int32Array | null,
    w2: null as Float32Array | null,
    washCanvas: document.createElement('canvas'),
    spotCanvas: document.createElement('canvas'),
    washCtx: null as CanvasRenderingContext2D | null,
    washImg: null as ImageData | null,
    spotCtx: null as CanvasRenderingContext2D | null,
    spotImg: null as ImageData | null,
    reply: null as { student: ParsedStep; teacher: ParsedStep | null; stored: number; storedTeacher: number; hour: number } | null,
    busy: false,
    pending: false,
    liveRain: [0] as number[],
    hour: 0,
    stormId: '',
    source: 'student' as 'student' | 'teacher',
    rainRate: 1.5,
    speed: 3,
    playing: false,
    showScored: false,
    render3DMode: 'columns' as 'columns' | 'sheet',
    waterScale: 180,
    lastHour: 0,
  })

  useEffect(() => {
    const st = simRef.current
    st.stormId = stormId
    st.source = source
    st.rainRate = rainRate
    st.speed = speed
    st.playing = playing
    st.showScored = showScored
    st.render3DMode = render3DMode
    st.waterScale = waterScale
    if (st.reply) paintOverlay()
  }, [stormId, source, rainRate, speed, playing, showScored, render3DMode, waterScale])

  useEffect(() => {
    const m = mapRef.current
    if (!m || !mapReadyRef.current) return
    m.setLayoutProperty('osm-layer', 'visibility', basemap === 'osm' ? 'visible' : 'none')
    m.setLayoutProperty('sat-layer', 'visibility', basemap === 'satellite' ? 'visible' : 'none')
  }, [basemap])

  useEffect(() => {
    const m = mapRef.current
    if (!m || !mapReadyRef.current) return
    m.setTerrain({ source: 'aws-dem', exaggeration })
  }, [exaggeration])

  useEffect(() => {
    const m = mapRef.current
    if (!m || !mapReadyRef.current) return
    m.easeTo({ pitch, duration: 250 })
  }, [pitch])

  // Init MapLibre GL 3D terrain map once
  useEffect(() => {
    if (!mapEl.current || mapRef.current) return

    const m = new maplibregl.Map({
      container: mapEl.current,
      center: [94.5, 26.7],
      zoom: 8.2,
      pitch: 55,
      bearing: -15,
      maxPitch: 80,
      style: {
        version: 8,
        sources: {
          osm: {
            type: 'raster',
            tiles: ['https://tile.openstreetmap.org/{z}/{x}/{y}.png'],
            tileSize: 256,
            maxzoom: 18,
            attribution: '&copy; OpenStreetMap contributors',
          },
          satellite: {
            type: 'raster',
            tiles: [
              'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
            ],
            tileSize: 256,
            maxzoom: 17,
            attribution: '&copy; Esri World Imagery',
          },
          'aws-dem': {
            type: 'raster-dem',
            tiles: ['https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png'],
            encoding: 'terrarium',
            tileSize: 256,
            maxzoom: 15,
          },
          'flood-src': {
            type: 'image',
            url: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=',
            coordinates: [
              [93.9, 27.1],
              [95.0, 27.1],
              [95.0, 26.3],
              [93.9, 26.3],
            ],
          },
          'outline-src': {
            type: 'geojson',
            data: { type: 'FeatureCollection', features: [] },
          },
          'districts-src': {
            type: 'geojson',
            data: { type: 'FeatureCollection', features: [] },
          },
        },
        layers: [
          {
            id: 'osm-layer',
            type: 'raster',
            source: 'osm',
          },
          {
            id: 'sat-layer',
            type: 'raster',
            source: 'satellite',
            layout: { visibility: 'none' },
          },
          {
            id: 'hillshade-layer',
            type: 'hillshade',
            source: 'aws-dem',
            paint: {
              'hillshade-exaggeration': 0.32,
              'hillshade-shadow-color': '#2B3A35',
              'hillshade-highlight-color': '#FFFDF7',
            },
          },
          {
            id: 'flood-layer',
            type: 'raster',
            source: 'flood-src',
            paint: {
              'raster-opacity': 0.86,
              'raster-fade-duration': 0,
            },
          },
          {
            id: 'outline-layer',
            type: 'line',
            source: 'outline-src',
            paint: {
              'line-color': '#1B4332',
              'line-width': 2.5,
            },
          },
          {
            id: 'districts-layer',
            type: 'line',
            source: 'districts-src',
            paint: {
              'line-color': '#24302A',
              'line-width': 1.8,
              'line-dasharray': [3, 2],
              'line-opacity': 0.85,
            },
          },
        ],
        terrain: {
          source: 'aws-dem',
          exaggeration: 2.5,
        },
      },
    })

    m.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), 'top-right')
    const deckOverlay = new MapboxOverlay({
      interleaved: false,
      layers: [],
      getTooltip: ({ object }) => {
        if (!object) return null
        const o = object as WaterPoint
        return {
          text: `Depth: ${o.h.toFixed(2)} m\nFlow speed: ${o.v.toFixed(2)} m/s`,
          style: {
            backgroundColor: '#1B4332',
            color: '#F4F1E8',
            fontSize: '12px',
            borderRadius: '8px',
            padding: '6px 9px',
          },
        }
      },
    })
    m.addControl(deckOverlay as unknown as maplibregl.IControl)
    deckRef.current = deckOverlay

    m.on('load', () => {
      mapReadyRef.current = true
      if (simRef.current.meta) applyMetaToMap(m, simRef.current.meta)
    })

    const ro = new ResizeObserver(() => m.resize())
    ro.observe(mapEl.current)
    mapRef.current = m

    return () => {
      ro.disconnect()
      mapReadyRef.current = false
      deckRef.current = null
      m.remove()
      mapRef.current = null
    }
  }, [])

  const applyMetaToMap = (m: MLMap, M: SimMeta) => {
    const outSrc = m.getSource('outline-src') as GeoJSONSource | undefined
    outSrc?.setData({
      type: 'Feature',
      properties: {},
      geometry: {
        type: 'LineString',
        coordinates: M.outline.map(([lat, lon]) => [lon, lat]),
      },
    })

    const distSrc = m.getSource('districts-src') as GeoJSONSource | undefined
    distSrc?.setData({
      type: 'FeatureCollection',
      features: M.districts.map(d => ({
        type: 'Feature',
        properties: { name: d.name },
        geometry: {
          type: 'LineString',
          coordinates: d.line.map(([lat, lon]) => [lon, lat]),
        },
      })),
    })

    const lons = M.outline.map(([, lon]) => lon)
    const lats = M.outline.map(([lat]) => lat)
    const bounds = new maplibregl.LngLatBounds(
      [Math.min(...lons), Math.min(...lats)],
      [Math.max(...lons), Math.max(...lats)],
    )
    m.fitBounds(bounds, { padding: 48, pitch, bearing: -15, duration: 700 })
  }

  const parseStep = (buf: ArrayBuffer, offset: number, n: number): ParsedStep => ({
    depth: new Uint16Array(buf, offset, n),
    h: new Uint16Array(buf, offset + 2 * n, n),
    vx: new Int16Array(buf, offset + 4 * n, n),
    vy: new Int16Array(buf, offset + 6 * n, n),
  })

  const paintOverlay = () => {
    const st = simRef.current
    const M = st.meta
    const rep = st.reply
    const m = mapRef.current
    if (!M || !rep || !m || !mapReadyRef.current) return

    const cur = st.source === 'teacher' && rep.teacher ? rep.teacher : rep.student
    const imgSrc = m.getSource('flood-src') as ImageSource | undefined
    if (!imgSrc) return

    // Update deck.gl 3D extruded water columns when in 'columns' mode
    const deck = deckRef.current
    if (deck) {
      if (st.render3DMode === 'columns' && st.idx2 && st.w2) {
        const [x0, y1, res] = M.merc
        const stride = Math.max(2, Math.ceil(Math.sqrt((M.nx2 * M.ny2) / 14000)))
        const cols: WaterPoint[] = []
        for (let r = 0; r < M.ny2; r += stride) {
          for (let c = 0; c < M.nx2; c += stride) {
            const i = r * M.nx2 + c
            const k = i * 3
            const a = st.idx2[k]
            if (a < 0) continue
            const b = st.idx2[k + 1]
            const d = st.idx2[k + 2]
            const wa = st.w2[k]
            const wb = st.w2[k + 1]
            const wc = st.w2[k + 2]
            const h = (cur.h[a] * wa + cur.h[b] * wb + cur.h[d] * wc) / 1000
            if (h <= (st.showScored ? 0.1 : SHEET_MIN_M)) continue
            const vx = (cur.vx[a] * wa + cur.vx[b] * wb + cur.vx[d] * wc) / 100
            const vy = (cur.vy[a] * wa + cur.vy[b] * wb + cur.vy[d] * wc) / 100
            const v = Math.hypot(vx, vy)
            const rgb: [number, number, number] = st.showScored
              ? h < 0.5
                ? [44, 130, 175]
                : h < 1.0
                ? [25, 86, 132]
                : [64, 34, 128]
              : hazardColour(h, v)
            cols.push({
              pos: mercToLngLat(x0 + (c + 0.5) * res, y1 - (r + 0.5) * res),
              h,
              v,
              col: [rgb[0], rgb[1], rgb[2], 220],
            })
          }
        }
        const radiusMeters = Math.max(180, stride * res * 0.48)
        deck.setProps({
          layers: [
            new ColumnLayer<WaterPoint>({
              id: 'flood-water-columns',
              data: cols,
              diskResolution: 6,
              radius: radiusMeters,
              extruded: true,
              pickable: true,
              elevationScale: st.waterScale,
              getPosition: d => d.pos,
              getFillColor: d => d.col,
              getElevation: d => d.h,
              updateTriggers: {
                getElevation: [st.waterScale],
                getFillColor: [st.showScored],
              },
            }),
          ],
        })
        m.setPaintProperty('flood-layer', 'raster-opacity', 0.28)
      } else {
        deck.setProps({ layers: [] })
        m.setPaintProperty('flood-layer', 'raster-opacity', 0.86)
      }
    }

    if (st.showScored && st.cell && st.zpix && st.spotImg && st.spotCtx) {
      const px = st.spotImg.data
      px.fill(0)
      for (let i = 0; i < st.cell.length; i++) {
        const c = st.cell[i]
        if (c < 0 || cur.depth[c] <= 0) continue
        const d = M.zmin[c] + cur.depth[c] / 1000 - st.zpix[i]
        if (d <= 0.1) continue
        const col = d < 0.5 ? [44, 130, 175, 220] : d < 1 ? [25, 86, 132, 235] : [64, 34, 128, 245]
        px[i * 4] = col[0]
        px[i * 4 + 1] = col[1]
        px[i * 4 + 2] = col[2]
        px[i * 4 + 3] = col[3]
      }
      st.spotCtx.putImageData(st.spotImg, 0, 0)
      const [[sLat, wLon], [nLat, eLon]] = M.bounds
      imgSrc.updateImage({
        url: st.spotCanvas.toDataURL(),
        coordinates: [
          [wLon, nLat],
          [eLon, nLat],
          [eLon, sLat],
          [wLon, sLat],
        ],
      })
    } else if (st.idx2 && st.w2 && st.washImg && st.washCtx) {
      const px = st.washImg.data
      const n2 = M.nx2 * M.ny2
      for (let i = 0, k = 0; i < n2; i++, k += 3) {
        const a = st.idx2[k]
        const p = i * 4
        if (a < 0) {
          px[p + 3] = 0
          continue
        }
        const b = st.idx2[k + 1]
        const c = st.idx2[k + 2]
        const wa = st.w2[k]
        const wb = st.w2[k + 1]
        const wc = st.w2[k + 2]
        const h = (cur.h[a] * wa + cur.h[b] * wb + cur.h[c] * wc) / 1000
        if (h <= SHEET_MIN_M) {
          px[p + 3] = 0
          continue
        }
        const vx = (cur.vx[a] * wa + cur.vx[b] * wb + cur.vx[c] * wc) / 100
        const vy = (cur.vy[a] * wa + cur.vy[b] * wb + cur.vy[c] * wc) / 100
        const col = hazardColour(h, Math.hypot(vx, vy))
        px[p] = col[0]
        px[p + 1] = col[1]
        px[p + 2] = col[2]
        px[p + 3] =
          h <= STANDING_M
            ? 85 + 95 * ((h - SHEET_MIN_M) / (STANDING_M - SHEET_MIN_M))
            : Math.min(238, 185 + 53 * Math.min(1, h - STANDING_M))
      }
      st.washCtx.putImageData(st.washImg, 0, 0)
      const [x0, y1, res] = M.merc
      const nw = mercToLngLat(x0, y1)
      const ne = mercToLngLat(x0 + M.nx2 * res, y1)
      const se = mercToLngLat(x0 + M.nx2 * res, y1 - M.ny2 * res)
      const sw = mercToLngLat(x0, y1 - M.ny2 * res)
      imgSrc.updateImage({
        url: st.washCanvas.toDataURL(),
        coordinates: [nw, ne, se, sw],
      })
    }
  }

  const updateReadouts = () => {
    const st = simRef.current
    const M = st.meta
    const rep = st.reply
    if (!M || !rep) return
    const cur = st.source === 'teacher' && rep.teacher ? rep.teacher : rep.student
    let maxH = 0
    let maxV = 0
    for (let c = 0; c < M.n; c++) {
      const h = cur.h[c] / 1000
      if (h > maxH) maxH = h
      if (h > STANDING_M) maxV = Math.max(maxV, Math.hypot(cur.vx[c] / 100, cur.vy[c] / 100))
    }

    let wet = 0
    if (st.cell && st.zpix) {
      for (let i = 0; i < st.cell.length; i++) {
        const c = st.cell[i]
        if (c >= 0 && cur.depth[c] > 0 && M.zmin[c] + cur.depth[c] / 1000 - st.zpix[i] > 0.1) wet++
      }
    }

    const rainArr = st.stormId ? M.storms[st.stormId]?.rain ?? [0] : st.liveRain
    const totalRain = rainArr.slice(1, rep.hour + 1).reduce((a, b) => a + b, 0)
    const storedRaw = st.source === 'teacher' && rep.teacher ? rep.storedTeacher : rep.stored
    setStats(prev => ({ ...prev, maxH, maxV, area: wet * M.pixel_km2, totalRain, stored: storedRaw / 1e6 }))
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

    paintOverlay()
  }

  const askStep = async () => {
    const st = simRef.current
    if (!st.meta) return
    if (st.busy) {
      st.pending = true
      return
    }
    st.busy = true
    do {
      st.pending = false
      const M = st.meta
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
        const res = await fetch('/sim/api/step', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        })
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        const buf = await res.arrayBuffer()
        const ms = Number(res.headers.get('X-Ms') ?? 0)
        const bad = res.headers.get('X-Out-Of-Range') || ''
        st.reply = {
          student: parseStep(buf, 0, M.n),
          teacher: buf.byteLength > 8 * M.n ? parseStep(buf, 8 * M.n, M.n) : null,
          stored: Number(res.headers.get('X-Stored') ?? 0),
          storedTeacher: Number(res.headers.get('X-Stored-Teacher') ?? 0),
          hour: t,
        }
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
        updateReadouts()
      } catch {
        setErr('Could not reach the 2D/3D simulator server (port 8092).')
        setPlaying(false)
        simRef.current.playing = false
        onStatusChange?.('Simulator offline (port 8092)', 'err')
      }
    } while (st.pending)
    st.busy = false
  }

  // Load region when region prop changes
  useEffect(() => {
    let cancelled = false
    const st = simRef.current
    setPlaying(false)
    st.playing = false
    setLoading(true)
    setErr(null)
    setWarning([])
    setMatchInfo(null)
    setPeakDepthEver(0)
    setRainStoppedAt(null)
    onStatusChange?.(`Loading ${region} 3D model…`, 'warn')

    const load = async () => {
      try {
        const metaRes = await fetch('/sim/api/meta')
        if (!metaRes.ok) throw new Error('offline')
        let M: SimMeta = await metaRes.json()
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
        st.cell = new Int32Array(g1, 0, M.nx * M.ny)
        st.zpix = new Float32Array(g1, M.nx * M.ny * 4, M.nx * M.ny)
        st.idx2 = new Int32Array(g2, 0, n2 * 3)
        st.w2 = new Float32Array(g2, n2 * 12, n2 * 3)
        st.washCanvas.width = M.nx2
        st.washCanvas.height = M.ny2
        st.washCtx = st.washCanvas.getContext('2d')
        st.washImg = st.washCtx?.createImageData(M.nx2, M.ny2) ?? null
        st.spotCanvas.width = M.nx
        st.spotCanvas.height = M.ny
        st.spotCtx = st.spotCanvas.getContext('2d')
        st.spotImg = st.spotCtx?.createImageData(M.nx, M.ny) ?? null
        st.hour = 0
        st.liveRain = [0]
        st.stormId = ''
        st.source = 'student'

        setMeta(M)
        setStormId('')
        setSource('student')
        setHour(0)

        if (mapRef.current && mapReadyRef.current) applyMetaToMap(mapRef.current, M)
        setLoading(false)
        onStatusChange?.(`3D terrain ready (${M.label})`, 'ok')
        await askStep()
      } catch {
        if (!cancelled) {
          setLoading(false)
          setErr('Could not reach the simulator server on port 8092.')
          onStatusChange?.('Simulator offline (port 8092)', 'err')
        }
      }
    }

    load()
    return () => {
      cancelled = true
    }
  }, [region])

  // Playback timer
  useEffect(() => {
    let raf = 0
    const tick = (now: number) => {
      const st = simRef.current
      if (st.playing && !st.busy && now - st.lastHour > 1000 / st.speed) {
        if (st.stormId && st.hour >= 96) {
          st.playing = false
          setPlaying(false)
        } else {
          st.hour += 1
          st.lastHour = now
          if (!st.stormId) st.liveRain[st.hour] = st.rainRate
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
    st.liveRain = [0]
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
      st.liveRain.length = t + 1
    }
    st.hour = t
    setHour(t)
    askStep()
  }

  const onStormChange = (id: string) => {
    const st = simRef.current
    st.stormId = id
    setStormId(id)
    if (!id) {
      st.source = 'student'
      setSource('student')
    }
    st.hour = 0
    st.liveRain = [0]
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
    updateReadouts()
  }

  const drainingHours =
    !stormId && rainStoppedAt != null && rainRate === 0 && hour >= rainStoppedAt
      ? hour - rainStoppedAt
      : null

  return (
    <div className="flex flex-col gap-3.5 flex-1 min-h-0">
      <section className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_320px] gap-3.5 items-stretch flex-1 min-h-0">
        {/* 3D MapLibre terrain plate */}
        <div className="sheet p-2.5 flex flex-col min-h-[460px] h-full">
          <div className="relative flex-1 min-h-[410px] rounded-[9px] border border-[#C8C3B4] overflow-hidden bg-[#EBEAE0]">
            <div ref={mapEl} className="absolute inset-0 z-0" />

            {loading && (
              <div className="absolute inset-0 z-[500] bg-[#EBEAE0]/80 flex items-center justify-center p-4">
                <div className="bg-white border border-line rounded-[10px] px-5 py-3.5 shadow-sheet text-center max-w-[320px]">
                  <div className="text-[14px] font-semibold text-ink">Loading {region} 3D terrain model…</div>
                  <p className="text-[12px] text-ink-muted mt-1">
                    Only one region stays in memory at a time. Switching takes roughly 10–20 seconds.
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

          <div className="flex flex-wrap items-center justify-between gap-3 pt-2.5 px-1 text-[12px] text-ink-muted">
            <div className="flex flex-wrap items-center gap-x-2">
              <span>MapLibre 3D + deck.gl &middot; AWS Terrarium DEM</span>
              <span>&middot;</span>
              <span>Drag to pan, right-drag to tilt &amp; rotate</span>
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

        {/* Right column controls */}
        <div className="flex flex-col gap-3.5 min-w-0">
          <div className="sheet px-[18px] py-4 space-y-3.5">
            <div className="pb-2 border-b border-line-soft">
              <h2 className="text-[14px] font-bold text-[#2E3E35]">3D terrain &amp; simulation</h2>
            </div>

            <div>
              <label htmlFor="sim3d-mode" className="block text-[12px] font-medium text-ink-muted mb-1">
                Scenario
              </label>
              <select
                id="sim3d-mode"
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
                      setRainRate(savedRainRate > 0 ? savedRainRate : 1.5)
                      setRainStoppedAt(null)
                    }
                  }}
                  className={clsx(
                    'w-full mt-2 px-3 py-1.5 text-[12.5px] font-semibold rounded-[8px] border transition-colors',
                    rainRate > 0
                      ? 'bg-[#FEF3DC] border-[#EED3A1] text-[#7D4E09] hover:bg-[#FDE8BD]'
                      : 'bg-river text-white border-river hover:opacity-95',
                  )}
                >
                  {rainRate > 0 ? 'Stop rain (watch drainage)' : `Resume rain (${savedRainRate.toFixed(1)} mm/h)`}
                </button>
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
                  max={96}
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

            <div className="pt-2 border-t border-line-soft space-y-2.5">
              <div className="grid grid-cols-2 gap-1.5 bg-paper border border-line-soft rounded-[8px] p-0.5 text-[12px]">
                <button
                  type="button"
                  onClick={() => setRender3DMode('columns')}
                  className={clsx(
                    'py-1 rounded-[6px] font-semibold transition-colors',
                    render3DMode === 'columns' ? 'bg-spruce text-white' : 'text-ink-muted hover:text-ink',
                  )}
                >
                  3D columns
                </button>
                <button
                  type="button"
                  onClick={() => setRender3DMode('sheet')}
                  className={clsx(
                    'py-1 rounded-[6px] font-semibold transition-colors',
                    render3DMode === 'sheet' ? 'bg-spruce text-white' : 'text-ink-muted hover:text-ink',
                  )}
                >
                  Draped sheet
                </button>
              </div>
              <div className="grid grid-cols-2 gap-1.5 bg-paper border border-line-soft rounded-[8px] p-0.5 text-[12px]">
                <button
                  type="button"
                  onClick={() => setBasemap('osm')}
                  className={clsx(
                    'py-1 rounded-[6px] font-semibold transition-colors',
                    basemap === 'osm' ? 'bg-white text-ink shadow-sm' : 'text-ink-muted hover:text-ink',
                  )}
                >
                  Map (OSM)
                </button>
                <button
                  type="button"
                  onClick={() => setBasemap('satellite')}
                  className={clsx(
                    'py-1 rounded-[6px] font-semibold transition-colors',
                    basemap === 'satellite' ? 'bg-white text-ink shadow-sm' : 'text-ink-muted hover:text-ink',
                  )}
                >
                  Satellite
                </button>
              </div>
              {render3DMode === 'columns' && (
                <div>
                  <div className="flex justify-between text-[12px] mb-1 tnum">
                    <span className="text-ink-muted">Water height scale</span>
                    <strong className="text-ink">{waterScale}&times;</strong>
                  </div>
                  <input
                    type="range"
                    min={50}
                    max={500}
                    step={25}
                    value={waterScale}
                    onChange={e => setWaterScale(Number(e.target.value))}
                    className="w-full h-1.5 cursor-pointer"
                    style={{ accentColor: '#216583' }}
                  />
                </div>
              )}
              <div>
                <div className="flex justify-between text-[12px] mb-1 tnum">
                  <span className="text-ink-muted">Terrain exaggeration</span>
                  <strong className="text-ink">{exaggeration.toFixed(1)}&times;</strong>
                </div>
                <input
                  type="range"
                  min={1}
                  max={6}
                  step={0.5}
                  value={exaggeration}
                  onChange={e => setExaggeration(Number(e.target.value))}
                  className="w-full h-1.5 cursor-pointer"
                  style={{ accentColor: '#1B4332' }}
                />
              </div>
              <div>
                <div className="flex justify-between text-[12px] mb-1 tnum">
                  <span className="text-ink-muted">Camera tilt</span>
                  <strong className="text-ink">{pitch}&deg;</strong>
                </div>
                <input
                  type="range"
                  min={0}
                  max={75}
                  step={5}
                  value={pitch}
                  onChange={e => setPitch(Number(e.target.value))}
                  className="w-full h-1.5 cursor-pointer"
                  style={{ accentColor: '#1B4332' }}
                />
              </div>
              <div className="flex items-center justify-between text-[12px]">
                <label className="flex items-center gap-2 cursor-pointer text-[#35443C]">
                  <input
                    type="checkbox"
                    checked={showScored}
                    onChange={e => setShowScored(e.target.checked)}
                  />
                  <span>Scored depth (&gt;10 cm)</span>
                </label>
                <button
                  type="button"
                  onClick={() => {
                    if (mapRef.current && meta) applyMetaToMap(mapRef.current, meta)
                  }}
                  className="text-river hover:underline font-medium"
                >
                  Reset view
                </button>
              </div>
            </div>
          </div>

          <div className="sheet px-[18px] py-3.5 text-[12px] text-ink-muted leading-relaxed">
            <div>
              Playback speed:{' '}
              <select
                value={speed}
                onChange={e => setSpeed(Number(e.target.value))}
                className="bg-paper border border-line rounded-[6px] px-1.5 py-0.5 text-ink font-medium tnum"
              >
                {[1, 2, 3, 4, 5, 6].map(s => (
                  <option key={s} value={s}>
                    {s} h/s
                  </option>
                ))}
              </select>
            </div>
            {matchInfo && (
              <div className="mt-2 p-2 rounded-[7px] bg-paper border border-line-soft text-[#35443C]">
                Student <strong>{Math.round(matchInfo.student)} km&sup2;</strong> vs HEC-RAS{' '}
                <strong>{Math.round(matchInfo.teacher)} km&sup2;</strong> ({Math.round(matchInfo.found * 100)}% overlap; HEC-RAS {matchInfo.hecSec} s).
              </div>
            )}
            {warning.length > 0 && (
              <div className="mt-2 p-2 rounded-[7px] bg-[#FEF3DC] border border-[#EED3A1] text-[#7D4E09]">
                {warning.join(' ')}
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Bottom stats bar matching 2D view */}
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
