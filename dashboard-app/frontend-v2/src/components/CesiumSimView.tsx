import { useEffect, useRef, useState } from 'react'
import * as Cesium from 'cesium'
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
  district?: string
  onStatusChange?: (text: string, tone: 'ok' | 'warn' | 'err') => void
  /** storm chosen by the assistant; played when it belongs to the loaded area */
  scenario?: SimScenario | null
  /** place to fly to (from the worst-hit list) */
  focus?: MapFocus | null
}

type WaterStyle = 'realistic' | 'hazard' | 'depth'

const DEPTH_ENC_M = 6.0
const STANDING_M = 0.05
const WET_DRAW_M = 0.10
const CIRCLE_DISTRICT: Record<string, string> = { sivasagar: 'Sivasagar', nagaon: 'Nagaon', marigaon: 'Marigaon', karimganj: 'Sribhumi' }
const FAR_POOL = 6 // zoomed out, 6 x 6 pixels (about 180 m) are drawn as one, wet if any of them is
const FAR_ALT_M = 24000
const MAX_MESH_VERTS = 14000
const PCOUNT = 450
const PAGE = 90
const TRAIL_LEN = 6
const BLD_MAX_CAM_ALT_M = 18000
const ION_TOKEN = (import.meta.env.VITE_CESIUM_ION_TOKEN as string | undefined)?.trim() || ''

function mercToLonLat(x: number, y: number): [number, number] {
  const R = 6378137
  const lon = (x / R) * (180 / Math.PI)
  const lat = (2 * Math.atan(Math.exp(y / R)) - Math.PI / 2) * (180 / Math.PI)
  return [lon, lat]
}

function lonLatToMerc(lon: number, lat: number): [number, number] {
  const R = 6378137
  const x = (lon * Math.PI) / 180 * R
  const y = Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) * R
  return [x, y]
}

// Exact Hatton Cesium water shader (two-phase flow-map advected ripples,
// turbid floodwater colour, shoreline/fast-flow foam, specular sun glint)
// scaled by physical basin dimensions so ripples stay ~55 m wide.
const WATER_SRC = `
float hash21(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float vnoise(vec2 p) {
  vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
    mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}
float rippleH(vec2 st, vec2 dir, float tt, vec2 rScale) {
  vec2 base = st * rScale;
  float ph0 = fract(tt), ph1 = fract(tt + 0.5), w0 = 1.0 - abs(1.0 - 2.0 * ph0);
  vec2 a = base - dir * ph0 * 1.6, b = base - dir * ph1 * 1.6 + vec2(17.3, 9.1);
  float ha = vnoise(a) + 0.5 * vnoise(a * 2.3), hb = vnoise(b) + 0.5 * vnoise(b * 2.3);
  return mix(hb, ha, w0);
}
czm_material czm_getMaterial(czm_materialInput mi) {
  czm_material m = czm_getDefaultMaterial(mi);
  vec2 st = mi.st, px = texel;
  vec3 s = texture(image, st).rgb * 0.36
         + (texture(image, st + vec2(px.x, 0.0)).rgb + texture(image, st - vec2(px.x, 0.0)).rgb
          + texture(image, st + vec2(0.0, px.y)).rgb + texture(image, st - vec2(0.0, px.y)).rgb) * 0.16;
  float d = s.r * 6.0;
  float edge = smoothstep(0.02, 0.09, d); // pixels below 10 cm are already 0 in the picture; this only softens the outline
  if (edge < 0.01) { m.alpha = 0.0; return m; }
  vec2 v = vec2((s.g - 0.5) * 16.0, (s.b - 0.5) * 16.0);
  float spd = length(v);
  vec2 dir = spd > 0.05 ? v / spd : vec2(0.0);
  float tt = time * mix(0.05, 0.22, clamp(spd / 3.0, 0.0, 1.0));
  float H0 = rippleH(st, dir, tt, rippleScale);
  vec2 eps = 1.0 / rippleScale;
  float Hx = rippleH(st + vec2(eps.x, 0.0), dir, tt, rippleScale);
  float Hy = rippleH(st + vec2(0.0, eps.y), dir, tt, rippleScale);
  float amp = mix(0.25, 1.1, clamp(spd / 2.5, 0.0, 1.0)) * 22.0;
  vec3 n = normalize(vec3(-(Hx - H0) * amp, -(Hy - H0) * amp, 1.0));
  m.normal = normalize(mi.tangentToEyeMatrix * n);

  if (colorMode < 0.5) {
    float k = smoothstep(0.10, 2.5, d);
    vec3 col = mix(vec3(0.20, 0.47, 0.60), vec3(0.05, 0.21, 0.46), k);
    col *= 0.93 + 0.14 * H0;
    float foamN = vnoise(st * (rippleScale * 1.85) - dir * time * 0.25);
    float shore = 1.0 - smoothstep(0.05, 0.12, d);
    float fast = smoothstep(2.0, 4.5, spd);
    float foam = clamp(shore * 0.5 + fast * 0.7, 0.0, 1.0) * smoothstep(0.62, 0.85, foamN);
    m.diffuse = mix(col, vec3(0.85, 0.86, 0.84), foam * 0.75);
    m.emission = m.diffuse * 0.45;
    m.specular = 0.9;
    m.shininess = 110.0;
    m.alpha = edge * mix(0.80, 0.94, k);
    m.alpha = mix(m.alpha, 0.98, foam * edge);
  } else if (colorMode < 1.5) {
    float hr = d * (spd + 0.5) + (d <= 0.25 ? 0.5 : 1.0);
    vec3 col;
    if (hr < 0.75) col = vec3(0.22, 0.62, 0.40);
    else if (hr < 1.25) col = vec3(0.88, 0.74, 0.26);
    else if (hr < 2.0) col = vec3(0.88, 0.48, 0.18);
    else col = vec3(0.72, 0.13, 0.16);
    col *= 0.94 + 0.12 * H0;
    m.diffuse = col;
    m.emission = col * 0.42;
    m.specular = 0.85;
    m.shininess = 90.0;
    m.alpha = edge * 0.84;
  } else {
    vec3 col;
    if (d < 0.5) col = vec3(0.17, 0.51, 0.69);
    else if (d < 1.0) col = vec3(0.10, 0.34, 0.52);
    else col = vec3(0.25, 0.13, 0.50);
    col *= 0.94 + 0.12 * H0;
    m.diffuse = col;
    m.emission = col * 0.42;
    m.specular = 0.85;
    m.shininess = 90.0;
    m.alpha = edge * 0.88;
  }
  return m;
}
`

type GoogleBldData = {
  lon0: number
  lat0: number
  q: number
  b: number[][]
}

type BldCacheEntry = {
  osmLL: Float32Array
  gobData: GoogleBldData | null
  gobLL: Float32Array
}

type OsmContentWithImp = Cesium.Cesium3DTileContent & {
  _impLonLat?: Float32Array
  _impCells?: Int32Array
  _impCls?: Int8Array
}

const IMPACT_COL = ['#ffe14d', '#ff9a1f', '#f0401f', '#8a0f1e'].map(c => Cesium.Color.fromCssColorString(c))
const DRY_COL = Cesium.Color.WHITE
const GOB_CHUNK = 500

/** Area centroid of a lon/lat ring */
function ringCentre(ring: number[][]): [number, number] {
  let a = 0, x = 0, y = 0
  const [ox, oy] = ring[0]
  for (let i = 0; i < ring.length - 1; i++) {
    const x0 = ring[i][0] - ox, y0 = ring[i][1] - oy, x1 = ring[i + 1][0] - ox, y1 = ring[i + 1][1] - oy
    const k = x0 * y1 - x1 * y0
    a += k
    x += (x0 + x1) * k
    y += (y0 + y1) * k
  }
  return a ? [ox + x / (3 * a), oy + y / (3 * a)] : [ox, oy]
}

function rankBadge(n: number): HTMLCanvasElement {
  const cv = document.createElement('canvas')
  cv.width = cv.height = 52
  const g = cv.getContext('2d')
  if (g) {
    g.beginPath()
    g.arc(26, 26, 23, 0, Math.PI * 2)
    g.fillStyle = '#B8222A'
    g.fill()
    g.lineWidth = 4
    g.strokeStyle = '#fff'
    g.stroke()
    g.fillStyle = '#fff'
    g.font = 'bold 28px "Source Sans 3", sans-serif'
    g.textAlign = 'center'
    g.textBaseline = 'middle'
    g.fillText(String(n), 26, 28)
  }
  return cv
}

const depthClass = (d: number) => (d < 0.1 ? 0 : d < 0.5 ? 1 : d < 1 ? 2 : d < 2 ? 3 : 4)
const clsColour = (q: number) => (q ? IMPACT_COL[q - 1] : DRY_COL)

/** About 30 m grid of the shown district (server /api/fine), regular in lon/lat like the ground rectangle it is drawn on */
type FineGrid = {
  key: string
  west: number
  north: number
  step: number
  nx: number
  ny: number
  cell: Uint16Array // mesh cell, 65535 = outside the district or the model area
  z: Uint16Array // terrain height in cm
  depth: Uint16Array // water depth in mm at the shown hour
  coarseR: Int32Array // row / column of the 250 m grid (used by the flow lines) for each row / column here
  coarseC: Int32Array
}

function fineIdxAtLonLat(lon: number, lat: number, F: FineGrid | null): number {
  if (!F || !Number.isFinite(lon) || !Number.isFinite(lat)) return -1
  const c = Math.floor((lon - F.west) / F.step)
  const r = Math.floor((F.north - lat) / F.step)
  if (c < 0 || c >= F.nx || r < 0 || r >= F.ny) return -1
  const i = r * F.nx + c
  return F.cell[i] === 65535 ? -1 : i
}

const TOWN_COORDS: Record<string, [number, number]> = {
  morigaon: [92.345, 26.25],
  nagaon: [92.69, 26.348],
  sivasagar: [94.635, 26.985],
  karimganj: [92.36, 24.868],
}

type Particle = {
  c: number
  r: number
  age: number
  avx: number
  avy: number
  trail: Cesium.Cartesian3[]
}

export default function CesiumSimView({ region, district, onStatusChange, scenario, focus }: Props) {
  const containerRef = useRef<HTMLDivElement>(null)
  const flowCanvasRef = useRef<HTMLCanvasElement>(null)
  const viewerRef = useRef<Cesium.Viewer | null>(null)
  const terrainReadyRef = useRef<Promise<boolean> | null>(null)
  const floodPrimRef = useRef<Cesium.GroundPrimitive | null>(null)
  const floodMatRef = useRef<Cesium.Material | null>(null)
  const surfPrimRef = useRef<Cesium.Primitive | null>(null)
  const surfMatRef = useRef<Cesium.Material | null>(null)
  const osmTilesRef = useRef<Cesium.Cesium3DTileset | null>(null)
  const loadedOsmContentsRef = useRef<Set<OsmContentWithImp>>(new Set())
  const gobPrimsRef = useRef<Cesium.Primitive[]>([])
  const gobPrimCacheRef = useRef<Map<string, Cesium.Primitive[]>>(new Map())
  const gobBuildingRegionRef = useRef<string | null>(null)
  const gobCellsRef = useRef<Int32Array>(new Int32Array(0))
  const gobClsRef = useRef<Int8Array>(new Int8Array(0))
  const osmCellsRef = useRef<Int32Array>(new Int32Array(0))
  const bldCacheRef = useRef<Map<string, BldCacheEntry>>(new Map())
  const vectorEntitiesRef = useRef<Cesium.Entity[]>([])
  const meshAbortRef = useRef(0)
  const regionRef = useRef(region)
  regionRef.current = region
  const scenarioRef = useRef(scenario)
  scenarioRef.current = scenario
  const fineKeyRef = useRef('')
  const districtRef = useRef(district)
  districtRef.current = district
  const metaLoadRef = useRef(-1) // the load whose metadata is in simRef; steps are skipped until it equals the current load

  const [meta, setMeta] = useState<SimMeta | null>(null)
  const [loading, setLoading] = useState(true)
  const [terrainNote, setTerrainNote] = useState<string | null>(null)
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
  const [waterStyle, setWaterStyle] = useState<WaterStyle>('realistic')
  const [basemap, setBasemap] = useState<'satellite' | 'osm'>('satellite')
  const [exaggeration, setExaggeration] = useState(2.5)
  const [waterBoost, setWaterBoost] = useState(4)
  const [showParticles, setShowParticles] = useState(true)
  const [showBuildings, setShowBuildings] = useState(true)
  const [far, setFar] = useState(false)
  const [viewerReady, setViewerReady] = useState(false)
  const [bldLoading, setBldLoading] = useState(false)
  const [bldImpact, setBldImpact] = useState({ total: 0, all: 0, c1: 0, c2: 0, c3: 0, c4: 0, googleN: 0 })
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
    fine: null as FineGrid | null,
    farCvs: [document.createElement('canvas'), document.createElement('canvas')] as [HTMLCanvasElement, HTMLCanvasElement],
    farImg: null as ImageData | null,
    far: false,
    floodCvs: [document.createElement('canvas'), document.createElement('canvas')] as [HTMLCanvasElement, HTMLCanvasElement],
    floodIdx: 0,
    floodImg: null as ImageData | null,
    depthGrid: null as Float32Array | null,
    vxGrid: null as Float32Array | null,
    vyGrid: null as Float32Array | null,
    wetList: [] as number[],
    // Terrain-sampled height grid aligned to mesh (nx2 x ny2 via bilinear lookup)
    meshH: null as Float32Array | null,
    meshW: 0,
    meshHt: 0,
    surfReady: false,
    reply: null as { student: ParsedStep; teacher: ParsedStep | null; stored: number; storedTeacher: number; hour: number } | null,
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
    waterStyle: 'realistic' as WaterStyle,
    waterBoost: 4,
    showParticles: true,
    showBuildings: true,
    lastHour: 0,
    particles: Array.from({ length: PCOUNT }, () => ({
      c: 0,
      r: 0,
      age: Math.floor(Math.random() * PAGE),
      avx: 0,
      avy: 0,
      trail: [],
    })) as Particle[],
    lastCamSig: 0,
    animTime: 0,
  })

  const styleToNum = (s: WaterStyle) => (s === 'realistic' ? 0.0 : s === 'hazard' ? 1.0 : 2.0)

  const clearParticles = () => {
    for (const p of simRef.current.particles) {
      p.trail.length = 0
      p.avx = 0
      p.avy = 0
    }
    const cv = flowCanvasRef.current
    const ctx = cv?.getContext('2d')
    if (cv && ctx) ctx.clearRect(0, 0, cv.width, cv.height)
  }

  const terrainElevAt = (c: number, r: number): number => {
    const st = simRef.current
    const M = st.meta
    if (!M) return 0
    if (st.meshH && st.meshW > 1 && st.meshHt > 1) {
      const fx = Math.max(0, Math.min(st.meshW - 1.001, (c / Math.max(1, M.nx2 - 1)) * (st.meshW - 1)))
      const fy = Math.max(0, Math.min(st.meshHt - 1.001, (r / Math.max(1, M.ny2 - 1)) * (st.meshHt - 1)))
      const c0 = fx | 0
      const r0 = fy | 0
      const tx = fx - c0
      const ty = fy - r0
      const a = st.meshH[r0 * st.meshW + c0]
      const b = st.meshH[r0 * st.meshW + c0 + 1]
      const d = st.meshH[(r0 + 1) * st.meshW + c0]
      const e = st.meshH[(r0 + 1) * st.meshW + c0 + 1]
      return (a * (1 - tx) + b * tx) * (1 - ty) + (d * (1 - tx) + e * tx) * ty
    }
    if (st.idx2 && st.w2) {
      const cc = Math.max(0, Math.min(M.nx2 - 1, Math.round(c)))
      const rr = Math.max(0, Math.min(M.ny2 - 1, Math.round(r)))
      const k = (rr * M.nx2 + cc) * 3
      const a = st.idx2[k]
      if (a >= 0) {
        return M.zmin[a] * st.w2[k] + M.zmin[st.idx2[k + 1]] * st.w2[k + 1] + M.zmin[st.idx2[k + 2]] * st.w2[k + 2]
      }
    }
    return 0
  }

  const respawnParticle = (p: Particle) => {
    const st = simRef.current
    const M = st.meta
    if (!M) return
    if (st.wetList.length > 0) {
      const idx = st.wetList[(Math.random() * st.wetList.length) | 0]
      p.c = (idx % M.nx2) + Math.random() - 0.5
      p.r = ((idx / M.nx2) | 0) + Math.random() - 0.5
    } else {
      p.c = Math.random() * (M.nx2 - 1)
      p.r = Math.random() * (M.ny2 - 1)
    }
    p.age = 0
    p.avx = 0
    p.avy = 0
    p.trail.length = 0
  }

  const stepParticles = () => {
    const st = simRef.current
    const M = st.meta
    const dGrid = st.depthGrid
    const vxGrid = st.vxGrid
    const vyGrid = st.vyGrid
    if (!M || !dGrid || !vxGrid || !vyGrid || !st.showParticles || st.wetList.length === 0) return
    const [x0, y1, res] = M.merc
    for (const p of st.particles) {
      p.age++
      const c0 = Math.max(0, Math.min(M.nx2 - 2, p.c | 0))
      const r0 = Math.max(0, Math.min(M.ny2 - 2, p.r | 0))
      const tx = p.c - c0
      const ty = p.r - r0
      let bvx = 0, bvy = 0, bdep = 0, bw = 0
      for (let k = 0; k < 4; k++) {
        const r2 = r0 + (k >> 1)
        const c2 = c0 + (k & 1)
        const w = ((k & 1) ? tx : 1 - tx) * ((k >> 1) ? ty : 1 - ty)
        const idx = r2 * M.nx2 + c2
        const dd = dGrid[idx]
        if (dd > 0) {
          bvx += w * vxGrid[idx]
          bvy += w * vyGrid[idx]
          bdep += w * dd
          bw += w
        }
      }
      if (bw > 0.05 && bdep > STANDING_M && p.age < PAGE) {
        p.avx = p.avx * 0.72 + (bvx / bw) * 0.28
        p.avy = p.avy * 0.72 + (bvy / bw) * 0.28
        const spd = Math.min(Math.hypot(p.avx, p.avy), 8.0)
        if (spd > 0.02) {
          const stepCells = 0.28 / spd
          p.c += p.avx * stepCells
          p.r -= p.avy * stepCells // row increases southward
          if (p.c < 0 || p.c >= M.nx2 - 1 || p.r < 0 || p.r >= M.ny2 - 1) {
            p.age = PAGE
          } else {
            const [lon, lat] = mercToLonLat(x0 + (p.c + 0.5) * res, y1 - (p.r + 0.5) * res)
            const h = terrainElevAt(p.c, p.r) + bdep * st.waterBoost + 5
            p.trail.push(Cesium.Cartesian3.fromDegrees(lon, lat, h))
            if (p.trail.length > TRAIL_LEN) p.trail.shift()
          }
        }
      }
      const ci = Math.max(0, Math.min(M.nx2 - 1, Math.round(p.c)))
      const ri = Math.max(0, Math.min(M.ny2 - 1, Math.round(p.r)))
      if (p.age >= PAGE || (bdep <= STANDING_M && p.age > 8) || dGrid[ri * M.nx2 + ci] <= WET_DRAW_M) {
        respawnParticle(p)
      }
    }
  }

  const drawTrails = () => {
    const v = viewerRef.current
    const cv = flowCanvasRef.current
    const ctx = cv?.getContext('2d')
    if (!v || v.isDestroyed() || !cv || !ctx) return
    const fw = cv.width
    const fh = cv.height
    ctx.clearRect(0, 0, fw, fh)
    if (!simRef.current.showParticles || simRef.current.wetList.length === 0) return

    ctx.lineWidth = 1.7
    ctx.lineCap = 'round'
    ctx.lineJoin = 'round'
    const camPos = v.camera.positionWC
    const camDir = v.camera.directionWC
    const tmp = new Cesium.Cartesian3()
    const scr = new Cesium.Cartesian2()

    // Bucket trails by speed colour (5 paths instead of thousands of individual stroke() calls)
    const buckets: [number, number, number, number][][] = [[], [], [], [], []]
    for (const p of simRef.current.particles) {
      const n = p.trail.length
      if (n < 2) continue
      const spd = Math.min(Math.hypot(p.avx, p.avy), 8.0)
      const bi = spd < 0.4 ? 0 : spd < 1.2 ? 1 : spd < 2.5 ? 2 : spd < 4.5 ? 3 : 4
      let prev: [number, number] | null = null
      for (let i = 0; i < n; i++) {
        const w = p.trail[i]
        if (Cesium.Cartesian3.dot(Cesium.Cartesian3.subtract(w, camPos, tmp), camDir) <= 0) {
          prev = null
          continue
        }
        const s = v.scene.cartesianToCanvasCoordinates(w, scr)
        if (!s || s.x < 0 || s.x > fw || s.y < 0 || s.y > fh) {
          prev = null
          continue
        }
        if (prev && Math.abs(s.x - prev[0]) + Math.abs(s.y - prev[1]) < 120) {
          buckets[bi].push([prev[0], prev[1], s.x, s.y])
        }
        prev = [s.x, s.y]
      }
    }

    const bucketColors = [
      'rgba(13, 71, 209, 0.72)',
      'rgba(0, 191, 230, 0.78)',
      'rgba(51, 204, 51, 0.82)',
      'rgba(255, 166, 0, 0.86)',
      'rgba(230, 26, 13, 0.90)',
    ]
    for (let bi = 0; bi < 5; bi++) {
      const segs = buckets[bi]
      if (segs.length === 0) continue
      ctx.strokeStyle = bucketColors[bi]
      ctx.beginPath()
      for (let i = 0; i < segs.length; i++) {
        ctx.moveTo(segs[i][0], segs[i][1])
        ctx.lineTo(segs[i][2], segs[i][3])
      }
      ctx.stroke()
    }
  }

  useEffect(() => {
    const st = simRef.current
    st.stormId = stormId
    st.source = source
    st.rainRate = rainRate
    st.speed = speed
    st.playing = playing
    st.waterStyle = waterStyle
    st.waterBoost = waterBoost
    st.showParticles = showParticles
    st.showBuildings = showBuildings
    const cm = styleToNum(waterStyle)
    if (floodMatRef.current) floodMatRef.current.uniforms.colorMode = cm
    if (surfMatRef.current) {
      surfMatRef.current.uniforms.colorMode = cm
      surfMatRef.current.uniforms.waterBoost = waterBoost
    }
    if (!showParticles) clearParticles()
    if (st.reply) paintFloodTexture(false)
  }, [stormId, source, rainRate, speed, playing, waterStyle, waterBoost, showParticles])

  useEffect(() => {
    const v = viewerRef.current
    if (!v || v.isDestroyed()) return
    v.scene.verticalExaggeration = exaggeration
  }, [exaggeration])

  useEffect(() => {
    const v = viewerRef.current
    if (!v || v.isDestroyed()) return
    const layers = v.imageryLayers
    if (layers.length === 0) return
    const base = layers.get(0)
    if (base) layers.remove(base, true)
    const provider =
      basemap === 'osm'
        ? new Cesium.UrlTemplateImageryProvider({
            url: 'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
            maximumLevel: 18,
            credit: 'OpenStreetMap contributors',
          })
        : new Cesium.UrlTemplateImageryProvider({
            url: 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
            maximumLevel: 17,
            credit: 'Esri World Imagery',
          })
    layers.addImageryProvider(provider, 0)
  }, [basemap])

  // Toggle optional Cesium OSM 3D Buildings + Google Open Buildings gap-fill
  useEffect(() => {
    const v = viewerRef.current
    if (!viewerReady || !v || v.isDestroyed()) return
    const camAlt = v.camera.positionCartographic?.height ?? 50000
    const showNear = showBuildings && camAlt < BLD_MAX_CAM_ALT_M
    for (const p of gobPrimsRef.current) p.show = showNear
    if (!showBuildings) {
      if (osmTilesRef.current) osmTilesRef.current.show = false
      return
    }
    if (osmTilesRef.current) {
      osmTilesRef.current.show = true
      return
    }
    if (!ION_TOKEN) return
    let cancelled = false
    setBldLoading(true)
    Cesium.createOsmBuildingsAsync()
      .then(tileset => {
        if (cancelled || v.isDestroyed()) return
        tileset.maximumScreenSpaceError = 12
        tileset.tileLoad.addEventListener((tile: Cesium.Cesium3DTile) => {
          const c = tile.content as OsmContentWithImp
          if (!c) return
          const n = c.featuresLength
          const lonLat = new Float32Array(n * 2)
          const cells = new Int32Array(n)
          const cls = new Int8Array(n)
          for (let k = 0; k < n; k++) {
            const f = c.getFeature(k)
            const lon = Number(f.getProperty('cesium#longitude'))
            const lat = Number(f.getProperty('cesium#latitude'))
            lonLat[k * 2] = lon
            lonLat[k * 2 + 1] = lat
            cells[k] = fineIdxAtLonLat(lon, lat, simRef.current.fine)
          }
          c._impLonLat = lonLat
          c._impCells = cells
          c._impCls = cls
          loadedOsmContentsRef.current.add(c)
          const dGrid = simRef.current.fine?.depth
          if (dGrid) {
            for (let k = 0; k < n; k++) {
              const cell = cells[k]
              const q = cell >= 0 ? depthClass(dGrid[cell] / 1000) : 0
              if (q !== cls[k]) {
                c.getFeature(k).color = clsColour(q)
                cls[k] = q
              }
            }
          }
        })
        tileset.tileUnload.addEventListener((tile: Cesium.Cesium3DTile) => {
          if (tile.content) loadedOsmContentsRef.current.delete(tile.content as OsmContentWithImp)
        })
        osmTilesRef.current = tileset
        tileset.show = showBuildings
        v.scene.primitives.add(tileset)
      })
      .catch(() => {})
      .finally(() => {
        if (!cancelled) setBldLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [showBuildings, viewerReady])

  // Init CesiumJS Viewer once
  useEffect(() => {
    if (!containerRef.current || viewerRef.current) return
    if (ION_TOKEN) Cesium.Ion.defaultAccessToken = ION_TOKEN

    const v = new Cesium.Viewer(containerRef.current, {
      animation: false,
      timeline: false,
      baseLayerPicker: false,
      geocoder: false,
      homeButton: false,
      sceneModePicker: true,
      navigationHelpButton: false,
      fullscreenButton: false,
      infoBox: false,
      selectionIndicator: false,
      useBrowserRecommendedResolution: true,
      baseLayer: new Cesium.ImageryLayer(
        new Cesium.UrlTemplateImageryProvider({
          url: 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
          maximumLevel: 17,
          credit: 'Esri World Imagery',
        }),
      ),
    })

    v.scene.verticalExaggeration = exaggeration
    v.scene.globe.depthTestAgainstTerrain = true
    v.scene.globe.enableLighting = false
    if (v.scene.skyAtmosphere) v.scene.skyAtmosphere.show = true
    v.camera.setView({
      destination: Cesium.Cartesian3.fromDegrees(92.9, 25.4, 220000),
      orientation: { heading: 0, pitch: Cesium.Math.toRadians(-35), roll: 0 },
    })

    if (ION_TOKEN) {
      terrainReadyRef.current = Cesium.createWorldTerrainAsync({ requestVertexNormals: true })
        .then(terrain => {
          if (!v.isDestroyed()) v.terrainProvider = terrain
          return true
        })
        .catch(() => false)
    } else {
      terrainReadyRef.current = Promise.resolve(false)
    }

    const onPostRender = () => {
      const st = simRef.current
      const m = v.camera.viewMatrix
      let s = 0
      for (let i = 0; i < 16; i++) s += m[i] * (i + 1)
      if (s !== st.lastCamSig) {
        st.lastCamSig = s
        const alt = v.camera.positionCartographic?.height ?? 50000
        const showNear = st.showBuildings && alt < BLD_MAX_CAM_ALT_M
        if (alt > FAR_ALT_M !== st.far) {
          st.far = alt > FAR_ALT_M
          setFar(st.far)
          showWaterPicture()
        }
        for (const p of gobPrimsRef.current) {
          if (p.show !== showNear) p.show = showNear
        }
        if (showNear && st.meta && gobPrimsRef.current.length === 0 && gobBuildingRegionRef.current !== st.meta.region) {
          void ensureGobPrimsBuilt(v, st.meta, meshAbortRef.current)
        }
        if (st.showParticles && st.wetList.length > 0) drawTrails()
      }
    }
    v.scene.postRender.addEventListener(onPostRender)

    const ro = new ResizeObserver(() => {
      const cv = flowCanvasRef.current
      const box = containerRef.current
      if (cv && box) {
        cv.width = box.clientWidth
        cv.height = box.clientHeight
      }
    })
    ro.observe(containerRef.current)

    viewerRef.current = v
    setViewerReady(true)

    return () => {
      ro.disconnect()
      v.scene.postRender.removeEventListener(onPostRender)
      meshAbortRef.current++
      floodPrimRef.current = null
      floodMatRef.current = null
      surfPrimRef.current = null
      surfMatRef.current = null
      osmTilesRef.current = null
      loadedOsmContentsRef.current.clear()
      gobPrimsRef.current = []
      gobPrimCacheRef.current.clear()
      gobBuildingRegionRef.current = null
      vectorEntitiesRef.current = []
      if (!v.isDestroyed()) v.destroy()
      viewerRef.current = null
    }
  }, [])

  const flyToMeta = (v: Cesium.Viewer, M: SimMeta, districtName?: string) => {
    let pts: [number, number][] = []
    if (districtName && M.districts?.length) {
      const target = districtName.toLowerCase().replace('morigaon', 'marigaon')
      for (const d of M.districts) {
        if (d.name.toLowerCase() === target) pts.push(...d.line)
      }
    }
    if (pts.length === 0) pts = M.outline
    // loop, not Math.min(...pts): basin outlines have up to 184k points, which overflows the call stack
    let minLon = Infinity, maxLon = -Infinity, minLat = Infinity, maxLat = -Infinity
    for (const [lat, lon] of pts) {
      if (lon < minLon) minLon = lon
      if (lon > maxLon) maxLon = lon
      if (lat < minLat) minLat = lat
      if (lat > maxLat) maxLat = lat
    }
    const midLon = (minLon + maxLon) / 2
    const spanDeg = Math.max(0.25, Math.max(maxLon - minLon, maxLat - minLat))
    const distKm = Math.max(25, spanDeg * 110 * 1.1)
    v.camera.flyTo({
      destination: Cesium.Cartesian3.fromDegrees(midLon, minLat - spanDeg * 0.58, distKm * 600),
      orientation: {
        heading: Cesium.Math.toRadians(0),
        pitch: Cesium.Math.toRadians(-32),
        roll: 0,
      },
      duration: 1.1,
    })
  }

  const flyToTown = (v: Cesium.Viewer, reg: string, districtName?: string) => {
    const key = (districtName || reg).toLowerCase()
    const [lon, lat] = TOWN_COORDS[key] ?? TOWN_COORDS[reg] ?? [92.69, 26.348]
    v.camera.flyTo({
      destination: Cesium.Cartesian3.fromDegrees(lon, lat - 0.022, 1900),
      orientation: {
        heading: Cesium.Math.toRadians(0),
        pitch: Cesium.Math.toRadians(-32),
        roll: 0,
      },
      duration: 1.2,
    })
  }

  const drawVectors = (v: Cesium.Viewer, M: SimMeta, districtName?: string) => {
    for (const e of vectorEntitiesRef.current) v.entities.remove(e)
    vectorEntitiesRef.current = []

    const target = (districtName || '').toLowerCase().replace('morigaon', 'marigaon')
    const hasMatch = Boolean(target && M.districts.some(d => d.name.toLowerCase() === target))

    if (!hasMatch) {
      const outlinePos = M.outline.flatMap(([lat, lon]) => [lon, lat])
      vectorEntitiesRef.current.push(
        v.entities.add({
          polyline: {
            positions: Cesium.Cartesian3.fromDegreesArray(outlinePos),
            width: 2.5,
            material: Cesium.Color.fromCssColorString('#1B4332').withAlpha(0.95),
            clampToGround: true,
          },
        }),
      )
    }

    for (const d of M.districts) {
      const isSelected = hasMatch && d.name.toLowerCase() === target
      if (hasMatch && !isSelected) continue
      const pos = d.line.flatMap(([lat, lon]) => [lon, lat])
      vectorEntitiesRef.current.push(
        v.entities.add({
          polyline: {
            positions: Cesium.Cartesian3.fromDegreesArray(pos),
            width: isSelected ? 2.5 : 1.8,
            material: new Cesium.PolylineDashMaterialProperty({
              color: Cesium.Color.fromCssColorString('#F4F1E8').withAlpha(0.95),
              dashLength: 10,
            }),
            clampToGround: true,
          },
        }),
      )
    }
  }

  const parseStep = (buf: ArrayBuffer, offset: number, n: number): ParsedStep => ({
    depth: new Uint16Array(buf, offset, n),
    h: new Uint16Array(buf, offset + 2 * n, n),
    vx: new Int16Array(buf, offset + 4 * n, n),
    vy: new Int16Array(buf, offset + 6 * n, n),
  })

  /** Get the 30 m grid of a district and size the water picture for it. False if the district changed meanwhile. */
  const loadFine = async (M: SimMeta, districtName = '') => {
    const target = districtName.toLowerCase().replace('morigaon', 'marigaon')
    const name = (M.districts.find(d => d.name.toLowerCase() === target) ?? M.districts[0]).name
    const key = `${M.region}/${name}`
    fineKeyRef.current = key
    const st = simRef.current
    if (st.fine?.key === key) return true
    const post = (url: string, b: object) => fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b) })
    let res = await post('/sim/api/fine', { region: M.region, district: name })
    if (res.status === 409 && M.region === regionRef.current) {
      await post('/sim/api/region', { region: M.region })
      res = await post('/sim/api/fine', { region: M.region, district: name })
    }
    if (!res.ok) throw new Error(`terrain grid: HTTP ${res.status}`)
    const g = JSON.parse(res.headers.get('X-Grid') ?? '{}') as { west: number; north: number; step: number; nx: number; ny: number }
    const buf = await res.arrayBuffer()
    if (fineKeyRef.current !== key) return false
    const n = g.nx * g.ny
    const [x0, y1, mres] = M.merc
    const clamp = (v: number, hi: number) => Math.max(0, Math.min(hi, Math.floor(v)))
    st.fine = {
      ...g,
      key,
      cell: new Uint16Array(buf, 0, n),
      z: new Uint16Array(buf, n * 2, n),
      depth: new Uint16Array(n),
      coarseC: Int32Array.from({ length: g.nx }, (_, c) => clamp((lonLatToMerc(g.west + (c + 0.5) * g.step, g.north)[0] - x0) / mres, M.nx2 - 1)),
      coarseR: Int32Array.from({ length: g.ny }, (_, r) => clamp((y1 - lonLatToMerc(g.west, g.north - (r + 0.5) * g.step)[1]) / mres, M.ny2 - 1)),
    }
    for (const cv of st.floodCvs) {
      cv.width = g.nx
      cv.height = g.ny
    }
    st.floodImg = st.floodCvs[0].getContext('2d')?.createImageData(g.nx, g.ny) ?? null
    for (const cv of st.farCvs) {
      cv.width = Math.ceil(g.nx / FAR_POOL)
      cv.height = Math.ceil(g.ny / FAR_POOL)
    }
    st.farImg = st.farCvs[0].getContext('2d')?.createImageData(st.farCvs[0].width, st.farCvs[0].height) ?? null
    return true
  }

  const ensureGroundPrim = (v: Cesium.Viewer) => {
    if (floodPrimRef.current) {
      try {
        v.scene.groundPrimitives.remove(floodPrimRef.current)
      } catch {}
      floodPrimRef.current = null
      floodMatRef.current = null
    }
    const F = simRef.current.fine
    if (!F) return
    const rect = Cesium.Rectangle.fromDegrees(F.west, F.north - F.ny * F.step, F.west + F.nx * F.step, F.north)
    const domH = F.ny * F.step * 111200
    const domW = F.nx * F.step * 111200 * Math.cos((F.north * Math.PI) / 180)
    const mat = new Cesium.Material({
      fabric: {
        type: 'AssamFloodWater',
        uniforms: {
          image: Cesium.Material.DefaultImageId, // the canvas is set below: Cesium caches this fabric and cannot clone a canvas on the next area
          time: 0.0,
          texel: new Cesium.Cartesian2(1 / F.nx, 1 / F.ny),
          rippleScale: new Cesium.Cartesian2(domW / 55.0, domH / 55.0),
          colorMode: styleToNum(simRef.current.waterStyle),
        },
        source: WATER_SRC,
      },
      translucent: true,
    })
    const prim = v.scene.groundPrimitives.add(
      new Cesium.GroundPrimitive({
        geometryInstances: new Cesium.GeometryInstance({
          geometry: new Cesium.RectangleGeometry({
            rectangle: rect,
            vertexFormat: Cesium.EllipsoidSurfaceAppearance.VERTEX_FORMAT,
          }),
        }),
        appearance: new Cesium.EllipsoidSurfaceAppearance({
          aboveGround: false,
          material: mat,
          translucent: true,
        }),
        classificationType: Cesium.ClassificationType.TERRAIN,
        asynchronous: false,
      }),
    ) as Cesium.GroundPrimitive
    floodMatRef.current = mat
    showWaterPicture()
    floodPrimRef.current = prim
  }

  const buildRaisedWaterSurface = async (v: Cesium.Viewer, M: SimMeta, abortId: number) => {
    const st = simRef.current
    if (surfPrimRef.current) {
      try {
        v.scene.primitives.remove(surfPrimRef.current)
      } catch {}
      surfPrimRef.current = null
      surfMatRef.current = null
    }
    st.surfReady = false
    st.meshH = null

    const hasWorldTerrain = terrainReadyRef.current ? await terrainReadyRef.current : false
    if (abortId !== meshAbortRef.current || v.isDestroyed()) return
    if (!hasWorldTerrain) {
      setTerrainNote('Add Cesium ion token to activate 3D terrain mesh')
      return
    }

    const aspect = M.nx2 / Math.max(1, M.ny2)
    const mw = Math.max(40, Math.min(M.nx2, Math.round(Math.sqrt(MAX_MESH_VERTS * aspect))))
    const mh = Math.max(40, Math.min(M.ny2, Math.round(MAX_MESH_VERTS / mw)))
    const [x0, y1, res] = M.merc
    const totalW = M.nx2 * res
    const totalH = M.ny2 * res
    const total = mw * mh

    const cartos: Cesium.Cartographic[] = new Array(total)
    for (let r = 0; r < mh; r++) {
      const my = y1 - (r / (mh - 1)) * totalH
      for (let c = 0; c < mw; c++) {
        const mx = x0 + (c / (mw - 1)) * totalW
        const [lon, lat] = mercToLonLat(mx, my)
        cartos[r * mw + c] = Cesium.Cartographic.fromDegrees(lon, lat)
      }
    }

    let usedCache = false
    try {
      const [cMetaRes, cBinRes] = await Promise.all([
        fetch(`/terrain-cache/${M.region}.json`),
        fetch(`/terrain-cache/${M.region}.bin`),
      ])
      if (cMetaRes.ok && cBinRes.ok) {
        const cMeta = await cMetaRes.json()
        const cBuf = await cBinRes.arrayBuffer()
        if (cMeta?.mw === mw && cMeta?.mh === mh && cBuf.byteLength === total * 4) {
          const cached = new Float32Array(cBuf)
          for (let i = 0; i < total; i++) cartos[i].height = cached[i]
          usedCache = true
        }
      }
    } catch {
      // Cache unavailable; fall back to live sampling below
    }

    if (!usedCache) {
      setTerrainNote('Sampling Cesium World Terrain…')
      const chunkSize = 2500
      for (let i = 0; i < total; i += chunkSize) {
        if (abortId !== meshAbortRef.current || v.isDestroyed()) return
        const chunk = cartos.slice(i, i + chunkSize)
        try {
          await Cesium.sampleTerrainMostDetailed(v.terrainProvider, chunk)
        } catch {
          // Fallback to basin DEM height on failed chunk
          for (let k = 0; k < chunk.length; k++) {
            const gi = i + k
            const r = (gi / mw) | 0
            const c = gi % mw
            const gr = Math.min(M.ny2 - 1, Math.round((r / (mh - 1)) * (M.ny2 - 1)))
            const gc = Math.min(M.nx2 - 1, Math.round((c / (mw - 1)) * (M.nx2 - 1)))
            if (st.idx2 && st.w2) {
              const kk = (gr * M.nx2 + gc) * 3
              const a = st.idx2[kk]
              chunk[k].height =
                a >= 0
                  ? M.zmin[a] * st.w2[kk] + M.zmin[st.idx2[kk + 1]] * st.w2[kk + 1] + M.zmin[st.idx2[kk + 2]] * st.w2[kk + 2]
                  : 0
            } else {
              chunk[k].height = 0
            }
          }
        }
        setTerrainNote(`Sampling 3D terrain… ${Math.min(i + chunkSize, total).toLocaleString()} / ${total.toLocaleString()}`)
      }
    }

    if (abortId !== meshAbortRef.current || v.isDestroyed()) return

    // Keep GroundPrimitive draped pixel-perfectly on Cesium World Terrain (avoids coarse-mesh
    // triangle clipping across wide braided river channels) and store cached terrain heights
    // in st.meshH for 3D flow particles and Google Open Buildings.
    st.meshH = new Float32Array(total)
    for (let i = 0; i < total; i++) {
      st.meshH[i] = Number.isFinite(cartos[i].height) ? cartos[i].height : 0
    }
    st.meshW = mw
    st.meshHt = mh
    st.surfReady = true
    if (floodPrimRef.current) floodPrimRef.current.show = true
    setTerrainNote(`World Terrain active (${mw} × ${mh} cached)`)
  }

  const recolourBuildings = () => {
    const st = simRef.current
    const dGrid = st.fine?.depth
    if (!dGrid) return

    // 1. Recolour loaded Cesium OSM 3D Tiles
    for (const c of loadedOsmContentsRef.current) {
      const cells = c._impCells
      const cls = c._impCls
      if (!cells || !cls) continue
      for (let k = 0; k < cells.length; k++) {
        const cell = cells[k]
        const q = cell >= 0 ? depthClass(dGrid[cell] / 1000) : 0
        if (q !== cls[k]) {
          c.getFeature(k).color = clsColour(q)
          cls[k] = q
        }
      }
    }

    // 2. Recolour Google Open Buildings chunks
    const gCells = gobCellsRef.current
    const gCls = gobClsRef.current
    const prims = gobPrimsRef.current
    for (let k = 0; k < gCells.length; k++) {
      const cell = gCells[k]
      const q = cell >= 0 ? depthClass(dGrid[cell] / 1000) : 0
      if (q === gCls[k]) continue
      const p = prims[(k / GOB_CHUNK) | 0]
      if (!p || !p.ready) continue
      const attrs = p.getGeometryInstanceAttributes(k)
      if (attrs) {
        attrs.color = Cesium.ColorGeometryInstanceAttribute.toValue(clsColour(q))
        gCls[k] = q
      }
    }

    // 3. Impact counts across cached OSM + Google building inventory
    const counts = [0, 0, 0, 0, 0]
    const oCells = osmCellsRef.current
    for (let k = 0; k < oCells.length; k++) {
      const cell = oCells[k]
      if (cell >= 0) counts[depthClass(dGrid[cell] / 1000)]++
    }
    for (let k = 0; k < gCells.length; k++) {
      const cell = gCells[k]
      if (cell >= 0) counts[depthClass(dGrid[cell] / 1000)]++
    }
    const all = counts.reduce((a, b) => a + b, 0) // buildings inside the shown district
    const total = counts[1] + counts[2] + counts[3] + counts[4]
    setBldImpact({ total, all, c1: counts[1], c2: counts[2], c3: counts[3], c4: counts[4], googleN: gCells.length })
  }

  const ensureGobPrimsBuilt = async (v: Cesium.Viewer, M: SimMeta, abortId: number) => {
    if (gobBuildingRegionRef.current === M.region) return
    const cachedPrims = gobPrimCacheRef.current.get(M.region)
    if (cachedPrims) {
      gobPrimsRef.current = cachedPrims
      const alt = v.camera.positionCartographic?.height ?? 50000
      const showNear = simRef.current.showBuildings && alt < BLD_MAX_CAM_ALT_M
      for (const p of cachedPrims) p.show = showNear
      recolourBuildings()
      return
    }
    const entry = bldCacheRef.current.get(M.region)
    const G = entry?.gobData
    if (!G || G.b.length === 0) return

    gobBuildingRegionRef.current = M.region
    const B = G.b
    const [x0, y1, res] = M.merc
    const prims: Cesium.Primitive[] = []
    for (let i0 = 0; i0 < B.length; i0 += GOB_CHUNK) {
      if (abortId !== meshAbortRef.current || v.isDestroyed()) {
        for (const p of prims) {
          try {
            v.scene.primitives.remove(p)
          } catch {}
        }
        if (gobBuildingRegionRef.current === M.region) gobBuildingRegionRef.current = null
        return
      }
      const inst: Cesium.GeometryInstance[] = []
      const end = Math.min(B.length, i0 + GOB_CHUNK)
      for (let k = i0; k < end; k++) {
        const r = B[k]
        const flat: number[] = []
        let sx = 0
        let sy = 0
        const m = (r.length - 2) / 2
        for (let j = 2; j < r.length; j += 2) {
          const lon = G.lon0 + r[j] / G.q
          const lat = G.lat0 + r[j + 1] / G.q
          flat.push(lon, lat)
          sx += lon
          sy += lat
        }
        const [mx, my] = lonLatToMerc(sx / m, sy / m)
        const gc = (mx - x0) / res - 0.5
        const gr = (y1 - my) / res - 0.5
        const g0 = terrainElevAt(gc, gr) * v.scene.verticalExaggeration
        const bh = Math.max(4.0, r[0] > 0 ? r[0] : 0)
        inst.push(
          new Cesium.GeometryInstance({
            id: k,
            geometry: new Cesium.PolygonGeometry({
              polygonHierarchy: new Cesium.PolygonHierarchy(Cesium.Cartesian3.fromDegreesArray(flat)),
              height: g0 - 3.0,
              extrudedHeight: g0 + bh,
              vertexFormat: Cesium.PerInstanceColorAppearance.VERTEX_FORMAT,
            }),
            attributes: {
              color: Cesium.ColorGeometryInstanceAttribute.fromColor(DRY_COL),
            },
          }),
        )
      }
      const p = v.scene.primitives.add(
        new Cesium.Primitive({
          geometryInstances: inst,
          appearance: new Cesium.PerInstanceColorAppearance({ translucent: false }),
          asynchronous: true,
          releaseGeometryInstances: true,
        }),
      ) as Cesium.Primitive
      const alt = v.camera.positionCartographic?.height ?? 50000
      p.show = simRef.current.showBuildings && alt < BLD_MAX_CAM_ALT_M
      prims.push(p)
      await new Promise(res => setTimeout(res, 0))
    }
    if (abortId !== meshAbortRef.current || v.isDestroyed()) {
      for (const p of prims) {
        try {
          v.scene.primitives.remove(p)
        } catch {}
      }
      if (gobBuildingRegionRef.current === M.region) gobBuildingRegionRef.current = null
      return
    }
    gobPrimCacheRef.current.set(M.region, prims)
    gobPrimsRef.current = prims
    gobBuildingRegionRef.current = null
    recolourBuildings()
    // Cesium prepares these shapes in the background and colours cannot be set before that: colour them again once they are ready
    const whenReady = () => {
      if (gobPrimsRef.current !== prims || v.isDestroyed()) return
      if (prims.every(p => p.ready)) recolourBuildings()
      else setTimeout(whenReady, 300)
    }
    whenReady()
  }

  /** Pixel of the 30 m grid under every building; run again when the area, the district or the building list changes */
  const mapBuildings = () => {
    const F = simRef.current.fine
    for (const c of loadedOsmContentsRef.current) {
      const ll = c._impLonLat
      const cells = c._impCells
      const cls = c._impCls
      if (!ll || !cells || !cls) continue
      for (let k = 0; k < cells.length; k++) {
        cells[k] = fineIdxAtLonLat(ll[k * 2], ll[k * 2 + 1], F)
        cls[k] = -1
      }
    }
    const M = simRef.current.meta
    const entry = M && bldCacheRef.current.get(M.region)
    if (!entry) return
    const map = (ll: Float32Array) => Int32Array.from({ length: ll.length / 2 }, (_, k) => fineIdxAtLonLat(ll[k * 2], ll[k * 2 + 1], F))
    osmCellsRef.current = map(entry.osmLL)
    gobCellsRef.current = map(entry.gobLL)
    gobClsRef.current = new Int8Array(entry.gobLL.length / 2).fill(-1)
  }

  const buildRegionBuildings = async (
    v: Cesium.Viewer,
    M: SimMeta,
    abortId: number,
    preFetched?: Promise<[Response | null, Response | null]>,
  ) => {
    for (const p of gobPrimsRef.current) {
      p.show = false
    }
    gobPrimsRef.current = []
    gobCellsRef.current = new Int32Array(0)
    gobClsRef.current = new Int8Array(0)
    osmCellsRef.current = new Int32Array(0)

    mapBuildings()

    let entry = bldCacheRef.current.get(M.region)
    if (!entry) {
      let osmLL = new Float32Array(0)
      let gobData: GoogleBldData | null = null
      let gobLL = new Float32Array(0)
      try {
        const [osmRes, gobRes] = preFetched
          ? await preFetched
          : await Promise.all([
              fetch(`/buildings/${M.region}_osm.json`),
              fetch(`/buildings/${M.region}_google.json`),
            ])
        if (osmRes?.ok) {
          const oj = (await osmRes.json()) as { c?: [number, number][] }
          const arr = oj.c ?? []
          osmLL = new Float32Array(arr.length * 2)
          for (let i = 0; i < arr.length; i++) {
            osmLL[i * 2] = arr[i][0]
            osmLL[i * 2 + 1] = arr[i][1]
          }
        }
        if (gobRes?.ok) {
          gobData = (await gobRes.json()) as GoogleBldData
          const B = gobData.b ?? []
          gobLL = new Float32Array(B.length * 2)
          for (let k = 0; k < B.length; k++) {
            const r = B[k]
            let sx = 0
            let sy = 0
            const m = (r.length - 2) / 2
            for (let j = 2; j < r.length; j += 2) {
              sx += r[j]
              sy += r[j + 1]
            }
            const lon = gobData.lon0 + sx / m / gobData.q
            const lat = gobData.lat0 + sy / m / gobData.q
            gobLL[k * 2] = lon
            gobLL[k * 2 + 1] = lat
          }
        }
      } catch {
        // Static building cache missing for this region
      }
      entry = { osmLL, gobData, gobLL }
      bldCacheRef.current.set(M.region, entry)
    }

    if (abortId !== meshAbortRef.current || v.isDestroyed()) return
    mapBuildings()

    // Reuse cached 3D primitives immediately, or defer building until camera is below BLD_MAX_CAM_ALT_M
    const cachedPrims = gobPrimCacheRef.current.get(M.region)
    const alt = v.camera.positionCartographic?.height ?? 50000
    if (cachedPrims) {
      gobPrimsRef.current = cachedPrims
      const showNear = simRef.current.showBuildings && alt < BLD_MAX_CAM_ALT_M
      for (const p of cachedPrims) p.show = showNear
    } else if (simRef.current.showBuildings && alt < BLD_MAX_CAM_ALT_M) {
      void ensureGobPrimsBuilt(v, M, abortId)
    }

    recolourBuildings()
  }

  /** Hand the picture for the current zoom to the water material */
  const showWaterPicture = () => {
    const st = simRef.current
    const m = floodMatRef.current
    if (!m) return
    const cv = (st.far ? st.farCvs : st.floodCvs)[st.floodIdx]
    m.uniforms.image = cv
    m.uniforms.texel = new Cesium.Cartesian2(1 / cv.width, 1 / cv.height)
  }

  const paintFloodTexture = (empty: boolean) => {
    const st = simRef.current
    const M = st.meta
    const rep = st.reply
    if (!M || !st.fine || !st.floodImg || !st.farImg) return
    st.floodIdx ^= 1
    const cv = st.floodCvs[st.floodIdx]
    const ctx = cv.getContext('2d')
    if (!ctx) return
    const px = st.floodImg.data
    const F = st.fine
    const n2 = M.nx2 * M.ny2
    if (!st.depthGrid || st.depthGrid.length !== n2) {
      st.depthGrid = new Float32Array(n2)
      st.vxGrid = new Float32Array(n2)
      st.vyGrid = new Float32Array(n2)
    }
    const dGrid = st.depthGrid
    const vxGrid = st.vxGrid!
    const vyGrid = st.vyGrid!
    dGrid.fill(0)
    vxGrid.fill(0)
    vyGrid.fill(0)

    const cur = !empty && rep ? (st.source === 'teacher' && rep.teacher ? rep.teacher : rep.student) : null

    // Water depth on each 30 m pixel = water level of its mesh cell minus the terrain there (more than 10 cm counts as flooded, as in the area figure)
    const u32 = new Uint32Array(px.buffer)
    const far32 = new Uint32Array(st.farImg.data.buffer)
    const farW = st.farImg.width
    const DRY = 0xff808000 // little-endian RGBA: depth 0, speed 0 (= 128), opaque
    far32.fill(DRY)
    for (let r = 0, i = 0; r < F.ny; r++) {
      const cr = F.coarseR[r] * M.nx2
      const fr = ((r / FAR_POOL) | 0) * farW
      for (let c = 0; c < F.nx; c++, i++) {
        const a = F.cell[i]
        const raw = cur && a !== 65535 ? cur.depth[a] : 0
        const mm = raw > 0 ? M.zmin[a] * 1000 + raw - F.z[i] * 10 : 0
        if (mm <= WET_DRAW_M * 1000) {
          F.depth[i] = 0
          u32[i] = DRY
          continue
        }
        F.depth[i] = Math.min(65535, mm)
        const vx = cur!.vx[a] / 100
        const vy = cur!.vy[a] / 100
        const R = Math.min(255, (mm / 1000 / DEPTH_ENC_M) * 255) | 0
        const G = Math.max(0, Math.min(255, 128 + (vx / 8) * 127)) | 0
        const B = Math.max(0, Math.min(255, 128 + (vy / 8) * 127)) | 0
        u32[i] = (255 << 24) | (B << 16) | (G << 8) | R
        const q = fr + ((c / FAR_POOL) | 0)
        if (R > (far32[q] & 255)) far32[q] = u32[i]
        const k = cr + F.coarseC[c]
        if (mm / 1000 > dGrid[k]) {
          dGrid[k] = mm / 1000
          vxGrid[k] = vx
          vyGrid[k] = vy
        }
      }
    }
    const wetList: number[] = []
    for (let i = 0; i < n2; i++) if (dGrid[i] > 0) wetList.push(i)

    ctx.putImageData(st.floodImg, 0, 0)
    st.farCvs[st.floodIdx].getContext('2d')?.putImageData(st.farImg, 0, 0)
    st.wetList = wetList

    showWaterPicture()
    recolourBuildings()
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

    paintFloodTexture(false)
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
    if (metaLoadRef.current === meshAbortRef.current && applyScenario()) askStep()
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
    if (!st.meta || metaLoadRef.current !== meshAbortRef.current) return // area still loading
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
      const stepAbortId = meshAbortRef.current
      try {
        const res = await postStep(body)
        if (stepAbortId !== meshAbortRef.current) continue
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        const buf = await res.arrayBuffer()
        if (stepAbortId !== meshAbortRef.current) continue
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
        updateReadouts()
      } catch (e) {
        if (stepAbortId !== meshAbortRef.current) continue
        const msg = e instanceof Error ? e.message : 'connection error'
        setErr(`Simulator step error (${msg}).`)
        setPlaying(false)
        simRef.current.playing = false
        onStatusChange?.('Simulator error (port 8092)', 'err')
      }
    } while (st.pending && metaLoadRef.current === meshAbortRef.current)
    st.busy = false
  }

  // Load region
  useEffect(() => {
    let cancelled = false
    const abortId = ++meshAbortRef.current
    const st = simRef.current
    setPlaying(false)
    st.playing = false
    setLoading(true)
    setErr(null)
    setTerrainNote(null)
    setWarning([])
    setMatchInfo(null)
    setPeakDepthEver(0)
    setRainStoppedAt(null)
    clearParticles()
    onStatusChange?.(`Loading ${region} Cesium 3D…`, 'warn')

    const fetchRetry = async (url: string, init?: RequestInit, tries = 4): Promise<Response> => {
      let lastErr: unknown = null
      for (let i = 0; i < tries; i++) {
        if (cancelled) throw new Error('cancelled')
        try {
          const r = await fetch(url, init)
          if (r.ok) return r
          lastErr = new Error(`HTTP ${r.status}`)
        } catch (e) {
          lastErr = e
        }
        await new Promise(res => setTimeout(res, Math.min(1500, 400 * (i + 1))))
      }
      throw lastErr instanceof Error ? lastErr : new Error('offline')
    }

    const load = async () => {
      try {
        // Start static terrain + building fetches in parallel with backend region switch
        const bldPrefetch: Promise<[Response | null, Response | null]> = Promise.all([
          fetch(`/buildings/${region}_osm.json`).catch(() => null),
          fetch(`/buildings/${region}_google.json`).catch(() => null),
        ])
        const metaRes = await fetchRetry('/sim/api/meta')
        let M: SimMeta = await metaRes.json()
        if (cancelled) return
        if (M.region !== region) {
          await fetchRetry('/sim/api/region', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ region }),
          })
          M = await (await fetchRetry('/sim/api/meta')).json()
        }
        if (cancelled) return

        const [g1, g2] = await Promise.all([
          fetch('/sim/api/grid').then(r => r.arrayBuffer()),
          fetch('/sim/api/grid2').then(r => r.arrayBuffer()),
        ])
        if (cancelled) return
        await loadFine(M, districtRef.current)
        if (cancelled) return

        const n2 = M.nx2 * M.ny2
        st.meta = M
        metaLoadRef.current = abortId
        st.cell = new Int32Array(g1, 0, M.nx * M.ny)
        st.zpix = new Float32Array(g1, M.nx * M.ny * 4, M.nx * M.ny)
        st.idx2 = new Int32Array(g2, 0, n2 * 3)
        st.w2 = new Float32Array(g2, n2 * 12, n2 * 3)
        st.depthGrid = new Float32Array(n2)
        st.vxGrid = new Float32Array(n2)
        st.vyGrid = new Float32Array(n2)
        st.reply = null // it belongs to the previous area
        st.wetList = []
        st.hour = 0
        st.liveRain = [0]
        st.scen = false
        st.stormId = ''
        st.source = 'student'

        setMeta(M)
        setStormId('')
        setSource('student')
        setHour(0)

        const v = viewerRef.current
        if (v && !v.isDestroyed()) {
          paintFloodTexture(true)
          ensureGroundPrim(v)
          drawVectors(v, M, districtRef.current)
          flyToMeta(v, M, districtRef.current)
          // Kick off terrain-sampled 3D raised water surface mesh + buildings in the background
          void buildRaisedWaterSurface(v, M, abortId).then(() => {
            if (abortId === meshAbortRef.current && !v.isDestroyed()) {
              void buildRegionBuildings(v, M, abortId, bldPrefetch)
            }
          })
        }

        setLoading(false)
        onStatusChange?.(
          ION_TOKEN ? `Cesium 3D ready (${M.label})` : `Cesium 3D ready — add token for World Terrain`,
          ION_TOKEN ? 'ok' : 'warn',
        )
        applyScenario()
        await askStep()
      } catch (e) {
        if (!cancelled) {
          console.error('3D area load failed', e)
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

  // Fly to & clip water/particles to the newly selected district even when two districts share a basin
  useEffect(() => {
    const v = viewerRef.current
    if (!v || v.isDestroyed() || !meta || meta.region !== region) return // old area still in place while the new one loads
    clearParticles()
    drawVectors(v, meta, district)
    flyToMeta(v, meta, district)
    loadFine(meta, district)
      .then(ok => {
        if (!ok || v.isDestroyed()) return
        mapBuildings()
        paintFloodTexture(!simRef.current.reply)
        ensureGroundPrim(v)
      })
      .catch(e => {
        console.error('30 m grid failed', e)
        setErr('Could not load the detailed terrain for this district.')
      })
  }, [district, meta])

  // Revenue circle outlines with names
  useEffect(() => {
    const v = viewerRef.current
    if (!viewerReady || !v || v.isDestroyed()) return
    const made: Cesium.Entity[] = []
    let gone = false
    fetch('/boundaries/circles.json')
      .then(r => (r.ok ? r.json() : null))
      .then((g: CircleShapes | null) => {
        if (!g || gone || v.isDestroyed()) return
        for (const f of g.features) {
          if (f.properties.district !== CIRCLE_DISTRICT[(district ?? '').toLowerCase()]) continue
          const polys = f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.coordinates
          const main = polys.reduce((a, b) => (b[0].length > a[0].length ? b : a))[0]
          for (const poly of polys) {
            made.push(
              v.entities.add({
                polyline: {
                  positions: Cesium.Cartesian3.fromDegreesArray(poly[0].flatMap(([lon, lat]) => [lon, lat])),
                  width: 1.3,
                  material: Cesium.Color.WHITE.withAlpha(0.5),
                  clampToGround: true,
                },
              }),
            )
          }
          const [lon, lat] = ringCentre(main)
          made.push(
            v.entities.add({
              position: Cesium.Cartesian3.fromDegrees(lon, lat),
              label: {
                text: f.properties.circle,
                font: '600 14px "Source Sans 3", sans-serif',
                fillColor: Cesium.Color.WHITE,
                outlineColor: Cesium.Color.fromCssColorString('#17241D'),
                outlineWidth: 4,
                style: Cesium.LabelStyle.FILL_AND_OUTLINE,
                heightReference: Cesium.HeightReference.CLAMP_TO_GROUND,
                disableDepthTestDistance: Number.POSITIVE_INFINITY,
              },
            }),
          )
        }
      })
      .catch(() => {})
    return () => {
      gone = true
      if (!v.isDestroyed()) for (const e of made) v.entities.remove(e)
    }
  }, [viewerReady, district])

  // Numbered markers on the assistant's worst-hit places
  useEffect(() => {
    const v = viewerRef.current
    if (!viewerReady || !v || v.isDestroyed() || !meta || meta.region !== region || scenario?.region !== region || scenario.district !== district) return
    const made = (scenario.places ?? []).map(p =>
      v.entities.add({
        position: Cesium.Cartesian3.fromDegrees(p.lon, p.lat),
        billboard: {
          image: rankBadge(p.rank),
          width: 26,
          height: 26,
          heightReference: Cesium.HeightReference.CLAMP_TO_GROUND,
          disableDepthTestDistance: Number.POSITIVE_INFINITY,
        },
      }),
    )
    return () => {
      if (!v.isDestroyed()) for (const e of made) v.entities.remove(e)
    }
  }, [scenario, meta, viewerReady, region, district])

  useEffect(() => {
    const v = viewerRef.current
    if (!focus || !v || v.isDestroyed()) return
    v.camera.flyTo({
      destination: Cesium.Cartesian3.fromDegrees(focus.lon, focus.lat - 0.055, 5200),
      orientation: { heading: 0, pitch: Cesium.Math.toRadians(-38), roll: 0 },
      duration: 1.4,
    })
  }, [focus])

  // Continuous animation loop: shader ripples, playback stepping, flow particle trails
  useEffect(() => {
    let raf = 0
    let frame = 0
    let lastT = performance.now()
    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - lastT) / 1000)
      lastT = now
      const st = simRef.current
      st.animTime += dt
      frame++

      if (floodMatRef.current) floodMatRef.current.uniforms.time = st.animTime
      if (surfMatRef.current) surfMatRef.current.uniforms.time = st.animTime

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

      if (st.showParticles && st.wetList.length > 0 && frame % 3 === 0) {
        stepParticles()
        drawTrails()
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
    setHour(0)
    setPeakDepthEver(0)
    setRainStoppedAt(null)
    setPlaying(false)
    st.playing = false
    clearParticles()
    paintFloodTexture(true)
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
    setHour(0)
    setPeakDepthEver(0)
    setRainStoppedAt(null)
    setPlaying(false)
    st.playing = false
    clearParticles()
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
        {/* Cesium 3D globe container */}
        <div className="sheet p-2.5 flex flex-col min-h-[460px] h-full">
          <div className="relative flex-1 min-h-[410px] rounded-[9px] border border-[#C8C3B4] overflow-hidden bg-[#162126]">
            <div ref={containerRef} className="absolute inset-0" />
            <canvas
              ref={flowCanvasRef}
              className="absolute inset-0 w-full h-full pointer-events-none z-[10]"
            />

            {terrainNote && !loading && (
              <div className="absolute top-3 left-3 z-[20] bg-[#162126]/80 backdrop-blur-sm text-[#F4F1E8] text-[11.5px] px-2.5 py-1 rounded-[6px] border border-white/15">
                {terrainNote}
              </div>
            )}

            {loading && (
              <div className="absolute inset-0 z-[500] bg-[#162126]/70 flex items-center justify-center p-4">
                <div className="bg-white border border-line rounded-[10px] px-5 py-3.5 shadow-sheet text-center max-w-[320px]">
                  <div className="text-[14px] font-semibold text-ink">Loading {region} Cesium 3D terrain…</div>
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
              <span>CesiumJS 3D{ION_TOKEN ? ' · World Terrain shader surface' : ' · add ion token for terrain'}</span>
              <span>&middot;</span>
              <span>{far ? 'Zoomed out: flooded spots are drawn larger than they are so you can see them' : 'Water drawn at 30 m, model water level minus ground height'}</span>
            </div>
            <div className="flex items-center gap-2">
              {waterStyle === 'realistic' ? (
                <>
                  <span>Shallow</span>
                  <div
                    className="w-[140px] h-[10px] rounded-[3px] border border-black/15"
                    style={{ background: 'linear-gradient(90deg, #337899 0%, #205787 55%, #0D3675 100%)' }}
                  />
                  <span>Deep + ripples</span>
                </>
              ) : waterStyle === 'depth' ? (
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
              <h2 className="text-[14px] font-bold text-[#2E3E35]">Cesium 3D controls</h2>
            </div>

            {!ION_TOKEN && (
              <div className="p-2.5 rounded-[8px] bg-[#FEF3DC] border border-[#EED3A1] text-[12px] text-[#7D4E09] leading-relaxed">
                Imagery is active now. Add your free Cesium ion token to enable <strong>Cesium World Terrain</strong> hills &amp; valleys.
              </div>
            )}

            <div>
              <label htmlFor="cesium-mode" className="block text-[12px] font-medium text-ink-muted mb-1">
                Scenario
              </label>
              <select
                id="cesium-mode"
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
                    {hour} h <span className="font-normal text-[12.5px] text-ink-muted">&middot; day {Math.floor(hour / 24) + 1}</span>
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
              <div>
                <div className="text-[11.5px] text-ink-muted mb-1">Water style</div>
                <div className="grid grid-cols-3 gap-1 bg-paper border border-line-soft rounded-[8px] p-0.5 text-[11.5px]">
                  {(
                    [
                      ['realistic', 'Realistic'],
                      ['hazard', 'Hazard'],
                      ['depth', 'Depth'],
                    ] as const
                  ).map(([val, label]) => (
                    <button
                      key={val}
                      type="button"
                      onClick={() => setWaterStyle(val)}
                      className={clsx(
                        'py-1 rounded-[6px] font-semibold transition-colors',
                        waterStyle === val ? 'bg-spruce text-white' : 'text-ink-muted hover:text-ink',
                      )}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-1.5 bg-paper border border-line-soft rounded-[8px] p-0.5 text-[12px]">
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
              </div>

              <div className="flex items-center justify-between text-[12px]">
                <label className="flex items-center gap-2 cursor-pointer text-[#35443C]">
                  <input type="checkbox" checked={showParticles} onChange={e => setShowParticles(e.target.checked)} />
                  <span>Flow lines</span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer text-[#35443C]">
                  <input
                    type="checkbox"
                    checked={showBuildings}
                    disabled={!ION_TOKEN}
                    onChange={e => setShowBuildings(e.target.checked)}
                  />
                  <span>{bldLoading ? 'Loading…' : 'OSM + Google 3D'}</span>
                </label>
              </div>

              <div>
                <div className="flex justify-between text-[12px] mb-1 tnum">
                  <span className="text-ink-muted">Water surface boost</span>
                  <strong className="text-ink">{waterBoost}&times;</strong>
                </div>
                <input
                  type="range"
                  min={1}
                  max={25}
                  step={1}
                  value={waterBoost}
                  onChange={e => setWaterBoost(Number(e.target.value))}
                  className="w-full h-1.5 cursor-pointer"
                  style={{ accentColor: '#216583' }}
                />
              </div>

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

              <div className="flex items-center justify-between text-[12px]">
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
                <button
                  type="button"
                  onClick={() => {
                    if (viewerRef.current && meta) flyToMeta(viewerRef.current, meta, district)
                  }}
                  className="text-river hover:underline font-medium"
                >
                  Reset view
                </button>
              </div>
            </div>
          </div>

          {bldImpact.all > 0 && (
            <div className="sheet px-[18px] py-3.5 space-y-2 text-[12px]">
              <div className="flex items-baseline justify-between border-b border-line-soft pb-1.5">
                <span className="font-bold text-[#2E3E35]">Buildings affected</span>
                <span className="tnum text-[12.5px] font-semibold text-ink">
                  {bldImpact.total.toLocaleString()}{' '}
                  <span className="font-normal text-ink-muted">/ {bldImpact.all.toLocaleString()}</span>
                </span>
              </div>
              <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11.5px] tnum">
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-1.5 text-ink-muted">
                    <span className="inline-block w-2.5 h-2.5 rounded-[2px] bg-[#FFE14D] border border-black/10" />
                    &gt;10 cm
                  </span>
                  <strong className="text-ink">{bldImpact.c1.toLocaleString()}</strong>
                </div>
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-1.5 text-ink-muted">
                    <span className="inline-block w-2.5 h-2.5 rounded-[2px] bg-[#FF9A1F] border border-black/10" />
                    &gt;50 cm
                  </span>
                  <strong className="text-ink">{bldImpact.c2.toLocaleString()}</strong>
                </div>
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-1.5 text-ink-muted">
                    <span className="inline-block w-2.5 h-2.5 rounded-[2px] bg-[#F0401F] border border-black/10" />
                    &gt;1 m
                  </span>
                  <strong className="text-ink">{bldImpact.c3.toLocaleString()}</strong>
                </div>
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-1.5 text-ink-muted">
                    <span className="inline-block w-2.5 h-2.5 rounded-[2px] bg-[#8A0F1E] border border-black/10" />
                    &gt;2 m
                  </span>
                  <strong className="text-ink">{bldImpact.c4.toLocaleString()}</strong>
                </div>
              </div>
              <div className="flex items-center justify-between gap-2 text-[11px] text-ink-muted pt-0.5">
                <span>OSM 3D + {bldImpact.googleN.toLocaleString()} Google</span>
                <button
                  type="button"
                  onClick={() => {
                    if (viewerRef.current) flyToTown(viewerRef.current, region, district)
                  }}
                  className="text-river hover:underline font-semibold shrink-0"
                >
                  Zoom to town
                </button>
              </div>
            </div>
          )}

          {(matchInfo || warning.length > 0) && (
            <div className="sheet px-[18px] py-3.5 space-y-2 text-[12px] leading-relaxed">
              {matchInfo && (
                <div className="p-2 rounded-[7px] bg-paper border border-line-soft text-[#35443C]">
                  Student <strong>{Math.round(matchInfo.student)} km&sup2;</strong> vs HEC-RAS{' '}
                  <strong>{Math.round(matchInfo.teacher)} km&sup2;</strong> ({Math.round(matchInfo.found * 100)}% overlap; HEC-RAS {matchInfo.hecSec} s).
                </div>
              )}
              {warning.length > 0 && (
                <div className="p-2 rounded-[7px] bg-[#FEF3DC] border border-[#EED3A1] text-[#7D4E09]">
                  {warning.join(' ')}
                </div>
              )}
            </div>
          )}
        </div>
      </section>

      {/* Bottom stats bar */}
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
