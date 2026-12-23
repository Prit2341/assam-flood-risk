import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import * as Cesium from 'cesium'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const appRoot = path.resolve(__dirname, '..')
const envPath = path.join(appRoot, '.env.local')
const outDir = path.join(appRoot, 'public', 'terrain-cache')

function readIonToken() {
  if (!fs.existsSync(envPath)) return ''
  const raw = fs.readFileSync(envPath, 'utf8')
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim()
    if (!trimmed || trimmed.startsWith('#')) continue
    const eq = trimmed.indexOf('=')
    if (eq < 0) continue
    const key = trimmed.slice(0, eq).trim()
    if (key === 'VITE_CESIUM_ION_TOKEN') {
      return trimmed.slice(eq + 1).trim().replace(/^['"]|['"]$/g, '')
    }
  }
  return ''
}

function mercToLonLat(x, y) {
  const R = 6378137
  const lon = (x / R) * (180 / Math.PI)
  const lat = (2 * Math.atan(Math.exp(y / R)) - Math.PI / 2) * (180 / Math.PI)
  return [lon, lat]
}

const REGIONS = [
  { region: 'sivasagar', nx2: 434, ny2: 532, mw: 107, mh: 131, x0: 10514443.759, y1: 3158178.120, res2: 279.794040 },
  { region: 'kopili',    nx2: 827, ny2: 699, mw: 129, mh: 109, x0: 10200521.389, y1: 3081984.315, res2: 277.881452 },
  { region: 'karimganj', nx2: 339, ny2: 564, mw: 92,  mh: 152, x0: 10233914.514, y1: 2875429.079, res2: 274.446473 },
]

async function main() {
  const token = readIonToken()
  if (!token) {
    console.error('VITE_CESIUM_ION_TOKEN not found in .env.local')
    process.exit(1)
  }
  Cesium.Ion.defaultAccessToken = token
  fs.mkdirSync(outDir, { recursive: true })

  console.log('Connecting to Cesium World Terrain...')
  const terrain = await Cesium.createWorldTerrainAsync({ requestVertexNormals: false })

  for (const spec of REGIONS) {
    const { region, mw, mh, nx2, ny2, x0, y1, res2 } = spec
    const totalW = nx2 * res2
    const totalH = ny2 * res2
    const total = mw * mh
    const cartos = new Array(total)
    for (let r = 0; r < mh; r++) {
      const my = y1 - (r / (mh - 1)) * totalH
      for (let c = 0; c < mw; c++) {
        const mx = x0 + (c / (mw - 1)) * totalW
        const [lon, lat] = mercToLonLat(mx, my)
        cartos[r * mw + c] = Cesium.Cartographic.fromDegrees(lon, lat)
      }
    }

    const chunkSize = 2500
    const heights = new Float32Array(total)
    let minH = Infinity
    let maxH = -Infinity
    let finite = 0
    const t0 = Date.now()
    for (let i = 0; i < total; i += chunkSize) {
      const chunk = cartos.slice(i, i + chunkSize)
      await Cesium.sampleTerrainMostDetailed(terrain, chunk)
      for (let k = 0; k < chunk.length; k++) {
        const h = Number.isFinite(chunk[k].height) ? chunk[k].height : 0
        heights[i + k] = h
        if (Number.isFinite(chunk[k].height)) finite++
        if (h < minH) minH = h
        if (h > maxH) maxH = h
      }
      process.stdout.write(`  ${region}: ${Math.min(i + chunkSize, total)}/${total}\r`)
    }

    const binPath = path.join(outDir, `${region}.bin`)
    const metaPath = path.join(outDir, `${region}.json`)
    fs.writeFileSync(binPath, Buffer.from(heights.buffer, heights.byteOffset, heights.byteLength))
    fs.writeFileSync(
      metaPath,
      JSON.stringify(
        {
          region,
          mw,
          mh,
          nx2,
          ny2,
          x0,
          y1,
          res2,
          count: total,
          finite,
          minH: Number(minH.toFixed(2)),
          maxH: Number(maxH.toFixed(2)),
          source: 'cesium-world-terrain',
          cachedAt: new Date().toISOString(),
        },
        null,
        2,
      ),
    )
    const sec = ((Date.now() - t0) / 1000).toFixed(1)
    console.log(`  ${region}: cached ${total} verts (${mw}x${mh}), finite=${finite}, elev=${minH.toFixed(1)}..${maxH.toFixed(1)} m, ${sec}s -> ${path.basename(binPath)} (${heights.byteLength} B)`)
  }
}

main().catch(err => {
  console.error('Terrain caching failed:', err?.message || err)
  process.exit(1)
})
