// Shared by the 2D and 3D simulation views

export type SimMeta = {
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

export type ParsedStep = {
  depth: Uint16Array
  h: Uint16Array
  vx: Int16Array
  vy: Int16Array
}

export const STANDING_M = 0.05
