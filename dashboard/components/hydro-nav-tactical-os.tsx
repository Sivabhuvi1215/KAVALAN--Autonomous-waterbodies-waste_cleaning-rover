'use client'

import { useCallback, useEffect, useRef, useState } from 'react'
import type { ComponentType, CSSProperties, PointerEvent as ReactPointerEvent, ReactNode } from 'react'
import {
  Anchor,
  ArrowUp,
  Battery,
  Biohazard,
  Box,
  Check,
  ChevronDown,
  ChevronUp,
  Compass,
  Cpu,
  Crosshair,
  Droplets,
  Gauge,
  Hand,
  History,
  Maximize,
  Minimize2,
  Minus,
  Pentagon,
  Play,
  Plus,
  Radar,
  Radio,
  Settings,
  SquarePlay,
  Terminal,
  Trash2,
  Video,
  VideoOff,
  X,
} from 'lucide-react'
import {
  PYTHON_ENGINE_WS_URL,
  useEngineSocket,
  type EnginePacket,
  type VisionDetection,
} from '@/hooks/useEngineSocket'

/* -------------------------------------------------------------------------- */
/*  CONSTANTS                                                                 */
/* -------------------------------------------------------------------------- */

const M_PER_PX = 0.25 // 1 canvas pixel = 0.25 m  (1 m = 4 px)
const PX_PER_M = 4
const SWATH_PX = 28 // cleaning swath ≈ 7 m
const ARRIVAL_PX = 12 // waypoint arrival tolerance
const MIN_SCALE = 0.4
const MAX_SCALE = 4
const SNAP_RADIUS_SCREEN_PX = 14

const WORLD = { minX: -800, maxX: 800, minY: -560, maxY: 560 }

const CAMERA_URL = process.env.NEXT_PUBLIC_CAMERA_STREAM_URL ?? 'http://192.168.1.100:8080/video'
// Boat speed is not simulated here. UI SPEED and map jumps come from laptop_brain.py:
//   LINEAR_SPEED (m/s) and STEP_DURATION_MS (how long each FORWARD pulse runs).
// To cover more area per drive, raise those two values in laptop_brain.py, then restart Python.
const DOCK_COORDINATES = { x: -99.1, y: 0.0 }
const LOG_LIMIT = 250
const TURBIDITY_ALERT_PCT = 70

// Map frame: heading 0° points along +X, 90° along +Y (screen down). Hardware IMU heading is mapped 1:1 onto this.
const headingToRad = (deg: number) => (deg * Math.PI) / 180

/* -------------------------------------------------------------------------- */
/*  TYPES                                                                     */
/* -------------------------------------------------------------------------- */

interface Pt {
  x: number
  y: number
}

type Tool = 'PAN' | 'DRAW' | 'SLUDGE'
type Severity = 'LOW' | 'MED' | 'HIGH'
type LinkState = 'OFFLINE' | 'CONNECTING' | 'LINKED' | 'ERROR'
type LogLevel = 'info' | 'tx' | 'alert' | 'ok'
type FsmMode = string

interface LogLine {
  id: number
  src: 'LIVE'
  time: string
  tag: string
  message: string
  level: LogLevel
}

interface SludgeZone {
  id: number
  x: number
  y: number
  radiusM: number
  severity: Severity
  remediated: boolean
}

interface MappedObstacle {
  id: number
  x: number
  y: number
}

interface Rover {
  x: number
  y: number
  theta: number
  speedPxPerSec: number
}

interface Sim {
  rover: Rover
  vertices: Pt[]
  closed: boolean
  assignedPx2: number
  checkpoints: Pt[]
  targetIndex: number
  sludge: SludgeZone[]
  nextSludgeId: number
  obstacles: MappedObstacle[]
  nextObstacleId: number
  cursor: Pt | null
  missionPhase: string
}

interface ViewAnim {
  scale: number
  wx: number
  wy: number
  sx: number
  sy: number
}

interface View {
  scale: number
  ox: number
  oy: number
  w: number
  h: number
  dpr: number
  ready: boolean
  anim: ViewAnim | null
}

interface Telemetry {
  battery: number
  heading: number
  turbidity: number
  speed: number // m/s
  pitch: number | null
  connected: boolean
  imuConnected: boolean
  ultrasonicDistanceCm: number | null
}

interface EngineTelemetryUpdate extends Partial<Omit<Telemetry, 'connected'>> {
  roverPos?: Pt
  fsmMode?: FsmMode
  command?: string
  evidenceSnapshots?: string[]
  targetIndex?: number
  waypoints?: Pt[]
  mappedObstacles?: Pt[]
  phase?: string
  navState?: string
  clearance?: string
  heartbeatMs?: number
  detections?: VisionDetection[]
  trashCount?: number
  obstacleCount?: number
  totalWaypoints?: number
  imuConnected?: boolean
  areaCoveredPct?: number
  visionState?: string
  confirmFrames?: number
}

interface MissionLog {
  id: string
  status: string
  areaCoveredPct: number
  polygon: Pt[]
  evidence: string[]
  finishedAt: string
}

type DeskScreen = 'tactical' | 'history' | 'lake'

function parseMissionLog(raw: unknown): MissionLog | null {
  if (!raw || typeof raw !== 'object') return null
  const rec = raw as Record<string, unknown>
  const id = String(rec.id ?? rec.mission_id ?? '')
  if (!id) return null
  const polygon: Pt[] = []
  if (Array.isArray(rec.polygon)) {
    for (const item of rec.polygon) {
      if (!item || typeof item !== 'object') continue
      const point = item as Record<string, unknown>
      const x = Number(point.x)
      const y = Number(point.y)
      if (Number.isFinite(x) && Number.isFinite(y)) polygon.push({ x, y })
    }
  }
  const evidence = Array.isArray(rec.evidence) ? rec.evidence.filter((item): item is string => typeof item === 'string') : []
  const pct = Number(rec.area_covered_pct ?? rec.areaCoveredPct ?? 0)
  return {
    id,
    status: String(rec.status ?? 'Aborted'),
    areaCoveredPct: Number.isFinite(pct) ? pct : 0,
    polygon,
    evidence,
    finishedAt: String(rec.finished_at ?? ''),
  }
}

function statusTone(status: string) {
  if (status === 'Completed') return { fill: 'rgba(16,185,129,0.42)', stroke: '#10b981', badge: 'bg-emerald-500/20 text-emerald-300' }
  if (status === 'Partial Pending') return { fill: 'rgba(249,115,22,0.42)', stroke: '#f97316', badge: 'bg-orange-500/20 text-orange-200' }
  return { fill: 'rgba(239,68,68,0.42)', stroke: '#ef4444', badge: 'bg-rose-500/20 text-rose-300' }
}

const evidenceSrc = (rel: string) => `/api/evidence?path=${encodeURIComponent(rel)}`

function metersToWorld(polygon: Pt[]): Pt[] {
  return polygon.map((point) => ({ x: point.x / M_PER_PX, y: point.y / M_PER_PX }))
}

function zoneBlocked(point: Pt, missions: MissionLog[]): string | null {
  if (!pointInPolygon(point, LAKE)) return 'Draw on open lake water'
  for (const mission of missions) {
    const poly = metersToWorld(mission.polygon)
    if (poly.length >= 3 && pointInPolygon(point, poly)) return 'That water is already assigned'
  }
  return null
}

const EMPTY_TELEMETRY: Telemetry = {
  battery: 0,
  heading: 0,
  turbidity: 0,
  speed: 0,
  pitch: null,
  connected: false,
  imuConnected: false,
  ultrasonicDistanceCm: null,
}

interface Snapshot {
  roverXm: number
  roverYm: number
  speedMs: number
  targetKind: 'CHECKPOINT' | 'DOCK' | 'NONE'
  targetIndex: number
  checkpointCount: number
  distM: number
  relBearingDeg: number
  assignedM2: number
  vertexCount: number
  closed: boolean
  sludge: SludgeZone[]
  obstacleCount: number
  zoom: number
  cursorXm: number | null
  cursorYm: number | null
}

/* -------------------------------------------------------------------------- */
/*  GEOMETRY — pure vanilla implementations                                   */
/* -------------------------------------------------------------------------- */

/** Shoelace formula. Returns area in square pixels. */
function shoelaceAreaPx2(poly: Pt[]): number {
  const n = poly.length
  if (n < 3) return 0
  let sum = 0
  for (let i = 0; i < n; i++) {
    const a = poly[i]
    const b = poly[(i + 1) % n]
    sum += a.x * b.y - b.x * a.y
  }
  return Math.abs(sum) / 2
}

const px2ToM2 = (px2: number) => px2 * M_PER_PX * M_PER_PX

/** Ray-casting point-in-polygon test. */
function pointInPolygon(p: Pt, poly: Pt[]): boolean {
  let inside = false
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[i]
    const b = poly[j]
    if (a.y > p.y !== b.y > p.y && p.x < ((b.x - a.x) * (p.y - a.y)) / (b.y - a.y) + a.x) {
      inside = !inside
    }
  }
  return inside
}

/** Boustrophedon (lawnmower) coverage planner. Returns ordered checkpoints; index 0 is START. */
function boustrophedon(poly: Pt[], swath: number): Pt[] {
  if (poly.length < 3) return []
  let minY = Infinity
  let maxY = -Infinity
  for (const p of poly) {
    if (p.y < minY) minY = p.y
    if (p.y > maxY) maxY = p.y
  }

  const scanlines: number[] = []
  for (let y = minY + swath / 2; y <= maxY - swath / 2 + 1e-6; y += swath) scanlines.push(y)
  if (scanlines.length === 0) scanlines.push((minY + maxY) / 2)
  else if (scanlines[scanlines.length - 1] + swath / 2 < maxY - 1) scanlines.push(maxY - swath / 2)

  const path: Pt[] = []
  let pass = 0
  for (const y of scanlines) {
    const xs: number[] = []
    for (let i = 0; i < poly.length; i++) {
      const a = poly[i]
      const b = poly[(i + 1) % poly.length]
      if (a.y <= y !== b.y <= y) {
        xs.push(a.x + ((y - a.y) * (b.x - a.x)) / (b.y - a.y))
      }
    }
    xs.sort((p, q) => p - q)

    const segments: Array<[number, number]> = []
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const len = xs[k + 1] - xs[k]
      if (len < 1) continue
      const inset = Math.min(4, len / 2)
      segments.push([xs[k] + inset, xs[k + 1] - inset])
    }
    if (segments.length === 0) continue

    const leftToRight = pass % 2 === 0
    const ordered = leftToRight ? segments : [...segments].reverse()
    for (const [a, b] of ordered) {
      if (b - a < 0.5) {
        path.push({ x: a, y })
      } else if (leftToRight) {
        path.push({ x: a, y }, { x: b, y })
      } else {
        path.push({ x: b, y }, { x: a, y })
      }
    }
    pass++
  }
  return path
}

const normalizeAngle = (a: number) => {
  let r = a
  while (r > Math.PI) r -= 2 * Math.PI
  while (r < -Math.PI) r += 2 * Math.PI
  return r
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
const dist = (a: Pt, b: Pt) => Math.hypot(a.x - b.x, a.y - b.y)

/* -------------------------------------------------------------------------- */
/*  FIXED ENVIRONMENT — lake + dock                                           */
/* -------------------------------------------------------------------------- */

function buildLake(): Pt[] {
  const count = 96
  const pts: Pt[] = []
  for (let i = 0; i < count; i++) {
    const t = (2 * Math.PI * i) / count
    const r =
      1 +
      0.13 * Math.sin(2 * t + 0.6) +
      0.09 * Math.sin(3 * t + 1.9) +
      0.05 * Math.sin(5 * t + 0.3) +
      0.03 * Math.sin(8 * t)
    pts.push({ x: Math.cos(t) * 430 * r, y: Math.sin(t) * 270 * r })
  }
  return pts
}

const LAKE = buildLake()
const DOCK_SHORE = LAKE[LAKE.length / 2]
const DOCK_OUTWARD = (() => {
  const len = Math.hypot(DOCK_SHORE.x, DOCK_SHORE.y)
  return { x: DOCK_SHORE.x / len, y: DOCK_SHORE.y / len }
})()
const DOCK_PAD: Pt = {
  x: DOCK_SHORE.x - DOCK_OUTWARD.x * 22,
  y: DOCK_SHORE.y - DOCK_OUTWARD.y * 22,
}
const DOCK_PAD_RADIUS = 16

/* -------------------------------------------------------------------------- */
/*  GROUND CONTROL MAP STATE                                                  */
/* -------------------------------------------------------------------------- */

function createSim(): Sim {
  return {
    rover: {
      x: DOCK_PAD.x,
      y: DOCK_PAD.y,
      theta: Math.atan2(-DOCK_OUTWARD.y, -DOCK_OUTWARD.x),
      speedPxPerSec: 0,
    },
    vertices: [],
    closed: false,
    assignedPx2: 0,
    checkpoints: [],
    targetIndex: 0,
    sludge: [],
    nextSludgeId: 1,
    obstacles: [],
    nextObstacleId: 1,
    cursor: null,
    missionPhase: 'IDLE',
  }
}

function createView(): View {
  return { scale: 1, ox: 0, oy: 0, w: 0, h: 0, dpr: 1, ready: false, anim: null }
}

const screenToWorld = (view: View, sx: number, sy: number): Pt => ({
  x: (sx - view.ox) / view.scale,
  y: (sy - view.oy) / view.scale,
})

function updateView(view: View) {
  const anim = view.anim
  if (!anim) return
  const diff = anim.scale - view.scale
  if (Math.abs(diff) < 0.0008) {
    view.scale = anim.scale
    view.ox = anim.sx - anim.wx * view.scale
    view.oy = anim.sy - anim.wy * view.scale
    view.anim = null
    return
  }
  view.scale += diff * 0.22
  view.ox = anim.sx - anim.wx * view.scale
  view.oy = anim.sy - anim.wy * view.scale
}

function homeScreenX(width: number) {
  return width / 2 + (width >= 1100 ? 100 : 0)
}

function fitView(view: View) {
  view.anim = { scale: 1, wx: 0, wy: 0, sx: homeScreenX(view.w), sy: view.h / 2 }
}

function zoomAt(view: View, factor: number, sx: number, sy: number) {
  const wp = screenToWorld(view, sx, sy)
  const base = view.anim ? view.anim.scale : view.scale
  view.anim = { scale: clamp(base * factor, MIN_SCALE, MAX_SCALE), wx: wp.x, wy: wp.y, sx, sy }
}

/* ---- mission actions (return an optional operator notice) ---- */

function resetPlan(sim: Sim) {
  sim.vertices = []
  sim.closed = false
  sim.assignedPx2 = 0
  sim.checkpoints = []
  sim.targetIndex = 0
}

function closePolygon(sim: Sim): string | null {
  if (sim.closed) return null
  if (sim.vertices.length < 3) return 'A boundary needs at least 3 vertices'
  const area = shoelaceAreaPx2(sim.vertices)
  if (area < 1) return 'Boundary is degenerate — move the vertices apart'
  sim.closed = true
  sim.assignedPx2 = area
  return `Boundary locked · ${px2ToM2(area).toFixed(1)} m²`
}

function addVertex(sim: Sim, p: Pt, scale: number): string | null {
  if (sim.closed) resetPlan(sim)
  if (sim.vertices.length >= 3 && dist(p, sim.vertices[0]) * scale <= SNAP_RADIUS_SCREEN_PX) {
    return closePolygon(sim)
  }
  const last = sim.vertices[sim.vertices.length - 1]
  if (last && dist(p, last) * scale < 3) return null
  sim.vertices.push(p)
  return null
}

function generatePath(sim: Sim): string | null {
  if (!sim.closed) {
    if (sim.vertices.length < 3) return 'Draw a cleaning boundary first'
    const err = closePolygon(sim)
    if (!sim.closed) return err
  }
  const path = boustrophedon(sim.vertices, SWATH_PX)
  if (path.length === 0) return 'Boundary is too small for the sweeper swath'
  sim.checkpoints = path
  sim.targetIndex = 0
  let length = 0
  for (let i = 1; i < path.length; i++) length += dist(path[i - 1], path[i])
  return `Route generated · ${path.length} checkpoints · ${(length * M_PER_PX).toFixed(0)} m`
}

function clearAll(sim: Sim) {
  resetPlan(sim)
  sim.sludge = []
  sim.obstacles = []
  sim.missionPhase = 'IDLE'
}

function upsertObstacle(sim: Sim, world: Pt): boolean {
  const exists = sim.obstacles.some((obs) => dist(obs, world) < PX_PER_M * 2)
  if (exists) return false
  sim.obstacles.push({ id: sim.nextObstacleId++, x: world.x, y: world.y })
  return true
}

/* ---- derived state ---- */

function getTarget(sim: Sim): { pt: Pt; kind: 'CHECKPOINT' | 'DOCK' } | null {
  const pt = sim.checkpoints[sim.targetIndex]
  if (pt) return { pt, kind: 'CHECKPOINT' }
  if (sim.missionPhase === 'RETURNING_TO_DOCK') {
    return {
      pt: { x: DOCK_COORDINATES.x / M_PER_PX, y: DOCK_COORDINATES.y / M_PER_PX },
      kind: 'DOCK',
    }
  }
  return null
}

function buildSnapshot(sim: Sim, view: View): Snapshot {
  const r = sim.rover
  const target = getTarget(sim)
  let distM = 0
  let rel = 0
  if (target) {
    distM = dist(r, target.pt) * M_PER_PX
    rel = (normalizeAngle(Math.atan2(target.pt.y - r.y, target.pt.x - r.x) - r.theta) * 180) / Math.PI
  }
  const assignedM2 = px2ToM2(sim.assignedPx2)
  const cursor = sim.cursor
  return {
    roverXm: r.x * M_PER_PX,
    roverYm: r.y * M_PER_PX,
    speedMs: r.speedPxPerSec * M_PER_PX,
    targetKind: target ? target.kind : 'NONE',
    targetIndex: sim.targetIndex,
    checkpointCount: sim.checkpoints.length,
    distM,
    relBearingDeg: rel,
    assignedM2,
    vertexCount: sim.vertices.length,
    closed: sim.closed,
    sludge: sim.sludge.map((z) => ({ ...z })),
    obstacleCount: sim.obstacles.length,
    zoom: view.scale,
    cursorXm: cursor ? cursor.x * M_PER_PX : null,
    cursorYm: cursor ? cursor.y * M_PER_PX : null,
  }
}

/* -------------------------------------------------------------------------- */
/*  CANVAS RENDERING — each visual layer has its own function                 */
/* -------------------------------------------------------------------------- */

const SEVERITY_COLOR: Record<Severity, string> = {
  LOW: '#facc15',
  MED: '#f97316',
  HIGH: '#ef4444',
}

function traceLake(ctx: CanvasRenderingContext2D) {
  ctx.beginPath()
  ctx.moveTo(LAKE[0].x, LAKE[0].y)
  for (let i = 1; i < LAKE.length; i++) ctx.lineTo(LAKE[i].x, LAKE[i].y)
  ctx.closePath()
}

function drawGrid(ctx: CanvasRenderingContext2D, view: View) {
  const step = 100
  const x0 = -view.ox / view.scale
  const y0 = -view.oy / view.scale
  const x1 = (view.w - view.ox) / view.scale
  const y1 = (view.h - view.oy) / view.scale
  ctx.lineWidth = 1 / view.scale
  ctx.strokeStyle = 'rgba(30, 41, 59, 0.45)'
  ctx.beginPath()
  for (let x = Math.floor(x0 / step) * step; x <= x1; x += step) {
    ctx.moveTo(x, y0)
    ctx.lineTo(x, y1)
  }
  for (let y = Math.floor(y0 / step) * step; y <= y1; y += step) {
    ctx.moveTo(x0, y)
    ctx.lineTo(x1, y)
  }
  ctx.stroke()
}

function drawLake(ctx: CanvasRenderingContext2D, view: View) {
  traceLake(ctx)
  ctx.fillStyle = '#070d19'
  ctx.fill()
  ctx.lineJoin = 'round'
  ctx.lineWidth = 14 / view.scale
  ctx.strokeStyle = 'rgba(30, 41, 59, 0.35)'
  ctx.stroke()
  ctx.lineWidth = 2.5 / view.scale
  ctx.strokeStyle = '#1e293b'
  ctx.stroke()
}

function drawBoundary(ctx: CanvasRenderingContext2D, sim: Sim, view: View) {
  const s = view.scale
  const verts = sim.vertices
  if (verts.length === 0) return

  ctx.beginPath()
  ctx.moveTo(verts[0].x, verts[0].y)
  for (let i = 1; i < verts.length; i++) ctx.lineTo(verts[i].x, verts[i].y)

  if (sim.closed) {
    ctx.closePath()
    ctx.fillStyle = 'rgba(34, 211, 238, 0.05)'
    ctx.fill()
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.75)'
    ctx.lineWidth = 1.5 / s
    ctx.stroke()
  } else {
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.9)'
    ctx.lineWidth = 1.5 / s
    ctx.stroke()
    if (sim.cursor) {
      const last = verts[verts.length - 1]
      ctx.setLineDash([5 / s, 5 / s])
      ctx.beginPath()
      ctx.moveTo(last.x, last.y)
      ctx.lineTo(sim.cursor.x, sim.cursor.y)
      ctx.strokeStyle = 'rgba(34, 211, 238, 0.5)'
      ctx.stroke()
      ctx.setLineDash([])
    }
  }

  const half = 3.5 / s
  ctx.fillStyle = '#22d3ee'
  for (const v of verts) ctx.fillRect(v.x - half, v.y - half, half * 2, half * 2)

  if (!sim.closed && verts.length >= 3 && sim.cursor && dist(sim.cursor, verts[0]) * s <= SNAP_RADIUS_SCREEN_PX) {
    ctx.beginPath()
    ctx.arc(verts[0].x, verts[0].y, 9 / s, 0, Math.PI * 2)
    ctx.strokeStyle = '#f59e0b'
    ctx.lineWidth = 2 / s
    ctx.stroke()
  }
}

function drawSludge(ctx: CanvasRenderingContext2D, sim: Sim, view: View) {
  const s = view.scale
  for (const z of sim.sludge) {
    const color = z.remediated ? '#10b981' : SEVERITY_COLOR[z.severity]
    const radius = z.radiusM * PX_PER_M
    ctx.beginPath()
    ctx.arc(z.x, z.y, radius, 0, Math.PI * 2)
    ctx.fillStyle = z.remediated ? 'rgba(16, 185, 129, 0.08)' : `${color}30`
    ctx.fill()
    ctx.setLineDash([6 / s, 4 / s])
    ctx.lineWidth = 1.5 / s
    ctx.strokeStyle = color
    ctx.stroke()
    ctx.setLineDash([])
    ctx.fillStyle = color
    ctx.beginPath()
    ctx.arc(z.x, z.y, 2.5 / s, 0, Math.PI * 2)
    ctx.fill()
    ctx.font = `${10 / s}px ui-monospace, SFMono-Regular, Menlo, monospace`
    ctx.textAlign = 'center'
    ctx.textBaseline = 'bottom'
    ctx.fillText(z.remediated ? `REMEDIATED · ${z.radiusM} m` : `SLUDGE ${z.severity} · ${z.radiusM} m`, z.x, z.y - radius - 4 / s)
  }
}

/** Permanently mapped CV obstacles — distinct box icon, not a sludge disk. */
function drawObstacles(ctx: CanvasRenderingContext2D, sim: Sim, view: View) {
  const s = view.scale
  for (const obs of sim.obstacles) {
    const half = 7 / s
    ctx.save()
    ctx.translate(obs.x, obs.y)
    ctx.fillStyle = 'rgba(249, 115, 22, 0.18)'
    ctx.strokeStyle = '#fb923c'
    ctx.lineWidth = 2 / s
    ctx.fillRect(-half, -half, half * 2, half * 2)
    ctx.strokeRect(-half, -half, half * 2, half * 2)
    ctx.beginPath()
    ctx.moveTo(-half * 0.45, -half * 0.45)
    ctx.lineTo(half * 0.45, half * 0.45)
    ctx.moveTo(half * 0.45, -half * 0.45)
    ctx.lineTo(-half * 0.45, half * 0.45)
    ctx.strokeStyle = '#fdba74'
    ctx.lineWidth = 1.4 / s
    ctx.stroke()
    ctx.font = `bold ${9 / s}px ui-monospace, SFMono-Regular, Menlo, monospace`
    ctx.fillStyle = '#fdba74'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'bottom'
    ctx.fillText('OBS', 0, -half - 3 / s)
    ctx.restore()
  }
}

/** LAYER 1 — remaining waypoints only (consumed indices are not drawn). */
function drawPlannedRoute(ctx: CanvasRenderingContext2D, sim: Sim, view: View) {
  const pts = sim.checkpoints
  if (pts.length === 0) return
  const s = view.scale
  const start = Math.max(0, sim.targetIndex)

  const screenRadius = clamp(9 * s, 4.5, 11)
  const radius = screenRadius / s
  const showLabels = screenRadius >= 7
  ctx.font = `bold ${9 / s}px ui-monospace, SFMono-Regular, Menlo, monospace`
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  for (let i = start; i < pts.length; i++) {
    const done = i < sim.targetIndex
    const p = pts[i]
    ctx.beginPath()
    ctx.arc(p.x, p.y, radius, 0, Math.PI * 2)
    if (done) {
      ctx.shadowBlur = 0
      ctx.fillStyle = '#1e293b'
      ctx.fill()
      ctx.lineWidth = 1 / s
      ctx.strokeStyle = '#475569'
      ctx.stroke()
    } else {
      ctx.shadowColor = '#22d3ee'
      ctx.shadowBlur = 10
      ctx.fillStyle = 'rgba(6, 182, 212, 0.22)'
      ctx.fill()
      ctx.lineWidth = 1.2 / s
      ctx.strokeStyle = '#22d3ee'
      ctx.stroke()
      ctx.shadowBlur = 0
    }
    if (showLabels) {
      ctx.fillStyle = done ? '#64748b' : '#a5f3fc'
      ctx.fillText(i === 0 ? 'S' : String(i), p.x, p.y + 0.5 / s)
    }
  }
  if (showLabels) {
    ctx.font = `bold ${9 / s}px ui-monospace, SFMono-Regular, Menlo, monospace`
    ctx.textAlign = 'left'
    ctx.textBaseline = 'bottom'
    if (sim.targetIndex === 0) {
      ctx.fillStyle = '#22d3ee'
      ctx.fillText('START', pts[0].x + radius + 3 / s, pts[0].y - 2 / s)
    }
  }
}

/** LAYER 2 — live GPS remaining path. Starts at the rover; never traces consumed waypoints. */
function drawGuidance(ctx: CanvasRenderingContext2D, sim: Sim, view: View, t: number) {
  const target = getTarget(sim)
  const s = view.scale
  const r = sim.rover
  const idx = sim.targetIndex
  const pts = sim.checkpoints

  if (target?.kind === 'DOCK' || idx >= pts.length) {
    if (!target) return
    ctx.beginPath()
    ctx.moveTo(r.x, r.y)
    ctx.lineTo(target.pt.x, target.pt.y)
    ctx.setLineDash([8 / s, 6 / s])
    ctx.strokeStyle = '#3b82f6'
    ctx.lineWidth = 2 / s
    ctx.stroke()
    ctx.setLineDash([])
    return
  }

  ctx.beginPath()
  ctx.moveTo(r.x, r.y)
  ctx.lineTo(pts[idx].x, pts[idx].y)
  for (let i = idx + 1; i < pts.length; i++) {
    ctx.lineTo(pts[i].x, pts[i].y)
  }
  ctx.strokeStyle = '#f59e0b'
  ctx.lineWidth = 2 / s
  ctx.stroke()

  if (!target) return
  const pulse = Math.sin(t * 5)
  ctx.save()
  ctx.shadowColor = '#f59e0b'
  ctx.shadowBlur = 14
  ctx.beginPath()
  ctx.arc(target.pt.x, target.pt.y, ARRIVAL_PX + 3 + pulse * 3, 0, Math.PI * 2)
  ctx.strokeStyle = `rgba(245, 158, 11, ${0.7 + pulse * 0.25})`
  ctx.lineWidth = 2 / s
  ctx.stroke()
  ctx.restore()
  ctx.beginPath()
  ctx.arc(target.pt.x, target.pt.y, ARRIVAL_PX, 0, Math.PI * 2)
  ctx.setLineDash([3 / s, 3 / s])
  ctx.strokeStyle = 'rgba(245, 158, 11, 0.4)'
  ctx.lineWidth = 1 / s
  ctx.stroke()
  ctx.setLineDash([])
}

function drawDock(ctx: CanvasRenderingContext2D, sim: Sim, view: View) {
  const s = view.scale
  const angle = Math.atan2(DOCK_OUTWARD.y, DOCK_OUTWARD.x)

  ctx.save()
  ctx.translate(DOCK_SHORE.x, DOCK_SHORE.y)
  ctx.rotate(angle)
  ctx.fillStyle = '#0f172a'
  ctx.strokeStyle = '#334155'
  ctx.lineWidth = 1.5 / s
  ctx.fillRect(-4, -18, 72, 36)
  ctx.strokeRect(-4, -18, 72, 36)
  ctx.beginPath()
  for (let x = 8; x < 68; x += 12) {
    ctx.moveTo(x, -18)
    ctx.lineTo(x, 18)
  }
  ctx.strokeStyle = 'rgba(51, 65, 85, 0.7)'
  ctx.lineWidth = 1 / s
  ctx.stroke()
  ctx.beginPath()
  ctx.moveTo(-4, 0)
  ctx.lineTo(-22, 0)
  ctx.strokeStyle = '#334155'
  ctx.lineWidth = 3 / s
  ctx.stroke()
  ctx.restore()

  ctx.beginPath()
  ctx.arc(DOCK_PAD.x, DOCK_PAD.y, DOCK_PAD_RADIUS, 0, Math.PI * 2)
  ctx.fillStyle = 'rgba(59, 130, 246, 0.12)'
  ctx.fill()
  ctx.setLineDash([4 / s, 3 / s])
  ctx.strokeStyle = '#3b82f6'
  ctx.lineWidth = 1.5 / s
  ctx.stroke()
  ctx.setLineDash([])
  ctx.beginPath()
  ctx.moveTo(DOCK_PAD.x - 6, DOCK_PAD.y)
  ctx.lineTo(DOCK_PAD.x + 6, DOCK_PAD.y)
  ctx.moveTo(DOCK_PAD.x, DOCK_PAD.y - 6)
  ctx.lineTo(DOCK_PAD.x, DOCK_PAD.y + 6)
  ctx.strokeStyle = 'rgba(147, 197, 253, 0.8)'
  ctx.lineWidth = 1 / s
  ctx.stroke()

  const docked = dist(sim.rover, DOCK_PAD) <= ARRIVAL_PX + 2
  const status = docked ? 'ROVER AT DOCK' : 'ROVER TRACKING'
  const statusColor = docked ? '#10b981' : '#64748b'
  const labelX = DOCK_SHORE.x + DOCK_OUTWARD.x * 32
  const labelY = DOCK_SHORE.y - 28 / s - 6
  ctx.textAlign = 'center'
  ctx.textBaseline = 'alphabetic'
  ctx.font = `bold ${11 / s}px ui-monospace, SFMono-Regular, Menlo, monospace`
  ctx.fillStyle = '#e2e8f0'
  ctx.fillText('DOCK-01', labelX, labelY - 24 / s)
  ctx.font = `${9 / s}px ui-monospace, SFMono-Regular, Menlo, monospace`
  ctx.fillStyle = '#64748b'
  ctx.fillText(
    `X ${(DOCK_PAD.x * M_PER_PX).toFixed(1)}  Y ${(DOCK_PAD.y * M_PER_PX).toFixed(1)} m`,
    labelX,
    labelY - 11 / s,
  )
  ctx.fillStyle = statusColor
  ctx.shadowColor = statusColor
  ctx.shadowBlur = 6
  ctx.fillText(`● ${status}`, labelX, labelY)
  ctx.shadowBlur = 0
}

function drawRover(ctx: CanvasRenderingContext2D, sim: Sim, view: View) {
  const r = sim.rover
  const s = view.scale
  const size = clamp(1 / s, 1, 2.5)
  const throttle = clamp((r.speedPxPerSec * M_PER_PX) / 2, 0, 1)
  const lw = (n: number) => n / (s * size)

  ctx.save()
  ctx.translate(r.x, r.y)
  ctx.rotate(r.theta)
  ctx.scale(size, size)

  if (throttle > 0.03) {
    const glow = ctx.createRadialGradient(-18, 0, 0, -18, 0, 22)
    glow.addColorStop(0, `rgba(34, 211, 238, ${0.65 * throttle})`)
    glow.addColorStop(1, 'rgba(34, 211, 238, 0)')
    ctx.fillStyle = glow
    ctx.beginPath()
    ctx.arc(-18, 0, 22, 0, Math.PI * 2)
    ctx.fill()
  }

  ctx.beginPath()
  ctx.moveTo(15, 0)
  ctx.lineTo(7, -8)
  ctx.lineTo(-12, -8)
  ctx.lineTo(-15, -5)
  ctx.lineTo(-15, 5)
  ctx.lineTo(-12, 8)
  ctx.lineTo(7, 8)
  ctx.closePath()
  ctx.shadowColor = '#22d3ee'
  ctx.shadowBlur = 12
  ctx.fillStyle = '#0f172a'
  ctx.fill()
  ctx.shadowBlur = 0
  ctx.lineWidth = lw(1.6)
  ctx.strokeStyle = '#67e8f9'
  ctx.stroke()

  ctx.beginPath()
  ctx.moveTo(9, 0)
  ctx.lineTo(4, -4.5)
  ctx.lineTo(-9, -4.5)
  ctx.lineTo(-9, 4.5)
  ctx.lineTo(4, 4.5)
  ctx.closePath()
  ctx.fillStyle = '#1e293b'
  ctx.fill()
  ctx.lineWidth = lw(1)
  ctx.strokeStyle = '#475569'
  ctx.stroke()

  ctx.fillStyle = '#22d3ee'
  ctx.fillRect(-13, -4, 3, 2)
  ctx.fillRect(-13, 2, 3, 2)

  ctx.beginPath()
  ctx.moveTo(17, 0)
  ctx.lineTo(30, 0)
  ctx.strokeStyle = 'rgba(245, 158, 11, 0.9)'
  ctx.lineWidth = lw(1.5)
  ctx.stroke()
  ctx.beginPath()
  ctx.moveTo(34, 0)
  ctx.lineTo(28, -3.5)
  ctx.lineTo(28, 3.5)
  ctx.closePath()
  ctx.fillStyle = '#f59e0b'
  ctx.fill()
  ctx.restore()
}

function drawScene(ctx: CanvasRenderingContext2D, sim: Sim, view: View, t: number) {
  ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0)
  ctx.fillStyle = '#020617'
  ctx.fillRect(0, 0, view.w, view.h)

  ctx.setTransform(view.dpr * view.scale, 0, 0, view.dpr * view.scale, view.dpr * view.ox, view.dpr * view.oy)
  drawGrid(ctx, view)
  drawLake(ctx, view)
  drawSludge(ctx, sim, view)
  drawObstacles(ctx, sim, view)
  drawBoundary(ctx, sim, view)
  drawPlannedRoute(ctx, sim, view) // Layer 1
  drawDock(ctx, sim, view)
  drawGuidance(ctx, sim, view, t) // Layer 2
  drawRover(ctx, sim, view)
}

/* -------------------------------------------------------------------------- */
/*  TELEMETRY PARSING (Python engine → dashboard)                             */
/* -------------------------------------------------------------------------- */

function parseTelemetry(raw: string): EngineTelemetryUpdate {
  const parsed: unknown = JSON.parse(raw)
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new TypeError('Telemetry message must be a JSON object')
  }
  const root = parsed as Record<string, unknown>
  const nested = root.data
  const rec =
    root.event === 'TELEMETRY_UPDATE' && nested && typeof nested === 'object' && !Array.isArray(nested)
      ? { ...root, ...(nested as Record<string, unknown>) }
      : root
  const pick = (...keys: string[]) => {
    for (const k of keys) {
      const v = rec[k]
      const n = typeof v === 'number' ? v : typeof v === 'string' ? Number(v) : Number.NaN
      if (Number.isFinite(n)) return n
    }
    return undefined
  }
  const out: EngineTelemetryUpdate = {}
  const battery = pick('battery', 'bat', 'batt', 'soc')
  const heading = pick('rover_yaw', 'heading', 'hdg', 'yaw')
  if (battery !== undefined) out.battery = clamp(battery, 0, 100)
  if (heading !== undefined) out.heading = heading
  if (typeof rec.imu_connected === 'boolean') out.imuConnected = rec.imu_connected
  const areaCoveredPct = pick('area_covered_pct')
  if (areaCoveredPct !== undefined) out.areaCoveredPct = clamp(areaCoveredPct, 0, 100)
  if (typeof rec.vision_state === 'string' && rec.vision_state.trim()) out.visionState = rec.vision_state
  const confirmFrames = pick('confirm_frames')
  if (confirmFrames !== undefined) out.confirmFrames = Math.max(0, Math.floor(confirmFrames))
  const turbidity = pick('turbidity', 'turb')
  const speed = pick('speed', 'spd', 'v')
  const pitch = pick('pitch')
  const ultrasonicDistanceCm = pick('ultrasonic_distance_cm')
  if (turbidity !== undefined) out.turbidity = clamp(turbidity, 0, 100)
  if (speed !== undefined) out.speed = Math.max(0, speed)
  if (pitch !== undefined) out.pitch = pitch
  if (ultrasonicDistanceCm !== undefined) out.ultrasonicDistanceCm = Math.max(0, ultrasonicDistanceCm)

  const x = pick('x')
  const y = pick('y')
  if (x !== undefined && y !== undefined) {
    out.roverPos = { x, y }
  } else {
    const position = rec.rover_pos
    if (Array.isArray(position) && position.length >= 2) {
      const x = Number(position[0])
      const y = Number(position[1])
      if (Number.isFinite(x) && Number.isFinite(y)) out.roverPos = { x, y }
    } else if (position && typeof position === 'object') {
      const coordinates = position as Record<string, unknown>
      const x = Number(coordinates.x)
      const y = Number(coordinates.y)
      if (Number.isFinite(x) && Number.isFinite(y)) out.roverPos = { x, y }
    }
  }

  const fsmMode = rec.nav_state ?? rec.mode ?? rec.fsm_mode
  if (typeof fsmMode === 'string' && fsmMode.trim()) out.fsmMode = fsmMode
  const command = rec.motor_cmd ?? rec.cmd
  if (typeof command === 'string' && command.trim()) out.command = command
  if (typeof rec.nav_state === 'string' && rec.nav_state.trim()) out.navState = rec.nav_state
  if (typeof rec.clearance === 'string' && rec.clearance.trim()) out.clearance = rec.clearance
  const heartbeat = pick('heartbeat_ms')
  if (heartbeat !== undefined) out.heartbeatMs = heartbeat
  const trashCount = pick('trash_count')
  if (trashCount !== undefined) out.trashCount = Math.max(0, Math.floor(trashCount))
  const obstacleCount = pick('obstacle_count')
  if (obstacleCount !== undefined) out.obstacleCount = Math.max(0, Math.floor(obstacleCount))
  const totalWaypoints = pick('total_waypoints')
  if (totalWaypoints !== undefined) out.totalWaypoints = Math.max(0, Math.floor(totalWaypoints))
  if (Array.isArray(rec.detections)) {
    const detections: VisionDetection[] = []
    for (const item of rec.detections) {
      if (!item || typeof item !== 'object') continue
      const det = item as Record<string, unknown>
      const label = String(det.label ?? '')
      const conf = Number(det.conf)
      const box = det.box
      if (!label || !Number.isFinite(conf) || !Array.isArray(box) || box.length < 4) continue
      const ymin = Number(box[0])
      const xmin = Number(box[1])
      const ymax = Number(box[2])
      const xmax = Number(box[3])
      if (![ymin, xmin, ymax, xmax].every(Number.isFinite)) continue
      detections.push({ label, conf, box: [ymin, xmin, ymax, xmax] })
    }
    out.detections = detections
  }

  const snapshots = rec.evidence_snapshots
  if (Array.isArray(snapshots)) {
    out.evidenceSnapshots = snapshots.flatMap((snapshot) => {
      if (typeof snapshot === 'string') return [snapshot]
      if (!snapshot || typeof snapshot !== 'object') return []
      const item = snapshot as Record<string, unknown>
      const path = item.url ?? item.path ?? item.image_url
      return typeof path === 'string' ? [path] : []
    })
  } else if (typeof snapshots === 'string') {
    out.evidenceSnapshots = [snapshots]
  }

  const targetIdx = pick('target_idx', 'targetIndex')
  if (targetIdx !== undefined) out.targetIndex = Math.max(0, Math.floor(targetIdx))

  if (typeof rec.phase === 'string' && rec.phase.trim()) out.phase = rec.phase

  if (Array.isArray(rec.waypoints)) {
    const mapped: Pt[] = []
    for (const item of rec.waypoints) {
      if (!item || typeof item !== 'object') continue
      const wp = item as Record<string, unknown>
      const wx = Number(wp.x)
      const wy = Number(wp.y)
      if (!Number.isFinite(wx) || !Number.isFinite(wy)) continue
      mapped.push({ x: wx / M_PER_PX, y: wy / M_PER_PX })
    }
    if (mapped.length > 0 || rec.phase === 'RETURNING_TO_DOCK' || rec.phase === 'SURVEILLANCE') {
      out.waypoints = mapped
    }
  }

  if (Array.isArray(rec.confirmed_obstacles)) {
    const mapped: Pt[] = []
    for (const item of rec.confirmed_obstacles) {
      if (!item || typeof item !== 'object') continue
      const obstacle = item as Record<string, unknown>
      const x = Number(obstacle.x)
      const y = Number(obstacle.y)
      if (Number.isFinite(x) && Number.isFinite(y)) mapped.push({ x: x / M_PER_PX, y: y / M_PER_PX })
    }
    out.mappedObstacles = mapped
  }

  return out
}

interface Hardware {
  logSeq: number
  telemetry: Telemetry
}

function createHardware(): Hardware {
  return { logSeq: 0, telemetry: { ...EMPTY_TELEMETRY } }
}

/* -------------------------------------------------------------------------- */
/*  UI PRIMITIVES                                                             */
/* -------------------------------------------------------------------------- */

const glass = 'border border-slate-800 bg-slate-900/80 backdrop-blur-md shadow-2xl'
const mono = 'font-mono'

type IconType = ComponentType<{ className?: string }>

interface ToolButtonProps {
  icon: IconType
  label: string
  onClick: () => void
  active?: boolean
  disabled?: boolean
  tone?: 'cyan' | 'amber' | 'blue' | 'red' | 'emerald'
}

const TONES: Record<NonNullable<ToolButtonProps['tone']>, string> = {
  cyan: 'bg-cyan-500/15 text-cyan-300 ring-1 ring-cyan-500/40',
  amber: 'bg-amber-500/15 text-amber-300 ring-1 ring-amber-500/40',
  blue: 'bg-blue-500/15 text-blue-300 ring-1 ring-blue-500/40',
  red: 'bg-red-500/20 text-red-300 ring-1 ring-red-500/50',
  emerald: 'bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/40',
}

function ToolButton({ icon: Icon, label, onClick, active, disabled, tone = 'cyan' }: ToolButtonProps) {
  return (
    <button
      type="button"
      title={label}
      aria-label={label}
      aria-pressed={active}
      disabled={disabled}
      onClick={onClick}
      className={`flex size-9 shrink-0 items-center justify-center rounded-lg transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400 disabled:cursor-not-allowed disabled:opacity-35 ${
        active ? TONES[tone] : 'text-slate-400 hover:bg-slate-800 hover:text-slate-100'
      }`}
    >
      <Icon className="size-[18px]" />
    </button>
  )
}

function Divider() {
  return <div className="mx-0.5 h-6 w-px shrink-0 bg-slate-800" aria-hidden="true" />
}

function Switch({ checked, onChange, label }: { checked: boolean; onChange: (v: boolean) => void; label: string }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      onClick={() => onChange(!checked)}
      className={`relative h-6 w-11 shrink-0 rounded-full border transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400 ${
        checked ? 'border-cyan-400/60 bg-cyan-500/30' : 'border-slate-700 bg-slate-800'
      }`}
    >
      <span
        className={`absolute top-0.5 left-0.5 size-4 rounded-full transition-transform ${
          checked ? 'translate-x-5 bg-cyan-300 shadow-[0_0_8px_rgba(34,211,238,0.9)]' : 'bg-slate-500'
        }`}
      />
    </button>
  )
}

/* ---- telemetry module cards ---- */

function ModuleCard({ icon: Icon, title, connected, children }: { icon: IconType; title: string; connected: boolean; children: React.ReactNode }) {
  return (
    <section className={`${glass} h-full w-full rounded-xl p-3`} aria-label={title}>
      <header className="mb-2 flex items-center justify-between">
        <div className={`${mono} flex items-center gap-1.5 text-sm font-semibold tracking-widest text-slate-400`}>
          <Icon className="size-3.5 text-cyan-400" />
          {title}
        </div>
        <span
          className={`${mono} rounded px-1.5 py-0.5 text-xs tracking-wider ${
            connected ? 'bg-emerald-500/15 text-emerald-300' : 'bg-slate-800 text-slate-500'
          }`}
        >
          {connected ? 'LIVE' : 'NO LINK'}
        </span>
      </header>
      {children}
    </section>
  )
}

function BatteryCard({ telemetry }: { telemetry: Telemetry }) {
  const v = telemetry.battery
  const color = v < 15 ? '#ef4444' : v < 40 ? '#f59e0b' : '#10b981'
  return (
    <ModuleCard icon={Battery} title="BMS // BATTERY" connected={telemetry.connected}>
      <div className="flex items-end justify-between">
        <span className={`${mono} text-2xl font-bold tabular-nums`} style={{ color: telemetry.connected ? color : '#475569' }}>
          {telemetry.connected ? v.toFixed(0) : '--'}
          <span className="ml-0.5 text-sm text-slate-500">%</span>
        </span>
        <span className={`${mono} text-sm text-slate-500`}>{v < 15 ? 'CRITICAL' : v < 40 ? 'LOW' : 'NOMINAL'}</span>
      </div>
      <div
        className="mt-2 h-2.5 overflow-hidden rounded-full bg-slate-800"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(v)}
        aria-label="Battery charge"
      >
        <div
          className="h-full rounded-full transition-all duration-500"
          style={{ width: `${telemetry.connected ? v : 0}%`, backgroundColor: color, boxShadow: `0 0 12px ${color}` }}
        />
      </div>
    </ModuleCard>
  )
}

function UltrasonicCard({ telemetry }: { telemetry: Telemetry }) {
  const distance = telemetry.ultrasonicDistanceCm
  const color = distance !== null && distance < 20 ? '#ef4444' : distance !== null && distance < 50 ? '#f59e0b' : '#22d3ee'
  return (
    <ModuleCard icon={Gauge} title="ULTRASONIC // RANGE" connected={telemetry.connected}>
      <div className="flex items-baseline gap-2">
        <span className={`${mono} text-3xl font-bold tabular-nums`} style={{ color: telemetry.connected && distance !== null ? color : '#475569' }}>
          {telemetry.connected && distance !== null ? distance.toFixed(1) : '--.-'}
        </span>
        <span className={`${mono} text-xs tracking-widest text-slate-500`}>CM</span>
      </div>
      <div className={`${mono} mt-1 text-sm text-slate-500`}>
        {distance !== null && distance < 20 ? 'OBSTACLE RANGE' : 'LIVE RANGE TELEMETRY'}
      </div>
    </ModuleCard>
  )
}

const CARDINALS = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']

function HeadingCard({ telemetry }: { telemetry: Telemetry }) {
  const h = telemetry.heading
  const hNorm = ((h % 360) + 360) % 360
  const cardinal = CARDINALS[Math.round(hNorm / 22.5) % 16]
  return (
    <ModuleCard icon={Compass} title="IMU // HEADING" connected={telemetry.connected}>
      <div className="flex items-center gap-4">
        <svg width="68" height="68" viewBox="0 0 68 68" role="img" aria-label={`Heading ${h.toFixed(1)} degrees`}>
          <circle cx="34" cy="34" r="30" fill="none" stroke="#1e293b" strokeWidth="1.5" />
          <g
            style={{
              transform: `rotate(${-h}deg)`,
              transformOrigin: '34px 34px',
            }}
          >
            {Array.from({ length: 12 }, (_, i) => (
              <line
                key={i}
                x1="34"
                y1="5"
                x2="34"
                y2={i % 3 === 0 ? 11 : 8}
                stroke={i === 0 ? '#ef4444' : '#64748b'}
                strokeWidth={i % 3 === 0 ? 1.6 : 1}
                transform={`rotate(${i * 30} 34 34)`}
              />
            ))}
            <text x="34" y="22" textAnchor="middle" fontSize="8" fontWeight="700" fill="#ef4444" className={mono}>
              N
            </text>
          </g>
          <path d="M34 2 L30 -3 L38 -3 Z" transform="translate(0 6)" fill="#22d3ee" />
          <circle cx="34" cy="34" r="2.5" fill="#22d3ee" />
        </svg>
        <div>
          <div className={`${mono} text-3xl font-bold tabular-nums`} style={{ color: telemetry.connected ? '#e2e8f0' : '#475569' }}>
            {telemetry.connected ? h.toFixed(1) : '---'}
            <span className="text-base font-semibold text-slate-500">°</span>
          </div>
          <div className={`${mono} text-sm tracking-widest text-cyan-400`}>{telemetry.connected ? cardinal : 'NO SIGNAL'}</div>
          <div className="mt-1 text-sm font-bold text-cyan-400">YAW: {h.toFixed(1)}°</div>
          <div
            className={`mt-1 inline-flex rounded px-2 py-1 text-xs font-bold tracking-wide ${
              telemetry.imuConnected ? 'bg-emerald-500/20 text-emerald-300' : 'bg-amber-500/20 text-amber-200'
            }`}
          >
            {telemetry.imuConnected ? '🟢 LIVE HARDWARE IMU' : '🟡 SIMULATED DEAD-RECKONING'}
          </div>
        </div>
      </div>
    </ModuleCard>
  )
}

/* -------------------------------------------------------------------------- */
/*  MAIN COMPONENT                                                            */
/* -------------------------------------------------------------------------- */

function TurbidityCard({ telemetry }: { telemetry: Telemetry }) {
  const v = telemetry.turbidity
  const color = v > TURBIDITY_ALERT_PCT ? '#ef4444' : v > 45 ? '#f59e0b' : '#22d3ee'
  return (
    <ModuleCard icon={Droplets} title="TURBIDITY // WATER" connected={telemetry.connected}>
      <div className="flex items-end justify-between">
        <span className={`${mono} text-2xl font-bold tabular-nums`} style={{ color: telemetry.connected ? color : '#475569' }}>
          {telemetry.connected ? v.toFixed(0) : '--'}
          <span className="ml-0.5 text-sm text-slate-500">%</span>
        </span>
        <span className={`${mono} text-sm text-slate-500`}>{v > TURBIDITY_ALERT_PCT ? 'SLUDGE ALERT' : v > 45 ? 'ELEVATED' : 'CLEAR'}</span>
      </div>
      <div
        className="relative mt-2 h-2.5 overflow-hidden rounded-full bg-slate-800"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(v)}
        aria-label="Water turbidity"
      >
        <div
          className="h-full rounded-full transition-all duration-500"
          style={{ width: `${telemetry.connected ? v : 0}%`, backgroundColor: color, boxShadow: `0 0 12px ${color}` }}
        />
        <div className="absolute inset-y-0 w-px bg-red-400/70" style={{ left: `${TURBIDITY_ALERT_PCT}%` }} aria-hidden="true" />
      </div>
    </ModuleCard>
  )
}

function VisionStatusBanner({
  heartbeatMs,
  nowMs,
  navState,
  clearance,
  trashCount,
  obstacleCount,
  motorCmd,
  linked,
}: {
  heartbeatMs: number
  nowMs: number
  navState: string
  clearance: string
  trashCount: number
  obstacleCount: number
  motorCmd: string
  linked: boolean
}) {
  const live = linked && heartbeatMs > 0 && nowMs - heartbeatMs < 1500
  const unsafe = clearance === 'UNSAFE_OBSTACLE'
  const trash = clearance === 'TRASH_DETECTED'
  const badge = unsafe
    ? { cls: 'animate-pulse border-rose-500/70 bg-rose-500/20 text-rose-200', text: '[OBSTACLE DETECTED // HALT & BYPASS]' }
    : trash
      ? { cls: 'border-amber-500/60 bg-amber-500/15 text-amber-200', text: '[TRASH IDENTIFIED // COLLECTING]' }
      : { cls: 'border-emerald-500/60 bg-emerald-500/15 text-emerald-200', text: '[PATH CLEAR // SAFE TO ADVANCE]' }
  return (
    <div className="pointer-events-none absolute inset-x-1 top-1 z-10 flex flex-col gap-1">
      <div className="flex flex-wrap items-center gap-1">
        <span className={`${mono} flex items-center gap-1 rounded border px-1.5 py-0.5 text-xs tracking-wider ${live ? 'border-emerald-500/50 bg-emerald-500/15 text-emerald-300' : 'border-rose-500/50 bg-rose-500/15 text-rose-300'}`}>
          <span className={`size-1.5 rounded-full ${live ? 'animate-pulse bg-emerald-400' : 'bg-rose-400'}`} />
          BACKEND {live ? 'HEARTBEAT' : 'OFFLINE'}
        </span>
        <span className={`${mono} rounded border border-cyan-500/40 bg-slate-950/80 px-1.5 py-0.5 text-xs tracking-wider text-cyan-200`}>
          NAV {navState || 'IDLE'}
        </span>
        <span className={`${mono} rounded border px-1.5 py-0.5 text-xs tracking-wider ${badge.cls}`}>{badge.text}</span>
      </div>
      <div className={`${mono} flex flex-wrap gap-1 text-xs tracking-wider`}>
        <span className="rounded bg-slate-950/80 px-1.5 py-0.5 text-lime-300">TRASH {trashCount}</span>
        <span className="rounded bg-slate-950/80 px-1.5 py-0.5 text-orange-300">OBS {obstacleCount}</span>
        <span className="rounded bg-slate-950/80 px-1.5 py-0.5 text-cyan-200">MOTOR {motorCmd}</span>
      </div>
    </div>
  )
}

function DetectionOverlay({ detections }: { detections: VisionDetection[] }) {
  return (
    <div className="pointer-events-none absolute inset-0">
      {detections.map((det, index) => {
        const [ymin, xmin, ymax, xmax] = det.box
        const obstacle = det.label.toUpperCase() === 'OBSTACLE'
        const left = `${Math.min(xmin, xmax) * 100}%`
        const top = `${Math.min(ymin, ymax) * 100}%`
        const width = `${Math.abs(xmax - xmin) * 100}%`
        const height = `${Math.abs(ymax - ymin) * 100}%`
        return (
          <div
            key={`${det.label}-${index}`}
            className={`absolute border-2 ${obstacle ? 'border-orange-400 bg-orange-500/15' : 'border-lime-400 bg-lime-400/10'}`}
            style={{ left, top, width, height }}
          >
            <span
              className={`${mono} absolute -top-4 left-0 whitespace-nowrap rounded px-1 text-xs font-bold ${
                obstacle ? 'bg-orange-500 text-slate-950' : 'bg-lime-400 text-slate-950'
              }`}
            >
              {det.label} {(det.conf * 100).toFixed(0)}%
            </span>
          </div>
        )
      })}
    </div>
  )
}

const LOG_TONE: Record<LogLevel, string> = {
  info: 'text-slate-300',
  tx: 'text-cyan-300',
  alert: 'text-rose-300',
  ok: 'text-emerald-300',
}

type ResizeEdge = 'n' | 'ne' | 'e' | 'se' | 's' | 'sw' | 'w' | 'nw'

const RESIZE_HANDLES: { edge: ResizeEdge; className: string; cursor: string }[] = [
  { edge: 'n', className: 'top-0 left-3 right-3 h-2 -translate-y-1/2', cursor: 'ns-resize' },
  { edge: 'ne', className: 'top-0 right-0 size-3 -translate-y-1/2 translate-x-1/2', cursor: 'nesw-resize' },
  { edge: 'e', className: 'top-3 right-0 bottom-3 w-2 translate-x-1/2', cursor: 'ew-resize' },
  { edge: 'se', className: 'right-0 bottom-0 size-3 translate-x-1/2 translate-y-1/2', cursor: 'nwse-resize' },
  { edge: 's', className: 'right-3 bottom-0 left-3 h-2 translate-y-1/2', cursor: 'ns-resize' },
  { edge: 'sw', className: 'bottom-0 left-0 size-3 -translate-x-1/2 translate-y-1/2', cursor: 'nesw-resize' },
  { edge: 'w', className: 'top-3 bottom-3 left-0 w-2 -translate-x-1/2', cursor: 'ew-resize' },
  { edge: 'nw', className: 'top-0 left-0 size-3 -translate-x-1/2 -translate-y-1/2', cursor: 'nwse-resize' },
]

function ResizablePanel({
  label,
  initialWidth,
  initialHeight,
  minWidth = 160,
  minHeight = 64,
  maxWidth = 1200,
  maxHeight = 1000,
  className = '',
  style,
  height,
  resizeEnabled = true,
  position = 'relative',
  children,
}: {
  label: string
  initialWidth: number
  initialHeight: number
  minWidth?: number
  minHeight?: number
  maxWidth?: number
  maxHeight?: number
  className?: string
  style?: CSSProperties
  height?: number
  resizeEnabled?: boolean
  position?: CSSProperties['position']
  children: ReactNode
}) {
  const [size, setSize] = useState({ width: initialWidth, height: initialHeight })
  const resizeRef = useRef<{
    pointerId: number
    edge: ResizeEdge
    x: number
    y: number
    width: number
    height: number
  } | null>(null)

  const resize = (edge: ResizeEdge, dx: number, dy: number, width: number, height: number) => {
    const horizontal = edge.includes('e') ? dx : edge.includes('w') ? -dx : 0
    const vertical = edge.includes('s') ? dy : edge.includes('n') ? -dy : 0
    setSize({
      width: Math.min(Math.max(width + horizontal, minWidth), Math.min(maxWidth, window.innerWidth - 24)),
      height: Math.min(Math.max(height + vertical, minHeight), Math.min(maxHeight, window.innerHeight - 24)),
    })
  }

  return (
    <div
      className={`min-w-0 flex-none ${className}`}
      style={resizeEnabled
        ? { position, ...style, width: size.width, height: height ?? size.height }
        : { position, ...style }}
    >
      {children}
      {resizeEnabled && RESIZE_HANDLES.map(({ edge, className: handleClass, cursor }) => (
        <button
          key={edge}
          type="button"
          aria-label={`Resize ${label} from ${edge} edge`}
          title={`Drag ${edge} edge to resize`}
          onPointerDown={(event) => {
            event.preventDefault()
            event.stopPropagation()
            const bounds = event.currentTarget.parentElement?.getBoundingClientRect()
            event.currentTarget.setPointerCapture(event.pointerId)
            resizeRef.current = {
              pointerId: event.pointerId,
              edge,
              x: event.clientX,
              y: event.clientY,
              width: bounds?.width ?? size.width,
              height: bounds?.height ?? size.height,
            }
          }}
          onPointerMove={(event) => {
            const start = resizeRef.current
            if (!start || start.pointerId !== event.pointerId) return
            resize(start.edge, event.clientX - start.x, event.clientY - start.y, start.width, start.height)
          }}
          onPointerUp={(event) => {
            if (resizeRef.current?.pointerId === event.pointerId) resizeRef.current = null
          }}
          onPointerCancel={(event) => {
            if (resizeRef.current?.pointerId === event.pointerId) resizeRef.current = null
          }}
          onKeyDown={(event) => {
            const step = event.shiftKey ? 48 : 16
            const bounds = event.currentTarget.parentElement?.getBoundingClientRect()
            const width = bounds?.width ?? size.width
            const height = bounds?.height ?? size.height
            if (event.key === 'ArrowRight') resize(edge, step, 0, width, height)
            else if (event.key === 'ArrowLeft') resize(edge, -step, 0, width, height)
            else if (event.key === 'ArrowDown') resize(edge, 0, step, width, height)
            else if (event.key === 'ArrowUp') resize(edge, 0, -step, width, height)
            else return
            event.preventDefault()
            event.stopPropagation()
          }}
          className={`group pointer-events-auto absolute z-30 rounded-sm bg-cyan-400/0 transition-colors hover:bg-cyan-400/20 focus-visible:bg-cyan-400/20 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-cyan-400 touch-none ${handleClass}`}
          style={{ cursor }}
        >
          <span
            className={`pointer-events-none absolute rounded-full bg-slate-400/50 transition-colors group-hover:bg-cyan-300 ${
              edge.length === 1
                ? edge === 'n' || edge === 's'
                  ? 'top-1/2 left-1/2 h-px w-5 -translate-x-1/2 -translate-y-1/2'
                  : 'top-1/2 left-1/2 h-5 w-px -translate-x-1/2 -translate-y-1/2'
                : 'top-1/2 left-1/2 size-1.5 -translate-x-1/2 -translate-y-1/2'
            }`}
            aria-hidden="true"
          />
        </button>
      ))}
    </div>
  )
}

interface BusTerminalProps {
  logs: LogLine[]
  open: boolean
  onToggle: () => void
  onClear: () => void
  className?: string
}

function BusTerminal({ logs, open, onToggle, onClear, className }: BusTerminalProps) {
  const bodyRef = useRef<HTMLDivElement>(null)
  const stickToBottom = useRef(true)

  useEffect(() => {
    const el = bodyRef.current
    if (open && el && stickToBottom.current) el.scrollTop = el.scrollHeight
  }, [logs, open])

  return (
    <section
      aria-label="Tactical bus terminal"
      className={`${glass} pointer-events-auto h-full w-full overflow-hidden rounded-xl ${className ?? ''}`}
    >
      <header className="flex items-center justify-between gap-2 px-3 py-1.5">
        <div className={`${mono} flex items-center gap-2 text-sm font-semibold tracking-widest text-slate-300`}>
          <Terminal className="size-3.5 text-cyan-400" />
          TACTICAL BUS
          <span
            className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-xs text-emerald-300"
          >
            LIVE
          </span>
        </div>
        <div className="flex items-center gap-1">
          <span className={`${mono} mr-1 text-sm text-slate-500 tabular-nums`}>{logs.length} LINES</span>
          <button
            type="button"
            aria-label="Clear terminal"
            title="Clear terminal"
            onClick={onClear}
            className="rounded p-1 text-slate-500 hover:bg-slate-800 hover:text-slate-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
          >
            <Trash2 className="size-3.5" />
          </button>
          <button
            type="button"
            aria-label={open ? 'Collapse terminal' : 'Expand terminal'}
            aria-expanded={open}
            onClick={onToggle}
            className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
          >
            {open ? <ChevronDown className="size-4" /> : <ChevronUp className="size-4" />}
          </button>
        </div>
      </header>
      {open && (
        <div
          ref={bodyRef}
          role="log"
          aria-label="Bus log"
          onScroll={(e) => {
            const el = e.currentTarget
            stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 32
          }}
          className="h-40 overflow-y-auto border-t border-slate-800 bg-slate-950/60 px-3 py-2 font-mono text-sm leading-6 select-text"
        >
          {logs.length === 0 && <div className="text-slate-600">Awaiting core telemetry or a ground-control command.</div>}
          {logs.map((line) => (
            <div key={line.id} className={`whitespace-pre-wrap break-words ${LOG_TONE[line.level]}`}>
              <span className={line.src === 'LIVE' ? 'text-emerald-400' : 'text-cyan-400'}>
                [{line.src} {line.time}]
              </span>{' '}
              <span className="font-semibold">{line.tag}</span> {'->'} {line.message}
            </div>
          ))}
        </div>
      )}
    </section>
  )
}

interface ModulesState {
  imu: boolean
  ultrasonic: boolean
  bms: boolean
  turbidity: boolean
}

function HistoryPanel({
  missions,
  onClose,
  onDelete,
  onReassign,
  onOpenLake,
}: {
  missions: MissionLog[]
  onClose: () => void
  onDelete: (id: string) => void
  onReassign: (mission: MissionLog) => void
  onOpenLake: () => void
}) {
  return (
    <div className="pointer-events-auto absolute inset-0 z-40 flex flex-col bg-slate-950/95">
      <div className="flex items-center justify-center px-4 pt-4">
        <button
          type="button"
          onClick={onOpenLake}
          className={`${mono} rounded-xl border border-cyan-400/50 bg-cyan-500/15 px-6 py-3 text-sm font-bold tracking-widest text-cyan-100 hover:bg-cyan-500/25 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400`}
        >
          GLOBAL LAKE MANAGER
        </button>
      </div>
      <header className="flex items-center justify-between px-4 py-3">
        <h2 className={`${mono} text-sm font-bold tracking-widest text-slate-100`}>MISSION HISTORY</h2>
        <button
          type="button"
          onClick={onClose}
          className={`${mono} rounded-lg border border-slate-700 px-3 py-1.5 text-xs tracking-wider text-slate-300 hover:text-cyan-200`}
        >
          BACK
        </button>
      </header>
      <div className="grid flex-1 auto-rows-min grid-cols-1 gap-3 overflow-y-auto px-4 pb-6 md:grid-cols-2 xl:grid-cols-3">
        {missions.length === 0 && (
          <p className={`${mono} text-sm text-slate-500`}>No missions logged yet. Finish or abort a run to write mission_history.json.</p>
        )}
        {missions.map((mission) => {
          const tone = statusTone(mission.status)
          return (
            <article key={mission.id} className={`${glass} rounded-xl p-3`}>
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className={`${mono} text-3xl font-bold tabular-nums text-slate-100`}>{mission.areaCoveredPct.toFixed(0)}%</div>
                  <div className={`${mono} text-[10px] tracking-widest text-slate-500`}>AREA COVERED</div>
                </div>
                <span className={`${mono} rounded px-2 py-1 text-[10px] font-bold tracking-wider ${tone.badge}`}>{mission.status}</span>
              </div>
              <div className={`${mono} mt-2 truncate text-[10px] text-slate-500`}>{mission.id.slice(0, 8)} · {mission.finishedAt.slice(0, 19).replace('T', ' ')}</div>
              <div className="mt-2 flex gap-2 overflow-x-auto">
                {mission.evidence.length === 0 && <div className={`${mono} text-xs text-slate-600`}>No evidence images</div>}
                {mission.evidence.slice(0, 4).map((path) => (
                  <a key={path} href={evidenceSrc(path)} target="_blank" rel="noreferrer" className="block h-16 w-24 shrink-0 overflow-hidden rounded border border-slate-700">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={evidenceSrc(path)} alt="Mission evidence" className="h-full w-full object-cover" />
                  </a>
                ))}
              </div>
              <div className="mt-3 flex gap-2">
                {mission.areaCoveredPct < 85 && (
                  <button
                    type="button"
                    onClick={() => onReassign(mission)}
                    className={`${mono} rounded-lg bg-cyan-500/20 px-3 py-1.5 text-xs font-bold tracking-wider text-cyan-200`}
                  >
                    REASSIGN
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => onDelete(mission.id)}
                  className={`${mono} rounded-lg bg-rose-500/15 px-3 py-1.5 text-xs font-bold tracking-wider text-rose-300`}
                >
                  DELETE
                </button>
              </div>
            </article>
          )
        })}
      </div>
    </div>
  )
}

function LakeManager({
  missions,
  onBack,
  onAssign,
}: {
  missions: MissionLog[]
  onBack: () => void
  onAssign: (polygonPx: Pt[]) => void
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const view = useRef(createView()).current
  const dockSim = useRef(createSim()).current
  const draftRef = useRef<Pt[]>([])
  const closedRef = useRef(false)
  const missionsRef = useRef(missions)
  missionsRef.current = missions
  const [draft, setDraft] = useState<Pt[]>([])
  const [notice, setNotice] = useState<string | null>(null)

  const commit = (next: Pt[], isClosed: boolean) => {
    draftRef.current = next
    closedRef.current = isClosed
    setDraft(next)
  }

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const parent = canvas.parentElement
    if (!parent) return
    const resize = () => {
      const rect = parent.getBoundingClientRect()
      const dpr = Math.min(window.devicePixelRatio || 1, 3)
      view.w = rect.width
      view.h = rect.height
      view.dpr = dpr
      canvas.width = Math.max(1, Math.round(rect.width * dpr))
      canvas.height = Math.max(1, Math.round(rect.height * dpr))
      if (!view.ready && rect.width > 0) {
        view.ox = rect.width / 2
        view.oy = rect.height / 2
        view.ready = true
      }
    }
    resize()
    const observer = new ResizeObserver(resize)
    observer.observe(parent)
    const ctx = canvas.getContext('2d')
    let raf = 0
    const loop = () => {
      if (ctx) {
        updateView(view)
        ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0)
        ctx.fillStyle = '#020617'
        ctx.fillRect(0, 0, view.w, view.h)
        ctx.setTransform(view.dpr * view.scale, 0, 0, view.dpr * view.scale, view.dpr * view.ox, view.dpr * view.oy)
        drawGrid(ctx, view)
        drawLake(ctx, view)
        drawDock(ctx, dockSim, view)
        for (const mission of missionsRef.current) {
          const poly = metersToWorld(mission.polygon)
          if (poly.length < 3) continue
          const tone = statusTone(mission.status)
          ctx.beginPath()
          ctx.moveTo(poly[0].x, poly[0].y)
          for (let i = 1; i < poly.length; i++) ctx.lineTo(poly[i].x, poly[i].y)
          ctx.closePath()
          ctx.fillStyle = tone.fill
          ctx.fill()
          ctx.strokeStyle = tone.stroke
          ctx.lineWidth = 2 / view.scale
          ctx.stroke()
        }
        const pts = draftRef.current
        if (pts.length > 0) {
          ctx.beginPath()
          ctx.moveTo(pts[0].x, pts[0].y)
          for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y)
          if (closedRef.current) ctx.closePath()
          ctx.strokeStyle = '#22d3ee'
          ctx.lineWidth = 2 / view.scale
          ctx.stroke()
          if (closedRef.current) {
            ctx.fillStyle = 'rgba(34,211,238,0.12)'
            ctx.fill()
          }
        }
      }
      raf = requestAnimationFrame(loop)
    }
    raf = requestAnimationFrame(loop)
    const onWheel = (event: WheelEvent) => {
      event.preventDefault()
      const rect = canvas.getBoundingClientRect()
      const delta = event.deltaY * (event.deltaMode === 1 ? 16 : 1)
      zoomAt(view, Math.exp(-delta * 0.0016), event.clientX - rect.left, event.clientY - rect.top)
    }
    canvas.addEventListener('wheel', onWheel, { passive: false })
    return () => {
      cancelAnimationFrame(raf)
      observer.disconnect()
      canvas.removeEventListener('wheel', onWheel)
    }
  }, [dockSim, view])

  const onPointerDown = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (event.button !== 0 || closedRef.current) return
    const rect = event.currentTarget.getBoundingClientRect()
    const world = screenToWorld(view, event.clientX - rect.left, event.clientY - rect.top)
    const current = draftRef.current
    if (current.length >= 3 && dist(world, current[0]) * view.scale <= SNAP_RADIUS_SCREEN_PX) {
      commit(current, true)
      setNotice('Polygon closed')
      return
    }
    const blocked = zoneBlocked(world, missionsRef.current)
    if (blocked) {
      setNotice(blocked)
      return
    }
    commit([...current, world], false)
    setNotice(null)
  }

  return (
    <div className="pointer-events-auto absolute inset-0 z-40 flex flex-col bg-slate-950">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-3">
        <h2 className={`${mono} text-sm font-bold tracking-widest text-slate-100`}>GLOBAL LAKE MANAGER</h2>
        <div className="flex flex-wrap gap-2">
          <button type="button" onClick={() => { commit([], false); setNotice('Draft cleared') }} className={`${mono} rounded-lg border border-slate-600 px-3 py-1.5 text-xs font-bold tracking-wider text-slate-200`}>CLEAR</button>
          <button type="button" onClick={() => { commit(draftRef.current.slice(0, -1), false); setNotice('Last vertex removed') }} className={`${mono} rounded-lg border border-slate-600 px-3 py-1.5 text-xs font-bold tracking-wider text-slate-200`}>REMOVE</button>
          <button type="button" onClick={onBack} className={`${mono} rounded-lg border border-slate-600 px-3 py-1.5 text-xs font-bold tracking-wider text-slate-200`}>BACK</button>
          <button
            type="button"
            onClick={() => {
              const pts = draftRef.current
              if (pts.length < 3) {
                setNotice('Draw at least 3 vertices on unassigned water')
                return
              }
              commit(pts, true)
              onAssign(pts)
            }}
            className={`${mono} rounded-lg bg-cyan-500/25 px-3 py-1.5 text-xs font-bold tracking-wider text-cyan-100`}
          >
            ASSIGN TASK
          </button>
        </div>
      </div>
      <div className="relative min-h-0 flex-1">
        <canvas ref={canvasRef} className="absolute inset-0 h-full w-full touch-none" aria-label="Global lake manager" onPointerDown={onPointerDown} />
        <div className={`${mono} pointer-events-none absolute bottom-3 left-3 text-xs text-slate-400`}>
          Green completed · Orange partial · Red aborted · Click open water to draw
          {notice ? ` · ${notice}` : ''}
          {draft.length > 0 ? ` · ${draft.length} vertices` : ''}
        </div>
      </div>
    </div>
  )
}

export default function HydroNavTacticalOS() {
  const [sim] = useState(createSim)
  const [view] = useState(createView)
  const [canvasEl, setCanvasEl] = useState<HTMLCanvasElement | null>(null)

  const [snap, setSnap] = useState<Snapshot>(() => buildSnapshot(sim, view))
  const [tool, setTool] = useState<Tool>('PAN')
  const [notice, setNotice] = useState<string | null>(null)
  const [confirmClear, setConfirmClear] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [drag] = useState<{ current: null | { sx: number; sy: number; ox: number; oy: number; pan: boolean; moved: boolean } }>(() => ({ current: null }))
  const [timers] = useState<{ notice: ReturnType<typeof setTimeout> | null; confirm: ReturnType<typeof setTimeout> | null }>(() => ({
    notice: null,
    confirm: null,
  }))

  const [sludgeRadius, setSludgeRadius] = useState(8)
  const [sludgeSeverity, setSludgeSeverity] = useState<Severity>('MED')
  const [sludgeOpen, setSludgeOpen] = useState(false)
  const [sludgeCollapsed, setSludgeCollapsed] = useState(false)
  const openSludgePanel = () => {
    setTool('SLUDGE')
    setSludgeOpen(true)
    setSludgeCollapsed(false)
  }
  const closeSludgePanel = () => {
    setSludgeOpen(false)
    setTool((t) => (t === 'SLUDGE' ? 'PAN' : t))
  }

  const [cameraOpen, setCameraOpen] = useState(true)
  const [cameraExpanded, setCameraExpanded] = useState(false)
  const [cameraError, setCameraError] = useState(false)
  const [cameraKey, setCameraKey] = useState(0)
  const [cameraUrl, setCameraUrl] = useState(CAMERA_URL)

  const [settingsOpen, setSettingsOpen] = useState(false)
  const [modules, setModules] = useState<ModulesState>({ imu: true, ultrasonic: true, bms: false, turbidity: false })
  const [telemetry, setTelemetry] = useState<Telemetry>({ ...EMPTY_TELEMETRY })
  const [fsmMode, setFsmMode] = useState<FsmMode>('IDLE')
  const [activeCommand, setActiveCommand] = useState('STOP')
  const [clearance, setClearance] = useState('SAFE_TO_PROCEED')
  const [heartbeatMs, setHeartbeatMs] = useState(0)
  const [nowMs, setNowMs] = useState(() => Date.now())
  const [detections, setDetections] = useState<VisionDetection[]>([])
  const [visionTrash, setVisionTrash] = useState(0)
  const [visionObstacles, setVisionObstacles] = useState(0)
  const [evidenceSnapshots, setEvidenceSnapshots] = useState<string[]>([])
  const [coveragePct, setCoveragePct] = useState(0)
  const [visionState, setVisionState] = useState('NAVIGATING')
  const [confirmFrames, setConfirmFrames] = useState(0)
  const [screen, setScreen] = useState<DeskScreen>('tactical')
  const [missions, setMissions] = useState<MissionLog[]>([])
  const [terminalOpen, setTerminalOpen] = useState(true)
  const [logs, setLogs] = useState<LogLine[]>([])
  const [link, setLink] = useState<LinkState>('OFFLINE')
  const [linkNote, setLinkNote] = useState('')
  const [reconnectNonce, setReconnectNonce] = useState(0)

  const [hw] = useState(createHardware)
  const [logStore] = useState<{ lines: LogLine[]; dirty: boolean }>(() => ({ lines: [], dirty: false }))
  const [io] = useState(() => ({
    log: (tag: string, message: string, level: LogLevel = 'info') => {
      logStore.lines.push({
        id: hw.logSeq++,
        src: 'LIVE',
        time: new Date().toTimeString().slice(0, 8),
        tag,
        message,
        level,
      })
      if (logStore.lines.length > LOG_LIMIT) logStore.lines.splice(0, logStore.lines.length - LOG_LIMIT)
      logStore.dirty = true
    },
  }))

  const publish = useCallback(() => setSnap(buildSnapshot(sim, view)), [sim, view])

  const flash = useCallback(
    (message: string | null) => {
      if (!message) return
      setNotice(message)
      if (timers.notice) clearTimeout(timers.notice)
      timers.notice = setTimeout(() => setNotice(null), 3500)
    },
    [timers],
  )

  const act = useCallback(
    (fn: (s: Sim) => string | null) => {
      flash(fn(sim))
      publish()
    },
    [sim, flash, publish],
  )

  useEffect(
    () => () => {
      if (timers.notice) clearTimeout(timers.notice)
      if (timers.confirm) clearTimeout(timers.confirm)
    },
    [timers],
  )

  /* ---- canvas sizing, high-DPI, render loop ---- */
  useEffect(() => {
    if (!canvasEl) return
    const canvas = canvasEl
    const parent = canvas.parentElement
    if (!parent) return
    const resize = () => {
      const rect = parent.getBoundingClientRect()
      const dpr = Math.min(window.devicePixelRatio || 1, 3)
      view.w = rect.width
      view.h = rect.height
      view.dpr = dpr
      canvas.width = Math.max(1, Math.round(rect.width * dpr))
      canvas.height = Math.max(1, Math.round(rect.height * dpr))
      canvas.style.width = `${rect.width}px`
      canvas.style.height = `${rect.height}px`
      if (!view.ready && rect.width > 0) {
        view.ox = homeScreenX(rect.width)
        view.oy = rect.height / 2
        view.ready = true
      }
    }
    resize()
    const observer = new ResizeObserver(resize)
    observer.observe(parent)

    const ctx = canvas.getContext('2d')
    let raf = 0
    let last = performance.now()
    let lastPublish = 0
    const loop = (now: number) => {
      last = now
      updateView(view)
      if (ctx) drawScene(ctx, sim, view, now / 1000)
      if (now - lastPublish > 100) {
        lastPublish = now
        setSnap(buildSnapshot(sim, view))
        if (logStore.dirty) {
          logStore.dirty = false
          setLogs([...logStore.lines])
        }
      }
      raf = requestAnimationFrame(loop)
    }
    raf = requestAnimationFrame(loop)

    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      const rect = canvas.getBoundingClientRect()
      const delta = e.deltaY * (e.deltaMode === 1 ? 16 : 1)
      zoomAt(view, Math.exp(-delta * 0.0016), e.clientX - rect.left, e.clientY - rect.top)
    }
    canvas.addEventListener('wheel', onWheel, { passive: false })

    return () => {
      cancelAnimationFrame(raf)
      observer.disconnect()
      canvas.removeEventListener('wheel', onWheel)
    }
  }, [canvasEl, sim, view, logStore])

  /* ---- compact screens start with the camera collapsed ---- */
  useEffect(() => {
    if (window.innerWidth < 768) setCameraOpen(false)
    if (window.innerWidth < 1024) setTerminalOpen(false)
  }, [])

  const applyEnginePacket = useCallback(
    (packet: EnginePacket, raw: string) => {
      if (packet.event === 'MISSION_HISTORY') {
        const raw = packet.missions
        if (Array.isArray(raw)) {
          const parsed = raw.map(parseMissionLog).filter((item): item is MissionLog => item !== null)
          setMissions(parsed)
        }
        return
      }
      if (packet.event === 'PARSE_ERROR') {
        io.log('CORE_RX', `Rejected telemetry packet: ${raw}`, 'alert')
        return
      }
      if (packet.event === 'SURVEILLANCE_ROUTE') {
        const rawWaypoints = packet.waypoints
        if (Array.isArray(rawWaypoints)) {
          const mapped: Pt[] = []
          for (const item of rawWaypoints) {
            if (!item || typeof item !== 'object') continue
            const wp = item as Record<string, unknown>
            const wx = Number(wp.x)
            const wy = Number(wp.y)
            if (!Number.isFinite(wx) || !Number.isFinite(wy)) continue
            mapped.push({ x: wx / M_PER_PX, y: wy / M_PER_PX })
          }
          sim.checkpoints = mapped
          sim.targetIndex = 0
          sim.missionPhase = 'SURVEILLANCE'
          io.log('MISSION', `Surveillance zigzag loaded · ${mapped.length} waypoints`, 'ok')
          setSnap(buildSnapshot(sim, view))
        }
        return
      }
      if (packet.event === 'OBSTACLE_MAPPED') {
        const x = Number(packet.x)
        const y = Number(packet.y)
        if (!Number.isFinite(x) || !Number.isFinite(y)) return
        const added = upsertObstacle(sim, { x: x / M_PER_PX, y: y / M_PER_PX })
        if (added) {
          io.log('MAP', `Obstacle box at (${x.toFixed(1)}, ${y.toFixed(1)})`, 'alert')
          setSnap(buildSnapshot(sim, view))
        }
        return
      }
      if (packet.event === 'MISSION_REPORT_SENT') {
        io.log('SMTP', `Mission report mailed to ${String(packet.to ?? 'operator')}`, 'ok')
        return
      }
      if (packet.event === 'DOCKED') {
        io.log('DOCK', 'Rover berthed at Dock-01', 'ok')
        return
      }
      if (packet.event === 'SLUDGE_ACK') {
        return
      }
      try {
        const update = parseTelemetry(raw)
        hw.telemetry = { ...hw.telemetry, ...update, connected: true }
        setTelemetry(hw.telemetry)
        if (update.roverPos) {
          sim.rover.x = update.roverPos.x / M_PER_PX
          sim.rover.y = update.roverPos.y / M_PER_PX
        }
        if (update.areaCoveredPct !== undefined) setCoveragePct(update.areaCoveredPct)
        if (update.visionState) setVisionState(update.visionState)
        if (update.confirmFrames !== undefined) setConfirmFrames(update.confirmFrames)
        if (update.heading !== undefined) sim.rover.theta = headingToRad(update.heading)
        if (update.speed !== undefined) sim.rover.speedPxPerSec = update.speed / M_PER_PX
        if (update.phase) sim.missionPhase = update.phase
        if (update.targetIndex !== undefined) sim.targetIndex = update.targetIndex
        if (update.waypoints) {
          sim.checkpoints = update.waypoints
          if (update.targetIndex === undefined) sim.targetIndex = Math.min(sim.targetIndex, Math.max(0, sim.checkpoints.length - 1))
        }
        if (update.mappedObstacles) {
          sim.obstacles = update.mappedObstacles.map((obstacle, index) => ({
            id: index + 1,
            x: obstacle.x,
            y: obstacle.y,
          }))
          sim.nextObstacleId = sim.obstacles.length + 1
        }
        if (
          update.roverPos ||
          update.heading !== undefined ||
          update.speed !== undefined ||
          update.targetIndex !== undefined ||
          update.waypoints ||
          update.mappedObstacles
        ) {
          setSnap(buildSnapshot(sim, view))
        }
        if (update.fsmMode) setFsmMode(update.fsmMode)
        if (update.command) setActiveCommand(update.command)
        if (update.clearance) setClearance(update.clearance)
        if (update.heartbeatMs !== undefined) setHeartbeatMs(update.heartbeatMs)
        if (update.detections !== undefined) {
          setDetections(update.detections)
          const trashN = update.detections.filter((d) => d.label.toUpperCase() === 'TRASH').length
          const obsN = update.detections.filter((d) => d.label.toUpperCase() === 'OBSTACLE').length
          setVisionTrash(update.trashCount ?? trashN)
          setVisionObstacles(update.obstacleCount ?? obsN)
        } else {
          if (update.trashCount !== undefined) setVisionTrash(update.trashCount)
          if (update.obstacleCount !== undefined) setVisionObstacles(update.obstacleCount)
        }
        const snapshots = update.evidenceSnapshots
        if (snapshots) {
          setEvidenceSnapshots((current) => {
            const known = new Set(current)
            const appended = snapshots.filter((path) => {
              if (known.has(path)) return false
              known.add(path)
              return true
            })
            return [...current, ...appended]
          })
        }
      } catch (error) {
        io.log('CORE_RX', `Rejected telemetry packet: ${error instanceof Error ? error.message : String(error)}`, 'alert')
      }
    },
    [hw, io, sim, view],
  )

  const { send, link: engineLink, linkNote: engineNote } = useEngineSocket({
    url: PYTHON_ENGINE_WS_URL,
    reconnectNonce,
    onPacket: applyEnginePacket,
    onStatus: (state, note) => {
      if (state === 'LINKED') {
        hw.telemetry = { ...hw.telemetry, connected: true }
        setTelemetry(hw.telemetry)
        io.log('CORE_LINK', `Connected to ${PYTHON_ENGINE_WS_URL}`, 'ok')
      } else if (state === 'OFFLINE') {
        hw.telemetry = { ...hw.telemetry, connected: false, speed: 0 }
        setTelemetry(hw.telemetry)
        io.log('CORE_LINK', 'Link lost; reconnecting', 'alert')
      }
    },
  })

  useEffect(() => {
    setLink(engineLink)
    setLinkNote(engineNote)
  }, [engineLink, engineNote])

  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 250)
    return () => window.clearInterval(id)
  }, [])

  /* ---- canvas pointer interaction ---- */
  const localPoint = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect()
    return { sx: e.clientX - rect.left, sy: e.clientY - rect.top }
  }

  const onPointerDown = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (e.button === 2) return
    const { sx, sy } = localPoint(e)
    const pan = e.button === 1 || (e.button === 0 && tool === 'PAN')
    if (e.button === 1) e.preventDefault()
    e.currentTarget.setPointerCapture(e.pointerId)
    drag.current = { sx, sy, ox: view.ox, oy: view.oy, pan, moved: false }
    if (pan) {
      view.anim = null
      setDragging(true)
    }
  }

  const onPointerMove = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const { sx, sy } = localPoint(e)
    sim.cursor = screenToWorld(view, sx, sy)
    const d = drag.current
    if (!d) return
    const dx = sx - d.sx
    const dy = sy - d.sy
    if (Math.hypot(dx, dy) > 4) d.moved = true
    if (d.pan) {
      view.ox = d.ox + dx
      view.oy = d.oy + dy
    }
  }

  const onPointerUp = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const d = drag.current
    drag.current = null
    setDragging(false)
    if (!d || d.pan || d.moved || e.button !== 0) return
    const { sx, sy } = localPoint(e)
    const world = screenToWorld(view, sx, sy)
    if (tool === 'DRAW') {
      flash(addVertex(sim, world, view.scale))
    } else if (tool === 'SLUDGE') {
      sim.sludge.push({ id: sim.nextSludgeId++, x: world.x, y: world.y, radiusM: sludgeRadius, severity: sludgeSeverity, remediated: false })
      send({
        event: 'SLUDGE_DETECTED',
        x: Number((world.x * M_PER_PX).toFixed(2)),
        y: Number((world.y * M_PER_PX).toFixed(2)),
      })
    }
    publish()
  }

  const onPointerLeave = () => {
    sim.cursor = null
  }

  const onContextMenu = (e: React.MouseEvent) => {
    e.preventDefault()
    if (tool === 'DRAW' && !sim.closed && sim.vertices.length > 0) {
      sim.vertices.pop()
      publish()
    }
  }

  const onDoubleClick = () => {
    if (tool === 'DRAW' && !sim.closed && sim.vertices.length >= 3) act(closePolygon)
  }

  /* ---- toolbar actions ---- */
  const requestClear = () => {
    if (!confirmClear) {
      setConfirmClear(true)
      flash('Press Clear again to reset boundary, route and sludge zones')
      if (timers.confirm) clearTimeout(timers.confirm)
      timers.confirm = setTimeout(() => setConfirmClear(false), 3500)
      return
    }
    if (timers.confirm) clearTimeout(timers.confirm)
    setConfirmClear(false)
    sim.missionPhase = 'RETURNING_TO_DOCK'
    const abort = send({ event: 'ABORT_MISSION' })
    if (abort.ok) io.log('CORE_TX', '{"event":"ABORT_MISSION"}', 'tx')
    else io.log('CORE_TX', 'ABORT_MISSION not sent: core link is offline', 'alert')
    clearAll(sim)
    flash('All mission data cleared')
    publish()
  }

  const toggleRemediated = (id: number) => {
    const zone = sim.sludge.find((z) => z.id === id)
    if (zone) zone.remediated = !zone.remediated
    publish()
  }

  const deleteSludge = (id: number) => {
    sim.sludge = sim.sludge.filter((z) => z.id !== id)
    publish()
  }

  const setModule = (key: keyof ModulesState, value: boolean) => setModules((m) => ({ ...m, [key]: value }))

  const sendEngineEvent = (packet: Record<string, unknown>, message: string) => {
    const result = send(packet)
    if (!result.ok) {
      const detail = result.detail ?? 'core link is offline'
      flash('Core link is offline; command was not sent')
      io.log('CORE_TX', `${packet.event} not sent: ${detail}`, 'alert')
      return false
    }
    io.log('CORE_TX', JSON.stringify(packet), 'tx')
    flash(message)
    return true
  }

  const startMission = () => {
    if (sim.checkpoints.length === 0) {
      const result = generatePath(sim)
      if (result?.startsWith('Route generated')) {
        flash(result)
        publish()
      } else if (result) {
        flash(result)
        publish()
        return
      }
    }
    if (sim.checkpoints.length === 0) {
      flash('Generate a coverage path before starting')
      return
    }
    const waypoints = sim.checkpoints.map((point, index) => ({
      id: index + 1,
      x: Number((point.x * M_PER_PX).toFixed(2)),
      y: Number((point.y * M_PER_PX).toFixed(2)),
    }))
    const polygon = sim.vertices.map((point) => ({
      x: Number((point.x * M_PER_PX).toFixed(2)),
      y: Number((point.y * M_PER_PX).toFixed(2)),
    }))
    sim.obstacles = []
    sim.missionPhase = 'CLEANING'
    sendEngineEvent(
      {
        event: 'START_MISSION',
        waypoints,
        polygon,
        dock: DOCK_COORDINATES,
        checkpointRadius: ARRIVAL_PX * M_PER_PX,
      },
      `Mission dispatched with ${waypoints.length} waypoints`,
    )
    setCoveragePct(0)
  }

  const deleteMission = (id: string) => {
    if (!confirm('Delete this mission log permanently?')) return
    send({ event: 'DELETE_MISSION_LOG', id })
    setMissions((current) => current.filter((mission) => mission.id !== id))
  }

  const reassignMission = (mission: MissionLog) => {
    if (mission.areaCoveredPct >= 85 || mission.polygon.length < 3) return
    const vertices = metersToWorld(mission.polygon)
    sim.vertices = vertices
    sim.closed = true
    sim.assignedPx2 = shoelaceAreaPx2(vertices)
    sim.checkpoints = []
    sim.targetIndex = 0
    generatePath(sim)
    setScreen('tactical')
    publish()
    startMission()
  }

  const assignZone = (polygonPx: Pt[]) => {
    sim.vertices = polygonPx.map((point) => ({ x: point.x, y: point.y }))
    sim.closed = true
    sim.assignedPx2 = shoelaceAreaPx2(sim.vertices)
    sim.checkpoints = []
    sim.targetIndex = 0
    const result = generatePath(sim)
    setScreen('tactical')
    publish()
    flash(result ?? 'Area locked in and ready for deployment')
  }

  const returnToDock = () => {
    sim.missionPhase = 'RETURNING_TO_DOCK'
    sendEngineEvent({ event: 'RETURN_TO_DOCK' }, 'Return-to-dock dispatched')
  }

  const abortMission = () => {
    sim.missionPhase = 'RETURNING_TO_DOCK'
    sendEngineEvent({ event: 'ABORT_MISSION' }, 'Abort command dispatched; rover returning to dock')
  }

  const pushCameraUrl = () => {
    const url = cameraUrl.trim()
    if (!url) {
      flash('Enter a camera stream URL')
      return
    }
    setCameraError(false)
    setCameraKey((k) => k + 1)
    sendEngineEvent({ event: 'UPDATE_CAMERA', url }, `Vision thread retargeted to ${url}`)
  }

  const markSludgeAtRover = () => {
    openSludgePanel()
    sendEngineEvent(
      {
        event: 'SLUDGE_DETECTED',
        x: Number((sim.rover.x * M_PER_PX).toFixed(2)),
        y: Number((sim.rover.y * M_PER_PX).toFixed(2)),
      },
      `Sludge ping at rover (${(sim.rover.x * M_PER_PX).toFixed(1)}, ${(sim.rover.y * M_PER_PX).toFixed(1)})`,
    )
  }

  const clearTerminal = () => {
    logStore.lines.length = 0
    logStore.dirty = false
    setLogs([])
  }

  const cursorClass = dragging ? 'cursor-grabbing' : tool === 'PAN' ? 'cursor-grab' : 'cursor-crosshair'

  const coreOnline = link === 'LINKED'

  const targetLabel =
    snap.targetKind === 'CHECKPOINT'
      ? snap.targetIndex === 0
        ? 'CHECKPOINT [START]'
        : `CHECKPOINT [${snap.targetIndex}]`
      : 'NO PLANNED WAYPOINT'

  return (
    <main className="fixed inset-0 overflow-hidden bg-slate-950 text-slate-200 select-none">
      <canvas
        ref={setCanvasEl}
        className={`absolute inset-0 touch-none ${cursorClass}`}
        aria-label="Tactical map viewport"
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
        onPointerLeave={onPointerLeave}
        onContextMenu={onContextMenu}
        onDoubleClick={onDoubleClick}
      />

      <div className="pointer-events-none absolute inset-0 z-10">
        {/* ---------------- TOP-LEFT: header, settings, sludge ---------------- */}
        <div className="absolute top-3 left-3 flex max-h-[80vh] max-w-[calc(100vw-1.5rem)] flex-col gap-2">
          <ResizablePanel label="Tactical header" initialWidth={420} initialHeight={132} className="pointer-events-auto">
          <div className="flex h-full w-full items-stretch gap-2">
            <div className={`${glass} min-w-0 flex-1 rounded-xl px-3 py-2`}>
              <div className="flex items-center gap-2">
                <Radar className="size-4 shrink-0 text-cyan-400" />
                <h1 className={`${mono} truncate text-sm font-bold tracking-wide text-slate-100`}>HYDRO-NAV // TACTICAL OS</h1>
              </div>
              <div className="mt-1.5 flex items-center gap-2">
                <span className={`${mono} rounded border px-1.5 py-0.5 text-sm font-semibold tracking-wider ${
                  fsmMode === 'STEPPING' || fsmMode === 'NAVIGATING'
                    ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                    : fsmMode === 'AVOIDING'
                      ? 'border-rose-500/40 bg-rose-500/10 text-rose-300'
                      : fsmMode === 'ALIGNING' || fsmMode === 'INSPECTING'
                        ? 'border-amber-500/40 bg-amber-500/10 text-amber-300'
                      : fsmMode === 'RETURNING_TO_DOCK'
                        ? 'border-blue-500/40 bg-blue-500/10 text-blue-300'
                        : fsmMode === 'PREFLIGHT'
                          ? 'border-amber-500/40 bg-amber-500/10 text-amber-300'
                          : 'border-slate-700 bg-slate-800/70 text-slate-300'
                }`}>
                  {fsmMode}
                </span>
                <span className={`${mono} truncate text-xs font-semibold tracking-wider text-cyan-300`}>MOTOR CMD: {activeCommand}</span>
                <span className={`${mono} flex items-center gap-1.5 truncate text-xs font-semibold tracking-wider ${coreOnline ? 'text-emerald-300' : 'text-rose-300'}`}>
                  <span className={`size-1.5 shrink-0 rounded-full ${coreOnline ? 'animate-pulse bg-emerald-400' : 'bg-rose-400'}`} />
                  CORE LINK: {coreOnline ? 'ONLINE' : 'OFFLINE'}
                </span>
              </div>
            </div>
            <button
              type="button"
              aria-label="System modules"
              aria-expanded={settingsOpen}
              title="System modules"
              onClick={() => setSettingsOpen((o) => !o)}
              className={`${glass} flex w-11 shrink-0 items-center justify-center rounded-xl transition-colors hover:text-cyan-300 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400 ${
                settingsOpen ? 'text-cyan-300' : 'text-slate-400'
              }`}
            >
              <Settings className={`size-5 transition-transform duration-500 ${settingsOpen ? 'rotate-90' : ''}`} />
            </button>
          </div>
          </ResizablePanel>

          {settingsOpen && (
            <ResizablePanel
              label="System modules"
              initialWidth={320}
              initialHeight={620}
              minHeight={240}
              maxHeight={900}
              className="pointer-events-auto fixed inset-x-3 top-[8rem] z-20 sm:inset-x-auto sm:top-[14rem] sm:right-3 sm:left-auto"
              position="fixed"
            >
            <section
              className={`${glass} h-full w-full overflow-y-auto rounded-xl p-3`}
              aria-label="System modules"
            >
              <header className="mb-3 flex items-center justify-between">
                <div className={`${mono} flex items-center gap-1.5 text-sm font-bold tracking-widest text-slate-200`}>
                  <Cpu className="size-4 text-cyan-400" />
                  SYSTEM MODULES
                </div>
                <button
                  type="button"
                  aria-label="Close system modules"
                  onClick={() => setSettingsOpen(false)}
                  className="rounded p-1 text-slate-500 hover:bg-slate-800 hover:text-slate-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
                >
                  <X className="size-4" />
                </button>
              </header>

              <ul className="flex flex-col gap-2.5">
                {(
                  [
                    { key: 'imu', icon: Compass, name: 'IMU Gyroscope', desc: 'Heading' },
                    { key: 'ultrasonic', icon: Gauge, name: 'Ultrasonic Array', desc: 'Range in centimeters' },
                    { key: 'bms', icon: Battery, name: 'BMS', desc: 'Battery voltage' },
                    { key: 'turbidity', icon: Droplets, name: 'Turbidity Sensor', desc: 'Water clarity / sludge' },
                  ] as const
                ).map(({ key, icon: Icon, name, desc }) => (
                  <li key={key} className="flex items-center justify-between gap-3 rounded-lg border border-slate-800 bg-slate-950/50 px-3 py-2">
                    <div className="flex min-w-0 items-center gap-2.5">
                      <Icon className={`size-4 shrink-0 ${modules[key] ? 'text-cyan-400' : 'text-slate-600'}`} />
                      <div className="min-w-0">
                        <div className="truncate text-xs font-medium text-slate-200">{name}</div>
                        <div className={`${mono} text-sm text-slate-500`}>{desc}</div>
                      </div>
                    </div>
                    <Switch checked={modules[key]} onChange={(v) => setModule(key, v)} label={`Toggle ${name}`} />
                  </li>
                ))}
              </ul>

              <div className="mt-3 rounded-lg border border-slate-800 bg-slate-950/50 p-3">
                <div className="mb-2 flex items-center justify-between">
                  <span className={`${mono} flex items-center gap-1.5 text-sm font-semibold tracking-widest text-slate-400`}>
                    <Radio className="size-3.5 text-cyan-400" />
                    PYTHON CENTRAL ENGINE
                  </span>
                  <span className={`${mono} text-xs ${coreOnline ? 'text-emerald-400' : 'text-rose-400'}`}>
                    {coreOnline ? 'ONLINE' : 'OFFLINE'}
                  </span>
                </div>
                <div className={`${mono} rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-sm text-slate-200`}>
                  {PYTHON_ENGINE_WS_URL}
                </div>
                <p className={`${mono} mt-2 text-sm leading-relaxed text-slate-500`}>{linkNote}</p>
                <button
                  type="button"
                  onClick={() => setReconnectNonce((nonce) => nonce + 1)}
                  className={`${mono} mt-2 w-full rounded-md border border-cyan-500/40 bg-cyan-500/10 py-1.5 text-sm font-semibold tracking-wider text-cyan-300 hover:bg-cyan-500/20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400`}
                >
                  RECONNECT CORE
                </button>
              </div>
            </section>
            </ResizablePanel>
          )}

          {sludgeOpen && (
            <ResizablePanel
              label="Sludge zones"
              initialWidth={320}
              initialHeight={300}
              minWidth={260}
              maxWidth={560}
              minHeight={160}
              height={sludgeCollapsed ? 40 : undefined}
              resizeEnabled={!sludgeCollapsed}
              className="pointer-events-auto"
            >
            <section
              className={`${glass} flex h-full w-full flex-col overflow-hidden rounded-xl`}
              aria-label="Sludge zones"
            >
              <header className={`${mono} flex items-center gap-1.5 border-b border-slate-800 px-3 py-1.5 text-sm font-semibold tracking-widest text-slate-400`}>
                <Biohazard className="size-3.5 shrink-0 text-orange-400" />
                <span className="min-w-0 flex-1 truncate">SLUDGE ZONES · {snap.sludge.length}</span>
                <button
                  type="button"
                  aria-label={sludgeCollapsed ? 'Expand sludge panel' : 'Collapse sludge panel'}
                  aria-expanded={!sludgeCollapsed}
                  title={sludgeCollapsed ? 'Expand' : 'Collapse'}
                  onClick={() => setSludgeCollapsed((c) => !c)}
                  className="rounded p-1 text-slate-500 hover:bg-slate-800 hover:text-slate-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
                >
                  {sludgeCollapsed ? <ChevronDown className="size-3.5" /> : <ChevronUp className="size-3.5" />}
                </button>
                <button
                  type="button"
                  aria-label="Close sludge panel"
                  title="Close"
                  onClick={closeSludgePanel}
                  className="rounded p-1 text-slate-500 hover:bg-slate-800 hover:text-slate-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
                >
                  <X className="size-3.5" />
                </button>
              </header>
              {!sludgeCollapsed && (
                <div className="flex flex-col gap-2 border-b border-slate-800 px-3 py-2">
                  <div className="flex items-center gap-2">
                    {(['LOW', 'MED', 'HIGH'] as const).map((sev) => (
                      <button
                        key={sev}
                        type="button"
                        aria-pressed={sludgeSeverity === sev}
                        onClick={() => setSludgeSeverity(sev)}
                        className={`${mono} flex-1 rounded-md border py-1 text-sm font-semibold tracking-wider focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400 ${
                          sludgeSeverity === sev ? 'border-transparent text-slate-950' : 'border-slate-700 text-slate-400 hover:bg-slate-800'
                        }`}
                        style={sludgeSeverity === sev ? { backgroundColor: SEVERITY_COLOR[sev] } : undefined}
                      >
                        {sev}
                      </button>
                    ))}
                  </div>
                  <label className={`${mono} flex items-center gap-2 text-sm text-slate-400`}>
                    RADIUS
                    <input
                      type="range"
                      min={2}
                      max={25}
                      step={1}
                      value={sludgeRadius}
                      onChange={(e) => setSludgeRadius(Number(e.target.value))}
                      className="h-1 flex-1 accent-orange-400"
                    />
                    <span className="w-10 text-right tabular-nums text-slate-200">{sludgeRadius} m</span>
                  </label>
                  {tool === 'SLUDGE' ? (
                    <p className={`${mono} text-sm text-slate-500`}>Click the water to place a zone.</p>
                  ) : (
                    <button
                      type="button"
                      onClick={() => setTool('SLUDGE')}
                      className={`${mono} rounded-md border border-orange-500/40 bg-orange-500/10 py-1 text-sm font-semibold tracking-wider text-orange-300 hover:bg-orange-500/20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400`}
                    >
                      ARM PLACEMENT
                    </button>
                  )}
                </div>
              )}
              <ul className={`min-h-0 flex-1 overflow-y-auto ${sludgeCollapsed ? 'hidden' : ''}`}>
                {snap.sludge.length === 0 && <li className={`${mono} px-3 py-2 text-sm text-slate-600`}>No zones marked.</li>}
                {snap.sludge.map((z) => (
                  <li key={z.id} className="flex items-center gap-2 border-b border-slate-800/60 px-3 py-1.5 last:border-b-0">
                    <span
                      className="size-2 shrink-0 rounded-full"
                      style={{ backgroundColor: z.remediated ? '#10b981' : SEVERITY_COLOR[z.severity] }}
                      aria-hidden="true"
                    />
                    <div className={`${mono} min-w-0 flex-1 text-sm leading-tight`}>
                      <div className={z.remediated ? 'text-emerald-300' : 'text-slate-200'}>
                        #{z.id} {z.remediated ? 'REMEDIATED' : z.severity} · {z.radiusM} m
                      </div>
                      <div className="truncate text-slate-500">
                        {(z.x * M_PER_PX).toFixed(0)}, {(z.y * M_PER_PX).toFixed(0)} m
                      </div>
                    </div>
                    <button
                      type="button"
                      aria-label={z.remediated ? `Reopen sludge zone ${z.id}` : `Mark sludge zone ${z.id} remediated`}
                      title={z.remediated ? 'Reopen' : 'Mark remediated'}
                      onClick={() => toggleRemediated(z.id)}
                      className={`rounded p-1 hover:bg-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400 ${
                        z.remediated ? 'text-emerald-400' : 'text-slate-500 hover:text-emerald-300'
                      }`}
                    >
                      <Check className="size-3.5" />
                    </button>
                    <button
                      type="button"
                      aria-label={`Delete sludge zone ${z.id}`}
                      title="Delete"
                      onClick={() => deleteSludge(z.id)}
                      className="rounded p-1 text-slate-500 hover:bg-slate-800 hover:text-red-400 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
                    >
                      <Trash2 className="size-3.5" />
                    </button>
                  </li>
                ))}
              </ul>
            </section>
            </ResizablePanel>
          )}
        </div>

        {/* ---------------- TOP-CENTER: toolbar + guidance ---------------- */}
        <div className="absolute top-[136px] left-1/2 flex w-max max-w-[calc(100vw-1.5rem)] -translate-x-1/2 flex-col items-center gap-2 lg:top-3">
          <ResizablePanel
            label="Workspace tools"
            initialWidth={780}
            initialHeight={60}
            minWidth={300}
            maxWidth={1100}
            className="pointer-events-auto"
            style={{ maxWidth: 'calc(100vw - 24px)' }}
          >
          <nav
            aria-label="Workspace tools"
            className="flex h-full w-full max-w-full gap-1 overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/90 p-1.5 shadow-2xl backdrop-blur"
          >
            <ToolButton icon={Hand} label="Pan (drag the map)" active={tool === 'PAN'} onClick={() => setTool('PAN')} />
            <ToolButton
              icon={Pentagon}
              label="Draw boundary (click vertices · snap or double-click to close · right-click undoes)"
              active={tool === 'DRAW'}
              onClick={() => setTool('DRAW')}
            />
            <ToolButton icon={SquarePlay} label="Generate boustrophedon path" onClick={() => act(generatePath)} />
            <Divider />
            <ToolButton
              icon={Play}
              label="START MISSION"
              tone="emerald"
              onClick={startMission}
            />
            <Divider />
            <ToolButton icon={Biohazard} label="Mark sludge zone" active={tool === 'SLUDGE'} tone="amber" onClick={markSludgeAtRover} />
            <ToolButton
              icon={Anchor}
              label="RETURN TO DOCK"
              tone="blue"
              onClick={returnToDock}
            />
            <ToolButton icon={X} label="ABORT" tone="red" onClick={abortMission} />
            <Divider />
            <ToolButton icon={Trash2} label={confirmClear ? 'Confirm clear all' : 'Clear all'} active={confirmClear} tone="red" onClick={requestClear} />
          </nav>
          </ResizablePanel>

          <ResizablePanel
            label="Guidance target"
            initialWidth={360}
            initialHeight={68}
            minWidth={220}
            maxWidth={700}
            className="pointer-events-auto"
            style={{ maxWidth: 'calc(100vw - 24px)' }}
          >
          <section className={`${glass} flex h-full w-full items-center gap-3 overflow-hidden rounded-xl px-3 py-2`} aria-label="Guidance target">
            <div
              className={`flex size-10 shrink-0 items-center justify-center rounded-full border ${
                snap.targetKind === 'DOCK'
                  ? 'border-blue-500/50 bg-blue-500/10 text-blue-300'
                  : snap.targetKind === 'CHECKPOINT'
                    ? 'border-amber-500/50 bg-amber-500/10 text-amber-300'
                    : 'border-slate-700 bg-slate-800/60 text-slate-600'
              }`}
            >
              <ArrowUp
                className="size-5"
                style={{
                  transform: `rotate(${snap.targetKind === 'NONE' ? 0 : snap.relBearingDeg}deg)`,
                  transition: 'transform 75ms linear',
                }}
              />
            </div>
            <div className={mono}>
              <div className="text-sm font-semibold tracking-wider text-slate-200">TARGET: {targetLabel}</div>
              <div className="text-sm text-slate-400">
                DIST: <span className="tabular-nums text-slate-100">{snap.targetKind === 'NONE' ? '--.-' : snap.distM.toFixed(1)} m</span>
                {snap.checkpointCount > 0 && (
                  <span className="ml-3 text-slate-500">
                    WP {Math.min(snap.targetIndex, snap.checkpointCount - 1)}/{snap.checkpointCount - 1}
                  </span>
                )}
              </div>
            </div>
            <div className={`${mono} ml-auto flex items-center gap-1.5 text-sm text-orange-300`}>
              <Box className="size-3.5" />
              OBS {snap.obstacleCount}
            </div>
          </section>
          </ResizablePanel>
        </div>

        {/* ---------------- TOP-RIGHT: live camera PiP ---------------- */}
        <ResizablePanel
          label="Live rover camera"
          initialWidth={480}
          initialHeight={720}
          minWidth={280}
          minHeight={360}
          maxWidth={720}
          maxHeight={960}
          height={cameraOpen ? undefined : 40}
          resizeEnabled={cameraOpen && !cameraExpanded}
          position={cameraExpanded ? 'fixed' : 'absolute'}
          className={
            cameraExpanded
              ? 'pointer-events-auto inset-3 z-40 flex flex-col sm:inset-5 lg:inset-8'
              : 'pointer-events-auto top-3 right-3 z-10'
          }
          style={cameraExpanded ? undefined : {
            maxWidth: 'min(640px, calc(100vw - 24px))',
            maxHeight: 'calc(100dvh - 24px)',
          }}
        >
        <section className={`${glass} flex h-full w-full flex-col overflow-hidden rounded-xl`} aria-label="Live rover camera">
          <header className="flex items-center justify-between px-3 py-1.5">
            <div className="flex min-w-0 items-center gap-2">
              <span className={`${mono} flex items-center gap-1.5 text-sm font-semibold tracking-widest text-cyan-300`}>
                <span className={`size-1.5 rounded-full ${cameraError ? 'bg-rose-500' : 'animate-pulse bg-emerald-400'}`} aria-hidden="true" />
                IP CAMERA // MJPEG
              </span>
            </div>
            <div className="flex items-center gap-1">
              {cameraOpen && (
                <button
                  type="button"
                  aria-label={cameraExpanded ? 'Exit expanded camera' : 'Expand camera'}
                  aria-pressed={cameraExpanded}
                  onClick={() => setCameraExpanded((expanded) => !expanded)}
                  className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
                >
                  {cameraExpanded ? <Minimize2 className="size-4" /> : <Maximize className="size-4" />}
                </button>
              )}
              <button
                type="button"
                aria-label={cameraOpen ? 'Collapse camera' : 'Expand camera'}
                aria-expanded={cameraOpen}
                onClick={() => {
                  setCameraOpen(!cameraOpen)
                  if (cameraOpen) setCameraExpanded(false)
                }}
                className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
              >
                {cameraOpen ? <ChevronUp className="size-4" /> : <ChevronDown className="size-4" />}
              </button>
            </div>
          </header>
          {cameraOpen && (
            <div className="flex items-center gap-1 border-t border-slate-800 px-2 py-1.5">
              <input
                type="url"
                value={cameraUrl}
                onChange={(e) => setCameraUrl(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') pushCameraUrl()
                }}
                placeholder="http://10.0.0.1:8080/video"
                aria-label="Camera stream URL"
                className={`${mono} min-w-0 flex-1 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-sm text-slate-200 placeholder:text-slate-600 focus:border-cyan-500 focus:outline-none`}
              />
              <button
                type="button"
                onClick={pushCameraUrl}
                className={`${mono} shrink-0 rounded border border-cyan-700 bg-cyan-500/15 px-2 py-1 text-sm tracking-widest text-cyan-300 hover:bg-cyan-500/25 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400`}
              >
                SET IP
              </button>
            </div>
          )}
          <div className={`relative min-h-0 w-full flex-1 overflow-hidden bg-slate-950 [container-type:size] ${
            cameraOpen
              ? ''
              : 'hidden'
          }`}>
              <div className="absolute top-1/2 left-1/2 h-[100cqw] w-[100cqh] origin-center -translate-x-1/2 -translate-y-1/2 rotate-90">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  id="camera-stream"
                  key={cameraKey}
                  src={cameraUrl}
                  alt="Live Rover Camera"
                  className="h-full w-full object-cover"
                  onLoad={() => setCameraError(false)}
                  onError={() => setCameraError(true)}
                />
                <DetectionOverlay detections={detections} />
                <div className={`${mono} pointer-events-none absolute top-2 left-2 text-xs font-bold tracking-wider text-yellow-300`}>
                  {visionState}
                  {visionState === 'CONFIRMING' ? <div>Gathering frames: {confirmFrames}/15</div> : null}
                </div>
                <div className="pointer-events-none absolute inset-0" aria-hidden="true">
                  <div className="absolute top-1/2 left-1/2 size-8 -translate-x-1/2 -translate-y-1/2 rounded-full border border-cyan-400/50" />
                  <div className="absolute top-1/2 left-0 h-px w-full bg-cyan-400/20" />
                  <div className="absolute top-0 left-1/2 h-full w-px bg-cyan-400/20" />
                  <div className="absolute top-1.5 left-1.5 size-3 border-t border-l border-cyan-400/70" />
                  <div className="absolute top-1.5 right-1.5 size-3 border-t border-r border-cyan-400/70" />
                  <div className="absolute bottom-1.5 left-1.5 size-3 border-b border-l border-cyan-400/70" />
                  <div className="absolute right-1.5 bottom-1.5 size-3 border-r border-b border-cyan-400/70" />
                </div>
              </div>
              <svg className="pointer-events-none absolute inset-0 z-10 h-full w-full" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
                <polygon points="10,15 90,15 75,65 25,65" fill="none" stroke="#facc15" strokeWidth="0.8" />
              </svg>
              <VisionStatusBanner
                heartbeatMs={heartbeatMs}
                nowMs={nowMs}
                navState={fsmMode}
                clearance={clearance}
                trashCount={visionTrash}
                obstacleCount={visionObstacles}
                motorCmd={activeCommand}
                linked={coreOnline}
              />
              <span className={`${mono} absolute bottom-1.5 left-1/2 z-10 -translate-x-1/2 rounded bg-slate-950/80 px-1.5 py-0.5 text-xs tracking-wider whitespace-nowrap text-cyan-300`}>
                {`LIVE STREAM // ${cameraUrl.replace(/^https?:\/\//, '')}`}
              </span>
              {cameraError && (
                <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-slate-950/90">
                  <VideoOff className="size-6 text-slate-600" />
                  <span className={`${mono} text-sm tracking-widest text-slate-500`}>NO VIDEO SIGNAL</span>
                  <button
                    type="button"
                    onClick={() => {
                      setCameraError(false)
                      setCameraKey((k) => k + 1)
                    }}
                    className={`${mono} flex items-center gap-1 rounded border border-slate-700 px-2 py-1 text-sm text-slate-300 hover:bg-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400`}
                  >
                    <Video className="size-3" />
                    RETRY
                  </button>
                </div>
              )}
            </div>
        </section>
        </ResizablePanel>

        {/* ---------------- BOTTOM-LEFT: module cards + coverage ---------------- */}
        <div className="pointer-events-none absolute bottom-12 left-3 flex max-h-[80vh] max-w-[calc(100vw-1.5rem)] flex-col gap-2 overflow-y-auto lg:bottom-3">
          {modules.bms && (
            <ResizablePanel label="Battery telemetry" initialWidth={320} initialHeight={120} minWidth={200} maxWidth={560} className="pointer-events-auto">
              <BatteryCard telemetry={telemetry} />
            </ResizablePanel>
          )}
          {modules.ultrasonic && (
            <ResizablePanel label="Ultrasonic range telemetry" initialWidth={320} initialHeight={132} minWidth={200} maxWidth={560} className="pointer-events-auto">
              <UltrasonicCard telemetry={telemetry} />
            </ResizablePanel>
          )}
          {modules.imu && (
            <ResizablePanel label="Heading telemetry" initialWidth={360} initialHeight={168} minWidth={240} maxWidth={560} className="pointer-events-auto">
              <HeadingCard telemetry={telemetry} />
            </ResizablePanel>
          )}
          {modules.turbidity && (
            <ResizablePanel label="Turbidity telemetry" initialWidth={320} initialHeight={120} minWidth={200} maxWidth={560} className="pointer-events-auto">
              <TurbidityCard telemetry={telemetry} />
            </ResizablePanel>
          )}

          <ResizablePanel label="Proof-of-work evidence" initialWidth={288} initialHeight={200} minWidth={220} maxWidth={600} className="pointer-events-auto">
            <section className={`${glass} h-full w-full overflow-y-auto rounded-xl p-3`} aria-label="Proof-of-work evidence">
              <header className="mb-2 flex items-center justify-between">
                <span className={`${mono} text-sm font-semibold tracking-widest text-slate-300`}>PROOF OF WORK</span>
                <span className={`${mono} text-xs tabular-nums text-slate-500`}>{evidenceSnapshots.length} SNAPSHOTS</span>
              </header>
              {evidenceSnapshots.length === 0 ? (
                <p className={`${mono} py-3 text-sm text-slate-600`}>Awaiting evidence snapshots from the core.</p>
              ) : (
                <div className="grid grid-cols-2 gap-2">
                  {evidenceSnapshots.map((snapshot, index) => (
                    <a
                      key={`${snapshot}-${index}`}
                      href={snapshot}
                      target="_blank"
                      rel="noreferrer"
                      className="overflow-hidden rounded-md border border-slate-700 bg-slate-950 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
                    >
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img src={snapshot} alt={`Mission evidence snapshot ${index + 1}`} loading="lazy" className="aspect-video w-full object-cover" />
                    </a>
                  ))}
                </div>
              )}
            </section>
          </ResizablePanel>

          <ResizablePanel label="Core telemetry and mission plan" initialWidth={340} initialHeight={200} minWidth={220} minHeight={120} maxWidth={600} maxHeight={500} className="pointer-events-auto">
          <section className={`${glass} h-full w-full overflow-y-auto rounded-xl p-3 text-sm`} aria-label="Core telemetry and mission plan">
            <div className="grid grid-cols-2 gap-2">
              <div>
                <div className={`${mono} text-xs tracking-widest text-slate-500`}>PLANNED AREA</div>
                <div className={`${mono} text-sm font-semibold tabular-nums text-slate-100`}>
                  {snap.assignedM2.toFixed(1)}<span className="ml-1 text-xs font-normal text-slate-500">m²</span>
                </div>
              </div>
              <div>
                <div className={`${mono} text-xs tracking-widest text-slate-500`}>WAYPOINTS</div>
                <div className={`${mono} text-sm font-semibold tabular-nums text-slate-100`}>{snap.checkpointCount}</div>
              </div>
            </div>
            <div className={`${mono} mt-2 grid grid-cols-2 gap-x-3 gap-y-1 border-t border-slate-800 pt-2 text-sm text-slate-400`}>
              <div>FSM <span className="text-slate-100">{fsmMode}</span></div>
              <div>SPEED <span className="tabular-nums text-slate-100">{snap.speedMs.toFixed(1)} m/s</span></div>
              {/* SPEED readout = Python LINEAR_SPEED while FORWARD/REVERSE. Change it in laptop_brain.py */}
              <div className="tabular-nums">X <span className="text-slate-100">{snap.roverXm.toFixed(1)} m</span></div>
              <div className="tabular-nums">Y <span className="text-slate-100">{snap.roverYm.toFixed(1)} m</span></div>
              <div>
                YAW: <span className="tabular-nums font-semibold text-slate-100">{telemetry.heading.toFixed(1)}°</span>
                <span
                  className={`ml-2 rounded px-2 py-0.5 text-xs font-bold ${
                    telemetry.imuConnected ? 'bg-emerald-500/20 text-emerald-300' : 'bg-amber-500/20 text-amber-200'
                  }`}
                >
                  {telemetry.imuConnected ? '🟢 LIVE HARDWARE IMU' : '🟡 SIMULATED DEAD-RECKONING'}
                </span>
              </div>
              <div>LINK <span className={coreOnline ? 'text-emerald-300' : 'text-rose-300'}>{coreOnline ? 'ONLINE' : 'OFFLINE'}</span></div>
              <div className="col-span-2 truncate">MOTOR CMD: <span className="text-cyan-200">{activeCommand}</span></div>
              <div className="col-span-2 truncate">CLEARANCE <span className="text-slate-100">{clearance}</span></div>
            </div>
          </section>
          </ResizablePanel>
        </div>

        {/* ---------------- BOTTOM-RIGHT: view controls ---------------- */}
        <ResizablePanel
          label="Map view controls"
          initialWidth={220}
          initialHeight={104}
          minWidth={150}
          minHeight={60}
          maxWidth={500}
          maxHeight={400}
          className="pointer-events-auto absolute right-3 bottom-12 flex flex-col items-end gap-2 lg:bottom-3"
          style={{ maxWidth: 'calc(100vw - 24px)' }}
          position="absolute"
        >
          <div className={`${glass} pointer-events-auto flex items-center gap-1 rounded-xl p-1.5`}>
            <button
              type="button"
              aria-label="Zoom out"
              onClick={() => zoomAt(view, 1 / 1.4, view.w / 2, view.h / 2)}
              className="flex size-8 items-center justify-center rounded-lg text-slate-400 hover:bg-slate-800 hover:text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
            >
              <Minus className="size-4" />
            </button>
            <span className={`${mono} w-12 text-center text-sm tabular-nums text-slate-300`}>{Math.round(snap.zoom * 100)}%</span>
            <button
              type="button"
              aria-label="Zoom in"
              onClick={() => zoomAt(view, 1.4, view.w / 2, view.h / 2)}
              className="flex size-8 items-center justify-center rounded-lg text-slate-400 hover:bg-slate-800 hover:text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
            >
              <Plus className="size-4" />
            </button>
            <Divider />
            <button
              type="button"
              aria-label="Reset and fit view"
              title="Reset / fit view"
              onClick={() => fitView(view)}
              className="flex size-8 items-center justify-center rounded-lg text-slate-400 hover:bg-slate-800 hover:text-cyan-300 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
            >
              <Maximize className="size-4" />
            </button>
          </div>
          <div className={`${mono} pointer-events-none flex items-center gap-1.5 rounded-md bg-slate-950/70 px-2 py-1 text-sm text-slate-500`}>
            <Crosshair className="size-3" />
            {snap.cursorXm !== null && snap.cursorYm !== null ? `${snap.cursorXm.toFixed(1)}, ${snap.cursorYm.toFixed(1)} m` : 'CURSOR --'}
            <span className="text-slate-700">|</span>1 px = 0.25 m
          </div>
        </ResizablePanel>

        {/* ---------------- BOTTOM-CENTER: tactical bus terminal ---------------- */}
        <ResizablePanel
          label="Tactical bus terminal"
          initialWidth={720}
          initialHeight={180}
          minWidth={260}
          minHeight={40}
          maxWidth={1400}
          maxHeight={700}
          height={terminalOpen ? undefined : 40}
          className="pointer-events-auto absolute inset-x-0 bottom-0 z-20 lg:inset-x-auto lg:right-48 lg:bottom-3 lg:left-80"
          style={{ maxWidth: 'calc(100vw - 24px)' }}
          position="absolute"
        >
          <BusTerminal
            logs={logs}
            open={terminalOpen}
            onToggle={() => setTerminalOpen((o) => !o)}
            onClear={clearTerminal}
          />
        </ResizablePanel>

        {screen === 'tactical' && (
          <div className={`${glass} pointer-events-none absolute top-3 left-1/2 z-30 -translate-x-1/2 rounded-xl px-5 py-2 text-center`}>
            <div className={`${mono} text-[10px] tracking-widest text-slate-500`}>AREA COVERED</div>
            <div className={`${mono} text-3xl font-bold tabular-nums text-cyan-300`}>{coveragePct.toFixed(0)}%</div>
          </div>
        )}
        {screen === 'tactical' && (
          <button
            type="button"
            onClick={() => setScreen('history')}
            className={`${glass} ${mono} pointer-events-auto absolute right-3 top-[58%] z-30 flex items-center gap-2 rounded-xl px-3 py-3 text-xs font-bold tracking-widest text-cyan-200 hover:text-cyan-100`}
          >
            <History className="size-4" />
            HISTORY
          </button>
        )}
        {screen === 'history' && (
          <HistoryPanel
            missions={missions}
            onClose={() => setScreen('tactical')}
            onDelete={deleteMission}
            onReassign={reassignMission}
            onOpenLake={() => setScreen('lake')}
          />
        )}
        {screen === 'lake' && <LakeManager missions={missions} onBack={() => setScreen('history')} onAssign={assignZone} />}

        {/* ---------------- operator notices ---------------- */}
        {notice && (
          <div
            role="status"
            className={`${glass} ${mono} absolute bottom-14 left-1/2 max-w-[min(32rem,calc(100vw-2rem))] -translate-x-1/2 rounded-lg px-3 py-2 text-center text-sm text-cyan-200 ${
              terminalOpen ? 'lg:bottom-[13rem]' : 'lg:bottom-16'
            }`}
          >
            {notice}
          </div>
        )}
      </div>
    </main>
  )
}
