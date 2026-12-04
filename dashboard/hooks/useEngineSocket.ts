'use client'

import { useCallback, useEffect, useRef, useState } from 'react'

export const PYTHON_ENGINE_WS_URL =
  process.env.NEXT_PUBLIC_ENGINE_WS_URL ?? 'ws://localhost:8765'

export type LinkState = 'OFFLINE' | 'CONNECTING' | 'LINKED' | 'ERROR'

export interface VisionDetection {
  label: string
  conf: number
  box: [number, number, number, number]
}

export interface TelemetryPayload {
  x?: number
  y?: number
  yaw?: number
  motor_cmd?: string
  cmd?: string
  nav_state?: string
  clearance?: string
  heartbeat_ms?: number
  target_idx?: number
  total_waypoints?: number
  detections?: VisionDetection[]
  trash_count?: number
  obstacle_count?: number
  phase?: string
  waypoints?: unknown
  speed?: number
  [key: string]: unknown
}

export interface EnginePacket extends TelemetryPayload {
  event?: string
  heading?: number
  mode?: string
  data?: TelemetryPayload
}

export interface SendResult {
  ok: boolean
  detail?: string
}

interface UseEngineSocketOptions {
  url?: string
  reconnectNonce?: number
  onPacket: (packet: EnginePacket, raw: string) => void
  onStatus?: (state: LinkState, note: string) => void
}

function asPayload(value: unknown): TelemetryPayload | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  return value as TelemetryPayload
}

function parsePacket(raw: string): EnginePacket {
  const parsed: unknown = JSON.parse(raw)
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new TypeError('Engine message must be a JSON object')
  }
  const rec = parsed as EnginePacket
  if (rec.event === 'TELEMETRY_UPDATE') {
    const data = asPayload(rec.data)
    if (data) {
      return { ...data, event: 'TELEMETRY_UPDATE', data }
    }
  }
  return rec
}

export function useEngineSocket({
  url = PYTHON_ENGINE_WS_URL,
  reconnectNonce = 0,
  onPacket,
  onStatus,
}: UseEngineSocketOptions) {
  const wsRef = useRef<WebSocket | null>(null)
  const onPacketRef = useRef(onPacket)
  const onStatusRef = useRef(onStatus)
  const [link, setLink] = useState<LinkState>('OFFLINE')
  const [linkNote, setLinkNote] = useState('')

  onPacketRef.current = onPacket
  onStatusRef.current = onStatus

  const publishStatus = useCallback((state: LinkState, note: string) => {
    setLink(state)
    setLinkNote(note)
    onStatusRef.current?.(state, note)
  }, [])

  const send = useCallback((packet: Record<string, unknown>): SendResult => {
    const socket = wsRef.current
    if (!socket || socket.readyState !== WebSocket.OPEN) {
      return { ok: false, detail: 'core link is offline' }
    }
    try {
      socket.send(JSON.stringify(packet))
      return { ok: true }
    } catch (error) {
      return { ok: false, detail: error instanceof Error ? error.message : String(error) }
    }
  }, [])

  const sendAbort = useCallback(() => send({ event: 'ABORT_MISSION' }), [send])

  useEffect(() => {
    let socket: WebSocket | null = null
    let retryTimer: ReturnType<typeof setTimeout> | null = null
    let attempts = 0
    let disposed = false

    const open = () => {
      if (disposed) return
      publishStatus('CONNECTING', `Connecting to ${url}`)
      try {
        socket = new WebSocket(url)
      } catch (error) {
        publishStatus('ERROR', error instanceof Error ? error.message : String(error))
        retryTimer = setTimeout(open, Math.min(1000 * 2 ** attempts++, 10000))
        return
      }
      socket.onopen = () => {
        attempts = 0
        wsRef.current = socket
        publishStatus('LINKED', `Connected to ${url}`)
      }
      socket.onmessage = (event: MessageEvent) => {
        if (typeof event.data !== 'string') return
        try {
          onPacketRef.current(parsePacket(event.data), event.data)
        } catch {
          onPacketRef.current({ event: 'PARSE_ERROR', raw: event.data }, event.data)
        }
      }
      socket.onerror = () => {
        publishStatus('ERROR', `Socket error; reconnecting to ${url}`)
      }
      socket.onclose = () => {
        if (wsRef.current === socket) wsRef.current = null
        publishStatus('OFFLINE', `Disconnected; retrying ${url}`)
        if (disposed) return
        const delay = Math.min(1000 * 2 ** attempts, 10000)
        attempts++
        retryTimer = setTimeout(open, delay)
      }
    }
    open()

    return () => {
      disposed = true
      if (retryTimer) clearTimeout(retryTimer)
      if (socket) {
        socket.onopen = null
        socket.onmessage = null
        socket.onerror = null
        socket.onclose = null
        socket.close()
      }
      wsRef.current = null
    }
  }, [url, reconnectNonce, publishStatus])

  useEffect(() => {
    const abortOnLeave = () => {
      try {
        if (wsRef.current?.readyState === WebSocket.OPEN) {
          wsRef.current.send(JSON.stringify({ event: 'ABORT_MISSION' }))
        }
      } catch {
        /* page is unloading */
      }
    }
    window.addEventListener('beforeunload', abortOnLeave)
    window.addEventListener('pagehide', abortOnLeave)
    return () => {
      window.removeEventListener('beforeunload', abortOnLeave)
      window.removeEventListener('pagehide', abortOnLeave)
    }
  }, [])

  return { wsRef, send, sendAbort, link, linkNote }
}
