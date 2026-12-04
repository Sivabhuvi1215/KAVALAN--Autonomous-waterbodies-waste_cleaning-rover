import { readFile } from 'node:fs/promises'
import path from 'node:path'
import { NextResponse } from 'next/server'

const REPORTS_ROOT = path.resolve(process.cwd(), '..', 'mission_reports')

export async function GET(request: Request) {
  const rel = new URL(request.url).searchParams.get('path') ?? ''
  const normalized = path.normalize(rel).replace(/^(\.\.(\/|\\|$))+/, '')
  const absolute = path.resolve(REPORTS_ROOT, normalized)
  if (!absolute.startsWith(REPORTS_ROOT + path.sep)) {
    return new NextResponse('Forbidden', { status: 403 })
  }
  try {
    const bytes = await readFile(absolute)
    return new NextResponse(bytes, {
      headers: {
        'Content-Type': 'image/jpeg',
        'Cache-Control': 'no-store',
      },
    })
  } catch {
    return new NextResponse('Not found', { status: 404 })
  }
}
