import { spawn, type SpawnOptions } from 'node:child_process'
import { mkdirSync, writeFileSync } from 'node:fs'
import { homedir, platform } from 'node:os'
import { basename, isAbsolute, join, resolve } from 'node:path'

export type RevealDependencies = {
  env?: NodeJS.ProcessEnv
  platform?: () => string
  spawn?: typeof spawn
}

export interface SessionExportPayload {
  content: string
  filename?: string
  format: string
}

const pad = (n: number) => String(n).padStart(2, '0')

/** `hermes_conversation_YYYYMMDD_HHMMSS.<fmt>`: the classic CLI's /save default name. */
export const defaultSaveName = (format: string, now = new Date()) =>
  `hermes_conversation_${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}_` +
  `${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}.${format}`

/** Best-effort reveal of a `/save` export in macOS Finder. Detached and stdio-ignored so Finder
 *  never leaks into the raw-mode terminal or crashes the TUI if `open` cannot exec. */
export function revealSavedFile(filePath: string, dependencies: RevealDependencies = {}): boolean {
  const env = dependencies.env ?? process.env
  const platformId = dependencies.platform?.() ?? platform()

  if (platformId !== 'darwin' || env.VITEST) {
    return false
  }

  const spawnFn = dependencies.spawn ?? spawn

  try {
    const child = spawnFn('open', ['-R', filePath], {
      detached: true,
      stdio: 'ignore'
    } satisfies SpawnOptions)

    child.once('error', () => {
      // Intentional no-op: a reveal failure must never crash the TUI or fail /save.
    })

    child.unref()

    return true
  } catch {
    return false
  }
}

/** Write a `session.export` payload on THIS machine (the client), never the gateway host: a named
 *  file resolves against `cwd` (the user's launch folder: the launcher starts Node inside the
 *  install), else `<HERMES_HOME>/sessions/saved/<the owner's filename>`. Returns the path written. */
export function writeSessionExport(payload: SessionExportPayload, filename?: string, cwd = process.cwd()): string {
  const home = process.env.HERMES_HOME ?? join(homedir(), '.hermes')

  const path = filename
    ? isAbsolute(filename.replace(/^~(?=$|\/)/, homedir()))
      ? filename.replace(/^~(?=$|\/)/, homedir())
      : resolve(cwd, filename)
    : join(home, 'sessions', 'saved', basename(payload.filename || defaultSaveName(payload.format)))

  mkdirSync(join(path, '..'), { recursive: true })
  writeFileSync(path, payload.content, 'utf8')

  return path
}
