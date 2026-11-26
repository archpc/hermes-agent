import { EventEmitter } from 'node:events'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import { revealSavedFile, writeSessionExport } from './sessionExport.js'

const tempDirs: string[] = []

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()

    if (dir) {
      rmSync(dir, { force: true, recursive: true })
    }
  }
})

describe('writeSessionExport', () => {
  it.each(['json', 'md', 'html'])('writes %s export to an explicit path', format => {
    const dir = mkdtempSync(join(tmpdir(), 'hermes-save-test-'))

    tempDirs.push(dir)

    const out = writeSessionExport({ content: `hello-${format}`, format }, `out.${format}`, dir)

    expect(out).toBe(join(dir, `out.${format}`))
    expect(readFileSync(out, 'utf8')).toBe(`hello-${format}`)
  })
})

describe('revealSavedFile', () => {
  it('spawns detached open -R on darwin outside vitest', () => {
    const child = Object.assign(new EventEmitter(), { unref: vi.fn() })
    const spawn = vi.fn(() => child as never)

    const ok = revealSavedFile('/tmp/saved.md', {
      env: {},
      platform: () => 'darwin',
      spawn
    })

    expect(ok).toBe(true)
    expect(spawn).toHaveBeenCalledWith('open', ['-R', '/tmp/saved.md'], {
      detached: true,
      stdio: 'ignore'
    })
    expect(child.unref).toHaveBeenCalledTimes(1)

    // Async child error must be swallowed without crashing
    expect(() => child.emit('error', new Error('ENOENT'))).not.toThrow()
  })

  it('skips when VITEST is set or platform is not darwin', () => {
    const spawn = vi.fn()

    expect(revealSavedFile('/tmp/saved.md', { env: { VITEST: 'true' }, platform: () => 'darwin', spawn })).toBe(false)
    expect(revealSavedFile('/tmp/saved.md', { env: {}, platform: () => 'linux', spawn })).toBe(false)
    expect(spawn).not.toHaveBeenCalled()
  })

  it('returns false when spawn throws synchronously', () => {
    const spawn = vi.fn(() => {
      throw new Error('spawn failed')
    })

    expect(revealSavedFile('/tmp/saved.json', { env: {}, platform: () => 'darwin', spawn })).toBe(false)
  })
})
