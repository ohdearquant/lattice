// `napi artifacts --output-dir . --npm-dir npm` (the package.json "artifacts"
// script) reconciles --npm-dir against --output-dir: for every configured
// target it looks for a freshly built binary under --output-dir, and when
// one platform's --output-dir binary is absent it deletes that platform's
// existing --npm-dir binary rather than leaving it alone, then exits nonzero
// once nothing is left to place. That is correct when npm/<platform>/ is
// still empty and this step's job is to collect a fresh local build into it,
// and destructive when every platform binary has already been placed there
// by another means (e.g. downloaded prebuilt binaries) with no matching
// fresh build sitting in --output-dir to reconcile against. This guard runs
// as the first half of `prepublishOnly`, and skips its own `npm run
// artifacts` call when every platform in optionalDependencies already
// resolves its exact `main`-named .node file, so a release whose platform
// packages are already fully populated is not silently emptied out during
// `npm publish`.
import { execFileSync } from 'node:child_process'
import { existsSync, readdirSync, readFileSync, realpathSync, statSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const nativeDir = dirname(dirname(fileURLToPath(import.meta.url)))

// A platform package's "main" is trusted only when it resolves to exactly
// the .node file the platform directory ships -- not any existing path the
// field happens to name. Rejects an absent/empty value, a path separator
// (forward or back), a ".." segment, and any extension other than ".node".
export function isValidPlatformMain(main) {
  return Boolean(main) && !main.includes('/') && !main.includes('\\') && !main.includes('..') && main.endsWith('.node')
}

// npm's own executable is `npm.cmd` on Windows; spawning the bare `npm`
// name via execFileSync (no shell) throws ENOENT there instead of running
// the artifacts step.
export function npmCommandFor(platform) {
  return platform === 'win32' ? 'npm.cmd' : 'npm'
}

export function platformBinariesPresent(dir, check) {
  const pkg = JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8'))
  const names = Object.keys(pkg.optionalDependencies || {})
  for (const name of names) {
    const platform = /^@khive-ai\/lattice-embed-([a-z0-9-]+)$/.exec(name)?.[1]
    if (!platform) throw new Error(`Unexpected platform package: ${name}`)
    const folder = join(dir, 'npm', platform)
    const manifest = join(folder, 'package.json')
    if (!existsSync(manifest)) return false
    const { main } = JSON.parse(readFileSync(manifest, 'utf8'))
    if (!isValidPlatformMain(main)) return false
    const binary = join(folder, main)
    if (!existsSync(binary)) return false
    check?.(name, binary)
  }
  return names.length > 0
}

// binding.js tries root binaries first. A previously installed optional
// dependency also wins over the links in the release job's NODE_PATH.
function checkTestBindings(dir) {
  const local = readdirSync(dir).find(name => name.toLowerCase().endsWith('.node'))
  if (local) throw new Error(`Unexpected root binary before npm test: ${local}`)
  const require = createRequire(join(dir, 'binding.js'))
  const present = platformBinariesPresent(dir, (name, expected) => {
    const resolved = realpathSync(require.resolve(name))
    if (resolved !== expected || !statSync(resolved).isFile()) {
      throw new Error(`Wrong binding for ${name}: resolved ${resolved}, expected ${expected}`)
    }
  })
  if (!present) throw new Error('Missing platform binary before npm test')
}

const isMainModule = process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href
if (isMainModule) {
  if (platformBinariesPresent(nativeDir)) {
    console.log(
      'Platform prebuilds already present for every configured target; skipping `napi artifacts`.'
    )
  } else {
    execFileSync(npmCommandFor(process.platform), ['run', 'artifacts'], { cwd: nativeDir, stdio: 'inherit' })
  }
  checkTestBindings(realpathSync(nativeDir))
}
