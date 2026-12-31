#!/bin/sh
set -e

# Publish the two npm embedding packages under the @khive-ai scope:
#   @khive-ai/lattice-embed-wasm   portable pure-wasm channel (all platforms)
#   @khive-ai/lattice-embed        native napi channel + per-platform binaries
#
# Mirrors scripts/publish.sh (crates.io) in style: --dry-run support, ordered
# tiers, fail-closed on a missing artifact.
#
# Immutability: npm name@version tuples cannot be republished. A real publish
# that fails partway therefore leaves an unrepublishable partial release, so
# this script dry-runs the WHOLE release first and only starts real publishes
# once every package packs and every gate (native prepublishOnly test) passes.
# npm has no atomic multi-package publish, so a network or registry failure
# during the real pass can still stop it partway. Run the script again to
# finish: a package npm already has at this version is left as it is when it
# was published from the same source (published_from_same_source below), and
# the rest is published. A package from any other source stops the release,
# and then the version has to be bumped.
#
# Provenance: each package's publishConfig sets access=public. Sigstore
# provenance requires an OIDC-capable publish environment (e.g. GitHub Actions
# with `id-token: write`), which a generic `$CI` does not guarantee, so it is
# gated behind an explicit NPM_PROVENANCE=1 opt-in rather than baked into
# publishConfig (which would hard-fail a local publish).
#
# This file is sourceable as a function library: set PUBLISH_NPM_SH_LIB_ONLY
# to any non-empty value before `. scripts/publish-npm.sh` and every guard
# below is defined as a callable function with no side effects -- main() is
# defined but never invoked. Unset (the normal `sh scripts/publish-npm.sh`
# invocation), the script runs exactly as before. Tests exercise each guard
# by sourcing under the sentinel and calling the function directly, instead
# of cutting a text fragment out of the live source.

# Guard: reject any argv other than "" or "--dry-run". Reads $1 explicitly
# (not the top-level positional parameters) so it can be called standalone
# with an arbitrary value in tests.
parse_argv() {
    case "${1:-}" in
        "")
            MODE="publish"
            ;;
        --dry-run)
            MODE="dry-run"
            ;;
        *)
            echo "usage: $0 [--dry-run]" >&2
            exit 2
            ;;
    esac
}

# Guard: require the platform package.json for $1 (named $3) to exist under
# $2 before anything downstream unconditionally reads it. Split out of
# platform_matrix_guard's loop into its own function -- it is a single,
# self-contained precondition check (no dependency on matrix-guard-local
# state beyond the three values passed in), and isolating it this way means
# a test can call it directly without also running the require() calls that
# follow it in the loop, rather than having to cut a text fragment that stops
# short of them.
check_platform_pkgjson() {  # $1=platform $2=pkgdir $3=pkgjson
    platform="$1"
    pkgdir="$2"
    pkgjson="$3"
    if [ ! -f "$pkgjson" ]; then
        echo "ERROR: missing native binary for platform '$platform' under $pkgdir" >&2
        echo "       the release must include every platform listed in" >&2
        echo "       $NATIVE_DIR/package.json optionalDependencies, not a subset." >&2
        echo "       Cross-platform binaries come from the napi build matrix in CI;" >&2
        echo "       run this from npm-prebuild.yml's publish job, which downloads" >&2
        echo "       the npm-native-prebuilds artifact first." >&2
        exit 1
    fi
}

# Guard: print the exact .node filename platform pkgjson's "main" field
# names, or nothing if it names none OR the value is not trustworthy as a
# bare filename within the platform directory. Shared by
# platform_matrix_guard's fail-closed check below and
# platform_binaries_present's yes/no probe, so both the "exact filename from
# main, not a *.node glob" resolution rule AND this validation rule live in
# exactly one place: a present-but-untrusted "main" (a path separator, a
# ".." segment, or a non-".node" extension) must resolve the same as an
# absent one, since every caller already treats an empty result as
# fail-closed via its own `[ -z "$node_rel" ]` check.
platform_node_rel() {  # $1=pkgjson
    node -e '
        const fs = require("fs")
        const pkg = JSON.parse(fs.readFileSync(process.argv[1], "utf8"))
        const main = pkg.main || ""
        const valid = main && !main.includes("/") && !main.includes("\\") && !main.includes("..") && main.endsWith(".node")
        process.stdout.write(valid ? main : "")
    ' "$1"
}

# Probe: report via exit status alone (never a hard error) whether every
# platform in $NATIVE_DIR/package.json optionalDependencies already has the
# exact .node file its own npm/<platform>/package.json "main" field names --
# the same per-platform resolution platform_matrix_guard enforces below, run
# here as a plain yes/no check instead of a fail-closed exit.
#
# This exists because "napi artifacts --output-dir . --npm-dir npm"
# reconciles --npm-dir against --output-dir: when CI has already downloaded
# every platform's binary straight into npm/<platform>/ (the publish job's
# "Download validated platform packages" step) and --output-dir holds no
# freshly built .node files, the reconciliation deletes the binaries already
# in place and then exits nonzero with "Missing artifacts for configured
# targets" -- there is nothing for it to place. Only when a platform's
# binary is genuinely absent (the local-build fill-in path this step exists
# for) does running it do anything useful.
platform_binaries_present() {
    expected=$(node -p "Object.keys(require('$NATIVE_DIR/package.json').optionalDependencies || {}).map(n => n.replace('@khive-ai/lattice-embed-', '')).join(' ')" 2>/dev/null) || return 1
    if [ -z "$expected" ]; then
        return 1
    fi
    for platform in $expected; do
        pkgdir="$NATIVE_DIR/npm/$platform/"
        pkgjson="${pkgdir}package.json"
        if [ ! -f "$pkgjson" ]; then
            return 1
        fi
        node_rel=$(platform_node_rel "$pkgjson") || return 1
        if [ -z "$node_rel" ] || [ ! -f "${pkgdir}${node_rel}" ]; then
            return 1
        fi
    done
    return 0
}

# Guard: reject a $NATIVE_DIR/package.json whose optionalDependencies is
# COMPLETE relative to itself but INCOMPLETE relative to the actual supported
# platform set. platform_matrix_guard's EXPECTED_PLATFORMS (read by this
# function as a global, same convention as the rest of this file) is derived
# from optionalDependencies, so every check downstream of it -- including the
# empty-set check right above its call site -- validates the release against
# whatever optionalDependencies currently says, even if that list has been
# truncated. Drop entries from optionalDependencies and the "expectation"
# shrinks to match; nothing in that check family can ever notice.
#
# napi.targets is a second, independently-authored field in the same
# package.json: napi-rs's own build tooling ("npm run artifacts" / "npm run
# create-npm-dirs", invoked by main() below and by CI) reads it to decide
# which platforms to compile for and which npm/<platform>/ directories to
# assemble. An edit that only touches optionalDependencies -- the exact shape
# of the defect this guard exists for -- leaves napi.targets untouched, so
# comparing the two catches it.
#
# The exact-set-by-name version of this comparison already exists:
# $NATIVE_DIR/scripts/assert-prebuild-matrix.mjs (run via "npm run
# test:prebuild") cross-checks napi.targets, optionalDependencies, and the CI
# build workflow against one canonical target list. It is wired into
# npm-prebuild.yml's package/publish jobs, but not into this script, so a
# bare `make publish-npm` / `make publish-npm-dry` (Makefile:52-53, which
# call this script directly and never touch that workflow) skip it entirely.
# Run it directly when it is present, so every entry point that reaches this
# guard gets the same exact check CI already runs. Fall back to a count-only
# comparison against napi.targets only when that assertion script is absent
# (e.g. napi-rs's dev tooling was not checked out) -- weaker (it cannot tell
# two platform sets of equal size apart), but it still catches the truncation
# shape this guard exists for, rather than trusting optionalDependencies
# outright whenever the stronger check cannot run. Re-deriving napi-rs's own
# Rust-triple-to-platform-name mapping a second time in this fallback would
# duplicate knowledge assert-prebuild-matrix.mjs already owns; count is the
# comparison available without it.
platform_matrix_completeness_guard() {
    prebuild_matrix_assertion="$NATIVE_DIR/scripts/assert-prebuild-matrix.mjs"
    if [ -f "$prebuild_matrix_assertion" ]; then
        if ! node "$prebuild_matrix_assertion" >/dev/null; then
            echo "ERROR: $prebuild_matrix_assertion failed -- napi.targets," >&2
            echo "       optionalDependencies, and/or the CI build workflow do not all name" >&2
            echo "       the same platform set. Re-run 'node $prebuild_matrix_assertion' to" >&2
            echo "       see which check failed and reconcile the metadata before publishing." >&2
            exit 1
        fi
        return 0
    fi

    napi_target_count=$(node -p "
        (function () {
            var napi = require('$NATIVE_DIR/package.json').napi;
            return napi && Array.isArray(napi.targets) ? napi.targets.length : -1;
        })()
    ")
    if [ "$napi_target_count" = "-1" ]; then
        echo "ERROR: $NATIVE_DIR/package.json has no napi.targets array -- cannot verify" >&2
        echo "       optionalDependencies against it. A real release always declares both." >&2
        exit 1
    fi

    expected_count=0
    for _matrix_completeness_p in $EXPECTED_PLATFORMS; do
        expected_count=$((expected_count + 1))
    done

    if [ "$napi_target_count" != "$expected_count" ]; then
        echo "ERROR: $NATIVE_DIR/package.json declares $napi_target_count napi.targets but" >&2
        echo "       optionalDependencies lists $expected_count platform(s): $EXPECTED_PLATFORMS." >&2
        echo "       These must name the same platform set. Reconcile the two lists before" >&2
        echo "       publishing." >&2
        exit 1
    fi
}

# Guard: require every platform advertised in the main package's
# optionalDependencies to carry its native binary -- not any nonempty subset,
# and not a zero-length set either (an empty optionalDependencies object is
# valid JSON and iterates zero times, which would otherwise publish the wasm
# and native-main packages with no platform binaries backing them at all).
# The real publish path only ever runs in CI against the full napi build
# matrix; a partial or empty local checkout must fail closed here rather
# than silently release a package whose optionalDependencies point at
# platforms nobody published this round.
#
# Per platform, require the EXACT .node file that platform package's own
# "main" field names -- not any *.node match, so a stale or misnamed binary
# left over from a previous build fails closed instead of passing an
# existence glob -- and require that package's declared name and version to
# agree with the platform key and the main package's version, AND require
# the main package's own optionalDependencies entry for this platform to be
# pinned at that exact version too (not a range, wildcard, or "latest"),
# since nothing else here reads what the main package advertises to
# installers. Finally replay the same packlist content guard CI's package
# job runs (assert-platform-packlist.mjs) directly here, so a bare `make
# publish-npm` -- which never touches npm-prebuild.yml -- gets it too
# instead of skipping straight to a real publish untested.
#
# Sets PLATFORM_DIRS (space-separated directories, each backing one
# validated platform package) as a plain global, consumed by main() after
# this function returns -- no `local` anywhere in this function, so that
# assignment (and every other one below) keeps exactly the set -e semantics
# it had at top level: a bare `VAR=$(cmd)` is a simple command whose own
# exit status is the command substitution's, and triggers errexit on
# failure. Combining `local` with a command-substitution assignment on one
# line (`local VAR=$(cmd)`) would instead report the exit status of the
# `local` builtin itself -- which succeeds even when `cmd` failed -- and
# silently defeat that propagation. This function relies on it for every
# `node -p` lookup below, none of which has an explicit `if`/`exit` guard of
# its own.
platform_matrix_guard() {
    EXPECTED_PLATFORMS=$(node -p "Object.keys(require('$NATIVE_DIR/package.json').optionalDependencies).map(n => n.replace('@khive-ai/lattice-embed-', '')).join(' ')")

    if [ -z "$EXPECTED_PLATFORMS" ]; then
        echo "ERROR: $NATIVE_DIR/package.json optionalDependencies is empty -- refusing to" >&2
        echo "       publish a native release with zero platform binaries. A real release" >&2
        echo "       always lists every supported napi target there; an empty set means the" >&2
        echo "       checkout or the metadata itself is broken, not that this round has no" >&2
        echo "       platform binaries to ship." >&2
        exit 1
    fi

    platform_matrix_completeness_guard

    NATIVE_VERSION=$(node -p "require('$NATIVE_DIR/package.json').version")

    PLATFORM_DIRS=""
    for platform in $EXPECTED_PLATFORMS; do
        pkgdir="$NATIVE_DIR/npm/$platform/"
        pkgjson="${pkgdir}package.json"
        check_platform_pkgjson "$platform" "$pkgdir" "$pkgjson"

        node_rel=$(platform_node_rel "$pkgjson")
        node_path="${pkgdir}${node_rel}"
        if [ -z "$node_rel" ] || [ ! -f "$node_path" ]; then
            echo "ERROR: missing native binary for platform '$platform': expected $node_path" >&2
            echo "       (the exact filename $pkgjson's \"main\" field names), not any *.node match." >&2
            echo "       Cross-platform binaries come from the napi build matrix in CI;" >&2
            echo "       run this from npm-prebuild.yml's publish job, which downloads" >&2
            echo "       the npm-native-prebuilds artifact first." >&2
            exit 1
        fi

        plat_name=$(node -p "require('$pkgjson').name")
        expected_name="@khive-ai/lattice-embed-$platform"
        if [ "$plat_name" != "$expected_name" ]; then
            echo "ERROR: $pkgjson has name '$plat_name', expected '$expected_name' for" >&2
            echo "       platform '$platform'." >&2
            exit 1
        fi

        plat_version=$(node -p "require('$pkgjson').version")
        if [ "$plat_version" != "$NATIVE_VERSION" ]; then
            echo "ERROR: $pkgjson is at version $plat_version, but $NATIVE_DIR/package.json" >&2
            echo "       is at $NATIVE_VERSION. Platform packages must move in lockstep with" >&2
            echo "       the main native package." >&2
            exit 1
        fi

        # The two checks above only read the platform package's OWN declared
        # name/version -- neither reads what the main package's own
        # optionalDependencies actually advertises for this platform. Those can
        # disagree independently of everything checked so far: the main package
        # could point installers at a different version (or a non-exact range)
        # of this platform package than the one just validated, which every
        # local-directory check above is blind to. Look the dependency value up
        # by $expected_name (the canonical "@khive-ai/lattice-embed-$platform"
        # key optionalDependencies is always keyed by), not by $plat_name -- a
        # platform package whose own "name" field is wrong is already caught by
        # the guard above and must not also determine which optionalDependencies
        # key this check reads, or a defeated name guard would silently borrow
        # this one's failure and this arm would stop isolating its own guard.
        # Compare literal strings rather than semver-parsing the dependency
        # value -- an exact string match against NATIVE_VERSION is
        # simultaneously the "pinned to this release" check and a rejection of
        # every non-exact form (^1.2.3, ~1.2.3, *, latest, a "x.y.z - a.b.c" or
        # ">=x <y" range expression, or an empty/missing value), none of which
        # can literal-equal a bare version string.
        dep_version=$(node -p "
        const deps = require('$NATIVE_DIR/package.json').optionalDependencies || {};
        deps['$expected_name'] || ''
    ")
        if [ "$dep_version" != "$NATIVE_VERSION" ]; then
            echo "ERROR: $NATIVE_DIR/package.json optionalDependencies declares" >&2
            echo "       '$expected_name' at '$dep_version', but the exact version is" >&2
            echo "       '$NATIVE_VERSION'. The main package's optionalDependencies must pin" >&2
            echo "       each platform package to that exact version -- not a range, wildcard," >&2
            echo "       or 'latest' -- so installers cannot resolve a differently-versioned" >&2
            echo "       platform binary than the one validated here." >&2
            exit 1
        fi

        # The lookup's nonzero status must not trigger errexit here either --
        # land it in an `if` condition, same reasoning as check_version_available
        # below.
        if ! pack_json=$(cd "$pkgdir" && npm pack --dry-run --json 2>/dev/null); then
            echo "ERROR: npm pack --dry-run failed for platform '$platform' under $pkgdir" >&2
            exit 1
        fi
        if ! printf '%s' "$pack_json" | node "$NATIVE_DIR/scripts/assert-platform-packlist.mjs" >/dev/null; then
            echo "ERROR: platform packlist guard failed for '$platform' under $pkgdir -- the" >&2
            echo "       packed tarball did not contain exactly package.json + one .node file" >&2
            echo "       (+ optional README). Re-run 'cd $pkgdir && npm pack --dry-run --json |" >&2
            echo "       node $NATIVE_DIR/scripts/assert-platform-packlist.mjs' to see the" >&2
            echo "       assertion detail." >&2
            exit 1
        fi

        PLATFORM_DIRS="$PLATFORM_DIRS $pkgdir"
    done
}

# Take the platform packages out of $NATIVE_DIR/node_modules. Once npm has them
# at this version, `npm ci` installs the one for this machine, and Node looks
# there before NODE_PATH. The main package's test would then load the copy from
# the registry and not the binary this release built, which guard-artifacts.mjs
# refuses. `npm ci` puts them back. Reads EXPECTED_PLATFORMS as a global.
remove_installed_platform_packages() {
    for platform in $EXPECTED_PLATFORMS; do
        rm -rf "$NATIVE_DIR/node_modules/@khive-ai/lattice-embed-$platform"
    done
}

# Build a temporary NODE_PATH root so the native main package's own
# prepublishOnly test can load its platform binary during `npm publish` in
# the release job. binding.js loads either a .node file next to itself or the
# platform package @khive-ai/lattice-embed-<suffix>. In the release job
# neither resolves: the binaries live under $NATIVE_DIR/npm/<platform>/, and
# no node_modules holds the platform packages (on a first run they are not
# published yet, and remove_installed_platform_packages takes out the ones a
# later run installed). The observed failure was:
#   FL_EMBED_NATIVE_LOAD_FAILED ... Cannot find module '@khive-ai/lattice-embed-linux-x64-gnu'.
#
# The root holds one symlink per platform directory,
# <root>/@khive-ai/lattice-embed-<platform> -> $NATIVE_DIR/npm/<platform>, so
# nothing is copied into the package and its tarball is unchanged. Every
# platform is linked, not only the runner's: binding.js's own platformSuffix()
# picks the match at require time, so the suffix rules stay in one place.
#
# Platforms come from optionalDependencies, the list platform_binaries_present
# and platform_matrix_guard enumerate. A directory that is missing, or whose
# package.json does not declare exactly "@khive-ai/lattice-embed-<platform>",
# is skipped rather than linked; platform_matrix_guard reports the omission.
#
# Prints the root, prepended to any existing NODE_PATH. With no platform
# directory present the root holds no links. The caller removes the root
# (main() does so from an EXIT trap).
build_native_node_path() {
    expected=$(node -p "Object.keys(require('$NATIVE_DIR/package.json').optionalDependencies || {}).map(n => n.replace('@khive-ai/lattice-embed-', '')).join(' ')" 2>/dev/null) || expected=""

    node_path_root=$(mktemp -d "${TMPDIR:-/tmp}/lattice-embed-node-path.XXXXXX")

    scope_dir="$node_path_root/@khive-ai"
    mkdir -p "$scope_dir"

    for platform in $expected; do
        pkgdir="$NATIVE_DIR/npm/$platform"
        if [ ! -d "$pkgdir" ]; then
            continue
        fi
        declared=$(node -p "require('$pkgdir/package.json').name" 2>/dev/null) || declared=""
        if [ "$declared" != "@khive-ai/lattice-embed-$platform" ]; then
            continue
        fi
        ln -s "$pkgdir" "$scope_dir/lattice-embed-$platform"
    done

    if [ -n "${NODE_PATH:-}" ]; then
        echo "$node_path_root:$NODE_PATH"
    else
        echo "$node_path_root"
    fi
}

# Package directories (no trailing slash, each followed by a space) that
# check_version_available found on npm from the same source as this checkout.
# They are neither dry-run nor published again.
ALREADY_PUBLISHED=""

is_already_published() {  # $1=pkgdir
    case " $ALREADY_PUBLISHED" in
        *" ${1%/} "*) return 0 ;;
    esac
    return 1
}

# git on the release checkout, as a function so that tests can replace it.
release_git() {
    git -C "$ROOT" "$@"
}

# Probe: succeed only if the package version npm already has was published by a
# release run from the same source as this checkout. npm records the commit in
# gitHead, and the provenance statement shows that a workflow run published the
# package rather than somebody's working copy. The release job checks out one
# commit, so the published commit is fetched if it is absent. Nothing may differ
# between the two commits except docs/ and this script with its self-test, which
# do not enter any package: a fix to the release procedure must not force a new
# version. A missing field or a failed command counts as a different source.
published_from_same_source() {  # $1=name@version
    published_meta=$(npm view "$1" --json 2>/dev/null) || return 1
    published_commit=$(printf '%s' "$published_meta" | node -e '
        let input = ""
        process.stdin.on("data", c => input += c)
        process.stdin.on("end", () => {
            let meta = JSON.parse(input)
            if (Array.isArray(meta) && meta.length === 1) meta = meta[0]
            const provenance = meta.dist?.attestations?.provenance?.predicateType || ""
            const commit = meta.gitHead || ""
            const valid = provenance.startsWith("https://slsa.dev/provenance/") && /^[0-9a-f]{40}$/.test(commit)
            process.stdout.write(valid ? commit : "")
        })
    ' 2>/dev/null) || return 1
    [ -n "$published_commit" ] || return 1
    release_git cat-file -e "$published_commit^{commit}" 2>/dev/null ||
        release_git fetch --quiet --depth=1 origin "$published_commit" 2>/dev/null || return 1
    release_git diff --quiet "$published_commit" HEAD -- . ':(exclude)docs' \
        ':(exclude)scripts/publish-npm.sh' ':(exclude)scripts/publish-npm-preflight-selftest.sh'
}

# Guard: a package we're about to publish must not exist on npm at this
# version, unless an earlier run of the same release put it there from the same
# source. name@version tuples are immutable, so any other collision needs a
# version bump. Fail closed here, before the first upload.
check_version_available() {
    pkgdir="$1"
    name=$(node -p "require('$pkgdir/package.json').name")
    version=$(node -p "require('$pkgdir/package.json').version")
    # The lookup's nonzero status must not trigger errexit -- it is not an
    # error, it's the "not found" signal this function exists to interpret.
    # A standalone `view_out=$(...)` assignment IS itself a failed command
    # under set -e, so the failure has to land inside an `if` condition
    # instead, where errexit does not apply.
    if view_out=$(npm view "$name@$version" version --json 2>/dev/null); then
        if published_from_same_source "$name@$version"; then
            ALREADY_PUBLISHED="$ALREADY_PUBLISHED${pkgdir%/} "
            echo "npm already has $name@$version from the same source; it will not be published again."
            return 0
        fi
        echo "ERROR: $name@$version is already published on npm and cannot be republished." >&2
        echo "       It was not shown to come from the same source as this checkout." >&2
        echo "       npm name@version tuples are immutable. Bump the version in" >&2
        echo "       $pkgdir/package.json (and every sibling package that must move in" >&2
        echo "       lockstep) before publishing -- this is a coordinated release decision," >&2
        echo "       not something this script infers automatically." >&2
        exit 1
    fi
    # A nonzero exit means either "not found" (the only case that establishes
    # availability) or a lookup failure (DNS/TLS, registry 5xx, auth) that tells
    # us nothing about whether the version is free. `npm view --json` puts the
    # error body on stdout as {"error":{"code":...}}; only E404 counts as
    # not-found -- verified directly against npm 11.8.0's actual output for a
    # missing package: `npm view <missing-name>@<version> version --json`
    # prints {"error":{"code":"E404","summary":"..."}} to stdout and exits
    # nonzero. Anything else must fail the release closed rather than be
    # silently treated as "available".
    error_code=$(printf '%s' "$view_out" | node -e "
        let input = '';
        process.stdin.on('data', c => input += c);
        process.stdin.on('end', () => {
            try {
                console.log(JSON.parse(input).error.code || '');
            } catch {
                console.log('');
            }
        });
    " 2>/dev/null)
    if [ "$error_code" != "E404" ]; then
        echo "ERROR: preflight lookup for $name@$version failed and did not return npm's" >&2
        echo "       not-found response (E404), so availability could not be established." >&2
        echo "       This can be a DNS/TLS failure, a registry 5xx, or an auth problem --" >&2
        echo "       none of which mean the version is free to publish. Raw npm view output:" >&2
        echo "$view_out" >&2
        exit 1
    fi
}

# Guard: read every platform package just published back from the npm
# registry, at this release's exact version, before the main native package
# publishes. The main package pins each platform in optionalDependencies at
# that exact version, so publishing it while a platform version is not yet
# readable on the registry would leave installers on that platform without
# their binary. A platform publish that exits zero is not that evidence; the
# registry answering with the version is. Each package is read up to
# PLATFORM_READBACK_ATTEMPTS times, PLATFORM_READBACK_WAIT seconds apart. The
# defaults allow ten minutes, because the registry can go on serving the answer
# it gave before the publish for about five. A package still unreadable after
# the last attempt stops the script before the main package or the wasm package
# is published; running the release again then continues from there.
# Reads PLATFORM_DIRS as a global, like run_version_checks below.
platform_registry_readback() {
    readback_attempts="${PLATFORM_READBACK_ATTEMPTS:-40}"
    readback_wait="${PLATFORM_READBACK_WAIT:-15}"
    for pkgdir in $PLATFORM_DIRS; do
        name=$(node -p "require('$pkgdir/package.json').name")
        version=$(node -p "require('$pkgdir/package.json').version")
        attempt=1
        while :; do
            # A failed lookup lands in the `if` condition so errexit does not
            # fire on it; only an exact version answer counts as present.
            if seen=$(npm view "$name@$version" version --json 2>/dev/null); then
                seen=$(printf '%s' "$seen" | tr -d '"[:space:]')
                if [ "$seen" = "$version" ]; then
                    echo "registry: $name@$version is published"
                    break
                fi
            fi
            if [ "$attempt" -ge "$readback_attempts" ]; then
                echo "ERROR: $name@$version is not readable on the npm registry after" >&2
                echo "       $readback_attempts attempts. The main native package pins it in" >&2
                echo "       optionalDependencies, so it and the wasm package are not published." >&2
                exit 1
            fi
            attempt=$((attempt + 1))
            sleep "$readback_wait"
        done
    done
}

# Call check_version_available on every package about to be published: the
# portable wasm package, every validated platform subpackage, then the
# native main package. Reads WASM_DIR/PLATFORM_DIRS/NATIVE_DIR as globals so
# a test can stub check_version_available and assert this calls it on the
# right targets in the right order without also running platform_matrix_guard
# first.
run_version_checks() {
    check_version_available "$WASM_DIR"
    for pkgdir in $PLATFORM_DIRS; do
        check_version_available "$pkgdir"
    done
    check_version_available "$NATIVE_DIR"
}

# Run one `npm publish --dry-run` inside package directory $1 and keep what
# npm printed. $2 is the NODE_PATH value for this call, or "-" to leave the
# ambient NODE_PATH untouched (only the native main package's call sets it;
# see full_dryrun_guard below).
#
# A dry-run that exits nonzero stops the script with npm's own exit status,
# as a bare `( cd ... && npm publish --dry-run )` statement did under set -e.
# The status is captured in an `if` so the log is printed before the exit.
#
# A dry-run that exits zero can still show that the real publish will fail.
# In a job that holds an OIDC token (GitHub Actions with `id-token: write`),
# npm trades that token for a publish credential, and the dry-run performs the
# same exchange. When the registry has no trusted publisher for the package it
# answers "OIDC token exchange error - package not found". npm logs that only
# at the verbose level and carries on, so the dry-run passes and the real
# publish fails with E404, possibly after earlier packages were uploaded.
# NPM_CONFIG_LOGLEVEL=verbose is set on the call so the line is printed
# whatever the caller's log level, and a package whose log carries it is added
# to TRUSTED_PUBLISHER_MISSING. Outside an OIDC environment npm makes no
# exchange and prints no such line.
dryrun_publish_checked() {  # $1=pkgdir $2=NODE_PATH value, or "-" for the ambient one
    dryrun_dir="$1"
    dryrun_log=$(mktemp "${TMPDIR:-/tmp}/lattice-npm-dryrun.XXXXXX")
    if [ "$2" = "-" ]; then
        if ( cd "$dryrun_dir" && NPM_CONFIG_LOGLEVEL=verbose npm publish --dry-run ) >"$dryrun_log" 2>&1; then
            dryrun_rc=0
        else
            dryrun_rc=$?
        fi
    else
        if ( cd "$dryrun_dir" && NODE_PATH="$2" NPM_CONFIG_LOGLEVEL=verbose npm publish --dry-run ) >"$dryrun_log" 2>&1; then
            dryrun_rc=0
        else
            dryrun_rc=$?
        fi
    fi
    cat "$dryrun_log"
    if [ "$dryrun_rc" -ne 0 ]; then
        rm -f "$dryrun_log"
        exit "$dryrun_rc"
    fi
    if grep -qF "OIDC token exchange error - package not found" "$dryrun_log"; then
        dryrun_name=$(node -p "require('$dryrun_dir/package.json').name" 2>/dev/null) || dryrun_name="$dryrun_dir"
        TRUSTED_PUBLISHER_MISSING="$TRUSTED_PUBLISHER_MISSING $dryrun_name"
    fi
    rm -f "$dryrun_log"
}

# Guard: dry-run the ENTIRE release before any real publish. This packs wasm
# (prepack rebuild), every present platform subpackage, and the native main
# package (its prepublishOnly runs the artifacts guard script, then `npm
# test`). Any failure here aborts before a single package is published.
#
# Each dry-run goes through dryrun_publish_checked, which exits with npm's
# status at the first failing dry-run and records every package whose
# trusted-publishing exchange answered "package not found". Those packages
# are reported together once every dry-run has run, so one run names all of
# them, and the release stops before the first real upload.
#
# $1 is a PATH-style NODE_PATH value built by build_native_node_path, applied
# to the native main package's dry-run ONLY. That call is the one that runs
# the package's prepublishOnly test, which requires the native binding; the
# wasm and platform packages do not and must keep their ambient NODE_PATH.
full_dryrun_guard() {
    native_node_path="${1:-}"
    TRUSTED_PUBLISHER_MISSING=""
    # npm refuses even a dry-run of a version it already has.
    if ! is_already_published "$WASM_DIR"; then
        dryrun_publish_checked "$WASM_DIR" -
    fi
    for pkgdir in $PLATFORM_DIRS; do
        if ! is_already_published "$pkgdir"; then
            dryrun_publish_checked "$pkgdir" -
        fi
    done
    if ! is_already_published "$NATIVE_DIR"; then
        dryrun_publish_checked "$NATIVE_DIR" "$native_node_path"
    fi
    if [ -n "$TRUSTED_PUBLISHER_MISSING" ]; then
        echo "ERROR: the npm registry answered \"package not found\" to the trusted-publishing" >&2
        echo "       token exchange for:$TRUSTED_PUBLISHER_MISSING" >&2
        echo "       npm has no trusted publisher for these packages that matches this" >&2
        echo "       repository, workflow and environment, so a real publish would fail" >&2
        echo "       with E404, possibly after other packages were already uploaded." >&2
        echo "       Add the trusted publisher for each package on npmjs.com, then run the" >&2
        echo "       release again. Nothing has been published." >&2
        exit 1
    fi
}

# Guard: `npm publish --dry-run` above packs the main package but never
# examines its contents -- it only proves the tarball builds, not that the
# tarball's contents are correct. assert-packlist.mjs is the purpose-built
# content guard for this package, in the same shape the platform packages
# already get from assert-platform-packlist.mjs in npm-prebuild.yml's
# package job.
#
# This calls `npm pack --dry-run --json` directly and pipes its captured
# output to the assertion, the same way platform_matrix_guard's packlist
# check above does -- it does NOT run `npm run packlist` (the package.json
# script that wraps the identical pipeline). A shell pipeline's exit status
# is its last command's by default, so `npm pack --dry-run --json | node
# scripts/assert-packlist.mjs` only reports node's exit code: a failing
# `npm pack` that still emits a well-formed manifest on stdout before dying
# lets the assertion parse that manifest, exit 0, and the pipeline reports
# success. Capturing $pack_json in an `if VAR=$(...)` first, as done here,
# makes the command substitution's own exit status observable and land in
# an `if`, without errexit firing on it -- same technique
# check_version_available uses above, and the same reason
# platform_matrix_guard's own npm-pack call already does this rather than
# piping. Fixing the package.json script instead (e.g. adding
# `set -o pipefail` to the "packlist" script body) was rejected: npm invokes
# "scripts" entries through the platform's default shell, which is not
# guaranteed to support `set -o pipefail` (dash does not), so that fix would
# be silently inert on some platforms; capturing and checking status here
# needs no shell feature beyond command substitution, which every #!/bin/sh
# implementation already provides. `npm run packlist` has no other caller in
# this repo (grepped `.github/workflows/*.yml`, `Makefile`, and `scripts/`),
# so bypassing it here does not change behavior anywhere else.
main_packlist_guard() {
    if ! pack_json=$(cd "$NATIVE_DIR" && npm pack --dry-run --json 2>/dev/null); then
        echo "ERROR: npm pack --dry-run failed for the native main package under $NATIVE_DIR" >&2
        exit 1
    fi
    if ! printf '%s' "$pack_json" | node "$NATIVE_DIR/scripts/assert-packlist.mjs" >/dev/null; then
        echo "ERROR: main packlist guard failed for $NATIVE_DIR -- the packed tarball did" >&2
        echo "       not satisfy assert-packlist.mjs's required-file or forbidden-pattern" >&2
        echo "       checks. Re-run 'cd $NATIVE_DIR && npm pack --dry-run --json | node" >&2
        echo "       scripts/assert-packlist.mjs' to see the assertion detail." >&2
        exit 1
    fi
}

# The repository every published package names. The npm registry checks a
# package's repository.url against the repository its provenance statement was
# signed for, and refuses the upload (HTTP 422) when the field is empty,
# missing or names another repository.
REPOSITORY_URL="https://github.com/ohdearquant/lattice"

# Write repository (type, url, and the package's own directory) into every
# platform package.json present under $NATIVE_DIR/npm/. CI generates those
# files with "napi create-npm-dirs", so the field cannot be relied on to be
# there; the native main package and the wasm package declare it in their
# committed package.json instead. A platform whose directory is absent is
# reported by platform_matrix_guard.
platform_repository_stamp() {
    for pkgjson in "$NATIVE_DIR"/npm/*/package.json; do
        if [ ! -f "$pkgjson" ]; then
            continue
        fi
        platform=$(basename "$(dirname "$pkgjson")")
        node -e '
            const fs = require("fs")
            const [file, url, directory] = process.argv.slice(1)
            const pkg = JSON.parse(fs.readFileSync(file, "utf8"))
            pkg.repository = { type: "git", url, directory }
            fs.writeFileSync(file, JSON.stringify(pkg, null, 2) + "\n")
        ' "$pkgjson" "$REPOSITORY_URL" "npm/lattice-embed-native/npm/$platform"
    done
}

# Guard: every package about to be published (the wasm package, every
# validated platform package and the native main package) must name
# $REPOSITORY_URL as its repository.url. npm rewrites the url to the
# git+https://...git form when it normalizes package.json, so that prefix and
# suffix are accepted. An empty, missing or different url is refused here,
# before any registry call, rather than by the registry after earlier packages
# in the release were already uploaded. Reads WASM_DIR, PLATFORM_DIRS and
# NATIVE_DIR as globals, like run_version_checks.
repository_url_guard() {
    for pkgdir in "$WASM_DIR" $PLATFORM_DIRS "$NATIVE_DIR"; do
        pkgjson="${pkgdir%/}/package.json"
        if ! repo_url=$(node -e '
            const pkg = JSON.parse(require("fs").readFileSync(process.argv[1], "utf8"))
            const r = pkg.repository
            const url = r && typeof r === "object" && typeof r.url === "string" ? r.url : ""
            process.stdout.write(url.replace(/^git\+/, "").replace(/\.git$/, ""))
        ' "$pkgjson"); then
            echo "ERROR: could not read repository.url from $pkgjson" >&2
            exit 1
        fi
        if [ "$repo_url" != "$REPOSITORY_URL" ]; then
            echo "ERROR: $pkgjson has repository.url '$repo_url', expected '$REPOSITORY_URL'." >&2
            echo "       The npm registry refuses a provenance-signed upload whose" >&2
            echo "       repository.url is empty, missing or names another repository." >&2
            exit 1
        fi
    done
}

main() {
    parse_argv "$1"

    # Remove build_native_node_path's temporary root on exit, however main()
    # leaves -- a failed gate (a bare `exit N` inside a guard function), a
    # successful dry-run, or the end of a real publish. The trap is registered
    # here (before the root exists) so an early exit still has somewhere to
    # clean up from, and the value starts empty so the `[ -n ]` test is what
    # makes that registration a no-op until main() has actually built a root.
    # It lives on main() only: a subshell created by `( )` resets traps to
    # their default, so the guards that `cd` into a package cannot re-run it.
    node_path_tmp=""
    trap 'if [ -n "$node_path_tmp" ]; then rm -rf "$node_path_tmp"; fi' EXIT

    PROV=""
    if [ "${NPM_PROVENANCE:-}" = "1" ]; then
        PROV="--provenance"
    fi

    ROOT=$(cd "$(dirname "$0")/.." && pwd)
    WASM_DIR="$ROOT/npm/lattice-embed-wasm"
    NATIVE_DIR="$ROOT/npm/lattice-embed-native"

    # Gather any locally built .node into npm/<platform>/ so the platform
    # subpackages have their binary. Cross-platform binaries come from the napi
    # build matrix in CI (npm-prebuild.yml's `publish` job downloads the
    # collector-validated `npm-native-prebuilds` artifact before this script
    # runs), so when every platform is already populated this step has
    # nothing to do -- and running it anyway would delete those downloaded
    # binaries instead of leaving them alone (see platform_binaries_present
    # above). Skip it in that case; otherwise run it unsuppressed so a real
    # failure aborts here instead of surfacing later as a misleadingly
    # generic "missing binaries" report from platform_matrix_guard.
    if platform_binaries_present; then
        echo "Platform prebuilds already present for every configured target; skipping 'npm run artifacts'."
    else
        ( cd "$NATIVE_DIR" && npm run artifacts )
    fi

    platform_repository_stamp
    platform_matrix_guard
    repository_url_guard

    # Now that PLATFORM_DIRS is validated, build the NODE_PATH root the native
    # package's prepublishOnly test needs. Done for BOTH modes: the dry-run
    # gate below is exactly where the missing-binding failure was observed,
    # and it runs before the mode branch, so a --dry-run release is gated
    # against the same real load a user would hit. The PATH value is threaded
    # to the native publish as an explicit argument so each call site's need
    # for it (and its absence elsewhere) is visible at that call.
    remove_installed_platform_packages
    native_node_path=$(build_native_node_path)
    node_path_tmp=${native_node_path%%:*}

    # ---- Preflight: every version is free on npm, or was put there from this
    # source by an earlier run of the release.
    echo "=== Preflight (version-exists check against the npm registry) ==="
    run_version_checks
    echo "Preflight OK: no version collisions."

    echo "=== Preflight (dry-run: pack + gate the full release) ==="
    full_dryrun_guard "$native_node_path"

    main_packlist_guard
    echo "Preflight OK."

    if [ "$MODE" = "dry-run" ]; then
        echo "=== Dry run complete: nothing published ==="
        exit 0
    fi

    # ---- Real publish: platform subpackages BEFORE the main package that lists
    # them in optionalDependencies, then the portable wasm package.
    echo "=== Publishing to npm ==="
    for pkgdir in $PLATFORM_DIRS; do
        platform=$(basename "$pkgdir")
        echo "--- @khive-ai/lattice-embed-$platform ---"
        if is_already_published "$pkgdir"; then
            echo "already on npm"
        else
            ( cd "$pkgdir" && npm publish $PROV )
        fi
    done

    echo "=== Registry read-back: every platform package before the main package ==="
    platform_registry_readback

    echo "--- @khive-ai/lattice-embed (native main) ---"
    if is_already_published "$NATIVE_DIR"; then
        echo "already on npm"
    else
        ( cd "$NATIVE_DIR" && NODE_PATH="$native_node_path" npm publish $PROV )
    fi

    echo "--- @khive-ai/lattice-embed-wasm (portable wasm) ---"
    if is_already_published "$WASM_DIR"; then
        echo "already on npm"
    else
        ( cd "$WASM_DIR" && npm publish $PROV )
    fi

    echo
    echo "NOTE: on a platform whose native binary was not published, npm resolves"
    echo "      that optional dependency as absent and require('@khive-ai/lattice-embed')"
    echo "      throws FL_EMBED_NATIVE_LOAD_FAILED (the native package does NOT fall"
    echo "      back to wasm on its own). Consumers wanting portable coverage install"
    echo "      @khive-ai/lattice-embed-wasm, which runs everywhere."

    echo "=== Done ==="
}

if [ -z "${PUBLISH_NPM_SH_LIB_ONLY:-}" ]; then
    main "$@"
fi
