#!/usr/bin/env bash
# bench-compare-impl.sh — A/B benchmark comparison across two git refs.
#
# INVOKE scripts/bench-compare.sh, NOT THIS FILE. This is the measurement body;
# the entry point runs it through scripts/lib/bench_supervision.py, whose
# dedicated process verifies and retains the machine-wide bench-window and
# Metal GPU lock descriptors. This body receives only a cooperative handoff
# pipe. Running this file by accident, or deliberately with only a fabricated
# status file, is refused below — see the comment above verify_locks for the
# exact boundary.
#
# Usage:
#   scripts/bench-compare.sh                        # origin/main vs HEAD (quick)
#   scripts/bench-compare.sh main pr/embed           # explicit base vs head
#   scripts/bench-compare.sh --full main pr/embed    # full Criterion (slow, tight CIs)
#   scripts/bench-compare.sh HEAD~3                  # HEAD~3 vs HEAD
#
# Defaults to report-only --quick. Every comparison uses ABBA order and takes
# approximately twice the former two-arm measurement time. Use --full for
# tighter within-arm Criterion intervals.
# Warmed Cargo invocations inside each sampled arm remain part of its measured workload.
# Settling defaults to PHASE_SAMPLE_INTERVAL; BENCH_SETTLE_SECONDS must be a positive integer.
# Unrepresentably large integers refuse after prebuild, before the arm's quiet admission or sampling.
# Optional Criterion filters:
#   BENCH_GROUPS_INFERENCE="rms_norm|gelu" scripts/bench-compare.sh
#   BENCH_GROUPS_EMBED="simd_dot_product|int8_raw" scripts/bench-compare.sh
# lattice#1515: each of the four ABBA arms is now sampled IN-PHASE (not just at
# the three phase boundaries) for foreign (non-self) CPU load. Cadence is
# PHASE_SAMPLE_INTERVAL seconds (default 5); the refusal ceiling is the same
# BENCH_IDLE_FLOOR the boundary probes use (default 70, so ceiling 30% foreign).
# An arm is refused when EITHER the sampled foreign figure OR an implied foreign
# figure, max(0, 100 - idle - self), exceeds that ceiling. The two agree on an
# ordinary host; inside a PID namespace the process walk sees only the
# namespace's own processes and reads 0.0 however busy the host is, while idle
# still spans the whole machine, so only the implied figure can see the load:
#   PHASE_SAMPLE_INTERVAL=10 BENCH_IDLE_FLOOR=60 scripts/bench-compare.sh
# Optional bench target selection:
#   BENCHES_EMBED="embeddings" CARGO_FEATURES_EMBED="native" scripts/bench-compare.sh
# Groups declared on one revision only are measured and listed separately.
# ABBA comparisons require complete evidence for the shared benchmarks.
# Unset filters run all groups in the default bench targets:
#   lattice-inference: elementwise_cpu_bench
#   lattice-embed: simd
# Uses detached git worktrees for both refs so your working tree stays untouched.
#
# VOCABULARY, because these four are separate and get conflated. A group is
# MEASURED if the bench ran and produced numbers; REPORTED if those numbers
# appear in the report; CLASSIFIED GATING (vs informational) if a regression
# in it contributes to the report's FAIL verdict; and ENFORCED only if that
# FAIL verdict reaches the caller as a non-zero exit status. Classification
# is not regression enforcement: by default this script reports a confirmed
# regression without failing the caller. Measurement-integrity failures are
# always refusals, because report-only still requires an A/B that actually ran.
# Regression enforcement is opt-in via --fail-on-regression, which propagates
# a confirmed-regression status; `make bench-gate` also enforces.
# Use these words literally below.
#
# lattice#714 / lattice#1060: the lattice-embed `simd` bench TARGET is
# informational in --quick mode (the default). Same-toolchain, same-commit
# A/A reproductions in exclusive bench windows repeatedly produced
# confirmed-CI FAIL rows (+8% to +17%, 95% CIs) on identical binaries with
# DISJOINT failing groups across runs — machine-level noise above
# quick-mode resolution, so per-group exemptions were a treadmill. Demoted
# targets are named in ONE validated manifest,
# scripts/lib/bench-quick-informational-targets.txt (validated by
# scripts/perf-bench-gate.py --selftest); their benchmarks are still fully
# measured and rendered — the informational section plus the
# all-measurements table record every number — but classified informational,
# so they cannot produce a FAIL verdict. This manifest is only the quick-noise
# policy. Independently, the configuration calibration allowlist below keeps
# every uncalibrated target/feature pair informational at BOTH resolutions, for
# both crates. A quick-mode result gates only if its exact configuration is
# calibrated and its target is absent from the quick-noise manifest.
#
# Criterion 0.5 permits `/` in group names and uses the same character to join
# group/function/parameter in `--list`, so a flat listing cannot recover the
# group boundary. It also stores every target under one target/criterion tree
# by default. This script instead assigns each bench target a separate
# CRITERION_HOME and passes the exact `<crate>:<bench-target>` key to the gate.
# Classification therefore follows a real target boundary rather than a
# guessed string prefix, and same-named groups in different targets cannot
# affect one another.
#
# --full disables the quick-noise manifest only. It does not grant an
# uncalibrated configuration gating authority in either crate: the exact
# defaults (`lattice-embed:simd`, `lattice-inference:elementwise_cpu_bench`,
# each with no feature override) gate at full resolution, while any
# configuration absent from the calibration allowlist remains informational. Every invocation
# brackets its measurements in ABBA order (base₁, head₁, head₂, base₂); the gate
# combines the forward and reverse ratios in log space and widens the result by
# the measured order-bias envelope. Report-only controls only whether the
# verdict is propagated, not which evidence is collected. Three caveats keep
# full mode from meaning "a regression cannot get past this".
#
# Enforcement: neither mode enforces BY DEFAULT. The gate's exit status is
# captured into GATE_RC at the bottom and re-raised only under
# --fail-on-regression, so by default a FAIL verdict is printed and the script
# still exits 0 — which is why the demotion below is a resolution split rather
# than a coverage hole in the default path. The enforcing path also refuses a
# single fixed-order comparison: incomplete reverse evidence exits 2, and an
# order-bias envelope above the existing 7% FAIL margin exits 3
# (NOT_MEASURABLE), keeping every enforcing caller red without accusing the
# source. Two callers do enforce: --fail-on-regression propagates the gate's
# status (exit 1 confirmed regression, exit 2 the measurement itself is broken,
# exit 3 no source verdict), and
# `make bench-gate` runs the same two default targets unfiltered against the
# perf-baselines branch and returns perf-bench-gate.py's status directly.
#
# Scope: this script benches two caller-selectable targets, not the workspace's
# full bench set — lattice-inference:$BENCHES_INFERENCE (default
# elementwise_cpu_bench) and lattice-embed:$BENCHES_EMBED (default simd). The
# optional BENCH_GROUPS_* filters above narrow it further, so a filtered --full
# run classifies only the selected groups of those two.
#
# A non-default embed target or feature selection is measured and reported
# informationally at both resolutions until its exact configuration is added to
# the explicit full-gate calibration predicate below with reviewed A/A evidence.
# Selecting a target widens the instrument; existence gives it no gating
# authority.
#
# Automation: bench-update.yml runs those targets at full resolution on main
# — on every push touching the perf paths (which include embed's simd source
# and bench) and weekly by cron — and saves the baselines. It does not invoke
# perf-bench-gate.py and takes no regression-specific fail or alert action;
# its ordinary job steps can of course still fail on their own errors. It is
# not silent about regressions either: its README generator compares each
# snapshot against its predecessor and publishes a "Worst step-regression"
# headline. So bench-update.yml itself is regression REPORTING.
#
# Enforcement at full resolution is a separate workflow, perf-postmerge-gate
# .yml: it runs this script with --full --fail-on-regression on perf-path
# merges to main, benching the merged commit against its own parent, and
# fails the job when the gate confirms a regression. Read the two together —
# bench-update.yml maintains the baselines and the trend, the post-merge gate
# is what makes a confirmed regression stop something.
set -euo pipefail

# A caller may hand us an inherited git environment (git exports GIT_INDEX_FILE to
# hooks as a RELATIVE path, and GIT_DIR/GIT_WORK_TREE arrive empty). The worktree
# add/remove calls below write a git index, so an inherited relative GIT_INDEX_FILE
# would resolve against our cwd and hit the caller's real index instead. Nothing in
# this script needs the caller's index state.
unset GIT_INDEX_FILE GIT_DIR GIT_WORK_TREE

if ! REPO="$(cd "$(dirname "$0")/../.." && pwd)"; then
  printf 'bench-compare-impl: FATAL: cannot resolve the repository root from %s (the ' "$0" >&2 || :
  printf 'directory was removed or is unreachable). Refusing to continue.\n' >&2 || :
  exit 2
fi

# scripts/bench-compare.sh (the entry point) resolves and exports PYTHON_BIN
# before it hands off to this body, so the normal path just inherits it. This
# file is also directly invocable (deliberately refused a few lines below,
# once verify_locks runs) or unit-testable standalone, and neither of those
# callers exports PYTHON_BIN — so resolve it here too, but only when it
# didn't already arrive from an entry point, so the entry point's resolution
# still governs the normal path.
if [ -z "${PYTHON_BIN:-}" ]; then
  source "$REPO/scripts/lib/bench-python.sh"
  if ! PYTHON_BIN="$(bench_require_python3 "$0")"; then
    exit 2
  fi
  export PYTHON_BIN
fi

QUICK_FLAGS="--quick"  # adaptive two-point samples in each of four ABBA arms
PHASE_SAMPLE_INTERVAL="${PHASE_SAMPLE_INTERVAL:-5}"
SETTLE_SECONDS="${BENCH_SETTLE_SECONDS-$PHASE_SAMPLE_INTERVAL}"
if [[ ! "$SETTLE_SECONDS" =~ ^[0-9]+$ ]] || [[ ! "$SETTLE_SECONDS" =~ [1-9] ]]; then
  echo "bench-settle: settling seconds must be a positive integer; refusing to measure" >&2
  exit 2
fi
SETTLE_SECONDS="${SETTLE_SECONDS#"${SETTLE_SECONDS%%[!0]*}"}"
RUN_STARTED_UTC="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
if [ -n "${BENCH_HOST_ID:-}" ]; then
  RUN_HOST_ID="configured:${BENCH_HOST_ID}"
else
  RUN_HOST_ID="$("$PYTHON_BIN" "$REPO/scripts/lib/bench-host-id.py")"
fi
RUN_OS="$(uname -srm)"
PROVENANCE_FILE="$REPO/.cache/bench-run-provenance.txt"

# Parse flags before any enforcement-sensitive setup. Both are optional and may
# appear in either order, but they must precede the positional BASE/HEAD pair:
# the first non-flag argument ends flag parsing. A flag written AFTER a ref is
# rejected rather than silently taken as a ref. Use `--` to pass a ref that
# legitimately begins with a dash.
FAIL_ON_REGRESSION=0
AFTER_DDASH=0
while [ $# -gt 0 ]; do
  case "${1:-}" in
    --full)
      QUICK_FLAGS=""
      shift
      ;;
    --fail-on-regression)
      FAIL_ON_REGRESSION=1
      shift
      ;;
    --)
      AFTER_DDASH=1
      shift
      break
      ;;
    -*)
      echo "bench-compare.sh: unknown flag '$1'" >&2
      echo "usage: bench-compare.sh [--full] [--fail-on-regression] [BASE_REF] [HEAD_REF]" >&2
      exit 2
      ;;
    *)
      break
      ;;
  esac
done

# --- Verify the descriptor-free handoff from the dedicated supervisor ---
# scripts/bench-compare.sh routes this body through bench_supervision.py. That
# parent verifies and retains both inherited lock capabilities, samples their
# path identities before and after this process, and gives this shell only a
# non-lock pipe. The shell's receipt, pipe-writer, and contention samples are
# cooperative point-in-time diagnostics; they neither authenticate the holder
# nor prove lock lifetime.
LOCK_STATUS_FILE="${LATTICE_BENCH_LOCK_STATUS:-$REPO/.cache/bench-locks-status.txt}"
LOCK_SUMMARY=""
verify_locks() {
  if [ ! -f "$LOCK_STATUS_FILE" ]; then
    echo "bench-compare: no lock status at $LOCK_STATUS_FILE." >&2
    echo "  Run scripts/bench-compare.sh, not this file directly." >&2
    exit 2
  fi
  LOCK_SUMMARY="$(sed -n 's/^lock=/  /p' "$LOCK_STATUS_FILE")"

  if [ -z "${LATTICE_BENCH_SUPERVISOR_FD:-}" ]; then
    echo "bench-compare: no supervisor handoff pipe" \
         "(LATTICE_BENCH_SUPERVISOR_FD is unset) — refusing to measure." >&2
    echo "  Run scripts/bench-compare.sh, not this file directly." >&2
    exit 2
  fi

  if ! "$PYTHON_BIN" "$REPO/scripts/lib/bench_supervision.py" verify; then
    echo "bench-compare: cooperative supervisor handoff failed —" \
         "refusing to measure." >&2
    exit 2
  fi
}
verify_locks

set +e
(
set -e
supervisor_fd="${LATTICE_BENCH_SUPERVISOR_FD:-}"
if [[ "$supervisor_fd" =~ ^[0-9]+$ ]]; then
  eval "exec ${supervisor_fd}<&-"
fi
unset LATTICE_BENCH_SUPERVISOR_FD
# Only the typed helper receives the broker capability; Cargo and embed do not.
handoff_broker="${LATTICE_GPU_HANDOFF_BROKER:-}"
handoff_token="${LATTICE_GPU_HANDOFF_BROKER_TOKEN:-}"
unset LATTICE_GPU_HANDOFF_BROKER LATTICE_GPU_HANDOFF_BROKER_TOKEN

# --- Machine-state and ambient-load gates ---
# A lock excludes peers; it says nothing about ambient load, thermal pressure,
# power source, or an operator actively using the machine. These checkpoints
# settle the macOS host before every sample, then gate AC power, thermal state,
# HID idle time, and current CPU idle. Linux CI runners have no repository
# equivalent for the macOS hardware probes, so that limitation is recorded
# explicitly while the portable CPU-idle gate still applies.
QUIET_SAMPLES=""
MACHINE_STATE_SAMPLES=""
CHECKPOINT_FILE=""
cleanup_checkpoint() {
  local rc="$1"
  if ! rm -f -- "$CHECKPOINT_FILE"; then
    echo "bench-compare: cannot remove the checkpoint journal." >&2
    if [ "$rc" -eq 0 ]; then rc=2; fi
  fi
  exit "$rc"
}

machine_state_probe() {
  local label="$1" platform record rc=0
  if ! platform="$(uname -s)"; then
    echo "bench-compare: could not identify the host platform — refusing." >&2
    exit 2
  fi
  if [ "$platform" = "Darwin" ]; then
    record="$(
      "$PYTHON_BIN" "$REPO/scripts/perf_governor.py" \
        --checkpoint \
        --label "$label" \
        --cooldown 30 \
        --afk-threshold 30
    )" || rc=$?
  else
    record="$(
      "$PYTHON_BIN" "$REPO/scripts/lib/machine-state-probe.py" --label "$label"
    )" || rc=$?
  fi
  if [ "$rc" -ne 0 ] || [ -z "$record" ]; then
    echo "bench-compare: machine-state checkpoint '$label' failed or returned" \
         "no record — refusing to certify this A/B." >&2
    exit 2
  fi
  echo "[state] $label: $record"
  if ! printf 'machine_state=%s\n' "$record" >> "$CHECKPOINT_FILE"; then
    echo "bench-compare: cannot retain machine-state checkpoint '$label'." >&2
    exit 2
  fi
  MACHINE_STATE_SAMPLES="${MACHINE_STATE_SAMPLES}${MACHINE_STATE_SAMPLES:+
}$record"
}

quiet_gate() {
  local label="$1" phase="$2" line rc=0
  local probe_args=(--label "$label")
  machine_state_probe "$label"
  if [ -n "${PERF_POSTMERGE_STATUS_DIR:-}" ]; then
    probe_args+=(--phase "$phase" --jsonl-out "$AMBIENT_SAMPLES_FILE")
  fi
  line="$("$PYTHON_BIN" "$REPO/scripts/lib/quiet-probe.py" "${probe_args[@]}")" || rc=$?
  echo "$line"
  if ! printf 'ambient=%s\n' "$line" >> "$CHECKPOINT_FILE"; then
    echo "bench-compare: cannot retain quiet checkpoint '$label'." >&2
    exit 2
  fi
  QUIET_SAMPLES="${QUIET_SAMPLES}${QUIET_SAMPLES:+
}$line"
  if [ "$rc" -ne 0 ]; then
    if [ -n "${PERF_POSTMERGE_STATUS_DIR:-}" ]; then
      return 0
    fi
    echo "bench-compare: machine was not quiet at '$label' — refusing to" \
         "certify this A/B. Set BENCH_IDLE_FLOOR to judge against a" \
         "different floor, and say so wherever the numbers are quoted." >&2
    exit 2
  fi
}

# --- In-phase ambient-load sampling (lattice#1515) ---
# quiet_gate samples the original boundaries and each post-build settling
# boundary; load that starts and ends between checkpoints is invisible. These
# helpers sample DURING each of the four measured arms instead. Started
# immediately before an arm's first run_bench call and stopped by the EXIT
# trap set inside phase_sampler_start, so both ordinary completion and an
# early require_measured exit always stop and reap the sampler -- it never
# races the next arm. phase_gate is called once per arm, after that arm's
# subshell has already exited (so strictly after the sampler stopped),
# never mid-arm.
#
# READINESS HANDSHAKE (Amendment 2, lattice#1515 CI): on a slower-to-schedule
# Linux runner, an arm this short can end -- firing the EXIT trap's `kill` --
# before the freshly-forked sampler's interpreter has reached
# `signal.signal(SIGTERM, ...)`. The default SIGTERM action then terminates
# it silently with zero samples, indistinguishable from a dead instrument.
# The sampler now installs its handlers before anything else and touches
# `<outfile>.ready` once they're live; phase_sampler_start polls for that
# marker (100 x 0.1s = 10s budget) before returning, so a kill delivered
# after phase_sampler_start returns is always handled. A marker that never
# appears means the sampler failed to even start (crashed, missing
# interpreter, etc.) -- an instrument fault, refused the same as a dead
# sampler, never treated as a loud machine.
PHASE_LOAD_ROOT="$REPO/.cache/bench-compare-criterion/phase-load"
PHASE_LOAD_SAMPLES=""

phase_load_file() {
  printf '%s/%s.jsonl' "$PHASE_LOAD_ROOT" "$1"
}

phase_sampler_start() {
  local arm="$1" outfile ready_file poll self_pid
  mkdir -p "$PHASE_LOAD_ROOT"
  outfile="$(phase_load_file "$arm")"
  ready_file="${outfile}.ready"
  : > "$outfile"
  rm -f "$ready_file"
  # Under --gpu-handoff the supervisor launches the admitted benchmark as a
  # sibling of this script (bench_handoff.py), so a self tree rooted at "$$"
  # never reaches it. The supervisor is this script's parent, so root there
  # instead. Without handoff every measured process descends from "$$".
  self_pid="$$"
  if [ -n "$handoff_broker" ]; then
    self_pid="$PPID"
  fi
  "$PYTHON_BIN" "$REPO/scripts/lib/phase-load-sampler.py" \
    --arm "$arm" --self-pid "$self_pid" --out "$outfile" \
    --interval "$PHASE_SAMPLE_INTERVAL" &
  local sampler_pid=$!
  # shellcheck disable=SC2064 -- expand sampler_pid now, not at trap-fire time
  trap "kill $sampler_pid 2>/dev/null || true; wait $sampler_pid 2>/dev/null || true" EXIT
  for ((poll = 0; poll < 100; poll++)); do
    if [ -f "$ready_file" ]; then
      return 0
    fi
    sleep 0.1
  done
  echo "bench-compare: in-phase sampler for '$arm' did not start" >&2
  exit 2
}

phase_gate() {
  local arm="$1" outfile line rc=0
  outfile="$(phase_load_file "$arm")"
  local report_args=(--arm "$arm" --in "$outfile" --floor "${BENCH_IDLE_FLOOR:-70}")
  if [ -n "${PERF_POSTMERGE_STATUS_DIR:-}" ]; then
    report_args+=(--jsonl-out "$PHASE_LOAD_STATUS_FILE")
  fi
  line="$("$PYTHON_BIN" "$REPO/scripts/lib/phase-load-report.py" \
    "${report_args[@]}")" || rc=$?
  rm -f "${outfile}.ready"
  echo "$line"
  PHASE_LOAD_SAMPLES="${PHASE_LOAD_SAMPLES}${PHASE_LOAD_SAMPLES:+
}$line"
  if [ "$rc" -eq 2 ]; then
    echo "bench-compare: in-phase sampler for '$arm' produced no usable samples" \
         "— refusing to certify this A/B." >&2
    exit 2
  fi
  if [ "$rc" -eq 1 ]; then
    if [ -n "${PERF_POSTMERGE_STATUS_DIR:-}" ]; then
      return 0
    fi
    echo "bench-compare: in-phase load during '$arm' exceeded the foreign-load" \
         "ceiling — refusing to certify this A/B. Set BENCH_IDLE_FLOOR to judge" \
         "against a different floor, and say so wherever the numbers are quoted." >&2
    exit 2
  fi
}

if [ -n "${PERF_POSTMERGE_STATUS_DIR:-}" ]; then
  if ! mkdir -p "$PERF_POSTMERGE_STATUS_DIR"; then
    printf 'bench-compare: FATAL: cannot create PERF_POSTMERGE_STATUS_DIR %s\n' \
      "$PERF_POSTMERGE_STATUS_DIR" >&2 || :
    exit 2
  fi
  AMBIENT_SAMPLES_FILE="$PERF_POSTMERGE_STATUS_DIR/ambient-samples.jsonl"
  if ! { : > "$AMBIENT_SAMPLES_FILE"; } 2>/dev/null; then
    printf 'bench-compare: FATAL: cannot create %s\n' "$AMBIENT_SAMPLES_FILE" >&2 || :
    exit 2
  fi
  PHASE_LOAD_STATUS_FILE="$PERF_POSTMERGE_STATUS_DIR/phase-load-summaries.jsonl"
  if ! { : > "$PHASE_LOAD_STATUS_FILE"; } 2>/dev/null; then
    printf 'bench-compare: FATAL: cannot create %s\n' "$PHASE_LOAD_STATUS_FILE" >&2 || :
    exit 2
  fi
fi
BASE_REF="${1:-origin/main}"
HEAD_REF="${2:-HEAD}"

# Reject dash-led leftovers. Without this a misplaced flag becomes a ref and the
# script benches against garbage, which is worse than refusing: it produces a
# confident-looking A/B nobody asked for.
#
# `--` opts out, and that opt-out has to be honored HERE, not just in the parser
# above: the parser only shifts `--` away, so without this guard the very
# arguments `--` was meant to protect land back in "$@" and are rejected by the
# loop below. Advertising an escape hatch that the next ten lines then close is
# worse than having none, because the diagnostic names it as the remedy.
if [ "$AFTER_DDASH" = "0" ]; then
  for arg in "$@"; do
    case "$arg" in
      -*)
        echo "bench-compare.sh: '$arg' looks like a flag but follows a positional" \
             "argument; flags must precede BASE/HEAD (use -- for a literal ref)" >&2
        echo "usage: bench-compare.sh [--full] [--fail-on-regression] [BASE_REF] [HEAD_REF]" >&2
        exit 2
        ;;
    esac
  done
fi
if [ "$#" -gt 2 ]; then
  echo "bench-compare.sh: too many positional arguments ($#); expected at most" \
       "BASE_REF and HEAD_REF" >&2
  exit 2
fi

# Explicit admission freezes refs before the supervisor enters its lock window.
if [ -n "$handoff_broker" ]; then
  BASE_FULL_SHA="${LATTICE_GPU_HANDOFF_BASE_SHA:?missing admitted base SHA}"
  HEAD_FULL_SHA="${LATTICE_GPU_HANDOFF_HEAD_SHA:?missing admitted head SHA}"
else
  if ! BASE_FULL_SHA="$(
    git -C "$REPO" rev-parse --verify --end-of-options "${BASE_REF}^{commit}" 2>/dev/null
  )"; then
    echo "bench-compare: base ref '$BASE_REF' is not a commit — refusing." >&2
    exit 2
  fi
  if ! HEAD_FULL_SHA="$(
    git -C "$REPO" rev-parse --verify --end-of-options "${HEAD_REF}^{commit}" 2>/dev/null
  )"; then
    echo "bench-compare: head ref '$HEAD_REF' is not a commit — refusing." >&2
    exit 2
  fi
fi
BASE_SHA="${BASE_FULL_SHA:0:10}"
HEAD_SHA="${HEAD_FULL_SHA:0:10}"

HEAD_WT="$REPO/.cache/bench-compare-head"
if [ "$HEAD_REF" = "HEAD" ]; then
  HEAD_MODE="detached snapshot worktree"
else
  HEAD_MODE="detached worktree"
fi
HEAD_DIR="$HEAD_WT"
GATE_SCRIPT="$REPO/scripts/perf-bench-gate.py"

print_execution_provenance() {
  echo "  head arm: $HEAD_MODE"
  echo "  gate: scripts/perf-bench-gate.py from the invoking checkout"
  echo "  python: $PYTHON_BIN"
}

require_commit_clean_head() {
  if [ "$HEAD_REF" != "HEAD" ]; then
    return
  fi
  local current_head status
  if ! current_head="$(
    git -C "$REPO" rev-parse --verify --end-of-options 'HEAD^{commit}' 2>/dev/null
  )"; then
    echo "bench-compare: cannot resolve the invoking HEAD commit — refusing." >&2
    exit 2
  fi
  if [ "$current_head" != "$HEAD_FULL_SHA" ]; then
    echo "bench-compare: the invoking HEAD commit changed during the run — refusing." >&2
    echo "  expected $HEAD_FULL_SHA" >&2
    echo "  observed $current_head" >&2
    exit 2
  fi
  if ! status="$(git -C "$REPO" status --porcelain=v1 --untracked-files=normal)"; then
    echo "bench-compare: cannot inspect the invoking HEAD worktree — refusing." >&2
    exit 2
  fi
  if [ -n "$status" ]; then
    echo "bench-compare: the invoking HEAD worktree is not commit-clean — refusing." >&2
    echo "  Commit or remove tracked, staged, and untracked changes so the measured" >&2
    echo "  source is exactly reconstructible from the recorded head SHA." >&2
    exit 2
  fi
}

echo "=== bench-compare: $BASE_REF ($BASE_SHA) vs $HEAD_REF ($HEAD_SHA) ==="
print_execution_provenance
require_commit_clean_head
if ! mkdir -p "$REPO/.cache" || \
   ! CHECKPOINT_FILE="$(mktemp "$REPO/.cache/bench-checkpoints.XXXXXX")"; then
  echo "bench-compare: cannot create the run's checkpoint journal." >&2
  exit 2
fi
trap 'cleanup_checkpoint "$?"' EXIT
quiet_gate "before first arm" "before"

# --- Keep Spotlight out of the benchmark build trees ---
# .cache protects the detached base/head worktrees. The separate target marker
# protects build artifacts created by callers outside these detached worktrees.
# Recreate both every run because deleting either tree deletes its own marker.
# Inert on non-macOS. Fail-closed: refuse to measure without the protection
# rather than emit numbers that look trustworthy and are not.
"$REPO/scripts/lib/ensure-noindex-marker.sh" "$REPO/.cache"
"$REPO/scripts/lib/ensure-noindex-marker.sh" "$REPO/target"

# --- Worktree for base ref ---
WT="$REPO/.cache/bench-compare-base"
if [ -d "$WT" ]; then
  git -C "$REPO" worktree remove --force "$WT" 2>/dev/null || rm -rf "$WT"
fi
git -C "$REPO" worktree add --detach --end-of-options "$WT" "$BASE_FULL_SHA" 2>&1 | tail -1

# --- One Cargo target directory per arm ---
# A caller's CARGO_TARGET_DIR (or CARGO_BUILD_TARGET_DIR, or a build.target-dir in
# a user Cargo config) would otherwise be shared by both worktrees. Cargo names a
# workspace member's artifacts without the checkout's absolute path, so both arms
# write the same bench executable name, and a re-bench of the older checkout finds
# the newer arm's executable fresh and runs it without compiling. The reverse-order
# base arm then times head code, which reads as order bias. Each arm gets its own
# directory: under the caller's root when one is set, else its worktree's target.
ARM_TARGET_ROOT="${CARGO_TARGET_DIR:-${CARGO_BUILD_TARGET_DIR:-}}"
use_arm_target() {
  local arm="$1" worktree="$2" dir
  if [ -n "$ARM_TARGET_ROOT" ]; then
    dir="$ARM_TARGET_ROOT/bench-compare-$arm"
  else
    dir="$worktree/target"
  fi
  if ! mkdir -p "$dir" || ! "$REPO/scripts/lib/ensure-noindex-marker.sh" "$dir"; then
    echo "ERROR: cannot prepare the $arm arm's target directory $dir; refusing to measure" >&2
    exit 2
  fi
  export CARGO_TARGET_DIR="$dir"
  unset CARGO_BUILD_TARGET_DIR
}

command_version() {
  local directory="$1"; shift
  local output
  if ! output="$(cd "$directory" && "$@" 2>&1)" || [ -z "$output" ]; then
    printf '%s' "unavailable"
    return
  fi
  printf '%s' "$output" | tr '\n' ';'
}

criterion_version() {
  local lockfile="$1/Cargo.lock"
  if [ ! -f "$lockfile" ]; then
    printf '%s' "unavailable"
    return
  fi
  awk '
    $0 == "name = \"criterion\"" { in_criterion = 1; next }
    in_criterion && /^version = "/ {
      value = $0
      sub(/^version = "/, "", value)
      sub(/"$/, "", value)
      print value
      exit
    }
    in_criterion && /^\[\[package\]\]/ { exit }
  ' "$lockfile"
}

BASE_RUSTC="$(command_version "$WT" rustc --version)"
BASE_CARGO="$(command_version "$WT" cargo --version)"
BASE_CRITERION="$(criterion_version "$WT")"
[ -n "$BASE_CRITERION" ] || BASE_CRITERION="unavailable"

cleanup() {
  local rc="$?"
  git -C "$REPO" worktree remove --force "$WT" 2>/dev/null || true
  git -C "$REPO" worktree remove --force "$HEAD_WT" 2>/dev/null || true
  cleanup_checkpoint "$rc"
}
trap cleanup EXIT

# --- Bench list (same as ADR-058 Phase 1) ---
# BENCHES_INFERENCE / BENCHES_EMBED are overridable so a PR can point this
# script at a different existing bench target without hand-rolling a separate
# A/B script. The matching CARGO_FEATURES_* value supports targets gated behind
# crate features and is passed as one exact `--features` argument in every arm.
BENCHES_INFERENCE="${BENCHES_INFERENCE:-elementwise_cpu_bench}"
CARGO_FEATURES_INFERENCE="${CARGO_FEATURES_INFERENCE:-}"
BENCHES_EMBED="${BENCHES_EMBED:-simd}"
CARGO_FEATURES_EMBED="${CARGO_FEATURES_EMBED:-}"
BENCH_GROUPS_INFERENCE="${BENCH_GROUPS_INFERENCE:-}"
BENCH_GROUPS_EMBED="${BENCH_GROUPS_EMBED:-}"
BENCH_BASELINE_NAME="compare-base"
BENCH_HEAD_BASELINE_NAME="compare-head"
EMBED_BENCH_COMMAND=(cargo bench --locked -p lattice-embed --bench "$BENCHES_EMBED")
if [ -n "$CARGO_FEATURES_EMBED" ]; then
  EMBED_BENCH_COMMAND+=(--features "$CARGO_FEATURES_EMBED")
fi

# Full-resolution gating is an allowlist because choosing another target or
# feature selection changes the instrument before any benchmark function
# executes. Additions require reviewed same-configuration A/A calibration and
# threshold evidence under ADR-087 D3/D5; otherwise the target remains
# informational at every resolution.
#
# The allowlist is keyed by the FULL `<crate>:<target>|<features>` configuration and
# applies to both crates. It used to be embed-only, and the reason it survived that way
# is worth keeping: the driver that runs PR-time A/Bs passed group filters and nothing
# else, so no caller could select another inference target and the asymmetry had no
# instance. That is a statement about who was calling, not about what the gate would do
# when someone did. Once the target and features became reachable, the first non-default
# inference run at full resolution would have voted on thresholds nobody calibrated for
# it -- and voting is the failure direction, because an uncalibrated PASS reads exactly
# like a calibrated one.
#
# The reason stated above is not crate-specific. Neither is this now.
configuration_has_full_gate_calibration() {
  case "$1|$2" in
    'lattice-embed:simd|') return 0 ;;
    'lattice-inference:elementwise_cpu_bench|') return 0 ;;
    *) return 1 ;;
  esac
}

# Keep Criterion evidence target-qualified without giving up Cargo's shared
# compilation target. CRITERION_HOME controls only Criterion's report/baseline
# tree; Cargo continues to use each worktree's normal target directory.
#
# Root paths are keyed by BENCH TARGET, not just by crate: both target names
# are caller-overridable, so two runs that pick different targets must never
# share a directory — Criterion's own report tree keys by group/function only,
# and two different bench targets can and do declare
# same-named or different groups into what would otherwise be one shared
# directory. A target name reaches the filesystem as a path component here,
# so it is sanitized first: anything outside [A-Za-z0-9._-] becomes '_', and
# a name that sanitizes to nothing refuses rather than silently keying every
# such target into the same empty-string directory.
sanitize_target_component() {
  local raw="$1" clean
  clean="$(printf '%s' "$raw" | tr -c 'A-Za-z0-9._-' '_')"
  if [ -z "$clean" ]; then
    echo "bench-compare: bench target name '$raw' sanitizes to an empty path" \
         "component — refusing." >&2
    exit 2
  fi
  printf '%s' "$clean"
}

BENCH_CRITERION_ROOT="$REPO/.cache/bench-compare-criterion"
BENCHES_INFERENCE_KEY="$(sanitize_target_component "$BENCHES_INFERENCE")"
if [ "$BENCHES_INFERENCE_KEY" = f16_convert_bench ]; then
  BENCHES_INFERENCE_KEY=elementwise_cpu_bench
fi
BENCHES_EMBED_KEY="$(sanitize_target_component "$BENCHES_EMBED")"
BASE_INFERENCE_CRITERION_ROOT="$BENCH_CRITERION_ROOT/base/inference/$BENCHES_INFERENCE_KEY/criterion"
BASE_EMBED_CRITERION_ROOT="$BENCH_CRITERION_ROOT/base/embed/$BENCHES_EMBED_KEY/criterion"
INFERENCE_CRITERION_ROOT="$BENCH_CRITERION_ROOT/head/inference/$BENCHES_INFERENCE_KEY/criterion"
EMBED_CRITERION_ROOT="$BENCH_CRITERION_ROOT/head/embed/$BENCHES_EMBED_KEY/criterion"
HEAD_CONTROL_INFERENCE_CRITERION_ROOT="$BENCH_CRITERION_ROOT/order-control/head/inference/$BENCHES_INFERENCE_KEY/criterion"
HEAD_CONTROL_EMBED_CRITERION_ROOT="$BENCH_CRITERION_ROOT/order-control/head/embed/$BENCHES_EMBED_KEY/criterion"
BASE_CONTROL_INFERENCE_CRITERION_ROOT="$BENCH_CRITERION_ROOT/order-control/base/inference/$BENCHES_INFERENCE_KEY/criterion"
BASE_CONTROL_EMBED_CRITERION_ROOT="$BENCH_CRITERION_ROOT/order-control/base/embed/$BENCHES_EMBED_KEY/criterion"

# Each arm's root is wiped immediately before the phase that populates it, not
# just created if absent: keying stops two DIFFERENT targets from sharing a
# directory, but says nothing about a group a PRIOR run under the same key
# left behind (renamed, removed, or from before this fix shipped). An `rm -rf`
# whose argument came back empty or unmoored is the exact failure this repo's
# rules exist to prevent, so the path is asserted non-empty and confined under
# $BENCH_CRITERION_ROOT before anything is removed; both are already
# guaranteed by sanitize_target_component and the fixed prefix construction
# above, this is the second, independent check at the point of deletion.
clear_criterion_root() {
  local root="$1"
  if [ -z "$root" ]; then
    echo "bench-compare: internal error — empty Criterion root path passed to" \
         "clear_criterion_root; refusing to remove anything." >&2
    exit 2
  fi
  case "$root" in
    "$BENCH_CRITERION_ROOT"/*) ;;
    *)
      echo "bench-compare: internal error — '$root' is not under the expected" \
           "Criterion cache root '$BENCH_CRITERION_ROOT'; refusing to remove it." >&2
      exit 2
      ;;
  esac
  rm -rf -- "$root"
  mkdir -p -- "$root"
}

clear_criterion_root "$BASE_INFERENCE_CRITERION_ROOT"
clear_criterion_root "$BASE_EMBED_CRITERION_ROOT"
clear_criterion_root "$HEAD_CONTROL_INFERENCE_CRITERION_ROOT"
clear_criterion_root "$HEAD_CONTROL_EMBED_CRITERION_ROOT"
clear_criterion_root "$BASE_CONTROL_INFERENCE_CRITERION_ROOT"
clear_criterion_root "$BASE_CONTROL_EMBED_CRITERION_ROOT"
if [ "$FAIL_ON_REGRESSION" = "1" ]; then
  "$PYTHON_BIN" "$GATE_SCRIPT" "$BASE_INFERENCE_CRITERION_ROOT" \
    --baseline-name "$BENCH_BASELINE_NAME" --prepare-baseline-copy
  "$PYTHON_BIN" "$GATE_SCRIPT" "$BASE_EMBED_CRITERION_ROOT" \
    --baseline-name "$BENCH_BASELINE_NAME" --prepare-baseline-copy
fi
"$PYTHON_BIN" "$GATE_SCRIPT" "$HEAD_CONTROL_INFERENCE_CRITERION_ROOT" \
  --baseline-name "$BENCH_HEAD_BASELINE_NAME" --prepare-baseline-copy
"$PYTHON_BIN" "$GATE_SCRIPT" "$HEAD_CONTROL_EMBED_CRITERION_ROOT" \
  --baseline-name "$BENCH_HEAD_BASELINE_NAME" --prepare-baseline-copy
"$PYTHON_BIN" "$GATE_SCRIPT" "$BASE_CONTROL_INFERENCE_CRITERION_ROOT" \
  --baseline-name "$BENCH_HEAD_BASELINE_NAME" --prepare-baseline-copy
"$PYTHON_BIN" "$GATE_SCRIPT" "$BASE_CONTROL_EMBED_CRITERION_ROOT" \
  --baseline-name "$BENCH_HEAD_BASELINE_NAME" --prepare-baseline-copy

# --- Measurement-integrity helpers ---
# `cargo bench ... | grep -E "time:" || true` discards cargo's status TWICE: a
# pipeline reports its LAST command (grep), and `|| true` then resets
# PIPESTATUS to 0. So a bench that failed to build or died mid-run looked
# exactly like a bench that produced no matching lines, and the A/B continued
# with half its measurements missing. Verified: after `p | grep x || true`,
# ${PIPESTATUS[0]} reads 0 even when p exited 7.
#
# Cargo's exit status is necessary and not sufficient. A bench invocation whose
# Criterion filter matches no benchmark exits 0 having measured nothing, and a
# target that emits no Criterion output contributes no comparison for the gate
# to reconcile — absence leaves no artifact to be found missing. So each
# invocation also reports how many measurement lines it actually printed:
# that is the only evidence available at the point where the run's INTENT is
# known. Downstream, each target has its own Criterion root, but an empty root
# still cannot prove a benchmark was supposed to populate it.
BENCH_RC=0
BENCH_LINES=0
run_bench() {
  local filter="$1"; shift
  BENCH_RC=0
  BENCH_LINES=0
  local output matched
  output="$(mktemp)"
  matched="$(mktemp)"
  if "$@" >"$output" 2>&1; then
    BENCH_RC=0
  else
    BENCH_RC=$?
  fi
  grep -E "$filter" "$output" >"$matched" || true
  BENCH_LINES="$(wc -l < "$matched" | tr -d ' ')"
  if [ "$BENCH_RC" -ne 0 ]; then
    cat "$output" >&2
  else
    cat "$matched"
  fi
  rm -f "$output" "$matched"
}

# A partial A/B is not weaker evidence that nothing regressed, it is no
# evidence: the target that failed is precisely the one nobody measured. Exit 2
# (measurement broken) rather than 1 (confirmed regression) because the two ask
# the reader for opposite responses. Report-only changes regression handling,
# not whether missing evidence is accepted as a measurement.
require_measured() {
  local what="$1" rc="$2" lines="${3:-}"
  if [ "$rc" -ne 0 ]; then
    echo "bench-compare: $what failed (exit $rc) — refusing to certify a partial A/B." >&2
    exit 2
  fi
  # An invocation that exits 0 having printed no measurement line ran no
  # benchmark (a filter that matches nothing is the ordinary way to get here).
  # Its target then produces no Criterion comparison at all, and a gate that
  # reconciles comparisons found against comparisons judged cannot see it:
  # there is nothing on disk to be missing. Caught here, where the target is
  # still named, or not at all.
  if [ -n "$lines" ] && [ "$lines" -eq 0 ]; then
    echo "bench-compare: $what exited 0 but produced no measurements — refusing to certify a partial A/B." >&2
    exit 2
  fi
}

prebuild_embed() {
  local what="$1" rc=0
  "${EMBED_BENCH_COMMAND[@]}" --no-run || rc=$?
  require_measured "$what" "$rc"
}

settle_arm() {
  local arm="$1" rc=0
  echo "bench-compare: settling '$arm' for ${SETTLE_SECONDS}s before quiet admission"
  "$PYTHON_BIN" "$REPO/scripts/lib/bench_settle.py" \
    --seconds "$SETTLE_SECONDS" --arm "$arm" || rc=$?
  require_measured "$arm post-build settling" "$rc"
}

# Warm the inference bench executable before the sampled window, so any
# re-link happens outside it. Each arm re-enters its own target directory
# (see use_arm_target). The first-arm builds double as presence checks; the
# control arms already know the target is present.
prebuild_inference() {
  local what="$1" rc=0
  cargo bench --locked -p lattice-inference --bench "$BENCHES_INFERENCE" ${CARGO_FEATURES_INFERENCE:+--features "$CARGO_FEATURES_INFERENCE"} --no-run || rc=$?
  require_measured "$what" "$rc"
}

# The GPU handoff builds into its own target directory, and `measure` builds
# from inside the sampled window. Warm that exact build before the window
# opens: same frozen-plan entry, same argv, cwd, environment and target
# directory, without launching the executable or acknowledging a handoff.
prebuild_handoff() {
  local what="$1" home="$2" entry="$3" revision="$4" rc=0 output
  shift 4
  output="$(mktemp)"
  if env CRITERION_HOME="$home" \
       "$PYTHON_BIN" "$REPO/scripts/lib/bench_admission.py" prebuild \
       --entry "$entry" --revision "$revision" --target "$BENCHES_INFERENCE" \
       --features "$CARGO_FEATURES_INFERENCE" -- "$@" >"$output" 2>&1; then
    rc=0
  else
    rc=$?
    cat "$output" >&2
  fi
  rm -f "$output"
  require_measured "$what" "$rc"
}

# --- Build + bench base ---
echo ""
echo "--- Building + benching BASE ($BASE_SHA) ---"
# Handoff admission already checks each revision's target declaration and required
# features without compiling. Only its own prebuild should warm the admitted target
# directory; probing Cargo's default directory would compile a second copy.
BASE_PHASE_RC=0
(
  cd "$WT"
  use_arm_target base "$WT"
  # Only bench what exists — some benches may not exist on older refs. That
  # tolerance is right for a human comparing against an old ref and wrong for
  # the enforcing lane, where "absent" and "failed to compile" arrive on the
  # same channel and one of them silently deletes half the comparison.
  BASE_INFERENCE_PRESENT=0
  if [ -n "$handoff_broker" ] || cargo bench --locked -p lattice-inference --bench "$BENCHES_INFERENCE" ${CARGO_FEATURES_INFERENCE:+--features "$CARGO_FEATURES_INFERENCE"} --no-run 2>/dev/null; then
    BASE_INFERENCE_PRESENT=1
  fi
  prebuild_embed "base lattice-embed:$BENCHES_EMBED build (--no-run)"
  # Sampler starts AFTER the --no-run build check: that build is self load
  # anyway, but the window boundaries must be the measurement, not the build.
  if [ -n "$handoff_broker" ] && [ "$BASE_INFERENCE_PRESENT" = "1" ]; then
    prebuild_handoff "base lattice-inference:$BENCHES_INFERENCE prebuild" \
      "$BASE_INFERENCE_CRITERION_ROOT" base1 "$BASE_FULL_SHA" \
      ${BENCH_GROUPS_INFERENCE:+"$BENCH_GROUPS_INFERENCE"} --save-baseline "$BENCH_BASELINE_NAME" --noplot $QUICK_FLAGS
  fi
  settle_arm "base1"
  quiet_gate "after base1 settling" "settled-base1"
  phase_sampler_start "base1"
  if [ "$BASE_INFERENCE_PRESENT" = "1" ]; then
    if [ -n "$handoff_broker" ]; then
      run_bench "time:" env CRITERION_HOME="$BASE_INFERENCE_CRITERION_ROOT" \
        LATTICE_GPU_HANDOFF_BROKER="$handoff_broker" \
        LATTICE_GPU_HANDOFF_BROKER_TOKEN="$handoff_token" \
        "$PYTHON_BIN" "$REPO/scripts/lib/bench_admission.py" measure \
        --entry base1 --revision "$BASE_FULL_SHA" --target "$BENCHES_INFERENCE" \
        --features "$CARGO_FEATURES_INFERENCE" -- \
        ${BENCH_GROUPS_INFERENCE:+"$BENCH_GROUPS_INFERENCE"} --save-baseline "$BENCH_BASELINE_NAME" --noplot $QUICK_FLAGS
    else
      run_bench "time:" env CRITERION_HOME="$BASE_INFERENCE_CRITERION_ROOT" cargo bench --locked -p lattice-inference --bench "$BENCHES_INFERENCE" ${CARGO_FEATURES_INFERENCE:+--features "$CARGO_FEATURES_INFERENCE"} -- ${BENCH_GROUPS_INFERENCE:+"$BENCH_GROUPS_INFERENCE"} --save-baseline "$BENCH_BASELINE_NAME" --noplot $QUICK_FLAGS
    fi
    require_measured "base lattice-inference:$BENCHES_INFERENCE" "$BENCH_RC" "$BENCH_LINES"
  else
    require_measured "base lattice-inference:$BENCHES_INFERENCE build (--no-run)" 1
    echo "  ($BENCHES_INFERENCE not present on $BASE_SHA — skipping)"
  fi
  run_bench "time:" env CRITERION_HOME="$BASE_EMBED_CRITERION_ROOT" "${EMBED_BENCH_COMMAND[@]}" -- ${BENCH_GROUPS_EMBED:+"$BENCH_GROUPS_EMBED"} --save-baseline "$BENCH_BASELINE_NAME" --noplot $QUICK_FLAGS
  require_measured "base lattice-embed:$BENCHES_EMBED" "$BENCH_RC" "$BENCH_LINES"
) || BASE_PHASE_RC=$?
# `exit` inside `( ... )` leaves the SUBSHELL, so the status has to be caught
# and re-raised here or the refusal above is itself swallowed.
if [ "$BASE_PHASE_RC" -ne 0 ]; then exit "$BASE_PHASE_RC"; fi
phase_gate "base1"

# --- Copy base criterion data to HEAD's target ---
echo ""
echo "--- Building + benching HEAD ($HEAD_SHA) ---"

if [ -d "$HEAD_WT" ]; then
  git -C "$REPO" worktree remove --force "$HEAD_WT" 2>/dev/null || rm -rf "$HEAD_WT"
fi
git -C "$REPO" worktree add --detach --end-of-options \
  "$HEAD_WT" "$HEAD_FULL_SHA" 2>&1 | tail -1

HEAD_RUSTC="$(command_version "$HEAD_DIR" rustc --version)"
HEAD_CARGO="$(command_version "$HEAD_DIR" cargo --version)"
HEAD_CRITERION="$(criterion_version "$HEAD_DIR")"
[ -n "$HEAD_CRITERION" ] || HEAD_CRITERION="unavailable"

copy_base_artifacts() {
  local what="$1"; shift
  local rc=0
  rsync "$@" || rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "bench-compare: $what failed (rsync exit $rc) — refusing to certify a partial A/B." >&2
    return 2
  fi
  return 0
}

prepare_target_root() {
  local target="$1" base_root="$2" head_root="$3" baseline_name="$4"
  "$PYTHON_BIN" "$GATE_SCRIPT" "$head_root" \
    --baseline-name "$baseline_name" --prepare-baseline-copy
  copy_base_artifacts "$target selected baseline copy" \
    -a "$base_root/" "$head_root/" \
    --include="**/$baseline_name/**" --include='*/' --exclude='*'
  "$PYTHON_BIN" "$GATE_SCRIPT" "$head_root" \
    --baseline-name "$baseline_name" --prepare-head
}

# Wiped here, immediately before the head phase populates them (base-arm
# baseline copy, then head's own run) — same rationale as the base-side clear
# above, applied to the head-side roots at the point the head phase begins.
clear_criterion_root "$INFERENCE_CRITERION_ROOT"
clear_criterion_root "$EMBED_CRITERION_ROOT"

prepare_target_root \
  "lattice-inference:$BENCHES_INFERENCE" \
  "$BASE_INFERENCE_CRITERION_ROOT" "$INFERENCE_CRITERION_ROOT" \
  "$BENCH_BASELINE_NAME"
prepare_target_root \
  "lattice-embed:$BENCHES_EMBED" \
  "$BASE_EMBED_CRITERION_ROOT" "$EMBED_CRITERION_ROOT" \
  "$BENCH_BASELINE_NAME"

HEAD_PHASE_RC=0
(
  cd "$HEAD_DIR"
  use_arm_target head "$HEAD_DIR"
  HEAD_INFERENCE_PRESENT=0
  if [ -n "$handoff_broker" ] || cargo bench --locked -p lattice-inference --bench "$BENCHES_INFERENCE" ${CARGO_FEATURES_INFERENCE:+--features "$CARGO_FEATURES_INFERENCE"} --no-run 2>/dev/null; then
    HEAD_INFERENCE_PRESENT=1
  fi
  prebuild_embed "head lattice-embed:$BENCHES_EMBED build (--no-run)"
  if [ -n "$handoff_broker" ] && [ "$HEAD_INFERENCE_PRESENT" = "1" ]; then
    prebuild_handoff "head lattice-inference:$BENCHES_INFERENCE prebuild" \
      "$INFERENCE_CRITERION_ROOT" head1 "$HEAD_FULL_SHA" \
      ${BENCH_GROUPS_INFERENCE:+"$BENCH_GROUPS_INFERENCE"} --baseline-lenient "$BENCH_BASELINE_NAME" --noplot $QUICK_FLAGS
  fi
  settle_arm "head1"
  quiet_gate "after head1 settling" "settled-head1"
  phase_sampler_start "head1"
  if [ "$HEAD_INFERENCE_PRESENT" = "1" ]; then
    if [ -n "$handoff_broker" ]; then
      run_bench "time:|change:" env CRITERION_HOME="$INFERENCE_CRITERION_ROOT" \
        LATTICE_GPU_HANDOFF_BROKER="$handoff_broker" \
        LATTICE_GPU_HANDOFF_BROKER_TOKEN="$handoff_token" \
        "$PYTHON_BIN" "$REPO/scripts/lib/bench_admission.py" measure \
        --entry head1 --revision "$HEAD_FULL_SHA" --target "$BENCHES_INFERENCE" \
        --features "$CARGO_FEATURES_INFERENCE" -- \
        ${BENCH_GROUPS_INFERENCE:+"$BENCH_GROUPS_INFERENCE"} --baseline-lenient "$BENCH_BASELINE_NAME" --noplot $QUICK_FLAGS
    else
      run_bench "time:|change:" env CRITERION_HOME="$INFERENCE_CRITERION_ROOT" cargo bench --locked -p lattice-inference --bench "$BENCHES_INFERENCE" ${CARGO_FEATURES_INFERENCE:+--features "$CARGO_FEATURES_INFERENCE"} -- ${BENCH_GROUPS_INFERENCE:+"$BENCH_GROUPS_INFERENCE"} --baseline-lenient "$BENCH_BASELINE_NAME" --noplot $QUICK_FLAGS
    fi
    require_measured "head lattice-inference:$BENCHES_INFERENCE" "$BENCH_RC" "$BENCH_LINES"
  else
    require_measured "head lattice-inference:$BENCHES_INFERENCE build (--no-run)" 1
    echo "  ($BENCHES_INFERENCE not present on $HEAD_SHA — skipping)"
  fi
  run_bench "time:|change:" env CRITERION_HOME="$EMBED_CRITERION_ROOT" "${EMBED_BENCH_COMMAND[@]}" -- ${BENCH_GROUPS_EMBED:+"$BENCH_GROUPS_EMBED"} --baseline-lenient "$BENCH_BASELINE_NAME" --noplot $QUICK_FLAGS
  require_measured "head lattice-embed:$BENCHES_EMBED" "$BENCH_RC" "$BENCH_LINES"
) || HEAD_PHASE_RC=$?
if [ "$HEAD_PHASE_RC" -ne 0 ]; then exit "$HEAD_PHASE_RC"; fi
phase_gate "head1"

# The midpoint probe separates the two order strata. The enclosing lock
# remains held throughout all four arms.
quiet_gate "between order strata" "between"

echo ""
echo "--- Re-benching HEAD for reverse-order control ($HEAD_SHA) ---"
HEAD_CONTROL_PHASE_RC=0
(
  cd "$HEAD_DIR"
  use_arm_target head "$HEAD_DIR"
  if [ -z "$handoff_broker" ]; then
    prebuild_inference "head control lattice-inference:$BENCHES_INFERENCE build (--no-run)"
  fi
  prebuild_embed "head control lattice-embed:$BENCHES_EMBED build (--no-run)"
  if [ -n "$handoff_broker" ]; then
    prebuild_handoff "head control lattice-inference:$BENCHES_INFERENCE prebuild" \
      "$HEAD_CONTROL_INFERENCE_CRITERION_ROOT" head2 "$HEAD_FULL_SHA" \
      ${BENCH_GROUPS_INFERENCE:+"$BENCH_GROUPS_INFERENCE"} --save-baseline "$BENCH_HEAD_BASELINE_NAME" --noplot $QUICK_FLAGS
  fi
  settle_arm "head2"
  quiet_gate "after head2 settling" "settled-head2"
  phase_sampler_start "head2"
  if [ -n "$handoff_broker" ]; then
    run_bench "time:" env CRITERION_HOME="$HEAD_CONTROL_INFERENCE_CRITERION_ROOT" \
      LATTICE_GPU_HANDOFF_BROKER="$handoff_broker" \
      LATTICE_GPU_HANDOFF_BROKER_TOKEN="$handoff_token" \
      "$PYTHON_BIN" "$REPO/scripts/lib/bench_admission.py" measure \
      --entry head2 --revision "$HEAD_FULL_SHA" --target "$BENCHES_INFERENCE" \
      --features "$CARGO_FEATURES_INFERENCE" -- \
      ${BENCH_GROUPS_INFERENCE:+"$BENCH_GROUPS_INFERENCE"} --save-baseline "$BENCH_HEAD_BASELINE_NAME" --noplot $QUICK_FLAGS
  else
    run_bench "time:" env CRITERION_HOME="$HEAD_CONTROL_INFERENCE_CRITERION_ROOT" cargo bench --locked -p lattice-inference --bench "$BENCHES_INFERENCE" ${CARGO_FEATURES_INFERENCE:+--features "$CARGO_FEATURES_INFERENCE"} -- ${BENCH_GROUPS_INFERENCE:+"$BENCH_GROUPS_INFERENCE"} --save-baseline "$BENCH_HEAD_BASELINE_NAME" --noplot $QUICK_FLAGS
  fi
  require_measured "head control lattice-inference:$BENCHES_INFERENCE" "$BENCH_RC" "$BENCH_LINES"
  run_bench "time:" env CRITERION_HOME="$HEAD_CONTROL_EMBED_CRITERION_ROOT" "${EMBED_BENCH_COMMAND[@]}" -- ${BENCH_GROUPS_EMBED:+"$BENCH_GROUPS_EMBED"} --save-baseline "$BENCH_HEAD_BASELINE_NAME" --noplot $QUICK_FLAGS
  require_measured "head control lattice-embed:$BENCHES_EMBED" "$BENCH_RC" "$BENCH_LINES"
) || HEAD_CONTROL_PHASE_RC=$?
if [ "$HEAD_CONTROL_PHASE_RC" -ne 0 ]; then exit "$HEAD_CONTROL_PHASE_RC"; fi
phase_gate "head2"

prepare_target_root \
  "lattice-inference:$BENCHES_INFERENCE reverse-order control" \
  "$HEAD_CONTROL_INFERENCE_CRITERION_ROOT" \
  "$BASE_CONTROL_INFERENCE_CRITERION_ROOT" \
  "$BENCH_HEAD_BASELINE_NAME"
prepare_target_root \
  "lattice-embed:$BENCHES_EMBED reverse-order control" \
  "$HEAD_CONTROL_EMBED_CRITERION_ROOT" \
  "$BASE_CONTROL_EMBED_CRITERION_ROOT" \
  "$BENCH_HEAD_BASELINE_NAME"

echo ""
echo "--- Re-benching BASE for reverse-order control ($BASE_SHA) ---"
BASE_CONTROL_PHASE_RC=0
(
  cd "$WT"
  use_arm_target base "$WT"
  if [ -z "$handoff_broker" ]; then
    prebuild_inference "base control lattice-inference:$BENCHES_INFERENCE build (--no-run)"
  fi
  prebuild_embed "base control lattice-embed:$BENCHES_EMBED build (--no-run)"
  if [ -n "$handoff_broker" ]; then
    prebuild_handoff "base control lattice-inference:$BENCHES_INFERENCE prebuild" \
      "$BASE_CONTROL_INFERENCE_CRITERION_ROOT" base2 "$BASE_FULL_SHA" \
      ${BENCH_GROUPS_INFERENCE:+"$BENCH_GROUPS_INFERENCE"} --baseline-lenient "$BENCH_HEAD_BASELINE_NAME" --noplot $QUICK_FLAGS
  fi
  settle_arm "base2"
  quiet_gate "after base2 settling" "settled-base2"
  phase_sampler_start "base2"
  if [ -n "$handoff_broker" ]; then
    run_bench "time:|change:" env CRITERION_HOME="$BASE_CONTROL_INFERENCE_CRITERION_ROOT" \
      LATTICE_GPU_HANDOFF_BROKER="$handoff_broker" \
      LATTICE_GPU_HANDOFF_BROKER_TOKEN="$handoff_token" \
      "$PYTHON_BIN" "$REPO/scripts/lib/bench_admission.py" measure \
      --entry base2 --revision "$BASE_FULL_SHA" --target "$BENCHES_INFERENCE" \
      --features "$CARGO_FEATURES_INFERENCE" -- \
      ${BENCH_GROUPS_INFERENCE:+"$BENCH_GROUPS_INFERENCE"} --baseline-lenient "$BENCH_HEAD_BASELINE_NAME" --noplot $QUICK_FLAGS
  else
    run_bench "time:|change:" env CRITERION_HOME="$BASE_CONTROL_INFERENCE_CRITERION_ROOT" cargo bench --locked -p lattice-inference --bench "$BENCHES_INFERENCE" ${CARGO_FEATURES_INFERENCE:+--features "$CARGO_FEATURES_INFERENCE"} -- ${BENCH_GROUPS_INFERENCE:+"$BENCH_GROUPS_INFERENCE"} --baseline-lenient "$BENCH_HEAD_BASELINE_NAME" --noplot $QUICK_FLAGS
  fi
  require_measured "base control lattice-inference:$BENCHES_INFERENCE" "$BENCH_RC" "$BENCH_LINES"
  run_bench "time:|change:" env CRITERION_HOME="$BASE_CONTROL_EMBED_CRITERION_ROOT" "${EMBED_BENCH_COMMAND[@]}" -- ${BENCH_GROUPS_EMBED:+"$BENCH_GROUPS_EMBED"} --baseline-lenient "$BENCH_HEAD_BASELINE_NAME" --noplot $QUICK_FLAGS
  require_measured "base control lattice-embed:$BENCHES_EMBED" "$BENCH_RC" "$BENCH_LINES"
) || BASE_CONTROL_PHASE_RC=$?
if [ "$BASE_CONTROL_PHASE_RC" -ne 0 ]; then exit "$BASE_CONTROL_PHASE_RC"; fi
phase_gate "base2"

quiet_gate "after final arm" "after"
require_commit_clean_head

write_run_provenance() {
  local finished_utc criterion_mode enforcement
  finished_utc="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  if [ -n "$QUICK_FLAGS" ]; then
    criterion_mode="quick"
  else
    criterion_mode="full"
  fi
  if [ "$FAIL_ON_REGRESSION" = "1" ]; then
    enforcement="fail-on-regression"
  else
    enforcement="report-only"
  fi

  mkdir -p "$(dirname "$PROVENANCE_FILE")"
  {
    printf 'schema=lattice-bench-provenance-v3\n'
    printf 'settle_seconds=%s\n' "$SETTLE_SECONDS"
    printf 'started_utc=%s\n' "$RUN_STARTED_UTC"
    printf 'finished_utc=%s\n' "$finished_utc"
    printf 'host_id=%s\n' "$RUN_HOST_ID"
    printf 'os=%s\n' "$RUN_OS"
    printf 'base_ref=%s\n' "$BASE_REF"
    printf 'base_sha=%s\n' "$BASE_FULL_SHA"
    printf 'head_ref=%s\n' "$HEAD_REF"
    printf 'head_sha=%s\n' "$HEAD_FULL_SHA"
    printf 'head_mode=detached-worktree\n'
    printf 'base_rustc=%s\n' "$BASE_RUSTC"
    printf 'head_rustc=%s\n' "$HEAD_RUSTC"
    printf 'base_cargo=%s\n' "$BASE_CARGO"
    printf 'head_cargo=%s\n' "$HEAD_CARGO"
    printf 'base_criterion=%s\n' "$BASE_CRITERION"
    printf 'head_criterion=%s\n' "$HEAD_CRITERION"
    printf 'criterion_mode=%s\n' "$criterion_mode"
    printf 'baseline_name=%s\n' "$BENCH_BASELINE_NAME"
    printf 'targets=lattice-inference:%s, lattice-embed:%s\n' \
      "$BENCHES_INFERENCE" "$BENCHES_EMBED"
    printf 'inference_features=%s\n' "${CARGO_FEATURES_INFERENCE:-<none>}"
    printf 'embed_features=%s\n' "${CARGO_FEATURES_EMBED:-<none>}"
    printf "filters=inference='%s' embed='%s'\n" \
      "${BENCH_GROUPS_INFERENCE:-<all>}" "${BENCH_GROUPS_EMBED:-<all>}"
    printf 'enforcement=%s\n' "$enforcement"
    while IFS= read -r line; do
      [ -n "$line" ] && printf 'lock=%s\n' "$line"
    done <<< "$LOCK_SUMMARY"
    if ! cat "$CHECKPOINT_FILE"; then
      return 2
    fi
    while IFS= read -r line; do
      [ -n "$line" ] && printf 'phase_load=%s\n' "$line"
    done <<< "$PHASE_LOAD_SAMPLES"
  } > "$PROVENANCE_FILE"
}

if ! write_run_provenance; then
  echo "bench-compare: cannot publish run checkpoint provenance." >&2
  exit 2
fi
if ! "$PYTHON_BIN" "$GATE_SCRIPT" --validate-provenance "$PROVENANCE_FILE"; then
  echo "bench-compare: run checkpoint provenance is invalid — refusing to measure." >&2
  exit 2
fi
if ! QUIET_SAMPLES="$(sed -n 's/^ambient=//p' "$CHECKPOINT_FILE")" || \
   ! MACHINE_STATE_SAMPLES="$(sed -n 's/^machine_state=//p' "$CHECKPOINT_FILE")"; then
  echo "bench-compare: cannot read run checkpoints for the report." >&2
  exit 2
fi

# --- Report ---
# The conditions go in the report, not just in the log. A number that does not
# record what produced it is indistinguishable from one produced under good
# conditions, and a reader weeks later cannot reconstruct the difference. This
# block is what makes a quoted figure auditable: which refs, which targets and
# features (both are overridable, so the defaults are not a guarantee), which
# resolution, whether the machine was isolated, and how quiet it actually was.
echo ""
echo "=== Run conditions ==="
printf '  cargo target protection: %s\n' "${LATTICE_BENCH_CARGO_TARGET_PROTECTION:-unavailable}"
echo "  base: $BASE_REF ($BASE_SHA)   head: $HEAD_REF ($HEAD_SHA)"
print_execution_provenance
echo "  resolution: ${QUICK_FLAGS:---full}"
echo "  targets: lattice-inference:$BENCHES_INFERENCE, lattice-embed:$BENCHES_EMBED"
echo "  inference features: ${CARGO_FEATURES_INFERENCE:-<none>}"
echo "  embed features: ${CARGO_FEATURES_EMBED:-<none>}"
echo "  filters: inference='${BENCH_GROUPS_INFERENCE:-<all>}' embed='${BENCH_GROUPS_EMBED:-<all>}'"
echo "  enforcement: $([ "$FAIL_ON_REGRESSION" = "1" ] && echo "--fail-on-regression (regression status propagated)" || echo "report-only (regressions reported; measurement failures still refuse)")"
echo "  arm order: ABBA (base₁ → head₁ → head₂ → base₂)"
echo "  locks:"
echo "$LOCK_SUMMARY"
echo "  ambient load:"
echo "$QUIET_SAMPLES" | sed 's/^/    /'
echo "  machine state:"
echo "$MACHINE_STATE_SAMPLES" | sed 's/^/    /'
echo "  in-phase load (lattice#1515, sampled DURING each arm, not just at boundaries):"
echo "$PHASE_LOAD_SAMPLES" | sed 's/^/    /'

# --- Reconcile reported groups against the bench target's declared groups ---
# Path-keying and the clears above stop a stray group from surviving into a
# target's root by construction. This is the independent check at the point
# of reporting: it does not trust that construction, it verifies the outcome.
# Before the gate reads a root, compare the Criterion groups actually present
# in it (the first path component of every change/estimates.json — exactly
# what perf-bench-gate.py's find_change_files/parse_bench walk to build the
# report) against the groups the target's bench SOURCE declares. A group
# present but undeclared refuses the run rather than being reported: this is
# the third state the run can end in — not pass, not a confirmed regression,
# but "the instrument's output does not match its subject."
#
# Declared groups are read by grepping the bench source for literal
# `benchmark_group("...")` arguments — lexical, not semantic. This misses:
#   - a group name built at runtime (format!, a variable, a match arm)
#     instead of written as a string literal;
#   - a benchmark registered directly via `c.bench_function(...)` with no
#     enclosing group, which gets its own top-level directory named after the
#     function rather than a declared group name.
# Neither pattern occurs today in elementwise_cpu_bench.rs, f16_convert_bench
# .rs, or embed's simd.rs: every group.bench_function/group.bench_with_input
# call in those three files sits inside a benchmark_group(...) block, and a
# bare `c.bench_function` (not `group.bench_function`) does not appear in any
# of them (checked by grep over the three files during this fix). A future
# bench target using either pattern needs this derivation extended — until
# then, a group registered that way is invisible to this guard, so it is a
# lower bound on what gets caught, not a proof that nothing can slip past it.
bench_source_for_target() {
  local head_dir="$1" crate_dir="$2" bench_name="$3"
  local benches_dir candidate base_resolved resolved
  benches_dir="$head_dir/crates/$crate_dir/benches"
  candidate="$benches_dir/$bench_name.rs"
  if [ ! -d "$benches_dir" ] || [ ! -f "$candidate" ]; then
    echo "bench-compare: expected bench source '$candidate' does not exist —" \
         "refusing to reconcile without a declared-group source." >&2
    exit 2
  fi
  if ! base_resolved="$(cd "$benches_dir" && pwd -P)"; then
    echo "bench-compare: cannot resolve '$benches_dir' — refusing." >&2
    exit 2
  fi
  resolved="$base_resolved/$(basename "$candidate")"
  case "$resolved" in
    "$base_resolved"/*) ;;
    *)
      echo "bench-compare: bench source '$candidate' resolves outside" \
           "'$base_resolved' — refusing." >&2
      exit 2
      ;;
  esac
  printf '%s' "$resolved"
}

# The comparison runs in Criterion's directory namespace, not the source's.
# Criterion 0.5.1 (`make_filename_safe`, src/report.rs) writes a group named
# `backward_stage0/gdn_backward` to the directory `backward_stage0_gdn_backward`:
# each of ? " / \ * < > : | ^ becomes `_`, and the result is cut to 64 bytes at
# a character boundary. Each declared name is mapped the same way before the
# comparison. A declared name that needs the cut and contains a non-ASCII byte
# refuses rather than guessing where the boundary falls.
criterion_group_dir() {
  local mapped
  mapped="$(printf '%s' "$1" | LC_ALL=C tr '?"/\\*<>:|^' '__________')"
  if [ "$(printf '%s' "$mapped" | LC_ALL=C wc -c | tr -d ' ')" -gt 64 ]; then
    if printf '%s' "$mapped" | LC_ALL=C command grep -q '[^ -~]'; then
      echo "bench-compare: declared group '$1' is longer than 64 bytes and" \
           "not ASCII, so its Criterion directory cannot be derived; refusing." >&2
      return 1
    fi
    mapped="$(printf '%s' "$mapped" | LC_ALL=C cut -c1-64)"
  fi
  printf '%s\n' "$mapped"
}

declared_groups_from_source() {
  local bench_source="$1" names name mapped out=""
  # A source declaring no literal group makes the grep exit 1, and under pipefail a
  # failing substitution would end the script here with no message. Let the empty
  # result reach the caller's refusal, which names the file and the reason.
  names="$(command grep -oE 'benchmark_group\("[^"]+"\)' "$bench_source" \
    | command sed -E 's/^benchmark_group\("(.*)"\)$/\1/' || true)"
  [ -n "$names" ] || return 0
  # The loop reads a here-string rather than a pipe so a name whose directory
  # cannot be derived returns from this function instead of ending a subshell.
  while IFS= read -r name; do
    mapped="$(criterion_group_dir "$name")" || return 2
    out+="$mapped"$'\t'"$name"$'\n'
  done <<< "$names"
  printf '%s' "$out" | LC_ALL=C sort -u
}

require_declared_groups() {
  local target="$1" bench_source="$2" declared

  declared="$(declared_groups_from_source "$bench_source")" || return 2
  if [ -z "$declared" ]; then
    echo "bench-compare: $target: found zero declared Criterion groups in" \
         "$bench_source — refusing. An empty declared set would let every" \
         "reported group pass unreconciled." >&2
    return 2
  fi
  printf '%s\n' "$declared"
}

reconcile_criterion_groups() {
  local target="$1" criterion_root="$2" bench_source="$3" declared="$4"
  local actual stray

  if [ ! -d "$criterion_root" ]; then
    return 0
  fi

  actual="$(
    find "$criterion_root" -type f -path '*/change/estimates.json' -print 2>/dev/null \
      | while IFS= read -r f; do
          rel="${f#"$criterion_root"/}"
          printf '%s\n' "${rel%%/*}"
        done \
      | LC_ALL=C sort -u
  )"
  if [ -z "$actual" ]; then
    return 0
  fi

  stray="$(LC_ALL=C comm -23 <(printf '%s\n' "$actual") <(printf '%s\n' "$declared"))"
  if [ -n "$stray" ]; then
    echo "bench-compare: $target: $criterion_root reports group(s) this" \
         "target does not declare — refusing to certify this report." >&2
    echo "  undeclared group(s) found:" >&2
    printf '%s\n' "$stray" | sed 's/^/    - /' >&2
    echo "  declared groups (from $bench_source):" >&2
    printf '%s\n' "$declared" | sed 's/^/    - /' >&2
    exit 2
  fi
}

# Exclude only groups that the recorded sources prove are revision-specific.
# Unmatched IDs in a shared group must still satisfy the existing gate.
set_target_scope() {
  local target="$1" crate_dir="$2" bench_name="$3" forward_root="$4" reverse_root="$5"
  local base_source head_source base_declarations head_declarations collisions
  local base_groups head_groups base_only head_only group
  base_source="$(bench_source_for_target "$WT" "$crate_dir" "$bench_name")" || exit 2
  head_source="$(bench_source_for_target "$HEAD_DIR" "$crate_dir" "$bench_name")" || exit 2
  base_declarations="$(require_declared_groups "$target" "$base_source")" || exit 2
  head_declarations="$(require_declared_groups "$target" "$head_source")" || exit 2
  collisions="$(printf '%s\n' "$base_declarations" "$head_declarations" \
    | LC_ALL=C sort -u | cut -f1 | LC_ALL=C uniq -d)"
  if [ -n "$collisions" ]; then
    echo "bench-compare: $target: different source groups map to the same Criterion directory:" >&2
    printf '%s\n' "$collisions" | sed 's/^/    - /' >&2
    exit 2
  fi
  base_groups="$(printf '%s\n' "$base_declarations" | cut -f1)"
  head_groups="$(printf '%s\n' "$head_declarations" | cut -f1)"

  reconcile_criterion_groups "$target" "$forward_root" "$head_source" "$head_groups"
  reconcile_criterion_groups "$target" "$reverse_root" "$base_source" "$base_groups"
  base_only="$(LC_ALL=C comm -23 <(printf '%s\n' "$base_groups") <(printf '%s\n' "$head_groups"))"
  head_only="$(LC_ALL=C comm -13 <(printf '%s\n' "$base_groups") <(printf '%s\n' "$head_groups"))"

  TARGET_SCOPE_ARGS=()
  while IFS= read -r group; do
    [ -n "$group" ] || continue
    TARGET_SCOPE_ARGS+=("--base-only-group=$group")
    PHASE_SCOPE_ARGS+=("--exclude-group=$target=$group")
  done <<< "$base_only"
  while IFS= read -r group; do
    [ -n "$group" ] || continue
    TARGET_SCOPE_ARGS+=("--head-only-group=$group")
    PHASE_SCOPE_ARGS+=("--exclude-group=$target=$group")
  done <<< "$head_only"
}

PHASE_SCOPE_ARGS=()
set_target_scope "lattice-inference:$BENCHES_INFERENCE" inference "$BENCHES_INFERENCE" \
  "$INFERENCE_CRITERION_ROOT" "$BASE_CONTROL_INFERENCE_CRITERION_ROOT"
INFERENCE_SCOPE_ARGS=(${TARGET_SCOPE_ARGS[@]+"${TARGET_SCOPE_ARGS[@]}"})
set_target_scope "lattice-embed:$BENCHES_EMBED" embed "$BENCHES_EMBED" \
  "$EMBED_CRITERION_ROOT" "$BASE_CONTROL_EMBED_CRITERION_ROOT"
EMBED_SCOPE_ARGS=(${TARGET_SCOPE_ARGS[@]+"${TARGET_SCOPE_ARGS[@]}"})

echo ""
PHASE_ESTIMATES_RC=0
PHASE_ESTIMATES_DIR="$REPO/.cache/bench-phase-estimates"
if [ -n "${PERF_POSTMERGE_STATUS_DIR:-}" ]; then
  PHASE_ESTIMATES_DIR="$PERF_POSTMERGE_STATUS_DIR/phase-estimates"
fi
"$PYTHON_BIN" "$REPO/scripts/lib/bench_phase_estimates.py" \
  --output-dir "$PHASE_ESTIMATES_DIR" --provenance "$PROVENANCE_FILE" \
  --base-ref="$BASE_REF" --head-ref="$HEAD_REF" \
  --base-revision "$BASE_FULL_SHA" --head-revision "$HEAD_FULL_SHA" \
  --resolution "$([ -n "$QUICK_FLAGS" ] && echo quick || echo full)" \
  --target lattice-inference "$BENCHES_INFERENCE" \
    "$CARGO_FEATURES_INFERENCE" "${BENCH_GROUPS_INFERENCE:-}" \
    "$BASE_INFERENCE_CRITERION_ROOT" "$INFERENCE_CRITERION_ROOT" \
    "$HEAD_CONTROL_INFERENCE_CRITERION_ROOT" "$BASE_CONTROL_INFERENCE_CRITERION_ROOT" \
  --target lattice-embed "$BENCHES_EMBED" \
    "$CARGO_FEATURES_EMBED" "${BENCH_GROUPS_EMBED:-}" \
    "$BASE_EMBED_CRITERION_ROOT" "$EMBED_CRITERION_ROOT" \
    "$HEAD_CONTROL_EMBED_CRITERION_ROOT" "$BASE_CONTROL_EMBED_CRITERION_ROOT" \
  ${PHASE_SCOPE_ARGS[@]+"${PHASE_SCOPE_ARGS[@]}"} || PHASE_ESTIMATES_RC=$?

echo "=== Target-qualified gate reports ==="
GATE_RC=0
GATING_TARGETS=0
DEMOTED_TARGETS=0
run_target_gate() {
  local target="$1" criterion_root="$2" order_control_root="$3"
  shift 3
  local gate_rc=0 policy_rc=0 policy_invalid=0 informational=0

  local gate_args=(
    --baseline-name compare-base
    --target "$target"
    --provenance-file "$PROVENANCE_FILE"
    --resolution "$([ -n "$QUICK_FLAGS" ] && echo quick || echo full)"
    --require-order-balance
    --order-control-root "$order_control_root"
    --order-control-baseline-name "$BENCH_HEAD_BASELINE_NAME"
    "$@"
  )

  # The features that compiled THIS target, since the two crates carry separate
  # selections and the allowlist is keyed on the pair. A target whose crate prefix is
  # neither known one matches no allowlist entry and is therefore informational: an
  # unrecognized configuration is the case with the least calibration behind it, so it
  # is also the one that must not vote.
  local target_features=""
  case "$target" in
    lattice-inference:*) target_features="$CARGO_FEATURES_INFERENCE" ;;
    lattice-embed:*) target_features="$CARGO_FEATURES_EMBED" ;;
  esac

  if ! configuration_has_full_gate_calibration "$target" "$target_features"; then
    # A selected configuration that has not calibrated this gate is still useful
    # measurement evidence, but cannot vote at either resolution.
    gate_args+=(--informational-target "$target")
    informational=1
  elif [ -n "$QUICK_FLAGS" ]; then
    if "$REPO/scripts/lib/bench-informational-targets.sh" \
         --is-informational "$target"; then
      gate_args+=(--informational-target "$target")
      informational=1
    else
      policy_rc=$?
      if [ "$policy_rc" -ne 1 ]; then
        echo "bench-compare: informational-target policy could not classify '$target'." >&2
        policy_invalid=1
      fi
    fi
  fi

  if [ "$FAIL_ON_REGRESSION" = "1" ]; then
    # Each target has its own root, so completeness is checked per intended
    # target rather than inferred from whichever comparisons survived in a
    # shared tree.
    gate_args+=(
      --require-measurements
      --require-provenance
    )
    if [ -n "${PERF_POSTMERGE_STATUS_DIR:-}" ]; then
      local status_name="${target//[:\/]/-}"
      gate_args+=(
        --ambient-samples "$AMBIENT_SAMPLES_FILE"
        --require-settled-arms
        --phase-load-summaries "$PHASE_LOAD_STATUS_FILE"
        --status-out "$PERF_POSTMERGE_STATUS_DIR/$status_name.json"
      )
    fi
  fi

  if [ -d "$criterion_root" ]; then
    "$PYTHON_BIN" "$GATE_SCRIPT" \
      "$criterion_root" "local-compare/$target" "${gate_args[@]}" 2>&1 || gate_rc=$?
  else
    gate_rc=2
  fi
  if [ "$policy_invalid" -eq 1 ]; then
    gate_rc=2
  fi

  if [ "$informational" -eq 1 ]; then
    DEMOTED_TARGETS=$((DEMOTED_TARGETS + 1))
  fi

  case "$gate_rc" in
    0)
      if [ "$informational" -eq 0 ]; then
        GATING_TARGETS=$((GATING_TARGETS + 1))
      fi
      ;;
    2) GATE_RC=2 ;;
    1)
      if [ "$informational" -eq 0 ]; then
        GATING_TARGETS=$((GATING_TARGETS + 1))
      fi
      if [ "$GATE_RC" -ne 2 ]; then GATE_RC=1; fi
      ;;
    3)
      # A target THIS run demoted has no verdict to render, and exit 3 is how the
      # gate says so; failing a run that another target did gate would report a
      # policy decision as a measurement failure. Absorbing it is safe only
      # because of the two facts stated here, not as a general rule: the ambient
      # assessment is one per-run sample set shared by every target, so an
      # ambient exit 3 also lands on any gating arm, and order bias is computed
      # from the gating rows a demoted target does not have. A run where NO arm
      # gated is refused below instead.
      if [ "$informational" -eq 0 ] && [ "$GATE_RC" -eq 0 ]; then GATE_RC=3; fi
      ;;
    *)
      echo "bench-compare: gate returned unexpected exit $gate_rc — treating it as an input error." >&2
      GATE_RC=2
      ;;
  esac
}

run_target_gate \
  "lattice-inference:$BENCHES_INFERENCE" \
  "$INFERENCE_CRITERION_ROOT" \
  "$BASE_CONTROL_INFERENCE_CRITERION_ROOT" \
  ${INFERENCE_SCOPE_ARGS[@]+"${INFERENCE_SCOPE_ARGS[@]}"}
run_target_gate \
  "lattice-embed:$BENCHES_EMBED" \
  "$EMBED_CRITERION_ROOT" \
  "$BASE_CONTROL_EMBED_CRITERION_ROOT" \
  ${EMBED_SCOPE_ARGS[@]+"${EMBED_SCOPE_ARGS[@]}"}

# EMPTY is not CLEAN at the run level either. Every arm can be demoted at once
# (a custom target, non-default features, or quick mode over a demoted target),
# and each arm's own report is then honest while the run as a whole has measured
# nothing that could vote. Say so where the aggregate verdict is decided.
if [ "$GATING_TARGETS" -eq 0 ] && [ "$DEMOTED_TARGETS" -gt 0 ]; then
  # The DEMOTED guard keeps this line off a run whose arms failed for some other
  # reason: "0 demoted by target policy" beside a broken measurement names the
  # wrong cause, and the arm that broke already said what happened.
  echo "bench-compare: no target in this run held gating authority" \
       "($DEMOTED_TARGETS demoted by target policy) — this run rendered no" \
       "performance verdict, and its clean arms are coverage, not safety." >&2
  if [ "$GATE_RC" -eq 0 ]; then GATE_RC=3; fi
fi

if [ "$FAIL_ON_REGRESSION" = "1" ] && [ "$PHASE_ESTIMATES_RC" -ne 0 ]; then
  # Exporter exit 3 means only publication failed. Its error record already
  # reports that failure separately from the confirmed regression.
  if [ "$PHASE_ESTIMATES_RC" -ne 3 ] || [ "$GATE_RC" -ne 1 ]; then
    GATE_RC=2
  fi
fi
if [ "$GATE_RC" -eq 2 ] || { [ "$FAIL_ON_REGRESSION" = "1" ] && [ "$GATE_RC" -ne 0 ]; }; then
  # Exit 1 is a confirmed regression; exit 2 is a broken measurement contract;
  # exit 3 is a run the gate could not render a verdict for at all: ambient or
  # order-bias evidence, or a gated set that target policy left empty.
  # All must fail the caller: a green exit standing in for evidence that was
  # never produced is the exact defect this flag exists to remove.
  if [ "$GATE_RC" = "2" ]; then
    echo "bench-compare: gate could not judge this run — no usable measurements." >&2
  elif [ "$GATE_RC" = "3" ]; then
    # Do not name a cause here: three different conditions produce exit 3 and
    # the gate already printed the one that fired.
    echo "bench-compare: the gate rendered no verdict for this run — see its" \
         "NOT MEASURABLE or NO GATED MEASUREMENT line above." >&2
  else
    echo "bench-compare: gate reported a confirmed regression (exit $GATE_RC)." >&2
  fi
  exit "$GATE_RC"
fi

echo ""
echo "Done. Base=$BASE_REF ($BASE_SHA), Head=$HEAD_REF ($HEAD_SHA)"
)
MEASUREMENT_RC=$?
set -e

if ! "$PYTHON_BIN" "$REPO/scripts/lib/bench_supervision.py" verify; then
  echo "bench-compare: final cooperative supervisor sample failed —" \
       "refusing to certify it." >&2
  exit 2
fi
exit "$MEASUREMENT_RC"
