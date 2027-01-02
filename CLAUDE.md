# Lattice — Claude Code Instructions

Read `AGENTS.md` first for coding conventions, crate structure, and design principles.

## Development Process

### Measure First, Code Second

Every PR that touches `crates/inference/`, `crates/inference-core/`, `crates/metal-runtime/`, `crates/tokenizer/`, `crates/grammar/`, `crates/weights/`, `crates/quant/`, `crates/arch/`, `crates/compute/`, `crates/model-io/`, `crates/embed/`, `crates/simd/`, `crates/lora/`, or `crates/fann/` must include `make bench-compare` output. No exceptions. A PR without before/after numbers is incomplete regardless of what the code looks like. One honesty note on `crates/fann/`: the default bench build does not enable the optional `mixture` feature, so a fann-only diff is usually compiled out of the two default bench targets — but default-target compilation status alone is not sufficient to claim the waiver. `crates/fann/` also declares its own feature-gated `router_online` measurement target, declared as an `[[example]]` (requires the `online-router` feature; `crates/fann/Cargo.toml:50-53`), which directly exercises FANN training and network APIs. A fann diff takes the same all-declared-target reachability search as any other crate: search every declared target (benches, examples and binaries), including `router_online`, and if a reachable one exists, run it instead of claiming the waiver.

```bash
make bench-compare                         # origin/main vs HEAD (--quick, the default; not separately measured)
make bench-compare BASE=main HEAD=pr/x     # explicit refs
scripts/bench-compare.sh --full main       # tight CIs; see the timing note below before booking a window
```

Paste the output in the PR description. If nothing changed, say "bench-compare showed no change (p > 0.05 on all groups)." If something regressed, explain why it's acceptable or revert it.

This process caught a decode throughput regression that had been attributed to "GPU contention noise" for days: an A/B comparison against the parent commit identified the f32 dot_product unrolling as the cause. The original figures are not quoted here because that run's conditions were not recorded.

### Keep the Machine Quiet During A/B Runs — Quiet Means Zero Disk Activity, Not Just Zero Builds

`scripts/bench-compare.sh` now enforces the machine side of this itself, so do not wrap it in an external bench-window helper. It takes both machine-wide advisory locks (the bench window and the Metal GPU lock) unconditionally for the whole run. Every run uses ABBA order (`base₁ → head₁ → head₂ → base₂`); report-only controls whether the verdict is propagated, not which evidence is collected. At each of the three arm boundaries — before the first arm, between the measurement-order strata, and after the final arm — macOS runs hold a mandatory 30-second cooldown, then require AC power, nominal thermal state, at least 30 seconds of HID idle, and the portable ambient-CPU idle floor, refusing (in every enforcement mode) to certify a run that fell below any of these at any boundary. Linux CI records that the macOS-only probes are unavailable and still applies the CPU-idle gate. The CPU floor is settable with `BENCH_IDLE_FLOOR`; if you move it, say so wherever the numbers are quoted. Every run prints a `Run conditions` block recording the refs, the effective bench targets and features, the resolution, the arm order, the lock dispositions, the machine-state checkpoints, and the measured idle samples — quote that block along with the numbers, because a figure that does not record what produced it is indistinguishable from one produced on a quiet machine.

Both locks are taken regardless of what the run benches. That is deliberate: deciding whether a target is GPU-driving would mean maintaining an enumeration of bench names, feature combinations, and transitive dependencies that pull Metal in without saying so, and every miss would pass the check while the GPU spins. Serializing a CPU-only bench against GPU work is correct rather than merely tolerable, since GPU work during a CPU bench is exactly the ambient load the idle floor exists to exclude.

What the locks and the probe cannot see is disk activity, so the rest of this section still applies to you rather than to the script. A bench window means no concurrent builds AND no git checkouts, worktree adds, large file copies, or downloads. Filesystem indexing churn (Spotlight `mdworker`, `fseventsd`) from a repository checkout lands asymmetrically in whichever measurement phase it overlaps, and base-then-head runs make that asymmetry read as a code regression. A/B runs have been corrupted this way: worktree checkouts overlapping the head phase produce large apparent swings in groups the diff could not reach.

Before re-running a corrupted A/B, check structural reachability first, and run that check before booking a window rather than after spending one. The question is not whether the changed code is compiled into the bench binaries. It is whether any bench group ever executes it. Two different situations both answer no, and both are equally fatal to the measurement. A diff confined to a `cfg`-gated module (e.g. `#[cfg(all(target_os = "macos", feature = "metal-gpu"))]`), or to a bench target excluded by its own `required-features` list under default features, is compiled out of a default-feature bench build entirely, so base and head binaries are built from identical effective source. A diff that is compiled in but sits on a call path no bench group reaches is just as unmeasurable: the binaries genuinely differ, and every group still times identical executed code. Compilation is the wrong predicate. Reachability is the right one, and a change can pass the compilation test while failing the one that matters.

To be precise about how this interacts with the "no exceptions" rule above: the bench-compare disposition section of the PR is still mandatory for every `crates/inference/`, `crates/inference-core/`, `crates/metal-runtime/`, `crates/tokenizer/`, `crates/grammar/`, `crates/weights/`, `crates/quant/`, `crates/arch/`, `crates/compute/`, `crates/model-io/`, `crates/embed/`, `crates/simd/`, `crates/lora/`, or `crates/fann/` PR. An unreachability proof is the one narrow case where that section may contain a structural argument instead of an A/B table, and it carries a heavier burden than the old compiled-out wording did.

The proof must name the population it searched, because the two targets `bench-compare` runs by default are not the population. `crates/inference` declares many more bench targets than the default disposition path runs — it runs one — so "the default A/B showed nothing" is a statement about coverage, not about the change. Count them at the ref you are working from rather than trusting a number written here, and pass the ref through a quoted variable (`REF='<ref>'`, then `git show "$REF:crates/inference/Cargo.toml" | grep -c '^\[\[bench\]\]'`) rather than pasting it straight into the command. Git rejects a space in a ref name but permits `;`, `&&`, `|` and backticks, so a branch name — which on a fork is chosen by someone else — can carry a shell payload, and the unquoted form runs it. This sentence used to carry a literal, and it was wrong: it said 23 while the manifest declared 25. A count in prose is never re-derived by the people who add targets, so it can only decay, and the argument does not need it. Search every declared bench target for one that reaches the changed code — Cargo selects bench targets by `required-features` as well as by `cfg`, so search both. Read those declarations out of the manifest rather than listing `crates/*/benches/`: the same manifest also declares `[[bin]]` measurement targets whose timed regions call straight into model code — `bench_vision_prefill_ab` times `run_multimodal_prefill`, whose first statement builds the M-RoPE tables — and a directory listing cannot see them. A search scoped to `benches/` returns a clean absence for a change that a measured binary executes, and a clean absence terminates the search in the direction of the waiver. If a reachable target exists, run it (`--bench <name>` or `--example <name>`, plus whatever features its `cfg` gate or `required-features` entry require) instead of claiming a waiver. Only when no declared target reaches the change does the waiver apply, and then the proof states which targets were searched, and either names the `cfg` gate or `required-features` entry together with the bench build's feature set, or names the call path that does not exist. State the residual risk in the same paragraph: an unreachable change is not a safe change, it is an unmeasured one, and saying so is the point of the disposition.

"Run it" assumes the reachable target sits inside `bench-compare`'s paired machinery. It doesn't always: `scripts/lib/bench-compare-impl.sh` drives exactly two packages, `lattice-inference` and `lattice-embed`, each through `cargo bench`'s Criterion `--save-baseline`/`--baseline` pair, and `Makefile`'s `bench-compare` target reaches only that script. A reachable target outside those two packages, or one that never calls into Criterion in the first place (a plain `fn main()` binary, not `criterion_group!`/`criterion_main!`, so there is no baseline to save or diff against), has no route through that pair — `crates/fann`'s `router_online` is both at once: it lives in `lattice-fann`, not `lattice-inference`/`lattice-embed`, and its body is a plain `fn main()` (`crates/fann/examples/router_online.rs:412`) with no Criterion dependency anywhere in `lattice-fann`'s manifest. For that target, the disposition still requires a before/after comparison; it's just not `bench-compare`'s. Check out base, run `cargo run --release -p lattice-fann --example router_online --features online-router` once under `scripts/bench-command.sh --label <name> --durable -- <command>` (`--durable` is required for this: it takes the same two machine-wide locks `bench-compare.sh` uses, plus a CPU-idle floor check before the command; the after-check runs only if the command exits zero — a nonzero exit returns that status immediately and skips the after-sample, so a failed run is gated only on entry — omitting `--durable` still takes both locks but runs no idle check at all. Even with `--durable`, this is a narrower gate than `bench-compare.sh`'s — it has no macOS cooldown, AC-power, thermal, or HID-idle checkpoint, so treat it as lock-serialized and CPU-idle-gated, not as the full quiet-machine discipline), record its output, then repeat at head and diff the two outputs by hand. A single run of such a target — head only, or base only — is supplemental: it shows the change executes, not how it moved anything, and it does not substitute for the paired before/after comparison the disposition requires.

A target that calls `gpu_test_lock()` itself (`git grep -l 'gpu_test_lock()'` finds them, across `benches/`, `examples/`, and `src/bin/`) cannot run under `scripts/bench-command.sh` unless the declared targets and binaries admitted by `--gpu-handoff` (described below) include it: without the handoff, the wrapper already holds the same GPU lock without handing it to the child, so the target's own guard now refuses immediately instead of waiting out its 30-minute timeout (issue #1643). The route that works for the targets outside that list, recorded against `bench_vision_prefill_ab` (issue #1563): hold the machine bench window yourself, let the target's `gpu_test_lock()` call take the GPU lock as its own code already expects, and gate each arm with `scripts/lib/quiet-probe.py --phase before|after --floor 70`. That keeps machine-window serialization, correct GPU exclusivity, and an idle floor, but gives up `bench-compare.sh`'s macOS cooldown, AC-power, thermal and HID-idle checkpoints and in-phase sampling — say so beside any figure produced this way.

This reachability search covers runtime source changes: it answers whether a call path reaches an edited line, which presupposes the edit is a line a call path could reach. It does not cover the change's build inputs. A manifest change (including a `[[bench]]` table or a `required-features` list), a dependency or lockfile bump — `crates/inference/Cargo.toml`'s `criterion` entry is a direct input to the locked bench invocation (`cargo bench --locked`, `scripts/lib/bench-compare-impl.sh:509-510`) — a feature or default-feature change, a `[profile.*]` change, a build script, generated source, or a change to a bench target's own definition or to the bench harness has no absent call path to name and no `cfg` or `required-features` gate to name closed: the change alters what gets compiled or how the runner invokes it before any function body executes. No `cfg`-gate or absent-call-path proof is available for these, and their absence from a call graph is not evidence that they don't move the numbers. The structural waiver applies only to runtime source changes whose performance-relevant build inputs — manifest, dependency and lockfile versions, feature set, profile, build script and generated output, bench-target definitions, and harness — are identical between base and head; run a measured target whenever one of those inputs differs and can affect a bench.

A reachability verdict costs minutes of reading and decides whether a bench window is worth booking at all. Run it first. A `--full` A/B on the two default targets measured 41 minutes for the base arm alone (264 groups, Apple silicon laptop, 2026-08-02), and the embed `simd` target was 97% of that; the head arm repeats the same work. Treat 41 minutes as a slow-side bound rather than a clean figure: that run's idle probe certified before the base arm and then failed at the following phase boundary, so the arm's tail was measured on a machine that had gone loud. Booking that against a change no group executes spends a window sized off the measured base-arm bound above — doubled for the head arm, which repeats the same work — to produce a table that cannot say anything; the doubled figure is a derivation, not a measurement.

The three checkpoints above sample the machine at phase _boundaries_ only, so a load that starts and ends between two of them is invisible to all three by construction — this happened twice (a 23-second compile inside one stratum, a 42-second burst that ended 7 seconds before a boundary sample), and both times every boundary sample still read the machine as quiet (lattice#1515). Each of the four ABBA arms (base₁, head₁, head₂, base₂) is therefore also sampled IN-PHASE, at a `PHASE_SAMPLE_INTERVAL`-second cadence (default 5s) for the whole arm, not just at its edges. Each sample splits CPU load into self (the bench's own process tree) and foreign (everything else), since the bench itself is legitimate load that a raw idle floor would misread as noise. Per arm, the report's `Run conditions` block gains an `In-phase load` line — sample count, machine idle min/mean, foreign-load max/mean, self-load mean, implied-foreign-load max, and the top foreign process at the foreign-max sample — and `bench-run-provenance.txt` gains a matching `phase_load=` line. The report judges TWO foreign figures against the same `BENCH_IDLE_FLOOR`-derived ceiling the boundary probes use: the sampled `foreign` load, and an `implied` foreign load, `max(0, 100 - idle - self)`, which is the load the machine-wide idle reading saw but the per-process walk could not attribute to any process. On an ordinary host the two agree; inside a PID namespace (a `bwrap` sandbox) the process walk sees only the namespace's own processes, so `foreign` reads 0.0 however busy the host is while idle still spans the whole machine, and only the implied figure can see the load. If either figure exceeds the ceiling, or if an arm's sampler produced no samples at all, the run refuses (exit 2) rather than being certified. The three boundary checkpoints above are unchanged; in-phase sampling supplements them, it does not replace them.

### Bench by Group, Not All at Once

Never run the full Criterion suite; see the measured slow-side bound above. Filter to the groups your PR touches:

```bash
scripts/bench-command.sh --label embed-simd -- cargo bench -p lattice-embed --bench simd -- "simd_dot_product"
scripts/bench-command.sh --label embed-simd -- cargo bench -p lattice-embed --bench simd -- "int8_raw|normalize"
scripts/bench-command.sh --label inference-cpu -- cargo bench -p lattice-inference --bench elementwise_cpu_bench
```

For the A/B workflow, pass the same Criterion filter through `make bench-compare`:

```bash
make bench-compare BENCH_GROUPS_INFERENCE="rms_norm|gelu"
make bench-compare BENCH_GROUPS_EMBED="simd_dot_product|int8_raw"
```

Leaving these variables unset keeps the default `elementwise_cpu_bench` and `simd` bench targets.

The local script paths classified in `scripts/bench-measurements.toml` enter a
cooperative wrapper on ordinary direct invocation. This prevents accidental
unlocked runs but is not a same-user authentication boundary. Add new local
measurement entry points to that inventory; the CI contract rejects an
unclassified `scripts/bench*` entry. Source-pattern discovery is advisory: a
lexical no-match does not prove that a script never measures. The Rust
inventory in the same manifest covers only its declared path grammar; other
Rust examples, binaries, and tests require manual classification. Use
`scripts/bench-command.sh --label <name> -- <command>` for an ad-hoc raw CPU
Criterion command. `make bench-ci` and `make bench-gate` also refuse below the
ambient-idle floor because their baseline or result outlives the process that
produced it.

Quick mode (`--quick`) screens a change; it does not settle a small delta. Same-commit A/A runs at quick resolution have produced confirmed-CI FAIL rows of +8% to +17% on identical binaries, which is why the embed `simd` target is informational in quick mode (see the comment at the top of `scripts/lib/bench-compare-impl.sh`). Before a quick-mode delta goes into a PR description, an issue or an ADR, confirm it with `--full` or with a same-commit A/A run at the same resolution and the same groups, and quote that run beside it.

### Differential Test First (Cross-Framework Bugs)

When lattice produces different output than a reference framework (MLX, HF transformers, llama.cpp), write a self-contained Python script that runs the same primitive in both frameworks and compares max-diff **before** reading lattice code or spawning investigation agents. A 20-line script gives a definitive answer in seconds; code-reading and agent analysis take hours and can converge on wrong conclusions.

```python
# Template: /tmp/test_<primitive>_conv.py
import numpy as np, mlx.core as mx, mlx.nn as nn
# 1. Construct minimal input
# 2. Run via MLX (reference)
# 3. Run via each candidate lattice convention (as numpy)
# 4. Compare: which candidate has max-diff < 1e-4?
```

The template above constructs no input and prints no max-diff; the figures below are a recorded result from one past investigation that followed it, not an output the template itself reproduces. That investigation closed a 0.77 PPL gap on Qwen3.5-0.8B (16.62 pre-fix vs. 15.86 MLX gold) that had been misdiagnosed as "f32-vs-bf16 precision drift" for days. The actual bug was a RoPE pairing convention mismatch — interleaved `(2i, 2i+1)` vs stride-half `(i, half+i)`. Verified in 5 seconds: stride-half max-diff `8e-6`, interleaved `67.5`. PPL dropped from 16.62 → 15.89 (MLX gold 15.86).

**Quantitative bounds reject hypotheses cheaply.** Before chasing "FP precision drift" or other plausible-sounding causes, check the literature for typical magnitude:

- f16 vs f32 PPL delta: `~0.00x` (llama.cpp community)
- bf16 vs f32 PPL delta: `<0.05` (arxiv:2510.26788)
- Q4 quantization PPL delta: `0.1-0.3` (llama.cpp #406)

If the gap you're investigating exceeds these bounds, the cause is structural (algorithm, layout, convention), not numerical. Reject the precision hypothesis on quantitative grounds and look for a real bug.

**Be skeptical of comments that paraphrase config fields.** A comment that says "X uses field=true" without explaining what the field actually controls in the reference implementation is a footgun. The lattice RoPE comment said "Qwen3.5 uses mrope_interleaved=true" — technically matched config, but `mrope_interleaved` controls multimodal M-RoPE section interleaving (video/image tokens), not 1-D text RoPE pairing. The bug existed for months because nobody verified the comment against HF's `rotate_half` or MLX's `nn.RoPE`.

### Triage Flaky vs Deterministic Before Filing

When a test fails intermittently or fails alongside unrelated work, run the discriminating experiment before writing the issue: ONE test, solo, `--test-threads=1`, idle GPU, exact main SHA. Concurrent GPU load corrupts both timing and numerics, so a "pre-existing failure on main" verified while other GPU work runs is not verified at all.

This split a two-test failure report cleanly: one test failed deterministically at every prompt length under solo idle-GPU conditions (real chunk-boundary accumulation drift, its own issue), while the other passed solo (a load flake, a different issue). Filing them as one regression would have sent the fix to the wrong place.

### Machine-Wide GPU Test Lock

Metal lock coverage is enforced by `crates/inference/tests/metal_measurement_lock_contract.rs`: discovered `MetalQwen35State` construction sites must acquire the shared lock before construction or name an explicit exemption, while raw measurement markers use an exact inventory. This is not a claim that every Metal-touching target is locked; long-running processes and explicitly listed legacy targets are exempt. Locking callers serialize through the single `gpu_test_lock()` implementation in `crates/metal-runtime/src/measurement.rs`, which `lattice-inference` re-exports as `lattice_inference::measurement::gpu_test_lock`. The module is a `#[doc(hidden)]`, Metal-only export because Cargo builds integration tests, benches, examples, and binaries as crates separate from the library that defines it; it is not production API. The guard holds two locks: an in-process mutex (thread serialization within one test binary) and an exclusive advisory flock on `/tmp/lion-metal-gpu-test.lock` (cross-process serialization, machine-wide convention). Any harness on this machine that drives the GPU for measurements — other repos' test suites, bench runners, one-off scripts — should acquire the same flock before touching Metal. Concurrent GPU work corrupts both timing and numerics: contended confirmation batches inflated top-k logit margins enough to produce false failure reports (#628, #629).

All reviewed Metal benchmarks additionally validate Criterion registration and explicit caller chains. One registered wrapper must hold the same guard across the entire ordered target list, including compared arms and CPU groups in mixed benchmarks. Helper-local and separate per-arm guards do not establish that span. Constructor coverage in those benchmarks depends on the same ownership check. This target-owned span applies to the active Metal configuration; it does not establish GPU exclusion for CPU-only builds.

The explicit `--gpu-handoff` mode on `scripts/bench-command.sh` and
`scripts/bench-compare.sh` admits the declared Metal benchmark targets under
continuous supervisor ownership, and `scripts/bench-command.sh` also admits the
declared binaries (see below). Both lists live in `crates/inference/Cargo.toml`
under `[package.metadata.gpu-bench-handoff]` as `targets` and `bins`; the
required-feature tables in `scripts/lib/bench_admission.py` must name the same
sets, and admission refuses a revision where they differ. Admission checks each
measured revision and its effective features before acquiring the benchmark
window. A historical revision without the protocol, or without a `bins`
declaration for a binary, is refused; a newer invoking checkout does not make an
old binary participate. Both comparison arms must be eligible.

Cargo compiles the selected target without lock descriptors. The supervisor then
launches that exact executable with the held GPU descriptor on stdin and a private
invocation channel. The Rust guard verifies canonical file identity and the shared
exclusive capability, then waits while the supervisor checks the launched process
and samples quiet conditions. A valid acknowledgement permits measurement. No
handoff signal preserves ordinary acquisition; a partial or unverifiable handoff
refuses instead of bypassing or reacquiring. The supervisor retains both original
locks throughout ABBA and cooperative descendant cleanup, including ordinary embed
arms. The comparison statistics and Criterion evidence directories are unchanged.
The target guard releases its duplicate by closing it only: it must never explicitly
unlock that shared description, which would also release the supervisor's hold.

Only an admitted executable receives the GPU capability. Arbitrary commands,
Cargo/build scripts and the comparison shell remain descriptor-free. The admitted
executable can deliberately unlock its shared descriptor, and stdin could reach
future descendants, so this remains a cooperative reviewed-target contract. Entry
checks do not authenticate a hostile same-user caller, prove past uninterrupted
ownership, prevent pathname replacement, or establish crash-time GPU quiescence.
Quiet samples and invocation identities are recorded in a separate phase receipt;
quote that receipt with the existing run-conditions block. The command route checks
CPU idle inside its guard; the comparison route also repeats its machine-state
checkpoint there.

For a supported, committed macOS checkout, a scoped example is:

```bash
scripts/bench-command.sh --gpu-handoff --label decode-reference -- \
  cargo bench --locked -p lattice-inference --bench decode_attn_bench \
  --features metal-gpu,f16 -- decode_attention_reference --quick
```

For paired measurements, select the same target and features with
`BENCHES_INFERENCE` and `CARGO_FEATURES_INFERENCE`, narrow its groups through
`BENCH_GROUPS_INFERENCE`, and pass `--gpu-handoff` to `scripts/bench-compare.sh`.
Ordinary invocations retain their existing behavior; an opt-in flag is not a
replacement for successful admission.

A declared binary is admitted through `cargo run --locked [--release] -p
lattice-inference --bin NAME [--features F] [-- ARGS]`. The helper builds it with
`cargo build --locked` and no lock descriptors, then launches the exact
executable from the invocation directory, as `cargo run` does, with the same
descriptor, acknowledgement and quiet checks as a bench target. The binary
arguments are frozen at admission. Each binary needs the features of its own
`cfg` gate and `required-features` entry: `metal-gpu` for all four, plus `f16`
for `bench_decode_ab` and `bench_logit_dump`. All four also require `qwen35`,
which is a default feature. The comparison route admits bench targets only. For
example:

```bash
BENCH_N=64 scripts/bench-command.sh --gpu-handoff --label decode-ab -- \
  cargo run --locked --release -p lattice-inference --bin bench_decode_ab \
  --features metal-gpu,f16
```

The handoff acknowledgement channel closes after the first acknowledgement, so a
binary may take the GPU lock once per process. `eval_perplexity` takes it once
per Metal mode, so it is admitted with exactly one of `--metal-model-dir`,
`--q4-dir` or `--quarot-q4-dir`; the dual-Q4 invocation (both Q4 flags) takes the
lock twice and is refused at admission, as is the CPU mode, which takes none.
The launched binary's standard error is merged into its standard output, so a
post-processor that parses standard output also sees the binary's progress lines.

The lock blocks for up to 30 minutes, then panics with an `lsof /tmp/lion-metal-gpu-test.lock` hint rather than hanging silently. If a run appears stuck at test start, another process is holding the GPU; check who with `lsof` before killing anything.

### Regression Tests Must Be Mutation-Sensitive

A regression test that passes with the fix reverted is decoration. Before claiming a test guards a fix: revert the fix (reverse-apply the diff — never `git checkout` over uncommitted work), `touch` the source file so cargo actually rebuilds, and watch the test fail. Then restore the fix and watch it pass.

### Grep for Sibling Invocation Paths

When a harness or guard fix lands in one invocation path, grep the same file for sibling paths that construct the same operation independently: a second subprocess command builder, a second workflow step calling the same script, a reimplementation of a guarded method. Any fix expressible as "add flag X to the call" has an unguarded copy-paste sibling until proven otherwise, and the fix's own description ("mirror the CPU path") is the grep query.

This class recurs. It became a rule after a greedy-decoding sampler flag was added to the CPU parity harness path while the Metal-path command builder in the same file went without it, surfacing only on that leg's first live CI run. No count is given deliberately: a recurrence tally in guidance is a claim that no reader ever re-measures, so it can only go stale, and the invariant carries the rule without it.

### E2E Parity Gate

PRs touching `crates/inference/src/`, `crates/inference-core/src/`, `crates/metal-runtime/src/`, `crates/tokenizer/src/`, `crates/grammar/src/`, `crates/weights/src/`, `crates/quant/src/`, `crates/arch/src/`, `crates/compute/src/`, `crates/model-io/src/`, `crates/embed/src/`, or `crates/simd/src/` trigger `e2e-parity.yml`. It runs HF transformers (reference) and lattice on the same macOS runner, comparing greedy generation output. The reference runs first to warm the machine.

- **Token parity**: first 3 greedy tokens must match HF exactly (2 for the long-prefill prompt)
- **Speed**: reported informationally, not gated
- **Baseline tracking**: `bench-update.yml` still collects Criterion micro-benchmarks on merge to main (trend data, not a gate)

## Session Protocol

- Run `cargo clippy --workspace -- -D warnings` before reporting any task complete.
- Use `make ci` for full validation (fmt + clippy + doc lint + test + build).
- Feature branches + PRs for all changes. Never push directly to main.
- Conventional commits with crate scope: `feat(inference): add Qwen3.5 MoE support`.

### Merge Gate

A PR merges once its required checks are green. Branch protection no longer requires the
branch to be up to date with main first (`required_status_checks.strict = false` as of
2026-07-12). Note the precise semantics: PR workflow checks still run on GitHub's synthetic
merge ref (the PR merged into main as of when the run started), but with strict off a
stale head may merge after main has since advanced, so a green run is not guaranteed to
cover the eventual merge with current main.

That gap is exactly what broke main for two hours after #634: it merged green-on-a-stale-base,
but main had gained call sites of the API it changed, and the merged combination was never
compiled anywhere before landing (four more stale-base PRs — #636, #638, #639, #642 — then
auto-merged onto the red main). With strict checks off, closing that gap is a review-side job:
when a PR changes a function signature, trait, or other public surface, check it against
current main during review, not just against the PR's own diff.

- After every merge to main, watch the main-push CI run.
- If main goes red, revert fast rather than fix-forward — root-cause after main is green again.

## Agent Spawning

- Use `subagent_type` from: `implementer`, `tester`, `critic`, `architect`, `researcher`, `analyst`, `reviewer`.
- Critic agents run AFTER implementers, never in parallel.
- Max 5 agents per batch.
- Implementers for code changes, critics for review, analysts for investigation.

## What Not To Do

- Do not guess the public API of any crate — read `src/lib.rs` first.
- Do not add CUDA support to inference, or ONNX dependencies. Pretraining may have an optional CUDA backend (ADR-115).
- Do not use `unwrap()` in library code.
- Do not add comments explaining WHAT the code does.
- Do not create new crates without explicit approval.
- Do not modify the dependency direction (leaf crates must stay leaf).
- Do not claim "X% faster" without a bench measurement from this session.
- Do not run the full Criterion suite when you can filter to relevant groups.
- Do not submit a perf PR without `make bench-compare` output.

## Performance Workflow (ADR-087)

- **Every perf PR must include before/after numbers.** No exception. Run `make bench-compare` (or `scripts/bench-compare.sh <base> <head>`) to get an A/B table. Paste the output in the PR description.
- Default to `--quick` (not separately measured; see the measured `--full` slow-side bound above before booking a window). Use `--full` when CIs are too wide to tell, and to confirm a quick-mode delta before quoting it (see "Bench by Group, Not All at Once" above).
- After merging to main, `bench-update.yml` auto-updates the `perf-baselines` branch (trend data, not a gate). PRs are gated by `e2e-parity.yml` (greedy token agreement vs HF).
- For local baseline tracking: `make bench-ci` saves a local baseline, `make bench-gate` compares against the `perf-baselines` branch.
- Do not claim "X% faster" without a measurement from this session. Stale numbers from prior sessions are not evidence.

## Crate Ownership

Changes to `inference` affect `embed` in an ordinary build, and affect `tune` only under `inference-hook` or `train-backward` — neither is in tune's default set, so a default `cargo build -p lattice-tune` does not compile `lattice-inference` at all. Changes to `fann` affect `tune` unconditionally and `inference` under the optional `mixture` or `metal-gpu` features, both off by default. `inference-core`, `tokenizer`, `grammar`, `weights`, `quant`, `arch`, `compute` and `model-io` sit below the facade: `inference-core` has no internal dependencies, and `tokenizer`, `grammar`, `weights` and `model-io` each depend only on `inference-core` at runtime (`grammar` uses `tokenizer` in tests). `arch` depends on `inference-core`, `grammar` and `weights` (and uses `tokenizer` in tests); `quant` depends on `inference-core`, `weights` and `arch`, while `compute` depends on those two, `tokenizer` and `arch`, so changes to weights or grammar also reach `arch` and through it `quant` and `compute`; changes to any of these crates reach `inference`, then `embed` and the feature-gated `tune` paths. `metal-runtime` depends only on `inference-core` internally and is enabled by inference's opt-in `metal-gpu` feature. Only `lora`, `transport`, `simd`, `encoder` and `inference-core` are unconditional leaves, and `fann` depends only on `lora`; `encoder` has no internal dependents, nor has `transport` (`embed` uses it in dev-tests only), and `simd` (the vector math behind `lattice_embed::simd`) is a normal dependency of `embed` on every target, so a change to it reaches `embed` and its consumers. When sizing the blast radius of a change, read the consuming crate's default feature set rather than the arrow: two of these four edges are absent from a default build.

## Publishing

Publish order follows the internal dependency DAG (deps before dependents): lora, transport, simd, encoder, inference-core (leaves) → (wait 30s) → fann (depends on lora), encoder-embeddinggemma2 (depends on encoder), tokenizer, grammar, weights, metal-runtime, model-io (depend on inference-core at runtime) → (wait 30s) → arch (depends on inference-core, grammar and weights) → (wait 30s) → quant, compute (both depend on arch and directly on inference-core and weights; compute also on tokenizer) → (wait 30s) → inference (depends on fann via `mixture` or `metal-gpu`, plus inference-core, tokenizer, grammar, weights, quant, arch, compute, model-io and the optional metal-runtime) → (wait 30s) → embed, tune. Use `make publish`. Internal path deps' `version =` field must match the current workspace version (bump them in lockstep when bumping `[workspace.package].version`). When a feature adds a new internal dep (e.g. `mixture` made inference depend on fann), the publish order changes — re-derive it from `crates/*/Cargo.toml` path deps, do not assume the old order.

`make publish` runs `scripts/package-size-check.sh` before the first crate uploads, and that script needs Python 3.11 or newer. It takes `PYTHON_BIN` if set, otherwise the first of `python3.13`, `python3.12`, `python3.11` and `python3` on `PATH` that meets the floor, and refuses otherwise. macOS's `/usr/bin/python3` is 3.9, so a shell whose `PATH` holds only that one stops at this step: put a newer interpreter on `PATH`, or name one with `PYTHON_BIN`, before running `make publish`.

**Shipped-bug recovery (bump-and-yank).** crates.io versions are immutable. When a published release has a correctness bug:

1. Bump workspace + path-dep versions to the next patch
2. Update release notes file (rename if needed); add a "Note on v<broken>" section explaining the yank
3. Tag + GH release + `make publish`
4. `for c in lattice-inference lattice-inference-core lattice-tokenizer lattice-grammar lattice-weights lattice-metal-runtime lattice-quant lattice-arch lattice-compute lattice-model-io lattice-fann lattice-lora lattice-transport lattice-simd lattice-embed lattice-tune lattice-serve; do cargo yank --version <broken> "$c"; done`
5. Verify against the registry. crates.io rejects API requests that do not identify the caller, returning HTTP 403 with a JSON error object rather than crate data, so the request needs a `User-Agent` (a product name plus a URL is enough; do not put an email address in it) and the check needs to distinguish an error object from an absent version — a bare `curl` fails in a way that reads like "this version was never published".

   ```bash
   UA="lattice-release-check/1.0 (+https://github.com/ohdearquant/lattice)"   # a product name and a URL; never a personal email
   # serde is the control and is first on purpose: it is always published, so reaching a lattice
   # line at all proves the registry accepted the request shape. The subshell keeps the abort
   # from closing an interactive terminal.
   (
   for c in serde lattice-inference lattice-inference-core lattice-tokenizer lattice-grammar lattice-weights lattice-metal-runtime lattice-quant lattice-arch lattice-compute lattice-model-io lattice-fann lattice-lora lattice-transport lattice-simd lattice-embed lattice-tune lattice-serve; do
     curl -s -H "User-Agent: $UA" "https://crates.io/api/v1/crates/$c" | python3 -c "
   import sys, json
   d = json.load(sys.stdin)
   if 'errors' in d:                      # 403 or other API refusal — NOT an answer
       raise SystemExit('FAILED READ: ' + d['errors'][0].get('detail', ''))
   yanked = [v['num'] for v in d['versions'] if v['yanked']]
   print(d['crate']['name'], 'max_stable=' + d['crate']['max_stable_version'], 'yanked=' + str(yanked))
   " || exit 1
   done
   )
   ```

   Expect a `serde` line first, then `max_stable=<new>` on every lattice crate with `<broken>`
   present in `yanked`. The fields are `max_stable_version` / `max_version` / `newest_version` on
   the crate object and a per-version `yanked` boolean in the `versions` array; the crate object
   carries no `latest_unyanked`.

   The control runs inside the loop rather than being described beside it, because the failure it
   guards against does not look like a failure. A refused request returns an error object, and code
   scanning that object for a version finds none, so a refusal is rendered as an absence and reads
   as "this release was never published" — wrong in the reassuring direction. A control that the
   reader is told to run when something looks wrong never runs, because nothing looks wrong.

Done in v0.2.3 (yanked broken 0.2.2 which shipped with the RoPE bug). New `cargo add` users get the fix; existing pinned users get a yank warning on next `cargo update`.
