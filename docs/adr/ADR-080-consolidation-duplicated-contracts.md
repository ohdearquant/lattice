# ADR-080: Consolidation of Duplicated Numeric-Contract Helpers (Softmax, HTTP Serving, Decode Policy, GEMM Validation)

The rules of C1 are now in [KRN0004](../decisions/KRN-kernels/0004-accuracy-and-bad-numbers/ADR.md), and those of C4 in [KRN0003](../decisions/KRN-kernels/0003-products-of-matrices/ADR.md) and KRN0004. Where this
page says something else about them, those records hold. The other parts stay in force here until they move.

**Status**: Accepted (clusters C1–C4 implemented and merged; see implementation record below)
**Kind**: Aspirational
**Date**: 2026-07-09 (status updated 2026-07-11; amended 2026-07-28, 2026-07-29, and 2026-09-16)

**Implementation record** (original cluster implementations verified against merged PRs at `origin/main @ 32697ed0e`; later amendments recorded below):

- C1 — shared fail-closed softmax row finalizer: PR #785 (merged 2026-07-10); the
  companion dead-kernel deletion and Metal `fused_attention` fail-closed finalize
  landed in PR #794 (merged 2026-07-11), with the WGPU counterpart in PR #795.
- C2 — shared HTTP serving contract for `lattice` + `lattice_serve`: PR #786
  (merged 2026-07-10).
- C3 — backend-neutral decode policy, apply-or-fail-closed: PR #787 (merged 2026-07-10).
- C4 — checked GEMM argument validator at every safe entry point: PR #796
  (merged 2026-07-11).
- Amendment (#829) — canonical model-directory format detector (`ModelFormat`/
  `detect_format`, plus its two error-message helpers) consolidated into
  `crates/weights/src/model_format.rs`, shared by `lattice`, `lattice_serve`,
  and `chat_metal`; see "Amendment: model-format detector consolidation" below.
- Amendment (#1052) — request normalization now owns backend-independent
  normalized message/role types, both servers use one contract-to-engine adapter
  and non-generic normalization entry points, and standard generation defaults
  have one canonical constructor across production and test adapters.
- C2 lifecycle amendment (#833) — the shared Metal worker owner performs one
  bounded join after the last job sender closes; see "Amendment: bounded shared
  Metal-worker shutdown" below.
- C2 request-DTO amendment (0.11.0) — the five deserialized public input
  structs become non-exhaustive; both binaries construct test fixtures by
  deserialization. See "Amendment: non-exhaustive serving request DTOs" below.

The cluster defect tickets (#739–#741, resolved by C1; #744–#746, resolved by C2) are
closed against the merged PRs above. The non-cluster audit items from the same sweep
(#764–#777, per-family checklists and standalone items) remain open and track their
own work independently; their state does not gate this ADR's acceptance.
**Crate**: lattice-inference (`crates/inference/src/attention/`, `src/forward/`, `src/bin/`,
`src/model/qwen35/`)
**Research**: Internal duplication audit, run 2026-07-09 (audited at `13c8de8a3`; adversarially verified at the audited commit; re-verified at `origin/main @ 0699e60cc`)
**Issues**: #739, #740, #741 (attention-softmax); #744, #745, #746 (http-serve); #1115
(Metal measurement lock); related
non-cluster audit items tracked in #764-#777 (per-family checklists and standalone items)
**Depends on**: ADR-058 (CPU performance regression CI — superseded; retained for `make bench-compare` provenance), ADR-064 (CI gate taxonomy), ADR-066 (e2e parity gate, Accepted)

## Context

A structural duplication sweep over `crates/inference` (and the sibling `crates/tune`,
`crates/fann`, and `crates/embed` for cross-checking) built a per-family map of every site implementing the same
nominal numeric operation, then an adversarial verification pass read each candidate divergence against the live source
and re-verified the survivors against a later commit. The sweep covers ten operation families;
this ADR addresses the four families where the duplication itself — not a single bug — is the
root cause of recurring, independently-discovered defects: attention softmax, HTTP request/response
handling across the two OpenAI-compatible server binaries, autoregressive decode-policy
application, and GEMM argument validation.

### Why these four, not all ten

The other six families (`kv-cache`, `lora-apply`, `norm-elementwise`, `rope-position`,
`tokenizers`, `weight-loading`) also contain duplicated sites, but in each of those the audit's own
conclusion is either "no canonical site is warranted — the duplication is backend/lifecycle
separation, not drift" (e.g. KV-cache position/geometry across CPU/Metal/paged storage; GDN
snapshot copies across CPU clone / Metal slot blit / cross-turn persistence), or the fix is already
scoped as a single-site defect with its own issue (e.g. #736, #735 seeds noted directly in the
weight-loading map). The four families below are the ones where **the same nominal contract is
implemented three to fourteen times, each copy has independently drifted from a fail-closed or
validated baseline, and at least one drift has already reached production as a filed, independently verified
defect** — the signature of a missing shared contract, not of intentional backend specialization.

### Evidence summary (from the duplication maps)

| cluster           | nominal operations mapped | site counts (largest → smallest) | unfiled held findings (post-verification)                                                                                                                       | filed issues     |
| ----------------- | ------------------------- | -------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------- |
| attention-softmax | 6                         | 6, 6, 4, 4, 3, 3                 | 4 (CPU MHA -inf floor, Flash-causal NaN-key, differential/native-sparse hardening, Qwen3 secondary-loop duplication)                                            | #739, #740, #741 |
| http-serve        | 6                         | 3, 3, 3, 3, 2, 2                 | 1 (unify endpoint/error contracts)                                                                                                                              | #744, #745, #746 |
| sampling-decode   | 6                         | 10, 6, 4, 4, 4, 1                | 2 (canonical greedy-selection sharing; fail-closed generation controls on alternate CPU decode loops)                                                           | none             |
| matmul-gemm       | 10                        | 14, 7, 6, 5, 5, 5, 4, 4, 3, 1    | 5 (scaled-SGEMM FFI validation, standalone WGPU/Metal validation, BitNet release-active checks, SwiGLU short-activation rejection, oversized-input unification) | none             |

12 unfiled held findings plus 6 filed issues (18 total) were confirmed against live source at the
audited commit and re-checked against a commit 51 revisions later; none was a stale artifact of
the original audit commit.

### Provenance

The duplication sweep and the first adversarial verification pass ran at `13c8de8a3` — a local
checkout later found to be 51 commits behind `origin/main`. Every finding whose cited file changed
in that 51-commit window was then re-verified at `origin/main @ 0699e60cc`; findings in unchanged
files transfer directly. Three audit findings (outside this ADR's held set) were fixed by
concurrent work in that window (#656, #657) and were not filed; none of the 12 unfiled held findings
cited in this ADR was among them. Six of the findings driving this ADR are already filed as
standalone issues (#739-#741, #744-#746); the 12 unfiled held findings are intentionally NOT filed
as issues — they are resolved by this ADR's clusters and tracked in the post-ADR implementation
checklists (18 findings total across the four clusters).

## Decision

**Consolidate within existing crates. Do not create a new crate.** Extract one small, checked,
module-level helper per cluster inside `lattice-inference` (the crate that owns every site
_selected for consolidation_ in all four clusters). Keep every backend-specific kernel — CPU
scalar, CPU SIMD (NEON/AVX2), Metal, WGPU — as a separate implementation. The scalar/CPU
implementation in each cluster is named the **numeric reference** ("formula oracle"): it is the
specification other backends are checked against in parity tests, not itself replaced by a
cross-backend abstraction.

A new crate is justified only when a helper's canonical dependency-free logic is needed by two or
more _crates_ that do not already share a dependency edge. None of the four clusters meets that
bar: attention-softmax, sampling-decode, and every matmul-gemm site _selected for consolidation_
are intra-`lattice-inference`; http-serve spans two binaries (`lattice.rs`, `lattice_serve.rs`)
that already live in the same crate. (The matmul-gemm survey also touched `lattice-fann`'s
dense-layer GEMM and one delegating call site in `lattice-embed` — those are cross-crate,
surveyed-but-out-of-scope operations that do not share the proposed inference GEMM contract; see
"What we are NOT doing".) Splitting a crate to share ~50-150 lines of validation logic between
sibling modules of the same crate would invert the project's find-and-modify-before-create
principle, add a publish-order dependency for no cross-crate consumer, and contradict the
"pure-Rust, minimal-dependency-surface" posture in `AGENTS.md`.

### C1: Softmax fail-closed row contract (attention-softmax)

**Evidence.** Six nominal softmax operations recur across 4-6 sites each: materialized masked CPU
attention (`forward/cpu/softmax.rs`, `attention/standard.rs`), online causal softmax
(`attention/decode.rs`, `attention/gqa.rs`, `attention/flash_causal.rs`), Qwen3.5
cached-decode/batched-prefill softmax (`model/qwen35/forward.rs`, `forward/cpu_f16.rs`,
`forward/cpu_q8.rs`, `forward/neon_forward.rs`, `forward/batch_prefill.rs`,
`forward/metal_qwen35.rs`), Qwen3 secondary full-prefill softmax (`model/qwen.rs`), standalone
attention-variant softmax (`attention/differential.rs`, `attention/native_sparse.rs`,
`vision/vit.rs`), and GPU softmax (`forward/metal.rs`, `forward/gpu/inner/shaders.rs`).

**Canonical row contract**, taken from the two sites the map identifies as authoritative
(`attention/gqa.rs` and `attention/decode.rs`): exact-exp arithmetic for finite deltas, a **zeroed
row** when the row's accumulated denominator is non-positive or the row contains a NaN or +inf
score (fail-closed), and no floor-clamping of structural `-inf` mask values into finite mass.

**Divergences the map found against that contract**: `fast_exp` in `forward/cpu/softmax.rs` clamps
`-inf` to a finite floor (structural masks get positive weight instead of exact zero); the same
file zeros only the offending lane on a NaN score instead of the whole row; both Flash-causal
implementations (`attention/flash_causal.rs`) discard an individual NaN key and normalize the
remaining keys instead of failing the row closed; the two Qwen3 secondary loops
(`model/qwen.rs:1126`, `:1449`) leave NaN in the output instead of zeroing; `differential.rs`,
`native_sparse.rs`, and `vision/vit.rs` all propagate NaN for a NaN/+inf/all-invalid row where GQA
and decode zero it; the live Metal kernels (`forward/metal.rs`) already zero on a non-positive
denominator, but an unselected legacy Metal kernel with only a finite sentinel remains in the
source tree.

**Extraction plan**: add one allocation-free, `#[inline]` row-finalizer helper in
`crates/inference/src/attention/` (co-located with the two already-canonical implementations) that
takes row scores and returns the fail-closed normalized row per the contract above. Every CPU dtype
variant (f32/f16/Q8/NEON), the Flash-causal tiled and fallback paths, the two Qwen3 secondary loops,
and the three standalone-attention-variant sites call it instead of reimplementing row reduction.
Metal and WGPU kernels stay separate GPU code but gain an explicit non-finite-row contract test
that checks the _kernel output_ against the same reference. The unselected legacy Metal
score/softmax kernel is deleted (dead code, not a live divergence to fix).

**Resolves**: the four unfiled held findings for this cluster — exact zero for -inf-masked CPU MHA
positions, Flash-causal NaN-key fail-close, differential/native-sparse hardening, and Qwen3
secondary softmax duplicate removal — plus filed #739 (Qwen3.5 f32/F16/batched-prefill fail-close),
#740 (CPU MHA NaN-lane drop), #741 (ViT softmax non-finite guard) — all of which land on the same
shared helper once it exists, rather than being patched independently three more times.

### C2: Dual-HTTP-server shared serving module (http-serve)

**Evidence.** `lattice.rs` (the unified CPU/Metal/Q4 server) and `lattice_serve.rs` (the
app-facing daemon) independently implement: router construction and endpoint exposure, OpenAI
chat-request normalization and token-budget limits, SSE disconnect cancellation, and completion
termination (`finish_reason`) serialization — 2-3 sites per operation, split across the two
binaries. #656 already unified one slice of this (fail-closed roles/content-parts,
`max_completion_tokens` field, config-derived context limits landed via commit `e65b88789`,
confirmed by re-verification at `0699e60cc`).

**Divergences confirmed live** (re-verified at `origin/main @ 0699e60cc`): `lattice.rs` documents
in its own source comment that it has no disconnect-cancellation and keeps generating after a
client disconnects; `lattice_serve.rs`'s `CancelOnDrop`/`should_cancel` machinery genuinely covers
prefill and decode and is unaffected by #656. `lattice_serve.rs`'s `spawn_worker` structurally
discards the engine's `stopped`/`stop_reason` fields (matching on `Ok(cached)` and returning only
`(cached.output.prompt_tokens, cached.output.completion_tokens)`), so both its SSE and JSON
responses discard the ENGINE-reported stop cause (stop-string and EOS terminations both serialize
as `"stop"`; only a locally computed length branch survives), while `lattice.rs` carries the
engine's actual stop state through. The two binaries also expose different router surfaces (only
`lattice_serve.rs`'s `/v1/models` is actually installed and reachable from the macOS app).

**Extraction plan**: move router construction, request normalization/validation, and response
termination serialization into one shared serving module inside `crates/inference/src/bin/`
(or a private `serve` sub-module of the crate, not a new crate — both binaries already live in
`lattice-inference`), and have each binary retain only its backend-specific generation wiring
(CPU/Metal dispatch for `lattice.rs`, the daemon/queue model for `lattice_serve.rs`). Disconnect
cancellation is added as a CPU-generation-aware API so `lattice.rs` can adopt the same
cancellation contract `lattice_serve.rs` already has, rather than each binary growing its own
cancellation state machine.

**Resolves**: the one unfiled held finding for this cluster — unifying endpoint and error contracts
across both binaries — plus filed #744 (disconnect cancellation), #745 (max_tokens=0 fail-closed,
scope narrowed during audit triage), #746 (`finish_reason` hardcoding) — all three are instances of
the same "two independently-maintained request/response paths" root cause this cluster targets.

### C3: Backend-neutral decode policy (sampling-decode)

**Evidence.** The Qwen autoregressive decode-policy loop recurs across 9 sites:
`model/qwen35/generation.rs` (both canonical CPU entry points), `forward/cpu_f16.rs`,
`forward/cpu_q8.rs`, `forward/neon_forward.rs`, and four `forward/metal_qwen35.rs` entry points
(direct, streaming, MTP, multimodal-adjacent). #657 already fixed `stop_strings` propagation on
four Metal decode loops (landed 2026-07-04, confirmed in re-verification at `0699e60cc`),
narrowing but not closing the family. `forward/batch_prefill.rs` carried this cluster's only
decode loop (`generate_with_batch_prefill`); that loop was removed as a dead, redundant
duplicate (#807), so `batch_prefill.rs` is prefill-only and out of this cluster.

**Divergence.** The two canonical CPU generation entry points apply the full `GenerateConfig`
policy — `stop_strings` and reasoning-budget — and fail closed on unsupported grammar. The
F16/Q8/NEON/batch-prefill CPU siblings and the direct/multimodal Metal siblings each silently omit
one or both controls instead of either applying them or rejecting the config as unsupported.
Quantized and batch paths reject unsupported grammar and logprobs (an existing fail-closed
precedent) but have no equivalent guard for unsupported `stop_strings`/`reasoning_budget` — the gap
is inconsistent application, not a missing capability everywhere.

**Extraction plan**: factor the backend-neutral parts of decode policy (stop-string matching state,
reasoning-budget accounting, logprobs formatting) into a small policy struct in
`crates/inference/src/model/qwen35/generation.rs` that wraps a backend-specific per-step forward
callback. Every CPU dtype variant and every Metal entry point either drives its decode loop through
that wrapper, or — where a field genuinely cannot be supported on that backend today (e.g. an MTP
fast path) — explicitly rejects the unsupported `GenerateConfig` field at that entry point instead
of silently ignoring it. This is the same "apply or fail closed" contract the audit found already
in place for grammar/logprobs; the extraction generalizes it to stop_strings/reasoning_budget.

**Resolves**: the two unfiled held findings for this cluster — canonical first-wins/repetition-aware
greedy selection shared by MTP and self-speculative paths, and fail-closed generation controls on
the alternate CPU decode loops that currently silently omit stop_strings/reasoning_budget.

### C4: One checked GEMM argument validator (matmul-gemm)

**Evidence.** Ten nominal GEMM-family operations recur across the CPU/GPU boundary: dense f32
row-major GEMM at 14 sites (`forward/cpu/matmul.rs`, `blas.rs`, `tiled.rs`, `tiled_neon.rs`,
`tiled_avx2.rs`, `arch_kernels.rs`, `gpu_gemm.rs`, `gpu/inner/shaders.rs`, `metal_gemm.rs`,
`metal.rs` ×2, `metal_qwen35.rs`, `vision/vit.rs`); scaled SGEMM at 3 sites (`forward/cpu/blas.rs`
×2, `attention/gdn_fused.rs`); mixed f16/BF16 projection at 5 sites; Q8 projection GEMV/GEMM at 7
sites; asymmetric Q4 Metal projection at 5 sites; BitNet ternary matvec at 4 sites; GDN
`Sᵀ @ vector` and decay-update at 6 sites; training/autodiff dense projection and transpose-VJP at
5 sites; fann's dense-layer `y = Wx + b` at 4 sites; embed-crate's single delegating call site.

**Canonical validation contract**, from `forward/cpu/matmul.rs`: overflow-first argument checking
(reject before compute, not after), release-active (not `debug_assert!`-gated), and an explicit
documented allow-list for oversized scratch-buffer prefixes (a caller may pass a buffer longer than
the logical operand without that being treated as a shape error).

**Divergence.** The canonical CPU boundary is the only site in the family with all three
properties. Standalone WGPU and Metal wrapper functions perform no argument validation at all
(`metal_gemm.rs`). The generic scaled-SGEMM helper (`forward/cpu/blas.rs`) was never upgraded to
the release-active contract; on a short-slice input its non-macOS scalar copy fails through Rust's
own bounds checks while its macOS-`cfg`-gated Accelerate-FFI copy crosses into unsafe code with
dangling/undersized pointers instead of being rejected beforehand. The BitNet ternary matvec's
release scalar path silently truncates a too-short input slice (its own safe wrapper independently
re-derives the same check the unsafe NEON kernel needs, rather than sharing one validator). The
training SwiGLU forward silently truncates a short activation slice via `zip` where the canonical
`matmul_bt` and the materialized GQA training forward both reject the same malformed shape.
SIMD/BLAS/GPU reduction-order differences within f32 tolerance are explicitly **not** part of this
divergence — they are intentional and stay.

**Extraction plan**: add one checked GEMM-argument validator (overflow-first, release-active,
oversized-scratch-prefix-aware, matching the documented `forward/cpu/matmul.rs` contract) as a
module-level function in `crates/inference/src/forward/cpu/`, and call it from every safe entry
point across CPU, standalone WGPU, and standalone Metal wrapper functions before dispatch. Backend
kernels (SIMD tile variants, Metal shaders, WGPU shaders) stay separate; only the pre-dispatch
argument check is shared. The BitNet ternary matvec gets its own `validate_ternary_matvec_args`
(a distinct contract — packed ternary layout, not row-major f32) called from every safe entry point
ahead of the unsafe NEON kernel. Undispatched rectangular Metal GEMM kernel variants — confirmed by
the map to be redundant, non-selected implementation surface rather than a live output divergence —
are deleted or explicitly relabeled test/benchmark-only so they stop appearing as apparent
duplication in future sweeps.

**Resolves**: the five unfiled held findings for this cluster — validate scaled SGEMM before the
macOS FFI call, validate standalone WGPU/Metal GEMM slices before dispatch, promote BitNet scalar
GEMV checks to release-active validation shared with the safe wrapper, reject short activations in
the training SwiGLU projection, and unify oversized-input handling across f32/f16/Q8 GDN
projections.

### Amendment (2026-07-11): model-format detector consolidation (#829)

**Scope note.** This ADR was originally scoped to the four numeric-contract clusters above
(softmax, http-serve, sampling-decode, matmul-gemm). A fifth, smaller duplicated-decision
site was found in the same `src/bin/` surface C2 already touches: model-directory format
detection (safetensors vs. native Q4 vs. unrecognized) was implemented independently in
`lattice.rs` (`backend::detect_format`, enum-valued, with its own unit tests),
`lattice_serve.rs` (`detect_q4`, bool-valued), and `chat_metal.rs` (`is_q4_dir`, bool-valued,
plus a fourth, partial decision site that only re-checked safetensors absence inside the
non-Q4 branch). This joins the shared-contract set this ADR already establishes for the two
HTTP binaries in C2, so the fix is recorded here as an amendment to the existing Accepted
decision rather than a new ADR. **This does not change the ADR's Status or its four original
clusters** — it extends the implementation record with a fifth, out-of-cluster consolidation
that follows the same "extract one small, checked, module-level helper" pattern C1–C4 already
establish.

**Extraction plan.** `ModelFormat`, `detect_format`, and the two format-specific error-message
helpers (`metal_gpu_required_message`, `unrecognized_format_message`) moved, unmodified in
behavior for `lattice.rs`, `lattice_serve.rs`, and `chat_metal.rs` (their own detectors were
already index-aware), into a new `crates/weights/src/model_format.rs` — a `pub mod` of the library crate
rather than a `pub(crate)` module of one binary, because separate Cargo `[[bin]]` targets
(`lattice`, `lattice_serve`, `chat_metal`) cannot see one another's `pub(crate)` items; only a
library module is visible to all three. The module is a plain `pub mod` (externally nameable,
so public for semver purposes) documented as unstable and internal-use, with compatibility
following the crate's Experimental stability policy rather than semver-relevant deprecation
cycles, rather than hidden behind `#[doc(hidden)]`, matching the existing convention set by the
C2 `serve` module (also a cross-binary-only shared contract, also a plain documented `pub mod`,
not `#[doc(hidden)]`).
All three binaries now `match` on the shared `ModelFormat` enum (`Safetensors | Q4 | Unknown`)
instead of a bespoke boolean or a partial re-check; the message helpers give `lattice_serve.rs`
and `chat_metal.rs` the same fail-closed `Unknown`-directory error `lattice.rs` already had,
closing a real behavior gap (`lattice_serve.rs` previously had no explicit `Unknown` case at
all — an unrecognized directory fell through to a generic "safetensors load failed" error from
the CPU loader instead of a clear "not a recognized model directory" message).

The three benchmark binaries (`bench_decode_ab.rs`, `bench_decode_slopefit.rs`,
`bench_logit_dump.rs`) were migrated onto the same `detect_format` in a follow-up commit,
closing the repository-wide sibling gate. That migration is not behavior-unmodified: each
bench binary's removed inline heuristic checked only `model.safetensors`, never
`model.safetensors.index.json`, before falling through to a `.q4` scan. A directory containing
both an index file and stray `.q4` files therefore used to route those three binaries to the Q4
loader; the canonical detector's index-aware precedence now routes the same directory to
`Safetensors`. Ordinary safetensors-only, ordinary Q4-only, and Unknown/no-sentinel directories
are unaffected. See `detect_format_prefers_safetensors_index_over_q4_files` in
`crates/weights/src/model_format/tests.rs` for the regression test covering this case.

**Resolves**: #829 — one canonical model-format detector, zero remaining local
re-implementations in `lattice.rs`, `lattice_serve.rs`, `chat_metal.rs`, or the three
benchmark binaries.

### Amendment (2026-07-28): Metal measurement-lock consolidation (#1115)

The Metal test lock had three test-local implementations in `metal.rs`,
`metal_qwen35.rs`, and `vision_s3b_vit_metal_gate_test.rs`, plus a fourth
process-lifetime variant in `bench_gdn_prefill_ab.rs`. All used the same fleet
path and 30-minute bound, but no implementation was callable by the raw Metal
benches and examples because Cargo builds those targets as crates separate from
the library.

The canonical implementation lives in `src/measurement.rs` and is exported only
under `cfg(all(target_os = "macos", feature = "metal-gpu"))`. Both the module and
its sole function are `#[doc(hidden)]`; the function returns an opaque RAII
guard, so its concrete type and fields do not become externally nameable
surface. This narrowly public boundary is repository support, not production
API. A library export is necessary because unit tests, integration tests,
benches, examples, and binaries cannot share a `pub(crate)` item across their
Cargo crate boundaries. A new support crate would add a dependency and package
for one guard, while source-including one file into every target would create
multiple compiled implementations rather than one callable contract.

Behavior remains the established fail-loud contract: acquire the in-process
mutex first, then poll an exclusive advisory lock on
`/tmp/lion-metal-gpu-test.lock` every 500 ms; panic after 30 minutes with an
`lsof` hint; hold both resources until the opaque guard drops. The eight raw
Metal measurement harnesses identified in #1115 keep that guard live across
their protected entry point. Cargo metadata supplies the binary, example,
benchmark, integration-test, and library roots, so nested and manifest-path
targets enter the same inventory as conventional targets. The construction
inventory scans direct `MetalQwen35State::{new,from_q4_dir}` calls in those
compiler-selected source closures. Every deferred construction waiver names the
Cargo target kind, target name, target root, and exact source line and column;
adding a second construction to an exempt function therefore creates a new,
unclassifiable site. For non-exempt sites, the source check requires a simple
named binding whose lexical scope encloses the protected entry point or entire
test, and rejects any later use of that binding, including an immediate `drop`.

This is a checked pre-expansion binding convention, not a proof of arbitrary
Rust lifetime semantics, name-resolved call graphs, or macro expansion. In
particular, a macro invocation whose protected identifiers are supplied only as
metavariables is outside the lexical inventory; a regression fixture records
that limitation explicitly. A separate direct raw-dispatch inventory examines
test functions in Cargo-selected library and integration-test module closures
and records recognized direct command-buffer method calls by source path and
function name. Its brace-aware scope model carries recursive `cfg` and
`cfg_attr` conditions from enclosing modules, functions, blocks, and guard
bindings. Recognized direct syntax, malformed selected source, unresolved
modules, and unclassifiable test registration fail closed. Helper-mediated work
without a recognized marker remains outside this source-level guarantee and
must be guarded through an explicit checked entrypoint or tracked as an exact
site.

**Partial completion**: #1115 — one shared Metal test/measurement guard, the four
prior implementations migrated, and the verified direct raw Metal measurement
harnesses serialized before GPU work. The remaining exact deferred measurement
sites and process-lifetime exclusions are tracked in #1274.

### Amendment (2026-07-29): bounded shared Metal-worker shutdown (#833)

The C2 serving consolidation subsequently moved both binaries' Metal requests onto one
`MetalWorkerClient`/`MetalWorkerOwner` implementation. The initial extraction retained the
previous detached-thread shutdown behavior so that request/cancellation correctness and process
lifecycle did not change in the same PR. This amendment closes that deliberate lifecycle gap.

Every production client retains a clone of the shared owner. Its `Drop` implementation explicitly
takes and drops its job sender before automatic field destruction can drop the owner clone, so the
sequence is independent of field declaration order. The final owner takes the worker's sole join
handle, transfers it to a detached reaper, and waits up to two seconds for the reaper's result. The
reaper performs the full join, including thread-local destructors, so that final cleanup is inside
the same deadline instead of following a bounded poll. A completed panic is joined and reported
distinctly. If the deadline expires, the reaper remains detached and shutdown continues; a backend
call or destructor that does not return therefore cannot hang process shutdown indefinitely. If a
reaper cannot be started, dropping its closure detaches the worker immediately and reports that
fallback. Last-client/last-owner drop is the sole production trigger: the bounded wait helper is
private so a caller cannot detach the sole join handle while another client still keeps the queue
open.

Both binaries use this one lifecycle. `lattice serve` drops its redundant explicit owner after
startup because its client in router state retains the same owner. `lattice_serve` retains the
explicit owner for the server future's lifetime, while its client clone independently prevents an
early join. Both servers run through the shared `serve_until_shutdown` entry point, which turns
SIGINT and Unix SIGTERM into one tracked-connection drain. Existing HTTP/1 connections receive a
five-second graceful interval. If that interval expires, the runner aborts every tracked connection
task and waits up to three seconds for cancellation cleanup before returning a timeout error.
Cooperative cancellation releases request-held client clones before the worker deadline begins.
After any initial drain timeout, both binaries abort the remaining tasks, allow the cleanup interval,
and then hard-exit with status 1 even if cancellation cleanup completed. This is the final bounded
fallback for runtime-owned upgraded work or a non-cooperative task. Because the hard exit skips Rust
destructors, it can truncate in-flight responses, leave files partially written, and discard
unflushed telemetry. Neither binary has signal-specific worker state or a second shutdown loop.
Healthy outstanding jobs may finish during the graceful interval; a stuck request is cancelled
rather than allowed to keep router state alive indefinitely.

**Resolves**: #833 — graceful queue-close and join on the normal path, with a documented,
observable timeout-to-cancel and worker timeout-to-detach fallback.

### Amendment (2026-09-16): non-exhaustive serving request DTOs (0.11.0)

The shared serving module exposes its deserialized request types publicly so
both binaries and Rust callers can normalize the same input. At 0.10.0, an
additional optional wire field also breaks downstream Rust struct literals:
Serde's default for an omitted field does not make an exhaustive Rust literal
forward-compatible.

Mark the five deserialize-only public request structs in `serve::contract`
`#[non_exhaustive]`: `ChatRequest`, `Message`, `ImageUrl`, `ResponseFormat`, and
`JsonSchemaFormat`. This is itself a breaking Rust API change, carried by the
workspace's 0.10.0 to 0.11.0 boundary. Downstream callers construct these values
through deserialization, may continue reading and assigning existing public
fields, and include `..` when destructuring them. The two binaries' test
fixtures use that same construction path. No new constructor API is introduced.

Keep `GenerationDefaults` available for caller-provided configuration literals.
Keep the normalization outputs `NormalizedChatMessage`, `NormalizedChatImage`,
and `ValidatedChatRequest` unchanged. `ServeProfile` already has private fields
and public constructors. The module's three public enums are already
non-exhaustive. The boundary is request-input representation, not every public
struct in the module.

The annotation does not change wire field names, deserialization defaults, or
validation. Future request fields still need their own wire-compatibility and
admission review; non-exhaustiveness only removes exhaustive Rust construction
as an obstacle to adding fields. The normal HTTP suites remain the behavior
checks. The [ADR-064](ADR-064-ci-gate-taxonomy.md) semver gate compares against
published releases; a pre-1.0 minor bump may permit the break while executing
zero lints. Record the actual per-crate executed and skipped counts, rather
than treating a green version-boundary result as proof of unchanged API.

### Amendment (2026-09-17): request-input DTOs across modules (0.11.0)

The 2026-09-16 amendment named five structs in `serve::contract`. Its boundary
is request-input representation, which also includes types in other modules:
`serve::lora::LoraSelection` is deserialized as `ChatRequest.lora` and therefore
takes `#[non_exhaustive]` under the same policy. Its two external-crate
construction sites were binary test fixtures, now migrated to deserialization.
In-library construction sites are unaffected because `#[non_exhaustive]`
restricts construction only outside the defining crate.

The earlier list records the types known at that time; new request-input DTOs
join it. Both amendments ship within the same 0.10.0 to 0.11.0 boundary, so this
extension requires no second version boundary. `AdapterMetadata` and
`AdapterIndex` remain exhaustive: they represent worker output, excluded from
the input policy alongside the normalization outputs in the earlier amendment.

### Amendment (2026-10-18): reasoning-budget close lands on a line boundary (#1886)

C3 moved reasoning-budget accounting into the shared decode policy, so every
entry point that applies `reasoning_budget` closes the thinking block the same
way. Until now that close fired at exactly the budget, wherever the model was.
On a budgeted request the forced `</think>` could land inside a sentence or an
expression, and the model often failed to recover an answer from there.

The forced close now waits for a line boundary. When the budget is reached, the
policy closes the thinking block at the first step whose previously emitted
token contains a newline, and closes it anyway at most 32 tokens after the
budget. A `</think>` the model produces itself during that window is a normal
close. The decode cap of a budgeted request, the budget plus `max_tokens` plus
one token for the close, is unchanged and still bounds the whole completion:
tokens spent in the window come out of the answer, and if the cap falls inside
the window the cap ends generation as before.

The boundary is decided from the emitted token alone, using a table built once
per tokenizer at construction: for each vocabulary id, whether its decoded text
contains a newline. Only the newline is a boundary. Wider sets, such as
sentence punctuation, would need state the policy does not track, for example
whether the text is inside a formula, and they were not measured. Inside long
display math, where a newline can be more than 32 tokens away, the fallback can
still close mid-expression.

The policy holds nothing back: tokens generated during the window are emitted
as they are generated, before the close. Entry points that reject `reasoning_budget`
continue to reject it, so the apply-or-fail-closed contract of C3 holds.

This changes the output of every request that sets `reasoning_budget`, so it
ships in a minor release with a changelog entry.

## What we are NOT doing

- **No new crate.** Every extracted helper lands inside `lattice-inference`, the crate that already
  owns every site _selected for consolidation_ in all four clusters. A new crate would add a publish-order
  dependency edge for zero cross-crate consumers.
- **No cross-crate kernel unification.** `lattice-fann`'s dense-layer GEMM and
  `lattice-inference`'s attention/projection GEMMs stay independent implementations; only
  `lattice-inference`'s own internal sites are consolidated in C4.
- **No numeric behavior changes beyond the documented fail-closed fixes.** SIMD-vs-scalar-vs-Metal
  reduction-order differences (f32 reassociation) are not touched by this ADR — they remain
  documented tolerance, consistent with the project's existing parity-testing posture
  (`e2e-parity.yml`, ADR-058). Where two backends already agree on output for valid input (e.g. Q8
  dispatch geometry, dense-GEMM row-major convention), no behavior changes; only the missing
  argument-validation and fail-closed-row guards are added.
- **No backend removal.** CPU scalar, SIMD, Metal, and WGPU kernels for every cluster are kept as
  separate implementations behind the shared validated/checked entry point. The scalar
  implementation in each cluster becomes the named numeric reference for parity tests; it does not
  replace the optimized kernels.
- **No unification of the two HTTP binaries into one.** `lattice.rs` and `lattice_serve.rs` remain
  separate binaries with separate backend-dispatch responsibility (C2); only the shared
  request/response/router logic moves into one module both binaries consume.

## Sequencing & risk

Each cluster ships as its own PR series, in the order C1 → C2 → C3 → C4 (softmax first: it has the
most already-filed, independently verified issues and the smallest blast radius; GEMM last: it touches the
widest span of call sites and the training/autodiff paths).

1. **Bench-compare is required** on any PR touching `crates/inference/src/forward/` or
   `crates/inference/src/attention/` per the repository's current `make bench-compare` process
   (ADR-058, the ADR that originally proposed a Criterion CI gate, is itself Superseded and its
   Criterion PR gate was never created — the bench-compare requirement here is grounded in current
   repo policy and in this ADR's own decision, not in an active ADR-058 gate) — this applies to
   C1, C3, and C4, and to the CPU-generation-cancellation change in C2. Paste
   before/after numbers in every such PR description; a shared helper that changes hot-path
   instruction count is exactly the kind of change this gate exists to catch.
2. **Every extracted guard needs a mutation-sensitive regression test**: for each fail-closed fix
   (NaN row zeroing, oversized-slice rejection, disconnect cancellation, `finish_reason` fidelity),
   the test must fail when the guard is reverted (reverse-apply the diff, `touch` the source file
   to force a rebuild, confirm red, then restore and confirm green) before the PR is considered
   complete. A regression test that still passes with the fix reverted is not evidence of anything.
3. **Sibling-invocation-path grep is the per-cluster completion gate.** Before closing out each
   cluster's PR series, grep the touched files for any remaining site that constructs the same
   operation independently (a second subprocess/router builder, a second inline softmax loop, a
   second matvec bounds check) — this class of bug (a fix landing on one path while a copy-paste
   sibling in the same file goes unguarded) has recurred five times in this repository's history
   and is exactly the failure mode this ADR exists to close off structurally.
4. **Risk**: the http-serve and sampling-decode clusters touch production-facing serving behavior
   (`finish_reason`, disconnect handling, stop-string matching) that external OpenAI-API clients may
   depend on for exact wire compatibility. The e2e-parity CI gate (ADR-066/`e2e-parity.yml`) protects
   only the underlying greedy-generation output (short-horizon token-ID agreement against HF
   transformers) — it does not exercise the HTTP wire surface (routing, serialization, disconnects,
   `finish_reason`). The actual backstop for this cluster's wire-compatibility risk is the
   implementation-time work itself: new unit/integration tests covering streaming and JSON
   `finish_reason` fidelity plus disconnect cancellation, added as part of the C2 PR series; no new
   CI surface is proposed by this ADR beyond those tests.
5. **Risk**: the matmul-gemm cluster's argument validator sits on the hottest code paths in the
   engine (every GEMM/GEMV call in prefill and decode). The bench-compare requirement in item 1
   above is the mitigation; if a measurable regression appears, the validator must be proven
   branch-predictable/inlined away for the common valid-shape case rather than the fail-closed
   check being dropped.

## Alternatives considered

1. **Leave each duplicated site as-is and file/fix each held finding independently.**
   Rejected. Six of the eighteen findings driving this ADR (12 unfiled held + 6 filed) are already
   independently-filed issues (#739-#741, #744-#746) that are each an instance of the same missing
   shared contract; fixing them one at a time guarantees the next new call site repeats the same
   drift, which is exactly what happened across the four to fourteen sites already mapped per
   cluster.

2. **Extract a new `lattice-kernels-core` (or similar) crate for all four clusters.**
   Rejected. None of the four clusters has a cross-crate consumer for the sites selected for
   consolidation — every such site in all four clusters lives inside `lattice-inference` (C4's
   survey also found a `lattice-fann` dense-layer GEMM and one `lattice-embed` delegating call
   site, but those are out of scope; see "What we are NOT doing"). A new crate would add a
   publish-order dependency, a version-bump surface, and packaging overhead (per the repo's
   `make publish` dependency-DAG process) with no in-scope crate outside `lattice-inference` to
   justify it.

3. **Unify backend kernels themselves (e.g. one softmax/GEMM implementation for CPU and Metal).**
   Rejected. The audit explicitly found that CPU/SIMD/Metal/WGPU reduction-order and
   precision-staging differences (e.g. f32 vs half-tile staging in Q4 Metal kernels) are
   intentional performance/precision trade-offs, not defects. Only the argument-validation and
   fail-closed-row _contracts_ are duplicated and drifting; the arithmetic kernels themselves are
   correctly backend-specific and are kept separate.

4. **Do nothing beyond the individually-filed issues, and let periodic audits re-discover the same
   duplication shape.** Rejected. The duplication maps show the same nominal operation re-appearing
   with fresh divergences at every new call site added since the family was last touched (e.g. the
   Q4/Metal GEMV family gained a new asymmetric variant since the last review); without a shared
   checked entry point, each new caller is a new opportunity for the same drift.

## Consequences

### Positive

- Each of the four clusters collapses N independently-drifting copies of a fail-closed or validated
  contract into one checked helper plus N backend-specific kernels that consume it, closing the
  root cause behind six already-filed issues and twelve additional unfiled held findings (18 total)
  in one motion per cluster rather than one motion per site.
- The scalar/CPU reference implementation in each cluster becomes an explicit, named numeric oracle
  usable by future parity tests, rather than an implicit convention scattered across the crate.
- Future new call sites (new dtype variants, new Metal entry points, new HTTP endpoints) get the
  fail-closed/validated contract by construction instead of by manual re-implementation.

### Negative

- Four PR series touch some of the hottest paths in the engine (softmax, GEMM, decode loop); each
  requires bench-compare evidence and mutation-sensitive tests before merge, which is real
  incremental cost over a narrower single-issue fix.
- The http-serve and sampling-decode extractions touch production request/response wire behavior;
  a mis-scoped refactor risks a wire-compatibility regression that the e2e-parity gate may not
  fully cover (it checks greedy token agreement, not full HTTP response shape).
- This ADR does not itself fix the six other duplication families the sweep mapped
  (`kv-cache`, `lora-apply`, `norm-elementwise`, `rope-position`, `tokenizers`, `weight-loading`);
  those remain tracked as individual issues where the audit found a genuine defect, without a
  cluster-level consolidation motion, because the audit's own conclusion in each of those six is
  that the duplication is intentional lifecycle/backend separation rather than contract drift.

### Risks

- See "Sequencing & risk" above for the concrete per-cluster mitigations (bench-compare,
  mutation-sensitive tests, sibling-invocation-path grep, and — for C2/C3's wire-compatibility risk
  specifically — the new HTTP/serialization/cancellation tests added in that PR series, since
  e2e-parity itself does not exercise the HTTP wire surface).

## Implementation plan

### Phase 1: C1 — softmax fail-closed row helper

Extract the row finalizer in `crates/inference/src/attention/`; wire it into every CPU dtype
variant, Flash-causal, and the three standalone-attention-variant sites; add non-finite-row
contract tests for the live Metal kernel; delete the unselected legacy Metal softmax kernel. Closes
#739, #740, #741 and the four unfiled held attention-softmax findings in this ADR.

### Phase 2: C2 — shared serving module

Extract router construction, request normalization, and termination serialization into one module
consumed by both `lattice.rs` and `lattice_serve.rs`; add CPU disconnect-cancellation as an explicit
generation API. Closes #744, #745, #746 and the one unfiled held http-serve finding.

### Phase 3: C3 — backend-neutral decode policy

Factor stop-string/reasoning-budget/logprobs policy into a wrapper around backend-specific forward
callbacks; add explicit fail-closed rejection for any `GenerateConfig` field a given backend cannot
honor. Closes the two unfiled held sampling-decode findings (canonical greedy selection; fail-closed
generation controls on the alternate CPU decode loops).

### Phase 4: C4 — GEMM argument validator

Add the checked GEMM validator and the BitNet ternary validator; wire every safe CPU/WGPU/Metal
wrapper entry point through them; delete or relabel undispatched rectangular Metal kernels; fix the
training SwiGLU short-slice truncation. Closes the five unfiled held matmul-gemm findings.

### Phase 5: Maintainer sign-off and merge sequencing

Each phase lands as its own PR series with bench-compare evidence and mutation-sensitive tests
before merge, per "Sequencing & risk" above. No phase blocks another; they can proceed in parallel
worktrees once this ADR is signed off, but land in the order given to front-load the
lowest-risk/highest-already-confirmed cluster first.

## References

- [ADR-090](ADR-090-shared-decoder-generation.md) — proposed shared decoder generation driver;
  inherits the checked decode-policy helpers here and separately decides the session boundary.
  Backend-specific numerical kernels remain separate.

- Internal duplication audit, run 2026-07-09 (audited at `13c8de8a3`; verified and re-verified at `0699e60cc`) — the four cluster evidence tables above
- `crates/inference/src/attention/gqa.rs`, `crates/inference/src/attention/decode.rs`
- `crates/inference/src/bin/lattice.rs`, `crates/inference/src/bin/lattice_serve.rs`
- `crates/inference/src/model/qwen35/generation.rs`
- `crates/inference/src/forward/cpu/matmul.rs`, `crates/inference/src/forward/cpu/blas.rs`
- `docs/adr/ADR-058-cpu-perf-regression-ci.md` (Superseded — bench-compare provenance only)
- `docs/adr/ADR-064-ci-gate-taxonomy.md`
- `docs/adr/ADR-066-output-correctness-gate-architecture.md` (Accepted — e2e-parity's actual
  coverage scope)
