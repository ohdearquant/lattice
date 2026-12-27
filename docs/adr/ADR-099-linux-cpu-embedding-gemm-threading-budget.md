# ADR-099: Linux CPU Embedding GEMM, Parallel Execution, and Resource Budgets

**Status**: Proposed (2026-10-12)\
**Date**: 2026-10-12\
**Crates**: lattice-inference, lattice-embed\
**Scope**: f32 CPU embedding on Linux x86_64 and aarch64; shared CPU serving admission\
**Requirements**: fast CPU embedding on Linux cloud hosts such as Fly and Hetzner, AMD x86_64
first; speed first, so the fastest measured path that passes the correctness gates ships
first; use multiple cores where that pays, within CPU and memory limits that protect the host;
keep Apple silicon and edge devices (Linux ARM boards such as the Raspberry Pi 5) supported,
each qualified on its own hardware\
**Related**: ADR-070, ADR-081, ADR-087, proposed ADR-088\
**Source baseline**: `61f5f25e89f5cff14b904f2cc62a4eb1377ed7f0`

## Context

Linux embedding has two distinct performance problems. Bulk ingestion needs high token
throughput from packed batches. Query embedding needs low latency for one text, including
texts too short to activate the current GEMM row split. Increasing batch size addresses
the first problem and does not establish an improvement to the second.

The source baseline already packs BERT batches without padding. Position-wise products
use the sum of real sequence lengths as their row count. A batch containing one text
instead calls the single-sequence `encode` path. Both paths use `matmul_bt` for dense
projections and attention products. Qwen and EmbeddingGemma 2 service calls still process
texts individually. These are source findings, not new measurements.
[BERT source](https://github.com/ohdearquant/lattice/blob/61f5f25e89f5cff14b904f2cc62a4eb1377ed7f0/crates/inference/src/model/bert.rs#L421),
[embedding service](https://github.com/ohdearquant/lattice/blob/61f5f25e89f5cff14b904f2cc62a4eb1377ed7f0/crates/embed/src/service/native.rs#L30).

On macOS, `matmul_bt` selects Accelerate. On Linux x86_64, its large full tiles use an
unpacked 4 by 8 AVX2 dot-product kernel, with K tiles of 128 and horizontal reductions
after each K tile. AVX-512 is available to the direct path, including small row
remainders, rather than those full tiles. Rows split over Rayon only when `m >= 32` and
`m*n*k >= 117,440,512`. Linux aarch64 uses tiled NEON without that row split.
[Dispatcher](https://github.com/ohdearquant/lattice/blob/61f5f25e89f5cff14b904f2cc62a4eb1377ed7f0/crates/inference/src/forward/cpu/matmul.rs#L58),
[tile definitions](https://github.com/ohdearquant/lattice/blob/61f5f25e89f5cff14b904f2cc62a4eb1377ed7f0/crates/inference/src/forward/cpu/tiled.rs#L16).

The packed attention loop is serial and retains one head's score matrix at a time.
Its comment records a macOS Accelerate experiment where outer parallelism lost. It
explicitly requires a new measurement on other backends. Parallelizing Linux attention
therefore has a plausible benefit and an explicit memory cost.
[Attention implementation and rationale](https://github.com/ohdearquant/lattice/blob/61f5f25e89f5cff14b904f2cc62a4eb1377ed7f0/crates/inference/src/attention/standard.rs#L445).

### Measurements and their limits

The following measurements were taken before this decision was written; none was rerun
while writing it. The clean Linux host was a Fly.io Machine with 8 dedicated AMD EPYC (Zen 4)
vCPUs, 32 GiB of memory and no SMT. H0 r2 and H1 used baseline `7b2e0878`, which differs from
the source baseline above. H1 changed the x86 `matmul_bt` branch to `gemm` 0.18.2 and
used ABBA ordering. The embedding corpus contained 1,024 synthetic texts, 55,693 tokens,
lengths 1 through 256, with CLS pooling.

| Evidence                                | Recorded result                                                                                                        | What it establishes                                                                                               |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| H0 r2, 18 BERT GEMM shapes, one thread  | Lattice 25.9 to 42.5 GFLOP/s; `gemm` 91.2 to 118.1; `matrixmultiply` 82.7 to 112.4. Best-reference ratio median 2.96x. | Substantial kernel headroom on this x86 host.                                                                     |
| H1, BGE-small, one thread, batch 32     | Base 767 / 767 tokens/s; swap 2328 / 2199; reported ratio 2.95x.                                                       | A kernel replacement can improve the complete workload. Swap A/A spread was 5.9%.                                 |
| H1, BGE-small, eight threads, batch 32  | Base 2964 / 3023; swap 5004 / 4837; reported ratio 1.64x.                                                              | Multi-core end-to-end gain, smaller than the single-thread gain.                                                  |
| H1, BGE-small, eight threads, batch 128 | Base 2979 / 3059; swap 5504 / 5561; reported ratio 1.83x.                                                              | Larger packed batches benefit on this workload.                                                                   |
| H0 r2, BGE-small                        | Batch 1 at eight threads: 794 tokens/s; batch 32 at one thread: 776.                                                   | Extra available cores are poorly exploited for this batch-1 corpus. This is not a latency percentile measurement. |
| H0 r2, BGE-small, batch 32              | Thread counts 1, 2, 4, 8: 776, 1369, 2286, 2847 tokens/s.                                                              | Scaling is incomplete before the replacement.                                                                     |
| H1, eight-thread arms                   | Average process use about 4.3 to 4.4 cores, including model load.                                                      | A reason to profile remaining work, not proof that half of steady-state inference is serial.                      |

H0 r2 reports foreign load at most 0.03 cores and steal of 0.17%; H1 reports host steal
of 0.22%. H1's BGE-base comparison included a contaminated base arm and is excluded
from quantitative acceptance. Six-decimal printed agreement is not a numerical gate.
The raw run artifacts and complete build flags are not yet published. Attach those to the
implementation PR before making release performance claims. No Linux aarch64 speedup has been measured in this evidence set.

One later measurement on the same host bears on F3. With rustc 1.94.1,
`std::thread::available_parallelism()` cost about 35.5 µs per call (2,000 calls after
warm-up, three repeats: 35.6, 35.5 and 35.5 µs). At `72817c66`, WordPiece batch
tokenization calls it on every call, batch 1 included. In one ABBA run of the tokenizer
benchmark on that host, the batch-1 median was 50.6 µs with that call and 14.7 µs without
it (in-run A/A spreads 0.9% and 1.2%); the sequential tokenization code was otherwise
identical between the two arms.

## Refutation and priority

**GEMM is the first batch-throughput lever, not a universal bottleneck declaration.**
H1 is an intervention in the complete workload, stronger evidence than a microbenchmark
alone. The attack on prioritizing GEMM for BERT ingestion fails on the clean
BGE-small evidence above. It succeeds against extending that ranking to query latency, long
sequences, concurrent serving, or other architectures without measurement.

The widening per-shape gap with larger M and K is consistent with packing and reuse
problems. It does not isolate them from microkernel register pressure, dispatch, or
packing overhead. Source-level accumulator counts do not prove generated register
spills. Measure operator time and packing separately before claiming a specific cause.
For each candidate operator, compare recoverable wall time `t * (1 - 1/s)`, where `t`
is its measured time and `s` its demonstrated speedup. Change the ordering when an
alternative's end-to-end gain passes the gates below and exceeds GEMM's gain.

The current row threshold is model-dependent. For `H=384, I=1536`, the FFN
projections become eligible at 200 tokens; for `H=768, I=3072`, at 50 tokens.
Thus the batch-1 observation does not mean every single text always uses one core.
Likewise, the H0 rates imply Amdahl serial fractions of approximately 0.134, 0.119
and 0.169 at two, four and eight threads respectively. A single 0.12 to 0.13 serial
fraction does not explain the eight-thread point. These are calculations from the
source threshold and recorded rates, not a measured operator decomposition.

**A pure Rust dependency is not automatically an admissible hot-path dependency.**
The published `gemm` 0.18.2 implementation creates packing storage within GEMM, using
`MemBuffer::new`; its public GEMM entry accepts no caller workspace. A reusable L2 slab
does not eliminate the separate per-call allocation. The package also puts AVX-512
behind its `nightly` feature. These are source findings, not allocation measurements.
**SINGLE-SOURCE upstream code chain,
accessed 2026-10-12:** [gemm 0.18.2 archive](https://static.crates.io/crates/gemm/gemm-0.18.2.crate),
[gemm-common 0.18.2 archive](https://static.crates.io/crates/gemm-common/gemm-common-0.18.2.crate),
[dyn-stack 0.13.0 archive](https://static.crates.io/crates/dyn-stack/dyn-stack-0.13.0.crate).

Version 0.19.0 changes the feature surface to `x86-v4`, so the older nightly limitation
must not be generalized. Its checked public signature still has no workspace parameter
and its packing path retains the same allocation. **SINGLE-SOURCE, accessed 2026-10-12:**
[gemm 0.19.0 archive](https://static.crates.io/crates/gemm/gemm-0.19.0.crate),
[gemm-common 0.19.0 archive](https://static.crates.io/crates/gemm-common/gemm-common-0.19.0.crate).

The repository requires preallocated inference hot paths. Consequently H1 demonstrates
the value of fast packed GEMM, but does not authorize shipping that substitution unchanged.

## Decision

### F1: ship stock `gemm` first under a bounded allocation exception

Select **F1-B**, speed first. Integrate stock `gemm` 0.18.2, pinned, on the Linux x86_64
`Auto` path behind an internal workspace-aware entry. H1 measured this substitution end to
end on the Fly host, its per-call allocation included: 2.95x single-thread and 1.64x at
eight threads for BGE-small at batch 32. An owned packed core gated at 80% of the faster
reference would ship slower than this even when it succeeds, after considerably more
unsafe code and maintenance.

**Allocation exception, with its falsifier.** `gemm` allocates its packing storage inside
each call. This decision admits exactly one such allocation per GEMM call, no other. Its
size is computed from `(m, n, k)` before the call and charged to the F3 memory envelope.
An allocation-count test over repeated calls passes on exactly one allocation per call and
fails on two or more. This narrows the preallocation rule for this call site only; every
other hot-path loop stays allocation-free. Amendment 2 corrects the count.

**Scope.** Linux x86_64 `Auto` execution only. macOS (Accelerate), wasm, Linux aarch64 and
decoder callers keep their current kernels; decoder adoption requires its own path-proven
greedy gate. No nightly feature, so AVX-512 inside `gemm` stays off until a release exposes
it on stable and it passes its own incremental gate. The same drift and parity gates apply
before default dispatch, and follow-up issue 1's current-baseline reproduction comes first.

Keep the public `matmul_bt` signature and release-active shape checks. The internal entry
carries the execution policy and the envelope charge from model orchestration. BERT single
and packed forwards adopt that entry; small-M shapes stay on the existing kernel where it is
faster. A low-level caller without a workspace keeps the existing allocation-free kernel;
the compatibility wrapper must not allocate secretly.

**Owned kernel later.** A Lattice-owned packed f32 core moves to a later follow-up issue.
It is admitted only if it beats `gemm` end to end in the paired plan, or removes the
allocation at no measured speed cost. Its design notes stand: scalar correctness first,
x86 AVX2/FMA packing and panel reuse, `mc`/`kc`/`nc` and microtiles chosen by measurement
(6 by 16 AVX2, 8 by 32 AVX-512 and 8 by 12 NEON are candidates, not mandated geometry), and
upstream Rust code adapted only with its license and provenance preserved.

| Alternative                | Disposition and rationale                                                                                                                                                                                                                      |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A: owned packed core first | Deferred. Its own gate (at least 80% of the faster reference) ships slower than B even on success. Admitted later only by beating B end to end or by removing B's allocation at no speed cost. It is the reversal target if B fails its gates. |
| B: stock `gemm`            | Selected, 0.18.2 pinned, under the allocation exception above. 0.19.0's `x86-v4` feature is not used until it passes its own gate. Its parallel path runs in the shared Rayon pool, never a pool of its own.                                   |
| C: stock `matrixmultiply`  | Retain as an independent timing reference. Its comparable recorded single-thread rates warrant attention, but do not establish superior end-to-end behavior. Do not enable its independent threading inside the shared pool.                   |
| Keep the present kernel    | Keep as fallback and control, and for every target and shape class outside B's scope.                                                                                                                                                          |

`matrixmultiply` 0.3.11 documents optional threading with its own thread-count control;
its BLIS-style implementation also supplies an independently developed comparison.
**SINGLE-SOURCE, accessed 2026-10-12:**
[matrixmultiply documentation](https://docs.rs/matrixmultiply/latest/matrixmultiply/)
(page identified itself as 0.3.11).

**Cost accepted.** One pinned external dependency closure on the x86_64 path, with its
license notices and source audited before release; upstream unsafe code reviewed at the
adapter boundary rather than owned; and the one charged allocation per call.

**Reversal threshold.** This decision reverses to A if `gemm` fails the drift or parity
gates, or if its allocation costs more than 5% end to end against a pre-allocated control
(the same packing storage provisioned once before the timed loop) measured in the same
ABBA block. The reversal is an amendment to F1 and reruns the allocation, memory,
compatibility and performance gates against the owned core.

**MAY:** integrate `gemm` behind the internal entry on Linux x86_64 `Auto`, tune shape
dispatch between it and the existing kernel. **MAY NOT:** require nightly, C/C++ builds or
an ML runtime; allocate more than the exception above admits, as Amendment 2 corrects it; keep
unbounded packed-weight caches; or run a second compute pool. No new internal crate
dependency on inference, which stays a leaf. **Verify by:** the allocation-count test, the
envelope-charge test, scalar equivalence, drift and parity gates, build/feature gates and
the F1 timing gate.

**Amendment 1 (2026-10-13): follow-up issue 3 lands in two steps.** Step 1 is an adapter in
`matmul_bt`'s Linux x86_64 branch behind the `x86-gemm` cargo feature, off by default and
forwarded by `lattice-embed`: every product with more than one row goes to stock `gemm`
0.18.2 on the calling thread, single rows keep the existing kernels, and an allocation-count
test bounds the calls at one allocation each. `gemm`'s own parallel path allocates once per
worker, which the exception does not admit, so step 1 does not use it. A build that enables
the feature also moves decoder prefill, which F1 otherwise keeps on the current kernels;
enable it only where no decoder runs. Step 2 is the workspace-aware internal entry, the F3
envelope charge and default dispatch, after follow-up issue 1's baseline reproduction. Step
1 was measured end to end through `NativeEmbeddingService::embed` on an 8-vCPU AMD EPYC (Zen
4) Linux host, one core pinned, base, gemm, gemm, base, CPU time per text, the per-call
packing allocation included:

| Model, case                                   | parent (ms) | `gemm` (ms) | ratio |
| --------------------------------------------- | ----------: | ----------: | ----: |
| all-MiniLM-L6-v2, 1 text, ~22 tokens          |       15.31 |        9.65 |  0.63 |
| all-MiniLM-L6-v2, 1 text, ~210 tokens         |      137.50 |       52.43 |  0.38 |
| multilingual MiniLM-L12, 1 text, ~22 tokens   |       30.30 |       19.74 |  0.65 |
| multilingual MiniLM-L12, 8 texts, ~210 tokens |      288.00 |       94.50 |  0.33 |

Embeddings of 256 fixed texts differ from the parent by at most 2.4e-7, minimum cosine
1.00000000, with identical top-10 neighbours. Release 0.9.0 measured 21.5 ms and 43.6 ms in
the two short-text rows on the same harness. The step does not change the owned-core
admission rule above.

### F2: select one level of parallel work for each phase

Select **F2-c**, a small measured policy, with intra-operation execution as the first
candidate. Policy inputs are architecture, actual matrix dimensions, sequence lengths,
batch size, granted CPU width, and scratch capacity. Version the crossover table and
choose it before executing the phase. Do not learn thresholds from live request timing.

| Workload                        | Mechanism                                                                                                                                                                             | Measurement                                                                                                      |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| Packed batch throughput         | Keep fused projections over all real tokens. Use parallel GEMM for large projections; compare coarse sequence/head tasks for attention and row chunks for fused norm/activation work. | Fixed-corpus tokens/s and texts/s at batch 8, 32, 128, plus CPU-seconds/token and peak memory.                   |
| One-text latency                | Fast serial GEMM first. Then compare intra-GEMM widths and parallel heads within the single-sequence path; row chunks only where their dispatch cost pays.                            | Batch 1, one outstanding request, p50/p95/p99 by token length, with queue time excluded and separately reported. |
| Many short independent requests | Concurrent width-one forwards in the same pool, or a measured small width per request.                                                                                                | Throughput and response percentiles under a fixed offered-load trace, including admission and refusal rates.     |

Attention tasks cover independent `(sequence, head)` pairs, with score/softmax/context
computed together. Inner GEMMs run serially while those tasks are parallel. Give each
active task disjoint scratch and output; interleaved head output may require a bounded
staging buffer and a separate scatter. Sharing a mutable score buffer is forbidden.
Never split one sequence into independent encodes: that changes its attention semantics.

Parallel layer normalization splits complete rows, retaining the reduction order inside
each row. Bias/GELU operates on disjoint row chunks. Mean pooling may parallelize across
sequences; parallel reductions within a short vector and parallel CLS copies are not
default work. Embedding lookup, QKV layout copies and normalization remain profile-driven
candidates rather than mandatory new tasks.

Also benchmark **F2-b**: token-balanced sub-batches, each running a complete serial
forward, sharing immutable weights and owning scratch. It may exploit serial regions
but reduces GEMM M, duplicates packing, and increases concurrent working sets. Select it
only in cells where it beats the packed intra-op policy by the registered margin.
It cannot improve the latency of the sole text in a batch. Reject unconditional
intra-op threading and unconditional per-core sub-batches for these respective overheads.

**MAY:** install one winning mode per measured shape class and retain serial execution
below crossover. **MAY NOT:** put parallel GEMM beneath parallel heads/sub-batches,
add automatic cross-request batching delay, or infer batch-1 success from tokens/s at
batch 32. **Verify by:** both public BERT entry paths, length-stratified latency,
packed-throughput A/B, disjoint-output tests, and charged concurrent scratch.

### F3: one process resource domain governs CPU work and memory

Use one shared resource domain for Lattice-owned CPU inference. It owns the Rayon pool,
CPU-width permits, retained-memory accounting and transient-work reservations. Services
and serving routes share it. Library hosts can supply the domain explicitly; compatibility
constructors share a single default domain rather than creating one pool per model.
Place the primitive in inference so embed can consume it without an upward dependency.

**CPU discovery.** Compute the budget once, when the domain is built or its limits are
rechecked, and cache it. Never call `available_parallelism` per request, per batch or
per tokenization: on the measured host one call cost about 35.5 µs, more than twice a
whole batch-1 WordPiece tokenization without it. Start from `available_parallelism`. Rust 1.93's
Linux implementation already combines affinity and detected cgroup quota, rounding quota
down and returning at least one worker. It is an estimate, with discovery limitations;
it does not measure shared-host contention. **SINGLE-SOURCE Rust project, accessed
2026-10-12:** [1.93 implementation](https://raw.githubusercontent.com/rust-lang/rust/1.93.0/library/std/src/sys/thread/unix.rs),
[API limitations](https://doc.rust-lang.org/std/thread/fn.available_parallelism.html).

Resolve cgroup membership and visible controller ancestors using procfs and mount
metadata; do not assume the process is at `/sys/fs/cgroup/`. Retain quota as a rational
core capacity for diagnostics. For known affinity count `A`, finite effective quota
`Q`, and optional positive user cap `U`, use `P = max(1, min(A, floor(Q), U))`, omitting
absent limits. The default is the discovered estimate, tightened by resolved limits.
When discovery is incomplete, report that fact and use an explicit cap, or one worker
if there is no reliable estimate. Overrides may lower capacity; an override above a
known affinity/quota limit must not silently bypass it. A fractional quota below one
still has one worker and remains subject to OS throttling.

**Execution.** Enter the pool for the complete CPU job, including serial phases,
tokenization, packing and pooling. A fixed-size pool bounds workers across concurrent
jobs; `RAYON_NUM_THREADS` alone does not provide admission. Explicit per-job policy must
travel into Rayon closures, not rely on initiating-thread local state. No separate
WordPiece OS-thread fan-out, private GEMM pool or CPU forward on a Tokio worker.
Use an explicitly small serving control runtime, initially one worker, and admit native
work before submitting it. This budgets Lattice compute, not every OS thread or unrelated
code in a host application. The OS quota remains the process CPU-time enforcement.

Rayon documents that nested work uses the pool entered through `install`.
**SINGLE-SOURCE, accessed 2026-10-12:**
[Rayon ThreadPool documentation](https://docs.rs/rayon/latest/rayon/struct.ThreadPool.html).

**Admission.** Each job reserves a fixed useful width `w` in `1..=P`, selected by F2;
the sum of admitted widths cannot exceed `P`. Descendants consume that width, never
reacquire it. For identical jobs the CPU-derived concurrency ceiling is `floor(P/w)`;
byte reservations can lower it. CPU chat and embedding share the same permits, while
route caps are optional lower ceilings. The initial HTTP policy refuses excess work
with the existing busy response instead of building an unbounded wait queue. This
replaces fixed independent caps such as four embedding jobs or two CPU-chat jobs with
one accounting rule. Reconcile the changes associated with #1923 and #1924 at integration.
Admission precedes SSE commitment and expensive input materialization. Job-owned permits
survive client disconnection until native work actually exits.

**Memory.** Set a finite process envelope from the user limit and effective visible
cgroup/host ceiling, using the tightest known ceiling. The proposed default leaves 20%
outside Lattice's accounted envelope. Reserve resident model weights, fused QKV copies,
retained packed weights if any, thread stacks, persistent scratch, caches and bounded
runtime overhead first. Reserve request input, tokenization, activations, packing,
attention scratch and outputs before their corresponding allocations. If discovery
cannot establish a finite envelope, the server requires an explicit memory limit;
library callers may supply one. Use checked byte arithmetic and typed admission errors.

Token count alone is insufficient: the estimate also includes individual sequence
lengths and simultaneously active heads. The current packed BERT arrays alone contain
`4*T*(10*H + I)` bytes, before per-sequence scratch, tokenization and outputs (`T` real
tokens, `H` hidden width, `I` FFN width). Active attention score matrices add
`4*sum(s_i*s_i)` bytes over active head tasks, plus their Q/K/context and transpose
buffers. Derive the final estimator from actual buffer lifetimes. The single-sequence
`AttentionBuffers` holds one `seq_len*seq_len` score plane that each head reuses in turn,
and its estimate counts that one plane. Reuse bounded workspaces rather than growing them inside layer loops.
[Packed buffers](https://github.com/ohdearquant/lattice/blob/61f5f25e89f5cff14b904f2cc62a4eb1377ed7f0/crates/inference/src/model/bert.rs#L782),
[single-sequence buffers](https://github.com/ohdearquant/lattice/blob/61f5f25e89f5cff14b904f2cc62a4eb1377ed7f0/crates/inference/src/attention/standard.rs#L41).

Use a bounded input/tokenization reservation first, then refine it after tokenization
and before forward allocation. Reject an oversized single sequence; split oversized
batches only at sequence boundaries, preserving order and documented truncation.
Maintain a ledger for owned memory and a separate pressure check from current usage;
do not count the same allocation as both live RSS and an additional reservation.
Read ancestor headroom as well as the leaf because sibling activity can consume a
shared ancestor's remaining capacity. Such observations cannot reserve sibling memory.

Linux distinguishes CPU bandwidth limits, memory hard limits, current memory use and
memory pressure thresholds. **SINGLE-SOURCE, accessed 2026-10-12:**
[Linux cgroup v2 interfaces](https://docs.kernel.org/admin-guide/cgroup-v2.html).
Support cgroup v1 equivalents where discoverable; test `max`, missing files, malformed
values, nested limits and restricted visibility. A shared cgroup cannot provide a
no-OOM guarantee against unrelated consumers.

**Contention.** Keep worker counts bounded when steal or throttling rises; do not
respond by adding threads. Expose granted width, active work, rejections, queue/service
time, RSS, quota throttling and pressure. Operators may lower the budget on shared vCPUs.
Recheck resource limits between requests on a bounded cadence. A reduced limit stops
new admissions, drains incompatible work and rebuilds a smaller pool without overlapping
old and new pools; increases require explicit reconfiguration. Existing non-preemptible
kernels may finish. A new automatic contention controller is deferred.

Reject three alternatives: independent per-route pools multiply compute capacity;
an environment-only thread limit cannot bound jobs or bytes; unrestricted adaptive
thread growth under contention consumes more of the resource already in shortage.

**MAY:** reduce concurrency or batch tokens to fit admitted resources. **MAY NOT:**
block a pool worker waiting for descendants' permits, release a running job's lease
on waiter cancellation, or silently fall back to unlimited work. **Verify by:** cgroup
integration tests, simultaneous chat/embedding/tokenization load, cancellation floods,
byte-boundary tests and the resource acceptance gate below.

### F4: share the design, qualify Linux aarch64 independently

Use the same packed-core and resource-domain architecture on Linux aarch64. Preserve
NEON/scalar execution until a NEON implementation passes numerical and performance
qualification on a quiet Linux ARM host. A shared CI runner can validate correctness;
it cannot establish a stable performance claim. Apple Accelerate measurements cannot
stand in for Linux NEON measurements.

Reject immediate rollout inferred from x86 speedups. Also reject a separate ARM
scheduler and budget implementation: they duplicate contracts without measured need.
Keep architecture-specific microtiles, packing thresholds and scheduling crossovers.
Qualify a cloud ARM machine and a Raspberry Pi 5 separately before claims about each;
record model, cache topology, frequency, memory and thermal conditions. Pi-specific
limits may select serial execution and smaller token batches.

No dedicated Linux aarch64 timing host, cloud machine or Raspberry Pi 5, is provisioned
for this work at the time of writing. The ARM rows of the measurement plan wait on one.
Until then Linux ARM keeps its current NEON/scalar paths, checked for correctness by the
existing aarch64 CI jobs only.

**Amendment 2 (2026-12-26): three candidates for Linux aarch64, none on by default.** The first
target is a Linux guest on an Apple M5 Pro Mac, where small encoder models (embedding,
re-ranking, classification) run inside the process that needs them. The rule above does not
change: Linux aarch64 keeps its NEON kernels by default until a quiet Linux ARM machine passes
the measurement plan. The source lands first, so that one commit can be built and measured there.

1. **Documents in parallel.** `CrossEncoderModel::score_batch_parallel` scores documents as
   independent tasks on the caller's Rayon pool. It is a separate method: `score_batch` stays
   serial, and in the same calling context both return the same bits. It makes at most as many
   tasks as the pool has threads, because each task holds its own scratch space. The batch
   method that takes a LoRA hook stays serial, since a hook may depend on the order of calls.
2. **Row and column splits.** The two splits of `matmul_bt`, so far compiled for x86_64 only,
   are compiled for Linux aarch64 as well. Their thresholds are unset there, so neither runs
   until one is measured. A split keeps every output on the kernel it has without the split, so
   no bit changes.
3. **Stock `gemm`.** The cargo feature `aarch64-gemm`, off by default, sends every product with
   more than one row to `gemm` 0.18.2 on the calling thread, as `x86-gemm` does on x86_64. Like
   `x86-gemm` it also moves decoder prefill, so enable it only where no decoder runs.

**Correction to the allocation exception in F1, for both features.** F1 admits exactly one
allocation per `gemm` call. For `gemm` 0.18.2 that count is wrong. A call makes at most one packing
buffer and one small table, which holds one byte for each 16-row panel of a cache block. A thread
also makes one buffer the size of the L2 cache, in its first product with more than 2b output
columns, and keeps it until the thread ends. Here b is the cache block: at most 128 columns, and
fewer when the L2 cache is small and k is large. The exception now admits those two per call and
that one per thread. Beyond them, only the first product of a process allocates, to read the cache
sizes. The exception is bound to 0.18.2, which the manifest pins with `=`: a new version is counted
again before the pin moves. For an m by k by n product with n output columns, the NEON and FMA
kernels of `gemm` make in each call:

| Build           | Product                              | Packing buffer | Table |
| --------------- | ------------------------------------ | -------------- | ----- |
| Default kernels | any                                  | none           | none  |
| Either feature  | m = 1, n = 1 or k at most 2          | none           | none  |
| `aarch64-gemm`  | any other                            | one            | one   |
| `x86-gemm`      | m times n at most 256                | none           | none  |
| `x86-gemm`      | larger, n above 2b and at most 2,048 | none           | one   |
| `x86-gemm`      | larger, any other n                  | one            | one   |

The rows for the default kernels and for aarch64 were counted on aarch64, with the Linux code path
built on an Apple M6. The three `x86-gemm` rows were counted on a
[hosted Linux x86_64 runner](https://github.com/ohdearquant/lattice/actions/runs/52047731584). The
counting test asserts every row and the buffer that a thread keeps, and CI runs it on Linux. On an
x86_64 CPU without FMA `gemm` runs a scalar kernel with other block sizes; there the test checks
only the limit of one buffer and one table per call.

The table has an upper bound. With m or n above 64 it holds at most 8 bytes, and the largest product
in this ADR, 512 by 384 by 1,536, takes all 8. With both at most 64 its size depends only on the L2
cache per core and on k: `l2 / (64 * min(k, 512))` bytes. That is 256 bytes for k = 32 and 512 KiB,
which `gemm` assumes on aarch64 when it cannot read the cache size; on x86_64 it assumes 256 KiB.
The test allows 16 MiB of L2 per core, `262144 / min(k, 512)` bytes, and fails above that.

F1's reversal threshold of 5% now covers all of these allocations together.

F2 forbids a parallel product below parallel sub-batches. One such case remains, on x86_64:
inside a document task, a product large enough for the row split still splits. With a hidden
width of 384 and a feed-forward width of 1,536 that starts at 200 tokens. It uses the same pool,
starts no thread and changes no bit. This amendment admits it for the explicit method until it
is measured; if it loses, the split is turned off inside a task.

These limits for the guest were fixed before any number from it existed. They hold for an
encoder with 12 layers, a hidden width of 384 and a feed-forward width of 1,536 (BGE-small),
except where a row names another one:

| Check                                           | Limit                 |
| ----------------------------------------------- | --------------------- |
| Re-rank 50 passages of 100 words, four threads  | at most 600 ms        |
| The same with 6 layers (MiniLM-L6)              | at most 300 ms        |
| Embed one text of 24 words, one thread          | at most 10 ms         |
| Order of the passages, against the NEON kernels | unchanged             |
| Any score, against the NEON kernels             | moves by at most 1e-5 |

They decide whether the path is fast enough to use in process. They do not replace the
measurement plan: a default on Linux aarch64 still needs its ABBA blocks, the drift gates and
the decoder coverage.

The candidates were chosen by a screening run that did not use Linux. The aarch64 code that
Linux runs was compiled for macOS on a shared Apple M6. The model was BGE-small with a synthetic
output head, the input 50 passages of 24, 100 and 200 words. On one thread `gemm` took 0.50 to
0.63 of the time of the NEON kernels. Four document tasks took 0.34 to 0.37 of the serial time.
No score moved by more than 3.6e-7 and no order changed. This ranks the candidates and is not a
Linux result.

**MAY:** stage x86 and ARM enablement separately. **MAY NOT:** publish a generic ARM
speedup or enable an unmeasured ARM default. **Verify by:** the same ABBA matrix on
Linux aarch64, using 1, 2, 4 and available higher thread counts, plus both drift gates.

### F5: change `Auto`; retain ADR-088's independent identity contract

All performance enablement in this ADR applies to legacy/`Auto` execution. The existing
`BertCpuKernelPolicy` is metadata only; no constructor accepts a pinned profile at the
source baseline. Naming an external crate version, or owning a new kernel, does not
implement pinned execution.
[Policy seam](https://github.com/ohdearquant/lattice/blob/61f5f25e89f5cff14b904f2cc62a4eb1377ed7f0/crates/inference/src/forward/cpu/bert_policy.rs#L71).

Proposed ADR-088 requires versioned Lattice-owned output-affecting kernels and
`CanonicalPerItemV1`: the same text must be bit-identical alone and in every admitted
batch position. Preserve that boundary. A future pinned adoption must bind kernel and
dispatch revisions, build/dependency identity, FP policy, packing/reduction order and
any output-affecting thread policy. If permitted worker counts change arithmetic, fix
that order or distinguish the profiles. Do not promise bit identity across different
ISAs. Shared scheduling may govern resources without selecting a different numeric
profile. Ambient resource discovery happens before constructing explicit prepared
budgets; it must not bypass ADR-088's no-ambient-input preparation rule.

Reject admitting dependency dispatch merely by labeling it in a descriptor; that
requires an ADR-088 amendment. Reject postponing `Auto` improvements until prepared
mode is complete. **MAY:** reuse an audited owned kernel later. **MAY NOT:** route
prepared calls through packed batching or claim the cosine drift gate proves exact
identity. **Verify by:** policy-route exclusion now; exact per-item, position,
permutation and restart goldens before any future pinned adoption.

### F6: keep precision and decoder batching separate

This decision changes f32 execution and scheduling. Defer bf16/int8 compute, quantized
weight formats and retrieval-quality tradeoffs to a separate decision with retrieval
evaluation. Defer fused Qwen/EmbeddingGemma 2 batching to a separate model-aware change.
Their individual calls still share CPU admission; any common-kernel changes they reach
remain subject to decoder/embedding numerical gates.

Reject combining precision changes with GEMM tuning because it obscures both quality
and speed attribution. Reject combining decoder batching with BERT scheduling because
the state and masking contracts differ. **MAY:** record separate future experiments.
**MAY NOT:** count their projected benefits toward this ADR's acceptance. **Verify by:**
an f32-only diff and a call-path inventory identifying all consumers of changed kernels.

## Acceptance criteria

All criteria apply before enabling the affected path by default.

1. **Numerics.** Both existing x86_64 and aarch64 embedding-drift jobs succeed against
   unchanged frozen references, with maximum per-vector `1-cos < 1e-3`. Missing models,
   missing fixtures, non-finite outputs and absent execution markers fail. Preserve the
   existing quartet, and add BGE-base plus any newly enabled model as supplemental
   coverage. Exercise serial/parallel policies, mixed lengths, batch positions and odd
   dimensions. Retain packed-versus-sequential checks of cosine at least 0.99999 and
   maximum absolute difference at most 1e-4. Do not regenerate references to pass a
   kernel change. [Gate wiring](https://github.com/ohdearquant/lattice/blob/61f5f25e89f5cff14b904f2cc62a4eb1377ed7f0/.github/workflows/e2e-parity.yml#L1474),
   [threshold](https://github.com/ohdearquant/lattice/blob/61f5f25e89f5cff14b904f2cc62a4eb1377ed7f0/crates/embed/src/drift.rs#L10).
2. **Decoder coverage.** Inventory decoder callers through changed `matmul_bt` routes.
   Run the existing greedy-token parity contract, including the first three HF tokens
   and the existing two-token long-prefill exception, on Linux for each enabled ISA.
   Require counters proving the candidate path ran on relevant prefill shapes, and
   compare complete fixed greedy traces with the parent for affected decoder fixtures.
   Preserve macOS parity. A macOS Accelerate-only pass does not validate a Linux kernel;
   a model whose CPU path never reaches it is not a substitute for one that does.
3. **Kernel contract.** Preserve overflow-first validation, oversized-scratch acceptance,
   zero-dimension behavior and output overwrite semantics. Test tails, `m=1`, short K,
   alignment, and scalar versus each reachable ISA with scale-aware error bounds.
   Any upstream adapter must review stride order and coefficient conventions explicitly.
   Require manual SIMD/raw-pointer review and the repository safety inventory update.
4. **Allocation and resources.** Zero new heap allocations within provisioned GEMM and
   parallel layer/head loops, including dependency code, except the F1 exception as
   Amendment 2 corrects it: one charged packing buffer and one small table per stock-`gemm`
   call and one charged buffer per thread, counted by test. Output/request
   setup is measured separately. No uncharged scratch growth, CPU width above the domain, deadlocks,
   permit leaks or early release on cancellation. Under the registered resource stress
   workloads, zero OOM kills and no accounted-byte overshoot. Test quota 0.5, 1, 2 and 8
   core equivalents, cpuset restrictions and mixed requests at offered concurrency
   1, 2, 4, 8 and 16. Insufficient model memory must produce a typed refusal.
5. **Compatibility.** MSRV 1.93 and the pinned development toolchain pass required tests,
   clippy, formatting, packaging and target checks on dedicated machines. Preserve
   wasm32 embedding and SIMD128 parity; Linux packed kernels and native resource discovery
   remain target-gated. Preserve macOS Accelerate dispatch and its performance. Audit the
   selected source/dependency closure, license notices and unsafe changes before release.
6. **Performance disposition.** Every implementation PR carries the repository's required
   bench-compare disposition plus paired end-to-end evidence below. Search all declared
   benchmark and timed binary targets for relevant coverage. Unrelated default benches
   cannot certify this change, and dependency/build-input changes cannot claim a runtime
   reachability waiver. Attach test and benchmark output, run conditions and raw arms.

## Measurement plan and registered kill points

These are **proposed thresholds fixed before the runs they judge**, not measured
results. Changing one requires a recorded rationale before a new run; a failed run
cannot be retroactively accepted by moving the threshold.

Run x86_64 builds and timing on the H0/H1 host class: a Fly.io Machine with 8 dedicated
AMD EPYC (Zen 4) vCPUs, 32 GiB of memory and no SMT. A Hetzner AMD host may be added as
a second x86_64 host; report each host's results separately and never pool them. Linux
aarch64 rows wait on a dedicated host (F4). Use a dedicated Apple silicon host for macOS
regression checks. Run no heavy work on a
developer laptop. Build both immutable revisions and download inputs before the quiet
window. Record CPU/ISA, topology, OS, toolchain, target flags, Cargo features, lockfile,
pool width, affinity, cgroup limits, corpus/model hashes, cache state and active policy.

For acceptance, collect at least five independent ABBA blocks for each primary cell:
`base, candidate, candidate, base`. Warm each arm identically, run identical fixed work,
and report load time separately from steady-state encoding. Show raw values and both
in-run A/A spreads, defined as `abs(x1-x2)/mean(x1,x2)`. Reject a block if either spread
exceeds 5%, mean foreign load exceeds 0.05 cores, any foreign-load sample exceeds 0.10
cores, or mean steal exceeds 1%. Sample within every arm, not only at boundaries;
require at least ten samples. Missing telemetry makes a run inconclusive. Retain all
rejected blocks with reasons. Three invalid attempts stop that cell until conditions
are corrected. The historical H1 5.9% arm remains motivation, not a pass under this bar.

Use one block-level candidate/base ratio per block, geometric aggregation, and a
95% interval resampled over blocks. For throughput, the interval's lower bound must
meet the gain threshold. For latency, its upper bound must meet the reduction
threshold. A wide interval is inconclusive and cannot enable the candidate. Do not
treat per-token samples from one run as independent host replicates.

| Experiment, in order              | Primary cells and measurements                                                                                                                                                                                                         | Promotion / kill point                                                                                                                                                                                                                                                                                |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Reproduce and profile             | Rebase the isolated swap experiment onto the source baseline; BGE-small/base, batch 1/32/128; tokenize, allocation, packing, projections, attention, norm/GELU, pooling, queue and load times separately.                              | Reorder work if another isolated lever yields a qualifying end-to-end gain exceeding the GEMM intervention by at least 5 percentage points. Without a valid current-baseline reproduction, do not publish the historical ratios as current performance.                                               |
| Stock `gemm` integration          | The 18 measured BERT shapes, plus short M 1/2/4/8/16/32/64, tails, fused QKV and attention shapes; threads 1/2/4/8. Compare `gemm` behind the internal entry with the parent, plus a pre-allocated control arm in the same ABBA block. | Require at least 2.0x geometric-mean single-thread gain over the parent on the original 18 shapes, and an allocation cost of at most 5% end to end against the pre-allocated control. Otherwise F1 reverses as its reversal threshold states.                                                         |
| BERT ingestion enablement         | Warm, cache-miss BGE-small and BGE-base, batch 32 and 128, widths 1 and 8; original synthetic corpus plus a frozen representative document corpus.                                                                                     | Each primary model/corpus at eight threads must gain at least 20% throughput; no supported primary cell may regress more than 5%. The contaminated BGE-base H1 result supplies no waiver.                                                                                                             |
| One-text latency                  | Exactly one outstanding text, lengths 8/32/64/128/256/512 where admitted, both models, widths 1/2/4/8; model resident, cache disabled.                                                                                                 | Enable multi-core latency policy only if p50 and p95 improve at least 10% at both 128 and 256 tokens versus the fast serial core; p99 and short-text p50/p95 must not regress more than 5%. Otherwise keep serial in those cells and report the latency objective still open.                         |
| Non-GEMM threading                | Isolate attention, then fused norm/activation, then their composition against the accepted fast core. Measure batch 32/128 and the latency cells separately.                                                                           | Retain a batch policy only for at least 10% complete-encode throughput gain, or a latency policy meeting the preceding latency gate. No microbenchmark-only promotion.                                                                                                                                |
| Sub-batches versus intra-op       | Same total texts/tokens, weights, CPU width and memory envelope; token-balanced serial sub-batches versus packed intra-op.                                                                                                             | Select sub-batches only for at least 10% throughput gain over intra-op, within the envelope and without more than 5% p95 regression in the matched service-load test. Otherwise keep packed intra-op.                                                                                                 |
| Owned core and AVX-512            | Only after `gemm` acceptance: an owned packed core, and AVX-512 (owned, or upstream on stable), against accepted `gemm` on the same AMD host, including long sustained runs and batch 1.                                               | Admit an owned core only if it beats `gemm` end to end or removes its allocation at no speed cost; retain AVX-512 only for at least 10% additional end-to-end throughput and at most 5% regression elsewhere.                                                                                         |
| Linux ARM qualification           | Repeat kernel, ingestion, latency and resource matrices on a quiet cloud ARM host; qualify Pi 5 separately with sustained thermal reporting.                                                                                           | Apply the same relevant gain and regression thresholds. No qualifying evidence means no new default or speed claim for that platform.                                                                                                                                                                 |
| Resource and service policy       | Finite memory envelopes at 1.05x/1.25x/2x measured resident-model charge; fractional quotas; cancellations; mixed chat/embedding; declared foreign-load stress runs.                                                                   | Zero accounting violations/OOMs/deadlocks. On quiet underloaded cells at most 5% p95 regression. At fixed successful throughput under overload, p95 must be no worse than the independently capped baseline; disclose rejected requests and completed work so refusal cannot masquerade as a speedup. |
| Footprint and protected platforms | Same clean build inputs and target profiles; stripped binary size, clean compile time, peak RSS; macOS and wasm checks.                                                                                                                | Hold for review if binary growth exceeds the larger of 10% or 2 MiB, or clean compile time grows over 20%. Any wasm correctness failure blocks; a reproducible macOS throughput/latency regression over 5% blocks default rollout.                                                                    |

The representative corpus, model revisions, raw 18-shape list, latency request counts
and service offered-load traces must be committed to the measurement manifest before
running. Use at least 1,000 measured batch-1 requests per length/cell for tail reporting.
Host-contention stress is a separate experiment with declared load, never certified as
a quiet performance run. Compare scheduling candidates within the same CPU and memory
budget. If a resource envelope cannot load a model safely, report a refusal test rather
than assigning it zero throughput in the speed comparison.

### New Linux x86_64 measurement baseline (#1952)

Legacy reproduction is unavailable. The original 18-shape list and corpus are missing.
Register the following new inputs before timing. This section changes measurement only.
It does not select a default, change the execution policy or qualify Linux aarch64.

- Freeze one main commit, lockfile, toolchain, target and build flags. Build two binaries
  there with identical settings except that the candidate enables `x86-gemm`. Record
  separate feature lists and binary hashes. Use the pinned BGE-small and BGE-base
  English v1.5 revisions, recording weight and vocabulary hashes. Verify the model,
  CLS pooling, active kernel and thread count in each arm.
- Freeze 1,024 synthetic texts with 55,693 content tokens and lengths spanning 1 to
  256 before CLS and SEP. Separately freeze 1,024 representative technical passages
  from redistributable Lattice documentation. Commit the document revision, ordered
  paths, extraction and generator code and hashes, input hashes and order. Report
  actual processed tokens including special tokens, truncation and padding separately.
- The 18 projection shapes use `(M, K, N)`, with rows M in 16, 128 and 512. For
  each hidden width H in 384 and 768 use `(K, N)` in `(H, H)`, `(H, 4H)` and
  `(4H, H)`. Report fused QKV and tail shapes separately.
- Use the measurement host, AMD Ryzen 7 PRO 8700GE (Zen 4), 8 physical cores,
  16 threads and 61 GiB of memory. This host supports AVX2, FMA and AVX-512
  (F, BW, DQ, VL, VNNI, BF16 and VBMI). Pin width 8 to eight distinct physical
  cores. Record the affinity, whether SMT siblings were idle and the actual
  kernel path (AVX-512 or AVX2) in each arm. Results apply to this CPU class
  and do not transfer to an AVX2-only host.
- Cross both models, both corpora, batches 1, 32 and 128 and widths 1 and 8.
  The 24 primary cells use the ABBA order, sampling, rejection, stopping and interval
  rules above. Use identical warm-up and work with resident models, empty or disabled
  result caches and verified forward counts.
  Report load separately. Preserve all arm data, rejected attempts and run conditions.
- Assign the 24 cells to exclusive holds on the measurement host by whole cell.
  Start each hold within 03:55–05:00 UTC. Each lasts at most 60 minutes and
  never renews. Run both arms of every ABBA block of a cell within one hold.
  Expiry ends the gate as `UNMEASURED`. Report an interrupted cell as
  unmeasured and rerun the whole cell in a later hold. Never combine parts of
  a cell from different holds.
- Profile one additional arm per cell for tokenization, allocation, packing,
  projections, attention, normalization and GELU, pooling, queueing and load.
  Keep instrumented runs out of the primary estimates. Report the five-percentage-point
  reorder decision above. An isolated phase share alone cannot establish an
  end-to-end win. Record an inconclusive decision if the comparison is missing.

## Consequences

The recorded evidence supports improving GEMM first for bulk BERT work. The quickest
measured substitution ships first, under an allocation exception that is bounded,
envelope-charged and guarded by an allocation-count test. Owning a kernel waits until it
can beat that substitution. Neither choice makes the path suitable for prepared identity
by itself.

Parallel work becomes a measured choice with a memory charge. A throughput win can ship
while the one-text latency objective remains open; the release must say which improved.
Shared resource limits bound admitted work but cannot create guaranteed CPU time on
shared vCPUs or eliminate races with unrelated consumers of a cgroup.

## Ordered follow-up issues

1. **Publish reproducible Linux CPU baseline and operator profile**: freeze artifacts,
   feature flags, shape/corpus manifests and ABBA thresholds; verify the isolated swap.
2. **Add shared CPU execution and memory admission domain**: unify tokenization, CPU
   chat and embeddings, including cancellation-safe leases and cgroup discovery.
3. **Integrate stock `gemm` behind an internal workspace entry on Linux x86_64**: preserve
   the public boundary, scalar oracle and small-M fallback; add the allocation-count and
   envelope-charge tests; audit the dependency closure and license notices.
4. **Qualify packed GEMM on BERT single and batch paths**: pass drift, affected decoder
   parity, wasm/macOS protection and end-to-end ingestion gates before default dispatch.
5. **Reduce one-text BERT latency with measured intra-op policy**: qualify short-M GEMM
   widths and bounded head parallelism on the actual single-sequence entry point.
6. **Parallelize remaining packed BERT phases within the budget**: test attention and
   fused row operations, then compare serial sub-batches under the same resource cap.
7. **Qualify packed NEON on Linux cloud ARM and Pi 5**: produce separate correctness,
   throughput, latency, memory and sustained thermal evidence before each rollout.
8. **Evaluate an owned packed f32 core and AVX-512**: proceed only after `gemm` acceptance;
   admit an owned core only if it beats `gemm` end to end or removes its allocation at no
   speed cost, and AVX-512 only if the incremental threshold is met.
9. **Bind future pinned CPU kernels to ADR-088 identities**: keep canonical per-item
   execution and require exact invariance before prepared adoption.
10. **Evaluate reduced-precision embedding compute separately**: require retrieval
    quality evidence and a new precision decision.
11. **Design model-aware decoder embedding batching separately**: address per-text
    Qwen/EmbeddingGemma 2 execution without folding projected gains into this work.

## What acceptance commits to

Accepting this ADR accepts the F1 allocation exception for stock `gemm` with its falsifier,
the F1 reversal threshold and the proposed measurement thresholds, including the 20% memory
reserve. An owned packed core is the deferred alternative; it is admitted only by beating
`gemm` end to end or removing its allocation at no speed cost.

This draft does not accept ADR-070 or ADR-088, weaken their existing gates, certify
SIMD correctness, or record completed implementation work. ADR-081 supplies a model for
measurement-based priority, not transferable Metal performance results. ADR-099 was
unallocated in `docs/adr/` at the source baseline; recheck numbering when integrating.
