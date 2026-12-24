# ADR-071: GDN Recurrent State as a First-Class Serveable Object — Priority and Scope

**Status**: Proposed
**Date**: 2026-07-08
**Crate**: lattice-inference

> **Evidence basis**: The Decision below is grounded in this engine's own source and
> measured results (the **Measured / source-verified reality** table) — the GDN state
> machinery is already substantially shipped, so this ADR ranks what is left rather than
> proposing a greenfield subsystem. A parallel external prior-art survey (Q-Mamba state
> quantization, recurrent-state roofline arithmetic, snapshot/branch precision analysis) has
> landed and is folded as the **[prior, unvalidated on our hardware]** section. The survey's
> roofline bound on state-compression speedup is a general inequality this ADR adopts; its
> _fraction estimate_ (f = 2.5–7.8%) comes from that survey. S7 records the separate
> calculation from this engine's counters and model geometry.

## Context

Gated-DeltaNet (GDN) layers carry a **recurrent state** (a per-layer causal-conv cache plus an
S-matrix) that, unlike the KV cache, is a fixed-size function of model config rather than of
sequence position. That state is the object a serving stack must observe, snapshot, persist,
quantize, and roll back to support cross-turn caching, agentic branch/rollback, and failure
detection. Issue #481 introduces a first-class typed Metal owner; a family of child
issues (#462, #486, #491, and the compression proposals) hangs off it.

The priority order reflects the shipped prefix cache, state counters and typed Metal state.
S7 models recurrent state traffic. Snapshot capacity is a separate question.

Target is Metal-only (no CUDA), f32/f16 compute, unified memory. Any numerics change (state
quantization, chunk-scan rewrite) is gated by greedy-token agreement plus a PPL delta budget
(≤0.3 conservative, ≤1.0 aggressive), and any snapshot/restore path is gated by bit-identical
restored logits at a deterministic boundary, enforced by an explicit parity test rather than a
prose claim.

## Measured / source-verified reality (this engine)

Each row is tagged by how it is known: **runtime-measured** (an A/B or bench on this hardware),
**unit-test-pinned** (a value asserted by a committed test), or **source-read** (a structural
fact read from merged code on `origin/main`), with its most durable public pointer. Internal
profiling with no merged artifact says so.

| #   | Finding                                                                                                                                                                                                                                                                                                        | How known                              | Pointer                                                                                                                                                                                        |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| S1  | GDN state = **20,201,472 bytes (19.27 MiB)** active for Qwen3.5-0.8B (18 GDN layers × per-layer 1,122,304 B = conv 73,728 B + S-matrix 1,048,576 B). Fixed function of config.                                                                                                                                 | unit-test-pinned                       | `metal_qwen35.rs:28190`; shape formula `:27938-27962`                                                                                                                                          |
| S2  | Per **decode step**, logical state traffic = **40,402,944 B (read+write, 20.2 MB each)** and is **context-invariant** — fixed by config, does not grow with context (unlike KV bytes/token).                                                                                                                   | unit-test-pinned + source-documented   | `metal_qwen35.rs:28190-28191`; `examples/bench_gdn_state.rs:9-15`                                                                                                                              |
| S3  | **Cross-turn GDN checkpoint replay is SHIPPED**: `ReplayFromCheckpoint` fully implemented via a `MetalGdnCheckpoint` ring (`CROSS_TURN_GDN_CHECKPOINT_CAP=3`), used by the CLI chat path.                                                                                                                      | source-verified (merged)               | issue #590 / PR #635, commit `53a726b14` (on `main` 2026-07-04); `chat_metal.rs:426,:995` (call sites), `:488-496` (stats)                                                                     |
| S4  | Both serving binaries support cross-turn prefix caching (#662, #666). #462 is closed. On a tiny Metal fixture, a test compares checkpoint replay with full re-prefill after editing an earlier turn.                                                                                                           | source and test assertions             | [replay test](https://github.com/ohdearquant/lattice/blob/f8a0fa909475438684f4fe18ebf0f27e7a22ae28/crates/models/qwen35/src/forward/metal_qwen35/inner/tests/cross_turn_kv_cache.rs#L247-L367) |
| S5  | GPU state is a **first-class typed owner** — `MetalGdnState` pairs each layer's conv-history and recurrent-matrix buffers and carries architectural, active, allocated, shape, and precision metadata.                                                                                                         | source-read                            | #481; `metal_qwen35/inner/gdn_state.rs`                                                                                                                                                        |
| S6  | **State-traffic observability is partially built** behind the `gdn-state-counters` feature: `GdnStateTrafficShape/Bucket/Report/Counters`, with the counter helpers **wired on the production decode path**, and `examples/bench_gdn_state.rs` documented as "the #491 bandwidth-share decision gate" harness. | source-verified                        | `Cargo.toml:36,188`; `metal_qwen35.rs:3579,3586` (helpers), `:5401,:5873,:5951` (decode-path attribution); `examples/bench_gdn_state.rs:9-15,196-203`                                          |
| S7  | **#491 completed.** On Qwen3.5-0.8B, state traffic accounted for 7.81%, 7.53% and 6.60% with Q4 weights and 2.61%, 2.57% and 2.46% with f16 weights at modeled lengths 512, 2,048 and 8,192.                                                                                                                   | counters + byte model                  | [#514](https://github.com/ohdearquant/lattice/pull/514)                                                                                                                                        |
| S8  | C32 chunked-scan = five scan-algebra MSL stages (materialize / solve / residual-output / state-update / norm-silu) **plus a separate `gdn_chunk_conv_buf_update_c32` conv-buffer-update dispatch** (six kernels), `GDN_CHUNK_SIZE=32`; already meets ≥5×@4K and is structurally ~5× capped.                    | source-read                            | `metal_qwen35.rs:902` (chunk size), `:1205-1210` (C32 pipelines)                                                                                                                               |
| S9  | **Naive tile-growth on the GDN chunk scan regresses**: the tiled-B64 chunk-scan variant measured **−24%** prefill. Tile-growth is the wrong direction for this kernel.                                                                                                                                         | runtime-measured (2026-07-08)          | #175 (result recorded there)                                                                                                                                                                   |
| S10 | In decode, GDN is the **cheapest mixer** (~336 µs/layer); the decode lever is GEMV/MLP weight-bandwidth, and latency is linear in context. Corroborates that fixed-size state traffic is a small decode fraction.                                                                                              | internal profiling, no merged artifact | prior decode profiling; #514 records the byte model                                                                                                                                            |

## Prior / unvalidated on our hardware

The survey provides an independent estimate. The engine-specific calculation is in S7.

- **First-class exact state object + observability layer** — CONFIRMED-BY-ANALYSIS as
  prerequisites for quantization, routing, branch/rollback, and failure detection. _This repo
  already contains both in partial form (S5 buffers, S6 counters); the survey confirms the
  direction, not a greenfield build._
- **State compression for single-request decode SPEED** — REFUTED by roofline. With state
  fraction f and compression ratio r, the optimistic upper bound is
  `speedup ≤ 1 / (1 − f + f/r)`, ignoring dequant/kernel/sync overhead. At f = 10% and a perfect
  r = 4, that is ≤ **8.11%**. In the six S7 cells, substituting the published shares bounds
  the modeled gains to approximately 1.88–6.22%. State traffic is fixed while the KV term
  grows with context.
- **Snapshot-only int8 for STORAGE / branch artifacts** — NEEDS-EXPERIMENT. The resident-memory
  arithmetic (`bytes = B_layer · L_gdn · C · (1 + S) · q`) makes int8/int4 material only at high
  concurrency, many retained branches, or persisted snapshots — an admission-control / storage-tier
  question, distinct from decode speed. GDN quantization drift across turns is unmeasured. Kill:
  PPL delta > 0.3 or top-1 disagreement after restore, controlling for FP non-associativity.
- **Online int8/int4/fp8 resident state**, **state-as-GQA-router**, **observer-derived
  confidence** — NEEDS-EXPERIMENT, no direct prior art; each carries a falsifiable kill condition
  (recurrent error compounding; Recall@16 < 0.80 or NDCG@16 not beating locality baselines; not
  beating logit entropy/margin).
- **Low-rank / sketch state compression** — REFUTED first round: no prior art, no decode-bandwidth
  need for the 19.27 MiB state in S1. Revisit only if state bytes become an admission-control bottleneck.
- **gdnchunk B=128 (dense chunkwise algebra)** — algebra CONFIRMED (NumPy reference matches the
  serial scan to < 1e-5 at B=64 and B=128); Metal `simdgroup_matrix` speedup NEEDS-EXPERIMENT.
  B=128 needs ~448 KiB of live scratch → **device scratch, not threadgroup**, plus small
  `simdgroup_matrix` tiles. S9 already shows naive tiling loses; this is the one untried variant.

## Decision

Cross-turn caching (S3, S4) and a typed state owner are in place. The remaining priority is
the observability lifecycle.

1. **P1 — Completed in #514.** The M2 Max state counters reported 40,402,944 bytes per
   step across the sampled decode positions, consistent with one read and one write
   of the 20,201,472-byte state (S1, S2). S7 uses analytical weight and KV terms.
   The shares describe modeled bytes per step. They cannot establish peak process memory
   or a measured speedup. All six shares fall below 10%, so single-request decode on this
   target does not justify state compression. Use capacity estimates to select cases for
   #501, which also needs measured throughput and quality.
2. **P2 — SHIPPED: promote the GPU state to a first-class typed object (#481 core).**
   `MetalGdnState` replaces the index-disciplined parallel `Vec<Buffer>` (S5), pairing each
   layer's buffers and carrying architectural, active, allocated, shape, and precision metadata.
   This is the confirmed prerequisite for observability lifecycle, precision experiments,
   snapshot APIs, and correctness checks.
3. **P3 — Define observability modes for the state object (#485).** The existing counters
   (S6) are a starting point. Off must compile away. Canary must work without reading the
   complete state back to the CPU on every token. Reserve full inspection for Debug. Reject
   designs that fail either condition before using the observer for precision or routing.

**Restore evidence.** The test in S4 checks the replay mode, token IDs, text and stop
reason. It returns early when Metal is unavailable. Matching output tokens alone cannot
establish bit-identical logits at a restore boundary. Require the bit-exact restore test
in Consequences for snapshot work. The CPU renderer cleanup (#668) landed in #975.

**Deferred experiments.** P1 and P2 are complete. Evaluate snapshot-only int8 against
storage and branch capacity, including the restore tests above. State routing and confidence
estimates need independent evidence. Snapshot/branch/rollback (#486) still requires KV
page-table integration.

**Closed by arithmetic (do not allocate kernel work):** state compression for **decode speed**
(roofline, robust across f); **low-rank/sketch** state compression.

**Closed by measurement:** **naive tile-growth on the GDN chunk scan** (S9, #175 tiled-B64 −24%).
The B=128 device-scratch + `simdgroup_matrix` variant is the _sole_ untried chunk-scan sub-lever,
and it is **low priority**: decode profiling (S10) makes GDN the cheapest mixer, so the chunk scan
is a prefill-only concern already meeting ≥5×@4K (S8). Revisit only if prefill attention becomes
the top prefill lever (tied to ADR-081's deferred FA2 track).

## Consequences

- **Positive.** Cross-turn serving (#662/#666), checkpoint replay (#635) and the counters
  support the S7 decision.
  The typed object (P2) now unlocks the rest of the #481 family behind one ownership boundary, and
  the observability contract (P3) is a formalization of code that already runs.
- **Cost.** P2 touched Metal-adjacent buffer allocation and checkpoint-blit sites. Bit-exact
  restore must stay preserved and **guarded by an explicit parity
  test** — for the already-shipped serve path (the serve residual above) and for any new
  snapshot/restore surface P2 exposes (kill: restored logits not bit-identical at a deterministic
  boundary under identical kernels/accumulation order).
- **Risk.** Different shapes or batch sizes can change the share. Recalculate the denominator
  and check live counters on the target workload before generalizing S7.

## Follow-ups

- [#491](https://github.com/ohdearquant/lattice/issues/491) → **P1 complete** (S7). Preserve the distinction between state bytes held and bytes moved per step.
- #481 (first-class serveable state object, tracking) → **P2 delivered** by `MetalGdnState`;
  cross-turn sub-items are also delivered (GDN replay #590/#635; serve wiring #662/#666).
- [#462](https://github.com/ohdearquant/lattice/issues/462) is closed. See S4 for the scope of replay coverage.
- #486 (agentic snapshot/branch/rollback) → deferred feature on the P2 object.
- #175 (GDN chunk tiling) → closed-by-measurement (S9); the B=128 device-scratch variant is the
  sole untried sub-lever, low priority, gated on the prefill-attention track.
