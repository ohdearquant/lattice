# ADR-073: KV-Cache Quantization Priority (Metal)

**Status**: Proposed
**Date**: 2026-07-09
**Crate**: lattice-inference

> **Evidence** from #238 covers an f16 KV experiment at short context. #514 used state
> counters and analytical weight and KV terms to estimate per-step byte shares. The
> int8/int4 Metal work still needs quality and throughput evidence on the target workloads.

## Context

A KV cache stores per-token key/value projections so decode attends over the prefix without
recomputing it. KV-bit-width is, in the general dense-transformer literature, a decode-bandwidth and
memory-capacity lever. This ADR ranks the **open KV-quant levers** — f16 default-flip (#154), f16
for the paged cache (#148), and the int8/int4 family (#118 umbrella, #120 fused kernel, #122
pre-RoPE K, #123 int4 rotation) — against what this engine has actually shipped and measured, and
records which questions genuinely need an experiment so effort is not spent speculatively.

Three distinctions guide the proposal.

1. **Cache implementation.** Metal serving allocates separate K and V buffers per full-attention
   layer. `MetalKvCache` uses f32 by default and supports opt-in f16. CPU `FlatKVCache` and
   paged storage have separate formats and consumers (KV6, KV7).
2. **Capacity.** Halving element width halves the flat KV payload. It leaves GDN state and
   other session buffers unchanged. The size depends on the allocated context (KV9).
3. **Throughput.** #238 found similar decode rates with f16 and f32 KV at 1K on Qwen3.5-0.8B.
   The share of bytes read during decode depends on the occupied context and weight format.
   [#514](https://github.com/ohdearquant/lattice/pull/514) reports the state share for Q4 and f16 weights.

## Measured / source-verified reality (this engine)

Source links pin the checks to `f8a0fa90`. KV3 records a hardware result.
The capacity table and the #514 traffic shares are calculations.

| #    | Finding                                                                                                                                                                                                           | How known              | Pointer                                                                                                                                                                       |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| KV1  | **Metal sessions use `MetalKvCache`.** Each full-attention layer has separate flat K and V buffers with `max_cache_len * kv_dim` elements each.                                                                   | source                 | [allocation](https://github.com/ohdearquant/lattice/blob/f8a0fa909475438684f4fe18ebf0f27e7a22ae28/crates/models/qwen35/src/forward/metal_qwen35/inner/buffers.rs#L511-L541)   |
| KV2  | **Metal KV defaults to f32.** Setting `LATTICE_KV_F16` to `1` or `true` selects f16 on session creation.                                                                                                          | source                 | [session setup](https://github.com/ohdearquant/lattice/blob/f8a0fa909475438684f4fe18ebf0f27e7a22ae28/crates/models/qwen35/src/forward/metal_qwen35/inner/engine.rs#L685-L691) |
| KV3  | **Qwen3.5-0.8B on Metal.** #238 reports greedy parity on three prompts, PPL 4.3365 in both formats and decode at 71.6 tok/s (f32) and 72.8 tok/s (f16) at 1K. The authors considered the difference within noise. | reported measurement   | [#238](https://github.com/ohdearquant/lattice/pull/238)                                                                                                                       |
| KV4  | **Tiny fixture.** The #558 check requires execution of all four f16 KV paths for batch write, prefill attention, decode copy and decode attention.                                                                | test scope             | [#558](https://github.com/ohdearquant/lattice/pull/558)                                                                                                                       |
| KV5  | **#252 closed following #558's capability test.** Dispatch coverage alone leaves greedy-token parity between f32 and f16 to verify before changing the default.                                                   | issue and PR scope     | [closure](https://github.com/ohdearquant/lattice/issues/252#issuecomment-4959808321)                                                                                          |
| KV6  | **CPU flat cache.** `FlatKVCache` stores K and V as f16.                                                                                                                                                          | source                 | [flat storage](https://github.com/ohdearquant/lattice/blob/f8a0fa909475438684f4fe18ebf0f27e7a22ae28/crates/compute/src/kv_cache/flat.rs#L74-L80)                              |
| KV7  | **Paged storage supports F32 and Q8.** Q8 uses an f32 scale per token vector. Metal sessions use the allocation in KV1.                                                                                           | source                 | [CacheType](https://github.com/ohdearquant/lattice/blob/f8a0fa909475438684f4fe18ebf0f27e7a22ae28/crates/compute/src/kv_cache/paged.rs#L28-L40)                                |
| KV8  | **Cross-turn prefix reuse.** `KvPrefixHandle` records the cache dimensions and `kv_f16` flag. The Metal state owns the buffers.                                                                                   | source                 | [handle](https://github.com/ohdearquant/lattice/blob/f8a0fa909475438684f4fe18ebf0f27e7a22ae28/crates/compute/src/kv_cache/cross_turn.rs#L55-L77)                              |
| KV9  | **Bytes per cached token.** Multiply the full-attention layer count by two, the KV width and bytes per element. For 0.8B f16 this gives 6 × 2 × 512 × 2 or 12,288 bytes.                                          | source and calculation | [formula](https://github.com/ohdearquant/lattice/blob/f8a0fa909475438684f4fe18ebf0f27e7a22ae28/crates/arch/src/qwen35_config.rs#L2295-L2350)                                  |
| KV10 | **Presets.** Both use head dimension 256. Qwen3.5-0.8B uses 6 full-attention layers out of 24 and 2 KV heads. Qwen3.6-27B uses 16 out of 64 and 4 KV heads.                                                       | source                 | [Qwen presets](https://github.com/ohdearquant/lattice/blob/f8a0fa909475438684f4fe18ebf0f27e7a22ae28/crates/arch/src/qwen35_config.rs#L1227-L1374)                             |
| KV11 | **Metal KV allocates f32 or f16.** The Q8 cache in KV7 is a separate implementation.                                                                                                                              | source                 | KV1, KV2 and KV7                                                                                                                                                              |
| KV12 | **Long-context quality.** Include retrieval by depth at the served lengths alongside PPL. Record truncation and the context limit.                                                                                | proposed test          | See [#618](https://github.com/ohdearquant/lattice/issues/618)                                                                                                                 |

**Raw K and V payloads.** Multiply the allocated context by
[full layers × 2 × KV heads × head dimension × bytes per element](https://github.com/ohdearquant/lattice/blob/f8a0fa909475438684f4fe18ebf0f27e7a22ae28/crates/arch/src/qwen35_config.rs#L2295-L2350).
These estimates exclude scales, metadata, allocator overhead and the rest of the session.
The one-byte column assumes both K and V use one byte. The K-only experiment below keeps V
at its original width. At 32,768 tokens on 27B, one-byte K with f16 V needs 1.5 GiB before scales.

| Preset | Tokens |     f32 |     f16 | One byte |
| ------ | -----: | ------: | ------: | -------: |
| 0.8B   |  4,096 |  96 MiB |  48 MiB |   24 MiB |
| 0.8B   | 32,768 | 768 MiB | 384 MiB |  192 MiB |
| 27B    |  4,096 | 512 MiB | 256 MiB |  128 MiB |
| 27B    | 32,768 |   4 GiB |   2 GiB |    1 GiB |

## Prior / unvalidated on our hardware

Folded from an external survey as **data**. The packet was
written **without repository access** (its own MANIFEST §0), so its `patch.diff` is approximate and
its arithmetic assumes shapes this engine does not have.

- **KV share varies with context and weight format.** The survey's 16% assumption needs a
  workload. For an estimate, assume two-byte K and V (12,288 bytes per cached token,
  KV9). Multiply the rounded state share in ADR-071 S7 by the ratio of KV bytes read
  to 40,402,944 state bytes moved per step. At 8,192 tokens the KV term is 100,663,296 bytes.
  That gives about 16% of modeled traffic with Q4 weights and 6.1% with f16 weights.
  At 512 tokens the estimates are 1.2% and 0.41%. Only the state term used live counters.
  Neither #514 nor the short-context timing in KV3 establishes an 8K throughput gain.
- **f16 KV first.** The survey ranks it highly. KV3 covers short prompts and KV5
  identifies the missing test for this engine.
- **int8 before int4; int4 non-default** — survey CONFIRMED-BY-ANALYSIS; but the underlying quality
  numbers are rated **Low/Medium-low Qwen-transfer confidence by the survey itself** — no method in
  its 14-method table is High-confidence for Qwen3.5/3.6-hybrid transfer.
- **Pre-RoPE K storage helps per-channel K quant** (#122) — survey confirms it generically for
  RoPE-GQA but explicitly **NEEDS-EXPERIMENT for Qwen-family magnitude**. K is stored post-RoPE today.
- **int4 KV needs rotation** (#123) — cites Qwen2.5-7B unrotated int4 KV at +638 PPL (unusable);
  reuses the shipped QuaRot Hadamard machinery (ADR-072 W6). Deep in the ladder, not a first target.
- **FP8-KV not first on Metal** (the kernels in use compute in 16-bit or 32-bit floats; the matrix
  hardware of M5 and later GPUs is not measured) and **GDN state must not share the KV quant track** —
  both match this engine's constraints and ADR-071's separate GDN-state track.

## Decision

The f16 decision uses the evidence in KV3. Require a separate quality and throughput experiment
before ranking lower-precision Metal formats.

1. **P1 — f16 KV default proposal (#154).** Keep f16 opt-in until the first N greedy tokens
   match f32 (KV5) and the [#154 gates](https://github.com/ohdearquant/lattice/issues/154) pass. These require at least
   160 tok/s in `bench_decode_ab`, a PPL delta ≤0.05 in `ppl_metal` and a reduction confirmed
   by allocation tracking or frame capture. KV3 alone cannot clear these gates. Include
   `make bench-compare` and recheck memory-fit estimates. Preserve `LATTICE_KV_F16=0` as an
   opt-out if the default changes.
2. **P-low — f16 for `PagedKVCache` (#148).** Revisit when a continuous-batching consumer needs
   this format. Verify parity on that consumer separately.
3. **P2 — int8/int4 KV (#118, #120, #122, #123).** Establish quality and long-context decode
   cost before committing to kernel work.

   **Minimal experiment (the P2 gate).** Quantize **K only, int8, full-attention layers only**
   (6 or 16 layers per KV10). Leave V and GDN state unchanged. For the CPU quality test,
   quantize K to symmetric int8 with one scale per layer, KV head and channel. Dequantize
   to f32 before attention. Defer rotation (#123) and kernel fusion (#120). Use
   `ppl_metal` or `eval_perplexity` to compare both variants on the same corpus. Once the
   budget is validated, follow the `ppl_gate_v1/golden.json` pattern in ADR-072 W5.

   Use the actual 0.8B and 27B presets for the int8-K PPL comparison. The suggested ≤0.02
   budget needs validation on these models. For a fused kernel (#120), first measure whether
   KV reaches a double-digit share of per-token traffic at a realistic served length, including
   at least one long context such as 8K or 16K. Record the cache dtype, weight format and
   occupied length. The #491 calculation identifies useful cases to test.

**Ordering rationale.** The capacity calculation justifies a quality experiment.
The throughput case still needs long-context measurements under the GPU lock.

**Deferred — int4 KV + WHT rotation (#123), V-side and fused-kernel work (#120), pre-RoPE K
restructure (#122).** All behind the P2 int8-K experiment proving int8-K moves something worth the
complexity. int4 without rotation is unusable (+638 PPL literature); rotation reuses ADR-072 W6
machinery but only earns its place after int8-K is validated.

**Not a KV-quant lever — noted to prevent conflation.** #173 (fused 2Q-per-KV decode kernel + paged
head-major layout) is a dispatch-occupancy lever; #185/#126 (prefill O(n²), FA2) is compute-bound and
KV-quant does not address it (ADR-062). These stay out of this ADR's scope.

## Consequences

- **Positive.** A small CPU experiment can test int8-K quality before Metal kernel work.
- **Cost.** Verify f16 greedy parity and memory-fit estimates for P1. P2 requires quality
  and long-context traffic measurements.
- **Risk.** If live measurements show KV stays below 1% of traffic even at long context,
  close the throughput case for #120/#122/#123 on those models. The capacity case can
  still be evaluated separately. (Amendment 1: the share does not stay below 1%, so this branch
  does not apply to the 0.8B model.)

## Follow-ups

- #154 → **P1**. Verify parity beyond #558 and remeasure the proposed default under the GPU lock.
- #148 (f16 PagedKVCache) → **P-low**, roadmap-gated on the continuous-batching engine being wired.
- [#491](https://github.com/ohdearquant/lattice/issues/491) → **closed**. Use the #514 estimates to choose cases for live measurement.
- #118 / #120 / #122 / #123 → **P2**. Require the int8-K CPU experiment and long-context evidence before kernel work.
- #618 and KV12 → establish long-context quality alongside PPL.
- ADR-062 (metal FA2 prefill, KvFormat sketch) → its Phase-4/5 `KvFormat` design is the never-implemented origin of this family; this ADR supersedes its KV-quant sequencing at the priority level.

## Amendment 1 (2026-12-26): the KV share of decode bandwidth, corrected

**What was wrong.** Earlier text of this record put KV reads below 1% of the per-token weight reads
at 1k context and called the survey's 16% refuted. That share was an estimate in PR #238, not a
measurement, and it assumed about 6 MB of KV per step at 1,000 cached tokens. The tested KV9 formula
gives 24,576 bytes per cached token for the 0.8B model in f32, so a step over 1,000 cached tokens
reads 24.6 MB. The measured part of KV3 stands: f16 and f32 decode at the same rate at 1k context.

**Corrected share, derived.** A Q4 step of the 0.8B model reads about 471 MB of weights: 312 MB in
the layers and 159 MB in the tied output head. Q4 stores 32 weights in 20 bytes (16 bytes of codes, a
2-byte scale and a 2-byte bias), which is 5 bits per weight:

- Output head: 248,320 x 1,024 weights, 158.9 MB.
- MLP, 24 layers: three matrices of 3,584 x 1,024 each, 165.2 MB.
- GatedDeltaNet, 18 layers: 10,240 x 1,024 in all (query, key and value 6,144 rows, gate 2,048,
  output 2,048), 118.0 MB.
- Attention, 6 layers: 7,168 x 1,024 in all (query with its gate 4,096 rows, key 512, value 512,
  output 2,048), 27.5 MB.
- Norms, convolutions and small projections: 1.4 MB.

| Cached tokens | KV read per step, f32 | KV read per step, f16 | f32 KV / Q4 weights |
| ------------- | --------------------- | --------------------- | ------------------- |
| 1,000         | 24.6 MB               | 12.3 MB               | 5%                  |
| 10,000        | 245.8 MB              | 122.9 MB              | 52%                 |
| 32,768        | 805.3 MB              | 402.7 MB              | 171%                |

The share is smaller on larger models. The 27B shape reads 131,072 bytes per cached token in f32
against roughly 17 GB of Q4 weights, so about 8% at 10,000 tokens and 25% at 32,768.

At 8,192 cached tokens the f32 KV of the 0.8B model is 201 MB, about 30% of the weight
and KV bytes a Q4 step reads (201 of 672 MB). The survey's 16% at 8K is therefore not refuted by this
engine. Only its reason, a generic dense shape, does not fit.

**Measured.** Apple M4, commit `b16bf2ee1fe2`, `bench_decode_partition_sweep` with 128-token
partitions: the decode attention of the six full-attention layers of the 0.8B shape on synthetic K/V,
three rounds per layout in ABBA order, median of the per-round medians. The rest of the decode step is
not in these times.

| Cached tokens | f32       | f16      | f16 / f32 |
| ------------- | --------- | -------- | --------- |
| 1,000         | 0.402 ms  | 0.352 ms | 0.876     |
| 10,000        | 3.316 ms  | 2.078 ms | 0.627     |
| 32,768        | 10.664 ms | 6.720 ms | 0.630     |

**What changes.**

- KV width is neutral for a whole step at 1k because the share is 5% there, not because the share
  stays small. At 10,000 cached tokens KV reads are about half of the weight reads.
- P1 (f16 by default) shortens decode attention at long context as well as halving KV memory. The
  rate of a whole decode step at long context is not measured here. The rank of P1 does not change.
- The bandwidth question behind P2 (#491) is answered for the 0.8B model: in f32, KV passes a tenth of
  the weight reads at about 1,900 cached tokens. The branch that closes the int8 and int4 kernels when
  the share stays under 1% at long context does not apply.
- The int8-K quality experiment is still required before any int8 or int4 kernel work. Nothing here
  measures quality below f16.
