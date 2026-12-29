# Benchmarks

Lattice uses [Criterion](https://github.com/bheisler/criterion.rs) for micro-benchmarks and
standalone example binaries for end-to-end profiling. Results depend on hardware, model, batch size
and sequence length, so run the benchmarks on your target machine. Recorded
results on this page name the machine they came from.

## Running the Benchmarks

### Regression gate modes

Target classification and enforcement are separate:

| Command                                                              | Comparison                                                                | Target classification                                                                                                          | Enforcement                                                                                                     |
| -------------------------------------------------------------------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------- |
| `make bench-compare`                                                 | `origin/main` against `HEAD`, quick-resolution ABBA                       | Targets listed in `scripts/lib/bench-quick-informational-targets.txt` are informational; every other measured target is gating | Report-only                                                                                                     |
| `scripts/bench-compare.sh --full --fail-on-regression <base> <head>` | Two explicit refs, full-resolution ABBA                                   | Every measured target is gating; the quick informational manifest is ignored                                                   | Propagates the aggregate gate status                                                                            |
| `make bench-gate`                                                    | The current checkout against the `perf-baselines` branch, full resolution | Every measured result is gating; the quick informational manifest is ignored                                                   | Exits `1` for a missing baseline or regression, `2` when the gate cannot judge, and `0` only for a genuine pass |

Informational classification does not skip measurement or remove results from the report. It
excludes that target from the regression verdict. Two policies demote: the quick manifest above,
and the target/feature calibration allowlist in `scripts/lib/bench-compare-impl.sh`, which applies
at both resolutions — so the middle row's "every measured target is gating" holds for the default
target and feature pairs, not for a custom `BENCHES_*` target or a changed `CARGO_FEATURES_*` set.
Demotion is target-wide, so a demoted target's gated set is empty and that arm has no verdict to
render: it exits `3` with its rows printed beside the refusal, and never reports a pass. A run
keeps its aggregate verdict from the arms that did gate; when no arm gated, the run says so and
refuses, because a report whose every row was excluded is a coverage statement, not a safety one.
`scripts/bench-compare.sh` is
report-only in either resolution unless `--fail-on-regression` is supplied. Report-only changes
exit handling, not evidence collection: both paths run `base₁ → head₁ → head₂ → base₂`.

At multi-target aggregation, input error `2` outranks confirmed regression `1`, which outranks
not-measurable `3`. Exit `3` covers valid ambient samples below the idle floor, an AB/BA order
bound above the 7% fail margin, and a gated set left empty by target policy; every enforcing
consumer treats it as failure. The gate script
allows first-run exit `0` only without `--require-measurements`; `make bench-gate` always
passes it and never creates a baseline. `make bench-ci` saves one locally, and `bench-update.yml`
updates `perf-baselines` on `main`. This closes the exact fail-open: expecting a green first run
makes legitimate exit `2` look like tooling breakage—a lane can then go green having measured nothing.

### Embedding SIMD operations (no model download required)

```sh
cargo bench -p lattice-embed
```

Runs the benchmarks in `crates/embed/benches/`:

- `embeddings.rs` — cosine similarity, euclidean distance, L2 normalization across 384/768/1024-d
  vectors at batch sizes 1, 10, 100, 1000
- `simd_bench.rs` / `simd.rs` — raw SIMD kernel throughput (dot product, cosine, normalize)
- `simsimd_comparison.rs` — comparison between SIMD tiers (scalar, AVX2, NEON)

Results land in `target/criterion/`.

### Inference kernel benchmarks

```sh
cargo bench -p lattice-inference
```

Benchmarks in `crates/inference/benches/`:

- `inference_bench.rs` — matmul, attention, layer norm, GELU, softmax at BERT-small dimensions
- `decode_attn_bench.rs` — decoder attention path (Qwen3)
- `kv_cache_layout_bench.rs` — KV cache access patterns (flat vs. paged)
- `tokenizer_bench.rs` — tokenizer throughput for WordPiece/BPE/SentencePiece
- `e2e_bench.rs` — end-to-end embedding latency (requires downloaded models, marked `#[ignore]`)
- `topk_readback.rs` — top-k sampling readback from GPU

### Optimal transport benchmarks

```sh
cargo bench -p lattice-transport
```

Benchmarks in `crates/transport/benches/round0_transport.rs`:

- Sinkhorn convergence at varying problem sizes (n=10 to n=500)
- Log-domain vs. direct Sinkhorn stability comparison
- Barycenter computation throughput
- Unbalanced transport (KL-relaxed) vs. balanced

### End-to-end example benchmarks

These require model weights to be already cached:

```sh
# Full embedding pipeline: tokenize → forward → pool → normalize
cargo run -p lattice-inference --example bench_embedding --release --features f16

# Metal GPU path on Apple Silicon
cargo run -p lattice-inference --example bench_metal --release --features f16,metal-gpu

# Concurrent embedding throughput
cargo run -p lattice-inference --example bench_concurrent --release --features f16,metal-gpu
```

## What the Benchmarks Cover

**SIMD distance operations** (`embed` benchmarks): The primary claim is that cosine similarity
and L2 normalization dispatch correctly to AVX2/NEON at runtime. The benchmarks verify this
by comparing throughput across vector dimensions and batch sizes.

**Transformer forward pass** (`inference` benchmarks): Each sub-component is benchmarked in
isolation — matmul, layer norm, attention — so regressions in individual kernels are visible
without running a full model.

**Attention scaling**: Sequence length strongly affects attention cost. The attention benchmarks
cover 32, 64, 128, 256, and 512 token sequences with BERT-small head dimensions.

**KV cache layout**: The `kv_cache_layout_bench.rs` benchmark compares flat (contiguous)
and paged KV cache memory layouts. This matters for batched inference where sequence lengths
differ.

**Tokenizer throughput**: Tokenization is often overlooked as a bottleneck. The tokenizer
benchmark measures tokens/second for all three tokenizer implementations.

**Optimal transport**: Sinkhorn iteration count to convergence and wall-clock time at
realistic problem sizes (n=50 to n=200 source/target points is typical for drift detection).

## SIMD Dispatch

Lattice uses runtime CPU feature detection. No build flags are needed for AVX2 or NEON —
the dispatcher in `crates/simd/src/tier.rs` selects the fastest available path.

AVX-512 kernels are compiled on every x86_64 build and are used only on processors that report the
instructions they need.

### Recorded vector-math results

Criterion medians from `cargo bench -p lattice-embed --bench simd` on an Apple M4
(16 GiB), 2026-11-29, commit `ce4d91e4`, rustc 1.94.1. The inputs are deterministic
random vectors with components in [-1, 1], not normalized. Results vary by hardware.

| Operation                    | Scalar  | SIMD    |
| ---------------------------- | ------- | ------- |
| cosine similarity (384-dim)  | 349 ns  | 27.8 ns |
| cosine similarity (768-dim)  | 890 ns  | 50.9 ns |
| cosine similarity (1024-dim) | 1269 ns | 65.6 ns |

## Memory Footprint Reference

These are rough figures for planning purposes, not performance guarantees:

- BGE-small (f32): ~130 MB weight file, ~140 MB RSS at runtime (mmap + overhead)
- BGE-base (f32): ~435 MB weight file
- BGE-large (f32): ~1.3 GB weight file
- Qwen3-0.6B (f32): ~2.4 GB weight file (sharded checkpoint supported)
- Qwen3-4B (f32): ~16 GB weight file (sharded checkpoint required)

Smaller weight formats exist for some models, see [models.md](models.md#weight-formats).

## Profiling a Forward Pass

`QwenModel` exposes per-component profiling via `encode_with_profile()`:

```rust
let (embedding, timings) = model.encode_with_profile("your text")?;
// timings.tokenize_us, timings.embed_lookup_us, timings.layers[i], etc.
```

`BertModel` does not currently expose per-layer timings. Use `bench_profile.rs` for
whole-pass measurement.

## Generation throughput and context length

The context-scaling benchmark estimates incremental generation throughput by
comparing requested output-token budgets with an 8-token baseline. For each
budget `N` (64, 128 and 256 by default), it reports `(N - 8) / (T(N) - T(8))`
tokens/s, where `T(N)` is the median measured duration in seconds. The `Context`
labels identify requested output-token budgets.

Lattice times `chat_completion()` after model loading, including prompt
processing, prefill and generation. Subtracting the baseline is intended to
cancel common prefill and fixed per-call costs. The MLX leg receives an explicit
4-token warmup. The context-scaling Ollama leg uses the API's `eval_duration`,
which records output-token generation separately from model loading and prompt
evaluation. This excludes those durations even in a single-run invocation. Older
context-scaling reports used Ollama's `total_duration`; their Ollama timings and
derived slopes are not directly comparable with the corrected metric. Regenerate
the measurements before making that comparison
([#1060](https://github.com/ohdearquant/lattice/issues/1060)). These estimates
do not measure end-to-end interactive latency, which also depends on model
loading, prompt length and other request costs (see "Why generation slows as context
grows" below).

The cross-engine decode table previously published here has been withdrawn. An
audit traced its Lattice and Ollama columns to an arithmetic bug in a retired
reporting script: the slope computation truncated an intermediate division to
one decimal place, inflating those results by up to 19%
([#1060](https://github.com/ohdearquant/lattice/issues/1060)). That shell
pipeline has since been replaced by `scripts/bench_decode_harness.py`
([#938](https://github.com/ohdearquant/lattice/pull/938)). The raw timings in
`docs/bench_results/context_scaling.tsv` were unaffected by the bug and its
slope column has been recomputed exactly from them — but the underlying
measurements are still a single-session snapshot on one machine, so the
cross-engine table stays withdrawn until a multi-session baseline program
(medians with disclosed variance, generated by
`scripts/bench_decode_adapters_context_scaling.py`) replaces it. Raw
measurements remain in [`docs/bench_results/`](bench_results/) with
provenance annotations; reproduce with
`uv run --with mlx-lm python3 scripts/bench_decode_harness.py run --profile context_scaling`.

### Why generation slows as context grows

Decode slows as context grows because every generated token attends over the
entire KV cache:

- The grouped-query attention (GQA) layers do work proportional to context
  length on each token: the full key/value cache is streamed through memory
  every step. Decode is memory-bandwidth bound, so per-token latency rises
  linearly with context (`t ≈ intercept + slope * ctx`) and throughput is its
  reciprocal.
- The linear-attention (gated-delta) layers are constant-time in context and do
  not contribute to the slope.

In an interactive chat this compounds with prompt prefill, a separate and larger
cost than the decode slope and historically the main reason a long chat felt
progressively slower. Both serve binaries now reuse the previous turn's shared
token prefix instead of re-prefilling the whole conversation from scratch on
every turn ([#462](https://github.com/ohdearquant/lattice/issues/462), see
[`cross-turn-cache.md`](cross-turn-cache.md)); a request whose history
is not a safe append onto the retained state still falls back to a full
re-prefill.

### Perplexity

[`bench_results/perplexity.tsv`](bench_results/perplexity.tsv) records perplexity on wikitext-2 for
the weight formats, with the conditions of each run. Reproduce it with `./scripts/bench_quality.sh`.

## Decision Model Reference Table

[`bench/decision-index/`](../bench/decision-index/README.md) measures public "system one" decision models, which
return a probability over each question's options from a single prefill with no generated text, on the
[Decision Index](https://github.com/apolinario/decision-index) edition 0.3 benchmark. Each model runs its author's
own inference code on an Apple M4. The directory holds the scorer, the engine and server scripts, the reproduction
steps and the reference table. One row runs lattice: decider-0.8b through the `/v1/systemone` route described in
[ADR-098](adr/ADR-098-decision-readout.md), scored by the same scorer on the same sample, 22.32 against 22.48 for the
model author's own engine.
