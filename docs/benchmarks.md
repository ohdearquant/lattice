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

### FP32 E5-small on CPU

Compare the standalone encoder, the native embedding service, ONNX Runtime, PyTorch, llama.cpp and OpenVINO. Only the
benchmark workers use other runtimes. The driver does no downloads. ARM Linux, including
small boards, is supported by the script design and has no board measurements yet.

Use a local [multilingual-e5-small snapshot](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3)
with config.json, tokenizer.json, model.safetensors and onnx/model.onnx. The scripts
require Python 3.11 or later for `hashlib.file_digest`. The wheels target CPython 3.12.
Stage the [wheel hashes](../scripts/embedding_cpu/requirements.txt) in an isolated environment
with a local wheelhouse for the target. Linux torch wheels come from the
[CPU index](https://download.pytorch.org/whl/cpu/torch/). Set `PY` to the Python executable,
`MODEL` to the snapshot and `REV` to the source revision. From a clean checkout in Bash:

```bash
work="$PWD/.cache/embedding-cpu"
mkdir -p "$work"
"$PY" -IB scripts/bench_embedding_cpu.py --self-test
"$PY" -IB scripts/embedding_cpu/build.py "$PWD" "$work/bin" --revision "$REV"
cargo run --offline --locked --release -p lattice-model-bert --example convert_encoder -- \
  "$MODEL" "$work/e5.lattice" 614241f622f53c4eeff9890bdc4f31cfecc418b3
guard=(scripts/bench-command.sh --label embedding-cpu)
if [[ "$(uname -s)" == Linux ]]; then
  guard+=(--durable)
fi
run=("${guard[@]}" -- "$PY" -IB scripts/bench_embedding_cpu.py --model "$MODEL"
     --bin-dir "$work/bin" --encoder-file "$work/e5.lattice")
"${run[@]}" --out "$work/sweep" --rounds 2
"${run[@]}" --out "$work/run" --choices "$work/sweep/choices.json"
```

Use fresh output directories. The build copies the files that Cargo reads, checks the copy
against the source and compiles only the copy. It stages private adapters there to the
existing token boundaries and records binary hashes. It leaves Cargo manifests untouched. Enable the
optional GEMM feature with `build.py --gemm`. Use `--ort-python`, `--torch-python` or
`--openvino-python` for a separate interpreter and `--onnx` or `--openvino-xml` for another
path to the same graph. For OpenVINO stage openvino/openvino_model.xml and its matching
.bin from the same snapshot. Both files are checked by digest. Missing engines retain
rows. Both invocations accept `--engines`, `--role`, `--threads`, `--lengths`, `--batches`
and Linux `--cpus`. A small run can use `--lengths 12 26 --batches 8 --rounds 2`.
Check the available memory estimate before increasing batch size. `--min-free-mib`
is a pre-load floor, not a cap on allocations.

A worker process that runs longer than `--step-limit` seconds (600 by default) is stopped. The
runner checks for the end of the process every 0.05 s, counts the checks against the limit, and
stops the process only before it has collected the exit status, so the signal cannot reach
another process that took over the same number. The
limit is the same for every engine. Each case of the stopped process then gets one run of its
own. In the sweep a case that is stopped again is left out with its thread count, and the
engine's other settings stay candidates. The report names what was left out. An engine without
a finished one-thread setting is excluded. A measurement that is stopped twice fails, and so
does any run in which the encoder is stopped. Set a limit well above the longest normal process
of the host, and the same one in both invocations. `processes.jsonl` records every stopped
process with its reason.

To compare a graph made by ONNX Runtime's own optimizer, add
`--ort-optimized /path/to/e5.optimized.onnx` alongside ORT in both invocations. The
original export is still required and keeps its own row. Stage a self-contained file
with the same bytes on each host. With onnxruntime 1.32.0 and its converter dependencies
installed separately, run the pinned command in a directory with the original model.onnx:

```bash
"$OPT" -IB -m onnxruntime.transformers.optimizer --input model.onnx --output e5.optimized.onnx --model_type bert --num_heads 12 --hidden_size 384 --opt_level 1
```

Here `OPT` names the converter's Python interpreter. Leave GELU approximation, packing
and reduced precision off. Save `e5.optimized.onnx.json` beside the output with fields
`original_sha256`, `optimized_sha256`, `version` (1.32.0 as a string), `command` (the
exact arguments starting at `-IB`) and `attention_nodes` (the number of Attention and
MultiHeadAttention nodes in the output). Keep the conversion log. Check what was fused
separately from its speed. Each file goes through validation and its own sweep.
`ort_choices` in choices.json gives the selected file per setting, ties to the original.
Measure both even when one loses.

For optional [llama.cpp b13876](https://github.com/ggml-org/llama.cpp/releases/tag/b13876),
stage its source, official macOS arm64 or Ubuntu x64/arm64 CPU archive and the same snapshot
including tokenizer_config.json and sentencepiece.bpe.model. Use an isolated environment
with the tag's converter requirements for `CONVERT`. Build after the Rust clients and
convert before the sweep. The timed client uses the C API, FP32 weights, non-causal attention,
mean pooling, no offload and a packed token budget of 1024 (change with `--llama-tokens`).

```bash
"$PY" -IB scripts/embedding_cpu/llama_setup.py "$SRC" build "$ARCHIVE" "$work/bin"
"$CONVERT" -IB scripts/embedding_cpu/llama_setup.py "$SRC" convert "$MODEL" "$work/bin/e5.gguf"
```

Try stock conversion first. If conversion or validation fails, allow one new file with
`convert "$MODEL" "$work/bin/ugm.gguf" --unigram` and pass `--gguf` with that file in
both runs. This switches only the BERT vocabulary writer to the tag's XLM-R routine,
preserving positions. Retain the first failure and the chosen sidecar. Never time a
token or vector mismatch. For each batch the sweep tries one text, up to four texts
and as many as fit per pack. Each respects the same token budget and 64-sequence limit.
The runtime log supplies the attention mode when available. Flash attention can skip
masked work and can use half precision for keys and values. The CPU GELU path reads
a half-precision table for inputs strictly between -10 and 10.

Lengths include the prefix and both special tokens. The default equal-length batches
B32L26 and B32L100 avoid padding. Set `--batch-lengths` to change them. B32mix cycles
through the single-text lengths. For every batch the graph clients try a full batch and
one text at a time. Mixed batches pad to their longest row. They also try splitting
the texts into contiguous groups across a warmed pool with one shared model, one
internal thread per call and one call per group or per text. A separate sweep
freezes the fastest method for one thread and for the fastest thread count
independently. `method` identifies the one measured. Use `--mixed-size 0` to omit B32mix.
Default thread counts include powers of two, all physical cores available to the
process, detected performance cores and both individual and cumulative macOS core groups. The worker
checks its token IDs and every unit vector against the encoder (cosine ≥ 0.9999) before
timing. ORT uses the CPU provider, full graph optimizations, one sequential graph and
intra-op workers. PyTorch runs the local Transformers BERT model in evaluation and
inference mode with SDPA, FP32 and no unused classification pooler. This is eager
PyTorch without `torch.compile`. OpenVINO targets the [CPU plugin](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/cpu-device.html)
with FP32 precision, one latency stream or throughput streams for split groups, one
request per caller and a shared thread budget. Keep the plugin's default CPU pinning
policy. Read the selected pinning, thread and stream settings in `processes.jsonl`.
The worker environment sets [`OPENVINO_TELEMETRY_OPTOUT=1`](https://pypi.org/project/openvino-telemetry/2026.5.1/)
before Python starts. The client checks the setting and telemetry version before importing
OpenVINO. No user consent file is edited. Profiling is on only for untimed validation.
`executed_types` lists those nodes' execution types, without inferring an instruction
set for a timed call. Both boundaries include mean pooling over real tokens and L2
normalization. Equal lengths need no padding or masking during pooling. For mixed
lengths the graph clients ignore padded positions in the mean. The `ids` timer
starts with native inputs ready, including PyTorch tensor views and the ORT input
dictionary. The `text` timer includes the same input preparation and each runtime's
tokenizer (Hugging Face fast tokenizer via Python for graph clients). Neither
includes process startup.

Use the same start and finish for every implementation. Both tables measure the
**whole call through delivery of a normalized, in-memory FP32 vector per text**.
The sweep selects threads and batch methods by this same elapsed time on separate
inputs. Compare one thread with one thread. The `best` setting answers a different
question and must identify the selected thread count.

| Primary table | Input prepared before the timer             | Inside the timer                                                      |
| ------------- | ------------------------------------------- | --------------------------------------------------------------------- |
| `ids.csv`     | Identical real IDs and native input buffers | Model execution, mean over real tokens, L2 normalization              |
| `text.csv`    | Identical unprefixed text                   | Role prefix, tokenization, input preparation and the same vector work |

The inputs use a small vocabulary of English words at controlled lengths. They cannot
establish performance on multilingual or production traffic. The two Lattice clients in
0.23 and 0.24 differ in GELU. The encoder uses the normal CDF form and the service uses
the tanh approximation. From 0.25 both use the CDF form. The cosine floor bounds error but
cannot guarantee identical rankings. Keep vectors from different definitions in separate indexes.

The encoder converter adds the token type 0 row to the position rows and keeps
the sums in FP32. It stores the word rows and packed weights in half precision
only if each value widens to the original FP32 bits. The benchmark opens the
encoder with file-backed word rows. It widens the packed weights at load time
and reads word rows on demand. The other model files use FP32 storage.
Peak RSS measures the process with these loading and mapping choices.
It cannot isolate memory used by the kernels.

These are client measurements. Rust and llama.cpp use native APIs. The graph clients
use their Python APIs for both tables. PyTorch pools the token states in Torch.
ONNX Runtime and OpenVINO return the token states for pooling in NumPy. Compare the same batch shape and method.
Batches of mixed lengths are a separate scheduling experiment. For diagnostics
`table.csv` adds `engine_ms` around session.run, BERT forward or request.infer, including API
dispatch. This omits pooling and normalization and is excluded from selection and
headlines. Count overlapping forward intervals once in a split sample. Raw records retain both
intervals as `ns` and `engine_ns`. Calculate `outside_ms` and `outside_pct` on each
paired sample before taking process and round medians. Mark every share strictly above
5% in `outside_over_5pct`. It includes the required vector work and, for text, tokenization.
It cannot be attributed to Python alone.

Use even round counts for both runs. Each pair visits the engine and thread settings
in one order and its exact reverse, including split groups and the cases in each worker.
Starting positions are spread across pairs. An odd last round is unpaired and keeps
the report in draft. A sweep made with the earlier order must be repeated.

Read `table.csv` together with `run.json`, `processes.jsonl`, `cosines.jsonl` and
`raw.jsonl`. Each duration is the median of fresh-process medians for the whole batch.
`ms_x_threads` uses the configured thread budget. Actual process CPU seconds and peak
RSS include startup and all cases in that process. Encoder threads divide independent
texts. The service packs batches and can parallelize a single text. The one-thread and
best rows reuse samples when they coincide. An observed encoder dispatch comes from a
branch marker in the staged adapter. CPU capabilities alone leave executed ISA unknown.
Linux uses the wrapper's idle checks. Plain macOS supervision only serializes the run.
For a copy control specify `--control-pairs`, `--primary ids:L512` and `--limits`
(median low/high, then individual pair low/high) on the measurement invocation. Inspect
`control.json` and the wrapper exit status before using results.

For a release measurement pass the exact 40-character source commit as `--revision`
at build time and add `--release X.Y.Z` only to the run with frozen choices. The build
also records `source`, the Git tree id of the files it reads. A release row is refused
unless version, commit and `source` match the release's entry in `RELEASES` of
`build.py`. For a new release, build once from a clean checkout of its tag and add the
tag's commit and that `source`. The current kit can stage the sources of 0.23.0, 0.24.0 and
0.25.0. From 0.25 the E5 client is built from the crate `lattice-encoder-e5-small`.
Use each checkout's own conversion example, the same snapshot, CPU allocation, query role, lengths, batches and thread sweep. Record the actual date
of each run. The generated `table.md` uses normalized ID rows, one thread except
for the best tested 512 setting, with milliseconds times configured threads in parentheses.
A dagger marks over 5% outside the forward calls for Python clients. This diagnostic
is unavailable for native clients.
It links `cpu-embedding-cases.md`, which lists every measured case with its control
and gives a category for each excluded one.

A single fresh process per client measures setup and peak RSS for `ids:L512`
with a one-thread budget. Setup starts inside each worker and ends before the
first call. The Python timers include NumPy, tokenizer and runtime imports.
The llama.cpp timer excludes CPU backend discovery and `llama_backend_init`.
These intervals differ and cannot establish startup speed or time to first answer.
Peak RSS includes process startup and the configured warmups. Keep it separate
from the combined process peaks. Missing cases show a dash.

Every measured round includes an identical copy of the encoder at the encoder's frozen
choices. For each case and setting, divide the client's median by the encoder median in
the same round. The table retains the ratios, their minimum, median and maximum.
Only label a client faster when all eight ratios fall strictly below both 1 and the
smallest of the eight copy ratios. Slower requires all eight strictly above both 1 and
the largest copy ratio. Otherwise report no clear difference. The test uses unrounded
values and describes this run alone. The separate control before the rounds remains
required for a decision. A new release row needs a matching version, both Lattice
clients, the control and eight complete rounds. Review before copying the tables to
[CPU performance](performance.md).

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
