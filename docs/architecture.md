# Architecture

Lattice is a pure Rust inference engine for transformer models. It has no ONNX dependency, no
Python runtime, and no C++ FFI. All compute paths — matmul, attention, tokenization,
optimal transport — are written in Rust with hand-written SIMD kernels.

## Crates

The workspace has 33 crates. "Published" means the crate is on crates.io.

### Start here

| Crate                                       | What it holds                                                                              | Published |
| ------------------------------------------- | ------------------------------------------------------------------------------------------ | --------- |
| [`lattice-embed`](../crates/embed/)         | Embedding service: model list, `NativeEmbeddingService`, cache, re-embedding and migration | yes       |
| [`lattice-serve`](../crates/serve/)         | The `lattice` command and the HTTP servers                                                 | yes       |
| [`lattice-inference`](../crates/inference/) | One facade over the model crates and the lower crates, for code that uses several of them  | yes       |
| [`lattice-tune`](../crates/tune/)           | Training: LoRA adapters, datasets, distillation pipeline, model registry                   | yes       |

### Models

| Crate                                                                          | What it holds                                               | Published |
| ------------------------------------------------------------------------------ | ----------------------------------------------------------- | --------- |
| [`lattice-model-bert`](../crates/models/bert/)                                 | BERT-family encoders and cross-encoder rerankers on the CPU | yes       |
| [`lattice-model-qwen3-embedding`](../crates/models/qwen3-embedding/)           | Qwen3-Embedding 0.6B and 4B                                 | yes       |
| [`lattice-model-embeddinggemma2`](../crates/models/embeddinggemma2/)           | EmbeddingGemma 2 for text and images                        | yes       |
| [`lattice-model-qwen35`](../crates/models/qwen35/)                             | Qwen3.5 and Qwen3.6 generation, vision and LoRA             | yes       |
| [`lattice-model-gemma4`](../crates/models/gemma4/)                             | Gemma 4 E2B text generation on the CPU                      | yes       |
| [`lattice-model-inkling2`](../crates/models/inkling2/)                         | Inkling 2 looped mixture of experts                         | yes       |
| [`lattice-model-qwen4`](../crates/models/qwen4/)                               | Qwen4 mixture of experts                                    | no        |
| [`lattice-model-nemotron-h`](../crates/models/nemotron-h/)                     | Nemotron-H hybrid of Mamba-2, attention and experts         | no        |
| [`lattice-model-muse-glimmer`](../crates/models/muse-glimmer/)                 | Muse Glimmer checkpoint layout and CPU reference decoder    | no        |
| [`lattice-model-ernie45`](../crates/models/ernie45/)                           | ERNIE-4.5 decoder and PaddleOCR-VL                          | yes       |
| [`lattice-forecast`](../crates/forecast/)                                      | Chronos-2, Toto 2.0 and Reverso time-series forecasting     | yes       |
| [`lattice-encoder-e5-small`](../crates/models/bert/encoder/)                   | multilingual-e5-small on the CPU with no outside packages   | no        |
| [`lattice-encoder-embeddinggemma2`](../crates/models/embeddinggemma2/encoder/) | EmbeddingGemma 2 text on the CPU with no outside packages   | yes       |

### Building blocks

| Crate                                                 | What it holds                                                                                 | Published |
| ----------------------------------------------------- | --------------------------------------------------------------------------------------------- | --------- |
| [`lattice-arch`](../crates/arch/)                     | Model interface: generation types, sampling, decode rules and validated `config.json` parsing | yes       |
| [`lattice-compute`](../crates/compute/)               | CPU kernels, attention, position tables, KV caches and LoRA hooks                             | yes       |
| [`lattice-weights`](../crates/weights/)               | Safetensors loading, f32, f16, Q3, Q4 and Q8 storage, model-directory detection               | yes       |
| [`lattice-quant`](../crates/quant/)                   | Q4 manifests, Hadamard rotations and QuaRot conversion                                        | yes       |
| [`lattice-tokenizer`](../crates/tokenizer/)           | WordPiece, SentencePiece, byte-level BPE and Gemma BPE                                        | yes       |
| [`lattice-grammar`](../crates/grammar/)               | JSON Schema and GBNF constrained decoding                                                     | yes       |
| [`lattice-model-io`](../crates/model-io/)             | Model cache, verified downloads and environment switches                                      | yes       |
| [`lattice-metal-runtime`](../crates/metal-runtime/)   | Shared Metal buffers, command encoding and pipelines                                          | yes       |
| [`lattice-inference-core`](../crates/inference-core/) | Shared error type                                                                             | yes       |
| [`lattice-router`](../crates/router/)                 | Choice of a LoRA adapter for each request                                                     | yes       |
| [`lattice-backward`](../crates/backward/)             | Gradients for LoRA training                                                                   | yes       |
| [`lattice-encoder`](../crates/encoder/)               | Kernels, file reading and checks of the encoders without outside packages                     | yes       |
| [`lattice-lora`](../crates/lora/)                     | LoRA adapter description and checks                                                           | yes       |

### Usable on their own

| Crate                                       | What it holds                                                         | Published |
| ------------------------------------------- | --------------------------------------------------------------------- | --------- |
| [`lattice-simd`](../crates/simd/)           | Vector math: dot, cosine, distances, normalization, quantized vectors | yes       |
| [`lattice-fann`](../crates/fann/)           | Small neural networks for classifiers and gates                       | yes       |
| [`lattice-transport`](../crates/transport/) | Optimal transport: Sinkhorn, barycenters, drift detection             | yes       |

## Dependencies

Arrows point from a crate to what it uses, and dashed arrows need a feature. The diagram shows the
main dependencies, not every one.

```mermaid
flowchart TD
    Serve[lattice-serve] --> Inference[lattice-inference]
    Serve --> Models
    Tune[lattice-tune] --> Fann[lattice-fann]
    Tune -.->|inference-hook or train-backward| Inference
    Inference --> Models[model crates]
    Inference --> Forecast[lattice-forecast]
    Inference --> Router[lattice-router]
    Embed[lattice-embed] --> Models
    Embed --> Simd[lattice-simd]
    Models --> Compute[lattice-compute]
    Models -->|Qwen3.5| Quant[lattice-quant]
    Models -.->|metal-gpu| MetalRuntime[lattice-metal-runtime]
    Compute --> Arch[lattice-arch]
    Quant --> Arch
    Arch --> Grammar[lattice-grammar]
    Arch --> Weights[lattice-weights]
    Compute --> Tokenizer[lattice-tokenizer]
    Compute --> Lora[lattice-lora]
    Grammar --> Core[lattice-inference-core]
    Weights --> Core
    Tokenizer --> Core
    MetalRuntime --> Core
```

The crates `encoder`, `inference-core`, `lora`, `simd` and `transport` use no other crate of the
workspace. A crate never depends on one above it in the diagram. The exact list for one crate is in
its `Cargo.toml` and in the generated part of its README.

## Design Philosophy

**No external ML runtime.** ONNX, TensorRT, and similar runtimes add ABI complexity, version
pinning, and build surface. Lattice owns its entire compute graph from weight loading to
final pooling, which keeps builds reproducible and portable.

**SIMD-first.** Hot paths dispatch at runtime to AVX2, AVX-512, or NEON. `unsafe`
is used for SIMD intrinsics, memory mapping, aligned allocation, system calls and Metal.
[safety.md](safety.md) describes the rules.

**Safetensors native.** Model weights are loaded from HuggingFace safetensors format via
memory-mapped files, and an unquantized model needs no conversion. The 4-bit and 8-bit formats are
written by Lattice's own converters, and the encoders without outside packages read their own
converted files because they have no JSON parser.

**Async at the service layer only.** `lattice-inference` and `lattice-fann` are synchronous.
Async lives in `lattice-embed`'s service layer where I/O (model download, cache lookup)
justifies it.

## Crate Descriptions

### lattice-metal-runtime

Shared Metal buffer allocation and upload, argument encoding, shader compilation
and compute pipeline construction. Its API exists only on macOS with the optional
`metal-gpu` feature. The inference facade keeps this module private; its existing
device test stays in inference to reuse the one shared GPU measurement lock.

### lattice-grammar

Grammar-constrained decoding: JSON Schema and GBNF compilers, a byte-level pushdown
automaton, byte trie and vocabulary masks. Its only internal runtime dependency is
`lattice-inference-core`; `lattice-tokenizer` is a test dependency. The facade retains
every `lattice_inference::grammar::...` path. Profiling probes use `bench-internals`,
forwarded by the facade feature of the same name.

### lattice-weights

Weight storage and conversion for f32, f16, Q3, Q4 and Q8, safetensors loading for
single-file and sharded checkpoints, and model-directory format detection. Its only
internal runtime dependency is `lattice-inference-core`. The facade retains the
existing `lattice_inference::weights::...` and `lattice_inference::model_format::...`
paths. Model loading and forward execution are in the model crates.

### lattice-quant

Bounded Q4 checkpoint manifest reading, Walsh-Hadamard transforms, seeded randomized
and block Hadamard rotations, input/output rotation absorption for weight matrices, and
the offline QuaRot conversion of Qwen3.5 checkpoints: the rotation plan, RMSNorm fusion,
LM-head and LoRA handling, the source-tensor reader and the online-rotation artifact
descriptor, and the equivalence checks. Its internal runtime dependencies are
`lattice-inference-core`, `lattice-weights` and `lattice-arch`; the Q4 manifest
reader uses the bounded file reader from weights, and the conversion takes the Qwen3.5
configuration and tensor names from arch. The facade retains every `lattice_inference::quant::q4_manifest` and
`lattice_inference::quant::quarot::*` path.

### lattice-arch

The model interface every decoder shares: the generation request and result types
(`GenerateConfig`, `GenerateOutput`, `TokenLogprob`, `TopLogprob`), the stop-reason
taxonomy, sampling (`SamplingConfig`, `Sampler`), and the decode policy, stop-string
matching and reasoning-budget arithmetic each decode loop runs. It also holds the parsed and validated `config.json` for the
Qwen3.5 and 3.6 hybrid models, Gemma 4, EmbeddingGemma 2 and BitNet b1.58, with the
validation bounds those parsers enforce. Its internal runtime dependencies are
`lattice-inference-core`, `lattice-grammar` (a generation request can carry a grammar) and
`lattice-weights`; every parser reads through the bounded config reader from weights. The
facade retains the `lattice_inference::{generation, sampling, stop_reason}` paths, the
root re-exports of the generation types and `StopReason`, and the
`lattice_inference::model::{qwen35_config, gemma4_config, embeddinggemma2_config,
bitnet_config}` paths. The deprecated generation aliases stay in
`lattice_inference::model::qwen35_config`.

### lattice-compute

Host-side compute for the forward passes. It holds the CPU kernels,
attention, pooling, batching, audio features, rotary position tables (`RopeTable`), KV storage,
prefix-reuse planning and LoRA hooks. Its internal runtime dependencies are
`lattice-inference-core`, `lattice-arch`, `lattice-tokenizer`, `lattice-weights` and
`lattice-lora`. The facade retains
the `lattice_inference::rope::RopeTable` path.

### lattice-model-io

Model files below the facade: the model cache directory (`default_cache_dir`, read from
`LATTICE_MODEL_CACHE`), canonical model names with checksum-verified downloads
(`download::ensure_model_files`, HTTP client behind the `download` feature, refused when
`LATTICE_OFFLINE` is set) and the by-value environment switch reader (`env_switch_enabled`).
Its only internal runtime dependency is `lattice-inference-core`. The facade retains the
`lattice_inference::download::ensure_model_files` path, and inference's `download` feature
forwards to this crate's.

### lattice-inference

A facade over the model crates and the crates below them. Stability tier: Experimental. The code
lives in the crates that own it, and most paths here are re-exports kept so that code written before
the split still compiles. They will be removed at 1.0, or earlier together with the code behind
them, so new code should import from the owning crate. [crate-split.md](crate-split.md) says where
each module went.

### Model crates

Each family under `crates/models/` owns its configuration, tensor names, loading and forward pass,
on the CPU and, where it exists, on Metal. The shared parts come from `lattice-arch`,
`lattice-compute`, `lattice-weights` and `lattice-metal-runtime`. [models.md](models.md) lists what
each family can do.

### lattice-embed

The public embedding service. Stability tier: Unstable (API still evolving).

Wraps the embedding model crates with:

- `EmbeddingService` trait (async, works with any runtime)
- `NativeEmbeddingService` — pure Rust inference, model loaded on first call
- `CachedEmbeddingService` — LRU cache over `NativeEmbeddingService`
- SIMD-accelerated distance operations: cosine similarity, dot product, euclidean distance,
  L2 normalization
- `EmbeddingModel` enum with all supported variants and metadata (dimensions, token limits,
  query/document instruction prefixes, MRL support)
- Backfill coordinator for re-embedding existing stores after model changes
- Migration controller for zero-downtime model swaps

This is the entry point for most applications.

### lattice-fann

Fast neural network primitives for tiny models. Stability tier: Stable.

`NetworkBuilder` → `Network` → `[Layer, ...]` with pre-allocated buffers. No heap
allocation during the forward pass. Target: <5ms inference for small classifiers.

Supports: ReLU, Sigmoid, Tanh, Softmax, LeakyReLU, Linear activations. Backpropagation
with momentum. Optional rayon parallelism for batch inference. Optional wgpu GPU training.

### lattice-tune

Training infrastructure. Stability tier: Unstable.

Six concerns, each in its own module:

- `data`: `TrainingExample`, `Dataset`, `Batch`
- `distill`: teacher model API (Claude/GPT/Gemini), `DistillationPipeline`
- `lora`: `LoraAdapter`, `LoraConfig`, `LoraLayer`
- `pretrain`: full-parameter pre-training (feature `pretrain`)
- `registry`: versioned model store, `ModelRegistry`, `RollbackController`, shadow-comparison sessions
- `train`: `TrainingLoop`, `Optimizer`, `LRSchedule`, `EarlyStopping`, `Checkpoint`, JIT-compiled
  adapters, GPU trainer

### lattice-encoder, lattice-encoder-e5-small and lattice-encoder-embeddinggemma2

Sentence encoders on the CPU with the standard library alone, for applications that accept no outside
packages. `lattice-encoder` is the shared part and names no model. Each model has a crate of its own in the
folder of that model, with `lattice-encoder` as its only dependency. Stability tier: Unstable.

Modules of `lattice-encoder`: `kernels` (the arithmetic), `lanes` (NEON, the matrix unit of Apple processors
and plain Rust, with the same bits), `file` (reading at given positions), `strict` (the entry for stored
vectors, which checks the file against a pin and refuses long text).

Modules of `lattice-encoder-e5-small`: `file` (the converted model file), `tokenizer` (word pieces),
`forward` (the layers), `write` (the writer, behind a feature).

Modules of `lattice-encoder-embeddinggemma2`: `file` (the converted model file and its word rows),
`tokenizer` (the model's merges), `layers` (the layers), `rows` (the layers over input rows of the caller),
`tensors` (the tensors of the published checkpoint), `write` (the writer, behind a feature).
`lattice-model-embeddinggemma2` runs text on the CPU through `rows`, so both give the same bits.

Key design: one file and one text give the same bits on one backend, and agree within 2e-6 for each number
between two. The decision record is
[EMB0001](decisions/EMB-embedding/0001-encoder-without-packages/ADR.md).

### lattice-transport

Optimal transport math. Stability tier: Unstable (API may change as second consumer lands).

Implements entropy-regularized optimal transport (Sinkhorn-Knopp) in log-domain for
numerical stability. Designed for quantifying embedding geometry drift between model versions.

Modules: `sinkhorn` (balanced), `sinkhorn_log` (epsilon-scaling), `unbalanced` (KL-relaxed),
`barycenter` (Wasserstein), `drift` and `online_drift` (embedding drift detection), `transport_plan`, `divergence`,
`cost`, `math`, `logsumexp`.

Key design: log-domain throughout (never materializes the Gibbs kernel), pre-allocated
`SinkhornWorkspace`, no BLAS/LAPACK.

## When to Use Which Crate

| Use case                                | Crate                             |
| --------------------------------------- | --------------------------------- |
| Generate text embeddings in an app      | `lattice-embed`                   |
| Run a tiny classifier (<5ms)            | `lattice-fann`                    |
| Build a training loop with distillation | `lattice-tune`                    |
| Measure embedding distribution drift    | `lattice-transport`               |
| Embed text without outside packages     | `lattice-encoder-embeddinggemma2` |
| Add a model                             | a crate under `crates/models/`    |
| Serve models over HTTP                  | `lattice-serve`                   |
| Compare or quantize vectors             | `lattice-simd`                    |
| Forecast time series                    | `lattice-forecast`                |

Which focused crate now defines each `lattice-inference` module, and what stays compatible, is in
[crate-split.md](crate-split.md).

## Forward Pass Pipeline

This section traces the canonical Qwen3.5 generation path end to end. All references are to
`crates/models/qwen35/src/` unless a full path is given. The removed generic Qwen text-decode
stack is not part of the current architecture; `QwenModel::encode` remains the live Qwen3
embedding path used by `lattice-embed`.

### Qwen3.5 Generation Path

This is the path of the Qwen3.5 architecture (`crate::model::qwen35`). It is verified against `crates/models/qwen35/src/model/qwen35/` and
`crates/models/qwen35/src/forward/`:

```text
local safetensors directory -> Qwen35Model::from_safetensors
  -> required tensor validation (validate_required_tensor_names)
  -> load_weights                                    (model/qwen35/loading.rs)
  -> BpeTokenizer::from_tokenizer_json                (tokenizer.json)
  -> Qwen35Model::generate / generate_streaming       (model/qwen35/generation.rs)
  -> Tokenizer::tokenize(prompt)                      (crates/tokenizer/src/common.rs)
  -> prefill_tokens_batched_for_generate              (forward/batch_prefill.rs)
       -> prefill_prompt                              (forward/batch_prefill.rs)
  -> sample_token (first generated token)             (model/qwen35/sampling.rs)
  -> forward_step (decode loop, one call per token)   (model/qwen35/forward.rs)
  -> sample_token (each subsequent generated token)
```

`Qwen35Model::from_safetensors` (`model/qwen35/model.rs`) resolves either `model.safetensors` or
a sharded `model.safetensors.index.json`, validates the required tensor names against the
config, then calls `load_weights` to materialize embedding, layer, and norm weights, and loads
the tokenizer from `tokenizer.json`. Generation itself is the canonical `Qwen35Model::generate` /
`Qwen35Model::generate_streaming` (`model/qwen35/generation.rs`): both tokenize the prompt with
`Tokenizer::tokenize`, then delegate their prefill phase to
`Qwen35Model::prefill_tokens_batched_for_generate` (`forward/batch_prefill.rs`), which runs a
single batched `prefill_prompt` pass over the whole prompt (PR #680) and returns the final
prompt position's logits. Both then sample the first token with `sample_token`, and enter a
decode loop that calls the single-token `forward_step` (`model/qwen35/forward.rs`) and
`sample_token` once per generated token.

Note: the tokenizer trait method is `tokenize`, not `encode` — `encode` is a method on the
separate `QwenModel` embedding path (`model/qwen.rs`), not on the `Tokenizer` trait used here.

For a deeper, function-by-function walkthrough of this path (including the GDN/full-attention
dispatch inside each layer), see [`docs/forward-pass.md`](forward-pass.md). For library usage of
either path, see [`docs/inference-usage.md`](inference-usage.md).
