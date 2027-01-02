# lattice-embed

Vector embedding generation with SIMD-accelerated operations for semantic search and
similarity matching.

## Features

- **Native Embeddings**: Generate embeddings locally using pure Rust inference (no ONNX, no Python)
- **SIMD Acceleration**: AVX2/AVX-512/NEON optimized vector operations (12.6x for 384-dim cosine on an Apple M4)
- **LRU Cache**: SHA-256-based caching to avoid recomputation
- **Async API**: Works with any async runtime. The model loads on a thread of its own

## Models

| Model                               | Dimensions | Use Case                                    | Model ID                                                    |
| ----------------------------------- | ---------- | ------------------------------------------- | ----------------------------------------------------------- |
| `BgeSmallEnV15`                     | 384        | Fast, general purpose (default)             | BAAI/bge-small-en-v1.5                                      |
| `BgeBaseEnV15`                      | 768        | Balanced quality/speed                      | BAAI/bge-base-en-v1.5                                       |
| `BgeLargeEnV15`                     | 1024       | Highest quality local                       | BAAI/bge-large-en-v1.5                                      |
| `MultilingualE5Small`               | 384        | Multilingual, same arch as BGE              | intfloat/multilingual-e5-small                              |
| `MultilingualE5Base`                | 768        | Best multilingual quality/speed             | intfloat/multilingual-e5-base                               |
| `AllMiniLmL6V2`                     | 384        | BERT-class, WordPiece tokenizer             | sentence-transformers/all-MiniLM-L6-v2                      |
| `ParaphraseMultilingualMiniLmL12V2` | 384        | Multilingual, XLM-R base                    | sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 |
| `Qwen3Embedding0_6B`                | 1024       | Multilingual, decoder-only, GPU-accelerated | Qwen/Qwen3-Embedding-0.6B                                   |
| `Qwen3Embedding4B`                  | 2560       | Multilingual, decoder-only, MRL-capable     | Qwen/Qwen3-Embedding-4B                                     |
| `EmbeddingGemma2`                   | 768        | Multilingual, bidirectional, MRL-capable    | google/embeddinggemma-2                                     |
| `TextEmbedding3Small`               | 1536       | Remote API (OpenAI, scaffold-only)          | text-embedding-3-small                                      |

`TextEmbedding3Small`'s ID is an OpenAI model id, not a HuggingFace one; `EmbeddingModel::is_remote()`
returns `true` for it and the native embedding service rejects it (see
[supported-model reference](../../docs/models.md)).

Dimensions and input-token limits vary per model. See the
[supported-model reference](../../docs/models.md) for every variant's limit, pooling strategy,
and shipped/partial/scaffold-only availability.

## Services

### NativeEmbeddingService

Single-model service with lazy initialization. Inference is serialized (one call at a
time). Concurrency is handled internally.

```rust
use lattice_embed::{EmbeddingService, EmbeddingModel, NativeEmbeddingService};

let service = NativeEmbeddingService::default();
let embedding = service.embed_one("Hello, world!", EmbeddingModel::default()).await?;
assert_eq!(embedding.len(), 384);
```

This runs on the CPU. On a Mac, EmbeddingGemma 2 and Qwen3-Embedding also run on the GPU:

```toml
[dependencies]
lattice-embed = { version = "0.25", features = ["metal-gpu"] }
```

This feature also builds the EmbeddingGemma 2 GPU path for iOS. Qwen3-Embedding uses
Metal only on macOS. The service selects the GPU when available and retries failed batches on
the CPU. The feature is off by default to keep the Metal packages out of CPU builds.

### CachedEmbeddingService

Wraps any `EmbeddingService` with LRU caching. Identical texts return cached embeddings.

```rust
use lattice_embed::{CachedEmbeddingService, NativeEmbeddingService, EmbeddingService};
use std::sync::Arc;

let inner = Arc::new(NativeEmbeddingService::new());
let cached = CachedEmbeddingService::new(inner, 1000); // 1000 entry cache

let emb1 = cached.embed_one("Hello", EmbeddingModel::default()).await?;
let emb2 = cached.embed_one("Hello", EmbeddingModel::default()).await?; // cache hit
```

## SIMD Vector Operations

Dispatch is resolved per platform. x86_64 uses runtime feature detection with automatic
scalar fallback. On aarch64 the f32 kernels always use NEON (mandatory on that
architecture, no runtime check), while the int8 kernel runtime-detects SDOT. On wasm32
the SIMD choice is fixed at compile time and covers the f32 kernels only (see below).

| Platform       | Instructions                                      |
| -------------- | ------------------------------------------------- |
| x86_64 (f32)   | AVX-512F > AVX2 + FMA > scalar                    |
| x86_64 (int8)  | AVX-512 VNNI (runtime-detected) > AVX2 > scalar   |
| aarch64 (f32)  | ARM NEON (mandatory, always on)                   |
| aarch64 (int8) | NEON SDOT (runtime-detected) > scalar             |
| wasm32         | SIMD128 (compile-time, f32 kernels only) > scalar |
| Other          | Scalar fallback                                   |

### wasm32 (SIMD128)

The SIMD128 route exists for the four f32 kernels: `dot_product`, `cosine_similarity`,
squared Euclidean distance, and `normalize`. The int8 path (`dot_product_i8`) has no
SIMD128 branch and always dispatches to the scalar kernel on wasm32.

Unlike the x86_64/aarch64 rows above, wasm32 has no runtime CPU-feature detection: a given
`.wasm` binary either was or wasn't compiled with `-C target-feature=+simd128`, and that
choice is fixed for the whole artifact. `SimdConfig::simd128_enabled()` mirrors this
directly (`cfg!(target_feature = "simd128")`) rather than reading a field, so it is not
something a config value can override -- a force-scalar-style `SimdConfig` cannot re-route a
simd128-compiled wasm build back to the scalar kernels. To get scalar dispatch on wasm32,
build without the `simd128` target feature; there is no runtime override for a build that
has it.

### Performance (384-dim vectors)

Criterion medians from `crates/embed/benches/simd.rs` on an Apple M4 (16 GiB), 2026-11-29,
commit `ce4d91e4`, rustc 1.94.1. Run `cargo bench -p lattice-embed --bench simd` to
reproduce on your own hardware — these are illustrative, not a portability guarantee. The
benchmark has no scalar arm for the int8 dot product, so that row has no scalar figure.

| Operation         | Scalar | SIMD    | Speedup |
| ----------------- | ------ | ------- | ------- |
| cosine_similarity | 349 ns | 27.8 ns | 12.6x   |
| dot_product       | 118 ns | 19.2 ns | 6.1x    |
| normalize         | 212 ns | 70.8 ns | 3.0x    |
| dot_product_i8    | n/a    | 6.1 ns  | n/a     |

### Usage

```rust
use lattice_embed::utils::{cosine_similarity, dot_product, normalize, euclidean_distance};

let a = vec![1.0, 0.0, 0.0];
let b = vec![1.0, 0.0, 0.0];

let sim = cosine_similarity(&a, &b);  // 1.0 (identical direction)
let dot = dot_product(&a, &b);        // 1.0
let dist = euclidean_distance(&a, &b); // 0.0

let mut v = vec![3.0, 4.0];
normalize(&mut v); // v = [0.6, 0.8], magnitude = 1.0
```

### Int8 Quantization

The 384 components of a vector take 1,536 bytes as `f32` or 384 bytes as `i8`.
`QuantizedVector` also stores the quantization parameters and the original L2 norm.
Quantization can change scores and rankings. For each query, count how many
of the top ten matches in the original corpus remain in the top ten after you
quantize the query and corpus.

```rust
use lattice_embed::simd::{QuantizedVector, cosine_similarity};

let a = [1.0, 0.0];
let b = [0.6, 0.8];
let full = cosine_similarity(&a, &b);
let approx = QuantizedVector::from_f32(&a).cosine_similarity(&QuantizedVector::from_f32(&b));
println!("f32 {full}, int8 {approx}");
```

## Cache

SHA-256-based hashing with LRU eviction. Default capacity: 4000 entries (~6MB for 384-dim
vectors).

```rust
use lattice_embed::{EmbeddingCache, EmbeddingModel, EmbeddingRole, ModelConfig};

let cache = EmbeddingCache::new(1000); // custom capacity; use `with_default_capacity()` for 4000

let key = cache.compute_key(
    "text",
    ModelConfig::new(EmbeddingModel::BgeSmallEnV15),
    EmbeddingRole::Generic,
);
cache.put(key, vec![0.1, 0.2, 0.3]);

let stats = cache.stats();
println!("Hit rate: {:.1}%", stats.hit_rate() * 100.0);
```

## Feature Flags

| Feature           | Default | Description                                                                                                                                                                                                                         |
| ----------------- | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `embeddinggemma2` | Yes     | EmbeddingGemma 2, text and images                                                                                                                                                                                                   |
| `bert`            | Yes     | BGE, multilingual E5 and MiniLM                                                                                                                                                                                                     |
| `qwen3-embedding` | No      | Qwen3-Embedding                                                                                                                                                                                                                     |
| `qwen35-vision`   | No      | Image embeddings with Qwen3.5 (`lattice_embed::vision`); brings in the Qwen3.5 text generator                                                                                                                                       |
| `native`          | No      | All four model families                                                                                                                                                                                                             |
| `image`           | Yes     | PNG and JPEG decoding for the families that take images                                                                                                                                                                             |
| `download`        | Yes     | Downloads of a model at its first use                                                                                                                                                                                               |
| `wasm`            | No      | wasm-bindgen JS bindings for a browser-loadable `.wasm` module                                                                                                                                                                      |
| `metal-gpu`       | No      | Forwards Metal support to the model crates                                                                                                                                                                                          |
| `avx512`          | No      | Deprecated no-op — the AVX-512 VNNI int8 kernel is compiled unconditionally on stable x86_64 and is selected at runtime only when AVX-512F/BW/VNNI are all detected; otherwise AVX2 or scalar runs; kept for manifest compatibility |

```toml
[dependencies]
lattice-embed = { version = "0.25", default-features = false }  # SIMD only
lattice-embed = { version = "0.25" } # EmbeddingGemma 2, BGE, E5 and MiniLM
```

From 0.26 on each model family has its own feature. A build holds only the families it names, and
loading a model of another family returns an error that names the missing feature. For EmbeddingGemma 2
alone use `default-features = false, features = ["embeddinggemma2", "parallel"]`.

## Batch Processing

```rust
let texts = vec![
    "First document".to_string(),
    "Second document".to_string(),
    "Third document".to_string(),
];

let embeddings = service.embed(&texts, EmbeddingModel::BgeSmallEnV15).await?;
assert_eq!(embeddings.len(), 3);
```

Maximum batch size: 1000 texts (to prevent OOM).

## API Reference

### EmbeddingService Trait

Use `embed` for batches and `embed_one` for single texts. Both return boxed `Send`
futures and work through `&dyn EmbeddingService`. Existing implementations can keep
using `#[async_trait]`. See the [contract](docs/service.md) and the
[external implementation test](tests/async_service.rs).

### SIMD Config

```rust
use lattice_embed::simd_config;

let config = simd_config();
println!("AVX2: {}, NEON: {}", config.avx2_enabled, config.neon_enabled);
```

## Crate reference

The sections below are generated by `scripts/crate-readme.py` from the source tree and are refreshed after pushes to `main`. Text between the `generated` markers is overwritten; edit the source or the script instead.

<!-- generated:facts:begin -->

### Facts

- Version: `0.25.0`
- Minimum supported Rust version: `1.93`
- Edition: `2024`
- License: `MIT OR Apache-2.0`
- crates.io: <https://crates.io/crates/lattice-embed>
- API documentation: <https://docs.rs/lattice-embed>

<!-- generated:facts:end -->

<!-- generated:layout:begin -->

### Source layout

The tracked files under `src/`; each Rust file shows the first sentence of its `//!` module documentation.

<details>
<summary><code>src/</code>: 40 files</summary>

- `bin/`
  - `embed-drift.rs`: Command-line embedding drift check and frozen-baseline updater.
  - `embed.rs`: CLI tool for generating text and image embeddings using lattice-embed.
  - `embed/`
    - `gemma_images.rs`: `--image` with EmbeddingGemma 2.
    - `limits.rs`
    - `qwen35_images.rs`: `--image` with Qwen3.5.
- `cache.rs`: In-memory embedding cache with sharded LRU eviction.
- `cache/`
  - `tests.rs`
- `drift.rs`: Frozen-baseline embedding drift comparison.
- `error.rs`: Errors returned by embedding, model configuration, and prepared SIMD-dispatch operations.
- `lib.rs`: lattice-embed
- `model.rs`: Embedding model selection, runtime dimensions, and load provenance.
- `model/`
  - `tests.rs`
- `service/`
  - `cached.rs`: Native-only LRU wrapper for an `EmbeddingService`.
  - `cached/`
    - `tests.rs`
  - `identity.rs`: Which model, files and settings made a vector.
  - `mod.rs`: Async embedding-service contract and native implementations.
  - `native.rs`: Native, pure-Rust embedding service backed by the lattice model-family crates.
  - `native/`
    - `bert.rs`: Loading of the BERT family: BGE, multilingual E5 and MiniLM.
    - `directory.rs`: Synchronous, unprefixed encoding for callers that admit inputs before running a batch.
    - `gemma.rs`: Loading and encoding of EmbeddingGemma 2.
    - `identity.rs`: Declared native output identities bound to the successful load.
    - `identity/`
      - `bert.rs`
      - `gemma.rs`
      - `gemma_tests.rs`
      - `qwen.rs`
      - `qwen_fixture.rs`
      - `qwen_tests.rs`
      - `tests.rs`
      - `tests/`
        - `codec.rs`
        - `families.rs`
        - `load.rs`
        - `tokenizer.rs`
    - `loading.rs`: Runs the model load on a thread of its own, so that waiting for it needs no particular async runtime.
    - `qwen.rs`: Loading, saved embeddings and uncached runs of Qwen3-Embedding.
  - `native_pooling_tests.rs`
  - `tests.rs`: Tests for embedding services.
- `types.rs`: Vector-space identity and storage-format descriptors for `lattice-embed`.
- `vision.rs`: Image (and image+text) embedding through the Qwen3.5 vision-language pooled-embedding pipeline (ADR-069 S5, #1007).
- `vision/`
  - `tests.rs`
- `wasm.rs`: Browser `wasm-bindgen` bindings for in-memory BERT embeddings and vector utilities.

</details>

Targets declared by the manifest, including the ones Cargo discovers by directory:

- rlib (1): `lattice_embed`
- cdylib (1): `lattice_embed`
- bin (2): `embed-drift` (requires `service`), `embed` (requires `service`)
- example (5): `basic_embed` (requires `bert`), `dump_parity_embeddings` (requires `bert`), `identity_load_time`, `prompt_router_vectors`, `similarity`
- test (15): `async_service`, `drift_api`, `embed_cli_image_args`, `embed_drift_baseline`, `embed_drift_cli`, `embed_parity_vs_hf`, `encoder_consumer`, `family_consumer`, `inference_dot_product_parity`, `integration`, `simd_edge_cases`, `simd_precision`, `token_report`, `tokenizer_parity_e2e`, `vision_single_file_real_model`
- bench (5): `embeddings`, `simd_bench`, `simd_opt_bench`, `simd` (requires `service`), `simsimd_comparison`

<!-- generated:layout:end -->

<!-- generated:stats:begin -->

### Statistics

Rust lines by kind (code, comment, blank; doc comments count as comment), test functions (`#[test]` and `#[<runtime>::test]` attributes), items declared `pub` (not `pub(crate)`; reachability through private modules is not resolved) and occurrences of the `unsafe` keyword outside comments and strings.

| Area        | Files | Code  | Comment | Blank | Tests | `pub` items | `unsafe` |
| ----------- | ----- | ----- | ------- | ----- | ----- | ----------- | -------- |
| `src/`      | 40    | 12180 | 1223    | 1013  | 233   | 166         | 0        |
| `tests/`    | 16    | 3528  | 469     | 472   | 129   | 0           | 0        |
| `benches/`  | 5     | 1731  | 288     | 369   | 0     | 0           | 0        |
| `examples/` | 5     | 372   | 91      | 68    | 0     | 0           | 0        |
| total       | 66    | 17811 | 2071    | 1922  | 362   | 166         | 0        |

Other tracked files (the README excluded):

| Extension | Files | Size      |
| --------- | ----- | --------- |
| `.json`   | 14    | 796.3 KiB |
| `.md`     | 8     | 129.1 KiB |
| `.mjs`    | 2     | 27.2 KiB  |
| `.toml`   | 2     | 12.6 KiB  |
| `.txt`    | 1     | 386 B     |

<!-- generated:stats:end -->

<!-- generated:docs:begin -->

### In-crate documentation

- [Changelog](CHANGELOG.md) (`CHANGELOG.md`)
- [lattice-embed — CONFIG.md](CONFIG.md) (`CONFIG.md`)
- [Design: lattice-embed](DESIGN.md) (`DESIGN.md`)
- [lattice-embed Benchmarks](benches/README.md) (`benches/README.md`)
- [lattice-embed extended documentation](docs/INDEX.md) (`docs/INDEX.md`)
- [lattice-embed architecture](docs/design.md) (`docs/design.md`)
- [Embedding models and cache](docs/model.md) (`docs/model.md`)
- [Embedding services](docs/service.md) (`docs/service.md`)

<!-- generated:docs:end -->

<!-- generated:features:begin -->

### Features

Default set: `bert`, `download`, `embeddinggemma2`, `image`, `parallel`, `tracing`. Each description is the first sentence of the comment above the feature in `Cargo.toml`.

- `aarch64-gemm`: Enables `lattice-compute?/aarch64-gemm`, `lattice-model-bert?/aarch64-gemm`, `lattice-model-qwen3-embedding?/aarch64-gemm`.
- `avx512`: Deprecated no-op: the AVX-512 VNNI int8 kernel this used to gate is now compiled unconditionally on x86_64 (runtime-dispatched via `SimdConfig::avx512vnni_enabled`, same pattern as the ungated f32 AVX-512F kernel in dot_product.rs) and no longer needs an opt-in Cargo feature. Enables nothing.
- `bert` (default): Enables `service`, `dep:lattice-model-bert`, `lattice-model-bert/f16`, `dep:lattice-weights`.
- `declared-patterns`: Loads a tokenizer file whose regex `Split` or `Replace` is not one the listed models declare. Enables `lattice-tokenizer?/declared-patterns`.
- `download` (default): First-use model downloads for the `embed` binary (its `--download-only` flag and the implicit fetch inside `BertModel::from_pretrained`). Enables `lattice-model-io?/download`, `lattice-model-bert?/download`, `lattice-model-qwen3-embedding?/download`.
- `embeddinggemma2` (default): One feature for each model family. Enables `service`, `dep:lattice-model-embeddinggemma2`.
- `image` (default): Feature forwards. Enables `lattice-model-qwen35?/image`, `lattice-model-embeddinggemma2?/image`.
- `metal-gpu`: Enables `lattice-model-qwen3-embedding?/metal-gpu`, `lattice-model-qwen35?/metal-gpu`, `lattice-model-embeddinggemma2?/metal-gpu`.
- `native`: All four families. Enables `embeddinggemma2`, `bert`, `qwen3-embedding`, `qwen35-vision`.
- `parallel` (default): Runs batches and large matrices on Rayon's shared thread pool. Enables `lattice-inference-core/parallel`.
- `qwen3-embedding`: Enables `service`, `dep:lattice-model-qwen3-embedding`.
- `qwen35-vision`: Enables `dep:lattice-model-qwen35`, `dep:lattice-arch`, `dep:lattice-compute`, `dep:lattice-tokenizer`, `dep:lattice-weights`.
- `service`: The part that the text families share. Enables `dep:lattice-arch`, `dep:lattice-compute`, `dep:lattice-model-io`, `dep:lattice-tokenizer`.
- `serving-support`: Internal synchronous directory access for the HTTP server and CLI. Enables `dep:lattice-model-bert`, `dep:lattice-weights`, `embeddinggemma2`, `lattice-model-embeddinggemma2/parallel`, `qwen3-embedding`.
- `tracing` (default): Log events of this crate and the Lattice crates below it, as `tracing` events. Enables `lattice-inference-core/tracing`.
- `wasm`: wasm-bindgen JS bindings (`LatticeEmbedder`) for building a browser-loadable `.wasm` module. Enables `bert`, `dep:wasm-bindgen`, `dep:console_error_panic_hook`.
- `x86-gemm`: Enables `lattice-compute?/x86-gemm`, `lattice-model-bert?/x86-gemm`, `lattice-model-qwen3-embedding?/x86-gemm`.

<!-- generated:features:end -->

<!-- generated:dependencies:begin -->

### Workspace dependencies

- Depends on: `lattice-arch` (optional, enabled by `qwen35-vision`, `service`), `lattice-compute` (optional, enabled by `qwen35-vision`, `service`; no default features), `lattice-inference-core`, `lattice-model-bert` (optional, enabled by `bert`, `serving-support`; no default features; features `std`), `lattice-model-embeddinggemma2` (optional, enabled by `embeddinggemma2`, `serving-support`; no default features), `lattice-model-io` (optional, enabled by `service`; no default features), `lattice-model-qwen3-embedding` (optional, enabled by `qwen3-embedding`; no default features), `lattice-model-qwen35` (optional, enabled by `qwen35-vision`; no default features; features `f16`), `lattice-simd`, `lattice-tokenizer` (optional, enabled by `qwen35-vision`, `service`; no default features), `lattice-weights` (optional, enabled by `bert`, `qwen35-vision`, `serving-support`)
- Dev-depends on: `lattice-embed` (features `native`), `lattice-inference` (no default features; features `bert`, `qwen3`, `std`, `test-utils`, `qwen35`), `lattice-metal-runtime` (features `metal-gpu`; only on `cfg(target_os = "macos")`), `lattice-model-embeddinggemma2` (no default features; features `test-utils`), `lattice-tokenizer` (no default features)
- Used by: `lattice-serve`
- Used in tests by: `lattice-embed`

<!-- generated:dependencies:end -->

<!-- generated:adrs:begin -->

### Architecture decisions

ADRs under `docs/adr/` and `docs/decisions/` that name `lattice-embed` or `crates/embed/`:

<details>
<summary>20 ADRs</summary>

- [ADR-013: lattice-embed as SIMD Foundation Layer](../../docs/adr/ADR-013-simd-foundation.md)
- [ADR-047: Paged KV Cache with Prefix Reuse](../../docs/adr/ADR-047-paged-kv-cache.md)
- [ADR-049: Vision Encoder Integration (Qwen-VL Path)](../../docs/adr/ADR-049-vision-encoder.md)
- [ADR-058: CPU Performance Regression Tracking in CI](../../docs/adr/ADR-058-cpu-perf-regression-ci.md)
- [ADR-064: CI Gate Taxonomy and Promotion Policy](../../docs/adr/ADR-064-ci-gate-taxonomy.md)
- [ADR-066: Output-Correctness Gate Architecture](../../docs/adr/ADR-066-output-correctness-gate-architecture.md)
- [ADR-080: Consolidation of Duplicated Numeric-Contract Helpers (Softmax, HTTP Serving, Decode Policy, GEMM Validation)](../../docs/adr/ADR-080-consolidation-duplicated-contracts.md)
- [ADR-087 Amendment 1 — open pull request population snapshot](../../docs/adr/ADR-087-amendment-1-population-snapshot.md)
- [ADR-087: bench-compare gate calibration, coverage, and admissible structural proof](../../docs/adr/ADR-087-bench-compare-gate-calibration-and-coverage.md)
- [ADR-103: Splitting lattice-inference into focused crates behind a facade](../../docs/adr/ADR-103-inference-crate-decomposition.md)
- [ADR-107: An opt-in bf16 weight store for the Qwen3.5 CPU path](../../docs/adr/ADR-107-cpu-bf16-weight-store.md)
- [ADR-ALIGNMENT-AUDIT: ADR Set Classification as of 2026-06-30](../../docs/adr/ADR-ALIGNMENT-AUDIT.md)
- [Architecture Decision Records](../../docs/adr/INDEX.md)
- [EMB0002: The embedding service and its cache](../../docs/decisions/EMB-embedding/0002-embedding-service/ADR.md)
- [EMB0003: The supported models and their settings](../../docs/decisions/EMB-embedding/0003-supported-models/ADR.md)
- [EMB0004: The name of a vector space, and normalization](../../docs/decisions/EMB-embedding/0004-name-of-a-vector-space/ADR.md)
- [EMB0005: Speed of encoding on the processor](../../docs/decisions/EMB-embedding/0005-speed-on-the-processor/ADR.md)
- [EMB0006: Products in 8 bits for BERT models on arm64](../../docs/decisions/EMB-embedding/0006-products-in-8-bits/ADR.md)
- [KRN0002: Comparing vectors, also compressed ones](../../docs/decisions/KRN-kernels/0002-comparing-vectors/ADR.md)
- [KRN0004: Accuracy and bad numbers in the kernels](../../docs/decisions/KRN-kernels/0004-accuracy-and-bad-numbers/ADR.md)

</details>

<!-- generated:adrs:end -->

<!-- generated:benchmarks:begin -->

### Benchmarks

The newest Criterion point estimates `bench-update.yml` stored on the `perf-baselines` branch, from the `simd` target. They come from GitHub-hosted runners and serve as trend data between commits, not as a performance claim; a claim needs a paired A/B (`make bench-compare`).

- `aarch64-linux`: commit `9e62a7ab1967`, recorded 2027-01-01T01:10:14+00:00
- `x86_64-linux`: commit `9e62a7ab1967`, recorded 2027-01-01T01:10:17+00:00

<details>
<summary>261 benchmarks</summary>

| Benchmark                                                         | `aarch64-linux` | `x86_64-linux` |
| ----------------------------------------------------------------- | --------------- | -------------- |
| `binary_cosine_distance/binary/1024`                              | 8.7 ns          | 63.2 ns        |
| `binary_cosine_distance/binary/1536`                              | 12.2 ns         | 93.5 ns        |
| `binary_cosine_distance/binary/384`                               | 4.2 ns          | 29.7 ns        |
| `binary_cosine_distance/binary/768`                               | 7.0 ns          | 49.3 ns        |
| `binary_cosine_distance/float32_simd/1024`                        | 151.2 ns        | 28.7 ns        |
| `binary_cosine_distance/float32_simd/1536`                        | 216.7 ns        | 40.8 ns        |
| `binary_cosine_distance/float32_simd/384`                         | 66.0 ns         | 15.0 ns        |
| `binary_cosine_distance/float32_simd/768`                         | 116.0 ns        | 22.7 ns        |
| `cached_embedding_delegate/native_wrong_model_disabled_64x4096`   | 162.0 ns        | 143.8 ns       |
| `embedding_cache_enabled/eviction`                                | 2.89 ms         | 1.50 ms        |
| `embedding_cache_enabled/four_single`                             | 54.51 ms        | 36.94 ms       |
| `embedding_cache_enabled/four_spread`                             | 11.80 ms        | 6.24 ms        |
| `embedding_cache_enabled/hit`                                     | 4.90 ms         | 4.17 ms        |
| `embedding_cache_enabled/mixed_7_of_8`                            | 5.19 ms         | 4.37 ms        |
| `embedding_cache_enabled/three_readers`                           | 11.57 ms        | 5.88 ms        |
| `int4_cosine_distance/float32_simd/1024`                          | 150.7 ns        | 29.0 ns        |
| `int4_cosine_distance/float32_simd/1536`                          | 216.6 ns        | 40.3 ns        |
| `int4_cosine_distance/float32_simd/384`                           | 65.9 ns         | 15.1 ns        |
| `int4_cosine_distance/float32_simd/768`                           | 116.4 ns        | 23.1 ns        |
| `int4_cosine_distance/int4/1024`                                  | 126.4 ns        | 192.6 ns       |
| `int4_cosine_distance/int4/1536`                                  | 185.2 ns        | 285.4 ns       |
| `int4_cosine_distance/int4/384`                                   | 52.0 ns         | 77.1 ns        |
| `int4_cosine_distance/int4/768`                                   | 97.6 ns         | 152.3 ns       |
| `int8_batch_cosine/float32_simd/10`                               | 608.5 ns        | 139.0 ns       |
| `int8_batch_cosine/float32_simd/100`                              | 6.04 µs         | 2.32 µs        |
| `int8_batch_cosine/float32_simd/1000`                             | 65.77 µs        | 31.51 µs       |
| `int8_batch_cosine/int8_loop/10`                                  | 110.1 ns        | 86.0 ns        |
| `int8_batch_cosine/int8_loop/100`                                 | 1.12 µs         | 898.0 ns       |
| `int8_batch_cosine/int8_loop/1000`                                | 11.26 µs        | 9.05 µs        |
| `int8_prepared_dot_product/per_call/1024`                         | 2.48 µs         | 826.1 ns       |
| `int8_prepared_dot_product/per_call/127`                          | 341.7 ns        | 126.0 ns       |
| `int8_prepared_dot_product/per_call/128`                          | 322.7 ns        | 115.1 ns       |
| `int8_prepared_dot_product/per_call/129`                          | 327.3 ns        | 116.7 ns       |
| `int8_prepared_dot_product/per_call/384`                          | 947.4 ns        | 324.9 ns       |
| `int8_prepared_dot_product/per_call/768`                          | 1.87 µs         | 630.4 ns       |
| `int8_prepared_dot_product/prepared/1024`                         | 28.9 ns         | 14.9 ns        |
| `int8_prepared_dot_product/prepared/127`                          | 11.0 ns         | 10.1 ns        |
| `int8_prepared_dot_product/prepared/128`                          | 6.7 ns          | 5.9 ns         |
| `int8_prepared_dot_product/prepared/129`                          | 11.7 ns         | 6.2 ns         |
| `int8_prepared_dot_product/prepared/384`                          | 14.9 ns         | 7.9 ns         |
| `int8_prepared_dot_product/prepared/768`                          | 23.7 ns         | 12.2 ns        |
| `int8_quantization/quantize/1024`                                 | 2.48 µs         | 841.2 ns       |
| `int8_quantization/quantize/1536`                                 | 3.70 µs         | 1.31 µs        |
| `int8_quantization/quantize/384`                                  | 956.4 ns        | 325.2 ns       |
| `int8_quantization/quantize/768`                                  | 1.87 µs         | 640.4 ns       |
| `int8_raw_dot_product/dot_product_i8/1024`                        | 28.7 ns         | 14.4 ns        |
| `int8_raw_dot_product/dot_product_i8/127`                         | 11.8 ns         | 9.7 ns         |
| `int8_raw_dot_product/dot_product_i8/128`                         | 6.2 ns          | 5.8 ns         |
| `int8_raw_dot_product/dot_product_i8/129`                         | 10.5 ns         | 6.0 ns         |
| `int8_raw_dot_product/dot_product_i8/384`                         | 15.2 ns         | 7.6 ns         |
| `int8_raw_dot_product/dot_product_i8/768`                         | 23.3 ns         | 12.2 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/1024`                    | 24.5 ns         | 12.9 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/127`                     | 10.0 ns         | 7.9 ns         |
| `int8_raw_dot_product/dot_product_i8_raw/128`                     | 6.8 ns          | 4.5 ns         |
| `int8_raw_dot_product/dot_product_i8_raw/129`                     | 5.9 ns          | 4.7 ns         |
| `int8_raw_dot_product/dot_product_i8_raw/384`                     | 12.8 ns         | 6.3 ns         |
| `int8_raw_dot_product/dot_product_i8_raw/768`                     | 19.6 ns         | 11.3 ns        |
| `int8_vs_float32_cosine/float32_simd/1024`                        | 149.5 ns        | 28.3 ns        |
| `int8_vs_float32_cosine/float32_simd/1536`                        | 215.2 ns        | 41.1 ns        |
| `int8_vs_float32_cosine/float32_simd/384`                         | 65.4 ns         | 14.9 ns        |
| `int8_vs_float32_cosine/float32_simd/768`                         | 115.1 ns        | 24.2 ns        |
| `int8_vs_float32_cosine/int8/1024`                                | 24.7 ns         | 15.8 ns        |
| `int8_vs_float32_cosine/int8/1536`                                | 35.5 ns         | 28.8 ns        |
| `int8_vs_float32_cosine/int8/384`                                 | 12.0 ns         | 9.0 ns         |
| `int8_vs_float32_cosine/int8/768`                                 | 20.0 ns         | 14.4 ns        |
| `memory_size/search_1000_float32`                                 | 61.48 µs        | 18.74 µs       |
| `memory_size/search_1000_int8`                                    | 10.35 µs        | 8.22 µs        |
| `simd_batch_cosine/scalar_loop/10`                                | 6.41 µs         | 4.72 µs        |
| `simd_batch_cosine/scalar_loop/100`                               | 64.15 µs        | 45.81 µs       |
| `simd_batch_cosine/scalar_loop/1000`                              | 644.07 µs       | 455.01 µs      |
| `simd_batch_cosine/simd_batch/10`                                 | 610.5 ns        | 142.3 ns       |
| `simd_batch_cosine/simd_batch/100`                                | 6.07 µs         | 2.36 µs        |
| `simd_batch_cosine/simd_batch/1000`                               | 65.71 µs        | 33.09 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_1000c`    | 147.24 µs       | 42.37 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_16c`      | 2.32 µs         | 611.6 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_256c`     | 37.09 µs        | 10.78 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_4c`       | 582.2 ns        | 145.1 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_64c`      | 9.28 µs         | 2.34 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_1000c`     | 62.18 µs        | 20.21 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_16c`       | 996.5 ns        | 271.0 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_256c`      | 15.88 µs        | 4.61 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_4c`        | 248.8 ns        | 74.4 ns        |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_64c`       | 3.98 µs         | 1.16 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_1000c`     | 113.82 µs       | 34.06 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_16c`       | 1.78 µs         | 525.2 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_256c`      | 28.55 µs        | 7.53 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_4c`        | 445.9 ns        | 113.9 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_64c`       | 7.14 µs         | 1.88 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_1000c`   | 146.02 µs       | 42.06 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_16c`     | 2.31 µs         | 594.2 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_256c`    | 36.81 µs        | 10.37 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_4c`      | 574.3 ns        | 135.5 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_64c`     | 9.23 µs         | 2.32 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_1000c`    | 61.11 µs        | 19.56 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_16c`      | 977.9 ns        | 229.4 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_256c`     | 15.61 µs        | 3.94 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_4c`       | 243.9 ns        | 63.2 ns        |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_64c`      | 3.90 µs         | 1.03 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_1000c`    | 112.87 µs       | 32.83 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_16c`      | 1.77 µs         | 496.8 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_256c`     | 28.25 µs        | 7.65 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_4c`       | 442.2 ns        | 104.8 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_64c`      | 7.08 µs         | 1.78 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_1000c` | 146.37 µs       | 42.13 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_16c`   | 2.32 µs         | 613.0 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_256c`  | 37.09 µs        | 10.08 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_4c`    | 583.4 ns        | 143.6 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_64c`   | 9.27 µs         | 2.34 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_1000c`  | 62.12 µs        | 19.19 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_16c`    | 997.5 ns        | 243.8 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_256c`   | 15.88 µs        | 4.15 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_4c`     | 248.6 ns        | 65.4 ns        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_64c`    | 3.98 µs         | 1.06 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_1000c`  | 113.67 µs       | 34.35 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_16c`    | 1.79 µs         | 518.5 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_256c`   | 28.55 µs        | 7.86 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_4c`     | 445.6 ns        | 115.0 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_64c`    | 7.14 µs         | 1.86 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_1000c`    | 86.57 µs        | 44.97 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_16c`      | 1.38 µs         | 604.2 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_256c`     | 21.57 µs        | 9.85 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_4c`       | 356.7 ns        | 133.6 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_64c`      | 5.40 µs         | 2.32 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_1000c`     | 32.81 µs        | 17.28 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_16c`       | 572.3 ns        | 199.8 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_256c`      | 8.42 µs         | 3.68 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_4c`        | 151.6 ns        | 53.6 ns        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_64c`       | 2.15 µs         | 929.1 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_1000c`     | 68.13 µs        | 35.26 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_16c`       | 1.07 µs         | 504.8 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_256c`      | 16.52 µs        | 7.13 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_4c`        | 275.9 ns        | 105.7 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_64c`       | 4.15 µs         | 1.80 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_1000c`       | 145.71 µs       | 42.00 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_16c`         | 2.31 µs         | 588.8 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_256c`        | 36.91 µs        | 10.67 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_4c`          | 574.9 ns        | 131.3 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_64c`         | 9.21 µs         | 2.23 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/384d_1000c`        | 60.86 µs        | 16.92 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_16c`          | 977.7 ns        | 218.9 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_256c`         | 15.62 µs        | 3.57 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/384d_4c`           | 243.6 ns        | 59.7 ns        |
| `simd_batch_cosine_normalized_query/simd_batch/384d_64c`          | 3.91 µs         | 937.7 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_1000c`        | 112.53 µs       | 32.98 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_16c`          | 1.77 µs         | 487.0 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_256c`         | 28.29 µs        | 7.21 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/768d_4c`           | 441.8 ns        | 105.1 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_64c`          | 7.09 µs         | 1.78 µs        |
| `simd_batch_dot_product/scalar_loop/10`                           | 2.14 µs         | 1.50 µs        |
| `simd_batch_dot_product/scalar_loop/100`                          | 21.32 µs        | 14.53 µs       |
| `simd_batch_dot_product/scalar_loop/1000`                         | 214.46 µs       | 146.97 µs      |
| `simd_batch_dot_product/simd_batch/10`                            | 356.7 ns        | 129.5 ns       |
| `simd_batch_dot_product/simd_batch/100`                           | 3.79 µs         | 2.25 µs        |
| `simd_batch_dot_product/simd_batch/1000`                          | 43.36 µs        | 31.01 µs       |
| `simd_cosine_similarity/scalar/1024`                              | 1.86 µs         | 1.31 µs        |
| `simd_cosine_similarity/scalar/1536`                              | 2.84 µs         | 2.00 µs        |
| `simd_cosine_similarity/scalar/384`                               | 663.3 ns        | 453.6 ns       |
| `simd_cosine_similarity/scalar/768`                               | 1.40 µs         | 958.2 ns       |
| `simd_cosine_similarity/simd/1024`                                | 150.0 ns        | 28.1 ns        |
| `simd_cosine_similarity/simd/1536`                                | 215.3 ns        | 43.0 ns        |
| `simd_cosine_similarity/simd/384`                                 | 65.5 ns         | 15.1 ns        |
| `simd_cosine_similarity/simd/768`                                 | 115.2 ns        | 24.1 ns        |
| `simd_dot_product/scalar/1024`                                    | 624.1 ns        | 442.0 ns       |
| `simd_dot_product/scalar/1536`                                    | 944.7 ns        | 683.6 ns       |
| `simd_dot_product/scalar/384`                                     | 223.8 ns        | 149.9 ns       |
| `simd_dot_product/scalar/768`                                     | 464.3 ns        | 327.1 ns       |
| `simd_dot_product/simd/1024`                                      | 88.8 ns         | 24.0 ns        |
| `simd_dot_product/simd/1536`                                      | 128.9 ns        | 35.5 ns        |
| `simd_dot_product/simd/384`                                       | 37.8 ns         | 9.4 ns         |
| `simd_dot_product/simd/768`                                       | 69.1 ns         | 18.3 ns        |
| `simd_euclidean_distance/scalar/1024`                             | 645.6 ns        | 453.4 ns       |
| `simd_euclidean_distance/scalar/1536`                             | 970.4 ns        | 689.5 ns       |
| `simd_euclidean_distance/scalar/384`                              | 250.6 ns        | 159.2 ns       |
| `simd_euclidean_distance/scalar/768`                              | 486.3 ns        | 329.9 ns       |
| `simd_euclidean_distance/simd/1024`                               | 130.0 ns        | 24.2 ns        |
| `simd_euclidean_distance/simd/1536`                               | 188.4 ns        | 36.0 ns        |
| `simd_euclidean_distance/simd/384`                                | 55.3 ns         | 12.6 ns        |
| `simd_euclidean_distance/simd/768`                                | 99.2 ns         | 23.8 ns        |
| `simd_manhattan_distance/scalar/1024`                             | 624.5 ns        | 442.7 ns       |
| `simd_manhattan_distance/scalar/1536`                             | 945.4 ns        | 682.2 ns       |
| `simd_manhattan_distance/scalar/384`                              | 224.5 ns        | 154.2 ns       |
| `simd_manhattan_distance/scalar/768`                              | 466.6 ns        | 330.3 ns       |
| `simd_manhattan_distance/simd/1024`                               | 115.1 ns        | 31.5 ns        |
| `simd_manhattan_distance/simd/1536`                               | 168.5 ns        | 45.9 ns        |
| `simd_manhattan_distance/simd/384`                                | 48.0 ns         | 12.5 ns        |
| `simd_manhattan_distance/simd/768`                                | 88.5 ns         | 24.2 ns        |
| `simd_normalize/scalar/1024`                                      | 718.7 ns        | 532.8 ns       |
| `simd_normalize/scalar/1536`                                      | 1.07 µs         | 797.4 ns       |
| `simd_normalize/scalar/384`                                       | 276.7 ns        | 200.7 ns       |
| `simd_normalize/scalar/768`                                       | 541.2 ns        | 397.0 ns       |
| `simd_normalize/simd/1024`                                        | 145.8 ns        | 79.9 ns        |
| `simd_normalize/simd/1536`                                        | 217.0 ns        | 116.4 ns       |
| `simd_normalize/simd/384`                                         | 70.2 ns         | 30.4 ns        |
| `simd_normalize/simd/768`                                         | 115.8 ns        | 63.0 ns        |
| `simd_normalized_cosine_fast_path/cosine_full/1024`               | 149.7 ns        | 28.0 ns        |
| `simd_normalized_cosine_fast_path/cosine_full/384`                | 65.5 ns         | 14.2 ns        |
| `simd_normalized_cosine_fast_path/cosine_full/768`                | 115.2 ns        | 22.6 ns        |
| `simd_normalized_cosine_fast_path/dot_product/1024`               | 89.0 ns         | 23.4 ns        |
| `simd_normalized_cosine_fast_path/dot_product/384`                | 38.2 ns         | 9.1 ns         |
| `simd_normalized_cosine_fast_path/dot_product/768`                | 69.2 ns         | 18.2 ns        |
| `simd_prepared_query_normalized_cosine/dot_product_loop/1024`     | 86.35 µs        | 46.40 µs       |
| `simd_prepared_query_normalized_cosine/dot_product_loop/384`      | 32.55 µs        | 20.48 µs       |
| `simd_prepared_query_normalized_cosine/dot_product_loop/768`      | 67.14 µs        | 36.44 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/1024` | 150.73 µs       | 50.08 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/384`  | 66.30 µs        | 19.82 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/768`  | 117.39 µs       | 34.18 µs       |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/1024`   | 150.67 µs       | 48.72 µs       |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/384`    | 66.29 µs        | 21.78 µs       |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/768`    | 117.57 µs       | 39.74 µs       |
| `simd_query_batch_dot_product/pair_loop/128d_16c`                 | 192.1 ns        | 82.0 ns        |
| `simd_query_batch_dot_product/pair_loop/128d_256c`                | 3.00 µs         | 1.50 µs        |
| `simd_query_batch_dot_product/pair_loop/128d_4c`                  | 57.8 ns         | 25.3 ns        |
| `simd_query_batch_dot_product/pair_loop/128d_64c`                 | 737.2 ns        | 350.4 ns       |
| `simd_query_batch_dot_product/pair_loop/384d_16c`                 | 572.9 ns        | 189.2 ns       |
| `simd_query_batch_dot_product/pair_loop/384d_256c`                | 8.40 µs         | 3.53 µs        |
| `simd_query_batch_dot_product/pair_loop/384d_4c`                  | 151.9 ns        | 46.7 ns        |
| `simd_query_batch_dot_product/pair_loop/384d_64c`                 | 2.15 µs         | 907.8 ns       |
| `simd_query_batch_dot_product/pair_loop/768d_16c`                 | 1.07 µs         | 461.9 ns       |
| `simd_query_batch_dot_product/pair_loop/768d_256c`                | 16.39 µs        | 7.87 µs        |
| `simd_query_batch_dot_product/pair_loop/768d_4c`                  | 276.0 ns        | 100.5 ns       |
| `simd_query_batch_dot_product/pair_loop/768d_64c`                 | 4.13 µs         | 1.84 µs        |
| `simd_query_batch_dot_product/simd_batch/128d_16c`                | 144.9 ns        | 60.4 ns        |
| `simd_query_batch_dot_product/simd_batch/128d_256c`               | 2.09 µs         | 1.20 µs        |
| `simd_query_batch_dot_product/simd_batch/128d_4c`                 | 42.4 ns         | 20.4 ns        |
| `simd_query_batch_dot_product/simd_batch/128d_64c`                | 545.0 ns        | 254.7 ns       |
| `simd_query_batch_dot_product/simd_batch/384d_16c`                | 386.4 ns        | 140.8 ns       |
| `simd_query_batch_dot_product/simd_batch/384d_256c`               | 6.01 µs         | 3.05 µs        |
| `simd_query_batch_dot_product/simd_batch/384d_4c`                 | 102.4 ns        | 38.8 ns        |
| `simd_query_batch_dot_product/simd_batch/384d_64c`                | 1.51 µs         | 758.5 ns       |
| `simd_query_batch_dot_product/simd_batch/768d_16c`                | 752.3 ns        | 375.0 ns       |
| `simd_query_batch_dot_product/simd_batch/768d_256c`               | 11.81 µs        | 6.30 µs        |
| `simd_query_batch_dot_product/simd_batch/768d_4c`                 | 192.8 ns        | 74.4 ns        |
| `simd_query_batch_dot_product/simd_batch/768d_64c`                | 2.96 µs         | 1.54 µs        |
| `simd_squared_euclidean_fast_path/euclidean_full/1024`            | 130.5 ns        | 24.0 ns        |
| `simd_squared_euclidean_fast_path/euclidean_full/384`             | 56.1 ns         | 10.2 ns        |
| `simd_squared_euclidean_fast_path/euclidean_full/768`             | 99.4 ns         | 18.2 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/1024`         | 130.8 ns        | 24.0 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/384`          | 55.9 ns         | 9.7 ns         |
| `simd_squared_euclidean_fast_path/squared_euclidean/768`          | 101.0 ns        | 18.2 ns        |
| `simd_throughput_384/cosine_similarity`                           | 65.5 ns         | 15.0 ns        |
| `simd_throughput_384/dot_product`                                 | 38.8 ns         | 12.3 ns        |
| `simd_throughput_384/euclidean_distance`                          | 55.8 ns         | 13.0 ns        |
| `simd_throughput_384/normalize`                                   | 122.2 ns        | 73.2 ns        |
| `tier_prepared_batch_sizes/int4_batch_prepared/10`                | 523.0 ns        | 760.2 ns       |
| `tier_prepared_batch_sizes/int4_batch_prepared/100`               | 5.05 µs         | 7.43 µs        |
| `tier_prepared_batch_sizes/int4_batch_prepared/1000`              | 50.33 µs        | 74.65 µs       |
| `tier_prepared_batch_sizes/int4_query_per_call/10`                | 9.37 µs         | 3.99 µs        |
| `tier_prepared_batch_sizes/int4_query_per_call/100`               | 93.45 µs        | 38.84 µs       |
| `tier_prepared_batch_sizes/int4_query_per_call/1000`              | 934.56 µs       | 387.23 µs      |
| `tier_prepared_batch_sizes/int8_batch_prepared/10`                | 121.4 ns        | 94.2 ns        |
| `tier_prepared_batch_sizes/int8_batch_prepared/100`               | 1.08 µs         | 904.5 ns       |
| `tier_prepared_batch_sizes/int8_batch_prepared/1000`              | 10.97 µs        | 8.52 µs        |
| `tier_prepared_batch_sizes/int8_query_per_call/10`                | 9.63 µs         | 3.25 µs        |
| `tier_prepared_batch_sizes/int8_query_per_call/100`               | 96.07 µs        | 32.18 µs       |
| `tier_prepared_batch_sizes/int8_query_per_call/1000`              | 960.41 µs       | 327.46 µs      |
| `tier_prepared_query/binary_query_once_1000`                      | 5.40 µs         | 29.73 µs       |
| `tier_prepared_query/binary_query_per_call_1000`                  | 1.08 ms         | 224.93 µs      |
| `tier_prepared_query/int4_query_once_1000`                        | 51.17 µs        | 76.19 µs       |
| `tier_prepared_query/int4_query_per_call_1000`                    | 940.22 µs       | 390.07 µs      |
| `tier_prepared_query/int8_query_once_1000`                        | 12.63 µs        | 9.90 µs        |
| `tier_prepared_query/int8_query_per_call_1000`                    | 949.36 µs       | 324.35 µs      |

</details>

<!-- generated:benchmarks:end -->
