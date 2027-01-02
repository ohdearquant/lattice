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
| `src/`      | 40    | 12273 | 1232    | 1019  | 235   | 166         | 0        |
| `tests/`    | 16    | 3528  | 469     | 472   | 129   | 0           | 0        |
| `benches/`  | 5     | 1731  | 288     | 369   | 0     | 0           | 0        |
| `examples/` | 5     | 372   | 91      | 68    | 0     | 0           | 0        |
| total       | 66    | 17904 | 2080    | 1928  | 364   | 166         | 0        |

Other tracked files (the README excluded):

| Extension | Files | Size      |
| --------- | ----- | --------- |
| `.json`   | 14    | 796.3 KiB |
| `.md`     | 8     | 129.9 KiB |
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

- `aarch64-linux`: commit `53fdf7d00528`, recorded 2027-01-02T10:22:44+00:00
- `x86_64-linux`: commit `53fdf7d00528`, recorded 2027-01-02T10:25:51+00:00

<details>
<summary>261 benchmarks</summary>

| Benchmark                                                         | `aarch64-linux` | `x86_64-linux` |
| ----------------------------------------------------------------- | --------------- | -------------- |
| `binary_cosine_distance/binary/1024`                              | 8.7 ns          | 115.9 ns       |
| `binary_cosine_distance/binary/1536`                              | 12.2 ns         | 165.5 ns       |
| `binary_cosine_distance/binary/384`                               | 4.2 ns          | 53.3 ns        |
| `binary_cosine_distance/binary/768`                               | 7.0 ns          | 91.0 ns        |
| `binary_cosine_distance/float32_simd/1024`                        | 149.5 ns        | 82.6 ns        |
| `binary_cosine_distance/float32_simd/1536`                        | 216.7 ns        | 113.4 ns       |
| `binary_cosine_distance/float32_simd/384`                         | 66.0 ns         | 45.9 ns        |
| `binary_cosine_distance/float32_simd/768`                         | 116.3 ns        | 70.6 ns        |
| `cached_embedding_delegate/native_wrong_model_disabled_64x4096`   | 161.5 ns        | 267.0 ns       |
| `embedding_cache_enabled/eviction`                                | 2.72 ms         | 2.52 ms        |
| `embedding_cache_enabled/four_single`                             | 53.67 ms        | 63.54 ms       |
| `embedding_cache_enabled/four_spread`                             | 11.95 ms        | 9.61 ms        |
| `embedding_cache_enabled/hit`                                     | 4.90 ms         | 7.01 ms        |
| `embedding_cache_enabled/mixed_7_of_8`                            | 5.19 ms         | 7.35 ms        |
| `embedding_cache_enabled/three_readers`                           | 10.90 ms        | 9.53 ms        |
| `int4_cosine_distance/float32_simd/1024`                          | 149.2 ns        | 86.9 ns        |
| `int4_cosine_distance/float32_simd/1536`                          | 216.9 ns        | 113.2 ns       |
| `int4_cosine_distance/float32_simd/384`                           | 66.8 ns         | 44.9 ns        |
| `int4_cosine_distance/float32_simd/768`                           | 116.4 ns        | 70.6 ns        |
| `int4_cosine_distance/int4/1024`                                  | 126.4 ns        | 303.8 ns       |
| `int4_cosine_distance/int4/1536`                                  | 185.2 ns        | 445.9 ns       |
| `int4_cosine_distance/int4/384`                                   | 51.9 ns         | 127.3 ns       |
| `int4_cosine_distance/int4/768`                                   | 97.6 ns         | 233.4 ns       |
| `int8_batch_cosine/float32_simd/10`                               | 610.3 ns        | 430.2 ns       |
| `int8_batch_cosine/float32_simd/100`                              | 6.06 µs         | 4.54 µs        |
| `int8_batch_cosine/float32_simd/1000`                             | 63.38 µs        | 53.84 µs       |
| `int8_batch_cosine/int8_loop/10`                                  | 110.3 ns        | 177.0 ns       |
| `int8_batch_cosine/int8_loop/100`                                 | 1.12 µs         | 1.78 µs        |
| `int8_batch_cosine/int8_loop/1000`                                | 11.30 µs        | 19.52 µs       |
| `int8_prepared_dot_product/per_call/1024`                         | 2.48 µs         | 1.62 µs        |
| `int8_prepared_dot_product/per_call/127`                          | 339.7 ns        | 245.1 ns       |
| `int8_prepared_dot_product/per_call/128`                          | 322.5 ns        | 244.9 ns       |
| `int8_prepared_dot_product/per_call/129`                          | 342.1 ns        | 247.7 ns       |
| `int8_prepared_dot_product/per_call/384`                          | 947.7 ns        | 628.5 ns       |
| `int8_prepared_dot_product/per_call/768`                          | 1.87 µs         | 1.22 µs        |
| `int8_prepared_dot_product/prepared/1024`                         | 29.1 ns         | 35.4 ns        |
| `int8_prepared_dot_product/prepared/127`                          | 11.0 ns         | 17.4 ns        |
| `int8_prepared_dot_product/prepared/128`                          | 7.5 ns          | 10.1 ns        |
| `int8_prepared_dot_product/prepared/129`                          | 7.4 ns          | 10.9 ns        |
| `int8_prepared_dot_product/prepared/384`                          | 15.1 ns         | 16.5 ns        |
| `int8_prepared_dot_product/prepared/768`                          | 23.6 ns         | 28.3 ns        |
| `int8_quantization/quantize/1024`                                 | 2.48 µs         | 1.56 µs        |
| `int8_quantization/quantize/1536`                                 | 3.70 µs         | 2.29 µs        |
| `int8_quantization/quantize/384`                                  | 954.9 ns        | 605.8 ns       |
| `int8_quantization/quantize/768`                                  | 1.87 µs         | 1.19 µs        |
| `int8_raw_dot_product/dot_product_i8/1024`                        | 28.5 ns         | 34.7 ns        |
| `int8_raw_dot_product/dot_product_i8/127`                         | 12.2 ns         | 17.1 ns        |
| `int8_raw_dot_product/dot_product_i8/128`                         | 6.2 ns          | 10.0 ns        |
| `int8_raw_dot_product/dot_product_i8/129`                         | 13.9 ns         | 10.6 ns        |
| `int8_raw_dot_product/dot_product_i8/384`                         | 16.8 ns         | 16.3 ns        |
| `int8_raw_dot_product/dot_product_i8/768`                         | 23.1 ns         | 28.3 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/1024`                    | 24.4 ns         | 30.8 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/127`                     | 10.6 ns         | 13.8 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/128`                     | 5.9 ns          | 7.3 ns         |
| `int8_raw_dot_product/dot_product_i8_raw/129`                     | 6.5 ns          | 7.6 ns         |
| `int8_raw_dot_product/dot_product_i8_raw/384`                     | 12.5 ns         | 13.2 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/768`                     | 20.0 ns         | 24.5 ns        |
| `int8_vs_float32_cosine/float32_simd/1024`                        | 149.7 ns        | 85.6 ns        |
| `int8_vs_float32_cosine/float32_simd/1536`                        | 215.3 ns        | 112.5 ns       |
| `int8_vs_float32_cosine/float32_simd/384`                         | 65.4 ns         | 44.9 ns        |
| `int8_vs_float32_cosine/float32_simd/768`                         | 115.2 ns        | 66.8 ns        |
| `int8_vs_float32_cosine/int8/1024`                                | 25.1 ns         | 38.9 ns        |
| `int8_vs_float32_cosine/int8/1536`                                | 35.6 ns         | 49.4 ns        |
| `int8_vs_float32_cosine/int8/384`                                 | 12.0 ns         | 19.2 ns        |
| `int8_vs_float32_cosine/int8/768`                                 | 20.3 ns         | 33.9 ns        |
| `memory_size/search_1000_float32`                                 | 61.41 µs        | 42.28 µs       |
| `memory_size/search_1000_int8`                                    | 10.35 µs        | 17.26 µs       |
| `simd_batch_cosine/scalar_loop/10`                                | 6.41 µs         | 9.86 µs        |
| `simd_batch_cosine/scalar_loop/100`                               | 64.15 µs        | 98.52 µs       |
| `simd_batch_cosine/scalar_loop/1000`                              | 643.25 µs       | 988.72 µs      |
| `simd_batch_cosine/simd_batch/10`                                 | 610.1 ns        | 419.4 ns       |
| `simd_batch_cosine/simd_batch/100`                                | 6.06 µs         | 4.56 µs        |
| `simd_batch_cosine/simd_batch/1000`                               | 63.65 µs        | 54.28 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_1000c`    | 146.16 µs       | 89.43 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_16c`      | 2.32 µs         | 1.34 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_256c`     | 37.08 µs        | 22.89 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_4c`       | 579.0 ns        | 329.9 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_64c`      | 9.28 µs         | 5.52 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_1000c`     | 62.18 µs        | 43.64 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_16c`       | 996.7 ns        | 690.0 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_256c`      | 15.90 µs        | 10.99 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_4c`        | 248.8 ns        | 176.6 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_64c`       | 3.98 µs         | 2.72 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_1000c`     | 113.98 µs       | 70.92 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_16c`       | 1.79 µs         | 1.08 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_256c`      | 28.55 µs        | 18.50 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_4c`        | 446.1 ns        | 272.7 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_64c`       | 7.14 µs         | 4.34 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_1000c`   | 145.16 µs       | 88.50 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_16c`     | 2.30 µs         | 1.32 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_256c`    | 36.83 µs        | 22.64 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_4c`      | 574.7 ns        | 324.6 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_64c`     | 9.24 µs         | 5.49 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_1000c`    | 61.18 µs        | 42.46 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_16c`      | 979.4 ns        | 663.8 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_256c`     | 15.71 µs        | 10.48 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_4c`       | 244.2 ns        | 171.0 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_64c`      | 3.92 µs         | 2.61 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_1000c`    | 113.53 µs       | 70.47 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_16c`      | 1.77 µs         | 1.07 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_256c`     | 28.33 µs        | 18.30 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_4c`       | 442.4 ns        | 265.0 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_64c`      | 7.09 µs         | 4.27 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_1000c` | 146.24 µs       | 90.19 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_16c`   | 2.32 µs         | 1.36 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_256c`  | 37.11 µs        | 22.89 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_4c`    | 579.1 ns        | 334.5 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_64c`   | 9.28 µs         | 5.54 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_1000c`  | 62.27 µs        | 42.89 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_16c`    | 998.5 ns        | 677.7 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_256c`   | 15.90 µs        | 10.90 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_4c`     | 248.7 ns        | 178.8 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_64c`    | 3.99 µs         | 2.68 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_1000c`  | 113.16 µs       | 71.64 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_16c`    | 1.79 µs         | 1.09 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_256c`   | 28.57 µs        | 18.36 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_4c`     | 445.9 ns        | 274.8 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_64c`    | 7.14 µs         | 4.35 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_1000c`    | 86.27 µs        | 76.11 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_16c`      | 1.38 µs         | 1.12 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_256c`     | 21.57 µs        | 19.91 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_4c`       | 356.4 ns        | 279.2 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_64c`      | 5.43 µs         | 4.62 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_1000c`     | 33.16 µs        | 32.39 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_16c`       | 573.9 ns        | 486.2 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_256c`      | 8.40 µs         | 7.95 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_4c`        | 152.2 ns        | 132.0 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_64c`       | 2.13 µs         | 1.96 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_1000c`     | 66.76 µs        | 58.45 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_16c`       | 1.06 µs         | 880.6 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_256c`      | 16.37 µs        | 15.08 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_4c`        | 275.8 ns        | 224.9 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_64c`       | 4.13 µs         | 3.52 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_1000c`       | 145.35 µs       | 88.38 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_16c`         | 2.31 µs         | 1.34 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_256c`        | 36.84 µs        | 22.57 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_4c`          | 574.8 ns        | 329.4 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_64c`         | 9.21 µs         | 5.44 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/384d_1000c`        | 61.27 µs        | 41.68 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_16c`          | 980.5 ns        | 669.2 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_256c`         | 15.71 µs        | 10.50 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_4c`           | 244.1 ns        | 170.6 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_64c`          | 3.93 µs         | 2.62 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/768d_1000c`        | 112.02 µs       | 70.60 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_16c`          | 1.79 µs         | 1.08 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/768d_256c`         | 28.40 µs        | 18.12 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_4c`           | 443.7 ns        | 268.6 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_64c`          | 7.09 µs         | 4.28 µs        |
| `simd_batch_dot_product/scalar_loop/10`                           | 2.14 µs         | 3.29 µs        |
| `simd_batch_dot_product/scalar_loop/100`                          | 21.34 µs        | 33.08 µs       |
| `simd_batch_dot_product/scalar_loop/1000`                         | 214.26 µs       | 336.99 µs      |
| `simd_batch_dot_product/simd_batch/10`                            | 356.7 ns        | 277.7 ns       |
| `simd_batch_dot_product/simd_batch/100`                           | 3.79 µs         | 3.78 µs        |
| `simd_batch_dot_product/simd_batch/1000`                          | 42.26 µs        | 46.95 µs       |
| `simd_cosine_similarity/scalar/1024`                              | 1.86 µs         | 2.79 µs        |
| `simd_cosine_similarity/scalar/1536`                              | 2.82 µs         | 4.22 µs        |
| `simd_cosine_similarity/scalar/384`                               | 663.5 ns        | 994.7 ns       |
| `simd_cosine_similarity/scalar/768`                               | 1.40 µs         | 2.08 µs        |
| `simd_cosine_similarity/simd/1024`                                | 149.9 ns        | 80.7 ns        |
| `simd_cosine_similarity/simd/1536`                                | 215.2 ns        | 113.5 ns       |
| `simd_cosine_similarity/simd/384`                                 | 65.4 ns         | 44.3 ns        |
| `simd_cosine_similarity/simd/768`                                 | 115.1 ns        | 66.9 ns        |
| `simd_dot_product/scalar/1024`                                    | 624.0 ns        | 934.7 ns       |
| `simd_dot_product/scalar/1536`                                    | 945.0 ns        | 1.41 µs        |
| `simd_dot_product/scalar/384`                                     | 223.8 ns        | 337.4 ns       |
| `simd_dot_product/scalar/768`                                     | 464.3 ns        | 695.5 ns       |
| `simd_dot_product/simd/1024`                                      | 89.1 ns         | 63.7 ns        |
| `simd_dot_product/simd/1536`                                      | 128.8 ns        | 94.6 ns        |
| `simd_dot_product/simd/384`                                       | 37.5 ns         | 28.6 ns        |
| `simd_dot_product/simd/768`                                       | 69.3 ns         | 40.2 ns        |
| `simd_euclidean_distance/scalar/1024`                             | 644.9 ns        | 941.1 ns       |
| `simd_euclidean_distance/scalar/1536`                             | 969.7 ns        | 1.42 µs        |
| `simd_euclidean_distance/scalar/384`                              | 250.9 ns        | 344.0 ns       |
| `simd_euclidean_distance/scalar/768`                              | 488.0 ns        | 702.1 ns       |
| `simd_euclidean_distance/simd/1024`                               | 130.0 ns        | 79.8 ns        |
| `simd_euclidean_distance/simd/1536`                               | 187.4 ns        | 93.9 ns        |
| `simd_euclidean_distance/simd/384`                                | 56.5 ns         | 34.8 ns        |
| `simd_euclidean_distance/simd/768`                                | 98.8 ns         | 63.6 ns        |
| `simd_manhattan_distance/scalar/1024`                             | 621.3 ns        | 937.5 ns       |
| `simd_manhattan_distance/scalar/1536`                             | 943.7 ns        | 1.42 µs        |
| `simd_manhattan_distance/scalar/384`                              | 222.7 ns        | 340.7 ns       |
| `simd_manhattan_distance/scalar/768`                              | 464.6 ns        | 699.1 ns       |
| `simd_manhattan_distance/simd/1024`                               | 115.3 ns        | 55.0 ns        |
| `simd_manhattan_distance/simd/1536`                               | 168.6 ns        | 89.9 ns        |
| `simd_manhattan_distance/simd/384`                                | 47.9 ns         | 29.8 ns        |
| `simd_manhattan_distance/simd/768`                                | 88.5 ns         | 49.7 ns        |
| `simd_normalize/scalar/1024`                                      | 716.9 ns        | 1.06 µs        |
| `simd_normalize/scalar/1536`                                      | 1.07 µs         | 1.58 µs        |
| `simd_normalize/scalar/384`                                       | 276.9 ns        | 399.1 ns       |
| `simd_normalize/scalar/768`                                       | 539.6 ns        | 790.3 ns       |
| `simd_normalize/simd/1024`                                        | 144.4 ns        | 152.0 ns       |
| `simd_normalize/simd/1536`                                        | 207.6 ns        | 211.7 ns       |
| `simd_normalize/simd/384`                                         | 70.7 ns         | 69.4 ns        |
| `simd_normalize/simd/768`                                         | 113.5 ns        | 121.0 ns       |
| `simd_normalized_cosine_fast_path/cosine_full/1024`               | 149.6 ns        | 82.4 ns        |
| `simd_normalized_cosine_fast_path/cosine_full/384`                | 65.3 ns         | 44.9 ns        |
| `simd_normalized_cosine_fast_path/cosine_full/768`                | 115.1 ns        | 69.9 ns        |
| `simd_normalized_cosine_fast_path/dot_product/1024`               | 88.6 ns         | 63.7 ns        |
| `simd_normalized_cosine_fast_path/dot_product/384`                | 38.7 ns         | 33.5 ns        |
| `simd_normalized_cosine_fast_path/dot_product/768`                | 69.3 ns         | 58.8 ns        |
| `simd_prepared_query_normalized_cosine/dot_product_loop/1024`     | 85.48 µs        | 68.24 µs       |
| `simd_prepared_query_normalized_cosine/dot_product_loop/384`      | 32.84 µs        | 32.18 µs       |
| `simd_prepared_query_normalized_cosine/dot_product_loop/768`      | 67.38 µs        | 60.50 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/1024` | 151.34 µs       | 92.66 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/384`  | 66.48 µs        | 46.55 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/768`  | 117.82 µs       | 73.31 µs       |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/1024`   | 150.34 µs       | 92.76 µs       |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/384`    | 66.53 µs        | 46.31 µs       |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/768`    | 117.75 µs       | 72.28 µs       |
| `simd_query_batch_dot_product/pair_loop/128d_16c`                 | 196.2 ns        | 227.3 ns       |
| `simd_query_batch_dot_product/pair_loop/128d_256c`                | 3.00 µs         | 3.59 µs        |
| `simd_query_batch_dot_product/pair_loop/128d_4c`                  | 57.9 ns         | 63.8 ns        |
| `simd_query_batch_dot_product/pair_loop/128d_64c`                 | 740.1 ns        | 911.8 ns       |
| `simd_query_batch_dot_product/pair_loop/384d_16c`                 | 568.5 ns        | 488.7 ns       |
| `simd_query_batch_dot_product/pair_loop/384d_256c`                | 8.41 µs         | 8.07 µs        |
| `simd_query_batch_dot_product/pair_loop/384d_4c`                  | 151.1 ns        | 128.0 ns       |
| `simd_query_batch_dot_product/pair_loop/384d_64c`                 | 2.14 µs         | 1.95 µs        |
| `simd_query_batch_dot_product/pair_loop/768d_16c`                 | 1.07 µs         | 879.8 ns       |
| `simd_query_batch_dot_product/pair_loop/768d_256c`                | 16.50 µs        | 14.95 µs       |
| `simd_query_batch_dot_product/pair_loop/768d_4c`                  | 275.7 ns        | 225.2 ns       |
| `simd_query_batch_dot_product/pair_loop/768d_64c`                 | 4.14 µs         | 3.51 µs        |
| `simd_query_batch_dot_product/simd_batch/128d_16c`                | 144.2 ns        | 125.6 ns       |
| `simd_query_batch_dot_product/simd_batch/128d_256c`               | 2.09 µs         | 2.02 µs        |
| `simd_query_batch_dot_product/simd_batch/128d_4c`                 | 42.5 ns         | 40.5 ns        |
| `simd_query_batch_dot_product/simd_batch/128d_64c`                | 542.7 ns        | 501.8 ns       |
| `simd_query_batch_dot_product/simd_batch/384d_16c`                | 387.2 ns        | 253.7 ns       |
| `simd_query_batch_dot_product/simd_batch/384d_256c`               | 5.98 µs         | 5.80 µs        |
| `simd_query_batch_dot_product/simd_batch/384d_4c`                 | 102.6 ns        | 70.6 ns        |
| `simd_query_batch_dot_product/simd_batch/384d_64c`                | 1.51 µs         | 1.14 µs        |
| `simd_query_batch_dot_product/simd_batch/768d_16c`                | 750.8 ns        | 542.1 ns       |
| `simd_query_batch_dot_product/simd_batch/768d_256c`               | 11.81 µs        | 11.44 µs       |
| `simd_query_batch_dot_product/simd_batch/768d_4c`                 | 193.0 ns        | 141.0 ns       |
| `simd_query_batch_dot_product/simd_batch/768d_64c`                | 2.96 µs         | 2.25 µs        |
| `simd_squared_euclidean_fast_path/euclidean_full/1024`            | 128.7 ns        | 67.4 ns        |
| `simd_squared_euclidean_fast_path/euclidean_full/384`             | 55.9 ns         | 34.6 ns        |
| `simd_squared_euclidean_fast_path/euclidean_full/768`             | 98.3 ns         | 63.5 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/1024`         | 128.4 ns        | 62.5 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/384`          | 56.1 ns         | 30.2 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/768`          | 100.6 ns        | 58.7 ns        |
| `simd_throughput_384/cosine_similarity`                           | 65.4 ns         | 43.7 ns        |
| `simd_throughput_384/dot_product`                                 | 37.4 ns         | 28.6 ns        |
| `simd_throughput_384/euclidean_distance`                          | 56.5 ns         | 34.7 ns        |
| `simd_throughput_384/normalize`                                   | 117.8 ns        | 98.1 ns        |
| `tier_prepared_batch_sizes/int4_batch_prepared/10`                | 522.8 ns        | 1.26 µs        |
| `tier_prepared_batch_sizes/int4_batch_prepared/100`               | 5.05 µs         | 12.42 µs       |
| `tier_prepared_batch_sizes/int4_batch_prepared/1000`              | 50.34 µs        | 124.31 µs      |
| `tier_prepared_batch_sizes/int4_query_per_call/10`                | 9.36 µs         | 7.31 µs        |
| `tier_prepared_batch_sizes/int4_query_per_call/100`               | 93.36 µs        | 72.78 µs       |
| `tier_prepared_batch_sizes/int4_query_per_call/1000`              | 933.65 µs       | 729.04 µs      |
| `tier_prepared_batch_sizes/int8_batch_prepared/10`                | 121.2 ns        | 195.0 ns       |
| `tier_prepared_batch_sizes/int8_batch_prepared/100`               | 1.08 µs         | 1.79 µs        |
| `tier_prepared_batch_sizes/int8_batch_prepared/1000`              | 10.95 µs        | 18.21 µs       |
| `tier_prepared_batch_sizes/int8_query_per_call/10`                | 9.64 µs         | 6.30 µs        |
| `tier_prepared_batch_sizes/int8_query_per_call/100`               | 96.13 µs        | 62.96 µs       |
| `tier_prepared_batch_sizes/int8_query_per_call/1000`              | 961.37 µs       | 629.90 µs      |
| `tier_prepared_query/binary_query_once_1000`                      | 5.40 µs         | 52.49 µs       |
| `tier_prepared_query/binary_query_per_call_1000`                  | 1.08 ms         | 460.75 µs      |
| `tier_prepared_query/int4_query_once_1000`                        | 51.17 µs        | 126.31 µs      |
| `tier_prepared_query/int4_query_per_call_1000`                    | 943.96 µs       | 737.53 µs      |
| `tier_prepared_query/int8_query_once_1000`                        | 12.64 µs        | 20.34 µs       |
| `tier_prepared_query/int8_query_per_call_1000`                    | 949.98 µs       | 629.64 µs      |

</details>

<!-- generated:benchmarks:end -->
