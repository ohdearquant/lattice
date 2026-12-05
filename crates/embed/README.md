# lattice-embed

Vector embedding generation with SIMD-accelerated operations for semantic search and
similarity matching.

## Features

- **Native Embeddings**: Generate embeddings locally using pure Rust inference (no ONNX, no Python)
- **SIMD Acceleration**: AVX2/AVX-512/NEON optimized vector operations (12.6x for 384-dim cosine on an Apple M4)
- **LRU Cache**: SHA-256-based caching to avoid recomputation
- **Async API**: Full async/await support with tokio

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

4x memory reduction with ~99% accuracy:

```rust
use lattice_embed::simd::QuantizedVector;

let v = vec![0.1, 0.2, 0.3, /* ... */];
let q = QuantizedVector::from_f32(&v);

// Compare quantized vectors directly
let sim = q.cosine_similarity(&other_quantized);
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

| Feature     | Default | Description                                                                                                                                                                                                                         |
| ----------- | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `native`    | Yes     | Enable local embedding via pure Rust inference                                                                                                                                                                                      |
| `image`     | Yes     | PNG/JPEG decoding for vision embeddings (implies `native`)                                                                                                                                                                          |
| `download`  | Yes     | First-use model downloads (implies `native`)                                                                                                                                                                                        |
| `wasm`      | No      | wasm-bindgen JS bindings for a browser-loadable `.wasm` module                                                                                                                                                                      |
| `metal-gpu` | No      | Enables `lattice-inference/metal-gpu`                                                                                                                                                                                               |
| `avx512`    | No      | Deprecated no-op — the AVX-512 VNNI int8 kernel is compiled unconditionally on stable x86_64 and is selected at runtime only when AVX-512F/BW/VNNI are all detected; otherwise AVX2 or scalar runs; kept for manifest compatibility |
| `local`     | No      | Deprecated no-op — gated a bench module for a service removed long ago; kept for manifest compatibility                                                                                                                             |

```toml
[dependencies]
lattice-embed = { version = "0.12", default-features = false }  # SIMD only
lattice-embed = { version = "0.12" }  # Full (native + SIMD)
```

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

```rust
#[async_trait]
pub trait EmbeddingService: Send + Sync {
    async fn embed(&self, texts: &[String], model: EmbeddingModel) -> Result<Vec<Vec<f32>>>;
    async fn embed_one(&self, text: &str, model: EmbeddingModel) -> Result<Vec<f32>>;
    fn supports_model(&self, model: EmbeddingModel) -> bool;
    fn name(&self) -> &'static str;
}
```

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

- Version: `0.20.2`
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
<summary><code>src/</code>: 34 files</summary>

- `backfill/`
  - `coordinator.rs`: Coordinates an embedding backfill above the migration state machine.
  - `mod.rs`: Public API for model-migration backfills.
  - `tests.rs`: Tests for the backfill module.
  - `types.rs`: Defines migration-time routing decisions and backfill configuration.
- `bin/`
  - `embed-drift.rs`: Command-line embedding drift check and frozen-baseline updater.
  - `embed.rs`: CLI tool for generating text embeddings using lattice-embed.
- `cache.rs`: In-memory embedding cache with sharded LRU eviction.
- `cache/`
  - `tests.rs`
- `drift.rs`: Frozen-baseline embedding drift comparison.
- `error.rs`: Errors returned by embedding, model configuration, and prepared SIMD-dispatch operations.
- `lib.rs`: lattice-embed
- `migration/`
  - `controller.rs`: Executes lifecycle transitions and progress accounting for one migration.
  - `mod.rs`: Public API for the embedding-model migration state machine.
  - `tests.rs`: Tests for the migration module.
  - `types.rs`: Defines migration plans, states, progress snapshots, skip reasons, and errors.
- `model.rs`: Embedding model selection, runtime dimensions, and load provenance.
- `model/`
  - `tests.rs`
- `service/`
  - `cached.rs`: Native-only LRU wrapper for an `EmbeddingService`.
  - `cached/`
    - `tests.rs`
  - `mod.rs`: Async embedding-service contract and native implementations.
  - `native.rs`: Native, pure-Rust embedding service backed by the lattice model-family crates.
  - `native/`
    - `identity.rs`: Declared native output identities bound to the successful load.
    - `identity/`
      - `gemma.rs`
      - `gemma_fixture.rs`: Tiny synthetic EmbeddingGemma checkpoint for native identity tests.
      - `gemma_tests.rs`
      - `qwen.rs`
      - `qwen_tests.rs`
      - `tests.rs`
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
- bin (2): `embed-drift` (requires `native`), `embed` (requires `native`)
- example (4): `basic_embed` (requires `native`), `dump_parity_embeddings` (requires `native`), `prompt_router_vectors`, `similarity`
- test (14): `drift_api`, `embed_cli_image_args`, `embed_drift_baseline`, `embed_drift_cli`, `embed_parity_vs_hf`, `encoder_consumer`, `family_consumer`, `inference_dot_product_parity`, `integration`, `simd_edge_cases`, `simd_precision`, `token_report`, `tokenizer_parity_e2e`, `vision_single_file_real_model`
- bench (5): `embeddings`, `simd_bench`, `simd_opt_bench`, `simd` (requires `native`), `simsimd_comparison`

<!-- generated:layout:end -->

<!-- generated:stats:begin -->

### Statistics

Rust lines by kind (code, comment, blank; doc comments count as comment), test functions (`#[test]` and `#[<runtime>::test]` attributes), items declared `pub` (not `pub(crate)`; reachability through private modules is not resolved) and occurrences of the `unsafe` keyword outside comments and strings.

| Area        | Files | Code  | Comment | Blank | Tests | `pub` items | `unsafe` |
| ----------- | ----- | ----- | ------- | ----- | ----- | ----------- | -------- |
| `src/`      | 34    | 12212 | 1460    | 1126  | 290   | 194         | 13       |
| `tests/`    | 14    | 2914  | 509     | 472   | 110   | 0           | 1        |
| `benches/`  | 5     | 1616  | 286     | 366   | 0     | 0           | 0        |
| `examples/` | 4     | 343   | 79      | 64    | 0     | 0           | 0        |
| total       | 57    | 17085 | 2334    | 2028  | 400   | 194         | 14       |

Other tracked files (the README excluded):

| Extension | Files | Size      |
| --------- | ----- | --------- |
| `.json`   | 11    | 576.8 KiB |
| `.md`     | 10    | 145.0 KiB |
| `.mjs`    | 2     | 25.6 KiB  |
| `.toml`   | 2     | 12.2 KiB  |
| `.txt`    | 1     | 386 B     |

<!-- generated:stats:end -->

<!-- generated:docs:begin -->

### In-crate documentation

- [Changelog](CHANGELOG.md) (`CHANGELOG.md`)
- [lattice-embed — CONFIG.md](CONFIG.md) (`CONFIG.md`)
- [Design: lattice-embed](DESIGN.md) (`DESIGN.md`)
- [lattice-embed Benchmarks](benches/README.md) (`benches/README.md`)
- [lattice-embed extended documentation](docs/INDEX.md) (`docs/INDEX.md`)
- [Embedding backfill](docs/backfill.md) (`docs/backfill.md`)
- [lattice-embed architecture](docs/design.md) (`docs/design.md`)
- [Embedding migration controller](docs/migration.md) (`docs/migration.md`)
- [Embedding models and cache](docs/model.md) (`docs/model.md`)
- [Embedding services](docs/service.md) (`docs/service.md`)

<!-- generated:docs:end -->

<!-- generated:features:begin -->

### Features

Default set: `download`, `image`, `native`. Each description is the first sentence of the comment above the feature in `Cargo.toml`.

- `avx512`: Deprecated no-op: the AVX-512 VNNI int8 kernel this used to gate is now compiled unconditionally on x86_64 (runtime-dispatched via `SimdConfig::avx512vnni_enabled`, same pattern as the ungated f32 AVX-512F kernel in dot_product.rs) and no longer needs an opt-in Cargo feature. Enables nothing.
- `download` (default): First-use model downloads for the native `embed` binary (its `--download-only` flag and the implicit fetch inside `BertModel::from_pretrained`). Enables `native`, `lattice-model-bert/download`, `lattice-model-qwen3-embedding/download`.
- `image` (default): Feature forwards. Enables `native`, `lattice-model-qwen35/image`, `lattice-model-embeddinggemma2/image`.
- `local`: Deprecated no-op: gated a bench module for a service removed long ago, but the feature is part of the published 0.4.x surface (removing it would break manifests that list it). Enables nothing.
- `metal-gpu`: Enables `lattice-model-qwen3-embedding/metal-gpu`, `lattice-model-qwen35/metal-gpu`, `lattice-model-embeddinggemma2/metal-gpu`.
- `native` (default): Enables `dep:lattice-model-bert`, `dep:lattice-model-qwen3-embedding`, `dep:lattice-model-qwen35`, `dep:lattice-model-embeddinggemma2`, `dep:lattice-compute`, `dep:lattice-inference-core`, `dep:lattice-arch`, `dep:lattice-tokenizer`, `dep:lattice-weights`.
- `wasm`: wasm-bindgen JS bindings (`LatticeEmbedder`) for building a browser-loadable `.wasm` module. Enables `native`, `dep:wasm-bindgen`, `dep:console_error_panic_hook`.
- `x86-gemm`: Enables `lattice-compute/x86-gemm`, `lattice-model-bert/x86-gemm`, `lattice-model-qwen3-embedding/x86-gemm`.

<!-- generated:features:end -->

<!-- generated:dependencies:begin -->

### Workspace dependencies

- Depends on: `lattice-arch` (optional, enabled by `native`), `lattice-compute` (optional, enabled by `native`, `x86-gemm`), `lattice-inference-core` (optional, enabled by `native`), `lattice-model-bert` (optional, enabled by `download`, `native`, `x86-gemm`; no default features; features `std`, `f16`), `lattice-model-embeddinggemma2` (optional, enabled by `image`, `metal-gpu`, `native`), `lattice-model-qwen3-embedding` (optional, enabled by `download`, `metal-gpu`, `native`, `x86-gemm`; no default features), `lattice-model-qwen35` (optional, enabled by `image`, `metal-gpu`, `native`; features `f16`), `lattice-simd`, `lattice-tokenizer` (optional, enabled by `native`), `lattice-weights` (optional, enabled by `native`; features `f16`)
- Dev-depends on: `lattice-inference` (no default features; features `bert`, `qwen3`, `std`, `test-utils`, `qwen35`), `lattice-metal-runtime` (features `metal-gpu`; only on `cfg(target_os = "macos")`), `lattice-tokenizer`, `lattice-transport`
- Used by: no other crate in this workspace

<!-- generated:dependencies:end -->

<!-- generated:adrs:begin -->

### Architecture decisions

ADRs under `docs/adr/` that name `lattice-embed` or `crates/embed/`:

<details>
<summary>25 ADRs</summary>

- [ADR-012: Runtime SIMD Detection Strategy](../../docs/adr/ADR-012-simd-strategy.md)
- [ADR-013: lattice-embed as SIMD Foundation Layer](../../docs/adr/ADR-013-simd-foundation.md)
- [ADR-014: Embedding Service](../../docs/adr/ADR-014-embedding-service.md)
- [ADR-015: Sharded LRU Embedding Cache](../../docs/adr/ADR-015-embedding-cache.md)
- [ADR-016: Embedding Model Variants](../../docs/adr/ADR-016-model-variants.md)
- [ADR-017: NativeEmbeddingService Orchestration](../../docs/adr/ADR-017-native-embedding-service.md)
- [ADR-018: Quantized Vector Tiers](../../docs/adr/ADR-018-quantized-vectors.md)
- [ADR-019: Backfill and Migration Pipeline](../../docs/adr/ADR-019-backfill-pipeline.md)
- [ADR-047: Paged KV Cache with Prefix Reuse](../../docs/adr/ADR-047-paged-kv-cache.md)
- [ADR-049: Vision Encoder Integration (Qwen-VL Path)](../../docs/adr/ADR-049-vision-encoder.md)
- [ADR-058: CPU Performance Regression Tracking in CI](../../docs/adr/ADR-058-cpu-perf-regression-ci.md)
- [ADR-064: CI Gate Taxonomy and Promotion Policy](../../docs/adr/ADR-064-ci-gate-taxonomy.md)
- [ADR-066: Output-Correctness Gate Architecture](../../docs/adr/ADR-066-output-correctness-gate-architecture.md)
- [ADR-070: CPU Embedding Performance: Fused Batched Encode and the ONNX Parity Gate](../../docs/adr/ADR-070-cpu-embedding-batched-encode.md)
- [ADR-080: Consolidation of Duplicated Numeric-Contract Helpers (Softmax, HTTP Serving, Decode Policy, GEMM Validation)](../../docs/adr/ADR-080-consolidation-duplicated-contracts.md)
- [ADR-083: Backward SIMD Dispatch Contract](../../docs/adr/ADR-083-backward-simd-dispatch.md)
- [ADR-085: Explicit Quantization SIMD Dispatch](../../docs/adr/ADR-085-explicit-quantization-simd.md)
- [ADR-087 Amendment 1 — open pull request population snapshot](../../docs/adr/ADR-087-amendment-1-population-snapshot.md)
- [ADR-087: bench-compare gate calibration, coverage, and admissible structural proof](../../docs/adr/ADR-087-bench-compare-gate-calibration-and-coverage.md)
- [ADR-088: Sealed Native Embedding Preparation and Attestation](../../docs/adr/ADR-088-sealed-native-embedding-attestation.md)
- [ADR-099: Linux CPU Embedding GEMM, Parallel Execution, and Resource Budgets](../../docs/adr/ADR-099-linux-cpu-embedding-gemm-threading-budget.md)
- [ADR-103: Splitting lattice-inference into focused crates behind a facade](../../docs/adr/ADR-103-inference-crate-decomposition.md)
- [ADR-104: Embedding Vector-Space Identity](../../docs/adr/ADR-104-embedding-vector-space-identity.md)
- [ADR-ALIGNMENT-AUDIT: ADR Set Classification as of 2026-06-30](../../docs/adr/ADR-ALIGNMENT-AUDIT.md)
- [Architecture Decision Records](../../docs/adr/INDEX.md)

</details>

<!-- generated:adrs:end -->

<!-- generated:benchmarks:begin -->

### Benchmarks

The newest Criterion point estimates `bench-update.yml` stored on the `perf-baselines` branch, from the `simd` target. They come from GitHub-hosted runners and serve as trend data between commits, not as a performance claim; a claim needs a paired A/B (`make bench-compare`).

- `aarch64-linux`: commit `2997af698559`, recorded 2026-12-05T11:50:50+00:00
- `x86_64-linux`: commit `2997af698559`, recorded 2026-12-05T11:51:32+00:00

<details>
<summary>255 benchmarks</summary>

| Benchmark                                                         | `aarch64-linux` | `x86_64-linux` |
| ----------------------------------------------------------------- | --------------- | -------------- |
| `binary_cosine_distance/binary/1024`                              | 10.9 ns         | 90.1 ns        |
| `binary_cosine_distance/binary/1536`                              | 15.7 ns         | 129.9 ns       |
| `binary_cosine_distance/binary/384`                               | 5.5 ns          | 40.8 ns        |
| `binary_cosine_distance/binary/768`                               | 9.2 ns          | 70.4 ns        |
| `binary_cosine_distance/float32_simd/1024`                        | 129.2 ns        | 54.1 ns        |
| `binary_cosine_distance/float32_simd/1536`                        | 186.8 ns        | 75.1 ns        |
| `binary_cosine_distance/float32_simd/384`                         | 59.3 ns         | 22.1 ns        |
| `binary_cosine_distance/float32_simd/768`                         | 101.1 ns        | 43.5 ns        |
| `cached_embedding_delegate/native_wrong_model_disabled_64x4096`   | 235.9 ns        | 179.7 ns       |
| `int4_cosine_distance/float32_simd/1024`                          | 129.2 ns        | 54.3 ns        |
| `int4_cosine_distance/float32_simd/1536`                          | 186.6 ns        | 75.1 ns        |
| `int4_cosine_distance/float32_simd/384`                           | 59.5 ns         | 22.3 ns        |
| `int4_cosine_distance/float32_simd/768`                           | 101.3 ns        | 43.5 ns        |
| `int4_cosine_distance/int4/1024`                                  | 126.9 ns        | 298.9 ns       |
| `int4_cosine_distance/int4/1536`                                  | 182.8 ns        | 443.0 ns       |
| `int4_cosine_distance/int4/384`                                   | 56.2 ns         | 117.1 ns       |
| `int4_cosine_distance/int4/768`                                   | 98.5 ns         | 225.4 ns       |
| `int8_batch_cosine/float32_simd/10`                               | 573.5 ns        | 220.9 ns       |
| `int8_batch_cosine/float32_simd/100`                              | 6.89 µs         | 3.08 µs        |
| `int8_batch_cosine/float32_simd/1000`                             | 88.34 µs        | 87.99 µs       |
| `int8_batch_cosine/int8_loop/10`                                  | 177.1 ns        | 154.5 ns       |
| `int8_batch_cosine/int8_loop/100`                                 | 1.82 µs         | 1.53 µs        |
| `int8_batch_cosine/int8_loop/1000`                                | 21.55 µs        | 15.57 µs       |
| `int8_prepared_dot_product/per_call/1024`                         | 2.45 µs         | 1.25 µs        |
| `int8_prepared_dot_product/per_call/127`                          | 357.9 ns        | 222.0 ns       |
| `int8_prepared_dot_product/per_call/128`                          | 338.7 ns        | 196.2 ns       |
| `int8_prepared_dot_product/per_call/129`                          | 344.6 ns        | 201.0 ns       |
| `int8_prepared_dot_product/per_call/384`                          | 953.0 ns        | 486.7 ns       |
| `int8_prepared_dot_product/per_call/768`                          | 1.85 µs         | 948.1 ns       |
| `int8_prepared_dot_product/prepared/1024`                         | 30.8 ns         | 19.8 ns        |
| `int8_prepared_dot_product/prepared/127`                          | 13.0 ns         | 13.7 ns        |
| `int8_prepared_dot_product/prepared/128`                          | 8.5 ns          | 10.2 ns        |
| `int8_prepared_dot_product/prepared/129`                          | 9.1 ns          | 10.2 ns        |
| `int8_prepared_dot_product/prepared/384`                          | 14.6 ns         | 13.8 ns        |
| `int8_prepared_dot_product/prepared/768`                          | 24.6 ns         | 15.2 ns        |
| `int8_quantization/quantize/1024`                                 | 2.42 µs         | 1.21 µs        |
| `int8_quantization/quantize/1536`                                 | 3.61 µs         | 1.77 µs        |
| `int8_quantization/quantize/384`                                  | 950.6 ns        | 457.1 ns       |
| `int8_quantization/quantize/768`                                  | 1.84 µs         | 911.5 ns       |
| `int8_raw_dot_product/dot_product_i8/1024`                        | 30.3 ns         | 19.9 ns        |
| `int8_raw_dot_product/dot_product_i8/127`                         | 11.7 ns         | 13.7 ns        |
| `int8_raw_dot_product/dot_product_i8/128`                         | 8.4 ns          | 10.1 ns        |
| `int8_raw_dot_product/dot_product_i8/129`                         | 8.7 ns          | 10.1 ns        |
| `int8_raw_dot_product/dot_product_i8/384`                         | 14.0 ns         | 13.8 ns        |
| `int8_raw_dot_product/dot_product_i8/768`                         | 24.4 ns         | 14.8 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/1024`                    | 28.2 ns         | 19.8 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/127`                     | 10.3 ns         | 12.2 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/128`                     | 6.8 ns          | 9.5 ns         |
| `int8_raw_dot_product/dot_product_i8_raw/129`                     | 7.3 ns          | 9.6 ns         |
| `int8_raw_dot_product/dot_product_i8_raw/384`                     | 12.5 ns         | 13.3 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/768`                     | 21.9 ns         | 14.7 ns        |
| `int8_vs_float32_cosine/float32_simd/1024`                        | 129.2 ns        | 52.6 ns        |
| `int8_vs_float32_cosine/float32_simd/1536`                        | 185.9 ns        | 74.1 ns        |
| `int8_vs_float32_cosine/float32_simd/384`                         | 58.6 ns         | 23.0 ns        |
| `int8_vs_float32_cosine/float32_simd/768`                         | 100.1 ns        | 39.5 ns        |
| `int8_vs_float32_cosine/int8/1024`                                | 35.7 ns         | 21.1 ns        |
| `int8_vs_float32_cosine/int8/1536`                                | 48.8 ns         | 28.8 ns        |
| `int8_vs_float32_cosine/int8/384`                                 | 17.3 ns         | 15.5 ns        |
| `int8_vs_float32_cosine/int8/768`                                 | 29.8 ns         | 15.7 ns        |
| `memory_size/search_1000_float32`                                 | 57.52 µs        | 25.82 µs       |
| `memory_size/search_1000_int8`                                    | 17.14 µs        | 15.04 µs       |
| `simd_batch_cosine/scalar_loop/10`                                | 6.38 µs         | 5.36 µs        |
| `simd_batch_cosine/scalar_loop/100`                               | 64.00 µs        | 53.62 µs       |
| `simd_batch_cosine/scalar_loop/1000`                              | 647.56 µs       | 561.17 µs      |
| `simd_batch_cosine/simd_batch/10`                                 | 576.3 ns        | 219.6 ns       |
| `simd_batch_cosine/simd_batch/100`                                | 6.88 µs         | 3.09 µs        |
| `simd_batch_cosine/simd_batch/1000`                               | 89.99 µs        | 88.82 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_1000c`    | 146.42 µs       | 118.82 µs      |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_16c`      | 2.09 µs         | 1.07 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_256c`     | 36.11 µs        | 17.32 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_4c`       | 522.2 ns        | 215.3 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_64c`      | 8.29 µs         | 4.19 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_1000c`     | 58.77 µs        | 30.15 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_16c`       | 923.2 ns        | 362.8 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_256c`      | 15.16 µs        | 7.05 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_4c`        | 238.1 ns        | 95.2 ns        |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_64c`       | 3.72 µs         | 1.73 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_1000c`     | 108.09 µs       | 87.32 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_16c`       | 1.62 µs         | 802.6 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_256c`      | 29.76 µs        | 13.09 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_4c`        | 407.9 ns        | 174.0 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_64c`       | 6.45 µs         | 3.23 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_1000c`   | 146.30 µs       | 120.60 µs      |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_16c`     | 2.11 µs         | 1.04 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_256c`    | 36.08 µs        | 16.99 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_4c`      | 518.5 ns        | 212.9 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_64c`     | 8.27 µs         | 4.09 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_1000c`    | 58.27 µs        | 29.07 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_16c`      | 916.2 ns        | 354.1 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_256c`     | 15.00 µs        | 6.87 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_4c`       | 235.4 ns        | 93.9 ns        |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_64c`      | 3.70 µs         | 1.65 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_1000c`    | 110.17 µs       | 86.15 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_16c`      | 1.62 µs         | 766.1 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_256c`     | 29.64 µs        | 12.76 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_4c`       | 405.5 ns        | 171.3 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_64c`      | 6.42 µs         | 3.16 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_1000c` | 146.29 µs       | 121.04 µs      |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_16c`   | 2.07 µs         | 1.04 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_256c`  | 35.84 µs        | 16.79 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_4c`    | 519.9 ns        | 214.4 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_64c`   | 8.24 µs         | 4.17 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_1000c`  | 58.21 µs        | 27.85 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_16c`    | 920.9 ns        | 361.1 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_256c`   | 14.81 µs        | 6.93 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_4c`     | 237.6 ns        | 94.7 ns        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_64c`    | 3.70 µs         | 1.70 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_1000c`  | 108.13 µs       | 88.36 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_16c`    | 1.60 µs         | 787.6 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_256c`   | 29.24 µs        | 13.02 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_4c`     | 405.9 ns        | 167.5 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_64c`    | 6.41 µs         | 3.24 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_1000c`    | 96.77 µs        | 119.65 µs      |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_16c`      | 1.40 µs         | 1.05 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_256c`     | 26.39 µs        | 16.24 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_4c`       | 299.1 ns        | 189.9 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_64c`      | 6.06 µs         | 4.06 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_1000c`     | 38.29 µs        | 26.04 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_16c`       | 498.8 ns        | 309.2 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_256c`      | 9.61 µs         | 6.48 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_4c`        | 131.8 ns        | 110.5 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_64c`       | 2.42 µs         | 1.65 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_1000c`     | 73.37 µs        | 85.15 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_16c`       | 930.8 ns        | 730.8 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_256c`      | 22.38 µs        | 12.39 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_4c`        | 230.8 ns        | 137.0 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_64c`       | 4.59 µs         | 3.07 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_1000c`       | 146.40 µs       | 119.84 µs      |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_16c`         | 2.08 µs         | 1.02 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_256c`        | 35.80 µs        | 16.50 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_4c`          | 516.2 ns        | 213.9 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_64c`         | 8.21 µs         | 4.09 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/384d_1000c`        | 57.50 µs        | 26.44 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_16c`          | 914.0 ns        | 354.2 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_256c`         | 14.63 µs        | 6.65 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/384d_4c`           | 234.7 ns        | 93.9 ns        |
| `simd_batch_cosine_normalized_query/simd_batch/384d_64c`          | 3.67 µs         | 1.64 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/768d_1000c`        | 108.21 µs       | 86.28 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_16c`          | 1.60 µs         | 763.6 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_256c`         | 28.73 µs        | 12.76 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_4c`           | 403.6 ns        | 166.9 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_64c`          | 6.38 µs         | 3.15 µs        |
| `simd_batch_dot_product/scalar_loop/10`                           | 2.14 µs         | 1.80 µs        |
| `simd_batch_dot_product/scalar_loop/100`                          | 21.33 µs        | 18.53 µs       |
| `simd_batch_dot_product/scalar_loop/1000`                         | 218.56 µs       | 216.54 µs      |
| `simd_batch_dot_product/simd_batch/10`                            | 335.3 ns        | 164.6 ns       |
| `simd_batch_dot_product/simd_batch/100`                           | 5.64 µs         | 3.09 µs        |
| `simd_batch_dot_product/simd_batch/1000`                          | 84.17 µs        | 89.02 µs       |
| `simd_cosine_similarity/scalar/1024`                              | 1.77 µs         | 1.62 µs        |
| `simd_cosine_similarity/scalar/1536`                              | 2.69 µs         | 2.48 µs        |
| `simd_cosine_similarity/scalar/384`                               | 647.4 ns        | 541.1 ns       |
| `simd_cosine_similarity/scalar/768`                               | 1.33 µs         | 1.19 µs        |
| `simd_cosine_similarity/simd/1024`                                | 130.2 ns        | 47.7 ns        |
| `simd_cosine_similarity/simd/1536`                                | 185.9 ns        | 62.8 ns        |
| `simd_cosine_similarity/simd/384`                                 | 58.5 ns         | 21.6 ns        |
| `simd_cosine_similarity/simd/768`                                 | 101.1 ns        | 42.4 ns        |
| `simd_dot_product/scalar/1024`                                    | 593.5 ns        | 540.6 ns       |
| `simd_dot_product/scalar/1536`                                    | 892.4 ns        | 830.3 ns       |
| `simd_dot_product/scalar/384`                                     | 213.0 ns        | 177.7 ns       |
| `simd_dot_product/scalar/768`                                     | 439.7 ns        | 393.4 ns       |
| `simd_dot_product/simd/1024`                                      | 73.3 ns         | 30.2 ns        |
| `simd_dot_product/simd/1536`                                      | 106.6 ns        | 44.8 ns        |
| `simd_dot_product/simd/384`                                       | 31.8 ns         | 16.7 ns        |
| `simd_dot_product/simd/768`                                       | 57.5 ns         | 22.8 ns        |
| `simd_euclidean_distance/scalar/1024`                             | 595.4 ns        | 554.8 ns       |
| `simd_euclidean_distance/scalar/1536`                             | 896.0 ns        | 842.6 ns       |
| `simd_euclidean_distance/scalar/384`                              | 216.9 ns        | 197.9 ns       |
| `simd_euclidean_distance/scalar/768`                              | 443.5 ns        | 409.0 ns       |
| `simd_euclidean_distance/simd/1024`                               | 116.9 ns        | 36.8 ns        |
| `simd_euclidean_distance/simd/1536`                               | 170.9 ns        | 51.0 ns        |
| `simd_euclidean_distance/simd/384`                                | 48.5 ns         | 17.2 ns        |
| `simd_euclidean_distance/simd/768`                                | 89.3 ns         | 33.4 ns        |
| `simd_manhattan_distance/scalar/1024`                             | 590.6 ns        | 557.5 ns       |
| `simd_manhattan_distance/scalar/1536`                             | 891.6 ns        | 845.0 ns       |
| `simd_manhattan_distance/scalar/384`                              | 212.7 ns        | 191.0 ns       |
| `simd_manhattan_distance/scalar/768`                              | 438.9 ns        | 412.6 ns       |
| `simd_manhattan_distance/simd/1024`                               | 85.0 ns         | 40.0 ns        |
| `simd_manhattan_distance/simd/1536`                               | 126.9 ns        | 67.3 ns        |
| `simd_manhattan_distance/simd/384`                                | 36.6 ns         | 18.5 ns        |
| `simd_manhattan_distance/simd/768`                                | 66.8 ns         | 32.0 ns        |
| `simd_normalize/scalar/1024`                                      | 690.5 ns        | 682.8 ns       |
| `simd_normalize/scalar/1536`                                      | 1.03 µs         | 975.8 ns       |
| `simd_normalize/scalar/384`                                       | 265.8 ns        | 247.3 ns       |
| `simd_normalize/scalar/768`                                       | 521.3 ns        | 489.3 ns       |
| `simd_normalize/simd/1024`                                        | 158.3 ns        | 170.6 ns       |
| `simd_normalize/simd/1536`                                        | 240.5 ns        | 241.6 ns       |
| `simd_normalize/simd/384`                                         | 73.9 ns         | 57.7 ns        |
| `simd_normalize/simd/768`                                         | 123.0 ns        | 139.0 ns       |
| `simd_normalized_cosine_fast_path/cosine_full/1024`               | 129.3 ns        | 53.3 ns        |
| `simd_normalized_cosine_fast_path/cosine_full/384`                | 58.7 ns         | 23.0 ns        |
| `simd_normalized_cosine_fast_path/cosine_full/768`                | 100.3 ns        | 42.4 ns        |
| `simd_normalized_cosine_fast_path/dot_product/1024`               | 70.7 ns         | 42.9 ns        |
| `simd_normalized_cosine_fast_path/dot_product/384`                | 32.5 ns         | 17.7 ns        |
| `simd_normalized_cosine_fast_path/dot_product/768`                | 55.1 ns         | 32.6 ns        |
| `simd_prepared_query_normalized_cosine/dot_product_loop/1024`     | 95.99 µs        | 121.12 µs      |
| `simd_prepared_query_normalized_cosine/dot_product_loop/384`      | 38.18 µs        | 22.48 µs       |
| `simd_prepared_query_normalized_cosine/dot_product_loop/768`      | 72.54 µs        | 81.97 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/1024` | 147.53 µs       | 121.37 µs      |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/384`  | 60.99 µs        | 29.34 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/768`  | 106.59 µs       | 86.88 µs       |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/1024`   | 146.28 µs       | 119.84 µs      |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/384`    | 60.92 µs        | 29.24 µs       |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/768`    | 108.09 µs       | 82.99 µs       |
| `simd_query_batch_dot_product/pair_loop/128d_16c`                 | 217.8 ns        | 117.2 ns       |
| `simd_query_batch_dot_product/pair_loop/128d_256c`                | 3.71 µs         | 2.50 µs        |
| `simd_query_batch_dot_product/pair_loop/128d_4c`                  | 66.4 ns         | 33.8 ns        |
| `simd_query_batch_dot_product/pair_loop/128d_64c`                 | 816.7 ns        | 498.9 ns       |
| `simd_query_batch_dot_product/pair_loop/384d_16c`                 | 497.5 ns        | 303.9 ns       |
| `simd_query_batch_dot_product/pair_loop/384d_256c`                | 9.53 µs         | 6.49 µs        |
| `simd_query_batch_dot_product/pair_loop/384d_4c`                  | 132.3 ns        | 79.0 ns        |
| `simd_query_batch_dot_product/pair_loop/384d_64c`                 | 2.43 µs         | 1.63 µs        |
| `simd_query_batch_dot_product/pair_loop/768d_16c`                 | 971.5 ns        | 750.3 ns       |
| `simd_query_batch_dot_product/pair_loop/768d_256c`                | 22.54 µs        | 12.32 µs       |
| `simd_query_batch_dot_product/pair_loop/768d_4c`                  | 230.5 ns        | 148.2 ns       |
| `simd_query_batch_dot_product/pair_loop/768d_64c`                 | 4.59 µs         | 3.06 µs        |
| `simd_query_batch_dot_product/simd_batch/128d_16c`                | 138.2 ns        | 81.8 ns        |
| `simd_query_batch_dot_product/simd_batch/128d_256c`               | 3.05 µs         | 1.71 µs        |
| `simd_query_batch_dot_product/simd_batch/128d_4c`                 | 46.4 ns         | 25.4 ns        |
| `simd_query_batch_dot_product/simd_batch/128d_64c`                | 523.0 ns        | 323.4 ns       |
| `simd_query_batch_dot_product/simd_batch/384d_16c`                | 327.6 ns        | 156.2 ns       |
| `simd_query_batch_dot_product/simd_batch/384d_256c`               | 8.46 µs         | 4.24 µs        |
| `simd_query_batch_dot_product/simd_batch/384d_4c`                 | 93.1 ns         | 44.8 ns        |
| `simd_query_batch_dot_product/simd_batch/384d_64c`                | 2.15 µs         | 1.06 µs        |
| `simd_query_batch_dot_product/simd_batch/768d_16c`                | 634.9 ns        | 433.6 ns       |
| `simd_query_batch_dot_product/simd_batch/768d_256c`               | 17.95 µs        | 8.29 µs        |
| `simd_query_batch_dot_product/simd_batch/768d_4c`                 | 164.2 ns        | 85.2 ns        |
| `simd_query_batch_dot_product/simd_batch/768d_64c`                | 3.80 µs         | 2.06 µs        |
| `simd_squared_euclidean_fast_path/euclidean_full/1024`            | 116.9 ns        | 44.5 ns        |
| `simd_squared_euclidean_fast_path/euclidean_full/384`             | 48.7 ns         | 15.3 ns        |
| `simd_squared_euclidean_fast_path/euclidean_full/768`             | 89.2 ns         | 33.6 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/1024`         | 113.8 ns        | 44.3 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/384`          | 46.0 ns         | 14.0 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/768`          | 86.6 ns         | 33.1 ns        |
| `simd_throughput_384/cosine_similarity`                           | 58.7 ns         | 23.0 ns        |
| `simd_throughput_384/dot_product`                                 | 33.0 ns         | 16.7 ns        |
| `simd_throughput_384/euclidean_distance`                          | 48.5 ns         | 17.3 ns        |
| `simd_throughput_384/normalize`                                   | 126.9 ns        | 70.5 ns        |
| `tier_prepared_batch_sizes/int4_batch_prepared/10`                | 546.1 ns        | 1.17 µs        |
| `tier_prepared_batch_sizes/int4_batch_prepared/100`               | 5.33 µs         | 11.61 µs       |
| `tier_prepared_batch_sizes/int4_batch_prepared/1000`              | 53.36 µs        | 115.75 µs      |
| `tier_prepared_batch_sizes/int4_query_per_call/10`                | 9.37 µs         | 6.54 µs        |
| `tier_prepared_batch_sizes/int4_query_per_call/100`               | 93.48 µs        | 65.00 µs       |
| `tier_prepared_batch_sizes/int4_query_per_call/1000`              | 935.07 µs       | 650.98 µs      |
| `tier_prepared_batch_sizes/int8_batch_prepared/10`                | 184.9 ns        | 173.8 ns       |
| `tier_prepared_batch_sizes/int8_batch_prepared/100`               | 1.67 µs         | 1.59 µs        |
| `tier_prepared_batch_sizes/int8_batch_prepared/1000`              | 16.83 µs        | 15.86 µs       |
| `tier_prepared_batch_sizes/int8_query_per_call/10`                | 9.74 µs         | 4.85 µs        |
| `tier_prepared_batch_sizes/int8_query_per_call/100`               | 97.00 µs        | 48.52 µs       |
| `tier_prepared_batch_sizes/int8_query_per_call/1000`              | 972.41 µs       | 480.57 µs      |
| `tier_prepared_query/binary_query_once_1000`                      | 7.95 µs         | 40.42 µs       |
| `tier_prepared_query/binary_query_per_call_1000`                  | 1.11 ms         | 291.00 µs      |
| `tier_prepared_query/int4_query_once_1000`                        | 53.32 µs        | 117.87 µs      |
| `tier_prepared_query/int4_query_per_call_1000`                    | 947.83 µs       | 651.46 µs      |
| `tier_prepared_query/int8_query_once_1000`                        | 20.46 µs        | 16.39 µs       |
| `tier_prepared_query/int8_query_per_call_1000`                    | 949.19 µs       | 480.52 µs      |

</details>

<!-- generated:benchmarks:end -->
