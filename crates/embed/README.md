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

- Version: `0.21.0`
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

- `backfill/`
  - `coordinator.rs`: Coordinates an embedding backfill above the migration state machine.
  - `mod.rs`: Public API for model-migration backfills.
  - `tests.rs`: Tests for the backfill module.
  - `types.rs`: Defines migration-time routing decisions and backfill configuration.
- `bin/`
  - `embed-drift.rs`: Command-line embedding drift check and frozen-baseline updater.
  - `embed.rs`: CLI tool for generating text and image embeddings using lattice-embed.
  - `embed/`
    - `limits.rs`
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
      - `qwen_fixture.rs`
      - `qwen_tests.rs`
      - `tests.rs`
      - `tests/`
        - `codec.rs`
        - `families.rs`
        - `load.rs`
        - `tokenizer.rs`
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
- example (5): `basic_embed` (requires `native`), `dump_parity_embeddings` (requires `native`), `identity_load_time`, `prompt_router_vectors`, `similarity`
- test (14): `drift_api`, `embed_cli_image_args`, `embed_drift_baseline`, `embed_drift_cli`, `embed_parity_vs_hf`, `encoder_consumer`, `family_consumer`, `inference_dot_product_parity`, `integration`, `simd_edge_cases`, `simd_precision`, `token_report`, `tokenizer_parity_e2e`, `vision_single_file_real_model`
- bench (5): `embeddings`, `simd_bench`, `simd_opt_bench`, `simd` (requires `native`), `simsimd_comparison`

<!-- generated:layout:end -->

<!-- generated:stats:begin -->

### Statistics

Rust lines by kind (code, comment, blank; doc comments count as comment), test functions (`#[test]` and `#[<runtime>::test]` attributes), items declared `pub` (not `pub(crate)`; reachability through private modules is not resolved) and occurrences of the `unsafe` keyword outside comments and strings.

| Area        | Files | Code  | Comment | Blank | Tests | `pub` items | `unsafe` |
| ----------- | ----- | ----- | ------- | ----- | ----- | ----------- | -------- |
| `src/`      | 40    | 13662 | 1471    | 1215  | 316   | 211         | 0        |
| `tests/`    | 15    | 3605  | 474     | 476   | 129   | 0           | 0        |
| `benches/`  | 5     | 1616  | 286     | 366   | 0     | 0           | 0        |
| `examples/` | 5     | 372   | 91      | 68    | 0     | 0           | 0        |
| total       | 65    | 19255 | 2322    | 2125  | 445   | 211         | 0        |

Other tracked files (the README excluded):

| Extension | Files | Size      |
| --------- | ----- | --------- |
| `.json`   | 13    | 793.5 KiB |
| `.md`     | 10    | 148.3 KiB |
| `.mjs`    | 2     | 27.2 KiB  |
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
- `download` (default): First-use model downloads for the native `embed` binary (its `--download-only` flag and the implicit fetch inside `BertModel::from_pretrained`). Enables `native`, `lattice-model-io/download`, `lattice-model-bert/download`, `lattice-model-qwen3-embedding/download`.
- `image` (default): Feature forwards. Enables `native`, `lattice-model-qwen35/image`, `lattice-model-embeddinggemma2/image`.
- `metal-gpu`: Enables `lattice-model-qwen3-embedding/metal-gpu`, `lattice-model-qwen35/metal-gpu`, `lattice-model-embeddinggemma2/metal-gpu`.
- `native` (default): Enables `dep:lattice-model-bert`, `dep:lattice-model-qwen3-embedding`, `dep:lattice-model-qwen35`, `dep:lattice-model-embeddinggemma2`, `dep:lattice-compute`, `dep:lattice-inference-core`, `dep:lattice-model-io`, `dep:lattice-arch`, `dep:lattice-tokenizer`, `dep:lattice-weights`.
- `wasm`: wasm-bindgen JS bindings (`LatticeEmbedder`) for building a browser-loadable `.wasm` module. Enables `native`, `dep:wasm-bindgen`, `dep:console_error_panic_hook`.
- `x86-gemm`: Enables `lattice-compute/x86-gemm`, `lattice-model-bert/x86-gemm`, `lattice-model-qwen3-embedding/x86-gemm`.

<!-- generated:features:end -->

<!-- generated:dependencies:begin -->

### Workspace dependencies

- Depends on: `lattice-arch` (optional, enabled by `native`), `lattice-compute` (optional, enabled by `native`, `x86-gemm`), `lattice-inference-core` (optional, enabled by `native`), `lattice-model-bert` (optional, enabled by `download`, `native`, `x86-gemm`; no default features; features `std`, `f16`), `lattice-model-embeddinggemma2` (optional, enabled by `image`, `metal-gpu`, `native`), `lattice-model-io` (optional, enabled by `download`, `native`; no default features), `lattice-model-qwen3-embedding` (optional, enabled by `download`, `metal-gpu`, `native`, `x86-gemm`; no default features), `lattice-model-qwen35` (optional, enabled by `image`, `metal-gpu`, `native`; features `f16`), `lattice-simd`, `lattice-tokenizer` (optional, enabled by `native`), `lattice-weights` (optional, enabled by `native`; features `f16`)
- Dev-depends on: `lattice-inference` (no default features; features `bert`, `qwen3`, `std`, `test-utils`, `qwen35`), `lattice-metal-runtime` (features `metal-gpu`; only on `cfg(target_os = "macos")`), `lattice-tokenizer`, `lattice-transport`
- Used by: no other crate in this workspace

<!-- generated:dependencies:end -->

<!-- generated:adrs:begin -->

### Architecture decisions

ADRs under `docs/adr/` that name `lattice-embed` or `crates/embed/`:

<details>
<summary>27 ADRs</summary>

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
- [ADR-107: An opt-in bf16 weight store for the Qwen3.5 CPU path](../../docs/adr/ADR-107-cpu-bf16-weight-store.md)
- [ADR-121: Ordered binary64 normalization for exact embedding bytes](../../docs/adr/ADR-121-ordered-embedding-normalization.md)
- [ADR-ALIGNMENT-AUDIT: ADR Set Classification as of 2026-06-30](../../docs/adr/ADR-ALIGNMENT-AUDIT.md)
- [Architecture Decision Records](../../docs/adr/INDEX.md)

</details>

<!-- generated:adrs:end -->

<!-- generated:benchmarks:begin -->

### Benchmarks

The newest Criterion point estimates `bench-update.yml` stored on the `perf-baselines` branch, from the `simd` target. They come from GitHub-hosted runners and serve as trend data between commits, not as a performance claim; a claim needs a paired A/B (`make bench-compare`).

- `aarch64-linux`: commit `c6a554173b8c`, recorded 2026-12-26T17:35:14+00:00
- `x86_64-linux`: commit `c6a554173b8c`, recorded 2026-12-26T17:35:08+00:00

<details>
<summary>255 benchmarks</summary>

| Benchmark                                                         | `aarch64-linux` | `x86_64-linux` |
| ----------------------------------------------------------------- | --------------- | -------------- |
| `binary_cosine_distance/binary/1024`                              | 8.7 ns          | 62.7 ns        |
| `binary_cosine_distance/binary/1536`                              | 12.2 ns         | 91.4 ns        |
| `binary_cosine_distance/binary/384`                               | 4.2 ns          | 29.2 ns        |
| `binary_cosine_distance/binary/768`                               | 7.0 ns          | 49.4 ns        |
| `binary_cosine_distance/float32_simd/1024`                        | 149.8 ns        | 31.5 ns        |
| `binary_cosine_distance/float32_simd/1536`                        | 216.7 ns        | 44.9 ns        |
| `binary_cosine_distance/float32_simd/384`                         | 67.2 ns         | 14.2 ns        |
| `binary_cosine_distance/float32_simd/768`                         | 116.7 ns        | 22.4 ns        |
| `cached_embedding_delegate/native_wrong_model_disabled_64x4096`   | 166.6 ns        | 146.1 ns       |
| `int4_cosine_distance/float32_simd/1024`                          | 150.0 ns        | 28.4 ns        |
| `int4_cosine_distance/float32_simd/1536`                          | 216.6 ns        | 45.6 ns        |
| `int4_cosine_distance/float32_simd/384`                           | 66.7 ns         | 14.3 ns        |
| `int4_cosine_distance/float32_simd/768`                           | 116.5 ns        | 22.6 ns        |
| `int4_cosine_distance/int4/1024`                                  | 126.6 ns        | 189.9 ns       |
| `int4_cosine_distance/int4/1536`                                  | 185.5 ns        | 282.8 ns       |
| `int4_cosine_distance/int4/384`                                   | 52.0 ns         | 75.9 ns        |
| `int4_cosine_distance/int4/768`                                   | 97.7 ns         | 144.5 ns       |
| `int8_batch_cosine/float32_simd/10`                               | 610.1 ns        | 139.2 ns       |
| `int8_batch_cosine/float32_simd/100`                              | 6.05 µs         | 2.31 µs        |
| `int8_batch_cosine/float32_simd/1000`                             | 65.44 µs        | 32.81 µs       |
| `int8_batch_cosine/int8_loop/10`                                  | 110.1 ns        | 84.8 ns        |
| `int8_batch_cosine/int8_loop/100`                                 | 1.13 µs         | 873.7 ns       |
| `int8_batch_cosine/int8_loop/1000`                                | 11.23 µs        | 9.01 µs        |
| `int8_prepared_dot_product/per_call/1024`                         | 2.49 µs         | 827.7 ns       |
| `int8_prepared_dot_product/per_call/127`                          | 339.5 ns        | 123.5 ns       |
| `int8_prepared_dot_product/per_call/128`                          | 337.3 ns        | 118.1 ns       |
| `int8_prepared_dot_product/per_call/129`                          | 342.4 ns        | 116.9 ns       |
| `int8_prepared_dot_product/per_call/384`                          | 948.3 ns        | 321.0 ns       |
| `int8_prepared_dot_product/per_call/768`                          | 1.87 µs         | 626.8 ns       |
| `int8_prepared_dot_product/prepared/1024`                         | 28.1 ns         | 14.1 ns        |
| `int8_prepared_dot_product/prepared/127`                          | 13.8 ns         | 9.9 ns         |
| `int8_prepared_dot_product/prepared/128`                          | 6.6 ns          | 5.8 ns         |
| `int8_prepared_dot_product/prepared/129`                          | 7.3 ns          | 6.1 ns         |
| `int8_prepared_dot_product/prepared/384`                          | 15.3 ns         | 7.5 ns         |
| `int8_prepared_dot_product/prepared/768`                          | 22.5 ns         | 12.2 ns        |
| `int8_quantization/quantize/1024`                                 | 2.48 µs         | 815.2 ns       |
| `int8_quantization/quantize/1536`                                 | 3.70 µs         | 1.24 µs        |
| `int8_quantization/quantize/384`                                  | 954.4 ns        | 310.8 ns       |
| `int8_quantization/quantize/768`                                  | 1.87 µs         | 611.6 ns       |
| `int8_raw_dot_product/dot_product_i8/1024`                        | 28.8 ns         | 14.2 ns        |
| `int8_raw_dot_product/dot_product_i8/127`                         | 12.3 ns         | 9.5 ns         |
| `int8_raw_dot_product/dot_product_i8/128`                         | 6.1 ns          | 5.9 ns         |
| `int8_raw_dot_product/dot_product_i8/129`                         | 9.1 ns          | 5.9 ns         |
| `int8_raw_dot_product/dot_product_i8/384`                         | 16.6 ns         | 7.4 ns         |
| `int8_raw_dot_product/dot_product_i8/768`                         | 23.4 ns         | 12.1 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/1024`                    | 24.2 ns         | 13.2 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/127`                     | 10.7 ns         | 7.8 ns         |
| `int8_raw_dot_product/dot_product_i8_raw/128`                     | 5.8 ns          | 4.4 ns         |
| `int8_raw_dot_product/dot_product_i8_raw/129`                     | 6.1 ns          | 4.6 ns         |
| `int8_raw_dot_product/dot_product_i8_raw/384`                     | 12.3 ns         | 6.2 ns         |
| `int8_raw_dot_product/dot_product_i8_raw/768`                     | 20.0 ns         | 10.4 ns        |
| `int8_vs_float32_cosine/float32_simd/1024`                        | 149.5 ns        | 27.9 ns        |
| `int8_vs_float32_cosine/float32_simd/1536`                        | 215.2 ns        | 44.8 ns        |
| `int8_vs_float32_cosine/float32_simd/384`                         | 65.3 ns         | 14.2 ns        |
| `int8_vs_float32_cosine/float32_simd/768`                         | 115.1 ns        | 22.2 ns        |
| `int8_vs_float32_cosine/int8/1024`                                | 24.8 ns         | 15.6 ns        |
| `int8_vs_float32_cosine/int8/1536`                                | 35.7 ns         | 28.1 ns        |
| `int8_vs_float32_cosine/int8/384`                                 | 12.1 ns         | 9.0 ns         |
| `int8_vs_float32_cosine/int8/768`                                 | 20.2 ns         | 13.9 ns        |
| `memory_size/search_1000_float32`                                 | 61.45 µs        | 19.06 µs       |
| `memory_size/search_1000_int8`                                    | 10.32 µs        | 8.01 µs        |
| `simd_batch_cosine/scalar_loop/10`                                | 6.41 µs         | 4.36 µs        |
| `simd_batch_cosine/scalar_loop/100`                               | 64.12 µs        | 43.56 µs       |
| `simd_batch_cosine/scalar_loop/1000`                              | 643.61 µs       | 439.18 µs      |
| `simd_batch_cosine/simd_batch/10`                                 | 609.4 ns        | 140.8 ns       |
| `simd_batch_cosine/simd_batch/100`                                | 6.05 µs         | 2.29 µs        |
| `simd_batch_cosine/simd_batch/1000`                               | 65.39 µs        | 33.42 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_1000c`    | 147.67 µs       | 43.71 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_16c`      | 2.32 µs         | 567.2 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_256c`     | 37.09 µs        | 10.02 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_4c`       | 578.8 ns        | 133.3 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_64c`      | 9.28 µs         | 2.28 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_1000c`     | 62.36 µs        | 19.04 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_16c`       | 998.2 ns        | 241.0 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_256c`      | 15.91 µs        | 4.12 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_4c`        | 248.2 ns        | 62.7 ns        |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_64c`       | 3.99 µs         | 1.03 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_1000c`     | 113.42 µs       | 32.44 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_16c`       | 1.79 µs         | 418.2 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_256c`      | 28.56 µs        | 6.89 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_4c`        | 445.9 ns        | 97.9 ns        |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_64c`       | 7.15 µs         | 1.61 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_1000c`   | 146.63 µs       | 42.77 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_16c`     | 2.31 µs         | 545.4 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_256c`    | 36.84 µs        | 9.76 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_4c`      | 574.7 ns        | 123.5 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_64c`     | 9.21 µs         | 2.18 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_1000c`    | 61.74 µs        | 17.32 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_16c`      | 980.0 ns        | 218.4 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_256c`     | 15.64 µs        | 3.47 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_4c`       | 243.9 ns        | 57.6 ns        |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_64c`      | 3.91 µs         | 894.3 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_1000c`    | 112.49 µs       | 29.90 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_16c`      | 1.78 µs         | 391.1 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_256c`     | 28.34 µs        | 6.28 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_4c`       | 441.6 ns        | 91.9 ns        |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_64c`      | 7.08 µs         | 1.49 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_1000c` | 146.26 µs       | 43.72 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_16c`   | 2.33 µs         | 570.9 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_256c`  | 37.09 µs        | 10.03 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_4c`    | 579.4 ns        | 141.1 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_64c`   | 9.28 µs         | 2.25 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_1000c`  | 62.14 µs        | 20.06 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_16c`    | 997.5 ns        | 270.3 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_256c`   | 15.89 µs        | 4.51 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_4c`     | 248.7 ns        | 68.1 ns        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_64c`    | 3.98 µs         | 1.13 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_1000c`  | 114.38 µs       | 32.03 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_16c`    | 1.78 µs         | 410.4 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_256c`   | 28.55 µs        | 6.86 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_4c`     | 445.7 ns        | 96.7 ns        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_64c`    | 7.14 µs         | 1.59 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_1000c`    | 86.50 µs        | 46.42 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_16c`      | 1.38 µs         | 566.0 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_256c`     | 21.73 µs        | 9.93 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_4c`       | 356.5 ns        | 131.4 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_64c`      | 5.42 µs         | 2.23 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_1000c`     | 33.10 µs        | 19.08 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_16c`       | 568.6 ns        | 232.2 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_256c`      | 8.40 µs         | 4.06 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_4c`        | 149.9 ns        | 58.3 ns        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_64c`       | 2.14 µs         | 1.02 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_1000c`     | 68.75 µs        | 33.05 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_16c`       | 1.07 µs         | 383.1 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_256c`      | 16.38 µs        | 6.21 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_4c`        | 276.0 ns        | 87.0 ns        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_64c`       | 4.13 µs         | 1.46 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_1000c`       | 145.40 µs       | 42.64 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_16c`         | 2.31 µs         | 550.6 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_256c`        | 36.81 µs        | 9.75 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_4c`          | 575.0 ns        | 134.1 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_64c`         | 9.21 µs         | 2.17 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/384d_1000c`        | 61.39 µs        | 18.36 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_16c`          | 978.8 ns        | 232.3 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_256c`         | 15.72 µs        | 4.06 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/384d_4c`           | 243.9 ns        | 62.5 ns        |
| `simd_batch_cosine_normalized_query/simd_batch/384d_64c`          | 3.91 µs         | 997.8 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_1000c`        | 113.52 µs       | 30.00 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_16c`          | 1.77 µs         | 383.1 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_256c`         | 28.33 µs        | 6.32 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/768d_4c`           | 442.0 ns        | 92.2 ns        |
| `simd_batch_cosine_normalized_query/simd_batch/768d_64c`          | 7.08 µs         | 1.47 µs        |
| `simd_batch_dot_product/scalar_loop/10`                           | 2.14 µs         | 1.45 µs        |
| `simd_batch_dot_product/scalar_loop/100`                          | 21.33 µs        | 14.45 µs       |
| `simd_batch_dot_product/scalar_loop/1000`                         | 214.53 µs       | 146.94 µs      |
| `simd_batch_dot_product/simd_batch/10`                            | 355.6 ns        | 130.9 ns       |
| `simd_batch_dot_product/simd_batch/100`                           | 3.79 µs         | 2.22 µs        |
| `simd_batch_dot_product/simd_batch/1000`                          | 47.06 µs        | 31.46 µs       |
| `simd_cosine_similarity/scalar/1024`                              | 1.86 µs         | 1.29 µs        |
| `simd_cosine_similarity/scalar/1536`                              | 2.83 µs         | 1.97 µs        |
| `simd_cosine_similarity/scalar/384`                               | 662.7 ns        | 434.1 ns       |
| `simd_cosine_similarity/scalar/768`                               | 1.40 µs         | 946.4 ns       |
| `simd_cosine_similarity/simd/1024`                                | 149.7 ns        | 27.9 ns        |
| `simd_cosine_similarity/simd/1536`                                | 215.3 ns        | 40.7 ns        |
| `simd_cosine_similarity/simd/384`                                 | 65.4 ns         | 14.5 ns        |
| `simd_cosine_similarity/simd/768`                                 | 115.0 ns        | 24.1 ns        |
| `simd_dot_product/scalar/1024`                                    | 629.8 ns        | 429.0 ns       |
| `simd_dot_product/scalar/1536`                                    | 946.3 ns        | 656.4 ns       |
| `simd_dot_product/scalar/384`                                     | 227.2 ns        | 144.9 ns       |
| `simd_dot_product/scalar/768`                                     | 465.6 ns        | 315.4 ns       |
| `simd_dot_product/simd/1024`                                      | 88.9 ns         | 23.1 ns        |
| `simd_dot_product/simd/1536`                                      | 129.6 ns        | 33.8 ns        |
| `simd_dot_product/simd/384`                                       | 37.6 ns         | 9.3 ns         |
| `simd_dot_product/simd/768`                                       | 69.3 ns         | 17.6 ns        |
| `simd_euclidean_distance/scalar/1024`                             | 647.4 ns        | 433.3 ns       |
| `simd_euclidean_distance/scalar/1536`                             | 972.3 ns        | 664.8 ns       |
| `simd_euclidean_distance/scalar/384`                              | 250.9 ns        | 148.9 ns       |
| `simd_euclidean_distance/scalar/768`                              | 486.9 ns        | 319.6 ns       |
| `simd_euclidean_distance/simd/1024`                               | 130.0 ns        | 30.2 ns        |
| `simd_euclidean_distance/simd/1536`                               | 187.8 ns        | 45.0 ns        |
| `simd_euclidean_distance/simd/384`                                | 56.4 ns         | 9.6 ns         |
| `simd_euclidean_distance/simd/768`                                | 98.3 ns         | 17.7 ns        |
| `simd_manhattan_distance/scalar/1024`                             | 621.0 ns        | 433.5 ns       |
| `simd_manhattan_distance/scalar/1536`                             | 943.5 ns        | 662.7 ns       |
| `simd_manhattan_distance/scalar/384`                              | 222.8 ns        | 149.1 ns       |
| `simd_manhattan_distance/scalar/768`                              | 464.8 ns        | 319.7 ns       |
| `simd_manhattan_distance/simd/1024`                               | 114.4 ns        | 30.5 ns        |
| `simd_manhattan_distance/simd/1536`                               | 168.1 ns        | 44.4 ns        |
| `simd_manhattan_distance/simd/384`                                | 48.0 ns         | 12.9 ns        |
| `simd_manhattan_distance/simd/768`                                | 88.1 ns         | 23.0 ns        |
| `simd_normalize/scalar/1024`                                      | 716.7 ns        | 503.2 ns       |
| `simd_normalize/scalar/1536`                                      | 1.07 µs         | 783.1 ns       |
| `simd_normalize/scalar/384`                                       | 275.9 ns        | 194.2 ns       |
| `simd_normalize/scalar/768`                                       | 539.6 ns        | 376.9 ns       |
| `simd_normalize/simd/1024`                                        | 141.4 ns        | 80.2 ns        |
| `simd_normalize/simd/1536`                                        | 202.5 ns        | 115.4 ns       |
| `simd_normalize/simd/384`                                         | 67.7 ns         | 28.4 ns        |
| `simd_normalize/simd/768`                                         | 112.3 ns        | 62.0 ns        |
| `simd_normalized_cosine_fast_path/cosine_full/1024`               | 149.7 ns        | 31.8 ns        |
| `simd_normalized_cosine_fast_path/cosine_full/384`                | 65.4 ns         | 13.7 ns        |
| `simd_normalized_cosine_fast_path/cosine_full/768`                | 115.1 ns        | 24.7 ns        |
| `simd_normalized_cosine_fast_path/dot_product/1024`               | 89.2 ns         | 30.3 ns        |
| `simd_normalized_cosine_fast_path/dot_product/384`                | 38.9 ns         | 6.5 ns         |
| `simd_normalized_cosine_fast_path/dot_product/768`                | 69.1 ns         | 22.9 ns        |
| `simd_prepared_query_normalized_cosine/dot_product_loop/1024`     | 86.61 µs        | 43.69 µs       |
| `simd_prepared_query_normalized_cosine/dot_product_loop/384`      | 32.70 µs        | 17.59 µs       |
| `simd_prepared_query_normalized_cosine/dot_product_loop/768`      | 68.30 µs        | 36.34 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/1024` | 151.42 µs       | 49.20 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/384`  | 66.41 µs        | 21.25 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/768`  | 118.34 µs       | 38.79 µs       |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/1024`   | 151.41 µs       | 47.60 µs       |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/384`    | 66.49 µs        | 21.79 µs       |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/768`    | 118.43 µs       | 38.45 µs       |
| `simd_query_batch_dot_product/pair_loop/128d_16c`                 | 196.2 ns        | 101.0 ns       |
| `simd_query_batch_dot_product/pair_loop/128d_256c`                | 3.00 µs         | 1.76 µs        |
| `simd_query_batch_dot_product/pair_loop/128d_4c`                  | 57.6 ns         | 30.5 ns        |
| `simd_query_batch_dot_product/pair_loop/128d_64c`                 | 755.8 ns        | 429.5 ns       |
| `simd_query_batch_dot_product/pair_loop/384d_16c`                 | 573.3 ns        | 234.7 ns       |
| `simd_query_batch_dot_product/pair_loop/384d_256c`                | 8.40 µs         | 4.23 µs        |
| `simd_query_batch_dot_product/pair_loop/384d_4c`                  | 151.1 ns        | 58.3 ns        |
| `simd_query_batch_dot_product/pair_loop/384d_64c`                 | 2.14 µs         | 1.03 µs        |
| `simd_query_batch_dot_product/pair_loop/768d_16c`                 | 1.07 µs         | 373.3 ns       |
| `simd_query_batch_dot_product/pair_loop/768d_256c`                | 16.38 µs        | 6.18 µs        |
| `simd_query_batch_dot_product/pair_loop/768d_4c`                  | 274.2 ns        | 79.6 ns        |
| `simd_query_batch_dot_product/pair_loop/768d_64c`                 | 4.13 µs         | 1.49 µs        |
| `simd_query_batch_dot_product/simd_batch/128d_16c`                | 144.8 ns        | 67.4 ns        |
| `simd_query_batch_dot_product/simd_batch/128d_256c`               | 2.09 µs         | 1.21 µs        |
| `simd_query_batch_dot_product/simd_batch/128d_4c`                 | 42.4 ns         | 21.2 ns        |
| `simd_query_batch_dot_product/simd_batch/128d_64c`                | 545.5 ns        | 268.6 ns       |
| `simd_query_batch_dot_product/simd_batch/384d_16c`                | 386.0 ns        | 158.6 ns       |
| `simd_query_batch_dot_product/simd_batch/384d_256c`               | 5.99 µs         | 3.10 µs        |
| `simd_query_batch_dot_product/simd_batch/384d_4c`                 | 102.4 ns        | 44.7 ns        |
| `simd_query_batch_dot_product/simd_batch/384d_64c`                | 1.52 µs         | 787.6 ns       |
| `simd_query_batch_dot_product/simd_batch/768d_16c`                | 750.9 ns        | 329.6 ns       |
| `simd_query_batch_dot_product/simd_batch/768d_256c`               | 11.82 µs        | 6.02 µs        |
| `simd_query_batch_dot_product/simd_batch/768d_4c`                 | 192.8 ns        | 73.2 ns        |
| `simd_query_batch_dot_product/simd_batch/768d_64c`                | 2.96 µs         | 1.46 µs        |
| `simd_squared_euclidean_fast_path/euclidean_full/1024`            | 129.7 ns        | 30.6 ns        |
| `simd_squared_euclidean_fast_path/euclidean_full/384`             | 55.0 ns         | 9.8 ns         |
| `simd_squared_euclidean_fast_path/euclidean_full/768`             | 98.6 ns         | 23.2 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/1024`         | 129.8 ns        | 30.3 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/384`          | 55.3 ns         | 9.8 ns         |
| `simd_squared_euclidean_fast_path/squared_euclidean/768`          | 99.7 ns         | 23.0 ns        |
| `simd_throughput_384/cosine_similarity`                           | 65.3 ns         | 14.0 ns        |
| `simd_throughput_384/dot_product`                                 | 37.6 ns         | 9.3 ns         |
| `simd_throughput_384/euclidean_distance`                          | 54.6 ns         | 9.6 ns         |
| `simd_throughput_384/normalize`                                   | 117.4 ns        | 67.8 ns        |
| `tier_prepared_batch_sizes/int4_batch_prepared/10`                | 523.5 ns        | 777.1 ns       |
| `tier_prepared_batch_sizes/int4_batch_prepared/100`               | 5.05 µs         | 7.75 µs        |
| `tier_prepared_batch_sizes/int4_batch_prepared/1000`              | 50.33 µs        | 77.18 µs       |
| `tier_prepared_batch_sizes/int4_query_per_call/10`                | 9.36 µs         | 3.89 µs        |
| `tier_prepared_batch_sizes/int4_query_per_call/100`               | 93.36 µs        | 40.07 µs       |
| `tier_prepared_batch_sizes/int4_query_per_call/1000`              | 933.59 µs       | 405.73 µs      |
| `tier_prepared_batch_sizes/int8_batch_prepared/10`                | 121.5 ns        | 101.0 ns       |
| `tier_prepared_batch_sizes/int8_batch_prepared/100`               | 1.08 µs         | 906.7 ns       |
| `tier_prepared_batch_sizes/int8_batch_prepared/1000`              | 10.93 µs        | 8.82 µs        |
| `tier_prepared_batch_sizes/int8_query_per_call/10`                | 9.63 µs         | 3.24 µs        |
| `tier_prepared_batch_sizes/int8_query_per_call/100`               | 96.12 µs        | 33.60 µs       |
| `tier_prepared_batch_sizes/int8_query_per_call/1000`              | 960.53 µs       | 338.15 µs      |
| `tier_prepared_query/binary_query_once_1000`                      | 5.41 µs         | 28.74 µs       |
| `tier_prepared_query/binary_query_per_call_1000`                  | 1.08 ms         | 227.59 µs      |
| `tier_prepared_query/int4_query_once_1000`                        | 51.19 µs        | 75.46 µs       |
| `tier_prepared_query/int4_query_per_call_1000`                    | 943.91 µs       | 393.96 µs      |
| `tier_prepared_query/int8_query_once_1000`                        | 12.65 µs        | 9.94 µs        |
| `tier_prepared_query/int8_query_per_call_1000`                    | 949.53 µs       | 328.90 µs      |

</details>

<!-- generated:benchmarks:end -->
