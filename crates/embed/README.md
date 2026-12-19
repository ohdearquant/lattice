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
| `src/`      | 40    | 13378 | 1457    | 1200  | 311   | 210         | 0        |
| `tests/`    | 14    | 3426  | 475     | 463   | 124   | 0           | 0        |
| `benches/`  | 5     | 1616  | 286     | 366   | 0     | 0           | 0        |
| `examples/` | 5     | 372   | 91      | 68    | 0     | 0           | 0        |
| total       | 64    | 18792 | 2309    | 2097  | 435   | 210         | 0        |

Other tracked files (the README excluded):

| Extension | Files | Size      |
| --------- | ----- | --------- |
| `.json`   | 11    | 576.8 KiB |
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
<summary>26 ADRs</summary>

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
- [ADR-ALIGNMENT-AUDIT: ADR Set Classification as of 2026-06-30](../../docs/adr/ADR-ALIGNMENT-AUDIT.md)
- [Architecture Decision Records](../../docs/adr/INDEX.md)

</details>

<!-- generated:adrs:end -->

<!-- generated:benchmarks:begin -->

### Benchmarks

The newest Criterion point estimates `bench-update.yml` stored on the `perf-baselines` branch, from the `simd` target. They come from GitHub-hosted runners and serve as trend data between commits, not as a performance claim; a claim needs a paired A/B (`make bench-compare`).

- `aarch64-linux`: commit `f2f61c7a37e3`, recorded 2026-12-19T05:36:50+00:00
- `x86_64-linux`: commit `f2f61c7a37e3`, recorded 2026-12-19T05:36:12+00:00

<details>
<summary>255 benchmarks</summary>

| Benchmark                                                         | `aarch64-linux` | `x86_64-linux` |
| ----------------------------------------------------------------- | --------------- | -------------- |
| `binary_cosine_distance/binary/1024`                              | 8.7 ns          | 81.8 ns        |
| `binary_cosine_distance/binary/1536`                              | 12.2 ns         | 118.3 ns       |
| `binary_cosine_distance/binary/384`                               | 4.2 ns          | 35.9 ns        |
| `binary_cosine_distance/binary/768`                               | 7.0 ns          | 63.6 ns        |
| `binary_cosine_distance/float32_simd/1024`                        | 149.4 ns        | 54.7 ns        |
| `binary_cosine_distance/float32_simd/1536`                        | 216.7 ns        | 74.7 ns        |
| `binary_cosine_distance/float32_simd/384`                         | 66.5 ns         | 24.3 ns        |
| `binary_cosine_distance/float32_simd/768`                         | 116.5 ns        | 44.0 ns        |
| `cached_embedding_delegate/native_wrong_model_disabled_64x4096`   | 167.0 ns        | 177.3 ns       |
| `int4_cosine_distance/float32_simd/1024`                          | 149.5 ns        | 52.8 ns        |
| `int4_cosine_distance/float32_simd/1536`                          | 216.6 ns        | 75.5 ns        |
| `int4_cosine_distance/float32_simd/384`                           | 66.3 ns         | 24.3 ns        |
| `int4_cosine_distance/float32_simd/768`                           | 116.4 ns        | 41.0 ns        |
| `int4_cosine_distance/int4/1024`                                  | 126.6 ns        | 279.1 ns       |
| `int4_cosine_distance/int4/1536`                                  | 185.3 ns        | 417.2 ns       |
| `int4_cosine_distance/int4/384`                                   | 51.9 ns         | 111.2 ns       |
| `int4_cosine_distance/int4/768`                                   | 97.6 ns         | 211.8 ns       |
| `int8_batch_cosine/float32_simd/10`                               | 610.6 ns        | 244.0 ns       |
| `int8_batch_cosine/float32_simd/100`                              | 6.05 µs         | 2.96 µs        |
| `int8_batch_cosine/float32_simd/1000`                             | 65.02 µs        | 94.41 µs       |
| `int8_batch_cosine/int8_loop/10`                                  | 110.7 ns        | 148.2 ns       |
| `int8_batch_cosine/int8_loop/100`                                 | 1.11 µs         | 1.47 µs        |
| `int8_batch_cosine/int8_loop/1000`                                | 11.19 µs        | 15.98 µs       |
| `int8_prepared_dot_product/per_call/1024`                         | 2.49 µs         | 1.15 µs        |
| `int8_prepared_dot_product/per_call/127`                          | 340.5 ns        | 206.2 ns       |
| `int8_prepared_dot_product/per_call/128`                          | 337.2 ns        | 182.4 ns       |
| `int8_prepared_dot_product/per_call/129`                          | 341.8 ns        | 186.5 ns       |
| `int8_prepared_dot_product/per_call/384`                          | 934.9 ns        | 453.5 ns       |
| `int8_prepared_dot_product/per_call/768`                          | 1.87 µs         | 855.7 ns       |
| `int8_prepared_dot_product/prepared/1024`                         | 28.8 ns         | 19.3 ns        |
| `int8_prepared_dot_product/prepared/127`                          | 11.6 ns         | 12.5 ns        |
| `int8_prepared_dot_product/prepared/128`                          | 6.7 ns          | 9.9 ns         |
| `int8_prepared_dot_product/prepared/129`                          | 13.6 ns         | 10.0 ns        |
| `int8_prepared_dot_product/prepared/384`                          | 15.3 ns         | 14.4 ns        |
| `int8_prepared_dot_product/prepared/768`                          | 23.7 ns         | 13.9 ns        |
| `int8_quantization/quantize/1024`                                 | 2.48 µs         | 1.11 µs        |
| `int8_quantization/quantize/1536`                                 | 3.70 µs         | 1.65 µs        |
| `int8_quantization/quantize/384`                                  | 954.7 ns        | 419.3 ns       |
| `int8_quantization/quantize/768`                                  | 1.87 µs         | 832.8 ns       |
| `int8_raw_dot_product/dot_product_i8/1024`                        | 28.8 ns         | 19.4 ns        |
| `int8_raw_dot_product/dot_product_i8/127`                         | 12.1 ns         | 12.6 ns        |
| `int8_raw_dot_product/dot_product_i8/128`                         | 6.1 ns          | 9.6 ns         |
| `int8_raw_dot_product/dot_product_i8/129`                         | 10.8 ns         | 9.6 ns         |
| `int8_raw_dot_product/dot_product_i8/384`                         | 14.0 ns         | 14.1 ns        |
| `int8_raw_dot_product/dot_product_i8/768`                         | 23.4 ns         | 13.8 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/1024`                    | 24.5 ns         | 19.1 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/127`                     | 10.1 ns         | 11.4 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/128`                     | 9.5 ns          | 8.9 ns         |
| `int8_raw_dot_product/dot_product_i8_raw/129`                     | 6.9 ns          | 9.2 ns         |
| `int8_raw_dot_product/dot_product_i8_raw/384`                     | 12.7 ns         | 13.0 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/768`                     | 19.5 ns         | 13.7 ns        |
| `int8_vs_float32_cosine/float32_simd/1024`                        | 149.6 ns        | 50.9 ns        |
| `int8_vs_float32_cosine/float32_simd/1536`                        | 215.4 ns        | 71.4 ns        |
| `int8_vs_float32_cosine/float32_simd/384`                         | 65.4 ns         | 24.0 ns        |
| `int8_vs_float32_cosine/float32_simd/768`                         | 115.2 ns        | 42.2 ns        |
| `int8_vs_float32_cosine/int8/1024`                                | 24.6 ns         | 20.5 ns        |
| `int8_vs_float32_cosine/int8/1536`                                | 36.7 ns         | 28.6 ns        |
| `int8_vs_float32_cosine/int8/384`                                 | 12.1 ns         | 16.1 ns        |
| `int8_vs_float32_cosine/int8/768`                                 | 20.8 ns         | 15.2 ns        |
| `memory_size/search_1000_float32`                                 | 61.56 µs        | 28.61 µs       |
| `memory_size/search_1000_int8`                                    | 10.37 µs        | 15.86 µs       |
| `simd_batch_cosine/scalar_loop/10`                                | 6.41 µs         | 5.49 µs        |
| `simd_batch_cosine/scalar_loop/100`                               | 64.13 µs        | 53.01 µs       |
| `simd_batch_cosine/scalar_loop/1000`                              | 643.55 µs       | 560.07 µs      |
| `simd_batch_cosine/simd_batch/10`                                 | 610.0 ns        | 251.8 ns       |
| `simd_batch_cosine/simd_batch/100`                                | 6.07 µs         | 2.99 µs        |
| `simd_batch_cosine/simd_batch/1000`                               | 64.82 µs        | 94.56 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_1000c`    | 147.31 µs       | 137.13 µs      |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_16c`      | 2.32 µs         | 968.9 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_256c`     | 37.07 µs        | 18.06 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_4c`       | 580.1 ns        | 220.3 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_64c`      | 9.27 µs         | 4.00 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_1000c`     | 62.33 µs        | 38.43 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_16c`       | 997.0 ns        | 478.1 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_256c`      | 15.91 µs        | 7.70 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_4c`        | 248.5 ns        | 127.7 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_64c`       | 3.99 µs         | 1.97 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_1000c`     | 113.68 µs       | 95.76 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_16c`       | 1.79 µs         | 759.0 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_256c`      | 28.56 µs        | 12.28 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_4c`        | 446.3 ns        | 180.2 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_64c`       | 7.14 µs         | 3.10 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_1000c`   | 146.60 µs       | 137.25 µs      |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_16c`     | 2.31 µs         | 946.6 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_256c`    | 36.82 µs        | 17.80 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_4c`      | 576.2 ns        | 213.3 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_64c`     | 9.23 µs         | 3.97 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_1000c`    | 61.37 µs        | 37.21 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_16c`      | 978.0 ns        | 410.4 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_256c`     | 15.64 µs        | 6.79 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_4c`       | 243.6 ns        | 102.2 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_64c`      | 3.91 µs         | 1.74 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_1000c`    | 112.62 µs       | 96.18 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_16c`      | 1.77 µs         | 755.6 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_256c`     | 28.33 µs        | 12.35 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_4c`       | 441.3 ns        | 178.7 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_64c`      | 7.10 µs         | 3.06 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_1000c` | 148.06 µs       | 137.62 µs      |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_16c`   | 2.32 µs         | 1.00 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_256c`  | 37.07 µs        | 15.86 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_4c`    | 578.8 ns        | 215.4 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_64c`   | 9.27 µs         | 3.96 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_1000c`  | 62.18 µs        | 30.91 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_16c`    | 996.1 ns        | 390.3 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_256c`   | 15.88 µs        | 6.85 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_4c`     | 248.4 ns        | 106.2 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_64c`    | 3.98 µs         | 1.71 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_1000c`  | 113.77 µs       | 95.81 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_16c`    | 1.79 µs         | 762.7 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_256c`   | 28.56 µs        | 12.60 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_4c`     | 448.9 ns        | 182.3 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_64c`    | 7.14 µs         | 3.11 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_1000c`    | 89.65 µs        | 137.08 µs      |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_16c`      | 1.38 µs         | 921.6 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_256c`     | 21.71 µs        | 14.88 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_4c`       | 356.6 ns        | 164.8 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_64c`      | 5.42 µs         | 3.71 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_1000c`     | 33.16 µs        | 25.52 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_16c`       | 573.1 ns        | 286.9 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_256c`      | 8.38 µs         | 5.95 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_4c`        | 149.9 ns        | 77.6 ns        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_64c`       | 2.14 µs         | 1.50 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_1000c`     | 67.88 µs        | 93.11 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_16c`       | 1.07 µs         | 696.1 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_256c`      | 16.38 µs        | 11.33 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_4c`        | 275.8 ns        | 137.0 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_64c`       | 4.13 µs         | 2.85 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_1000c`       | 147.15 µs       | 137.53 µs      |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_16c`         | 2.31 µs         | 990.3 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_256c`        | 36.90 µs        | 15.54 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_4c`          | 574.9 ns        | 212.0 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_64c`         | 9.21 µs         | 3.89 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/384d_1000c`        | 61.16 µs        | 30.49 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_16c`          | 978.7 ns        | 387.5 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_256c`         | 15.71 µs        | 6.54 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/384d_4c`           | 242.9 ns        | 105.6 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_64c`          | 3.92 µs         | 1.64 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/768d_1000c`        | 112.73 µs       | 97.65 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_16c`          | 1.77 µs         | 750.7 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_256c`         | 28.34 µs        | 12.21 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_4c`           | 441.1 ns        | 166.4 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_64c`          | 7.09 µs         | 3.04 µs        |
| `simd_batch_dot_product/scalar_loop/10`                           | 2.14 µs         | 1.77 µs        |
| `simd_batch_dot_product/scalar_loop/100`                          | 21.33 µs        | 17.97 µs       |
| `simd_batch_dot_product/scalar_loop/1000`                         | 214.67 µs       | 221.75 µs      |
| `simd_batch_dot_product/simd_batch/10`                            | 357.3 ns        | 160.7 ns       |
| `simd_batch_dot_product/simd_batch/100`                           | 3.81 µs         | 2.78 µs        |
| `simd_batch_dot_product/simd_batch/1000`                          | 43.34 µs        | 95.18 µs       |
| `simd_cosine_similarity/scalar/1024`                              | 1.86 µs         | 1.53 µs        |
| `simd_cosine_similarity/scalar/1536`                              | 2.85 µs         | 2.32 µs        |
| `simd_cosine_similarity/scalar/384`                               | 663.6 ns        | 514.0 ns       |
| `simd_cosine_similarity/scalar/768`                               | 1.40 µs         | 1.11 µs        |
| `simd_cosine_similarity/simd/1024`                                | 149.9 ns        | 51.0 ns        |
| `simd_cosine_similarity/simd/1536`                                | 215.4 ns        | 67.2 ns        |
| `simd_cosine_similarity/simd/384`                                 | 65.4 ns         | 24.5 ns        |
| `simd_cosine_similarity/simd/768`                                 | 115.1 ns        | 42.6 ns        |
| `simd_dot_product/scalar/1024`                                    | 630.1 ns        | 504.5 ns       |
| `simd_dot_product/scalar/1536`                                    | 946.3 ns        | 771.1 ns       |
| `simd_dot_product/scalar/384`                                     | 226.6 ns        | 175.5 ns       |
| `simd_dot_product/scalar/768`                                     | 465.3 ns        | 375.6 ns       |
| `simd_dot_product/simd/1024`                                      | 89.1 ns         | 29.5 ns        |
| `simd_dot_product/simd/1536`                                      | 129.6 ns        | 44.0 ns        |
| `simd_dot_product/simd/384`                                       | 37.8 ns         | 15.9 ns        |
| `simd_dot_product/simd/768`                                       | 69.3 ns         | 22.4 ns        |
| `simd_euclidean_distance/scalar/1024`                             | 648.4 ns        | 521.9 ns       |
| `simd_euclidean_distance/scalar/1536`                             | 972.7 ns        | 788.8 ns       |
| `simd_euclidean_distance/scalar/384`                              | 250.9 ns        | 188.2 ns       |
| `simd_euclidean_distance/scalar/768`                              | 490.4 ns        | 383.0 ns       |
| `simd_euclidean_distance/simd/1024`                               | 130.0 ns        | 37.8 ns        |
| `simd_euclidean_distance/simd/1536`                               | 187.3 ns        | 52.5 ns        |
| `simd_euclidean_distance/simd/384`                                | 56.5 ns         | 17.0 ns        |
| `simd_euclidean_distance/simd/768`                                | 98.3 ns         | 30.5 ns        |
| `simd_manhattan_distance/scalar/1024`                             | 631.9 ns        | 514.7 ns       |
| `simd_manhattan_distance/scalar/1536`                             | 944.0 ns        | 782.8 ns       |
| `simd_manhattan_distance/scalar/384`                              | 223.4 ns        | 182.3 ns       |
| `simd_manhattan_distance/scalar/768`                              | 464.9 ns        | 381.8 ns       |
| `simd_manhattan_distance/simd/1024`                               | 115.3 ns        | 40.1 ns        |
| `simd_manhattan_distance/simd/1536`                               | 168.2 ns        | 55.2 ns        |
| `simd_manhattan_distance/simd/384`                                | 48.0 ns         | 18.0 ns        |
| `simd_manhattan_distance/simd/768`                                | 88.5 ns         | 31.7 ns        |
| `simd_normalize/scalar/1024`                                      | 717.8 ns        | 603.4 ns       |
| `simd_normalize/scalar/1536`                                      | 1.07 µs         | 895.1 ns       |
| `simd_normalize/scalar/384`                                       | 274.1 ns        | 229.6 ns       |
| `simd_normalize/scalar/768`                                       | 541.2 ns        | 455.1 ns       |
| `simd_normalize/simd/1024`                                        | 142.2 ns        | 165.2 ns       |
| `simd_normalize/simd/1536`                                        | 205.4 ns        | 239.7 ns       |
| `simd_normalize/simd/384`                                         | 67.8 ns         | 54.3 ns        |
| `simd_normalize/simd/768`                                         | 112.2 ns        | 138.2 ns       |
| `simd_normalized_cosine_fast_path/cosine_full/1024`               | 149.6 ns        | 50.5 ns        |
| `simd_normalized_cosine_fast_path/cosine_full/384`                | 65.4 ns         | 24.0 ns        |
| `simd_normalized_cosine_fast_path/cosine_full/768`                | 115.3 ns        | 41.1 ns        |
| `simd_normalized_cosine_fast_path/dot_product/1024`               | 88.8 ns         | 29.5 ns        |
| `simd_normalized_cosine_fast_path/dot_product/384`                | 37.4 ns         | 15.5 ns        |
| `simd_normalized_cosine_fast_path/dot_product/768`                | 69.3 ns         | 22.4 ns        |
| `simd_prepared_query_normalized_cosine/dot_product_loop/1024`     | 87.92 µs        | 137.94 µs      |
| `simd_prepared_query_normalized_cosine/dot_product_loop/384`      | 32.82 µs        | 26.66 µs       |
| `simd_prepared_query_normalized_cosine/dot_product_loop/768`      | 68.15 µs        | 95.88 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/1024` | 151.44 µs       | 137.94 µs      |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/384`  | 66.45 µs        | 31.35 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/768`  | 118.01 µs       | 97.39 µs       |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/1024`   | 151.49 µs       | 138.61 µs      |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/384`    | 66.40 µs        | 30.09 µs       |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/768`    | 117.83 µs       | 96.81 µs       |
| `simd_query_batch_dot_product/pair_loop/128d_16c`                 | 195.1 ns        | 117.2 ns       |
| `simd_query_batch_dot_product/pair_loop/128d_256c`                | 2.97 µs         | 2.34 µs        |
| `simd_query_batch_dot_product/pair_loop/128d_4c`                  | 57.0 ns         | 32.6 ns        |
| `simd_query_batch_dot_product/pair_loop/128d_64c`                 | 738.4 ns        | 477.5 ns       |
| `simd_query_batch_dot_product/pair_loop/384d_16c`                 | 569.5 ns        | 286.7 ns       |
| `simd_query_batch_dot_product/pair_loop/384d_256c`                | 8.41 µs         | 5.94 µs        |
| `simd_query_batch_dot_product/pair_loop/384d_4c`                  | 150.7 ns        | 73.1 ns        |
| `simd_query_batch_dot_product/pair_loop/384d_64c`                 | 2.14 µs         | 1.50 µs        |
| `simd_query_batch_dot_product/pair_loop/768d_16c`                 | 1.07 µs         | 679.7 ns       |
| `simd_query_batch_dot_product/pair_loop/768d_256c`                | 16.39 µs        | 12.01 µs       |
| `simd_query_batch_dot_product/pair_loop/768d_4c`                  | 276.1 ns        | 136.6 ns       |
| `simd_query_batch_dot_product/pair_loop/768d_64c`                 | 4.15 µs         | 2.81 µs        |
| `simd_query_batch_dot_product/simd_batch/128d_16c`                | 144.5 ns        | 80.1 ns        |
| `simd_query_batch_dot_product/simd_batch/128d_256c`               | 2.10 µs         | 1.57 µs        |
| `simd_query_batch_dot_product/simd_batch/128d_4c`                 | 42.4 ns         | 25.0 ns        |
| `simd_query_batch_dot_product/simd_batch/128d_64c`                | 547.5 ns        | 331.6 ns       |
| `simd_query_batch_dot_product/simd_batch/384d_16c`                | 388.2 ns        | 158.8 ns       |
| `simd_query_batch_dot_product/simd_batch/384d_256c`               | 5.98 µs         | 3.89 µs        |
| `simd_query_batch_dot_product/simd_batch/384d_4c`                 | 102.4 ns        | 46.3 ns        |
| `simd_query_batch_dot_product/simd_batch/384d_64c`                | 1.51 µs         | 977.7 ns       |
| `simd_query_batch_dot_product/simd_batch/768d_16c`                | 751.8 ns        | 425.7 ns       |
| `simd_query_batch_dot_product/simd_batch/768d_256c`               | 11.79 µs        | 9.21 µs        |
| `simd_query_batch_dot_product/simd_batch/768d_4c`                 | 192.8 ns        | 90.4 ns        |
| `simd_query_batch_dot_product/simd_batch/768d_64c`                | 2.96 µs         | 2.02 µs        |
| `simd_squared_euclidean_fast_path/euclidean_full/1024`            | 128.2 ns        | 44.5 ns        |
| `simd_squared_euclidean_fast_path/euclidean_full/384`             | 55.9 ns         | 15.7 ns        |
| `simd_squared_euclidean_fast_path/euclidean_full/768`             | 97.8 ns         | 34.9 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/1024`         | 128.0 ns        | 42.0 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/384`          | 56.3 ns         | 14.2 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/768`          | 98.9 ns         | 32.0 ns        |
| `simd_throughput_384/cosine_similarity`                           | 65.4 ns         | 22.0 ns        |
| `simd_throughput_384/dot_product`                                 | 38.4 ns         | 12.0 ns        |
| `simd_throughput_384/euclidean_distance`                          | 56.3 ns         | 15.1 ns        |
| `simd_throughput_384/normalize`                                   | 118.3 ns        | 85.4 ns        |
| `tier_prepared_batch_sizes/int4_batch_prepared/10`                | 522.6 ns        | 1.10 µs        |
| `tier_prepared_batch_sizes/int4_batch_prepared/100`               | 5.04 µs         | 10.91 µs       |
| `tier_prepared_batch_sizes/int4_batch_prepared/1000`              | 50.31 µs        | 109.12 µs      |
| `tier_prepared_batch_sizes/int4_query_per_call/10`                | 9.36 µs         | 6.02 µs        |
| `tier_prepared_batch_sizes/int4_query_per_call/100`               | 93.36 µs        | 61.77 µs       |
| `tier_prepared_batch_sizes/int4_query_per_call/1000`              | 933.72 µs       | 601.63 µs      |
| `tier_prepared_batch_sizes/int8_batch_prepared/10`                | 121.3 ns        | 164.6 ns       |
| `tier_prepared_batch_sizes/int8_batch_prepared/100`               | 1.08 µs         | 1.61 µs        |
| `tier_prepared_batch_sizes/int8_batch_prepared/1000`              | 10.94 µs        | 15.93 µs       |
| `tier_prepared_batch_sizes/int8_query_per_call/10`                | 9.62 µs         | 4.54 µs        |
| `tier_prepared_batch_sizes/int8_query_per_call/100`               | 96.10 µs        | 45.33 µs       |
| `tier_prepared_batch_sizes/int8_query_per_call/1000`              | 961.08 µs       | 454.04 µs      |
| `tier_prepared_query/binary_query_once_1000`                      | 5.41 µs         | 36.69 µs       |
| `tier_prepared_query/binary_query_per_call_1000`                  | 1.08 ms         | 272.14 µs      |
| `tier_prepared_query/int4_query_once_1000`                        | 51.13 µs        | 111.11 µs      |
| `tier_prepared_query/int4_query_per_call_1000`                    | 940.49 µs       | 590.49 µs      |
| `tier_prepared_query/int8_query_once_1000`                        | 12.64 µs        | 17.23 µs       |
| `tier_prepared_query/int8_query_per_call_1000`                    | 948.81 µs       | 447.77 µs      |

</details>

<!-- generated:benchmarks:end -->
