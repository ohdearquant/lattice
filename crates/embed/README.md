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
| `src/`      | 40    | 13703 | 1473    | 1216  | 317   | 211         | 0        |
| `tests/`    | 15    | 3629  | 474     | 477   | 130   | 0           | 0        |
| `benches/`  | 5     | 1616  | 286     | 366   | 0     | 0           | 0        |
| `examples/` | 5     | 372   | 91      | 68    | 0     | 0           | 0        |
| total       | 65    | 19320 | 2324    | 2127  | 447   | 211         | 0        |

Other tracked files (the README excluded):

| Extension | Files | Size      |
| --------- | ----- | --------- |
| `.json`   | 13    | 793.5 KiB |
| `.md`     | 10    | 148.3 KiB |
| `.mjs`    | 2     | 27.2 KiB  |
| `.toml`   | 2     | 12.3 KiB  |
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

- `aarch64-gemm`: Enables `lattice-compute/aarch64-gemm`, `lattice-model-bert/aarch64-gemm`, `lattice-model-qwen3-embedding/aarch64-gemm`.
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

- Depends on: `lattice-arch` (optional, enabled by `native`), `lattice-compute` (optional, enabled by `aarch64-gemm`, `native`, `x86-gemm`), `lattice-inference-core` (optional, enabled by `native`), `lattice-model-bert` (optional, enabled by `aarch64-gemm`, `download`, `native`, `x86-gemm`; no default features; features `std`, `f16`), `lattice-model-embeddinggemma2` (optional, enabled by `image`, `metal-gpu`, `native`), `lattice-model-io` (optional, enabled by `download`, `native`; no default features), `lattice-model-qwen3-embedding` (optional, enabled by `aarch64-gemm`, `download`, `metal-gpu`, `native`, `x86-gemm`; no default features), `lattice-model-qwen35` (optional, enabled by `image`, `metal-gpu`, `native`; features `f16`), `lattice-simd`, `lattice-tokenizer` (optional, enabled by `native`), `lattice-weights` (optional, enabled by `native`; features `f16`)
- Dev-depends on: `lattice-inference` (no default features; features `bert`, `qwen3`, `std`, `test-utils`, `qwen35`), `lattice-metal-runtime` (features `metal-gpu`; only on `cfg(target_os = "macos")`), `lattice-tokenizer`, `lattice-transport`
- Used by: no other crate in this workspace

<!-- generated:dependencies:end -->

<!-- generated:adrs:begin -->

### Architecture decisions

ADRs under `docs/adr/` and `docs/decisions/` that name `lattice-embed` or `crates/embed/`:

<details>
<summary>28 ADRs</summary>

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
- [ADR-127: 8-bit projections for BERT encoders on aarch64](../../docs/adr/ADR-127-q8-projections-for-bert-encoders.md)
- [ADR-ALIGNMENT-AUDIT: ADR Set Classification as of 2026-06-30](../../docs/adr/ADR-ALIGNMENT-AUDIT.md)
- [Architecture Decision Records](../../docs/adr/INDEX.md)

</details>

<!-- generated:adrs:end -->

<!-- generated:benchmarks:begin -->

### Benchmarks

The newest Criterion point estimates `bench-update.yml` stored on the `perf-baselines` branch, from the `simd` target. They come from GitHub-hosted runners and serve as trend data between commits, not as a performance claim; a claim needs a paired A/B (`make bench-compare`).

- `aarch64-linux`: commit `87ceed4e7fa4`, recorded 2026-12-29T13:24:36+00:00
- `x86_64-linux`: commit `87ceed4e7fa4`, recorded 2026-12-29T13:26:54+00:00

<details>
<summary>255 benchmarks</summary>

| Benchmark                                                         | `aarch64-linux` | `x86_64-linux` |
| ----------------------------------------------------------------- | --------------- | -------------- |
| `binary_cosine_distance/binary/1024`                              | 8.7 ns          | 106.9 ns       |
| `binary_cosine_distance/binary/1536`                              | 12.2 ns         | 154.0 ns       |
| `binary_cosine_distance/binary/384`                               | 4.2 ns          | 47.5 ns        |
| `binary_cosine_distance/binary/768`                               | 7.0 ns          | 83.7 ns        |
| `binary_cosine_distance/float32_simd/1024`                        | 149.7 ns        | 69.3 ns        |
| `binary_cosine_distance/float32_simd/1536`                        | 217.1 ns        | 95.1 ns        |
| `binary_cosine_distance/float32_simd/384`                         | 66.1 ns         | 29.6 ns        |
| `binary_cosine_distance/float32_simd/768`                         | 116.4 ns        | 54.0 ns        |
| `cached_embedding_delegate/native_wrong_model_disabled_64x4096`   | 166.4 ns        | 212.7 ns       |
| `int4_cosine_distance/float32_simd/1024`                          | 149.7 ns        | 67.5 ns        |
| `int4_cosine_distance/float32_simd/1536`                          | 217.4 ns        | 94.1 ns        |
| `int4_cosine_distance/float32_simd/384`                           | 66.7 ns         | 27.4 ns        |
| `int4_cosine_distance/float32_simd/768`                           | 116.4 ns        | 53.8 ns        |
| `int4_cosine_distance/int4/1024`                                  | 126.7 ns        | 354.3 ns       |
| `int4_cosine_distance/int4/1536`                                  | 185.4 ns        | 523.5 ns       |
| `int4_cosine_distance/int4/384`                                   | 51.9 ns         | 138.1 ns       |
| `int4_cosine_distance/int4/768`                                   | 97.7 ns         | 265.9 ns       |
| `int8_batch_cosine/float32_simd/10`                               | 608.9 ns        | 288.0 ns       |
| `int8_batch_cosine/float32_simd/100`                              | 6.05 µs         | 3.81 µs        |
| `int8_batch_cosine/float32_simd/1000`                             | 63.94 µs        | 100.43 µs      |
| `int8_batch_cosine/int8_loop/10`                                  | 110.3 ns        | 193.4 ns       |
| `int8_batch_cosine/int8_loop/100`                                 | 1.12 µs         | 1.94 µs        |
| `int8_batch_cosine/int8_loop/1000`                                | 11.31 µs        | 18.90 µs       |
| `int8_prepared_dot_product/per_call/1024`                         | 2.49 µs         | 1.46 µs        |
| `int8_prepared_dot_product/per_call/127`                          | 341.6 ns        | 266.8 ns       |
| `int8_prepared_dot_product/per_call/128`                          | 322.8 ns        | 235.6 ns       |
| `int8_prepared_dot_product/per_call/129`                          | 342.4 ns        | 240.7 ns       |
| `int8_prepared_dot_product/per_call/384`                          | 948.7 ns        | 568.4 ns       |
| `int8_prepared_dot_product/per_call/768`                          | 1.87 µs         | 1.12 µs        |
| `int8_prepared_dot_product/prepared/1024`                         | 25.9 ns         | 24.7 ns        |
| `int8_prepared_dot_product/prepared/127`                          | 11.7 ns         | 16.2 ns        |
| `int8_prepared_dot_product/prepared/128`                          | 7.4 ns          | 12.6 ns        |
| `int8_prepared_dot_product/prepared/129`                          | 7.9 ns          | 12.8 ns        |
| `int8_prepared_dot_product/prepared/384`                          | 14.0 ns         | 17.1 ns        |
| `int8_prepared_dot_product/prepared/768`                          | 21.1 ns         | 19.7 ns        |
| `int8_quantization/quantize/1024`                                 | 2.47 µs         | 1.40 µs        |
| `int8_quantization/quantize/1536`                                 | 3.70 µs         | 2.10 µs        |
| `int8_quantization/quantize/384`                                  | 960.1 ns        | 526.9 ns       |
| `int8_quantization/quantize/768`                                  | 1.88 µs         | 1.05 µs        |
| `int8_raw_dot_product/dot_product_i8/1024`                        | 28.7 ns         | 33.9 ns        |
| `int8_raw_dot_product/dot_product_i8/127`                         | 12.2 ns         | 16.2 ns        |
| `int8_raw_dot_product/dot_product_i8/128`                         | 6.2 ns          | 13.0 ns        |
| `int8_raw_dot_product/dot_product_i8/129`                         | 13.6 ns         | 12.7 ns        |
| `int8_raw_dot_product/dot_product_i8/384`                         | 16.5 ns         | 17.1 ns        |
| `int8_raw_dot_product/dot_product_i8/768`                         | 23.4 ns         | 18.7 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/1024`                    | 24.4 ns         | 24.8 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/127`                     | 10.7 ns         | 14.6 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/128`                     | 5.5 ns          | 12.2 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/129`                     | 5.7 ns          | 12.0 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/384`                     | 12.6 ns         | 16.7 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/768`                     | 19.7 ns         | 17.8 ns        |
| `int8_vs_float32_cosine/float32_simd/1024`                        | 149.8 ns        | 65.3 ns        |
| `int8_vs_float32_cosine/float32_simd/1536`                        | 215.4 ns        | 90.5 ns        |
| `int8_vs_float32_cosine/float32_simd/384`                         | 65.5 ns         | 28.3 ns        |
| `int8_vs_float32_cosine/float32_simd/768`                         | 115.2 ns        | 48.0 ns        |
| `int8_vs_float32_cosine/int8/1024`                                | 24.6 ns         | 25.7 ns        |
| `int8_vs_float32_cosine/int8/1536`                                | 36.3 ns         | 36.5 ns        |
| `int8_vs_float32_cosine/int8/384`                                 | 11.9 ns         | 17.9 ns        |
| `int8_vs_float32_cosine/int8/768`                                 | 19.4 ns         | 18.6 ns        |
| `memory_size/search_1000_float32`                                 | 61.64 µs        | 34.24 µs       |
| `memory_size/search_1000_int8`                                    | 10.33 µs        | 19.28 µs       |
| `simd_batch_cosine/scalar_loop/10`                                | 6.42 µs         | 6.27 µs        |
| `simd_batch_cosine/scalar_loop/100`                               | 64.18 µs        | 62.57 µs       |
| `simd_batch_cosine/scalar_loop/1000`                              | 643.79 µs       | 652.20 µs      |
| `simd_batch_cosine/simd_batch/10`                                 | 610.5 ns        | 266.5 ns       |
| `simd_batch_cosine/simd_batch/100`                                | 6.08 µs         | 3.71 µs        |
| `simd_batch_cosine/simd_batch/1000`                               | 63.42 µs        | 101.39 µs      |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_1000c`    | 146.30 µs       | 140.55 µs      |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_16c`      | 2.33 µs         | 1.29 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_256c`     | 37.30 µs        | 20.30 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_4c`       | 581.7 ns        | 268.1 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_64c`      | 9.31 µs         | 5.08 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_1000c`     | 63.01 µs        | 36.40 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_16c`       | 1.01 µs         | 444.0 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_256c`      | 16.09 µs        | 8.39 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_4c`        | 251.2 ns        | 120.6 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_64c`       | 4.04 µs         | 2.09 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_1000c`     | 113.60 µs       | 100.25 µs      |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_16c`       | 1.80 µs         | 992.9 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_256c`      | 28.75 µs        | 16.15 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_4c`        | 449.9 ns        | 209.2 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_64c`       | 7.20 µs         | 4.05 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_1000c`   | 144.88 µs       | 142.31 µs      |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_16c`     | 2.31 µs         | 1.27 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_256c`    | 36.98 µs        | 20.01 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_4c`      | 575.5 ns        | 265.3 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_64c`     | 9.24 µs         | 4.98 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_1000c`    | 61.56 µs        | 34.06 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_16c`      | 979.9 ns        | 445.8 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_256c`     | 15.72 µs        | 8.03 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_4c`       | 243.9 ns        | 126.4 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_64c`      | 3.92 µs         | 1.98 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_1000c`    | 112.32 µs       | 100.61 µs      |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_16c`      | 1.77 µs         | 980.7 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_256c`     | 28.35 µs        | 15.74 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_4c`       | 442.6 ns        | 209.9 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_64c`      | 7.10 µs         | 3.95 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_1000c` | 146.20 µs       | 141.58 µs      |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_16c`   | 2.32 µs         | 1.28 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_256c`  | 37.21 µs        | 20.41 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_4c`    | 580.0 ns        | 263.8 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_64c`   | 9.28 µs         | 5.13 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_1000c`  | 62.23 µs        | 35.26 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_16c`    | 996.5 ns        | 446.9 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_256c`   | 15.90 µs        | 8.32 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_4c`     | 248.4 ns        | 119.1 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_64c`    | 3.98 µs         | 2.08 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_1000c`  | 113.09 µs       | 99.29 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_16c`    | 1.79 µs         | 973.3 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_256c`   | 28.58 µs        | 15.87 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_4c`     | 446.5 ns        | 212.9 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_64c`    | 7.15 µs         | 3.99 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_1000c`    | 86.29 µs        | 138.84 µs      |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_16c`      | 1.39 µs         | 1.22 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_256c`     | 21.76 µs        | 19.28 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_4c`       | 356.2 ns        | 224.9 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_64c`      | 5.43 µs         | 4.80 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_1000c`     | 33.31 µs        | 32.25 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_16c`       | 569.7 ns        | 369.6 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_256c`      | 8.42 µs         | 7.77 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_4c`        | 150.6 ns        | 98.4 ns        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_64c`       | 2.15 µs         | 1.95 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_1000c`     | 66.41 µs        | 96.50 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_16c`       | 1.08 µs         | 899.9 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_256c`      | 16.42 µs        | 14.68 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_4c`        | 276.4 ns        | 175.6 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_64c`       | 4.14 µs         | 3.67 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_1000c`       | 145.39 µs       | 142.27 µs      |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_16c`         | 2.31 µs         | 1.25 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_256c`        | 37.08 µs        | 20.21 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_4c`          | 575.9 ns        | 260.8 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_64c`         | 9.25 µs         | 5.00 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/384d_1000c`        | 61.49 µs        | 33.62 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_16c`          | 979.5 ns        | 437.9 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_256c`         | 15.72 µs        | 7.92 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/384d_4c`           | 243.9 ns        | 118.4 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_64c`          | 3.91 µs         | 2.01 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/768d_1000c`        | 111.84 µs       | 99.71 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_16c`          | 1.77 µs         | 946.8 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_256c`         | 28.31 µs        | 15.48 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_4c`           | 442.5 ns        | 208.8 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_64c`          | 7.09 µs         | 3.85 µs        |
| `simd_batch_dot_product/scalar_loop/10`                           | 2.14 µs         | 2.14 µs        |
| `simd_batch_dot_product/scalar_loop/100`                          | 21.34 µs        | 21.84 µs       |
| `simd_batch_dot_product/scalar_loop/1000`                         | 214.45 µs       | 250.25 µs      |
| `simd_batch_dot_product/simd_batch/10`                            | 356.5 ns        | 209.3 ns       |
| `simd_batch_dot_product/simd_batch/100`                           | 3.80 µs         | 3.70 µs        |
| `simd_batch_dot_product/simd_batch/1000`                          | 42.53 µs        | 99.58 µs       |
| `simd_cosine_similarity/scalar/1024`                              | 1.88 µs         | 1.91 µs        |
| `simd_cosine_similarity/scalar/1536`                              | 2.83 µs         | 2.92 µs        |
| `simd_cosine_similarity/scalar/384`                               | 663.1 ns        | 635.1 ns       |
| `simd_cosine_similarity/scalar/768`                               | 1.40 µs         | 1.40 µs        |
| `simd_cosine_similarity/simd/1024`                                | 150.1 ns        | 58.3 ns        |
| `simd_cosine_similarity/simd/1536`                                | 215.5 ns        | 76.6 ns        |
| `simd_cosine_similarity/simd/384`                                 | 65.4 ns         | 26.5 ns        |
| `simd_cosine_similarity/simd/768`                                 | 115.2 ns        | 52.2 ns        |
| `simd_dot_product/scalar/1024`                                    | 624.7 ns        | 638.5 ns       |
| `simd_dot_product/scalar/1536`                                    | 946.6 ns        | 976.4 ns       |
| `simd_dot_product/scalar/384`                                     | 224.0 ns        | 208.5 ns       |
| `simd_dot_product/scalar/768`                                     | 464.4 ns        | 463.5 ns       |
| `simd_dot_product/simd/1024`                                      | 89.3 ns         | 37.0 ns        |
| `simd_dot_product/simd/1536`                                      | 129.6 ns        | 55.0 ns        |
| `simd_dot_product/simd/384`                                       | 37.5 ns         | 20.7 ns        |
| `simd_dot_product/simd/768`                                       | 69.3 ns         | 28.2 ns        |
| `simd_euclidean_distance/scalar/1024`                             | 648.2 ns        | 654.4 ns       |
| `simd_euclidean_distance/scalar/1536`                             | 973.0 ns        | 993.7 ns       |
| `simd_euclidean_distance/scalar/384`                              | 251.4 ns        | 228.4 ns       |
| `simd_euclidean_distance/scalar/768`                              | 489.1 ns        | 482.4 ns       |
| `simd_euclidean_distance/simd/1024`                               | 130.3 ns        | 43.8 ns        |
| `simd_euclidean_distance/simd/1536`                               | 189.1 ns        | 62.0 ns        |
| `simd_euclidean_distance/simd/384`                                | 55.1 ns         | 21.2 ns        |
| `simd_euclidean_distance/simd/768`                                | 99.1 ns         | 31.8 ns        |
| `simd_manhattan_distance/scalar/1024`                             | 623.9 ns        | 653.4 ns       |
| `simd_manhattan_distance/scalar/1536`                             | 945.7 ns        | 994.2 ns       |
| `simd_manhattan_distance/scalar/384`                              | 224.5 ns        | 224.2 ns       |
| `simd_manhattan_distance/scalar/768`                              | 466.2 ns        | 485.2 ns       |
| `simd_manhattan_distance/simd/1024`                               | 113.9 ns        | 48.6 ns        |
| `simd_manhattan_distance/simd/1536`                               | 167.7 ns        | 82.7 ns        |
| `simd_manhattan_distance/simd/384`                                | 47.4 ns         | 22.6 ns        |
| `simd_manhattan_distance/simd/768`                                | 87.6 ns         | 39.4 ns        |
| `simd_normalize/scalar/1024`                                      | 716.0 ns        | 763.6 ns       |
| `simd_normalize/scalar/1536`                                      | 1.08 µs         | 1.14 µs        |
| `simd_normalize/scalar/384`                                       | 275.0 ns        | 291.2 ns       |
| `simd_normalize/scalar/768`                                       | 538.8 ns        | 574.9 ns       |
| `simd_normalize/simd/1024`                                        | 144.5 ns        | 194.0 ns       |
| `simd_normalize/simd/1536`                                        | 205.9 ns        | 281.7 ns       |
| `simd_normalize/simd/384`                                         | 68.0 ns         | 64.9 ns        |
| `simd_normalize/simd/768`                                         | 111.7 ns        | 153.5 ns       |
| `simd_normalized_cosine_fast_path/cosine_full/1024`               | 149.8 ns        | 67.5 ns        |
| `simd_normalized_cosine_fast_path/cosine_full/384`                | 65.3 ns         | 28.9 ns        |
| `simd_normalized_cosine_fast_path/cosine_full/768`                | 115.3 ns        | 53.1 ns        |
| `simd_normalized_cosine_fast_path/dot_product/1024`               | 89.0 ns         | 53.9 ns        |
| `simd_normalized_cosine_fast_path/dot_product/384`                | 38.1 ns         | 21.0 ns        |
| `simd_normalized_cosine_fast_path/dot_product/768`                | 69.3 ns         | 41.6 ns        |
| `simd_prepared_query_normalized_cosine/dot_product_loop/1024`     | 86.05 µs        | 139.76 µs      |
| `simd_prepared_query_normalized_cosine/dot_product_loop/384`      | 32.98 µs        | 33.04 µs       |
| `simd_prepared_query_normalized_cosine/dot_product_loop/768`      | 66.59 µs        | 98.56 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/1024` | 150.44 µs       | 144.91 µs      |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/384`  | 66.60 µs        | 34.45 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/768`  | 117.40 µs       | 102.20 µs      |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/1024`   | 150.30 µs       | 148.05 µs      |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/384`    | 66.60 µs        | 36.54 µs       |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/768`    | 117.34 µs       | 102.04 µs      |
| `simd_query_batch_dot_product/pair_loop/128d_16c`                 | 194.3 ns        | 143.2 ns       |
| `simd_query_batch_dot_product/pair_loop/128d_256c`                | 3.11 µs         | 3.10 µs        |
| `simd_query_batch_dot_product/pair_loop/128d_4c`                  | 56.9 ns         | 39.8 ns        |
| `simd_query_batch_dot_product/pair_loop/128d_64c`                 | 750.8 ns        | 626.3 ns       |
| `simd_query_batch_dot_product/pair_loop/384d_16c`                 | 555.5 ns        | 365.8 ns       |
| `simd_query_batch_dot_product/pair_loop/384d_256c`                | 8.44 µs         | 7.72 µs        |
| `simd_query_batch_dot_product/pair_loop/384d_4c`                  | 149.2 ns        | 100.7 ns       |
| `simd_query_batch_dot_product/pair_loop/384d_64c`                 | 2.14 µs         | 1.94 µs        |
| `simd_query_batch_dot_product/pair_loop/768d_16c`                 | 1.06 µs         | 886.5 ns       |
| `simd_query_batch_dot_product/pair_loop/768d_256c`                | 16.27 µs        | 14.66 µs       |
| `simd_query_batch_dot_product/pair_loop/768d_4c`                  | 275.1 ns        | 160.4 ns       |
| `simd_query_batch_dot_product/pair_loop/768d_64c`                 | 4.10 µs         | 3.64 µs        |
| `simd_query_batch_dot_product/simd_batch/128d_16c`                | 144.7 ns        | 95.8 ns        |
| `simd_query_batch_dot_product/simd_batch/128d_256c`               | 2.09 µs         | 2.08 µs        |
| `simd_query_batch_dot_product/simd_batch/128d_4c`                 | 42.6 ns         | 31.7 ns        |
| `simd_query_batch_dot_product/simd_batch/128d_64c`                | 544.0 ns        | 379.7 ns       |
| `simd_query_batch_dot_product/simd_batch/384d_16c`                | 386.2 ns        | 195.3 ns       |
| `simd_query_batch_dot_product/simd_batch/384d_256c`               | 6.00 µs         | 5.26 µs        |
| `simd_query_batch_dot_product/simd_batch/384d_4c`                 | 102.5 ns        | 61.8 ns        |
| `simd_query_batch_dot_product/simd_batch/384d_64c`                | 1.51 µs         | 1.30 µs        |
| `simd_query_batch_dot_product/simd_batch/768d_16c`                | 751.5 ns        | 550.5 ns       |
| `simd_query_batch_dot_product/simd_batch/768d_256c`               | 11.82 µs        | 10.38 µs       |
| `simd_query_batch_dot_product/simd_batch/768d_4c`                 | 193.0 ns        | 96.2 ns        |
| `simd_query_batch_dot_product/simd_batch/768d_64c`                | 2.97 µs         | 2.54 µs        |
| `simd_squared_euclidean_fast_path/euclidean_full/1024`            | 129.4 ns        | 54.7 ns        |
| `simd_squared_euclidean_fast_path/euclidean_full/384`             | 54.9 ns         | 21.9 ns        |
| `simd_squared_euclidean_fast_path/euclidean_full/768`             | 98.3 ns         | 41.7 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/1024`         | 128.3 ns        | 54.4 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/384`          | 55.4 ns         | 21.4 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/768`          | 98.7 ns         | 41.2 ns        |
| `simd_throughput_384/cosine_similarity`                           | 65.5 ns         | 45.7 ns        |
| `simd_throughput_384/dot_product`                                 | 38.6 ns         | 33.3 ns        |
| `simd_throughput_384/euclidean_distance`                          | 56.0 ns         | 38.6 ns        |
| `simd_throughput_384/normalize`                                   | 128.0 ns        | 106.5 ns       |
| `tier_prepared_batch_sizes/int4_batch_prepared/10`                | 522.7 ns        | 1.39 µs        |
| `tier_prepared_batch_sizes/int4_batch_prepared/100`               | 5.05 µs         | 13.75 µs       |
| `tier_prepared_batch_sizes/int4_batch_prepared/1000`              | 50.34 µs        | 136.71 µs      |
| `tier_prepared_batch_sizes/int4_query_per_call/10`                | 9.36 µs         | 7.69 µs        |
| `tier_prepared_batch_sizes/int4_query_per_call/100`               | 93.45 µs        | 76.84 µs       |
| `tier_prepared_batch_sizes/int4_query_per_call/1000`              | 934.34 µs       | 763.80 µs      |
| `tier_prepared_batch_sizes/int8_batch_prepared/10`                | 121.5 ns        | 208.2 ns       |
| `tier_prepared_batch_sizes/int8_batch_prepared/100`               | 1.08 µs         | 1.98 µs        |
| `tier_prepared_batch_sizes/int8_batch_prepared/1000`              | 10.98 µs        | 19.84 µs       |
| `tier_prepared_batch_sizes/int8_query_per_call/10`                | 9.63 µs         | 5.66 µs        |
| `tier_prepared_batch_sizes/int8_query_per_call/100`               | 96.18 µs        | 56.65 µs       |
| `tier_prepared_batch_sizes/int8_query_per_call/1000`              | 961.36 µs       | 567.33 µs      |
| `tier_prepared_query/binary_query_once_1000`                      | 5.43 µs         | 47.91 µs       |
| `tier_prepared_query/binary_query_per_call_1000`                  | 1.07 ms         | 344.77 µs      |
| `tier_prepared_query/int4_query_once_1000`                        | 51.19 µs        | 140.15 µs      |
| `tier_prepared_query/int4_query_per_call_1000`                    | 940.99 µs       | 773.19 µs      |
| `tier_prepared_query/int8_query_once_1000`                        | 12.65 µs        | 20.93 µs       |
| `tier_prepared_query/int8_query_per_call_1000`                    | 950.04 µs       | 567.97 µs      |

</details>

<!-- generated:benchmarks:end -->
