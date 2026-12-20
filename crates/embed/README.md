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

- `aarch64-linux`: commit `8d12a6be1654`, recorded 2026-12-20T22:40:28+00:00
- `x86_64-linux`: commit `8d12a6be1654`, recorded 2026-12-20T22:42:49+00:00

<details>
<summary>255 benchmarks</summary>

| Benchmark                                                         | `aarch64-linux` | `x86_64-linux` |
| ----------------------------------------------------------------- | --------------- | -------------- |
| `binary_cosine_distance/binary/1024`                              | 8.7 ns          | 118.1 ns       |
| `binary_cosine_distance/binary/1536`                              | 12.2 ns         | 167.9 ns       |
| `binary_cosine_distance/binary/384`                               | 4.2 ns          | 53.4 ns        |
| `binary_cosine_distance/binary/768`                               | 7.0 ns          | 91.5 ns        |
| `binary_cosine_distance/float32_simd/1024`                        | 149.4 ns        | 82.4 ns        |
| `binary_cosine_distance/float32_simd/1536`                        | 216.8 ns        | 112.5 ns       |
| `binary_cosine_distance/float32_simd/384`                         | 67.0 ns         | 44.7 ns        |
| `binary_cosine_distance/float32_simd/768`                         | 116.3 ns        | 66.0 ns        |
| `cached_embedding_delegate/native_wrong_model_disabled_64x4096`   | 154.7 ns        | 271.6 ns       |
| `int4_cosine_distance/float32_simd/1024`                          | 149.4 ns        | 81.0 ns        |
| `int4_cosine_distance/float32_simd/1536`                          | 216.6 ns        | 112.2 ns       |
| `int4_cosine_distance/float32_simd/384`                           | 66.6 ns         | 44.3 ns        |
| `int4_cosine_distance/float32_simd/768`                           | 116.0 ns        | 66.1 ns        |
| `int4_cosine_distance/int4/1024`                                  | 126.4 ns        | 304.5 ns       |
| `int4_cosine_distance/int4/1536`                                  | 185.4 ns        | 445.0 ns       |
| `int4_cosine_distance/int4/384`                                   | 51.8 ns         | 127.5 ns       |
| `int4_cosine_distance/int4/768`                                   | 97.7 ns         | 233.3 ns       |
| `int8_batch_cosine/float32_simd/10`                               | 609.8 ns        | 414.7 ns       |
| `int8_batch_cosine/float32_simd/100`                              | 6.05 µs         | 4.48 µs        |
| `int8_batch_cosine/float32_simd/1000`                             | 63.52 µs        | 53.62 µs       |
| `int8_batch_cosine/int8_loop/10`                                  | 110.4 ns        | 175.7 ns       |
| `int8_batch_cosine/int8_loop/100`                                 | 1.11 µs         | 1.85 µs        |
| `int8_batch_cosine/int8_loop/1000`                                | 11.19 µs        | 19.18 µs       |
| `int8_prepared_dot_product/per_call/1024`                         | 2.49 µs         | 1.59 µs        |
| `int8_prepared_dot_product/per_call/127`                          | 324.9 ns        | 245.6 ns       |
| `int8_prepared_dot_product/per_call/128`                          | 322.5 ns        | 236.5 ns       |
| `int8_prepared_dot_product/per_call/129`                          | 342.1 ns        | 239.7 ns       |
| `int8_prepared_dot_product/per_call/384`                          | 936.4 ns        | 634.2 ns       |
| `int8_prepared_dot_product/per_call/768`                          | 1.87 µs         | 1.21 µs        |
| `int8_prepared_dot_product/prepared/1024`                         | 29.1 ns         | 34.3 ns        |
| `int8_prepared_dot_product/prepared/127`                          | 14.4 ns         | 17.6 ns        |
| `int8_prepared_dot_product/prepared/128`                          | 6.6 ns          | 10.1 ns        |
| `int8_prepared_dot_product/prepared/129`                          | 7.4 ns          | 10.9 ns        |
| `int8_prepared_dot_product/prepared/384`                          | 15.5 ns         | 16.1 ns        |
| `int8_prepared_dot_product/prepared/768`                          | 23.6 ns         | 29.1 ns        |
| `int8_quantization/quantize/1024`                                 | 2.48 µs         | 1.56 µs        |
| `int8_quantization/quantize/1536`                                 | 3.70 µs         | 2.31 µs        |
| `int8_quantization/quantize/384`                                  | 953.9 ns        | 604.9 ns       |
| `int8_quantization/quantize/768`                                  | 1.87 µs         | 1.19 µs        |
| `int8_raw_dot_product/dot_product_i8/1024`                        | 28.0 ns         | 35.0 ns        |
| `int8_raw_dot_product/dot_product_i8/127`                         | 12.2 ns         | 17.3 ns        |
| `int8_raw_dot_product/dot_product_i8/128`                         | 6.2 ns          | 9.5 ns         |
| `int8_raw_dot_product/dot_product_i8/129`                         | 10.7 ns         | 10.2 ns        |
| `int8_raw_dot_product/dot_product_i8/384`                         | 16.8 ns         | 15.7 ns        |
| `int8_raw_dot_product/dot_product_i8/768`                         | 23.2 ns         | 29.2 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/1024`                    | 24.4 ns         | 31.1 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/127`                     | 10.7 ns         | 13.8 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/128`                     | 5.5 ns          | 7.3 ns         |
| `int8_raw_dot_product/dot_product_i8_raw/129`                     | 6.0 ns          | 7.6 ns         |
| `int8_raw_dot_product/dot_product_i8_raw/384`                     | 12.4 ns         | 13.1 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/768`                     | 20.0 ns         | 24.9 ns        |
| `int8_vs_float32_cosine/float32_simd/1024`                        | 149.6 ns        | 80.4 ns        |
| `int8_vs_float32_cosine/float32_simd/1536`                        | 215.2 ns        | 110.2 ns       |
| `int8_vs_float32_cosine/float32_simd/384`                         | 65.5 ns         | 45.4 ns        |
| `int8_vs_float32_cosine/float32_simd/768`                         | 115.0 ns        | 66.4 ns        |
| `int8_vs_float32_cosine/int8/1024`                                | 24.6 ns         | 38.7 ns        |
| `int8_vs_float32_cosine/int8/1536`                                | 36.4 ns         | 48.9 ns        |
| `int8_vs_float32_cosine/int8/384`                                 | 12.0 ns         | 18.5 ns        |
| `int8_vs_float32_cosine/int8/768`                                 | 19.0 ns         | 33.2 ns        |
| `memory_size/search_1000_float32`                                 | 61.34 µs        | 42.11 µs       |
| `memory_size/search_1000_int8`                                    | 10.33 µs        | 17.75 µs       |
| `simd_batch_cosine/scalar_loop/10`                                | 6.42 µs         | 9.86 µs        |
| `simd_batch_cosine/scalar_loop/100`                               | 64.14 µs        | 98.47 µs       |
| `simd_batch_cosine/scalar_loop/1000`                              | 643.19 µs       | 988.06 µs      |
| `simd_batch_cosine/simd_batch/10`                                 | 611.2 ns        | 420.5 ns       |
| `simd_batch_cosine/simd_batch/100`                                | 6.05 µs         | 4.46 µs        |
| `simd_batch_cosine/simd_batch/1000`                               | 63.83 µs        | 57.71 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_1000c`    | 149.02 µs       | 88.48 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_16c`      | 2.32 µs         | 1.29 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_256c`     | 37.10 µs        | 22.46 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_4c`       | 579.3 ns        | 321.7 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_64c`      | 9.28 µs         | 5.13 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_1000c`     | 62.04 µs        | 43.80 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_16c`       | 1.00 µs         | 674.0 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_256c`      | 15.91 µs        | 10.98 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_4c`        | 248.7 ns        | 173.0 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_64c`       | 3.98 µs         | 2.66 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_1000c`     | 113.82 µs       | 69.55 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_16c`       | 1.79 µs         | 1.04 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_256c`      | 28.57 µs        | 17.87 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_4c`        | 446.5 ns        | 259.6 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_64c`       | 7.14 µs         | 4.14 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_1000c`   | 145.18 µs       | 84.19 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_16c`     | 2.31 µs         | 1.27 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_256c`    | 36.93 µs        | 22.75 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_4c`      | 574.8 ns        | 318.3 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_64c`     | 9.22 µs         | 5.08 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_1000c`    | 60.87 µs        | 43.25 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_16c`      | 982.6 ns        | 660.4 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_256c`     | 15.71 µs        | 10.83 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_4c`       | 243.8 ns        | 168.8 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_64c`      | 3.91 µs         | 2.64 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_1000c`    | 113.40 µs       | 67.93 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_16c`      | 1.78 µs         | 1.02 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_256c`     | 28.40 µs        | 17.47 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_4c`       | 442.0 ns        | 255.0 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_64c`      | 7.10 µs         | 4.08 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_1000c` | 146.02 µs       | 85.67 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_16c`   | 2.32 µs         | 1.29 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_256c`  | 37.07 µs        | 22.34 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_4c`    | 580.1 ns        | 322.6 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_64c`   | 9.27 µs         | 5.38 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_1000c`  | 62.19 µs        | 43.45 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_16c`    | 998.5 ns        | 669.7 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_256c`   | 15.91 µs        | 10.81 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_4c`     | 248.7 ns        | 171.2 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_64c`    | 3.99 µs         | 2.66 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_1000c`  | 113.80 µs       | 69.84 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_16c`    | 1.79 µs         | 1.05 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_256c`   | 28.57 µs        | 17.98 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_4c`     | 446.0 ns        | 261.8 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_64c`    | 7.15 µs         | 4.17 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_1000c`    | 86.43 µs        | 68.22 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_16c`      | 1.38 µs         | 962.5 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_256c`     | 21.55 µs        | 18.27 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_4c`       | 357.5 ns        | 229.4 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_64c`      | 5.41 µs         | 3.91 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_1000c`     | 32.77 µs        | 30.47 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_16c`       | 571.8 ns        | 406.2 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_256c`      | 8.39 µs         | 7.34 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_4c`        | 151.6 ns        | 109.2 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_64c`       | 2.13 µs         | 1.68 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_1000c`     | 67.79 µs        | 52.26 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_16c`       | 1.07 µs         | 753.6 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_256c`      | 16.49 µs        | 14.73 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_4c`        | 276.4 ns        | 179.8 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_64c`       | 4.14 µs         | 2.96 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_1000c`       | 146.72 µs       | 86.74 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_16c`         | 2.31 µs         | 1.28 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_256c`        | 36.92 µs        | 21.85 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_4c`          | 575.1 ns        | 316.9 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_64c`         | 9.23 µs         | 5.32 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/384d_1000c`        | 61.32 µs        | 42.26 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_16c`          | 979.2 ns        | 665.1 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_256c`         | 15.72 µs        | 10.48 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_4c`           | 243.7 ns        | 166.0 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_64c`          | 3.91 µs         | 2.59 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/768d_1000c`        | 112.86 µs       | 67.72 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_16c`          | 1.77 µs         | 1.02 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/768d_256c`         | 28.27 µs        | 17.62 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_4c`           | 441.5 ns        | 256.2 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_64c`          | 7.09 µs         | 4.12 µs        |
| `simd_batch_dot_product/scalar_loop/10`                           | 2.14 µs         | 3.29 µs        |
| `simd_batch_dot_product/scalar_loop/100`                          | 21.32 µs        | 32.96 µs       |
| `simd_batch_dot_product/scalar_loop/1000`                         | 214.41 µs       | 336.46 µs      |
| `simd_batch_dot_product/simd_batch/10`                            | 357.6 ns        | 270.3 ns       |
| `simd_batch_dot_product/simd_batch/100`                           | 3.79 µs         | 3.35 µs        |
| `simd_batch_dot_product/simd_batch/1000`                          | 42.50 µs        | 45.77 µs       |
| `simd_cosine_similarity/scalar/1024`                              | 1.86 µs         | 2.80 µs        |
| `simd_cosine_similarity/scalar/1536`                              | 2.83 µs         | 4.23 µs        |
| `simd_cosine_similarity/scalar/384`                               | 662.3 ns        | 995.1 ns       |
| `simd_cosine_similarity/scalar/768`                               | 1.40 µs         | 2.08 µs        |
| `simd_cosine_similarity/simd/1024`                                | 149.7 ns        | 81.8 ns        |
| `simd_cosine_similarity/simd/1536`                                | 215.3 ns        | 111.4 ns       |
| `simd_cosine_similarity/simd/384`                                 | 65.5 ns         | 43.9 ns        |
| `simd_cosine_similarity/simd/768`                                 | 115.1 ns        | 65.3 ns        |
| `simd_dot_product/scalar/1024`                                    | 625.0 ns        | 935.0 ns       |
| `simd_dot_product/scalar/1536`                                    | 945.9 ns        | 1.41 µs        |
| `simd_dot_product/scalar/384`                                     | 226.0 ns        | 337.4 ns       |
| `simd_dot_product/scalar/768`                                     | 464.8 ns        | 695.6 ns       |
| `simd_dot_product/simd/1024`                                      | 89.0 ns         | 63.7 ns        |
| `simd_dot_product/simd/1536`                                      | 129.5 ns        | 94.4 ns        |
| `simd_dot_product/simd/384`                                       | 38.4 ns         | 28.8 ns        |
| `simd_dot_product/simd/768`                                       | 69.3 ns         | 49.4 ns        |
| `simd_euclidean_distance/scalar/1024`                             | 645.4 ns        | 941.3 ns       |
| `simd_euclidean_distance/scalar/1536`                             | 961.2 ns        | 1.42 µs        |
| `simd_euclidean_distance/scalar/384`                              | 250.6 ns        | 343.8 ns       |
| `simd_euclidean_distance/scalar/768`                              | 488.7 ns        | 702.3 ns       |
| `simd_euclidean_distance/simd/1024`                               | 129.6 ns        | 67.5 ns        |
| `simd_euclidean_distance/simd/1536`                               | 187.9 ns        | 93.9 ns        |
| `simd_euclidean_distance/simd/384`                                | 56.1 ns         | 34.5 ns        |
| `simd_euclidean_distance/simd/768`                                | 99.1 ns         | 54.3 ns        |
| `simd_manhattan_distance/scalar/1024`                             | 622.4 ns        | 946.0 ns       |
| `simd_manhattan_distance/scalar/1536`                             | 943.6 ns        | 1.42 µs        |
| `simd_manhattan_distance/scalar/384`                              | 223.8 ns        | 341.9 ns       |
| `simd_manhattan_distance/scalar/768`                              | 465.6 ns        | 707.1 ns       |
| `simd_manhattan_distance/simd/1024`                               | 115.3 ns        | 62.9 ns        |
| `simd_manhattan_distance/simd/1536`                               | 168.7 ns        | 89.4 ns        |
| `simd_manhattan_distance/simd/384`                                | 48.0 ns         | 30.1 ns        |
| `simd_manhattan_distance/simd/768`                                | 88.4 ns         | 50.1 ns        |
| `simd_normalize/scalar/1024`                                      | 716.8 ns        | 1.05 µs        |
| `simd_normalize/scalar/1536`                                      | 1.11 µs         | 1.57 µs        |
| `simd_normalize/scalar/384`                                       | 275.4 ns        | 394.7 ns       |
| `simd_normalize/scalar/768`                                       | 540.2 ns        | 786.5 ns       |
| `simd_normalize/simd/1024`                                        | 146.7 ns        | 169.7 ns       |
| `simd_normalize/simd/1536`                                        | 207.0 ns        | 226.8 ns       |
| `simd_normalize/simd/384`                                         | 68.8 ns         | 71.1 ns        |
| `simd_normalize/simd/768`                                         | 113.8 ns        | 131.4 ns       |
| `simd_normalized_cosine_fast_path/cosine_full/1024`               | 149.7 ns        | 80.3 ns        |
| `simd_normalized_cosine_fast_path/cosine_full/384`                | 65.2 ns         | 43.3 ns        |
| `simd_normalized_cosine_fast_path/cosine_full/768`                | 115.1 ns        | 66.5 ns        |
| `simd_normalized_cosine_fast_path/dot_product/1024`               | 89.2 ns         | 50.4 ns        |
| `simd_normalized_cosine_fast_path/dot_product/384`                | 37.5 ns         | 24.2 ns        |
| `simd_normalized_cosine_fast_path/dot_product/768`                | 69.2 ns         | 50.1 ns        |
| `simd_prepared_query_normalized_cosine/dot_product_loop/1024`     | 85.69 µs        | 68.45 µs       |
| `simd_prepared_query_normalized_cosine/dot_product_loop/384`      | 32.57 µs        | 33.88 µs       |
| `simd_prepared_query_normalized_cosine/dot_product_loop/768`      | 66.68 µs        | 57.43 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/1024` | 150.14 µs       | 95.32 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/384`  | 66.37 µs        | 46.73 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/768`  | 117.76 µs       | 76.89 µs       |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/1024`   | 150.37 µs       | 92.15 µs       |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/384`    | 66.35 µs        | 47.27 µs       |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/768`    | 117.69 µs       | 76.53 µs       |
| `simd_query_batch_dot_product/pair_loop/128d_16c`                 | 196.5 ns        | 205.0 ns       |
| `simd_query_batch_dot_product/pair_loop/128d_256c`                | 3.03 µs         | 3.10 µs        |
| `simd_query_batch_dot_product/pair_loop/128d_4c`                  | 58.9 ns         | 55.8 ns        |
| `simd_query_batch_dot_product/pair_loop/128d_64c`                 | 750.1 ns        | 803.2 ns       |
| `simd_query_batch_dot_product/pair_loop/384d_16c`                 | 572.7 ns        | 406.3 ns       |
| `simd_query_batch_dot_product/pair_loop/384d_256c`                | 8.41 µs         | 7.22 µs        |
| `simd_query_batch_dot_product/pair_loop/384d_4c`                  | 151.8 ns        | 108.9 ns       |
| `simd_query_batch_dot_product/pair_loop/384d_64c`                 | 2.15 µs         | 1.67 µs        |
| `simd_query_batch_dot_product/pair_loop/768d_16c`                 | 1.07 µs         | 743.5 ns       |
| `simd_query_batch_dot_product/pair_loop/768d_256c`                | 16.50 µs        | 13.38 µs       |
| `simd_query_batch_dot_product/pair_loop/768d_4c`                  | 273.2 ns        | 183.2 ns       |
| `simd_query_batch_dot_product/pair_loop/768d_64c`                 | 4.13 µs         | 2.96 µs        |
| `simd_query_batch_dot_product/simd_batch/128d_16c`                | 144.4 ns        | 126.9 ns       |
| `simd_query_batch_dot_product/simd_batch/128d_256c`               | 2.10 µs         | 2.03 µs        |
| `simd_query_batch_dot_product/simd_batch/128d_4c`                 | 42.3 ns         | 37.7 ns        |
| `simd_query_batch_dot_product/simd_batch/128d_64c`                | 547.7 ns        | 488.9 ns       |
| `simd_query_batch_dot_product/simd_batch/384d_16c`                | 387.2 ns        | 248.7 ns       |
| `simd_query_batch_dot_product/simd_batch/384d_256c`               | 6.01 µs         | 5.70 µs        |
| `simd_query_batch_dot_product/simd_batch/384d_4c`                 | 102.4 ns        | 69.1 ns        |
| `simd_query_batch_dot_product/simd_batch/384d_64c`                | 1.51 µs         | 1.12 µs        |
| `simd_query_batch_dot_product/simd_batch/768d_16c`                | 751.7 ns        | 537.5 ns       |
| `simd_query_batch_dot_product/simd_batch/768d_256c`               | 11.80 µs        | 13.31 µs       |
| `simd_query_batch_dot_product/simd_batch/768d_4c`                 | 192.8 ns        | 119.7 ns       |
| `simd_query_batch_dot_product/simd_batch/768d_64c`                | 2.97 µs         | 2.18 µs        |
| `simd_squared_euclidean_fast_path/euclidean_full/1024`            | 129.6 ns        | 55.7 ns        |
| `simd_squared_euclidean_fast_path/euclidean_full/384`             | 55.6 ns         | 30.0 ns        |
| `simd_squared_euclidean_fast_path/euclidean_full/768`             | 98.0 ns         | 54.4 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/1024`         | 129.2 ns        | 51.3 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/384`          | 55.4 ns         | 25.3 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/768`          | 99.0 ns         | 49.8 ns        |
| `simd_throughput_384/cosine_similarity`                           | 65.3 ns         | 44.2 ns        |
| `simd_throughput_384/dot_product`                                 | 37.8 ns         | 28.7 ns        |
| `simd_throughput_384/euclidean_distance`                          | 56.0 ns         | 34.6 ns        |
| `simd_throughput_384/normalize`                                   | 118.2 ns        | 100.6 ns       |
| `tier_prepared_batch_sizes/int4_batch_prepared/10`                | 522.5 ns        | 1.26 µs        |
| `tier_prepared_batch_sizes/int4_batch_prepared/100`               | 5.04 µs         | 12.42 µs       |
| `tier_prepared_batch_sizes/int4_batch_prepared/1000`              | 50.29 µs        | 124.28 µs      |
| `tier_prepared_batch_sizes/int4_query_per_call/10`                | 9.58 µs         | 7.31 µs        |
| `tier_prepared_batch_sizes/int4_query_per_call/100`               | 95.62 µs        | 73.04 µs       |
| `tier_prepared_batch_sizes/int4_query_per_call/1000`              | 945.60 µs       | 731.81 µs      |
| `tier_prepared_batch_sizes/int8_batch_prepared/10`                | 121.6 ns        | 191.1 ns       |
| `tier_prepared_batch_sizes/int8_batch_prepared/100`               | 1.08 µs         | 1.80 µs        |
| `tier_prepared_batch_sizes/int8_batch_prepared/1000`              | 10.95 µs        | 17.88 µs       |
| `tier_prepared_batch_sizes/int8_query_per_call/10`                | 9.63 µs         | 6.30 µs        |
| `tier_prepared_batch_sizes/int8_query_per_call/100`               | 96.11 µs        | 62.90 µs       |
| `tier_prepared_batch_sizes/int8_query_per_call/1000`              | 961.57 µs       | 630.01 µs      |
| `tier_prepared_query/binary_query_once_1000`                      | 5.42 µs         | 52.96 µs       |
| `tier_prepared_query/binary_query_per_call_1000`                  | 1.07 ms         | 457.75 µs      |
| `tier_prepared_query/int4_query_once_1000`                        | 51.13 µs        | 126.29 µs      |
| `tier_prepared_query/int4_query_per_call_1000`                    | 940.77 µs       | 724.32 µs      |
| `tier_prepared_query/int8_query_once_1000`                        | 12.57 µs        | 20.54 µs       |
| `tier_prepared_query/int8_query_per_call_1000`                    | 949.76 µs       | 628.58 µs      |

</details>

<!-- generated:benchmarks:end -->
