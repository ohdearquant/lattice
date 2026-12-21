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
| `src/`      | 40    | 13446 | 1462    | 1204  | 312   | 210         | 0        |
| `tests/`    | 14    | 3497  | 475     | 469   | 125   | 0           | 0        |
| `benches/`  | 5     | 1616  | 286     | 366   | 0     | 0           | 0        |
| `examples/` | 5     | 372   | 91      | 68    | 0     | 0           | 0        |
| total       | 64    | 18931 | 2314    | 2107  | 437   | 210         | 0        |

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

- `aarch64-linux`: commit `8324c43e3101`, recorded 2026-12-21T01:04:15+00:00
- `x86_64-linux`: commit `8324c43e3101`, recorded 2026-12-21T01:03:22+00:00

<details>
<summary>255 benchmarks</summary>

| Benchmark                                                         | `aarch64-linux` | `x86_64-linux` |
| ----------------------------------------------------------------- | --------------- | -------------- |
| `binary_cosine_distance/binary/1024`                              | 11.4 ns         | 91.8 ns        |
| `binary_cosine_distance/binary/1536`                              | 18.3 ns         | 132.1 ns       |
| `binary_cosine_distance/binary/384`                               | 5.9 ns          | 42.2 ns        |
| `binary_cosine_distance/binary/768`                               | 10.5 ns         | 72.5 ns        |
| `binary_cosine_distance/float32_simd/1024`                        | 143.3 ns        | 71.0 ns        |
| `binary_cosine_distance/float32_simd/1536`                        | 192.1 ns        | 97.2 ns        |
| `binary_cosine_distance/float32_simd/384`                         | 62.3 ns         | 37.0 ns        |
| `binary_cosine_distance/float32_simd/768`                         | 100.0 ns        | 56.8 ns        |
| `cached_embedding_delegate/native_wrong_model_disabled_64x4096`   | 249.7 ns        | 211.3 ns       |
| `int4_cosine_distance/float32_simd/1024`                          | 229.6 ns        | 70.5 ns        |
| `int4_cosine_distance/float32_simd/1536`                          | 259.4 ns        | 97.3 ns        |
| `int4_cosine_distance/float32_simd/384`                           | 58.4 ns         | 37.0 ns        |
| `int4_cosine_distance/float32_simd/768`                           | 158.4 ns        | 56.8 ns        |
| `int4_cosine_distance/int4/1024`                                  | 168.6 ns        | 258.1 ns       |
| `int4_cosine_distance/int4/1536`                                  | 184.7 ns        | 379.5 ns       |
| `int4_cosine_distance/int4/384`                                   | 56.9 ns         | 107.4 ns       |
| `int4_cosine_distance/int4/768`                                   | 102.8 ns        | 198.3 ns       |
| `int8_batch_cosine/float32_simd/10`                               | 674.1 ns        | 326.0 ns       |
| `int8_batch_cosine/float32_simd/100`                              | 7.46 µs         | 3.60 µs        |
| `int8_batch_cosine/float32_simd/1000`                             | 94.96 µs        | 46.85 µs       |
| `int8_batch_cosine/int8_loop/10`                                  | 264.5 ns        | 156.9 ns       |
| `int8_batch_cosine/int8_loop/100`                                 | 2.20 µs         | 1.58 µs        |
| `int8_batch_cosine/int8_loop/1000`                                | 26.70 µs        | 16.68 µs       |
| `int8_prepared_dot_product/per_call/1024`                         | 2.46 µs         | 1.44 µs        |
| `int8_prepared_dot_product/per_call/127`                          | 387.6 ns        | 210.9 ns       |
| `int8_prepared_dot_product/per_call/128`                          | 352.6 ns        | 204.6 ns       |
| `int8_prepared_dot_product/per_call/129`                          | 400.7 ns        | 205.9 ns       |
| `int8_prepared_dot_product/per_call/384`                          | 952.1 ns        | 550.9 ns       |
| `int8_prepared_dot_product/per_call/768`                          | 1.93 µs         | 1.08 µs        |
| `int8_prepared_dot_product/prepared/1024`                         | 31.3 ns         | 23.3 ns        |
| `int8_prepared_dot_product/prepared/127`                          | 15.2 ns         | 14.0 ns        |
| `int8_prepared_dot_product/prepared/128`                          | 8.4 ns          | 9.9 ns         |
| `int8_prepared_dot_product/prepared/129`                          | 9.1 ns          | 10.2 ns        |
| `int8_prepared_dot_product/prepared/384`                          | 15.6 ns         | 14.5 ns        |
| `int8_prepared_dot_product/prepared/768`                          | 25.6 ns         | 17.3 ns        |
| `int8_quantization/quantize/1024`                                 | 2.42 µs         | 1.41 µs        |
| `int8_quantization/quantize/1536`                                 | 4.35 µs         | 2.13 µs        |
| `int8_quantization/quantize/384`                                  | 946.0 ns        | 528.1 ns       |
| `int8_quantization/quantize/768`                                  | 1.83 µs         | 1.05 µs        |
| `int8_raw_dot_product/dot_product_i8/1024`                        | 30.4 ns         | 21.5 ns        |
| `int8_raw_dot_product/dot_product_i8/127`                         | 11.9 ns         | 13.7 ns        |
| `int8_raw_dot_product/dot_product_i8/128`                         | 8.4 ns          | 9.7 ns         |
| `int8_raw_dot_product/dot_product_i8/129`                         | 8.8 ns          | 10.0 ns        |
| `int8_raw_dot_product/dot_product_i8/384`                         | 14.4 ns         | 14.4 ns        |
| `int8_raw_dot_product/dot_product_i8/768`                         | 24.9 ns         | 17.1 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/1024`                    | 30.6 ns         | 20.1 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/127`                     | 12.3 ns         | 11.9 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/128`                     | 8.3 ns          | 8.5 ns         |
| `int8_raw_dot_product/dot_product_i8_raw/129`                     | 7.2 ns          | 8.5 ns         |
| `int8_raw_dot_product/dot_product_i8_raw/384`                     | 15.4 ns         | 13.2 ns        |
| `int8_raw_dot_product/dot_product_i8_raw/768`                     | 22.0 ns         | 15.8 ns        |
| `int8_vs_float32_cosine/float32_simd/1024`                        | 136.1 ns        | 70.1 ns        |
| `int8_vs_float32_cosine/float32_simd/1536`                        | 185.7 ns        | 96.5 ns        |
| `int8_vs_float32_cosine/float32_simd/384`                         | 62.7 ns         | 36.1 ns        |
| `int8_vs_float32_cosine/float32_simd/768`                         | 102.0 ns        | 56.3 ns        |
| `int8_vs_float32_cosine/int8/1024`                                | 44.0 ns         | 24.5 ns        |
| `int8_vs_float32_cosine/int8/1536`                                | 51.7 ns         | 34.9 ns        |
| `int8_vs_float32_cosine/int8/384`                                 | 23.0 ns         | 16.4 ns        |
| `int8_vs_float32_cosine/int8/768`                                 | 30.3 ns         | 19.0 ns        |
| `memory_size/search_1000_float32`                                 | 87.00 µs        | 32.45 µs       |
| `memory_size/search_1000_int8`                                    | 19.98 µs        | 15.30 µs       |
| `simd_batch_cosine/scalar_loop/10`                                | 6.73 µs         | 8.47 µs        |
| `simd_batch_cosine/scalar_loop/100`                               | 65.15 µs        | 84.67 µs       |
| `simd_batch_cosine/scalar_loop/1000`                              | 770.25 µs       | 848.63 µs      |
| `simd_batch_cosine/simd_batch/10`                                 | 579.9 ns        | 320.4 ns       |
| `simd_batch_cosine/simd_batch/100`                                | 7.66 µs         | 3.56 µs        |
| `simd_batch_cosine/simd_batch/1000`                               | 89.19 µs        | 46.40 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_1000c`    | 145.59 µs       | 66.31 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_16c`      | 2.12 µs         | 1.03 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_256c`     | 35.63 µs        | 17.21 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_4c`       | 715.0 ns        | 254.8 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/1024d_64c`      | 13.26 µs        | 4.17 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_1000c`     | 58.65 µs        | 36.07 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_16c`       | 1.08 µs         | 545.9 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_256c`      | 15.55 µs        | 8.91 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_4c`        | 295.1 ns        | 145.9 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/384d_64c`       | 3.79 µs         | 2.22 µs        |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_1000c`     | 106.65 µs       | 51.97 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_16c`       | 1.75 µs         | 807.1 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_256c`      | 29.62 µs        | 13.40 µs       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_4c`        | 475.4 ns        | 202.5 ns       |
| `simd_batch_cosine_non_normalized_query/pair_loop/768d_64c`       | 9.19 µs         | 3.24 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_1000c`   | 145.83 µs       | 64.58 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_16c`     | 4.38 µs         | 1.01 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_256c`    | 48.40 µs        | 16.72 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_4c`      | 526.1 ns        | 249.3 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/1024d_64c`     | 8.25 µs         | 4.06 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_1000c`    | 58.42 µs        | 33.57 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_16c`      | 990.0 ns        | 506.3 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_256c`     | 15.09 µs        | 8.59 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_4c`       | 237.1 ns        | 132.4 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/384d_64c`      | 3.72 µs         | 2.06 µs        |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_1000c`    | 116.30 µs       | 50.42 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_16c`      | 1.61 µs         | 803.4 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_256c`     | 33.73 µs        | 13.00 µs       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_4c`       | 502.1 ns        | 199.6 ns       |
| `simd_batch_cosine_non_normalized_query/simd_batch/768d_64c`      | 12.43 µs        | 3.12 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_1000c` | 193.24 µs       | 65.49 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_16c`   | 2.63 µs         | 1.02 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_256c`  | 37.21 µs        | 17.18 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_4c`    | 629.9 ns        | 255.7 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/1024d_64c`   | 8.25 µs         | 4.08 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_1000c`  | 58.37 µs        | 34.78 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_16c`    | 1.25 µs         | 532.6 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_256c`   | 15.63 µs        | 8.55 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_4c`     | 238.2 ns        | 139.9 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/384d_64c`    | 4.36 µs         | 2.14 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_1000c`  | 151.64 µs       | 51.88 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_16c`    | 1.62 µs         | 800.8 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_256c`   | 38.10 µs        | 13.28 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_4c`     | 406.3 ns        | 207.5 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_cosine/768d_64c`    | 8.01 µs         | 3.24 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_1000c`    | 95.86 µs        | 55.93 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_16c`      | 1.56 µs         | 859.8 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_256c`     | 26.20 µs        | 14.87 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_4c`       | 296.7 ns        | 207.4 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/1024d_64c`      | 6.51 µs         | 3.41 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_1000c`     | 37.90 µs        | 25.65 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_16c`       | 512.1 ns        | 373.2 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_256c`      | 10.20 µs        | 6.23 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_4c`        | 133.9 ns        | 97.6 ns        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/384d_64c`       | 2.53 µs         | 1.55 µs        |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_1000c`     | 114.26 µs       | 44.54 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_16c`       | 981.0 ns        | 664.8 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_256c`      | 33.69 µs        | 11.37 µs       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_4c`        | 246.5 ns        | 166.3 ns       |
| `simd_batch_cosine_normalized_query/pair_loop_dot/768d_64c`       | 4.59 µs         | 2.72 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_1000c`       | 162.71 µs       | 64.86 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_16c`         | 2.36 µs         | 1.00 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_256c`        | 49.47 µs        | 16.75 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_4c`          | 691.6 ns        | 251.9 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/1024d_64c`         | 8.22 µs         | 3.99 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/384d_1000c`        | 60.09 µs        | 32.10 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_16c`          | 962.8 ns        | 496.4 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_256c`         | 17.11 µs        | 7.83 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/384d_4c`           | 235.0 ns        | 128.9 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/384d_64c`          | 3.68 µs         | 1.97 µs        |
| `simd_batch_cosine_normalized_query/simd_batch/768d_1000c`        | 131.90 µs       | 50.28 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_16c`          | 1.93 µs         | 777.4 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_256c`         | 27.82 µs        | 12.81 µs       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_4c`           | 403.5 ns        | 204.2 ns       |
| `simd_batch_cosine_normalized_query/simd_batch/768d_64c`          | 9.28 µs         | 3.13 µs        |
| `simd_batch_dot_product/scalar_loop/10`                           | 2.22 µs         | 2.86 µs        |
| `simd_batch_dot_product/scalar_loop/100`                          | 21.39 µs        | 28.60 µs       |
| `simd_batch_dot_product/scalar_loop/1000`                         | 262.64 µs       | 295.35 µs      |
| `simd_batch_dot_product/simd_batch/10`                            | 353.0 ns        | 233.5 ns       |
| `simd_batch_dot_product/simd_batch/100`                           | 6.23 µs         | 2.99 µs        |
| `simd_batch_dot_product/simd_batch/1000`                          | 93.49 µs        | 41.86 µs       |
| `simd_cosine_similarity/scalar/1024`                              | 1.78 µs         | 2.43 µs        |
| `simd_cosine_similarity/scalar/1536`                              | 2.70 µs         | 3.68 µs        |
| `simd_cosine_similarity/scalar/384`                               | 667.4 ns        | 853.5 ns       |
| `simd_cosine_similarity/scalar/768`                               | 1.37 µs         | 1.80 µs        |
| `simd_cosine_similarity/simd/1024`                                | 132.5 ns        | 67.2 ns        |
| `simd_cosine_similarity/simd/1536`                                | 186.6 ns        | 94.3 ns        |
| `simd_cosine_similarity/simd/384`                                 | 59.6 ns         | 36.5 ns        |
| `simd_cosine_similarity/simd/768`                                 | 101.0 ns        | 51.3 ns        |
| `simd_dot_product/scalar/1024`                                    | 799.6 ns        | 811.3 ns       |
| `simd_dot_product/scalar/1536`                                    | 1.04 µs         | 1.23 µs        |
| `simd_dot_product/scalar/384`                                     | 228.4 ns        | 287.3 ns       |
| `simd_dot_product/scalar/768`                                     | 441.7 ns        | 602.8 ns       |
| `simd_dot_product/simd/1024`                                      | 92.2 ns         | 51.1 ns        |
| `simd_dot_product/simd/1536`                                      | 156.8 ns        | 75.8 ns        |
| `simd_dot_product/simd/384`                                       | 34.0 ns         | 20.2 ns        |
| `simd_dot_product/simd/768`                                       | 88.3 ns         | 38.9 ns        |
| `simd_euclidean_distance/scalar/1024`                             | 604.9 ns        | 822.6 ns       |
| `simd_euclidean_distance/scalar/1536`                             | 895.8 ns        | 1.24 µs        |
| `simd_euclidean_distance/scalar/384`                              | 292.0 ns        | 298.7 ns       |
| `simd_euclidean_distance/scalar/768`                              | 499.4 ns        | 613.1 ns       |
| `simd_euclidean_distance/simd/1024`                               | 130.5 ns        | 61.6 ns        |
| `simd_euclidean_distance/simd/1536`                               | 177.5 ns        | 86.9 ns        |
| `simd_euclidean_distance/simd/384`                                | 58.9 ns         | 30.3 ns        |
| `simd_euclidean_distance/simd/768`                                | 91.8 ns         | 49.3 ns        |
| `simd_manhattan_distance/scalar/1024`                             | 593.5 ns        | 819.2 ns       |
| `simd_manhattan_distance/scalar/1536`                             | 894.7 ns        | 1.24 µs        |
| `simd_manhattan_distance/scalar/384`                              | 233.2 ns        | 294.8 ns       |
| `simd_manhattan_distance/scalar/768`                              | 442.1 ns        | 609.9 ns       |
| `simd_manhattan_distance/simd/1024`                               | 88.1 ns         | 57.3 ns        |
| `simd_manhattan_distance/simd/1536`                               | 144.5 ns        | 82.7 ns        |
| `simd_manhattan_distance/simd/384`                                | 44.2 ns         | 25.4 ns        |
| `simd_manhattan_distance/simd/768`                                | 68.8 ns         | 44.9 ns        |
| `simd_normalize/scalar/1024`                                      | 693.9 ns        | 917.7 ns       |
| `simd_normalize/scalar/1536`                                      | 1.03 µs         | 1.38 µs        |
| `simd_normalize/scalar/384`                                       | 401.0 ns        | 347.4 ns       |
| `simd_normalize/scalar/768`                                       | 582.3 ns        | 690.1 ns       |
| `simd_normalize/simd/1024`                                        | 168.1 ns        | 140.7 ns       |
| `simd_normalize/simd/1536`                                        | 241.6 ns        | 201.1 ns       |
| `simd_normalize/simd/384`                                         | 145.8 ns        | 66.6 ns        |
| `simd_normalize/simd/768`                                         | 132.0 ns        | 113.6 ns       |
| `simd_normalized_cosine_fast_path/cosine_full/1024`               | 130.1 ns        | 69.7 ns        |
| `simd_normalized_cosine_fast_path/cosine_full/384`                | 59.8 ns         | 33.4 ns        |
| `simd_normalized_cosine_fast_path/cosine_full/768`                | 99.8 ns         | 51.1 ns        |
| `simd_normalized_cosine_fast_path/dot_product/1024`               | 78.2 ns         | 55.7 ns        |
| `simd_normalized_cosine_fast_path/dot_product/384`                | 31.1 ns         | 19.9 ns        |
| `simd_normalized_cosine_fast_path/dot_product/768`                | 57.5 ns         | 33.1 ns        |
| `simd_prepared_query_normalized_cosine/dot_product_loop/1024`     | 114.63 µs       | 66.08 µs       |
| `simd_prepared_query_normalized_cosine/dot_product_loop/384`      | 38.89 µs        | 29.54 µs       |
| `simd_prepared_query_normalized_cosine/dot_product_loop/768`      | 72.26 µs        | 52.20 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/1024` | 146.96 µs       | 71.29 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/384`  | 82.88 µs        | 36.63 µs       |
| `simd_prepared_query_normalized_cosine/prepared_full_cosine/768`  | 106.54 µs       | 55.12 µs       |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/1024`   | 168.06 µs       | 69.36 µs       |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/384`    | 60.62 µs        | 37.16 µs       |
| `simd_prepared_query_normalized_cosine/prepared_meta_unit/768`    | 107.88 µs       | 57.06 µs       |
| `simd_query_batch_dot_product/pair_loop/128d_16c`                 | 267.7 ns        | 180.8 ns       |
| `simd_query_batch_dot_product/pair_loop/128d_256c`                | 3.78 µs         | 2.87 µs        |
| `simd_query_batch_dot_product/pair_loop/128d_4c`                  | 69.2 ns         | 50.5 ns        |
| `simd_query_batch_dot_product/pair_loop/128d_64c`                 | 851.2 ns        | 710.0 ns       |
| `simd_query_batch_dot_product/pair_loop/384d_16c`                 | 496.8 ns        | 432.5 ns       |
| `simd_query_batch_dot_product/pair_loop/384d_256c`                | 10.13 µs        | 7.08 µs        |
| `simd_query_batch_dot_product/pair_loop/384d_4c`                  | 132.4 ns        | 113.6 ns       |
| `simd_query_batch_dot_product/pair_loop/384d_64c`                 | 2.49 µs         | 1.78 µs        |
| `simd_query_batch_dot_product/pair_loop/768d_16c`                 | 979.5 ns        | 687.1 ns       |
| `simd_query_batch_dot_product/pair_loop/768d_256c`                | 24.11 µs        | 11.33 µs       |
| `simd_query_batch_dot_product/pair_loop/768d_4c`                  | 237.0 ns        | 168.6 ns       |
| `simd_query_batch_dot_product/pair_loop/768d_64c`                 | 5.08 µs         | 2.75 µs        |
| `simd_query_batch_dot_product/simd_batch/128d_16c`                | 142.3 ns        | 95.7 ns        |
| `simd_query_batch_dot_product/simd_batch/128d_256c`               | 3.11 µs         | 1.68 µs        |
| `simd_query_batch_dot_product/simd_batch/128d_4c`                 | 53.5 ns         | 31.2 ns        |
| `simd_query_batch_dot_product/simd_batch/128d_64c`                | 577.8 ns        | 402.0 ns       |
| `simd_query_batch_dot_product/simd_batch/384d_16c`                | 326.7 ns        | 212.7 ns       |
| `simd_query_batch_dot_product/simd_batch/384d_256c`               | 8.76 µs         | 4.02 µs        |
| `simd_query_batch_dot_product/simd_batch/384d_4c`                 | 94.4 ns         | 61.1 ns        |
| `simd_query_batch_dot_product/simd_batch/384d_64c`                | 2.33 µs         | 991.8 ns       |
| `simd_query_batch_dot_product/simd_batch/768d_16c`                | 685.5 ns        | 458.3 ns       |
| `simd_query_batch_dot_product/simd_batch/768d_256c`               | 17.81 µs        | 7.73 µs        |
| `simd_query_batch_dot_product/simd_batch/768d_4c`                 | 166.6 ns        | 105.1 ns       |
| `simd_query_batch_dot_product/simd_batch/768d_64c`                | 4.25 µs         | 1.87 µs        |
| `simd_squared_euclidean_fast_path/euclidean_full/1024`            | 149.9 ns        | 55.8 ns        |
| `simd_squared_euclidean_fast_path/euclidean_full/384`             | 68.0 ns         | 20.7 ns        |
| `simd_squared_euclidean_fast_path/euclidean_full/768`             | 138.8 ns        | 39.7 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/1024`         | 152.8 ns        | 52.8 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/384`          | 61.4 ns         | 18.4 ns        |
| `simd_squared_euclidean_fast_path/squared_euclidean/768`          | 113.9 ns        | 35.6 ns        |
| `simd_throughput_384/cosine_similarity`                           | 116.0 ns        | 33.6 ns        |
| `simd_throughput_384/dot_product`                                 | 40.7 ns         | 20.1 ns        |
| `simd_throughput_384/euclidean_distance`                          | 49.1 ns         | 22.5 ns        |
| `simd_throughput_384/normalize`                                   | 195.6 ns        | 81.5 ns        |
| `tier_prepared_batch_sizes/int4_batch_prepared/10`                | 742.2 ns        | 1.07 µs        |
| `tier_prepared_batch_sizes/int4_batch_prepared/100`               | 6.31 µs         | 10.47 µs       |
| `tier_prepared_batch_sizes/int4_batch_prepared/1000`              | 55.62 µs        | 104.50 µs      |
| `tier_prepared_batch_sizes/int4_query_per_call/10`                | 15.61 µs        | 6.21 µs        |
| `tier_prepared_batch_sizes/int4_query_per_call/100`               | 96.31 µs        | 61.88 µs       |
| `tier_prepared_batch_sizes/int4_query_per_call/1000`              | 952.90 µs       | 618.23 µs      |
| `tier_prepared_batch_sizes/int8_batch_prepared/10`                | 410.0 ns        | 168.6 ns       |
| `tier_prepared_batch_sizes/int8_batch_prepared/100`               | 3.13 µs         | 1.61 µs        |
| `tier_prepared_batch_sizes/int8_batch_prepared/1000`              | 38.58 µs        | 15.83 µs       |
| `tier_prepared_batch_sizes/int8_query_per_call/10`                | 11.59 µs        | 5.55 µs        |
| `tier_prepared_batch_sizes/int8_query_per_call/100`               | 164.47 µs       | 55.42 µs       |
| `tier_prepared_batch_sizes/int8_query_per_call/1000`              | 1.22 ms         | 554.58 µs      |
| `tier_prepared_query/binary_query_once_1000`                      | 8.15 µs         | 41.14 µs       |
| `tier_prepared_query/binary_query_per_call_1000`                  | 1.10 ms         | 394.67 µs      |
| `tier_prepared_query/int4_query_once_1000`                        | 53.57 µs        | 106.91 µs      |
| `tier_prepared_query/int4_query_per_call_1000`                    | 942.85 µs       | 618.98 µs      |
| `tier_prepared_query/int8_query_once_1000`                        | 21.65 µs        | 17.77 µs       |
| `tier_prepared_query/int8_query_per_call_1000`                    | 1.28 ms         | 552.41 µs      |

</details>

<!-- generated:benchmarks:end -->
