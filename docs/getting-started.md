# Getting Started

This page covers the `lattice` command, the embedding library, feature flags and Raspberry Pi.
[models.md](models.md) lists what can run.

## Install the command-line tool

### With Cargo

```bash
# macOS with Metal
cargo install lattice-serve --bin lattice --features f16,metal-gpu

# Linux, or macOS without the GPU
cargo install lattice-serve --bin lattice --features f16
```

This needs Rust 1.93 or later and installs `~/.cargo/bin/lattice`. BF16 and F16 weights load with
any feature set; `f16` adds the F8_E4M3 and F8_E5M2 types. Releases before 0.16 shipped the command
in `lattice-inference`.

### Prebuilt binaries

[GitHub releases](https://github.com/ohdearquant/lattice/releases) carry
`lattice-<version>-<target>.tar.gz` and a `.sha256` file for `aarch64-apple-darwin` (with Metal),
`x86_64-unknown-linux-gnu` and `aarch64-unknown-linux-gnu` (CPU only). Early releases have no
binaries, so check the release's file list first.

```bash
VERSION=<version>
TARGET=aarch64-apple-darwin   # or x86_64-unknown-linux-gnu / aarch64-unknown-linux-gnu

curl -LO "https://github.com/ohdearquant/lattice/releases/download/v${VERSION}/lattice-${VERSION}-${TARGET}.tar.gz"
curl -LO "https://github.com/ohdearquant/lattice/releases/download/v${VERSION}/lattice-${VERSION}-${TARGET}.tar.gz.sha256"

# Verify before extracting
shasum -a 256 -c "lattice-${VERSION}-${TARGET}.tar.gz.sha256"

tar -xzf "lattice-${VERSION}-${TARGET}.tar.gz"
./lattice-${VERSION}-${TARGET}/lattice --help
```

### From source

```bash
git clone https://github.com/ohdearquant/lattice
cd lattice

cargo build --release -p lattice-serve --bin lattice --features f16             # CPU
cargo build --release -p lattice-serve --bin lattice --features f16,metal-gpu   # macOS with Metal
```

The binary is `target/release/lattice`. Metal needs macOS 14 or later.

## Get a model and chat

```bash
lattice pull qwen3.5-0.8b     # download a pinned snapshot and check every file
lattice chat qwen3.5-0.8b     # interactive

# One answer, then exit. The prompt is used literally and stdin is not read.
lattice chat qwen3.5-0.8b -p "Hello"
```

`lattice pull` knows five snapshots: `qwen3.5-0.8b`, `qwen3.5-2b`, `qwen3-embedding-0.6b`,
`qwen3-embedding-4b` and `embeddinggemma-2`. For another supported model, download its files
yourself and pass the directory:

```bash
lattice chat --model /path/to/checkpoint
lattice doctor --model /path/to/checkpoint   # check memory and files without loading weights
```

`lattice list` shows the models in the cache, and `lattice info <name>` checks one of them.

## Serve a model

```bash
lattice serve --model ~/.lattice/models/qwen3.5-0.8b --port 8080
```

The server listens on 127.0.0.1 unless `--host` says otherwise, and it has no authentication.
Routes, streaming and errors are in [serve-http-api.md](serve-http-api.md).

## Use 4-bit weights on a Mac

```bash
lattice quantize qwen3.5-0.8b --to q4

lattice chat --model ~/.lattice/models/qwen3.5-0.8b-q4 \
  --tokenizer-dir ~/.lattice/models/qwen3.5-0.8b
```

The original model stays as it is. 4-bit weights run on Metal only.
[q4-quantization.md](q4-quantization.md) covers QuaRot and a quality check.

## Embed text from Rust

```toml
[dependencies]
lattice-embed = "0.25"
tokio = { version = "1", features = ["rt-multi-thread", "macros"] }
```

```rust
use lattice_embed::{
    EmbeddingModel, EmbeddingService, NativeEmbeddingService, utils::cosine_similarity,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let service = NativeEmbeddingService::default();
    let model = EmbeddingModel::default(); // BGE-small-en-v1.5, 384 dimensions

    let texts = vec![
        "Rust is a systems programming language".to_string(),
        "Rust targets performance and memory safety".to_string(),
        "The weather in Paris today".to_string(),
    ];
    let vectors = service.embed(&texts, model).await?;

    println!("related:   {:.4}", cosine_similarity(&vectors[0], &vectors[1]));
    println!("unrelated: {:.4}", cosine_similarity(&vectors[0], &vectors[2]));
    Ok(())
}
```

The first call downloads the weights to `~/.lattice/models/bge-small-en-v1.5/`. Later calls use
that copy. `embed_one` takes a single text.

### Choose a model

```rust
use lattice_embed::EmbeddingModel;

// English, from fastest to largest
let _ = EmbeddingModel::BgeSmallEnV15;  // 384 dimensions, 512 tokens
let _ = EmbeddingModel::BgeBaseEnV15;   // 768 dimensions, 512 tokens
let _ = EmbeddingModel::BgeLargeEnV15;  // 1024 dimensions, 512 tokens

// Multilingual
let _ = EmbeddingModel::MultilingualE5Small;  // 384 dimensions, 512 tokens
let _ = EmbeddingModel::MultilingualE5Base;   // 768 dimensions, 512 tokens

// Longer input and adjustable size. Get these with `lattice pull` first.
let _ = EmbeddingModel::Qwen3Embedding0_6B;  // 1024 dimensions, 2048 tokens
let _ = EmbeddingModel::Qwen3Embedding4B;    // 2560 dimensions, 2048 tokens
let _ = EmbeddingModel::EmbeddingGemma2;     // 768 dimensions, 8192 tokens, text and images

// Sentence Transformers
let _ = EmbeddingModel::AllMiniLmL6V2;                      // 384 dimensions, 256 tokens
let _ = EmbeddingModel::ParaphraseMultilingualMiniLmL12V2;  // 384 dimensions, 128 tokens
```

A model can also be parsed from its name, in any letter case:

```rust
let model: EmbeddingModel = "bge-base".parse()?;
let model: EmbeddingModel = "BAAI/bge-large-en-v1.5".parse()?;
```

### Queries and documents

Several models expect different text in front of a search query and a document. Use these calls and
the right text is added for the model you chose:

```rust
let queries = service.embed_query(&query_texts, model).await?;
let documents = service.embed_passage(&document_texts, model).await?;
```

`embed` and `embed_one` use the text exactly as given.

### Shorter vectors

Qwen3-Embedding and EmbeddingGemma 2 can return fewer dimensions, from 32 up to their full size:

```rust
use lattice_embed::{EmbeddingModel, ModelConfig};

let config = ModelConfig::try_new(EmbeddingModel::Qwen3Embedding4B, Some(512))?;
assert_eq!(config.dimensions(), 512);
```

Vectors of different sizes cannot be compared, so store them separately.

## Feature flags

### lattice-embed

| Feature                    | Default | Description                                                               |
| -------------------------- | ------- | ------------------------------------------------------------------------- |
| `embeddinggemma2`          | yes     | EmbeddingGemma 2, text and images                                         |
| `bert`                     | yes     | BGE, multilingual E5 and MiniLM                                           |
| `qwen3-embedding`          | no      | Qwen3-Embedding                                                           |
| `qwen35-vision`            | no      | Image embeddings with Qwen3.5                                             |
| `native`                   | no      | All four model families                                                   |
| `image`                    | yes     | PNG and JPEG decoding for image embeddings                                |
| `download`                 | yes     | Downloads on first use                                                    |
| `metal-gpu`                | no      | Metal on macOS for Qwen3-Embedding and EmbeddingGemma 2                   |
| `x86-gemm`, `aarch64-gemm` | no      | The `gemm` crate for matrix products                                      |
| `wasm`                     | no      | WebAssembly bindings for the `bert` models                                |
| `avx512`                   | no      | Does nothing and is kept for old manifests; AVX-512 is chosen at run time |

Loading a model whose family is not in the build returns an error that names the feature.

To build without the downloader, for WebAssembly or a cross-compile, use `--no-default-features` and
name the families, for example `--features embeddinggemma2,bert`.

### lattice-inference

| Feature     | Default | Description                                |
| ----------- | ------- | ------------------------------------------ |
| `download`  | yes     | Model downloads with checksum verification |
| `image`     | yes     | PNG and JPEG decoding                      |
| `f16`       | no      | F8_E4M3 and F8_E5M2 tensors                |
| `metal-gpu` | no      | Metal backend                              |
| `wgpu-gpu`  | no      | WGPU backend for Qwen3-Embedding           |
| `backfill`  | no      | Re-embedding coordinator (uses `rusqlite`) |

`mixture` and `router-learning` add LoRA routing, and `train-backward` adds gradients. Each model
family is also a feature, and all of them are on by default: `bert`, `qwen3`,
`embeddinggemma2`, `qwen35`, `gemma4`, `ernie45` and `paddleocr-vl`.

### lattice-serve

`download` is on by default. `f16` and `metal-gpu` do the same as above. `mixture` and
`router-learning` add routing between LoRA adapters to the server.

## JavaScript

Two npm packages run the BERT-family embedding models:

- [`@khive-ai/lattice-embed`](../npm/lattice-embed-native/README.md): native Node.js bindings. It
  reads a model directory on disk.
- [`@khive-ai/lattice-embed-wasm`](../npm/lattice-embed-wasm/README.md): WebAssembly, for browsers and
  other JavaScript runtimes.

## Raspberry Pi and other ARM Linux boards

Lattice runs on 64-bit ARM Linux with NEON kernels and no GPU. CI builds and tests on
`ubuntu-24.04-arm`.

- **A 64-bit system is required.** `uname -m` must print `aarch64`.
- **Install Rust with rustup** (1.93 or later) and build with `--features f16`. Leave `metal-gpu`
  off.
- **Use 8 GB of memory for chat models.** By default the CPU path converts BF16 weights to f32, so
  Qwen3.5-0.8B takes about 3.2 GB while running and more while loading. Embedding models are much
  smaller: bge-small is about 130 MB and runs on a 4 GB board.
- **Expect a long build**, tens of minutes on a Pi 5. You can also cross-compile for
  `aarch64-unknown-linux-gnu`.
- **Expect slow generation.** The CPU path is limited by memory bandwidth, so a Pi is good for
  trying the engine and for embeddings.

## Where models are stored

Models live in `~/.lattice/models/<name>/`, or under `LATTICE_MODEL_CACHE` if it is set. Downloads
come from a commit pinned for each model, with a checksum for each file, so a change upstream cannot
alter what you get. `LATTICE_OFFLINE=1` refuses downloads.

To use files you already have, put them in the directory named after the model before the first
call. How the tokenizer is chosen from those files is in [models.md](models.md#tokenizers).
