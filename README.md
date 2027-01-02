# Lattice

A pure Rust engine that runs transformer models on your own machine: chat, embeddings,
reranking, decisions, document OCR and forecasting. It uses Metal on Apple Silicon and AVX2 or
NEON on the CPU.

[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![Crates.io](https://img.shields.io/crates/v/lattice-embed.svg)](https://crates.io/crates/lattice-embed)
[![CI](https://github.com/ohdearquant/lattice/actions/workflows/ci.yml/badge.svg)](https://github.com/ohdearquant/lattice/actions)

**[Quick start](#quick-start)** · **[Supported models](#supported-models)** ·
**[Lattice Studio](#lattice-studio)** · **[Documentation](#documentation)**

No ONNX, no Python, no CUDA and no external ML runtime. Weight loading, tokenizers, the forward
pass, quantization and LoRA training are all written in Rust, with hand-written Metal shaders and
SIMD kernels.

## Quick start

### Chat and serve

```bash
# macOS with Metal
cargo install lattice-serve --bin lattice --features f16,metal-gpu
# Linux, or a Mac without Metal
cargo install lattice-serve --bin lattice --features f16

lattice pull qwen3.5-0.8b     # download and verify a model
lattice chat qwen3.5-0.8b     # talk to it

# OpenAI-compatible server on http://127.0.0.1:8080
lattice serve --model ~/.lattice/models/qwen3.5-0.8b
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3.5-0.8b", "messages": [{"role": "user", "content": "Hello"}]}'
```

The build requires Rust 1.93 or later. Prebuilt binaries, building from source, 4-bit models and
Raspberry Pi are covered in [Getting started](docs/getting-started.md).

### Embed text from Rust

`lattice-embed` runs every embedding model [listed below](#embeddings). If your application accepts no outside
packages, use [lattice-encoder-embeddinggemma2](crates/models/embeddinggemma2/encoder/README.md): EmbeddingGemma 2 on the
CPU with the Rust standard library alone, from a model file you convert once.

```toml
[dependencies]
lattice-embed = "0.25"
tokio = { version = "1", features = ["full"] }
```

```rust
use lattice_embed::{EmbeddingModel, EmbeddingService, NativeEmbeddingService};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let service = NativeEmbeddingService::default();
    let texts = vec!["First document".to_string(), "Second document".to_string()];

    // The weights are downloaded and verified on first use.
    let vectors = service.embed(&texts, EmbeddingModel::BgeSmallEnV15).await?;

    let similarity = lattice_embed::utils::cosine_similarity(&vectors[0], &vectors[1]);
    println!("{similarity:.4}");
    Ok(())
}
```

## Supported models

"Library" means the model runs through its Rust crate and has no `lattice` command yet.
[docs/models.md](docs/models.md) gives the limits, formats and sizes of each one.

### Text generation

| Model                           | CPU       | Metal      | `lattice serve` | LoRA                    | Notes                                                          |
| ------------------------------- | --------- | ---------- | --------------- | ----------------------- | -------------------------------------------------------------- |
| Qwen3.5 0.8B, 2B                | yes       | yes        | CPU, Metal      | yes                     | 4-bit and 8-bit weights, image input on Metal                  |
| Qwen3.6 27B                     | yes       | yes, 4-bit | CPU, Metal      | yes                     | Dense; text only                                               |
| Qwen3.6 35B-A3B                 | yes       | partial    | CPU             | yes, not in the experts | Mixture of experts; Metal does not read a whole prompt at once |
| Gemma 4 E2B                     | yes       | no         | CPU             | no                      | Text only; also `lattice generate` and `lattice score`         |
| Inkling 2                       | yes       | library    | CPU             | no                      | Looped mixture of experts; text only                           |
| Qwen4 35B-A3B                   | reference | library    | no              | no                      | Mixture of experts; text only; build from this repository      |
| Nemotron Labs Cascade 3 30B A3B | reference | library    | no              | no                      | Mamba-2, attention and experts; build from this repository     |
| Muse Glimmer 1.5 30B            | reference | no         | no              | no                      | Text only; build from this repository                          |

"Reference" is a CPU decoder written for checking results, with no work done on its speed.

"LoRA" says whether the model can run with an adapter. The server applies adapters on Metal; on the CPU
they run through the library. BERT cross-encoders take one through the library too, and no other model
does. [docs/models.md](docs/models.md#lora-adapters) has the details.

### Embeddings

| Model                                  | Dimensions     | Max tokens | Metal | Get it         |
| -------------------------------------- | -------------- | ---------- | ----- | -------------- |
| BGE small, base, large (English, v1.5) | 384, 768, 1024 | 512        | no    | automatic      |
| Multilingual E5 small, base            | 384, 768       | 512        | no    | automatic      |
| all-MiniLM-L6-v2                       | 384            | 256        | no    | automatic      |
| paraphrase-multilingual-MiniLM-L12-v2  | 384            | 128        | no    | automatic      |
| Qwen3-Embedding 0.6B, 4B               | 1024, 2560     | 2048       | yes   | `lattice pull` |
| EmbeddingGemma 2 (text and images)     | 768            | 8192       | yes   | `lattice pull` |

Every model in this table runs on the CPU. Qwen3-Embedding and EmbeddingGemma 2 can also return
shorter vectors, down to 32 dimensions.

### Reranking, decisions, documents and forecasting

| Model                                              | Task                                                             | Runs on                     | How to use it                    |
| -------------------------------------------------- | ---------------------------------------------------------------- | --------------------------- | -------------------------------- |
| BERT cross-encoders, such as ms-marco-MiniLM-L6-v2 | Score a query against a document                                 | CPU                         | library                          |
| decider-0.8b                                       | Choose between given options in one pass, with no generated text | CPU, Metal                  | `lattice serve`, `/v1/systemone` |
| PaddleOCR-VL 1.6                                   | Read text from an image                                          | CPU, optional Metal decoder | library                          |
| Chronos-2, Toto 2.0                                | Quantile forecasts for one or several related series             | CPU                         | `lattice forecast`               |
| Reverso                                            | Point forecasts for a single series                              | CPU                         | `lattice forecast`               |

## What else it does

- **HTTP server.** Chat completions, Anthropic-style messages, embeddings, model list and LoRA
  routes, with streaming. See the [HTTP API](docs/serve-http-api.md).
- **Quantization.** `lattice quantize` writes 4-bit copies, plain or with
  [QuaRot](docs/q4-quantization.md) rotations.
- **LoRA.** For Qwen3.5: train adapters with `lattice-tune`, load PEFT files, and switch adapters per
  request without reloading the model.
- **Structured output.** Decoding constrained by JSON Schema or GBNF.
- **Vector math.** Runtime-dispatched SIMD for cosine, dot product, L2 and quantized vectors in
  `lattice-simd`.

The workspace is split into small crates that can be used on their own.
[docs/architecture.md](docs/architecture.md) lists all of them.

## Lattice Studio

Lattice Studio is a native macOS app (macOS 14 or later) over the same engine: chat, serve,
quantize, train LoRA adapters, compare embeddings and manage your model library in one window.
The [installation guide](apps/macos/INSTALL.md) covers building, installing and a first model.

## Benchmarks

Performance depends on hardware, model and context length, so measure on your own machine.
[docs/performance.md](docs/performance.md) compares CPU embedding with ONNX Runtime, PyTorch,
llama.cpp and OpenVINO. [docs/benchmarks.md](docs/benchmarks.md) explains the methods. For
example, this runs the vector-math benchmarks and needs no model:

```bash
cargo bench -p lattice-embed --bench simd
```

## Documentation

| Page                                       | What it covers                                                |
| ------------------------------------------ | ------------------------------------------------------------- |
| [Getting started](docs/getting-started.md) | Install, get a model, embed text, feature flags, Raspberry Pi |
| [Models](docs/models.md)                   | Every supported model, its limits and weight formats          |
| [HTTP API](docs/serve-http-api.md)         | Routes, streaming, errors, LoRA selection                     |
| [Command-line tools](docs/cli-tools.md)    | `lattice` commands and the standalone tools                   |
| [Quantization](docs/q4-quantization.md)    | 4-bit and QuaRot conversion with a quality check              |
| [Examples](docs/examples.md)               | Code samples for common tasks                                 |
| [Architecture](docs/architecture.md)       | Crates, dependencies and design                               |
| [CPU performance](docs/performance.md)     | Embedding time and memory beside other engines, by release    |
| [Benchmarks](docs/benchmarks.md)           | Methods and results                                           |
| [Roadmap](docs/ROADMAP.md)                 | What comes next                                               |
| [Contributing](docs/CONTRIBUTING.md)       | Building, testing and pull requests                           |
| [Decision records](docs/adr/)              | Why the engine is built the way it is                         |

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in
this work shall be dual-licensed as above, without any additional terms or conditions.

Built by [Ocean (HaiyangLi)](https://github.com/ohdearquant). Powers
[khive](https://khive.ai), a cognitive infrastructure for AI agents.
