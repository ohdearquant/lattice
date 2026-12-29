# Lattice Roadmap

This page says where the engine is and what comes next. Each release takes one area, so releases
stay small and a change in speed or memory can be traced to its cause. The order can change, and
the [issue tracker](https://github.com/ohdearquant/lattice/issues) has the current status.
Last revised: December 2026.

## Where the engine is

Lattice runs text generation, embedding, reranking, decision, document and forecasting models in
Rust, on Metal and on AVX2 and NEON CPUs. [models.md](models.md) lists every supported model and
its limits. Around the models there are:

- a command-line tool and an OpenAI-compatible HTTP server (`lattice`)
- Lattice Studio, a native macOS app over the same engine
- 4-bit and 8-bit weights, including rotation-based QuaRot
- LoRA training, per-request adapter selection and adapter mixtures
- decoding constrained by JSON Schema or GBNF

Results and methods are in [benchmarks.md](benchmarks.md).

## Next, one area at a time

1. **More embedding models.** Newer small multilingual encoders with longer context.
2. **Embedding speed and memory on the CPU.** Every embedding model already supported: time per
   request, memory while loading and memory while running.
3. **Decisions from any model.** Today one checkpoint answers multiple-choice questions in a single
   pass (`/v1/systemone`). The aim is one conversion that gives other language models the same route.
4. **Decision models on Metal.** The same read-out on the GPU for every converted model.
5. **Several models in one server.** One process that holds and serves more than one model.
6. **Looped models on Metal.** Speed for models that run the same layers several times per token,
   such as Inkling 2.
7. **Mixture of experts on Metal.** First Qwen4, then the other small expert models listed in
   [models.md](models.md).

Audio input ([#565](https://github.com/ohdearquant/lattice/issues/565)) is planned and has no
place in this order yet.

## Always in progress

- **Correctness.** Greedy output is compared with Hugging Face Transformers in CI, and numeric
  kernels are tested against a reference.
- **Server and Studio.** Strict request validation, reuse of earlier turns and correct streaming.
- **Quantization quality.** Perplexity is tracked beside every weight format.

## How work lands

A performance change carries a before and after measurement. A new model starts with a CPU decoder
that is checked against a reference, and the Metal decoder is then checked against the CPU one.
