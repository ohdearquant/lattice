# Supported Models

What Lattice runs today, on which processor, and with which limits. The [README](../README.md)
has the short version of these tables.

The words used here:

- **served**: `lattice serve` answers requests for the model.
- **library**: the model runs through its Rust crate and has no `lattice` command.
- **reference**: a CPU decoder written for checking results, with no work done on its speed.
- **published**: the crate is on crates.io. The others are built from this repository.

Metal needs macOS and the `metal-gpu` feature.

## Text generation

| Model                           | Crate                        | CPU       | Metal      | Served     | Published |
| ------------------------------- | ---------------------------- | --------- | ---------- | ---------- | --------- |
| Qwen3.5 0.8B, 2B                | `lattice-model-qwen35`       | yes       | yes        | CPU, Metal | yes       |
| Qwen3.6 27B                     | `lattice-model-qwen35`       | yes       | yes, 4-bit | CPU, Metal | yes       |
| Qwen3.6 35B-A3B                 | `lattice-model-qwen35`       | yes       | partial    | CPU        | yes       |
| Gemma 4 E2B                     | `lattice-model-gemma4`       | yes       | no         | CPU        | yes       |
| Inkling 2                       | `lattice-model-inkling2`     | yes       | library    | CPU        | yes       |
| Qwen4 35B-A3B                   | `lattice-model-qwen4`        | reference | library    | no         | no        |
| Nemotron Labs Cascade 3 30B A3B | `lattice-model-nemotron-h`   | reference | library    | no         | no        |
| Muse Glimmer 1.5 30B            | `lattice-model-muse-glimmer` | reference | no         | no         | no        |

`lattice chat` opens Qwen3.5 and Qwen3.6 checkpoints. `lattice generate` and `lattice score` run
Gemma 4 E2B and Qwen3.5 safetensors checkpoints on the CPU.

### Qwen3.5 and Qwen3.6

These models alternate gated linear-attention layers with softmax-attention layers. In the 0.8B
model 18 of the 24 layers are linear.

| Preset                         | Layers | Hidden size | Feed-forward                             |
| ------------------------------ | ------ | ----------- | ---------------------------------------- |
| `Qwen35Config::qwen35_0_8b`    | 24     | 1,024       | dense                                    |
| `Qwen35Config::qwen35_2b`      | 24     | 2,048       | dense                                    |
| `Qwen35Config::qwen36_27b`     | 64     | 5,120       | dense                                    |
| `Qwen35Config::qwen36_35b_a3b` | 40     | 2,048       | 256 experts, top 8, plus a shared expert |

A checkpoint is a directory with `config.json`, `tokenizer.json` and one or more safetensors files.
The settings are read from its `config.json`; the presets alone do not make a checkpoint
compatible.

### Qwen3.6 generation support by variant

| Variant             | Works                                                                                                         | Limited                                                                                                                         | Refused                                                                                                               |
| ------------------- | ------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| **Qwen3.6 27B**     | Safetensors on the CPU. 4-bit on Metal through `lattice chat` and `lattice serve`.                            | On Metal the linear-attention layers read a prompt one step at a time, because the chunked path accepts only the 0.8B geometry. | QuaRot conversion, because the hidden size is not a power of two.                                                     |
| **Qwen3.6 35B-A3B** | Safetensors on the CPU with `--cpu-weight-store f32`. 4-bit conversion, Metal loading and single-token steps. | On Metal the experts are held in a bounded cache, and chat and serve are not generally supported.                               | Reading a prompt of several tokens on Metal without a LoRA adapter (`UnsupportedModel`). 8-bit and QuaRot conversion. |

The comparison of the full 27B and 35B checkpoints with a reference is tracked in
[#617](https://github.com/ohdearquant/lattice/issues/617).

**Images.** On Metal a Qwen3.5 checkpoint that contains its vision weights accepts one inline PNG
or JPEG per chat request, without streaming. CPU chat routes refuse images. Both Qwen3.6 presets
are text only.

**Multi-token prediction** on Metal is experimental and off by default.

### Gemma 4 E2B

The text model runs from safetensors on the CPU. Images, audio and 4-bit files are not supported.
The server refuses `stop` strings, `logprobs`, LoRA and a positive `reasoning_budget` for this
model, and never ignores them silently. The checkpoint's files are described in
[gemma4.md](gemma4.md).

### Inkling 2

Inkling 2 (`model_type` `inkling2_loop`) runs a group of stored layers several times for every
token, with a mixture of experts inside. Experts stay in their stored NVFP4 or MXFP8 form.
`lattice serve` runs it on the CPU. With `metal-gpu`, the crate's `metal::Decoder` runs the same
decoder on the GPU, one token at a time. The vision tower and multi-token prediction do not run.
The design is in [ADR-106](adr/ADR-106-inkling2-loop-model.md).

### Qwen4 35B-A3B

The crate has the tokenizer, the conversation format, a 4-bit converter (`quantize_qwen4`), a CPU
reference and a Metal text decoder. The vision tower and multi-token prediction do not run. The
[crate README](../crates/models/qwen4/README.md) explains the conversion.

### Nemotron Labs Cascade 3 30B A3B

A hybrid of Mamba-2, attention and expert layers. The crate has the conversation format, a
converter that gives the experts 4 bits and most other matrices 8 (`quantize_nemotron_h`), a CPU
reference and a Metal decoder that reads up to 1,024 prompt tokens together. The
[crate README](../crates/models/nemotron-h/README.md) explains both.

### Muse Glimmer 1.5 30B

The crate checks the layout of the text and vision checkpoint and runs the text decoder on the CPU
as a reference. The vision tower does not run.

## Decisions

[decider-0.8b](https://huggingface.co/Mapika/decider-0.8b) reads a state and a set of questions and
returns a probability for every option in a single pass, with no generated text. It is a Qwen3.5
checkpoint with a `decider_config.json`, and `lattice serve` adds the `/v1/systemone` route when
that file is present. The [serve README](../crates/serve/README.md) shows how to install and start
it. [ADR-098](adr/ADR-098-decision-readout.md) describes the format.

## Embeddings

The `EmbeddingModel` type of `lattice-embed` lists these models. All of them run on the CPU.
Their crates are `lattice-model-bert`, `lattice-model-qwen3-embedding` and
`lattice-model-embeddinggemma2`.

| Variant                             | Hugging Face ID                                               | Dimensions | Max tokens | Pooling    | Metal | Get it                              |
| ----------------------------------- | ------------------------------------------------------------- | ---------- | ---------- | ---------- | ----- | ----------------------------------- |
| `BgeSmallEnV15`                     | `BAAI/bge-small-en-v1.5`                                      | 384        | 512        | CLS        | no    | automatic                           |
| `BgeBaseEnV15`                      | `BAAI/bge-base-en-v1.5`                                       | 768        | 512        | CLS        | no    | automatic                           |
| `BgeLargeEnV15`                     | `BAAI/bge-large-en-v1.5`                                      | 1024       | 512        | CLS        | no    | automatic                           |
| `MultilingualE5Small`               | `intfloat/multilingual-e5-small`                              | 384        | 512        | mean       | no    | automatic                           |
| `MultilingualE5Base`                | `intfloat/multilingual-e5-base`                               | 768        | 512        | mean       | no    | automatic                           |
| `AllMiniLmL6V2`                     | `sentence-transformers/all-MiniLM-L6-v2`                      | 384        | 256        | mean       | no    | automatic                           |
| `ParaphraseMultilingualMiniLmL12V2` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384        | 128        | mean       | no    | automatic                           |
| `Qwen3Embedding0_6B`                | `Qwen/Qwen3-Embedding-0.6B`                                   | 1024       | 2048       | last token | yes   | `lattice pull qwen3-embedding-0.6b` |
| `Qwen3Embedding4B`                  | `Qwen/Qwen3-Embedding-4B`                                     | 2560       | 2048       | last token | yes   | `lattice pull qwen3-embedding-4b`   |
| `EmbeddingGemma2`                   | `google/embeddinggemma-2`                                     | 768        | 8192       | mean       | yes   | `lattice pull embeddinggemma-2`     |

- **Shorter vectors.** Qwen3-Embedding and EmbeddingGemma 2 accept any output size from 32 up to
  their full size, through `ModelConfig::try_new(model, Some(dim))`.
- **Prefixes.** E5 and EmbeddingGemma 2 expect different text in front of queries and documents;
  BGE and Qwen3-Embedding expect it in front of queries only. `query_instruction()` and
  `document_instruction()` return the text, and `embed_query()` and `embed_passage()` add it.
- **Length.** Longer input is cut at the limit in the table. Qwen3-Embedding's own configuration
  allows more positions than the 2,048 tokens used here.
- **Images.** EmbeddingGemma 2 embeds images and text in one space, in the library and in the
  `embed` program.
- **Over HTTP and in the `lattice` command.** `lattice embed --model <dir>` and
  `lattice serve --embedding-model <dir>` take EmbeddingGemma 2 and the BERT-family models for text.
  `lattice serve` can also embed text and images through a Qwen3.5 vision-language embedding
  checkpoint, see [`/v1/embeddings`](serve-http-api.md#post-v1embeddings).
- **Your own checkpoint.** A `tokenizer.json` can declare its own regular expression, in the `Split`
  of a BPE tokenizer or in the `Replace` of a SentencePiece normalizer. Lattice runs the ones the
  models above use. For any other, turn on the `declared-patterns` feature of `lattice-embed`, which
  adds the `regex` crate. Without it the file is refused at load, with an error that names the feature.
  `lattice-inference`, `lattice-serve` and the `lattice` command have it on. `lattice-embed` in the
  same build then runs such a file too, because they share one `lattice-tokenizer`.
- **WordPiece and Unigram.** A missing or null `pre_tokenizer` is allowed. WordPiece accepts
  `BertPreTokenizer`. Unigram accepts `Metaspace` alone or after `WhitespaceSplit`. Both loaders
  reject other steps, including `Split`, even with `declared-patterns` enabled. See the
  [supported settings](../crates/tokenizer/README.md#pre-tokenizers).
- `TextEmbedding3Small` is a placeholder for a remote model. The native service refuses it.

Two crates run an embedding model on the CPU with only the standard library. Both read a converted
model file. Their `StrictEncoder` is for applications that store vectors: it opens only the exact file
they name, refuses long text unless the caller asks for its beginning, and returns the identity of the
model with every batch.

- [`lattice-encoder-embeddinggemma2`](../crates/models/embeddinggemma2/encoder/README.md) runs
  EmbeddingGemma 2. It returns 512 numbers for a text of up to 2,048 tokens.
- [`lattice-encoder-e5-small`](../crates/models/bert/encoder/README.md) runs multilingual-e5-small and is
  built from this repository. Its `Encoder` cuts long text.

## Reranking

`CrossEncoderModel::from_directory` in `lattice-model-bert` loads BERT-style cross-encoders, such as
[ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), and scores a
query against a document on the CPU. The checkpoint must have at least two token types and either
all or none of the pooler tensors.

## Documents

`lattice-model-ernie45` runs PaddleOCR-VL 1.6: an image and a prompt in, text out. It contains the
image preparation, the vision encoder and the ERNIE-4.5 text decoder. All of it runs on the CPU.
With `metal-gpu` there is also an f32 Metal version of the text decoder.

## Forecasting

`lattice forecast` and the `lattice-forecast` crate run three time-series models on the CPU from a
local directory.

| Model     | Output             | Several related series |
| --------- | ------------------ | ---------------------- |
| Chronos-2 | quantiles          | yes                    |
| Toto 2.0  | quantiles          | yes                    |
| Reverso   | one value per step | no                     |

## Configuration only

Lattice can read the configuration of BitNet b1.58 2B4T, but has no model that runs it.

## Getting and storing models

The BERT-family embedding models download on first use. `lattice pull` downloads these pinned
snapshots and checks every file: `qwen3.5-0.8b`, `qwen3.5-2b`, `qwen3-embedding-0.6b`,
`qwen3-embedding-4b` and `embeddinggemma-2`. Every other model is a local directory that you
download yourself and pass with `--model`.

Models are kept in `~/.lattice/models/<name>`. These variables change where Lattice looks:

- `LATTICE_MODEL_CACHE`: the whole cache directory.
- `LATTICE_QWEN_MODEL_DIR`: the directory of a Qwen3-Embedding model.
- `LATTICE_EMBEDDINGGEMMA2_MODEL_DIR`: the directory of EmbeddingGemma 2.
- `LATTICE_OFFLINE=1`: refuse every download.

These variables change how a model runs:

- `LATTICE_NO_GPU=1`: run Qwen3-Embedding on the CPU in a build that has Metal.
- `LATTICE_QUANT_FORMAT`: choose the weight format that dense Qwen3.5 uses on Metal.
- `LATTICE_MTP=1`: turn on the multi-token prediction head of Qwen3.5 on Metal, greedy decoding only.
- `LATTICE_SELF_SPEC=1`: turn on self-speculative decoding for Qwen3.5 on Metal, greedy decoding only.
- `LATTICE_QWEN35_PREFILL_MATRIX=1`: use the matrix kernel for Qwen3.5 prefill on Metal. It can change
  a few greedy outputs, so it is off by default.
- `LATTICE_GDN_CHUNKED=0`: turn off the chunked Qwen3.5 prefill, which is on by default.

## LoRA adapters

A LoRA adapter is a small file of trained changes that runs on top of an unchanged model. These models
can use one:

| Model               | On the CPU                  | On Metal                                                          | With `lattice serve`         | Training with `lattice-tune` |
| ------------------- | --------------------------- | ----------------------------------------------------------------- | ---------------------------- | ---------------------------- |
| Qwen3.5 0.8B, 2B    | library                     | yes, also with 4-bit and QuaRot weights                           | on Metal, chosen per request | yes                          |
| Qwen3.6 27B         | library                     | yes, with 4-bit weights                                           | on Metal, chosen per request | not tested                   |
| Qwen3.6 35B-A3B     | library, not in the experts | library, not in the experts; reads the prompt one token at a time | no                           | no                           |
| BERT cross-encoders | library                     | no                                                                | no                           | no                           |

All other models run without adapters: Gemma 4, Inkling 2, Qwen4, Nemotron Labs Cascade 3, Muse Glimmer,
every embedding model, PaddleOCR-VL and the forecasting models. Where such a model is served, a request
with an adapter gets an error. An adapter on one of the full Qwen3.6 checkpoints has not been tested.
The `/v1/systemone` route of decider-0.8b has no field for an adapter.

- **Files.** Qwen3.5 and Qwen3.6 load PEFT and MLX safetensors files.
- **Layers.** In the softmax-attention layers an adapter can change `q_proj`, `k_proj`, `v_proj` and
  `o_proj`, and in the linear-attention layers `in_proj_qkv`, `in_proj_z` and `out_proj`. The CPU also
  takes `in_proj_a` and `in_proj_b`, which Metal refuses. In dense models `gate_proj`, `up_proj` and
  `down_proj` work in every layer. An adapter for a layer that the model does not have is refused.
- **In the library.** On the CPU, `Qwen35Model::set_lora` takes an adapter, for example a `LoraAdapter` of
  `lattice-tune`. On Metal, `MetalQwen35State::load_lora_adapter_with_descriptor` does. A cross-encoder
  takes one in `CrossEncoderModel::score_with_hook`. The `lattice` command has no option for an adapter
  outside `serve`.
- **Over HTTP.** Several adapters can be loaded at once, and each chat request picks its own, see
  [the HTTP API](serve-http-api.md#resident-lora-adapters-and-per-request-selection).

## Weight formats

Most models load safetensors files with F32, F16 or BF16 values. Muse Glimmer and Nemotron-H accept
only the types of the published checkpoint. The smaller formats
depend on the model:

| Format          | Where it works               | How to make it                                                                                           |
| --------------- | ---------------------------- | -------------------------------------------------------------------------------------------------------- |
| 4-bit (Q4)      | Qwen3.5 and Qwen3.6 on Metal | `lattice quantize` for 0.8B and 2B, `quantize_q4` for the others                                         |
| 4-bit QuaRot    | Qwen3.5 on Metal             | `lattice quantize <name> --to q4-quarot --seed <n>`; needs a dense model with a power-of-two hidden size |
| 8-bit (Q8)      | Dense Qwen3.5 on Metal       | made from safetensors while loading, up to about 2 billion parameters; larger models become Q4           |
| 4-bit (KHQ4)    | Qwen4 on Metal               | `quantize_qwen4`                                                                                         |
| 4-bit and 8-bit | Nemotron-H on Metal          | `quantize_nemotron_h`                                                                                    |
| NVFP4, MXFP8    | Inkling 2 experts            | as published                                                                                             |

[q4-quantization.md](q4-quantization.md) compares plain 4-bit with QuaRot and shows a quality check.

## Features around the models

| Feature                 | State                                                                              |
| ----------------------- | ---------------------------------------------------------------------------------- |
| LoRA adapters           | Qwen3.5 and Qwen3.6, and BERT cross-encoders, see [LoRA adapters](#lora-adapters). |
| Half-precision KV cache | Qwen3.5 on Metal with `LATTICE_KV_F16=1`. Off by default.                          |
| Reuse of earlier turns  | Text requests on the Metal routes, see [cross-turn-cache.md](cross-turn-cache.md). |
| Constrained decoding    | A subset of JSON Schema, and GBNF, through the Rust API.                           |
| Speculative decoding    | Experimental: n-gram drafts and multi-token prediction on Metal, greedy only.      |

Which option each HTTP server accepts is in the [capability matrix](capability-matrix.md).

## Attention variants

`lattice-compute` holds the CPU kernels. The models above use multi-head, grouped-query, gated
grouped-query and gated linear attention. The Flash, differential and native sparse kernels have
tests, and no model calls them. `AttentionKind` names all of these variants and does not choose
between them.

## Tokenizers

`lattice-tokenizer` has WordPiece, SentencePiece (Unigram), byte-level BPE in the Qwen style and
Gemma BPE. The loader decides from the files in the model directory, in this order:

1. `tokenizer.json`, by the model type it declares
2. `vocab.json` or `vocab.txt` together with `merges.txt` (BPE)
3. `vocab.txt` (WordPiece)
4. `tokenizer.model` (SentencePiece)

An unsupported type in `tokenizer.json` is an error. Qwen4 reads `tiktoken.model` through its own
crate.

When loading a WordPiece vocabulary as a fallback for a missing `model.type`, Lattice still
checks the JSON normalization and pre-tokenization settings. Before reusing an index built with a
Unigram file that declares `Replace` without `Precompiled`, read the
[upgrade notes](../crates/tokenizer/README.md#normalizers-and-existing-embeddings).

## Adding a New Model

1. Add a crate under `crates/models/` with the parsed and validated `config.json` and the list of
   tensors a checkpoint stores.
2. Write the CPU decoder or encoder first and compare it with the reference implementation.
3. Add the Metal version and compare it with the CPU one.
4. For an embedding model, add the `EmbeddingModel` variant, its dimensions, token limit, prefixes
   and names in `crates/embed/src/model.rs`, and load it in `crates/embed/src/service/native.rs`.
5. For automatic or `lattice pull` downloads, add the pinned revision and checksums in
   `crates/model-io/src/download.rs`.
6. Add the model to the tables on this page and in the README in the same pull request.
