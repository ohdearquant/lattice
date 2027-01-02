# Changelog

All notable changes to this crate will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). All lattice crates share one
workspace version; the workspace release notes are in
[`docs/releases/`](https://github.com/ohdearquant/lattice/tree/main/docs/releases).

## [Unreleased]

### Added

- Forced scalar execution for the eight backward Stage 0 operations under `train-backward` with `test-utils`, with operation-specific completion evidence and checked caller-buffer entry points for six primitives (#1392).
- `BertPooling::name` (from `lattice-compute`, re-exported here as `BertPooling` and `pool::BertPooling`) returns the lowercase name of a pooling strategy, `"mean"` or `"cls"`, as recorded under `pooling` in an embedding space identity.

### Changed

- **Behavior change:** a sampling seed gives another text than before. The seed of a request is mixed with one step of SplitMix64 before the first random draw. Before, every seed from 1 to 1,023 started with the most likely word at any temperature, and the seeds a little above with one of the likeliest. The same seed still gives the same text each time, and requests that choose greedily are not affected (#4221). This holds for Qwen3.5, Gemma 4 and Inkling 2 and for `sampling::Sampler::with_seed`.
- The Qwen3-Embedding Metal forward runs its seven projections per layer on the simdgroup-matrix kernel `gemm_f32_sg` on Apple7-family or later GPUs, where it used the 16x16 tiled `matmul_bt` for every shape. Other devices, and a projection whose inner dimension is not a multiple of 4, keep `matmul_bt`. Outputs agree with the previous kernel to f32 rounding, not bit for bit. The `gemm_f32_sg` shader now lives in `lattice-metal-runtime` as `msl::GEMM_F32_SG`, and EmbeddingGemma 2 uses that copy.
- **Behavior change:** a LoRA adapter on a QuaRot-converted Qwen3.5 base now has each column of A on an input-side module (`q_proj`, `k_proj`, `v_proj`, `in_proj_qkv`, `in_proj_z`, `gate_proj`, `up_proj`) scaled by `(1 + γ)` of the norm the converter folded into the base, read from the `prefusion_norms` record that `quantize_quarot` now writes into `quantize_index.json`. A base converted before that record existed has no norms, and `load_lora_adapter` refuses an adapter with any input-side module on it with `InferenceError::QuarotPrefusionNormsMissing`; adapters on `o_proj`, `out_proj` and `down_proj` only load as before. To keep using such a base, convert it again from its unconverted checkpoint with the seed it was converted with (`quarot_seed` in its `quantize_index.json`): `cargo run --release -p lattice-serve --bin quantize_quarot -- --model-dir <unconverted checkpoint> --output-dir <new directory> --seed <that seed>`. Or pass the unconverted checkpoint's `input_layernorm` and `post_attention_layernorm` weights to `load_lora_adapter_with_prefusion_norms`.
- **Behavior change:** `quant::quarot::lora::rotate_adapter_for_quarot` (from `lattice-quant`,
  where it is `quarot::lora::rotate_adapter_for_quarot`) keeps its signature and now refuses an
  adapter with any input-side module with `InferenceError::QuarotPrefusionNormsMissing`,
  modifying no matrix, where it counter-rotated A before. Output-side adapters rotate as before.
  For input-side modules call `rotate_adapter_for_quarot_with_prefusion_norms` with the base's
  `PrefusionNorms`.
- **Behavior change:** the Qwen3.5 Metal chat entry points (`chat_completion`, `chat_completion_streaming`, `chat_completion_streaming_with_cancel`, `chat_completion_streaming_with_prefix_cache` and `chat_completion_streaming_with_prefix_cache_and_cancel`) encode each token the chat template writes as that token and message text with only the tokenizer's non-special added tokens matched. Message text that spells `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>` or another special token is now encoded as text, where before it became that control token; messages that spell none encode to the same ids as before. The prompt is no longer cut at the tokenizer's maximum sequence length, so a prompt longer than the context is refused with the context-budget error. An inline image is still refused with `InferenceError::InvalidInput` before the prompt is rendered, and the new `serving_support::ChatPromptEncoder::encode` refuses an image piece with `InferenceError::InvalidInput`.
- **Behavior change:** Qwen chat requests now turn thinking off when `chat_template_kwargs.enable_thinking` is omitted. A positive request `reasoning_budget` enables thinking; a server-configured `generation.reasoning_budget` alone does not. Set `enable_thinking: true` to keep the previous default.
- **Behavior change:** a Qwen3.5 `config.json` with no `layer_types` now gets the layer pattern its own `full_attention_interval` computes. Before, when its `num_hidden_layers` equaled the default preset's 40, it kept the preset's interval-4 pattern whatever interval it declared, and a zero interval was accepted. Such a file with a zero interval is now refused. Files that spell `layer_types` load as before.
- **Behavior change:** the generic BPE `tokenizer.json` loader refuses a `padding` section whose `pad_id` or `pad_token` neither the vocabulary nor the added tokens map, and one where `padding`, `pad_id` or `pad_token` has the wrong JSON type. A file with no `padding` section, or a null one, loads as before.
- **Behavior change:** the generic BPE `tokenizer.json` loader pads with the `padding.pad_id` the file declares, as the reference tokenizer does, instead of the id it derives from the vocabulary's pad-like tokens. A file that declares no `pad_id` pads as before, and the attention mask is unchanged. The `pad` setting recorded in the tokenizer load report follows the declared id.
- Reasoning-budgeted requests now close the thinking block at the first line boundary after the budget, or at most 32 tokens later, instead of at the budget itself. The decode cap and answer budget are unchanged.
- The `backward_stage0` benchmark requires `train-backward,test-utils,backward-dispatch-observer`, adds matched scalar cases, and initializes fixtures only for selected cases (#1392).
- `ForcedDispatch::mark_executed` is deprecated and always refuses manual attestation; call an arithmetic method and `verify_for` instead. A probe is single-use, and failed or repeated execution invalidates its evidence (#1392).
- **Behavior change:** the generic BPE `tokenizer.json` loader (`BpeTokenizer::from_tokenizer_json_str` and the loaders built on it) refuses a `model.unk_token` string that `model.vocab` does not contain, including one that only `added_tokens` declares, with `InferenceError::Tokenizer`. Before, such a tokenizer loaded with no unknown token and dropped unknown input. `model.unk_token: null` or an omitted field load as before, and so does a declared token present in `model.vocab`. This matches the Gemma and ERNIE BPE loaders (#2816).
- EmbeddingGemma 2 holds its token table as the checkpoint's BF16 bits and widens to f32 only the rows a sequence looks up, so the table takes half the memory of the f32 copy it held before (#3168).
- With the `metal-gpu` feature on macOS, the text layers of EmbeddingGemma 2 return the same bits on the GPU as on the CPU, except for a text of 256 to 2,048 tokens on a GPU with matrix units, which takes a faster form and gets other last bits. Both read one copy of the BF16 matrices, where the GPU held its own f32 copy before, and GPUs with matrix units use them. `MetalEmbeddingGemma2State` takes the published shape of the model only, like the CPU path. The page-aligned storage moved to `lattice-weights` as the unstable `aligned_f32` module (#4203).
- With the `metal-gpu` feature on macOS and iOS, EmbeddingGemma 2 gives back the working memory of a long text on the GPU after four text calls in a row whose largest pass fills less than a quarter of it. The next long text takes the memory again. Before, it stayed until the model was dropped.
- `lattice-inference` no longer depends on `base64`, `half`, `indexmap`, `memmap2`, `rustc-hash`, `thiserror`, `tracing` or `bytemuck`, which none of its code used, and `rayon` is now a dev-dependency only. `lattice-inference`, `lattice-model-io` and `lattice-model-qwen3-embedding` build `tracing` without its attribute macro. Model downloads send a `User-Agent` of `lattice-model-io/<version>` instead of `lattice-inference/0.3.3` (#3188).
- **Breaking:** `FlatKVCache` (from `lattice-compute`, re-exported here under `kv_cache`) stores and returns `lattice_weights::f16_weights::F16` where it used `half::f16`. This changes `get_k_f16`, `get_v_f16`, `get_k_mut`, `get_v_mut`, `k_buffer`, `k_buffer_mut`, `v_buffer` and `v_buffer_mut`. Both types hold the same 16 bits: replace `x.to_bits()` with `x.0` and `half::f16::from_bits(b)` with `F16(b)`. `==` now compares the bits, so `0.0` and `-0.0` differ and a NaN equals the same NaN; compare `to_f32()` for numbers. Conversions give the same bits as before for every value except signaling NaNs.
- `lattice-compute`, `lattice-tokenizer`, `lattice-weights` and the Qwen3.5 model crate no longer depend on `base64`, `half` or `rustc-hash`. The replacements are in the workspace, and the tests compare each one with the crate it replaces.

### Fixed

- The Qwen3.5 GatedDeltaNet decode step no longer produces NaN when the decay gate underflows to exactly zero while the recurrent state is large enough that its retrieval overflows: a zero gate now retrieves nothing, as in the reference step, in the f32, f16, Q8 and NEON CPU steps and the three Metal decode kernels (#3039).

### Removed

- **Breaking change in embedding APIs (#4214).** Use `lattice_embed::EmbeddingService` for text vectors and
  `embed_with_report` for counts. `lattice_arch::encoder` and `lattice_inference::encoder` lose `Encoder`,
  `EncoderCapabilities`, `EncoderIdentity`, `Provenance`, `Pooling`, `TokenUsage` and `EncodedText`.
  Both still export `Normalization`. The model crates and the inference facade drop `BertEncoder`,
  `QwenEncoder` and `EmbeddingGemma2Encoder`. Direct model loading and the standalone encoders remain.
  The internal helpers `__internal::encoder::{output_dimension, pair, usage}` are gone.
- **Breaking change in family lookup (#4214).** `lattice_arch::family` and its inference re-exports lose
  `EncoderLoader`, `FamilyDescriptor::{encoder, with_encoder, load_encoder, offers}`, `ModelKind`,
  `RegistryError::WrongKind` and the `kind` field of `RegistryError::DuplicateClaim`. Decoder consumers call
  `Registry::resolve(key)`. The BERT and EmbeddingGemma 2 model crates and the facade drop the `BERT` and
  `EMBEDDING_GEMMA2` descriptors.
- **Breaking change in serving helpers (#4207).** `lattice_serve::serving_provider` drops
  `EmbeddingSelectionError`. `plan_pooled_embeddings` and `plan_text_embeddings` now return a plan directly.
  `plan_claimed_text_embeddings` returns an optional plan. Loading a plan still reports errors.
- **Breaking:** the 3-bit weight format, re-exported as `lattice_inference::weights::q3_weights`. No checkpoint loader read it and no kernel ran it. Q4 and Q8 weights stay. A program that used the module stays on 0.25.
- **Breaking:** the paged key/value cache of `lattice-compute`, which `kv_cache` re-exported (`PagedKVCache`, `PagedKVCacheConfig`, `PagePool`, `PageTable`, `CacheType`, `EvictionPolicy`, `PrefixPageCache`, `PrefixPageCacheConfig`, `PrefixKey`, `PrefixEntry` and `SharedPageRef`). Only the batch scheduler used it. `FlatKVCache`, `AdapterId` and the reuse of a conversation's cache between turns stay. A program that used the paged cache stays on 0.25 or takes `FlatKVCache`.
- **Breaking:** the module `batch`, which re-exported `lattice_compute::batch`. Its documentation named 1.0 as the release that removes it; it goes now because the code behind it goes. The continuous batching engine (`BatchWorker`, `FifoScheduler`, `Sequence`, `SequenceManager` and their settings) was never used by a server or a model of lattice. A program that used it stays on 0.25 or runs the steps of its sequences itself.

## [0.13.0] - 2026-10-18

### Breaking

- `router_init::bootstrap_policy` takes the tau and the exploration scale, and `BootstrapSpec` gains `tau` and `exploration_scale` (#1958).
- `ResolvedRouter::report` takes the applied policy; `RouterReport` gains `applied_policy` and no longer derives `Copy` (#1958).
- `ServingRouter::new` and `ServedRouter::new` take `learning: bool` (#1958). `ServingRouter::route` and `ServedRouter::route` take the context vector by value and return `RoutedRequest` (#1949), and take the completion id (#1958).

### Added

- Reverso time-series forecasting on the CPU (nano, small and full), the `forecast` module and the `lattice forecast` subcommand (#1962); Chronos-2 quantile forecasting (#1983) and Toto 2.0 forecasting (#1984) on the CPU.
- Opt-in Metal path for the EmbeddingGemma 2 vision tower (macOS, `metal-gpu`) (#1940), on the simdgroup-matrix kernels `gemm_f32_sg` and `eg2_attention_sg_hd64` (Apple7 family or later) (#1943), with each layer's attention block in one command buffer (#1944).
- Model-format detection from safetensors headers and `config.json`: `ModelFormat` gains `MlxQuantized`, `Gguf` and `Refused`, and `inspect_format` returns the reason for a refusal (#1957).
- `lattice chat -p/--prompt <text>`: generate once, write the reply to stdout and exit (#1905).
- Routed-completion episodes (`router_episode`) and `POST /v1/router/feedback` (#1949).
- `lattice serve --router-learn`, off by default, with exploration draws seeded from the completion id (`mixture::seed_from_completion_id`); `lattice router init --tau` and `--exploration-scale` (#1958).
- `router-learning` feature, not in the default set, for the bounded router trainer (#1964), and bounded candidate construction behind it (`router_refit`), fitting diagnostics only (#1974).
- Router admission over a registered held-out population (ADR-096 decision 5): admission evidence only, with nothing published or activated (#1975).
- Serialized, create-only router publication with synced staging outside the
  selectable namespace. Bootstrap commits its durable HEAD before returning.
  A failure after HEAD replacement or legacy artifact publication reports an
  uncertain commit for startup recovery, without authorizing live activation.
- Historical format-5 receipts preserve the exact previous HEAD before an
  advance. Explicit format-5 pins require current HEAD or such a receipt (#1970).

### Changed

- Q4 ingress admits a block with a negative scale; a zero or non-finite scale or bias is still refused (#1954).
- `WordPieceTokenizer::tokenize_batch` runs batches of more than 16 texts on the current rayon pool (#1929).
- Gemma 4 CPU prefill projects to vocabulary logits only for the last prompt token (#1965).
- Qwen CPU requests reserve KV cache and attention scratch for their token budget before prefill, and reuse one buffer for text deltas (#1966).
- Standalone Q8 generation keeps its macOS tile buffers across a request (#1982).
- Model downloads resolve at a pinned commit per repository instead of `main` (#1961).
- `lattice` subcommand `--help` output ends with example invocations and each command's platform and checkpoint requirements (#2027).
- **Behavior change:** LoRA adapter load and unload (`/v1/lora/load`, `/v1/lora/unload`) on both
  `lattice serve` and `lattice_serve` now answer 413 `request_body_too_large` for a request body
  over the 1 MiB limit, instead of 400.
- **Behavior change:** under `lattice serve`, a LoRA load whose body cannot be read for any other
  reason now answers 400 `invalid_request` (previously `invalid_request_body`), the same code
  `lattice_serve` already used (#1985).
- Format-5 pins require the canonical counter plus 16 hexadecimal characters,
  or the full 64-character hash. Historical artifacts without commit proof
  refuse with their identity and fresh-directory bootstrap migration guidance.
- Headless format-5 and mixed directories refuse startup selection. Pure
  format-4 directories retain highest-counter selection; malformed or unknown
  lower manifests now also refuse because they cannot establish legacy format.
- Legacy publication refuses existing gate or manifest paths across both
  formats, including orphan gates. Bootstrap refuses all prior state remnants.
- Router readers use a shared persistent lock when available. Older read-only
  directories remain readable without creating a lock; cooperating publishers
  create the lock before publication and never replace or remove its inode.
- Directory initialization synchronizes the target and newly created ancestry
  through its first existing parent, without opening unrelated higher ancestors (#1970).

### Fixed

- Decoder sessions always reach `finish` after a cancelled or failed prefill, and `finish(Reusable)` invalidates the live prediction on the Qwen and Gemma CPU sessions (#1902).
- EmbeddingGemma 2 Metal shared-buffer copies refuse a count past the allocation in every build profile (#1942).
- Measurement lock files have their times refreshed on acquire, so macOS no longer deletes a held lock file (#1903).
- Downloaded models create directories `0755` and files `0644`, so a group-writable umask no longer makes them unloadable (#1951).
- A Qwen `config.json` with a negative nested `rope_parameters.rope_theta` is refused (#1993).
- A worker panic during a CPU streaming completion ends the stream with its error event and `[DONE]` (#1990).
- Batch admission at full capacity keeps FIFO order instead of treating a queued request as admitted (#1991).
- `rustls` 0.23.46 in `Cargo.lock` for RUSTSEC-2026-0346 to 0349 (#1950).

### Deprecated

- `write_artifact` accepts only format 4; use `write_legacy_artifact` or
  `router_init::init_directory` for a fresh format-5 bootstrap.
- `commit_head` refuses caller-supplied publication authority; use
  `router_init::init_directory` for a fresh bootstrap. Learned admission has no
  production publication entry point yet.
- `load_latest` now delegates to `load_selected`, honoring committed HEAD and
  the format rules above. Use `read_artifact` for raw artifact inspection (#1970).

## [0.12.1] - 2026-10-14

Documentation and package metadata only; no code changes.

### Documentation

- crates.io keywords and categories; docs.rs builds the documentation with `f16`, `x86-gemm`, `mixture`, `train-backward` and `wgpu-gpu` (#1936).
- The crate documentation builds without rustdoc warnings under the default features and the docs.rs feature set (#1937).
- The README and crate docs no longer point at a stability document that does not exist (#1936).
- The README's supported architectures table lists EmbeddingGemma 2, Gemma 4 E2B and PaddleOCR-VL / ERNIE-4.5 (#1938).

## [0.12.0] - 2026-10-13

### Breaking

- `router_state::resolve_startup` takes `Option<&RouterPin>` instead of `Option<u64>`; build the pin with `RouterPin::parse` (#1916).
- `RouterArtifact` has a new public field, `provenance: RouterProvenance`; use `RouterProvenance::Legacy` for an artifact without recorded lineage (#1916).
- `RouterArtifact` and `ResolvedRouter` no longer implement `Eq`; they keep `PartialEq` (#1916).
- `RouterArtifactError::UnknownFormat.known` is a `String` instead of a `u32` (#1916).
- `ROUTER_ARTIFACT_FORMAT` is 5; format 4 artifacts still load (#1916).

### Added

- `x86-gemm` feature: on Linux x86_64, multi-row `matmul_bt` products run through the `gemm` crate on the calling thread (#1934).
- EmbeddingGemma 2 inputs that mix text and image parts, with the vision tower in f32 on the CPU (#1906).
- `Qwen35Model::prefill_readout`, unstable: one prefill that returns logits at chosen positions over chosen `lm_head` rows (#1915).
- `serve::systemone` request parsing, prompt layout and answer assembly for `decider` checkpoints, without an HTTP route yet (#1914).
- Router artifact format 5 with lineage and admission policy, a committed head per state directory, and `--router-pin <version>[:<hash-prefix>]` (#1916).
- `lattice router init` and `training_state` in `GET /v1/lora` (#1921).
- `RouterPolicy` and `AdapterRouter::route_explored` (`mixture` feature) (#1928).
- `lattice serve --max-cpu-generations <N>`, default 2; a request over the cap gets 503 `server_busy` (#1927).

### Changed

- The SentencePiece tokenizer stores its piece trie in flat arrays and shares it across `with_max_seq_len`; the loaded paraphrase-multilingual-MiniLM-L12-v2 model's heap drops from 148.2 MiB to 59.2 MiB (#1933).
- On x86_64, a single-row `matmul_bt` product with `n * k >= 524,288` splits its output columns across the rayon pool (#1931).

### Fixed

- Metal Qwen3.5 Q4 chat requests with `logprobs` get 400 `unsupported_feature` instead of 500 (#1901).
- `POST /v1/lora/load` and `/v1/lora/unload` validate the request before checking adapter support (#1899).
- A Qwen `config.json` without `text_config` is read from its top level instead of falling back to the MoE preset (#1913).

## 0.1.0 to 0.11.1

These releases are described in the workspace release notes, `docs/releases/v<version>.md`.
The entries below were recorded in this file under the Unreleased heading until 2026-08-11
and shipped in releases up to and including 0.10.0.

### Changed

- **Behavior change (#831):** `lattice serve`'s `/v1/chat/completions` now actually applies a
  request's `reasoning_budget` field to generation, instead of silently accepting and ignoring
  it. A malformed `reasoning_budget` (e.g. a string or object) is now rejected with
  `invalid_request_body`, matching `lattice_serve`'s pre-existing behavior for the same field.
  Clients that were previously sending `reasoning_budget` to `lattice serve` expecting no effect
  will now see it applied.
- **Behavior change (#831):** `lattice_serve`'s `/v1/chat/completions` now accepts a `stop`
  field (string or array of up to 4 non-empty strings) and applies it, instead of rejecting the
  request outright with `unsupported_feature` ("stop is not supported by this server"). Aligns
  with `lattice serve`'s pre-existing `stop` support.
- **Behavior change (#831):** both `lattice serve` and `lattice_serve` now reject a request
  whose `prompt + max_tokens + reasoning_budget` would leave no room for the generation-turn
  delimiter token: the shared context-window check now requires
  `prompt + max_new_tokens + reasoning_budget + 1 <= max_context` (previously `lattice serve`'s
  own HTTP preflight accepted `prompt + max_new_tokens == max_context` exactly, one token
  looser than this).
