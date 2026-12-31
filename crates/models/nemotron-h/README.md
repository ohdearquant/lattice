# lattice-model-nemotron-h

This crate reads the [Nemotron Labs Cascade 3 30B A3B configuration](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/config.json) and describes its safetensors files. It includes a CPU reference for the text decoder, a decoder for the GPU of a Mac, a converter for its weights and the conversation format.

`NemotronHConfig::from_dir` validates the hybrid pattern, dimensions and supported settings. Each character names one layer. `M` selects Mamba-2, `E` selects routed and shared experts, and `*` selects grouped-query attention. `n_groups` splits Mamba heads. The separate `n_group` splits routed experts.

`expected_tensors` gives the names, shapes and storage types. `check_tensor_names` checks the union of the shards for missing, unknown and repeated names. `stored_bytes` counts payload bytes only. The published checkpoint stores 31,577,937,344 BF16 parameters and 2,944 F32 router correction values in 6,243 tensors. The corrections are buffers and account for 11,776 bytes of the 63,155,886,464-byte payload.

## CPU reference

Use `cpu::Decoder::load` with a `TensorSource` that reports shapes, dtypes and raw BF16 matrix bits. Pass the names of all shards' tensors to `check_tensor_names` first if the inventory needs to exclude unexpected entries. The loader checks every required header before it reads arrays. It holds the embedding, output head and projections as BF16 and widens a row during a product. All other parameters and all sequence state use f32.

Call `decoder.sequence(capacity, byte_limit)` once per conversation. Sequences borrow one decoder and hold separate Mamba states, convolution windows and attention histories. `step` accepts one token. `prefill` accepts a nonempty slice of ids and runs the same recurrence one token at a time. Both return the next-token logits, with the vocabulary projection performed only on the last input. `reset` clears all three histories.

Use `config.cpu_weight_bytes()` and `config.cpu_sequence_bytes(capacity)` to size the two buffer budgets. For the published geometry, the model arrays occupy 63,157,781,760 bytes and one 10,000-token sequence needs 174,680,584 bytes. These sizes exclude source mappings, allocator overhead and metadata. The CPU reference is intended for correctness checks on small models.

## Convert a checkpoint

Build with `cargo build --locked --release -p lattice-model-nemotron-h --bin quantize_nemotron_h`, then run `target/release/quantize_nemotron_h <input-dir> <output-dir>`. Both directories are required. Use `--help` or `-h` for usage. The command reads local files and makes no network requests.

Keep the input fixed. Supply `config.json` and either `model.safetensors` or `model.safetensors.index.json` with its shards. Use a fresh, dedicated output directory. Repeating the same command verifies the source and output SHA-256 of each completed tensor before reuse. Keep the hidden `.nemotron_h` directory for this check. On a mismatch use a new destination. Exit codes are 0 for success, 1 for conversion failure and 2 for incorrect usage.

The routed experts get 4-bit codes. Each layer has one KHQ4 v2 file for the `up_proj` matrices of all its experts and one for the `down_proj` matrices, in expert order. Every other matrix whose rows contain a whole number of 32-value blocks gets 8-bit codes, except for the routers and the embedding, which stay BF16. A block of 32 weights takes 36 little-endian bytes: a 16-bit float scale, a 16-bit float offset and 32 unsigned codes, with `weight = code * scale + offset`. These blocks are stored in safetensors files as `U8`, with the bytes of a row as the last dimension. On Nemotron Labs Cascade 3 30B A3B, 5,888 matrices get 4 bits and 117 get 8, and 238 tensors keep their BF16 or F32 values.

The payload of every safetensors file starts at a multiple of 16 KiB. The output includes the original configuration. Use the input directory for the tokenizer files. Only a completed conversion publishes `quantize_index.json`. The hashes detect corruption across runs on a trusted local filesystem. They do not authenticate a checkpoint.

## GPU decoder

On macOS, the `metal-gpu` feature adds the `metal` module. `metal::Decoder::load` takes the weights from a `MetalWeights` source, which checks names and shapes. `ConvertedWeights::open` is the source for a converted directory. The matrices of the experts have 4-bit codes, and those of one layer lie in one buffer, a fixed distance apart. The routers and the embedding are BF16. Every other matrix can have 8-bit codes or be BF16.

`decoder.sequence(capacity)` allocates the Mamba states, the convolution windows and the attention keys and values of one conversation. `HistoryFormat` stores the keys and values in 32 or 16 bits. `step` runs one token as one GPU command and returns the logits for the next. `prefill` runs up to 1,024 tokens of a prompt together, and fewer than 8 one by one. `experts` reports the experts that the last token used. One decoder can run several sequences in turn, and a failed step asks for a `reset` of its sequence.

The tests run a small model with random weights on both decoders. After each of 300 single tokens the logits differ by at most 1e-4 and the chosen experts are the same. A test that has to be asked for by name does this for 4,096 tokens. Prompts that run together meet the same limit in 32-bit arithmetic. GPUs with matrix units round the factors of the routed experts' products to half precision in prompts of 256 or more tokens, and the limit of the small model is then 1e-2.

## Conversations

`chat::render` turns messages and tool schemas into the pieces of a prompt, and `chat::encode` turns the pieces into token ids for the `tokenizer.json` published with the model. Inside a message, the spelling of a control token is encoded as ordinary text. The delimiters of a reasoning block in an earlier answer are the exception, as in the published template.

## Offline fixtures

The inputs under `tests/fixtures` come from revision `382ac0c782af4bf77e1648df08cbfd219b99dcf1`. The layout groups entries of all 13 safetensors headers after matching each name and shard to the [index](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/model.safetensors.index.json). Each row holds the name template, explicit layer numbers, expert count, dtype and shape. Substitute each layer number and each zero-based expert number. A missing placeholder has one choice. The test expands this fixture independently of the model configuration.

`conversations.json` holds conversations written for these tests with the text that the published `chat_template.jinja` gives for each, and `conversation_ids.json` the ids of that text under the published tokenizer.

The configuration, the layout and the fixed text of the conversations, which `src/chat.rs` writes too, come from files that NVIDIA publishes under the [OpenMDW License Agreement, version 1.1](https://openmdw.ai/license/1-1/). `tests/fixtures/LICENSE.OpenMDW-1.1` is a copy of it.

The Mamba dimensions and router follow [Transformers v5.27.1](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/nemotron_h/modeling_nemotron_h.py). The checkpoint stores each routed expert separately.

## Crate reference

The sections below are generated by `scripts/crate-readme.py` from the source tree and are refreshed after pushes to `main`. Text between the `generated` markers is overwritten; edit the source or the script instead.

<!-- generated:facts:begin -->

### Facts

- Version: `0.24.0`
- Minimum supported Rust version: `1.93`
- Edition: `2024`
- License: `MIT OR Apache-2.0`
- Not published to crates.io (`publish = false`)

<!-- generated:facts:end -->

<!-- generated:layout:begin -->

### Source layout

The tracked files under `src/`; each Rust file shows the first sentence of its `//!` module documentation.

<details>
<summary><code>src/</code>: 24 files</summary>

- `bin/`
  - `quantize_nemotron_h.rs`: Quantize a local Nemotron-H checkpoint.
- `chat.rs`: The conversation format of the `chat_template.jinja` published with Nemotron Cascade 3.
- `config.rs`: The configuration format of the Nemotron Labs Cascade 3 decoder.
- `convert.rs`: Quantize a local checkpoint without holding a whole tensor or keeping shards mapped.
- `convert/`
  - `metal_weights.rs`: Bind the files of a converted checkpoint in place.
  - `tests.rs`
- `cpu/`
  - `load.rs`: Check every required header before asking a source for any payload.
  - `mamba.rs`: Token recurrence in the order of the cached step in Transformers v5.27.1.
  - `mod.rs`: One-token CPU reference for Cascade 3 (ADR-125, step 2).
  - `moe.rs`: Grouped sigmoid routing and ungated squared-ReLU experts.
  - `tests.rs`
  - `tests/`
    - `decoder.rs`: Check the whole decoder on the GPU against the CPU decoder.
    - `decoder/`
      - `grouped.rs`: Prompts whose tokens run together.
    - `metal.rs`: Check the complete block against the CPU mixer, including the original tiny geometry.
    - `reference.rs`: Independent f64 calculation for the tiny six-layer fixture.
- `lib.rs`: Configuration, tensor layout and CPU reference for Nemotron Labs Cascade 3.
- `metal/`
  - `decoder.rs`: The whole decoder.
  - `decoder/`
    - `prompt.rs`: Many tokens in one pass through the layers.
  - `kernels.rs`
  - `mod.rs`: The decoder on the GPU.
  - `tests.rs`
  - `tests/`
    - `scan.rs`
  - `weights.rs`
- `tensors.rs`: Nemotron-H names and storage in a sharded safetensors checkpoint.

</details>

Targets declared by the manifest, including the ones Cargo discovers by directory:

- lib (1): `lattice_model_nemotron_h`
- bin (1): `quantize_nemotron_h`
- test (2): `chat`, `checkpoint`

<!-- generated:layout:end -->

<!-- generated:stats:begin -->

### Statistics

Rust lines by kind (code, comment, blank; doc comments count as comment), test functions (`#[test]` and `#[<runtime>::test]` attributes), items declared `pub` (not `pub(crate)`; reachability through private modules is not resolved) and occurrences of the `unsafe` keyword outside comments and strings.

| Area     | Files | Code | Comment | Blank | Tests | `pub` items | `unsafe` |
| -------- | ----- | ---- | ------- | ----- | ----- | ----------- | -------- |
| `src/`   | 24    | 4915 | 442     | 389   | 34    | 68          | 15       |
| `tests/` | 2     | 524  | 18      | 32    | 15    | 0           | 0        |
| total    | 26    | 5439 | 460     | 421   | 49    | 68          | 15       |

Other tracked files (the README excluded):

| Extension | Files | Size     |
| --------- | ----- | -------- |
| `.1`      | 1     | 2.6 KiB  |
| `.json`   | 4     | 75.4 KiB |
| `.metal`  | 1     | 2.5 KiB  |
| `.toml`   | 1     | 1.1 KiB  |

<!-- generated:stats:end -->

<!-- generated:docs:begin -->

### In-crate documentation

No Markdown files besides this README.

<!-- generated:docs:end -->

<!-- generated:features:begin -->

### Features

Default set: empty. Each description is the first sentence of the comment above the feature in `Cargo.toml`.

- `metal-gpu`: Enables `dep:metal`, `dep:bytemuck`, `dep:lattice-metal-runtime`, `lattice-metal-runtime/metal-gpu`.

<!-- generated:features:end -->

<!-- generated:dependencies:begin -->

### Workspace dependencies

- Depends on: `lattice-compute` (no default features; features `parallel`), `lattice-inference-core`, `lattice-metal-runtime` (optional, enabled by `metal-gpu`; only on `cfg(target_os = "macos")`), `lattice-tokenizer` (no default features), `lattice-weights`
- Dev-depends on: `lattice-tokenizer` (no default features; features `declared-patterns`)
- Used by: no other crate in this workspace

<!-- generated:dependencies:end -->

<!-- generated:adrs:begin -->

### Architecture decisions

ADRs under `docs/adr/` and `docs/decisions/` that name `lattice-model-nemotron-h` or `crates/models/nemotron-h/`:

- [ADR-125: Running Nemotron-Labs-Cascade-3-30B-A3B on Metal](../../../docs/adr/ADR-125-nemotron-h-metal.md)

<!-- generated:adrs:end -->

<!-- generated:benchmarks:begin -->

### Benchmarks

No CI benchmark data for this crate: `bench-update.yml` records only `lattice-embed` `simd`, `lattice-inference` `elementwise_cpu_bench`.

<!-- generated:benchmarks:end -->
