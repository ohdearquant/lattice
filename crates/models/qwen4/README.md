# lattice-model-qwen4

Qwen4 mixture-of-experts models for Lattice: configuration, tensor layout, conversation format and a CPU reference decoder

This crate reads the `config.json` of Qwen4 mixture-of-experts checkpoints (`model_type` `qwen4_moe`), lists every tensor such a checkpoint stores, with its shape, and runs the text decoder on the CPU. The vision tower and the multi-token-prediction layer do not run yet.

`Qwen4Config::from_dir` parses and validates the configuration. An unknown field is refused, and so is a known field whose value asks for behaviour this crate does not describe.

`expected_tensors` returns the tensors of the text decoder, its n-gram table, the multi-token-prediction layer and the vision tower. `check_tensor_names` compares that list with the names a checkpoint stores and reports names that are missing, unknown or repeated.

`Qwen4TextConfig::ngram_table` computes the row layout and hash multipliers of the n-gram table.

`tokenizer` builds the tokenizer from the text of `tiktoken.model` and `tokenizer_config.json`. Ids that no file names are reserved tokens.

`chat::render` turns messages and tool schemas into the pieces of a prompt, and `chat::encode` turns the pieces into token ids. Control tokens come only from the format: the spelling of a control token inside a message is encoded as ordinary text.

`cpu::Decoder` runs one token at a time and returns the logits together with the token groups and experts each layer selected. It is the reference for faster implementations and is not optimised for speed. `cpu::DecoderLayer` loads and runs a single layer, for checkpoints that do not fit in memory. `tests/fixtures/small_decoder/generate.py` computes the values its tests compare with.

## Convert a checkpoint

Build with `cargo build --locked --release -p lattice-model-qwen4 --bin quantize_qwen4`, then run `target/release/quantize_qwen4 <input-dir> <output-dir>`. Both directories are required. Use `--help` or `-h` for usage. The command reads local files and makes no network requests.

Keep the input fixed. Supply `config.json` and either `model.safetensors` or `model.safetensors.index.json` with its shards. Use a fresh, dedicated output directory. Repeating the same command verifies the source and output SHA-256 of each completed tensor before reuse. Keep the hidden `.qwen4` directory for this check. On a mismatch use a new destination. Exit codes are 0 for success, 1 for conversion failure and 2 for incorrect usage.

The converter reads up to 1 MiB of payload at a time. The decoder keeps the router (`mlp.gate`), shared expert gate (`mlp.shared_expert_gate`), linear attention gates (`in_proj_a` and `in_proj_b`) and both residual mixers' `block_inject_weight` in BF16. The other decoder matrices and fused expert arrays use KHQ4 v2 when every row contains a whole number of 32-value blocks. On Qwen4-35B-A3B these five exceptions cover 220 tensors and add 37,959,680 bytes of payload. The checkpoint has 506 Q4, 957 BF16 and 3 I64 tensors. Each layer has separate gate/up and down arrays in expert order. Gate rows precede up rows within each expert. Map from the file start and bind the validated payload offset (36 bytes for matrices, 44 for experts). On Qwen4-35B-A3B the expert strides are 1,310,720 and 655,360 bytes respectively.

All other tensors keep their BF16 or I64 bytes in individual safetensors files with 16 KiB aligned payloads. The output includes the original configuration. Use the input directory for tokenizer and chat files. Only a completed conversion publishes `quantize_index.json`. Each array entry records `name`, `file`, `shape`, `numel`, `quantized`, `dtype`, `source_sha256` (input tensor bytes) and `sha256` (whole output file). The hashes detect corruption across runs on a trusted local filesystem. They do not authenticate a checkpoint.
