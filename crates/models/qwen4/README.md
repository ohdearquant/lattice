# lattice-model-qwen4

Qwen4 mixture-of-experts models for Lattice: configuration, tensor layout, conversation format and a CPU reference decoder

This crate reads the `config.json` of Qwen4 mixture-of-experts checkpoints (`model_type` `qwen4_moe`), lists every tensor such a checkpoint stores, with its shape, and runs the text decoder on the CPU. The vision tower and the multi-token-prediction layer do not run yet.

`Qwen4Config::from_dir` parses and validates the configuration. An unknown field is refused, and so is a known field whose value asks for behaviour this crate does not describe.

`expected_tensors` returns the tensors of the text decoder, its n-gram table, the multi-token-prediction layer and the vision tower. `check_tensor_names` compares that list with the names a checkpoint stores and reports names that are missing, unknown or repeated.

`Qwen4TextConfig::ngram_table` computes the row layout and hash multipliers of the n-gram table.

`tokenizer` builds the tokenizer from the text of `tiktoken.model` and `tokenizer_config.json`. Ids that no file names are reserved tokens.

`chat::render` turns messages and tool schemas into the pieces of a prompt, and `chat::encode` turns the pieces into token ids. Control tokens come only from the format: the spelling of a control token inside a message is encoded as ordinary text.

`cpu::Decoder` runs one token at a time and returns the logits together with the token groups and experts each layer selected. It is the reference for faster implementations and is not optimised for speed. `cpu::DecoderLayer` loads and runs a single layer, for checkpoints that do not fit in memory. `tests/fixtures/small_decoder/generate.py` computes the values its tests compare with.
