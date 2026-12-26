# lattice-model-qwen4

Qwen4 mixture-of-experts models for Lattice: configuration and tensor layout

This crate reads the `config.json` of Qwen4 mixture-of-experts checkpoints (`model_type` `qwen4_moe`) and lists every tensor such a checkpoint stores, with its shape. It does not load weights or run the model yet.

`Qwen4Config::from_dir` parses and validates the configuration. An unknown field is refused, and so is a known field whose value asks for behaviour this crate does not describe.

`expected_tensors` returns the tensors of the text decoder, its n-gram table, the multi-token-prediction layer and the vision tower. `check_tensor_names` compares that list with the names a checkpoint stores and reports names that are missing, unknown or repeated.

`NgramTable` computes the row layout and hash multipliers of the n-gram table from the configuration.
