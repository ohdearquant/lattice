# lattice-model-nemotron-h

This crate reads the [Nemotron Labs Cascade 3 30B A3B configuration](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/config.json) and describes its safetensors files. It does not load weights or run a forward pass.

`NemotronHConfig::from_dir` validates the hybrid pattern, dimensions and supported settings. Each character names one layer. `M` selects Mamba-2, `E` selects routed and shared experts, and `*` selects grouped-query attention. `n_groups` splits Mamba heads. The separate `n_group` splits routed experts.

`expected_tensors` gives the names, shapes and storage types. `check_tensor_names` checks the union of the shards for missing, unknown and repeated names. `stored_bytes` counts payload bytes only. The published checkpoint stores 31,577,937,344 BF16 parameters and 2,944 F32 router correction values in 6,243 tensors. The corrections are buffers and account for 11,776 bytes of the 63,155,886,464-byte payload.

## Offline fixtures

The inputs under `tests/fixtures` come from revision `382ac0c782af4bf77e1648df08cbfd219b99dcf1`. The layout groups entries of all 13 safetensors headers after matching each name and shard to the [index](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/model.safetensors.index.json). Each row holds the name template, explicit layer numbers, expert count, dtype and shape. Substitute each layer number and each zero-based expert number. A missing placeholder has one choice. The test expands this fixture independently of the model configuration.

The Mamba dimensions and router follow [Transformers v5.27.1](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/nemotron_h/modeling_nemotron_h.py). The checkpoint stores each routed expert separately.
