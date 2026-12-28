# lattice-model-nemotron-h

This crate reads the [Nemotron Labs Cascade 3 30B A3B configuration](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/config.json) and describes its safetensors files. It includes a CPU reference for the text decoder and the conversation format.

`NemotronHConfig::from_dir` validates the hybrid pattern, dimensions and supported settings. Each character names one layer. `M` selects Mamba-2, `E` selects routed and shared experts, and `*` selects grouped-query attention. `n_groups` splits Mamba heads. The separate `n_group` splits routed experts.

`expected_tensors` gives the names, shapes and storage types. `check_tensor_names` checks the union of the shards for missing, unknown and repeated names. `stored_bytes` counts payload bytes only. The published checkpoint stores 31,577,937,344 BF16 parameters and 2,944 F32 router correction values in 6,243 tensors. The corrections are buffers and account for 11,776 bytes of the 63,155,886,464-byte payload.

## CPU reference

Use `cpu::Decoder::load` with a `TensorSource` that reports shapes, dtypes and raw BF16 matrix bits. Pass the names of all shards' tensors to `check_tensor_names` first if the inventory needs to exclude unexpected entries. The loader checks every required header before it reads arrays. It holds the embedding, output head and projections as BF16 and widens a row during a product. All other parameters and all sequence state use f32.

Call `decoder.sequence(capacity, byte_limit)` once per conversation. Sequences borrow one decoder and hold separate Mamba states, convolution windows and attention histories. `step` accepts one token. `prefill` accepts a nonempty slice of ids and runs the same recurrence one token at a time. Both return the next-token logits, with the vocabulary projection performed only on the last input. `reset` clears all three histories.

Use `config.cpu_weight_bytes()` and `config.cpu_sequence_bytes(capacity)` to size the two buffer budgets. For the published geometry, the model arrays occupy 63,157,781,760 bytes and one 10,000-token sequence needs 174,680,584 bytes. These sizes exclude source mappings, allocator overhead and metadata. The CPU reference is intended for correctness checks on small models.

## Conversations

`chat::render` turns messages and tool schemas into the pieces of a prompt, and `chat::encode` turns the pieces into token ids for the `tokenizer.json` published with the model. Inside a message, the spelling of a control token is encoded as ordinary text. The delimiters of a reasoning block in an earlier answer are the exception, as in the published template.

## Offline fixtures

The inputs under `tests/fixtures` come from revision `382ac0c782af4bf77e1648df08cbfd219b99dcf1`. The layout groups entries of all 13 safetensors headers after matching each name and shard to the [index](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/model.safetensors.index.json). Each row holds the name template, explicit layer numbers, expert count, dtype and shape. Substitute each layer number and each zero-based expert number. A missing placeholder has one choice. The test expands this fixture independently of the model configuration.

`conversations.json` holds conversations written for these tests with the text that the published `chat_template.jinja` gives for each, and `conversation_ids.json` the ids of that text under the published tokenizer.

The configuration, the layout and the fixed text of the conversations, which `src/chat.rs` writes too, come from files that NVIDIA publishes under the [OpenMDW License Agreement, version 1.1](https://openmdw.ai/license/1-1/). `tests/fixtures/LICENSE.OpenMDW-1.1` is a copy of it.

The Mamba dimensions and router follow [Transformers v5.27.1](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/nemotron_h/modeling_nemotron_h.py). The checkpoint stores each routed expert separately.
