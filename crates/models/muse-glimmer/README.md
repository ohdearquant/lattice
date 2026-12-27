# lattice-model-muse-glimmer

This crate describes the main [Muse-Glimmer 1.5 30B checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/config.json). It can inspect the BF16 tensors without loading weights and run the text decoder on the CPU.

`MuseGlimmerConfig::from_dir` checks the geometry and the two independent layer schedules. The published text decoder uses 39 sliding layers with rotary positions and 13 full layers without rotation. The vision tower uses 37 window layers and 13 full layers. Its last full layer is at index 49.

`expected_tensors` labels each entry with its `ModelPart`. The vision adapter and the final projection into the text stream belong to the projector. `check_tensor_names` compares all shard names with the inventory, and `stored_bytes` counts tensor payload.

| Part      | Tensors |          Bytes |
| --------- | ------: | -------------: |
| Text      |     627 | 55,709,561,856 |
| Vision    |     806 |  3,705,279,488 |
| Projector |       3 |    138,412,032 |
| Total     |   1,436 | 59,553,253,376 |

## CPU reference

`cpu::Decoder::load` takes a configuration, a `TensorSource` and a byte limit. The source must provide tensor shapes, dtypes and raw BF16 bits. The loader checks the text headers before requesting any payload. It retains only the text weights, including the separate output head, in BF16. Use `cpu_weight_bytes` on the config for their size. The limit excludes mappings, allocator overhead and temporary storage in the source.

Borrow the decoder through `sequence(capacity, max_bytes)` for each conversation. The limit covers the f32 buffers counted by `cpu_sequence_bytes(capacity)`. Each sliding layer keeps at most one window. Full layers keep the requested history. With the published configuration and a capacity of 10,000 tokens, the histories use 429,817,856 bytes and the work buffers and logits use 1,021,952 more.

`prefill` takes nonempty text token ids and returns next-token logits for the last position. `step` consumes one id. Both use the same loop and apply the logit cap before `greedy_id` breaks ties in favor of the lower id. `reset` invalidates the history without erasing or reallocating it. The text decoder does not process media placeholders or run the draft model.

## Offline fixtures

`tests/fixtures` uses revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`. The layout comes from all twelve safetensors headers matched to the [index](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/model.safetensors.index.json). Each row holds a name template, repetition count, part, dtype and shape. The test expands `{layer}` from zero through the count minus one independently of the model configuration. Each unnumbered tensor has count one.
