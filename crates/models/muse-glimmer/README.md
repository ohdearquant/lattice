# lattice-model-muse-glimmer

This crate describes the main [Muse-Glimmer 1.5 30B checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/config.json). It reads the configuration and lists the BF16 tensors without loading weights. It has no forward pass or draft model.

`MuseGlimmerConfig::from_dir` checks the geometry and the two independent layer schedules. The published text decoder uses 39 sliding layers with rotary positions and 13 full layers without rotation. The vision tower uses 37 window layers and 13 full layers. Its last full layer is at index 49.

`expected_tensors` labels each entry with its `ModelPart`. The vision adapter and the final projection into the text stream belong to the projector. `check_tensor_names` compares all shard names with the inventory, and `stored_bytes` counts tensor payload.

| Part      | Tensors |          Bytes |
| --------- | ------: | -------------: |
| Text      |     627 | 55,709,561,856 |
| Vision    |     806 |  3,705,279,488 |
| Projector |       3 |    138,412,032 |
| Total     |   1,436 | 59,553,253,376 |

## Offline fixtures

`tests/fixtures` uses revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`. The layout comes from all twelve safetensors headers matched to the [index](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/model.safetensors.index.json). Each row holds a name template, repetition count, part, dtype and shape. The test expands `{layer}` from zero through the count minus one independently of the model configuration. Each unnumbered tensor has count one.
