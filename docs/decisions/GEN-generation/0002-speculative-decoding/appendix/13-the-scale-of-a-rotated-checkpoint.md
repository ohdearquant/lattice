---
adr: GEN0002
appendix: 13
kind: specification
date: 2027-01-02
---

# The scale of a rotated checkpoint

The prediction head of D6 wants the hidden state after the final normalization of the target. That normalization has
one scale for each channel. Converting a model to a rotated basis folds the scale into the output matrix, so it has to
be kept beside the weights. The converter and the loader in `lattice-quant` and `lattice-model-qwen35` follow this page,
and a change of it and of the code go together.

## What the head gets

| Checkpoint                      | Input to the head's hidden normalization                                      |
| ------------------------------- | ----------------------------------------------------------------------------- |
| Unrotated                       | After the target's final normalization with its own scale                     |
| Rotated, original scale present | After inverse rotation and final normalization with the stored original scale |
| Rotated, scale absent           | After inverse rotation, before final normalization, for older checkpoints     |

## What a converter writes and a loader refuses

When converting a rotated model with a complete, enabled prediction head, preserve
`model.language_model.norm.weight` before fusion as `quarot_original_final_norm_weight.f16`. Write
one unrotated, unshifted KHF1 vector of shape `[hidden_size]` and list it in the index as
`quarot.original_final_norm.weight` with its file, shape, element count and `quantized: false`.
Refuse any nonfinite result of narrowing. When loading the head, reject a present but unreadable,
malformed or nonfinite vector, a quantized sibling on a rotated checkpoint or this vector on an
unrotated checkpoint. A missing or disabled head does not consume this file. A well-formed vector
from the wrong model can still pass these checks.
