# ADR-126: Running Muse-Glimmer-1.5-30B on Metal

**Status**: Proposed
**Date**: 2026-12-26
**Crates**: lattice-model-muse-glimmer, with the shared parts of ADR-124
**Depends on**: ADR-081, ADR-103, ADR-124

## Context

Muse-Glimmer-1.5-30B is a dense model of 52 layers with width 6,656. It has no experts. Every token uses every weight of the text model, so its cost is almost entirely the reading of 4-bit matrices.

ADR-124 decides the parts this model shares with others and sets its limits for memory and speed. This record covers the order of its layers, its window histories and its output.

Every size below is arithmetic from the published `config.json`, tensor headers and reference code (revision `4bc2b405`). None is a measurement.

### What is new

1. **Two kinds of attention layers.** 39 layers read a window of 2,048 positions, the token's own included, and rotate queries and keys. 13 layers read every position and apply no rotation. Every fourth layer is of the second kind.
2. **Attention with normalized queries and keys.** Each head of 128 values is divided by its RMS without a learned weight, and queries are then multiplied by 3.87. The output is multiplied by the sigmoid of a full projection of the layer input, `self_attn.gate_proj`, before the output projection. There are 32 query heads and 2 key and value heads.
3. **Four norms per layer.** Attention and feed-forward each have one norm before and one after. The learned weight enters as `1 + w`. The two norms after the blocks add 1e-8 under the root, the others 1e-5.
4. **The ends of the model.** The embedding row is divided by its RMS. The logits are multiplied by 0.196116 and then capped as `20 * tanh(x / 20)`.

### Sizes

- Published: 1,436 tensors, 59.55 GB as BF16. The text model has 627 of them, 55.71 GB. The rest is the vision tower and its projector.
- Text model converted: 418 matrices in lattice Q4 and 209 norm weights as BF16, 17.41 GB together.
- Read for one decoded token: 16.57 GB. The feed-forward blocks take 78 percent of it, attention 17 and the output head 5.
- History with 16-bit keys and values: 1,024 bytes per layer and position. The window layers hold 81.8 MB together when tokens run one at a time and 122.6 MB with chunks of 1,024, whatever the length of the context. The other 13 add 13,312 bytes per token. That is 0.52 GB at 32,768 tokens and 1.41 GB at 100,000.

## Decision

### 1. Text only

This record covers the text model. The converter keeps the tensors of the vision tower as published and the text decoder does not read them. Images get their own record, and so does the drafting network that is published for this model.

`lattice-model-muse-glimmer` holds the configuration, the tensor list, the order of the layers, the output gate, the histories and the chat format. From `lattice-metal-runtime` it takes the Q4 products, the attention kernel that reads a run of positions, and the RMS norm.

### 2. Norms are computed in 32-bit floats

The 1e-8 under the root is smaller than the smallest positive 16-bit float, about 6e-8. In 16 bits it would become zero, and a block whose output is zero would divide by zero. All norms are therefore computed in 32-bit floats, whatever the format of the histories.

### 3. Window histories are rings

A window layer keeps its keys and values in a ring. When a prompt is run in chunks, the first token of a chunk still needs the 2,047 positions before it, so the ring holds 2,047 positions and one chunk. A group of drafted tokens counts as a chunk. Rotations use the absolute position of a token, not its place in the ring. The attention kernel is given the start and length of the run and may wrap once.

The layers without a window grow with the context like any other history.

### 4. The cap on the logits is always applied

The cap does not change the order of two scores, but it can make two different scores equal by rounding. The cap is therefore applied before the choice of the most likely token, on the CPU and the GPU alike, and equal scores go to the lower id.

### 5. Where speed comes from

Tuning goes to the Q4 product of the feed-forward blocks first, since they are 78 percent of the read. The grouped path matters most for prompts: a chunk reads the weights once for all its tokens. Decoding one token at a time is bounded by memory bandwidth, and only drafting can go beyond that bound. The grouped path is therefore built and timed at 8 tokens as well, as ADR-124 asks, before the drafting network is added.

### 6. Adapters

Adapters are accepted on attention `q_proj`, `k_proj`, `v_proj`, `o_proj` and `gate_proj`, and on feed-forward `gate_proj`, `up_proj` and `down_proj`. At rank 16 that is 104.79 million values, 210 MB in 16 bits.

Two different matrices of each layer are called `gate_proj`: `self_attn.gate_proj` and `mlp.gate_proj`. Training tools that select modules by the last part of the name adapt both. Lattice matches the full path, and a name that does not say which one is meant is refused.

## Steps and acceptance

Each step is a separate change and is accepted by its own numbers. A limit is not moved after it has been measured.

1. **Configuration and tensor list.** Each of the 1,436 published names is listed exactly once, and the shapes add up to 59,553,253,376 bytes.
2. **CPU reference.** Checked against the published reference code on a small random model whose window is shorter than the prompt. Largest difference of any layer output at most 1e-4. One deliberate fault in each new part must make the check fail, and swapping the two kinds of attention layers must too.
3. **Tokenizer and chat format.** Ids identical on a fixed set of texts. Rendered conversations identical byte for byte.
4. **Converter.** Every tensor name is claimed by the list or the conversion is refused. Peak memory at most 1 GB. Perplexity of the 4-bit weights at most 0.3 above BF16.
5. **Metal, one token at a time.** On the small model, logits differ from the CPU by at most 1e-3 and greedy ids are identical, over a sequence in which the ring wraps at least twice. For one window layer, with its query and the positions inside the window held fixed, changing a slot outside the window changes no bit of the output. The CPU waits for the GPU once per token. Memory as in ADR-124.
6. **Speed.** As in ADR-124.
7. **Grouped prompt path.** A 1,024-token prompt runs at least 10 times as fast as the one-token loop, with identical ids, also when the ring wraps inside a chunk.

Adapters are accepted separately, after step 6, under the conditions of ADR-123.

### What cannot be measured yet

Agreement with the reference on real text and perplexity after conversion need the published weights. Speed and memory can be measured on the target machine with random weights of the real shape.

## Alternatives considered

- **A window history that keeps every position and masks the old ones.** Simpler, but at 100,000 tokens the 39 window layers would hold 3.99 GB instead of 0.12 GB.
- **Skip the cap when only the most likely token is wanted.** Faster by one small operation, but two scores that the cap makes equal could then be resolved differently from the reference.
- **Keep the feed-forward matrices in 8 bits.** They would lose less precision, but the read per token would grow by at least 7.8 GB. The perplexity limit of step 4 decides whether 4 bits are good enough.

## Consequences

- This model needs the fewest new kernels of the five: the order of its layers and one gate.
- Of the four models that fit in 64 GB, it reads by far the most for each token. Once the grouped path works, its drafting network is worth more than further work on any single kernel.
- The limits are estimates. If one cannot be met, the step is reported as failed and this record is amended before its code becomes a default.

## References

- ADR-081: matrix products for prompt processing.
- ADR-123: the steps of the first of these models.
- ADR-124: the parts shared with other model families, and the limits for memory and speed.
- Muse-Glimmer-1.5-30B model files: <https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B>
