# ADR-125: Running Nemotron-Labs-Cascade-3-30B-A3B on Metal

**Status**: Proposed
**Date**: 2026-12-26
**Crates**: lattice-model-nemotron-h, with the shared parts of ADR-124
**Depends on**: ADR-052, ADR-103, ADR-118, ADR-124

## Amendment 1 (2026-12-28): 8 bits outside the experts, and rounded products in prompts

The published weights and an M5 Pro are now available. Two decisions change after the first measurements. Sizes and shares below are arithmetic, and everything called measured was measured on that machine.

### Weight formats

Step 4 was missed with every matrix in lattice Q4. On the first 2,048 tokens of the WikiText-2 test text, perplexity rose from 9.04 in the published weights to 9.87. The limit is 0.3.

1. The routed experts stay in lattice Q4: 5,888 matrices, stored in 46 files.
2. The input and output projections of Mamba-2, the shared experts, the attention matrices and the output head use the U8 blocks of ADR-124, Amendment 1: 117 matrices.
3. The routing matrices and the embedding stay BF16. A token reads one row of the embedding, so its 0.70 GB take memory and add almost nothing to the reads.
4. The other tensors keep their published values. Together with point 3 that makes 238 tensors.

With these formats perplexity is 9.22 on the same tokens, 0.18 above the published weights. On the next 2,048 tokens, which had no part in the choice, it is 11.88 against 11.77. That meets the perplexity limit of step 4. Its other two conditions, that every tensor name is claimed and that the conversion takes at most 1 GB, are checked with the converter.

- Converted: 21.15 GB together.
- Read for one decoded token: 2.95 GB. Mamba takes 34.0 percent of it, routed experts 29.2, shared experts 17.5, the output head 13.4, attention 5.4 and the routing matrices 0.5.
- Measured: 21.4 GB of memory at most, for a limit of 22, and 80 decoded tokens per second, for a limit of 75.

### Prompts

Step 7 follows the two rules of ADR-124, Amendment 1. On GPUs with matrix units, the products of the routed experts are rounded in chunks of 256 or more tokens. Every other product is exact. The rule for the state does not change: for the same inputs, the recurrence of a chunk leaves the same bits as single steps.

- With every product exact, a prompt of 1,024 tokens ran 8.0 to 9.0 times as fast as single steps, below the limit of 10.
- With every matrix rounded it ran 17 times as fast. The 32 tokens after the prompt were not the same as after single steps, so the rule of identical ids was missed.
- With only the routed experts rounded it runs 11.5 times as fast, in 1.09 s. On 504 windows, 16,632 scored tokens, the loss rises by 0.0005 (0.0028 at the end of the interval that counts), right first choices rise by 0.12 points (0.01), and 99.77 percent of the first choices with a lead above 0.5 stay the same (99.58). All three conditions hold. Of the 504 windows, 25 share text with a window of the trial before them. This was found after the run. Without them, on 479 windows, all three conditions hold as well: at the ends that count, the loss rises by 0.0032, right first choices rise by 0.04 points and 99.56 percent stay the same. The runs of eight keep their places in the text, so a run that lost windows is shorter.

In a separate look at eight prompts, two of them went on with other tokens within the next 32.

## Context

Nemotron-Labs-Cascade-3-30B-A3B is a mixture-of-experts model in which most layers that mix tokens are recurrent. Its 52 layers of width 2,688 are 23 Mamba-2 layers, 23 mixture-of-experts layers and 6 attention layers. Each layer is one norm, one of these three blocks and a plain residual sum.

ADR-124 decides the parts this model shares with others and sets its limits for memory and speed. This record covers what only this model has: its recurrent layers, their state, and what the state means for prompts, sessions and drafts.

Every size below is arithmetic from the published `config.json`, tensor headers and reference code (revision `382ac0c7`). None is a measurement.

### What is new

1. **Mamba-2.** One projection of the 2,688 inputs gives 10,304 values: a gate of 4,096, an input of 4,096, two groups of 1,024 values called `B` and `C`, and 64 time steps. The input, `B` and `C` pass through a causal convolution over 4 tokens with a bias, then through SiLU. The recurrence has 64 heads. Each keeps a state of 64 rows by 128 columns, and 8 neighbouring heads read the same 128 values of `B` and of `C`.
2. **The recurrence.** For each head, the step is `dt = softplus(time + bias)`. The state becomes `state * exp(-dt * exp(A_log)) + dt * B * x`. The output is the state times `C`, plus `D * x`. Each output is multiplied by the SiLU of its gate and normalized in 8 groups of 512 before the output projection.
3. **Attention without positions.** The 6 attention layers have 32 query heads and 2 key and value heads and apply no rotation. The order of the tokens reaches them only through the recurrent layers.
4. **Experts without a gate.** The function of an expert is a squared ReLU. Experts are chosen by a sigmoid score plus a bias, 6 of 128, and weighted by their share times 2.5.

### Sizes

- Published: 6,243 tensors, 31.58 billion values, 63.16 GB as BF16.
- Converted: 6,006 matrices in lattice Q4 and 237 other tensors as BF16 or 32-bit floats, 19.75 GB together.
- Read for one decoded token: 2.03 GB. Routed experts take 42.4 percent of it, Mamba 27.5, shared experts 14.1, the output head 10.8, attention 4.3 and the routing matrices 0.8.
- Recurrent state of one session: 48.23 MB for the recurrences and 1.70 MB for the convolutions, in 32-bit floats. It does not grow with the context.
- Attention history: 6,144 bytes per token with 16-bit keys and values, 0.20 GB at 32,768 tokens.

A token reads and writes the whole recurrent state, 96.5 MB, which adds about 5 percent to the weights it reads. The arithmetic of the recurrence is about 1.6 million multiplications per layer and token, against 38.7 million in the two projections of the same layer.

## Decision

### 1. What the crate holds

`lattice-model-nemotron-h` holds the configuration, the tensor list, the Mamba-2 kernels, the order of the layers, the session state and the chat format. From `lattice-metal-runtime` it takes the Q4 products, the expert step, the attention kernel that reads a run of positions, the short convolution with its bias and activation options, the RMS norm and the group norm.

### 2. The recurrence is computed one token at a time

A prompt chunk runs the recurrence as a loop over its tokens inside one kernel. The 4,096 rows of a layer do not depend on each other, so they run in parallel and only the tokens are in order. The projections, the convolution and the experts of the chunk use the grouped path of ADR-124.

The reference computes a prompt differently: in blocks of 128 tokens, each as a product with a triangular matrix. That form exists to replace a loop by matrix products. It saves almost no arithmetic here: about 1.4 million multiplications per layer and token instead of 1.6 million, which is less than 1 percent of the 38.7 million in the projections. It also adds the values in another order. The loop performs the same operations in the same order as decoding does. For the same inputs, a chunk therefore leaves exactly the state that single steps leave, and a test can compare bits.

The matrix form is reconsidered only if the recurrence takes more than a tenth of the time of a 1,024-token prompt, and is adopted only if it is then faster.

### 3. The state stays in 32-bit floats

The published configuration draws time steps between 0.001 and 0.1, so decays can be close to 1 and small contributions add up over many tokens. A 16-bit state would lose them and save only 24 MB per session.

### 4. Sessions, prefixes and drafts

An attention history can be cut back to an earlier length. A recurrent state cannot. A session can therefore continue only from a point at which its state was saved.

- A saved point holds the 49.93 MB of recurrent and convolution state and the length of the attention history. It is owned by the caller, as in ADR-118.
- A prefix shared by several requests is reused only up to a saved point. The serving layer saves one at the end of a prompt.
- Before drafted tokens are checked, the state is saved. If some of them are rejected, it is restored and the accepted tokens run again, as in ADR-124.

The published files contain no drafting network. Drafting from the prompt text remains possible and is not part of this record.

### 5. Adapters

Adapters are accepted on attention `q_proj`, `k_proj`, `v_proj` and `o_proj`, on Mamba-2 `in_proj` and `out_proj`, and on the `up_proj` and `down_proj` of the shared expert. At rank 16 that is 13.86 million values, 28 MB in 16 bits. An adapter that names a routed expert or any other matrix is refused at load with the name in the message.

## Steps and acceptance

Each step is a separate change and is accepted by its own numbers. A limit is not moved after it has been measured.

1. **Configuration and tensor list.** Each of the 6,243 published names is listed exactly once, and the shapes add up to 63,155,886,464 bytes.
2. **CPU reference.** Checked against the published reference code on a small random model with all three kinds of layers. Largest difference of any layer output at most 1e-4, chosen experts identical, both for a whole prompt longer than two blocks of 128 tokens and for one token at a time. One deliberate fault in each new part must make the check fail.
3. **Tokenizer and chat format.** Ids identical on a fixed set of texts. Rendered conversations identical byte for byte.
4. **Converter.** Every tensor name is claimed by the list or the conversion is refused. Peak memory at most 1 GB. Perplexity of the 4-bit weights at most 0.3 above BF16.
5. **Metal, one token at a time.** On the small model, logits differ from the CPU by at most 1e-3 and greedy ids are identical, over the first 64 tokens and over the last 64 of 4,096. The CPU waits for the GPU once per token. Memory as in ADR-124.
6. **Speed.** As in ADR-124.
7. **Grouped prompt path.** Given the same inputs, the recurrence of a chunk leaves the same bits in the state as single steps. A 1,024-token prompt runs at least 10 times as fast as the one-token loop, with identical ids.
8. **Saved states.** A session continued from a saved point gives the same logits, bit for bit, as one that was never interrupted. Rejecting drafted tokens leaves the next 32 ids unchanged.

Adapters are accepted separately, after step 6, under the conditions of ADR-123.

### What cannot be measured yet

Agreement with the reference on real text, perplexity after conversion, and which experts real text chooses need the published weights. Speed and memory can be measured on the target machine with random weights of the real shape.

## Alternatives considered

- **The block form of the reference for prompts.** See section 2.
- **A 16-bit state.** See section 3.
- **Save the state after every token, so that any prefix can be reused.** At 49.93 MB each, 1,000 tokens would take 50 GB.
- **Put the Mamba-2 kernels in `lattice-metal-runtime`.** They have one user among the planned families. They can move when a second one needs them.

## Consequences

- The history of a long session is small: 0.66 GB at 100,000 tokens with the recurrent state included. That suits many sessions at once.
- Reusing a prefix costs 49.93 MB for each saved point, whatever its length. For prefixes shorter than about 8,000 tokens that is more than their attention history takes.
- The limits are estimates. If one cannot be met, the step is reported as failed and this record is amended before its code becomes a default.

## References

- ADR-052: drafting with recurrent state.
- ADR-118: prompt checkpoints owned by the caller.
- ADR-123: the steps of the first model of this kind.
- ADR-124: the parts shared with other model families, and the limits for memory and speed.
- Nemotron-Labs-Cascade-3-30B-A3B model files: <https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B>
- Mamba-2: <https://arxiv.org/abs/2405.21060>
