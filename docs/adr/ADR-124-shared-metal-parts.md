# ADR-124: Shared Metal parts for five model families

**Status**: Proposed
**Date**: 2026-12-26
**Crates**: lattice-metal-runtime, lattice-weights, and one model crate per family
**Depends on**: ADR-052, ADR-053, ADR-081, ADR-102, ADR-103, ADR-106, ADR-123

## Amendment 1 (2026-12-28): 8-bit blocks, and prompts that round

### 8-bit blocks

Section 2 gains one format. ADR-125, Amendment 1, says why Nemotron needs it.

| Format    | Layout                                                 | Used by                                                        |
| --------- | ------------------------------------------------------ | -------------------------------------------------------------- |
| U8 blocks | 32 weights in 36 bytes, with a 16-bit scale and offset | Nemotron, everything but routed experts, routers and embedding |

The row of Nemotron in the first table changes to:

| Model    | Weight formats           | Main weights | Read per token | Largest parts of that read                        | Bound at 307 GB/s | Bound at 1.2 TB/s |
| -------- | ------------------------ | ------------ | -------------- | ------------------------------------------------- | ----------------- | ----------------- |
| Nemotron | lattice Q4 and U8 blocks | 21.15 GB     | 2.95 GB        | Mamba 34%, routed experts 29%, shared experts 18% | 104 tokens/s      | 407 tokens/s      |

Its limits of 22 GB and 75 tokens per second stay.

### Prompts that round

The matrix units of recent Apple GPUs (ADR-081) take 16-bit factors. A product of the grouped path may use them: it rounds its factors to 16-bit floats and keeps its sums in 32 bits. Below, such a product is called rounded, and one that computes in 32 bits throughout is called exact.

Rounding can change the next token where two choices are almost equal, so a rounded product cannot promise identical ids. The acceptance of a grouped prompt therefore has two rules, here and in ADR-106, ADR-123, ADR-125 and ADR-126:

1. **Exact products keep the rule of identical ids.**
2. **A rounded product has to pass a comparison of quality instead.** The grouped prompt runs with it and with exact products, on the same weights and on fresh text. Each window has a prompt of 1,024 tokens, and the next 33 tokens of the text are scored. All three conditions must hold:
   - the average loss rises by at most 0.005;
   - the share of right first choices falls by at most 0.5 percentage points;
   - where the first choice of the exact form leads the second by more than 0.5 in the logits, at least 99.5 percent of the first choices stay the same.

Each condition is read at the unfavourable end of a 95 percent interval. The interval comes from drawing whole windows again, once one by one and once in runs of eight neighbours, and the wider of the two counts. The number of windows is fixed before the run, from a trial on other windows. It is large enough that a change without any effect passes the first two conditions, and a change like the one in the trial passes the third, each with a chance of at least 95 percent. One run decides. After a miss the product stays exact. A changed product, with another chunk size, other matrices or another way of rounding, is a new product. Its windows are fixed anew, on text that no earlier run or trial has used.

The record of a family names its rounded products and their results. A pass of one family does not carry over to another, and a family that names none keeps identical ids. The limit of 10 times the one-token loop is the same for both rules.

The second rule covers prompts only. Checking drafted tokens keeps the rule of identical ids.

The limits for a product and for an expert step below, 1e-5 and 1e-4 against the CPU, hold for exact products. A rounded product may differ from the exact sum by as much as one rounding of each factor to 16 bits and the 32-bit sum allow, and no more. Its test computes that bound from the factors.

## Context

Lattice is to run five recent model families on Apple GPUs: Qwen4-35B-A3B, Inkling-2-Mini, Nemotron-Labs-Cascade-3-30B-A3B, Muse-Glimmer-1.5-30B and DeepSeek-V4.1-Flash. Four of them are mixture-of-experts models, and no two use the same attention. Built one at a time, each would bring its own expert, attention and convolution kernels.

This record decides which parts are written once, what those parts read from a model's configuration, what stays in the crate of a family, and how each part is accepted. It covers text decoding. Images and drafting networks get their own records. What only one family has is described in the record of that family: ADR-123 for Qwen4, ADR-106 for Inkling, ADR-125 for Nemotron, ADR-126 for Muse, and a later record for DeepSeek.

Every size and rate below is arithmetic from the published configurations, tensor lists and reference code. None is a measurement.

### What one decoded token reads

| Model    | Weight formats        | Main weights | Read per token | Largest parts of that read                            | Bound at 307 GB/s | Bound at 1.2 TB/s            |
| -------- | --------------------- | ------------ | -------------- | ----------------------------------------------------- | ----------------- | ---------------------------- |
| Qwen4    | lattice Q4            | 21.94 GB     | 2.12 GB        | routed experts 30%, linear attention 30%, head 15%    | 145 tokens/s      | 567 tokens/s                 |
| Inkling  | as published          | 18.89 GB     | 5.50 GB        | attention matrices 47%, experts 33%, head 17%         | 56 tokens/s       | 218 tokens/s                 |
| Nemotron | lattice Q4            | 19.75 GB     | 2.03 GB        | routed experts 42%, Mamba 27%, shared experts 14%     | 151 tokens/s      | 591 tokens/s                 |
| Muse     | lattice Q4, text only | 17.41 GB     | 16.57 GB       | feed-forward 78%, attention 17%, head 5%              | 19 tokens/s       | 72 tokens/s                  |
| DeepSeek | as published          | 313.7 GB     | 12.5 GB        | attention 41%, routed experts 36%, shared experts 11% | does not fit      | 96 tokens/s if it all fitted |

The two bandwidths are those of the Apple M5 Pro and M5 Ultra. The bounds leave out history, computation and drafting. Small matrices that stay BF16 are counted as such: 220 in Qwen4 (ADR-123) and the routing matrices of Nemotron.

### What follows from the table

1. **The experts are not always the first thing to speed up.** Inkling publishes its experts in 4 and 8 bits but its attention matrices and output head as BF16, and those make up 64 percent of the read. In lattice's 4-bit format they would bring the read down to 3.09 GB and the bound at 307 GB/s up to 99 tokens per second. That changes the weights, so it needs a quality check first.
2. **A loop saves memory, not reads.** Inkling runs layers 6 to 17 three times for each token. Storing them once saves 15.18 GB over 48 separate layers. Each pass still reads the weights again, and each pass keeps its own history.
3. **History weighs very differently.** At 100,000 tokens with 16-bit histories, one token reads 3.44 GB of history in Inkling, 1.41 GB in Muse and 0.61 GB in Nemotron. Qwen4 and DeepSeek choose what they read with a small index, and scanning it takes 0.06 GB and 0.02 GB. For Inkling a long history adds 63 percent to the read, so smaller histories matter there first.
4. **Speed does not need the published weights.** The time of a kernel depends on shapes, formats and the number of experts, not on the values. A model of the real shape with random weights is enough to time decoding while every expert is in memory. Real weights are needed for output quality, for which experts are chosen together, and for how many drafted tokens are accepted.

## Decision

### 1. Where the line runs

`lattice-metal-runtime` holds the shader source and thin host wrappers of the parts in sections 2 to 5 and 8 to 9 that have at least two users in the tables below. Because the second user is already known, they are written there from the start. A model crate holds its order of operations, its state, its tensor list and every part with a single user.

There is no shared engine. A shared kernel contains no test for a model name. It receives sizes, counts and options that the model crate has read from a validated configuration. The existing Qwen3.5 kernels stay as they are until that family adopts a shared part, and its outputs stay bit identical when it does.

### 2. Packed matrices

A matrix is described by its buffer, byte offset, rows, columns and format, and by the offset of its scales where a format stores them apart. Kernels multiply directly from the packed form. Nothing is expanded to 16-bit floats in memory.

| Format            | Layout                                                                        | Used by                     |
| ----------------- | ----------------------------------------------------------------------------- | --------------------------- |
| lattice Q4        | 32 weights in 20 bytes, with a 16-bit scale and offset                        | Qwen4, Nemotron, Muse       |
| NVFP4             | 4-bit floats, one 8-bit float scale per 16 weights, one multiplier per expert | Inkling, layers 0 to 19     |
| MXFP8             | 8-bit floats, one power-of-two scale per 32 weights                           | Inkling, layers 20 to 23    |
| FP4, power-of-two | 4-bit floats, one power-of-two scale per 32 weights                           | DeepSeek, routed experts    |
| FP8 blocks        | 8-bit floats, one power-of-two scale per block of 32 by 32                    | DeepSeek, everything else   |
| BF16              | plain                                                                         | Inkling, attention and head |

Published 4-bit and 8-bit weights are read as published. Converting them to lattice Q4 would add a second rounding.

Rows, columns, strides and offsets come from configurations and file headers, so they are not trusted. For this format and every part below, the host wrapper computes sizes with overflow checks. It requires each range that a kernel reads or writes to end inside the actual length of its buffer, and every count, offset and stride that the kernel receives to fit its integer type there. A dispatch that fails one of these checks is refused before it is encoded.

### 3. Experts

|                         | Qwen4                 | Inkling                     | Nemotron              | DeepSeek                           |
| ----------------------- | --------------------- | --------------------------- | --------------------- | ---------------------------------- |
| Experts, chosen         | 256, 8                | 128, 8                      | 128, 6                | 384, 6                             |
| Score                   | softmax               | sigmoid                     | sigmoid               | square root of softplus            |
| Bias that only chooses  | no                    | yes                         | yes                   | yes, another one for image tokens  |
| Weight of each expert   | share of the chosen   | share, times 8              | share, times 2.5      | share, times 1.5                   |
| Function                | SiLU gate times up    | capped gate times capped up | squared ReLU, no gate | clamped SiLU gate times clamped up |
| Shared expert           | yes, scaled by a gate | none                        | yes                   | yes                                |
| Bytes per routed expert | 1.97 MB               | 4.48 or 8.21 MB             | 6.24 MB               | 18.8 MB                            |

One expert step serves all four:

1. A routing kernel writes the chosen ids, their weights and their slots. Ties and non-finite scores follow ADR-053, D3′. Where the score is a softmax, experts are ranked by the values before it, because rounding can make the softmax of two different values equal. The CPU code of the family ranks them the same way. Where a bias is added to the score, the score itself is ranked. It is then written out in operations that round the same way on the CPU and the GPU, so that equal products give equal scores.
2. One dispatch computes the first product of all chosen experts and applies the function to it, so that each intermediate value is computed once.
3. One dispatch computes the second product of each expert on its own, then adds the weighted results in rank order, starting from the value already in the output.

The number of dispatches does not depend on how many experts are chosen. The CPU does not wait inside a layer.

Experts are found through a **slot table** from expert id to slot. While every expert is in memory, slot and id are equal. One slot value means "not in memory". A kernel that meets it reports it and never uses another expert instead. This is all that the shared part has to provide for keeping some experts on disk. Reading them is step 11 of ADR-123 for Qwen4, where it is an option. DeepSeek on a 256 GB machine cannot do without it.

A group of tokens may need more experts than there are slots. It then runs in rounds. The order in which the results are added does not depend on the rounds, and histories are extended only after the last one.

In a looped model the layers of the loop are read once per pass. Inkling's loop holds 6.88 GB of experts read three times per token, and the other layers hold 8.79 GB read once. If memory has to be saved, the experts of the loop stay in memory first.

### 4. Attention

|                          | Qwen4                                        | Inkling                                   | Nemotron | Muse                               | DeepSeek                                          |
| ------------------------ | -------------------------------------------- | ----------------------------------------- | -------- | ---------------------------------- | ------------------------------------------------- |
| Reads                    | best 512 groups of 4 tokens, plus open group | window of 1,024, or all                   | all      | window of 2,048, or all            | window of 128, plus best 512 compressed positions |
| Position                 | rotary                                       | per-token bias, last 1,024 positions only | none     | rotary in window layers, else none | rotary, undone on the output                      |
| Slot that absorbs weight | no                                           | yes                                       | no       | no                                 | yes                                               |
| Output gate              | yes                                          | yes                                       | no       | yes                                | no                                                |
| Keys and values          | separate                                     | separate                                  | separate | separate                           | one vector serves as both                         |

Two attention kernels cover the five models. One reads a run of positions, which may wrap around a ring. The other reads a list of positions in which some entries may be empty. Both take the options of the table as parameters: the additive bias, the absorbing slot and the format of the histories. Rotations, gates and norms are separate small kernels.

Qwen4 and DeepSeek choose positions in the same way: a few query heads against one small key per position, negative products set to zero, the heads added with or without weights, and the best 512 kept with ties going to the lower position. One scoring kernel and one selection kernel serve both. DeepSeek adds a first stage that limits later layers to a pool of candidates, and reuses histories and selections across layers. That stays in its crate.

### 5. Short convolutions and recurrent layers

Qwen4, Inkling and Nemotron all use causal depthwise convolutions over 4 tokens. One kernel keeps the last three inputs and takes the options: bias, activation, a skip connection with its scale, and taps computed per token.

Linear attention in Qwen4 and Mamba-2 in Nemotron have one user each among these families and stay in their crates. How they run a prompt is decided in the records of those families.

### 6. Residual connections

The way a layer joins the residual state stays in each crate: four streams with learned gates in Qwen4, four streams with a doubly stochastic mix in DeepSeek, a learned mixture of earlier blocks in Inkling, four norms per layer in Muse and one in Nemotron. Two small parts are shared: the weighted sum of up to eight vectors, and the RMS norm with a weight of `w`, `1 + w` or none.

### 7. The loop

Inkling's schedule is a list of 48 applications, each naming the weights it uses and the history slot it owns. All three passes of a token are encoded into one command buffer, and the CPU waits once per token. The states that a pass hands to the next stay in GPU buffers. The number of passes is fixed by the published model and is not a speed setting.

After the first correct version, its speed work goes in this order: attention matrices and head in 4 bits, smaller histories, then drafting. One accepted draft token saves a whole pass over 48 applications.

### 8. Tables on disk

Qwen4 and DeepSeek look up rows of a very large table by hashing the last tokens. One reader serves both. It takes the row size, the row count and the hash parameters as 64-bit integers from the configuration, reads rows from the file, and bounds how much stays resident.

When the table is opened, the reader computes where each part of it ends with overflow checks and requires that to lie inside the actual length of its file. Each row number is checked against the table before its offset is computed. A read that ends early is an error and never yields a partly filled row.

### 9. Prompts and draft checks use one grouped path

The tokens of a group are sorted by expert on the GPU. The size of each expert's share is written to a buffer, and the products are dispatched with sizes read from that buffer, so the CPU does not wait in every layer. Checking drafted tokens is the same path with 2 to 8 tokens. A drafting network is published for four of the five models, so the path is timed at 8 tokens as well as at 1,024.

When a draft is rejected, recurrent and convolution states are restored from a snapshot and the accepted tokens are run again, as in ADR-052. A history that grows is cut back to its earlier length. A ring cannot be cut back once new positions have overwritten old ones that the window still needs. A ring for a window of `W` positions therefore holds `W - 1` positions and the largest group that may be taken back.

### Order

1. Qwen4 brings the Q4 products, the expert step, the list attention, the scoring and selection kernels, and the table reader.
2. Inkling brings the loop, NVFP4 and MXFP8 products, the run attention with bias and absorbing slot, and the convolution options.
3. Nemotron brings Mamba-2.
4. Muse needs only its own layer order and gate.
5. DeepSeek brings FP4 and FP8 blocks, compressed histories and experts on disk.

A CPU reference of a later family may be written before its turn, since it uses none of these parts.

## Steps and acceptance

Each line is accepted by its own numbers. A limit is not moved after it has been measured. Speed limits are registered again with the machine, its OS version and its power mode before they are measured.

### Shared parts

1. **Formats.** Every code with every valid scale decodes exactly as on the CPU. A product differs from the CPU by at most 1e-5 of its largest output value.
2. **Expert step.** Ids and their order are identical to the CPU on 10,000 random rows and on rows with ties and non-finite scores. A score that is written out has the same bits as on the CPU for every 32-bit input except NaN. Outputs differ by at most 1e-4. The number of dispatches is the same for one chosen expert and for eight. Moving experts to other slots changes no bit. A case whose outputs cancel gives the sum in rank order.
3. **Attention.** In the configuration of each family, outputs differ from the CPU by at most 1e-4. Changing a position that must not be read changes no bit.
4. **Convolution, scoring and selection.** Outputs differ by at most 1e-5. Given the same scores, chosen positions are identical. Queries and keys are already rounded differently on the CPU and the GPU, so two scores may change places if the gap between them is not larger than their two errors together. The test computes both errors against the exact scores and asserts this for every pair that changed places.
5. **Grouped path.** Groups of 8 and of 1,024 tokens give the same ids as one token at a time, and a rejected draft leaves the next 32 ids unchanged. This holds as well when the draft crosses the end of a full ring, both when all of it is rejected and when only its first token is accepted.
6. **Ranges.** A buffer or a file that is one byte too short, a size whose product overflows, and a count, an offset or a stride that does not fit the kernel's integer type are each refused before anything is encoded or read.

One deliberate fault in each part must make its check fail.

### Families

For each family, a small model with random weights gives the same greedy ids as its CPU implementation, with logits within 1e-3. The other limits are set for the M5 Pro, with a 32,768-token context for memory. The speed limits are half of the bounds in the first table before those were rounded, and are then rounded down.

| Model    | Graphics memory at most | Decoding at least                    |
| -------- | ----------------------- | ------------------------------------ |
| Qwen4    | see ADR-123             | see ADR-123                          |
| Inkling  | 22 GB                   | 27 tokens/s in the published formats |
| Nemotron | 22 GB                   | 75 tokens/s                          |
| Muse     | 20 GB                   | 9 tokens/s without drafting          |
| DeepSeek | set by a later record   | set by a later record                |

### What cannot be measured yet

- **Without the target machines:** every speed and memory limit in the table. They can be measured there with random weights of the real shape.
- **Without the published weights:** agreement with the published reference on real text, perplexity after conversion to 4 bits, the share of experts found in memory, the gain of sorting a prompt by expert, and the share of drafted tokens accepted.
- **DeepSeek:** its limits wait for the measured curve of step 11 in ADR-123 and for a machine with 256 GB.

## Alternatives considered

- **One engine that runs every model from a description.** The five layer schedules have little in common. The engine would be a list of special cases, and a change for one model could break another.
- **Each family on its own, sharing later.** Four expert paths and three convolution kernels would be written, tuned and tested separately, and then merged at a higher cost.
- **Expand every format to 16-bit floats.** The products would be simpler. Inkling's experts alone would take 49 GB instead of 15.67 GB, and the reads would grow with them.
- **Convert all weights to lattice Q4.** One format to tune, but the models published in 4 and 8 bits would be rounded twice.

## Consequences

- Work on the expert step for Qwen4 counts for four models, so it is worth more tuning than one model would justify.
- A shared kernel has more options than any single model needs. Options that change the inner loop become separate compiled variants, so an unused option costs nothing at run time.
- A change to a shared kernel has to pass the checks of every family that uses it.
- The limits are estimates. If one cannot be met, the step is reported as failed and this record is amended before its code becomes a default.

## References

- Qwen4-35B-A3B: <https://huggingface.co/Qwen/Qwen4-35B-A3B>
- Inkling-2-Mini: <https://huggingface.co/thinkingmachines/Inkling-2-Mini>
- Nemotron-Labs-Cascade-3-30B-A3B: <https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B>
- Muse-Glimmer-1.5-30B: <https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B>
- DeepSeek-V4.1-Flash: <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash>
- Dispatch sizes read from a buffer: <https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/dispatchthreadgroups(indirectbuffer:indirectbufferoffset:threadsperthreadgroup:)>
- Apple M5 Pro and M5 Ultra memory bandwidth: <https://support.apple.com/en-us/128108>, <https://support.apple.com/en-us/128107>
