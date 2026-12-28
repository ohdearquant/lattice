# ADR-123: Running Qwen4-35B-A3B on Metal

**Status**: Proposed
**Date**: 2026-12-26
**Crate**: lattice-model-qwen4, with shared parts in lattice-compute, lattice-metal-runtime and lattice-lora

## Amendment 1 (2026-12-28): rounded products in prompts

Step 7 follows the two rules of ADR-124, Amendment 1. On GPUs with matrix units, two kinds of products in a grouped prompt are rounded:

- **A.** those of the 4-bit matrices outside the routed experts;
- **B.** those of the routed experts, in chunks of 256 or more tokens.

The matrices that stay BF16 have exact products. So does decoding, one token at a time.

Each kind was compared on 504 windows, 16,632 scored tokens, on an M5 Pro. The number in brackets is the end of the interval that counts.

| Rounded | Compared with | Loss              | Right first choices  | Same where the lead is above 0.5 | Prompt of 1,024 tokens |
| ------- | ------------- | ----------------- | -------------------- | -------------------------------- | ---------------------- |
| A       | all exact     | -0.0006 (+0.0015) | +0.11 points (-0.06) | 99.86% (99.80%)                  | 1,597 to 1,196 ms      |
| A and B | A             | +0.0005 (+0.0024) | +0.07 points (-0.07) | 99.86% (99.78%)                  | 962 to 748 ms          |
| A and B | all exact     | +0.0011 (+0.0031) | +0.05 points (-0.10) | 99.80% (99.72%)                  | not timed              |

The last two rows come from one run on the same windows. The first row was measured earlier, on other windows, so the first two rows do not add up to the third. Between the first two comparisons other changes made the prompt faster. At 748 ms it is 17 times as fast as the one-token loop.

An earlier rule for A looked at all first choices, near ties included. Rounded and exact prompts could agree at most one point less often than exact prompts and single steps do. The rule was missed, with 97.2 percent against 98.5. Most of the changes are between choices that are almost equal, and the choice of experts carries any rounding on to later layers. The three conditions replaced that rule before the comparisons above were run.

## Context

Qwen4-35B-A3B is a mixture-of-experts model: 40 layers of width 2,048, 256 routed experts per layer of which 8 run for each token, and one shared expert. The target machines are an Apple M5 Pro with 64 GB of memory and 307 GB/s of memory bandwidth, and an Apple M5 Ultra, which has more of both. The limits below are set for the M5 Pro. This record says what lattice has to add to run the model well on them, in which order, and how each step is accepted.

Every size below is arithmetic from the published `config.json`, tensor index and reference code (revision `c93e56b8`). None is a measurement.

### What is the same as the Qwen3.5 family

The tensor names and shapes of the linear-attention mixer, the routed experts (one fused `gate_up_proj` array and one `down_proj` array per layer), the router, the shared expert and its gate.

### What is new

1. The output gate of linear attention is a sigmoid. Lattice computes SiLU there. There are 32 value heads against 16 key heads, so chunked prefill code that assumes equal counts does not apply.
2. Every fourth layer is sparse full attention. A 2,048 to 640 projection scores groups of 4 tokens and keeps the best 512 groups, so a query attends to at most 2,048 tokens and the incomplete last group.
3. The residual state is 4 streams of 2,048 values, with a learned mixing gate before and after every block. There is no input norm and no post-attention norm.
4. The second layer adds an n-gram table: each token reads 16 hashed rows of 128 values out of 160,003,584.
5. The multi-token-prediction layer has its own experts and passes the residual streams from one draft step to the next.

### Sizes

- Main weights: 35.04 billion, 21.94 GB. The large matrices are in the 4-bit format lattice uses. 220 small ones stay BF16: the expert routers, the gates of the shared experts, the two scalar projections of linear attention and the weights that inject a block into the residual streams.
- N-gram table: 20.48 billion values, 40.96 GB as BF16 or 12.80 GB at 4 bits.
- Prediction layer and vision tower: 2.61 GB as BF16.
- Weights read for one decoded token: 3.32 billion, 2.12 GB. At 307 GB/s this bounds decoding at about 145 tokens per second without speculation.
- Share of that read: routed experts 30 percent, linear attention 30, output head 15, residual gates 10, sparse attention 9. Speeding up the experts alone can therefore save less than a third of a token.
- Cache: 21,120 bytes per token with 16-bit keys and values, 2.11 GB at 100,000 tokens.

### What lattice does with mixture-of-experts models today

- The Metal route that chooses experts on the GPU (ADR-053, D3′) needs every expert resident as 16-bit floats. That is 64 GB for this model, so it does not fit.
- The 4-bit route expands the chosen experts to 16-bit floats in a bounded cache and chooses them on the CPU, which costs a wait for the GPU in every layer.
- A prompt of more than one token is refused on Metal unless an adapter is loaded, and then runs one token at a time.
- An adapter can change the attention and linear-attention matrices of such a model. It cannot change the shared expert.

## Decision

### Where the code goes

`lattice-model-qwen4` holds what only this family has: configuration, tensor list, sparse attention, residual streams, n-gram table and chat format. It does not depend on `lattice-model-qwen35`, following ADR-103, Amendment 21. A part that both families use moves to a lower crate at the moment the second user needs it, and every such move leaves the outputs of the existing models bit identical:

- the linear-attention CPU core is already in `lattice-compute` and gains a parameter for the output gate;
- 4-bit expert kernels, routing kernels and expert grouping go to `lattice-metal-runtime`, so Qwen3.5 mixture-of-experts models use them too;
- adapter module names and shape checks stay in `lattice-lora`.

### Experts stay in 4 bits and are chosen on the GPU

All routed experts are mapped from their 4-bit files. The 8 chosen experts of a layer are computed together, directly from the packed weights, by the expert step of ADR-124. Routing follows the rules of ADR-053, D3′, including its rules for offsets, ties and non-finite logits. No expert is expanded to 16-bit floats, and while every expert is in memory the CPU waits for the GPU once per token. The kernels find an expert through a table from expert id to slot (ADR-124).

The main weights take 21.94 GB, so every expert fits in memory, and that is the default. Keeping some experts on disk (ADR-075) lowers memory at the cost of reads. Step 11 measures that trade.

### The n-gram table stays on disk

A token reads 16 rows of 128 values. The table is kept as BF16 and read by row from its file. Its hash parameters are 64-bit integers and never pass through a floating-point type.

### Prompts are grouped by expert

A prompt chunk is sorted by expert, each expert runs once over its tokens, and the results are written back in prompt order. On GPUs that support it, the products use the tensor matrix path of ADR-081.

### Adapters

The first version accepts adapters on the matrices every token uses: attention `q_proj`, `k_proj`, `v_proj` and `o_proj`; linear attention `in_proj_qkv`, `in_proj_z` and `out_proj`; shared expert `gate_proj`, `up_proj` and `down_proj`. At rank 16 that is about 19.17 million parameters, 38 MB. An adapter that names a routed expert, or any other matrix, is refused at load with the name in the message.

## Steps and acceptance

Each step is a separate change and is accepted by its own numbers. A limit is not moved after it has been measured. Speed limits from step 5 on are registered again with the reference machine, its OS version and its power mode before they are measured.

1. **Configuration and tensor list.** Each of the 1,466 published names is listed exactly once, and the shapes add up to the 113,646,523,896 bytes the index states.
2. **CPU reference.** Checked against the published reference code on a small random model whose sparse attention really drops tokens. Largest difference of any layer output at most 1e-4; chosen groups and experts identical. One deliberate fault in each new part must make the check fail.
3. **Tokenizer and chat format.** Ids identical on a fixed set of texts; rendered conversations identical byte for byte.
4. **Converter.** Every tensor name is claimed by the list or the conversion is refused. Peak memory at most 1 GB. Perplexity of the 4-bit weights at most 0.3 above BF16, where the BF16 value comes from scoring one layer at a time.
5. **Metal, one token at a time.** On the small model, logits differ from the CPU by at most 1e-3 and greedy ids are identical. With the real weights and a 32,768-token context, graphics memory peaks at most at 26 GB.
6. **Expert path.** With every expert in memory, one wait for the GPU per token and at least 75 decoded tokens per second. That is a little more than half of the 145 that memory bandwidth allows.
7. **Grouped prompt path.** A 1,024-token prompt runs at least 10 times as fast as the one-token loop, with identical ids.
8. **Sparse attention kernels.** Chosen groups identical to the CPU. Time per token with 100,000 tokens of context at most 1.25 times the time with 10,000.
9. **N-gram rows from disk.** 99 percent of the reads for a token finish within 1 ms, and the table keeps at most 256 MB resident.
10. **Multi-token prediction.** On by default only if greedy ids are unchanged and decoding is at least 1.2 times as fast.
11. **Experts on disk, as an option.** Two conditions hold at every setting: ids are identical to those with all experts in memory, and a missing expert is read, never replaced by another one. The measurement is a curve of seven settings between 32 and 256 experts kept per layer, four to fit it and three to check the fit. Each setting records graphics memory, the speed of one session and the total speed of three sessions. The recommended setting is chosen from the curve and recorded with the reason. Writing the history of a waiting session to disk is measured beside it, since it saves memory in another way.

Adapters are accepted separately, after step 6. An all-zero adapter changes no bit of the output. A random adapter differs from the same change merged into the weights by at most 1e-3 in the logits. Decoding slows by at most 5 percent, and a prompt still takes the grouped path.

## Alternatives considered

- **Add the model to `lattice-model-qwen35`.** Less code to move, but every new part above would sit behind model checks in that crate's engine, and ADR-103 gives each family its own crate.
- **Keep the expert cache and make its misses faster.** The cache exists for models that do not fit in memory. This one does, and the cache forces the choice of experts onto the CPU. Step 11 keeps the choice on the GPU.
- **Quantize the n-gram table to 4 bits.** It saves 28 GB of disk and no memory, since the rows are read from disk either way. It would add an error that has to be measured. It can be done later behind the same reader.
- **Load all weights as BF16.** The main weights alone are about 70 GB.

## Consequences

- Qwen3.5 mixture-of-experts models gain the 4-bit expert path and the grouped prompt path.
- The CPU implementation is a reference for correctness. No speed is promised for it.
- Two decisions follow from the 64 GB of the M5 Pro: experts are kept only in 4 bits, because as 16-bit floats they take 64 GB, and the n-gram table is read from disk, because it takes 40.96 GB. On a machine with more memory both are open again and are settled by an amendment to this record. The other decisions apply to both machines.
- The installed model takes 65.51 GB on disk: 21.94 GB of main weights, 40.96 GB of n-gram table and 2.61 GB of prediction layer and vision tower. A slow disk slows every token, because each token reads n-gram rows.
- Limits 6 to 10 are estimates. If one cannot be met, the step is reported as failed and this record is amended before its code becomes a default.

## References

- ADR-053: expert dispatch on Metal, with routing on the GPU.
- ADR-072 and ADR-073: weight and cache quantization.
- ADR-075: moving experts out of memory.
- ADR-081: matrix products for prompt processing.
- ADR-103: one crate per model family.
- ADR-124: the parts shared with other model families.
- Qwen4-35B-A3B model files: <https://huggingface.co/Qwen/Qwen4-35B-A3B>
- Apple M5 Pro, 307 GB/s memory bandwidth: <https://support.apple.com/en-us/128108>
- Apple M5 Ultra memory and bandwidth: <https://support.apple.com/en-us/128107>
