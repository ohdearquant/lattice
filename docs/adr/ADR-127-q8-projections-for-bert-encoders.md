# ADR-127: 8-bit projections for BERT encoders on aarch64

**Status**: Proposed
**Date**: 2026-12-27
**Crates**: lattice-weights, lattice-compute, lattice-model-bert, lattice-embed
**Depends on**: ADR-099, ADR-104

## Context

Small BERT encoders embed, re-rank and classify text inside the process that needs them. ADR-099 sets the limits for a Linux aarch64 machine: 50 passages of 100 words re-ranked in at most 600 ms on four threads with 12 layers, at most 300 ms with 6 layers, and one text of 24 words embedded in at most 10 ms on one thread.

That record allows only changes to 32-bit execution. Its decision F6 leaves 8-bit arithmetic to a separate decision that is tested on retrieval. This is that decision. It says what the arithmetic is, how it is kept apart from 32-bit vectors, and which numbers accept it.

### Where the work is

An encoder layer of width h multiplies every token by four fixed matrices. The table counts multiplications per token and layer for h = 384 and a feed-forward width of 1,536, the shape of BGE-small and MiniLM-L6.

| Product                        | Multiplications | Share |
| ------------------------------ | --------------- | ----- |
| Query, key and value, fused    | 442,368         | 1/4   |
| Attention output               | 147,456         | 1/12  |
| Feed-forward in, 384 to 1,536  | 589,824         | 1/3   |
| Feed-forward out, 1,536 to 384 | 589,824         | 1/3   |

A NEON register holds 4 values of 32 bits or 16 of 8 bits. One instruction multiplies and adds 4 pairs of 32-bit floats (`FMLA`), 16 pairs of 8-bit integers (`SDOT`) or 32 pairs (`SMMLA`).

## Decision

### 1. An explicit choice for a loaded model

`BertModel` gains a method that converts the fixed matrices of a loaded model to 8 bits and returns an error if a weight is not finite. `lattice-embed` and the cross-encoder offer the same choice when they load a model. Nothing selects it by default: no cargo feature, no environment variable and no detection of the machine. It changes the numbers a caller stores, so a caller has to ask for it.

The conversion happens in memory at load. No new file format is added.

The work goes in two steps. The first converts the two feed-forward matrices, two thirds of the multiplications. The second converts the fused query, key and value matrix and the attention output. The second is built only if the first does not meet the speed limits.

Everything else stays in 32-bit floats: the embedding tables, the product of queries and keys, softmax, the product with the values, GELU, the layer norms, pooling, normalization and the output head of a cross-encoder. A LoRA hook adds its 32-bit contribution after the product, as it does today.

### 2. Arithmetic with one result on every CPU

For a product `c = a * W^T` with rows of length k:

1. **Weights.** Each output row j of W has one scale, `s_w[j] = max|W[j]| / 127`, and its values are rounded to integers from -127 to 127. `quantize_named_matrix` in `lattice-weights` does this already.
2. **Inputs.** Each input row has one scale as well, computed when the product runs: `s_a = max|a| / 127`, `q = round(a * (127 / max|a|))`, with ties to even and a limit of 127 on both sides. No calibration data is needed.
3. **Sums.** The products of a row are added in 32-bit integers. The sum is exact. Matrices with more than 133,144 columns could overflow it and are refused.
4. **Output.** `c[j] = float(sum) * (s_a * s_w[j])`, and the bias is added in 32-bit floats as before.
5. **Special rows.** A row whose largest magnitude is below 2^-120 counts as zero. A row with an infinity or a NaN gives NaN in every output.

The order of the integer additions does not matter, and every float operation is a single rounded step in a fixed order. A scalar loop, `SDOT` and `SMMLA` therefore give the same bits. This has two uses. A kernel is tested for equality with the scalar loop, not for closeness. And the loss of accuracy measured on one machine is the loss of the projections on every machine.

### 3. One stored copy

The converted matrix is stored once, packed for the instructions found at load. The 32-bit matrix stays in the mapped checkpoint and is not read again, so the system can drop its pages. For BGE-small the two feed-forward matrices of all layers shrink from 56,623,104 to 14,247,936 bytes. The fused query, key and value matrices are an owned copy of 21,233,664 bytes today; the second step replaces them.

### 4. Kernels

There are three: the scalar loop as the reference, one for `SMMLA` (feature `i8mm`) and one for `SDOT` (feature `dotprod`), which smaller boards without `i8mm` have. They run on the calling thread. Threads come from scoring documents in parallel, as in ADR-099.

The choice is offered on aarch64 with one of the two features. Elsewhere the method returns an error that names what is missing. The scalar loop is there for tests and is not a fallback. x86_64 has its own instructions for this and gets its own measurement if it is wanted.

### 5. 8-bit vectors are a space of their own

ADR-104 puts the precision of the producer into the identity of an embedding space. A converted model reports `precision` as `q8-ffn-dynamic-v1`, or `q8-projections-dynamic-v1` after the second step. The identity of a 32-bit model does not change by a byte. Vectors of the two kinds are never compared, cached or stored together as if they were one, and an index built with 32-bit vectors has to be built again.

The tests below also report queries in 8 bits against passages in 32. That number decides nothing here. If it is good, a later record may allow the mix.

### 6. Limits for quality

Two lines of ADR-099 cannot hold for 8-bit arithmetic: scores within 1e-5 of the NEON kernels, and an unchanged order of passages. For this path only, they are replaced by retrieval quality on labelled data, compared with the 32-bit path on the same texts:

| Task                    | Models                              | Data                                             | Limit                                                                |
| ----------------------- | ----------------------------------- | ------------------------------------------------ | -------------------------------------------------------------------- |
| Embedding, exact search | BGE-small-en-v1.5, all-MiniLM-L6-v2 | ArguAna; CQADupStack `android`                   | nDCG@10 falls by at most 0.005 and Recall@10 by at most 0.01 in each |
| Re-ranking the first 50 | ms-marco-MiniLM-L-6-v2              | CQADupStack `android`, candidates from BGE-small | nDCG@10 falls by at most 0.005                                       |

Queries and passages are both embedded in 8 bits. The mean difference decides. Its 95% interval from resampled queries is reported next to it, with the share of queries whose first ten results change. If the mean meets the limit and the lower end of the interval does not, the result still passes, and the sentence that states the result also states the interval.

The data come from two archives of the BEIR collection, with the checksums it publishes: `arguana.zip` (MD5 `8ad3e3c2a5867cdced806d6503f29b99`) and `cqadupstack.zip` (MD5 `4e41456d7df8ee7760a7f866133bda78`), from which only the forum `android` is used. An archive with another checksum is not used. ArguAna has 8,674 passages and 1,406 queries, which are long. The forum has 22,998 passages and 699 queries, which are short questions. Five judgments of ArguAna name a passage that the archive does not have. Their queries stay in the mean and count as not found on both paths.

The archives are downloaded for this test only. They carry licenses of their own, so they are not stored in this repository and not passed on.

A published 8-bit conversion of BGE-small lost 0.003: its model card reports 0.5138 against 0.5168 on the MTEB retrieval tasks. It uses fixed input scales, so this is a guide for the limit and not a prediction.

## Steps and acceptance

Each step is a separate change. A limit is not moved after it has been measured.

1. **Kernels.** The three kernels give equal bits for all row counts from 1 to 17, all remainders of the tile in both other sides, and the shapes of the two models. Rounding moves a value by at most half a step, so an output for the input row a and the weight row w differs from the exact product by at most the sum over all columns k of `|a[k]| * s_w / 2 + (|w[k]| + s_w / 2) * s_a / 2`. The tests allow one part in 10,000 more for the float operations. Deliberate faults in the rounding, the packing, the remainders and the special rows must each make a test fail.
2. **Quality of the feed-forward step.** The table above. If it fails, one change is allowed: the input of the second feed-forward matrix, which comes out of GELU and is never below -0.17, is stored in unsigned 8 bits with an offset. If the table fails again, this record is closed as failed and nothing of it is offered.
3. **Speed of the feed-forward step.** The three limits of ADR-099, on the target machine, a Linux arm64 guest on an Apple M5 Pro Mac, in alternating runs against the 32-bit path of the same commit.
4. **Attention matrices.** Only if step 3 misses a limit. The quality table again, compared with the 32-bit path and not with step 2, and then the speed limits again.
5. **Service and identity.** The choice in `lattice-embed` and the cross-encoder. The identity of a converted model differs from the 32-bit one, and the identity of a 32-bit model is the same as before the change.

If the speed limits are still missed after step 4, the time outside the four products is measured next, before any further change of precision.

### Result of step 2

The feed-forward step meets every limit, for the mean and for the lower end of the interval. The one change that step 2 allows was not used. Measured on 2026-12-30 on an Apple M6 with `crates/models/bert/examples/retrieval_quality.rs`. Each cell gives the 32-bit value, the change and its 95% interval. The last column is the share of queries whose first ten results change.

| Model                              | Data      | nDCG@10                               | Recall@10                            | Changed |
| ---------------------------------- | --------- | ------------------------------------- | ------------------------------------ | ------- |
| BGE-small-en-v1.5                  | ArguAna   | 0.6059, -0.0022 (-0.0047 to +0.0004)  | 0.8599, -0.0021 (-0.0071 to +0.0021) | 76%     |
| BGE-small-en-v1.5                  | `android` | 0.4767, +0.0013 (-0.0015 to +0.0042)  | 0.6075, -0.0010 (-0.0052 to +0.0032) | 87%     |
| all-MiniLM-L6-v2                   | ArguAna   | 0.5040, +0.0006 (-0.0026 to +0.0039)  | 0.7902, 0.0000 (-0.0071 to +0.0071)  | 77%     |
| all-MiniLM-L6-v2                   | `android` | 0.5381, +0.0009 (-0.0016 to +0.0032)  | 0.6647, +0.0004 (-0.0036 to +0.0036) | 85%     |
| ms-marco-MiniLM-L-6-v2, re-ranking | `android` | 0.4675, +0.00005 (-0.0017 to +0.0020) | not a limit                          | 52%     |

The two embedding models were run again on ArguAna to see how far one run can be trusted. Every input value of the two products was moved by at most one last digit, with four seeds. The table gives the mean change over these four runs and the run above, and the range.

| Model             | nDCG@10                      | Recall@10                    |
| ----------------- | ---------------------------- | ---------------------------- |
| BGE-small-en-v1.5 | -0.0017 (-0.0033 to -0.0004) | -0.0006 (-0.0021 to +0.0007) |
| all-MiniLM-L6-v2  | -0.0008 (-0.0021 to +0.0006) | +0.0001 (-0.0014 to +0.0021) |

The measured change of both models is within the limits in every run. The intervals are wider: in three of the eight new runs the lower end of the nDCG@10 interval is past 0.005, at worst 0.0064.

### multilingual-e5-small stays in 32 bits

multilingual-e5-small is not converted to 8 bits. This rests on ArguAna only: one set, in English, whose queries are long passages, with four seeds per form at most. It says nothing about Chinese or about search across languages.

The model was first measured next to the three above, for information. On `android` it did not lose: nDCG@10 changed by +0.0044 (+0.0012 to +0.0080) and Recall@10 by +0.0053 (-0.0018 to +0.0129). On ArguAna nDCG@10 fell by 0.0049 (-0.0085 to -0.0012) and Recall@10 by 0.0093 (-0.0164 to -0.0021), just inside the limits. It was then repeated with moved inputs in the same way. The change of nDCG@10 differs by up to 0.0021 between the five runs, so one run this close to a limit decides nothing.

Each line below was set before its measurement.

| Question                                               | Line                                                                   | Result                                                                             | Met |
| ------------------------------------------------------ | ---------------------------------------------------------------------- | ---------------------------------------------------------------------------------- | --- |
| Does the present form meet the limits of step 2?       | nDCG@10 falls by at most 0.005, Recall@10 by at most 0.01              | Mean of five runs: 0.0060 (0.0049 to 0.0070) and 0.0093 (0.0071 to 0.0114)         | no  |
| Does an unsigned input of the second product help?     | Mean nDCG@10 over four seeds better by at least 0.0015                 | It falls by 0.0072, against 0.0057 with signed input, both emulated                | no  |
| Do its close scores explain the loss?                  | Ratio of error to spread above both other models, error not above them | Ratio 0.087 with the smallest error, against 0.048 for BGE-small, 0.045 for MiniLM | yes |
| Does it help to keep the four worst layers in 32 bits? | Ratio at most that of BGE-small, 0.0475                                | 0.0604, and 0.0600 to 0.0613 with moved inputs                                     | no  |

The first line was measured with the 8-bit kernels. The second compares two forms that were both emulated in 32-bit floats, with the same four seeds. With signed input the emulation falls by 0.0057 on average, and the kernels by 0.0063 over their four runs with moved inputs. The difference of 0.0006 is below the 0.0015 that was set beforehand as the sign of a shifted emulation.

The ratio is taken over the 50 passages that 32 bits rank first for a query. The error is the root mean square of the change of their scores, without the part that is common to all 50. The spread is the standard deviation of their 32-bit scores. The ratio is formed for each query, and the table gives the root mean square over the queries, so it is not the quotient of the two averages below. The first 400 queries and the first 2,000 passages of ArguAna were used. The ratio is not a ranking result. It orders the three models as their ranking results do, but it does not separate two forms of one model that are close to each other.

The rounding error of this model is the smallest of the three, 0.0009 against 0.0018 and 0.0036. Its scores lie much closer together, with a spread of 0.014 against 0.049 and 0.107, so the same error moves more passages. When only one layer at a time is converted, layers 6 to 9, counted from 0, give 50.2% of the sum of the twelve squared ratios. They are the four worst layers of the table. All runs with moved inputs, the unsigned form, the ratios and the choice of layers used programs that are not in this repository.

The question is opened again if one of these holds:

1. A form meets a limit that was written down before its measurement, on ArguAna and also on one Chinese or cross-language set: MLQA with Chinese questions and passages, English questions and Chinese passages, or Chinese questions and English passages.
2. Another checkpoint of the model takes the place of this one. It is then measured from the start.

This model serves a local memory search that embeds one text at a time. In 32 bits, one call on one thread of an Apple M5 Pro with macOS takes 3.9 ms for a query of 12 tokens and 210 ms for a text of 512 tokens. Its time in 8 bits was not measured. Work on the speed of this model on the CPU goes into the 32-bit path.

### What is known about speed

Nothing that counts for Linux. On one thread of an Apple M6, a prototype of the 8-bit product took 19% to 24% of the time of the 32-bit gemm product, for six shapes of these encoders. That was the reason to write this record. A number becomes a claim only after step 3, on the target machine, and only for that machine.

## Alternatives considered

- **16-bit floats.** `FMLA` on 16-bit floats does twice the work of 32-bit floats per instruction, and the loss of accuracy is negligible. It is the next candidate if 8 bits fail on quality. It needs the `fp16` feature.
- **BF16.** On paper `BFMMLA` multiplies 16 pairs per instruction, four times as many as `FMLA`. On an Apple M6 it finishes so few instructions per second that it reaches half the rate of 32-bit `FMLA`. `BFDOT` is no faster there.
- **Fixed input scales.** They save one pass over each input row but need calibration texts, and a text unlike them is clipped without a sign.
- **4-bit weights.** They would halve the memory again, but these models are small, each weight would need decoding before it is used, and more accuracy would be lost.
- **One scale per input matrix instead of per row.** Simpler by a few lines, but the result of one text would depend on the other texts in its batch.
- **The existing `matmul_bt_q8`.** It serves the Qwen3.5 decoder. Its inputs stay 32-bit floats and every weight is turned back into a float, so it saves memory and no arithmetic. It does share its storage format, `Q8Matrix`, with this record.
- **Choosing 8 bits automatically on a slow machine.** The same call would then produce different vectors on different machines.

## Consequences

- A caller gets a faster path at a measured cost in quality, and pays for it by building the index again.
- The product kernels have two families to maintain, 32 bits and 8 bits. The scalar loop defines what the second one means.
- Quality has to be measured again for any model that is not in the table. The method documents which models have been measured.
- The limits are estimates. If one cannot be met, the step is reported as failed.

## References

- ADR-099: 32-bit products, threads and the speed limits on Linux.
- ADR-104: identity of an embedding space.
- BEIR, the source of the data sets and their sizes: <https://arxiv.org/abs/2104.08663>
- Model card of an 8-bit BGE-small: <https://huggingface.co/Intel/bge-small-en-v1.5-rag-int8-static>
