---
adr: GEN0001
appendix: 03
kind: evidence
date: 2026-04-26
copied_from: comments in crates/models/qwen35/src/forward/metal_qwen35/inner/sampling.rs, lines 32 to 68 at commit eaa01184f6104e77a6e040e545eb1633e1e4cd43
---

# Choosing the best scores on the GPU

## Question

The scores of a token are computed on the GPU. Is it faster to pick the best ones there than to let the CPU read
the whole row?

## Change

Two kernels: one for the best score, and one for the best k scores, either a bitonic sort or a selection of up to 64
scores.

## Method

Apple M2 Max, a row of 248,320 scores. The comments name neither the command nor the number of runs, and the raw
log is not in the repository.

## Numbers

| scores kept | CPU           | GPU           | GPU / CPU  |
| ----------- | ------------- | ------------- | ---------- |
| 1           | 89 us         | 240 us        | 2.70       |
| more than 1 | 314 to 366 us | 811 to 940 us | 2.5 to 3.0 |

## Outcome

Slower. The CPU reads the row by default, and the GPU routes stay behind switches (D12).

## Cause

Not recorded.

## Not measured

The two routes that came later. One finds the best scores while the output layer is still being computed, the
other picks 50 in two steps without sorting. This page has no numbers for either.

## When to try again

On a newer GPU, with the two later routes, against today's CPU code. The bar has moved: on an M5 Pro the complete
sampling step with top-k 50 takes 0.055 ms on a made-up row of the same vocabulary
([appendix 10](10-benches.csv), `sampling_pipeline/default_k50_topp0.9`).
