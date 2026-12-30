---
adr: GEN0002
appendix: 02
kind: evidence
date: 2026-11-10
commit: 24189e20b81f814a87329b3138cebf68d1dd4c51
machine: Mac mini, Metal, registration specifies Apple M6 with 16 GB
command: Q4 matrix probes on the listed base with local kernels, 20 repeats per shape
---

# Can small batches use the matrix hardware better?

## Question

[Two verification rows cost nearly as much as five](01-five-row-verification.md). Would a different
matrix kernel or a larger group of output rows bring five rows under twice the single-row cost?

## Method

Measure each Q4 matrix operation in isolation and take the median of 20 GPU spans. Multiply each
median by its frequency in the Qwen3.5 9B target and sum. The six output-by-input shapes and
multipliers were 8,192 × 4,096 (32), 4,096 × 4,096 (56), 1,024 × 4,096 (16), 12,288 × 4,096
(64), 4,096 × 12,288 (32) and 248,320 × 4,096 (1).

For each alternative, repeat the single-row reference at the end. Discard a run if the two
references differ by more than 5% of the first. Compare five rows with the mean of the two
references. Move numerical checks after the timed work in the last two runs.

## Numbers

The tiled kernel took 317.46 ms for two rows and 322.84 ms for five. The corresponding sums at
64, 65, 128 and 129 rows were 308.25, 573.16, 582.45 and 848.28 ms.

| Alternative                        | First and last single row, ms |  Drift | Five rows, ms |  Multiple |
| ---------------------------------- | ----------------------------- | -----: | ------------: | --------: |
| First matrix run                   | 31.08 and 61.36               | 97.45% |        119.39 | Discarded |
| More warmup                        | 31.32 and 33.96               |  8.42% |         99.88 | Discarded |
| Matrix kernel with checks deferred | 31.67 and 32.53               |  2.70% |         99.88 |     3.111 |
| Row kernel with checks deferred    | 30.64 and 31.74               |  3.60% |        147.93 |     4.743 |

Each retained run agreed on the highest scoring token in all five vocabulary rows. A deliberately
broken row kernel produced a nonfinite result on the 9 × 1,024 × 4,096 case and stopped the check.

A separate probe held the input width at 4,096 and tried row groups of 2, 4, 8, 8, 4 and 2 in
that order. Each cell below averages the two medians for five input rows, in microseconds.

| Output width | Group of 2 | Group of 4 | Group of 8 |
| -----------: | ---------: | ---------: | ---------: |
|        4,096 |     313.56 |     305.42 |     324.46 |
|       12,288 |     943.54 |     912.06 |     986.79 |

## Outcome

Neither stable alternative met the target. A group of four was fastest on the two isolated
shapes. Increasing from two to eight slowed both.

## Cause

The tiled measurements show large steps at tile boundaries. The runs do not separate the costs of
reading weights, doing arithmetic and scheduling work.

## Not measured

The weighted sums exclude attention, state recovery and the rest of a generation call. The group
probe covers two shapes and cannot select an engine default.

## When to try again

Retry when a kernel can reuse a weight read across a few rows without paying for a large tile.
Keep the single-row references and verify every shape after timing.
