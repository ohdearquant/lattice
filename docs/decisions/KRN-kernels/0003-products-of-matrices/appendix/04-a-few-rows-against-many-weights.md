---
adr: KRN0003
appendix: 04
kind: evidence
date: 2026-12-21
copied_from: <https://github.com/ohdearquant/lattice/pull/3484>, <https://github.com/ohdearquant/lattice/pull/3493> and <https://github.com/ohdearquant/lattice/pull/3559>
---

# A few rows against many weights

## Question

On macOS a product of two rows took almost four times as long as one of a single row, and as long as one of 16. Can
products of a few rows be made faster?

## Change

Three steps:

1. The weights are kept in the order that Accelerate reads faster, where a model has a copy of its own anyway.
2. Products of 2 to 8 rows against a large matrix run as one dot product for each result, shared out over the pool.
3. A matrix of 64 rows or fewer stays with Accelerate, because it would be one single task.

## Method

Step 1: an Apple M4, a quiet machine, old and new in the order old, new, new, old, with a made-up encoder of width 384.

Step 2: the four products of a layer of Qwen3-Embedding-0.6B, on two computers with Apple silicon. The first was not
quiet. The second was idle for at least 89 percent before and after, and nobody looked in between. Both programs took
turns, and each number is the sum of the four medians of one run. More than one pair was run on each computer. The table
shows the first pair of the first computer, and the second old run with the first new one of the second.

## Numbers

Step 1, time of the attention part alone and of a whole pass:

| tokens | attention | whole pass |
| -----: | --------: | ---------: |
|     16 |   -22.7 % |     -7.8 % |
|     32 |   -14.8 % |     -1.3 % |
|     64 |   -11.0 % |     -2.4 % |
|    128 |    -5.6 % |     -1.6 % |

A separate test on another Apple processor read the weights from twelve copies, as a real model does. Then the new order
was 38 percent faster at 8 and 16 rows, and **4 to 8 percent slower at 20 to 32 rows**.

Step 2, sum of the four products in microseconds:

| rows | first computer, before | after | second computer, before | after |
| ---: | ---------------------: | ----: | ----------------------: | ----: |
|    1 |                    387 |   389 |                     814 |   817 |
|    2 |                  1,434 |   350 |                   1,700 |   571 |
|    4 |                  1,285 |   682 |                   1,701 |   896 |
|    8 |                  1,291 | 1,119 |                   1,710 | 1,489 |
|   16 |                  1,273 | 1,281 |                   1,676 | 1,659 |

The rows with 1 and 16 did not change their way. On smaller matrices, such as those of an encoder of width 384, the dot
products were **1.1 to 5 times slower**.

For step 3 only shapes were timed whose way did not change, and they took the same time. No model here has such a small
matrix.

## Outcome

All three were kept, step 2 with a limit: at least 524,288 weights for each row. At this limit every shape that was
measured is on the faster side, or within 5 percent of it.

Step 2 broke a promise at first. A model with a copy of its weights must give the same bits as one without, and with two
rows 1,438 of 1,536 numbers differed. The copy now uses the original rows wherever the other way would take dot
products.

## Cause

The time of Accelerate hardly grows from 2 rows to 16. The time of the dot products grows with the rows. So they cross,
and the larger the matrix, the later. Why Accelerate does so much better with a single row is not known to us.

## Not measured

Computers with another number of cores. The copies at the shapes where they now use the original rows.

## When to try again

When a new version of macOS changes Accelerate.
