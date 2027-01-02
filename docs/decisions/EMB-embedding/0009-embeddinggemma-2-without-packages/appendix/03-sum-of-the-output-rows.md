---
adr: EMB0009
appendix: 03
kind: experiment
date: 2027-01-01
copied_from: null
---

# The sum of the output rows

## Question

How much of the distance to the exact vector comes from adding the output rows in 32 bits?

## Change

The layers stay as they are. Their output rows are added once in 32 bits, as before, and once in 64 bits with one
rounding of each sum to 32 bits at the end. The two vectors of length one are then compared number by number.

## Method

Each text is cut to 33, 100, 512, 1,024 and 2,048 pieces: 7 files of this repository, 10 streams of random pieces and 9
texts that repeat one piece. That makes 130 pairs of vectors on the processor of an Apple M6. The same texts also ran
through the Metal layers, with the sums in 64 bits.

## Numbers

The largest absolute difference of one number between the two ways:

| pieces | files  | random pieces | one piece repeated |
| -----: | ------ | ------------- | ------------------ |
|     33 | 6.0e-8 | 4.5e-8        | 8.9e-8             |
|    100 | 8.9e-8 | 1.2e-7        | 3.6e-7             |
|    512 | 1.6e-7 | 1.8e-7        | **2.5e-6**         |
|  1,024 | 3.3e-7 | 2.1e-7        | **5.6e-6**         |
|  2,048 | 3.3e-7 | 4.8e-7        | **9.3e-6**         |

With the sums in 64 bits the processor and the Metal layers gave the same bits for all 130 texts.

Time of this step alone in milliseconds, on one core of the same machine, for rows of 512 numbers. Median of at least 172
calls, the two ways by turns:

| pieces | 32 bits | 64 bits |
| -----: | ------: | ------: |
|     12 |  0.0003 |  0.0005 |
|    512 |   0.014 |   0.022 |
|  2,048 |   0.055 |   0.090 |

## Outcome

The rows are added in 64 bits. In 32 bits this last step alone moves a text that repeats one piece by more than the
limit of D3, which is 2e-6.

## Cause

Equal rows add equal numbers, so every step of the sum rounds in the same direction. In ordinary text the errors mostly
cancel.

## Not measured

- The distance of either way to the reference for these texts.
- Other processors. The step is the same scalar code on all of them.

## When to try again

With another way to end the vector than the mean.
