---
adr: KRN0003
appendix: 05
kind: evidence
date: 2026-12-20
copied_from: <https://github.com/ohdearquant/lattice/pull/3492>, <https://github.com/ohdearquant/lattice/pull/3115> and <https://github.com/ohdearquant/lattice/pull/3726>
---

# Weights in 16 bits

## Question

A model with weights in 16 bits needs half the memory. Its products for one row took twice as long as with 32 bits. Why,
and up to how many rows can that be avoided?

## Change

Before, each call widened the whole matrix, part by part, into a buffer and then multiplied. Now a product of up to 12
rows widens each weight in the register where it is used.

For the format `F16`, where a table or an instruction is needed to widen a number, the buffer was filled one number at a
time in software. It is now filled with the instruction of the processor.

## Method

`BF16`: the four products of a layer of Qwen3-Embedding-0.6B on two computers with Apple silicon, the same as
in [appendix 04](04-a-few-rows-against-many-weights.md). The first one was busy. The table shows the same pairs of runs
as there.

`F16`: an Apple M4 and Qwen3.5-0.8B, the median of five runs.

## Numbers

`BF16`, sum of the four products in microseconds:

| rows | first computer, before | after | second computer, before | after |
| ---: | ---------------------: | ----: | ----------------------: | ----: |
|    1 |                    903 |   278 |                   1,202 |   351 |
|    2 |                  1,913 |   420 |                   2,291 |   550 |
|    4 |                  1,938 |   641 |                   2,302 |   859 |
|    8 |                  1,924 | 1,146 |                   2,304 | 1,458 |
|   12 |                  1,922 | 1,639 |                   2,397 | 2,122 |
|   16 |                  1,931 | 1,931 |                   2,304 | 2,467 |

With 16 rows the new way would have taken 2,010 microseconds on the first computer, more than the old one. So it ends at
12.

The row with 16 runs the same code before and after. Its 7 percent on the second computer came from the product that was
timed just before it. Timed first, it took 2,289 and 2,290.

With 12 rows the gain on the second computer depended in the same way on what ran before: between 5 and 12 percent. On
the first it was 15 percent.

`F16`, reading a text of 49 tokens for its vector took 2,320 and 2,325 milliseconds in place of 20,987 and 20,994. A
part of that came from leaving out results that nobody read, and the two were not measured apart.

## Outcome

A product with `BF16` and up to 12 rows needs no buffer, and for one row its 16 bits are now as fast as 32 or a little
faster.

## Cause

For one row the old way read every weight, wrote it in 32 bits and read it again. With many rows the widened part is
used many times, and then the buffer is the better way.

## Not measured

A whole model whose weights come from slow memory, where reading half as many bytes should count for more. x86-64. The
limit of 12 was chosen on the first computer.

For `BF16` on macOS, more than 12 rows and matrices with more than 1,024 rows, a later change writes the result of each
part to its place without a copy. It was measured as not slower, and no gain was claimed.

## When to try again

When the product for many rows gets faster, which moves the limit down.
