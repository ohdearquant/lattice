---
adr: KRN0003
appendix: 03
kind: evidence
date: 2026-10-04
copied_from: <https://github.com/ohdearquant/lattice/pull/1805>
---

# Rows that do not fill a tile

## Question

The tile for AVX2 takes four rows at once. What happens with one, two or three?

## Change

They ran in a plain loop, and nobody had noticed. A language model brings one row for each word it writes, so on x86-64
every one of its large products took that way. The tile now gets full groups of four, and the other rows go to the
direct kernel, which was there already for small products.

## Method

An x86-64 machine with AVX-512 and Linux, one thread. Order: old, new, new, old. Once with the weights in the cache, the
best of 7, and once after writing 256 MiB of other data, the median of 7.

## Numbers

How many times as fast the product became:

|                         rows | numbers in a row, columns | in the cache | not in the cache |
| ---------------------------: | ------------------------- | -----------: | ---------------: |
|                            1 | 1,024 and 3,584           |         7.48 |             4.24 |
|                            1 | 3,584 and 1,024           |         8.79 |             4.24 |
|                            1 | 1,024 and 32,768          |         6.56 |             5.97 |
|                            2 | 1,024 and 3,584           |         7.40 |             4.46 |
|                            2 | 3,584 and 1,024           |         7.07 |             4.09 |
|                            3 | 1,024 and 3,584           |         8.01 |             4.55 |
|                            3 | 3,584 and 1,024           |         6.71 |             4.72 |
|                            5 | 1,024 and 3,584           |         2.23 |             1.95 |
|                            5 | 3,584 and 1,024           |         2.30 |             2.00 |
| 4, 8 and 16, nothing changed | both                      | 0.93 to 0.96 |     0.94 to 0.99 |

## Outcome

The rest of a product goes to the direct kernel (D5).

## Cause

The tile had vector instructions only for a full tile. The one for NEON had them for its edges too, so arm64 was not
affected.

The tests compared values. A plain loop gives correct values, so they passed.

## Not measured

The effect on a whole model. At 16 rows, 1,024 numbers in a row and 3,584 columns, the direct kernel was 1.42 times as
fast as the tile. That was before the tile got its new blocks ([appendix 02](02-more-sums-than-registers.md)), and it
was not followed up.

## When to try again

When a tile changes its size.
