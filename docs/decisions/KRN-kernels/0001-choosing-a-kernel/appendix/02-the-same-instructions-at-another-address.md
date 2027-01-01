---
adr: KRN0001
appendix: 02
kind: evidence
date: 2026-10-30
copied_from: the raw logs of the runs, <https://github.com/ohdearquant/lattice/pull/2360> and <https://github.com/ohdearquant/lattice/pull/2421>
---

# The same instructions at another address

## Question

The vector kernels moved into a crate of their own. The kernels for whole numbers in the products moved too. Does a move
alone change their speed?

## Change

Files moved. The bodies of the kernels stayed equal byte for byte.

## Method

Three comparisons, each in the order old, new, new, old.

1. The move of the vector kernels, on an AMD Ryzen 7 PRO 8700GE, 74 rows. The old program was also compared with itself.
2. The release before the move against the release after it, on another x86-64 machine. First as the compiler builds it,
   then with every loop aligned to 64 bytes in both programs.
3. The move of the kernels for whole numbers, on Apple silicon.

The expectation was written down before: no row moves. For the second comparison the rule was that a row counts as
slower if its whole interval lies above 5 percent.

The programs were taken apart, and the instructions of each kernel were compared with the addresses left out. As a
check, two different kernels were compared the same way, and that showed a difference.

## Numbers

First comparison: 11 of 74 rows moved, in both directions. The largest:

| row                                                    |              new against old |           old against itself |
| ------------------------------------------------------ | ---------------------------: | ---------------------------: |
| product of two vectors, 384 numbers                    | +24.7 percent (21.0 to 28.4) | +25.5 percent (−3.0 to 62.4) |
| product of two vectors, 1,024 numbers                  |   +9.4 percent (8.7 to 10.2) |   +3.8 percent (−0.9 to 8.7) |
| distance, 768 numbers                                  | −9.0 percent (−11.4 to −6.6) |  +7.8 percent (−7.7 to 26.0) |
| cosine of two vectors in 32-bit numbers, 1,024 numbers | −9.0 percent (−11.0 to −6.9) |   +1.6 percent (−0.4 to 3.6) |

Of 50 kernels, 47 had the same instructions and 49 stood at another place within a block of 64 bytes. The three that
differed were not among the large movers.

Second comparison, as built: 25 to 48 percent slower in several rows, among them the product of vectors with 768 and
1,024 numbers and the step that brings a vector to length one. With aligned loops no row of the vector kernels was above
the limit. The highest was 10.0 percent, with an interval from 4.7 to 15.6. The row with 48 percent, a mean of 128 rows
brought to length one, was not repeated with aligned loops. Its instructions were equal.

The move alone was also run on that second machine. There no row was slower, and two products of whole numbers were 11
and 14 percent faster.

The same happened in a crate that nobody had touched: six rows of `lattice-transport` were 5.9 to 10.4 percent slower,
and none of them with aligned loops.

Third comparison, Apple silicon: the largest shift of a fast kernel was 0.40 percent, with an interval around zero. One
row had an interval that left zero out, at 0.16 percent.

## Outcome

The moves stayed. The release notes of 0.15 name the effect.

## Cause

The kernels were the same and their places were not. On these x86-64 processors a short loop takes a different time when
it crosses a border of 64 bytes at another point. That the slower rows went away with aligned loops fits this. Which
part of the processor is responsible was not measured.

## Not measured

Whether programs should be built with aligned loops for good. Whether a whole encoding feels any of this.

## When to try again

When a benchmark of a small kernel has to settle a difference below 10 percent on x86-64. It needs aligned loops and
inputs at a fixed address first.
