---
adr: KRN0002
appendix: 04
kind: evidence
date: 2026-07-28
copied_from: <https://github.com/ohdearquant/lattice/issues/102>, <https://github.com/ohdearquant/lattice/pull/139>, <https://github.com/ohdearquant/lattice/pull/1166>, and for the check of the numbers the notes of 2026-05-24
---

# Work repeated for every comparison

## Question

A comparison of two compressed vectors takes about ten nanoseconds. Why does a search need more than a microsecond for
each stored vector?

## Change

Three pieces of work were found inside the loop over the stored vectors.

1. Both vectors were read once more in full to make sure that −128 does not occur. The compressed numbers became
   private, so nothing outside can write a −128, and the check was left to builds with debug checks.
2. The question was compressed again for each stored vector. New functions take a question that is already compressed.
3. Compressing into four bits was a plain loop. It was written with NEON and AVX2 instructions.

## Method

Apple silicon, vectors of 384 numbers, the benchmark of the crate. For the third change, the same program was also
compared with itself.

## Numbers

| piece of work                       |       time |
| ----------------------------------- | ---------: |
| compress one vector into eight bits | 1,135.1 ns |
| compare two of them                 |  10.459 ns |

| change                                                                    | result                                                                                     |
| ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| 1, one comparison with eight bits                                         | 29 times as fast                                                                           |
| 2, a search with eight bits                                               | 1,444 to 2,246 ns for each stored vector before, then 1.0 to 1.1 times the bare comparison |
| 2, a search with four bits                                                | 55 to 67 times as fast                                                                     |
| 3, a search with four bits that still compresses each time, 1,000 vectors | 1,623 µs before, 765 µs after                                                              |

The same program compared with itself differed by 0.59 percent in the row of the third change. In other rows it differed
by up to 14.3 percent.

## Outcome

A search compresses its question once (D5), and the range of the numbers is guaranteed and not checked (D6).

## Cause

A single comparison is so short that anything beside it that reads the whole vector costs more than the comparison.

## Not measured

The output of the first measurement was not kept, only its result. On x86-64 none of the three was measured.

## When to try again

If bytes from outside have to be accepted in a search, check them once when they are loaded.
