---
adr: KRN0004
appendix: 05
kind: evidence
date: 2026-12-31
copied_from: <https://github.com/ohdearquant/lattice/issues/739>, <https://github.com/ohdearquant/lattice/issues/740>, <https://github.com/ohdearquant/lattice/pull/785>, <https://github.com/ohdearquant/lattice/pull/794>, <https://github.com/ohdearquant/lattice/pull/795>, <https://github.com/ohdearquant/lattice/issues/850> and <https://github.com/ohdearquant/lattice/issues/4156>
---

# Rows that hid a bad number

## Question

What happens in each of our kernels if one score of a row is a NaN? And what does it cost to find out?

## Change

One rule for all kernels: such a row becomes all zeros. Before, each kernel had its own behavior.

## Method

Rows with a NaN at different places were given to every kernel. The time of the softmax was measured for rows of 128 and
512 scores on arm64.

## Numbers

**What the kernels did before.**

| where                                             | what came out                                                       |
| ------------------------------------------------- | ------------------------------------------------------------------- |
| softmax of attention, row `[x, NaN]`              | about `[1.0, 0.0]`, a clean and wrong row                           |
| other paths, which divide by the sum as it is     | the whole row divided by NaN                                        |
| the sum is made at least a tiny number first      | the sum lost its NaN, and the values that were added up kept theirs |
| scaling by a reciprocal set to zero, eight places | the NaN stayed, because NaN times zero is NaN                       |

An old test had written down the first of these as correct.

**What the check cost.** The first version for NEON kept a second register for it.

| version                                                            |    128 scores |    512 scores |
| ------------------------------------------------------------------ | ------------: | ------------: |
| a register that remembers the NaN                                  | +22.5 percent | +20.9 percent |
| the maximum that passes a NaN on, against the version above, run 1 |  −5.3 percent |  +4.7 percent |
| the same, run 2                                                    | −10.0 percent |  −6.3 percent |

**What is still open.** On 2026-12-31 a NaN was given to the product with the older 8-bit form of weights. It came out
as 15.5. The 32-bit product gives NaN for the same input. An infinity came out as NaN, and as an infinity in 32 bits.

## Outcome

On arm64 the kernel takes the maximum that passes a NaN on. AVX2 has no such maximum and keeps its register. Kernels on
the graphics processor test the sum.

## Cause

Most functions for a maximum return the other value if one is a NaN. So the kernel never saw it. In the 8-bit product,
the largest value of the row is found in this way too, and the NaN itself is then rounded to a whole number.

## Not measured

The second version for NEON was not compared directly with the program without any check. Two runs disagree about the
row with 512 scores, so its gain is not certain. The cost on x86-64 was not measured.

## When to try again

A test that puts the NaN alone into a row does not find every error. Put it beside good numbers, at the start, in the
middle and in the part that does not fill a register.
