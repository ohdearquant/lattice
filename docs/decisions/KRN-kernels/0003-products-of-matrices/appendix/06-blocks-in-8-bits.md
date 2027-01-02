---
adr: KRN0003
appendix: 06
kind: evidence
date: 2026-11-04
copied_from: the raw log of the run, <https://github.com/ohdearquant/lattice/issues/2501> and <https://github.com/ohdearquant/lattice/pull/2661>
---

# Blocks in 8 bits

## Question

The format `Q8_0` keeps a scale for every 32 weights. Only Arm had a kernel for it. On x86-64 the plain loop ran. Can
the product for two compressed vectors, which exists for AVX2, be used here?

## Change

No. That product works on 128 numbers at a time, and here the scale changes after 32. Called for each block it would
only run its slow end. So a kernel for these blocks was written for AVX2.

The sums inside a block are whole numbers and exact. The steps with the scales are done in the same order as in the
plain loop, so both give the same bits. If a result is NaN, only that is the same, and not which NaN.

## Method

An AMD Ryzen 7 PRO 8700GE with Linux, a quiet machine. Order: old, new, new, old. Written down before: at least 5
percent faster in the step with 128 tokens before it, with bounds that exclude zero, and none of the other steps slower
by more than 2 percent.

## Numbers

| what                                                   |         change | bounds           |
| ------------------------------------------------------ | -------------: | ---------------- |
| a step of a made-up model with two layers, first token |        -40.2 % | -40.5 to -40.0   |
| the same with 128 tokens before it                     |        -38.2 % | -38.6 to -37.8   |
| the same with 2,048 tokens before it                   |        -21.1 % | -21.3 to -20.9   |
| a product of 2,048 and 2,048                           |        -48.1 % | -48.4 to -47.9   |
| a product of 2,048 and 256                             |        -45.5 % | -46.3 to -44.6   |
| a product of 8,192 and 2,048                           |        -42.7 % | -43.1 to -42.3   |
| a product of 2,048 and 8,192                           |        -29.4 % | -30.4 to -28.3   |
| the plain loop, which did not change, four shapes      | -0.2 to +0.2 % | all include zero |

## Outcome

The kernel went in.

## Cause

AVX2 multiplies 16 pairs of whole numbers in one instruction. With more tokens before it, a step spends more of its time
in attention, which did not change.

## Not measured

A real model. Newer instructions for 8 bits on x86-64. The kernel for Arm was not touched.

## When to try again

With the newer instructions, on a processor that has them.
