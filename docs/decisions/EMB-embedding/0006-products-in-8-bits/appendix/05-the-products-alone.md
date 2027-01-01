---
adr: EMB0006
appendix: 05
kind: evidence
date: 2026-12-27
copied_from: <https://github.com/ohdearquant/lattice/pull/3927> and the record ADR-127
---

# The products alone

## Question

Is a product in 8 bits so much faster than one in 32 bits that the test of quality is worth its work?

## Change

Two kernels, one for each of the instructions `SMMLA` (feature `i8mm`) and `SDOT` (feature `dotprod`). A short format
with a fraction, BF16, was tried before them.

## Method

One thread of an Apple M6 with macOS, three processes, a program that is not in this repository. The time is compared
with the 32-bit product of the crate `gemm` for the same shape.

## Numbers

| rows, columns, outputs | `i8mm` | `dotprod` |
| ---------------------- | -----: | --------: |
| 40, 384, 384           |  0.206 |     0.290 |
| 40, 384, 1,536         |  0.197 |     0.278 |
| 40, 1,536, 384         |  0.185 |     0.272 |
| 112, 384, 384          |  0.248 |     0.348 |
| 112, 384, 1,536        |  0.236 |     0.334 |
| 112, 1,536, 384        |  0.223 |     0.327 |

BF16: on paper its instruction multiplies four times as many pairs as the 32-bit one. On this processor it reached half
the speed of 32 bits. The record gives this sentence and no table.

## Outcome

8 bits were worth the test. BF16 was dropped.

## Cause

The processor finishes far fewer BF16 instructions in a second than 32-bit ones. For the 8-bit kernels the number of
pairs in an instruction explains the order of the two.

## Not measured

Linux, other processors, and a whole model. [Appendix 04](04-half-the-time-on-linux.md) has a whole model on Linux.

## When to try again

BF16 on a processor that finishes these instructions at the full rate.
