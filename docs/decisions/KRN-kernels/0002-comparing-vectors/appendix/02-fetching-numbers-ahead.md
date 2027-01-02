---
adr: KRN0002
appendix: 02
kind: evidence
date: 2026-05-24
copied_from: the notes of the day it was measured. The output of the benchmark was not kept.
---

# Fetching numbers ahead

## Question

A processor has an instruction that asks for a piece of memory before it is needed. Does it make the product of two
vectors faster?

## Change

The instruction was added to the NEON kernel for full numbers and to the one for eight-bit numbers.

## Method

Apple silicon, the program before and after the change, the short mode of the benchmark. The machine was not quiet. An
unchanged function seemed 15 to 21 percent slower in one of the runs of that day.

## Numbers

| product of   | length of the vectors | against the version without it |
| ------------ | --------------------: | -----------------------------: |
| full numbers |    384, 768 and 1,024 |          5 to 8 percent slower |

For eight-bit numbers the notes give no number of its own for this change. It came together with other changes that made
the product faster.

## Outcome

The instruction was taken out of the product of full numbers, and the loss was gone. It is still in the two kernels for
eight-bit numbers, on Arm and with AVX2.

## Cause

Not proven. The likely one: a row of numbers that follow each other is fetched ahead by the processor without being
asked, so the instruction only takes up time.

## Not measured

Whether the eight-bit kernels gain anything from it. Whether it helps when the vectors lie far apart in a store that
does not fit into the cache, which is the case it was made for.

## When to try again

With a benchmark whose stored vectors do not fit into the cache and are read in the order in which an index visits them.
