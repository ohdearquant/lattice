---
adr: KRN0001
appendix: 01
kind: evidence
date: 2026-07-19
copied_from: <https://github.com/ohdearquant/lattice/pull/1062> and <https://github.com/ohdearquant/lattice/issues/1063>
---

# A loop that the compiler gave up

## Question

Making a vector of 1,024 numbers into whole numbers of one byte had become 48 percent slower within a month. The source
of that function was the same, byte for byte. What had changed?

## Change

The first step of the function finds the smallest and the largest number and leaves out those that are not finite. It
was a plain loop with a condition in it. Two repairs were tried: the same loop without a branch, and a loop written with
NEON instructions.

## Method

Apple silicon, a quiet machine, 100 samples for each row. The time covers one search over 1,000 stored vectors that
makes the question into whole numbers again for each of them. The compiled programs were taken apart and their
instructions counted.

## Numbers

| program                           |     time |      against June | instructions for minimum and maximum |
| --------------------------------- | -------: | ----------------: | -----------------------------------: |
| June 2026                         | 755.6 µs |                   |                                   51 |
| July 2026, the same source        | 1,116 µs | 47.6 percent more |                                    3 |
| July 2026, with NEON instructions | 715.7 µs |  5.3 percent less |                          not counted |

The loop without a branch did not become vector instructions either.

A second row, which makes the question into whole numbers only once, was 8.6 percent slower than in June and stayed 8.2
percent slower. That had another reason: the function had begun to return an error for vectors that do not fit.

## Outcome

The loop is written with the instructions of the processor (D4). Nine days later the loops beside it followed, for one
byte, for four bits and for one bit, with NEON and with AVX2.

## Cause

A change in another module had moved functions between the units in which the compiler works. In its new unit the loop
stayed plain. Nothing reports this. The result is right and only the time is different.

## Not measured

The loops that followed later were changed without a comparison of their speed that is kept here. On x86-64 nobody had
looked before: the benchmarks ran on Apple silicon only.

## When to try again

A plain loop can be trusted again when the compiler offers a way to demand vector instructions and to fail without them.
