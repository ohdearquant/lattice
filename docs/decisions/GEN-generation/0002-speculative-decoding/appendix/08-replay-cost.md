---
adr: GEN0002
appendix: 08
kind: evidence
date: 2026-12-29
commit: arithmetic based on the recorded Qwen3.5 0.8B layout
machine: No device measurement
command: Arithmetic only
---

# What replay might cost, by calculation

## Question

This is a calculation. How much space would a base checkpoint and per-row factors occupy, and
how much work could replay add after a rejection?

## Method

Count f32 values in 18 recurrent layers. A base checkpoint stores 16 matrices of 128 × 128 and
three rows of width 6,144 per layer. The proposed row record has two vectors of width 2,048,
16 scalars and a vector of width 6,144 per layer. A hidden row of width 1,024 is separate.

Use the six blocks from [the serial summary](04-skip-a-rejected-row.md). Call the ordinary
duration A and the improved serial duration C. Estimate the price of a target step as S = A / 95.
The serial path took 96 target steps over 60 rounds. If all costs outside those steps stay fixed,
replacing them can break even only if their replacement costs at most 96 × S − (C − A) in all.
Divide by 60 × S to express the allowance per round in units of one ordinary step. Then charge
one full replay step on each of 24 rejections.

## Numbers

| Storage                    |      Bytes |
| -------------------------- | ---------: |
| Base checkpoint            | 20,201,472 |
| Factors per additional row |    738,432 |
| One extra hidden row       |      4,096 |

The median allowance for the replacement was 1.203 target steps per round. Reserving 24 / 60
for replay leaves 0.803 steps for target verification and any new overhead.

For three independent requests with acceptance probability 3/5 apiece, fixing only the rejected
requests replays 3 × (1 − 3/5) = 1.2 rows on average. Replaying every request whenever any
request rejects costs 3 × (1 − (3/5)³) = 2.352 rows.

## Outcome

A row record still requires the base checkpoint. Keep recovery local to a request unless a
measurement justifies replaying all of them together.

## Cause

Algebra alone cannot certify exact replay. Let e = 2⁻²³. Rounding (1 + e)(1 − e) − 1 once in
f32 gives −2⁻⁴⁶. Rounding the product first and then subtracting one gives zero.

## Not measured

There is no allocation trace, execution time or evidence that different requests reject
independently. The step proxy includes shared call costs and the example says nothing about the
frequency of rounding differences in a model.

## When to try again

Before using a smaller record, compare the restored state and next scores to a full checkpoint.
Measure actual live bytes and time on a mixed run with different accepted prefixes.
