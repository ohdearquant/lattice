---
adr: EMB0005
appendix: 01
kind: evidence
date: 2026-07-05
copied_from: <https://github.com/ohdearquant/lattice/pull/672> and the comment of `multi_head_attention_batched` in `crates/compute/src/attention/standard.rs`
---

# Threads around the products

## Question

The texts of a batch do not depend on each other in attention. Is the batch faster if several threads compute them at
the same time?

## Change

The loop over the texts in attention became a parallel loop over the Rayon pool.

## Method

Apple silicon, all-MiniLM-L6-v2, 64 texts in a batch, the benchmark of the crate. The machine had other work at the same
time.

## Numbers

| loop over the texts | texts per second |
| ------------------- | ---------------: |
| on several threads  |       870 to 900 |
| one after the other |   1,225 to 1,370 |

## Outcome

It failed. The parallel loop was about a third slower. It was taken out, and the loop stays serial (D2).

## Cause

On macOS each product goes to the Accelerate library, which already spreads it over several cores, small ones too. The
loop put a second set of threads on top of the first. More threads than cores then wait for each other. That is the
reading of the result. The threads were not traced.

## Not measured

Linux, where products do not go to Accelerate and small ones run on one core. There the loop could help. In a profile of
eight cores on x86-64, attention took 24 to 25 percent of the time of a large batch with `bge-small-en-v1.5`
([appendix 03](03-one-core-and-eight.md)). That is the most such a loop could save.

## When to try again

On a platform without Accelerate, with a measurement of the whole encoding.
