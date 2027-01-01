---
adr: EMB0005
appendix: 04
kind: evidence
date: 2026-12-12
copied_from: the raw logs of the runs and <https://github.com/ohdearquant/lattice/pull/3252>
---

# One pass with the same bits

## Question

Qwen3-Embedding computes several texts in one pass on the processor, unless the caller asks for a name of the vector
space. Then it computes them one by one. Can that case use one pass as well, and still give each text the bits it has
alone?

## Change

Two forms. The first puts the tokens of all texts into shared products, as the ordinary path does. The second keeps the
texts in one pass but gives each product the rows of one text only.

## Method

An Apple M4, 4 threads, 8 texts at once: one batch of 32 tokens in all, and one of 705 tokens with mixed lengths. Each
form 4 times, in the order A B B A B A A B, and the middle value counts. The rule was written down before: the second
form has to be at least 1.20 times as fast and equal in every bit.

## Numbers

| form                         |                  32 tokens |                 705 tokens | same bits            |
| ---------------------------- | -------------------------: | -------------------------: | -------------------- |
| shared products, first probe |         6.88 times as fast |         1.59 times as fast | in these two batches |
| products of one text         | 406.73 to 341.79 ms, 1.190 | 847.53 to 810.79 ms, 1.045 | always               |

## Outcome

The first form was not taken, because its bits are equal by luck and not by rule. The second failed by its own rule:
1.190 is under 1.20, and 1.045 is far under it. Calls that ask for a name still compute one text at a time on the
processor.

## Cause

Almost all the gain of one pass comes from the shared products. They are also what can change the bits, because a
product may round differently when it has another number of rows. So the two wishes exclude each other here.

## Not measured

Other sizes of the model, Linux, and batches with more than 8 texts.

## When to try again

When the product gives a row the same bits whatever rows are beside it. Then the first form is open.
