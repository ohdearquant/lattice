---
adr: EMB0007
appendix: 02
kind: evidence
date: 2026-12-16
copied_from: <https://github.com/ohdearquant/lattice/pull/3436>
---

# Questions that missed new texts

## Question

May questions go to the new index early when texts are not written to both?

## Change

The early change to the new index now needs three things: double writes are on, the move is running, and the set part of
the old texts is done. Before, the part alone was enough.

## Method

The answer for questions was compared with the answer for writes in every state, and a test was added that fails on the
former code.

## Numbers

None. It is a question of yes or no.

## Outcome

They may not. With double writes off and 80 percent done, questions went to the new index and new texts to the old one.
A text that had just been added could not be found.

## Cause

Two functions answered from the same state and were written apart from each other. Nobody had put both answers beside
each other for the setting that is not the default.

## Not measured

This was found by reading, and no store is known in which it happened.

## When to try again

If questions are ever sent to both indexes, the early change needs no double writes.
