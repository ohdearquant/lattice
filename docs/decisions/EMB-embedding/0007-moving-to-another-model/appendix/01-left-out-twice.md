---
adr: EMB0007
appendix: 01
kind: evidence
date: 2026-06-23
copied_from: <https://github.com/ohdearquant/lattice/issues/253> and <https://github.com/ohdearquant/lattice/pull/254>
---

# Left out twice

## Question

Does the count of a move hold when a text is reported as left out more than once?

## Change

The report of a text that is left out is refused when the texts done and those left out together already reach the
total. The size of the next batch takes those left out into account.

## Method

The code was read from its two callers, and a test was written for each case.

## Numbers

A move of 10 texts with 3 left out now asks for a next batch of 7. Before it asked for 10.

## Outcome

The count did not hold. A repeated report had no limit. The work that was left could become zero, and the next batch
then completed the move while texts had no vector. Nothing reported an error.

A move in which every text is left out is a normal case and still ends.

## Cause

Two places computed the remaining work in two ways. One took the texts left out into account and the other did not, and
no place checked that the numbers fit together.

## Not measured

This was found by reading. No store is known in which it happened. A text that is reported twice while there is still
room in the total is not noticed today either, because a report names no text.

## When to try again

When a report names the text. A repeated one could then be recognized.
