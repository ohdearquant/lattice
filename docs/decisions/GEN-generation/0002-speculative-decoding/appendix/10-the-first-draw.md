---
adr: GEN0002
appendix: 10
kind: evidence
date: 2026-12-29
commit: numerical reconstruction from verifier fixtures
machine: No device measurement
command: Enumerate the first uniform draw and the three greedy prefixes
---

# Checking the first draw and the first maximum

## Question

Can a simple check catch a first draw that depends too strongly on nearby seeds? In the separate
greedy mode, what happens when two tokens share the maximum?

## Method

Enumerate seeds 1 through 1,023. For each, count whether the first uniform draw falls below one
half. Apply the same check to the earlier update and to the mixed stream used by the verifier.
The saved fixture accepts counts from 410 through 614.

For the greedy check, recover three target maxima, taking the first index on a tie. Compare two
draft tokens to the first two choices. Stop at the first difference. Read the next token from
the target row at that boundary.

## Numbers

The earlier update gave 1,023 first draws below one half. The mixed stream gave 508.
The successive target choices in the tie fixture were 1, 0 and 2.

| Accepted prefix length | Next target id |
| ---------------------: | -------------: |
|                      0 |              1 |
|                      1 |              0 |
|                      2 |              2 |

## Outcome

Retain both checks. A failure to mix the first draw and a change in greedy tie order have
different symptoms and need different examples.

## Cause

The earlier first update left the high bit clear for this entire seed interval. The greedy result
depends only on the earliest maximum and the length of the agreeing prefix.

## Not measured

The sweep covers the first draw only. Original per-seed samples for the broader frequency study
are unavailable. It cannot certify all conditional probabilities or show a speed benefit.

## When to try again

Repeat when changing the random stream, its initialization or the tie rule. Archive individual
draws and accepted prefixes for any distribution comparison.
