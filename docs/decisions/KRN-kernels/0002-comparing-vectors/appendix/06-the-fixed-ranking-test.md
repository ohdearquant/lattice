---
adr: KRN0002
appendix: 06
kind: specification
date: 2026-07-31
copied_from: ADR-018 before it moved here, <https://github.com/ohdearquant/lattice/pull/1218> and `crates/simd/src/tier/tests.rs`
---

# The fixed ranking test

The test notices when a change makes a compressed form find less than before. It runs on made-up vectors that never
change.

## What runs

16 questions and 256 stored vectors of 384 numbers each come from a random number generator with fixed seeds. For every
question the test ranks all stored vectors twice: once with a plain cosine in 64-bit floating point, and once through
the public functions with the form under test. Two vectors that are equally near are ordered by their number.

Two counts are taken for each question:

- **Hits**: how many of the first ten are the same, from 0 to 10.
- **Agreeing pairs**: of all 32,640 pairs of stored vectors, how many are in the same order.

The test also fails if a conversion did not run, or if no vector and no distance of a compressed form differs from the
full one. So a form that secretly keeps the full numbers cannot pass.

## What was measured when it was set up

| form     | hits of ten, mean | agreeing pairs, mean | hits, each question | agreeing pairs, each question |
| -------- | ----------------: | -------------------: | ------------------: | ----------------------------: |
| `Full`   |           1.00000 |              1.00000 |                  10 |                        32,640 |
| `Int8`   |           1.00000 |              0.99829 |                  10 |              32,567 to 32,604 |
| `Int4`   |           0.91875 |              0.96984 |             8 to 10 |              31,531 to 31,773 |
| `Binary` |           0.44375 |              0.77285 |              3 to 7 |              24,423 to 25,705 |

The two counts of each of the 16 questions are written into the test.

## What has to hold

All limits allow the value at the limit.

**The mean over all questions.** At least:

| form     | hits | agreeing pairs |
| -------- | ---: | -------------: |
| `Full`   | 1.00 |          0.999 |
| `Int8`   | 0.98 |          0.995 |
| `Int4`   | 0.85 |          0.950 |
| `Binary` | 0.30 |          0.700 |

**Each question alone.** One hit less than the worst question had, and as many pairs below the worst as lie between the
worst and the best:

| form     | hits | agreeing pairs |
| -------- | ---: | -------------: |
| `Full`   |    9 |         32,640 |
| `Int8`   |    9 |         32,530 |
| `Int4`   |    7 |         31,289 |
| `Binary` |    2 |         23,141 |

**The distance from what was written down.** For each question the test takes the difference to its own count, up or
down, without the sign. The sum over all questions may be as large as the difference between the best and the worst
question. One question may use a sixteenth of that, rounded up:

| form     | hits, sum | hits, one question | pairs, sum | pairs, one question |
| -------- | --------: | -----------------: | ---------: | ------------------: |
| `Full`   |         0 |                  0 |          0 |                   0 |
| `Int8`   |         0 |                  0 |         37 |                   3 |
| `Int4`   |         2 |                  1 |        242 |                  16 |
| `Binary` |         4 |                  1 |      1,282 |                  81 |

An improvement counts as a difference too. Somebody who makes a form better writes the new counts into the test and says
so.

## Why three kinds of limits

Each catches something that the others let through, and for each there is a test with a ranking made for it.

- With only the mean, the answers to ten questions could be in an order that has nothing to do with the vectors, while
  six stay perfect.
- With only the limit for one question, all questions could become a little worse at once. 16 questions that lose 81
  pairs each are within that limit and lose 1,296 together, more than the 1,282 that are allowed.
- With only the sum, one question could use up everything that all 16 may lose.

The counts are compared as whole numbers. As fractions, a sum that was exactly at the limit came out a little above it.

## Is the set of vectors good enough?

The test first looks at its own vectors. It refuses them if a cosine is not finite, if ten or fewer different values
occur, or if two neighbours in the right order would be equal in 32-bit floating point. It also refuses them if a form
that finds all vectors equally near would pass. Such a form reaches 0.025 for the hits and 0.527 for the pairs.

## What the test does not say

- Nothing about real models, real texts, or which form is good enough for a search.
- Nothing about which kernel ran. KRN0001 D2 has tests for that.
- Two different rankings can have the same counts. The test cannot tell them apart.
