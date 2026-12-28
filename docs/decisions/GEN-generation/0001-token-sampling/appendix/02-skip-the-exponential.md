---
adr: GEN0001
appendix: 02
kind: evidence
date: 2026-09-24
copied_from: the description of pull request 1750, <https://github.com/ohdearquant/lattice/pull/1750>
---

# Skipping the exponential of rejected words

## Question

With min-p on and top-k off, the sampler sorted the whole vocabulary, turned every score into a weight with `exp`
and then dropped the words below the limit. Is it faster to skip `exp` for the words that will be dropped?

## Change

After the sort, the sampler compared scores with the logarithm of the limit and computed no weight for the rest of
the list.

## Method

Bench `inference_perf`, arm `sampler_allocation/topk0_topp0.9_minp0.05_full_vocab`: 151,936 made-up scores, spread
evenly from -2 to 2, temperature 0.7, min-p 0.05, top-p 0.9. The description names neither the machine nor the order
of the runs for this version. For the one that went in it names an Apple silicon Mac mini and
`scripts/bench-compare.sh --full`, in the order base, change, change, base.

## Numbers

|                  | change against the base | range            |
| ---------------- | ----------------------- | ---------------- |
| time of one call | +1.76%                  | -0.50% to +4.06% |

## Outcome

No gain. The range includes zero. The change did not go in.

## Cause

Not measured. The likely reason is the sort. It comes before the changed step and still ran over the whole
vocabulary, and dropping the same words before it took 22.75% off the same bench
([appendix 07](07-min-p-before-the-sort.md)).

## Not measured

Real scores. Only the made-up row of the bench was timed.

## When to try again

Not while a sort comes first. Look at what the sort does before looking at the arithmetic after it.
