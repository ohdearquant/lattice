---
adr: GEN0001
appendix: 07
kind: evidence
date: 2026-12-28
commit: c99f4ba38319fda5001f30978498c49e386bd835
machine: Apple silicon Mac mini for the change; Apple M6, 16 GB, macOS 27.2, and Apple M5 Pro, 64 GB, macOS 27.3.1, for its error
command: scripts/bench-compare.sh --full, bench inference_perf, group sampler_allocation
---

# Dropping the tail by min-p before the sort

## Question

With min-p on and top-k off, the sampler sorted the whole vocabulary before it dropped a word
([appendix 02](02-skip-the-exponential.md)). Is the call faster when the words below the limit are dropped before
the sort, and is the result still the same?

## Change

The sampler finds the best scaled score, drops every word with `score < best + ln(min_p) - margin`, and sorts the
rest. The exact limit is applied to the weights after the sort, as before.

## Method

The numbers of the first table are copied from the description of pull request
[1750](https://github.com/ohdearquant/lattice/pull/1750), which compared its commit `39c780f6e1` with `2be754a26b`. The
commit above is the one that brought it into main. Order of the runs: base, change, change, base. The bench has 151,936
made-up scores, spread evenly from -2 to 2, at temperature 0.7 in every arm but the greedy one.

## Numbers

| arm                             | change against the base | range             |
| ------------------------------- | ----------------------- | ----------------- |
| no top-k, min-p 0.05, top-p 0.9 | -22.75%                 | -36.98% to -5.30% |
| top-k 50, min-p 0.05, top-p 0.9 | +0.54%                  | -3.97% to +5.21%  |
| top-k 50, top-p 0.9             | +1.22%                  | -2.54% to +5.14%  |
| greedy                          | +0.01%                  | -0.17% to +0.21%  |

The first arm went from 7.609 to 5.878 ms. A shorter run of the same arm gave -20.42%. The order of the runs could
account for up to 21.78% in the first arm, so the size of the gain is not certain. Its range excludes zero.

## Outcome

It helps, by an uncertain amount.

## Cause

Not measured. The likely reason is the shorter list to sort. In this bench min-p 0.05 keeps about 52% of the
vocabulary, so about half of the words still have to be sorted.

## The error it brought

The margin was meant to make the first cut keep every word the exact limit keeps. For a min-p below the smallest
normal float, about 1.2e-38, it did not. Weights that small round to whole steps of 1.4e-45, and a weight just above
half a step rounds up to one. Such a word reaches the limit, but its score lies further below the logarithm than the
margin allows.

| min-p, in smallest steps | score of the word, best score 0 | logarithm of the limit | first cut | exact limit |
| ------------------------ | ------------------------------- | ---------------------- | --------- | ----------- |
| 1                        | -103.5                          | -103.28                | dropped   | kept        |
| 2                        | -102.75                         | -102.59                | dropped   | kept        |
| 3                        | -102.25                         | -102.18                | dropped   | kept        |

With a random number at the upper end, the sampler returned another word than the complete sort. No setting a person
is likely to type reaches this range. Pull request [3987](https://github.com/ohdearquant/lattice/pull/3987) sends such
limits straight to the exact comparison. A test holds the three rows, and four faults put into the code on purpose
each turned it red.

The existing sampler benches stayed where they were with the repair, between 0.9963 and 1.0026 of the time before it
([appendix 10](10-benches.csv), change `min-p-limits`, limit 1.02).

The lesson for D9: a margin derived for normal floats says nothing about subnormal ones.

## Not measured

Real scores. They are spread wider than those of the bench, so fewer words should be left to sort. A request with a
limit below the smallest normal float sorts the whole row again, and its time was not taken.

## When to try again

To learn the size of the gain, on recorded rows, in the way of [appendix 05](05-collect-only-the-likely-words.md).
