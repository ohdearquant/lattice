---
adr: KRN0002
appendix: 01
kind: evidence
date: 2026-07-19
copied_from: <https://github.com/ohdearquant/lattice/issues/759>, <https://github.com/ohdearquant/lattice/pull/966> and <https://github.com/ohdearquant/lattice/pull/1059>
---

# The shortcut for length one

## Question

For two vectors of length one the cosine is their product. If the caller says that both have length one, can a search
leave out the two lengths and be faster?

## Change

Three versions ran one after the other.

1. If both sides were marked as having length one, the distance was one minus the product. Nothing checked the mark,
   although the documentation said so.
2. The stored vector was checked before the shortcut, with a plain loop.
3. The shortcut was removed. The mark is accepted and selects nothing.

Before the third version the check was also written with vector instructions and measured.

## Method

Apple silicon, one search over 1,000 stored vectors, a quiet machine for the comparison of versions 2 and 3, the short
mode of the benchmark. Two other rows of the same group served as control and moved by at most 2.2 percent.

## Numbers

| length of the vectors | version 2 | version 3 |
| --------------------: | --------: | --------: |
|                   384 |  375.5 µs |   34.6 µs |
|                   768 |  732.9 µs |   64.2 µs |
|                 1,024 |  981.8 µs |   82.5 µs |

With vector instructions in the check, the shortcut still took 1.5 to 1.9 times as long as the ordinary cosine.

The first version was wrong for a wrong mark: for a vector of length two in the direction of one axis it gave a distance
of 0 where 0.29289317 was correct.

## Outcome

There is no shortcut (D3). The first design note had promised 26 percent less time for 384 numbers. No measurement of
that was kept, and the later ones say the opposite.

## Cause

The ordinary cosine adds up three sums in one pass over both vectors: the product and the two lengths. The shortcut
needs one pass for the check and one for the product. The numbers have to be read from memory twice, and that costs more
than two additional sums.

## Not measured

The first version, without a check, was never compared with the cosine on equal terms. It may have been faster. It was
also the one that could be wrong. On x86-64 nothing was measured.

## When to try again

Never with a mark. Somebody who knows that all vectors have length one calls the product, and then there is nothing to
check.
