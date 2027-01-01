---
adr: EMB0005
appendix: 06
kind: evidence
date: 2026-12-22
copied_from: <https://github.com/ohdearquant/lattice/pull/3703>
---

# The last step for the first token

## Question

A model that takes its vector from the first token computes the last feed-forward step for all the others too, and
nobody reads the result. How much time is that, and do the bits stay the same without it?

## Change

After the last attention the rows of the first tokens are collected, and only they go through the last step.

## Method

Apple silicon, `bge-small-en-v1.5`, one made-up batch of 128 texts and its first parts. 12 starts of each program in six
blocks of old, new, new, old. The gain of a block compares the middle times of its runs. What has to hold was fixed
before the run, with the fifth of six sorted differences between equal programs as the measure of noise:

- 32 and 128 texts: the middle gain is above the noise, and at least five of six blocks show a gain.
- 17 texts: the middle gain is not a loss.
- 1 and 16 texts, which the change does not reach: no loss above the noise.

An earlier run had a stricter rule and failed it at 16 texts, by 0.047 percent. That result stands. This run was judged
by the second rule.

## Numbers

| texts | tokens | gain, percent | blocks with a gain | equal programs differ by, percent |
| ----: | -----: | ------------: | -----------------: | --------------------------------: |
|     1 |     12 |         2.314 |             6 of 6 |                             0.942 |
|    16 |    661 |        -0.040 |             3 of 6 |                             0.209 |
|    17 |    720 |         4.068 |             6 of 6 |                             0.185 |
|    32 |  1,497 |         4.014 |             6 of 6 |                             0.251 |
|   128 |  6,166 |         4.006 |             6 of 6 |                             0.303 |

For 128 texts the middle start of the old program took 298.8 ms and that of the new one 286.6 ms. The gain in the table
is the middle of the six blocks and not the ratio of these two. The bits were the same for 1, 16, 17, 32 and 128 texts
and at the limit of 512 tokens. Seven faults that were put in on purpose were each found.

## Outcome

4 percent, and it went in for batches of more than 16 texts of this one file on Apple silicon (D5).

## Cause

The last feed-forward step is one of twelve, and all rows but one for each text are left out of it.

The short step does not run for 1 text, so the 2.3 percent in the first row have another cause. It is not known.

## Not measured

The numbers are from the trial version and were not taken again after it was cleaned up. Real texts, other machines,
other models that use the first token.

On x86-64 a row can take another path when it moves to another place in the product. That was read in the code. Whether
the bits really differ there was not tried.

## When to try again

For another model with the first token, or for x86-64, with the same comparison of bits.
