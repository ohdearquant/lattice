---
adr: GEN0002
appendix: 11
kind: evidence
date: 2026-10-07
commit: two real-checkpoint runs, no shared build revision
machine: Metal host, Qwen3.5 0.8B, chip unrecorded
command: mtp_generic_loop_on_real_checkpoint_matches_plain_greedy with draft length 3
---

# Which hidden row predicts an accepted token?

## Question

If the target exposes a hidden row for every token it verifies, which row should the prediction
cache receive when the verifier accepts several proposals?

## Method

Use eight tokenized prompts, a limit of 64 new tokens, proposal length three and temperature
10⁻⁶. Compare the row-aware path with its fallback on an unrotated target and a rotated Q4 target.
The rotated target could not supply the hidden rows. That comparison used an unrotated draft head
and its inputs. Count rounds by accepted prefix length in two recorded runs. Separately substitute
a neighboring row for the intended hidden input and check the first divergence.

## Numbers

The four totals below were reproduced from the per-prompt histograms in each run. A histogram
lists rounds with zero, one, two and three accepted proposals, in order.

| Target and mode           | Histogram      | Accepted / drafted | Checks |
| ------------------------- | -------------- | -----------------: | -----: |
| Unrotated, rows available | 53, 43, 25, 74 |          315 / 585 |    195 |
| Unrotated, fallback       | 55, 42, 31, 69 |          311 / 591 |    197 |
| Rotated, rows requested   | 63, 33, 24, 78 |          315 / 594 |    198 |
| Rotated, fallback         | 63, 33, 24, 78 |          315 / 594 |    198 |

The neighboring-row change failed at position 7, the second row of the round.

## Outcome

Pair a token with the hidden state that predicted it. For the first row that state comes from
the caller. For each later row it is the target output immediately before that input.

## Cause

The hidden state produced _by_ a token already includes that token. Using it as the state that
predicted the same token advances the predictor one position too far.

## Not measured

The surviving counts do not include all per-position replay values. Matching rotated totals
cannot establish the behavior of a rotated verifier that returns hidden rows. No speed inference
follows from these counts.

## When to try again

When a target starts exposing rows, compare its prediction cache and next scores with an
independent token-by-token replay. Include a rejection at every possible position.
