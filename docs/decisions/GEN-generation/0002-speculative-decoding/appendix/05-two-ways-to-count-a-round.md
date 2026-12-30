---
adr: GEN0002
appendix: 05
kind: evidence
date: 2026-10-07
commit: unrecorded in the per-case output
machine: Metal host, synthetic Qwen3.5 fixture, chip unrecorded
command: Speculative route characterization with forced prediction, full build invocation unrecorded
---

# A delivered token and two occupied positions

## Question

After a prediction is accepted, do the target and prediction caches always end at the position
a caller would infer from the returned ids?

## Method

Start at position zero in a synthetic Metal fixture. Force the prediction route and record the
returned ids, stop reason, target key and value (KV) cursor and prediction cursor. For the 60 forced
cases, compare the target cursor with the visible length. Inspect a short example for each reason
that can hide an accepted token.

## Numbers

| Initial token | Stop ids | Allowance | Returned ids | Reason          | Target cursor | Prediction cursor |
| ------------: | -------- | --------: | ------------ | --------------- | ------------: | ----------------: |
|             0 | None     |         1 | 0            | Length          |             2 |                 2 |
|             3 | 0        |         2 | 3            | End of sequence |             2 |                 2 |

In 42 cases the target cursor matched the number returned. In 18 it was one greater. These counts
describe this fixture only.

A different run on real weights recorded 96 checks and 65 accepted proposals for one prompt,
85 checks and 76 accepted proposals for another. Both sums are 161 for 160 returned ids.
[That run](03-two-metal-verifiers.md) lacks the cursor records needed to infer a particular final
state.

## Outcome

A one-token reply can occupy two positions in both caches. Keep speculative sessions outside
the prefix reuse path until continuation is checked independently.

## Cause

The target can commit an accepted proposal before the output loop applies the remaining limit or
hides a stop id. Reporting the right visible sequence does not establish which state can be saved.

## Not measured

The current prefix entry excludes these routes. The fixture does not demonstrate a failure in a
served conversation, and it does not give a population frequency.

## When to try again

Before enabling reuse, compare each cursor, the recurrent state, the next scores and a continuation
against a clean replay. Include one remaining output, an accepted stop and a nearly full cache.
