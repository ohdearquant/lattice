---
adr: GEN0002
appendix: 06
kind: evidence
date: 2026-10-05
commit: multiple builds, no single revision covers all arms
machine: Metal execution and an external reference, chip unrecorded
command: Greedy repetition prompt and forced-position comparison, full invocation unavailable
---

# A draft that kept proposing a newline

## Question

On a repetition prompt the Qwen3.5 prediction head kept proposing token 198, a newline. Would
changing the normalization of its input or storing its eight projection matrices in half precision
remove the pattern?

## Method

Keep the same prompt template with thinking off. Compare the plain Q4 trace, the trace with the
later normalization point and the trace with the eight prediction projections in f16. Count checks,
accepted proposals and proposals of token 198. Use the positions at which the _next_ target token
is observable when comparing to an external predictor forced along the same prefix.

## Numbers

| Configuration                           | Proposals accepted / checked | Newline proposals | Observable next tokens |
| --------------------------------------- | ---------------------------: | ----------------: | ---------------------: |
| Earlier Q4 trace                        |                       9 / 21 |                 7 |                     20 |
| Later normalization                     |                       1 / 29 |                27 |                     28 |
| Later normalization and f16 projections |                       1 / 29 |                27 |                     28 |

All three traces delivered 30 tokens. In the first trace, 9 of 20 aligned engine proposals agreed
with the recorded target. The reference draft matched that same target at 15 of 20 positions before
final normalization and 20 of 20 after it. The reference target and the engine target themselves
agreed at 17 positions. The engine proposed a newline at 6 aligned positions, the reference at zero.

In the later comparison only 28 of 29 checks have an observable successor. Of these, 26 proposed
198. Counting the final unobservable position would change the denominator.

## Outcome

Neither change resolved this example. The result on one prompt coexists with
[better acceptance across a larger prompt set](12-before-or-after-normalization.md).

## Cause

Unresolved. A disagreement between predictors can come from different target trajectories.
The comparison with f16 covers eight matrices only.

## Not measured

The later four-way reference summaries lack the original per-position reference files. Four
simulated outputs with similar names had a different sequence and were excluded. Two reference
checks exited unsuccessfully. A BF16 run without a prediction trace cannot serve as an acceptance
measurement.

## When to try again

Save the reference and engine token streams, target choices, predicting positions and proposals
for each precision. Align on observable positions before assigning a cause to the first difference.
