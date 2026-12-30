---
adr: GEN0002
appendix: 03
kind: evidence
date: 2026-12-13
commit: 5b723cc0983c4a4c4ac38157a7dbc91ed77394d2
machine: Mac mini, Metal, chip and memory unrecorded
command: Release libtest forward::metal_qwen35::inner::generation::e1_measure::rates --ignored --exact --nocapture --test-threads=1
---

# Two ways to verify one extra token on Metal

## Question

Can either way of checking one predicted token beat ordinary greedy generation on a free response
or on a structured JSON response?

## Method

One release test binary ran a Qwen3.5 0.8B model with ordinary Q4 weights and a prediction head
reading the hidden state after final normalization. A used the target alone. B enabled one-token
multi-token prediction (MTP) with serial verification. C checked the pending token and its proposal
as a batch. A disabled switch had the value 0. The run held the GPU measurement lock.

After six audit calls and 36 warmups, six blocks covered all six orders of the three arms. Each
block contained three calls per prompt and arm, for 108 timed calls. The free response had 25 input
tokens and the JSON request had 41. All 75 calls for each prompt agreed on the full sequence of
160 greedy output ids and ended at the length limit.

The generation clock starts after the target processes the prompt and includes starting the draft.
Sum tokens and seconds for each rate. For comparisons within a block divide each arm's rate by A's.
The intervals use a two-sided Student interval on the six log ratios and transform it back.

## Numbers

| Prompt        | A, tokens/s | B, tokens/s | C, tokens/s | B / A and 95% interval | C / A and 95% interval |
| ------------- | ----------: | ----------: | ----------: | ---------------------- | ---------------------- |
| Free response |      131.40 |       79.00 |       26.25 | 0.601 [0.599, 0.603]   | 0.200 [0.198, 0.201]   |
| JSON          |      130.95 |       88.88 |       30.40 | 0.679 [0.677, 0.681]   | 0.232 [0.231, 0.234]   |

The largest coefficient of variation across six block rates was 0.613%. The whole-call clocks
also put A first in every block. Including the prompt, B and C achieved 0.612 and 0.207 of A on
the free response and 0.690 and 0.241 on JSON, by geometric mean.

## Outcome

Both verifiers lost all six blocks on each prompt. The batch arm met the planned negative rule on
both workloads, at least five losses in six and an upper interval endpoint below one. The rule gave
a win on either prompt a chance to count, without adjusting for two comparisons. Keep prediction
opt-in and leave longer drafts for a verifier that can win at depth one.

## Cause

Both verification modes accepted 65 proposals in 96 checks on the first prompt and 76 in 85 on
the second in the audit calls. Those counts could not offset the time spent. The clocks do not
isolate a particular kernel.

## Not measured

This run covers one binary and two prompts. It did not measure BF16, rotated checkpoints, power
state, heat during a call or other users of the machine during a timed phase. Raw log SHA-256
`ab2084b4f0f038b09aa16d307c306914ec4514e66ac518730709453fcb1d7b0b`.

## When to try again

Repeat the comparison after changing verification cost or the target architecture. Check all
output ids and the selected route before comparing rates.
