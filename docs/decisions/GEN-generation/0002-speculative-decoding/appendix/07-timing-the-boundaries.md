---
adr: GEN0002
appendix: 07
kind: evidence
date: 2026-10-29
commit: separate before and after builds for each change
machine: Metal, individual machine details absent from elapsed rows
command: bench_decode_slopefit, seven repeats and 256 measured tokens per size
---

# Timing the two checks before verification

## Question

Did limiting the proposals sent to the target or removing a proposed stop change generation time
enough to distinguish the change from repeat variation?

## Method

Each change had four runs in the order old, new, new, old. Take the median of seven elapsed
durations per run at each of three size labels. Subtract the average of the two old medians from
the average of the two new medians. Compare its magnitude with the larger absolute difference
between the two repeats of either version. This comparison is descriptive.

The allowance logs identify the Qwen3.5 0.8B safetensors model. The recorded prompt lengths were
123, 306 and 550 tokens for labels 64, 256 and 512. The stop logs retain the size labels and
the self-draft counters but do not establish the same prompt lengths or checkpoint identity.

## Numbers

| Change        | Size label | New minus old, ms | Larger repeat difference, ms |
| ------------- | ---------: | ----------------: | ---------------------------: |
| Allowance     |         64 |          −142.984 |                      159.026 |
| Allowance     |        256 |          −197.148 |                      291.831 |
| Allowance     |        512 |          −263.788 |                      298.011 |
| Proposed stop |         64 |            +9.019 |                      117.162 |
| Proposed stop |        256 |           −78.914 |                      210.335 |
| Proposed stop |        512 |          −97.2495 |                      209.936 |

Each change left 84 elapsed rows. All eight run processes exited with code 1. Their fitted-rate
reports contained a context of 16,384 and rejected a derived rate outside the allowed range.
The table uses only the finite positive durations for the three recorded sizes.

## Outcome

No difference was resolved by this comparison. It cannot establish equal speed. Keep both
checks for [the state and output behavior](09-verification-boundaries.md).

## Cause

Every observed change was within the larger repeat difference. The timings cannot distinguish
machine variation from a change in verification work.

## Not measured

No valid fitted throughput, individual kernel cost, equivalence margin or cross-machine result
survived.

## When to try again

Use a working rate calculation with actual prompt lengths and retain each raw duration. Declare
what size of slowdown matters and repeat enough paired blocks to resolve it.
