---
adr: GEN0002
appendix: 04
kind: evidence
date: 2026-12-25
commit: 716bca30d19f2d43a0765db075bb0131dc4d86b8
machine: Metal host, chip and memory absent from the summary
command: Serial prediction instrumentation on the listed base, original process logs unavailable
---

# Skipping the rejected target row

## Question

A serial verifier can choose the target token after the pending input. How much does it save by
skipping the next target step when the draft disagrees?

## Change

The older implementation also evaluated the rejected row and restored the state. The new one
advances the second row only on agreement.

## Method

The surviving evidence is a summary table of 18 processes. Each cell retains three elapsed times
and the counters. Individual process logs and complete output ids are missing.

The protocol specified a Q4 Qwen3.5 0.8B with its prediction weights loaded on all three arms,
one untemplated prompt, temperature zero, top-k one, no repetition penalty, 4,096 positions and a
96-token limit. A disabled prediction, B used the old verifier and C skipped the rejected row.
The timer included tokenization and prefill on a warm model. Counters came from a separate untimed
call in each process.

## Numbers

The cells are medians of three calls in milliseconds. The first column gives execution order.

| Order |  A, off |  B, old | C, skip rejected row |
| ----- | ------: | ------: | -------------------: |
| ABC   | 491.230 | 823.021 |              636.498 |
| CBA   | 489.830 | 821.825 |              613.576 |
| BCA   | 487.558 | 860.689 |              608.911 |
| ACB   | 489.430 | 858.065 |              607.216 |
| CAB   | 488.337 | 830.296 |              683.467 |
| BAC   | 639.128 | 835.620 |              785.013 |

At equal output lengths, the median of B time divided by C time was 1.3162. The median of A time
divided by C time was 0.7995. Keeping only the first five blocks gives 1.3394 and 0.7983.

Both verifiers accepted 36 of 60 proposals. The forward counts for A, B and C were 95, 120 and 96.
B recorded 180 snapshots and 24 restores. C recorded zero of each.

## Outcome

Skipping work on disagreement beat the old serial implementation in every block. Ordinary
generation still took less time in every block.

## Cause

The reduction of 24 target advances matches the 24 rejections. The counters do not identify
the cost of each remaining operation.

## Not measured

The summary cannot establish token equality or an actual delivered-token rate. It records a cap of 96 tokens
and omits the delivered length. These times do not measure loading, first
token latency or steady decoding. They cover a different binary and clock from
[the two-prompt comparison](03-two-metal-verifiers.md).

## When to try again

Keep full outputs and per-process clocks when the price of prediction changes. Compare against
ordinary generation as well as the previous verifier.
