---
adr: GEN0002
appendix: 12
kind: evidence
date: 2026-10-05
commit: 025d26d23d32f9ecad794db0734ca80cebd3080a
machine: Metal host, Qwen3.5 Q4 checkpoints, chip unrecorded
command: Greedy comparison with the same 12 prompts, --steps 48, prediction on and off
---

# Where the prediction head reads its input

## Question

Should the prediction head read the target hidden state before or after the target's final
normalization?

## Method

Compare the listed build with 09a9597d1553da83f24346b645a60059a6df28aa. Use 12 prompts, the
same template with thinking off and a 48-step limit. On each build compare greedy generation
with and without the prediction head. Repeat with Q4 projections, with the prediction projections
stored in f16 and with a legacy rotated model that lacks the original final scale. The last model
keeps the earlier input convention.

## Numbers

| Checkpoint                         | Earlier accepted / checked | Later accepted / checked | More, fewer, unchanged by accepted count |
| ---------------------------------- | -------------------------: | -----------------------: | ---------------------------------------- |
| Ordinary Q4                        |                  202 / 349 |                231 / 322 | 10, 1, 1                                 |
| Q4 with f16 prediction projections |                  209 / 342 |                240 / 311 | 12, 0, 0                                 |
| Legacy rotated Q4                  |                  204 / 343 |                204 / 343 | 0, 0, 12                                 |

On the explanation prompt the ordinary Q4 model dropped from 18 of 31 to 15 of 33. All 72
summary cells recorded a match between predicted and ordinary greedy output within that build.

A separate timing run used a different candidate, 7c7de4ad45e87660f6408ae63b915579f09d260a.
The central time estimates with prediction divided by those without were 1.487, 1.427, 1.421
and 1.533, in base, candidate, candidate, base order.

## Outcome

Use the later input when the target's original final normalization is available. Keep the earlier
input for the legacy rotated case. The acceptance gain was uneven and the timing data support
keeping prediction opt-in.

## Cause

The later input applies the final scale before the head's own normalization. This changes the
input to the projections. These measurements do not identify why a particular prompt lost
acceptances.

## Not measured

The summary retains equality flags. It does not provide every token list for an independent
replay. The timing report lacks individual samples, and its build differs from the acceptance
build. It cannot establish the speed effect of the normalization change alone.

## When to try again

Record full output ids, accepted lengths and elapsed time on the same builds when changing the
hidden input, the projection format or the rotated model's stored scale.
