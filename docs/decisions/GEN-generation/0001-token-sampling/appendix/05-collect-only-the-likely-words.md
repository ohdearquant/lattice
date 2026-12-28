---
adr: GEN0001
appendix: 05
kind: evidence
date: 2026-12-28
commit: eaa01184f6104e77a6e040e545eb1633e1e4cd43
machine: Apple M5 Pro, 64 GB, macOS 27.3.1
command: chat_metal --json --prompt '...' --seed 42 --max-tokens N --temperature T --top-k K --top-p P --repetition-penalty R
---

# Collecting only the likely words

## Question

After [appendix 04](04-sort-only-the-likely-words.md) the sampler sorted few words, but it still built a list of the
whole vocabulary first. Is a token faster when only the likely words enter the list? Together with appendix 04 it
was to take a fifth of the time it took before both.

## Change

The best score is known from an earlier pass. One more pass collects the words within 18.25 of it, and only those
enter the list. The ways back to the complete row stay as they were.

## Method

**A whole token.** As in [appendix 08](08-two-decode-speeds.md), with two copies of the base in every row and the
program from before appendix 04 in the first row. The temperature is 0 in the greedy row and 0.7 in the others. The
limits were written down before the run.

**The step alone.** Before is the code after appendix 04. 256 rows of scores recorded from a real answer, three
times, and the nine made-up rows of appendix 04, 36 trials each in three processes. The time is that of the whole
sampler, from the row of scores to the drawn word. In appendix 04 it leaves out building the list, so the two tables
cannot be read side by side. This part had no limit. The program that timed single rows is not in the repository.

**The same result.** The 1,500 comparisons of appendix 04 with the complete sort, and 42,000 with the code after
appendix 04 on rows of 519 scores, with penalties, filters, top-k, min-p, damaged scores and settings out of range.

## Numbers

ms per token. In [appendix 09](09-processes.csv) the timing is `collect-likely`, the base is `sort-likely` and
`sort-likely-2`, and the change is `collect-likely`.

| settings                         | tokens | processes | base, two copies | change | ratio  | limit |
| -------------------------------- | ------ | --------- | ---------------- | ------ | ------ | ----- |
| top-p 0.9                        | 512    | 12        | 5.690, 5.680     | 4.056  | 0.7098 | 0.9   |
| top-p 0.9, penalty 1.1           | 512    | 12        | 5.649, 5.650     | 4.010  | 0.7066 | 0.9   |
| top-p 1.0                        | 512    | 8         | 5.597, 5.596     | 3.986  | 0.7132 | 1.005 |
| top-k 50, top-p 0.9              | 1,024  | 12        | 3.134, 3.141     | 3.137  | 0.9996 | 1.005 |
| top-k 50, top-p 0.9, penalty 1.1 | 1,024  | 12        | 3.161, 3.155     | 3.153  | 0.9983 | 1.005 |
| greedy                           | 1,024  | 12        | 3.160, 3.159     | 3.162  | 1.0008 | 1.005 |

**One limit was missed.** Against the program from before appendix 04, at 20.109 ms, the first row had to reach
0.200. It reached 0.202, which is 4.95 times as fast. Three of the twelve rounds were below 0.200.

The step alone, medians in ms ([appendix 11](11-steps-m5.csv)):

| row         | before | after  | ratio |
| ----------- | ------ | ------ | ----- |
| `flat`      | 3.551  | 3.553  | 1.001 |
| `cut_gap`   | 3.849  | 3.802  | 0.988 |
| `draw_gap`  | 3.775  | 3.723  | 0.986 |
| `near_flat` | 16.106 | 15.230 | 0.946 |
| `hot`       | 13.529 | 12.627 | 0.933 |
| `mixed`     | 5.546  | 4.310  | 0.777 |
| `boundary`  | 3.753  | 2.675  | 0.713 |
| `wide`      | 2.696  | 1.256  | 0.466 |
| `steep`     | 0.552  | 0.087  | 0.157 |
| `recorded`  | 1.620  | 0.173  | 0.107 |

The ratio is that of the two medians. The 256 recorded rows collected 7 to 19,742 words, with a median of 2,080.
About a quarter of them stayed at 802 or below and about a quarter reached 4,790.

The existing sampler benches do not take the new way. Their eight arms stayed between 0.9848 and 1.0052 of the base
([appendix 10](10-benches.csv), change `collect-likely`).

The 1,500 comparisons gave the token of the complete sort, and its kept words and probabilities as in appendix 04. The
42,000 gave the token of the code before this change and left the random state the same. 29 faults put into the code on
purpose each turned a test red.

## Outcome

It helps where few words are likely, which is the case in ordinary text. No made-up row got slower by more than 0.1%
at the median.

## Cause

The list. The step alone lost 1.45 ms on the recorded rows, and a token got 1.63 ms faster.

A token still takes 4.06 ms here and 3.14 ms with top-k 50, and the sampling step is only 0.17 ms of it. Without top-k
the GPU started later and ran slower than in a fast greedy process ([appendix 08](08-two-decode-speeds.md)). A step with
top-k 50 was not taken apart, so the difference between the two is not divided up here.

## Not measured

The `near_flat` row against the complete sort on one machine. The first change made it 5.8% slower on an M6, this one
5.4% faster on an M5 Pro.

## When to try again

Not for the sampling step on ordinary text: at 0.17 ms it is a small part of a token. For flat rows the sort is
still the largest part.
