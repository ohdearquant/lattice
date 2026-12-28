---
adr: GEN0001
appendix: 04
kind: evidence
date: 2026-12-28
commit: 2eb4375e1d05d01c56291266ed1f091b0f5e4d3c
machine: Apple M5 Pro, 64 GB, macOS 27.3.1, for a whole token; Apple M6, 16 GB, macOS 27.2, for the step alone
command: chat_metal --json --prompt '...' --seed 42 --max-tokens N --temperature T --top-k K --top-p P --repetition-penalty 1.0
---

# Sorting only the likely words

## Question

With top-k and min-p off, the sampler sorted the whole vocabulary to find the few words that top-p keeps. Can it
sort only the likely words and still give the same token?

## Change

The list of all words is split at 18.25 below the best score, and only the part above is sorted. When the end of
top-p or the drawn word is not in that part, the sampler sorts everything as before, with the same random number.

## Method

**A whole token.** The programs, the model, the prompt and the way a process becomes one number are those of
[appendix 08](08-two-decode-speeds.md). Two copies of the base ran in turns with the change. In the first row one copy
ran, beside two copies of the program from before [appendix 06](06-read-the-row-in-place.md), which took 19.38 and
19.37 ms. The temperature is 0 in the greedy row and 0.7 in the others. The limits were written
down before the run. The limit of the first row was set after a trial round that gave 0.31.

**The step alone.** Nine made-up rows of 248,320 scores, 12 trials each. The time runs from the finished list of all
words to the drawn word, so it covers the cut, the sort and the draw, and it leaves out building the list. A trial
times this twice before and twice after the change and takes the mean of each pair. The order turns with every trial.
The program that timed single rows is not in the repository.

**The same result.** 1,500 comparisons with the complete sort: five made-up rows of 248,320 scores, 20 temperatures,
five values of top-p and three random numbers.

## Numbers

ms per token. In [appendix 09](09-processes.csv) the timing is `whole-vocabulary`, the base is `no-copy` and
`no-copy-2`, and the change is `sort-likely`.

| settings            | tokens | processes | base, two copies | change | ratio  | limit |
| ------------------- | ------ | --------- | ---------------- | ------ | ------ | ----- |
| top-p 0.9           | 512    | 12        | 19.42, one copy  | 5.62   | 0.2897 | 0.35  |
| top-p 1.0           | 512    | 8         | 19.60, 19.58     | 5.58   | 0.2855 | 1.005 |
| top-k 50, top-p 0.9 | 1,024  | 12        | 3.129, 3.131     | 3.129  | 0.9996 | 1.005 |
| greedy              | 1,024  | 12        | 3.149, 3.151     | 3.150  | 0.9999 | 1.005 |

The first two rows are medians, and their ratio is the median of the ratios inside a round. The last two are
medians of the fastest half, and the ratio is taken against the mean of two copies. All programs of a row wrote the
same text.

The step alone on the M6, medians in ms ([appendix 12](12-steps-m6.csv)):

| row         | what it is                                              | words sorted | before | after  | ratio |
| ----------- | ------------------------------------------------------- | ------------ | ------ | ------ | ----- |
| `near_flat` | all scores within 0.01, one word one higher             | 248,319      | 14.540 | 15.380 | 1.058 |
| `draw_gap`  | 17 set scores, the drawn word is not in the likely part | 11, then all | 3.161  | 3.278  | 1.037 |
| `cut_gap`   | 17 set scores, top-p ends outside the likely part       | 11, then all | 3.254  | 3.366  | 1.034 |
| `flat`      | all scores equal                                        | 248,320      | 3.340  | 3.284  | 0.983 |
| `hot`       | spread over 40, temperature 2.0                         | 220,372      | 13.571 | 12.611 | 0.929 |
| `boundary`  | all scores just around the line, half of them above it  | 129,129      | 4.615  | 3.545  | 0.768 |
| `mixed`     | spread over 40, temperature 0.7                         | 72,711       | 13.680 | 4.275  | 0.312 |
| `wide`      | spread over 128, temperature 0.7                        | 22,552       | 13.626 | 1.316  | 0.097 |
| `steep`     | eight scores, the rest far below                        | 4            | 3.127  | 0.110  | 0.035 |

The existing sampler benches do not take the new way. Their eight arms stayed between 0.9968 and 1.0013 of the base
([appendix 10](10-benches.csv), change `sort-likely`).

The ratio is that of the two medians. In `draw_gap` and `cut_gap` one of the 17 scores is minus infinity, and every
other word stands at -256. `near_flat`, `hot`, `boundary`, `mixed` and `wide` hold one word at minus infinity.

All 1,500 comparisons gave the same token. The kept words and their probabilities were those of the complete sort, bit
for bit, for as long as the list went on. In 223 comparisons, all with top-p at 1.0, the list ended earlier, because
the words after it no longer change the sum. Thirteen faults put into the new code on purpose each turned a test red.

## Outcome

It helps. A token without top-k takes 5.62 ms instead of 19.42. Three of the nine made-up rows got slower, by 3.4%
to 5.8%: the two that sort twice and the one in which nearly every word is likely.

## Cause

Fewer words to sort. On 256 rows recorded from a real answer, on the M5 Pro, the step from the finished list to the
drawn word took 13.11 ms before and 0.20 ms after, at the median. That is most of the 13.80 ms a token got faster. The
sort was not timed apart from the cut and the draw. These 256 pairs are not attached.

## Not measured

Other models, other prompts, and the time of a whole token on the M6.

## When to try again

The line at 18.25 follows from 32-bit sums that start at one. With 64-bit sums, or a sum that starts elsewhere, it
has to be derived again. What was left after this change was the list of the whole vocabulary, which
[appendix 05](05-collect-only-the-likely-words.md) removes.
