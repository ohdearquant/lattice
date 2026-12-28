---
adr: GEN0001
appendix: 08
kind: evidence
date: 2026-12-28
commit: eaa01184f6104e77a6e040e545eb1633e1e4cd43
machine: Apple M5 Pro, 64 GB, macOS 27.3.1
command: chat_metal --json --prompt '...' --seed 42 --max-tokens N --temperature T --top-k K --top-p P --repetition-penalty 1.0
---

# Two decode speeds of one program

## Question

One program with one text took about 3.15 ms per token in most processes and about 4.0 in the others. How can a change
of one percent be timed beside that, and where do the 0.8 ms go?

## Method

**One process.** `chat_metal`, built with `--release --features metal-gpu,f16` by Rust 1.94.1, writes one answer and
ends. The model is Qwen3.5 0.8B with 4-bit weights, without the files of its extra prediction head, so each token is
one ordinary step. The prompt is "Write a long story about a lighthouse keeper and the sea.", 13 tokens, with seed 42.
The value of a process is the time after its first token, divided by the number of tokens after the first. Two answers
count as the same text when their fingerprints agree: the first twelve hex digits of a SHA-256 over the printed
tokens, the last column of [appendix 09](09-processes.csv).

**One timing.** The programs run in turns, and the order changes from round to round. Each process waits 2 s before it
starts, and nothing else runs. The base runs as two copies of one file. A row counts only when the two agree: within
0.3% with top-k 50 and greedy, and within 0.3% to 1% without top-k, as written down before each run.

**From processes to a ratio.** With top-k 50 and greedy, the value of a program is the median of the fastest half of
its processes. That stays in the fast group as long as a third of the processes are fast. Without top-k there was only
one speed, so the ratio is taken inside each round and the median over the rounds counts. The timing `no-copy` used the
fastest half in every row.

**The parts of a step.** Two later runs looked for the cause. They had no limit set. In the first, a second process ran
an empty loop on another core. In the second, a private build of the decoder noted the time around every command for
the GPU, and the GPU's own start and end. It could also ask for the state of the command in a loop instead of sleeping
until the GPU is done, or raise the priority of the waiting thread. An environment variable chose between the three.
In both runs the greedy processes wrote 1,024 tokens at temperature 0, and the top-p 0.9 ones 512 tokens at
temperature 0.7 without top-k. The build and the script that started it are not in the repository.

## Numbers

**How often.** [Appendix 09](09-processes.csv) has 330 processes with top-k 50 or greedy. 225 took 3.13 to 3.46 ms per
token and 105 took 3.53 to 4.03, with only 10 of them all between 3.2 and 3.9. Slow processes did not come in a row more
often than chance: right after a slow one 27 of 93 were slow, right after a fast one 75 of 205. The pause does not
decide it either: without a pause 2 of 10 were slow, after 2 s 1 of 10, after 10 s 4 of 10.

**Where the time goes.** Medians in ms from [appendix 13](13-two-speeds.csv), run `parts`. CPU is the time between two
commands, start the time from handing over a command until the GPU begins, wake the time until the thread runs again.

| settings  | the waiting thread               | processes | per token | CPU   | start | GPU   | wake  |
| --------- | -------------------------------- | --------- | --------- | ----- | ----- | ----- | ----- |
| greedy    | sleeps                           | 4 fast    | 3.149     | 0.187 | 0.130 | 2.732 | 0.093 |
| greedy    | sleeps                           | 4 slow    | 3.963     | 0.186 | 0.679 | 3.047 | 0.092 |
| greedy    | sleeps, raised priority          | 4 fast    | 3.151     | 0.185 | 0.130 | 2.732 | 0.093 |
| greedy    | sleeps, raised priority          | 4 slow    | 3.936     | 0.186 | 0.669 | 3.042 | 0.096 |
| greedy    | sleeps, a busy process beside it | 8         | 3.091     | 0.155 | 0.130 | 2.731 | 0.070 |
| greedy    | asks in a loop                   | 8         | 3.088     | 0.149 | 0.133 | 2.733 | 0.064 |
| top-p 0.9 | sleeps                           | 8         | 4.041     | 0.272 | 0.643 | 3.032 | 0.095 |
| top-p 0.9 | sleeps, raised priority          | 8         | 4.048     | 0.272 | 0.645 | 3.037 | 0.095 |
| top-p 0.9 | asks in a loop                   | 8         | 3.913     | 0.228 | 0.144 | 3.022 | 0.064 |

The eight greedy processes that asked in a loop took 3.080 to 3.092 ms. Of the 18 greedy processes beside a busy one, in
both runs together, 16 took 3.081 to 3.098 and two took 3.357 and 3.433.

## Outcome

The slow speed is the GPU. It begins 0.55 ms later and takes 0.32 ms longer for the same work, while the CPU takes the
same time in both. With greedy decoding both losses are gone when a core stays awake, either because the thread asks in
a loop or because another process keeps one busy. A higher priority does not help.

Without top-k all 16 processes whose thread slept were in the slow state. Against a fast greedy process the GPU began
0.51 ms later and took 0.30 ms longer, while the CPU needed 0.09 ms more. Asking in a loop brought the early start back
in 6 of 8 processes there, but the GPU stayed slow.

## Cause

Why the GPU starts late and runs slower was not measured. It would fit a power state of the chip that sinks when
everything pauses for a moment. That state was not read.

## Not measured

- The energy that a thread asking in a loop costs.
- The parts of a step with top-k 50. Only greedy decoding and top-p 0.9 were taken apart.
- Other chips and longer answers.
- A decoder that hands over the next step before the last one ends, so that the GPU never runs dry.
- Whether a program can be slow more often than another. In the first row of
  [appendix 06](06-read-the-row-in-place.md) the base was slow in 18 of 32 processes and the change in 1 of 16. The
  fastest half leaves that out.

## When to try again

When a small model has to decode faster on such a chip. Handing over the next step early comes before asking in a loop,
which keeps a core busy for the whole answer.
