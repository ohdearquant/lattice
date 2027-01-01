---
adr: EMB0005
appendix: 05
kind: evidence
date: 2026-10-12
copied_from: the raw logs of the runs and <https://github.com/ohdearquant/lattice/pull/1929>
---

# Asking for the number of cores

## Question

The tokenizer of the BERT models started threads of its own for more than 16 texts, as many as the system reported
cores. What happens to the speed if it uses the pool of the process instead?

## Change

The parts run on the Rayon pool, and its size sets how many there are. The question to the system,
`std::thread::available_parallelism`, is gone. It had been asked in every call, also for one text.

## Method

A virtual machine with 8 cores of an AMD EPYC (Zen 4), Linux. Old, new, new, old. Each run gives the middle value of
Criterion, and the table shows the mean of those values for each program. The rule before the run: not slower by more
than 5 percent or by more than the two runs of one program differ. The question to the system was also timed alone,
2,000 times, in three rounds.

In the run for 1 and 8 texts the counter of foreign work was broken, so nothing shows that the machine was quiet. It was
repaired before the runs for 32 and 128 texts, and they had none.

## Numbers

|           texts | before, microseconds | after, microseconds |         difference | two runs of one program differ by |
| --------------: | -------------------: | ------------------: | -----------------: | --------------------------------: |
|               1 |                 50.6 |                14.7 | 3.45 times as fast |                       1.2 percent |
|               8 |                168.2 |               146.4 |  13.0 percent less |                      17.2 percent |
|  32, two blocks |              1,191.8 |             1,301.7 |   9.2 percent more |                      19.1 percent |
| 128, two blocks |              4,556.6 |             4,663.8 |   2.4 percent more |                       5.6 percent |

The question alone took 35.6, 35.5 and 35.5 microseconds.

## Outcome

It passed and went in (D6). One short text gained 36 microseconds. For 32 and 128 texts no gain was seen. A loss of up
to about 10 percent at 32 texts cannot be excluded, because the machine became slower during the run.

## Cause

On Linux the question reads which cores the process may use and the limits of its group, each time again. It cost more
than twice as much as the tokens of one text.

## Not measured

Apple silicon. Several large batches at the same time, which was the reason for the change: before, each of them started
as many threads as there are cores, beside the pool.

## When to try again

There is nothing to try again. A new path that needs the number asks the pool.
