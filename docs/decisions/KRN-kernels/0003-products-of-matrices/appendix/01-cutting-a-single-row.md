---
adr: KRN0003
appendix: 01
kind: evidence
date: 2026-10-12
copied_from: the raw logs of the runs, <https://github.com/ohdearquant/lattice/issues/1930>, <https://github.com/ohdearquant/lattice/pull/1931> and <https://github.com/ohdearquant/lattice/pull/1817>
---

# Cutting a single row

## Question

A language model multiplies one row at a time while it writes. On a machine with eight cores it used one of them. From
which size on does it pay to cut the weight matrix into parts and give each core one?

## Change

The results of a single row are shared out in groups of at least 16. Each group is computed by the same kernel as
before.

## Method

A virtual machine with 8 cores of an AMD EPYC (Zen 4) and Linux, nothing else running. The weights were read from a
buffer of 512 MiB, so they were never in the cache, as in a real model. Order: whole, cut, cut, whole. The ratio
compares the medians of both.

The rule was written down before. A size gains if the cut product takes at most 0.90 of the time, and if the two runs of
the whole product differ by at most 10 percent. The limit is twice the smallest size from which every larger one gains,
at 2, 4 and 8 threads. This counts rows of 1,024 numbers. For rows of 3,584 there was a prediction of its own.

The effect on a whole model was measured with Qwen3.5-0.8B: 512 tokens read, 64 written, two runs in the order old, new,
new, old.

## Numbers

Time of the cut product against the whole one. Below 1 the cut wins.

| numbers in a row | weight rows | multiplications | 2 threads | 4 threads | 8 threads |
| ---------------: | ----------: | --------------: | --------: | --------: | --------: |
|            1,024 |          16 |          16,384 |      4.59 |      6.18 |      8.65 |
|            1,024 |          32 |          32,768 |      3.35 |      2.45 |      4.29 |
|            1,024 |          64 |          65,536 |      2.11 |      1.48 |      2.20 |
|            1,024 |         128 |         131,072 |      1.20 |      1.19 |      1.07 |
|            3,584 |          64 |         229,376 |      0.93 |      0.83 |      1.06 |
|            1,024 |         256 |         262,144 |      0.89 |      0.77 |      0.73 |
|            1,024 |         512 |         524,288 |      0.71 |      0.63 |      0.53 |
|            3,584 |         256 |         917,504 |      0.67 |      0.54 |      0.38 |
|            1,024 |       1,024 |       1,048,576 |      0.61 |      0.60 |      0.60 |
|            1,024 |       2,048 |       2,097,152 |      0.57 |      0.72 |      0.52 |
|            3,584 |       1,024 |       3,670,016 |      0.66 |      0.41 |      0.37 |
|            1,024 |       4,096 |       4,194,304 |      0.56 |      0.54 |      0.41 |

All 36 products had the same bits cut and whole.

The whole model, in tokens per second:

| what    | threads | before | after |
| ------- | ------: | -----: | ----: |
| writing |       8 |   9.07 | 15.46 |
| writing |       1 |   8.96 |  8.94 |
| reading |       8 |  71.80 | 70.97 |
| reading |       1 |  29.29 | 28.72 |

The slowest new run wrote 1.57 times as fast as the fastest old one. The words were the same. The first two runs of the
new program with eight threads differed by 13 percent, so the whole set was repeated, and the table holds both.

The limit for several rows is older, from 2026-10-04, and was measured on another x86-64 machine with 16 threads.
Reading 512 tokens with the same model took 5.77 seconds in place of 14.08. With one thread the ratio was 1.03. Three
runs before that one were thrown away, because the machine was busy and the unchanged program moved too much.

## Outcome

A single row is cut from 524,288 multiplications on, which is twice 262,144.

By the rule as it was written there would be no limit at all. In six of the large cells with rows of 1,024 numbers the
two runs of the whole product differed by more than 10 percent, by 23 percent at most. With rows of 3,584 it happened in
two more. Even against the faster of the two, those cells take at most 0.80 of the time. So the ratio alone was used.
That was decided after the numbers were known.

## Cause

Handing out the work takes between 10 and 17 microseconds here. The smallest product takes 2.

With 64 weight rows there are only four groups of 16, so eight threads cannot all have one. That explains the row with
3,584 numbers that did not gain at eight threads. It was not checked.

## Not measured

Other processors. A benchmark that runs a whole made-up model step could not run on this machine, because it stopped in
a check of its own before the first timing. Rows of a search benchmark that this change cannot reach moved by +20 and by
-14 percent in the same run, so short benchmarks on this machine say nothing about changes of that size.

## When to try again

When the kernel for a single row gets much faster, or the pool hands out work in another way.
