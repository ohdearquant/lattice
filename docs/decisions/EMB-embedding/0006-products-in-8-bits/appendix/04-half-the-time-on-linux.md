---
adr: EMB0006
appendix: 04
kind: evidence
date: 2026-12-29
copied_from: the raw log of the run, with programs from the commits 968d2d458568e7235da9eacfa5ab610c676e438f and 3b750d32df244df53e34b8b96c9be48fbded94c5
---

# Half the time on Linux

## Question

The run was made for another question: is the new 32-bit product of this repository faster on Linux on arm64? The 8-bit
products ran beside it. How long does a whole encoding take with them?

## Change

Three programs: the old 32-bit product, the new one, and the new one with the two feed-forward products in 8 bits.

## Method

A virtual machine with Linux 6.18 on arm64, 8 processors, on a computer with an Apple M5 Pro. The model is
`multilingual-e5-small`, with twelve layers of width 384. The program is `crates/models/bert/examples/encoder_cost.rs`.
For each single text it encodes once without timing and gives the median of 21 repeats of the same text. For the batches
it does the same with 5 repeats. A batch is two documents, 16 times each. Its time includes the start and the end of the
threads. The table has that time divided by 32. That is the time for each text when many come at once, and not how long
one text waits.

One process at a time: four for each 32-bit product and two for 8 bits, mixed. The load of the machine at each start was
between 1.15 and 1.65, left by the process before. It was written down before the run that the 8-bit rows decide
nothing, because they change the vectors.

## Numbers

Median over the processes in milliseconds. The ratio is 8 bits against the new 32-bit product.

| text                                | old, 32 bits | new, 32 bits | 8 bits | ratio |
| ----------------------------------- | -----------: | -----------: | -----: | ----: |
| question of 12 tokens               |        12.26 |         5.84 |   2.88 |  0.49 |
| question of 17 tokens               |        17.99 |         9.44 |   4.62 |  0.49 |
| document of 205 tokens              |       228.07 |       110.84 |  61.55 |  0.56 |
| document of 293 tokens              |       336.99 |       166.66 |  96.84 |  0.58 |
| batch of 32, one thread, for each   |       311.20 |       162.28 |  85.79 |  0.53 |
| batch of 32, four threads, for each |        81.73 |        41.96 |  22.72 |  0.54 |

The two processes in 8 bits differed by at most 1.4 percent. At the end of a run the program held 614,764 kB with 32
bits and 624,084 kB with 8 bits.

Four scores between two questions and two documents moved by 0.0030 at most: from 0.6778 to 0.6748.

## Outcome

With this model 8 bits take about half the time of the new 32-bit product. It is the only speed on Linux that is known
for them. The model is not accepted for 8 bits (D6), so the gain cannot be used for it.

## Cause

The parts were not timed. At most two thirds of the multiplications run in 8 bits, and that part is much faster
([appendix 05](05-the-products-alone.md)). With a longer text the products of attention, which stay in 32 bits, become a
larger part.

## Not measured

The models that passed the test of quality. The three limits of EMB0005, which are about other texts and about sorting
50 passages again. A machine without a virtual one between, and a small board. Why the old product became slower during
the run, from 17.0 to 18.1 ms for the longer question, was not looked for.

## When to try again

With `bge-small-en-v1.5` and the re-ranking model, against the three limits.
