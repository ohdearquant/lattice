---
adr: EMB0004
appendix: 02
kind: evidence
date: 2026-12-19
copied_from: <https://github.com/ohdearquant/lattice/pull/3474>, <https://github.com/ohdearquant/lattice/pull/3476> and the raw output of the runs on x86-64
---

# The cost of reading the weights again

## Question

How much longer does a load take when it computes a digest of the whole file of weights? And does the name slow down the
encoding itself?

## Change

Three of them, in the order in which they were measured: the name for Qwen3-Embedding, the name for `bge-small-en-v1.5`,
and a newer version of the package `sha2` that finds the SHA-256 instructions of an Arm processor by itself.

## Method

- **Encoding.** Qwen3-Embedding 0.6B on x86-64 with Linux. 8 runs in the order B H H B B H H B, where B is the code
  before and H the code with the name. The machine was idle to 99.6% or more before and after each run. The rule was a
  limit of 5%. It was written down after the results were there, so read it as a description and not as a test.
- **Load of `bge-small-en-v1.5`.** x86-64 with Linux, an i9-13900HX, 133,466,304 bytes of weights. One process loads the
  model and encodes one short text. 10 processes for each side in the order A B B A.
- **Load of Qwen3-Embedding 0.6B.** Apple M4, 1,191,586,416 bytes of weights. Each load in a process of its own. First
  six pairs with `sha2` 0.10. Later, on the same machine, six rounds with both versions of `sha2` after one load of each
  that was not counted.

## Numbers

Encoding, median milliseconds:

| text   | before | with the name | change |
| ------ | -----: | ------------: | -----: |
| short  |  18.15 |         18.15 |   0.0% |
| medium |   82.9 |          83.4 |  +0.6% |
| long   | 1225.7 |        1253.8 |  +2.3% |

Load and one short text, `bge-small-en-v1.5` on x86-64, median milliseconds: 126 without the digest and 172 with it.
That is 46 ms more. Two groups without the digest gave 126 and 125, two with it 172 and 172.

Load of Qwen3-Embedding 0.6B on the M4, median milliseconds and the range:

| name     |               `sha2` 0.10 |            `sha2` 0.11 |
| -------- | ------------------------: | ---------------------: |
| `Full`   | 2345.66 (2340.12–2354.42) | 792.84 (790.08–796.31) |
| `Header` |    383.01 (379.97–388.69) | 384.09 (381.91–387.16) |

The first series with `sha2` 0.10 gave 2,395 and 384 ms. Its first load read the file from the disk and took 3,815 ms.

## Outcome

The name covers the whole file by default. With the newer package a gigabyte of weights costs about a third of a second
on the M4, before it was 1.6 seconds. The encoding shows no difference that is larger than its own noise. In another run
on the same machine, equal code for the encoding differed by 3%.

## Cause

Version 0.10 of `sha2` uses the SHA-256 instructions of an Arm processor only if a feature is turned on that needs an
assembler. It was not turned on, so the plain code ran: 607 MB in a second. Version 0.11 asks the processor at run time
and reaches 2,915 MB in a second. On x86-64 version 0.10 asks too.

`Header` also skips the rest of the report of the load for this model. The difference of the two rows is therefore a
little more than the digest.

## Not measured

`Header` for `bge-small-en-v1.5`. A larger file, weights in several files, and the other models. The encoding on a
graphics processor. The load on x86-64 with the newer package.

## When to try again

When somebody loads a model for one text and ends the program, because then the digest is paid for each text. A digest
that is kept beside the file and checked against its size and time would be cheaper, and it would trust the file system.
