---
adr: EMB0005
appendix: 03
kind: evidence
date: 2026-10-15
copied_from: the raw logs of the runs, <https://github.com/ohdearquant/lattice/pull/1934> and <https://github.com/ohdearquant/lattice/issues/1952>
---

# One core and eight

## Question

The product of this repository for x86-64 reads its second matrix again and again from slow memory. Two public Rust
crates copy it into small blocks first. How much faster is the whole encoding with such a product, on one core and on
eight?

## Change

Every product with more than one row goes to the crate `gemm` 0.18.2. First with the threads of that crate, then without
them.

## Method

A virtual machine with 8 cores of an AMD EPYC (Zen 4), 32 GiB, Linux, nothing else running. Both programs come from one
commit and differ in the feature only.

The last table was made under rules written down before: old, new, new, old is one block. Five valid blocks make a row.
A block is thrown away if the two runs of one program differ by more than 5 percent or if something else used the
machine. The interval holds 95 percent of the values when the blocks are drawn again at random.

It took three tries to get valid blocks. The first two looked at the machine four times a second. In that time three
ticks of the system clock already look like foreign work, so nearly every block was thrown away. Once a second was
enough. The limits stayed as they were.

## Numbers

The product alone, 18 shapes, one core, in billions of operations per second:

| product          | slowest shape | fastest shape |
| ---------------- | ------------: | ------------: |
| this repository  |          25.9 |          42.5 |
| `gemm`           |          91.2 |         118.1 |
| `matrixmultiply` |          82.7 |         112.4 |

One core, time of the processor for one text, in milliseconds:

| model and texts                                                  | before | `gemm` | ratio |
| ---------------------------------------------------------------- | -----: | -----: | ----: |
| all-MiniLM-L6-v2, one text of 22 tokens                          |  15.31 |   9.65 |  0.63 |
| all-MiniLM-L6-v2, one text of 210 tokens                         | 137.50 |  52.43 |  0.38 |
| all-MiniLM-L6-v2, eight texts of 22 tokens                       |  12.88 |   5.03 |  0.39 |
| all-MiniLM-L6-v2, eight texts of 210 tokens                      | 151.75 |  48.67 |  0.32 |
| paraphrase-multilingual-MiniLM-L12-v2, one text of 22 tokens     |  30.30 |  19.74 |  0.65 |
| paraphrase-multilingual-MiniLM-L12-v2, eight texts of 210 tokens | 288.00 |  94.50 |  0.33 |

Against 256 stored vectors the largest difference in a number was 0.00000024, and the ten nearest neighbours of each
text were the same.

The whole encoding, time with `gemm` against time without, with the interval:

| model               | texts at once | one core               | eight cores                |
| ------------------- | ------------: | ---------------------- | -------------------------- |
| `bge-small-en-v1.5` |             1 | 0.482 (0.479 to 0.485) | 0.481 (0.480 to 0.482)     |
| `bge-small-en-v1.5` |            32 | 0.337 (0.334 to 0.341) | **1.270** (1.259 to 1.280) |
| `bge-small-en-v1.5` |           128 | 0.310 (0.307 to 0.312) | **1.420** (1.399 to 1.441) |
| `bge-base-en-v1.5`  |             1 | 0.489 (0.486 to 0.491) | 0.910 (0.907 to 0.913)     |
| `bge-base-en-v1.5`  |            32 | 0.334 (0.330 to 0.340) | **1.643** (1.566 to 1.700) |
| `bge-base-en-v1.5`  |           128 | 0.294 (0.291 to 0.297) | **1.930** (1.897 to 1.973) |

Where the time goes, from a program with clocks built in. That program was 3 to 6 percent **faster** than the one
without them, so its shares show an order and not exact values. With 32 texts on one core the products take 92 and 96
percent before, for the small and the base model, and 88 and 94 percent with `gemm`. On eight cores they take 70 percent
before and attention 25, for the small model.

## Outcome

On one core the gain is large everywhere. On eight cores with many texts it is a loss of 27 to 93 percent. The crate
went in as a feature that is off (D3).

With the threads of `gemm` the loss would be a gain: an earlier run with eight threads read 1.64 and 1.83 times as fast
for `bge-small-en-v1.5`. They could not be used. Each thread made a buffer of its own in every call, 64 in 8 calls, and
one for a call was the limit.

## Cause

The product of this repository uses eight cores, and `gemm` without its threads uses one. With `gemm` the cores together
are busy for 28 to 35 percent of the time they were busy before, and the work still ends later, because seven cores have
nothing to do. With one text at a time most products are too small to be split, so both use one core and the better
product wins.

Why the program with clocks was faster is not known. The same program against itself gave 1.0008, so it is not the order
of the runs.

## Not measured

Real texts: the lengths were drawn at random, 1 to 256 tokens. Other processors, and machines on which others work too.
The product on wider registers (AVX-512), which this version of the crate has only for a compiler that is not released.

## When to try again

When `gemm` can share out its work inside the limit for allocations, or when a product of our own can. The bold rows are
the ones it has to win.
