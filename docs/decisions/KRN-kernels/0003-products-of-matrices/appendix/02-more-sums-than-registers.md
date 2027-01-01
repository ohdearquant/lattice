---
adr: KRN0003
appendix: 02
kind: evidence
date: 2026-12-29
copied_from: <https://github.com/ohdearquant/lattice/pull/2896>, <https://github.com/ohdearquant/lattice/pull/3996>, and the notes of 2026-10-12 on the kernel for AVX2
---

# More sums than registers

## Question

Our products on Linux reached about a third of the speed of two public Rust crates on one core (EMB0005, appendix 03).
What does the inner loop do with its time?

## Change

A tile multiplies 4 rows by 8 columns at once, so it keeps 32 sums. Each of them fills a register.

| processor        | registers | values in use at once, old loop | new blocks                   | values in use at once, one block |
| ---------------- | --------: | ------------------------------: | ---------------------------- | -------------------------------: |
| x86-64 with AVX2 |        16 |                              41 | four of 2 rows and 4 columns |                               13 |
| arm64 with NEON  |        32 |                              41 | two of 4 rows and 4 columns  |                               21 |

These are counts from the source: the sums, and the numbers that are read for them. The order of the additions in each
sum did not change. In the kernel for NEON, instructions that fetch numbers ahead and a second copy of the loop were
removed as well.

## Method

x86-64: an AMD Ryzen 7 PRO 8700GE with Linux. The product alone, in the short mode of the benchmark tool, old, new, new,
old. Then the same program against itself.

arm64: a virtual machine with Linux and 8 processors on a computer with an Apple M5 Pro. A whole encoding with
`multilingual-e5-small`, four processes for each program in turn, and the median of them.

## Numbers

The product on x86-64:

| rows, numbers in a row, columns |     before |    after |  change | the program against itself |
| ------------------------------- | ---------: | -------: | ------: | -------------------------: |
| 16, 384, 384                    |   134.9 µs |  64.5 µs | -52.2 % |                     -3.3 % |
| 16, 384, 1,536                  |   549.2 µs | 265.2 µs | -51.7 % |                     -3.8 % |
| 16, 1,536, 384                  |   498.5 µs | 252.4 µs | -49.4 % |                     -0.8 % |
| 128, 384, 384                   | 1,064.5 µs | 504.7 µs | -52.6 % |                     +0.3 % |

Scoring with a language model of 0.8 billion weights on the same machine took 0.92 of the time, the median of three
pairs. Three more pairs were thrown away because of other work on the machine.

The whole encoding on arm64:

| text                   |    before |     after | ratio |
| ---------------------- | --------: | --------: | ----: |
| question of 12 tokens  |  12.26 ms |   5.84 ms | 0.476 |
| question of 17 tokens  |  17.99 ms |   9.44 ms | 0.525 |
| document of 205 tokens | 228.07 ms | 110.84 ms | 0.486 |
| document of 293 tokens | 336.99 ms | 166.66 ms | 0.495 |

The old program itself drifted between 17.0 and 18.1 milliseconds for the question of 17 tokens.

Old and new gave the same bits in every product that was compared. The 123,540 on arm64 were compared on another Apple
processor, with the code that runs under Linux.

## Outcome

Both kernels were replaced. The second one came five weeks after the first, although it had the same fault and a comment
in the first one said that both were built alike.

## Cause

On arm64 the machine code for Linux was read. One pass of the old loop read 41 registers from memory and wrote 40. The
new loop does neither. On x86-64 the count comes from the source, and the machine code was not read.

## Not measured

The two public crates against the new kernel. Our numbers against them are from before this change.

## When to try again

For each new kernel: count the sums and the numbers that are read, and look for stores in the inner loop.
