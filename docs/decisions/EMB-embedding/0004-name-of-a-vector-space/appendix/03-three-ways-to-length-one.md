---
adr: EMB0004
appendix: 03
kind: evidence
date: 2026-12-22
copied_from: <https://github.com/ohdearquant/lattice/pull/3631>, <https://github.com/ohdearquant/lattice/pull/3637>, <https://github.com/ohdearquant/lattice/pull/3640> and <https://github.com/ohdearquant/lattice/pull/3645>
---

# Three ways to length one

## Question

A store computes the vector of a text again after a year and gets other bytes. Where does the difference come from, and
can it be taken away?

## Change

A normalization that adds the squares one after the other in 64-bit numbers, beside the ordinary one that uses NEON,
AVX2 or plain code, whichever the processor has.

## Method

One Apple silicon computer, release builds.

- **The last step alone.** 2,000 vectors for each length, each value drawn evenly from -0.02 to 0.02. Every vector went
  through the NEON code, the plain code and the ordered code.
- **The layers before it.** `bge-small-en-v1.5` on the CPU, 32 texts of 6 to 107 tokens. The same texts alone and in
  batches of 1, 2, 8 and 32, in both orders, and again in a second run. As a check of the comparison, one bit was
  changed on purpose, and it was found.
- **The time.** An Apple M4, Criterion in its quick mode, three rounds.
- **EmbeddingGemma 2.** This model has a normalization of its own in 64-bit numbers. It was compared with the ordered
  one on 773 pieces of vectors with 296,712 numbers.

## Numbers

NEON against the plain code. A step is the distance to the next 32-bit number.

| numbers in a vector | vectors that differ, of 2,000 | largest difference in steps |
| ------------------: | ----------------------------: | --------------------------: |
|                 384 |                         1,386 |                          10 |
|                 768 |                         1,626 |                          16 |
|               1,024 |                         1,642 |                          15 |
|               2,560 |                         1,803 |                          27 |
|               4,096 |                         1,829 |                          32 |

The ordered code is at most 3 steps away from NEON and up to 30 from the plain code. It equals neither of them.

The layers of `bge-small-en-v1.5` gave the same bits in every arrangement.

| numbers in a vector | ordinary, ns | ordered, ns | ratio |
| ------------------: | -----------: | ----------: | ----: |
|                 384 |         57.4 |       341.4 |   5.9 |
|               1,024 |        144.4 |       910.5 |   6.3 |
|               4,096 |        436.1 |      3761.7 |   8.6 |

The normalization of EmbeddingGemma 2 and the ordered one gave the same bits in all 773 pieces.

## Outcome

On one computer the layers are stable, and the last step is what changes with the instructions. The ordered way takes
that away. It went in as a choice with a name of its own. The ordinary way stays the default.

The ordered way is six to nine times slower, and that is a third of a microsecond for a vector of 384 numbers. A text
takes more than a thousand times as long, so the time is no reason against it. The reason to keep the default is that
every stored vector would have to be computed again.

## Cause

The sum of 32-bit numbers depends on the order in which they are added, because each addition rounds. NEON, AVX2 and the
plain code add in three different orders.

## Not measured

The layers on another path through the processor: AVX2, or the plain code. The graphics processor against the processor
for Qwen3-Embedding and EmbeddingGemma 2. So the ordered way alone does not promise equal bytes on two computers.

That EmbeddingGemma 2 agrees on 773 pieces does not show that it agrees on all. It keeps its own name.

## When to try again

When an application needs equal bytes across computers. Measure the layers first, with the same file on two processors.
If they differ, the last step does not matter.
