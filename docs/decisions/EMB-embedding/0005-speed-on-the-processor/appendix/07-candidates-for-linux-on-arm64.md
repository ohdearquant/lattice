---
adr: EMB0005
appendix: 07
kind: evidence
date: 2026-12-26
copied_from: <https://github.com/ohdearquant/lattice/pull/3907>
---

# Candidates for Linux on arm64

## Question

Which changes are worth measuring for a small encoder that runs in a Linux guest on an Apple computer?

## Change

Three candidates, all compiled and none of them on: documents on several threads, products that split their rows or
columns, and the crate `gemm`.

## Method

This was a first choice and not a Linux measurement. The code that Linux runs was compiled for macOS, on a busy Apple
M6. The model was `bge-small-en-v1.5` with a made-up output, and the work was to score 50 passages of 24, 100 and 200
words.

## Numbers

| candidate                 | time against the ordinary way |
| ------------------------- | ----------------------------: |
| `gemm`, one thread        |                  0.50 to 0.63 |
| documents on four threads |                  0.34 to 0.37 |

No score moved by more than 0.00000036, and no order changed.

These limits were written down for the guest before any number from it existed. They are for 12 layers of width 384
unless the row says otherwise.

| check                                        | limit                    |
| -------------------------------------------- | ------------------------ |
| score 50 passages of 100 words, four threads | at most 600 ms           |
| the same with 6 layers                       | at most 300 ms           |
| embed a text of 24 words, one thread         | at most 10 ms            |
| order of the passages                        | unchanged                |
| any score                                    | moves by at most 0.00001 |

## Outcome

The candidates are in the code. The limits were not tried, so nothing is switched on for Linux on arm64 (D4).

## Cause

None is known beyond what the table says. It gives an order of the candidates.

## Not measured

Linux itself, for all three. The split products on arm64 on any system.

## When to try again

On a quiet Linux machine with arm64. A small board needs its own run, because it becomes warm and slows down.
