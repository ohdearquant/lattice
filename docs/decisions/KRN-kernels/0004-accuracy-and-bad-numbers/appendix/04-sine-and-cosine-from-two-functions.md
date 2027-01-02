---
adr: KRN0004
appendix: 04
kind: evidence
date: 2026-10-31
copied_from: <https://github.com/ohdearquant/lattice/pull/2521>, <https://github.com/ohdearquant/lattice/issues/2522> and <https://github.com/ohdearquant/lattice/issues/2523>
---

# Sine and cosine from two functions

## Question

A test builds the table of positions in two ways that are the same by definition, and asks for equal bits. On a newer
version of macOS it failed. Nothing in our code had changed.

## Change

Both tables now call one small function for each angle, and the compiler may not copy it into the callers.

## Method

Both tables were compared bit by bit, and the calls in the finished program were read. The cost of five tables was
measured on arm64, six times for each program, in turns. A whole model, Gemma 4 E2B, was run on Linux with x86-64,
fourteen times for each program. It read a prompt and wrote two words, so nearly all of its time is reading.

## Numbers

For three of 576 angles the two functions of the library differ in the last bit. At one of them the function for the
cosine alone gave 0.9999991, and the function for sine and cosine together 0.99999905.

| table                         |   before |    after | ratio |
| ----------------------------- | -------: | -------: | ----: |
| Gemma 4, local, 1 position    |   374 ns |   465 ns |  1.24 |
| Gemma 4, global, 1 position   |   523 ns |   704 ns |  1.35 |
| Gemma 4, local, 512 positions |   227 µs |   262 µs |  1.16 |
| ERNIE-4.5, 1 position         | 1,039 ns | 1,086 ns |  1.04 |
| ERNIE-4.5, 1,024 positions    |   621 µs |   661 µs |  1.06 |

A whole call of the model took as long as before (0.996 and 0.997 in its two ways of running).

## Outcome

The shared function stays. Two other ways were tried:

- One function for a whole row of the table. It was seen to contain both calls, so it promises nothing.
- The same function for each angle, with the loops around it rewritten. Gemma 4 gained nothing, and one table of
  ERNIE-4.5 became 14 percent slower than at the start.

## Cause

The system library has one function for both values and one for each. The compiler chooses between them at every place
where the code asks for a sine and a cosine, after it has copied small functions into their callers. Two equal lines can
end up with different calls. On Linux the test did not fail.

## Not measured

Whether a last bit in this table ever changes a written word.

## When to try again

With a sine and cosine of our own, which would be the same everywhere and could compute several angles at once.
