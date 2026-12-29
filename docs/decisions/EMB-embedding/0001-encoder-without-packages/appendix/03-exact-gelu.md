---
adr: EMB0001
appendix: 03
kind: evidence
date: 2026-12-29
commit: 7dbc468390efdc4d463a28747bb381e9cc533e84
machine: Apple M6, 16 GB, macOS 27.2
command: a small program that encodes the reference texts and times three texts with each form of GELU
---

# What the tanh form of GELU changes

## Question

The configuration of the published model names `gelu`, which is `x` times the chance that a standard normal value lies
below `x`. This crate first computed the usual approximation with a tanh, as `lattice-model-bert` does. How far does it
move the vectors from those of the published model, and what does the exact function cost?

## Change

The exact function over four lanes, without a division. For `a = |x|` it is `max(x, 0) - a * above(a)`, where `above(a)`
is the chance of a value above `a`. The eighth root of `above(a)` is nearly a polynomial, so the kernel computes a
polynomial of degree 8 and squares it three times. From 5.5 on the product is at most 1.1e-7, so `a` stops there.

## Method

The reference vectors are the five of `crates/embed/tests/fixtures/embed_parity_v1/multilingual_e5_small.json`, which
the Python package `transformers` made from the published weights in full precision. One program holds all forms and
encodes the five texts with each. Everything else in it is the same. The commit named above still has the tanh form. The
four lanes that were measured are the code that the crate took with this record, with the same constants.

The rule was set before the run: if the exact function brings the vectors at least ten times nearer to the reference,
the crate takes it, as long as a text of 293 pieces takes at most 5% longer. The text that was timed has 268 pieces.

For the time the program encodes three other texts on one thread, one form after the other, and the form that starts
changes each round. The ratio is the median over the rounds.

The kernel was also compared with the error function of the C library in `f64` for every `f32` from -16 to 16.

## Numbers

The pieces of all five texts equal those of the reference. The columns give the largest value over the five texts.

| GELU                                    | difference of a number | 1 - cosine |
| --------------------------------------- | ---------------------- | ---------- |
| tanh form                               | 1.92e-4                | 9.9e-7     |
| exact, with the C library in `f64`      | 1.49e-7                | 3.8e-13    |
| exact, the four lanes of the crate      | 1.34e-7                | 3.7e-13    |
| exact in `f64`, attention sums in `f64` | 1.17e-7                | 2.9e-13    |

Milliseconds for one text, the least and the median.

| pieces | rounds | tanh form         | exact, four lanes | exact / tanh |
| ------ | ------ | ----------------- | ----------------- | ------------ |
| 18     | 400    | 6.16 and 7.43     | 6.10 and 7.23     | 0.989        |
| 268    | 60     | 107.08 and 127.73 | 106.09 and 130.11 | 0.991        |
| 512    | 40     | 235.91 and 253.45 | 231.95 and 253.76 | 0.993        |

For every `f32` from -16 to 16 the kernel lies within 2.42e-7 of the exact value. The tanh form, computed without any
rounding to `f32`, is up to 4.73e-4 away, near 2.7.

## Outcome

It helps. The vectors are 1,400 times nearer to the reference, and the time does not grow. The crate takes the exact
function.

Two things did not help. Quotients of two polynomials for `above(a)` itself, twelve shapes with up to six powers in the
denominator, stayed at 1e-5 or worse. Attention weights that are summed in `f64` changed only the last digits of a
vector.

## Cause

The tanh form is another function. Its largest distance from GELU is about two thousand times that of the kernel, and
twelve layers pass it on. With the exact function the rest is rounding.

## Not measured

The effect on the quality of a search. A cosine that moves by 1e-6 can only reorder texts whose scores are that close.
Other models that name `gelu`, and the time on Linux and on x86-64.

## When to try again

When a model names the tanh form itself, as some do. It then needs that form, and this kernel would be the wrong one.
