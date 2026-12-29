---
adr: EMB0001
appendix: 04
kind: evidence
date: 2026-12-29
commit: 7dbc468390efdc4d463a28747bb381e9cc533e84
machine: Apple M6, 16 GB, macOS 27.2
command: a small program that divides each text with this crate and with the `tokenizers` crate and compares the pieces
---

# The pieces against the published tokenizer

## Question

The `tokenizer.json` of the model is made for the `tokenizers` library. Does this crate give the same pieces as that
library, and where it does not, why?

## Change

The crate looks for the way to divide a text whose scores have the largest sum. These sums are now `f64`. At first they
were `f32`, as in `lattice-tokenizer`.

## Method

Version 0.22.2 of the `tokenizers` crate with the `tokenizer.json` of the model. The texts are the documents and the
questions of two English collections of BEIR, ArguAna and the android part of CQADupStack, and 1,226 built texts, nearly
all of them one letter or sign 2 to 39 times. Each text starts with `passage:` and one space. The program compares all
pieces of a text, and then the first 510, which are the ones that the model gets.

The commit named above still has the sums in `f32`. The sums in `f64` that were compared are the code that the crate
took with this record.

## Numbers

| texts              | number | pieces    | other pieces, `f32` | other pieces, `f64` | one piece less at the end |
| ------------------ | ------ | --------- | ------------------- | ------------------- | ------------------------- |
| ArguAna, documents | 8,674  | 1,996,952 | 2                   | 0                   | 2                         |
| ArguAna, questions | 1,406  | 376,726   | 0                   | 0                   | 1                         |
| android, documents | 22,998 | 3,541,976 | 6                   | 0                   | 2                         |
| android, questions | 699    | 9,977     | 0                   | 0                   | 0                         |
| built              | 1,226  | 12,022    | 80                  | 0                   | 0                         |

In `f32` three of the six android documents differ only after piece 510.

The last column counts texts with a space at their end, or with a character there that the normalization turns into a
space, such as U+200B. The library gives one more piece for it, and this crate gives none in either form.

## Outcome

It helps. With sums in `f64` all 35,003 texts have the pieces of the library, up to the piece for a space at the end.
The crate takes `f64`.

The piece for a space at the end stays out. The reference pieces that the Python package `transformers` gave for a text
with three spaces at its end do not have it either.

One thing did not help: sums in `f32` that start again at every word. They changed the pieces of 117 of the 33,777 real
texts, where only 8 needed a change.

## Cause

After some hundred pieces a sum in `f32` has no digits left for a small difference between two scores. Two ways to
divide a word then come out equal or in the wrong order, and the pieces of a word depend on the text before it. In the
built texts two ways often have the same pieces in another order. Their sums are equal, and the rounding decides.

## Not measured

How far a vector moves when a word of a long text has other pieces. Texts in other languages than English. The time that
sums in `f64` take.

## When to try again

When another model is converted, or when the model gets a new `tokenizer.json`.
