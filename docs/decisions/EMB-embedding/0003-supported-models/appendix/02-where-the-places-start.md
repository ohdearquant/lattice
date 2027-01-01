---
adr: EMB0003
appendix: 02
kind: evidence
date: 2026-11-15
copied_from: the measuring log of 2026-11-15 and <https://github.com/ohdearquant/lattice/pull/2854>
---

# Where the places start

## Question

`multilingual-e5-base` was on the list without a fixture. Does it give the vectors of the published model?

## Change

None at first. Reading the code raised the doubt: lattice gave the first token the first row of the table of places. The
RoBERTa family, to which this model belongs, starts at the row after the padding token, which is the third. The smaller
`multilingual-e5-small` is a BERT model and starts at the first.

## Method

Five texts, the published program of `transformers` as the reference, and the same program told to start at the first
row as a second column. Linux on x86-64. Written down before the run: a cosine below 0.99 on one text confirms the
fault, and a correction has to reach 0.99999.

## Numbers

| text | against the reference | against the reference started at the first row |
| ---- | --------------------: | ---------------------------------------------: |
| 1    |                0.8175 |                                0.99999 or more |
| 2    |                0.9136 |                                0.99999 or more |
| 3    |                0.9576 |                                0.99999 or more |
| 4    |                0.9389 |                                0.99999 or more |
| 5    |                0.9267 |                                0.99999 or more |

With the start corrected the lowest cosine was 0.999993 and the largest difference of one number 0.00044. Each part of
the correction was taken out again on its own, and all five texts failed each time with 0.817 at the lowest.

The smaller model was the control. Four of its five texts gave 0.999999. The one with many spaces gave 0.9657 in both
columns, because the current tokenizer of the reference keeps a mark for the space at the end and the fixture, made
earlier, does not. It has nothing to do with the places.

## Outcome

The start comes from `config.json`. A kind of model that the code does not know is refused. The service now fetches
`config.json` with the weights and refuses to load without it, because the weights alone do not say how the places are
counted. The name of the vector space changed.

## Cause

The model was added to the list because its small sister worked. No comparison was made.

## Not measured

What the fault did to a search. The time of the corrected path, which adds one number per token.

## When to try again

Before another model of the RoBERTa family is added: compare first.
