---
adr: EMB0003
appendix: 01
kind: evidence
date: 2026-11-28
copied_from: the measuring log of 2026-11-15, <https://github.com/ohdearquant/lattice/issues/2855>, and pull requests 2861 and 3029
---

# A longer window than the reference

## Question

A search over long notes did not find a note by its own first 400 characters. Does lattice give
`paraphrase-multilingual-minilm-l12-v2` the same vectors as its published program, and does it cut a text at 128 tokens
as that program does?

## Change

None at first. The weights of the model have 512 places, and its published settings say `max_seq_length: 128`. Lattice
cut at 512 and reported 128.

## Method

Lattice at commit 79ce642e against `sentence-transformers`, and against the plain model of `transformers` with the limit
at 128 and at 512. The same files, x86-64 on Linux. Five short texts of 9 to 15 tokens, a note of 729 characters, an
English paragraph of 1,271 characters, and the first 400 characters of both. The reading was fixed before the run: a
cosine of 0.99999 or more is equal, and equality with the 512 form together with more than 128 tokens means that lattice
reads too far.

## Numbers

Cosine of the vector of lattice with that of the reference:

| text                     | tokens | used by lattice | against `sentence-transformers` | against 512 tokens |
| ------------------------ | -----: | --------------: | ------------------------------: | -----------------: |
| five short texts         |   9-15 |             all |            0.999998 to 1.000000 |           the same |
| the note                 |    200 |             200 |                        0.804576 |           0.999998 |
| its first 400 characters |    117 |             117 |                        0.999999 |           0.999999 |
| the paragraph            |    290 |             290 |                        0.733039 |           0.999999 |
| its first 400 characters |     93 |              93 |                        0.999999 |           0.999999 |

Cosine of the first 400 characters with the whole text:

| text          | lattice | `sentence-transformers` |
| ------------- | ------: | ----------------------: |
| the note      |   0.795 |                   0.989 |
| the paragraph |   0.718 |                   0.993 |

After the limit went in, all six rows of the fixture reached 0.999998 or more. With the limit taken out again, the long
row alone fell to 0.733039. `all-minilm-l6-v2` has the same form with a limit of 256. There the build for the browser
still read 512 tokens when the native one had been corrected, and a text of 429 tokens gave a cosine of 0.895 between
the two.

## Outcome

Both models are cut at their published limit, in the native service and in the browser. The names of their vector spaces
changed. The fixture of the multilingual one got a text of 290 tokens.

## Cause

The limit in the table was written as advice for the caller, and the tokenizer took its own from the number of places.
The five texts of the fixture were all short, so they could not show it. The fixture itself had been made with a limit
of 512.

## Not measured

Whether the vectors up to 512 tokens are worse in a search than those up to 128. What was measured is that they are not
those of the published model and that a text lies further from its own beginning.

The time. A planned measurement was stopped before its first number.

## When to try again

When somebody wants the longer window on purpose. Then it is another model with another name for its vector space, and
it needs a test of search quality.
