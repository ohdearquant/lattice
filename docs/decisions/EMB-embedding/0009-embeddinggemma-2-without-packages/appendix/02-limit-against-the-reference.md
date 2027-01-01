---
adr: EMB0009
appendix: 02
kind: evidence
date: 2027-01-01
copied_from: null
---

# The limit against the reference

## Question

How far may one number of a vector lie from the published model before it counts as an error of this crate?

## Change

The reference alone, computed in 32 and in 64 bits. No vector of this crate was compared before the limit was written
here.

## Method

- What is compared later: the 512 numbers that the encoder returns for a text, against the same 512 numbers of the
  reference in 32 bits. Both vectors have length one.
- The mean of the reference runs over every piece, both marks and the words before the text included. The first 512 of
  its 768 numbers are kept and divided by their length.
- The limit is an absolute difference for each number. It is not relative and not an average over the vector. One number
  above it is enough to fail.
- For the limit, 64 texts of up to 2,048 pieces were computed twice.

| part           | version                                                                        |
| -------------- | ------------------------------------------------------------------------------ |
| `transformers` | commit `bca8e2bce57fcb10b418a54c37b8585d35449c16`                              |
| weights        | `google/embeddinggemma-2`, revision `f9972ac22e696a105c482202646979e33e4b5a1e` |
| `torch`        | 2.11.0, on the processor, one thread                                           |
| `tokenizers`   | 0.23.3                                                                         |
| attention      | `eager`                                                                        |
| calls          | one text each, no padding, no automatic change of precision, evaluation mode   |

Some steps of `transformers` compute in 32 bits also when the model is loaded in 64 bits: the normalization by the root
mean square, the angles of the positions, the softmax of the attention, and the factor on the rows of the words. They
were left as they are. Rounding that both runs share does not show in their difference, so the limit may come out too
small, but not too large.

## Numbers

|                                             |    value |
| ------------------------------------------- | -------: |
| numbers compared                            |   32,768 |
| largest difference between the two runs     |  2.51e-7 |
| times four                                  |  1.01e-6 |
| rounded up to one digit, **the limit**      | **2e-6** |
| above this the reference is looked at first |     1e-5 |

## Outcome

The limit is 2e-6. A difference above it is reported as it is, and its cause is found before the limit, the reference or
the code changes.

## Cause

Rounding, in the two runs of the same package.

## Not measured

- The comparison with 2,048 other texts. It had not run when this was written.
- The worst difference of those 2,048 texts. That is one reason for the factor of four.
- How good the vectors are for a search.

## When to try again

With another revision of the weights, another version of `transformers`, or another way to end the vector.
