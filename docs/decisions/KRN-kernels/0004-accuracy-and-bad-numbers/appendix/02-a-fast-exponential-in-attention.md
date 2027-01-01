---
adr: KRN0004
appendix: 02
kind: evidence
date: 2026-11-08
copied_from: the notes of the runs, <https://github.com/ohdearquant/lattice/pull/2234>, <https://github.com/ohdearquant/lattice/pull/2516>, <https://github.com/ohdearquant/lattice/issues/2517>, <https://github.com/ohdearquant/lattice/issues/2746>, <https://github.com/ohdearquant/lattice/pull/2756>, <https://github.com/ohdearquant/lattice/pull/3000> and <https://github.com/ohdearquant/lattice/pull/3001>
---

# A fast exponential in attention

## Question

The vectors of our encoders were a little different from those of the reference program: a cosine of 0.99987 for
`bge-small-en-v1.5` and 0.99990 for `all-MiniLM-L6-v2`. Everything had been explained by rounding. Was it?

## Change

The exponential in attention wrote into the bits of a number. It was replaced by a polynomial, in several steps.

## Method

Each candidate was compared with the function in 64 bits, and the finished vectors with sentence-transformers. Times of
the softmax are for a square of 128 or 512 scores a side. They were taken in the order old, new, new, old. The processor
was an i9-13900HX, if nothing else is said.

## Numbers

**What it was not.** The exact GELU was the first suspect. It was tried on 51 texts against another reference, ONNX
Runtime without padding. The smallest cosine of `bge-small-en-v1.5` rose by 0.0000068, from 0.9998489, and that of
`all-MiniLM-L6-v2` by 0.0000072, from 0.9998686. That is a twentieth of the gap.

**What it was.** With an exact exponential the cosine with sentence-transformers, over five texts for each model, rose
to 0.9999989 and 0.9999990.

The coarse exponential is 1.000 to 1.061 times the true one for inputs between −10 and 0. If the factor were the same
everywhere, dividing by the sum would remove it. It is not.

| exponential                         |                   error at most | time of the softmax, 128 and 512                                                                            |
| ----------------------------------- | ------------------------------: | ----------------------------------------------------------------------------------------------------------- |
| writing into the bits               |                     6.1 percent | the base                                                                                                    |
| polynomial of degree 6, without FMA | 0.00002 in the finished weights | +124 and +136 percent                                                                                       |
| polynomial of degree 5, with FMA    |                        0.000005 | +62 and +65 percent                                                                                         |
| other coefficients, degree 4, FMA   |                        0.000005 | 6.2 and 7.1 percent less than degree 5, on a Ryzen with Zen 4, and 2.0 and 8.2 percent less in a second run |

In a benchmark that runs the twelve layers of an encoder the polynomial of degree 5 cost 3.5 percent with 512 tokens
(2.0 to 5.0). Worked out from the softmax alone it would be 2.4. With 128 tokens there was no difference. The step to
degree 4 was not visible in a whole encoding.

On arm64, degree 4 made the softmax 8.4 and 7.5 percent faster than degree 5. A second kernel computes the attention of
one new word at a time. There the step from the coarse exponential to the polynomial cost 0.8 to 3.0 percent of the
whole kernel in a first trial, and 1.1 to 1.5 percent in the version that was taken.

**The limit that had let it pass.** The test against the reference asked for 0.9990. With 0.99999 all four encoders fail
with the old exponential (0.999868 to 0.999938) and pass with the new one (at least 0.999998).

## Outcome

The polynomial of degree 4 runs with NEON and with AVX2 and FMA, the one of degree 5 with AVX2 alone. The limit is
0.99999.

An earlier note said that degree 4 was impossible, with an error of up to 0.000059. That was worked out for the
coefficients of the Taylor series, not measured. Coefficients that spread the error evenly over the range need one step
less for the same accuracy.

## Cause

Attention divides each weight by the sum of the row. An error that depends on the input stays in the result. In twelve
layers it adds up.

## Not measured

Three runs had to be thrown away before the numbers above. The first did not find the compiler. In the next two, both
programs had been built into the same folder, so the "old" one contained the new code the second time. One of these also
used fast and slow cores mixed.

In the valid runs on the i9 a control row moved by up to 29 percent, although the change could not reach it. In the rows
of the softmax the order of the runs made at most 4.9 percent. That is no test of how well they repeat. So the size of
the cost is known roughly and its direction for certain. The cost on arm64 of the first step, from the coarse
exponential to degree 5, was measured only later, between version 0.14.0 and the state of that day, as about 2.1 times.

Whether the quality of a search changes between 0.99987 and 0.99999 was not measured.

## When to try again

Not with a coarser exponential. A faster one of the same accuracy is welcome.
