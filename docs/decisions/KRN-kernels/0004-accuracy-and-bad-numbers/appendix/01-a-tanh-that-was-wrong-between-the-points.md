---
adr: KRN0004
appendix: 01
kind: evidence
date: 2026-10-08
copied_from: the notes of the runs, <https://github.com/ohdearquant/lattice/issues/1843> and <https://github.com/ohdearquant/lattice/pull/1845>
---

# A tanh that was wrong between the points

## Question

The activation GELU needs the hyperbolic tangent. Ours was a short formula with the comment "error below 0.00004". Is
that true everywhere?

## Change

The old formula was compared with the function in 64 bits over its whole range. Then it was replaced by a longer one: a
polynomial of degree 13 divided by one of degree 6, with its input cut at 9.

## Method

The error was taken at small steps and its largest value noted for each part of the range. The time was measured on
arm64 and with the whole model `bge-small-en-v1.5`, in the order old, new, new, old. Limits were written down first: at
most 25 percent more for the function alone.

## Numbers

| input    | largest error of the old formula, plain form |
| -------- | -------------------------------------------: |
| 0 to 3   |                                   0.00000094 |
| 3 to 4   |                                     0.000015 |
| 4 to 5   |                                      0.00010 |
| 5 to 6   |                                      0.00041 |
| 6 to 8   |                                       0.0027 |
| 8 to 10  |                                       0.0092 |
| above 10 |                         less than 0.00000001 |

In the GELU that became 0.00085 at 4.2 and 0.025 at 5.418, just before the cut. In the sweep the new plain form is off
by at most 0.00000035, and the GELU by 0.00000072 between −8 and 8. The new form for AVX2 differs from the plain one by
at most 0.00000042.

The old forms for NEON and AVX2 were better than the plain one, by luck. The formula gives more than 1 from about 5 on,
and these two cut their result at 1. Worked out from the formula, that leaves an error of at most 0.0001 near 5, and of
0.00018 in the GELU at 3.79. So the 0.025 could only come from the plain form. On a processor with one of these kernels
that form still computed the few numbers at the end of a row that do not fill a register.

The old tests looked at inputs up to 3, and at 5 and 10 alone. Nothing between 5 and 10 was ever tried, and that is
where the error was largest.

| what was timed                       |    old to new |
| ------------------------------------ | ------------: |
| GELU of 4,096 numbers                | +31.9 percent |
| GELU of 896 numbers                  | +31.8 percent |
| one text of 5 tokens, whole encoding |  −0.6 percent |
| one text of 30 tokens                |  +1.2 percent |
| one text of 100 tokens               |  +2.6 percent |
| 8 texts at once                      |  +3.6 percent |
| a batch of short and long texts      |  +4.3 percent |

## Outcome

The longer formula missed the limit of 25 percent. The plan for that case was to look for a cheaper one that is exact
enough. One was found, with degree 9 over degree 6 and an error of 0.0000005. Its own limit was 15 percent, and the note
said that the longer formula stays if it misses. It cost 18 percent, and infinity gave 0.99999964 in place of 1. So the
longer formula stayed. Going back to the old one was no choice, because it was wrong.

The old kernel for AVX2 also gave −1 for a NaN. All forms give NaN now.

## Cause

The formula was made to fit near zero. Further out it drifts away, until the cut at 10 hides it. The comment gave the
error near zero.

## Not measured

On x86-64 only the accuracy was tested, not the time. During one of the two runs with the new formula another program
used a core, so the times of whole encodings are rather too high than too low. The comparison of finished vectors with
the reference program did not move in the digits it prints.

## When to try again

If the GELU becomes a visible part of an encoding. `lattice-encoder` computes the exact GELU in another way.
