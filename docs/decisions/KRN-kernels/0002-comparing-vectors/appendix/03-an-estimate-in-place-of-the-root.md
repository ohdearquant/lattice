---
adr: KRN0002
appendix: 03
kind: evidence
date: 2026-06-23
copied_from: <https://github.com/ohdearquant/lattice/issues/149> and <https://github.com/ohdearquant/lattice/pull/232>
---

# An estimate in place of the root

## Question

Scaling a vector to length one needs one square root and one division. NEON can estimate the result of both and improve
the estimate in small steps. Is that faster, and exact enough?

## Change

The estimate with one step was tried first, then with two steps.

## Method

Apple silicon, the program before and after the change, the short mode of the benchmark. The result was compared with
the plain form, number by number.

## Numbers

| length of the vector |   before |    after | said by the benchmark      |
| -------------------: | -------: | -------: | -------------------------- |
|                  384 |  69.2 ns |  70.0 ns | no change                  |
|                  768 | 133.7 ns | 121.6 ns | 9.1 percent less           |
|                1,024 | 164.4 ns | 166.7 ns | no change                  |
|                1,536 | 254.1 ns | 238.0 ns | less, and within its noise |

One step was not exact enough. A test with random vectors failed at 385 numbers, where the length after scaling was off
by more than 0.00001. With two steps the largest difference to the plain form was 0.00000003.

## Outcome

Two steps are used. The gain is small, and it was seen for one length out of four.

A review then found a case that the tests had left out. If the square of the length is a tiny positive number, the two
steps can end in a result that is not finite. The kernel now looks at the result and takes the plain root in that case.

## Cause

The root is computed once for a whole vector. Most of the time goes into the two passes over the numbers, and those did
not change.

## Not measured

Against a control of the same program with itself. One row of four at the edge of significance can be chance, so the
gain is not proven.

## When to try again

Not for speed. If the code has to become simpler, the plain root is the first thing to go back to.
