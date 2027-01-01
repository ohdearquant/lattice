---
adr: EMB0006
appendix: 06
kind: specification
date: 2026-12-31
---

# The arithmetic

The code is `crates/compute/src/forward/cpu/q8_projection.rs`. A change of this page and of the code go together, and it
needs the test of quality again.

## The product

For an input row `a` and a row `w` of weights, both with k numbers:

1. **Weights.** `s_w` is the largest magnitude in `w` divided by 127. Every weight is rounded to whole steps of `s_w`,
   from -127 to 127. This happens once, when the model is loaded. A weight that is not finite is refused.
2. **Input.** `s_a` is the largest magnitude in `a` divided by 127. A number x becomes x times (127 divided by the
   largest magnitude), rounded to the nearest whole number, and halves go to the even one.
3. **Sum.** The products of the two rows of steps are added in 32-bit whole numbers. The sum is exact.
4. **Output.** The sum as a 32-bit number, times (`s_a` times `s_w`). The bias is added after that in 32 bits.

The order of the sums does not matter, because they are exact. Every other step is rounded once.

## Special rows

| input                          | result                          |
| ------------------------------ | ------------------------------- |
| largest magnitude below 2^-120 | the row counts as zero          |
| a number that is not finite    | every output of this row is NaN |
| another row of the same call   | not touched by either           |

## Shapes that are refused

- no rows or no columns;
- more than 133,144 columns, because the sum could then leave 32 bits;
- lengths that do not fit the shape;
- a weight of -128 steps, or a scale that is not finite.

## How far an output can be off

At most the sum over all columns of `|a| * s_w / 2 + (|w| + s_w / 2) * s_a / 2`. The tests allow one part in 10,000 more
for the steps in 32 bits.

## Memory

The steps are stored once, in the order that the kernel reads. For the two feed-forward matrices of all twelve layers of
`bge-small-en-v1.5` they take 14,247,936 bytes. The 32-bit weights take 56,623,104 bytes and stay in the mapped file.

## Kernels

`i8mm` is taken if the processor has it, otherwise `dotprod`, otherwise the call fails. Work goes in tiles of up to 8
rows and 8 outputs. An edge that does not fill a tile is filled with zeros, which change no sum.
