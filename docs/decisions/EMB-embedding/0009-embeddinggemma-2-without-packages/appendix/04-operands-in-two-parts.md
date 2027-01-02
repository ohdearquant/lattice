---
adr: EMB0009
appendix: 04
kind: experiment
date: 2027-01-02
copied_from: null
---

# Operands in two 16-bit parts

## Question

A text of 2,048 pieces took about 225 ms on the graphics processor of an Apple M6. Can it be much faster and stay within
the limit of D3?

## Change

The matrix units multiply a 16-bit number with a 16-bit number several times as fast as a pair with a 32-bit one. The
weights already have 16 bits. So each operand that is not a weight is cut into two 16-bit numbers: the value rounded to 16
bits, and 2,048 times what that misses. A product with a weight matrix is then two products. A product of two operands, as in
attention, has four, and the one of the two remainders is left out. All results, all sums and the rows between the layers stay in
32 bits.

## Method

The program `bench_embeddinggemma2_paths` ran on an Apple M6 with the published weights, with pieces as input and 768
columns as output. Times are medians of 20 calls in each of three runs, the two programs by turns, with the graphics processor
alone. Batches have 4 calls in each of two runs.

For the distances each text ran once on the processor and once in the new form. Both vectors were cut to the columns named,
brought to length one and compared number by number, at 256, 512, 1,024, 1,536 and 2,048 pieces:

- 84 cuts from 7 files of this repository, in English, Rust and the format of a lock file;
- 105 texts that repeat one or two pieces, for 7 pieces: one piece between the two marks, 40 pieces of a file before one
  repeated piece, and two pieces by turns;
- 255 streams of random pieces, 51 for each length.

## Numbers

Forms that were tried first and not taken:

| form                                                                      | why not                                                                                                  |
| ------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| two of the three part products folded into one, in all layers             | random pieces up to 1.06e-5, and 3.03e-6 for 512 times one piece. 115 ms in place of 121 at 2,048 pieces |
| the same only for the sums of the values, in texts of more than 1,536     | a repeated piece up to 4.3e-6                                                                            |
| three part products in the four layers over the whole text too            | little closer: 2.09e-6 in place of 2.25e-6 for the worst stream of random pieces                         |
| no part for the remainder in the weights of attention or in the last sums | no faster                                                                                                |
| four SIMD groups in one thread group, so that they read the same weights  | the same time at 512 to 2,048 pieces, and 13.2 to 13.6 ms in place of 12.4 to 12.7 at 256                |
| a text of 100 pieces in the new form                                      | random pieces up to 2.32e-6, at 768 columns                                                              |

Time in milliseconds for the form that was taken:

| pieces          | 32-bit operands | two 16-bit parts |
| --------------- | --------------: | ---------------: |
| 256             |            18.9 |     12.3 to 12.6 |
| 512             |    41.3 to 41.5 |     23.6 to 24.1 |
| 1,024           |    95.8 to 96.3 |     54.0 to 57.7 |
| 2,048           |      224 to 231 |       121 to 138 |
| 32 texts of 256 |             619 |       408 to 413 |
| 32 texts of 512 |  1,379 to 1,493 |       846 to 889 |

The larger times come from the last runs, when the machine was warm.

The largest difference of one number from the processor, at 512 columns:

| pieces | files  | repeated pieces | random pieces |
| -----: | ------ | --------------- | ------------- |
|    256 | 3.3e-7 | 1.28e-6         | **2.25e-6**   |
|    512 | 3.6e-7 | 1.13e-6         | **2.20e-6**   |
|  1,024 | 4.5e-7 | 1.39e-6         | 1.66e-6       |
|  1,536 | 4.6e-7 | 1.47e-6         | 7.5e-7        |
|  2,048 | 3.1e-7 | 1.68e-6         | 7.3e-7        |

The limit of D3 is 2e-6. One stream of random pieces lies above it at 256 and one at 512. The second worst there have 1.65e-6
and 1.69e-6.

That input is badly conditioned. When the last bit of a random half of the input numbers is flipped, the processor moves from its own
vector by up to 1.64e-6 at 256 random pieces, by 8.8e-7 at 512 and by 5.4e-7 at 2,048.

A vector of fewer columns divides the same differences by a smaller length. At 128 columns the largest are 6.5e-7 for
the files, 2.47e-6 for repeated and 3.03e-6 for random pieces. The limit is set for 512 columns.

The highest memory of a fresh process of `embed`, a program of `lattice-embed`, in megabytes:

| pieces | 32-bit operands | two 16-bit parts |
| -----: | --------------: | ---------------: |
|      7 |             329 |              330 |
|    809 |             356 |              374 |
|  1,901 |             371 |              404 |

## Outcome

A text of 256 to 2,048 pieces takes the form with three part products in the 20 window layers and a folded one in the four
other layers. A text whose rows are all equal, and one with a value that 16 bits cannot hold, take the 32-bit form.

## Cause

The fold computes `high * high'` and one product of two sums, from which both mixed terms come. That product also holds the
product of the two remainders, 64 times too large. In ordinary text its sign changes from number to number and it
cancels. Where the same piece stands again and again it has one sign and adds up. Why the four layers over the whole text bear the
fold is not known. A weight is spread over more keys there, which may be the reason.

## Not measured

- The distance of this form to the reference of D3. The distances above are to the processor.
- More than 2,048 pieces.
- A graphics processor that has matrix units and is not from Apple's M5 or M6 family.
- Pictures. Their text layers run on the processor.

## When to try again

With a graphics processor whose matrix units take 32-bit operands at the speed of 16-bit ones. Then the first form is enough for
every length.
