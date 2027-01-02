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

The four layers that look over the whole text take a shorter way in attention. There the second number is the rounded value
plus 64 times what it misses, rounded to 16 bits again. One product of these second numbers then stands for both mixed
products (see Cause).

## Method

The program `bench_embeddinggemma2_paths` ran on an Apple M6 with the published weights, with pieces as input and 768
columns as output. Times are medians of 20 calls in each of three runs, the two programs by turns, with the graphics processor
alone. Batches have 4 calls in each of two runs.

For the distances each text ran once on the processor and once on the graphics processor. Both vectors were cut to the
columns named, brought to length one and compared number by number. The first, third and fourth kind have 256, 512, 1,024,
1,536 and 2,048 pieces, the second has 256 and 512:

- 75 cuts from 7 files of this repository, in English, Rust and the format of a lock file;
- 280 texts from 7 files in which 49 times one piece follows after every 51 pieces, with 20 pieces to repeat;
- 35 texts of two pieces by turns;
- 265 streams of random pieces, 53 for each length.

Another 395 texts repeat one piece over most of their length, 315 of them after 40 pieces of a file.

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
| the new form for a text that mostly repeats one piece                     | 2.97e-6 at 256 pieces and 2.79e-6 at 512, for the mark of a picture. 19 other pieces up to 1.35e-6       |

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

| pieces | files  | half repeated | two by turns | random pieces |
| -----: | ------ | ------------- | ------------ | ------------- |
|    256 | 3.1e-7 | 9.7e-7        | 5.5e-7       | **2.25e-6**   |
|    512 | 4.4e-7 | 1.21e-6       | 9.7e-7       | **2.20e-6**   |
|  1,024 | 4.6e-7 |               | 1.12e-6      | 1.66e-6       |
|  1,536 | 4.6e-7 |               | 6.7e-7       | 7.8e-7        |
|  2,048 | 3.2e-7 |               | 9.1e-7       | 7.3e-7        |

The 395 texts that mostly repeat one piece have the bits of the processor, because they take the 32-bit form.

The limit of D3 is 2e-6. One stream of random pieces lies above it at 256 and one at 512. The second worst there have 1.65e-6
and 1.69e-6.

That input is badly conditioned. When the last bit of a random half of the input numbers is flipped, the processor moves from its own
vector by up to 1.64e-6 at 256 random pieces, by 8.8e-7 at 512 and by 5.4e-7 at 2,048.

A vector of fewer columns divides the same differences by a smaller length. At 128 columns the largest are 6.4e-7 for
the files, 1.27e-6 for the half repeated texts, 1.67e-6 for two pieces by turns and 3.03e-6 for random pieces. The limit is set for
512 columns. Nothing is promised for fewer.

The highest memory of a fresh process of `embed`, a program of `lattice-embed`, in megabytes:

| pieces | 32-bit operands | two 16-bit parts |
| -----: | --------------: | ---------------: |
|      7 |             329 |              330 |
|    809 |             356 |              374 |
|  1,901 |             371 |              404 |

## Outcome

A text of 256 to 2,048 pieces takes the form with three part products in the 20 window layers and a folded one in the four
other layers. A text in which more than half of the rows equal the row before, and one with a value that 16 bits cannot hold,
take the 32-bit form.

## Cause

The fold computes `high * high'` and one product of two sums, from which both mixed terms come. That product also holds the
product of the two remainders, 64 times too large, and each sum was rounded to 16 bits once more. In ordinary text the sign of
these errors changes from number to number and they cancel. Where the same piece stands again and again they have one sign and
add up. Why the four layers over the whole text bear the fold is not known. A weight is spread over more keys there, which may be
the reason.

## Not measured

- The distance of this form to the reference of D3. The distances above are to the processor.
- More than 2,048 pieces.
- A graphics processor that has matrix units and is not from Apple's M5 or M6 family.
- Pictures. Their text layers run on the processor.

## When to try again

With a graphics processor whose matrix units take 32-bit operands at the speed of 16-bit ones. Then the first form is enough for
every length.
