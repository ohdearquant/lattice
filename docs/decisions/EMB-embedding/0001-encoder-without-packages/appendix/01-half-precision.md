---
adr: EMB0001
appendix: 01
kind: evidence
date: 2026-12-28
commit: bf870803143ad46211c27254936dba1be4fa3d0b
machine: Apple M6, 16 GB, macOS 27.2
command: a small program that reads model.safetensors and tests every F32 value by its bits
---

# Does half precision hold the published weights

## Question

The published weights are stored in full precision, 4 bytes for each value. Can a converted file store them in 2 bytes
and give every value back unchanged?

## Change

None to the encoder. This is a property of the published files.

## Method

A value of `f32` fits into half precision when it is zero, when its exponent lies from -14 to 15 and the last 13 bits of
its fraction are zero, or when it is a multiple of 2^-24 below 2^-14. The program tests each value of each F32 tensor in
that way and counts those that do not fit. The table of position numbers holds integers and is left out.

Before each file the program tests seven known values:

| value                                          | fits |
| ---------------------------------------------- | ---- |
| 1                                              | yes  |
| 5.96e-8, the smallest number of half precision | yes  |
| 1/3                                            | no   |
| 2.98e-8, half of the smallest number           | no   |
| 6.1e-5, the smallest one with a full fraction  | yes  |
| 65,504, the largest number                     | yes  |
| 65,536                                         | no   |

The files are `model.safetensors` of multilingual-e5-small, revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`, SHA-256
`1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477`, and that of bge-small-en-v1.5.

## Numbers

| model                 | values      | values that do not fit |
| --------------------- | ----------- | ---------------------- |
| multilingual-e5-small | 117,653,760 | 0                      |
| bge-small-en-v1.5     | 33,360,000  | 0                      |

## Outcome

Half precision holds every value of both models. The converted file can store the weights and the word rows in 2 bytes
each, and the encoder computes with the same `f32` values as before.

## Cause

Not looked for. The numbers would come out this way if the weights had been stored in half precision once and widened
before they were published.

## Not measured

Other encoders. The time that widening takes when a file is opened. The sums of position and token type rows, which the
converted file stores in full precision because half precision need not hold a sum.

## When to try again

For each new model. The writer makes the same test and refuses a value that does not fit.
