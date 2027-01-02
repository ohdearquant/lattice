---
adr: EMB0006
appendix: 01
kind: evidence
date: 2026-12-30
copied_from: the raw logs of the runs, <https://github.com/ohdearquant/lattice/pull/4048> and <https://github.com/ohdearquant/lattice/pull/4053>
---

# A model that loses on long questions

## Question

Does `multilingual-e5-small` keep its quality when the two feed-forward products run in 8 bits? If not, which part costs
it, and does another way to round help?

## Change

Three forms, one after the other:

1. both products in 8 bits, as in [appendix 06](06-the-arithmetic.md);
2. one product at a time, and only the weights rounded;
3. the input of the second product in 256 steps between its smallest and its largest value. This input comes out of the
   activation and is never below -0.17, so steps on both sides of zero waste almost half of them.

## Method

An Apple M6 with macOS. ArguAna from the BEIR collection: 8,674 passages and 1,406 questions, which are long. The words
that the model expects stand before each text. Exact search, questions and passages in the same form, compared with 32
bits in the same run. The 32-bit result was the same in every run: nDCG@10 0.39293 and Recall@10 0.62731.

Five questions have a right answer that the published archive does not contain. They count as not found in both forms.

A run was repeated with every input of the two products moved by at most one last digit, each time with another seed.
The third form was computed in 32-bit numbers that were rounded to the same steps, and so was a copy of the first form
beside it. The rules were written down before each set of runs. The programs are not in this repository.

## Numbers

Both products in 8 bits, with the kernels. The limits are -0.005 and -0.01.

| run             |  nDCG@10 | interval             | Recall@10 |
| --------------- | -------: | -------------------- | --------: |
| input not moved | -0.00489 | -0.00852 to -0.00120 |  -0.00925 |
| seed 1          | -0.00536 | -0.00907 to -0.00159 |  -0.01138 |
| seed 2          | -0.00701 | -0.01090 to -0.00319 |  -0.00925 |
| seed 3          | -0.00686 | -0.01086 to -0.00313 |  -0.00925 |
| seed 4          | -0.00604 | -0.00992 to -0.00224 |  -0.00711 |
| mean            | -0.00603 |                      |  -0.00925 |

One run for each part, input not moved:

| in 8 bits                            |  nDCG@10 | interval             | Recall@10 |
| ------------------------------------ | -------: | -------------------- | --------: |
| only 384 to 1,536                    | -0.00409 | -0.00714 to -0.00110 |  -0.00640 |
| only 1,536 to 384                    | -0.00308 | -0.00560 to -0.00063 |  -0.00569 |
| only the weights of both, copied way | -0.00251 | -0.00499 to -0.00012 |  -0.00284 |
| both, copied way                     | -0.00250 | -0.00580 to +0.00076 |  -0.00640 |

The third form against the first, both computed the copied way, nDCG@10 and Recall@10:

| seed | steps on both sides of zero | 256 steps from smallest to largest |
| ---- | --------------------------- | ---------------------------------- |
| 1    | -0.00740, -0.00925          | -0.00691, -0.00853                 |
| 2    | -0.00590, -0.00711          | -0.00696, -0.00782                 |
| 3    | -0.00390, -0.00711          | -0.00695, -0.01067                 |
| 4    | -0.00552, -0.00782          | -0.00785, -0.01138                 |
| mean | -0.00568, -0.00782          | -0.00717, -0.00960                 |

On the forum `android`, with 22,998 passages and 699 short questions, the same model did not lose: nDCG@10 from 0.44988
by +0.00443 (+0.00115 to +0.00801), and Recall@10 from 0.54234 by +0.00526 (-0.00182 to +0.01286). That was one run.

## Outcome

One run looked like a narrow pass. The mean of five is a miss. An interval for that mean is not available, because the
values for each question were not kept. The model stays in 32 bits (D6).

The third form had to be better by 0.0015 to be built. It was worse by 0.0015.

## Cause

See [appendix 02](02-close-scores-make-small-errors-count.md).

The one run of the copied way, with -0.0025 where the kernels gave -0.0049, looked like a fault in the copy. The copy
agrees with the kernels to 0.0000072 of the largest number of a row, and its mean over four seeds is 0.0006 from theirs.
So the single run does not show a fault. Runs with moved inputs differ by as much as that, and why this one came out
where it did was not looked for. The table of the parts has one run of each, so it cannot put the parts in an order.

## Not measured

Chinese, and search across languages. The moved digits depend on the place in the input and the seed and not on the
text, so the texts of one run are not moved independently of each other.

## When to try again

For another form of the products, or for data in Chinese, under the rules of D5.
