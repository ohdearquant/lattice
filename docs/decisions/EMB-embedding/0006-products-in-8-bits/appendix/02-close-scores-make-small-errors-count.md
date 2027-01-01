---
adr: EMB0006
appendix: 02
kind: evidence
date: 2026-12-30
copied_from: the raw logs of the runs and <https://github.com/ohdearquant/lattice/pull/4053>
---

# Close scores make small errors count

## Question

Why does `multilingual-e5-small` lose more than the two models that passed? Do a few layers carry most of the loss, so
that they could stay in 32 bits?

## Change

None in the product. A program converted all twelve layers, one layer at a time, and at last all but four.

## Method

The first 400 questions and the first 2,000 passages of ArguAna, the same for every model. For each question the 50
passages are taken that 32 bits put first.

- The **error** is the root mean square of the change of their scores, without the part that is the same for all 50,
  because that part changes no order.
- The **spread** is the standard deviation of their 32-bit scores.
- The **ratio** of the two is formed for each question. The table gives the root mean square over the questions.

Four rules were written before the run. The ratio may move by at most 10 percent between four seeds. The reason is the
spread if this model has the largest ratio and not the largest error. If at most four layers hold half of the sum of the
squares, they are left in 32 bits and measured again. That form goes on only if its ratio is at most 0.0475, the value
of the weakest model that passed.

## Numbers

| model                   |    error |   spread |  ratio |
| ----------------------- | -------: | -------: | -----: |
| `bge-small-en-v1.5`     | 0.001830 | 0.049479 | 0.0475 |
| `all-MiniLM-L6-v2`      | 0.003621 | 0.107439 | 0.0451 |
| `multilingual-e5-small` | 0.000947 | 0.013955 | 0.0868 |

`multilingual-e5-small` with moved inputs: 0.0866 to 0.0882 computed the copied way, and 0.0862 to 0.0876 with the
kernels. Only the first product 0.0610, only the second 0.0599, only the weights 0.0393. The second input in 256 steps
from smallest to largest: 0.0742 to 0.0761.

One layer at a time, the same model:

| layer |      0 |      1 |      2 |      3 |      4 |      5 |      6 |      7 |      8 |      9 |     10 |     11 |
| ----- | -----: | -----: | -----: | -----: | -----: | -----: | -----: | -----: | -----: | -----: | -----: | -----: |
| ratio | 0.0204 | 0.0194 | 0.0223 | 0.0241 | 0.0231 | 0.0254 | 0.0258 | 0.0261 | 0.0360 | 0.0309 | 0.0227 | 0.0021 |

Layers 6 to 9 hold 50.2 percent of the sum of the squares.

| form                                    |  ratio | with moved inputs |
| --------------------------------------- | -----: | ----------------- |
| layers 6 to 9 in 32 bits, the rest in 8 | 0.0604 | 0.0600 to 0.0613  |
| layers 6 to 9 in 8 bits, the rest in 32 | 0.0593 |                   |

## Outcome

Leaving four layers in 32 bits was not enough: 0.0604 against a line of 0.0475. No form was left to try, and the work on
8 bits for this model stopped.

## Cause

The rounding is not the reason. This model has the smallest error of the three. But its scores lie within a spread of
0.014, where the others have 0.049 and 0.107. The same error moves more passages past each other.

## Not measured

The ratio is not a result of retrieval. It puts the three models in the order of their results, but it does not separate
two forms of one model that are close. The form with 256 steps had a lower ratio (0.075 against 0.087) and a slightly
worse nDCG@10.

## When to try again

When a form is found that cuts the error of this model to about half.
