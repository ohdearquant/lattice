---
adr: KRN0001
appendix: 03
kind: specification
date: 2026-07-17
copied_from: ADR-083
---

# Steps for the gradients

The steps are an order in which to look, and no promise to build each one. A step begins with a measurement on a small
and on a real size, and ends with one. If the gain does not pay for the unsafe code, the work stops there.

| step | what gets a kernel                                                                      | what has to hold before it lands                                                                                    |
| ---: | --------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
|    0 | nothing yet: benchmarks, plain forms with names, and a way to demand a kernel in a test | the demanded kernel is the one that ran                                                                             |
|    1 | the gradient of a product, and the scores over the vocabulary                           | equal to the plain form within its limit, and a test fails if one part of the sum is changed                        |
|    2 | the gated feed-forward step, in both directions                                         | the same with ordinary and with very large inputs, and each of its three matrices changed by itself                 |
|    3 | attention with groups, and the rotation of positions                                    | texts of odd length, all gradients of the adapters, and a row that is not finite stays in its head                  |
|    4 | the products inside the gated recurrence                                                | the whole recurrence against the plain form, and the gradients of its ten adapters                                  |
|    5 | normalization, rotation and cross entropy                                               | the ends of rows, hidden positions, and the same answer as before for values that are not finite                    |
|    6 | adapters                                                                                | a gain that depends on the rank is measured for several ranks, and each of the three gradients is changed by itself |

Step 0 is done. Steps 1 to 6 are not begun with kernels of their own. The gradient of a product uses the ordinary
product of matrices.

Plain loops today: cross entropy, normalization, rotation, attention with groups, the gated recurrence and the outer
products of adapters. The products of matrices inside them, and the whole of the scores over the vocabulary, go through
the ordinary product.

For every step:

- The kernel is compared with the plain form for rows of length zero, shorter than a register, exactly one register, odd
  and several registers long, and for inputs that are dense, sparse and all zero. The limit for the difference grows with
  the size of the numbers and is written beside the test.
- Hidden positions and values that are not finite give what the plain form gives, unless another decision changes that.
- The gradients are compared with small differences of the forward pass. The largest relative error is below 0.01 for
  one operation, and below 0.02 for the whole training step, where the errors of all layers come together.
- The whole training step and a real model are checked again. An operation and its own test can share the same wrong
  idea of a model, and only a check from outside sees that.
- A kernel writes into memory that the caller gives. New memory and new arithmetic do not come in one change, because
  they need different measurements.
