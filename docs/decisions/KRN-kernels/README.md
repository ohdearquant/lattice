# KRN: kernels

The innermost loops on the processor: which one runs where, how vectors are compared, how matrices are multiplied, and
how exact all of it has to be.

What does not belong here: which model uses which form of weights, what a batch of texts looks like, and the kernels on
the graphics processor. They have topics of their own.

| record                                          | what it decides                                                                |
| ----------------------------------------------- | ------------------------------------------------------------------------------ |
| [KRN0001](0001-choosing-a-kernel/ADR.md)        | How a processor gets its fastest kernel, and when a new kernel is added        |
| [KRN0002](0002-comparing-vectors/ADR.md)        | How similar two vectors are, and what each compressed form may be used for     |
| [KRN0003](0003-products-of-matrices/ADR.md)     | Which product runs for which shape, and when it is shared out to several cores |
| [KRN0004](0004-accuracy-and-bad-numbers/ADR.md) | How far a fast function may be off, and what happens to a number that is none  |
