# GEN: generation

What happens between a decoder's scores and the text a caller receives: choosing a token, penalties, random
numbers and seeds, stop conditions, constrained output, and drafting tokens ahead of the model.

What does not belong here: how the scores are computed (attention, caches, weights and kernels have topics
of their own), and how a server carries a request.

| record                                      | what it decides                                                  |
| ------------------------------------------- | ---------------------------------------------------------------- |
| [GEN0001](0001-token-sampling/ADR.md)       | How one token is chosen from a complete row of scores            |
| [GEN0002](0002-speculative-decoding/ADR.md) | Which guesses the target accepts and how far each cache advances |
