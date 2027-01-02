# EMB: embedding

How a text becomes a vector: the encoder models, the prefixes they expect, pooling and normalization, the name of the
vector space, and what an application has to do to get vectors that can be compared.

What does not belong here: the matrix kernels, the tokenizers and the storage of weights have topics of their own, and
searching over vectors is the work of the application.

| record                                                   | what it decides                                                              |
| -------------------------------------------------------- | ---------------------------------------------------------------------------- |
| [EMB0001](0001-encoder-without-packages/ADR.md)          | Encoding text with the standard library alone, each model in its own crate   |
| [EMB0002](0002-embedding-service/ADR.md)                 | One interface for all embedding models, and a cache in front of it           |
| [EMB0003](0003-supported-models/ADR.md)                  | Which models there are, and what each needs to give the published vectors    |
| [EMB0004](0004-name-of-a-vector-space/ADR.md)            | When two vectors may be compared, and how a vector is brought to length one  |
| [EMB0005](0005-speed-on-the-processor/ADR.md)            | How a batch is computed, what uses several cores, and what is measured first |
| [EMB0006](0006-products-in-8-bits/ADR.md)                | Which models may compute with 8-bit numbers, and what decides that           |
| [EMB0009](0009-embeddinggemma-2-without-packages/ADR.md) | Proposed: EmbeddingGemma 2 with the standard library alone                   |

EMB0007 was about moving stored vectors to another model. It was removed in 0.26 together with the code it described,
and its number is not used again. The record and what was tried for it are in
[0.25.0](https://github.com/ohdearquant/lattice/tree/v0.25.0/docs/decisions/EMB-embedding/0007-moving-to-another-model).
