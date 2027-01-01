# EMB: embedding

How a text becomes a vector: the encoder models, the prefixes they expect, pooling and normalization, the name of the
vector space, and what an application has to do to get vectors that can be compared.

What does not belong here: the matrix kernels, the tokenizers and the storage of weights have topics of their own, and
searching over vectors is the work of the application.

| record                                          | what it decides                                                    |
| ----------------------------------------------- | ------------------------------------------------------------------ |
| [EMB0001](0001-encoder-without-packages/ADR.md) | One small crate that encodes text with the standard library alone  |
| [EMB0002](0002-embedding-service/ADR.md)        | One interface for all embedding models, and a cache in front of it |
