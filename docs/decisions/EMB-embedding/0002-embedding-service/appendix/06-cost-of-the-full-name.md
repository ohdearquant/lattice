---
adr: EMB0002
appendix: 06
kind: evidence
date: 2027-01-02
copied_from: null
---

# The cost of the full name

## Question

Saved vectors are tied to every byte of the weights. What does reading all of them cost a load?

## Change

None. The full name was already the default. This measures it for the largest model that the crate supports.

## Method

An Apple M6 with 16 GB of memory. The program reads the weights as the service does and computes the name of
the model, once from the headers only and three times in full. The first full pass found the files on the disk, the
later ones found more of them in memory each time.

One model has 8,043,440,352 bytes in four files, the size of Qwen3-Embedding-4B with 16 bits for a number. The files were
put together from the weights of other models, because only the number of bytes counts here. The other model is the
published EmbeddingGemma 2, 1,488,915,288 bytes.

## Numbers

| model   | header only | first full pass |  second |   third |
| ------- | ----------: | --------------: | ------: | ------: |
| 8.04 GB |        2 ms |         50.96 s | 14.05 s |  3.05 s |
| 1.49 GB |             |          2.88 s | 0.524 s | 0.521 s |

## Outcome

Nothing changes. The full name stays the default. An application that starts often and saves no vectors can choose the
short name.

## Cause

In memory the pass runs at 2.6 to 2.9 GB a second, which is the speed of the digest. From the disk the disk decides.

## Not measured

Another kind of computer. A load of the real Qwen3-Embedding-4B.

## When to try again

When a model of this size is loaded for single requests.
