---
adr: EMB0002
appendix: 05
kind: evidence
date: 2027-01-02
copied_from: null
---

# The length of a text in bytes

## Question

A text could have 32,768 bytes, and nobody had written down why. What does a longer text cost before the model starts,
and does a limit of 1 MiB admit something that hurts?

## Change

`MAX_TEXT_BYTES` goes from 32,768 to 1,048,576.

## Method

`count_tokens` of `NativeEmbeddingService` on an Apple M6, in a release build. It cuts the text into tokens and runs no
model. Seven kinds of text, each at four lengths: twelve common English words in random order, random lower-case letters
without spaces, one letter repeated, random digits, spaces, random Chinese characters, and random punctuation. One text
per call, and each cell is one call, so small differences mean nothing.

For memory one call with many texts of 1 MiB of digits, the peak of the process as `/usr/bin/time -l` gives it. The texts
of the caller are in that number, 1 MiB each.

## Numbers

EmbeddingGemma 2, in milliseconds:

| text        | 32 KiB | 128 KiB | 512 KiB | 1 MiB | 1 MiB over 32 KiB |
| ----------- | -----: | ------: | ------: | ----: | ----------------: |
| words       |   6.05 |    24.7 |     121 |   324 |                54 |
| letters     |   7.24 |    26.6 |     147 |   482 |                67 |
| one letter  |    6.5 |      26 |     116 |   233 |                36 |
| digits      |    2.1 |     8.5 |    33.5 |    70 |                33 |
| spaces      |    4.5 |      21 |      91 |   191 |                42 |
| Chinese     |    3.4 |     9.8 |      36 |    76 |                22 |
| punctuation |    4.9 |    24.5 |     113 |   239 |                49 |

At 1 MiB the other tokenizers took 10 to 52 ms (BGE) and 12 to 63 ms (multilingual E5).

Peak memory of one call, in MB:

| texts of 1 MiB |   1 |  20 |    50 |   100 |   200 |   400 |
| -------------- | --: | --: | ----: | ----: | ----: | ----: |
| EmbeddingGemma | 392 | 893 | 1,679 | 1,982 | 2,088 | 2,298 |
| BGE small      |  51 |  70 |       |   155 |       |       |
| E5 small       | 129 | 149 |       |   234 |       |       |

With `MallocLargeCache=0`, which tells the allocator of macOS to give large blocks back at once, 100 texts took 452 MB
instead of 1,982.

## Outcome

The limit goes to 1 MiB. English prose has about 5.5 bytes to a token, so the old limit refused prose above about 5,930
tokens, and EmbeddingGemma 2 reads 8,192.

## Cause

32 times the bytes take 22 to 67 times as long. So the time grows somewhat faster than the length, and there is no kind
of text among these for which it grows with the square. The cost of a text that is far too long stays below half a second.

Most of the memory of a large batch is not data of the tokenizer. It makes several large blocks for each text and frees
them, and the allocator keeps freed blocks for the next request. The growth flattens after about 50 texts.

## Not measured

Other systems than macOS. A batch of 1,000 texts of 1 MiB. Why the letters take more than three times as long at 1 MiB as
at 512 KiB.

## When to try again

When a model reads more than 8,192 tokens, or has tokens longer than 128 bytes.
