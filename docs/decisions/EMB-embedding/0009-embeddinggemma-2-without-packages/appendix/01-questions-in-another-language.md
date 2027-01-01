---
adr: EMB0009
appendix: 01
kind: evidence
date: 2026-12-31
copied_from: null
---

# Questions in another language

## Question

Does EmbeddingGemma 2 find the right passage across Chinese and English far more often than multilingual-e5-small? And
how many of its 768 numbers are needed for that?

## Change

The model, and then the number of numbers. 512, 256 and 128 were cut from the same vectors and brought to length one
again.

## Method

- 110,050 passages in several languages, 114 bytes long on average.
- 100 facts, each asked in English and in Chinese. The passages that count as right answers were named before. A
  question is "crossing" if it is asked in the other language than the one its answer is written in.
- A question counts as found when a right answer is among the first four by the cosine alone. No search for words.
- Each model got the words before a question and a passage that it expects. EmbeddingGemma 2 got `title: none`.
- The text part ran in 32 bits on a processor, with the published weights at revision
  `f9972ac22e696a105c482202646979e33e4b5a1e`.

The rules were written before the run. The model is a clear gain if it finds at least 44 crossing questions and at least
98 in the same language. 256 numbers are enough if they lose at most 2 of 100 against 768 in each group, otherwise 512
under the same rule, otherwise 768.

As a check, multilingual-e5-small had to find what an earlier scan had found: 100 and 22, give or take one. It did.

## Numbers

| model                 | numbers | same language, first four | crossing, first four | crossing, first place |
| --------------------- | ------: | ------------------------: | -------------------: | --------------------: |
| multilingual-e5-small |     384 |                       100 |                   22 |                    14 |
| EmbeddingGemma 2      |     768 |                        99 |                   97 |                    85 |
| EmbeddingGemma 2      |     512 |                       100 |                   96 |                    85 |
| EmbeddingGemma 2      |     256 |                       100 |                   94 |                    81 |
| EmbeddingGemma 2      |     128 |                        98 |                   77 |                    71 |

## Outcome

A clear gain. 256 numbers lost 3 crossing questions, one more than allowed. 512 lost 1, so 512 were taken. 128 are too
few.

## Cause

Not looked for.

## Not measured

- Time and memory.
- Long passages.
- Languages other than English and Chinese.
- Whether another set of questions gives the same order of 256 and 512. They are two questions apart.

## When to try again

With a second set of questions, if half the size of a store is worth it. And with each variant of the model that has
other vectors.
