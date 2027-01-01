---
adr: EMB0003
appendix: 03
kind: evidence
date: 2026-05-31
copied_from: <https://github.com/ohdearquant/lattice/issues/103> and <https://github.com/ohdearquant/lattice/pull/143>
---

# The end mark of Qwen

## Question

`qwen3-embedding-0.6b` came close to the published model and did not reach it: a cosine between 0.948 and 0.997. Is that
rounding, or is something wrong?

## Change

Four explanations were tried, each on the same five texts.

## Method

The published program of `transformers` as the reference. One explanation at a time, with the largest difference of a
single number and the cosine.

## Numbers

| explanation                                                | what the test showed                                       | verdict               |
| ---------------------------------------------------------- | ---------------------------------------------------------- | --------------------- |
| The model should look at later tokens too, as encoders do. | cosine 0.03 to 0.31                                        | wrong, and far worse  |
| The turning of the places pairs the wrong numbers.         | it was right already                                       | wrong                 |
| The mark for the end of the text is there twice.           | largest difference of the text "fox" from 0.0141 to 0.0021 | right, one half       |
| Two or more spaces before a word are cut in another place. | cosine of the text with spaces from 0.961 to 0.9999        | right, the other half |

| text                | before |  after |
| ------------------- | -----: | -----: |
| "fox"               | 0.9886 | 0.9999 |
| an English sentence | 0.9973 | 0.9998 |
| French with accents | 0.9954 | 0.9999 |
| many spaces         | 0.9477 | 0.9999 |
| Japanese            | 0.9899 | 0.9999 |

## Outcome

Both faults were corrected. The vector of this model is taken from the last token, so a second end mark moved it to a
place that the published model never reads.

## Cause

The file of the tokenizer already adds the end mark, and the code added it again. The rule for spaces gives back one
space before a word, and the code did not.

## Not measured

The larger `qwen3-embedding-4b`. It uses the same code. And a question with its instruction: the five texts are plain.

## When to try again

When a model comes close to its reference and does not reach it. Four other models reached 0.9998 in the same
comparison, so rounding was not the answer. Compare the tokens first.
