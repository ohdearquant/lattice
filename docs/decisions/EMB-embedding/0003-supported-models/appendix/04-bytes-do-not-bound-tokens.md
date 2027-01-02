---
adr: EMB0003
appendix: 04
kind: evidence
date: 2026-10-07
copied_from: the measuring log of 2026-10-07
---

# Bytes do not bound tokens

## Question

At the time of this measurement the service took texts of up to 32,768 bytes, and EmbeddingGemma 2 read up to 8,192
tokens. Did a text that passed the first limit always stay below the second? Since 0.26 the first limit is 1 MiB
(EMB0002, D2).

## Change

None.

## Method

The published tokenizer of EmbeddingGemma 2 on 14 made texts, each cut to 32,768 bytes at the end of a character.

## Numbers

| text                      | tokens |
| ------------------------- | -----: |
| English prose             |  5,930 |
| Thai                      | 11,795 |
| Japanese kana             | 11,867 |
| emoji                     | 13,096 |
| Rust code                 | 13,956 |
| JavaScript without spaces | 15,291 |
| single characters, spaced | 16,387 |
| runs of punctuation       | 21,313 |
| Chinese                   | 22,872 |
| base64                    | 22,922 |
| random characters         | 25,608 |
| hexadecimal               | 28,938 |
| Korean                    | 29,424 |
| digits                    | 32,770 |

## Outcome

No. 13 of 14 were above 8,192. Digits take one token for each byte, so only a limit below 8,192 bytes would be safe, and
that would cut English prose at a quarter of what the model reads.

So the service tells for each text whether it was cut. At the time of this measurement it did not for any text model.

## Cause

A tokenizer has long tokens for what it saw often.

## Not measured

Other tokenizers. Real documents.

## When to try again

Not needed. The worst case is the nature of a tokenizer.
