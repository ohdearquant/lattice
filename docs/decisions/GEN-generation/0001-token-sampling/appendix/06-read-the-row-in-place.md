---
adr: GEN0001
appendix: 06
kind: evidence
date: 2026-12-28
commit: 3988f58984123f6c64a5e0dde910f2e03679cc70
machine: Apple M5 Pro, 64 GB, macOS 27.3.1
command: chat_metal --json --prompt '...' --seed 42 --max-tokens N --temperature T --top-k K --top-p 0.9 --repetition-penalty 1.0
---

# Reading the row of scores in place

## Question

Each sampled token copied the row of scores, 248,320 floats or 0.99 MB, out of the buffer the GPU writes to. Is a
token faster when the sampler reads the buffer itself?

## Change

In a chat reply, the Metal decoder of Qwen3.5 now lets the sampler read the row inside a callback, while the buffer
cannot change. It does so for every word after the first, when the choice is random and there is no grammar. Greedy
replies keep their route, copy included, so the greedy row below only shows that they did not get slower.

## Method

As in [appendix 08](08-two-decode-speeds.md), with two copies of the base in every row. The temperature is 0 in the
greedy row and 0.7 in the others. The limits were written down before the runs. The third row comes from a later run
than the first two.

## Numbers

ms per token, computed from the four decimals kept in [appendix 09](09-processes.csv). There the base is `copy` and
`copy-2`, the change is `no-copy`, and the timings are `no-copy` and, for the third row, `whole-vocabulary`.

| settings            | tokens | processes | base, two copies | change | ratio  | limit |
| ------------------- | ------ | --------- | ---------------- | ------ | ------ | ----- |
| top-k 50, top-p 0.9 | 1,024  | 16        | 3.166, 3.163     | 3.131  | 0.9896 | 0.990 |
| greedy              | 1,024  | 16        | 3.150, 3.155     | 3.152  | 1.0000 | 1.005 |
| top-p 0.9           | 512    | 12        | 19.383, 19.373   | 19.421 | 0.9985 | 1.005 |

**Two attempts did not count.** A trial with 256 tokens showed nothing with top-k 50 and greedy, because of the two
speeds in appendix 08. The first run of the third row, with 256 tokens and 6 processes, had two copies of the base
that differed by 0.53%, and 0.3% was allowed.

## Outcome

A small gain with top-k 50, 0.033 ms or about 1% of a token, just inside its limit. No effect elsewhere.

## Cause

The copy was not timed alone. Moving 0.99 MB in 0.033 ms would be 30 GB per second.

## An earlier step

Pull request [3617](https://github.com/ohdearquant/lattice/pull/3617) had removed a second copy, inside the sampler,
for rows without a penalty. These numbers are copied from its description: Qwen3.5 0.8B with 4-bit weights, 64
tokens, top-k 50, whole time in ms, the base always first.

| penalty           | round | base | change | change against the base |
| ----------------- | ----- | ---- | ------ | ----------------------- |
| 1.0, no copy left | 1     | 447  | 441    | -1.3%                   |
| 1.0               | 2     | 462  | 439    | -5.0%                   |
| 1.0               | 3     | 445  | 437    | -1.8%                   |
| 1.1, still copied | 1     | 459  | 458    | -0.2%                   |
| 1.1               | 2     | 444  | 443    | -0.2%                   |
| 1.1               | 3     | 439  | 443    | +0.9%                   |

The peak memory of the process did not change.

## Not measured

Greedy chat replies without the copy, the first word of a reply, requests with a grammar, and the decoder's other
entries. All of them still copy the row, except greedy decoding through the direct entry, which read the buffer
before this change as well.

## When to try again

For greedy chat replies, which could use the same callback. For requests with a grammar, if their decoding becomes a
target. A larger vocabulary makes the copy larger.
