---
adr: EMB0006
appendix: 03
kind: evidence
date: 2026-12-30
copied_from: the raw logs of the runs, <https://github.com/ohdearquant/lattice/pull/4048> and <https://github.com/ohdearquant/lattice/pull/4053>
---

# Two products in 8 bits

## Question

Do three small models keep their retrieval quality when the two feed-forward products run in 8 bits?

## Change

`with_q8_feed_forward`, as it is in the code. Everything else stays in 32 bits.

## Method

An Apple M6 with macOS and the program `crates/models/bert/examples/retrieval_quality.rs`. Exact search, questions and
passages in the same form. The interval comes from drawing the questions again 10,000 times.

The data are two archives of the BEIR collection with the checksums that it publishes: `arguana.zip` (MD5
`8ad3e3c2a5867cdced806d6503f29b99`) and `cqadupstack.zip` (MD5 `4e41456d7df8ee7760a7f866133bda78`), from which the forum
`android` was taken. ArguAna has 8,674 passages and 1,406 long questions, the forum 22,998 passages and 699 short ones.
They have licenses of their own, so they are not in this repository.

At first the program refused ArguAna, because five right answers are not in the published archive. Before any score of
that set was known, the rule was fixed that such a question counts as not found in both forms.

The limits of D5 were written down three days before the run. Its rule about repeated runs came later.

## Numbers

Each cell has the 32-bit value, the change and its interval. The last column counts the questions whose first ten
results change.

| model                                | data      | nDCG@10                                  | Recall@10                                | changed        |
| ------------------------------------ | --------- | ---------------------------------------- | ---------------------------------------- | -------------- |
| `bge-small-en-v1.5`                  | ArguAna   | 0.60588, -0.00216 (-0.00473 to +0.00041) | 0.85989, -0.00213 (-0.00711 to +0.00213) | 1,073 of 1,406 |
| `bge-small-en-v1.5`                  | `android` | 0.47671, +0.00128 (-0.00152 to +0.00418) | 0.60749, -0.00103 (-0.00521 to +0.00322) | 607 of 699     |
| `all-MiniLM-L6-v2`                   | ArguAna   | 0.50399, +0.00062 (-0.00264 to +0.00389) | 0.79018, 0.00000 (-0.00711 to +0.00711)  | 1,089 of 1,406 |
| `all-MiniLM-L6-v2`                   | `android` | 0.53808, +0.00088 (-0.00162 to +0.00323) | 0.66465, +0.00044 (-0.00356 to +0.00357) | 591 of 699     |
| `ms-marco-MiniLM-L-6-v2`, sort again | `android` | 0.46754, +0.00005 (-0.00170 to +0.00197) | no limit                                 | 364 of 699     |

The two embedding models again on ArguAna, with every input of the products moved by at most one last digit, nDCG@10 and
Recall@10:

| run             | `bge-small-en-v1.5` | `all-MiniLM-L6-v2` |
| --------------- | ------------------- | ------------------ |
| input not moved | -0.00216, -0.00213  | +0.00062, 0.00000  |
| seed 1          | -0.00186, -0.00071  | -0.00208, -0.00142 |
| seed 2          | -0.00040, +0.00071  | -0.00120, 0.00000  |
| seed 3          | -0.00326, -0.00071  | -0.00171, 0.00000  |
| seed 4          | -0.00063, 0.00000   | +0.00021, +0.00213 |
| mean            | -0.00166, -0.00057  | -0.00083, +0.00014 |

Questions in 8 bits against passages in 32 bits stayed inside the limits for both embedding models in every run.

## Outcome

Every mean is inside the limits, in the first runs and over all five. The step passed.

The five values of a model show how far moved inputs move the result: the standard deviation for nDCG@10 is 0.0012 for
both models. They are not repeats of the same run, and an interval for their mean is not available.

The intervals are wider. In three of the eight repeated runs the lower end for nDCG@10 is past -0.005, at worst -0.0064.

## Cause

Not looked into. The first ten results change for most questions and the quality stays. That fits passages with almost
the same score that change places, without being better or worse on average.

## Not measured

Other languages than English, and the time. The scores were not looked at one by one for values that are not finite.

## When to try again

For each new model, and for a new version of one of these.
