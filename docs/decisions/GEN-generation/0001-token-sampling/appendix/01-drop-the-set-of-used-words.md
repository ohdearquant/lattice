---
adr: GEN0001
appendix: 01
kind: evidence
date: 2026-12-28
commit: eaa01184f6104e77a6e040e545eb1633e1e4cd43
machine: Apple M5 Pro, 64 GB, macOS 27.3.1
command: chat_metal --json --prompt '...' --seed 42 --max-tokens N --temperature 0.7 --top-k K --top-p 0.9 --repetition-penalty P
---

# Dropping the set of used words from the penalty

## Question

The repetition penalty has to hit a used word once, however often it occurs. The sampler kept a set of the words
it had already handled to make sure of that. Is a token faster without the set?

## Change

The penalised row is a copy of the scores. For each word of the history the sampler now reads the original score
and writes the penalised one into the copy. A word that occurs twice gets the same value twice, so no set is
needed.

## Method

The programs, the model, the prompt and the way a process becomes one number are those of
[appendix 08](08-two-decode-speeds.md). The base ran as two identical copies. 12 processes per program and row, in
turns. The limit, at most 1.005 of the base, was written down before the run. All programs of a row wrote the same
text.

The commit above holds this change together with that of [appendix 05](05-collect-only-the-likely-words.md). The
timed program held this change alone. Its source is not in the repository.

## Numbers

ms per token. In [appendix 09](09-processes.csv) the base is `sort-likely` and `sort-likely-2` and the change is
`penalty`, in the timing `collect-likely`.

| settings                         | tokens | base, two copies | without the set | ratio  |
| -------------------------------- | ------ | ---------------- | --------------- | ------ |
| top-p 0.9, penalty 1.1           | 512    | 5.649, 5.650     | 5.643           | 0.9985 |
| top-k 50, top-p 0.9, penalty 1.1 | 1,024  | 3.161, 3.155     | 3.159           | 1.0004 |
| top-p 0.9, no penalty            | 512    | 5.690, 5.680     | 5.663           | 0.9985 |
| top-k 50, top-p 0.9, no penalty  | 1,024  | 3.134, 3.141     | 3.141           | 1.0009 |

The changed code does not run in the last two rows. They show how far such a ratio moves by itself.

## Outcome

No effect on time. The rows with a penalty moved no further than the rows in which the changed code does not run.
The change stayed because the code is shorter and needs no set.

## Cause

Not measured. The history held at most 1,037 words.

## Not measured

A long history, and the memory the set took.

## When to try again

There is nothing left to gain from this idea. If a profile of a text with tens of thousands of words shows the
loop over the history, that loop is a new question.
