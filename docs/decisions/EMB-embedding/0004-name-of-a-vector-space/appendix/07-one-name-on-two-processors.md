---
adr: EMB0004
appendix: 07
kind: evidence
date: 2026-12-31
---

# One name on two processors

## Question

The processor is not in the name, so a vector from an arm64 computer and one from an x86-64 computer can have the same
name. Are they close enough to be compared?

The limit was set before the measurement. For each model, no vector may be 1e-3 or more away from a stored reference.
The distance is 1 minus the cosine.

## Change

An earlier form of the name contained the kind of processor and the instructions it used. They were taken out.

## Method

Four BERT models, five short texts each. The reference vectors are
in `crates/embed/tests/fixtures/embed_drift_baseline_v1` and were stored by an earlier version. The same commit ran on two
hosted Linux computers, one arm64 and one x86-64, as part of <https://github.com/ohdearquant/lattice/pull/4115>, the
change that brought 0.24.0. Each computer compared its vectors with the reference:

```bash
cargo run --release -p lattice-embed --bin embed-drift -- --enforce --json
```

## Numbers

The largest distance of the five texts. The limit is 1e-3.

| model                                   |     arm64 |    x86-64 |
| --------------------------------------- | --------: | --------: |
| `bge-small-en-v1.5`                     | 1.2738e-4 | 1.2738e-4 |
| `paraphrase-multilingual-minilm-l12-v2` | 1.0407e-4 | 1.0407e-4 |
| `all-minilm-l6-v2`                      | 9.6858e-5 | 9.6858e-5 |
| `multilingual-e5-small`                 | 3.8803e-5 | 3.8803e-5 |

## Outcome

All four stay under the limit on both computers, so the processor stays out of the name.

Each computer was compared with the reference and not with the other one. Two vectors that are each less than 1e-3 away
from the reference can be up to about 4e-3 away from each other. With the largest number of the table that is about
5e-4.

## Cause

Not measured. Both computers are equally far from the reference, which points to a change of the calculation since the
reference was stored and not to the processor.

## Not measured

- The two computers against each other, and whether any bits are equal.
- Which instructions the x86-64 computer chose.
- Longer texts.
- The other BERT models, Qwen3-Embedding and EmbeddingGemma 2, and the graphics processor against the processor.

## When to try again

The comparison runs on both kinds of computer with each change of the engine that goes to `main`. If a model reaches the
limit on one of them although the name is the same, the processor goes back into the name for that class of models.
