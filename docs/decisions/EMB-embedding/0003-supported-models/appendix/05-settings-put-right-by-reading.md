---
adr: EMB0003
appendix: 05
kind: evidence
date: 2026-12-31
copied_from: the commits and pull requests named in the table
---

# Settings put right by reading

## Question

Which other settings of a model were wrong, and who found them?

## Change

Each was corrected after somebody read the published files of the model. None of them was found by a test.

## Method

The history of `crates/embed/src/model.rs` up to 0.24.0.

## Numbers

| model                 | what was wrong                                                             | corrected in      |
| --------------------- | -------------------------------------------------------------------------- | ----------------- |
| BGE, three sizes      | The vector was the mean of all tokens. It is the first token.              | commit 9923edf1   |
| E5, two sizes         | A passage got no `passage:` before it.                                     | commit ca5e04c4   |
| BGE, three sizes      | A question got no instruction.                                             | pull request 690  |
| Qwen3-Embedding, both | The table said 8,192 tokens, and the text was cut at 2,048 without a word. | pull request 1851 |
| Qwen3-Embedding, both | The instruction ends with a space that the published one does not have.    | open, issue 4117  |

## Outcome

Four are corrected and have a test that holds the setting. The fifth is open.

## Cause

A setting was copied from a model that looked alike, or from memory, and nothing compared it with the published one. A
test that repeats the setting from the code holds it, and cannot tell whether it is right.

## Not measured

What any of them did to a search. For the first four nobody measured the search before and after.

## When to try again

When a model is added or its makers change its files: read the card and the configuration files line by line, and put a
question, a passage and a long text into the fixture.
