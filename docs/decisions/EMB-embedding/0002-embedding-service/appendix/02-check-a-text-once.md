---
adr: EMB0002
appendix: 02
kind: evidence
date: 2026-07-28
copied_from: the description of pull request 1179, <https://github.com/ohdearquant/lattice/pull/1179>
---

# Check a text once

## Question

The cache checks the size of each text before it looks. When it handed a text on, the native service checked it again.
What does that second check cost?

## Change

The cache passes a value that proves the check, and the built-in services accept it. Missing texts are passed as borrowed
text and no longer as copies.

## Method

Bench `cached_embedding_delegate/native_wrong_model_disabled_64x4096` in `crates/embed/benches/simd.rs`: a cache that is
off in front of a native service, 64 texts of 4,096 bytes, and a model that the service does not have. So the service
refuses before it loads or computes anything, and only the handing over is timed. Apple silicon,
`scripts/bench-compare.sh` in its quick form, idle processor above 96% at all three checks.

## Numbers

| bench                                                |     before |    after |  change |
| ---------------------------------------------------- | ---------: | -------: | ------: |
| `cached_embedding_delegate`, 64 texts of 4,096 bytes | 6,718.8 ns | 157.6 ns | -97.65% |
| `rms_norm/4096`, which the change does not touch     |            |          |  +0.02% |
| `rms_norm/896`, which the change does not touch      |            |          |  +0.08% |

## Outcome

It went in. Six tests fail when the old way is put back.

The gain is 6.6 microseconds for such a batch. Next to the time of a model it is not visible. What it buys is that the
check runs in one place.

## Cause

The second check walked over all texts, and the texts were copied before it.

## Not measured

A request that reaches a model. The quick form of the bench says how large a change is and does not decide small ones.

## When to try again

The copy of the vector of a hit is still there. Removing it needs another return type of the interface.
