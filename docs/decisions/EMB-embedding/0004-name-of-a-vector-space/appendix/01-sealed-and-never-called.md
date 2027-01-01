---
adr: EMB0004
appendix: 01
kind: evidence
date: 2026-10-27
copied_from: <https://github.com/ohdearquant/lattice/pull/2345> and the record ADR-088 that it withdrew
---

# Sealed, and never called

## Question

Can the library prove which files a vector came from, so that an application can keep vectors for years and trust them?

## Change

A second way to load a BERT model on the CPU, beside the ordinary service:

- It copied the files of the model into a private directory and built the model from the copy.
- It took a digest of everything before and after the build and compared the two.
- The caller could hand in a program that confirmed the digests and added evidence of its own.
- It counted memory and waiting requests against limits that the caller had to give.
- It had no cache, because a cached vector could not show its evidence.

The record of that time also refused a method `identity()` on the ordinary service, because any service could then claim
a name without a proof.

## Method

No measurement. After the release every crate, example and program of the repository was searched for a caller.

## Numbers

| what                                            |         size |
| ----------------------------------------------- | -----------: |
| all of it, with tests                           | 14,000 lines |
| of that, the prepared modules of the BERT model | 10,045 lines |
| of that, `lattice_embed::service::prepared`     |  3,997 lines |
| callers outside its own tests                   |            0 |
| from the landing to the withdrawal              |      55 days |

## Outcome

It was released in 0.14.0 and removed in 0.15.0, which was a breaking change. The small answer that took its place is a
method that gives a name, or says that there is none. That is the method the first record had refused. What made it safe
is the answer "there is none": a service that knows nothing cannot claim anything by accident.

## Cause

It was written before anybody had asked for it. The question of an application was "may I compare these two vectors",
and the code answered "can I prove to a stranger what was read". Nobody in this project needed the second.

The lines cost something all the same. Every change near the service had to be built and reviewed together with them.

## Not measured

What the copy and the two passes over the files cost in time and memory.

## When to try again

When an application has to convince somebody else, who does not trust it, which files were read. Or when the files can
be changed by others while a model loads. Start from that application and its caller, not from the library.
