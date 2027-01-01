---
adr: EMB0002
appendix: 03
kind: evidence
date: 2026-12-31
copied_from: the description of pull request 4097, <https://github.com/ohdearquant/lattice/pull/4097>
---

# A thread for the load

## Question

The library used Tokio for one call, `spawn_blocking`. Can the load run without it, and does anyone pay for that?

## Change

The service starts one `std::thread` for the load and returns a future that the thread wakes at its end.

## Method

The program `embed` before and after the change, with bge-small-en-v1.5 and multilingual-e5-small: the vectors byte by
byte, and the time from start to end, 40 runs for each program and model in alternating order. Apple silicon, with other
work on the computer. The packages were counted with `cargo tree -e normal`.

## Numbers

| build                                             |    before |     after |
| ------------------------------------------------- | --------: | --------: |
| outside packages, `native` without other features |        32 |        31 |
| outside packages, default features, macOS         |        73 |        72 |
| outside packages, default features, Linux         |        66 |        65 |
| bytes of the program `embed` for Apple silicon    | 4,919,520 | 4,760,944 |

The vectors are the same bytes. The medians of the times differ by less than the runs of one program do.

## Outcome

It went in. A program without a Tokio runtime can now use the crate. Before, its first request panicked.

Three faults were put in on purpose, and a test caught each: a new thread for every caller, a finished load that is never
cleared, and settings that stay open after a load has started.

## Cause

Does not apply. Nothing got slower or faster that could be seen.

## Not measured

Times on a quiet computer. The numbers above say that no cost was visible. They are no figure for the speed.

## When to try again

If the library ever needs a second job beside the load, count first how many threads a program with ten services starts.
