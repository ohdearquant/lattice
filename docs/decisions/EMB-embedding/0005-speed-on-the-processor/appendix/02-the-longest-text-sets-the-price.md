---
adr: EMB0005
appendix: 02
kind: evidence
date: 2026-07-07
copied_from: <https://github.com/ohdearquant/lattice/pull/672>, <https://github.com/ohdearquant/lattice/issues/677> and <https://github.com/ohdearquant/lattice/pull/701>
---

# The longest text sets the price

## Question

The first form computed a batch one text after the other, and a batch of 64 was no faster per text than a batch of one.
How much does one pass for all texts gain, and what does it cost to bring them to one length?

## Change

Two steps. The first filled every text up to the length of the longest and computed all rows together. The second left
out the filling: the tokens of all texts lie one behind the other, and a list says where each begins.

## Method

Apple silicon, before and after on the same machine. First step: all-MiniLM-L6-v2, with other work on the machine.
Second step: `bge-small-en-v1.5`, one program, with only the two changed files exchanged.

## Numbers

The first step, in texts per second:

| texts in a batch | one after the other | one pass with padding |       gain |
| ---------------: | ------------------: | --------------------: | ---------: |
|                8 |          440 to 520 |        1,240 to 1,305 | 2.4 to 3.0 |
|               32 |          458 to 507 |        1,520 to 1,590 | 3.0 to 3.5 |
|               64 |          446 to 486 |        1,552 to 1,571 | 3.2 to 3.5 |

A single text stayed at 1.85 ms against 1.87 ms.

The second step:

| batch                               |     time without padding against with |
| ----------------------------------- | ------------------------------------: |
| three texts of 5, 30 and 100 tokens |      44.2 percent less (43.7 to 44.7) |
| three texts of 100 tokens           | no change that can be told from noise |

The second row first read 23 percent slower. Then the same program was measured against itself and read 16.9 percent
faster. Nothing is filled up in that batch, so both forms do the same work.

## Outcome

One pass for all texts went in on 2026-07-05, and two days later without padding (D1). The form with padding is kept in
the tests, as the slow way that the fast one is compared with.

The longest text of a batch comes back with the same bits in both forms. The shorter ones differ by about 0.0000002.

## Cause

A product over many rows uses the processor better than many products over few. Rows that only fill up cost as much as
real ones and are thrown away. With texts of 5 and 100 tokens, 200 rows were computed for 105 real ones.

The difference in the last bits comes from the order of adding. It changes with the number of rows, also when the added
rows count nothing.

## Not measured

The worst case that was the reason for the second step, 63 short texts and a long one, was worked out and not timed.
None of these numbers is from Linux.

## When to try again

Only for texts of one length. There the two forms could not be told apart on Apple silicon, and Linux was not measured.
With mixed lengths the filled rows are work that nobody reads, on every machine.
