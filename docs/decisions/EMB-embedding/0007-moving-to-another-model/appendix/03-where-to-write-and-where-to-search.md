---
adr: EMB0007
appendix: 03
kind: specification
date: 2026-12-31
---

# Where to write and where to search

This is what the code does. `crates/embed/docs/backfill.md` and `crates/embed/docs/migration.md` explain it with
examples. A change of this page and of the code go together.

## The steps

| call              | allowed in                                                 | leads to                                    |
| ----------------- | ---------------------------------------------------------- | ------------------------------------------- |
| `start`           | planned                                                    | running                                     |
| `record_progress` | running                                                    | running, or completed when the work is done |
| `record_skip`     | running, while texts done and left out are below the total | running                                     |
| `pause`           | running                                                    | paused                                      |
| `fail`            | running                                                    | failed                                      |
| `resume`          | paused, failed                                             | running                                     |
| `cancel`          | planned, running, paused, failed                           | cancelled                                   |

`record_skip` never completes a move. If the last text is left out, `record_progress(0)` completes it.

The coordinator passes on `start`, `pause`, `resume`, `cancel` and the report of an error with a single text. Its
`record_batch` calls `record_progress`. It has no `fail` and no `record_skip`.

`record_batch` also keeps a count of its own of everything that was reported. This count grows even when the controller
refuses the report because of its state.

## The answers

| state                          | `routing_config`: search, write | `route_query`                             | `route_request`: new text, old text |
| ------------------------------ | ------------------------------- | ----------------------------------------- | ----------------------------------- |
| planned                        | old, old                        | old                                       | old, old                            |
| running, double writes         | old, both                       | new from the set part on, before that old | both, old                           |
| running, single writes         | old, old                        | old                                       | old, old                            |
| paused, failed, cancelled      | old, old                        | old                                       | old, old                            |
| completed, within the set time | new, both                       | new                                       | new, new                            |
| completed, later               | new, new                        | new                                       | new, new                            |

In the time after the end both are written, also when double writes were off during the move.

The set part is compared with the texts done divided by the total. Texts that are left out do not make this total
smaller. A move of no texts counts as done.

## The settings

| setting                  | default | meaning                                                    |
| ------------------------ | ------- | ---------------------------------------------------------- |
| `batch_size`             | 100     | the largest next batch                                     |
| `max_concurrent`         | 4       | a note for the application, not enforced                   |
| `dual_write`             | yes     | write new texts to both while the move runs                |
| `target_query_threshold` | 0.8     | the part from which `route_query` may choose the new index |
| `rollback_window_secs`   | 86,400  | how long both are written after the end                    |

The next batch is the total without the texts done and left out, and at most `batch_size`. It is 0 when the move does
not run.

## What can be saved

The plan, the state, a report of the progress, the settings and the answer of `routing_config` can be written as JSON
and read again. The controller and the coordinator cannot, and there is no way to build one from a saved state. States
that an older version saved can still be read: the older names of the states are known, and a missing count of texts
left out is read as 0.
