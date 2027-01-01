---
id: EMB0007
title: Moving stored vectors to another model
status: accepted
date: 2026-12-31
accepted: 2026-05-13
depends_on: [EMB0003, EMB0004]
amends: []
supersedes: []
amended_by: []
superseded_by: []
was: [ADR-019]
---

# EMB0007: Moving stored vectors to another model

## Instruction

Let an application change its embedding model while it keeps working. Search stays complete during the move, no new text
is lost, and there is a way back.

## Context

Vectors of two models cannot be compared (EMB0004). An application that changes its model has to compute every stored
text again. With many texts that takes hours, and people keep searching and adding texts in that time.

Three things then go on at once. The old texts get new vectors. New texts arrive and must not be missing from either
side. Questions need an index that is complete.

After the change the new model may turn out worse. Going back must not lose the texts that came in since.

`lattice-embed` has two parts for this. `MigrationController` in `src/migration/` keeps the state and counts the work.
`BackfillCoordinator` in `src/backfill/` holds one and says where to write and where to search. No program in this
repository uses them, only their tests.

## Assumptions

| id | statement                                                                | where it was read                                              | fails with it |
| -- | ------------------------------------------------------------------------ | -------------------------------------------------------------- | ------------- |
| A1 | The application has room for two indexes until the way back is given up. | it is asked of the application and not checked                 | D1, D5        |
| A2 | The number of old texts is known at the start and does not grow.         | `MigrationPlan::total_embeddings`, which nothing changes later | D6            |
| A3 | One process does the move from start to end.                             | the coordinator cannot be built from a saved state             | D5, D6        |

## Decisions

### D1: Each model has an index of its own, and lattice only says which one to use

The coordinator does not read texts, does not embed, stores nothing and starts no worker. It answers two questions,
where to write and where to search, and it counts. Everything else is the work of the application, the two separate
indexes included.

Violated when: a part of this code writes to an index, or vectors of two models lie in one list.

### D2: A move has six states, and a failed one can go on

A move is planned, running, paused, failed, completed or cancelled. A paused and a failed one can be resumed with their
counts. Completed and cancelled are final. A step that is not allowed returns an error and changes nothing. The steps
are in [appendix 03](appendix/03-where-to-write-and-where-to-search.md).

An error with a single text is counted and does not stop the move.

Violated when: a call in the wrong state changes a count or the state of the controller.

### D3: While the move runs, a text is written to both indexes

The write side is a list of models, and the application takes it from `routing_config`. While the move runs, the list
holds both. So the new index does not fall behind, and the old one stays complete for the questions.

`route_request` is a shorter answer and not enough by itself. For an old text that was changed it says the old index
only, although the new one may already hold a vector of the former words. And after the end it says the new index only,
also in the time in which D5 wants both.

Writing to both can be switched off. New texts are then missing from the new index, and the application has to add them
before it searches there.

Violated when: the move runs with double writes on, and a new text reaches one index only.

### D4: Questions stay with the old index until the new one is nearly complete

`route_query` sends questions to the new index when the move is completed. It may do so earlier, if texts are written to
both and a set part of the old texts is done. That part is 0.8 by default. With less than 1.0 some old texts cannot be
found for a while. An application that does not accept this sets 1.0.

`routing_config` has no early change: its model for questions stays the old one until the end. An application that wants
the early change asks `route_query` for questions and `routing_config` for writes.

Without double writes there is no early change, because new texts exist in the old index only
([appendix 02](appendix/02-questions-that-missed-new-texts.md)).

Violated when: a question goes to an index that new texts do not reach.

### D5: For a day after the end both indexes are kept up

For 24 hours after the last batch, questions go to the new index and texts are written to both. The time can be set. An
application that goes back in this time points its questions to the old index and has lost nothing.

The clock belongs to the process. After a restart the time counts as over.

Violated when: a text that was written in this time is missing from the old index.

### D6: A batch is counted after it is stored, and a text that is left out is counted apart

The application reports a batch when its vectors are stored for good, and not before. A text that can never get a vector
is reported with its reason. It makes the work smaller, and it does not count as done. The move is completed when the
texts that are done reach the total without those left out.

A report is refused if it would count more texts as left out than there are
([appendix 01](appendix/01-left-out-twice.md)), or if the count would leave the range of the number. Nothing changes
then, and a smaller report may follow.

Violated when: a move is completed while a text has neither a vector nor a reason.

## Alternatives

- **Build the new index beside the old one and change over in one step.** No double writes are needed. New texts that
  came during the work are missing at the change, or the application stops taking them.
- **Write new texts to the new index only.** It is simpler. Going back then loses them.
- **A mark on each text that says which model it has.** It is exact. Every application would need a new column, and the
  state of the whole move is enough.
- **One transaction of a database.** An index of vectors has no transactions that reach this far.

## Consequences

- An application needs room for two indexes for the time of the move and a day after it, and embeds each new text twice.
- With a slow new model each write becomes slower. The application can pause or switch double writes off, at the price
  named in D3.
- The number of batches at the same time is in the settings and nothing in lattice enforces it.

## Evidence

Paths are relative to `crates/embed/src`.

- D2 test `migration/tests.rs::test_invalid_transitions`
- D2 test `migration/tests.rs::test_fail_and_resume`
- D3 test `backfill/tests.rs::test_routing_config_during_migration`
- D4 test `backfill/tests.rs::test_route_query_stays_legacy_without_dual_writes`
- D4 test `backfill/tests.rs::test_route_query_target_when_above_threshold`
- D5 test `backfill/tests.rs::test_routing_config_after_completion_in_rollback_window`
- D5 test `backfill/tests.rs::test_routing_config_after_rollback_window_expires`
- D6 test `migration/tests.rs::test_record_skip_rejects_exceeding_total`
- D6 test `migration/tests.rs::test_progress_overflow_is_retryable`
- D6 test `backfill/tests.rs::test_next_batch_size_accounts_for_skipped`

## Open

- D1: a plan names two models and no vector space. A new version of lattice can change the vectors of a model that keeps
  its name, and such a move cannot be told from no move. The plan should carry the two names of EMB0004. Issue 4134.
- D2, D5: a move cannot be continued after a restart. The state can be saved, but nothing builds a coordinator from it,
  and the day of D5 is lost. Issue 4135.
- D3: while a move is paused or failed, new texts go to the old index only. After it is resumed nobody adds them to the
  new one, because the total is fixed. Until that is solved, an application adds them itself. Issue 4135.
- D3: `route_request` and `routing_config` do not agree on a changed old text. Issue 4135.
- D2, D6: the coordinator has no call to report a text that is left out, and none to report a failure. Only the
  controller has them. Issue 4135.
- All: no application has used these parts, so nothing here was tried with a real store. Issue 4135.

## References

| No. | File                                                                                          | Kind          | What it is                                                     |
| --- | --------------------------------------------------------------------------------------------- | ------------- | -------------------------------------------------------------- |
| 01  | [01-left-out-twice.md](appendix/01-left-out-twice.md)                                         | evidence      | A text reported as left out twice could end the move too early |
| 02  | [02-questions-that-missed-new-texts.md](appendix/02-questions-that-missed-new-texts.md)       | evidence      | Questions went to an index that new texts did not reach        |
| 03  | [03-where-to-write-and-where-to-search.md](appendix/03-where-to-write-and-where-to-search.md) | specification | The states, the steps and the two answers in each state        |
