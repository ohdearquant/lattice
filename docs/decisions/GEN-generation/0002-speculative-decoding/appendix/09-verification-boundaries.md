---
adr: GEN0002
appendix: 09
kind: evidence
date: 2026-10-29
commit: separate fix and control builds, exact revisions unrecorded
machine: Metal host, Qwen3.5 fixtures, chip unrecorded
command: Focused recurrent draft tests for the remaining allowance and an accepted stop
---

# Reserving room and removing a proposed stop

## Question

What must be cut from a recurrent draft before the target advances? Check two boundaries
separately. One request has room for only the pending token. Another contains a proposed stop.

## Method

Run the focused case with the boundary check in place, remove just that check and look for the
expected state mismatch. Restore the check and look for the state witness again. Count the
focused test result independently of the enclosing command.

## Numbers

| Boundary            | With the check                   | With the check removed                    | After restoration                     |
| ------------------- | -------------------------------- | ----------------------------------------- | ------------------------------------- |
| Remaining allowance | 40 passed, witnesses at 1 and 2  | 39 passed, 1 failed, observed 5 against 1 | 40 passed, both witnesses             |
| Proposed stop       | 41 passed, state witness present | 1 focused failure, observed 4 against 3   | 1 focused pass, state witness present |

The earlier stop build also failed with 4 against 3. A separate integration run retained the
allowance witnesses and 40 focused passes. The outer commands exited with status 1. Only the
individual results and their markers support these observations.

## Outcome

Reserve the pending position and send at most the remaining allowance minus one proposals to
the target. Exclude the proposed stop and anything after it. The target can still choose to stop.

## Cause

A verified position can change both the attention cache and recurrent history. Removing a token
from the displayed text after that advance cannot undo the state change.

## Not measured

The controls do not establish a clean overall run, a speed gain or coverage of every stop
mechanism. [Elapsed rows](07-timing-the-boundaries.md) survived separately.

## When to try again

Keep the failing examples when changing draft depth, introducing partial verification or saving
a prefix. Compare continuation scores with a fresh run after each boundary.
