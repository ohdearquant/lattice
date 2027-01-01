# Decisions

Every lasting decision about lattice belongs here, one folder per decision record. A record says what must
be true, why the other choices lost, and what would show it broken. Its `appendix/` holds the measurements
behind it, the failed ones first: an idea that did not work is written down with its numbers, so that
nobody has to try it twice.

The records in [`docs/adr/`](../adr/INDEX.md) are older and move here one topic at a time. Until a topic
has moved, its records there stay in force. A file that has moved leaves a short page behind that names its
successor.

## How to read a record

- The id is a topic's three letters and four digits, `GEN0001`. One decision in it is `GEN0001/D8`. Code,
  tests and issues cite the id, never a path.
- **Decisions** says what holds now. **Evidence** names the test, bench or appendix that would show each
  decision broken. **Open** lists what is not settled.
- An appendix of kind `evidence` is never edited after it lands. A newer measurement is a new file. An appendix
  of kind `specification` holds the exact form of something, such as a file or a response. It says what holds
  now and changes together with the code.
- An experiment page answers the same questions each time: what was asked, what changed, on which machine,
  the numbers, the outcome, the cause if it was measured, what was not measured, and when it is worth
  trying again.
- [`moved.json`](moved.json) says for each old number which record it went into.

## Topics

| topic                           | what it covers                                  |
| ------------------------------- | ----------------------------------------------- |
| [GEN](GEN-generation/README.md) | Choosing the next token and ending a generation |
| [EMB](EMB-embedding/README.md)  | Turning a text into a vector                    |
| [KRN](KRN-kernels/README.md)    | The innermost loops on the processor            |
