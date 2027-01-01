---
id: EMB0001
title: A sentence encoder with no outside packages
status: accepted
date: 2026-12-28
accepted: 2026-12-29
depends_on: []
amends: []
supersedes: []
amended_by: []
superseded_by: []
---

# EMB0001: A sentence encoder with no outside packages

## Instruction

Give an application that accepts no outside packages a small encoder that turns a text into the vector of
multilingual-e5-small. It builds with the standard library alone, and one person can read all of its source before they
take it. Its vectors are the ones the published model gives, up to rounding.

Code that serves one model lives in the crate of that model (D1). The default model of khive OS is another one,
EmbeddingGemma 2, in [EMB0009](../0009-embeddinggemma-2-without-packages/ADR.md). What both models use is in
`crates/encoder`.

This record was changed on 2027-01-01. Each decision now says where it comes from. What changed:

- D1: one crate held the model and the shared parts. Now each model has its own, and a feature that is off by default
  may use the graphics processor of an Apple machine.
- D3: equal bits were promised on every processor. Nothing outside this record asked for that, and it ruled out faster
  kernels and the graphics processor. Equal bits now hold on one backend, and a limit holds between two.
- D6: the word rows could only be read from the file. A mapped form may now stand beside that.
- D10 is struck. It kept all unsafe code of a crate in one file, and so kept the GELU of one model in the shared crate.
- D11 is new, and says what a release note names. None of these crates is published.

## Context

`lattice-model-bert` runs this model today. It brings 55 outside packages with everything below it: hashing, a thread
pool, regular expressions, Unicode tables, JSON, base64, half floats, memory mapping and logging. They serve several
families of models and their published files. This application runs one model from one file.

The model has 12 layers of width 384. Its published weights take 470,641,600 bytes in full precision. Of these,
384,056,832 are the word table, with one row for each of 250,037 word pieces, and 85,174,272 are the layers. A question
of 17 pieces reads 17 rows of the table.

## Assumptions

| id | statement                                                                                                                                         | where it was read                                                      | fails with it |
| -- | ------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- | ------------- |
| A1 | The normalization table of the model is part of its `tokenizer.json`.                                                                             | `crates/tokenizer/src/sentencepiece/precompiled.rs`                    | D4            |
| A2 | Half precision holds every published value of a matrix, a normalization and the word table without a change.                                      | [appendix 01](appendix/01-half-precision.md)                           | D4            |
| A3 | Reading the word rows of a question costs a few milliseconds at most from the disk, and microseconds after that.                                  | [appendix 02](appendix/02-word-rows.md)                                | D6            |
| A4 | Sum, difference, product, quotient, square root and fused product of `f32` are rounded as IEEE 754 says, and very small numbers stay as they are. | documentation of the primitive type `f32` in the Rust standard library | D3            |

## Decisions

### D1: Each model in its own folder, and one crate for what they share

The model crate is `lattice-encoder-e5-small` in `crates/models/bert/encoder`. It runs encoders built like
multilingual-e5-small: Unigram word pieces, learned positions, a normalization after the attention and after the
feed-forward matrices of each layer, GELU as its definition says and not in the tanh form, and the mean over all pieces.
The sizes may differ within the limits of D5. It holds the word pieces, the order of the layers, the sizes of its file
and the writer for it. A model that is built in another way gets a crate in its own folder and a record of its own.

`lattice-encoder` in `crates/encoder` holds what two models use: the arithmetic on the lanes and on the matrix unit,
reading, checking and writing the tables of a file, and the strict entry point. It names no model and its list of
dependencies is empty. What one model alone uses belongs in the crate of that model. The GELU is such a part: this model
takes the exact form and EmbeddingGemma 2 the tanh form, with another polynomial.

In its default build a model crate depends on `lattice-encoder` and on nothing else. A feature that is off by default
may add what the graphics processor of an Apple machine needs. Below, "the crate" means the model crate and the shared
one together, as an application takes them. They build on Unix systems, because they read their file at given positions.

The split changes no bit of a vector of multilingual-e5-small, no byte of its file and no name of its vector space. The
names, arguments and errors that a caller uses stay too, so a caller changes the name of the crate and nothing else.

Comes from: the instruction.

Violated when: the default build of a model crate takes a dependency other than `lattice-encoder`, `lattice-encoder`
names a model, or a crate has a setting that no supported model uses.

### D2: The vectors are those of the published model, up to rounding

The word pieces of a text are the ones that the `tokenizers` library finds with the `tokenizer.json` of the model,
except that a space at the end of a text gives no piece. For 35,003 texts this was so
([appendix 04](appendix/04-published-pieces.md)). Each number of the vector lies within 1e-6 of the one that the Python
package `transformers` gives in full precision. For five texts the largest difference was 1.3e-7
([appendix 03](appendix/03-exact-gelu.md)). Equal bits are not asked for, because that package takes other matrix
kernels on other systems. The comparison is a test of `lattice-model-bert`, so this crate stays without dependencies,
and a copy of its source needs nothing else to build.

The older code differed in two ways when this crate was written. `lattice-model-bert` computed GELU in its tanh form,
and that moved the numbers of the five vectors by up to 2e-4. It computes the exact form now. `lattice-tokenizer` adds
the scores of the pieces in `f32`. With such sums 8 of 33,777 real texts got other pieces. This crate did both at first
and gave them up before any vector was stored.

Comes from: the instruction, and the two differences above, which were measured in appendices 03 and 04.

Violated when: one text gives another piece, or one number of a vector lies further away.

### D3: The same bits on one backend, and a limit between two

The same file and the same text give the same bits on every run and every thread of one backend. A backend is one way to
compute on one kind of processor. Vectors written on one machine are searched on another, so between two backends each
number of a vector differs by at most 2e-6, the limit of
[EMB0009/D3](../0009-embeddinggemma-2-without-packages/ADR.md). Where a measurement finds equal bits between two
backends, it is reported. Nothing depends on it, and a faster kernel within the limit may change the bits.

Today's kernels give equal bits on every processor that was measured. The arithmetic is written once, over four lanes of
`f32`, with one order for all additions and with products that are added in a single rounding. The lanes exist twice: with NEON
instructions, and in plain Rust for every other processor. On x86-64 the plain form is compiled a second time for AVX2
and FMA, which changes the speed and not the bits. In that build the matrix products, the exponential and the GELU are
written once more, for eight values at a time. The exponential and the GELU take the same constants as the plain form,
and the sum of the exponentials keeps the order of four lanes. An x86-64 processor without these two runs the plain form
as it is. Each product with a single rounding is then computed in software, which is slow. The crate accepts such a
processor and does not warn.

Apple processors from the M4 on have a matrix unit (SME2) that adds 256 products at a time, each to its own sum and in a
single rounding. On macOS the crate gives it the matrix products, in the order of the lanes, so the bits stay the same.
Everything else runs on the lanes. The crate asks for the unit at each text. It takes the lanes for all of a text when
the vectors of the unit do not hold 16 values, or when the calling thread has work of its own in the unit. The memory of
a call grows by the rows that the unit reads as columns, about 0.8 MB for 512 pieces.

The exponential and the GELU are computed in the crate, because the mathematical library of a system may round in its
own way. The name of the vector space (D9) names no processor, because vectors within the limit can be compared.

The promise is about numbers, not about the bits inside a NaN, and it does not cover a process that has changed how its
processor rounds.

The tests record the bits of today's kernels. They show a change that nobody meant to make. A change that is meant, and
that stays within D2, records new bits.

Comes from: equal bits on one backend are a choice of this record, and the tests hold it. The limit comes from the
measurement in [EMB0009, appendix 02](../0009-embeddinggemma-2-without-packages/appendix/02-limit-against-the-reference.md).

Violated when: two runs on one backend give other bits, or a number differs by more than 2e-6 between two backends.

### D4: One model file, with the same bytes from every run

The crate reads one file of its own format and no published file. A writer behind the feature `write` makes it from the
tables of the tokenizer and the weights. The file starts with a magic and the version of the format. Then come its sizes
and, in a fixed order and without gaps, all numbers in little-endian: the name of the vector space, the SHA-256 of both
source files, the prefixes, the tables of the tokenizer, the positions, the weights and the word rows. The same two
source files give the same bytes on every run and every machine, so an application can pin one digest.

The weights and the word rows are in half precision. That nearly halves the file and changes no vector, because it holds
each published value exactly. The writer refuses a value that half precision would change, and it refuses parts that the
reader would refuse.

The tokenizer keeps some characters together before it looks them up. Which ones is data in the file, as ranges of
characters with their classes. The crate holds no Unicode table.

Comes from: the instruction allows no package that reads JSON, base64 or Unicode tables. Half precision comes from
appendix 01. Equal bytes from every run are a choice of this record, and the tests hold it.

Violated when: two runs of the writer give different bytes, or the crate reads a published file.

### D5: A damaged file cannot ask for memory

The reader compares the sizes in the header with the length of the file before it reserves memory for them. The parts
follow each other without gaps, so one wrong size of a table never fits the length. Whatever fits still has limits: 1
GiB before the word rows, 1,024 added tokens, 24 layers, a width of 1,024 and a feed-forward width of 4,096. The crate
is meant for systems with 64 bits. A process with 32 bits may not get 1 GiB, and then the allocation ends it.

The tables of the tokenizer are checked once more, so that no text can make a lookup run without an end or grow without
a limit. A piece has a word row. A replacement of the normalization takes at most 1,024 bytes, as in
`lattice-tokenizer`. The ranges of characters stand in order, do not overlap and name a known class. The edges of a node
in the table of pieces stand in the order of their bytes and lead to later nodes, and no node is more than 255 bytes
deep.

The reader does not find a changed weight, or a changed entry that leaves a table in order. Those give a wrong vector,
wrong pieces or an error. The digest of the file finds them, and D7 leaves that to the caller.

Comes from: a choice of this record, and the tests hold it.

Violated when: a file with one wrong size of a table or with a table out of order is opened, or memory is reserved for a
size before it is compared.

### D6: The word rows stay in the file

Opening a file reads everything but the word rows. Each text then reads the rows of its own pieces from the open file.
On a Linux system on arm64, 17 rows of the published file, which are twice as long, took 0.43 ms from the disk and
0.0045 ms from memory ([appendix 02](appendix/02-word-rows.md)). The crate has no function that reads the table ahead,
because a caller that computes the digest of the file has just read all of it. In this form the crate maps no memory, so
a file that gets shorter gives an error and does not end the process.

A mapped form of the word rows may stand beside this one. Apple silicon is the reason: on an M6 a row that was not in
memory took about 250 microseconds, ten times as long as on Linux. In a mapped file that gets shorter, a read ends the
process, so the caller chooses that form and keeps the file unchanged. No crate has it yet. The caller can also keep all
rows in memory, with `Snapshot` of the strict entry point.

Comes from: the measurement in appendix 02.

Violated when: the memory of an open encoder grows with the number of its word rows, and the caller did not choose that.

### D7: The caller owns threads, digests and logs

`encode` runs on the thread that calls it. Several threads can share one encoder, and each gets the bits that one thread
gets. The crate starts no thread, keeps no global state, writes no log and computes no digest. A fault comes back as an
error.

Comes from: a choice of this record. A test holds the part about shared encoders.

Violated when: a call starts a thread or prints, or a thread that shares an encoder gets other bits.

### D8: A long text is cut

The model has 512 positions, and the marks at the start and at the end take two of them. A text of more than 510 pieces,
its prefix among them, keeps the first 510 and the mark at the end, as in the existing encoder. The call does not say
that it cut. `pieces` gives the number of pieces of a text with its role before the cut, without running the model, and
`MAX_PIECES` is the 510. A caller that needs the whole text compares the two and divides the text.

A text is normalized and divided before the cut, so the time and the memory of a call grow with the length of its text,
and an application that takes texts from outside limits them itself.

Comes from: the 512 positions of the model, and the way `lattice-model-bert` cuts.

Violated when: a long text keeps other pieces than its first 510, or `pieces` gives another number than the whole text
has.

### D9: A text has a role, and a vector has a space

This model expects `query:` before a question and `passage:` before a text to be found, each followed by one space. The
caller names the role, and the crate adds the prefix from the file. `space()` gives one string that names the model, its
revision, the pooling, the size and the number format. An application stores it beside its vectors and compares only
vectors with equal names. A call returns a vector of length 1 or an error, so a file whose weights give no such vector
puts nothing into an index.

Comes from: the two prefixes are in the description of the published model. The name of the space and the check of the
length are choices of this record, and a test holds the second.

Violated when: a text can be encoded without a role, or a call returns a vector of another length.

### D10: Unsafe code in one file of a crate (struck)

Struck on 2027-01-01. The number is not used again. Unsafe code in these crates follows KRN0001/D5, as everywhere in
lattice: a safe function stands before every unsafe one. The compiler refuses unsafe code in each crate, except where a
file or a module allows it by name.

### D11: A release note names a crate that it leaves out

When a version of lattice leaves one of these crates out, its release note says why in the same line. No crate of this
record is published today.

A comparison wider than ten texts is still to be made: 2,048 texts, encoded with the crate and with `transformers` in 32
bits. They reach from one piece to 512, in both roles, in English, Chinese and other languages, with program code and
with texts of rare characters. The limit is the one of D2, 1e-6 for each number. It was set before the comparison and is
not changed by it.

Comes from: 0.23.0 and 0.24.0 left the encoder out and gave no reason.

Violated when: a release note leaves a crate out without a reason.

## The strict entry point

D6 through D9 describe `Encoder`. A host that stores and searches vectors can instead
call [`StrictEncoder`](../../../../crates/encoder/src/strict.rs). It reads the same converted file. It is written once,
in `lattice-encoder`, and takes the model as a parameter. Each model crate gives it out under the same name with its own
model filled in. The trait behind that parameter is for the model crates of lattice and may change in any version.

The following rules apply to that entry point. The numbers are those of multilingual-e5-small.

The host opens the file and supplies a trusted `Pin` obtained separately and a fresh SHA-256 state of its own. `open`
reads from byte zero on that handle. It checks the length and digest of the entire file, the two source digests recorded
by the converter, the label, the width and both literal prefixes. Verify both source files at conversion time. The host
needs only the converted file and its pin at run time.

The host chooses how to keep the [word rows](../../../../crates/encoder/src/file.rs) at open time.

- Normally choose `PrivateFile`. After verification the encoder keeps the handle and reads rows as needed. The host must
  prevent writes and truncation from before opening through the last use. A read-only handle alone cannot ensure this.
- If the host cannot keep the file immutable, choose `Snapshot`. The encoder keeps the very bytes it hashed and releases
  the handle. For multilingual-e5-small the extra word table occupies 250,037 × 384 × 2 = 192,028,416 bytes in the
  application. The change in resident memory depends on the host.

The caller supplies raw texts and one role per batch. `count` includes the prefix and both marks even above 512.
`tokenize` and `embed` reject an input above 512 with its index, full count and limit. The host bounds input bytes and
concurrency. `embed` checks every input before reading any word row. It runs on the calling thread, starts no threads
and returns the rows in order. Beside it a model crate may offer a form that gives its work in parts to the application,
which runs them on threads of its own. That form gives the same bits. An empty batch, a blank text, a stop request
observed by the encoder or any other error yields no rows. The batch alternative below would have started threads.

Both roles and both storage choices share one `Identity`. The encoder takes the mean in `f32`, then normalizes once in
order in `f64`. Its name includes this rule and the file digest. Store the full identity alongside the vectors and
require equality before comparing them. Vectors labeled only with `Encoder::space()` belong to a different space. The
host also keeps track of how it prepares documents and scores matches.

The [strict tests](../../../../crates/models/bert/encoder/src/tests.rs) cover the pin, both storage choices, the
boundary at 512, cancellation and both normalization rules.

## Alternatives

- **`lattice-model-bert` with fewer packages.** Several could go, and some would stay. The instruction allows none.
- **One crate with both models in it.** It saves two names on crates.io. An application that wants one model takes the
  source of both.
- **One crate for each model with a copy of the arithmetic.** An application reads one folder. The kernels and the
  unsafe code then exist twice and have to be checked twice.
- **Read the published files.** It saves the writer. It puts a JSON parser, base64 and Unicode tables into the crate,
  and every start parses 17 MB of JSON.
- **Map the whole file into memory.** It saves the copy of the layers. It needs unsafe code, and a file that gets shorter
  while it is mapped ends the process. D6 leaves room for a mapped form of the word rows.
- **Weights in full precision.** The file took 481,444,351 bytes instead of 246,827,263, with the same vectors.
- **The matrix products of the Accelerate library.** It uses the same unit and comes with macOS. It was left
  out because it does not promise equal bits on another system. D3 no longer asks for them.
- **Weights in 8 bits.** They would make the file smaller and the matrix products faster. They change the vectors, so
  they need a measurement of quality of their own. The file has a version, so they can come later.
- **The vectors of the existing encoder.** For equal bits this crate would need its matrix kernel of each system. Its
  tanh form of GELU is a thousand times further from the published model than rounding is, and not faster
  ([appendix 03](appendix/03-exact-gelu.md)).
- **Three classes of characters in the source, without ranges.** Two clusters came out in other pieces than in the
  existing tokenizer: U+00A9 U+200D U+2139 U+0301 and U+0915 U+094D U+0958 U+0301.
- **A function for many texts at once.** It would start threads, and the callers it was meant for have their own.

## Consequences

- An application ships the converted file. It cannot start from a published checkpoint alone.
- An application that changes from `lattice-model-bert` to this crate encodes its texts again.
- The matrix kernels exist twice until `lattice-compute` takes them from here.
- A change to the arithmetic moves the recorded bits, and a test says so. Stored vectors can still be compared as long
  as D2 holds.
- A new version of the format needs new files, because the reader refuses every other version.

## Evidence

The published comparison covers five queries and five passages. CI skips `real_encoder_matches_published` (`#[ignore]`), which passed
in a manual release run on an M6 at `f53bfa9d7fb2ad04466b343d1b63133f84b4151f` with `LATTICE_E5_DIR` set.

- D1 test `crates/encoder/src/tests.rs::the_crate_has_no_dependency`
- D1 test `crates/models/bert/encoder/src/tests.rs::the_shared_crate_is_the_only_dependency`
- D2 test `crates/models/bert/encoder/src/tests.rs::softmax_and_gelu_are_close_to_their_definitions`
- D2 test `crates/models/bert/encoder/src/tests.rs::the_pieces_of_a_word_do_not_depend_on_the_text_before_it`
- D2 test `crates/models/bert/tests/encoder_file.rs::synthetic_encoder_matches_bert`
- D2 test `crates/models/bert/tests/encoder_file.rs::real_encoder_matches_published`
- D2 appendix 03
- D2 appendix 04
- D3 test `crates/models/bert/encoder/src/tests.rs::a_vector_has_the_recorded_bits`
- D3 test `crates/encoder/src/tests.rs::both_kinds_of_lanes_give_the_same_bits`
- D3 test `crates/models/bert/encoder/src/tests.rs::every_kind_of_lanes_gives_the_same_bits`
- D3 test `crates/encoder/src/lanes.rs::wide_tiles_match_every_bit_and_keep_the_stride`
- D3 test `crates/encoder/src/lanes.rs::wide_weights_keep_the_four_lane_order`
- D3 test `crates/models/bert/encoder/src/tests.rs::the_gelu_has_the_same_bits_on_every_kind_of_lanes`
- D3 test `crates/encoder/src/tests.rs::the_matrix_unit_gives_the_bits_of_the_lanes`
- D3 test `crates/models/bert/encoder/src/tests.rs::both_paths_of_a_processor_with_a_matrix_unit_agree`
- D3 test `crates/encoder/src/lanes.rs::a_thread_that_uses_the_matrix_unit_gets_the_lanes`
- D4 test `crates/models/bert/encoder/src/tests.rs::a_model_file_has_the_recorded_bytes`
- D4 test `crates/models/bert/encoder/src/tests.rs::half_precision_holds_a_weight_or_the_writer_refuses_it`
- D4 test `crates/models/bert/encoder/src/tests.rs::the_writer_refuses_an_id_without_a_word_row`
- D4 test `crates/models/bert/tests/encoder_file.rs::real_encoder_matches_published`
- D4 appendix 01
- D5 test `crates/models/bert/encoder/src/tests.rs::a_damaged_file_is_refused_before_its_sizes_are_used`
- D5 test `crates/models/bert/encoder/src/tests.rs::a_damaged_table_is_refused`
- D5 test `crates/models/bert/encoder/src/tests.rs::the_writer_refuses_a_table_that_the_reader_would_refuse`
- D6 appendix 02
- D7 test `crates/models/bert/encoder/src/tests.rs::threads_that_share_one_encoder_get_the_bits_of_one_thread`
- D8 test `crates/models/bert/encoder/src/tests.rs::a_long_text_is_cut_after_510_pieces`
- D8 test `crates/models/bert/encoder/src/tests.rs::the_number_of_pieces_is_that_of_the_whole_text`
- D9 test `crates/models/bert/encoder/src/tests.rs::a_vector_of_another_length_is_an_error`

## Open

- D11: the comparison over 2,048 texts.
- D3: the time of one text against the existing encoder, on Linux on arm64. Issue 4132.
- D3: the time of one text on an x86-64 processor without AVX2 and FMA. Issue 4132.
- D3: a run of the recorded texts on Linux on arm64 itself. Issue 4132.
- D3: a machine of the hosted checks with a matrix unit. Without one its three tests say so and pass. Issue 4133.
- D6: word rows of 768 bytes from a slow disk. Issue 4132.
- D6: the time and the memory of a mapped form of the word rows.

## References

| No. | File                                                      | Kind     | What it is                                                  |
| --- | --------------------------------------------------------- | -------- | ----------------------------------------------------------- |
| 01  | [01-half-precision.md](appendix/01-half-precision.md)     | evidence | Half precision holds all 117,653,760 published values       |
| 02  | [02-word-rows.md](appendix/02-word-rows.md)               | evidence | What reading word rows costs, from the disk and from memory |
| 03  | [03-exact-gelu.md](appendix/03-exact-gelu.md)             | evidence | What the tanh form of GELU changes, and what it costs       |
| 04  | [04-published-pieces.md](appendix/04-published-pieces.md) | evidence | The pieces of 35,003 texts against the published tokenizer  |

- multilingual-e5: Wang et al., 2024, <https://arxiv.org/abs/2402.05672>
