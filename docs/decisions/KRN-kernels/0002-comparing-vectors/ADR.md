---
id: KRN0002
title: Comparing vectors, also compressed ones
status: accepted
date: 2026-12-31
accepted: 2026-05-13
depends_on: [KRN0001]
amends: []
supersedes: []
amended_by: []
superseded_by: []
was: [ADR-013, ADR-018, ADR-085]
---

# KRN0002: Comparing vectors, also compressed ones

## Instruction

A search compares one question with very many stored vectors. That has to be fast, it has to be written once for
everyone who needs it, and a store must be able to keep its vectors in less space and know what it gives up.

This record was changed on 2027-01-02. What changed:

- Every decision says where it comes from.
- D1: a search may have a faster function of its own, if a test compares it with the shared one.
- D3: a function may take a number that its caller computed before, if its documentation says that nobody checks it. One
  function already did.
- D4: another stored form may be added. The bytes of the four existing ones stay fixed.

## Context

An embedding model turns a text into a row of numbers, for example 384 of them. Two texts are alike when their rows are
alike, and there are a few ways to say how alike: the product of both rows, the cosine, the distance. An index calls
such a function thousands of times for one question, so each call may take only some nanoseconds.

Several programs had each written these functions for themselves, one with vector instructions and the others with plain
loops. They were not equally fast, and nothing made sure that they gave the same answer.

A row of 384 numbers takes 1,536 bytes. A million of them take about one and a half gigabytes. With less precision the
same million fits into 384, 192 or 48 megabytes, and some neighbours are then no longer found.

## Assumptions

| id | statement                                                                                                                                      | where it was read               | fails with it |
| -- | ---------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------- | ------------- |
| A1 | For vectors of length one, the product of both is their cosine, and the squared distance is twice the difference between one and that product. | arithmetic                      | D3            |
| A2 | The squared distance and the distance put candidates in the same order.                                                                        | arithmetic                      | D3            |
| A3 | One question is compared with many stored vectors, and all vectors of one index have the same form.                                            | the indexes that use this crate | D5            |
| A4 | A signed byte can hold −128 and cannot hold 128.                                                                                               | arithmetic                      | D4, D6        |

## Decisions

### D1: One crate compares vectors

`lattice-simd` has the product, the cosine, the three distances and the scaling to length one for full vectors, and what
the compressed forms of D4 need. It depends on no other crate of this project. `lattice-embed` passes it on as
`lattice_embed::simd`. A program that searches takes these functions from there. Where a search is faster with a
function of its own, for example one that compares with several vectors in one pass, it may have it. A test then
compares it with the function here.

The products inside a model are another matter (KRN0003). They multiply whole matrices, they are tuned for that, and
they live in `lattice-compute`. The crates that run models do not depend on `lattice-embed`, because it depends on them.
Both sides compute the product of two rows, so a test gives them the same rows and fails if they drift apart.

A cosine that needs another answer for a special case may be written where it is used, if it is not part of a search.
The check for a changed model is such a place: it reads a row of zeros as the largest possible change, and a search
reads it as no likeness.

Comes from: what was there before. Several programs had loops of their own, and nothing compared them. That the crates
that run models do not depend on `lattice-embed` follows from the direction of the dependencies.

Violated when: a search inside this project has its own loop for a product or a distance and no test compares it with
the function here, or `lattice-compute` or `lattice-inference` depends on `lattice-embed`.

### D2: The plain functions answer with a number, the prepared ones with an error

The functions for two rows of full numbers return one number and never an error. If the rows have different lengths, a
product or a cosine is 0 and a distance is the largest finite number (`f32::MAX`). The count of different bits is then
the largest count (`u32::MAX`). Indexes outside this project are built on these answers and on the form of the
functions, so a change of either is a change that breaks them.

A product of 0 is also a correct answer. Someone who cannot be sure that the lengths fit compares them first.

The prepared functions of D5 return an error that says what did not fit: another form, another length, or too few bytes.

Comes from: the indexes outside this project that are built on these answers.

Violated when: one of these answers changes without a release note, or a prepared function returns a number for vectors
that do not fit together.

### D3: A comparison computes what its name says

A search that needs only the order uses the squared distance. A search over vectors of length one uses the product. Both
are cheaper than the cosine, and the caller chooses them by calling them.

A remark that a vector has length one does not select another computation. The cosine finds the product and both lengths
in one pass over the numbers. Checking the remark takes a pass of its own, so the shortcut was slower than what it
avoided. Without the check a wrong remark gave a wrong distance
([appendix 01](appendix/01-the-shortcut-for-length-one.md)).

A function may take a number that the caller computed before. `cosine_similarity_pre_normalized` takes the length of the
question, because a search uses the same one thousands of times. It believes the number, and its documentation says so.

Comes from: a measurement (appendix 01).

Violated when: the result of a function depends on something the caller says about a vector, nobody checks it, and the
documentation of the function does not say so.

### D4: There are four forms of a stored vector, and their bytes are fixed

| form     | each number                                | 384 numbers | compared by                         |
| -------- | ------------------------------------------ | ----------: | ----------------------------------- |
| `Full`   | 32-bit floating point                      | 1,536 bytes | cosine                              |
| `Int8`   | a whole number from −127 to 127            |   384 bytes | product of whole numbers            |
| `Int4`   | a whole number from 0 to 15, two in a byte |   192 bytes | product of whole numbers, corrected |
| `Binary` | one bit for the sign                       |    48 bytes | number of different bits            |

The compressed forms also keep the length of the source vector, and the first two of them keep a
scale. [Appendix 05](appendix/05-the-stored-forms.md) gives the rules to the last bit. All kernels write the same bytes
(KRN0001 D2).

A program may store these bytes. A change of the rules would make stored vectors wrong without a sign of it. So it is a
change of this record, and the release notes say that vectors have to be computed again. Another form can be added
beside these four, with rules and tests of its own.

Comes from: the instruction, for less space. The rules for the bytes are choices of this record, and the tests hold
them.

Violated when: two kernels write different bytes for one vector, or a rule changes without a word in the release notes.

### D5: The question is compressed once

A search turns its question into the form of the stored vectors once, as a `PreparedQuery`, and then compares. Doing it
again for every stored vector took about a hundred times as long as the comparison
([appendix 04](appendix/04-work-repeated-for-every-comparison.md)).

The functions that take a question in full precision and compress it in each call stay, for a single comparison.

Comes from: a measurement (appendix 04).

Violated when: a loop over stored vectors compresses the same question more than once.

### D6: Eight-bit numbers stay between −127 and 127, and nobody checks them again

On x86-64 the product of signed bytes changes the sign of one side. For −128 that is not possible in one byte, and the
result is wrong without an error. The function that compresses a vector never writes −128, and nothing outside the crate
can write into the numbers of a `QuantizedVector`. So a comparison does not look for it. Looking took most of the time
of a call (appendix 04).

`dot_product_i8_raw` takes bytes from anywhere. Its caller has to keep the rule, and only a build with debug checks
notices when the caller does not.

Comes from: arithmetic (A4) and a measurement (appendix 04).

Violated when: these numbers can be changed from outside, or a comparison in a release build reads them only to check
them.

### D7: Whoever chooses a form measures it with their own vectors first

This project tests that compression does not become worse. It uses made-up vectors,
and [appendix 06](appendix/06-the-fixed-ranking-test.md) says how. Such a test cannot say which form is good enough for
a real model and real questions. So the documentation gives sizes and error bounds and does not recommend a form for a
use.

A compressed form finds candidates. Somebody who lets it decide the final order has measured that first.
`QuantizationTier::from_age_seconds`, which chooses by the age of a vector, is a placeholder that nothing uses, and no
new code calls it.

Comes from: the instruction, for a store that knows what it gives up. No form was measured with a real model yet (issue
4148).

Violated when: a form is chosen by age, or the documentation calls a form good enough without the model and the
questions it was measured with.

## Alternatives

- **Each program keeps its own functions.** No dependency. It is where we came from.
- **One kernel for vectors and for the matrices of a model.** Less code. The matrix product works on many rows at once
  and trusts its caller. The product of two vectors is public, checks lengths and may not be slower for a single pair.
  Each would hold the other back.
- **Codes from a codebook (product quantization).** Finds more in the same space. The codebook has to be trained on the
  vectors of the store and kept with them, and it has to be trained again when they change.
- **Only eight bits.** One form less to test on the way down, and no answer for a store that has to become eight times
  smaller.
- **A C library for the distances.** Well tested and fast. It is a compiler and a build for another language in a
  project that has neither. A benchmark compares with one.
- **An error in place of 0 for different lengths.** Safer. Every call in an inner loop would have to look at the result,
  and the existing users would break.

## Consequences

- A million vectors of 384 numbers take about 1,536, 384, 192 or 48 megabytes, without the scale and length of each.
- If the largest magnitude in a vector is above 0.0000000001, each number moves by at most 1/254 of it with eight bits
  and by at most 1/15 with four, apart from rounding in 32 bits. A vector with only smaller numbers is not scaled, and
  its stored form says almost nothing about them.
- Going from a smaller form to a larger one does not bring anything back.
- Results of full vectors can differ in the last bits between processors (KRN0001 D2). Two candidates that are almost
  equally near may change places.

## Evidence

Paths are relative to `crates`.

- D1 test `embed/tests/inference_dot_product_parity.rs::boundary_lengths_agree`, and its two siblings
- D1 `simd/Cargo.toml`, which names no crate of this project, read on 2026-12-31
- D2 test `simd/src/tests.rs::test_simd_distance_consumer_contract`
- D2 tests `simd/src/tier/tests.rs::test_cosine_distance_prepared_tier_mismatch_returns_typed_error`,
  `::test_cosine_distance_prepared_dimension_mismatch_returns_typed_error` and
  `::test_prepared_short_int4_buffer_returns_typed_error`
- D3 appendix 01
- D3 test `simd/src/tier/tests.rs::test_cosine_distance_prepared_with_meta_validates_stored_unit_norm`
- D4 test `simd/src/quantized/simd_parity_tests.rs::test_i8_quantize_explicit_simd_matches_scalar_and_is_dispatched`
- D4 test `simd/src/int4/tests.rs::test_int4_quantize_explicit_simd_matches_scalar_and_is_dispatched`
- D4 test `simd/src/binary/tests.rs::test_binary_quantize_explicit_simd_matches_scalar_and_is_dispatched`
- D5 appendix 04
- D5 test `simd/src/tier/tests.rs::test_int8_batch_prepared_matches_per_item_prepared`, and its sibling for four bits
- D6 appendix 04
- D6 `simd/src/quantized.rs`, where `data` is private, read on 2026-12-31
- D7 test `simd/src/tier/tests.rs::test_tier_retrieval_quality_against_independent_f64_ranking`

## Open

- D1: on x86-64, products of four-bit vectors and counts of different bits run in plain Rust. So do products of
  eight-bit vectors on Arm processors without the dot product extension. Nobody has measured there whether a smaller
  form also saves time. Issue 4149.
- D3, D7: the age rule and the remark about the length are still public functions. Issue 4147.
- D7: no compressed form was measured with a real model. Issue 4148.

## References

| No. | File                                                                                          | Kind          | What it is                                               |
| --- | --------------------------------------------------------------------------------------------- | ------------- | -------------------------------------------------------- |
| 01  | [01-the-shortcut-for-length-one.md](appendix/01-the-shortcut-for-length-one.md)               | evidence      | A shortcut that was slower than the long way             |
| 02  | [02-fetching-numbers-ahead.md](appendix/02-fetching-numbers-ahead.md)                         | evidence      | An instruction that made products slower                 |
| 03  | [03-an-estimate-in-place-of-the-root.md](appendix/03-an-estimate-in-place-of-the-root.md)     | evidence      | A faster root that was faster for one length out of four |
| 04  | [04-work-repeated-for-every-comparison.md](appendix/04-work-repeated-for-every-comparison.md) | evidence      | What a search paid again for every stored vector         |
| 05  | [05-the-stored-forms.md](appendix/05-the-stored-forms.md)                                     | specification | How the compressed forms are written and compared        |
| 06  | [06-the-fixed-ranking-test.md](appendix/06-the-fixed-ranking-test.md)                         | specification | The test that notices when compression becomes worse     |
