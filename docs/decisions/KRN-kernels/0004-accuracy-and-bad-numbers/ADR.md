---
id: KRN0004
title: Accuracy and bad numbers in the kernels
status: accepted
date: 2026-12-31
accepted: 2026-12-31
depends_on: [KRN0001, KRN0003]
amends: []
supersedes: []
amended_by: []
superseded_by: []
was: [ADR-084]
---

# KRN0004: Accuracy and bad numbers in the kernels

## Instruction

A fast function may be a little wrong, and we say how much. A number that is not a number must never come out looking
like a good result.

This record was changed on 2027-01-02. What changed:

- Every decision says where it comes from.
- D3: the result of a layer norm is fixed, and no longer the way to it.
- D4: any function may build a table, if a test shows that the tables that have to be equal are equal.
- D5: a call may also report that it wrote zeros because of a bad number.

## Context

Some functions are too slow to compute exactly for every number of a model: the exponential, the hyperbolic tangent, the
sine and the cosine. A kernel uses a formula that comes close. Nobody sees from outside how close. Two such formulas
were far worse than their comments said, for months, and all tests passed ([appendix 01](appendix/01-a-tanh-that-was-wrong-between-the-points.md), [appendix 02](appendix/02-a-fast-exponential-in-attention.md)).

The other danger is a value that is no number at all. A damaged weight file or an overflow gives an infinity or a NaN,
which means "not a number". Arithmetic passes it on, and that is good, because somebody can see it at the end. It is
lost when a kernel looks for the largest value, compares, or rounds to a whole number. Then a broken input gives a
clean-looking output ([appendix 05](appendix/05-rows-that-hid-a-bad-number.md)).

ADR-080 settled the second part for attention in July 2026, and ADR-084 the errors of two functions. Both had grown out
of single repairs. This record puts them together with the rules for accuracy, which were never written down. For a row
of attention this record holds from now on, and no longer ADR-080, which stays in force for its other subjects.

## Assumptions

| id | statement                                                                                                                           | where it was read                                                | fails with it |
| -- | ----------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- | ------------- |
| A1 | The same function computed in 64 bits by the standard library is exact enough to measure a 32-bit one.                              | its error is many thousand times smaller than the limits in D1   | D1            |
| A2 | `f32::max` drops a NaN if the other value is a number. The maximum of NEON passes it on, and that of AVX2 may drop it.              | the documentation of Rust and of both architectures              | D5            |
| A3 | NaN times zero is NaN.                                                                                                              | the standard for floating-point numbers, IEEE 754                | D5            |
| A4 | One system library can give two different last bits for the sine of the same number, depending on which of its functions is called. | [appendix 04](appendix/04-sine-and-cosine-from-two-functions.md) | D4            |

## Decisions

### D1: An approximation has a limit for its error, and a test over its whole range

The test compares with the same function in 64 bits. It covers the whole range of inputs in small steps, the numbers
next to each place where the formula changes, and very small and very large ones. It runs every kernel that the
processor has. The limit in the comment is the one that the test uses. The exponential is held to its limit from −87.33
to 88. Below and above it stays at its value there.

| function                           | kernels                           | error at most         |
| ---------------------------------- | --------------------------------- | --------------------- |
| exponential in attention           | NEON, AVX2 with FMA, AVX2 without | 0.000005 of the value |
| exponential in the activation SiLU | NEON                              | 0.000002 of the value |
| a weight of the softmax            | all, on the rows of the tests     | 0.00002 of the value  |
| hyperbolic tangent, for GELU       | all                               | 0.000001              |

A few chosen points are not a test. The old tangent was tested up to 3, at 5 and at 10. Its plain form was wrong by
0.0027 at 8 and by 0.009 just below 10.

Comes from: a measurement ([appendix 01](appendix/01-a-tanh-that-was-wrong-between-the-points.md)). The limits in the
table are choices of this record, and the tests hold them.

Violated when: a formula that stands in for a function has no such test, or a comment gives a smaller error than the
test.

### D2: The coarse exponential is for no model

An exponential can be had almost for free by writing into the bits of a floating-point number. It is off by up to 6.1
percent. In a softmax this error does not cancel, because it depends on the input.

No model uses it, neither in attention nor for the gate that some attention has. It is still in the code for that gate,
in a function that nothing but tests and a benchmark calls (see Open).

The error of a formula can be inside its own limit and still move a finished vector. So a model is also compared with
the reference program. For encoders with 32-bit weights the cosine has to be at least 0.99999. The older limit of 0.9990
had let this exponential pass.

Another fast formula is welcome if it meets a limit as in D1.

Comes from: a measurement ([appendix 02](appendix/02-a-fast-exponential-in-attention.md)). The limit of 0.99999 is a
choice of this project (EMB0003).

Violated when: a kernel that a model runs uses an exponential outside D1, or the limit for a 32-bit encoder is set below
0.99999.

### D3: A layer norm is right also for a row of nearly equal numbers

A layer norm subtracts the mean of a row and divides by its spread. In 32 bits the mean of a long row can be off in its
last bit. If all numbers of the row are nearly equal, that bit is larger than their real distance from the mean, and the
result is wrong by half and more ([appendix 03](appendix/03-the-mean-of-a-row.md)).

What counts is the result: for rows of equal and of nearly equal numbers it agrees with the same calculation in 64 bits,
also where the mean is a number that 32 bits cannot hold. Each kernel may take its own way.

The calculation in 64 bits takes the mean of the row, the mean of the squared distances from it, adds the small constant
of the layer, and divides each distance by the root. Then it multiplies by the scale of the layer and adds its offset. A
row of equal numbers gives exactly the offset. In every other row a result may be off by 0.00001 plus 0.0001 of its
value, as long as 32 bits can hold the spread of the row. If they cannot, the spread counts as infinite and the result is
the offset.

Today the sum is kept in 64 bits. What is lost when the mean is rounded to 32 bits is kept as well, and taken out of the
spread and of each number. All forms in `lattice-compute` do this: plain, NEON and AVX2, alone and together with the
addition before it, and their tests hold the limit. `lattice-encoder-e5-small` has another way: it adds up in 32 bits,
adds up what is left over in a second pass, and takes that out.

Comes from: a measurement (appendix 03). The limit is a choice of this record.

Violated when: a row of equal numbers gives something other than the offset of the layer, or a result in another row is
off by more than 0.00001 plus 0.0001 of its value.

### D4: Two tables that have to be equal come from one function, or a test compares them

The compiler may translate the same line in two places into different calls of the system library, and on macOS their
results can differ in the last bit. If two parts of the code need the same table of sines and cosines, both call
`rope_sin_cos`, and the compiler is told not to copy it into its callers. A faster way for one of them is fine if a test
compares both tables bit by bit on every system where they are used.

Comes from: a measurement (appendix 04).

Violated when: a table of sines and cosines is built in two places for the same positions without this function and
without such a test.

### D5: A row of attention that cannot be computed becomes all zeros

If a row of scores contains a NaN, if its largest score is plus infinity, if no position is allowed, or if the sum of
its weights is not a finite positive number, then every weight of the row is 0. A position that is switched off, with a
score of minus infinity, has a weight of exactly 0. The other rows are not touched.

The zeros are written. The row is not multiplied by zero, because a NaN would survive that.

The same holds where a vector is scaled to length one inside the gated recurrence. Kernels on the graphics processor
follow the rule too. How each kernel finds the NaN is its own affair, because the maximum of NEON shows it and the one
of AVX2 does not.

This rule keeps a bad number from spreading. It does not report it: if everything after the row is finite, D6 has
nothing to refuse. ADR-066 accepted that in July 2026. A kernel has no way to tell its caller, a row in which no
position is allowed is normal and looks the same, and a wrong kernel is found by comparing whole models with a
reference. Such a comparison does not see a file that is damaged later. A call that can tell its caller why a row is
zero may do so. No call does yet (issue 4169).

Comes from: a fault that was found, where a broken row looked clean ([appendix 05](appendix/05-rows-that-hid-a-bad-number.md)). That the row becomes zeros and not an error is a choice from ADR-066.

Violated when: a NaN in one score leaves another weight of the same row different from 0, or a switched-off position
gets a weight.

### D6: A product passes a bad number on, and the last step refuses it

An inner product does not look for infinities and NaN. That would cost time in every call, and it has nobody to report
to. It may not hide them either: if an input is NaN, the outputs that use it are NaN.

A result that leaves the library is looked at once. A vector that contains a number that is not finite is an error and
not an answer.

A kernel that rounds its input to whole numbers loses the NaN at that moment. It has to refuse or mark such a row
before.

Comes from: the instruction.

Violated when: a NaN goes into a product and a finite number comes out, or a caller of the library gets a vector with a
NaN and no error.

### D7: Lengths are checked in every build, and bad data is an error and not a crash

Before a product reads memory, it checks that rows times columns fits into a machine word, and then that each buffer is
long enough. The check is there in release builds too. A buffer may be longer than needed, because callers use theirs
again. What lies behind the needed part is not defined.

Who made the mistake decides what happens:

- A length that our own code worked out wrongly stops the program with a message.
- A value from a model file, a tokenizer or a request gives an error that the caller can handle. So
  `GrammarEngine::mask_logits` and the packing of weights into two or eight bits return a `Result`. A weight that is not
  finite is refused there.

Comes from: the instruction, and the rules of Rust for `unsafe` code.

Violated when: a request or a file can stop the process, or a check is missing in a release build.

## Alternatives

- **The exact functions everywhere.** No error to think about. The exponential of the standard library takes one number
  at a time, and attention needs one for each pair of tokens.
- **Only compare whole models with the reference.** It is the test that counts in the end. It did not find the tangent,
  because few of its inputs lay between 4 and 10, and it says nothing about which function is wrong.
- **Keep the coarse exponential because the softmax took 1.6 times as long without it on x86-64.** In a whole pass
  through an encoder with 512 tokens that was 2 to 5 percent. The vectors were measurably further from the reference.
- **Put 0 in place of a single NaN and keep the rest of the row.** The row then adds up to one and looks right, and the
  cause is gone.
- **An error from attention.** It is clearer than a row of zeros. It would need a way out of every kernel, also on the
  graphics processor. Zeros are seen by nobody, which is the weak side of D5. D6 catches what reaches the end.
- **Check every product for bad numbers.** It costs a pass over each matrix.
- **Stop the program for bad data too.** No function would have to return a `Result`. One request with a wrong file
  would then end a server for everybody.
- **Add a second function that returns an error and keep the old one.** No caller would have to change, and the one that
  stops the program would stay within reach.
- **Return an empty or fully masked result for bad data.** The caller would see a strange answer later and not know why.

## Consequences

- The exact enough functions cost time. On x86-64 the softmax of an encoder took 1.6 times as long as with the coarse
  exponential, and that was 2 to 5 percent of a whole pass with 512 tokens. The sum in 64 bits made a layer norm 10 to
  13 percent slower on arm64 and 21 to 31 percent on x86-64, and in a whole encoding nothing of it could be seen.
- A damaged weight leads to zeros in attention. If nothing else breaks, the answer is bad and nobody is told. ADR-066
  accepted this, and issue 4169 asks for more.
- Results on two processors still differ in their last bits (KRN0001 D2).

## Evidence

Paths are relative to `crates/compute/src`, if nothing else is said.

- D1 tests `forward/cpu/exp/tests.rs::neon_exp_reduced_interval_matches_f64_dense_grid` and
  `::helper_matches_f64_over_reduction_and_reconstruction_samples`
- D1 tests `forward/cpu/softmax/tests.rs::dispatched_matches_f64_reference`, `::neon_matches_f64_reference`,
  `::avx2_matches_f64_reference` and `::avx2_fma_matches_f64_reference`
- D1 tests `forward/cpu/activation/fast_tanh_tests.rs::fast_tanh_scalar_matches_f64_tanh_over_full_range`,
  `::fast_tanh_simd_matches_scalar_and_f64` and `::gelu_matches_f64_tanh_form_over_minus8_to_8`
- D2 constant `COS_SIM_MIN_F32` in `crates/embed/tests/embed_parity_vs_hf.rs`, and appendix 02
- D3 tests `forward/cpu/norm.rs::public_constant_rows_preserve_positive_beta`,
  `::rounded_mean_simd_plain_matches_analytic`, `::rounded_mean_issue_rows_preserve_equivalence`,
  `::rounded_mean_ordinary_rows_preserve_equivalence` and `::rounded_mean_overflow_keeps_infinite_variance`
- D4 test `crates/models/ernie45/src/model/ernie45.rs::mrope_table_equals_1d_rope_when_rows_agree`
- D5 the shared code in `attention/softmax_row.rs`
- D5 tests `forward/cpu/softmax/tests.rs::scalar_nan_lane_zeros_whole_row`, `::neon_nan_in_tail_zeros_whole_row`,
  `::avx2_nan_in_chunk_zeros_whole_row`, `::scalar_masked_lane_is_exact_zero` and `::scalar_only_poisoned_row_zeros`
- D5 tests `attention/gqa/tests.rs::fused_softmax_nan_lane_zeros_whole_row`,
  `attention/decode.rs::test_decode_softmax_neon_nan_tail_fails_closed` and
  `attention/flash_causal/tests.rs::standard_path_nan_key_fails_closed_for_dependent_rows_only`
- D5 tests `attention/gdn/tests.rs::test_l2_normalize_vec_fail_closed_table` and
  `attention/gdn_fused/tests.rs::simd_l2_normalize_backends_fail_closed_table`
- D5 test on the graphics processor
  `crates/models/qwen3-embedding/src/gpu/inner/tests.rs::attention_softmax_fails_closed_on_nan_q_lane`
- D6 the check at the end of `lattice-encoder`, in `crates/encoder/src/strict.rs`, and in the two programs that print
  vectors
- D7 tests `forward/cpu/gemm_validate/tests.rs::validate_gemm_nn_rejects_overflow` and
  `::validate_gemm_nn_accepts_oversized_buffers`
- D7 tests `forward/bitnet_kernel/tests.rs::pack_ternary_rejects_non_finite_weights`,
  `forward/cpu/q8_neon/tests.rs::pack_weights_q8_rejects_nan` and
  `crates/grammar/src/engine/tests.rs::mask_logits_logits_shorter_returns_error`

## Open

- D2: models compute the gate of attention exactly and one number at a time. A fast and exact enough form is missing,
  and the coarse one should go. Issue 4160.
- D3: no test compares the layer norm of `lattice-encoder-e5-small` alone with the calculation in 64 bits. Issue 4280.
- D4: the block form of reading a prompt with Gemma 4 builds its tables without the shared function, and no test compares
  them with the tables of the other form. Issue 4162.
- D4: the shared function costs a quarter to a third more for a small table. Issue 2523.
- D5: whether a call should report that a row became zeros because of a bad number. Issue 4169.
- D6: the product with the older 8-bit form of weights turns a NaN into a finite number. Issue 4156.
- D6: the embedding service of the library and the HTTP servers give out a vector with a NaN without an error. Issue
  4159.
- D1: the GELU itself is still the form with the tangent, also for models that were trained with the exact one. Issue
  4114.

## References

| No. | File                                                                                                      | Kind     | What it is                                                                                    |
| --- | --------------------------------------------------------------------------------------------------------- | -------- | --------------------------------------------------------------------------------------------- |
| 01  | [01-a-tanh-that-was-wrong-between-the-points.md](appendix/01-a-tanh-that-was-wrong-between-the-points.md) | evidence | A formula wrong by 0.009 that was documented as 0.00004, and why the vector forms were better |
| 02  | [02-a-fast-exponential-in-attention.md](appendix/02-a-fast-exponential-in-attention.md)                   | evidence | Why all encoders were a little off, and what the repair cost                                  |
| 03  | [03-the-mean-of-a-row.md](appendix/03-the-mean-of-a-row.md)                                               | evidence | Four ways to get the mean right, two of them wrong                                            |
| 04  | [04-sine-and-cosine-from-two-functions.md](appendix/04-sine-and-cosine-from-two-functions.md)             | evidence | Two tables that could differ in three of 576 angles                                           |
| 05  | [05-rows-that-hid-a-bad-number.md](appendix/05-rows-that-hid-a-bad-number.md)                             | evidence | How a NaN became a clean row, and what the check cost                                         |
