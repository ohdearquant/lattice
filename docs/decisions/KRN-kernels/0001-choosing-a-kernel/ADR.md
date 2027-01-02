---
id: KRN0001
title: Which kernel runs on which processor
status: accepted
date: 2026-12-31
accepted: 2026-05-13
depends_on: []
amends: []
supersedes: []
amended_by: []
superseded_by: []
was: [ADR-002, ADR-012, ADR-083, ADR-085]
---

# KRN0001: Which kernel runs on which processor

## Instruction

One program has to run on every processor of its architecture and be fast on each. A user downloads one file and sets
nothing.

This record was changed on 2027-01-02. What changed:

- Every decision says where it comes from.
- D2: the plain form is needed for everything that runs without being asked for. What a caller asks for by name may be
  refused with an error.
- D3: an order may depend on the shape and on the kind of processor, where that was measured.
- D4: a loop that the compiler turns into vector instructions may stay, as long as a benchmark watches it.
- D6: a measurement of the training decides which gradient comes first. The list in appendix 03 is a suggestion.

## Context

A kernel is a small function that does arithmetic on a row of numbers: a product, a sum, a distance. Processors have
instructions that work on 4, 8 or 16 numbers at once, and not every processor has the same ones. An x86-64 processor may
have AVX2, FMA, AVX-512, some of them or none. Every 64-bit Arm processor has NEON, and newer ones have more.

A program that uses an instruction that the processor lacks is stopped by the system. A program that uses none of them
is several times slower. So each kernel exists in more than one form, and something has to choose.

Two things went wrong before. A loop that the compiler had turned into vector instructions lost them after a change in
another file, and nobody saw it for a month ([appendix 01](appendix/01-a-loop-that-the-compiler-gave-up.md)). And
kernels that had not changed by a single instruction were measured up to 35 percent slower, because they had moved in
memory ([appendix 02](appendix/02-the-same-instructions-at-another-address.md)).

## Assumptions

| id | statement                                                                                                                                | where it was read                                              | fails with it |
| -- | ---------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- | ------------- |
| A1 | What a processor can do does not change while a program runs.                                                                            | the documentation of `std::arch`                               | D1            |
| A2 | Every 64-bit Arm processor that this project builds for has NEON.                                                                        | the Arm architecture manual, the targets of the Rust compiler  | D1            |
| A3 | The compiler gives no promise that a loop becomes vector instructions.                                                                   | [appendix 01](appendix/01-a-loop-that-the-compiler-gave-up.md) | D4            |
| A4 | A different order of additions changes the last bits of a sum of floating-point numbers, and whole numbers add up the same in any order. | arithmetic                                                     | D2, D4        |

## Decisions

### D1: The program asks the processor while it runs, and keeps the answer

On x86-64 the program asks which extensions are there. On 64-bit Arm NEON is taken as given, and only what goes beyond
it is asked for. The answer is kept for the life of the process. Nobody has to build for a certain processor. A question
whose answer can change, such as whether the matrix unit of a Mac is free on this thread, is asked when it is needed.

In a WebAssembly module there is nothing to ask. It either contains the instructions or not, and that is settled when it
is built.

Comes from: the instruction.

Violated when: a build needs a flag for the processor to be fast, a program stops because of an instruction that is not
there, or an inner loop asks again.

### D2: Every kernel has a form in plain Rust

The plain form is the one that runs where no other fits, for everything that a program uses without asking for it. What
a caller asks for by name, such as the 8-bit products of EMB0006, may be refused with an error that says which
instructions are missing. It is also the measure for the others: a test runs both on the same numbers, with lengths
around the width of a register, and with special values where the kernel promises something about them.

Results in whole numbers have to be equal. Results in floating-point numbers may differ in the last bits, because the
numbers are added in another order, and the test says by how much. Nobody may rely on equal bits between two processors
unless a record promises it, as EMB0001 does.

A kernel that writes a stored format has to write the same bytes as the plain form. The format itself is not decided
here: how a half is rounded, which value takes the place of one that is not finite, where numbers are cut off and which
half of a byte comes first. For compressed vectors [KRN0002](../0002-comparing-vectors/ADR.md) says it.

Comes from: the instruction, for a program that runs on every processor. That each kernel is compared with a plain form
is a choice of this record, and the tests hold it.

Violated when: an operation that nobody asked for by name cannot run on a processor without extensions, or a kernel
exists that no test compares with the plain form.

### D3: Each operation has its own order, and wider is not enough

An operation tries its kernels in a fixed order and takes the first that the processor can run. The order belongs to the
operation. The product of one vector with four others has no kernel for AVX-512, and on Arm the product of whole numbers
needs an extension that the product of floating-point numbers does not need. The orders for vectors are listed in
`crates/simd/docs/simd.md`.

A new kernel goes in front of an older one after it was measured as faster on a processor that has both. Twice the width
is not twice the speed. The measurement names its processor. If another one with the same extensions turns out to be
slower with the new kernel, or if one kernel wins for short rows and another for long ones, the order may say so and
differ between them.

Comes from: a choice of this record. For the older orders no measurement was found (issue 4144).

Violated when: a kernel is placed first because its registers are wider, or the measurement does not say on which
processor it was made.

### D4: A loop that has to be fast names its instructions

Where somebody relies on the speed of a loop, it is written with the instructions of the processor, or a benchmark that
is compared before and after each change watches it. A plain loop may be as fast today. It may lose that with the next
change anywhere in the crate, and nothing reports it. A loop that lost its speed once is written with the instructions.

A sum whose order is part of the result stays plain. The length of a vector that is made smaller is such a sum: its
value is stored, and another order would change it.

Comes from: a measurement ([appendix 01](appendix/01-a-loop-that-the-compiler-gave-up.md)).

Violated when: a loop gets its speed only from the compiler and no benchmark watches it, or a sum changes its order
without a decision about the result.

### D5: A safe function stands before every unsafe one

A kernel trusts its caller. The function before it checks that the lengths fit together and that the processor has the
instructions. The kernel reads whole registers only, without a demand on the address, and the rest at the end is done
number by number. Each `unsafe` block says in a comment why it is allowed.

A kernel that other crates can call directly is an `unsafe fn` and lists what it trusts. What an application calls is
safe.

Comes from: the rules of Rust for `unsafe` code. Functions that were chosen once and then called without the check had
skipped it before.

Violated when: a safe function reads or writes outside the slices it was given, or reaches a kernel whose instructions
were not confirmed.

### D6: Gradients follow the same rules, in an order that measurements decide

The gradients of the training code are computed with plain loops and with the products of KRN0003. A vector kernel for
them goes into `crates/backward/src/dispatch/`, under D1 to D5, with NEON first on Arm and AVX2 with FMA on x86-64.
Wider registers follow D3. Training on a graphics processor is not decided here.

A test can demand one kernel. If that kernel is not there, the demand fails. It never runs another one and reports
success.

The gradient that takes the most time in a measured training run comes first. [Appendix 03](appendix/03-steps-for-the-gradients.md) suggests an order for a start and says what each one has to pass. In the
gated recurrence, time steps depend on each other, so a kernel may work on several heads at once and never on several
time steps.

Comes from: a choice of this record. That a demanded kernel is never replaced keeps the benchmarks of the training
honest.

Violated when: a demanded kernel is replaced silently, or a kernel lands without a measurement before and after it.

## Alternatives

- **One build for each kind of processor.** The user would have to know their processor, and the wrong file stops with
  an error that says nothing. Each release would need several times the builds and tests.
- **Plain Rust only.** No unsafe code. The compiler decides the speed, and appendix 01 shows how that ends.
- **The portable vector types of the standard library.** One kernel for all processors. They exist only in the
  unreleased compiler. `lattice-encoder` has a small set of its own for its one model (EMB0001).
- **A crate that wraps the instructions.** One more dependency in the part that everything else stands on, and the
  newest instructions come late.
- **Ask the processor in every call.** The standard library keeps the answer, so this is cheaper than it looks. It was
  not chosen because then no single place says what a process uses. See Open for where the code does not follow this
  yet.
- **Vector kernels for all gradients at once.** More unsafe code than anyone has shown a use for. With adapters of low
  rank the setup may cost more than the arithmetic.

## Consequences

- Each fast operation has two to five forms, and all of them are tested.
- A kernel for an extension is tested only on a machine that has it. A test on another machine is skipped.
- A benchmark of a kernel that takes nanoseconds can move by a quarter without any change of the kernel. A slower row is
  explained with the instructions of both programs, or measured with aligned loops, before it counts as a regression.

## Evidence

Paths are relative to `crates`.

- D1 test `simd/src/tests.rs::test_simd_config_detection`
- D1 test `compute/tests/bert_cpu_kernel_policy_api.rs`
- D1 the job `wasm-simd128-parity` in `.github/workflows/e2e-parity.yml`, which builds the module with and without the
  instructions
- D2 test `simd/src/quantized/simd_parity_tests.rs::test_i8_avx2_scalar_parity`, and its siblings for NEON and AVX-512
- D2 test `compute/src/forward/cpu/tests.rs::test_rms_norm_simd_scalar_parity`, and its siblings in that file
- D4 appendix 01
- D4 test `simd/src/quantized/simd_parity_tests.rs::test_i8_quantize_explicit_simd_matches_scalar_and_is_dispatched`,
  and its siblings for four bits and one bit. They count that the kernel ran.
- D5 test `compute/src/forward/cpu/q8_neon/tests.rs::avx2_rejects_invalid_extents_before_loading`
- D5 test `simd/src/tests.rs::scalar_fallback_kernels_return_zero_on_length_mismatch`
- D6 test `backward/src/dispatch/mod.rs::unavailable_accelerated_backend_fails_closed`
- D6 test `backward/src/dispatch/mod.rs::real_linear_backend_is_observed_and_forced_fallback_is_not_accelerate`

## Open

- D1: two places keep an answer, one in `lattice-compute` and one in `lattice-simd`, and ten source files ask for
  themselves. Issue 4143.
- D2: a hosted test run does not say which kernels it ran. A green run may have skipped those for AVX-512. Issue 4142.
- D3: which kernels are first because of a measurement, and which only because they are wider, is not written down for
  the older ones. Issue 4144.
- D6: no gradient has a vector kernel yet. Only the plain forms and the test that demands a kernel exist. Issue 737.

## References

| No. | File                                                                                                      | Kind          | What it is                                                      |
| --- | --------------------------------------------------------------------------------------------------------- | ------------- | --------------------------------------------------------------- |
| 01  | [01-a-loop-that-the-compiler-gave-up.md](appendix/01-a-loop-that-the-compiler-gave-up.md)                 | evidence      | Half as slow again, without a change in the file                |
| 02  | [02-the-same-instructions-at-another-address.md](appendix/02-the-same-instructions-at-another-address.md) | evidence      | Kernels that were slower although nothing in them had changed   |
| 03  | [03-steps-for-the-gradients.md](appendix/03-steps-for-the-gradients.md)                                   | specification | In which order gradients may get kernels, and the test for each |
