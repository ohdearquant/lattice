---
id: KRN0003
title: Products of matrices on the processor
status: accepted
date: 2026-12-31
accepted: 2026-12-31
depends_on: [KRN0001]
amends: []
supersedes: []
amended_by: []
superseded_by: []
was: []
---

# KRN0003: Products of matrices on the processor

## Instruction

A model spends most of its time multiplying matrices. Make these products as fast as each processor allows, for one row
and for many.

This record was changed on 2027-01-02. What changed:

- The instruction also said that nobody may get another result because their machine has more cores. That was never
  asked for. This record had added it. It is gone from the instruction, and what is left of it stands in D2 as a proposal.
- Every decision says where it comes from.
- D1: a model may have a product of its own where that was measured as faster.
- D2: a faster way to share out work may change the last bits, within the limits of EMB0005 and after a measurement.
- D3: a limit without a run behind it is called provisional.
- D5: a measurement decides which shapes get a kernel. Before, every row with at least 16 numbers needed one.
- D6: a caller may ask for a copy of the weights in 32 bits, and how much of a matrix is widened at once is a matter of
  measurement.

## Context

A layer multiplies the numbers of its tokens, one row for each token, by a fixed matrix of weights. Every number of the
result is the sum of many small products: one row of the input against one row of the weights. An encoder brings many
rows at once. A language model that writes one word after the other brings a single row each time.

The same product can be fast for 128 rows and very slow for one. Most of what went wrong here was of that kind. A kernel
was tuned for the full shape, and another shape fell back to a plain loop without anyone noticing
([appendix 03](appendix/03-rows-that-do-not-fill-a-tile.md)).

EMB0005 decides how an encoder uses these products: which level spreads its work over the cores, and when the crate
`gemm` takes over. KRN0002 is about the product of two single vectors in a search.

## Assumptions

| id | statement                                                                                                   | where it was read                                                                            | fails with it |
| -- | ----------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- | ------------- |
| A1 | A register of AVX2 holds 8 numbers of 32 bits and there are 16 of them. NEON has 32 registers of 4 numbers. | the manuals of both architectures                                                            | D4            |
| A2 | Handing work to other threads costs about the same for a small and a large product.                         | [appendix 01](appendix/01-cutting-a-single-row.md), where the smallest products lost most    | D3            |
| A3 | Widening a number from 16 to 32 bits loses nothing, in both formats.                                        | the formats, and a test over all values of one of them                                       | D6            |
| A4 | On macOS the fastest product for most shapes is the one in Apple's Accelerate library.                      | [appendix 04](appendix/04-a-few-rows-against-many-weights.md), for the shapes measured there | D1            |

## Decisions

### D1: The system and the shape decide which product runs

| where                                                  | which products                                                                                                         | what runs                                                           |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| macOS                                                  | 2 to 8 rows against more than 64 weight rows, if the weight matrix has at least 524,288 numbers for each of the 2 to 8 | dot products, shared out over the pool                              |
| macOS                                                  | all others                                                                                                             | Accelerate                                                          |
| other systems on x86-64 with AVX2 and FMA              | full groups of four rows, in a product of at least 1,048,576 multiplications and 128 numbers in a row                  | the tile for AVX2                                                   |
| other systems on x86-64 with AVX2 and FMA              | the other rows                                                                                                         | a direct kernel, for AVX-512 if the processor has it, else for AVX2 |
| other systems on arm64                                 | products as large as for the tile above                                                                                | the tile for NEON                                                   |
| other systems on arm64                                 | the others                                                                                                             | a direct kernel for NEON                                            |
| any other processor, and x86-64 that lacks AVX2 or FMA | all                                                                                                                    | plain Rust                                                          |

The first line of the table does not apply inside a task of the pool or in a pool of one thread. With the feature for
`gemm`, EMB0005 D3 says what changes.

The table is about the products that all models share. The caller asks for a product and does not choose. A model that
keeps a second copy of its weights for macOS, in the order that Accelerate reads faster, uses `ProjectionWeight`, which
follows the same table.

A model may have a product of its own if it is faster in that model and a test compares it with the plain form. The
encoders without packages have their own for another reason: they depend on no other crate that computes (EMB0001,
EMB0009).

Comes from: measurements ([appendix 03](appendix/03-rows-that-do-not-fill-a-tile.md), [appendix 04](appendix/04-a-few-rows-against-many-weights.md)).

Violated when: a model has a product of its own and neither a measurement nor a record gives the reason, or a line of
the table applies on a system for which it was not measured.

### D2: Work is cut between two results and never inside a sum

A large product is shared out by rows of the input, and a single row by parts of the weight matrix. Each number of the
result is computed by one thread, with the kernel and in the order that the whole product would have used. So the result
has the same bits with any number of threads.

The kernel is chosen once for the whole product. A piece that chose for itself could be below the limit for the tile
while the whole is above it, and would then give other bits.

This holds outside macOS. What Accelerate does inside is not known to us, and there is an exception of our own: the
first line of the table in D1 asks whether there is a pool to share with. So a product of 2 to 8 rows against a large
matrix can have other last bits with a pool of one thread, or inside a task. Whether that stays is open.

Equal bits are what we have, and they are not worth any price. A way that shares out better and gives other last bits
may be added if a whole model gets faster with it and its vectors stay within the limits of EMB0005 D7. The record then
names it beside the exception for macOS. A program that needs equal bits uses a pool of a fixed size.

Comes from: a proposal of this record. Nobody asked for equal bits, and no measurement calls for them. What the rule
costs: a product cannot be shared out into more parts than it has rows, or groups of 16 results for a single row, and
every way that adds up in pieces has to pass the two conditions above first. How much speed that leaves unused has not
been measured.

Violated when: a product outside macOS gives other bits with another number of threads and this record does not name the
case, a second exception appears on macOS in the same way, or a way with other last bits is added without a measurement
in which a whole model got faster, or while a vector of that model is outside the limits of EMB0005 D7.

### D3: Each limit stands on a run with products on both sides of it

Sharing out costs time, and a small product never earns it back. With 16,384 multiplications a cut row took 4.6 to 8.7
times as long ([appendix 01](appendix/01-cutting-a-single-row.md)).

On x86-64 a limit for sharing out is twice the smallest product that gained at every number of threads that was tried:

- a single row is cut from 524,288 multiplications on, and never inside a task of the pool;
- a product of several rows is cut from 117,440,512 multiplications on. A part has at least 16 rows, so this needs 32.

A single row is cut into groups of at least 16 results, so it needs 32 weight rows too. Neither happens in a pool with
one thread.

A limit that was measured with one kernel says little about the next one. Whoever makes a kernel much faster measures
the limits again that were set with the old one.

A limit that was set without such a run is provisional, and the issue that asks for the run is named in Open.

Comes from: a measurement (appendix 01). The factor of two is a choice of this record.

Violated when: a limit has no run behind it that shows a loss on one side and a gain on the other and is not called
provisional, or a kernel gets much faster and its limits stay without a word.

### D4: A kernel keeps no more sums than there are registers

A kernel for several rows and columns at once holds one running sum for each pair, and needs registers for the numbers
it reads as well. If they do not all fit, the processor writes sums to memory and reads them back in every step.

Both of our tiles did that, with 32 sums. Cutting the tile into blocks that fit made the product for AVX2 twice as fast
and a whole encoding on arm64 too, without changing a bit ([appendix 02](appendix/02-more-sums-than-registers.md)).

Comes from: a measurement (appendix 02).

Violated when: the inner loop of a kernel stores a running sum in memory, and no measurement shows that it is faster
that way.

### D5: Rows that are left over get a kernel too

A tile covers a fixed number of rows. The rest is not handed to a plain loop, because one row at a time is the normal
case for a language model and not a rest. On x86-64 such rows go to the direct kernel. The tile for NEON has
instructions for its edges itself. Very short rows may stay in the plain loop if a measurement shows that nothing is
lost.

Comes from: a measurement (appendix 03).

Violated when: a shape that a model uses runs in plain Rust on a processor with AVX2 or NEON, a kernel was measured as
faster for it, and no issue names the gap.

### D6: Weights with fewer bits stay as they are in memory, and the kernel widens what it reads

A model may keep its weights in 16 bits (`F16`, `BF16`) or in 8. Then no second copy of them in 32 bits is kept, unless
the caller asks for one to trade memory for speed. A product may widen a part of a matrix into a buffer for its own use,
and for a small matrix this part can be the whole. How large the part is follows from a measurement that shows the time
and the size of the buffer.

- **16 bits, few rows.** Each weight is widened in the register where it is used. For `BF16` this holds for up to 12
  rows ([appendix 05](appendix/05-weights-in-16-bits.md)).
- **16 bits, many rows.** A part of the matrix is widened into a buffer and then multiplied in 32 bits. The widened part
  is used by every row, so it pays. For `BF16` the caller owns the buffer and uses it again. On macOS `F16` goes this
  way for every number of rows.
- **8 bits with a scale for each block of 32 (`Q8_0`).** The input is rounded to whole numbers as well, and the sums are
  whole numbers ([appendix 06](appendix/06-blocks-in-8-bits.md)). The weights are not turned back into 32 bits.

An older form with 8 bits and one scale for each row (`Q8Matrix`) does turn them back, part by part. It saves memory and
no time. New code does not use it.

Widening is exact. So a product with `F16` or `BF16` differs from the one with 32-bit weights of the same value only by
the order of the sums.

Comes from: what the short formats are for, which is less memory. The ways to widen come from measurements (appendices
05 and 06).

Violated when: a model keeps a 32-bit copy beside its short weights and nobody asked for it, or widening changes a
value.

## Alternatives

- **One product for all systems.** Less code. On macOS we would give up Accelerate, and on Linux there is no such
  library that we could rely on.
- **A library for the processor on Linux, such as OpenBLAS.** Fast and well known. It is a large build in C and
  assembler, and every user would have to install or build it. `gemm` is written in Rust and is offered as a choice
  (EMB0005 D3).
- **Copy the weights into small blocks before the product, as `gemm` does.** This is why it is faster on one core. It
  needs a buffer in each call or a second form of every weight. It is still open which of them we want (issue 4122).
- **Always share out, and let the pool decide.** Simple. Small products then take several times as long, and a model has
  many of them.
- **Cut inside the sums for very long rows.** More pieces to share out. The result would then depend on the number of
  threads.
- **Widen all weights when the model is loaded.** A product then reads 32-bit numbers and widens nothing. It doubles the
  memory, which is what the short formats are there to save.

## Consequences

- There are two ways on macOS and two on other systems. Each needs its own tests at its limits.
- The last bits of a row can depend on how many rows go with it, because another kernel may take it. EMB0005 D1 says how
  far a vector may move.
- Results on two systems agree within rounding and not to the bit.
- The limits are numbers from one or two machines. Another processor may have its break-even elsewhere. The factor of
  two is the margin for that.

## Evidence

Paths are relative to `crates/compute/src/forward/cpu`. Tests of one system or processor are skipped on the others.

- D1 test `matmul.rs::matmul_bt_takes_the_dot_path_from_two_rows_while_the_weight_is_large_enough`
- D1 test `matmul.rs::dot_path_needs_more_weight_rows_than_one_task_holds`
- D1 test `matmul.rs::matmul_bt_keeps_accelerate_on_a_pool_thread`
- D1 test `projection.rs::matmul_or_rows_matches_matmul_bt_bits_where_it_takes_dot_products`
- D2 tests `matmul.rs::threaded_matches_serial_bit_for_bit` and
  `::threaded_matches_serial_bit_for_bit_when_tiled_kernel_applies`
- D2 test `matmul.rs::short_last_chunk_keeps_the_whole_products_kernel_choice`
- D2 test `matmul.rs::column_split_matches_serial_bit_for_bit`
- D3 appendix 01
- D3 test `matmul.rs::dispatcher_does_not_split_columns_inside_a_rayon_worker`
- D4 appendix 02
- D4 tests `tests.rs::test_matmul_bt_tiled_avx2_matches_its_operation_order_bit_for_bit` and
  `::test_matmul_bt_tiled_neon_keeps_full_and_edge_reductions`, for the unchanged bits. No test looks at the registers.
- D5 appendix 03
- D5 tests `matmul.rs::m1_large_matches_direct_kernel_per_column_chunk` and `::m5_splits_into_tiled_rows_and_direct_row`
- D6 test `bf16_matmul/tests.rs::matmul_bt_bf16_takes_the_dot_product_path_up_to_twelve_rows`
- D6 test `bf16_matmul/tests.rs::matmul_bt_bf16_widens_bf16_bits_exactly`
- D6 test `f16_matmul/tests.rs::bulk_widening_matches_scalar_for_every_f16_bit_pattern`
- D6 test `q8_neon/tests.rs::test_matmul_q8_neon_into_matches_allocating_wrapper`

## Open

- D3: the limit for cutting rows on x86-64 was measured before the kernel became twice as fast. So was the comparison
  with `gemm` in EMB0005. For the limit of the tile we found no run at all, so it is provisional. Issue 4151.
- D5: `F16` weights on arm64 under Linux, the general product `matmul_into` outside macOS, and AVX2 tiles with fewer
  than 8 columns still run in plain loops, whole or in part. Issue 4152.
- D6: two products on macOS make new buffers in every call. Issue 4153.
- D6: whether both forms with 8 bits are needed. Issue 2501.
- D2: the exception on macOS. Issue 4155.
- D1, D6: the dot products for macOS and for `BF16` are plain loops that the compiler turns into vector instructions.
  KRN0001 D4 asks for a benchmark that watches them, or for the instructions. Issue 4154.
- D2: on arm64 under Linux nothing is shared out until it was measured there (EMB0005 D4). Issue 4125.

## References

| No. | File                                                                                    | Kind     | What it is                                                               |
| --- | --------------------------------------------------------------------------------------- | -------- | ------------------------------------------------------------------------ |
| 01  | [01-cutting-a-single-row.md](appendix/01-cutting-a-single-row.md)                       | evidence | Small products that lost by a factor of eight, and where the gain begins |
| 02  | [02-more-sums-than-registers.md](appendix/02-more-sums-than-registers.md)               | evidence | Two kernels that wrote their sums to memory in every step                |
| 03  | [03-rows-that-do-not-fill-a-tile.md](appendix/03-rows-that-do-not-fill-a-tile.md)       | evidence | Every word of a language model went through a plain loop                 |
| 04  | [04-a-few-rows-against-many-weights.md](appendix/04-a-few-rows-against-many-weights.md) | evidence | Where dot products beat Accelerate, and where they lose                  |
| 05  | [05-weights-in-16-bits.md](appendix/05-weights-in-16-bits.md)                           | evidence | Widening while reading, and the row count where it stops paying          |
| 06  | [06-blocks-in-8-bits.md](appendix/06-blocks-in-8-bits.md)                               | evidence | A kernel for AVX2 where only Arm had one                                 |
