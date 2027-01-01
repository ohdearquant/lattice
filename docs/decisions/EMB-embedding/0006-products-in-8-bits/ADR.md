---
id: EMB0006
title: Products in 8 bits for BERT models on arm64
status: accepted
date: 2026-12-31
accepted: 2026-12-27
depends_on: [EMB0004, EMB0005]
amends: []
supersedes: []
amended_by: []
superseded_by: []
was: [ADR-127]
---

# EMB0006: Products in 8 bits for BERT models on arm64

## Instruction

Find out whether small encoders may compute with 8-bit whole numbers on arm64. Say what the arithmetic is, keep its
vectors apart from the others, and let retrieval on labelled data decide, with limits that are written down before the
run.

## Context

An encoder spends almost all its time in products of matrices (EMB0005). A register on arm64 holds 4 numbers of 32 bits
or 16 of 8 bits. One instruction multiplies and adds 4 pairs of 32-bit numbers, 16 pairs of 8-bit whole numbers, or 32
pairs on processors with the feature `i8mm`. So 8 bits could save a large part of the time.

They also change the vectors, and by more than the last digits. EMB0005 allows a faster way only if it keeps the
vectors, so this needs a decision of its own.

A layer multiplies every token by four fixed matrices. This is the count for a width of 384 and a feed-forward width of
1,536, the shape of `bge-small-en-v1.5`, `all-MiniLM-L6-v2` and `multilingual-e5-small`:

| product                       | multiplications for a token | share |
| ----------------------------- | --------------------------: | ----- |
| query, key and value together |                     442,368 | 1/4   |
| output of the attention       |                     147,456 | 1/12  |
| feed-forward, 384 to 1,536    |                     589,824 | 1/3   |
| feed-forward, 1,536 to 384    |                     589,824 | 1/3   |

## Assumptions

| id | statement                                                              | where it was read                                                                      | fails with it |
| -- | ---------------------------------------------------------------------- | -------------------------------------------------------------------------------------- | ------------- |
| A1 | The two feed-forward products are two thirds of the multiplications.   | the table above, for this shape only                                                   | D3            |
| A2 | A result on two English sets says enough about retrieval with a model. | [appendix 03](appendix/03-two-products-in-8-bits.md), which has no other language      | D5            |
| A3 | Moving the input by one last digit moves nDCG@10 by about 0.0012.      | [appendix 03](appendix/03-two-products-in-8-bits.md), five runs for each of two models | D5            |

## Decisions

### D1: 8 bits only for a caller who asks for them

No feature of the build, no variable and no look at the machine turns them on. The same call would otherwise give
different vectors on different machines.

Today the choice exists as `with_q8_feed_forward` on `BertModel` and on `CrossEncoderModel`. It is hidden from the
documentation, and `lattice-embed` does not offer it. It is offered after the speed limits are met (Open) and the
vectors have a name of their own (D4).

Violated when: a model computes in 8 bits and nobody asked for it, or the choice is documented before the speed was
measured.

### D2: One result on every processor

Each row of a matrix is rounded to whole steps of its own scale. The sums are exact whole numbers, and every step with a
fraction is rounded once in a fixed order. So a plain loop and each fast kernel give the same bits
([appendix 06](appendix/06-the-arithmetic.md)).

This has two uses. A kernel is tested for equality and not for closeness. And a product adds no difference between two
machines when the same input and the same weights go in. It does not promise the same order of results from a whole
model on both, because the parts in 32 bits can still differ in their last digits.

Each row of the input has a scale of its own too. One scale for the whole input would be simpler, but then the vector of
a text would depend on the other texts in the batch.

Violated when: two kernels give different bits for the same input, or the neighbours of a text change its products.

### D3: The feed-forward products first, attention only if they are not enough

The two feed-forward matrices are converted in memory when the model is loaded. There is no new file format. Everything
else stays in 32 bits: the word table, attention, the normalizations, the activation, pooling, and the last layer of a
re-ranking model. An adapter adds its part in 32 bits after the product.

The matrices of attention follow only if the speed limits are missed with these two. They need their own test of
quality, against 32 bits and not against the first step.

Violated when: another part of a model is converted without a test of quality of its own.

### D4: Vectors in 8 bits are a space of their own

They are never compared with the 32-bit vectors of the same model, kept in one cache with them or stored in one list. A
store that changes over computes all its vectors again. The name of the vector space (EMB0004) will say
`q8-ffn-dynamic-v1` in the field `precision`, and `q8-projections-dynamic-v1` if the matrices of attention are converted
too. The names of 32-bit spaces do not change.

Until the code writes that name, a converted model has none: the report of the load, which holds the name, is dropped.
Vectors without a name are for tests and measurements. They are not stored and not given to an application. So
`lattice-embed`, the servers and the command line do not convert a model before the name exists.

The tests also compared questions in 8 bits with passages in 32 bits. That decided nothing. A later decision may allow
it.

Violated when: a converted model gives the name of the 32-bit space, or a part of this project that stores vectors or
gives them to an application converts a model that then has no name.

### D5: A model is accepted by a test of retrieval, one model at a time

The test runs the same texts in 32 bits and in 8 bits and looks at the first ten results. These are the limits:

| task                    | data                                            | limit                                                                 |
| ----------------------- | ----------------------------------------------- | --------------------------------------------------------------------- |
| search with vectors     | ArguAna, and the forum `android` of CQADupStack | nDCG@10 falls by at most 0.005 and Recall@10 by at most 0.01, on each |
| sort the first 50 again | `android`, first 50 from `bge-small-en-v1.5`    | nDCG@10 falls by at most 0.005                                        |

The mean over the questions decides. The interval that holds 95 percent of the values, when the questions are drawn
again at random, is written beside it in the same sentence. A limit is not moved after a number is known.

A result that is closer than 0.003 to a limit is measured again with inputs that are moved by at most one last digit.
The number of these runs, at least four, is fixed before the first one is scored. The mean of all runs decides, because
one run alone moves too much. The limits are older than the runs in the appendices. This rule about repeats is not: it
was written with this record.

The interval of one run says nothing about the mean of several. For that mean, the change of each question is averaged
over the runs first, and then the questions are drawn again. The five-run means in appendices 01 and 03 have no such
interval, because the values for each question were not kept.

Three models have passed with the feed-forward products in 8 bits: `bge-small-en-v1.5`, `all-MiniLM-L6-v2` and, for
sorting again, `ms-marco-MiniLM-L-6-v2` ([appendix 03](appendix/03-two-products-in-8-bits.md)). No other model is
accepted.

Violated when: a model is offered in 8 bits without this test, or a new number is given without its interval.

### D6: multilingual-e5-small stays in 32 bits

It lost 0.0060 in nDCG@10 on ArguAna, as the mean of five runs without an interval, and the limit is 0.005
([appendix 01](appendix/01-a-model-that-loses-on-long-questions.md)). Two other forms did not help. The reason is in the
model: its scores lie so close together that even a small error changes the order
([appendix 02](appendix/02-close-scores-make-small-errors-count.md)).

This rests on one English set with long questions. It says nothing about Chinese or about search across languages.

The question is opened again in two cases:

1. A form meets a limit that was written down before, on ArguAna and on one set with Chinese in it.
2. Another version of the model takes the place of this one. It is then measured from the start.

It gives up a real gain. On Linux 8 bits took about half the time
([appendix 04](appendix/04-half-the-time-on-linux.md)). Work on the speed of this model goes into 32 bits, which got
about twice as fast in the same month.

Violated when: this model is offered in 8 bits before one of the two cases holds.

### D7: A processor without the instructions gets an error

There is one kernel for the feature `i8mm` and one for `dotprod`, which smaller boards have. On every other processor
the call returns an error that names both. The plain loop exists for the tests and is no fallback. x86-64 has
instructions of its own for this and needs its own measurement.

A kernel runs on the calling thread and starts none.

Violated when: the call succeeds on a processor for which there is no kernel.

## Alternatives

- **Numbers of 16 bits with a fraction.** One instruction does twice the work of 32 bits, and the vectors hardly move.
  This is the next candidate where 8 bits fail. It needs the feature `fp16`.
- **The short format BF16.** Four times the pairs in one instruction, on paper. On an Apple M6 it reached half the speed
  of 32 bits ([appendix 05](appendix/05-the-products-alone.md)).
- **Fixed scales for the input.** They save a pass over each row. They need sample texts to choose them, and a text that
  is different gets cut off without a sign.
- **4 bits for the weights.** They save memory, but each weight has to be unpacked first, and more quality would be
  lost. These models are small.
- **The existing 8-bit product of the language models.** It turns every weight back into a 32-bit number, so it saves
  memory and no arithmetic. The storage format is the same.
- **Turn 8 bits on by itself on a slow machine.** See D1.

## Consequences

- A caller loses a little quality that was measured and builds the store again. In return the products are faster. For a
  whole model this was shown only with `multilingual-e5-small`, and not yet with the models that passed (Open).
- There are two families of products to keep up. The plain loop says what the second one means.
- The gain in memory is not shown. In the run on Linux the 8-bit model held 9 MB more at the end than the 32-bit one.
- Every new model needs the test of quality, and the data for it may not be passed on. They are downloaded for the test.

## Evidence

Paths are relative to `crates/`. The kernels that the processor of the machine has are the ones that are tested.

- D1 test `models/bert/src/bert/q8_feed_forward_tests.rs::an_adapter_adds_to_the_rounded_products`
- D2 test `compute/src/forward/cpu/q8_projection/tests.rs::every_kernel_gives_the_bits_of_the_plain_loop`
- D2 test `compute/src/forward/cpu/q8_projection/tests.rs::the_loss_stays_within_half_a_step_of_both_sides`
- D3 test `models/bert/src/bert/q8_feed_forward_tests.rs::both_paths_round_exactly_the_feed_forward_products`
- D4 test `models/bert/src/bert/q8_feed_forward_tests.rs::the_load_report_does_not_survive_the_conversion`
- D4 by reading: outside the tests, only the programs `models/bert/examples/encoder_cost.rs` and
  `models/bert/examples/retrieval_quality.rs` convert a model
- D5 appendix 03, with the program `models/bert/examples/retrieval_quality.rs`
- D5 test `models/bert/src/cross_encoder/tests.rs::q8_feed_forward_products_move_the_scores_a_little`
- D6 appendices 01 and 02
- D7 test
  `compute/src/forward/cpu/q8_projection/tests.rs::the_kernel_of_this_cpu_is_chosen_or_the_error_says_what_is_missing`

## Open

- D1: the three speed limits of EMB0005
  ([appendix 07](../0005-speed-on-the-processor/appendix/07-candidates-for-linux-on-arm64.md)) were not tried with the
  models that passed. Issue 4125.
- D1: the choice in `lattice-embed` and in the re-ranking service. Issue 4131.
- D4: the two names for `precision` are not in the code. Issue 4131.
- D5: no set in another language was tried with the models that passed. Issue 4130.

## References

| No. | File                                                                                              | Kind          | What it is                                                         |
| --- | ------------------------------------------------------------------------------------------------- | ------------- | ------------------------------------------------------------------ |
| 01  | [01-a-model-that-loses-on-long-questions.md](appendix/01-a-model-that-loses-on-long-questions.md) | evidence      | multilingual-e5-small missed the limit, and a change did not help  |
| 02  | [02-close-scores-make-small-errors-count.md](appendix/02-close-scores-make-small-errors-count.md) | evidence      | Why it loses, and four layers kept in 32 bits that were not enough |
| 03  | [03-two-products-in-8-bits.md](appendix/03-two-products-in-8-bits.md)                             | evidence      | Three models inside the limits, and how steady that is             |
| 04  | [04-half-the-time-on-linux.md](appendix/04-half-the-time-on-linux.md)                             | evidence      | The time of a whole encoding in 8 bits on Linux                    |
| 05  | [05-the-products-alone.md](appendix/05-the-products-alone.md)                                     | evidence      | The first screening of the kernels                                 |
| 06  | [06-the-arithmetic.md](appendix/06-the-arithmetic.md)                                             | specification | How numbers are rounded, added and scaled back                     |
