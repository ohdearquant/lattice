---
id: EMB0005
title: Speed of encoding on the processor
status: accepted
date: 2026-12-31
accepted: 2026-07-05
depends_on: [EMB0002, EMB0004]
amends: []
supersedes: []
amended_by: []
superseded_by: []
was: [ADR-070, ADR-099]
---

# EMB0005: Speed of encoding on the processor

## Instruction

Make embedding on the processor as fast as it can be made, on Apple silicon, on x86-64 and on arm64, for one text and
for many. Use several cores where that helps. Measure before and after, compare with other engines only on equal terms,
and say which platform a number is from.

This record was changed on 2027-01-02. What changed:

- Every decision says where it comes from.
- D1: filling up rows is allowed where a measurement shows a gain. What has to hold is the price of a short text.
- D3: the default for a platform follows from a run of whole encodings. The limit of one buffer for a call no longer rules
  out the threads of `gemm`.
- D5: another file or model may take the short step after the same comparison of bits. The step is no longer tied to one
  file by this record.

## Context

Almost all the time of an encoder goes into products of matrices: 88 to 96 percent on one core
([appendix 03](appendix/03-one-core-and-eight.md)). So two things decide the speed. One is how fast a product runs, and
the other is how many texts share one product.

There are two kinds of work, and what helps one does not help the other. A search embeds one short text and waits for
it. Filling a store embeds thousands of texts, and only the total counts. A large batch gives every core something to
do. One short text of 20 tokens does not.

The first comparison with another engine, in July 2026, was lost: ONNX Runtime was 1.4 to 2.1 times faster with the same
model on the same machine. The machine was busy at the time, so the order was clear and the exact numbers were not. One
reason was plain in the code: lattice computed the texts of a batch one after the other.

This record is about `lattice-embed` and the BERT models in `lattice-model-bert`. The encoder without packages,
`lattice-encoder`, has its own products and is described in EMB0001.

## Assumptions

| id | statement                                                                                           | where it was read                                                                                              | fails with it |
| -- | --------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | ------------- |
| A1 | The products take most of the time of a BERT model. It was measured with texts of up to 256 tokens. | [appendix 03](appendix/03-one-core-and-eight.md), a profile that disturbs its subject by 3 to 6 percent        | D1, D3        |
| A2 | On macOS, Apple's Accelerate library spreads a product over several cores by itself.                | [appendix 01](appendix/01-threads-around-the-products.md)                                                      | D2            |
| A3 | `gemm` 0.18.2 allocates per call what the table says, and no more.                                  | [appendix 08](appendix/08-what-a-call-of-gemm-allocates.md), held by a test                                    | D3            |
| A4 | A gain on one kind of processor says nothing about another.                                         | [appendix 01](appendix/01-threads-around-the-products.md) and [appendix 03](appendix/03-one-core-and-eight.md) | D4            |

## Decisions

### D1: The texts of a batch go through the model together, without padding

The tokens of all texts lie one behind the other, real tokens only, and a list says where each text begins. The products
run over all tokens at once. Attention runs for one text at a time, so no text can see another. A single text takes a
path of its own, because there is nothing to share.

A kernel may fill up rows to its own width, or a batch to one length, where a measurement of the whole encoding shows a
gain for batches of mixed lengths too.

A vector from a batch is the vector of the text alone, except for rounding: at most 0.0001 in each number, and a cosine
of at least 0.99999.

The buffers of one pass through the model may take at most 4 GiB, by an estimate made before it starts. The tokens and
the finished vectors of the whole batch come on top. A batch that needs more is cut between two texts and computed in
parts, in the same order. A single text that needs more by itself is refused.

What comes on top is bounded where texts enter, before they are turned into tokens or before the model runs:

| entry                              | limit for one call or request                            | above it                             |
| ---------------------------------- | -------------------------------------------------------- | ------------------------------------ |
| `lattice-embed`, native and cached | 1,000 texts, each of at most 1,048,576 bytes             | an error, and nothing is computed    |
| `/v1/embeddings` over HTTP         | 1 MiB for the request body                               | an error, and no text is looked at   |
| `/v1/embeddings` over HTTP         | 2,048 texts in `lattice_serve`, 4,096 in `lattice serve` | an error, and the model does not run |
| `/v1/embeddings` over HTTP         | 32,768 tokens in all texts together                      | an error, and the model does not run |

Each server works on at most four encoding jobs at once. A request that finds all four places taken is answered with
`server_busy`. `lattice_serve` counts the tokens of a request before it asks for a place, and the command
`lattice serve` counts them after. Calls inside one program are not counted together: an application that makes several
at once adds their memory itself. `BertModel` and its `encode_batch` take any number of texts, so a caller that goes
past `lattice-embed` sets the limit.

Comes from: a measurement ([appendix 02](appendix/02-the-longest-text-sets-the-price.md)). The 4 GiB, the four places and
the limits on texts and tokens are choices of this project, and the tests hold them. The limit on one text comes from
EMB0002.

Violated when: a short text costs more because a long one is in the same batch, a vector depends on the other texts by
more than these limits, or an entry in the table computes a request above its limit.

### D2: Only one level uses several cores

The product is the level that spreads its work. On macOS Accelerate does it, and for a few rows against a very large
matrix the pool of the process. On x86-64 a product of at least 32 rows and 117,440,512 multiplications splits its rows
over the Rayon pool of the process, without changing a bit. The loops around the products stay on one core, the loop
over the texts in attention included. There is no second pool.

One method does it the other way round, and a caller has to choose it. `CrossEncoderModel::score_batch_parallel` scores
documents at the same time. On x86-64 a large product inside such a task may still split. It uses the same pool and
starts no thread.

An application that wants fewer cores gives the pool fewer threads, or calls inside a smaller pool of its own. On macOS
this does not bind Accelerate, which chooses its number of threads itself.

Comes from: a measurement ([appendix 01](appendix/01-threads-around-the-products.md)). The 117,440,512 is twice the
smallest product that gained from the split. It was measured before our own product became faster (issue 4151).

Violated when: a parallel loop is put around parallel products without a measurement of the whole encoding on that
platform that shows a gain.

### D3: The faster product for Linux is a choice at build time, and it is off

Two cargo features send every product with more than one row to the crate `gemm`: `x86-gemm` and `aarch64-gemm`. The
product then runs on the calling thread alone.

These numbers are for `x86-gemm`, from one x86-64 machine (Zen 4) in October 2026. In November our own product for AVX2
became about twice as fast ([#2896](https://github.com/ohdearquant/lattice/pull/2896)), and the comparison has not been
made again. On one core it took 0.29 to 0.65 of the time, and the shorter the text, the smaller the gain. On eight
cores with 32 or more texts at once it took 1.27 to 1.93 times as long, because the ordinary product uses all eight and
this one does not. That was the trade-off on this machine in October. Which product is faster for which work now is open
(issue 4151). For `aarch64-gemm` there is no such measurement (D4).

`gemm` has threads of its own. In an earlier run with eight of them `bge-small-en-v1.5` was 1.64 and 1.83 times as fast
as with the ordinary product ([appendix 03](appendix/03-one-core-and-eight.md)). They were ruled out, because each of them
makes a buffer in every call and this project had set a limit of one for a call. That limit no longer decides. What counts
is the time of the whole encoding and the peak memory, shown side by side (issue 4122).

`gemm` becomes the default for a platform when such a run there shows that it is not slower, with one text and with large
batches. The version is pinned to 0.18.2, and a test counts the allocations on one thread, so that a new version or a
build with threads changes them on purpose and not unseen.

The features also reach the language models of this repository. A program that generates text leaves them off.

Comes from: a measurement ([appendix 03](appendix/03-one-core-and-eight.md)).

Violated when: a default build uses `gemm` without that measurement, or a build with the feature allocates more
than [appendix 08](appendix/08-what-a-call-of-gemm-allocates.md) says.

### D4: What was measured on one kind of processor is switched on there only

On Linux on arm64 the splits of D2 are compiled and switched off, and `aarch64-gemm` is off like its sibling. They stay
off until they were measured on a quiet machine of that kind. A result from macOS does not count, although the processor
may be the same, because macOS uses Accelerate.

A hosted runner that is shared with others can show that a result is right. It cannot show that it is fast.

Comes from: [appendix 03](appendix/03-one-core-and-eight.md), where the same product wins on one core and loses on eight.
For arm64 the choice was made without Linux ([appendix 07](appendix/07-candidates-for-linux-on-arm64.md)). A caller may
turn a feature on to try it.

Violated when: a threshold or a faster way is switched on for a platform without a measurement from it.

### D5: Work that cannot reach the vector is left out where the bits are proved equal

`bge-small-en-v1.5` takes its vector from the first token. After the last attention the other tokens have no effect any
more. For batches of more than 16 texts on Apple silicon, the last feed-forward step therefore computes the first token
of each text only. That is 4 percent of the time.

The code takes the step if the digests of the configuration, the vocabulary and the weights are those of the published
file, because that file was compared. Another file, or another model that reads the first token, may take it after the
same comparison. On x86-64 a row can take another path through the processor when it moves. Whether the bits differ there
was not tried, so the step is not used there.

Comes from: a measurement ([appendix 06](appendix/06-the-last-step-for-the-first-token.md)).

Violated when: the short step is taken for a model or a platform on which it was not compared bit by bit with the full
one.

### D6: No call asks the system how many cores there are

That question took 35.5 microseconds on a Linux machine, more than splitting a short text into tokens. The size of the
pool is used instead. It is fixed when the pool is built.

Comes from: a measurement ([appendix 05](appendix/05-asking-for-the-number-of-cores.md)).

Violated when: a path that runs for each text or each batch calls `available_parallelism`.

### D7: A faster way keeps the vectors of the slower one

A new kernel or another order of work may change the last bits and nothing more. Two required checks compare the vectors
of four models with stored ones, one on arm64 and one on x86-64, and fail when a cosine is 0.001 or more below one. The
stored vectors are not made again to let a change pass. The name of the vector space stays (EMB0004), so vectors of a
fast and a slow build may be compared.

Arithmetic with fewer bits does not meet this. It is a decision of its own.

Comes from: EMB0004, where a name stays as long as the same calculation only rounds differently. The limit of 0.001 is a
choice of this record. It finds a fault and does not replace the comparison of a model with the published one (EMB0003).

Violated when: a change for speed moves a vector past the limit, or stored vectors are replaced in the same change.

### D8: A comparison with another engine is made on equal terms, and the lost rows are shown

Equal terms are:

- the same weights, the same tokens, the same machine in one run, and vectors that agree;
- the clock covers the same work: from the text or from the tokens, and up to the finished vector of length one;
- the same texts in a batch, and the same number of calls before the clock starts;
- the same number of threads asked for. Where an engine uses another number, the result says so.

The machine is quiet, and what counts as faster is written down before the run. The result shows every row that was
measured, also where the other engine is faster. An engine that is set up with more threads or otherwise than the rest
gets a row of its own, which answers another question. Numbers from a busy machine are for our own use.

A claim names the model, the machine and the cases that were measured, and holds for those only. ADR-070 allowed a
general claim once lattice was not slower for one text and for batches of 8, 32 and 64. That rule ends here: four rows
do not carry a sentence about all others.

Comes from: the instruction.

Violated when: a text claims a place against another engine without the run behind it, claims more than the cases that
were run, or leaves out the rows that were lost.

## Alternatives

- **Pad every text to the longest.** It was the first form and was measured three times as fast as one text after the
  other. A batch of 63 short texts and one long one then costs as much as 64 long ones
  ([appendix 02](appendix/02-the-longest-text-sets-the-price.md)).
- **Sort the texts by length and pad within groups.** It makes the waste smaller. Without padding there is none, and the
  order stays.
- **Compute the texts on several threads.** Slower on macOS, by about a third
  ([appendix 01](appendix/01-threads-around-the-products.md)). On Linux it was not measured.
- **Write a product of our own instead of using `gemm`.** It was put off: it has to beat `gemm` in the whole encoding or
  save the allocation without losing speed. `lattice-encoder` has such products now, for its own model.
- **One budget of cores and memory for the whole process.** It was proposed in October 2026 and never built. What exists
  is the limit of 4 GiB for a pass, and in the servers a limit on requests at the same time. An application knows its
  machine and sets the size of the pool.
- **Send embedding to the graphics processor.** It is a separate path for those models that have it, and this one has to
  work without it.

## Consequences

- A program on Linux has to know how it embeds before it chooses the features. The README of `lattice-embed` lists them.
- One text at a time does not get faster with more cores on Linux, unless it is long.
- The vectors of a batch and of a single text differ in the last bits. A store that checks its vectors computes each in
  the same way again.
- Each platform needs its own measurement, and some settings wait for a machine.

## Evidence

Paths are relative to `crates/models/bert/src`, other crates are named. The tests marked with a star need the published
weights. Without them they are skipped.

- D1 test `bert/tests.rs::test_encode_batch_matches_per_item_encode_mixed_lengths` *
- D1 test `bert/tests.rs::test_encode_batch_boundary_max_and_min_length` *
- D1 test `bert/tests.rs::encode_batch_packed_matches_padded` *
- D1 test `bert/tests.rs::packed_encode_checks_working_set_before_allocating_forward_buffers`
- D1 test `crates/embed/src/service/tests.rs::test_native_service_ascii_text_too_long_reports_bytes`, for the length of
  one text
- D1 tests `crates/embed/src/service/tests.rs::native_batch_limit_precedes_loading` and
  `crates/embed/src/service/cached/tests.rs::cached_batch_limit_precedes_lookup`, for the number of texts
- D1 test `check_embeddings_total_tokens_rejects_over_limit` in
  `crates/serve/src/serving_provider/providers/qwen/embedding/route_tests.rs`
- D1 test `pooled_route_body_failures_keep_their_full_error_envelopes` in
  `crates/serve/src/bin/lattice/serve/tests/embeddings_characterization.rs`, for the size of a request
- D1 test `try_acquire_embedding_slot_rejects_once_cap_reached` in `crates/serve/src/bin/lattice_serve/imp/tests.rs`
- D2 appendix 01
- D2 test `crates/compute/src/forward/cpu/matmul.rs::threaded_matches_serial_bit_for_bit`
- D2 test `cross_encoder/tests.rs::parallel_scores_match_serial_bits_in_document_order`
- D3 appendices 03 and 08
- D3 test `crates/inference/tests/x86_gemm_allocations.rs::matmul_bt_allocates_within_the_limits_of_gemm_0_18_2`
- D4 test `crates/compute/src/forward/cpu/matmul.rs::arm_splits_wait_for_linux_measurements`
- D5 test `bert/cls_terminal_tests.rs::terminal_cls_matches_full_packed_rows_bitwise` *
- D6 test `crates/tokenizer/src/wordpiece/tests.rs::test_tokenize_batch_chunks_stay_on_current_pool_threads`
- D7 the jobs `embed-drift` and `embed-drift-x86` in `.github/workflows/e2e-parity.yml`, limit in
  `crates/embed/src/drift.rs`

## Open

- D2: attention takes a quarter of the time of a large batch on eight cores of an x86-64 machine. Whether it gains from
  several cores there is not measured. Issue 4123.
- D3: the ratios against `gemm` are from before our own product became twice as fast. The gain on one core is probably
  smaller now, and nobody measured by how much. Issue 4151.
- D3: a run with the threads of `gemm` against the product of today, with the peak memory beside it. Until then there is
  no default for Linux that is best for both kinds of work. Issue 4122.
- D4: neither the splits nor `gemm` were measured on Linux on arm64. Three limits were written down for it before any
  number existed ([appendix 07](appendix/07-candidates-for-linux-on-arm64.md)). Issue 4125.
- D5: the step for the first token works for one model only. Issue 4136.
- D8: the comparison with other engines on equal terms is not in this repository yet. Issue 4128.

## References

| No. | File                                                                                        | Kind          | What it is                                                      |
| --- | ------------------------------------------------------------------------------------------- | ------------- | --------------------------------------------------------------- |
| 01  | [01-threads-around-the-products.md](appendix/01-threads-around-the-products.md)             | evidence      | Texts on several threads were slower than one after the other   |
| 02  | [02-the-longest-text-sets-the-price.md](appendix/02-the-longest-text-sets-the-price.md)     | evidence      | A batch with padding, and the same batch without                |
| 03  | [03-one-core-and-eight.md](appendix/03-one-core-and-eight.md)                               | evidence      | A product three times as fast that loses on eight cores         |
| 04  | [04-one-pass-with-the-same-bits.md](appendix/04-one-pass-with-the-same-bits.md)             | evidence      | Qwen3-Embedding in one pass: fast or equal to the bit, not both |
| 05  | [05-asking-for-the-number-of-cores.md](appendix/05-asking-for-the-number-of-cores.md)       | evidence      | A question to the system that cost more than the work           |
| 06  | [06-the-last-step-for-the-first-token.md](appendix/06-the-last-step-for-the-first-token.md) | evidence      | Four percent from leaving out what nobody reads                 |
| 07  | [07-candidates-for-linux-on-arm64.md](appendix/07-candidates-for-linux-on-arm64.md)         | evidence      | A first choice without Linux, and the limits that wait for it   |
| 08  | [08-what-a-call-of-gemm-allocates.md](appendix/08-what-a-call-of-gemm-allocates.md)         | specification | How many buffers a product makes, by its shape                  |
