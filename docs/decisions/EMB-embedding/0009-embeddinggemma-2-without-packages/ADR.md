---
id: EMB0009
title: EmbeddingGemma 2 with no outside packages
status: proposed
date: 2027-01-01
accepted: null
depends_on: [EMB0001, EMB0003, EMB0004]
amends: []
supersedes: []
amended_by: []
superseded_by: []
---

# EMB0009: EmbeddingGemma 2 with no outside packages

## Instruction

EmbeddingGemma 2 is the default model of khive OS and the main work of version 0.25. On an Apple M5 Pro a text of 12
tokens takes at most 3 ms from text to vector on the graphics processor, and under 10 ms on one core, with a third of
the memory of version 0.24. The first aim was 2 ms. Since 2027-01-01 it is 3 ms, with the published weights.

khive OS takes no outside packages, so this model needs what [EMB0001](../0001-encoder-without-packages/ADR.md) gives
multilingual-e5-small.

## Context

An application whose users write in more than one language needs a model that finds an English passage for a Chinese
question. Of 100 such questions multilingual-e5-small had the right passage among the first four for 22, and
EmbeddingGemma 2 for 96. In the same language both had all 100
([appendix 01](appendix/01-questions-in-another-language.md)).

The text part of the model has 24 layers of width 512. Its matrices hold 136,708,096 values, and the word table one row
for each of 262,144 pieces. In the published 16-bit form these are 273 MB and 268 MB. The published file has another 947
MB for pictures and sound.

A text of 12 pieces takes 1.65 billion products, 6.5 times as many as multilingual-e5-small. It also reads every matrix
once, so a short question waits for the memory about as long as for the arithmetic.

`lattice-model-embeddinggemma2` runs the model with the packages of the library crates and also runs pictures. Up to
version 0.24 it had layers of its own on the processor, with the matrices in 32 bits. Since version 0.25 it runs the layers
of this crate (D8).

## Assumptions

| id | statement                                                                                                    | where it was read                                                                                                                                                                      | fails with it |
| -- | ------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| A1 | The weights may be used and passed on.                                                                       | model card of `google/embeddinggemma-2`: Apache 2.0, and a deployment follows the Gemma Prohibited Use Policy                                                                          | D9            |
| A2 | The files can be fetched without an account and without accepting terms.                                     | the repository at revision `f9972ac22e696a105c482202646979e33e4b5a1e`, not gated. The measured files came from there                                                                   | D9            |
| A3 | All text weights are published in BF16.                                                                      | header of `model.safetensors`, SHA-256 `197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79`                                                                              | D4            |
| A4 | The first 512 of the 768 numbers are a usable vector.                                                        | the model card names 128, 256, 512 and 768, and [appendix 01](appendix/01-questions-in-another-language.md)                                                                            | D6            |
| A5 | The tokenizer needs no table of characters. It replaces spaces, merges pairs and falls back to single bytes. | `tokenizer.json`, SHA-256 `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4`: 262,144 pieces, 514,906 merges, 24 marks                                                 | D2            |
| A6 | One core can read 273 MB and do 1.65 billion products in less than 10 ms.                                    | not measured. Published peaks of this kind of matrix unit ([1](https://arxiv.org/abs/2409.18779), [2](https://arxiv.org/abs/2512.21473)) and of its memory give a least time near 3 ms | D5            |

## Decisions

### D1: A crate of its own beside the model, for text only

`lattice-encoder-embeddinggemma2` lives in `crates/models/embeddinggemma2/encoder`. In its default build it depends on
`lattice-encoder` and on nothing else. A feature that is off by default may add what the graphics processor of an Apple
machine needs. The crate holds the word pieces, the layers and the file writer of this model. The arithmetic, the checks
of a file and the strict entry point come from `lattice-encoder`
([EMB0001/D1](../0001-encoder-without-packages/ADR.md)).

Pictures and sound stay in `lattice-model-embeddinggemma2`.

Comes from: the instruction. That the crate reads text only is a choice of this record.

Violated when: the default build takes another dependency, or the crate has code for a picture.

### D2: The pieces are those of the published tokenizer, for every text

Within the byte limit of D7 a text gets the pieces that the `tokenizers` library finds with the `tokenizer.json` of the model. There is no
exception, also not for a text that spells out one of the 24 marks. The merges run over the whole text at once, because
this tokenizer does not divide it into words first. So the time must not grow with the square of the length.

A comparison of 35,000 texts is still to be made, as
in [EMB0001, appendix 04](../0001-encoder-without-packages/appendix/04-published-pieces.md).

Comes from: the vectors of the published model need its pieces. The bound on the time is a choice of this record.

Violated when: one text gives another piece, or a text twice as long takes four times as long to divide.

### D3: The vectors are those of the published model, up to rounding

The reference is the Python package `transformers` in 32 bits. Both marks and the words before the text count in the
mean. No activation is kept in 16 bits, because the makers say that they overflow there. For a long text the graphics
processor may take the operands of a matrix product as two 16-bit parts each (D8). A value outside their range sends the
text through the 32-bit path. The output rows are added in
64 bits and each sum is rounded to 32 bits once. In 32 bits this last step alone moved texts that repeat one piece by up
to 9.3e-6, which is above the limit below ([appendix 03](appendix/03-sum-of-the-output-rows.md)).

The limit for one number of a vector comes from the reference itself. `transformers` computes 64 texts twice, in 32 and
in 64 bits. The largest difference between the two, times four and rounded up to one digit, is the limit. Twice, because
this crate rounds in its own order and can be as far from the exact value as the reference is. And twice again, because
64 texts do not show the worst of 2,048. If the limit comes out above 1e-5, the reference is looked at first.

The limit is 2e-6 for each of the 512 numbers of a vector of length one, as an absolute difference. The largest
difference between the two runs was 2.51e-7 ([appendix 02](appendix/02-limit-against-the-reference.md)). It holds for
every way to compute the vector, on the processor and on the graphics processor.

The number is written here before the comparison runs, and the 64 texts are not among the 2,048 of the comparison. A
difference above the limit is reported as it is. Neither the limit, the reference nor the code changes to fit it before
its cause is known.

On one backend the same file and the same text give the same bits, as in
[EMB0001/D3](../0001-encoder-without-packages/ADR.md). Between two backends this limit holds and nothing stricter.

For a matrix test that supplies nonfinite operands, a NaN must occur in the same places on both sides.
Every other pair must agree bit for bit, including the sign of zero and of infinity. No such test changes the
strict call. It returns only finite components and refuses a nonfinite result for the whole batch.
The matrix products assume the default floating-point control settings and make no promise about status flags raised by padded rows.

Comes from: the instruction of EMB0001 asks for the vectors of the published model. The limit comes from the measurement
in appendix 02.

Violated when: one number of a vector lies further from the reference than the limit, or the limit is changed after the
comparison has run.

### D4: The file keeps the published 16-bit numbers

The file has the form of [EMB0001/D4](../0001-encoder-without-packages/ADR.md) with a version of its own, so neither
crate opens the file of the other. It holds the BF16 bits as they are published. The writer refuses a source with
another kind of number. The word rows stand last and stay in the file while the encoder is open.

The rules against damaged files are those of EMB0001/D5, with limits that fit the sizes of this model.

In memory the matrices stay in 16 bits too. They are widened inside the product, a few at a time, and give the same bits
as matrices in 32 bits. Wide matrices alone would take 547 MB, more than D5 allows.

Comes from: the limit on the memory in D5, and the published numbers are in this form (A3).

Violated when: a value of the file differs from the published one, or a whole matrix lies in memory in 32 bits.

### D5: What a short question may cost

A text of 12 pieces, its prefix and both marks included, from the text to the vector. The model is open, and nothing is
taken from a cache. The published prefix for a search and the two marks are 9 of these pieces, so this is a question of
three short words. A usual question has 20 to 24 pieces, and its times stand beside these.

| limit                                           | where                                                                                                                                             |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| 3 ms in 95 of 100 calls                         | Apple M5 Pro, on the graphics processor                                                                                                           |
| under 10 ms in 95 of 100 calls                  | Apple M5 Pro, one thread                                                                                                                          |
| a third of the memory of version 0.24.0 at most | Apple M5 Pro, highest use of a fresh process with the same text. For 0.24.0 that is `lattice-model-embeddinggemma2` without the service around it |

One and the same build meets all three, with the vectors of D3. If one is missed, the number is written here, and the
crate is not called finished.

For a processor without a matrix unit this record proposes 40 ms in 95 of 100 calls on one thread. Nobody asked for that
number, and nothing waits for it.

Weights in 8 bits or a smaller encoder for questions can be faster. They give other vectors. Each of them would be a
decision of its own, with a name of its own for the vector space and with the questions of appendix 01 as its first
test.

An application without the graphics processor can still use several cores for one text. The crate starts no thread for
it, as in EMB0001/D7. It offers a second form of the strict call. That form divides the work of one text into parts and
gives them to the application, which runs them on threads of its own and says how many it has. The plain form runs on the
calling thread alone, and the limit for one thread is a limit of the plain form. Both forms give the same bits.

Comes from: the instruction. The second form of the call is a choice of this record.

Violated when: one of the three limits is missed in a version that is called finished, or a limit is met by a variant
with other vectors.

### D6: The lengths the model was trained for, and 512 by default

The model was trained so that the first 128, 256 or 512 of its 768 numbers are a vector too. The encoder offers these
four lengths and no other. 512 is the default and the length khive OS takes. The name of the space carries the length, so
vectors of two lengths are never compared.

The encoder takes the mean over all pieces first, then the first numbers of it, and only then brings the vector to length
one. `means` returns the vector before that last step, for an application that does it itself. `embed` returns it after.
Both state one name for the space.

In the 100 crossing questions 512 numbers found 96 and all 768 found 97. 256 found 94, one more loss than the rule
allowed.

Comes from: the four lengths are those of the model card (A4). The default is a choice of this record, from the
measurement in appendix 01.

Violated when: a vector has a length that the model was not trained for, two lengths share one name of a space, or a
vector is brought to length one twice.

### D7: At most 2,048 pieces, and no cut that the caller did not ask for

The encoder reads at most 2,048 pieces, counted with the prefix and both marks. A longer question or passage is refused,
and the application divides it. An application that keeps one vector for each record can ask for the beginning of a
passage instead, with a role of its own. The encoder then reads the first 2,047 pieces, the prefix among them, and the
closing mark, and every row gives the number of pieces read and the number in the whole text. The first version of this
record refused every longer text. Then the application would have had to find the place of the cut with a tokenizer of its
own.

A raw text longer than 190,278 UTF-8 bytes cannot fit. Before scanning for blank text or adding a prefix, every call,
including `count`, refuses it with its byte length and the byte limit. The two marks leave at most 2,046 pieces. The longest
spelling in the pinned vocabulary has 93 bytes, including when the input contains 31 literal U+2581 characters. Replacing
spaces and spelling fallback bytes cannot shorten the input. Each merge concatenates two spellings. Within the byte limit,
`count` gives the full piece count and an overlong text is refused with that count.

Two checks hold the 93. The converter refuses a vocabulary spelling longer than 93 bytes
(`crates/models/embeddinggemma2/encoder/src/write.rs`). The test
`byte_budget_covers_literal_space_markers_and_added_tokens` in `crates/models/embeddinggemma2/tests/eg2_encoder_file.rs`
reads the pinned `tokenizer.json`, checks its size and digest, and asserts a longest spelling of 93 bytes, a longest added
token of 16 bytes and a limit of 93 × 2,046 bytes. It is ignored by default because it needs the pinned file.

In 20 of the 24 layers a piece looks at no more than 512 pieces on each side. That window is part of the model and no
limit of the caller.

The layers of D8, without a tokenizer, take any number of rows. `lattice-model-embeddinggemma2` keeps the 8,192 of the
model card as its default with them.

The model card allows 8,192. The products of the four other layers grow with the square of the length, so a text that
long takes far more than four times as long as one of 2,048 pieces, and it gives one vector for some ten pages.

Comes from: the byte limit follows from the pinned vocabulary, and the two checks above hold it. The 2,048 is a choice of
this record, because the cost of a text grows with the square of its length in four layers. The beginning of a passage was
asked for by an application that keeps one vector for each record.

Violated when: a vector comes from a part of a text that the caller did not ask to be cut, a row does not say how many
pieces were left out, a text of 190,278 bytes or fewer is refused for its byte length,
a longer one reaches tokenization, a length error omits its byte length or piece count as applicable, or a converted file
holds a spelling longer than 93 bytes.

### D8: One entry point for text, and the layers for a program with its own rows

multilingual-e5-small has two entry points, because the older one cuts long texts. This crate has the strict one alone for text:
a pin for the file, a role for each text, an error in place of a vector that is not right, and a check whether to stop
before each layer. The words before a text are the ones the model card gives for a search, with `title: none` for a
passage. That is how appendix 01 was measured.

The layers alone are public as `TextLayers`. They take input rows, read the tensors of the published checkpoint through the
caller and give the sum of the output rows in up to 768 columns, or the rows themselves.
`lattice-model-embeddinggemma2` uses them for every text and for the rows of a picture, so the model has one way through its
layers on the processor, with one set of bits and one copy of the weights. Rows are no text. The pin, the role and the
limits of a text are then the work of the caller.

On the graphics processor of an Apple machine `lattice-model-embeddinggemma2` runs the same layers with programs of its
own. They read the matrices of `TextLayers` where they lie, in 16 bits, so there is no second copy of them. `lattice embed`
with one short sentence took at most 331 MB there on an Apple M6, where version 0.24 took 1,116 MB. A sum that
is not finite is an error on both, whichever columns the caller asked for. There is no request to
stop on this path. Up to 2,048 rows are two commands, the first of them one layer. Above that each layer is a command of
its own, so that the screen is still drawn.

There are two forms of these programs. In the first every operand that is not a weight has 32 bits and every sum is added
in the order of the processor. The tests compare it with the processor bit by bit, each text alone and in a batch. D3
promises no more than its limit between the two, because another graphics processor can round differently.

The second form is for a text of 256 to 2,048 pieces on a graphics processor with matrix units. These units multiply two
16-bit numbers several times as fast as a pair with a 32-bit one. So every operand that is not a weight is two 16-bit
numbers: the value rounded to 16 bits, and what that misses. In the attention of four layers the second number holds both
together. What a product returns, every sum and the rows between the layers are in 32 bits.
A text in this form runs alone, also out of a batch, so its bits do not depend on the texts beside it. The times and the
distances are in [appendix 04](appendix/04-operands-in-two-parts.md).

- Under 256 pieces and over 2,048 the first form is used. With 100 random pieces the second came to
  2.32e-6, and no text over 2,048 was measured with it.
- The product of two operands has three parts that count. The 20 layers with heads of 256 compute all three. The four
  layers with heads of 512 fold two of the three into one product, which is faster. In the other 20 layers that shortcut
  went over the limit of D3.
- A text in which more than half of the rows equal the row before takes the first form. Their errors have one sign and add
  up in the mean. Without this rule a text that mostly repeats the mark of a picture came to 2.97e-6.
- A value that 16 bits cannot hold gives an output row that is not finite. The text then runs again in the first form.

The second form is held to the limit of D3 on text, with 512 numbers and with 768. What was measured are 75 cuts from 7
files of this repository, 280 texts that are half such a file and half one repeated piece, and 35 of two pieces by turns.
All lie within the limit, the largest with 1.21e-6 at 512 numbers. At 768 the same texts came to 4.0e-7, 9.5e-7 and 9.5e-7.
The measure is the distance to the processor. Streams of random pieces are no text. Of 265 of them two lie above the limit
at 512 numbers, with 2.25e-6 and 2.20e-6, and none at 768, where the largest is 1.98e-6. Nothing is promised for such
input, nor for a vector of fewer than 512 numbers, which comes from the same form.

Two tests need the published weights and run on no hosted machine. `docs/RELEASE.md` names them under "Published weights",
to be run on a Mac with Apple silicon before every release. The last run was on an Apple M6 on 2027-01-01.

Comes from: one entry for text is a choice of this record, so that no second way exists that cuts. The words before a text
are those of the model card. The layers are public because the limit on the memory in D5 is meant for the library too, and
a second copy of the layers with its own weights would miss it. That holds for the graphics processor too. The second form
comes from a request of 2027-01-01 for records of about 1,000 pieces, and 2,048 at most, each as one vector. Its
lengths and its parts are those that the measurements of appendix 04 left.

Violated when: a text is encoded by this crate without a role, a request to stop waits for more than one layer on the
processor, the two crates give different bits for the same pieces on one backend, the graphics processor gets a copy of
the matrices, or a text gets other bits in a batch than alone.

### D9: The README names the license, and a comparison is made

2,048 texts are compared with the reference under the limit of D3. They go from a word of one piece to a text that reaches
2,048 pieces with prefix and marks. They are in both roles, in English, Chinese and other languages, and among them are
program code and texts of rare characters. The result is written here, whatever it is.

The README of the crate names the license of the weights, Apache 2.0, and the Gemma Prohibited Use Policy, which the model card asks
a deployment to follow. The crate holds no weights.

Comes from: the terms of the model card (A1). The comparison is a choice of this record, because 64 texts do not show the
worst case.

Violated when: the README does not name both.

## Alternatives

- **One crate for both models.** An application that wants one model would take the source of both.
- **`lattice-model-embeddinggemma2` without its packages.** The instruction allows none, and that crate also reads the
  published files and runs pictures.
- **Matrices in 32 bits in memory.** The product is simpler. They take twice the memory, and a short question reads
  twice as much.
- **8,192 pieces.** See D7.
- **256 numbers by default.** Half the store. Lost one question more than the rule allowed, so a second set of questions
  could decide otherwise.

## Consequences

- A store of multilingual-e5-small vectors has to be encoded again. See the
  [steps for a live index](../../../../crates/embed/docs/design.md#changing-the-model-of-a-live-index).
- An application ships a file of about 550 MB in place of 247 MB.
- A reader of this crate reads `lattice-encoder` too. Together they are meant to be about as long as the encoder is
  today.
- On a processor without a matrix unit, a passage of 512 pieces takes more than a second on one thread. This is an
  estimate from the number of products.

## Evidence

- D3 tests `crates/encoder/src/tests.rs::bf16::verify_edges`, `verify_pairs` and `verify_direct`
- D3 appendix 02
- D6 appendix 01
- D7 test `crates/encoder/src/strict.rs::only_the_start_of_a_long_passage_is_read_where_the_caller_asks`
- D8 test
  `crates/models/embeddinggemma2/tests/eg2_encoder_file.rs::the_published_checkpoint_gives_the_bits_of_the_converted_file`
- D8 test
  `crates/models/embeddinggemma2/tests/eg2_encoder_file.rs::the_gpu_agrees_with_the_processor_with_the_published_weights`
- D8 appendix 04
- D8 tests `crates/models/embeddinggemma2/src/metal/text/tests.rs`, with made-up weights, from 1 to 2,100 rows
- D7 test
  `crates/models/embeddinggemma2/tests/eg2_encoder_file.rs::byte_budget_covers_literal_space_markers_and_added_tokens`

## Open

- D1 and D5: the feature for the graphics processor. The crate does not have it yet. Its layers run there through
  `lattice-model-embeddinggemma2` (D8).
- D2, D3 and D9: both comparisons.
- D5: the three limits in one build, with the numbers written here.
- D5: the proposed 40 ms on a processor without a matrix unit.
- D5: a question beside a long passage on a second thread.
- D5: a limit for a text of 2,048 pieces, and one for the memory on a phone. None is set.
- D6: the crate returns 512 numbers today. The other three lengths are not built.
- D6: what a similarity between two vectors of this space says to a reader. Lattice itself brings the scores of all
  embedding models to one range, and EMB0008 will decide how. This model is not offered to khive OS before its score is
  decided.

## References

| No. | File                                                                                | Kind       | What it is                                               |
| --- | ----------------------------------------------------------------------------------- | ---------- | -------------------------------------------------------- |
| 01  | [01-questions-in-another-language.md](appendix/01-questions-in-another-language.md) | evidence   | 100 facts asked in two languages, for two models         |
| 02  | [02-limit-against-the-reference.md](appendix/02-limit-against-the-reference.md)     | evidence   | the limit of D3, from the reference in 32 and in 64 bits |
| 03  | [03-sum-of-the-output-rows.md](appendix/03-sum-of-the-output-rows.md)               | experiment | the last sum in 32 and in 64 bits                        |
| 04  | [04-operands-in-two-parts.md](appendix/04-operands-in-two-parts.md)                 | experiment | long texts on a graphics processor with matrix units     |

- EmbeddingGemma 2: <https://huggingface.co/google/embeddinggemma-2>
- Gemma Prohibited Use Policy: <https://ai.google.dev/gemma/prohibited_use_policy>
