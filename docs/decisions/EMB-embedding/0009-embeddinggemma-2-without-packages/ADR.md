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
tokens takes 2 ms from text to vector, under 10 ms on one core, with a third of the memory of version 0.24.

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

`lattice-model-embeddinggemma2` runs the model today, with the packages of the library crates. It keeps the matrices in
32 bits and also runs pictures.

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

`lattice-encoder-embeddinggemma2` lives in `crates/models/embeddinggemma2/encoder`. It depends on `lattice-encoder` and
on nothing else. It holds the word pieces, the layers and the file writer of this model. The arithmetic, the checks of a
file and the strict entry point come from `lattice-encoder` ([EMB0001/D1](../0001-encoder-without-packages/ADR.md)).

Pictures and sound stay in `lattice-model-embeddinggemma2`.

Violated when: the manifest names another dependency, or the crate has code for a picture.

### D2: The pieces are those of the published tokenizer, for every text

Within the byte limit of D7 a text gets the pieces that the `tokenizers` library finds with the `tokenizer.json` of the model. There is no
exception, also not for a text that spells out one of the 24 marks. The merges run over the whole text at once, because
this tokenizer does not divide it into words first. So the time must not grow with the square of the length.

Before the crate is published, 35,000 texts are compared, as
in [EMB0001, appendix 04](../0001-encoder-without-packages/appendix/04-published-pieces.md).

Violated when: one text gives another piece, or a text twice as long takes four times as long to divide.

### D3: The vectors are those of the published model, up to rounding

The reference is the Python package `transformers` in 32 bits. Both marks and the words before the text count in the
mean. Activations are never in 16 bits, because the makers say that they overflow there.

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

Equal bits on every processor hold as in [EMB0001/D3](../0001-encoder-without-packages/ADR.md).
For a matrix test that supplies nonfinite operands, a NaN must occur in the same places on both sides.
Every other pair must agree bit for bit, including the sign of zero and of infinity. No such test changes the
strict call. It returns only finite components and refuses a nonfinite result for the whole batch.
The matrix products assume the default floating-point control settings and make no promise about status flags raised by padded rows.

Violated when: one number of a vector lies further from the reference than the limit, or the limit is changed after the
comparison has run.

### D4: The file keeps the published 16-bit numbers

The file has the form of [EMB0001/D4](../0001-encoder-without-packages/ADR.md) with a version of its own, so neither
crate opens the file of the other. It holds the BF16 bits as they are published. The writer refuses a source with
another kind of number. The word rows stand last and stay in the file while the encoder is open.

The rules against damaged files are those of EMB0001/D5, with limits that fit the sizes of this model.

In memory the matrices stay in 16 bits too. They are widened inside the product, a few at a time, and give the same bits
as matrices in 32 bits. Wide matrices alone would take 547 MB, more than D5 allows.

Violated when: a value of the file differs from the published one, or a whole matrix lies in memory in 32 bits.

### D5: What a short question may cost

A text of 12 pieces, its prefix and both marks included, from the text to the vector. The model is open, and nothing is
taken from a cache. The published prefix for a search and the two marks are 9 of these pieces, so this is a question of
three short words. A usual question has 20 to 24 pieces, and its times stand beside these.

| limit                                           | where                                                                                                                                             |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| 2 ms in 95 of 100 calls                         | Apple M5 Pro, with as many cores as help                                                                                                          |
| under 10 ms in 95 of 100 calls                  | Apple M5 Pro, one thread                                                                                                                          |
| 40 ms in 95 of 100 calls                        | a processor without a matrix unit, one thread                                                                                                     |
| a third of the memory of version 0.24.0 at most | Apple M5 Pro, highest use of a fresh process with the same text. For 0.24.0 that is `lattice-model-embeddinggemma2` without the service around it |

One and the same build meets all four, with the vectors of D3. If one is missed, the number is written here, and the
crate is not called finished.

Weights in 8 bits or a smaller encoder for questions can be faster. They give other vectors. Each of them would be a
decision of its own, with a name of its own for the vector space and with the questions of appendix 01 as its first
test.

The first limit needs several cores for one text. The crate starts no thread for it, as in EMB0001/D7. It offers a
second form of the strict call. That form divides the work of one text into parts and gives them to the application,
which runs them on threads of its own and says how many it has. The plain form runs on the calling thread alone, and the
two limits for one thread are limits of the plain form. Both forms give the same bits.

Violated when: one limit is missed in a version that is published as finished, or a limit is met by a variant with other
vectors.

### D6: 512 numbers, and no choice

The encoder returns 512 numbers for each text, the first 512 of the model's 768. It takes the mean over all pieces
first, then the first 512 numbers of it, and only then brings the vector to length one. `means` returns the vector
before that last step, for an application that does it itself. `embed` returns it after. Both state one name for the
space.

In the 100 crossing questions 512 numbers found 96 and all 768 found 97. 256 found 94, one more loss than the rule
allowed.

Violated when: a vector has another size, or it is brought to length one twice.

### D7: At most 2,048 pieces, and nothing is cut

The encoder accepts at most 2,048 pieces, counted with the prefix and both marks. It never cuts a text. An application divides the text.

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

The model card allows 8,192. The products of the four other layers grow with the square of the length, so a text that
long takes far more than four times as long as one of 2,048 pieces, and it gives one vector for some ten pages.

Violated when: a vector comes from a part of a text, a text of 190,278 bytes or fewer is refused for its byte length,
a longer one reaches tokenization, a length error omits its byte length or piece count as applicable, or a converted file
holds a spelling longer than 93 bytes.

### D8: Only the strict entry point

multilingual-e5-small has two entry points, because the older one cuts long texts. This crate has the strict one alone:
a pin for the file, a role for each text, an error in place of a vector that is not right, and a check whether to stop
before each layer. The words before a text are the ones the model card gives for a search, with `title: none` for a
passage. That is how appendix 01 was measured.

Violated when: a text is encoded without a role, or a request to stop waits for more than one layer.

### D9: Published with its license and after a comparison

The crate is published when the comparison of D2 has run, and 2,048 texts have met the limit of D3. They go from a word
of one piece to a text that reaches 2,048 pieces with prefix and marks. They are in both roles, in English, Chinese and
other languages, and among them are program code and texts of rare characters.

Its README names the license of the weights, Apache 2.0, and the Gemma Prohibited Use Policy, which the model card asks
a deployment to follow. The crate holds no weights.

Violated when: a version is published without the comparison, or the README does not name both.

## Alternatives

- **One crate for both models.** An application that wants one model would take the source of both.
- **`lattice-model-embeddinggemma2` without its packages.** The instruction allows none, and that crate also reads the
  published files and runs pictures.
- **Matrices in 32 bits in memory.** The product is simpler. They take twice the memory, and a short question reads
  twice as much.
- **8,192 pieces.** See D7.
- **256 numbers.** Half the store. Lost one question more than the rule allowed, so a second set of questions could
  decide otherwise.

## Consequences

- A store of multilingual-e5-small vectors has to be encoded again. [EMB0007](../0007-moving-to-another-model/ADR.md)
  says how that is done while it is in use.
- An application ships a file of about 550 MB in place of 247 MB.
- A reader of this crate reads `lattice-encoder` too. Together they are meant to be about as long as the encoder is
  today.
- On a processor without a matrix unit, a passage of 512 pieces takes more than a second on one thread. This is an
  estimate from the number of products.

## Evidence

- D3 tests `crates/encoder/src/tests.rs::bf16::verify_edges`, `verify_pairs` and `verify_direct`
- D3 appendix 02
- D6 appendix 01

## Open

- D3: the comparison of 2,048 texts with the reference.
- D5: all four limits. The first thing that is built is a test of a short question with made-up weights of the real
  shapes. If it misses 40 ms on a processor without a matrix unit, this record changes before the rest is built.
- D5: whether the graphics processor helps with the first limit, and whether a crate without packages can use it.
- D5: a question beside a long passage on a second thread.
- D2 and D9: both comparisons.
- D6: what a similarity between two vectors of this space says to a reader. Lattice itself brings the scores of all
  embedding models to one range, and EMB0008 will decide how. This model is not offered to khive OS before its score is
  decided.

## References

| No. | File                                                                                | Kind     | What it is                                       |
| --- | ----------------------------------------------------------------------------------- | -------- | ------------------------------------------------ |
| 01  | [01-questions-in-another-language.md](appendix/01-questions-in-another-language.md) | evidence | 100 facts asked in two languages, for two models |

- EmbeddingGemma 2: <https://huggingface.co/google/embeddinggemma-2>
- Gemma Prohibited Use Policy: <https://ai.google.dev/gemma/prohibited_use_policy>
