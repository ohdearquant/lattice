---
id: EMB0003
title: The supported models and their settings
status: accepted
date: 2026-12-31
accepted: 2026-05-13
depends_on: [EMB0002]
amends: []
supersedes: []
amended_by: []
superseded_by: []
was: [ADR-016]
---

# EMB0003: The supported models and their settings

## Instruction

Let an application choose an embedding model by its name alone. Everything else that the model needs comes with the
name. The aim is the vector that the published model gives. D2 says how close each model has to come, and Open names the
models and inputs for which that is not shown yet.

This record was changed on 2027-01-02. Each decision now says where it comes from. What changed:

- D3: one of the two token limits is ours, not both. The limit of EmbeddingGemma 2 is the one of its model card, and what
  a text of that length costs was measured.
- D5: it says which lengths the makers of each model name, and how the service differs from the encoder of EMB0009.

## Context

A file of weights is half of an embedding model. The other half is a handful of settings: which numbers of the last
layer become the vector, what is put before a question, where a long text is cut, how the places in a text are counted.
A wrong setting gives no error. It gives a vector of the right length that is worse, and a search that finds less.

This happened here with three families of models. Each time a comparison with the published model found it, and none of
the tests of the code alone did
([appendix 01](appendix/01-a-longer-window-than-the-reference.md), [02](appendix/02-where-the-places-start.md), [03](appendix/03-the-end-mark-of-qwen.md)).
Other settings were put right by reading the published files again
([appendix 05](appendix/05-settings-put-right-by-reading.md)).

## Assumptions

| id | statement                                                                                       | where it was read                                                | fails with it |
| -- | ----------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- | ------------- |
| A1 | The published files of a model say how its makers use it.                                       | the model card and the configuration files of each model         | D2, D4        |
| A2 | A handful of texts shows a wrong setting, if one of them is longer than the limit of the model. | [appendix 01](appendix/01-a-longer-window-than-the-reference.md) | D2            |
| A3 | A limit in bytes cannot keep a text under a limit in tokens.                                    | [appendix 04](appendix/04-bytes-do-not-bound-tokens.md)          | D3            |
| A4 | The first numbers of a longer vector are a usable vector only if the model was trained for it.  | the model cards of Qwen3-Embedding and EmbeddingGemma 2          | D5            |

## Decisions

### D1: The list is closed, and a name carries all settings

`EmbeddingModel` in `crates/embed/src/model.rs` lists the models. Each setting is a function of the name, written as a
`const fn`. There is no table to fill at run time and no file to edit. Adding a model is a change of the code, and its
settings are part of that change.

| model                                   | numbers | tokens | before a question     | before a passage  | vector from     |
| --------------------------------------- | ------: | -----: | --------------------- | ----------------- | --------------- |
| `bge-small-en-v1.5` (default)           |     384 |    512 | one sentence          | nothing           | the first token |
| `bge-base-en-v1.5`                      |     768 |    512 | one sentence          | nothing           | the first token |
| `bge-large-en-v1.5`                     |   1,024 |    512 | one sentence          | nothing           | the first token |
| `multilingual-e5-small`                 |     384 |    512 | `query:`              | `passage:`        | the mean        |
| `multilingual-e5-base`                  |     768 |    512 | `query:`              | `passage:`        | the mean        |
| `all-minilm-l6-v2`                      |     384 |    256 | nothing               | nothing           | the mean        |
| `paraphrase-multilingual-minilm-l12-v2` |     384 |    128 | nothing               | nothing           | the mean        |
| `qwen3-embedding-0.6b`                  |   1,024 |  2,048 | the task and `Query:` | nothing           | the last token  |
| `qwen3-embedding-4b`                    |   2,560 |  2,048 | the task and `Query:` | nothing           | the last token  |
| `embeddinggemma-2`                      |     768 |  8,192 | the task and `query:` | title and `text:` | the mean        |
| `text-embedding-3-small`                |   1,536 |  8,191 | nothing               | nothing           | not run here    |

The last one is a model behind a service on the network. Only its name and its numbers are here, for an application that
writes that service itself. The native service refuses it.

Comes from: the instruction. Each setting that was wrong before (appendix 01, 02, 03 and 05) was one that somebody had to
know.

Violated when: an application has to know a setting of a model to use it correctly.

### D2: A setting is taken from the published files and held by a comparison

The published configuration decides, not what the other models of the family do. A fixture holds vectors that the
published model gave, and a test compares. The 32-bit models have to reach a cosine of 0.99999, and no single number may
differ by more than 0.005. For Qwen3-Embedding the cosine is 0.995.

The bar does not find everything. The BERT models name `gelu` in their configuration, and up to 0.24 they got its tanh
form. Every comparison passed. Now they get the function that they name, and a BERT model that names another one is
refused.

A new model brings its fixture. It holds a question, a passage and a text that is longer than the limit, because each of
them has hidden a wrong setting before. Not every model on the list has all three yet, see Open.

Comes from: the faults of appendix 01, 02 and 03, which only a comparison with the published model found. The three
numbers of the bar are a choice of this record, and the test holds them.

Violated when: a model is added without a comparison, or the bar of a comparison is lowered to let one pass.

### D3: A text is cut where the published model cuts it, and the service can say so

`max_input_tokens` is the limit that the native service applies. A longer text is cut and not refused, and the mark at
the end of a text stays. `count_tokens` and `embed_with_report` tell how many tokens a text had and how many were used.

One limit is ours and not that of the makers. Qwen3-Embedding stops at 2,048 tokens, because beyond it nobody has
measured the memory and the time. EmbeddingGemma 2 stops at the 8,192 of its model card. The published program does not
enforce them.

On the twelve threads of an Apple M6 with 16 GB, EmbeddingGemma 2 takes 4.0 ms for 12 tokens, 0.65 s for 2,048, 1.7 s for
4,096 and 4.4 to 4.7 s for 8,192, each text alone. The program used at most 316, 363, 422 and 537 MB. So the time grows
faster than the length and more slowly than its square, and the memory grows with the length.

Comes from: the cut is that of the published programs, and appendix 01 shows what a longer one does. The report comes from
appendix 04 and 05: texts were cut and nobody was told. The 2,048 is a choice of this record.

Violated when: the number in the table and the number of tokens that are used differ, or a text is cut and the report
says it was not.

### D4: A question and a passage say which they are

An application calls `embed_query` or `embed_passage`, and the service puts the words before the text that the makers
prescribe for it. `embed` puts nothing. A model that makes no difference gets the plain text in all three.

The words before a question and the task in them are fixed for a model. An application that wants another task writes it
into its text and calls `embed`.

Comes from: the model cards (A1). Three BGE models got no instruction and two E5 models no `passage:` until somebody read
the cards (appendix 05).

Violated when: a model with an instruction gets a question without it through `embed_query`.

### D5: A shorter vector only from a model that was trained for it

`ModelConfig` takes a number of dimensions for both sizes of Qwen3-Embedding and for EmbeddingGemma 2, from 32 up to the
full length. The vector is cut and then brought to length one again. For any other model, and for a number outside that
range, `ModelConfig::try_new` returns an error.

The makers of Qwen3-Embedding name every length from 32 up. The makers of EmbeddingGemma 2 name 128, 256, 512 and 768.
From 32 up to the full length the service takes every other number too and promises nothing about its quality. A number
below 32 or above the full length is the error named above. The encoder without packages offers the four named lengths
alone, and 512 unless it is asked for another (EMB0009/D6). In both the name of the vector space holds the length, so an
application can tell vectors of two lengths apart.

Comes from: the model cards (A4) for the lengths. The 512 of the encoder and the length in the name are a decision of the
maintainers and no measurement. That an error comes before the first text is a choice of this record, and the tests hold
it.

Violated when: a shorter vector comes from another model, or a request for one fails only when a text arrives.

### D6: One name is written, several are read

A model prints one name, the one in the table of D1. Reading takes shorter ones too, such as `e5-small`, and the name at
the place where the model is published. In a file of settings the form is `bge_small_en_v15`, and older files with
`BgeSmallEnV15` can still be read. Only the printed name and the form of the settings file are for keeping.

The list may grow in any release, so a `match` outside the crate needs an arm for the rest.

Comes from: names that are in the settings files of applications already. The tests hold them.

Violated when: a name that was written once cannot be read any more, or the printed name of a model changes.

### D7: Where the files are looked for

The BERT models are found by name in the model directory. When their files are missing, a build with the feature
`download` fetches them at a fixed revision, unless `LATTICE_OFFLINE` is set. Qwen3-Embedding and EmbeddingGemma 2 are
never downloaded by the service. A missing one gives an error with the command that fetches it.

`LATTICE_MODEL_CACHE` moves the model directory. `LATTICE_QWEN_MODEL_DIR` and `LATTICE_EMBEDDINGGEMMA2_MODEL_DIR` name
the directory of one model. An application that knows its directory calls `with_model_directory`, which goes before all
of them.

Comes from: a choice of this record. The files of Qwen3-Embedding and EmbeddingGemma 2 have 1.2 to 8 GB, and a program that embeds one
sentence should not fetch them unasked.

Violated when: a request downloads several gigabytes that nobody asked for, or a directory that the caller named is not
the one that is read.

## Alternatives

- **A table that is filled at run time, or a file that describes a model.** A user could add a model without a new
  build. Nobody would have compared it with the published one, and D2 is what this record is for.
- **One type for each model.** Eleven types with the same methods, and an application could not read the choice from a
  file of settings.
- **Refuse a text that is too long.** The published programs cut it. An application that wants to refuse has the count.
- **Use all 512 places of a small model although its makers use fewer.** It was so until the comparison with a long text
  ([appendix 01](appendix/01-a-longer-window-than-the-reference.md)).
- **Guess the settings from the files of the weights.** The files do not say how the places are counted or what goes
  before a question ([appendix 02](appendix/02-where-the-places-start.md)).

## Consequences

- A corrected setting changes vectors. Then the version of the cache key and the name of the vector space change with
  it, and an application has to compute its stored vectors again.
- An application that cuts long texts into pieces asks `count_tokens`. A rule by bytes is not enough.
- Another model of a known kind is a small change of the code and a fixture. A model of a new kind is a crate of its
  own.

## Evidence

Paths are relative to `crates/embed`, other crates are named.

- D1 test `src/model/tests.rs::all_lists_each_variant_once`
- D1 test `src/model/tests.rs::default_bert_pooling_for_model_name_matches_embedding_model_bert_pooling_table`
- D1 test `src/model/tests.rs::test_embeddinggemma2_registry_entry`
- D2 test `tests/embed_parity_vs_hf.rs`, one test for each model that has a fixture
- D2 test `tests/embed_parity_vs_hf.rs::parity_observation_rejects_nonfinite_values_and_keeps_aggregate_invalid`
- D2 test `crates/arch/src/bert_config/tests.rs::roberta_family_numbers_positions_after_the_padding_row`
- D2 test `crates/arch/src/bert_config/tests.rs::hidden_activation_must_match_the_gelu_kernel`
- D2 test `crates/models/bert/tests/encoder_file.rs::real_encoder_matches_published`
- D2 appendix 01, 02, 03 and 05
- D3 test `tests/token_report.rs::bert_family_counts_are_exact_at_the_limit`
- D3 test `tests/token_report.rs::qwen3_counts_are_exact_at_the_limit`
- D3 test `tests/token_report.rs::embeddinggemma2_counts_are_exact_at_the_limit`
- D3 test `src/model/tests.rs::test_qwen3_max_input_tokens_matches_loaded_tokenizer_limit`
- D3 appendix 01 and 04
- D4 test `src/service/tests.rs::test_e5_query_instruction`
- D4 test `src/service/tests.rs::test_bge_query_instruction`
- D4 test `tests/token_report.rs::bert_family_role_instruction_is_counted`
- D5 test `src/model/tests.rs::test_model_config_validation_non_mrl_model`
- D5 test `src/model/tests.rs::test_model_config_validation_below_min`
- D5 test `src/model/tests.rs::test_model_config_validation_above_native`
- D6 test `src/model/tests.rs::test_from_str_display_names`
- D6 test `src/model/tests.rs::from_str_error_lists_every_variant_name`
- D7 test `src/service/native.rs::snapshot_paths_prefer_explicit_directories_over_the_cache`

## Open

- D2: `bge-base-en-v1.5`, `bge-large-en-v1.5` and `qwen3-embedding-4b` have no fixture. Issue 4120.
- D2: only EmbeddingGemma 2 has a question in its fixture. E5 has passages, and BGE and Qwen3-Embedding have plain
  texts. Issue 4120.
- D4: the instruction of Qwen3-Embedding ends with a space that the published one does not have. What it does to a
  search was not measured. Issue 4117.
- D5: the time and the quality of shorter vectors are not in this repository. Issue 4127.

## References

| No. | File                                                                                          | Kind     | What it is                                                          |
| --- | --------------------------------------------------------------------------------------------- | -------- | ------------------------------------------------------------------- |
| 01  | [01-a-longer-window-than-the-reference.md](appendix/01-a-longer-window-than-the-reference.md) | evidence | A multilingual model that read four times as far as it was made for |
| 02  | [02-where-the-places-start.md](appendix/02-where-the-places-start.md)                         | evidence | E5-base with every place shifted by two                             |
| 03  | [03-the-end-mark-of-qwen.md](appendix/03-the-end-mark-of-qwen.md)                             | evidence | Two faults in the tokens of Qwen3-Embedding, and a wrong guess      |
| 04  | [04-bytes-do-not-bound-tokens.md](appendix/04-bytes-do-not-bound-tokens.md)                   | evidence | Tokens of 14 texts of 32,768 bytes each                             |
| 05  | [05-settings-put-right-by-reading.md](appendix/05-settings-put-right-by-reading.md)           | evidence | Settings that nobody measured before they were corrected            |
