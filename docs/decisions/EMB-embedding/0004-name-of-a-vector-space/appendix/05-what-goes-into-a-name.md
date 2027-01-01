---
adr: EMB0004
appendix: 05
kind: specification
date: 2026-12-31
---

# What goes into a name

The code writes these fields, and this page lists them so that another program can write them too. The bytes are
in [appendix 04](04-the-bytes-of-a-name.md), and a `number` here is one without a sign there. A change of this page and
of the code go together.

## Who gives a name

| vectors from                                                              | family                                            | output revision                  | kinds            | when                                |
| ------------------------------------------------------------------------- | ------------------------------------------------- | -------------------------------- | ---------------- | ----------------------------------- |
| native service, `bge-small-en-v1.5`                                       | `bge-small-native-v1`                             | `bert-native-output-v3`          | `Full`, `Header` | at each load                        |
| native service, `bge-base-en-v1.5`                                        | `bge-base-native-v1`                              | `bert-native-output-v3`          | `Full`           | at each load                        |
| native service, `bge-large-en-v1.5`                                       | `bge-large-native-v1`                             | `bert-native-output-v3`          | `Full`           | at each load                        |
| native service, `multilingual-e5-small`                                   | `multilingual-e5-small-native-v1`                 | `bert-native-output-v3`          | `Full`           | at each load                        |
| native service, `multilingual-e5-base`                                    | `multilingual-e5-base-native-v2`                  | `bert-native-output-v3`          | `Full`           | at each load                        |
| native service, `all-minilm-l6-v2`                                        | `all-minilm-l6-v2-native-v2`                      | `bert-native-output-v3`          | `Full`           | at each load                        |
| native service, `paraphrase-multilingual-minilm-l12-v2`                   | `paraphrase-multilingual-minilm-l12-v2-native-v2` | `bert-native-output-v3`          | `Full`           | at each load                        |
| native service, both sizes of Qwen3-Embedding                             | `qwen3-native-text-v1`                            | `qwen3-native-text-v1`           | `Full`           | at each load                        |
| native service, text in `embeddinggemma-2`                                | `embeddinggemma2-native-text-v2`                  | `embeddinggemma2-native-text-v2` | `Full`           | at each load                        |
| a BERT model in a browser                                                 | `bert-bytes-generic-v1`                           | `bert-native-output-v3`          | `Full`           | with `LatticeEmbedder.withIdentity` |
| `lattice_serve`, a BERT model from a directory                            | `bert-directory-generic-v1`                       | `bert-native-output-v3`          | `Full`           | with `load_identified`              |
| Qwen3.5 with text or an image, pooled                                     | `qwen35-vlm-f16`                                  | `qwen35-pooled-v1`               | `Full`           | with `from_directory_identified`    |
| an image in `embeddinggemma-2`, a model on the network, a foreign service | none                                              | none                             | none             | always `Unavailable`                |

The three ways to a BERT model have three families, and their names never match, not even for the same files. The native
service knows which model it runs and which words belong before a question. The other two take any BERT model and put
nothing before a text.

## The files

| family                     | configuration (0)                                         | tokenizer (1)                                                      | weights (2), list (3)                                                                       |
| -------------------------- | --------------------------------------------------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------- |
| BERT, native and directory | `config.json`                                             | each read as `read.<n>/<file>`, counted from 0, repeated reads too | `model.safetensors`                                                                         |
| BERT in a browser          | `config.json`                                             | `read.0/tokenizer.json`                                            | `model.safetensors`                                                                         |
| Qwen3-Embedding            | `config.json`, and `inference_config.json` if it was read | each read as `<n>:<file>`                                          | `model.safetensors`, or the list and `shard.<0000>`, counted in the order of the file names |
| EmbeddingGemma 2           | `config.json`                                             | `tokenizer.json`                                                   | `model.safetensors`                                                                         |
| Qwen3.5                    | `config.json`                                             | `tokenizer.json`                                                   | `model.safetensors`, or the list and the one file that it names                             |

## BERT

A key in braces stands for one key for each name in it.

| key                                                                                                                               | type   | value                                                                                                                               |
| --------------------------------------------------------------------------------------------------------------------------------- | ------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| `config.{vocab_size,hidden_size,num_hidden_layers,num_attention_heads,intermediate_size,max_position_embeddings,type_vocab_size}` | number | the configuration of the model that was built                                                                                       |
| `config.position_offset`                                                                                                          | number | written only if it is not 0                                                                                                         |
| `config.layer_norm_eps`                                                                                                           | `f32`  | the value in use                                                                                                                    |
| `input.max_tokens`                                                                                                                | number | the smaller of the limit of the tokenizer and the places of the model                                                               |
| `input.truncation_side`                                                                                                           | string | `right`                                                                                                                             |
| `input.program`                                                                                                                   | string | `single-sequence-special-tokens-v1`                                                                                                 |
| `output.dimension`                                                                                                                | number | the length of the vector                                                                                                            |
| `pooling`                                                                                                                         | string | `mean` or `cls`, whichever is in use                                                                                                |
| `normalization`                                                                                                                   | string | `l2` or `l2-ordered-f64-v1`                                                                                                         |
| `tokenizer.format`                                                                                                                | string | `wordpiece-json`, `bpe-json`, `sentencepiece-json`, `wordpiece-vocab-txt`, `bpe-vocab-json`, `bpe-vocab-txt`, `sentencepiece-model` |
| `tokenizer.program`                                                                                                               | string | `lattice-tokenizer-v2`                                                                                                              |
| `role.generic`                                                                                                                    | string | empty                                                                                                                               |
| `role.query`, `role.passage`                                                                                                      | string | native: the words before a question and before a passage. The other two: empty                                                      |
| `role.compatibility`                                                                                                              | string | native: `paired-query-passage;generic-unprefixed;text-only`. The other two: `generic-unprefixed;text-only`                          |
| `precision`, `adapter`, `vision`                                                                                                  | string | `f32`, `none`, `unsupported`                                                                                                        |

The settings of the tokenizer follow, see below. In the directory family the name of the directory can choose `mean` or
`cls` when nobody else does. The choice is in the name and the name of the directory is not.

## The settings of a tokenizer

Each key has `tokenizer.effective.` before it. BERT, Qwen3-Embedding and Qwen3.5 write them, EmbeddingGemma 2 does not.
The values are those of the loaded tokenizer after every limit was applied.

| key                                                                            | type                   | value                                                                                                                                                |
| ------------------------------------------------------------------------------ | ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `max_seq_len`, `vocab_size`                                                    | number                 | the limit in use, the length of the table of tokens                                                                                                  |
| `program`                                                                      | string                 | `wordpiece-single-v4`, `bpe-single-v3` or `sentencepiece-single-v2`                                                                                  |
| `S.present`, `S.value`                                                         | yes or no, number      | whether a special token exists, and its number if so. S is `cls,sep,pad,unk,mask` for WordPiece, else `pad,unk,bos,eos`                              |
| `T.count`, `T.i.text`, `T.i.id`                                                | number, string, number | added tokens in the order of their bytes. T is `added` for WordPiece and Unigram, `special` for BPE, and `normalized_added` for BPE if there are any |
| `max_input_chars_per_word`                                                     | number                 | WordPiece                                                                                                                                            |
| `continuing_subword_prefix`                                                    | string                 | WordPiece, written only if it is not `##`                                                                                                            |
| `add_bos`, `add_eos`                                                           | yes or no              | BPE and Unigram                                                                                                                                      |
| `ignore_merges`                                                                | yes or no              | BPE                                                                                                                                                  |
| `hash_merges`                                                                  | yes or no              | BPE, written only if a `merges.txt` lists a pair that starts with `#`                                                                                |
| `pretokenizer`, `normalizer`                                                   | string                 | BPE: `gpt4-regex`, or `regex:` and the pattern. `nfc` only if it is on                                                                               |
| `min_score`                                                                    | `f32`                  | Unigram                                                                                                                                              |
| `dummy_prefix`, `remove_extra_whitespaces`, `escape_whitespaces`               | yes or no              | Unigram                                                                                                                                              |
| `byte_fallback.count`, `byte_fallback.i.byte`, `byte_fallback.i.id`            | number                 | Unigram, in the order of the bytes                                                                                                                   |
| `normalizer.kind`, `normalizer.i.kind`                                         | string                 | Unigram with a normalizer: `precompiled-sequence-v1`, and for each step `precompiled`, `replace-string` or `replace-regex`                           |
| `normalizer.i.charsmap_sha256`, `normalizer.i.pattern`, `normalizer.i.content` | string                 | Unigram: the digest of the table, or the pattern and what replaces it                                                                                |

`hash_merges` exists because pairs that start with `#` were once skipped as comments. Only models with such a pair get
other tokens now, so only they get another name. Version 4 in `bpe-single` would have given every BPE model a new one.

## Qwen3-Embedding

| key                              | type   | value                                                                     |
| -------------------------------- | ------ | ------------------------------------------------------------------------- |
| `output.dimension`               | number | the length of the vector after it was cut                                 |
| `input.tokenizer_limit`          | number | the limit of the tokenizer in use                                         |
| `input.rope_capacity`            | number | the places for which the table of rotations was made                      |
| `input.eos_token_id`             | number | the end mark in use                                                       |
| `pooling`                        | string | `last-token`                                                              |
| `normalization`                  | string | `l2-after-prefix-dimension` or `l2-ordered-f64-v1-after-prefix-dimension` |
| `input.program`                  | string | `qwen-tokenizer-then-ensure-eos-v1`                                       |
| `tokenizer.format`               | string | the format that was read                                                  |
| `role.generic`                   | string | empty                                                                     |
| `role.query`, `role.passage`     | string | the words before a question and before a passage                          |
| `role.compatibility`             | string | `paired-query-passage;generic-unprefixed;text-only`                       |
| `precision`, `adapter`, `vision` | string | `f32`, `none`, `unsupported`                                              |

A request for a name computes each vector and reads none of the saved ones, because those were saved without a name.

## EmbeddingGemma 2

| key                                        | type   | value                                                                     |
| ------------------------------------------ | ------ | ------------------------------------------------------------------------- |
| `output.dimension`                         | number | the length of the vector after it was cut                                 |
| `input.max_tokens`                         | number | the limit in use                                                          |
| `input.bos_token_id`, `input.eos_token_id` | number | the marks at the start and the end                                        |
| `pooling`                                  | string | `mean-all-tokens`                                                         |
| `normalization`                            | string | `l2-after-prefix-dimension` or `l2-ordered-f64-v1-after-prefix-dimension` |
| `input.truncation_side`                    | string | `right-preserve-bos-eos`                                                  |
| `input.program`                            | string | `gemma-bpe-text-bos-eos-v2`                                               |
| `role.generic`                             | string | empty                                                                     |
| `role.query`, `role.passage`               | string | the words before a question and before a passage                          |
| `role.compatibility`                       | string | `paired-query-passage;generic-unprefixed;text-only`                       |
| `precision`, `adapter`, `vision`           | string | `f32`, `none`, `unsupported`                                              |

## Qwen3.5, pooled

A text and an image have different names. The words of a request, the image and its size are not in the name.

| key                     | type   | value                                                                                               |
| ----------------------- | ------ | --------------------------------------------------------------------------------------------------- |
| `input.modality`        | string | `text` or `image`                                                                                   |
| `input.max_tokens`      | number | the smaller of the places of the model and 8,192                                                    |
| `input.truncation_side` | string | `none`                                                                                              |
| `input.overflow`        | string | `reject-before-truncation`                                                                          |
| `input.program`         | string | `bare-bpe-v1` for a text, `start-image-pads-end-then-bpe-v1` for an image                           |
| `role.generic`          | string | empty                                                                                               |
| `role.compatibility`    | string | `generic-only-separate-modalities-v1`                                                               |
| `tokenizer.format`      | string | `bpe`                                                                                               |
| `tokenizer.program`     | string | `lattice-tokenizer-v2`                                                                              |
| `pooling`               | string | `last-token` if it was chosen, else `mean-all-tokens` for a text and `mean-image-pads` for an image |
| `normalization`         | string | `l2-f32-positive-finite-v1`                                                                         |
| `output.dimension`      | number | the width of the decoder, never cut                                                                 |
| `precision`             | string | `f16-decoder-f32-output`                                                                            |
| `adapter`               | string | `none`                                                                                              |

A request whose own words contain the token that stands for an image is refused, so the mean of an image covers the
places of the image and nothing else. For an image these keys come too, each with `vision.` before it:

| key                                                                      | type   | value                                               |
| ------------------------------------------------------------------------ | ------ | --------------------------------------------------- |
| `image_token_id`, `vision_start_token_id`, `vision_end_token_id`         | number | the tokens of the model                             |
| `patch_size`, `spatial_merge_size`, `temporal_patch_size`, `in_channels` | number | the configuration                                   |
| `weights`                                                                | string | `f32`                                               |
| `pixels`                                                                 | string | `rgb8-no-resize-aligned-v1`                         |
| `layout`                                                                 | string | `single-frame-merge-block-row-major-cthw-repeat-v1` |
| `divisor`, `mean`, `std`                                                 | `f32`  | 255.0, 0.5 and 0.5, the same for each color         |
