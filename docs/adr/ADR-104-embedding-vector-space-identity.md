> file an issue for a lightweight vector-space identity later (content hash of weights+tokenizer+config)
>
> — the maintainer, [issue #2343](https://github.com/ohdearquant/lattice/issues/2343)

# ADR-104: Embedding Vector-Space Identity

**Status**: Accepted (2026-12-12)
**Date**: 2026-10-27
**Crates**: lattice-embed, lattice-arch, lattice-weights, lattice-serve
**Depends on**: ADR-003, ADR-005, ADR-014, ADR-015, ADR-016, ADR-017, ADR-103

## Context

Persisted embeddings need an identity that distinguishes the inputs and effective output policy
that produced them. A model name and dimension do not identify the consumed checkpoint,
tokenizer, configuration, pooling, normalization, truncation or role transformations.

`ModelProvenance` deliberately identifies a timestamped load event through lightweight metadata.
`EmbeddingKey` records model, revision, dimensions, metric, dtype and normalization. Their
existing APIs and serialization remain unchanged; neither value becomes a vector-space identity
by receiving a new label.

This decision defines the identity contract for embedding producers and transports. Adoption
is staged. Acceptance covers the contract, including the generic service and nested cache
rules below. Each producer still needs evidence for its load boundary, resolved options and
returned vectors. The decision introduces no sealed preparation, attestation or resource-budget
lifecycle.

## Decision

### D1: known equality describes a declared recipe and effective policy

Equal known IDs mean the same declared recipe and effective producer policy. They do not prove
semantic or numerical equivalence, vector quality, correct execution, or protection against
hostile or concurrent external mutation. Strict consumers refuse to mix unequal identities or
an Unavailable identity with any other result.

Unavailable is a separate availability state outside the known-ID namespace. Two Unavailable
results never establish a known match. A persisted `unknown` string, shared sentinel, model alias,
dimension, revision label or load timestamp cannot substitute for missing evidence.

Query and document transformations form one paired policy under one ID. Changing either
transformation changes that shared policy. Generic transformation and image/text compatibility
require an explicit family disposition; Generic cannot silently inherit a registry prefix.

### D2: Full is the default; Header requires explicit opt-in

| Mode                                | Declared inputs                                                                                                                                                                               | Limitation                                                                                                                                                                                   |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Full, DEFAULT, wire tag 1           | Exact consumed config and tokenizer-file bytes; consumed safetensors headers and whole-file sizes; complete consumed weight-file content digests; output revision and effective output policy | Detects content changes represented by the load-bound recipe. It does not attest execution or external mutation safety.                                                                      |
| Header, explicit opt-in, wire tag 0 | The same recipe and policy, except weight identity uses consumed safetensors headers and whole-file sizes without weight-data content digests                                                 | **Header-preserving weight-value edits are UNDETECTED. Equal Header IDs do not establish equal weight contents.** Public API and transport metadata descriptions must state this blind spot. |

Wire tag 0 does not select the default. Full and Header occupy distinct namespaces and never
compare equal, even if their digest bytes happen to coincide. There is no automatic cross-mode
compatibility or equality.

The stable forms are:

```text
lattice-embedding-space:v1:full:sha256:<64 lowercase hex digits>
lattice-embedding-space:v1:header:sha256:<64 lowercase hex digits>
```

Only known IDs have these forms. Parsing consumes exactly the supported namespace, version,
mode, algorithm and 64 lowercase hexadecimal digits, with no trailing bytes. Unsupported or
malformed values are not known IDs. Wire version, identity mode and Lattice output revision are
separate fields.

### D3: bind consumed inputs and returned vectors to the same load

The successful open/parse/load path captures the consumed-artifact report and retains it with
the loaded model. A later directory rescan, manifest opened for another load or free-form model
label cannot identify that model. A manifest may cache a recipe calculation only after its input
coverage and binding to that load are established.

Reports cover exact consumed config and tokenizer bytes and every consumed safetensors file.
The safetensors length prefix and complete consumed header span have explicit framing, including
tensor names, dtypes, shapes and offsets. Raw-header coverage deliberately permits conservative
invalidation from header reformatting. Full additionally covers complete consumed weight-file
contents. Missing config/tokenizer origins, unproven preloaded objects and opaque remote
producers yield Unavailable. A format outside the specified safetensors recipe remains an OPEN
producer gap; it cannot omit weight inputs and claim a known ID.

New identified results bind the vector batch and identity to one load/policy snapshot. A later
getter cannot label an older cached or concurrently produced vector. Native lazy initialization
binds the report and identity to the same successful `OnceLock` result and snapshots relevant
environment settings once. Load failures cannot produce a known identity for an unloaded model.

A cache entry binds the vector and the identity established when it was computed. Read,
replace, evict and clear them together in the existing cache. An ordinary insertion with no
evidence is Unavailable. A later lookup of the producer's current identity can invalidate an
old binding but can never supply a missing one. Persistent caches need an identity-bound
report/key/version or identified-path invalidation or bypass.

Every cache wrapper forwards the effective model configuration and role through nesting.
A disabled cache forwards the identified operation directly. For partial hits, request only
the misses and restore the caller's row order. A full hit needs no new embedding. A nonempty
batch is known only when every returned row carries the same known ID and that binding is
still valid for the selected producer and policy. Mixed, stale, unproven or missing evidence
makes the batch Unavailable. Never attach a miss's identity to older hits. Preserve ordinary
lookup behavior, validation, failure propagation and the vector count check before insertion.

### D4: one tagged, length-framed v1 codec

The ID digest is SHA-256 of this single canonical stream, in order:

1. Domain bytes `LATTICE_EMBED_SPACE` followed by one NUL byte.
2. Wire version: u16 little-endian, value 1.
3. Mode: u8, value 0 for Header or 1 for Full; default selection is Full.
4. Framed output-revision UTF-8 string.
5. Framed producer-family UTF-8 string.
6. Artifact sequence.
7. Effective-policy sequence.

Strings and byte strings use a u32 little-endian byte length followed by the bytes. Sequence
counts use u32 little-endian. Reject lengths and counts that do not fit. Names are case-sensitive
UTF-8 bytes; Debug output, host-locale text, package version and incidental serializer order are
not canonical encodings.

Artifacts sort lexicographically by `(role, logical_identifier)` and reject duplicate pairs.
Role tags are config 0, tokenizer 1, safetensors 2, and safetensors index 3. Each artifact record contains, in order:

1. Role as u8.
2. Framed logical identifier.
3. Whole-file size as u64 little-endian.
4. A 32-byte SHA-256 recipe digest.

For config, tokenizer, and safetensors index records, the recipe digest covers the exact consumed
bytes. The index uses the stable logical identifier `model.safetensors.index.json`; its record
is required for a sharded Known ID, together with a Full record for every consumed shard. The
index must name every consumed tensor. No sharded Known ID was emitted before this addition,
so the new tag reverses no existing sharded ID. For safetensors, the recipe digest is over u64 little-endian consumed header length followed by the
exact consumed header bytes. Header has no weight-data digest; Full additionally appends a
32-byte digest over the complete consumed safetensors file to that recipe input. This preserves
raw-header coverage independently of parser object ordering. Logical identifiers describe stable
artifact roles rather than directory enumeration order or ambient paths.

Effective-policy entries sort lexicographically by unframed UTF-8 key bytes and reject duplicate
keys. Each entry encodes a framed key followed by one typed value:

| Value            | Tag | Payload                            |
| ---------------- | --- | ---------------------------------- |
| Boolean          | 0   | One byte, 0 or 1                   |
| Unsigned integer | 1   | u64 little-endian                  |
| Signed integer   | 2   | Two's-complement i64 little-endian |
| UTF-8 string     | 3   | Framed UTF-8 bytes                 |
| Opaque bytes     | 4   | Framed bytes                       |
| f32              | 5   | Little-endian IEEE bits            |
| f64              | 6   | Little-endian IEEE bits            |

Reject nonfinite policy values. Preserve finite signed-zero and other bit distinctions
conservatively unless the family resolver has already canonicalized them. Lists and compound
policies flatten into named indexed keys under an explicit family schema. Actual input text and
image content are not space-policy fields.

### D5: hash resolved output policy

The family schema must account for pooling, normalization, actual maximum length and truncation
side, final materialized or truncated dimension, Generic and paired Query/Passage transformations,
relevant special-token and input-program settings, and applicable vision, preprocessing,
precision and adapter selectors. Execution backend is result metadata, never an input to the ID;
a producer reports the actual backend per vector when known. Each family's inclusion and exclusion decisions remain
OPEN until its actual producer contract supplies a complete field table. This list and the
generic codec do not prove field completeness.

Hash effective values after defaults, overrides, caps and fallbacks resolve. Unsupported or
ignored request fields do not enter the recipe merely because they were requested. In
particular, BERT serving pooling may derive from a directory basename before a mean/cls override;
record the resolved pooling, rather than the locator. EmbeddingGemma2 configured output dimensions
must resolve to the actual materialized dimension. Per-call output policy changes require the ID
for that output, rather than a fixed service-wide ID.

Maintain an explicit Lattice output-revision token for output-affecting changes not already
distinguished by the recipe. Every such change needs a bump/no-bump disposition. Changing the
token changes known IDs; descriptor tests alone cannot ensure future changes update it.

#### Qwen3.5 pooled embeddings (E5 and E9)

The shared loader in `lattice_model_qwen35::vision::pooled_embed` owns the
decoder, vision weights, resolved BPE and load report. Only
`from_directory_identified` requests Full evidence. Ordinary loads and
caller-supplied components give Unavailable. Neither path adds a Header
mode. The new family is `qwen35-vlm-f16` with output revision
`qwen35-pooled-v1`. Existing revisions stay unchanged.

Record `config.json` (0) and `tokenizer.json` (1) from their parsers' exact
input bytes. The loader reads both sets of tensors from the same open
file (2), named `model.safetensors` or the sole index-declared shard name.
An authoritative `model.safetensors.index.json` (3) contributes the bytes
actually parsed, with exact tensor inventory required. All four roles
follow D4. A missing required file or contradictory index fails the load.

These are the complete D5 fields. Tags use D4. Comma-separated keys
expand to separate entries in the stated order.

| Key                     | Tag | Effective value                                                                                                                                                                                                              |
| ----------------------- | --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `input.modality`        | 3   | `text` or `image`                                                                                                                                                                                                            |
| `input.max_tokens`      | 1   | Smaller of the model position limit and 8192                                                                                                                                                                                 |
| `input.truncation_side` | 3   | `none`                                                                                                                                                                                                                       |
| `input.overflow`        | 3   | `reject-before-truncation`                                                                                                                                                                                                   |
| `input.program`         | 3   | `bare-bpe-v1` for text, `start-image-pads-end-then-bpe-v1` for an image                                                                                                                                                      |
| `role.generic`          | 3   | Empty string                                                                                                                                                                                                                 |
| `role.compatibility`    | 3   | `generic-only-separate-modalities-v1`                                                                                                                                                                                        |
| `tokenizer.format`      | 3   | `bpe`                                                                                                                                                                                                                        |
| `tokenizer.program`     | 3   | `lattice-tokenizer-v2`                                                                                                                                                                                                       |
| `pooling`               | 3   | `last-token` when selected, otherwise `mean-all-tokens` for text or `mean-image-pads` for images. A prompt that tokenizes to `image_token_id` is refused before pooling, so the image mean covers exactly the scaffold pads. |
| `normalization`         | 3   | `l2-f32-positive-finite-v1`                                                                                                                                                                                                  |
| `output.dimension`      | 1   | Decoder hidden width without truncation                                                                                                                                                                                      |
| `precision`             | 3   | `f16-decoder-f32-output`                                                                                                                                                                                                     |
| `adapter`               | 3   | `none`                                                                                                                                                                                                                       |

Prefix each BPE suffix below with `tokenizer.effective.`. Use the actual
`Tokenizer::embedding_settings` after the loader has raised the cap.
`k` ranges over `pad`, `unk`, `bos`, `eos`. Group `g` is `special` and also
`normalized_added` when nonempty. Index `i` is zero-based decimal in
UTF-8 spelling order.

| Suffix                                | Tag | Effective value                                              |
| ------------------------------------- | --- | ------------------------------------------------------------ |
| `max_seq_len`, `vocab_size`           | 1   | Actual tokenizer cap after raising, ID-to-token table length |
| `program`, `pretokenizer`             | 3   | `bpe-single-v3`, resolved split description                  |
| `ignore_merges`, `add_bos`, `add_eos` | 0   | Active flags                                                 |
| `k.present`                           | 0   | Token ID present                                             |
| `k.value`                             | 1   | ID only when present                                         |
| `normalizer`                          | 3   | `nfc` only when enabled                                      |
| `hash_merges`                         | 0   | `true` only when `merges.txt` lists a pair starting with `#` |
| `g.count`                             | 1   | Group size                                                   |
| `g.i.text`                            | 3   | Token spelling                                               |
| `g.i.id`                              | 1   | Corresponding token ID                                       |

`hash_merges` separates tokenizers whose `merges.txt` pairs starting with `#` were once
skipped as comments. `program` stays `bpe-single-v3`: a new version would change the ID of
every BPE model, while only the models with such a pair produce different token IDs.
This loader reads `tokenizer.json`, never `merges.txt`, so the key is always absent here.

For images only, prefix each suffix below with `vision.`.

| Suffix                                                                   | Tag | Effective value                                     |
| ------------------------------------------------------------------------ | --- | --------------------------------------------------- |
| `image_token_id`, `vision_start_token_id`, `vision_end_token_id`         | 1   | Corresponding model token IDs                       |
| `patch_size`, `spatial_merge_size`, `temporal_patch_size`, `in_channels` | 1   | Corresponding vision configuration values           |
| `weights`                                                                | 3   | `f32`                                               |
| `pixels`                                                                 | 3   | `rgb8-no-resize-aligned-v1`                         |
| `layout`                                                                 | 3   | `single-frame-merge-block-row-major-cthw-repeat-v1` |
| `divisor`, `mean`, `std`                                                 | 5   | 255.0, 0.5, 0.5, shared across channels             |

The identified calls admit the full BPE input before truncation. Images
reserve the start and end IDs and one pad per merged patch. The real BPE
prompt IDs follow the end token. There is no Query or Passage transform.
Text and image recipes are separate. Prompt bytes, image content and
dimensions, derived pad count, aliases, paths and refusal-only resource
limits are excluded. Report the actual CPU or Metal vision execution
per result, including CPU fallback. The decoder runs on CPU. Configuration
bytes bind the other architecture settings. Review the output revision
when defaults, preprocessing or arithmetic change beyond these fields.

#### CLI result identity (E6)

The `embed` command accepts `--identity` with `--json` when producing embeddings. Reject it without
`--json` or with `--download-only` before opening a model. Keep ordinary invocations, including
`--json` by itself, on their existing paths. A successful request with both flags adds just one
`space` field to the single `embed_done` event.

- A known batch carries `{"status":"known","id":"<canonical Full v1 ID>"}`. Use D2's exact
  Full form. Do not expose a Header selector. Full verification can read whole weight files.
- A successful batch without sufficient evidence carries `{"status":"unavailable"}`, with no ID.
  Only matching, verified known IDs establish a shared declared policy. Do not save or compare a
  placeholder. Omitting `space` means the producer made no assertion.

Text uses the native identified call with the same Generic role as ordinary text. This includes
the identified Qwen3 path that bypasses legacy persistent vectors. For Qwen3.5 images, use one
identified directory load and the identified CPU or Metal image call with the resolved pooling.
Preserve input order, path and prompt handling. Return a known batch only when all rows from that
load share one known Full ID. EmbeddingGemma 2 image output remains explicitly unavailable until
its own image recipe and load evidence are defined. A text ID cannot identify an image.

Do not retry, forward twice or inspect the directory after producing the vectors. Propagate a load,
encoding, count or evidence error without emitting a partial success. Keep all other result fields,
the human-readable report, the download receipt and the HTTP contract unchanged.

### D6: separate canonical encoding from loading and family policy

Use one canonical descriptor/encoder in existing `lattice-arch`, below embed and serve. Keep
generic consumed-artifact reporting/digest support in `lattice-weights`, successful-load reports
with the loaders, and effective option resolution with each producer. Storage does not own
embedding policy, and no upward dependency is introduced.

The arch codec supplies canonical bytes and known-ID formatting/parsing. Embed and serve can
apply their existing SHA-256 support. This requires no new arch hashing dependency or
transitive hashing API. Weights can use its existing digest support for consumed-artifact reports.
Resolve remaining report and export declarations at each lower load boundary.

Add an object-safe asynchronous `EmbeddingService::embed_with_identity(texts, model, role)`.
Its result carries the ordered vectors and one batch identity, either a known opaque v1 value
or explicit `Unavailable`. The default delegates once to the existing role-aware operation and
returns Unavailable on success. Preserve overrides, input validation and errors. External
implementations need no new required method. Empty results cannot establish a known match.

The unconditional types use standard-library storage and require no arch, core or inference
dependency. Reuse the canonical codec for known values. Keep the native `embed_identified`
method and its backend metadata intact. Its adapter uses the same returned vectors and
successful-load identity, without a second forward or a later directory scan. A producer
that cannot confirm a cached binding must leave it Unavailable.

Native adapters use existing optional model/compute/core/arch/tokenizer/weights edges.
Serve already reaches inference and weights and can use the version-coupled facade route once an
additive export is established. Inference reaches arch; arch reaches weights/core/grammar.
Preserve existing feature boundaries and public constructors. If the helper/export cannot fit
these existing edges, resolve that architectural question before changing manifests; do not
duplicate canonical encoders or assume a new crate or dependency.

### D7: cover the entire producer and transport population

The population includes 11 registry variants: seven BERT variants, two Qwen3 embedding variants,
EmbeddingGemma2 and one remote variant. Native service coverage alone is insufficient. The
following 13 groups require explicit dispositions:

| Group | Surface                                                                  | Required behavior                                                                                                                                                                         |
| ----- | ------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| E1    | `crates/embed/src/service/mod.rs`                                        | Object-safe identity and identified-output exposure, with Unavailable default for external implementations. Preserve ordinary methods and public structs; bind metadata to actual output. |
| E2    | `service/native.rs`, `model.rs`                                          | Same successful lazy-load snapshot for report/identity; exhaustive registry/effective-policy mapping; no name/timestamp fallback.                                                         |
| E3    | `service/cached.rs`                                                      | Forward identity and effective model configuration through nesting; preserve binding for disabled, partial-hit and all-hit output.                                                        |
| E4    | `wasm.rs`                                                                | Identify supplied bytes and effective interpretation; pooling mutation changes the relevant identity. Do not invent pathname provenance.                                                  |
| E5    | `vision.rs`                                                              | Cover directory and preloaded construction, image/text policy, prompt, pooling, preprocessing and backend disposition. Unproven preloaded provenance is Unavailable.                      |
| E6    | `bin/embed.rs`                                                           | Expose identity for text/image structured output using resolved options while preserving ordinary output.                                                                                 |
| E7    | Pooled serving trait/handles in `crates/serve/src/serving_embeddings.rs` | Propagate the same identity through this abstraction independently of the embed trait. Loader format and dimensions are insufficient.                                                     |
| E8    | Text serving trait/handles in `crates/serve/src/serving_embeddings.rs`   | Propagate the same identity through the separate text abstraction and its handles.                                                                                                        |
| E9    | `serving_provider/providers/qwen/embedding.rs`                           | Cover directory/preloaded provenance, actual context/tokenizer cap and per-call pooling/fallback policy using the shared codec.                                                           |
| E10   | Pooled HTTP in `serve/embeddings.rs`, `bin/lattice/serve.rs`             | Resolve default `mean_visual` and supported overrides first; derive identity from the service/request policy rather than echoed labels. Transport shape is in E10 and E11 below.          |
| E11   | Text HTTP in `serve/embeddings.rs`, `bin/lattice_serve/main.rs`          | Cover distinct DTO, handler and construction arms. Unsupported dimensions stay rejected; ignored user/label metadata cannot forge identity. See E10 and E11 below.                        |
| E12   | Direct family, forward and vision APIs                                   | OPEN declaration/configuration/report population. Account for all public embedding producers and any formats outside the safetensors recipe before claiming completion.                   |
| E13   | Remote and third-party producers                                         | Explicit Unavailable unless an authoritative recipe can be established. Aliases, dimensions and shared sentinels are insufficient.                                                        |

Paths abbreviated after E1 are relative to `crates/embed/src/`; serving paths after E8 are
relative to `crates/serve/src/`.

The native text service binds BERT, Qwen3 and EmbeddingGemma 2 identities to their load
reports. BGE-small supports Full and explicit Header. The other native families currently
declare Full only. Qwen3 bypasses legacy persistent entries for identified Full requests.
A producer without sufficient evidence returns Unavailable.

The following checks apply to each supported route and each remaining lower interface:

- Native BERT acquisition, `QwenModel::from_directory` and the EmbeddingGemma2
  `from_model_dir` boundary need successful-load reports of consumed config/tokenizer
  bytes, header spans, file sizes, selected mode and Full content digests, retained for the
  loaded object's lifetime.
- WASM `BertModel::from_bytes` needs a report from the supplied bytes and effective
  config/tokenizer interpretation, without requiring or inventing file origins.
- Vision and serving-Qwen preloaded constructors need additive provenance-aware paths or
  explicit Unavailable results for externally built components.
- BERT, Qwen, EmbeddingGemma2/Qwen35/vision and tokenizer state need complete public
  effective-setting reports and per-family field tables, including limits, truncation side,
  special tokens, preprocessing and applicable selectors. Upper DTO coverage does not prove
  these lower fields.
- Native Qwen persistent-cache identity validation and legacy-cache disposition need explicit
  coverage. Nested wrappers must forward effective model configuration as well as identity.
- Arch/weights declarations and the serving facade need an exact additive export path on
  existing feature edges. Available dependencies alone do not prove the needed API exists.

### E4 in-memory BERT text embeddings

`LatticeEmbedder.withIdentity(model, config, tokenizer)` accepts the same byte slices and
interpretation as the ordinary WASM constructor. It opts into a Full report bound to one
successful `BertModel` load. The ordinary constructor keeps its existing cost. On either
instance `embedWithIdentity(text)` returns one result with a read-only `embedding` vector
and `identity`, the canonical ID string or JavaScript `undefined` for Unavailable. Preserve
`embed` and all existing errors. Header mode is unavailable on this surface.

Use D4 with producer family `bert-bytes-generic-v1` and the shared BERT output revision
`bert-native-output-v2`. The three logical artifact labels `config.json`,
`read.0/tokenizer.json` and `model.safetensors` describe the supplied buffers. They imply
no directory or additional reads. Cover both exact JSON buffers and the parsed weight
backing with its complete header, size and Full digest.

Reuse the native BERT configuration fields, conditional position offset, special-token
program, tokenizer format, program and effective settings. Read current tokenizer settings
and the resolved input cap after any successful `limitInputTokens`. Truncate on the right.
Report the current pooling (mean by default, CLS after `useClsPooling`), hidden dimension,
L2 normalization, f32 precision, no adapter and no vision. Set `role.generic`, `role.query`
and `role.passage` to empty strings and `role.compatibility` to
`generic-unprefixed;text-only`. This producer accepts only raw Generic text and establishes
no compatibility with a registry model or a paired retrieval policy.

Use the same immutable model borrow for the vector and its policy. A changed effective
pool or cap changes the ID. A repeated selection, ignored cap raise or rejected change
leaves it intact. Missing load evidence yields Unavailable. Backend and input text stay
outside the ID. Existing native IDs and output revisions are unchanged.

In Rust, `BertModel::from_bytes_with_report` captures the three inputs only after
assembly succeeds. The shared parser reports the selected JSON format through
`tokenizer_from_json_str_with_format`. The original weight backing supplies
`SafetensorsFile::consumed_report`. The JavaScript result class is
`IdentifiedEmbedding`. Free it after reading its two properties. A vector read
copies the data so callers cannot mutate the stored result through a view.

#### Effective fields for bert-bytes-generic-v1

Tags follow D4. Braces expand one key per listed name. Indices start at zero.
The first table lists the top-level keys. Artifact roles, lengths, exact input
digests and the output revision are encoded separately under D4.

| Key                                                                                                                               | Tag | Effective source                                                       |
| --------------------------------------------------------------------------------------------------------------------------------- | --- | ---------------------------------------------------------------------- |
| `config.{vocab_size,hidden_size,num_hidden_layers,num_attention_heads,intermediate_size,max_position_embeddings,type_vocab_size}` | 1   | Corresponding field on the assembled BERT configuration                |
| `config.position_offset`                                                                                                          | 1   | Resolved position offset, present only when nonzero                    |
| `config.layer_norm_eps`                                                                                                           | 5   | Resolved BERT layer norm epsilon                                       |
| `input.max_tokens`                                                                                                                | 1   | Lesser of the active tokenizer cap and usable model positions          |
| `input.truncation_side`, `input.program`                                                                                          | 3   | `right`, `single-sequence-special-tokens-v1`                           |
| `output.dimension`                                                                                                                | 1   | Model output width                                                     |
| `pooling`, `normalization`, `precision`                                                                                           | 3   | Current pool name, `l2`, `f32`                                         |
| `role.{generic,query,passage}`, `role.compatibility`                                                                              | 3   | Empty prefixes and `generic-unprefixed;text-only`                      |
| `adapter`, `vision`                                                                                                               | 3   | `none`, `unsupported`                                                  |
| `tokenizer.format`                                                                                                                | 3   | Selected parser's `wordpiece-json`, `bpe-json` or `sentencepiece-json` |
| `tokenizer.program`                                                                                                               | 3   | `lattice-tokenizer-v2`                                                 |

Prefix each key below with `tokenizer.effective.`. Take values from the
loaded tokenizer's `embedding_settings()`, refreshed after a cap change.

| Key                                                                            | Tag     | Effective source                                                                                                                                                     |
| ------------------------------------------------------------------------------ | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `max_seq_len`, `vocab_size`                                                    | 1       | Current sequence limit and length of the ID table                                                                                                                    |
| `program`                                                                      | 3       | `wordpiece-single-v4`, `bpe-single-v3` or `sentencepiece-single-v2`                                                                                                  |
| `S.present`, `S.value`                                                         | 0, 1    | Special ID availability and ID when present. S is `cls,sep,pad,unk,mask` for WordPiece and `pad,unk,bos,eos` otherwise                                               |
| `T.count`, `T.i.text`, `T.i.id`                                                | 1, 3, 1 | Count, spelling and ID in UTF-8 byte order. T is `added` for WordPiece and Unigram, `special` for BPE, also `normalized_added` for nonempty BPE normalized spellings |
| `max_input_chars_per_word`                                                     | 1       | WordPiece per-word cutoff                                                                                                                                            |
| `continuing_subword_prefix`                                                    | 3       | WordPiece continuation prefix when different from `##`                                                                                                               |
| `add_bos`, `add_eos`                                                           | 0       | BPE or Unigram insertion flags                                                                                                                                       |
| `ignore_merges`                                                                | 0       | BPE merge switch                                                                                                                                                     |
| `hash_merges`                                                                  | 0       | `true` only when a BPE `merges.txt` lists a pair starting with `#`                                                                                                   |
| `pretokenizer`, `normalizer`                                                   | 3       | BPE split program (`gpt4-regex` or `regex:` and the pattern), plus `nfc` only when active                                                                            |
| `min_score`                                                                    | 5       | Unigram minimum score                                                                                                                                                |
| `dummy_prefix`, `remove_extra_whitespaces`, `escape_whitespaces`               | 0       | Unigram preprocessing flags                                                                                                                                          |
| `byte_fallback.count`, `byte_fallback.i.byte`, `byte_fallback.i.id`            | 1       | Unigram byte fallback count and populated byte-to-ID pairs in byte order                                                                                             |
| `normalizer.kind`, `normalizer.i.kind`                                         | 3       | When a Unigram normalizer exists, `precompiled-sequence-v1` and each ordered step's `precompiled`, `replace-string` or `replace-regex`                               |
| `normalizer.i.charsmap_sha256`, `normalizer.i.pattern`, `normalizer.i.content` | 3       | Unigram precompiled map digest or the replacement step's pattern and replacement text                                                                                |

`hash_merges` separates tokenizers whose `merges.txt` pairs starting with `#` were once
skipped as comments. `program` stays `bpe-single-v3`: a new version would change the ID of
every BPE model, while only the models with such a pair produce different token IDs.

### E8 directory BERT text embeddings

The text serving route accepts raw Generic strings. Use `bert-directory-generic-v1`
with output revision `bert-native-output-v2`. This route claims no equality with
`bert-bytes-generic-v1` or any registry family, even for the same files. A registry
checkpoint served here remains Generic regardless of its name.

Use the [E4 effective fields](#effective-fields-for-bert-bytes-generic-v1) with the
resolved directory tokenizer and pooling. Keep all three role prefixes empty and
`role.compatibility` set to `generic-unprefixed;text-only`. The directory basename
can affect only the default pool. Apply any explicit override before recording the
pool. Never hash the basename. With identical bytes and settings, different names
that resolve to the same pool give the same ID. A change of pool changes the ID.

Use `config.json` and `model.safetensors` for the model artifacts. Label each
recorded tokenizer input `read.<index>/<filename>` in zero-based read order.
Include length probes and repeated reads, even when the tokenizer also reads
`config.json`. Record the selected parser in `tokenizer.format`. Directory loaders
also support `wordpiece-vocab-txt`, `bpe-vocab-json`, `bpe-vocab-txt` and
`sentencepiece-model`.

`TextEmbeddingPlan::load()` keeps its cost. `load_identified()` reads the weights
once more for Full evidence from the same open backing used to assemble the model.
Never reopen the file by path for this pass. As D1 states, this pass does not guard
against in-place modification of the open file.
Bind one ID at load. A cloned handle retains that binding across path replacement.
`TextEmbeddingHandle::encode_batch_identified` returns the ordered vectors from one
batch call and one space identity.

E8 narrows D5's per-vector reporting to one `Option<Backend>` per batch because
all vectors in a call share the CPU backend of the directory loader. Return
`Some(Backend::Cpu)` for a nonempty batch and `None` for an empty batch. A loader
that can mix backends within a call must change this result shape before it ships.
Keep the backend out of the ID.

An ordinary load, missing evidence (including inferred config) or an empty result
gives `Unavailable`. Propagate load, descriptor and inference errors. Share one BERT
descriptor builder with native and E4 producers. Preserve their existing IDs and
output revisions. The HTTP contract remains a separate decision.

### E10 and E11 HTTP embedding identity

On `lattice serve` and `lattice_serve`, `--embedding-identity` requests Full evidence at
the selected embedding model's single load. Preserve ordinary startup cost without
the flag and existing model selection and failure behavior with it.

For `POST /v1/embeddings`, the operator flag alone changes no response bytes.
A client opts in with one `Lattice-Embedding-Identity: v1` header. The name is
case-insensitive. The sole accepted value is the case-sensitive ASCII token `v1`
after HTTP whitespace handling. Reject empty, repeated, comma-joined or other
values, including `v2`. A future server must answer a v1 request with v1 or
reject it with 400. Never substitute another version. A missing field from an
older server supplies no evidence.

Preserve this order, stopping at the first error.

1. Any deployment authentication runs upstream. Neither handler adds an auth check.
2. Check content type, bounded body read and JSON decoding with the existing schemas.
3. E10 resolves pooling (default `mean_visual` or explicit `mean_visual` or
   `last_token`), normalizes input and checks for a loaded embedder. E11 checks
   unsupported parameters including dimensions, parses text input, requires a
   loaded embedder, checks the model name, then the item and total token limits.
4. Validate the optional header. A malformed, duplicate or unsupported value
   returns HTTP 400 `invalid_request` before taking an embedding permit.
5. Admit work as today. E10 keeps its aggregate and per-item token checks inside
   the admitted job. Preserve permits, error mapping, usage and request events.

Without the header keep ordinary output byte-for-byte. With it, each successful
`data[i]` adds E6's `space` object (known Full v1 ID or explicit `unavailable`)
and, when reported, `backend` (`cpu` or `metal`) for the actual execution,
including vision fallback. Preserve row order, indices, vectors and existing
response fields. E10 binds each text or image row to its own E7 result under
the resolved pooling. E11 binds each row to the one E8 batch after checking
the count. Make no batch-level claim. Model labels and user metadata cannot
supply evidence. Ordinary loads always answer `unavailable` under the header.
Never reload, look up a path after encoding, run a second forward or return
partial success.

D9's separate plain-array CLI in `bin/lattice/embed.rs` is outside E10 and E11.

### D8: independent codec controls and successful-load controls

Implementation validation must distinguish these witnesses:

| Witness                                | Required control                                                                                                                                                                                                                                                                                                                                         |
| -------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Independent codec sensitivity          | Independently specified canonical inputs and expected IDs isolate every declared recipe component, including header digest, file size and Full content digest. Omitting each component fails its expected-ID assertion. This establishes codec coverage only.                                                                                            |
| Successful-load/report binding         | Valid input variants traverse the real successful load and report path. Independently check the reported recipe and returned default Full ID; exercise explicit Header separately. Isolate inputs where format invariants permit it. Document correlated size/offset changes and test their combined valid change without claiming impossible isolation. |
| Malformed rejection                    | Unsupported/malformed inputs are rejected separately. Unchanged parser/load rejection proves neither component sensitivity nor detection of a component-omission mutant.                                                                                                                                                                                 |
| Header blind spot and Full sensitivity | A tensor-data-only mutation preserving header/config/tokenizer/size keeps Header ID equal and changes default Full ID. Assert Full1 default, explicit Header0 opt-in and cross-mode inequality.                                                                                                                                                          |
| Digest-path control                    | Instrument identity digest requests separately from ordinary model reads. Full requests exact config/tokenizer and complete consumed weight-file content; Header requests config/tokenizer/header inputs and file sizes without weight-data digests. Equal IDs alone do not prove the selected digest path ran.                                          |
| Effective options and roles            | Perturb each specified family field; equivalent resolved defaults agree, including materialized dimensions. Changing either Query/Passage transformation changes their shared ID. Explicitly settle Generic and image/text compatibility.                                                                                                                |
| Lifecycle and caches                   | Exercise lazy, concurrent, failed and changed loads; nested wrappers; disabled, partial and all-hit caches; and persistent caches. No older vector receives a newer identity.                                                                                                                                                                            |
| Stable form and availability           | Independent golden encodings, process round trips, unsupported/malformed version/mode cases, output-revision changes and Unavailable-pair refusal.                                                                                                                                                                                                       |

Mutation controls also replace inputs with names, timestamps or unbound manifests; omit mode or
output revision; hash requested rather than effective options; drop role-policy/configuration
forwarding; and attach current identity to an older cached vector. Every component omission must
fail an independent expected-ID assertion. Pair codec sensitivity with successful-report binding;
helper-only controls do not establish producer coverage.

Validation must cover native-off/default, WASM, vision/image and applicable Metal/serving build
arms, all E1–E13 dispositions, compilation, tests, Clippy, rustdoc, formatting, repository parity
and the relevant bench disposition. Any strict comparison gate must enumerate newly allowed
comparisons and include must-deny controls for unequal and Unavailable identities. These are
acceptance criteria. For the generic service, use a trait object with and without native
support. Check a role override, a failing load, nested wrappers, disabled caching, full and
partial hits, a stale all-hit batch, mixed modes, a missing binding and replacement under the
same key. Verify the selected IDs, exact vector order, forwarded model configuration and
inner call counts. Preserve the independent v1 goldens.

### D9: migration and completion

After the shared codec and successful native load binding, implement E1 and E3 together.
Use the existing cache and v1 identity bytes. Preserve ordinary APIs and wire formats. Then
close the remaining D7 groups one load boundary at a time, with an explicit disposition for
each producer. Decide the exact HTTP and CLI shapes separately before exposing new fields.
All stages belong to the same contract. Completion requires every embedding producer and
transport to expose its selected load-bound declared identity or explicit Unavailable, with
effective options and cache propagation accounted for. A helper or upper-only getter does not
complete the contract.

Existing vectors without authoritative stored identity stay unidentified. Do not backfill from
name, dimension or load-event hashes. Header-to-Full migration cannot upgrade old vectors by
relabeling. Re-embedding or retained authoritative input evidence is required. Preserve vector/ID
pairs during rollback. Unsupported schemas and modes remain unsupported.

### Alternatives Considered

| Alternative                                             | Benefit                                   | Reason not selected                                                                    |
| ------------------------------------------------------- | ----------------------------------------- | -------------------------------------------------------------------------------------- |
| Model name, revision and dimensions                     | Small existing metadata                   | Does not bind consumed artifacts or effective output policy.                           |
| Reuse `ModelProvenance` or `EmbeddingKey` as the new ID | Avoids an additive identity value         | Changes established meanings and still omits authoritative consumed inputs.            |
| Header hashing by default                               | Avoids weight-data content hashing        | Misses header-preserving weight-value changes; available only through explicit opt-in. |
| Output-vector equality as identity                      | Compares observed samples                 | Samples cannot establish a stable declared input recipe or all possible outputs.       |
| Mandatory sealed preparation and attestation            | Stronger preparation and integrity claims | Introduces a separate lifecycle beyond this declared-identity contract.                |

## Consequences

### Positive

- Persisted vector/ID pairs support conservative, explicit mixing decisions across producers.
- Full binds declared identity to consumed weight, tokenizer and config content by default.
- One canonical codec and paired role policy avoid divergent producer encodings.
- Capability-aware additive surfaces preserve existing methods, constructors, provenance and keys.

### Negative

- Exact config/tokenizer/header bytes and output-revision changes can force re-embedding even
  when practical comparability is unchanged.
- Header opt-in trades away detection of header-preserving weight-value edits.
- Strict consumers refuse Unavailable results, including otherwise usable opaque producers.
- Full content hashing adds load cost. It is paid once per model load, not per embedding, and
  grows with checkpoint size. Measured:
  - BGE-small-en-v1.5 on an x86-64 Linux host (Intel i9-13900HX): one SHA-256 over the
    133,466,304-byte `model.safetensors` per load adds about 46 ms (median 126 ms to 172 ms for
    a load plus one short embed through the `embed` CLI, 10 processes per arm in ABBA order,
    quiet host).
  - The historical [M4 measurement in #3474](https://github.com/ohdearquant/lattice/pull/3474)
    used Qwen3-Embedding-0.6B on macOS with a single 1,191,586,416-byte `model.safetensors`.
    The `identity_load_time` example timed only the load in six alternating pairs of fresh
    processes (idle 93.0% before and 92.2% after). Full had a median of 2,395 ms with the
    portable `sha2` 0.10 implementation. Five loads took 2,382–2,406 ms and the first read
    after the build took 3,815 ms. Explicit Header had a median of 384 ms (382–388 ms).
  - [#3476](https://github.com/ohdearquant/lattice/pull/3476) switched the full-content digest
    to `sha2` 0.11 with runtime ARMv8 SHA-2 detection. A separate M4 run on the same model
    and file used the same example under `scripts/bench-command.sh --durable` (idle
    98.6% before and 98.5% after). After one discarded warm-up per arm, each of six rounds
    used four fresh processes. Odd rounds ran A Full, B Full, B Header, A Header. Even rounds
    swapped A and B. Times below are medians in ms with the observed range in parentheses.

    | Mode   |               A, `sha2` 0.10 |         B, `sha2` 0.11 |
    | ------ | ---------------------------: | ---------------------: |
    | Full   | 2,345.66 (2,340.12–2,354.42) | 792.84 (790.08–796.31) |
    | Header |       383.01 (379.97–388.69) | 384.09 (381.91–387.16) |

    Header uses the plain loader for this family. The difference between modes includes the
    rest of the Full load report as well as the weight digest.
  - Not yet measured: a larger or sharded checkpoint, explicit Header for BGE-small, and other
    model families. No negligible-overhead claim is made.

### Risks

- Missing family fields or consumed-input reports can create false agreement; their OPEN
  coverage must be closed before known identity is exposed for those producers.
- File binding and external mutation assumptions remain explicit; a digest is not an
  attestation of execution or a new snapshot guarantee.
- Wrapper, per-call-policy and persistent-cache mistakes can mislabel old vectors unless
  vector/identity binding is enforced at return time.
- The output-revision token depends on an explicit disposition for future output changes.

## References

- [Issue #2343](https://github.com/ohdearquant/lattice/issues/2343)
- [ADR-003: SafeTensors Weight Loading](ADR-003-safetensors-loading.md)
- [ADR-005: Tokenizer Architecture](ADR-005-tokenizer-architecture.md)
- [ADR-014: Embedding Service](ADR-014-embedding-service.md)
- [ADR-015: Sharded LRU Embedding Cache](ADR-015-embedding-cache.md)
- [ADR-016: Embedding Model Variants](ADR-016-model-variants.md)
- [ADR-017: NativeEmbeddingService Orchestration](ADR-017-native-embedding-service.md)
- [ADR-103: Inference Crate Decomposition](ADR-103-inference-crate-decomposition.md)
