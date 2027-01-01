---
id: EMB0004
title: The name of a vector space, and normalization
status: accepted
date: 2026-12-31
accepted: 2026-12-12
depends_on: [EMB0002, EMB0003]
amends: []
supersedes: []
amended_by: []
superseded_by: []
was: [ADR-088, ADR-104, ADR-121]
---

# EMB0004: The name of a vector space, and normalization

## Instruction

Give vectors a name that says how they were made. An application stores the name beside the vectors and can refuse to
compare two that were made in different ways. For a store that wants to compute a vector again and get the same bytes,
offer a way to bring a vector to length one that does not depend on the processor.

## Context

Two vectors can be compared only if the same model made them in the same way. The name of the model and the number of
dimensions do not show that. Another revision of the weights, another tokenizer, a shorter limit or other words before a
question move every vector and leave both as they were. Nothing fails then. The search finds the wrong neighbours.

The first answer to this was large: a sealed copy of the files and a proof of what was read. It was built, released and
never called, and then removed ([appendix 01](appendix/01-sealed-and-never-called.md)). This record is the small answer.

## Assumptions

| id | statement                                                                                                      | where it was read                                                         | fails with it |
| -- | -------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- | ------------- |
| A1 | Nobody can make two different files with the same SHA-256 digest.                                              | the SHA-2 standard, FIPS 180-4                                            | D1, D2        |
| A2 | A digest of all weights is paid once for a load and is short beside the life of a service.                     | [appendix 02](appendix/02-the-cost-of-reading-the-weights-again.md)       | D2            |
| A3 | Every setting that moves a vector is in the table of its family, or a change of it raises the output revision. | [appendix 05](appendix/05-what-goes-into-a-name.md), held by review alone | D1, D4        |
| A4 | On one machine and one path through the processor the same text gives the same bits.                           | [appendix 03](appendix/03-three-ways-to-length-one.md)                    | D8            |

## Decisions

### D1: Equal names may be compared, and no name matches nothing

Two vectors with equal names come from the same files, the same settings and the same version of the calculation. That
is all a name says. It does not say that the vectors are good or that their bytes are equal on another processor (D8).
It is no protection against somebody who changes a file while it is read.

A vector without a name is `Unavailable`, and two of those do not match each other. Nothing else stands in for a name:
not the name of the model, the number of dimensions, a revision that somebody wrote down, or the time of the load.

Vectors that were stored without a name stay without one. To give them a name they have to be computed again.

Violated when: a comparison treats two vectors without a name as equal, or an old vector gets a name afterwards.

### D2: The name covers every byte of the weights, and a cheaper one has to be asked for

`IdentityMode::Full` is the default. It takes the configuration, the tokenizer and the whole file of weights.

`IdentityMode::Header` takes the head and the size of the file of weights instead of its contents. **A weight that is
changed in place is not noticed**, and the documentation of every place that offers this mode says so. Only
`bge-small-en-v1.5` has it. The other models are `Unavailable` in this mode.

The two kinds never match each other, and one is not turned into the other.

Violated when: a caller gets a `Header` name without asking for it, or two names of different kinds are equal.

### D3: The load fixes the name, and the name stays with the vector

The load that builds the model takes the digests from the bytes it reads. Nobody looks at the directory again later, so
a file that is replaced after the load changes nothing for a model in memory. A model that was put together from parts
in memory, or from a directory without a configuration file, has no name.

The cache of EMB0002 keeps the name beside the vector and drops both together. A batch has a name only if each row
carries the same one and the service confirms it. A vector that was stored by an ordinary call has no name, and a batch
that contains it has none. The name of a row that was just computed is never given to a row that was found.

Violated when: a vector carries a name that was not fixed by the load that computed it.

### D4: The settings count as they were applied, and the processor does not count

A name contains the settings after defaults and limits were applied, not what the caller asked for: where the vector is
taken from, the normalization, the number of tokens, the side that is cut, the number of dimensions, the tokenizer with
its options. The full table for each family is [appendix 05](appendix/05-what-goes-into-a-name.md).

A question and a passage share one name, because they are made to be compared with each other. If the words before one
of them change, the name of both changes.

The processor or the graphics processor is not in the name. The result tells for each vector where it was computed, if
that is known. The text, the path of the files and other names of the model are not in it either.

This rests on a prediction: with one name, each processor stays less than 1e-3 away from the same stored vectors,
measured as 1 minus the cosine. If a model reaches that limit on one kind of processor, the processor goes back into the
name for that class of models. Four BERT models were measured on arm64 and x86-64 and stay under
it ([appendix 07](appendix/07-one-name-on-two-processors.md)). The other models are open.

A change of the code can move vectors although nothing in the table changes. For that each family has an output
revision, for example `bert-native-output-v2`. A change that moves vectors raises it. No test can find a forgotten one,
so the description of such a change says which revision it raises or why it raises none.

Violated when: a change moves the vectors of a model and its name stays, a setting that was asked for and ignored changes
the name, or a model reaches the limit on one kind of processor and the processor stays out of its name.

### D5: There is one way to write a name

`crates/arch/src/embedding_space.rs` puts the parts into one row of bytes, and the SHA-256 of them is the name. It is
printed as `lattice-embedding-space:v1:full:sha256:` and 64 hexadecimal
digits. [Appendix 04](appendix/04-the-bytes-of-a-name.md) gives each byte, so that another program can compute the same
name.

A field that only some models need is written only for them. So a new field gives new names to those models and leaves
the names of all others alone. A change that would give every model a new name raises the version in the name.

Violated when: two places in the code write these bytes, or a new field changes the name of a model that does not use
it.

### D6: Every way to a vector gives its name or says that there is none

`EmbeddingService::embed_with_identity` returns the vectors with a name. A service from outside that knows nothing of
names needs no new method: the default returns `Unavailable`. So does a model behind a service on the network.

The native service always computes the name at the load. The command line, the HTTP servers, the model in a browser and
the loaders of `lattice-serve` do it only on request, because it costs another pass over the weights. Without the
request their output is the same as before, byte for
byte. [Appendix 06](appendix/06-the-name-on-the-command-line-and-over-http.md) gives the form.

Violated when: a way to a vector leaves out the name without saying so, or a response changes for a client that did not
ask.

### D7: An ordered way to length one, for a store that checks its vectors

The ordinary normalization uses the widest instructions that the processor has. Each of them adds the squares in another
order, so the last bits differ from one processor to the next.

`load_with_ordered_l2` loads a model that does it in one fixed way. It adds the squares one after the other in 64-bit
numbers, takes the root and divides in 64 bits, and rounds each number to 32 bits at the end. It uses no vector
instruction and no fused multiply-add. A vector with a value that is not finite is refused and left as it was. A vector
of zeros comes back unchanged.

It has a name of its own, `l2-ordered-f64-v1`. It is chosen before the load and cannot be changed after it. The default
stays as it is, so no stored vector changes its name. A store that moves to the ordered way computes its vectors again.
The `StrictEncoder` of EMB0001 always uses it.

Violated when: the ordered way gives other bits on another processor for the same input, or the default changes without
a new name.

### D8: Equal bytes are promised only where they were measured

The same bytes come back for an equal name, on the same kind of computing unit and the same path through the processor.
The ordered way of D7 takes the path out of the last step only. The layers before it still depend on the path. Nobody
has measured by how much, and between the processor and the graphics processor neither. Until then no text of this
project promises it.

Violated when: a text promises equal bytes across processors for a whole model of `lattice-embed`.

## Alternatives

- **A sealed copy of the files and a proof of what was read.** Built, released in 0.14.0, called by nobody, removed in
  0.15.0 ([appendix 01](appendix/01-sealed-and-never-called.md)).
- **The name of the model, its revision and the number of dimensions.** They do not show the files that were read or the
  settings that were applied.
- **Use `ModelProvenance` or the key of the cache as the name.** The first holds the time of the load, so it is
  different each time. The second does not know the files. Both have users who rely on what they mean now.
- **The cheap name as the default.** It misses a changed weight, which is what the name is for.
- **Compare a few vectors of two services.** Some equal samples do not show that the next text gives equal vectors.
- **Return the vector before normalization and let each application finish it.** The same arithmetic would be in two
  places, and the search inside `lattice-embed` would still use the ordinary way.
- **Make the three ordinary ways agree to the last bit.** It ties each of them to one order of adding and costs speed
  for everybody.

## Consequences

- An application stores one more string for each set of vectors, and compares it before it compares vectors.
- A configuration file that was only formatted again gives a new name, although the vectors are the same. The mistake is
  on the safe side and costs the work of computing them again.
- A load takes longer: 46 ms for a file of 133 MB, 0.4 s for 1.2 GB
  ([appendix 02](appendix/02-the-cost-of-reading-the-weights-again.md)).
- A correction of a model moves its name. Stored vectors then have to be computed again, and the release note says so.

## Evidence

Paths are relative to `crates/embed/src/service`, other crates are named.

- D1 test `crates/arch/src/embedding_space/tests.rs::stable_known_forms_strict_parser_and_availability`
- D1 test `native/identity/tests/load.rs::service_without_a_load_report_retains_unavailable_identity`
- D2 test `native/identity/tests/load.rs::tensor_data_only_edit_is_invisible_to_header_and_visible_to_default_full`
- D2 test `native/identity/tests/load.rs::digest_requests_and_same_open_replacements_bind_the_real_successful_model`
- D2 appendix 02
- D2 test `native/identity/qwen_tests.rs::qwen_index_mapping_and_copy_bind_identified_vectors`
- D3 test `native/identity/tests.rs::native_identity_survives_nested_hits_after_file_replacement`
- D3 test `native/identity/tests/load.rs::concurrent_initialization_publishes_one_identity`
- D3 test `cached/tests.rs::identity_cache_forwards_misses_and_never_relabels_hits`
- D3 test `cached/tests.rs::identity_cache_replacement_and_modes_share_the_vector_lifetime`
- D4 test `native/identity/tests/load.rs::valid_header_size_config_and_tokenizer_changes_have_independent_ids`
- D4 test `native/identity/tests.rs::paraphrase_truncation_limit_is_pinned_to_its_identity_version`
- D4 test `native/identity/gemma_tests.rs::gemma_identified_batch_reports_its_backend_per_vector`
- D4 test `crates/embed/tests/embed_drift_baseline.rs::embedding_drift_vs_frozen_baselines`, run on arm64 and x86-64
- D4 appendix 07
- D5 test `crates/arch/src/embedding_space/tests.rs::canonical_golden_all_fields_and_types`
- D5 test `crates/arch/src/embedding_space/tests.rs::index_artifact_uses_appended_wire_tag`
- D5 test `crates/arch/src/embedding_space/tests.rs::malformed_recipes_are_separate_from_sensitivity`
- D5 test `native/identity/tests/tokenizer.rs::hash_led_merges_change_the_identity_and_other_merges_files_keep_theirs`
- D6 test `native/identity/tests.rs::every_embedding_model_has_the_expected_identity_family`
- D6 test `tests.rs::identity_default_preserves_role_overrides_and_errors_on_trait_objects`
- D6 test `crates/serve/src/bin/lattice/main.rs::embedding_identity_requires_an_explicit_flag`
- D6 test `crates/embed/tests/embed_cli_image_args.rs::identity_requires_embedding_json_before_model_access`
- D7 test `crates/compute/src/pool/ordered_tests.rs`, with expected bits that were computed from the definition
- D7 test `native/identity/tests/load.rs::ordered_l2_changes_the_loaded_bert_identity_and_freezes_at_load`
- D7 test `native/identity/qwen_tests.rs::ordered_l2_separates_qwen_identities_and_persistent_cache_names`
- D8 appendix 03

## Open

- D2: the cost of a load is not measured for a larger file, for weights in several files, or for the other families.
  Issue 3460.
- D4: BERT models will move to the exact GELU function. That raises the revision of the BERT family, and every stored
  vector of such a model has to be computed again. Issue 4114.
- D4: the distance between processors is not measured for Qwen3-Embedding and EmbeddingGemma 2, and not between the
  processor and the graphics processor. Issue 4124.
- D5: `EncoderIdentity` in `lattice-arch` describes the same settings for a model in memory. It is no name for storing.
  Whether the two become one is not decided. Issue 4121.
- D6: an image in EmbeddingGemma 2 has no name yet. Issue 4126.
- D6: a program that calls a model crate directly gets vectors without a name. Issue 4126.
- D8: the layers on different paths through the processor, and the processor against the graphics processor, are not
  measured. Issue 4124.

## References

| No. | File                                                                                                          | Kind          | What it is                                                        |
| --- | ------------------------------------------------------------------------------------------------------------- | ------------- | ----------------------------------------------------------------- |
| 01  | [01-sealed-and-never-called.md](appendix/01-sealed-and-never-called.md)                                       | evidence      | 14,000 lines that proved which files were read, and had no caller |
| 02  | [02-the-cost-of-reading-the-weights-again.md](appendix/02-the-cost-of-reading-the-weights-again.md)           | evidence      | What a digest of all weights adds to a load                       |
| 03  | [03-three-ways-to-length-one.md](appendix/03-three-ways-to-length-one.md)                                     | evidence      | Where the normalizations differ, and what the ordered one costs   |
| 04  | [04-the-bytes-of-a-name.md](appendix/04-the-bytes-of-a-name.md)                                               | specification | The bytes that are hashed, and the printed form                   |
| 05  | [05-what-goes-into-a-name.md](appendix/05-what-goes-into-a-name.md)                                           | specification | The files and settings of each family                             |
| 06  | [06-the-name-on-the-command-line-and-over-http.md](appendix/06-the-name-on-the-command-line-and-over-http.md) | specification | How to ask for a name, and what comes back                        |
| 07  | [07-one-name-on-two-processors.md](appendix/07-one-name-on-two-processors.md)                                 | evidence      | How far four models are from stored vectors on arm64 and x86-64   |
