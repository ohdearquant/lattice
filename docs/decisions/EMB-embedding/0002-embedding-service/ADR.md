---
id: EMB0002
title: The embedding service and its cache
status: accepted
date: 2026-12-31
accepted: 2026-05-13
depends_on: []
amends: []
supersedes: []
amended_by: []
superseded_by: []
was: [ADR-014, ADR-015, ADR-017]
---

# EMB0002: The embedding service and its cache

## Instruction

Give an application one async interface that turns texts into vectors, whichever model stands behind it. Load a model
once. Do not compute the vector of a text again while the cache holds it. Never return fewer vectors than texts.

This record was changed on 2027-01-01, after its rules were read again for where each came from and what it protects.

What changed:

- D8: saved vectors are read back only by a model with the same files and settings. Before, equal revision labels were
  enough.

It was changed again on 2027-01-02. What changed:

- D1 to D7: each now says where it comes from.
- D2: a text may have 1 MiB instead of 32,768 bytes. The old limit refused texts that EmbeddingGemma 2 reads whole.
- D6: the decision is a power of two parts. The number 16 is the value today.
- D8: what the full name of a large model costs at load.

## Context

An application that searches by meaning embeds many short texts, and many of them more than once: names, questions,
fixed prompts. Computing a vector takes milliseconds. Loading a model takes longer, and a client may give up while it is
still loading.

The interface is the trait `EmbeddingService` of `lattice-embed`. `NativeEmbeddingService` runs a model in the process.
`CachedEmbeddingService` stands in front of any service and keeps vectors in memory.

Which models there are is a record of its own, and so are the name of a vector space and the speed of the model itself.

## Assumptions

| id | statement                                                                                                          | where it was read                                                                                                           | fails with it |
| -- | ------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------- | ------------- |
| A1 | A lookup that finds its vector costs far less than computing it.                                                   | [appendix 01](appendix/01-the-lock-of-a-shard.md) for the lookup, [release 0.24.0](../../../releases/v0.24.0.md) for a text | D6            |
| A2 | The first byte of a SHA-256 digest spreads the texts evenly over 16 parts.                                         | `cache/tests.rs::test_shard_distribution`                                                                                   | D6            |
| A3 | `OnceLock::get_or_init` runs to its end when nobody waits for the result any more.                                 | documentation of `std::sync::OnceLock`, and the tests under D3                                                              | D3            |
| A4 | The code inside a shard lock calls no code of the application and leaves no entry half written, even if it panics. | `crates/embed/src/cache.rs`                                                                                                 | D6            |

## Decisions

### D1: One required method, and a complete batch or an error

A service has to write `embed`. Everything else has a default. A result holds one vector for each text in the order of
the texts, or the call returns an error. A wrapper counts the vectors it gets before it stores or returns one.

`embed_query` and `embed_passage` put the instruction of the model before a text. `embed` puts nothing. A method that a
service cannot answer, such as counting tokens, returns `Unsupported` with the name of the service and the method. It
does not guess.

Comes from: the first design of the service in May 2026 (ADR-014, now part of this record). A batch that comes back
short without an error gives every later text the vector of another one.

Violated when: a batch comes back short without an error, or a new method without a default breaks a service outside
this repository.

### D2: The limits are checked once, on the text of the caller

A batch holds 1 to 1,000 texts, and a text at most 1,048,576 bytes of UTF-8. The check runs before the cache is asked
and before an instruction is added, so a caller is not charged for bytes that the service adds.

The limit of a text follows from the longest input a model here reads, the 8,192 tokens of EmbeddingGemma 2. Its longest
token has 93 bytes, so a text that it reads whole has at most 761,856 bytes, and the limit is the next power of two. Cutting
the longest text into tokens takes up to half a second on an Apple M6 ([appendix 05](appendix/05-length-of-a-text.md)). The
limit says nothing about tokens: a text within it can be longer than the model reads, and is then cut and reported.

The number 1,000 is a choice of this record. No measurement stands behind it.

A cache that hands texts on has checked them already. It passes them in a `ValidatedTextBatch`, which only this crate can
make, and the built-in services do not look again. A service from outside still gets its own `embed_with_role` called,
and it may check again. Checking twice cost 6.7 microseconds for 64 texts of 4,096 bytes
([appendix 02](appendix/02-check-a-text-once.md)).

Comes from: the first design for a limit at all, and appendix 02 for checking once. The limit until 0.25 was 32,768
bytes, a number without a reason. In English prose that is about 5,930 tokens, so a longer text was refused although
EmbeddingGemma 2 reads 8,192.

Violated when: a text is refused that a supported model reads whole, a text within the limit is refused because of the instruction, or a text above it reaches the cache.

### D3: One service, one model, one load

A native service is made for one model and refuses a request for another. An application with two models makes two
services. Making a service reads no weights. The first request loads the model, or `ensure_loaded` does.

The result of the load is kept for the life of the service, a failure too. So a service whose files were missing keeps
returning that error, and the application makes a new service after it has put them right. Two things differ from a
failure. When the load panics, the waiting callers get `ModelInitialization` and the next request loads again. The same
holds when the system gives no thread.

A caller that stops waiting does not stop the load. Callers that arrive during a load wait for the one that runs.

Comes from: a fault. Requests with a short time limit gave up during the load, and each of them threw the load away for
the next one (ADR-015, now part of this record).

Violated when: two loads of one service run at the same time, or a caller that gives up makes the next one start over.

### D4: The load has a thread of its own, the encoding has not

The load runs on a thread that the service starts for it. The crate needs no particular async runtime
([appendix 03](appendix/03-a-thread-for-the-load.md)). A process that ends during a load cuts it. A program that must
not end there awaits `ensure_loaded` first.

The encoding holds the thread that polls the future until the batch is done. With the feature `parallel`, large matrix
products also use the threads of Rayon, and the polling thread waits for them. An async program that has other work on
that thread moves the call to a thread that may block.

Comes from: a fault. Until 0.23 the load used the pool of Tokio, and an application without that runtime panicked at its
first request ([appendix 03](appendix/03-a-thread-for-the-load.md)).

Violated when: the crate needs a runtime to be entered, or a build without `parallel` encodes on a thread that the
caller did not give it.

### D5: A key names everything that changes a vector, except the files of the model

The key is the SHA-256 of the text followed by the model, the version of its key, the number of dimensions in use and
the role. `query`, `passage` and plain text have different keys, even where the model has no instruction. When a change
of the code moves the vectors of a model, the version of its key moves with it.

The key does not name the files. Two checkpoints of one model get two caches, and a new checkpoint gets a new one. The
cache cannot notice a mistake here.

A key is not for keeping. Its form may change in any release, so nobody stores one.

Comes from: the first design of the cache (ADR-017, now part of this record). The role is in the key because the same
text as a question and as a passage gives two vectors.

Violated when: two requests that give different vectors from the same files have equal keys.

### D6: A power of two parts, each with its own lock and its own order of use

A lookup moves an entry to the front, so it writes, and one lock for all would put every lookup in a line. The first
byte of the key picks the part, and with a power of two that is one masking. There are 16 parts by default. Another
power of two up to 256 needs no change of this record. Each part has a lock from the standard library, an order of use
and two counters. When a part is full it drops the entry that was not used for the longest time.

The capacity counts vectors and is divided over the parts and rounded up, so with 16 parts a cache can hold up to 15
more than it was asked for. The default is 4,000, which is about 6 MB of numbers at 384 dimensions. A capacity of zero turns the cache
off: requests go straight to the service behind it, and no key is computed.

A lock that was left by a panic is entered as if nothing had happened. Nothing inside it can leave an entry half
written.

Comes from: a measurement for the kind of lock ([appendix 01](appendix/01-the-lock-of-a-shard.md)). The number 16 is an
estimate for eight cores and was not compared with others.

Violated when: a lookup in one part waits for another part, or a panic in one thread makes the cache unusable.

### D7: The cache answers alone when it can

When all texts of a request are found, the service behind the cache is not called. When some are missing, only those go
on.

The cache knows no callers and admits everyone who reaches it. An application that has to ask who may embed asks it for
every request before the cache, whether the vector is there or not. A service that checks its callers itself does not go
behind this cache, because a text that is found never reaches it.

The promise covers a vector that is in the cache when the cache looks for it. A text whose entry was dropped before that
moment is computed again. Two requests that miss the same text at the same time both compute it, and joining them is the
work of the application.

Comes from: the first design of the cache (ADR-017). That the cache asks nobody who the caller is follows from it and is
written down here so that an application checks before it.

Violated when: a text that was found is computed again, or a request that was answered in part returns in another order.

### D8: Saved vectors of Qwen3-Embedding are a second cache, and can be turned off

`QwenModel` keeps its own vectors, and `save_cache` writes them to `~/.lattice/cache`. The name of the file holds the
model, the dimensions and the full name of the vector space (EMB0004), which covers every byte of the weights, the
tokenizer and the settings. A load reads the file of its own space and no other. A model that was loaded without a full
name saves nothing and reads nothing back. A file that fails its check is logged and ignored.

`without_saved_embeddings` turns the reading off. It has to be called before the load starts.

The full name costs one pass over the weights at load. For files of 8.04 GB, the size of Qwen3-Embedding-4B, that took
3.1 seconds on an Apple M6 with the files in memory, and 51 seconds the first time, when they came from the disk. The
short name takes 2 milliseconds and saves nothing ([appendix 06](appendix/06-cost-of-the-full-name.md)).

Comes from: a fault in the version before. It compared the revisions of the model and the tokenizer, which are labels
that somebody wrote or a sample of the file, so changed weights under an old label got the old vectors back.

Violated when: a model returns a saved vector that other files or other settings computed.

## Alternatives

- **`tokio::sync::OnceCell` for the load.** It forgets a load whose caller went away, so a client with a short time limit
  could make every request start over.
- **Tokio's pool for the load.** It was so until 0.23. Without a Tokio runtime the first request panicked
  ([appendix 03](appendix/03-a-thread-for-the-load.md)).
- **Load when the service is made.** It makes the start of a program slow even when nobody embeds.
- **Several models in one service.** It needs a table of models and a rule for which to drop. Two services do the same.
- **Retry a failed load.** A missing file stays missing. The same long load would run for each request.
- **One lock around the whole cache.** Each lookup writes the order of use, so eight threads would wait for each other.
- **`std::sync::Mutex` in each part.** It took about twice as long with four and with eight threads
  ([appendix 01](appendix/01-the-lock-of-a-shard.md)).
- **`parking_lot` in each part.** It was so until 0.22. It is faster when four threads want one part, by 40 to 80
  nanoseconds a call, and it is one more package.
- **The packages `moka` or `dashmap`.** The first brings many packages, the second has no order of use.
- **The digest of the files in the key.** It would catch the mistake in D5. Each caller of the cache would have to know
  the digest, and the service already gives it with each batch to those who ask.

## Consequences

- A program that answers requests calls `ensure_loaded` before it takes the first one.
- An application that changes the model files makes a new service and a new cache.
- The vector of a hit is copied once, because the interface returns a `Vec` and the cache keeps its own.
- The crate does not watch whether its vectors drift. That is `lattice-transport`, which uses this crate in no build and
  which this crate uses only in tests.

## Evidence

Paths are relative to `crates/embed/src`.

- D1 test `service/tests.rs::embed_one_requires_exactly_one_row`
- D1 test `service/tests.rs::test_default_token_methods_return_unsupported_naming_service_and_operation`
- D1 test `service/cached/tests.rs::disabled_vectors_require_one_row_per_input`
- D1 test `service/cached/tests.rs::embed_with_report_rejects_a_count_per_input_mismatch`
- D2 test `service/tests.rs::test_role_path_validates_caller_text_not_prepared_text`
- D2 test `service/tests.rs::test_role_path_still_rejects_caller_text_over_the_cap`
- D2 test `service/tests.rs::cached_wrapper_preserves_external_role_override`
- D2 test `service/cached/tests.rs::miss_validates_once_and_delegates_only_uncached_texts`
- D2 test `service/cached/tests.rs::nested_cache_delegate_preserves_single_validation`
- D2 test `service/tests.rs::the_text_limit_admits_every_text_the_longest_model_reads_whole`
- D2 appendix 02
- D2 appendix 05
- D3 test `service/tests.rs::test_native_service_embed_wrong_model_returns_error`
- D3 test `service/native/loading.rs::callers_during_a_load_share_it_and_a_later_one_starts_again`
- D3 test `service/native/loading.rs::a_dropped_waiter_leaves_nothing_behind_and_does_not_stop_the_load`
- D3 test `service/native/loading.rs::a_panic_reaches_the_caller_and_the_next_load_can_run`
- D4 appendix 03
- D5 test `cache/tests.rs::test_cache_different_models_different_keys`
- D5 test `cache/tests.rs::test_role_query_vs_passage_different_keys`
- D5 test `service/cached/tests.rs::nested_caches_follow_changes_to_effective_config`
- D6 test `cache/tests.rs::test_cache_lru_eviction_within_shard`
- D6 test `cache/tests.rs::test_shard_distribution`
- D6 test `cache/tests.rs::test_small_capacity_rounds_up`
- D6 test `cache/tests.rs::test_cache_disabled_is_noop`
- D6 test `cache/tests.rs::test_cache_stays_usable_after_a_panic_under_the_shard_lock`
- D6 bench `embedding_cache_enabled` in `crates/embed/benches/simd.rs`
- D6 appendix 01
- D7 test `service/cached/tests.rs::all_hit_validates_once_without_delegating`
- D8 test `service/native.rs::saved_qwen_embeddings_return_only_to_the_same_files`
- D8 test `service/native.rs::saved_embeddings_path_needs_a_full_identity_and_names_all_that_decides_a_vector`
- D8 test `service/native/identity/qwen_tests.rs::ordered_l2_separates_qwen_identities_and_saved_embeddings`
- D8 test `service/native.rs::saved_embeddings_freeze_after_cancelled_load`
- D8 appendix 06

## Open

- D3: no test loads a model with files missing and then asks the same service again. Issue 4129.
- D4: no test holds the sentence about the thread of the encoding. It was read in
  `NativeEmbeddingService::encode_prepared`. Issue 4129.
- D6: the time of computing a key. Appendix 01 starts with the key already there. Issue 4129.
- D6: a direct call of `EmbeddingCache::get_many` on a cache that is off still returns a list of empty places. Issue 4129.

## References

| No. | File                                                                | Kind     | What it is                                              |
| --- | ------------------------------------------------------------------- | -------- | ------------------------------------------------------- |
| 01  | [01-the-lock-of-a-shard.md](appendix/01-the-lock-of-a-shard.md)     | evidence | Three locks for a part of the cache, one of them slower |
| 02  | [02-check-a-text-once.md](appendix/02-check-a-text-once.md)         | evidence | What a second check of the same texts cost              |
| 03  | [03-a-thread-for-the-load.md](appendix/03-a-thread-for-the-load.md) | evidence | The load without Tokio                                  |
| 04  | [04-lock-timings.csv](appendix/04-lock-timings.csv)                 | evidence | Every timing behind appendix 01                         |
| 05  | [05-length-of-a-text.md](appendix/05-length-of-a-text.md)           | evidence | Time and memory of the tokenizers up to 1 MiB           |
| 06  | [06-cost-of-the-full-name.md](appendix/06-cost-of-the-full-name.md) | evidence | Reading every byte of the weights at load               |
