# Embedding services

`EmbeddingService` is the async boundary between an application and an embedding producer. It
defines how batches of text become batches of `Vec<f32>` while allowing callers to choose a
generic, query, or document/passage semantic role. Native builds provide two implementations:
`NativeEmbeddingService`, which owns a lazily loaded local model, and
`CachedEmbeddingService`, which wraps any service with a process-local LRU.

The trait is the stable integration surface. Constructors and cache-management APIs on the
native implementations are marked unstable and may change independently of the trait.

## Service topology

```text
                         +------------------------+
texts + model ---------->| EmbeddingService        |
                         | embed / query / passage |
                         +-----------+------------+
                                     |
                      optional       | native
                 +-------------------+-------------------+
                 |                                       |
                 v                                       v
  CachedEmbeddingService                      NativeEmbeddingService
  validate -> lookup -> fill                 validate -> lazy load -> encode
                 |                                       |
                 v                                       v
       EmbeddingCache (sharded LRU)          BERT batch or Qwen item encoding
```

Both implementations satisfy `Send + Sync`. The asynchronous methods return pinned, boxed
`Send` futures that can borrow the service and the input for different lifetimes. Callers use
`.await` on a concrete service, an `Arc`, or a trait object. External implementations can keep
using `#[async_trait]` with their own dependency on `async-trait`.

## Trait contract

### Generic batches and the single-item helper

`embed(&[String], EmbeddingModel)` is the fundamental method. A successful result contains one
embedding for each input text in the same order. It represents the `Generic` role: no
role-specific instruction is prepended. Implementations are responsible for returning a typed
error rather than an incomplete batch.

`embed_one(&str, EmbeddingModel)` is a default helper that allocates a one-element string batch,
calls `embed`, and returns its only vector. If an implementation incorrectly returns no vectors,
the helper reports `EmbedError::Internal` instead of inventing an empty embedding.

Use `embed_one` for generic text only. Query and passage operations accept batches so the caller
can select their semantic role explicitly.

```rust,no_run
use lattice_embed::{EmbeddingModel, EmbeddingService, NativeEmbeddingService};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let service = NativeEmbeddingService::with_model(EmbeddingModel::MultilingualE5Small);
    let queries = vec!["what is a vector database?".to_owned()];
    let vectors = service
        .embed_query(&queries, EmbeddingModel::MultilingualE5Small)
        .await?;
    assert_eq!(vectors.len(), queries.len());
    Ok(())
}
```

`supports_model` allows a caller to ask whether a service can handle a model before submitting a
request, and `name` provides a static implementation label. `model_config` defaults to the
native-size configuration for a model. An implementation with a configured output dimension can
override it so cache keys use the actual vector space.

### Identified embeddings

`embed_with_identity(texts, model, role)` returns the ordered vectors and one `BatchIdentity`.
The default calls `embed_with_role` once and reports `Unavailable`. Use `known_match` before
mixing batches. Only equal known IDs establish a match. The opaque v1 string is available
through `VectorSpaceId::as_str`. Full covers weight contents by default. Explicit Header
mode misses weight edits that preserve the header and file size.

The native adapter uses the same loaded model and role policy as `embed_identified`, which
also reports per-vector backends. Cached services keep each binding with its vector and
delegate only misses. An ordinary fill has no evidence. A mixed, stale or unconfirmed hit
makes the batch Unavailable, even if the misses have known IDs. Disabled caches delegate
the entire identified request. A full hit needs no forward pass.

### Retrieval roles and prompts

`embed_query` and `embed_passage` are default trait methods. Each gets the corresponding prefix
from `EmbeddingModel`, prepends it to every supplied text when present, then delegates to
`embed`. They are not interchangeable with generic `embed`: a model trained for asymmetric
retrieval expects its query and document vectors to be placed correctly in the shared space.

| Model family    | `embed_query` prefix                                       | `embed_passage` prefix | Pooling on native BERT path |
| --------------- | ---------------------------------------------------------- | ---------------------- | --------------------------- |
| BGE v1.5        | `Represent this sentence for searching relevant passages:` | none                   | CLS                         |
| Multilingual E5 | `query:`                                                   | `passage:`             | masked mean                 |
| Qwen3-Embedding | retrieval instruction followed by `Query:`                 | none                   | not a BERT path             |
| MiniLM variants | none                                                       | none                   | masked mean                 |

The Qwen query instruction currently reads: `Instruct: Given a web search query, retrieve
relevant passages that answer the query\nQuery:`. The library's model API owns these values; use
the role methods rather than duplicating prompt strings in an application.

The caching wrapper overrides the two role methods instead of relying only on the trait defaults.
It applies the same prefix but records `Query` or `Passage` in the cache key. This prevents
`embed_query("text")`, `embed_passage("text")`, and `embed("text")` from sharing a cache entry
solely because their raw input happens to match.

### Token counts and truncation reports

Every model truncates input at a token limit and never rejects it, and a byte budget such as
`MAX_TEXT_BYTES` does not bound the token count: dense scripts and digits approach one token per
byte. Two trait methods tell a caller what the model actually saw.

- `count_tokens(texts, model, role)` tokenizes without embedding and returns one `TokenCount` per
  input, in input order. Use it to chunk text before submitting it.
- `embed_with_report(texts, model, role)` returns `EmbeddingsWithReport`: the vectors that
  `embed_with_role` returns for the same request, bit for bit, and the same `TokenCount` per
  input in `token_counts`.

Both take the role explicitly and share `embed_with_role`'s validation and instruction prefix, so
the counts describe the sequence that call embeds. `EmbeddingRole::Generic` adds no instruction
and counts the text `embed` sees.

A `TokenCount` has two fields, measured on the sequence the model consumes. The beginning and end
tokens a model wraps around a sequence, and any role instruction, are counted.

| Field               | Meaning                                                                    |
| ------------------- | -------------------------------------------------------------------------- |
| `before_truncation` | Length of the sequence with no limit applied                               |
| `embedded`          | Length of the sequence the model embedded; never above `before_truncation` |

`truncated()` is `embedded < before_truncation`, so an input that fills the limit exactly is not
truncated and one token more is. The limit is the one the loaded model applies and it is not the
same number for every model: it can differ from `EmbeddingModel::max_input_tokens`, which is a
conservative figure for chunking. For Qwen3 Embedding the two agree: the limit applied is the
tokenizer's 2048 tokens and `max_input_tokens` reports the same. For all-MiniLM and
paraphrase multilingual MiniLM they also agree, at 256 and 128, each model's reference limit.
Size chunks from `count_tokens`, not from `max_input_tokens`.

Both methods have default bodies that return `EmbedError::Unsupported`, naming the service and the
operation, so a third-party `EmbeddingService` keeps compiling and gets a typed refusal instead of
invented numbers. `TokenCount::new` and `EmbeddingsWithReport::new` exist because both structs are
`#[non_exhaustive]`, which would otherwise stop an implementor outside this crate from returning
them.

`NativeEmbeddingService` produces the counts from the tokenizers' own pre-truncation length, so
counting costs one tokenization per text:

| Family                        | `before_truncation`                                                  | `embedded`                                                                                                                                            |
| ----------------------------- | -------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| BERT family (BGE, E5, MiniLM) | Tokenizer length with `[CLS]`/`[SEP]` or `<s>`/`</s>`                | That length capped by the tokenizer's sequence limit and the model's position table                                                                   |
| Qwen3 Embedding               | Tokenizer length, plus the end token when the model has to append it | Length of the sequence the model embeds, capped at the tokenizer's 2048: the end token is appended, or replaces the last token when the limit is full |
| EmbeddingGemma 2              | Text tokens plus the beginning and end tokens                        | Capped at 8192 including both wrapping tokens                                                                                                         |

Counting loads the model because it owns the tokenizer. BERT and EmbeddingGemma 2 use the
tokens they embed for the report. Qwen3 counts separately because its cache takes text.

The report's `backend` names the processor that ran the whole batch. BERT reports CPU.
EmbeddingGemma 2 reports the processor that returned the vectors, including CPU on a busy or
failed GPU. Qwen3 and the cache wrapper leave it unset because a batch can include cached rows.
The constructor also leaves it unset. With `embed --json --token-counts`, the event carries
`backend` (`cpu` or `metal`) only when known. This field does not affect the vector space.

`embed --help --json` lists the families this binary can run in `families`.
Text uses `bert` (including E5 and MiniLM), `qwen3-embedding`, or `embeddinggemma2`.
Qwen3.5 image input needs `qwen35-vision`. The binary lists it only with image decoding.
For Gemma images check the separate `embeddinggemma-2-images` feature.
The list describes the build. It cannot tell which files are installed or which processor will run.

`CachedEmbeddingService` forwards `count_tokens` to the wrapped service. `embed_with_report` takes
its vectors through the cache exactly as `embed_with_role` does and its counts from the wrapped
service's `count_tokens`, which tokenizes the batch a second time. Counts are not cached, so an
all-hit request still reaches the wrapped service for them.

## Request validation

The cache wrapper validates empty batches, batch size, and text length before any lookup. A direct
native-service call enforces those same limits and additionally verifies that the requested model
matches its configured model. When the wrapper delegates, an opaque internal capability proves the
caller bounds were already checked; the native service skips only that identical scan and retains
its configured-model check and prepared-text memory backstop.

| Rule                                                                                                           | Failure                    |
| -------------------------------------------------------------------------------------------------------------- | -------------------------- |
| Batch must contain at least one text                                                                           | `EmbedError::InvalidInput` |
| Batch may contain at most `DEFAULT_MAX_BATCH_SIZE` (1,000) texts                                               | `EmbedError::InvalidInput` |
| Each text must be at most `MAX_TEXT_BYTES` (1,048,576) according to the implementation's `String::len()` check | `EmbedError::TextTooLong`  |
| Native request model must equal that service's configured model                                                | `EmbedError::InvalidInput` |

`String::len()` measures UTF-8 bytes, so the present implementation can reject fewer than
1,048,576 non-ASCII characters. Role-specific calls validate caller text before adding an instruction.
The prepared-text backstop admits the caller allowance plus the model's longest instruction, so
service-added prefix bytes do not reduce the published caller limit. A caller that needs a
character-based product limit should enforce that separately before calling the service.

The wrapper performs its own three request-bound checks even for an all-hit request. It does
not call `inner.embed` merely to validate a cache hit, so an inner service's model-specific
checks are not part of the all-hit path. In particular, `NativeEmbeddingService` compares the
requested model with its configured model only when the cache is disabled or the wrapper has at
least one miss to delegate. A fully cached request therefore bypasses that native model check;
a mixed request reaches it only for its missing subset.

## NativeEmbeddingService

`NativeEmbeddingService` is available when at least one text family is in the build. `embeddinggemma2`
and `bert` are on by default, `qwen3-embedding` is not. Loading a model of a family that is not in the
build returns an error that names the feature. The service uses the crates of the model families
directly, with SIMD-capable local kernels and safetensors model loading;
there is no ONNX runtime, C++ FFI, or external embedding process.

### Construction and configuration

| Constructor           | Configuration                                                                     |
| --------------------- | --------------------------------------------------------------------------------- |
| `new` / `default`     | The crate's default embedding model at its native dimension                       |
| `with_model`          | One selected `EmbeddingModel` at its native dimension                             |
| `with_model_config`   | A model plus validated optional MRL output dimension                              |
| `with_model_from_env` | A selected model with `LATTICE_EMBED_DIM` parsed as its optional output dimension |

An absent or blank `LATTICE_EMBED_DIM` means native dimension. A nonnumeric environment value or
a dimension rejected by `ModelConfig::validate` becomes `EmbedError::InvalidInput`. Configuring
MRL does not make an arbitrary model dimension-adjustable; only models that support it can use a
non-native output dimension. See [model.md](model.md) for that capability and its index-space
implications.

One native service is intentionally single-model. `embed` first compares the requested model
with the service configuration and rejects a mismatch. Applications that serve several models
should construct separate services (and separate compatible vector-index namespaces) rather
than relying on an implicit concurrent model switch. `supports_model` reports this same
single-model condition for local models only. A matching remote model is unsupported.

### Lazy, cancellation-safe loading

Construction does not load model weights. The first `embed` or `ensure_loaded` request follows
this sequence:

1. Check the `OnceLock` for a completed load result.
2. When absent, clone the shared lock and start the synchronous loader on a thread of its own.
   The future waits without blocking the caller's thread and needs no particular async runtime.
3. That thread runs `OnceLock::get_or_init`; callers that arrive during the load wait for the same
   thread instead of starting independent loads.
4. Read the stored success or initialization failure from the lock and proceed or return the
   corresponding `EmbedError`.

The use of `std::sync::OnceLock` is deliberate. A caller may drop its async future while waiting
for a download or load, but that does not cancel the initializer or clear the result.
The model load continues to completion and the service will reuse the stored outcome for its
remaining lifetime. Conversely, a load failure is also stored in the lock; retrying the same
service returns that initialization failure rather than silently starting a fresh load.

`ensure_loaded` is the explicit preload hook. It performs the same lazy initialization as the
first embedding request without an encoding pass. For BERT-family variants, the loader delegates
to the inference crate's pretrained-model path. Qwen variants and EmbeddingGemma 2 require a local
model directory: `LATTICE_QWEN_MODEL_DIR` or `LATTICE_EMBEDDINGGEMMA2_MODEL_DIR` takes precedence,
otherwise the service looks for the model's name below `LATTICE_MODEL_CACHE`, or below
`$HOME/.lattice/models` if that is not set. Missing files produce `EmbedError::ModelInitialization`
with the command that downloads them.

### Architecture-specific encode paths

The loader routes supported BGE, E5, and MiniLM variants to `BertModel`. It applies the selected
pooling configuration before sharing that model through an `Arc`; BGE uses CLS pooling while E5
and MiniLM use masked mean pooling.

Qwen3-Embedding variants load as `QwenModel`, validate any requested output dimension, and set
that dimension before use. The service hands a batch to the `encode_batch` of the model once, for
BERT and for Qwen. Qwen's `encode_batch` asks the model's own cache first. Both return embeddings in
the validated input order.

The native `name` is currently the static string `"native-bert"` for all its supported local
models, including Qwen. It is an implementation label, not a reliable model-family identifier;
the configured `ModelConfig` is the source of that identity.

### Qwen persistent cache

`save_cache` and `cache_size` concern only the cache held by a loaded `QwenModel`:

- Before a successful model load, `save_cache` returns `0` and `cache_size` is `0`.
- BERT-family models do not use this persistent cache through the service, so both operations
  likewise report `0`.
- Qwen persistence uses `embed_{model}_{dimension}d_{identity}.bin` below
  `$HOME/.lattice/cache`. The last part is the digest of the full identity that the load computes:
  every byte of the weights, the tokenizer and the settings. The directory falls back to `/tmp` when
  `HOME` is absent.
- A load reads the file of its own identity and no other. The same files in another directory read
  the same saved vectors. Changed weights under an unchanged revision label do not.
- A model that was loaded with `IdentityMode::Header`, or without a full identity for another
  reason, neither saves nor restores. Its in-memory cache continues to work.
- An integrity-check failure is logged and ignored.
- Files that version 0.24 or an earlier one wrote are not read and not deleted. Their vectors are
  computed again.

This is distinct from `CachedEmbeddingService`'s in-memory LRU. The two can be used together:
the outer LRU avoids service calls for repeated application requests, while Qwen can reuse
model-local work for calls that do reach the native service.

### The first call after a pause

The times of a short text in the release notes are for calls that follow each other. After a pause the
same call takes longer, because the operating system and the chip save energy. One text of 12 tokens with
EmbeddingGemma 2 on an Apple M6, median of 20 calls in ms:

| Pause before the call |  CPU | GPU |
| --------------------- | ---: | --: |
| none                  |  4.6 | 5.1 |
| 30 ms                 |  4.9 | 4.2 |
| 110 ms                | 21.1 | 8.4 |
| 410 ms                | 28.3 | 8.4 |

On the GPU the cause is its clock. It falls to less than a third after about 100 ms without work, and
about 20 ms of continuous work bring it back. A short text is over before the clock rises. A text of 200
tokens took 15.2 ms without a pause and 24.1 ms after 110 ms. No public call in macOS that holds the
clock was found, and Lattice sends no work only to keep it up.

An application with several pieces of work for the GPU gets short times by sending them without gaps: all
texts that wait in one batch, and other models right before or after them. Measurements:
[#4210](https://github.com/ohdearquant/lattice/issues/4210).

## CachedEmbeddingService

`CachedEmbeddingService<S>` wraps an `Arc<S>` where `S: EmbeddingService`. It owns an
`EmbeddingCache` with a chosen capacity, or the cache module's default capacity through
`with_default_cache`. `cache_stats` observes its LRU and `clear_cache` removes its entries; both
are management APIs rather than a promise of distributed or persistent caching.

### Lookup and fill algorithm

For every generic, query, or passage request, the wrapper does the following:

1. Keep the caller's text as-is and record the request's `EmbeddingRole` (`Generic` for a plain
   `embed` call). The wrapper does not apply the role instruction; the wrapped service does.
2. Validate only the wrapper-owned empty-batch, batch-size, and text-length bounds, against the
   caller's text, before lookup. Checking caller text keeps the published cap describing what the
   caller passed rather than what the instruction adds.
3. If capacity is zero, bypass hash computation and locks and delegate the validated caller text
   through the internal prevalidated role hook. Built-in services consume its validation proof
   directly; the compatibility default reaches an unknown service's existing public role override.
4. Ask the inner service for the effective `ModelConfig`, then hash each caller text with the
   model identifier, its key revision, active dimension, and role tag.
5. Look up all keys in the sharded LRU. Hits are returned from cache storage as shared slices and
   copied into the caller-owned result vectors; misses are remembered by original input position.
6. If misses exist, send borrowed views of only those already-validated caller texts through the
   internal prevalidated role hook. Native and nested cache services consume those views directly,
   avoiding a cloned `Vec<String>` for delegation. The compatibility default materializes raw text
   once before calling an unknown service's public role override. The inner service must return
   exactly one vector for each miss. A count mismatch becomes
   `EmbedError::InferenceFailed` rather than allowing a `zip` operation to drop positions silently.
7. Insert new vectors, fill the missing result positions, and return every vector in the order
   supplied by the caller.

The wrapper avoids mixing role-specific data by keying caller text together with the
`EmbeddingRole` tag, which keeps generic, query, and passage requests in distinct cache namespaces
as prompt policies evolve. Keying caller text is equivalent to keying prepared text because the
instruction is a function of the role and model configuration already in the key, so no two
distinct prepared strings can collide under one key.

The cache is a reuse optimization, not a single-flight coordinator. Concurrent cache misses for
the same text may each call the inner service before either request inserts its result. Callers
that need cross-request work de-duplication must provide it outside this wrapper.

## Error boundaries

All service methods use `crate::Result<T>`, an alias for `Result<T, EmbedError>`. The error enum
also serves model configuration and prepared SIMD APIs, so not every variant originates in a
native embedding call.

| Error                 | Meaning at this boundary                                                                                                | Typical caller action                                                            |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| `ModelNotLoaded`      | A service requires initialization before use                                                                            | Initialize/preload the service or surface the configuration issue                |
| `WrongModelLoaded`    | The loaded model differs from the expected model during a concurrent switch                                             | Retry with backoff after coordinating the model selection                        |
| `ModelInitialization` | Model discovery, download/load, or blocking initialization failed                                                       | Inspect model configuration/files; construct a fresh service after correcting it |
| `InferenceFailed`     | The inference backend failed, a vector has a value that is not finite, or a cache wrapper got a wrong number of results | Surface the backend failure; do not accept a partial batch                       |
| `TaskFailed`          | A background task was cancelled or panicked                                                                             | Treat the current call as failed and check service state before retrying         |
| `InvalidInput`        | Empty/oversized batch, wrong model, invalid configuration, or other invalid request                                     | Correct the request without retrying unchanged input                             |
| `TextTooLong`         | A text exceeded the service's length check                                                                              | Chunk or shorten the caller-supplied input                                       |
| `DimensionMismatch`   | An operation received vectors of different expected and actual dimensions                                               | Keep model/config/index namespaces consistent                                    |
| `UnsupportedModel`    | The selected service cannot provide that model                                                                          | Select a capable service or model                                                |
| `Unsupported`         | The service does not implement the requested operation (a default trait method)                                         | Choose a service that implements it, or fall back to the methods it does provide |
| `Internal`            | An invariant failed, such as a missing single-item result                                                               | Treat as a bug report; do not synthesize a vector                                |
| `TierMismatch`        | Prepared SIMD quantization data used a different tier than the operation expects                                        | Reprepare/query with matching quantization metadata                              |

Errors are descriptive but not a transaction protocol: if a batch fails after an inner service
has done work, a caller should assume no usable batch result was returned and decide whether its
own retry policy is safe. In particular, cache insertion happens only after the wrapper has
received the expected number of new vectors.

## Optional parts

The `parallel` and `tracing` features are on by default. `default-features = false` with the model
families alone leaves both out, and `scripts/check-embed-minimal.sh` tests that build. Cargo adds features
up: one dependant that turns a feature on turns it on for every user of these crates in the same
build, and `cargo tree -e features` shows which one did.

### Threads

With `parallel`, large matrix products and the tokenizing of more than 16 texts run on Rayon's
shared thread pool. Without it they run on the calling thread. On macOS Accelerate still uses its own
threads. The vectors of E5-small and BGE-small are the same bytes in both builds. A model with larger
matrices can differ in the last bits on macOS, where one of the pooled products sums in another
order.

### Log events

With `tracing`, this crate and the Lattice crates below it emit log events. Without it the events
compile to nothing.

A build without the feature loses these warnings. The second column says where a caller finds the
same fact in a returned value.

| Warning                                                               | Returned by                                                                     |
| --------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| An input was cut at the token limit                                   | `count_tokens` and `embed_with_report`                                          |
| A Metal batch failed, or Metal did not start, and the CPU ran instead | `embed_identified` per vector, `embed_with_report` per EmbeddingGemma 2 batch   |
| `save_cache` had no full identity to save under                       | `save_cache` returns `0`, without the reason                                    |
| The saved Qwen vectors were not restored                              | Nothing. `cache_size` is `0` after the load, and the vectors are computed again |
| A Qwen `inference_config.json` was not valid, and defaults were used  | Nothing                                                                         |
| The vocabulary sizes of a BERT tokenizer and its model differ         | Nothing. A load fails if the model has too few rows for the tokenizer           |

## Trait API details

`EmbeddingService` is the stable async contract. `embed` produces one vector per input in input
order and represents the `Generic` role. `embed_one` is a one-item convenience call and reports
an internal error if an implementation violates that cardinality contract rather than fabricating
an empty vector.

`embed_with_role` is the single role entry point: it validates the caller's text against the
published cap first, then prepends the model instruction, then hands the prepared text to the
backend. The trait default reaches the backend by calling `embed`; both implementations in this
crate override the method and go straight to their own backend entry point, precisely so the
prepared text is not re-checked against a cap that describes caller input. Validating before
preparation is deliberate. The cap describes what the caller may submit, so charging the
caller for the instruction bytes the service itself adds would reject text that is within the
documented limit. `embed_query` and `embed_passage` are thin wrappers that call `embed_with_role`
with the `Query` or `Passage` role, so all three role paths share one ordering decision instead of
repeating it.

`embed_with_role_prevalidated` is a hidden implementation hook used only by compositional wrappers.
Its `ValidatedTextBatch` argument has no public constructor, so an external caller cannot use the
hook to bypass the stable methods' request bounds. The default hook keeps external implementors
behaviorally compatible by calling their existing `embed_with_role` override; for a sparse miss
batch it first materializes the raw texts required by that public slice type. Such an unknown
implementation may repeat caller-bound validation. The native service overrides the hook to
consume borrowed text views directly when no instruction is required. A nested
`CachedEmbeddingService` also overrides it, preserving one caller-bound validation across
arbitrarily composed cache wrappers.

That default cannot preserve the caller-text cap for an external implementation that enforces the
exact cap inside its own `embed`: the prepared string reaches that `embed` already lengthened.
Keeping `embed` the sole abstract method is a backward-compatibility choice on a published crate;
an implementor that caps text should size that guard for the prepared length or override
`embed_with_role` to reach its backend directly. Both in-crate implementors override it. The
default also cannot create role-separated cache entries by itself: that behavior comes from
`CachedEmbeddingService` supplying its role tag on the key. `EmbeddingRole::Generic` also has its
own tag, so all three role paths receive distinct cache keys even when their resulting text is
identical.

`model_config` defaults to the model's native dimension. A service that has selected an MRL
dimension overrides it so a caching wrapper hashes the actual output space, not merely the model
variant. `supports_model` is a capability query and `name` is a static implementation label;
neither replaces a caller's own model/index compatibility checks.

`NativeEmbeddingService::with_bge_small_directory` reports the canonical BGE-small width (384)
through `model_config`, while its vectors use the supplied checkpoint's hidden size. When that
size differs, use the returned vectors' length to size the index.

## NativeEmbeddingService implementation notes

The native service contains an `Arc<OnceLock<Result<LoadedModel, String>>>` together with one
`ModelConfig`. It delegates BERT-family and Qwen inference to `lattice-inference`, using local
SIMD-capable kernels and safetensors rather than an external runtime. The wrapped model types
already satisfy the service's `Send + Sync` requirements, so the wrapper adds no manual unsafe
thread-safety implementation.

The first preload or embedding request checks the lock and otherwise starts a thread that runs
`OnceLock::get_or_init`. No async runtime is needed. The thread keeps its own clone of the lock if the
awaiting future is dropped, so cancellation cannot reset an in-progress load.
Concurrent callers share the same initializer; both a successful load and a loading failure are
memoized for the service lifetime. `ensure_loaded` exercises that sequence without encoding text,
which makes it suitable for an explicit download/load warm-up.

The BERT path calls `encode_batch` once after selecting CLS pooling for BGE or masked mean pooling
for E5 and MiniLM. The Qwen path calls its own `encode_batch` once, and texts in Qwen's model-local
cache are not computed again. Encoding holds the thread that polls the future until the batch is
done. The persistent Qwen cache described above is separate from this
wrapper's LRU.

## CachedEmbeddingService cache-hit behavior

The wrapper keeps the caller's text, performs its local request-bound checks against that text,
and then either bypasses a disabled cache or computes keys from the caller text, effective model
configuration, and role. It gathers every LRU hit before deciding whether to call the inner
service. A full hit returns immediately and never invokes the inner service.

Consequently, the wrapper cannot enforce an inner service's model selection, authorization, or
other service-specific validation on a full hit. With at least one miss it delegates only the
misses through the prevalidated role hook; the wrapped service applies the role instruction and
performs service-specific checks, such as the native configured-model check, before loading or
encoding them. Native and nested cache services do not repeat the caller-bound validation the
wrapper already completed. An unknown implementation reaches its existing public role method
instead, preserving custom behavior even when that method repeats validation. The wrapper rejects a
mismatched number of returned vectors before insertion, which prevents a partial `zip` from losing
original result positions.
