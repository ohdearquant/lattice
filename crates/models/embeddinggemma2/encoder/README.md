# lattice-encoder-embeddinggemma2

The CPU text encoder for EmbeddingGemma 2. It uses the Rust standard library and
[`lattice-encoder`](../../../encoder/README.md), which has no dependencies. It produces one vector of 512 numbers per text.
The [decision record](../../../../docs/decisions/EMB-embedding/0009-embeddinggemma-2-without-packages/ADR.md) gives the
reasons and the limits. The API is unstable.

## Open and use a converted file

Supply a fresh SHA-256 state from the application. The installation must provide the trusted length and SHA-256 of the
converted file independently of the file being opened.

```rust,no_run
use lattice_encoder_embeddinggemma2::{Role, Sha256, StrictEncoder, WordStorage, pin};

fn query(
    file: std::fs::File,
    bytes: u64,
    digest: [u8; 32],
    hash: impl Sha256,
) -> Result<(), Box<dyn std::error::Error>> {
    let model = StrictEncoder::open(file, pin(bytes, digest), WordStorage::PrivateFile, hash)?;
    let batch = model.embed(Role::Query, &["team dinner Friday"], || false)?;
    assert_eq!(batch.rows[0].tokens, 12);
    assert_eq!(batch.rows[0].vector.len(), 512);
    Ok(())
}
```

Keep the model open and pass raw text to `embed`. The plain call runs on its caller. The caller controls the number of
simultaneous requests, the bytes per request and the stop check. Share the same encoder across threads. A failed or
stopped batch returns no rows. The stop check runs before every layer.

Use `Role::Query` to search and `Role::Passage` for text to be found. The encoder prepends `task: search result | query:`
or `title: none | text:`, then a space. The prefix and both boundary marks count toward the 2,048-piece limit.

The raw text may have up to 190,278 UTF-8 bytes (`MAX_INPUT_BYTES`). Each of the 2,046 pieces left after the two marks
can cover at most 93 bytes. The prefix uses some of that space. All calls, including `count`, return
`RequestError::TooManyBytes` with the byte length above that bound, before checking for blank input or tokenizing.
Within this bound `count` gives the full piece count even when it exceeds 2,048. With `Role::Query` and `Role::Passage`
the other calls refuse such a text with `RequestError::TooLong` and that count, and the application splits it.

With `Role::PassageStart` they read the beginning of a longer passage: the first 2,047 pieces, the prefix among them, and
the closing mark. Every row says how many pieces were read (`tokens`) and how many the whole text has (`total`), so the
application sees what was left out. A passage that fits gets the same vector as with `Role::Passage`.

The [reference attention layer](https://github.com/huggingface/transformers/blob/bca8e2bce57fcb10b418a54c37b8585d35449c16/src/transformers/models/embedding_gemma2/modeling_embedding_gemma2.py#L327)
sets the score scale to 1.0 for both head widths. The converter keeps the original query and key weights.

`embed` adds the output rows in f64 and rounds each sum to f32 once. It takes the mean, keeps the first 512 components and
divides by their length, computed in order in f64. `means` returns the 512 components before division. An application using `means` must perform this last step once.
Compare the whole `identity()` before mixing rows in an index.

`PrivateFile` reads the entire file to check its digest and keeps the word rows in the file. Prevent changes and
truncation from before opening until the last request finishes. If the host cannot protect the file, `Snapshot` retains
the checked word bytes in memory and closes the file. This costs another 268,435,456 bytes. Both forms retain the
matrices in BF16, expand a few columns at a time and use f32 for the products. The two position tables together take
6 MiB and are computed once per open model.

## Run the layers over your own rows

`TextLayers` is for a program that reads the published checkpoint itself or puts other rows, such as image rows, between
the words. `TextLayers::read` asks for the tensors by name and shape and lends the memory for their values. One large tensor
it asks for in 24 parts, so it also names the first value it wants. `sums` adds up
the output rows in the first 1 to 768 columns, and `states` returns every row. Equal rows give the bits of `StrictEncoder`. A call takes any number of
rows. The model is published for up to 8,192 tokens, and the 2,048 of `StrictEncoder` are a limit of that entry only. For
more than 2,048 rows the position tables are computed for the call. `lattice-model-embeddinggemma2` runs text on the CPU
this way, and its GPU layers read the same matrices.

## Borrow threads for one text

`embed_parallel(role, texts, &workers)` and `means_parallel(role, texts, &workers)` apply the same checks and return the
same bits as their plain forms. The application implements `Workers`. Its width includes the submitter. A width of one
keeps all work on the caller. A width of zero stops the request. Up to seven additional threads can help.

A matrix unit does the work of several threads, so on a processor that has one the caller runs each text alone. On any
other processor the rows of the text are cut into blocks. In every layer each block first makes its queries, keys and
values. Once all of them are there, each block attends to them and finishes its rows. A thread takes the next block when
it is done with one. Each sum belongs to one thread, which adds its terms in the order of the plain form.

The host can use `std::thread::Builder::spawn_scoped` to start the borrowed action. Start it on a separate thread and
return the handle immediately. A refused start leaves work to the caller. The threads finish before the next text
starts. A panic on a worker is resumed on the submitter.

`running()` must be quick and safe to call concurrently. A false result before a block stops the whole batch. For a
deadline shared by several requests, each host can check the same stop flag.

`TextLayers::sums_parallel` and `TextLayers::states_parallel` take the same `Workers` for your own rows.

Call `extra_workspace(count, width)` with a wrapped token count. The additional arrays need at most
`shared + helpers * each` bytes, and `helpers` is zero where the caller runs alone. Account separately for the host's thread stacks, scheduling records and allocator
overhead. Different simultaneous requests have their own working storage and share the one verified model.

## Convert the model

From the workspace root, use a directory with the original `tokenizer.json` and `model.safetensors` from the exact
[model revision](https://huggingface.co/google/embeddinggemma-2/tree/f9972ac22e696a105c482202646979e33e4b5a1e).
Keep both files unchanged throughout conversion. The destination must be new.

```sh
cargo run --locked --release -p lattice-model-embeddinggemma2 --example convert_embeddinggemma2_encoder -- MODEL_DIR OUTPUT
```

The converter verifies both source digests. The optional `write` feature takes the vocabulary, ordered merges and
original BF16 tensor views. It writes one versioned file with little-endian values. Only the conversion tool needs
JSON and Safetensors readers. The crate contains no model weights.

Google publishes the [weights under Apache 2.0](https://huggingface.co/google/embeddinggemma-2/blob/f9972ac22e696a105c482202646979e33e4b5a1e/README.md).
Follow the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy) when deploying them.

## Crate reference

The sections below are generated by `scripts/crate-readme.py` from the source tree and are refreshed after pushes to `main`. Text between the `generated` markers is overwritten; edit the source or the script instead.

<!-- generated:facts:begin -->

### Facts

- Version: `0.25.0`
- Minimum supported Rust version: `1.93`
- Edition: `2024`
- License: `MIT OR Apache-2.0`
- crates.io: <https://crates.io/crates/lattice-encoder-embeddinggemma2>
- API documentation: <https://docs.rs/lattice-encoder-embeddinggemma2>

<!-- generated:facts:end -->

<!-- generated:layout:begin -->

### Source layout

The tracked files under `src/`; each Rust file shows the first sentence of its `//!` module documentation.

<details>
<summary><code>src/</code>: 12 files</summary>

- `file.rs`: Little-endian, no gaps.
- `layers.rs`: The text tower consumes scaled input rows and returns the sum for the strict mean.
- `layers/`
  - `attention.rs`: Bidirectional grouped attention.
  - `numbers.rs`: Fixed arithmetic for a model whose output space is shared across machines.
  - `team.rs`: One text on several threads, for a processor without a matrix unit.
  - `tests.rs`: Test-only arithmetic references for the text tower.
- `lib.rs`: EmbeddingGemma 2 text embeddings, with no outside packages.
- `rows.rs`: The text layers over input rows the caller prepared, for a program that reads the published checkpoint itself or puts other rows, such as image rows, between the words.
- `tensors.rs`: The text tensors of the published checkpoint, in the order the layers use them.
- `tests.rs`
- `tokenizer.rs`: A merge can cross a space.
- `write.rs`: Conversion of the pinned source pair.

</details>

Targets declared by the manifest, including the ones Cargo discovers by directory:

- lib (1): `lattice_encoder_embeddinggemma2`

<!-- generated:layout:end -->

<!-- generated:stats:begin -->

### Statistics

Rust lines by kind (code, comment, blank; doc comments count as comment), test functions (`#[test]` and `#[<runtime>::test]` attributes), items declared `pub` (not `pub(crate)`; reachability through private modules is not resolved) and occurrences of the `unsafe` keyword outside comments and strings.

| Area   | Files | Code | Comment | Blank | Tests | `pub` items | `unsafe` |
| ------ | ----- | ---- | ------- | ----- | ----- | ----------- | -------- |
| `src/` | 12    | 2812 | 185     | 199   | 26    | 26          | 0        |
| total  | 12    | 2812 | 185     | 199   | 26    | 26          | 0        |

Other tracked files (the README excluded):

| Extension | Files | Size  |
| --------- | ----- | ----- |
| `.toml`   | 1     | 546 B |

<!-- generated:stats:end -->

<!-- generated:docs:begin -->

### In-crate documentation

No Markdown files besides this README.

<!-- generated:docs:end -->

<!-- generated:features:begin -->

### Features

Default set: empty. Each description is the first sentence of the comment above the feature in `Cargo.toml`.

- `write`: Enables nothing.

<!-- generated:features:end -->

<!-- generated:dependencies:begin -->

### Workspace dependencies

- Depends on: `lattice-encoder`
- Used by: `lattice-model-embeddinggemma2`
- Used in tests by: `lattice-model-embeddinggemma2`

<!-- generated:dependencies:end -->

<!-- generated:adrs:begin -->

### Architecture decisions

ADRs under `docs/adr/` and `docs/decisions/` that name `lattice-encoder-embeddinggemma2` or `crates/models/embeddinggemma2/encoder/`:

- [EMB0009: EmbeddingGemma 2 with no outside packages](../../../../docs/decisions/EMB-embedding/0009-embeddinggemma-2-without-packages/ADR.md)

<!-- generated:adrs:end -->

<!-- generated:benchmarks:begin -->

### Benchmarks

No CI benchmark data for this crate: `bench-update.yml` records only `lattice-embed` `simd`, `lattice-inference` `elementwise_cpu_bench`.

<!-- generated:benchmarks:end -->
