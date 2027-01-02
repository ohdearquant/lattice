# lattice-encoder-e5-small

The multilingual-e5-small sentence encoder on the CPU, with the Rust standard library alone. It is for applications that
accept no outside packages. One call turns one text into a vector of 384 numbers and length 1. Its only dependency is
[`lattice-encoder`](../../../encoder/README.md), which has none.

```rust,no_run
use lattice_encoder_e5_small::{Encoder, Role};

fn main() -> Result<(), lattice_encoder_e5_small::Error> {
    let encoder = Encoder::open(std::fs::File::open("multilingual-e5-small.lattice")?)?;
    let question = encoder.encode(Role::Query, "where is the harbour at night?")?;
    let document = encoder.encode(Role::Passage, "A lighthouse shows the way in.")?;
    let score: f32 = question.iter().zip(&document).map(|(a, b)| a * b).sum();
    println!("{score}");
    Ok(())
}
```

- **The same vector everywhere.** One model file and one text give the same bits on every thread. Between two kinds of
  processor each number agrees within 2e-6. Those measured so far give equal bits.
- **One model file.** The crate reads a converted file, not the published ones. See
  [Making the model file](#making-the-model-file).
- **The caller owns threads, digests and logs.** Several threads can share one encoder. Check the digest of the model
  file before you open it: the crate finds wrong sizes, but not a changed weight.
- **Long texts are cut** after 510 word pieces, the prefix among them. `Encoder::pieces` counts the pieces before the
  cut.
- **Spaces at the end of a text are ignored**, as in the SentencePiece model that E5 was trained with. The published
  `tokenizer.json` adds one piece for them when Hugging Face's `tokenizers` reads it, so the two differ for such texts.

## Making the model file

Download `model.safetensors` and `tokenizer.json` of
[multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) into one directory. Then run this in the
repository, with the revision of the model that you downloaded as the last argument:

```sh
cargo run --release -p lattice-model-bert --example convert_encoder -- MODEL_DIR multilingual-e5-small.lattice 614241f6
```

The same two files give the same bytes on every machine. The new file carries the SHA-256 of both. The converter refuses
weights that half precision cannot hold exactly, and it never replaces an existing file.

## Stored vectors

Convert the checkpoint outside your application. Add `crates/models/bert/encoder` from this checkout as a path
dependency and leave the `write` feature off. At startup, open the file once using a `Pin` obtained independently and a fresh `Sha256` state.
`StrictEncoder::open` checks length, digest, source hashes, label, width and prefixes. Share one encoder across requests.

```rust,no_run
use lattice_encoder_e5_small::{Pin, Role, Sha256, StrictEncoder, WordStorage};

fn run(
    file: std::fs::File,
    pin: Pin<'_>,
    storage: WordStorage,
    sha256: impl Sha256,
) -> Result<(), Box<dyn std::error::Error>> {
    let encoder = StrictEncoder::open(file, pin, storage, sha256)?;
    let saved = encoder.embed(Role::Passage, &["The lease is in drawer three."], || false)?;
    let query = encoder.embed(Role::Query, &["Where is the lease?"], || false)?;
    let q = &query.rows[0].vector;
    let score: f32 = saved.rows[0].vector.iter().zip(q).map(|(d, q)| d * q).sum();
    println!("{score}");
    Ok(())
}
```

- **Pass raw text.** The encoder adds the role prefix once. Bound input bytes and concurrent requests in the host.
- **Nothing is cut.** One blank text or a text over 512 tokens rejects the whole batch with its index. `count` and
  each row's `tokens` include the prefix and both boundary marks.
- **Normalize once.** `embed` returns unit vectors. If your store applies L2 normalization, call `means` for both roles.
  Pass each row's `values` to the store. Sum the squares in component order in `f64`, take the square root, divide each
  value by that length in `f64` and round each quotient to `f32`.
- **Cancellation discards the batch.** Both calls check for a stop before tokenizing each text, before reading its word
  rows, between layers and before returning. A layer in progress finishes first.
- **Save the batch's `Identity`.** Compare vectors only when all fields match. Keep vectors from `Encoder::encode` in a
  separate space because its normalization can give different final bits.
- **Choose the word storage at startup.** `WordStorage::PrivateFile` reads rows on demand. Prevent writes and
  truncation from before opening the file through its last use. A read-only handle alone cannot ensure this.
  Otherwise use `WordStorage::Snapshot`. It keeps the verified rows in memory (192,028,416 bytes for this model).

The crate builds on Unix systems. For other models or automatic downloads, use
[`lattice-embed`](https://crates.io/crates/lattice-embed).

What the crate promises and why is in
[EMB0001](https://github.com/ohdearquant/lattice/blob/main/docs/decisions/EMB-embedding/0001-encoder-without-packages/ADR.md).

## Crate reference

The sections below are generated by `scripts/crate-readme.py` from the source tree and are refreshed after pushes to `main`. Text between the `generated` markers is overwritten; edit the source or the script instead.

<!-- generated:facts:begin -->

### Facts

- Version: `0.25.0`
- Minimum supported Rust version: `1.93`
- Edition: `2024`
- License: `MIT OR Apache-2.0`
- Not published to crates.io (`publish = false`)

<!-- generated:facts:end -->

<!-- generated:layout:begin -->

### Source layout

The tracked files under `src/`; each Rust file shows the first sentence of its `//!` module documentation.

- `file.rs`: The model file.
- `forward.rs`: The layers of the encoder, for one text.
- `gelu.rs`: The exact GELU: `x` times the chance that a standard normal value lies below `x`.
- `lib.rs`: The multilingual-e5-small sentence encoder on the CPU, with no outside packages.
- `tests.rs`
- `tokenizer.rs`: SentencePiece for multilingual-e5-small.
- `write.rs`: Writing a model file.

Targets declared by the manifest, including the ones Cargo discovers by directory:

- lib (1): `lattice_encoder_e5_small`

<!-- generated:layout:end -->

<!-- generated:stats:begin -->

### Statistics

Rust lines by kind (code, comment, blank; doc comments count as comment), test functions (`#[test]` and `#[<runtime>::test]` attributes), items declared `pub` (not `pub(crate)`; reachability through private modules is not resolved) and occurrences of the `unsafe` keyword outside comments and strings.

| Area   | Files | Code | Comment | Blank | Tests | `pub` items | `unsafe` |
| ------ | ----- | ---- | ------- | ----- | ----- | ----------- | -------- |
| `src/` | 7     | 2440 | 220     | 162   | 29    | 17          | 3        |
| total  | 7     | 2440 | 220     | 162   | 29    | 17          | 3        |

Other tracked files (the README excluded):

| Extension | Files | Size  |
| --------- | ----- | ----- |
| `.toml`   | 1     | 652 B |

<!-- generated:stats:end -->

<!-- generated:docs:begin -->

### In-crate documentation

No Markdown files besides this README.

<!-- generated:docs:end -->

<!-- generated:features:begin -->

### Features

Default set: empty. Each description is the first sentence of the comment above the feature in `Cargo.toml`.

- `write`: The function that writes a model file. Enables nothing.

<!-- generated:features:end -->

<!-- generated:dependencies:begin -->

### Workspace dependencies

- Depends on: `lattice-encoder`
- Used by: no other crate in this workspace
- Used in tests by: `lattice-model-bert`

<!-- generated:dependencies:end -->

<!-- generated:adrs:begin -->

### Architecture decisions

ADRs under `docs/adr/` and `docs/decisions/` that name `lattice-encoder-e5-small` or `crates/models/bert/encoder/`:

- [EMB0001: A sentence encoder with no outside packages](../../../../docs/decisions/EMB-embedding/0001-encoder-without-packages/ADR.md)
- [KRN0004: Accuracy and bad numbers in the kernels](../../../../docs/decisions/KRN-kernels/0004-accuracy-and-bad-numbers/ADR.md)

<!-- generated:adrs:end -->

<!-- generated:benchmarks:begin -->

### Benchmarks

No CI benchmark data for this crate: `bench-update.yml` records only `lattice-embed` `simd`, `lattice-inference` `elementwise_cpu_bench`.

<!-- generated:benchmarks:end -->
