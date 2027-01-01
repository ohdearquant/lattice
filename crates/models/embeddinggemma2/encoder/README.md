# lattice-encoder-embeddinggemma2

The CPU text encoder for EmbeddingGemma 2. It uses the Rust standard library and
[`lattice-encoder`](../../../encoder/README.md), which has no dependencies. It produces one vector of 512 numbers per text.
The [decision](../../../../docs/decisions/EMB-embedding/0009-embeddinggemma-2-without-packages/ADR.md) sets the checks for
publication. This crate is under development.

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

Keep the model open and pass raw text to `embed`. Each call runs on its caller. The caller controls the number of
simultaneous requests, the bytes per request and the stop check. Share the same encoder across threads. A failed or
stopped batch returns no rows. The stop check runs before every layer.

Use `Role::Query` to search and `Role::Passage` for text to be found. The encoder prepends `task: search result | query:`
or `title: none | text:`, then a space. The prefix and both boundary marks count toward the 2,048-piece limit. Call
`count` for the full length. Split longer texts in the application. The encoder rejects blank or overlong inputs.

`embed` takes the mean in f32, keeps the first 512 components and divides by their length, computed in order in f64.
`means` returns the 512 components before division. An application using `means` must perform this last step once.
Compare the whole `identity()` before mixing rows in an index.

`PrivateFile` reads the entire file to check its digest and keeps the word rows in the file. Prevent changes and
truncation from before opening until the last request finishes. If the host cannot protect the file, `Snapshot` retains
the checked word bytes in memory and closes the file. This costs another 268,435,456 bytes. Both forms retain the
matrices in BF16, expand a few columns at a time and use f32 for the products. The two position tables together take
6 MiB and are computed once per open model.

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
