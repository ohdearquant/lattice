# lattice-encoder

The multilingual-e5-small sentence encoder on the CPU, with the Rust standard library alone. It is for applications that
accept no outside packages. One call turns one text into a vector of 384 numbers and length 1.

```rust,no_run
use lattice_encoder::{Encoder, Role};

fn main() -> Result<(), lattice_encoder::Error> {
    let encoder = Encoder::open(std::fs::File::open("multilingual-e5-small.lattice")?)?;
    let question = encoder.encode(Role::Query, "where is the harbour at night?")?;
    let document = encoder.encode(Role::Passage, "A lighthouse shows the way in.")?;
    let score: f32 = question.iter().zip(&document).map(|(a, b)| a * b).sum();
    println!("{score}");
    Ok(())
}
```

- **The same bits everywhere.** One model file and one text give the same vector on every processor and thread.
- **One model file.** The crate reads a converted file, not the published ones. The feature `write` has the writer.
- **The caller owns threads, digests and logs.** Several threads can share one encoder. Check the digest of the model
  file before you open it: the crate finds wrong sizes, but not a changed weight.
- **Long texts are cut** after 510 word pieces, the prefix among them. `Encoder::pieces` counts the pieces before the
  cut.

It builds on Unix systems. For other models, for downloads and for the fastest path on macOS, use
[`lattice-embed`](https://crates.io/crates/lattice-embed).

What the crate promises and why is in
[EMB0001](https://github.com/ohdearquant/lattice/blob/main/docs/decisions/EMB-embedding/0001-encoder-without-packages/ADR.md).
