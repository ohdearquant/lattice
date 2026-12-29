# Q4 and QuaRot Quantization Workflow

Start with plain Q4 for a smaller local Qwen3.5 model. To try QuaRot, make a second
copy from the **same original** and measure both on the same text. The converters
run on CPU. Loading Q4 for chat, serving or perplexity requires a Metal build on macOS.

| Goal                                   | Tool                                 | What success establishes                                  |
| -------------------------------------- | ------------------------------------ | --------------------------------------------------------- |
| Save weights in 4 bits where supported | `quantize_q4`                        | A plain Q4 copy was written                               |
| Rotate before quantization             | `quantize_quarot`                    | The rotation passed a numerical check before quantization |
| Check files and estimate memory        | `lattice doctor`                     | The copy passed preflight for this configuration          |
| Compare prediction quality             | `eval_perplexity` with both Q4 paths | The recorded difference fell below the chosen threshold   |

## Choose a source and destination

With the download-enabled CLI, `lattice pull qwen3.5-0.8b` installs or verifies the
pinned snapshot. Keep the entire original folder. You need its `tokenizer.json` to
open the copies. The examples below use the standalone converters so you can choose
where to write.

**If you prefer model names**, `lattice quantize qwen3.5-0.8b --to q4 --dry-run`
previews plain Q4. Use `--to q4-quarot --seed 42 --dry-run` for QuaRot. The named
command accepts `qwen3.5-0.8b` and `qwen3.5-2b`, verifies the cached snapshot and
takes a decimal seed only for QuaRot. Omit `--dry-run` to create a sibling named
`NAME-q4` or `NAME-quarot-q4`. An existing destination blocks that command even
if empty. See [ADR 063](adr/ADR-063-serving-architecture.md).

For the standalone examples, start in the repository root and use the same terminal
throughout. Stop if a command fails. Adjust `MODEL_DIR` for an existing local
checkpoint with `config.json`, `tokenizer.json` and either `model.safetensors` or
its shard index and shards.

```bash
MODEL_DIR="${LATTICE_MODEL_CACHE:-$HOME/.lattice/models}/qwen3.5-0.8b"
SCRATCH_DIR="$(mktemp -d "${TMPDIR:-/tmp}/lattice-q4.XXXXXXXX")"
Q4_DIR="${SCRATCH_DIR:?}/qwen3.5-0.8b-q4"
ROTATED_DIR="$SCRATCH_DIR/qwen3.5-0.8b-q4-quarot"
```

Both standalone converters accept a new or empty directory. Keep it separate from
the input. For another attempt, inspect any partial output and choose a fresh
directory. A preview skips the write and destination checks.

## Make a plain Q4 copy

```bash
cargo build --release -p lattice-serve --bin quantize_q4
./target/release/quantize_q4 \
  --model-dir "$MODEL_DIR" \
  --output-dir "$Q4_DIR"
```

The copy contains `.q4` and `.f16` tensors, an array in `quantize_index.json` and
the original `config.json`. On Qwen3.5-0.8B, a [sample conversion](cli-tools.md#quantize_q4)
wrote 271 Q4 and 217 F16 tensors. The tensor payload was 31.3% of its original size.
To use this copy now, [check it and open it](#check-the-copy-and-open-it).

## Optional QuaRot comparison

QuaRot spreads outliers across channels using a seeded Hadamard rotation.
Version 0 targets dense Qwen3.5 text models with a supported power-of-two hidden
size. Budget about 13 GiB for 0.8B or 29 GiB for 2B, plus room for the system and
other apps. Even `--dry-run` loads the weights and checks the rotation.

```bash
cargo build --release -p lattice-serve --bin quantize_quarot
./target/release/quantize_quarot \
  --model-dir "$MODEL_DIR" \
  --output-dir "$ROTATED_DIR" \
  --seed 0xC0FFEE
```

Record the seed. The standalone tool accepts a decimal or hexadecimal `u64`
with optional underscores. Before quantizing, it compares logits
from the original and rotated models. By default it uses four probe tokens (`--num-probe-tokens`) and
requires a maximum absolute difference at most `1e-5` (`--tolerance`). In an earlier
0.8B run with this seed, the maximum difference was `7.017e-14`. A failed check
stops before the converter writes weights. A later file error can leave partial output.

Keep all files together. The converter writes its own `config.json` with
`quarot_rotation_seed` and records `quarot_seed` in the object-form index.
If the source tied its input embeddings to the output head, the converter
materializes a separate head and updates the config. Replacing that config with
the original would discard these changes.

The rotated copy omits the vision tower. Multi-token prediction tensors, when
present, stay in F16 without rotation. The converter also saves normalization
weights from before fusion. Its `Kept (F16)` count includes auxiliary F32 vectors,
so it cannot be used as a count of `.f16` files.

### Measure the difference

A fresh rotated copy starts `unpromoted`. Lower perplexity (PPL) means the model
predicted the test text more accurately. Compare copies with the same source,
tokenizer, corpus, window and stride.

**This command changes the rotated copy.** When both scores are available, it
records the result in the rotated `quantize_index.json`, replacing any previous
decision even on a failed quality check. Use a disposable copy for trials. To
measure without recording a decision, run one Q4 target per invocation.

```bash
cargo build --release -p lattice-inference --bin eval_perplexity --features f16,metal-gpu
./target/release/eval_perplexity \
  --q4-dir "$Q4_DIR" \
  --quarot-q4-dir "$ROTATED_DIR" \
  --tokenizer-dir "$MODEL_DIR" \
  --corpus-file docs/bench_results/wiki.test.raw \
  --max-tokens 4096 --json
```

Compute **rotated PPL minus plain PPL**. The default rule is a strict difference
below `0.5`. A change of `+0.49` passes despite being slightly worse. Exactly
`+0.50` fails. Use a finite `--delta-threshold` to set another cutoff.

| Outcome                       | Saved state                                             | Exit |
| ----------------------------- | ------------------------------------------------------- | ---- |
| Difference below cutoff       | `promoted`                                              | 0    |
| Difference at or above cutoff | `rejected`                                              | 1    |
| Could not load, score or save | Inspect the error and file before relying on a decision | 1    |

With `--json`, look for `@@lattice` lines with `ev` set to `perplexity` and labels
`q4` and `quarot`. They include `ppl`, `nll`, `tokens`, `windows` and `ms`. `--label` overrides the default labels. Human
summaries also go to standard output. Use the recorded verdict for close calls
because the printed scores are rounded. Keep the corpus and settings with the
result. The index records scores, difference and threshold but omits the text.

### Interpret a sample

An earlier 4,096-token smoke test scored 4,095 predictions in 15 windows. Plain
Q4 scored 18.349821 and QuaRot scored 20.608386. The reported difference of
+2.258565 failed the default threshold.

A separate [published 2,048-token comparison](bench_results/perplexity.tsv) reports
16.589166 and 19.007144, a difference of +2.417978. Small samples can vary.
[ADR 044](adr/ADR-044-quarot-rotated-quantization.md) records the corrected result
and [#703](https://github.com/ohdearquant/lattice/issues/703) tracks further work.
The plain Q4 regression check in CI compares one score with a fixed reference
and an absolute tolerance. It cannot establish the quality of a rotated copy.

### Other scoring options

- Use `--model-dir` for a CPU safetensors baseline or `--metal-model-dir` for
  Metal safetensors. Each uses the tokenizer in that directory. Both Q4 modes
  require `--tokenizer-dir`.
- `--window` defaults to 512 and `--stride` to 256. For Metal, `--max-cache-len`
  must cover a window and defaults to the larger of 4096 and the window length.
- Use a manageable UTF-8 corpus. The evaluator reads and tokenizes it before
  applying `--max-tokens`. Omit that flag to score the full text.
- Score the base model without an adapter. `eval_perplexity` rejects
  `--random-lora-rank` before loading the corpus or model. `--quarot-seed`
  and `--lora-scale` alone have no effect on the score.
- The evaluator acquires the machine's GPU measurement lock internally for each
  Metal run. Avoid taking the same lock around the command.

## Check the copy and open it

`lattice doctor` checks the weight inventory and estimates memory for weights and
the key/value cache. A missing `config.json` is an error. Check the selected path
and rebuild an incomplete copy from the original. Confirm quality with a real
generation test.

Qwen3.5 Q4 on Metal has a window of 4,096 tokens by default, and `lattice chat`
always uses it. Pass `--max-context 16384` to `lattice serve` or `chat_metal` for a
larger window, up to the model's position limit. Check stderr for the effective window.
A larger window reserves more KV memory. `lattice doctor --context 16384` estimates it.

Build the CLI with Metal support. For a rotated copy, use `"$ROTATED_DIR"` in
place of `"$Q4_DIR"` in both commands of the chosen pair. Keep the original tokenizer.

```bash
cargo build --release -p lattice-serve --bin lattice --features f16,metal-gpu
```

For interactive chat, start only after a successful preflight.

```bash
./target/release/lattice doctor --model "$Q4_DIR" --tokenizer-dir "$MODEL_DIR" &&
./target/release/lattice chat --model "$Q4_DIR" --tokenizer-dir "$MODEL_DIR"
```

To serve the copy locally instead, run the next pair. Stop the server with Control-C.

```bash
./target/release/lattice doctor --model "$Q4_DIR" --tokenizer-dir "$MODEL_DIR" &&
./target/release/lattice serve --model "$Q4_DIR" --tokenizer-dir "$MODEL_DIR" \
  --host 127.0.0.1 --port 8080
```

`Result: NOT READY` stops the sequence. Read the reported reasons before retrying.
An HTTP server can still start with embeddings disabled. Check startup diagnostics
before trying the [HTTP endpoints](serve-http-api.md).

### Reading an older index

`lattice_inference::quant::q4_manifest` provides a bounded reader for
`quantize_index.json`. If the file is absent, `doctor` can scan the directory
and the rotation loader can consult the legacy config seed. An unreadable,
oversized or malformed index is an error.

For inventory, `doctor` accepts both a bare array and an object containing
`tensors`. It needs only a name and file per entry. The rotation loader checks the
full object format before using its seed. An older `doctor` may report
`invalid type: map, expected a sequence` on a rotated copy. See
[#626](https://github.com/ohdearquant/lattice/issues/626) and
[#627](https://github.com/ohdearquant/lattice/issues/627).
