# CLI Tool Walkthroughs

Use these examples to convert a Qwen3.5 checkpoint, try Metal chat, score a text sample
or time a LoRA mixture. Start in the repository root. Use one shell and stop at the first
error. The Metal examples assume macOS with an Apple GPU.

The transcripts show earlier local runs on one Apple Silicon machine. Model output,
latency, throughput and perplexity can vary. Use `make bench-compare` for performance
comparisons. For the difference between plain Q4 and QuaRot and a worked quality check,
see [Q4 and QuaRot](q4-quantization.md).

## Conventions used below

Start with the original `qwen3.5-0.8b` snapshot. With the download-enabled CLI,
`lattice pull qwen3.5-0.8b` installs it or verifies the cached files. If your model is
elsewhere, adjust `MODEL_DIR`. Give each conversion a fresh destination.

```bash
MODEL_DIR="${LATTICE_MODEL_CACHE:-$HOME/.lattice/models}/qwen3.5-0.8b"
SCRATCH_DIR="$(mktemp -d "${TMPDIR:-/tmp}/lattice-cli-tools.XXXXXXXX")"
Q4_DIR="${SCRATCH_DIR:?}/qwen3.5-0.8b-q4"
```

In the transcripts, `<model-dir>` is the original directory and `<q4-dir>` is the new copy.

## The `lattice` command

| Task                          | Command                                                                |
| ----------------------------- | ---------------------------------------------------------------------- |
| Download or verify a model    | `lattice pull <name>`                                                  |
| See what is in the cache      | `lattice list`, `lattice info <name>`                                  |
| Chat                          | `lattice chat <name>` or `lattice chat --model <dir>`                  |
| Serve over HTTP               | `lattice serve --model <dir>`                                          |
| Make a 4-bit copy             | `lattice quantize <name> --to q4`                                      |
| Generate offline on the CPU   | `lattice generate --model <dir> --prompt-file <file> --max-tokens <n>` |
| Rank fixed answers on the CPU | `lattice score --model <dir> --prompt-file <file>`                     |
| Embed one text                | `lattice embed --model <dir> --text <text>`                            |
| Forecast time series          | `lattice forecast --model <dir> --input <file>`                        |
| Check memory and files        | `lattice doctor --model <dir>`                                         |

`generate` and `score` need `--raw` for Qwen3.5. `lattice <command> --help` has examples for each command. The rest of this page covers the standalone tools.

## Which binary do I want?

| Binary               | Purpose                                                         | Platform            |
| -------------------- | --------------------------------------------------------------- | ------------------- |
| `quantize_q4`        | Convert a BF16/F16 safetensors checkpoint to Q4_0               | any                 |
| `chat_metal`         | Interactive chat / JSON one-shot / JSON serve loop on Metal GPU | macOS + `metal-gpu` |
| `ppl_metal`          | Perplexity scoring of a corpus on Metal GPU                     | macOS + `metal-gpu` |
| `bench_lora_mixture` | CPU blend-latency + GPU decode benchmark for LoRA mixtures      | macOS + `metal-gpu` |

See [Q4 and QuaRot](q4-quantization.md) for `quantize_quarot`, `eval_perplexity` and
`lattice doctor`, and [inference usage](inference-usage.md) for generation.

---

## `quantize_q4`

### What it does

`quantize_q4` processes one tensor at a time. It writes large projections, the token
embeddings and the language model head as Q4_0 (`.q4`). It keeps tensors such as biases
and `conv1d.weight` in `.f16` files. The array in `quantize_index.json` lists each
tensor's name, file, shape, element count and quantization flag.

### Convert a local checkpoint

Use `model.safetensors` or `model.safetensors.index.json` with its shards. The writer
needs the original `config.json`. Keep `tokenizer.json` with the original for chat and
evaluation.

```bash
cargo build --release -p lattice-serve --bin quantize_q4
./target/release/quantize_q4 \
  --model-dir "$MODEL_DIR" \
  --output-dir "$Q4_DIR"
```

For a preview, add `--dry-run`. This still reads tensors and performs quantization. It
skips writing files and checking the output directory, so a successful preview says
nothing about whether you can save there. Both directory arguments are required.
Missing or unknown options, including `--help`, print usage and exit with status 1.

An earlier run on Qwen3.5-0.8B produced this summary in 17 seconds.

```text
Tensors processed: 488
  Quantized (Q4_0): 271
  Kept (F16):       217
Input size:   1.63 GB
Output size:  0.51 GB
Ratio:        3.20x  (31.3%)
```

The tool labels the sizes GB but divides by 2³⁰ (GiB). The ratio covers tensor data.
Allow extra disk space for file headers, the index and the config.

### Check the output

- **Directory occupied.** The standalone writer accepts a new or empty directory.
  Any entry, including a hidden file, blocks conversion. Never point it at the original.
  A failed run can leave a partial copy. Inspect it and use a fresh destination to retry.
- **Configuration missing.** A successful write includes the original `config.json`.
  A missing config stops the Qwen loader. Check the path and conversion result. Rebuild
  incomplete output and keep the generated config, particularly for QuaRot.
- **Tokenizer missing.** The converter leaves `tokenizer.json` in the original directory.
  Give `chat_metal`, `eval_perplexity` or `lattice` the original path with `--tokenizer-dir`.
  The [LoRA mixture benchmark](#bench_lora_mixture) needs a local copy for GPU decode.

---

## `chat_metal`

### What it does

`chat_metal` runs an interactive Qwen3.5 session by default. Use `--json --prompt`
for a single response or `--json --serve` for a warm process that accepts one JSON
request per line on standard input. Both JSON modes emit `@@lattice` events.

### When you'd use it

Manually exercising the Metal decode path: checking a Q4 conversion actually produces sane
text, benchmarking real tok/s at the CLI, testing a LoRA adapter, or as the subprocess Lattice
Studio drives for its own chat UI.

### Prerequisites

- macOS 14+ and a Metal GPU. Follow the [GPU measurement guidance](#gpu-measurements).
- Keep the original safetensors and Q4 copies in separate directories. The loader
  checks for safetensors before Q4 and needs the model's own `config.json`.
- For the tokenizer directory, `--tokenizer-dir` takes precedence over `--tokenizer`,
  then `LATTICE_TOKENIZER_DIR`, then the model directory.

```bash
cargo build --release -p lattice-inference --bin chat_metal --features f16,metal-gpu
```

### Flags

| Flag                                          | Default                                                      | Notes                                                                                                                                 |
| --------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------- |
| `--model <PATH-OR-NAME>`                      | `LATTICE_MODEL_DIR` env, else `~/.lattice/models/qwen3.5-2b` | Absolute/`~`-prefixed path used as-is; a bare name (one path component) resolves against `LATTICE_MODEL_CACHE` or `~/.lattice/models` |
| `--model-dir <DIR>`                           | none                                                         | Takes precedence over `--model` if both given                                                                                         |
| `--tokenizer-dir <DIR>` / `--tokenizer <DIR>` | model dir                                                    | Also settable via `LATTICE_TOKENIZER_DIR` env; needed when the model dir has no `tokenizer.json` of its own                           |
| `--prompt <TEXT>`                             | none                                                         | Required for one-shot `--json` mode; ignored in REPL/`--serve` mode                                                                   |
| `--max-tokens <N>`                            | 512                                                          |                                                                                                                                       |
| `--max-context <N>`                           | 4096                                                         | Window for prompt and generation together, up to the model maximum                                                                    |
| `--seed <N>`                                  | none (random)                                                |                                                                                                                                       |
| `--temperature <F>`                           | 0.7                                                          |                                                                                                                                       |
| `--top-k <N>`                                 | 50                                                           |                                                                                                                                       |
| `--top-p <F>`                                 | 0.9                                                          |                                                                                                                                       |
| `--repetition-penalty <F>`                    | 1.1                                                          |                                                                                                                                       |
| `--reasoning-budget <N>`                      | none                                                         | Only applied when `N > 0`                                                                                                             |
| `--lora <PATH>`                               | none                                                         | PEFT- or MLX-format `.safetensors` adapter; relative paths resolve against CWD                                                        |
| `--json`                                      | off                                                          | Emits `@@lattice gen_token`/`done`/`ready`/`error` NDJSON events instead of REPL text                                                 |
| `--serve`                                     | off                                                          | Requires `--json`; reads NDJSON requests from stdin instead of `--prompt`, keeps the model warm                                       |

`chat_metal` sets `GenerateConfig.grammar` to `None` for both one-shot and serve
requests. The `--json` flag controls the event format.

### Example sessions

Basic one-shot JSON mode against the BF16 checkpoint:

```bash
./target/release/chat_metal --model "$MODEL_DIR" \
  --prompt "Hi, tell me a fact about the ocean in one sentence." --max-tokens 24 \
  --temperature 0 --json
```

```
[chat_metal] Loading bf16 model from <model-dir>...
[chat_metal] bf16 model loaded in 0.7s
@@lattice {"ev":"gen_token","token":"\n\n","token_id":271,"done":false}
@@lattice {"ev":"gen_token","token":"The","token_id":760,"done":false}
...
@@lattice {"ev":"gen_token","token":"","done":true,"tok_s":102.6,"ttft_ms":52.3,"prompt_tokens":13,"gen_tokens":24,"total_ms":234}
[chat_metal] GPU Metal bf16: 13 prompt + 24 gen in 234ms = 102.6 tok/s | cache: FullRefill reused 0/13
```

A safetensors checkpoint is read, uploaded to the GPU and released one layer at a time, so the
process never holds the whole model as `f32` in memory.

Note the `model_format` the binary prints (`bf16` here) always reflects which loader path was
actually taken; a `q4` tag in this same event stream format means the Q4 loader ran instead, not
the BF16 one.

To chat with the converted weights, point the tokenizer at the original checkpoint.

```bash
./target/release/chat_metal \
  --model "$Q4_DIR" \
  --tokenizer-dir "$MODEL_DIR" \
  --prompt "Hi, tell me a fact about the ocean in one sentence." --max-tokens 24 --json
```

```
[chat_metal] Detected Q4 model directory: <q4-dir>
[chat_metal] Loading Q4 model...
[chat_metal] Q4 model loaded in 3.9s
@@lattice {"ev":"gen_token","token":"\n\n","token_id":271,"done":false}
...
@@lattice {"ev":"gen_token","token":"","done":true,"tok_s":21.9,"ttft_ms":487.4,"prompt_tokens":13,"gen_tokens":24,"total_ms":1098}
[chat_metal] GPU Metal q4: 13 prompt + 24 gen in 1098ms = 21.9 tok/s
```

This confirms `--tokenizer-dir` is the correct override, and also shows the `model_format` tag
flipping from `bf16` (previous run) to `q4` (this run) for the same underlying prompt.

JSON serve mode: model loads once, then one NDJSON request line is read from stdin per turn:

```bash
printf '{"prompt":"Say hi in one word.","max_tokens":6}\n' \
  | ./target/release/chat_metal --model "$MODEL_DIR" --json --serve
```

```
[chat_metal] Loading bf16 model from <model-dir>...
[chat_metal] bf16 model loaded in 0.7s
@@lattice {"ev":"ready"}
@@lattice {"ev":"gen_token","token":"\n\n","token_id":271,"done":false}
@@lattice {"ev":"gen_token","token":"<think>","token_id":248068,"done":false}
@@lattice {"ev":"gen_token","token":"\n","token_id":198,"done":false}
@@lattice {"ev":"gen_token","token":"We","token_id":1596,"done":false}
@@lattice {"ev":"gen_token","token":" are","token_id":513,"done":false}
@@lattice {"ev":"gen_token","token":" given","token_id":2574,"done":false}
@@lattice {"ev":"gen_token","token":"","done":true,"tok_s":55.0,"ttft_ms":65.6,"prompt_tokens":6,"gen_tokens":6,"total_ms":109}
[chat_metal] GPU Metal bf16: 6 prompt + 6 gen in 109ms = 55.0 tok/s | cache: FullRefill reused 0/6
```

The engine sends `ready` after loading and before reading the first request. New builds include
`max_context`, the number of tokens available for the prompt and generation together after the
model limit is applied. For example, a 16,384-token window produces
`@@lattice {"ev":"ready","max_context":16384}`. The older recording above omits that field.
A client that needs a particular window should wait for `ready` and check the reported limit
before sending text. The process exits on stdin EOF or a broken output pipe.

Interactive REPL mode (no `--json`), one line piped in over stdin:

```bash
printf 'Say hi in one word.\n\n' \
  | ./target/release/chat_metal --model "$Q4_DIR" \
      --tokenizer-dir "$MODEL_DIR" --max-tokens 16
```

```
[chat_metal] Detected Q4 model directory: <q4-dir>
[chat_metal] Loading Q4 model...
[chat_metal] Q4 model loaded in 3.9s

=== GPU Metal q4 - Qwen3.5 Chat ===
Type your message. Empty line or Ctrl-D to quit.

> <think>

</think>

Hello!
[30 prompt + 6 gen in 230.6ms = 26.0 tok/s | GPU Metal q4]
>
```

An empty line (or Ctrl-D) ends the session, matching the docstring.

### Common failure modes

- Running without macOS + `metal-gpu` prints `chat_metal requires macOS + metal-gpu feature.`
  and exits 1: this binary has no CPU fallback path.
- `--json` one-shot mode without `--prompt` and without `--serve` returns
  `--json mode requires --prompt (or --serve for persistent serve mode)`.
- The original run did not include a local LoRA adapter. The `--lora` entry describes
  the PEFT and MLX loaders in `chat_metal.rs`.
- Concurrent Metal work can distort timings and numerical comparisons. See the
  [measurement guidance](#gpu-measurements).

---

## `ppl_metal`

### What it does

A thin, env-var-configured perplexity scorer on the Metal GPU path (Q8 activations + F16
`lm_head`, per its own log line). Tokenizes a corpus file, scores a sliding window (fixed at
`window=512`, `stride=256`), and prints `PPL`, `NLL`, token count, and elapsed time. There is no
CLI flag parsing at all: every input is an environment variable, and there is no `--help`.

### When you'd use it

A quick perplexity spot-check of a model or corpus on the Metal path without wiring up the
fuller `eval_perplexity` binary (which has proper flags including `--q4-dir`), useful for a
fast one-off number during a debugging session.

### Prerequisites

Use a BF16/F16 safetensors checkpoint with `config.json` and `tokenizer.json`.
For Q4 use [`eval_perplexity`](q4-quantization.md) instead.

```bash
cargo build --release -p lattice-inference --bin ppl_metal --features f16,metal-gpu
```

### Environment variables

| Variable            | Default                          |
| ------------------- | -------------------------------- |
| `LATTICE_MODEL_DIR` | `~/.lattice/models/qwen3.5-0.8b` |
| `PPL_TOKENS`        | 2048                             |
| `CORPUS`            | Required                         |

### Score a short text

Put your own UTF-8 sample at `$SCRATCH_DIR/sample_corpus.txt` for this example, or
set `CORPUS` to `docs/bench_results/wiki.test.raw` for the repository corpus. The
sample output below used about 330 words of local prose.

```bash
LATTICE_MODEL_DIR="$MODEL_DIR" \
PPL_TOKENS=256 \
CORPUS="$SCRATCH_DIR/sample_corpus.txt" \
  ./target/release/ppl_metal
```

```
[ppl_metal] loading <model-dir>
[ppl_metal] scoring 256 tokens (Metal GPU, Q8 + f16 lm_head)
PPL:     10.9164
NLL:     2.390270
Tokens:  255
Time:    3.5s
```

The cap applies to the input. For this single window the first token provides context,
so 256 input tokens give 255 next-token predictions. A shorter corpus also reduces the
number of available tokens. Compare scores only on matching inputs and settings.

### Common failure modes

An unset or empty `CORPUS` prints usage and exits with status 2. An unreadable file
fails at `read corpus`. Check both the model path and its local `tokenizer.json` before
running. This tool always loads safetensors.

---

## `bench_lora_mixture`

### What it does

`BLEND_BENCH` times the CPU blend of `k` adapters of rank `r` into a single adapter
of rank `k × r`. It uses `k` of 1, 4 and 8, with ranks 1 and 2 by default. Set
`LATTICE_MODEL_DIR` to enable two more measurements. `SWAP_BENCH` times the blend,
GPU unload and GPU upload separately. `DECODE_BENCH` reports tokens per second with
the blend loaded.

`SWAP_BENCH` reports the three phases separately rather than as one figure because they are
avoidable independently: a path that changes only the mixture weights could skip the blend and
would still pay the unload and upload, and a combined number cannot express that difference.

### When you'd use it

Estimating the CPU overhead of the LoRA mixture path (PR #443's weighted CPU pre-blend) versus
the single-adapter path; getting a real decode-tok/s comparison across mixture sizes on real
hardware; and sizing the per-selection-change rebuild cost against the cost of a decoded token,
which is the number that decides whether a fast path for weight-only changes is worth building.

### Prerequisites

Use macOS and a Metal build even for the synthetic CPU measurements.

```bash
cargo build --release -p lattice-inference --bin bench_lora_mixture --features f16,metal-gpu
```

For the GPU measurements, use the Qwen3.5-0.8B Q4 directory with its own `config.json`.
The benchmark also requires a regular `tokenizer.json` in that directory. It has no
`--tokenizer-dir` override. Keep the actual weight files in place.

### Environment variables

| Variable            | Default | Notes                                                                                                                |
| ------------------- | ------- | -------------------------------------------------------------------------------------------------------------------- |
| `LATTICE_MODEL_DIR` | unset   | Q4 model dir; enables the `DECODE_BENCH` half if set                                                                 |
| `BENCH_WARMUP`      | 5       | warmup iterations for the blend and swap benches                                                                     |
| `BENCH_ITERS`       | 20      | measured iterations for the blend and swap benches; `0` is refused, because every per-iteration figure divides by it |
| `BENCH_NEW_TOKENS`  | 32      | Tokens requested per decode measurement                                                                              |
| `BENCH_RANKS`       | `1,2`   | Comma-separated positive ranks. Each must fit the total blend rank cap with eight adapters.                          |

### Example runs

For a blend-only run, leave `LATTICE_MODEL_DIR` unset.

```bash
unset LATTICE_MODEL_DIR
BENCH_ITERS=3 BENCH_WARMUP=1 ./target/release/bench_lora_mixture
```

```
BLEND_BENCH r=1 k=1 layers=12 blend_us=30.3
BLEND_BENCH r=1 k=4 layers=12 blend_us=112.7
BLEND_BENCH r=1 k=8 layers=12 blend_us=263.7
BLEND_BENCH r=2 k=1 layers=12 blend_us=49.7
BLEND_BENCH r=2 k=4 layers=12 blend_us=222.7
BLEND_BENCH r=2 k=8 layers=12 blend_us=529.3
[bench_lora_mixture] LATTICE_MODEL_DIR not set; skipping GPU decode bench. Set it to a valid Qwen3.5-0.8b Q4 dir to enable decode tok/s measurements.
```

Here `layers=12` counts two modules (`q_proj` and `v_proj`) for each of the six
full-attention layers in the built-in 0.8B configuration. `SWAP_BENCH` uses only `q_proj`
and reports `layers=6` for that model. The two `blend_us` figures measure different work.

To include GPU decode, start with the fresh Q4 copy above. Add just the original
tokenizer and check that it matches before running the benchmark.

```bash
cp -n "$MODEL_DIR/tokenizer.json" "$Q4_DIR/tokenizer.json" &&
cmp -s "$MODEL_DIR/tokenizer.json" "$Q4_DIR/tokenizer.json" &&
LATTICE_MODEL_DIR="$Q4_DIR" \
  ./target/release/bench_lora_mixture
```

```
BLEND_BENCH r=1 k=1 layers=12 blend_us=31.1
...
[bench_lora_mixture] loading model from <q4-dir>
[load-timer] Total: 1.051s
SWAP_BENCH r=1 k=1 layers=6 blend_us=14.1 unload_us=12.6 load_us=29.8 iters=20
DECODE_BENCH r=1 k=1 tok_s=135.9 generated=32
SWAP_BENCH r=1 k=4 layers=6 blend_us=55.4 unload_us=18.5 load_us=64.8 iters=20
DECODE_BENCH r=1 k=4 tok_s=136.3 generated=32
SWAP_BENCH r=1 k=8 layers=6 blend_us=131.8 unload_us=20.8 load_us=106.5 iters=20
DECODE_BENCH r=1 k=8 tok_s=135.3 generated=32
SWAP_BENCH r=2 k=1 layers=6 blend_us=25.6 unload_us=13.0 load_us=36.2 iters=20
DECODE_BENCH r=2 k=1 tok_s=135.5 generated=32
SWAP_BENCH r=2 k=4 layers=6 blend_us=109.7 unload_us=20.1 load_us=101.7 iters=20
DECODE_BENCH r=2 k=4 tok_s=135.4 generated=32
SWAP_BENCH r=2 k=8 layers=6 blend_us=261.9 unload_us=23.8 load_us=161.4 iters=20
DECODE_BENCH r=2 k=8 tok_s=135.1 generated=32
```

The release build at `710bae8984` ran with `--features metal-gpu,f16` on an Apple M4
(16 GB, AC power) in an exclusive measurement window. The machine was 87.3% idle
before and 89.8% idle after. The three phases total 56.5 µs at `r=1 k=1` and
447.1 µs at `r=2 k=8`. At the latter setting, 135.1 tokens/s is about 7.40 ms
per token. The selection change took about 6% of that time. This measurement
covers `q_proj` on six layers. Wider adapters need their own measurements.

### Common failure modes

- Qwen3.5-0.8B has full attention at layers 3, 7, 11, 15, 19 and 23. The other layers
  use Gated DeltaNet and lack `q_proj`. The benchmark now selects full-attention
  layers for the synthetic adapters, fixing the earlier failure on hybrid models
  ([#637](https://github.com/ohdearquant/lattice/issues/637)).
- Only an unset `LATTICE_MODEL_DIR` skips GPU decode. An invalid directory or missing
  tokenizer fails the run even if the CPU blend numbers have already printed.
  If the command stops before the benchmark starts, check the tokenizer copy first.

---

## GPU measurements

Serialize Metal measurements on a shared Mac. The project uses an exclusive advisory
lock at `/tmp/lion-metal-gpu-test.lock`. For manual `chat_metal` measurements, acquire
the lock for the duration of the process. `ppl_metal` and the GPU part of
`bench_lora_mixture` acquire it internally. Wrapping either in a second acquisition
of the same lock can block the command.
