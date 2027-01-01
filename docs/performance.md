# CPU performance

How long Lattice takes to embed text on a CPU, beside other engines, and how that changes from release to release.
All engines started from the same checkpoint with 32-bit weights, got the same inputs and ran on the same machine. The
cases Lattice loses are in the tables too.

## 0.24.0 on an Apple M5 Pro

Measured on 2027-01-01 (UTC) with [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3),
384 dimensions. This is one machine. These numbers say nothing about other processors.

We scheduled no other work on the machine during the measurement. On macOS the script only keeps other measurements
out. It does not record load, clock speed or temperature, so this page cannot show them.

- **One thread, one text:** `lattice-encoder` was faster than the four other engines at every length. They took 1.26
  to 6.95 times as long.
- **Any number of threads, one text:** `lattice-encoder` runs one text on one thread, so it falls behind as texts get
  longer. ONNX Runtime with its optimized file was faster from 26 tokens on. At 512 tokens all four other engines were
  faster, and ONNX Runtime took 21.2 ms against 39.1 ms.
- **32 texts, one thread:** `lattice-embed` had the lowest time for texts of 26 and 100 tokens. PyTorch was also faster
  than `lattice-encoder` at 26 tokens.
- **32 texts, any number of threads:** `lattice-encoder` had the lowest time for mixed lengths. There was no clear
  difference from ONNX Runtime with either file for texts of 26 tokens, or from ONNX Runtime with the published file and
  PyTorch for texts of 100 tokens.

Times are milliseconds for the whole call, all texts of a batch together. The columns give the number of tokens in the
text, including the prefix and the two special tokens. "32 x 26" is a batch of 32 texts of 26 tokens. "32 mixed"
cycles through the five lengths. The input of these two tables is token IDs, and the output is normalized vectors.

A thread count is what the engine was told to use. We did not tie threads to cores.

`lattice-encoder` is the reference. **Bold** was faster than it, and † had no clear difference. Every other cell was
slower. Each case ran in eight rounds next to a second copy of the encoder. Faster means faster in all eight rounds
and outside everything the copy showed.

### One thread

| Engine                       | 12   | 26   | 100    | 256  | 512  | 32 x 26  | 32 x 100 | 32 mixed |
| ---------------------------- | ---- | ---- | ------ | ---- | ---- | -------- | -------- | -------- |
| `lattice-encoder`            | 1.23 | 1.86 | 6.04   | 16.0 | 39.1 | 59.1     | 193      | 388      |
| `lattice-embed`              | 2.15 | 2.68 | 6.95 † | 17.7 | 46.6 | **38.7** | **152**  | 404      |
| ONNX Runtime                 | 1.77 | 2.86 | 10.2   | 27.3 | 69.3 | 70.9     | 291      | 675      |
| ONNX Runtime, optimized file | 2.04 | 3.02 | 11.0   | 28.6 | 69.0 | 80.2     | 318      | 690      |
| PyTorch                      | 2.92 | 3.30 | 8.49   | 20.1 | 50.9 | **43.7** | 196      | 521      |
| llama.cpp                    | 5.30 | 11.4 | 11.1   | 30.2 | 91.9 | 89.7     | 355      | 911      |
| OpenVINO                     | 5.33 | 11.3 | 39.3   | 111  | 262  | 297      | 1220     | 2604     |

### Fastest number of threads

The number in parentheses is the thread count. It is the one that was fastest in a separate first pass, for each engine
and each column.

| Engine                       | 12         | 26           | 100           | 256           | 512           | 32 x 26     | 32 x 100    | 32 mixed |
| ---------------------------- | ---------- | ------------ | ------------- | ------------- | ------------- | ----------- | ----------- | -------- |
| `lattice-encoder`            | 1.23 (1)   | 1.86 (1)     | 6.04 (1)      | 16.0 (1)      | 39.1 (1)      | 19.1 (16)   | 68.6 (16)   | 145 (8)  |
| `lattice-embed`              | 2.15 (1)   | 2.69 (16)    | 6.95 † (4)    | 17.7 (8)      | 46.5 (8)      | 38.6 (12)   | 151 (12)    | 404 (6)  |
| ONNX Runtime                 | 1.61 (8)   | 2.10 † (4)   | **5.56** (8)  | **11.2** (16) | **22.3** (16) | 18.5 † (18) | 68.6 † (16) | 210 (12) |
| ONNX Runtime, optimized file | 1.41 † (8) | **1.63** (8) | **4.85** (8)  | **9.67** (16) | **21.2** (16) | 19.7 † (16) | 75.1 (16)   | 202 (8)  |
| PyTorch                      | 2.92 (1)   | 3.30 (1)     | 8.09 (4)      | **14.1** (4)  | **27.8** (6)  | 21.9 (6)    | 66.8 † (12) | 173 (8)  |
| llama.cpp                    | 1.70 (6)   | 2.72 (16)    | 9.93 (4)      | 17.5 (4)      | **34.5** (6)  | 40.5 (6)    | 168 (6)     | 332 (16) |
| OpenVINO                     | 1.77 (6)   | 2.81 (18)    | **5.48** (18) | **11.9** (18) | **25.4** (18) | 28.1 (16)   | 110 (16)    | 303 (18) |

### Starting from text

The same calls including the tokenizer. The inputs repeat after warmup and a tokenizer can reuse earlier work, so these
times describe repeated text in a warm process.

One thread:

| Engine                       | 12   | 26   | 100  | 256  | 512  | 32 x 26  | 32 x 100 | 32 mixed |
| ---------------------------- | ---- | ---- | ---- | ---- | ---- | -------- | -------- | -------- |
| `lattice-encoder`            | 1.23 | 1.86 | 6.06 | 16.1 | 39.2 | 59.4     | 194      | 390      |
| `lattice-embed`              | 2.14 | 2.67 | 6.96 | 17.7 | 46.7 | **38.7** | **152**  | 404      |
| ONNX Runtime                 | 1.78 | 2.88 | 10.3 | 27.5 | 69.6 | 71.4     | 293      | 679      |
| ONNX Runtime, optimized file | 2.04 | 3.04 | 11.1 | 28.7 | 69.3 | 80.6     | 320      | 694      |
| PyTorch                      | 2.92 | 3.33 | 8.55 | 20.3 | 51.2 | **44.1** | 197      | 525      |
| llama.cpp                    | 5.25 | 11.4 | 11.2 | 30.3 | 92.1 | 90.0     | 356      | 913      |
| OpenVINO                     | 5.32 | 11.3 | 39.4 | 111  | 262  | 298      | 1222     | 2609     |

Fastest number of threads:

| Engine                       | 12        | 26           | 100           | 256           | 512           | 32 x 26     | 32 x 100    | 32 mixed |
| ---------------------------- | --------- | ------------ | ------------- | ------------- | ------------- | ----------- | ----------- | -------- |
| `lattice-encoder`            | 1.23 (1)  | 1.86 (1)     | 6.06 (1)      | 16.1 (1)      | 39.2 (1)      | 19.1 (18)   | 68.5 (16)   | 144 (8)  |
| `lattice-embed`              | 2.17 (18) | 2.68 (6)     | 6.96 (16)     | 17.7 (4)      | 46.6 (8)      | 38.7 (12)   | 151 (12)    | 404 (6)  |
| ONNX Runtime                 | 1.62 (4)  | 2.07 (8)     | **5.63** (8)  | **11.7** (8)  | **22.9** (16) | 18.6 † (16) | 69.7 † (16) | 219 (12) |
| ONNX Runtime, optimized file | 1.42 (8)  | **1.72** (8) | **4.95** (8)  | **9.94** (16) | **21.8** (18) | 20.4 † (16) | 75.1 (16)   | 202 (8)  |
| PyTorch                      | 2.92 (1)  | 3.33 (1)     | 8.18 (4)      | **14.3** (4)  | **28.1** (6)  | 23.4 (4)    | 68.7 † (8)  | 173 (8)  |
| llama.cpp                    | 1.71 (6)  | 2.75 (16)    | 10.2 (2)      | 17.5 (6)      | **34.8** (6)  | 40.8 (6)    | 168 (6)     | 333 (16) |
| OpenVINO                     | 1.82 (6)  | 2.75 (18)    | **5.48** (16) | **12.2** (18) | **25.8** (18) | 28.3 (16)   | 112 (18)    | 307 (18) |

### Loading and memory

One fresh process per engine, one thread, one text of 512 tokens.

| Engine                       | Setup (ms) | Peak memory (MiB) |
| ---------------------------- | ---------- | ----------------- |
| `lattice-encoder`            | 13         | 95                |
| `lattice-embed`              | 242        | 534               |
| ONNX Runtime                 | 396        | 1,623             |
| ONNX Runtime, optimized file | 384        | 1,615             |
| PyTorch                      | 3,553      | 811               |
| llama.cpp                    | 145        | 719               |
| OpenVINO                     | 552        | 1,071             |

The setup times do not cover the same work. The Python engines include their imports, and llama.cpp starts after its
backend is ready. `lattice-encoder` reads a file made for it beforehand, which stores the word rows and the layer weights
without loss in half precision, and it reads word rows only when a text needs them. The other engines load 32-bit files.
Peak memory includes these choices.

### What ran

- **Lattice 0.24.0:** the released sources, with small additions that pass token IDs in and report which kernel ran.
  `lattice-embed` was built with `native` and `parallel`. `lattice-encoder` used its SME2 path.
- **ONNX Runtime 1.32.0:** the published ONNX file, and the same file after ONNX Runtime's own optimizer.
- **PyTorch 2.16.0:** Transformers 4.57.6 with SDPA attention, without `torch.compile`.
- **llama.cpp b13876:** 32-bit weights and flash attention. Its CPU GELU reads a half-precision table between -10 and 10.
- **OpenVINO 2026.5.1:** 32-bit precision.

All 197 weight tensors are equal in the checkpoint, the published ONNX file and the OpenVINO file. The other files were
made from that checkpoint. The vectors of every engine were compared with those of `lattice-encoder` before timing, and
each had a cosine of at least 0.9999.

The vectors are not identical. In this release `lattice-embed` uses the tanh form of GELU, and `lattice-encoder` follows
the form the model was trained with ([#4114](https://github.com/ohdearquant/lattice/issues/4114)). Keep their vectors in
separate indexes.

The texts are made of a small set of English words at fixed lengths. We did not measure other languages or real
queries, compiled PyTorch, a custom fused ONNX export, or pinned threads.

[Every case with its eight-round range](performance/v0.24.0-apple-m5-pro.md) ·
[How to run the comparison](benchmarks.md#fp32-e5-small-on-cpu)

## Lattice by release

One thread, token IDs in, milliseconds per text. Peak memory is the fresh process above.

| Release | CPU          | Date       | Encoder, 26 | Encoder, 512 | Encoder, MiB | Embed, 26 | Embed, 512 | Embed, MiB |
| ------- | ------------ | ---------- | ----------- | ------------ | ------------ | --------- | ---------- | ---------- |
| 0.24.0  | Apple M5 Pro | 2027-01-01 | 1.86        | 39.1         | 95           | 2.68      | 46.6       | 534        |
