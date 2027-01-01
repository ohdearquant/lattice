---
adr: EMB0005
appendix: 08
kind: specification
date: 2026-12-26
---

# What a call of gemm allocates

This holds for `gemm` 0.18.2, which the manifest pins with `=`. The test
`crates/inference/tests/x86_gemm_allocations.rs` asserts every row and runs in the hosted checks on Linux.

## Per call

For a product of m by k and k by n, with b the width of a block: at most 128 columns, and fewer when the L2 cache is
small and k is large.

| build          | product                              | packing buffer | small table |
| -------------- | ------------------------------------ | -------------- | ----------- |
| default        | any                                  | none           | none        |
| either feature | m = 1, n = 1, or k at most 2         | none           | none        |
| `aarch64-gemm` | any other                            | one            | one         |
| `x86-gemm`     | m times n at most 256                | none           | none        |
| `x86-gemm`     | larger, n above 2b and at most 2,048 | none           | one         |
| `x86-gemm`     | larger, any other n                  | one            | one         |

The small table has one byte for each panel of 16 rows. With m or n above 64 it has at most 8 bytes. With both at most
64 its size in bytes is the L2 cache of one core divided by `64 * min(k, 512)`. The test allows an L2 cache of 16 MiB
for each core and fails above that.

## Per thread and per process

- Each thread makes one buffer as large as the L2 cache, in its first product with more than 2b columns in the result,
  and keeps it until the thread ends.
- The first product of the process allocates once more, to read the sizes of the caches.

## Where the rows were counted

The default rows and those for arm64: on arm64, with the code that Linux runs, on an Apple M6. The rows for `x86-gemm`:
on a hosted Linux machine. On an x86-64 processor without FMA the crate uses plain code with other blocks. There the
test checks only that a call makes at most one buffer and one table.

## Why the crate runs on one thread

With its own threads each of them makes a packing buffer in every call. On eight threads 8 calls made 64 allocations.
