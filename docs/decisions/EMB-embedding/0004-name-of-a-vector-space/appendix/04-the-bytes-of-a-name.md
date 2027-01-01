---
adr: EMB0004
appendix: 04
kind: specification
date: 2026-12-31
---

# The bytes of a name

This is version 1. The code is `crates/arch/src/embedding_space.rs`. `canonical_bytes` writes the bytes, and the caller
computes their SHA-256. All numbers are little-endian.

## The printed form

```text
lattice-embedding-space:v1:full:sha256:<64 lowercase hexadecimal digits>
lattice-embedding-space:v1:header:sha256:<64 lowercase hexadecimal digits>
```

A reader accepts exactly these two forms. Another version, another kind, capital letters, or a byte before or after make
it no name. `Unavailable` has no printed form of its own, so it cannot be stored and compared as if it were a name.

## The row of bytes

1. `LATTICE_EMBED_SPACE` and one zero byte.
2. The version, as `u16`: 1.
3. The kind, one byte: 0 for `Header`, 1 for `Full`.
4. The output revision, as a string.
5. The family, as a string.
6. The number of files as `u32`, then the files.
7. The number of settings as `u32`, then the settings.

A string is its length in bytes as `u32`, followed by its UTF-8 bytes. A length or a number that does not fit into `u32`
is an error.

## A file

Files are in the order of their role and then of their name, compared as bytes. Two files with the same role and name
are an error.

1. The role, one byte.
2. The name, as a string. It says what the file is for, never where it is.
3. The size of the whole file, as `u64`.
4. 32 bytes of a SHA-256 digest.

| role                             | byte | what the digest is taken of                                             |
| -------------------------------- | ---: | ----------------------------------------------------------------------- |
| configuration                    |    0 | the bytes that were read                                                |
| tokenizer                        |    1 | the bytes that were read                                                |
| weights                          |    2 | see below                                                               |
| list of several files of weights |    3 | the bytes that were read, under the name `model.safetensors.index.json` |

For a file of weights the digest is taken of the length of its head as `u64` and the bytes of the head. `Full` adds the
32 bytes of a SHA-256 digest of the whole file to that, and `Header` adds nothing.

Weights in several files have a name only with the list, and with a `Full` entry for each file that was read. The list
has to name each tensor that was used.

## A setting

Settings are in the order of their keys, compared as bytes. The same key twice is an error. A setting is the key as a
string, one byte for the type, and the value.

| type                | byte | value                          |
| ------------------- | ---: | ------------------------------ |
| yes or no           |    0 | one byte, 0 or 1               |
| number without sign |    1 | `u64`                          |
| number with sign    |    2 | `i64`                          |
| string              |    3 | a string as above              |
| bytes               |    4 | the length as `u32`, the bytes |
| `f32`               |    5 | its 32 bits                    |
| `f64`               |    6 | its 64 bits                    |

A value that is not finite is an error. 0 and -0 are two different values. A list becomes several settings with the
place in the key, which starts at 0.
