---
adr: EMB0004
appendix: 06
kind: specification
date: 2026-12-31
---

# The name on the command line and over HTTP

Both give the name as an object with the key `space`:

```json
{ "status": "known", "id": "lattice-embedding-space:v1:full:sha256:<64 hexadecimal digits>" }
```

```json
{ "status": "unavailable" }
```

Only `Full` names are given. Without the key the program makes no statement at all.

## The command `embed`

`embed --json --identity` adds `space` to the one event `embed_done`.

- `--identity` without `--json`, or together with `--download-only`, is refused before a model is opened.
- Texts get no words before them, as without the option.
- The result has a name only if all rows share it. Otherwise it is `unavailable`.
- An error in the load, the encoding or the count ends the program without a result in part.
- All other output stays as it is without the option.

## The servers

`lattice serve` and `lattice_serve` compute the name at the load if they are started with `--embedding-identity`. The
option alone changes no response. A client of `POST /v1/embeddings` asks with one header:

```text
Lattice-Embedding-Identity: v1
```

The name of the header may be written in capitals or not. The value is exactly `v1`. An empty value, two headers, a list
or another version give the status 400 with the code `invalid_request`. A server that gets `v1` answers with version 1
or refuses. It never answers with another version.

Each entry of `data` then has two more keys:

- `space`, as above. A server that was started without the option answers `unavailable`.
- `backend`, `cpu` or `metal`, where the vector was computed, if that is known. An image that fell back to the processor
  says `cpu`.

The entries keep their order, and every entry has a name of its own. The name of the model in the request and the field
`user` have no influence on it.

The header is checked after the request was read and found valid, and before the request takes a place among those that
run. So a wrong header costs no work of the model, and an error in the request itself comes first.
