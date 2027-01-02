# Release Process

This document is the maintainer-facing release process for the lattice workspace. It promotes
the checklist in [`docs/_templates/RELEASE.md`](_templates/RELEASE.md) into a concrete,
reconciled procedure. `scripts/publish.sh` is the source of truth for the publish order; if this
document and the script ever disagree, derive the order from the path dependencies in the manifests.

## Publish Order

`scripts/publish.sh` holds the order, and `make publish` runs it. A crate is published after every
crate it depends on, and the script waits for crates.io to index each tier:

1. `lattice-lora`, `lattice-transport`, `lattice-simd`, `lattice-encoder`, `lattice-inference-core`
2. `lattice-fann`, `lattice-encoder-embeddinggemma2`, `lattice-tokenizer`, `lattice-weights`, then
   `lattice-grammar`, `lattice-metal-runtime`, `lattice-model-io`
3. `lattice-arch`
4. `lattice-quant`, `lattice-compute`
5. `lattice-forecast` and the model crates, then `lattice-router`, `lattice-backward`
6. `lattice-inference`
7. `lattice-embed`, `lattice-tune`, `lattice-serve`

That is 29 crates. Crates with `publish = false` stay in the repository. When a crate gains a
dependency on another crate of the workspace, derive the order again from the manifests.

## Pre-release

### Documentation gate

A release does not go out until its documentation is right. Before the version pull request merges,
run this check and fix every line it prints:

```sh
scripts/check-docs-current.py --release
```

It compares the names of models, crates, commands and routes, the published crates and the version
with the code. `make publish` runs it again and stops if it fails. It does not read what the
documentation says about them, so also check these against the code being released:

- [ ] `README.md`: every supported model is in the tables, with the right CPU, Metal and `serve`
      columns, and the `lattice-embed` version is the new one.
- [ ] `docs/models.md`: every crate under `crates/models/`, every `EmbeddingModel` variant and every
      new limit.
- [ ] `docs/architecture.md`: every workspace crate, and whether it is published.
- [ ] `docs/capability-matrix.md` and `docs/cli-tools.md`: every `lattice` command.
- [ ] `docs/serve-http-api.md`: every HTTP route.
- [ ] `docs/getting-started.md`: the install commands, feature flags and the `lattice-embed` version.
- [ ] `docs/performance.md`: measured on the code of this release, or the previous rows kept with their
      version and date.
- [ ] `docs/ROADMAP.md`: what this release finished is no longer listed as next.
- [ ] `docs/releases/v{VERSION}.md`: written, with the breaking changes first.

### Checks

```sh
# 1. Ensure main is clean
git checkout main && git pull
git status  # must be clean

# 2. Version already bumped? Verify:
grep '^version' Cargo.toml               # should show {VERSION}
grep 'version = "' crates/*/Cargo.toml crates/models/*/Cargo.toml   # internal path deps match
grep -nE 'lattice-embed = ' README.md docs/getting-started.md crates/embed/README.md   # major.minor of this release

# 3. Full CI
make ci  # fmt + clippy + doc lint + test + release build

# 4. Dry-run publish (catches missing fields, version conflicts)
make publish-dry

# 5. Package size against the crates.io upload limit, every published crate
scripts/package-size-check.sh
```

`make publish-dry` only validates the leaf tier (`lattice-lora`, `lattice-transport`, `lattice-simd`,
`lattice-inference-core`). Cargo cannot dry-run a crate whose internal dependencies are not yet live
on the registry, so no later tier is covered by the dry run.

### Package size

That same gap hides the registry's upload limit until publish time, which is the worst moment
to find it: crates.io rejects an archive over 10 MiB (10,485,760 bytes), and a rejection in
the second tier leaves the first tier already published and immutable.

`scripts/package-size-check.sh` covers every published crate and needs no registry access. It
brackets each archive from `cargo package --list`, which builds nothing and names exactly the
files that would ship, gzipped at level 6 — cargo's default, and the level to use here,
because level 9 shaves enough off the estimate to flatter a crate that is close to the limit.
`make publish` runs it before the first tier. Run it yourself as soon as a release branch
exists, because the remedy is a manifest change that goes through review like any other.

The limit is not theoretical for this workspace. `lattice-inference` published at 7.52 MiB at
v0.7.1 and 7.70 MiB at v0.9.0. At v0.10.0, two test-only tokenizer fixture directories — 43 MB
raw between them — took the measured archive to 10,493,367 bytes across 420 files, about 7.6 KB
over the limit. Adding both to the crate manifest's `exclude` list brought it to 3,010,538
bytes across 406 files with every other fixture still present. A published crate cannot run its
integration tests, so their fixtures are dead weight in the archive; `exclude` is the
instrument, not a smaller fixture.

Two of its behaviours are refusals rather than results, and both exit non-zero. It refuses when
`cargo package --list` fails, most often on a dirty working tree, which `cargo publish` will
refuse as well. It also refuses when a listed file is not on disk, which is what a measurement
taken from the wrong directory looks like: `cargo package --list` prints crate-relative paths,
so summing sizes from the workspace root finds almost nothing and would otherwise report a
comfortably small crate. Neither refusal is an absence of a problem.

### Packaged targets

The workspace build cannot show that a published archive compiles on its own, because a test may read a
file that only the workspace has. Run this on a Mac with Python 3.11.4 or later, from a clean checkout of
the release commit, with an output directory that does not exist yet:

```sh
python3 scripts/check-packaged-targets.py /path/outside/the/checkout
```

It packages the published crates, unpacks each one and compiles all its targets against the other
unpacked archives, offline. The last line gives the number of packages, which must be the number of
published crates, and must end in `errors=0`. On failure the script names the log of each failed crate. Fix a
missing file by giving the crate its own copy, or by excluding the target from the archive and listing it in
the script's `LOCAL` table.

The check compiles the packaged tests and does not run them, so `errors=0` does not say that they pass
outside the repository. Some tests of `lattice-inference`, `lattice-embed`, `lattice-serve`, `lattice-tune`,
`lattice-model-qwen35` and `lattice-model-ernie45` open another crate's files or the repository's own files
when they run, and need the checkout.

### Published weights

The hosted checks have no published weights. These tests need them and are ignored by default. They compare
EmbeddingGemma 2 from the published checkpoint with the converted file of the encoder, and its vectors on the GPU
with those on the processor. Run them on a Mac with Apple silicon before every release, from the release commit:

```sh
cargo run --release -p lattice-model-embeddinggemma2 --example convert_embeddinggemma2_encoder \
  -- {MODEL_DIR} {CONVERTED}
EG2_MODEL_DIR={MODEL_DIR} EG2_TOKENIZER={MODEL_DIR}/tokenizer.json EG2_CONVERTED={CONVERTED} \
  EG2_SHA256=$(shasum -a 256 {CONVERTED} | cut -c1-64) \
  cargo test --release -p lattice-model-embeddinggemma2 --features metal-gpu \
  --test eg2_encoder_file -- --include-ignored
```

## Normal Publish

```sh
# 6. Tag
git tag -a v{VERSION} -m "v{VERSION}"
git push origin v{VERSION}

# 7. Publish to crates.io in dependency-DAG order, with indexing waits
make publish
```

`make publish` runs `scripts/publish.sh`. If it stops partway, run it again: a crate whose version is
already on the registry is skipped.

```sh
# 8. Create the tagged GitHub release as a draft
gh release create v{VERSION} --draft --title "v{VERSION}" --notes-file docs/releases/v{VERSION}.md

# 9. Dispatch the asset workflow from main; it verifies, uploads, and publishes the draft
gh workflow run release-binaries.yml --repo ohdearquant/lattice --ref main -f tag=v{VERSION}
```

Do not publish the draft manually while the asset workflow is running. Its draft-state checks are
separate API reads, not a lock against another actor publishing concurrently.
Publication during upload can leave the remote asset set partly or fully replaced before the
workflow notices and stops. The release can be published after the final state read and before the
workflow's publish edit. After a state-change or asset-verification failure, inspect the release
state and every remote asset before retrying.

Never publish the draft by hand at all: step 9 is what publishes it. The asset workflow refuses a
release that is already published, so a release published without step 9 ships with no binaries.
To repair that, set the release back to draft with `gh release edit v{VERSION} --draft=true`, then
run step 9 again: the workflow uploads the assets and publishes the release. The tag does not move.
This repairs a release that is only missing its binaries; a broken crate or a broken asset follows
the Bump-and-Yank Recovery below, with a new version.

```sh
# 10. Publish the npm packages while the tip of main is still the tagged commit
gh workflow run npm-prebuild.yml --repo ohdearquant/lattice --ref main -f publish=true
```

The publish job runs only on `main`. It builds every platform, checks the whole release, publishes the
platform packages, waits until npm shows each of them, and then publishes the main and wasm packages.

Steps 9 and 10 each wait for an approval in a protected environment, and the account that started the run
cannot give it. Start both from the automation account and approve them from the maintainer account.

If step 10 stops partway, run it again. Packages that npm already has are left as they are if they came
from the same source. Between the two runs, `main` may change only in `docs/`, `scripts/publish-npm.sh` and
the self-test of that script. After any other change the script refuses to continue, and the npm packages
need a new version.

## Post-release

- [ ] Verify on GitHub: the `release-binaries` run for `v{VERSION}` succeeded, and the published
      release carries the `lattice` CLI archives for every target and the macOS app.
- [ ] Verify on crates.io: all 29 crates named in `scripts/publish.sh` show `v{VERSION}`.
- [ ] Verify on npm: the main package, the wasm package and every platform package are at `{VERSION}`.
- [ ] Smoke test: `cargo add lattice-inference@{VERSION}` in a fresh project.
- [ ] Close the relevant milestone/issues.

## Bump-and-Yank Recovery

crates.io versions are **immutable** — a broken publish cannot be overwritten or deleted, only
yanked. When a published release has a correctness bug, do **not** yank first. Yanking before a
fix is live leaves every consumer (including ones pinned to the exact broken version) with no
working version to resolve to. The required order is: ship the fix, then yank the broken version.

```sh
# 1. Bump the workspace version and internal path-dep versions to the next patch
#    (crates/*/Cargo.toml `version = "..."` fields must match the new workspace version).

# 2. Update the release notes file (rename if needed); add a
#    "Note on v<broken>" section explaining the bug and the yank.

# 3. Run the normal release gates and publish the replacement under a new tag and version:
git tag -a v{NEW_VERSION} -m "v{NEW_VERSION}"
git push origin v{NEW_VERSION}
make publish
gh release create v{NEW_VERSION} --draft --title "v{NEW_VERSION}" --notes-file docs/releases/v{NEW_VERSION}.md
gh workflow run release-binaries.yml --repo ohdearquant/lattice --ref main -f tag=v{NEW_VERSION}

# 4. Only after the replacement is live on crates.io and its GitHub asset workflow succeeds,
#    yank the broken version from every published crate:
for c in $(sed -n 's/^publish_crate \(lattice-[a-z0-9-]*\)$/\1/p' scripts/publish.sh); do
  cargo yank --version {BROKEN_VERSION} "$c"
done

# 5. Verify crates.io reflects the yank, using the registry-check script in the
#    "Publishing" section of CLAUDE.md. Do not substitute a bare curl: crates.io
#    refuses a request that does not identify its caller and answers HTTP 403 with
#    a JSON error object, and code looking for a version in that object finds none,
#    so a refused read renders as "this version was never published". The script
#    runs `serde` first as a control for exactly that failure, and reads
#    `crate.max_stable_version` plus the per-version `yanked` booleans in
#    `versions[]`. There is no `latest_unyanked` field on the crate object.
```

A published GitHub release is not repaired in place by this workflow. Corrections always use the
new version, new tag, and new draft sequence above.

This is the same sequence used for the v0.2.3 release, which yanked the broken v0.2.2 (shipped
with a RoPE bug): new `cargo add` users got the fix directly, and existing users pinned to v0.2.2
received a yank warning on their next `cargo update`.
