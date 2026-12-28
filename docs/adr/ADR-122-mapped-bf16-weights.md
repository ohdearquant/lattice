# ADR-122 · Read-only BF16 weights for dense CPU inference

**Status** Accepted · 2026-12-26 · proposed 2026-12-23 · amended 2026-12-25: the clone comparison moves to a follow-up

**Related** [ADR-107, opt-in BF16 storage](https://github.com/ohdearquant/lattice/blob/df6b5b32f88e8b97b962471069d97dbf49ace2ba/docs/adr/ADR-107-cpu-bf16-weight-store.md)

**Scope** Explicit opt-in, one immutable single-file dense Qwen3.5 checkpoint, little-endian CPU. Existing loads, public matrix types and mutable workers stay owned.

## Context

The [safetensors reader](https://github.com/ohdearquant/lattice/blob/e750940e3b087cf97448d71ca744c3c36254b0dd/crates/weights/src/f32_weights.rs#L1192-L1206) validates BF16 payloads and collects little-endian pairs into vectors. The [matrix loader](https://github.com/ohdearquant/lattice/blob/e750940e3b087cf97448d71ca744c3c36254b0dd/crates/models/qwen35/src/model/qwen35/loading.rs#L87-L112) holds those vectors after admission. This permits independent ownership. It also retains a second representation when the file is already suitable for the same CPU reads.

## Decision

### Admit an immutable snapshot

Add a separate checked entry point. Its first implementation owns a private snapshot. It copies a pinned set of regular files with bounded buffers into newly created private storage, closes every writer, and verifies separate file identities, a single link, expected lengths and full digests. Reject links, unsupported filesystems and untrusted ownership, modes, ACLs or parent directories. Apply the existing [file trust gate](https://github.com/ohdearquant/lattice/blob/e750940e3b087cf97448d71ca744c3c36254b0dd/crates/weights/src/mmap_trust.rs) to the opened file. Bind the configuration, tokenizer, required metadata and weight digest to one revision. Pass the same opened, verified weight file through parsing and model construction. No reopen by path.

Use a private snapshots directory under the caller's cache root on a trusted local volume. Key it by the pinned revision and weight digest. Allocate a unique subdirectory per load. Views of that model share it. Other processes and independent loads get separate copies. Each simultaneous load costs one full copy. Cap the initial private snapshot root at **4 GiB** across revisions. Under a root lock, count active and staged reservations and unreclaimed files. Charge every load its full logical size rounded up per file to allocation blocks, even for clones. Reserve before releasing the lock. Refuse if the checked total would exceed the cap or free space cannot cover the remaining copies plus filesystem overhead. Unknown usage or space also refuses admission. A write failure unwinds the partial copy.

**Trust boundary.** The locks coordinate cooperating Lattice loaders and cleanup only. Treat them as advisory. Require a trusted account for the entire lifetime of every view. Private directories, ownership, permissions and the trust gate exclude other unprivileged accounts. They cannot stop a privileged writer or a process running as the owner that ignores the protocol. The owner can restore write access on [Linux](https://man7.org/linux/man-pages/man2/fchmod.2.html) and [macOS](https://developer.apple.com/library/archive/documentation/System/Conceptual/ManPages_iPhoneOS/man2/chmod.2.html). Use a dedicated account with protected storage if other processes sharing the account cannot be trusted. Refuse mapped loading if the account or privileged processes remain untrusted.

Require owner-only snapshot directories (`0700`). Before mapping, set each staged data file to `0400` through its descriptor, close all writable handles and verify the mode and identity on the read-only handle. Permit no writable aliases. This also applies to clones. Keep the root lock and per-load lease in separate owner-only files (`0600`), the latter inside the load directory. Use [File::try_lock](https://doc.rust-lang.org/std/fs/struct.File.html#method.try_lock) for exclusive acquisition. Create and acquire the lease under the root lock. Retain that handle through the last view without passing it to children. On normal release, unmap first. Under the root lock, verify the entry identity and [unlink](https://man7.org/linux/man-pages/man2/unlink.2.html) through its trusted parent without restoring file write access. A crash can leave files and a reservation. The kernel drops the lock on closing the last descriptor. On the next load, under the root lock, verify ownership, layout and links. Only successful exclusive acquisition of the entry lease permits collection. Leave busy, ambiguous and unrecognized entries alone. Record cleanup failures. Neither age nor a missing process ID proves abandonment.

Every cooperating loader and cleanup process must leave the staged data unchanged through the last reader. The owner holds a read-only mapping and the snapshot lifetime together. Cloning any tensor view retains both. Releasing the parser, closing the original descriptor or dropping another model cannot invalidate a live view. Expose no writable handle. Report snapshot preparation time and storage separately and include them in cold-start measurements.

Replacing a directory entry with a new inode leaves existing readers on the old file. New readers must validate the new revision. Never truncate, rewrite, recycle or punch holes in a live inode. In-place modification can cause [undefined behavior](https://docs.rs/memmap2/0.9.11/memmap2/struct.MmapOptions.html#safety). Truncation can crash readers. [Linux mmap](https://man7.org/linux/man-pages/man2/mmap.2.html#ERRORS) describes a bus error on access beyond the file. For [Darwin mappings](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/man/man2/mmap.2), [Apple documents](https://developer.apple.com/library/archive/documentation/FileManagement/Conceptual/FileSystemProgrammingGuide/PerformanceTips/PerformanceTips.html) a bus error if the backing file becomes inaccessible. Do not rely on a recoverable error on either platform. Hashing once and opening read-only cannot prevent either failure. A shared installer would need a verified [publish-by-rename](https://man7.org/linux/man-pages/man2/rename.2.html) contract covering every writer, updater and eviction path before it can replace the private snapshot. Refuse the opt-in if lifetime cannot be established. A caller can explicitly request the existing owned load.

The first implementation makes buffered copies only. A [copy-on-write clone](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/man/man2/clonefile.2) is left to [a follow-up](https://github.com/ohdearquant/lattice/issues/3802), which compares it against the buffered copy on supported local volumes. A clone must have a distinct inode, a single link and the same trust, size and digest checks. A rewrite of the source must leave the clone unchanged. Verify that on a disposable fixture. A hard link never qualifies. Record a separate result for a confirmed clone or name the failed check. Fall back to the checked full copy when cloning is unavailable or the clone fails admission. Never classify a fast copy as a clone by elapsed time.

### Read the same rows

- **Weights** retain a shared owner and a checked byte range per matrix. Reuse [payload validation](https://github.com/ohdearquant/lattice/blob/e750940e3b087cf97448d71ca744c3c36254b0dd/crates/weights/src/f32_weights.rs#L603-L619). Require BF16, exact rank and expected dimensions, finite values, checked offsets and products, in-bounds spans, and a successful aligned slice conversion to native `u16`. Reject overlaps. Resolve the tied output head to the embedding once. Keep small parameters in the current F32 store. Refuse an unsupported source or an unexpected owned large matrix in this mode.
- **Compute** factors row copies and matrix products through a borrowed view of F32 values or BF16 bits. Owned and mapped reads call the same arithmetic and use the same scratch. A borrowed Gated DeltaNet view carries its three projection views, dimensions and slices of the small parameters. The existing scalar and fused entry points adapt the original [public block](https://github.com/ohdearquant/lattice/blob/e750940e3b087cf97448d71ca744c3c36254b0dd/crates/compute/src/attention/gdn.rs#L184-L224) to that view. No empty stand-in matrices, new kernels or extra widening pass.
- **Qwen3.5** keeps the ownership choice inside [model storage](https://github.com/ohdearquant/lattice/blob/e750940e3b087cf97448d71ca744c3c36254b0dd/crates/models/qwen35/src/model/qwen35/weights.rs#L9-L59). A linear block retains the original owned block or the mapped projections and its owned small parameters. Make the same distinction for the private attention, feed-forward, embedding and optional head fields. Report dtype and backing independently, including distinct mappings, checked ranges, mapped bytes and owned bytes. No positional cache or request state belongs to a mapped view.

### Preserve callers and edits

Keep [`WeightMatrix` and `CpuWeightStore`](https://github.com/ohdearquant/lattice/blob/e750940e3b087cf97448d71ca744c3c36254b0dd/crates/compute/src/forward/cpu/weight_matrix.rs#L14-L38) exhaustive, with their current variants and payloads. No breaking release is proposed. Adding a third variant, making an enum non-exhaustive or changing its vector fields would require a separate breaking release. Preserve constructors, load options, the source trait and existing return types. A downstream compile test must construct, destructure and exhaustively match both enums without wildcards, build the public linear block and type-check the existing [backward accessor](https://github.com/ohdearquant/lattice/blob/e750940e3b087cf97448d71ca744c3c36254b0dd/crates/models/qwen35/src/model/qwen35/model.rs#L377-L408). Run that consumer against the previous API and the candidate.

Mapped models refuse edits and mutable access. For a checked dense edit, create a separate worker with the existing owned BF16 loader on the pinned revision. Revalidate the checkpoint identity, unique selected range, shape and actual owned storage. Copy only the selected projection into private edit scratch. Do not promote a live mapped model, expose a mutable mapping or admit a mapped tensor by checking dtype alone. Keep the existing F32-only training contract.

## Evidence and acceptance

The following observations are from a disposable prototype of the [six-pair screening example](https://github.com/ohdearquant/lattice/blob/df6b5b32f88e8b97b962471069d97dbf49ace2ba/crates/serve/examples/bench_decider_pair.rs), including the two loss passes. Both arms retain a detached 7 MiB projection. The owned arm releases the admission file before loading. The mapped arm reads the large matrices directly from it. Each uses a fresh process on the same immutable copy. Snapshot staging was outside the process measurements.

| Launch   | Peak memory footprint, bytes | Maximum resident set, bytes |
| -------- | ---------------------------: | --------------------------: |
| Owned 1  |                2,451,016,128 |               3,214,966,784 |
| Mapped 1 |                  876,202,384 |               2,496,380,928 |
| Mapped 2 |                  826,280,240 |               2,445,410,304 |
| Owned 2  |                2,430,224,832 |               3,214,819,328 |

Take the midpoint of each pair in each column. Median lifetime peak footprint fell from 2,440,620,480 to 851,241,312 bytes. Median maximum RSS fell from 3,214,893,056 to 2,470,895,616 bytes. The [measurement tool](https://github.com/apple-oss-distributions/shell_cmds/blob/main/time/time.c#L253-L300) reports the process memory charge and resident set as separate high-water marks. Clean mapped pages can be resident and reclaimable. The difference between the two maxima cannot isolate those pages. These rows reproduce the arithmetic only. The published example lacks the prototype loader. The observations establish neither a release threshold nor a speed improvement.

The [independent scoring path](https://github.com/ohdearquant/lattice/blob/bb9cf5050433617a486a1b321c07817a94007842/crates/models/qwen35/src/model/qwen35/eval.rs) already borrows fresh keys and values. Hold that change fixed on both sides of the in-repository comparison, along with the workspace layout and scorer. The prototype rows above predate that change.

### Cost before loading

An isolated, local APFS run on macOS 27.2 staged four verified files (1,524,819,064 bytes). The inputs were already read. Each row used a new destination. A separate 1 MiB fixture retained its content when its source was rewritten. Its private allocation changed from zero to 1 MiB.

| Method in launch order | Stage, ms | Verify, ms | Total, ms | Snapshot private bytes |
| ---------------------- | --------: | ---------: | --------: | ---------------------: |
| Copy and sync          |   419.251 |    591.646 |  1010.897 |          1,524,830,208 |
| Clone                  |     0.282 |    678.840 |   679.122 |                      0 |
| Clone                  |     0.282 |    667.808 |   668.090 |                      0 |
| Copy and sync          |   437.484 |    563.308 |  1000.792 |          1,524,830,208 |

Median total time was 1,005.844 ms for copies and 673.606 ms for clones. The buffered arm included file sync. The clone arm timed the clone operation without a separate sync. These procedures do not demonstrate equal crash durability. Host load was not sampled. The result gives no end-to-end latency bound.

Every snapshot reported 1,524,830,208 bytes in blocks. That was also the per-file rounded reservation at 4,096 bytes per allocation unit. Volume free space fell by 1,515,520,000 bytes for each copy and zero for each clone, recovering after each cleanup. The source weight file's reported block bytes changed by 540,672 despite an unchanged digest. Use the full reservation for both methods. A clean 4 GiB root can hold at most two such reservations.

### Conditions for enabling the loader

Before enabling the new entry point, provide a reproducible comparison in the repository.

1. Require identical tied-head resolution, input and output digests, option logits, probabilities, label mass and token losses on the same checkpoint. Cover row copies, both BF16 matrix paths, recurrence, continuation and fresh prefill. Force an unintended copy and require admission failure before scoring.
2. Reject wrong shape, dtype, nonfinite payloads, odd offset, overflow, unexpected alias, digest mismatch and untrusted files. Test source drop, clone lifetime and atomic replacement using separate inodes. Hold a live view and require a competing collector to leave the lease alone. From a separate unprivileged process with the owner's UID, ignore the locks and attempt a write-only open of the same data file without changing permissions, creating, truncating or writing. Require a successful read-only open and a permission denial for the write-only open on [Linux](https://man7.org/linux/man-pages/man2/open.2.html) and [macOS](https://developer.apple.com/library/archive/documentation/System/Conceptual/ManPages_iPhoneOS/man2/open.2.html). This checks accidental writes only. A hostile owner who changes permissions is outside the guarantee. Never truncate or modify a live mapped file in a test.
3. Measure the full process in owned, mapped, mapped, owned order. Report snapshot time, logical bytes and incremental disk cost for the buffered copy. The clone's row reads "not implemented" until [the follow-up](https://github.com/ohdearquant/lattice/issues/3802) adds one, and enabling the buffered copy does not wait for it. A clone's row distinguishes shared blocks from exclusive disk usage. Report both process maxima, page faults, cold load and end-to-end timing including staging. Require both adjacent footprint differences to favor mapping. Check ordinary owned loads for regressions.
4. Repeat the same order, inputs and identity checks in a controlled memory-pressure window. Record pressure, faults, sample counts and per-request tail latency beside the quiet run. Reclaiming mapped pages can move cost into later reads. Hold enablement if pressure costs are unmeasured or exceed the predeclared latency budget. Keep the default owned.

## Consequences

The caller trades copying every large matrix into RAM for snapshot storage, page faults and a longer file lifetime. A private copy costs space and time. A second owned loader remains available for unsupported checkpoints, mutable work and platforms without a checked immutable source. Workspace reuse and fresh-score cache changes can be evaluated independently.
