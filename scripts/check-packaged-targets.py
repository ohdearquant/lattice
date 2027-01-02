"""Run from the workspace root with Python 3.11.4+ and a warm offline Cargo cache.

    python3 scripts/check-packaged-targets.py /new/output/dir
Use --default-only for a partial check on hosts without macOS.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
from pathlib import Path

# These auto-discovered targets need an encoder's file writer, large tokenizer
# fixtures or a sibling's Metal sources. All must still exist in the workspace.
LOCAL = {
    "lattice-model-bert": {("example", "convert_encoder"), ("test", "encoder_file")},
    "lattice-model-embeddinggemma2": {
        ("example", "convert_embeddinggemma2_encoder"),
        ("test", "eg2_encoder_file"),
    },
    "lattice-inference": {
        ("test", "bert_from_bytes_max_tokens"),
        ("test", "bert_lora_bounds_regression"),
        ("test", "tokenizer_max_seq_len_boxed"),
    },
    "lattice-metal-runtime": {("test", "tensorops_gemm_timing")},
}
FIXTURES = {
    "qwen35_0_8b_config.json": ("arch", "embed", "quant", "serve"),
    "gemma4/e2b_config.json": ("arch", "serve"),
}


def packages(root, *flags):
    output = subprocess.check_output(
        ["cargo", "metadata", "--offline", "--no-deps", "--format-version", "1", *flags],
        cwd=root,
    )
    meta = json.loads(output)
    if Path(meta["workspace_root"]).resolve() != root:
        sys.exit(f"expected an independent Cargo root at {root}")
    return {p["name"]: p for p in meta["packages"] if p["publish"] != []}


def targets(pkg):
    return {(kind, t["name"]) for t in pkg["targets"] for kind in t["kind"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory outside the checkout")
    parser.add_argument("--default-only", action="store_true")
    args = parser.parse_args()
    root, work = Path.cwd(), args.output.resolve()
    if work.is_relative_to(root) or work.exists():
        parser.error("choose a new output directory outside the checkout")
    if not hasattr(tarfile, "data_filter"):
        parser.error("use a patched Python with tarfile.data_filter")
    # Outside the checkout, rustup no longer sees rust-toolchain.toml.
    pin = tomllib.loads((root / "rust-toolchain.toml").read_text())["toolchain"]["channel"]
    os.environ.setdefault("RUSTUP_TOOLCHAIN", pin)
    rustc = subprocess.check_output(["rustc", "-vV"], text=True)
    host = rustc.split("host: ")[1].splitlines()[0]
    if not args.default_only and not host.endswith("-apple-darwin"):
        parser.error("the full check needs macOS, or request --default-only")
    publish = (root / "scripts/publish.sh").read_text()
    roster = re.findall(r"^publish_crate (lattice-[\w-]+)", publish, re.M)
    members = packages(root, "--locked")
    if LOCAL.keys() - members.keys() or sorted(roster) != sorted(members):
        sys.exit(f"review publish.sh and LOCAL against Cargo: {roster} vs {sorted(members)}")

    work.mkdir(mode=0o700, parents=True)
    os.environ["CARGO_TARGET_DIR"] = str(work / "target")
    print(rustc, subprocess.check_output(["cargo", "-V"], text=True).strip(), work, flush=True)
    selected = [arg for name in roster for arg in ("-p", name)]
    with (work / "package.log").open("w") as log:
        subprocess.run(
            ["cargo", "package", "--offline", "--locked", "--no-verify", *selected],
            stdout=log, stderr=subprocess.STDOUT, check=True,
        )

    packed = {}
    with (work / "sizes.tsv").open("w") as sizes:
        for name in roster:
            stem = f"{name}-{members[name]['version']}"
            path = work / "target/package" / f"{stem}.crate"
            print(name, path.stat().st_size, sep="\t", file=sizes)
            with tarfile.open(path, "r:gz") as archive:
                for f in archive:
                    parts = Path(f.name).parts
                    if not (f.isfile() or f.isdir()) or parts[:1] != (stem,) or ".." in parts:
                        sys.exit(f"unexpected archive entry in {name}: {f.name}")
                archive.extractall(work / "unpacked", filter="data")
            packed[name] = work / "unpacked" / stem

    errors = []
    for fixture, users in FIXTURES.items():
        rel = Path("tests/fixtures") / fixture
        original = (root / "crates/inference" / rel).read_bytes()
        for user in ("inference", *users):
            path = packed[f"lattice-{user}"] / rel
            if not path.is_file() or path.read_bytes() != original:
                errors.append(f"missing or stale fixture: {path}")

    os.environ["CARGO_TARGET_DIR"] = str(work / "check")
    for name, source in packed.items():
        # Keep each root separate from its dependencies. Use the workspace's
        # locked versions as a starting point, then let Cargo prune unused entries.
        dest = work / "roots" / name
        shutil.copytree(source, dest)
        shutil.copyfile(root / "Cargo.lock", dest / "Cargo.lock")
        (dest / ".cargo").mkdir(exist_ok=True)
        with (dest / ".cargo/config.toml").open("x") as config:
            print("[patch.crates-io]", file=config)
            for dep, path in packed.items():
                if dep != name:
                    local = json.dumps(str(path), ensure_ascii=False)
                    print(dep, "= { path =", local, "}", file=config)
        pkg = packages(dest)[name]
        before, after = targets(members[name]), targets(pkg)
        if before - after != LOCAL.get(name, set()) or after - before:
            diff = f"dropped {sorted(before - after)}, added {sorted(after - before)}"
            errors.append(f"{name} {diff}")

        profiles = {"default": []}
        if not args.default_only:
            selected = [key for key in ("f16", "metal-gpu") if key in members[name]["features"]]
            if selected:
                profiles["apple"] = ["--features", ",".join(selected)]
        for label, flags in profiles.items():
            log = work / f"{name}.{label}.log"
            command = ["cargo", "check", "--offline", "--target", host, "--all-targets"]
            with log.open("w") as output:
                check = subprocess.run(
                    [*command, "--keep-going", "--message-format", "short", *flags],
                    cwd=dest, stdout=output, stderr=subprocess.STDOUT,
                )
            print(name, label, *flags, f"exit={check.returncode}", flush=True)
            if check.returncode:
                errors.append(f"check failed: {log}")
        for dep in tomllib.loads((dest / "Cargo.lock").read_text())["package"]:
            if dep["name"] in members and "source" in dep:
                errors.append(f"{name} used a registry or Git copy of {dep['name']}")

    scope = "default only" if args.default_only else "default + applicable Apple features"
    print(f"{len(packed)} packages, {scope}, errors={len(errors)}")
    if errors:
        sys.exit("\n".join(errors))


if __name__ == "__main__":
    main()
