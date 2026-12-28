"""Prove the two expensive tune checks are independent at the tested merge."""
import re
import subprocess
import sys
import tomllib
from pathlib import Path

SRC = "crates/tune/src/"
LIB = SRC + "lib.rs"
MANIFEST = "crates/tune/Cargo.toml"
EDIT = SRC + "checked_edit"
TRAIN = SRC + "pretrain/"


def isolated(paths):
    if not paths or any(p.rsplit("/", 1)[-1] in {"Cargo.toml", "Cargo.lock"} for p in paths):
        return False
    return all(p.startswith(TRAIN) for p in paths) or all(
        p == EDIT + ".rs" or p.startswith(EDIT + "/") for p in paths
    )


def git(*args):
    proc = subprocess.run(
        ["/usr/bin/git", "--no-replace-objects", *args], capture_output=True, check=True
    )
    if proc.stderr:
        raise OSError(proc.stderr)
    return proc.stdout.decode()


def independent(rev):
    # A later change outside these modules can invalidate an earlier reachability audit.
    manifest_seen = False
    for entry in git("ls-tree", "-rz", rev).rstrip("\0").split("\0"):
        meta, path = entry.split("\t", 1)
        if not path.endswith(".rs") and path.rsplit("/", 1)[-1] != "Cargo.toml":
            continue
        mode, kind, oid = meta.split()
        if kind != "blob" or mode not in {"100644", "100755"}:
            return False
        if path.endswith(".rs"):
            continue
        manifest = tomllib.loads(git("cat-file", "blob", oid))
        if path == MANIFEST:
            features = manifest["features"]
            manifest_seen = isinstance(features.pop("pretrain"), list)
        if re.search(r"\b(pretrain|checked_edit)\b", repr(manifest)):
            return False

    if not manifest_seen:
        return False
    lib = git("show", f"{rev}:{LIB}")
    if (
        lib.count("checked_edit") != 1
        or lib.count("pretrain") != 2
        or "\n#[cfg(test)]\nmod checked_edit;\n" not in "\n" + lib
        or '\n#[cfg(feature = "pretrain")]\npub mod pretrain;\n' not in "\n" + lib
    ):
        return False
    # Keep lib.rs as a positive control. Other Rust roots include tune's own bins.
    matches = git(
        "grep", "-alzwE", "checked_edit|pretrain", rev, "--", "*.rs",
        f":!{EDIT}.rs", f":!{EDIT}/**", f":!{TRAIN}**",
    )
    return matches == f"{rev}:{LIB}\0"


if __name__ == "__main__":
    revision, changed = sys.argv[1:]
    paths = Path(changed).read_bytes().decode().removesuffix("\n").split("\n")
    if isolated(paths) and independent(revision):
        print("isolated")
