"""Check the merge for isolated tune changes and documentation-only app inputs."""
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


def app_docs(paths, base, rev):
    """Only the app selector supplies a base. Check the same complete diff a second way."""
    if not re.fullmatch("[0-9a-f]{40}", base) or not re.fullmatch("[0-9a-f]{40}", rev):
        return False
    readmes = {p for p in paths if re.fullmatch(r"crates/(?:models/)?[a-z0-9_-]+/README\.md", p)}
    docs = re.compile(r"docs/(?:[\w-]+/)*[\w.-]+\.md", re.ASCII)
    if not readmes or any(p not in readmes and p != "README.md" and not docs.fullmatch(p) for p in paths):
        return False

    # Only edits of existing text files. A rename must show up as deletion plus addition.
    rows = git("diff", "--no-renames", "--no-ext-diff", "--no-textconv", "--no-abbrev",
               "--raw", "--numstat", "--ignore-submodules=none", "-z", base, rev, "--").split("\0")
    n = len(paths)
    if len(rows) != 3 * n + 1 or rows[-1] or rows[1:2 * n:2] != paths:
        return False
    for i, path in enumerate(paths):
        if not re.fullmatch(r":100644 100644 [0-9a-f]{40} [0-9a-f]{40} M", rows[2 * i]):
            return False
        if not re.fullmatch(r"\d+\t\d+\t" + re.escape(path), rows[2 * n + i]):
            return False

    manifests = {p.removesuffix("README.md") + "Cargo.toml" for p in readmes}
    for entry in git("ls-tree", "-rz", rev, "--", "crates", "build.rs").rstrip("\0").split("\0"):
        mode, path = entry.split("\t", 1)
        if not mode.startswith(("100644 blob ", "100755 blob ")) or Path(path).name == "build.rs":
            return False
        manifests.discard(path)
    if manifests:
        return False

    # Include multiline literal references. Keep the packaging script as a positive control.
    names = {p.split("/")[-1].lower() for p in paths}
    # A concat! can put the README stem and the Markdown suffix in separate literals.
    names.update(("cargo_pkg_readme", 'readme"', '".md"'))
    flags = [arg for name in sorted(names) for arg in ("-e", name)]
    lines = git("grep", "-ahiF", "-e", "cargo build --release", *flags, rev, "--",
                "*.rs", "scripts/build-app-bins.sh")
    return "cargo build --release" in lines and not any(
        any(name in line.lower() for name in names)
        for line in lines.splitlines() if not line.lstrip().startswith("//")
    )


if __name__ == "__main__":
    revision, changed, *app_base = sys.argv[1:]
    paths = Path(changed).read_bytes().decode().removesuffix("\n").split("\n")
    if isolated(paths) and independent(revision):
        print("isolated")
    elif len(app_base) == 1 and app_docs(paths, app_base[0], revision):
        print("app-docs")
