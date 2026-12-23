"""Allow only existing service modules outside the two model checks' inputs."""
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

# Refresh after rechecking compiler inputs and runtime file reads for both jobs.
AUDIT = "41de2e16dd79444af99340a960cf81c6d917dcca"
WORKFLOW = ".github/workflows/e2e-parity.yml"
REVIEWED = "11aa9ac242e5750368a943184bc2568b9f927b6b"
ROOTS = ("lattice-inference", "lattice-model-ernie45")
SERVICE = "lattice-serve"


def git(*args, data=None):
    proc = subprocess.run(
        ["/usr/bin/git", "--no-replace-objects", *args],
        input=data, check=True, capture_output=True,
    )
    if proc.stderr:
        raise ValueError("unexpected git diagnostic")
    return proc.stdout


def modules(base, head, changed):
    raw = git("diff", "--raw", "-z", "--no-abbrev", "--no-renames",
              "--ignore-submodules=none", base, head, "--")
    fields = raw.split(b"\0")
    if fields.pop() or not fields or len(fields) % 2:
        return set()
    paths, objects = [], []
    for info, path in zip(fields[::2], fields[1::2]):
        edit = re.fullmatch(rb":100644 100644 ([0-9a-f]{40}) ([0-9a-f]{40}) M", info)
        if not edit or edit[1] == edit[2]:
            return set()
        if not re.fullmatch(rb"crates/serve/src/(?!bin/)(?:[a-z_]\w*/)*[a-z_]\w*\.rs", path):
            return set()
        if path.endswith((b"/lib.rs", b"/main.rs")):
            return set()
        paths.append(path)
        objects.extend(edit.groups())
    if changed != b"\n".join(paths) + b"\n":
        return set()
    types = git("cat-file", "--batch-check=%(objecttype)", data=b"\n".join(objects) + b"\n")
    if types != b"blob\n" * len(objects):
        return set()
    return {Path(p.decode()).resolve() for p in paths}


def metadata():
    # The filter starts with an empty environment. Do not install a toolchain.
    home = Path.home()
    proc = subprocess.run(
        ["cargo", "metadata", "--locked", "--offline", "--no-deps", "--format-version=1"],
        env={"HOME": str(home), "PATH": f"{home}/.cargo/bin:/usr/bin:/bin",
             "RUSTUP_TOOLCHAIN": "stable", "RUSTUP_AUTO_INSTALL": "0"},
        capture_output=True, check=True, timeout=20,
    )
    return json.loads(proc.stdout)


def closure(graph):
    seen, todo = set(), list(ROOTS)
    while todo:
        name = todo.pop()
        if name not in seen:
            seen.add(name)
            todo.extend(graph[name])
    return seen


def locked_graph(lock, members):
    # Traverse all versions conservatively, including every non-workspace package.
    packages = lock["package"]
    if lock["version"] != 4 or not isinstance(packages, list):
        raise ValueError("unknown lock format")
    graph, identities, local = {}, {}, {}
    for package in packages:
        name, version = package["name"], package["version"]
        qualified = f"{name} {version}"
        if qualified in identities:
            raise ValueError("ambiguous package source")
        identities[qualified] = name
        identities[name] = None if name in identities else name
        graph.setdefault(name, set())
        if "source" not in package:
            if name in local:
                raise ValueError("duplicate local package")
            local[name] = version
    if local != {k: p["version"] for k, p in members.items()}:
        raise ValueError("workspace and lock differ")
    for package in packages:
        dependencies = package.get("dependencies", [])
        if not isinstance(dependencies, list):
            raise ValueError("invalid lock dependencies")
        for dep in dependencies:
            name = identities[dep]
            if not name:
                raise ValueError("unresolved lock dependency")
            graph[package["name"]].add(name)
    return graph


def independent(doc, paths, base):
    root = Path.cwd()
    if doc["version"] != 1 or doc["resolve"] is not None or Path(doc["workspace_root"]).resolve() != root:
        return False
    packages = doc["packages"]
    members = {p["name"]: p for p in packages}
    ids = {p["id"] for p in packages}
    if (len(members) != len(packages) or len(ids) != len(packages)
            or ids != set(doc["workspace_members"]) or len(ids) != len(doc["workspace_members"])):
        return False
    service = members[SERVICE]
    if not service["targets"] or any(
        Path(t["src_path"]).resolve() in paths for t in service["targets"]
    ):
        return False
    lock = locked_graph(tomllib.loads(git("show", f"{base}:Cargo.lock").decode()), members)
    dirs = {k: Path(p["manifest_path"]).resolve().parent for k, p in members.items()}
    declared = {}
    consistent = True
    for name, package in members.items():
        if package["source"] is not None or not isinstance(package["dependencies"], list):
            return False
        declared[name] = set()
        # Cargo reports the package name even on renamed edges. Keep optional,
        # development, build and platform-specific declarations without filtering.
        for dep in package["dependencies"]:
            target = dep["name"]
            consistent &= target in lock[name]
            if dep["source"] is None:
                if Path(dep["path"]).resolve() != dirs[target]:
                    return False
                declared[name].add(target)
            elif target in members:
                return False
    manifest_reach, lock_reach = closure(declared), closure(lock)
    if not consistent or SERVICE in manifest_reach or SERVICE in lock_reach:
        return False
    # Cargo does not model include_bytes!, build scripts or runtime fixtures.
    consumers = [dirs[k].relative_to(root) for k in (manifest_reach | lock_reach) & members.keys()]
    return not git("diff", "--quiet", AUDIT, base, "--", *consumers)


def eligible(base, head, changed):
    if not all(re.fullmatch("[0-9a-f]{40}", rev) for rev in (base, head)):
        return False
    paths = modules(base, head, changed)
    if not paths or git("rev-parse", "HEAD") != (head + "\n").encode():
        return False
    if git("ls-tree", base, "--", WORKFLOW) != f"100644 blob {REVIEWED}\t{WORKFLOW}\n".encode():
        return False
    git("diff", "--quiet", head, "--")
    git("diff", "--quiet", AUDIT, base, "--", ".cargo", ".gitattributes", ".gitmodules",
        "rust-toolchain*", "Cargo.lock", ":(glob)**/Cargo.toml", ":(glob)**/build.rs",
        ".github/actions", "scripts", ":!scripts/ci-serve-scope.py")
    return independent(metadata(), paths, base)


if __name__ == "__main__":
    start, end, inventory = sys.argv[1:]
    try:
        if eligible(start, end, Path(inventory).read_bytes()):
            print("modules")
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        print("Service-only scope unproven. Keeping model checks.", file=sys.stderr)
