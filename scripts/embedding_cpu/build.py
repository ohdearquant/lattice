"""Build two CPU clients in a private output directory. The input tree stays read-only."""
import argparse
import hashlib
import json
import os
import platform
import shutil
import stat
import subprocess
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent

# What a build reads from a source tree.
INPUTS = {".cargo", "Cargo.lock", "Cargo.toml", "crates", "rust-toolchain.toml"}
# For each release the commit of its tag and the tree_id of INPUTS in a checkout of that tag.
RELEASES = {
    "0.23.0": ("12377675e2012b935b0f2e34b5ab2c3dca606c6a", "012a016919a7e034438399e326cec454ec735ae6"),
    "0.24.0": ("9e62a7ab1967b407770d8d730da7e700eb53e77b", "354906af828400f52a65e44dca67e9f61ce9381a"),
    "0.25.0": ("53fdf7d005280d86d54da0d96b674f400c2ba20a", "77e356b95bdf1bbfe81e0cf95d546142999dd3fd"),
}

# Only the staging copy exposes the two private token boundaries.
BERT = """
impl BertModel {
    #[doc(hidden)]
    pub fn benchmark_ids(&self, inputs: &[TokenizedInput]) -> Result<Vec<Vec<f32>>, InferenceError> {
        match inputs {
            [input] => Ok(vec![self.encode_input(input)?]),
            _ => self.encode_packed(inputs, MAX_ENCODE_WORKING_SET_BYTES),
        }
    }
}
"""
SERVICE = """
impl NativeEmbeddingService {
    #[doc(hidden)]
    pub async fn benchmark_bert(&self) -> Result<&BertModel> {
        match self.ensure_model().await? {
            LoadedModel::Bert { model, .. } => Ok(model.as_ref()),
            _ => Err(EmbedError::InvalidInput("expected BERT".into())),
        }
    }
}
"""
ENCODER = """self.benchmark_ids(&self.tokenize(role, text)?)
    }

    #[doc(hidden)]
    pub fn benchmark_ids(&self, ids: &[u32]) -> Result<Vec<f32>, Error> {
        let hidden = self.embed(ids)?;"""

TRACE = """
static SEEN: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[doc(hidden)]
pub fn benchmark_dispatch() -> u8 {
    SEEN.load(std::sync::atomic::Ordering::Relaxed)
}

fn observed(bit: u8) {
    if benchmark_dispatch() & bit == 0 {
        SEEN.fetch_or(bit, std::sync::atomic::Ordering::Relaxed);
    }
}
"""


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tree_id(root, names=None):
    """Git's tree id of the files on disk, or of the named entries of root. No Git is needed."""
    def git_object(kind, body):
        return hashlib.sha1(b"%s %d\0" % (kind, len(body)) + body).digest()

    def tree(directory, names=None):
        rows = []
        for path in directory.iterdir():
            if names is not None and path.name not in names:
                continue
            name, mode = os.fsencode(path.name), path.lstat().st_mode
            if stat.S_ISLNK(mode):
                git_mode, oid = b"120000", git_object(b"blob", os.fsencode(os.readlink(path)))
            elif stat.S_ISDIR(mode):
                git_mode, oid = b"40000", tree(path)
            else:
                git_mode = b"100755" if mode & 0o100 else b"100644"
                oid = git_object(b"blob", path.read_bytes())
            # Git stores no empty directory and sorts a directory as if its name ended in a slash.
            if oid is not None:
                key = name + b"/" if git_mode == b"40000" else name
                rows.append((key, git_mode + b" " + name + b"\0" + oid))
        return git_object(b"tree", b"".join(row for _, row in sorted(rows))) if rows else None

    oid = tree(root, names)
    return oid.hex() if oid else None


def release_error(version, build):
    """Say why a build is not the release it is named for, or return None."""
    if version not in RELEASES:
        return f"{version} has no row in RELEASES of embedding_cpu/build.py"
    commit, source = RELEASES[version]
    if build.get("version") != version:
        return f"{version} needs a build with that workspace version"
    if build.get("revision") != commit:
        return f"{version} needs the tagged source revision"
    if build.get("source") != source:
        return f"{version} needs a build from the files of its tag"
    return None


def replace_once(path, needle, replacement):
    source = path.read_text()
    if source.count(needle) != 1:
        raise ValueError(f"check benchmark adapter against {path.name}: {needle}")
    path.write_text(source.replace(needle, replacement))


def snapshot(source, root):
    """Copy INPUTS to a new directory and return their tree_id. Refuse a copy with other bytes."""
    before = tree_id(source, INPUTS)
    root.mkdir()
    for name in sorted(INPUTS):
        path = source / name
        if path.is_dir() and not path.is_symlink():
            shutil.copytree(path, root / name, symlinks=True)
        elif path.exists():
            shutil.copy2(path, root / name, follow_symlinks=False)
    for path in root.rglob("*"):
        if path.is_symlink() and not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"{path.relative_to(root)} leads out of the copy")
    if not before == tree_id(root, INPUTS) == tree_id(source, INPUTS):
        raise ValueError("the source files changed while they were copied")
    return before


def stage(root, clients, legacy):
    """Stage the clients and return the Cargo package that owns each binary."""
    crates = root / "crates"
    shared = crates / "encoder"
    encoder = crates / "models/bert/encoder"
    split = (encoder / "Cargo.toml").is_file()
    if not split:
        encoder = shared
    packages = {}
    for client in clients:
        crate = encoder if client == "encoder" else crates / client
        packages[client] = tomllib.loads((crate / "Cargo.toml").read_text())["package"]["name"]
        dest = crate / "src/bin" / ("measure_" + client)
        dest.mkdir(parents=True)
        shutil.copyfile(HERE / (client + ".rs"), dest / "main.rs")
        shutil.copyfile(HERE / "common.rs", dest / "common.rs")
        if client == "encoder" and split:
            # Error and benchmark_dispatch still come from the shared lattice-encoder.
            replace_once(dest / "main.rs", "use lattice_encoder::{Encoder, Role};",
                         "use lattice_encoder_e5_small::{Encoder, Role};")
    replace_once(encoder / "src/lib.rs", "let hidden = self.embed(&self.tokenize(role, text)?)?;", ENCODER)
    lib = shared / "src/lib.rs"
    lib.write_text(lib.read_text() + TRACE)
    lanes = lib.with_name("lanes.rs")
    if legacy:
        replace_once(lanes, "layers::<Neon>", "crate::observed(2); layers::<Neon>")
        marker = "// SAFETY: the processor has both features.\n            unsafe { fused("
        replace_once(lanes, marker, "crate::observed(8);\n            " + marker)
        if "embed" in clients:
            client = root / "crates/embed/src/bin/measure_embed/main.rs"
            replace_once(client, "use lattice_embed::service::block_on;\n", "")
            replace_once(client, "let bert = block_on(",
                         "let rt = tokio::runtime::Builder::new_current_thread().build()?;\n"
                         "    let bert = rt.block_on(")
            replace_once(client, "Ok(block_on(", "Ok(rt.block_on(")
    elif split:
        # without_matrix runs the same NEON call. Only count the branch paired with SME2.
        sme = "return pass.run_probed::<Neon<true>>(Some(&hardware));"
        neon = "pass.run::<Neon<false>>()"
        gap = "\n        }\n        "
        replace_once(lanes, sme + gap + neon,
                     "crate::observed(1); " + sme + gap + "crate::observed(2); " + neon)
        avx = "pass.run::<array::Quad<true>>()"
        replace_once(lanes, avx, "crate::observed(4); " + avx)
    else:
        for bit, branch in enumerate(("return layers::<Neon<true>>", "layers::<Neon<false>>",
                                      "layers::<array::Quad<true>>")):
            replace_once(lanes, branch, f"crate::observed({1 << bit}); {branch}")
    for filename, addition in (("embed/src/service/native.rs", SERVICE),
                               ("models/bert/src/bert.rs", BERT)):
        path = crates / filename
        path.write_text(path.read_text() + addition)
    return packages


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--revision", required=True, help="source revision or export identifier")
    p.add_argument("--encoder-only", action="store_true")
    p.add_argument("--gemm", action="store_true", help="enable the native CPU GEMM feature for embed")
    args = p.parse_args()
    out = args.out.resolve()
    source = args.source.resolve()
    if out.is_relative_to(source / "crates"):
        p.error("place output outside crates/")
    # Cargo also reads .cargo in every directory above the one it runs in.
    if out.is_relative_to(source) and (source / ".cargo").exists():
        p.error("place output outside a source tree that has .cargo")
    out.mkdir(parents=True)
    root = out / "workspace"
    source_id = snapshot(source, root)
    workspace = tomllib.loads((root / "Cargo.toml").read_text())["workspace"]
    manifest = tomllib.loads((root / "crates/embed/Cargo.toml").read_text())
    legacy = "parallel" not in manifest["features"]
    clients = {"encoder": []}
    if not args.encoder_only:
        clients["embed"] = ["native"] if legacy else ["native", "parallel"]
        if args.gemm:
            clients["embed"].append("x86-gemm" if platform.machine() == "x86_64" else "aarch64-gemm")
    packages = stage(root, clients, legacy)
    staged = tree_id(root, INPUTS)
    build = {"revision": args.revision, "source": source_id,
             "lock": digest(root / "Cargo.lock"),
             "version": workspace["package"]["version"], "features": clients,
             "adapter": digest(Path(__file__)), "binaries": {}}
    for client, features in clients.items():
        binary = "measure_" + client
        cmd = ["cargo", "build", "--locked", "--offline", "--release", "--no-default-features",
               "-p", packages[client], "--bin", binary, "--target-dir", str(out / "target")]
        if features:
            cmd.extend(["--features", ",".join(features)])
        subprocess.run(cmd, cwd=root, check=True)
        shutil.copy2(out / "target/release" / binary, out / client)
        build["binaries"][client] = digest(out / client)
    if tree_id(root, INPUTS) != staged:
        raise SystemExit("the copied files changed during the build")
    (out / "build.json").write_text(json.dumps(build, indent=2) + "\n")


if __name__ == "__main__":
    main()
