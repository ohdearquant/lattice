"""Build two CPU clients in a private output directory. The input tree stays read-only."""
import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent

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


def replace_once(path, needle, replacement):
    source = path.read_text()
    if source.count(needle) != 1:
        raise ValueError(f"check benchmark adapter against {path.name}: {needle}")
    path.write_text(source.replace(needle, replacement))


def stage(source, root, clients, legacy):
    root.mkdir()
    for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml"):
        shutil.copyfile(source / name, root / name)
    if (source / ".cargo").is_dir():
        (root / ".cargo").symlink_to(source / ".cargo", target_is_directory=True)
    for directory in ("crates", "crates/models"):
        (root / directory).mkdir()
        for path in (source / directory).iterdir():
            rel = path.relative_to(source)
            if str(rel) == "crates/models":
                continue
            if str(rel) in {"crates/encoder", "crates/embed", "crates/models/bert"}:
                shutil.copytree(path, root / rel, ignore=shutil.ignore_patterns("target"))
            else:
                (root / rel).symlink_to(path)
    for client in clients:
        dest = root / "crates" / client / "src/bin" / ("measure_" + client)
        dest.mkdir(parents=True)
        shutil.copyfile(HERE / (client + ".rs"), dest / "main.rs")
        shutil.copyfile(HERE / "common.rs", dest / "common.rs")
    lib = root / "crates/encoder/src/lib.rs"
    replace_once(lib, "let hidden = self.embed(&self.tokenize(role, text)?)?;", ENCODER)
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
    else:
        for bit, branch in enumerate(("return layers::<Neon<true>>", "layers::<Neon<false>>",
                                      "layers::<array::Quad<true>>")):
            replace_once(lanes, branch, f"crate::observed({1 << bit}); {branch}")
    for filename, addition in (("embed/src/service/native.rs", SERVICE),
                               ("models/bert/src/bert.rs", BERT)):
        path = root / "crates" / filename
        path.write_text(path.read_text() + addition)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--revision", required=True, help="source revision or export identifier")
    p.add_argument("--encoder-only", action="store_true")
    p.add_argument("--gemm", action="store_true", help="enable the native CPU GEMM feature for embed")
    args = p.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(args.source.resolve() / "crates"):
        p.error("place output outside crates/")
    out.mkdir(parents=True)
    workspace = tomllib.loads((args.source / "Cargo.toml").read_text())["workspace"]
    manifest = tomllib.loads((args.source / "crates/embed/Cargo.toml").read_text())
    legacy = "parallel" not in manifest["features"]
    clients = {"encoder": []}
    if not args.encoder_only:
        clients["embed"] = ["native"] if legacy else ["native", "parallel"]
        if args.gemm:
            clients["embed"].append("x86-gemm" if platform.machine() == "x86_64" else "aarch64-gemm")
    root = out / "workspace"
    stage(args.source.resolve(), root, clients, legacy)
    build = {"revision": args.revision, "lock": digest(root / "Cargo.lock"),
             "version": workspace["package"]["version"], "features": clients,
             "adapter": digest(Path(__file__)), "binaries": {}}
    for client, features in clients.items():
        binary = "measure_" + client
        cmd = ["cargo", "build", "--locked", "--offline", "--release", "--no-default-features",
               "-p", "lattice-" + client, "--bin", binary, "--target-dir", str(out / "target")]
        if features:
            cmd.extend(["--features", ",".join(features)])
        subprocess.run(cmd, cwd=root, check=True)
        shutil.copy2(out / "target/release" / binary, out / client)
        build["binaries"][client] = digest(out / client)
        (out / "build.json").write_text(json.dumps(build, indent=2) + "\n")


if __name__ == "__main__":
    main()
