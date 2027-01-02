"""Optional offline client build and FP32 conversion, outside all timing runs."""
import argparse
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent))
from embedding_cpu.build import digest
from embedding_cpu.runner import CONFIG, TOKENIZER, WEIGHTS, save

ARCHIVES = {
    "00d8e5e170b6a7a8eee03b3ba10d630a93c9a533906bff896550b654cf65c1e8",  # -macos-arm64
    "064492b8eaf99e693dbd593ba5274e0969474e708c24edee91c2121a8ccb31cb",  # -ubuntu-arm64
    "c6d9e1fc078b2e0de8321f014c93356b2495ccc4522482e255e5f45b161c4fe5",  # -ubuntu-x64
}
INPUTS = {
    "model.safetensors": WEIGHTS, "config.json": CONFIG, "tokenizer.json": TOKENIZER,
    "tokenizer_config.json": "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b",
    "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
}
CONVERTER = {
    "conversion/bert.py": "c7488f308fb96c9372b54222d2ab162a6bbf0e1a442f8335b0e44f1dbf934c0b",
    "convert_hf_to_gguf.py": "c687330c495475a0ba169ed94169fe232adef20f44997a483b70ab9f0cc8d9bb",
}
HEADERS = {
    "include/llama.h": "5709e3079e193accfc386c84cd7b0955aab0aa24278c50ef276efc4c33172191",
    "ggml/include/gguf.h": "108cb431b4e2c04e1ff1f1f21a8588a019da7d1f24ceca610d0d1ff0e24769fa",
    "ggml/include/ggml-backend.h": "9c6ae50c00c698b4433166dc2e938863c84245a57ab2db4c99601466d8b80482",
}


def verify(folder, hashes):
    for name, sha in hashes.items():
        if digest(folder / name) != sha:
            raise ValueError(f"source differs: {name}")


def libraries(folder):
    return {str(p.relative_to(folder)): digest(p)
            for directory in ("llama-lib", "llama-cpu")
            for p in (folder / directory).iterdir() if p.is_file()}


def build(src, archive, out):
    verify(src, HEADERS)
    sha = digest(archive)
    if sha not in ARCHIVES:
        raise ValueError("expected an official CPU archive for b13876")
    lib = out / "llama-lib"
    cpu = out / "llama-cpu"
    lib.mkdir()
    cpu.mkdir()
    with tarfile.open(archive, "r:gz") as tar:
        for item in tar:
            name = Path(item.name).name
            if name.startswith(("libggml", "libllama.")) and (".so" in name or name.endswith(".dylib")):
                item.name = name
                tar.extract(item, lib, filter="data")
                if name.startswith(("libggml-cpu", "libggml-blas")):
                    (cpu / name).symlink_to(lib / name)
    binary = out / "llama"
    subprocess.run(["c++", "-std=c++17", "-O3", "-I", src / "include", "-I", src / "ggml/include",
                    HERE / "llama.cpp", "-L", lib, "-Xlinker", "-rpath", "-Xlinker", lib,
                    "-lllama", "-lggml", "-lggml-base", "-o", binary], check=True)
    save(out / "llama.json", dict(archive=sha, headers=HEADERS, libraries=libraries(out),
                                 binary=digest(binary)))


def convert(src, model, path, unigram):
    verify(src, CONVERTER)
    verify(model, INPUTS)
    if path.suffix != ".gguf" or path.exists() or path.with_suffix(".gguf.json").exists():
        raise ValueError("supply a new .gguf path")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    sys.path[:0] = [str(src), str(src / "gguf-py")]
    import convert_hf_to_gguf

    if unigram:
        # Reuse only the vocabulary writer. XLM-R position offsets would change BERT.
        from conversion.bert import BertModel
        BertModel.set_vocab = BertModel._xlmroberta_set_vocab
    sys.argv = ["convert_hf_to_gguf.py", str(model), "--outtype", "f32", "--outfile", str(path)]
    convert_hf_to_gguf.main()
    save(path.with_suffix(".gguf.json"), dict(inputs=INPUTS, converter=CONVERTER,
         method="unigram" if unigram else "stock", gguf=digest(path)))


def artifacts(out, path):
    build = json.loads((out / "llama.json").read_bytes())
    desc = path.with_suffix(".gguf.json")
    proof = json.loads(desc.read_bytes())
    if (build["headers"] != HEADERS or build["archive"] not in ARCHIVES
            or not build["libraries"] or libraries(out) != build["libraries"]
            or proof["inputs"] != INPUTS or proof["converter"] != CONVERTER
            or proof["method"] not in ("stock", "unigram")):
        raise ValueError("unrecognized b13876 build or conversion")
    return {"binary": (out / "llama", build["binary"]), "gguf": (path, proof["gguf"]),
            "build": (out / "llama.json", None), proof["method"]: (desc, None)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    client = commands.add_parser("build")
    client.add_argument("archive", type=Path)
    client.add_argument("out", type=Path)
    converter = commands.add_parser("convert")
    converter.add_argument("model", type=Path)
    converter.add_argument("gguf", type=Path)
    converter.add_argument("--unigram", action="store_true")
    args = parser.parse_args()
    if args.command == "build":
        build(args.src.resolve(), args.archive, args.out.resolve())
    else:
        convert(args.src.resolve(), args.model.resolve(), args.gguf.absolute(), args.unigram)
