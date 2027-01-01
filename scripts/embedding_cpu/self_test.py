"""Exercise the real reader, scheduling and output paths with no models or third-party imports."""
import csv
import io
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from .build import RELEASES, release_error, shutil, snapshot, tree_id
from .records import Different, Incomplete, covered, medians, outside_forward, paired, rotation, verdict
from .runner import ONNX, OPTIMIZER, Runner, attention, environment, optimizer_record


class Fake(Runner):
    def __init__(self, args, fault):
        super().__init__(args)
        self.fault = fault
        self.measured = {}

    def configure(self, engine):
        self.hashes[engine] = {"binary": engine}

    def corpus(self, layout):
        self.blocks = {k: "test\t1 2\n" * len(ns) for k, ns in layout.items()}
        return "holdout" if self.args.choices else "tune"

    def copy_encoder(self):
        self.hashes["copy"] = self.hashes["encoder"]

    def launch(self, arm, phase, body, decode, *, split=False):
        self.serial += 1
        self.out.mkdir(exist_ok=True)
        engine, t = arm
        output = []
        rows = iter(body.splitlines())
        for header in rows:
            if phase.startswith("round-"):
                self.measured.setdefault(phase, []).append((engine, t, header))
            mode, size, _, kept = header.split()
            require(("-split" in mode) == split)
            ns = 100 // t
            if split and mode.startswith("text"):
                ns -= 5
            if mode.endswith("-serial"):
                ns += -10 if t == 1 else 10
            if engine == "llama" and mode.endswith("-four"):
                ns -= 20
            if engine == "ort-opt":
                ns += 1
            if self.fault == "overlap" and engine == "ort" and phase == "round-7":
                ns += 20
            output.append(" ".join([str(ns)] * int(kept)))
            if engine in ("ort", "ort-opt"):
                inner = 40 // t + (5 if mode.endswith("-serial") and t == 1 else 0)
                if mode.endswith("-serial") and t == 2:
                    inner -= 5
                output.append(" ".join([str(inner)] * int(kept)))
            for _ in range(int(size)):
                next(rows)
                output.append("1" + " 0" * 383)
            if self.fault == "pack" and engine == "llama" and phase == "validate" and mode == "ids-four":
                output[-1] = "0 1" + " 0" * 382
        if self.fault == "copy" and engine == "copy" and t == 2 and phase == "round-3":
            output.pop()
        if engine == "ort" and phase == "validate" and t == 2:
            if self.fault == "wrong":
                output[-1] = "0 1" + " 0" * 382
            if self.fault == "missing":
                output.pop()
        event = dict(id=self.serial, isa="unknown", peak_rss_bytes=1000, open_ns=2000)
        return decode(io.StringIO("\n".join(output) + "\n")), event


def require(condition):
    if not condition:
        raise AssertionError("synthetic result changed")


def releases(root):
    """A release row takes the files of its tag only, whatever revision the build was told."""
    (root / "crates/a").mkdir(parents=True)
    (root / "crates/empty").mkdir()
    (root / "crates/a/lib.rs").write_text("fn main() {}\n")
    (root / "crates/a.sh").write_text("true\n")
    (root / "crates/a.sh").chmod(0o755)
    (root / "crates/link").symlink_to("a/lib.rs")
    (root / "notes.txt").write_text("not read by a build\n")
    source = tree_id(root, {"crates"})
    require(source == "d3ebe20329847f6e922ded1a32d72ff7a6326e68")
    for version, (commit, tagged) in RELEASES.items():
        build = dict(version=version, revision=commit, source=tagged)
        require(release_error(version, build) is None)
        for field, value in (("version", "0.0.1"), ("revision", "a" * 40), ("source", source)):
            require(release_error(version, dict(build, **{field: value})))
            require(release_error(version, {k: v for k, v in build.items() if k != field}))
        require(release_error("0.0.1", dict(build, version="0.0.1")))
    (root / "crates/a/lib.rs").write_text("fn main() { }\n")
    require(tree_id(root, {"crates"}) != source)


def copies(root, out):
    """A build reads a copy, and the copy has the bytes that its id names."""
    def refused(name):
        try:
            snapshot(root, out / name)
        except ValueError:
            return True
        return False

    out.mkdir()
    file = root / "crates/a/lib.rs"
    text = file.read_text()
    source = snapshot(root, out / "same")
    require(source == tree_id(root, {"crates"}) == tree_id(out / "same"))
    file.write_text("fn main() { changed() }\n")
    require((out / "same/crates/a/lib.rs").read_text() == text)

    copytree = shutil.copytree
    for restore in (True, False):
        file.write_text(text)

        def racing(*args, **kwargs):
            file.write_text("fn main() { changed() }\n")
            copytree(*args, **kwargs)
            if restore:
                file.write_text(text)

        with mock.patch.object(shutil, "copytree", racing):
            require(refused(f"race-{restore}"))
    file.write_text(text)
    (root / "crates/out").symlink_to(root / "notes.txt")
    require(refused("link"))
    (root / "crates/out").unlink()
    require(not refused("again"))


def run(experiment, thread_counts):
    arms = list(range(17))
    for i in range(0, 8, 2):
        order = rotation(arms, i, 8)
        require(order[0] == 17 * (i // 2) // 4 and sorted(order) == arms)
        require(rotation(arms, i + 1, 8) == order[::-1])
    require(thread_counts(dict(physical=18, performance=6, core_groups=[6, 12]), None)
            == [1, 2, 4, 6, 8, 12, 16, 18])
    require(attention(["resolve_fused_ops: Flash Attention enabled"]) == "flash")
    require(attention(["resolve_fused_ops: Flash Attention not supported, set to disabled"]) == "dense")
    require(attention(["flash_attn = auto", "resolve_fused_ops: Flash Attention over K/V rows enabled"]) == "unknown")
    copy = [0.99, 1.01] * 4
    require(paired({1: [4, 8], 0: [9]}, {0: [9], 1: [2]}) == [1, 3])
    require(verdict([0.98] * 8, copy) == "faster" and verdict([1.02] * 8, copy) == "slower")
    for outlier in (0.99, 1, 1.1):
        require(verdict([0.95] * 7 + [outlier], copy) == "no clear difference")
    require(verdict([1.01] * 8, copy) == "no clear difference")
    require(verdict([1.005] * 8, [1.01] * 8) == "no clear difference")
    require(verdict([0.95] * 7, copy) == "draft")
    require(covered([(20, 30), (9, 14), (1, 12), (4, 6)]) == 23)
    require(outside_forward({0: [100]}, {0: [95]}) == [0.000005, 5.0, 0])
    require(outside_forward({0: [100]}, {0: [94]})[2] == 1)
    with tempfile.TemporaryDirectory() as tmp:
        releases(Path(tmp) / "source")
        copies(Path(tmp) / "source", Path(tmp) / "copies")
        env = environment(Path(tmp), 1, "openvino")
        require(env["OPENVINO_TELEMETRY_OPTOUT"] == env["HF_HUB_OFFLINE"] == "1")

        model = Path(tmp) / "e5.onnx"
        record = model.with_name("e5.onnx.json")
        proof = dict(original_sha256=ONNX, optimized_sha256="a" * 64, command=OPTIMIZER,
                     version="1.32.0", attention_nodes=12)
        record.write_text(json.dumps(proof))
        require(optimizer_record(model) == proof)
        record.write_text(json.dumps(dict(proof, original_sha256="b" * 64)))
        try:
            optimizer_record(model)
        except Different:
            pass
        else:
            raise AssertionError("wrong optimizer source accepted")

        def simulate(name, fault=None, choices=None):
            out = Path(tmp) / name
            args = SimpleNamespace(out=out, engines=["encoder", "ort", "ort-opt", "llama"], lengths=[12, 26, 512],
                                   role="query", batches=[8], batch_lengths=[26], mixed_size=2, llama_tokens=1024,
                                   min_free_mib=1, threads=[1, 2],
                                   choices=choices, control_pairs=2 if choices else 0,
                                   primary="ids:L12", limits=[1, 1, 1, 1],
                                   rounds=8 if choices else 2, warmup=1, samples=2)
            fake = Fake(args, fault)
            meta = dict(rounds=args.rounds, warmup=1, samples=2, control_pairs=args.control_pairs)
            rc = experiment(args, fake, {}, meta)
            with (out / "table.csv").open() as f:
                table = list(csv.DictReader(f))
            if choices:
                report = (out / "table.md").read_text()
                require("Draft only" in report and "onnxruntime (ORT optimizer)" in report)
                require("](cpu-embedding-cases.md)" in report)
                detail = (out / "cpu-embedding-cases.md").read_text()
                require("Draft only" in detail and detail.count("### Raw text") == 2)
                require(detail.count("| encoder copy |") == 20 and detail.count("| B2mix |") == 20)
                require(detail.count("| L12 |") == 20 and detail.count("| B8L26 |") == 20)
                if fault == "copy":
                    require(detail.count("| incomplete |") == len(table))
                    require(rc == 1 and all(not row["ms"] for row in table))
                    require("copy reference failed" in table[0]["reason"])
                    return out
                if fault == "wrong":
                    require(rc == 0 and detail.count("| vector check |") == 20 and "cosine 0" not in detail)
                    return out
                require("| B2mix | onnxruntime | split padded to longest | 2 |" in detail)
                require("| B2mix | onnxruntime | one-by-one | 1 |" in detail)
                require("†" in report and "encoder copy" in report)
                require(fake.isolated_rss == dict.fromkeys(args.engines, 1000))
                require(fake.open_ns == dict.fromkeys(args.engines, 2000))
                for row in table:
                    if row["engine"] == "encoder copy":
                        require(json.loads(row["round_ratios"]) == [1] * 8)
                    if row["engine"] == "onnxruntime" and row["case"] == "ids:B8L26" and row["setting"] == "one":
                        require(row["vs_encoder"] == ("no clear difference" if fault else "faster"))
                        require(float(row["median_ratio"]) == 0.9)
            count = 100 if choices else 118
            require(len(table) == count and b"\r" not in (out / "table.csv").read_bytes())
            for boundary in ("ids", "text"):
                with (out / f"{boundary}.csv").open() as f:
                    primary = list(csv.DictReader(f))
                require(len(primary) == count // 2 and "engine_ms" not in primary[0])
                require(all(r["case"].startswith(boundary + ":") for r in primary))
            if fault in ("wrong", "missing", "pack"):
                engine = "llama" if fault == "pack" else "ort"
                label = "llama.cpp" if fault == "pack" else "onnxruntime"
                require(all(e[0] != engine for rows in fake.measured.values() for e in rows))
                why = "missing vector" if fault == "missing" else "cosine"
                require(all(why in row["reason"] and not row["ms"] for row in table if row["engine"] == label))
                require(rc == int(fault == "missing"))
            else:
                for i in range(0, args.rounds, 2):
                    arm = fake.measured[f"round-{i}"]
                    require(arm and arm == fake.measured[f"round-{i+1}"][::-1])
                    if choices:
                        require([e[1:] for e in arm if e[0] == "encoder"] == [e[1:] for e in arm if e[0] == "copy"])
                require(rc == 0 and all(row["ms"] and row["ms_x_threads"] for row in table))
                require(all(bool(row["engine_ms"]) == row["engine"].startswith("onnxruntime") for row in table))
            return out

        sweep = simulate("sweep") / "choices.json"
        selection = json.loads(sweep.read_text())["best"]
        require(selection["encoder"]["text:L12"]["best"][0] == 1)
        require(selection["ort"]["ids:B2mix"] == {
            "one": [1, "ids:B2mix:serial"], "best": [2, "ids:B2mix"]})
        require(selection["ort"]["text:B2mix"] == {
            "one": [1, "text:B2mix:serial"], "best": [2, "text:B2mix:split"]})
        require(selection["llama"]["ids:B8L26"] == {
            "one": [1, "ids:B8L26:four"], "best": [2, "ids:B8L26:four"]})
        require(json.loads(sweep.read_text())["ort_choices"]["ids:B8L26"] == {"one": "ort", "best": "ort"})
        simulate("measure", choices=sweep)
        simulate("copy", "copy", sweep)
        simulate("excluded", "wrong", sweep)
        simulate("overlap", "overlap", sweep)
        simulate("pack", "pack")
        simulate("wrong", "wrong")
        simulate("missing", "missing")
        try:
            medians({}, {("ort", 1): {"ids:L12": 1}}, 1)
        except Incomplete:
            pass
        else:
            raise AssertionError("missing row went unnoticed")
    print("Synthetic sweep, control, vector rejection and missing rows checked.")
