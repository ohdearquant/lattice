"""Launch one worker per engine and thread count, never including startup in a sample."""
import json
import math
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from . import host
from .build import digest
from .records import Different, Incomplete, Unfinished, check, parse

HERE = Path(__file__).resolve().parent
GRAPHS = ("ort", "ort-opt", "torch", "openvino")
POLL_S = 0.05
WEIGHTS = "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477"
TOKENIZER = "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"
ONNX = "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665"
OV_XML = "d5268b47f8d05ca885ffbc77f136c3406ac6acdf85c482caec66eebab7fa5176"
OV_BIN = "22f5a10ec005a1606ec42758dedd52b59dfcb6e3d85de0b6b86946d0bc6cf232"
CONFIG = "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959"
OPTIMIZER = ("-IB -m onnxruntime.transformers.optimizer --input "
             "model.onnx --output e5.optimized.onnx --model_type bert "
             "--num_heads 12 --hidden_size 384 --opt_level 1")


def optimizer_record(path):
    sidecar = path.with_name(path.name + ".json")
    if not sidecar.is_file():
        raise Unavailable("missing optimizer record")
    try:
        info = json.loads(sidecar.read_bytes())
    except ValueError as exc:
        raise Different("invalid optimizer record") from exc
    if (not isinstance(info, dict) or info.get("original_sha256") != ONNX
            or info.get("version") != "1.32.0" or info.get("command") != OPTIMIZER
            or type(info.get("attention_nodes")) is not int or not 0 <= info["attention_nodes"] <= 12
            or not isinstance(info.get("optimized_sha256"), str)
            or len(info["optimized_sha256"]) != 64 or info["optimized_sha256"] == ONNX):
        raise Different("unrecognized optimized ONNX provenance")
    return info


def attention(lines):
    modes = {v for line in lines for text, v in (
        ("Flash Attention enabled", "flash"),
        ("Flash Attention not supported, set to disabled", "dense"),
    ) if line.rstrip().endswith("resolve_fused_ops: " + text)}
    if len(modes) > 1:
        raise Different("inconsistent llama.cpp attention modes")
    return next(iter(modes), "unknown")


class Unavailable(RuntimeError):
    pass


def cases(args):
    layout = {f"L{n}": [n] for n in args.lengths}
    for size in args.batches:
        for length in args.batch_lengths:
            layout[f"B{size}L{length}"] = [length] * size
    if args.mixed_size:
        layout[f"B{args.mixed_size}mix"] = [
            args.lengths[i % len(args.lengths)] for i in range(args.mixed_size)]
    return layout


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def append(path, obj):
    with path.open("a") as out:
        print(json.dumps(obj, allow_nan=False), file=out)


def environment(out, threads, engine):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", OPENVINO_TELEMETRY_OPTOUT="1",
               TOKENIZERS_PARALLELISM="false",
               PYTHONDONTWRITEBYTECODE="1", HF_HOME=str(out), TMPDIR=str(out),
               XDG_CACHE_HOME=str(out), OPENBLAS_NUM_THREADS="1")
    if engine == "llama":
        for key in ("GGML_BACKEND_PATH", "DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH"):
            env.pop(key, None)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS"):
        env[key] = str(max(threads, 1))
    return env


class Runner:
    def __init__(self, args):
        self.args = args
        self.out = args.out
        self.serial = 0
        self.commands = {}
        self.hashes = {}
        self.versions = {}
        self.reference = {}
        self.blocks = {}
        self.observed = {}
        self.peak = {}
        self.isolated_rss = {}
        self.open_ns = {}
        self.forwards = {}
        self.unfinished = {}

    def configure(self, engine):
        a = self.args
        worker = "ort" if engine == "ort-opt" else engine
        binary = getattr(a, worker + "_python" if engine in GRAPHS else engine)
        optimizer = None
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise Unavailable("not installed")
        files = {"binary": (binary, None)}
        if engine == "encoder":
            files["encoder"] = (a.encoder_file, None)
            cmd = [binary, a.encoder_file, a.role]
        elif engine == "llama":
            from .llama_setup import artifacts
            try:
                files = artifacts(a.bin_dir, a.gguf)
            except OSError as exc:
                raise Unavailable("missing GGUF or CPU build") from exc
            except (KeyError, TypeError, ValueError) as exc:
                raise Different("invalid GGUF or CPU build metadata") from exc
            cmd = [binary, a.gguf, a.role]
        else:
            files["tokenizer"] = (a.model / "tokenizer.json", TOKENIZER)
            model = a.model
            if engine in ("embed", "torch"):
                files["weights"] = (a.model / "model.safetensors", WEIGHTS)
                files["config"] = (a.model / "config.json", CONFIG)
            elif engine == "openvino":
                model = a.openvino_xml
                files["xml"] = (model, OV_XML)
                files["bin"] = (model.with_suffix(".bin"), OV_BIN)
            else:
                files["onnx"] = (a.onnx, ONNX)
                model = a.onnx
                if engine == "ort-opt":
                    model = a.ort_optimized
                    optimizer = optimizer_record(model)
                    files["optimized"] = (model, optimizer["optimized_sha256"])
            if engine == "embed":
                cmd = [binary, model, a.role]
            else:
                leaf = {"ort": "ort.py", "torch": "torch_cpu.py", "openvino": "openvino_cpu.py"}
                files["worker"] = (HERE / leaf[worker], None)
                files["graph"] = (HERE / "graph.py", None)
                cmd = [binary, "-IB", HERE / "graph.py", worker, model, a.role]
        hashes = {}
        for name, (path, expected) in files.items():
            if not path.is_file():
                raise Unavailable(f"missing {name}")
            hashes[name] = digest(path)
            if expected and hashes[name] != expected:
                raise Different(f"{name} digest differs")
        if optimizer:
            hashes["optimizer"] = optimizer
        self.hashes[engine] = hashes
        self.commands[engine] = cmd

    def copy_encoder(self):
        clone = self.out / "encoder-copy"
        shutil.copy2(self.args.encoder, clone)
        if digest(clone) != self.hashes["encoder"]["binary"]:
            raise Incomplete("encoder copy differs")
        self.hashes["copy"] = dict(self.hashes["encoder"])
        self.commands["copy"] = [clone, *self.commands["encoder"][1:]]

    def launch(self, arm, phase, body, decode, *, split=False):
        engine, threads = arm
        intra = 1 if split else threads
        cmd = [*self.commands[engine], str(intra)]
        if engine in GRAPHS:
            cmd.extend([self.args.model, str(threads if split else 1), phase])
        if engine == "llama":
            cmd.extend([str(self.args.llama_tokens), self.args.bin_dir / "llama-cpu"])
        self.serial += 1
        log = self.out / f"{self.serial:05d}-{engine}.log"
        before = host.boundary()
        event = dict(id=self.serial, engine=engine, phase=phase, threads=threads,
                     before=before, stderr=log.name)
        free = before["available_bytes"]
        if free is not None and free < self.args.min_free_mib * 2**20:
            event["reason"] = "low memory before load"
            append(self.out / "processes.jsonl", event)
            raise Unavailable(event["reason"])
        with tempfile.TemporaryFile(mode="w+", dir=self.out) as inp, \
                tempfile.TemporaryFile(mode="w+", dir=self.out) as out, log.open("w") as err:
            inp.write(body)
            inp.seek(0)
            with subprocess.Popen(cmd, stdin=inp, stdout=out, stderr=err, cwd=self.out,
                                  env=environment(self.out, intra, engine)) as proc:
                expired = False
                polls = math.ceil(self.args.step_limit / POLL_S)
                # wait4 attributes the high-water mark to this child, not the largest previous child.
                # The kill is sent only while wait4 has not reaped the child, so the pid is still its own.
                while True:
                    done, status, usage = os.wait4(proc.pid, os.WNOHANG)
                    if done:
                        break
                    if not expired and polls <= 0:
                        expired = True
                        os.kill(proc.pid, signal.SIGKILL)
                    polls -= 1
                    time.sleep(POLL_S)
                proc.returncode = os.waitstatus_to_exitcode(status)
            err.flush()
            rss = usage.ru_maxrss * (1 if host.MAC else 1024)
            event.update(after=host.boundary(), pid=proc.pid, exit=proc.returncode,
                         peak_rss_bytes=rss, cpu_s=usage.ru_utime + usage.ru_stime)
            lines = log.read_text(errors="replace").splitlines()
            isa = "unknown"
            for line in lines:
                if line.startswith("open_ns="):
                    event["open_ns"] = int(line[8:])
                if line.startswith("dispatch_bits="):
                    bits = int(line.split("=")[1])
                    names = [name for mask, name in ((1, "SME2"), (2, "NEON"), (4, "AVX2+FMA"),
                                                        (8, "x86 FMA branch"))
                             if bits & mask]
                    if names:
                        isa = "observed " + ",".join(names)
                if line.startswith("executed ") and phase == "validate" and engine == "openvino":
                    event["executed_types"] = json.loads(line[9:])
                if line.startswith("settings "):
                    event["settings"] = json.loads(line[9:])
            if engine == "llama":
                event.setdefault("settings", {})["attention"] = attention(lines)
            event["isa"] = isa
            stopped = expired and proc.returncode == -signal.SIGKILL
            if stopped:
                event["reason"] = f"did not finish in {self.args.step_limit} s"
            append(self.out / "processes.jsonl", event)
            if stopped:
                raise Unfinished(event["reason"])
            if proc.returncode == 77:
                raise Unavailable("not installed")
            if proc.returncode:
                if any("token mismatch" in s for s in lines):
                    raise Different("not comparable: token mismatch")
                if engine == "llama" and any(s.startswith(("unexpected vocabulary", "expected E5-small",
                        "expected F32", "unsupported embedding context")) for s in lines):
                    raise Different("not comparable: " + lines[-1])
                raise Incomplete(f"worker exited {proc.returncode}, see {log.name}")
            if threads == 0:
                for name, sha in (("model.safetensors", WEIGHTS), ("tokenizer.json", TOKENIZER)):
                    if not any(f"{name} sha256={sha}" in line for line in lines):
                        raise Different(f"encoder source mismatch for {name}")
            if engine in ("ort", "ort-opt") and event.get("settings", {}).get("version") != "1.32.0":
                raise Different("expected onnxruntime 1.32.0")
            if "settings" in event:
                version = {k: event["settings"][k] for k in ("version", "build", "numpy", "tokenizers", "transformers", "telemetry", "attention")
                           if k in event["settings"]}
                if self.versions.setdefault(engine, version) != version:
                    raise Different(f"{engine} version changed")
            out.seek(0)
            return decode(out), event

    def corpus(self, layout):
        offset = 1 if self.args.choices is None else 1_000_001
        requested = [n for sizes in layout.values() for n in sizes]
        body = "".join(f"{n} {i + offset}\n" for i, n in enumerate(requested))
        lines, _ = self.launch(("encoder", 0), "corpus", body, lambda stream: stream.readlines())
        if len(lines) != len(requested):
            raise Incomplete("missing corpus row")
        for line, n in zip(lines, requested, strict=True):
            raw, ids = line.rstrip("\n").split("\t")
            tokens = list(map(int, ids.split()))
            if not raw or len(tokens) != n or min(tokens) < 0 or max(tokens) >= 250037:
                raise Incomplete("invalid corpus row")
        cursor = 0
        for name, lengths in layout.items():
            self.blocks[name] = "".join(lines[cursor:cursor + len(lengths)])
            cursor += len(lengths)
        path = self.out / "corpus.tsv"
        path.write_text("".join(lines))
        return digest(path)

    def run(self, arm, phase, spec, samples, warm=0):
        reverse = phase.startswith("round-") and int(phase.split("-")[1]) % 2
        keys = list(reversed(spec)) if reverse else spec
        result = {}
        for parallel in ((True, False) if reverse else (False, True)):
            known = self.unfinished.get(arm, {})
            group = {k: spec[k] for k in keys if (":split" in k) == parallel and k not in known}
            if group:
                result.update(self.attempt(arm, phase, group, samples, warm, parallel))
        return result

    def attempt(self, arm, phase, group, samples, warm, split):
        """After a stopped worker each of its cases gets one run alone. A sweep drops what stops again."""
        try:
            return self.subset(arm, phase, group, samples, warm, split)
        except Unfinished:
            if arm[0] == "encoder":
                raise
        result = {}
        for key, n in group.items():
            try:
                result.update(self.subset(arm, phase, {key: n}, samples, warm, split))
            except Unfinished as exc:
                if self.args.choices:
                    raise
                self.unfinished.setdefault(arm, {})[key] = str(exc)
        return result

    def subset(self, arm, phase, spec, samples, warm, split):
        parts = []
        for key, n in spec.items():
            mode, label, *strategy = key.split(":")
            if strategy:
                mode += "-" + strategy[0]
            parts.append(f"{mode} {n} {warm} {samples}\n" + self.blocks[label])
        body = "".join(parts)
        inner = arm[0] in GRAPHS
        rows, event = self.launch(arm, phase, body, lambda f: parse(f, spec, samples, inner=inner),
                                  split=split)
        if not self.reference:
            if arm != ("encoder", 1) or samples:
                raise Incomplete("missing reference")
            self.reference = {key[4:]: row[1] for key, row in rows.items() if key.startswith("ids:")}
        if samples:
            append(self.out / "raw.jsonl", {"process": event["id"], "stage": phase,
                   "engine": arm[0], "threads": arm[1],
                   "ns": {k: row[0] for k, row in rows.items()},
                   "engine_ns": {k: row[2] for k, row in rows.items()} if inner else None})
        floors = check(rows, self.reference, spec)
        if not samples:
            append(self.out / "cosines.jsonl", dict(process=event["id"], minimum=floors))
        if phase == "memory":
            if event.get("open_ns", 0) <= 0:
                raise Incomplete("missing model setup time")
            self.open_ns[arm[0]] = event["open_ns"]
            self.isolated_rss[arm[0]] = event["peak_rss_bytes"]
        if phase.startswith("round"):
            for key in spec:
                case = (*arm, key)
                if inner:
                    turn = int(phase.split("-")[1])
                    self.forwards.setdefault(case, {})[turn] = rows[key][2]
                self.observed.setdefault(case, set()).add(event["isa"])
                self.peak[case] = max(self.peak.get(case, 0), event["peak_rss_bytes"])
        return {key: row[0] for key, row in rows.items()}
