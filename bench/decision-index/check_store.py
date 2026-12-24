"""Check the CPU stores against ADR-098 decision 7 on the decider-0.8b sample."""
import argparse
import errno
import fcntl
import hashlib
import http.client
import json
import math
import os
import re
import signal
import stat
import struct
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from decimal import Decimal
from itertools import batched, islice
from pathlib import Path
from tempfile import TemporaryDirectory

PREFIX, TOTAL = 300, 2000
VECTOR = struct.Struct("<1024f")
POINT = "final_norm_after_last_decoder_layer"
RECAPTURE = ("The original raw dumps lack a capture record. Re-capture both reference slots "
             "(rows 0 and 233) at the final norm output after the last decoder layer in f32 "
             "and supply --reference-capture.")
EPS = Decimal("0.001")
BOUNDS = {
    "A": "hidden state < 1e-3 in f32",
    "B": "max |delta p| <= 1e-3 per option, argmax 300 of 300",
    "C": "index within 0.5 points",
}
SCORER = Path(__file__).with_name("score_sample.py")


class RecaptureRequired(ValueError):
    """The hidden-state reference needs a new capture."""


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line, object_pairs_hook=unique)


def number(value):
    require(type(value) in (float, int) and math.isfinite(value), "expected a finite number")
    return Decimal(str(value))


def max_abs(actual, reference, positions):
    require(positions in (1, 2) and len(actual) == VECTOR.size and len(reference) == VECTOR.size * positions,
            "wrong hidden vector length")
    left = VECTOR.unpack(actual)
    worst = 0.0
    for right in VECTOR.iter_unpack(reference):
        require(all(map(math.isfinite, left + right)), "nonfinite decision state")
        worst = max(worst, max(abs(a - b) for a, b in zip(left, right, strict=True)))
    return worst


def hidden(first, second):
    short, long = max_abs(*first), max_abs(*second)
    return max(short, long) < 1e-3, f"row0_max_abs={short:.9g} row233_max_abs={long:.9g}"


def answers(row, response):
    got = response["answers"]
    require(got.keys() == row["questions"].keys() and got, f"{row['id']} question mismatch")
    probabilities, labels = {}, {}
    for name, question in row["questions"].items():
        answer = got[name]
        kind = question["type"]
        require(answer["type"] == kind, f"{name} answer type mismatch")
        if kind == "noul":
            p = number(answer["noul"])
            probabilities[name, "yes"] = p
            labels[name] = p > Decimal("0.5")
        else:
            require(kind == "choice", f"unsupported question type {kind}")
            options = answer["probabilities"]
            require(options.keys() == question["criteria"].keys(), f"{name} option mismatch")
            values = {k: number(v) for k, v in options.items()}
            # The wire label is selected before rounding and disambiguates ties.
            choice = answer["choice"]
            require(values[choice] == max(values.values()), f"{name} nonmaximal choice")
            labels[name] = choice
            probabilities.update({(name, k): v for k, v in values.items()})
    require(all(0 <= p <= 1 for p in probabilities.values()), "invalid probability")
    return probabilities, labels


def compare(sample, reference, actual):
    worst, where, flips, refused, matched, count = 0, "-", 0, 0, 0, 0
    for row, ref, got in zip(sample, reference, actual, strict=True):
        key = row["id"]
        require(ref["id"] == got["id"] == key, f"row mismatch at {key}")
        require(ref["status"] == 200, f"missing reference for {key}")
        expected, choices = answers(row, ref["body"])
        if got["status"] != 200:
            refused += 1
            continue
        observed, picked = answers(row, got["body"])
        count += len(picked)
        changed = sum(picked[k] != v for k, v in choices.items())
        flips += changed
        delta, name, option = max((abs(observed[k] - v), *k) for k, v in expected.items())
        if delta > worst:
            worst, where = delta, f"{key}/{name}/{option}"
        matched += int(changed == 0)
    return worst <= EPS and matched == PREFIX and refused == 0, (
        f"max_dp={worst} worst={where} argmax={matched}/{PREFIX} questions={count} "
        f"flips={flips} refused={refused}")


def index_bound(candidate, reference, refused, reference_refused):
    delta = abs(number(candidate) - number(reference))
    return delta <= Decimal("0.5"), (
        f"index={candidate} refused={refused} reference={reference} "
        f"reference_refused={reference_refused} abs_diff={delta} rows={TOTAL}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_capture(record, prompts):
    if not (isinstance(record, dict) and record.get("point") == POINT and record.get("dtype") == "f32le" and
            record.get("width") == 1024 and record.get("prompts") == prompts):
        raise RecaptureRequired(RECAPTURE)


def prepare(a):
    if not a.reference_capture or not a.reference_capture.is_file():
        raise RecaptureRequired(RECAPTURE)
    prompts = [dict(row=row, slot=slot, ids_sha256=digest(ids), hidden_sha256=digest(hidden))
               for row, slot, ids, hidden in ((0, 254, a.row0_ids, a.row0_hidden),
                                              (233, 2168, a.row233_ids, a.row233_hidden))]
    check_capture(json.loads(a.reference_capture.read_text(), object_pairs_hook=unique), prompts)
    require(0 < a.chunk <= TOTAL, "chunk size outside sample")
    require(a.kit_python.is_file() and a.suite_dir.is_dir(), "missing kit interpreter or suite")
    if a.reference_index is not None:
        number(a.reference_index)
        require(a.reference_refused is not None and 0 <= a.reference_refused <= TOTAL,
                "supply --reference-refused with --reference-index")
    ids, runs = {}, set()
    for row in records(a.sample):
        key, run = row["id"], row["_evaluation"]["run_id"]
        require(key and run and key not in ids and run not in runs, "invalid or duplicate ID")
        ids[key] = None
        runs.add(run)
    require(len(ids) == TOTAL, "wrong sample size")
    sample = list(ids)
    require(sample[0] == "BFCL-tool-selection:simple:simple_219" and
            sample[233] == "BRIGHT-retrieval:robotics:7:chunk0", "wrong decision prompts")
    order = [row["id"] for row in records(a.prefix_reference)]
    require(len(order) in (PREFIX, TOTAL) and order == sample[:len(order)],
            "expected the reference prefix or full collection in sample order")

    paths = [Path(__file__), SCORER, a.lattice, a.probe, a.sample, a.prefix_reference,
             a.row0_ids, a.row0_hidden, a.row233_ids, a.row233_hidden, a.reference_capture]
    if a.reference_results:
        paths.append(a.reference_results)
    paths.extend(a.model.glob("*.safetensors"))
    paths.extend(a.model.glob("*.json"))
    identity = {"arguments": {k: str(v) for k, v in vars(a).items()},
                "sha256": {str(p.absolute()): digest(p) for p in paths}}
    manifest = a.out / "inputs.json"
    if manifest.exists():
        require(json.loads(manifest.read_text()) == identity, "inputs changed, use a new output directory")
    else:
        require(not any(a.out.iterdir()), "expected an empty output directory")
        with manifest.open("x") as stream:
            print(json.dumps(identity, sort_keys=True, indent=2), file=stream)


def probe(a, tmp):
    cmd = [a.probe, a.model, a.store]
    inputs = []
    for ids, reference, length in ((a.row0_ids, a.row0_hidden, 255), (a.row233_ids, a.row233_hidden, 2169)):
        tokens, positions = ids.read_text().splitlines()
        slots = list(map(int, positions.split()))
        require(len(tokens.split()) == length and slots in ([length - 1], [length - 1] * 2),
                f"unexpected token count or slot in {ids}")
        output = tmp / f"slot-{length - 1}.f32"
        cmd.extend([ids, output])
        inputs.append((output, reference.read_bytes(), len(slots)))
    capture, report = subprocess.check_output(cmd, text=True).splitlines()
    require(capture == f"{POINT} f32le 1024", "unexpected probe capture point, format or width")
    require(report.startswith(f"cpu weight store {a.store}: "), "probe store mismatch")
    result = hidden(*((out.read_bytes(), ref, n) for out, ref, n in inputs))
    for output, _, _ in inputs:
        output.replace(a.out / output.name)
    return result, report


@contextmanager
def serve_log(path):
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags, 0o600), "wb") as stream:
        require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "serve.log must be a regular file")
        yield stream


@contextmanager
def server(a, report):
    match = re.fullmatch(r"http://127\.0\.0\.1:(\d+)/?", a.url)
    require(match and 0 < int(match[1]) <= 65535, "expected http://127.0.0.1:PORT")
    port = int(match[1])
    command = [a.lattice, "serve", "--model", a.model, "--host", "127.0.0.1",
               "--port", str(port), "--cpu-weight-store", a.store]
    log = a.out / "serve.log"
    with serve_log(log) as stream, subprocess.Popen(command, stderr=stream, stdout=stream) as child:
        try:
            deadline = time.monotonic() + 180
            while child.poll() is None and time.monotonic() < deadline:
                startup = log.read_text(errors="replace")
                if f"Listening on 127.0.0.1:{port} " in startup and "POST /v1/systemone" in startup:
                    expected = f"[lattice serve] {report}"
                    require(any(line in (expected, expected + " (from --cpu-weight-store)")
                                for line in startup.splitlines()), "server store mismatch")
                    yield port, child
                    return
                time.sleep(0.1)
            raise ValueError(f"server failed to start, see {log}")
        finally:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()


def post(endpoint, row):
    port, child = endpoint
    require(child.poll() is None, "server stopped")
    data = {"model": "default", "state": row["state"], "questions": row["questions"]}
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
    start = time.monotonic()
    try:
        client.request("POST", "/v1/systemone", json.dumps(data), {"Content-Type": "application/json"})
        response = client.getresponse()
        raw = response.read()
        body = json.loads(raw, object_pairs_hook=unique) if response.status == 200 else raw.decode(errors="replace")
        return dict(id=row["id"], status=response.status, wall_s=time.monotonic() - start, body=body)
    finally:
        client.close()


def collect(a, report, tmp):
    paths = []
    with ExitStack() as stack:
        endpoint = None
        for start, rows in enumerate(batched(records(a.sample), a.chunk)):
            prefix = f"raw-{start * a.chunk:04d}"
            saved = list(a.out.glob(f"{prefix}-*.jsonl"))
            if saved:
                path, = saved
                require(path.name == f"{prefix}-{digest(path)}.jsonl", f"corrupt chunk {prefix}")
            else:
                if endpoint is None:
                    endpoint = stack.enter_context(server(a, report))
                pending = tmp / "pending.jsonl"
                with pending.open("w") as stream:
                    for row in rows:
                        print(json.dumps(post(endpoint, row), allow_nan=False), file=stream)
                path = pending.replace(a.out / f"{prefix}-{digest(pending)}.jsonl")
            require([r["id"] for r in records(path)] == [r["id"] for r in rows], f"bad rows in {prefix}")
            paths.append(path)
            print(f"{start * a.chunk + len(rows)}/{TOTAL} rows", file=sys.stderr, flush=True)
    return paths


def convert(sample, raw, path, reference=False):
    refused = count = 0
    with path.open("w") as stream:
        for row, record in zip(records(sample), raw, strict=True):
            info = row["_evaluation"]
            run, catalog = info["run_id"], info["catalog_id"]
            if reference and "run_id" in record:
                require(record["run_id"] == run and record["catalog_id"] == catalog, "kit row mismatch")
                require(record["status"] in ("ok", "error"), "unknown kit status")
                ok = record["status"] == "ok"
                body, ms = record.get("response"), record.get("total_wall_ms", 0)
            else:
                require(record["id"] == row["id"], "collection row mismatch")
                require(type(record["status"]) is int and 200 <= record["status"] <= 599, "bad status")
                ok = record["status"] == 200
                body, ms = record["body"], record["wall_s"] * 1000
            if ok:
                answers(row, body)
            else:
                refused += 1
            result = dict(run_id=run, catalog_id=catalog, response=body if ok else None,
                          status="ok" if ok else "error",
                          total_wall_ms=ms, model_request_wall_ms=ms)
            print(json.dumps(result, allow_nan=False), file=stream)
            count += 1
    require(count == TOTAL, "incomplete collection")
    return refused


def score(a, raw, tmp, reference=False):
    label = "reference" if reference else "candidate"
    results = tmp / f"{label}.jsonl"
    refused = convert(a.sample, raw, results, reference)
    results = results.replace(a.out / results.name)
    output = tmp / f"{label}.json"
    subprocess.run([a.kit_python, "-I", SCORER, "--results", results, "--sample", a.sample,
                    "--suite-dir", a.suite_dir, "--edition", "0.3", "--out", output],
                   check=True, stdout=sys.stderr)
    data = json.loads(output.read_text(), object_pairs_hook=unique)
    require(data["edition"] == "0.3" and data["scored_rows"] == data["sample_rows"] ==
            data["answered"] == TOTAL and data["missing_results"] == data["extra_results"] == 0,
            "kit scored an incomplete or different sample")
    output.replace(a.out / output.name)
    return data["index"], refused


def run(a):
    verdicts = dict.fromkeys(BOUNDS, (False, "measurement unavailable"))
    try:
        a.out.mkdir(parents=True, exist_ok=True)
        prepare(a)
        with (a.out / "inputs.json").open("rb") as lock, TemporaryDirectory(dir=a.out) as directory:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            tmp = Path(directory)
            verdicts["A"], report = probe(a, tmp)
            paths = collect(a, report, tmp)

            def raw():
                for path in paths:
                    yield from records(path)

            verdicts["B"] = compare(islice(records(a.sample), PREFIX),
                                    islice(records(a.prefix_reference), PREFIX), islice(raw(), PREFIX))
            index, refused = score(a, raw(), tmp)
            target, errors = a.reference_index, a.reference_refused
            if a.reference_results:
                target, errors = score(a, records(a.reference_results), tmp, reference=True)
            verdicts["C"] = index_bound(index, target, refused, errors)
    except RecaptureRequired as error:
        verdicts["A"] = False, str(error)
    except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError, OSError,
            http.client.HTTPException, subprocess.SubprocessError) as error:
        print(f"Check failed: {error}", file=sys.stderr)
    for name, (ok, detail) in verdicts.items():
        print(name, "PASS" if ok else "FAIL", BOUNDS[name], detail)
    passed = all(ok for ok, _ in verdicts.values())
    print(f"store={a.store}", "PASS" if passed else "FAIL")
    return 0 if passed else 1


def self_test():
    def check(name, expected, evaluate):
        try:
            ok, detail = evaluate()
        except ValueError as error:
            ok, detail = False, str(error)
        require(ok == expected, f"{name} returned {ok}, {detail}")
        print("PASS", name, detail)

    def capture(point, prompts):
        check_capture(dict(point=point, dtype="f32le", width=1024, prompts=prompts), [0, 233])
        return True, point

    check("capture point", True, lambda: capture(POINT, [0, 233]))
    check("wrong layer", False, lambda: capture("before_norm", [0, 233]))
    check("swapped captures", False, lambda: capture(POINT, [233, 0]))

    def vector(x):
        return VECTOR.pack(x, *([0.0] * 1023))

    def slot(x, second=0):
        return vector(x), vector(0) + vector(second), 2

    exact = slot(0)
    check("identical slots", True, lambda: hidden(exact, exact))
    check("second slot drift", False, lambda: hidden(slot(0, 0.002), exact))
    check("nonfinite second slot", False, lambda: hidden(exact, slot(0, math.nan)))
    check("slot boundary", False, lambda: hidden(slot(0.001), exact))
    check("row 0 drift", False, lambda: hidden(slot(0.002), exact))
    check("row 233 drift", False, lambda: hidden(exact, slot(0.002)))
    check("nonfinite", False, lambda: hidden(exact, slot(math.nan)))
    check("short reference", False, lambda: hidden((vector(0), vector(0), 2), exact))
    check("index boundary", True, lambda: index_bound(1.5, 1, 0, 9))
    check("index drift", False, lambda: index_bound(1.6, 1, 0, 0))

    question = {"type": "choice", "criteria": {"x": "", "y": ""}}
    sample = [dict(id=str(i), questions={"q": question, "b": {"type": "noul"}}) for i in range(PREFIX)]
    choice = dict(type="choice", choice="x", probabilities={"x": 0.5, "y": 0.5})
    body = {"answers": {"q": choice, "b": {"type": "noul", "noul": 0.2}}}
    rows = [dict(id=row["id"], status=200, body=body) for row in sample]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "reference.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

        log = path.with_name("serve.log")
        log.symlink_to(path.name)
        before = digest(path)
        args = argparse.Namespace(out=path.parent, url="http://127.0.0.1:1", model=path.parent,
                                  lattice=path.with_name("absent"), store="f32")
        try:
            with server(args, ""):
                raise ValueError("opened a symlinked serve.log")
        except OSError as error:
            require(error.errno == errno.ELOOP and digest(path) == before, "unsafe serve.log")
        print("PASS symlinked serve.log refused")

        def case(name, expected, modify):
            data = list(records(path))
            modify(data)
            check(name, expected, lambda: compare(sample, records(path), data))

        def change(**fields):
            return lambda data: data[-1]["body"]["answers"]["q"].update(fields)

        case("identical", True, change())
        case("probability boundary", True, change(probabilities={"x": 0.501, "y": 0.499}))
        case("option drift", False, change(probabilities={"x": 0.51, "y": 0.5}))
        case("argmax flip", False, change(choice="y"))
        case("missing", False, lambda data: data.pop())
        case("duplicate", False, lambda data: data[-1].update(id="0"))
        case("refused", False, lambda data: data[-1].update(status=500))
        case("wrong option", False, change(probabilities={"x": 0.5, "z": 0.5}))
        case("binary drift", False, lambda data: data[-1]["body"]["answers"]["b"].update(noul=0.21))
    return 0


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    parser = argparse.ArgumentParser(description=__doc__, epilog="Run --self-test alone for synthetic checks.")
    parser.add_argument("--store", choices=("f32", "bf16"), required=True)
    parser.add_argument("--url", required=True, help="unused http://127.0.0.1:PORT to bind")
    for name in ("lattice", "model", "probe", "sample", "prefix-reference", "row0-ids", "row0-hidden",
                 "row233-ids", "row233-hidden", "kit-python", "suite-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference-capture", type=Path, help="required capture record for both slot dumps")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--reference-results", type=Path)
    group.add_argument("--reference-index", type=float)
    parser.add_argument("--reference-refused", type=int, help="refusals in a supplied reference index")
    parser.add_argument("--chunk", type=int, default=10)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    return run(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
