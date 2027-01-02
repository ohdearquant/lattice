"""Compare local FP32 E5-small implementations on identical token IDs, then on raw text."""
import argparse
import csv
import json
import math
import os
import sys
import re
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from embedding_cpu import host
from embedding_cpu.build import digest, release_error
from embedding_cpu.records import Different, Incomplete, control, medians, outside_forward, paired, rotation, verdict
from embedding_cpu.report import render
from embedding_cpu.runner import GRAPHS, Runner, Unavailable, cases, save

ENGINES = ("encoder", "embed", "ort", "torch", "llama", "openvino")
LABELS = {"encoder": "lattice-encoder", "embed": "lattice-embed", "ort": "onnxruntime",
          "ort-opt": "onnxruntime (ORT optimizer)", "copy": "encoder copy",
          "torch": "pytorch", "llama": "llama.cpp", "openvino": "OpenVINO"}


def path(s):
    # Keep a virtual environment's interpreter path distinct from its symlink target.
    return Path(s).expanduser().absolute()


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--out", type=path, help="new directory")
    p.add_argument("--release", help="confirmed source version for the release table")
    p.add_argument("--model", type=path, help="local model snapshot")
    p.add_argument("--encoder-file", type=path)
    p.add_argument("--bin-dir", type=path, help="output of embedding_cpu/build.py")
    for engine in ("ort", "torch", "openvino"):
        p.add_argument(f"--{engine}-python", type=path, default=Path(sys.executable))
    p.add_argument("--onnx", type=path)
    p.add_argument("--ort-optimized", type=path, help="also measure a derivative with its .onnx.json record")
    p.add_argument("--openvino-xml", type=path)
    p.add_argument("--gguf", type=path)
    p.add_argument("--llama-tokens", type=int, default=1024, help="llama.cpp packed token budget")
    p.add_argument("--engines", nargs="+", choices=ENGINES, default=list(ENGINES))
    p.add_argument("--role", choices=["query", "passage"], default="query")
    p.add_argument("--lengths", type=int, nargs="+", default=[12, 26, 100, 256, 512])
    p.add_argument("--batches", type=int, nargs="*", default=[32], help="equal-length batch sizes")
    p.add_argument("--batch-lengths", type=int, nargs="+")
    p.add_argument("--mixed-size", type=int, help="one mixed batch, 0 to omit")
    p.add_argument("--threads", type=int, nargs="+")
    p.add_argument("--cpus", help="Linux affinity list, e.g. 0-3,8")
    p.add_argument("--min-free-mib", type=int, default=1024)
    p.add_argument("--step-limit", type=int, default=600, help="seconds until a worker process is stopped")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--choices", type=path, help="frozen choices.json, omit for an independent sweep")
    p.add_argument("--control-pairs", type=int, default=0)
    p.add_argument("--primary", help="control case, e.g. ids:L512")
    p.add_argument("--limits", type=float, nargs=4, metavar=("MED_LO", "MED_HI", "PAIR_LO", "PAIR_HI"))
    a = p.parse_args()
    if a.self_test:
        return a
    if not all((a.out, a.model, a.encoder_file, a.bin_dir)):
        p.error("--out, --model, --encoder-file and --bin-dir are required")
    if "encoder" not in a.engines or len(set(a.engines)) != len(a.engines):
        p.error("include encoder and list each engine once")
    if a.ort_optimized:
        if "ort" not in a.engines:
            p.error("--ort-optimized requires the plain ort row")
        a.engines.insert(a.engines.index("ort") + 1, "ort-opt")
    if min(a.rounds, a.samples, a.warmup, a.min_free_mib, a.step_limit) < 1:
        p.error("rounds, samples, warmup, minimum free memory and step limit must be positive")
    if not a.batch_lengths:
        a.batch_lengths = [n for n in (26, 100) if n in a.lengths] or a.lengths[:1]
    if a.mixed_size is None:
        a.mixed_size = a.batches[0] if a.batches and len(a.lengths) > 1 else 0
    if a.mixed_size and (not 2 <= a.mixed_size <= 1000 or len(a.lengths) < 2):
        p.error("mixed batch needs 2..1000 rows and at least two lengths")
    for values, lo, hi in ((a.lengths, 5, 512), (a.batches, 2, 1000), (a.batch_lengths, 5, 512),
                           (a.threads or [], 1, 4096)):
        if len(values) != len(set(values)) or any(not lo <= v <= hi for v in values):
            p.error(f"expected distinct integers in [{lo}, {hi}]")
    if a.release and (not a.choices or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", a.release)):
        p.error("use --release X.Y.Z only on a measurement")
    if a.control_pairs:
        if not a.choices or a.control_pairs < 2 or a.control_pairs % 2 or not a.primary or not a.limits:
            p.error("control needs --choices, even pair count, --primary and --limits")
        if not all(math.isfinite(v) for v in a.limits) or not (
                0 < a.limits[2] <= a.limits[0] <= 1 <= a.limits[1] <= a.limits[3]):
            p.error("invalid control limits")
    elif a.primary or a.limits:
        p.error("--primary and --limits require --control-pairs")
    a.encoder, a.embed = a.bin_dir / "encoder", a.bin_dir / "embed"
    if not 512 <= a.llama_tokens <= 4096:
        p.error("--llama-tokens must be in [512, 4096]")
    a.llama = a.bin_dir / "llama"
    a.gguf = a.gguf or a.bin_dir / "e5.gguf"
    a.openvino_xml = a.openvino_xml or a.model / "openvino/openvino_model.xml"
    a.onnx = a.onnx or a.model / "onnx/model.onnx"
    return a


def thread_counts(info, requested):
    if requested:
        return sorted({1, *requested})
    counts = {1 << i for i in range(info["physical"].bit_length())}
    counts.add(info["physical"])
    total = 0
    for size in info.get("core_groups", []):
        if 0 < size <= info["physical"]:
            counts.add(size)
        total += size
        if 0 < total <= info["physical"]:
            counts.add(total)
    if info["performance"]:
        counts.add(info["performance"])
    return sorted(counts)


def eligible(engine, n, counts):
    return [t for t in counts if engine != "encoder" or t <= n]


def options(engine, key, n, counts):
    result = []
    for t in eligible(engine, n, counts):
        result.append([t, key])
        if n > 1 and engine == "llama":
            result.extend([[t, key + ":serial"], [t, key + ":four"]])
        if n > 1 and engine in GRAPHS:
            result.append([t, key + ":serial"])
            if 1 < t <= n:
                result.append([t, key + ":split"])
                if t < n:
                    result.append([t, key + ":split-each"])
    return result


def method(engine, key, actual):
    if ":L" in key:
        return "single"
    if engine in ("encoder", "copy"):
        return "independent"
    if actual.endswith(":serial"):
        return "one-by-one"
    if engine == "llama":
        return "up to four" if actual.endswith(":four") else "token cap"
    if engine == "embed":
        return "packed"
    strategy = "CPU streams " if engine == "openvino" else "split "
    if actual.endswith(":split-each"):
        return strategy + "single texts"
    shape = "padded to longest" if key.endswith("mix") else "equal length"
    return strategy + shape if actual.endswith(":split") else shape


RATIO_FIELDS = ["round_ratios", "min_ratio", "median_ratio", "max_ratio", "vs_encoder"]


def table(args, spec, failures, times, runner, best, forwards, samples, status, sweep_paired):
    def comparison(engine, key, setting, row):
        if setting == "sweep" or engine == "encoder":
            return [""] * len(RATIO_FIELDS)
        t, variant = best["encoder"][key][setting]
        base = samples["encoder", t, variant]
        ratios = paired(samples[row], base)
        if engine == "copy":
            decision = "control"
        elif status or not args.control_pairs or not sweep_paired:
            decision = "draft"
        else:
            decision = verdict(ratios, paired(samples["copy", t, variant], base))
        return [json.dumps(ratios), min(ratios), median(ratios), max(ratios), decision]

    engines = [*args.engines, "copy"] if args.choices else args.engines
    fields = ["engine", "case", "setting", "method", "threads", "ms", "ms_x_threads",
              "engine_ms", "engine_ms_x_threads", "outside_ms", "outside_pct", "outside_over_5pct",
              "process_peak_rss_bytes", "isa", *RATIO_FIELDS, "reason"]
    with (args.out / "table.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(fields)
        for key, n in spec.items():
            for engine in engines:
                label = LABELS[engine]
                if args.choices:
                    choices = {} if engine in failures else best[engine][key]
                    settings = [(name, choices.get(name, [None, key])) for name in ("one", "best")]
                else:
                    settings = [("sweep", choice) for choice in options(engine, key, n, args.threads)]
                for setting, (t, variant) in settings:
                    row = (engine, t, variant)
                    reason = failures.get(engine) or runner.unfinished.get((engine, t), {}).get(variant)
                    if reason:
                        writer.writerow([label, key, setting, "" if engine in failures else variant, t]
                                        + [""] * (len(fields) - 6) + [reason])
                        continue
                    ns = times[row]
                    inner = forwards.get(row)
                    outside = outside_forward(samples[row], runner.forwards[row]) if inner else [""] * 3
                    writer.writerow([label, key, setting, method(engine, key, variant), t, ns / 1e6,
                                     ns * t / 1e6, inner / 1e6 if inner else "", inner * t / 1e6 if inner else "",
                                     *outside, runner.peak[row], " / ".join(sorted(runner.observed[row])),
                                     *comparison(engine, key, setting, row), ""])


def primary_tables(out):
    with (out / "table.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    for boundary in ("ids", "text"):
        fields = ["engine", "case", "setting", "method", "threads", "ms", "ms_x_threads", *RATIO_FIELDS, "reason"]
        with (out / f"{boundary}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(row for row in rows if row["case"].startswith(boundary + ":"))


def controls(runner, a, spec):
    if a.primary not in spec:
        raise Incomplete("primary case missing")
    primary = {a.primary: spec[a.primary]}
    runner.run(("copy", 1), "copy-check", primary, 0)
    pairs = []
    for i in range(a.control_pairs):
        engines = ("encoder", "copy")
        values = {}
        for name in (engines if i % 4 in (0, 3) else engines[::-1]):
            row = runner.run((name, 1), f"control-{i}", primary, a.samples, a.warmup)
            values[name] = median(row[a.primary])
        pairs.append([values[e] for e in engines])
    stats = control(pairs, a.limits)
    save(a.out / "control.json", dict(stats, primary=a.primary, pairs_ns=pairs))
    if not stats["within_limits"]:
        raise Incomplete("control outside supplied limits")


def proposal(spec, counts, engine, frozen):
    if frozen is not None and set(frozen) != set(spec):
        raise Incomplete(f"missing or extra {engine} choice")
    groups = {}
    for key, n in spec.items():
        use = options(engine, key, n, counts)
        if frozen is not None:
            pair = frozen[key]
            if (not isinstance(pair, dict) or set(pair) != {"one", "best"}
                    or any(v not in use or type(v[0]) is not int for v in pair.values())
                    or pair["one"][0] != 1):
                raise Incomplete(f"invalid {engine} choice for {key}")
            use = [pair["one"], pair["best"]]
        for t, variant in use:
            groups.setdefault((engine, t), {})[variant] = n
    return groups


def select(spec, engine, threads, times):
    result = {}
    for key, n in spec.items():
        result[key] = {name: min((v for v in options(engine, key, n, counts) if (engine, *v) in times),
                                 key=lambda v: times[engine, v[0], v[1]])
                       for name, counts in (("one", [1]), ("best", threads))}
    return result


def ort_choices(spec, best, times):
    if not {"ort", "ort-opt"} <= best.keys():
        return {}
    return {key: {setting: min(("ort", "ort-opt"),
                                key=lambda e: times[e, *best[e][key][setting]])
                  for setting in ("one", "best")} for key in spec}


def experiment(a, runner, info, meta):
    layout = cases(a)
    spec = {f"{mode}:{name}": len(ns) for mode in ("ids", "text") for name, ns in layout.items()}
    contract = dict(metric="whole-normalized-v3", order="mirrored-pairs", cpu=info, role=a.role, lengths=a.lengths,
                    batches=a.batches, threads=a.threads,
                    engines=a.engines, min_free_mib=a.min_free_mib, batch_lengths=a.batch_lengths,
                    mixed_size=a.mixed_size, step_limit=a.step_limit,
                    llama_tokens=a.llama_tokens if "llama" in a.engines else None)
    failures, best, schedule, samples, times, forwards = {}, {}, {}, {}, {}, {}
    status = 0
    try:
        frozen = None
        if a.choices:
            frozen = json.loads(a.choices.read_text())
            if frozen["contract"] != contract:
                raise Incomplete("sweep settings or machine differ")
            meta["sweep_rounds"] = frozen["rounds"]
            meta["ort_choices"] = frozen.get("ort_choices", {})
            meta["unfinished"] = frozen["unfinished"]
            best = frozen["best"]
            if set(best) | set(frozen["excluded"]) != set(a.engines) or set(best) & set(frozen["excluded"]):
                raise Incomplete("incomplete sweep engine list")
            meta["choices_sha256"] = digest(a.choices)
        for engine in a.engines:
            try:
                runner.configure(engine)
            except (Unavailable, Different) as exc:
                failures[engine] = str(exc)
        if "encoder" in failures:
            raise Incomplete("encoder reference " + failures["encoder"])
        meta["corpus_sha256"] = runner.corpus(layout)
        if frozen and frozen["corpus_sha256"] == meta["corpus_sha256"]:
            raise Incomplete("sweep and measurement corpus coincide")
        for engine in dict.fromkeys(["encoder", *a.engines]):
            if engine in failures:
                continue
            try:
                if frozen:
                    if engine in frozen["excluded"]:
                        raise Unavailable("sweep: " + frozen["excluded"][engine])
                    if runner.hashes[engine] != frozen["artifacts"][engine]:
                        raise Different("sweep artifacts differ")
                group = proposal(spec, a.threads, engine, best[engine] if frozen else None)
                for arm, subset in group.items():
                    runner.run(arm, "validate", subset, 0)
                if frozen and runner.versions.get(engine) != frozen["versions"].get(engine):
                    raise Different("sweep runtime differs")
                schedule.update(group)
            except (Different, Unavailable, Incomplete) as exc:
                if engine == "encoder":
                    raise
                failures[engine] = str(exc)
                status |= int(isinstance(exc, Incomplete))
        if frozen:
            runner.copy_encoder()
            best["copy"] = best["encoder"]
            for (engine, t), subset in list(schedule.items()):
                if engine == "encoder":
                    arm = ("copy", t)
                    runner.run(arm, "validate", subset, 0)
                    schedule[arm] = subset
            if a.control_pairs:
                controls(runner, a, spec)
        for turn in range(a.rounds):
            for arm in rotation(list(schedule), turn, a.rounds):
                if arm[0] in failures:
                    continue
                try:
                    rows = runner.run(arm, f"round-{turn}", schedule[arm], a.samples, a.warmup)
                    for key, values in rows.items():
                        samples.setdefault((*arm, key), {})[turn] = values
                except (Unavailable, Different, Incomplete) as exc:
                    if arm[0] in ("encoder", "copy"):
                        raise Incomplete(f"{arm[0]} reference failed: {exc}") from exc
                    failures[arm[0]] = str(exc)
                    status = 1

        def kept(row):
            return row[0] not in failures and row[2] not in runner.unfinished.get(row[:2], {})

        for engine in a.engines:
            for key, n in spec.items():
                if engine not in failures and not any(kept((engine, *v)) for v in options(engine, key, n, [1])):
                    failures[engine] = f"did not finish {key} with one thread"
        schedule = {arm: {k: n for k, n in v.items() if kept((*arm, k))} for arm, v in schedule.items()}
        times = medians({k: v for k, v in samples.items() if kept(k)}, schedule, a.rounds)
        graphs = {arm: v for arm, v in schedule.items() if arm[0] in GRAPHS}
        forwards = medians({k: v for k, v in runner.forwards.items() if kept(k)},
                           graphs, a.rounds)
        if frozen and not status and "ids:L512" in spec:
            for engine in a.engines:
                if engine in failures:
                    continue
                try:
                    runner.run((engine, 1), "memory", {"ids:L512": 1}, 0, a.warmup)
                except (Unavailable, Different, Incomplete) as exc:
                    meta.setdefault("memory_errors", {})[engine] = str(exc)
                    status = 1
        if not frozen:
            meta["unfinished"] = [dict(engine=engine, threads=t, case=key, reason=reason)
                                  for (engine, t), cases in sorted(runner.unfinished.items())
                                  for key, reason in sorted(cases.items())]
        if not frozen and not status:
            for engine in a.engines:
                if engine not in failures:
                    best[engine] = select(spec, engine, a.threads, times)
            meta["ort_choices"] = ort_choices(spec, best, times)
            save(a.out / "choices.json", dict(contract=contract, rounds=a.rounds, artifacts=runner.hashes, best=best,
                 versions=runner.versions, excluded=failures, unfinished=meta["unfinished"],
                 corpus_sha256=meta["corpus_sha256"],
                 ort_choices=meta["ort_choices"]))
    except (ValueError, KeyError, OSError, Unavailable) as exc:
        status = 1
        for engine in [*a.engines, "copy"] if a.choices else a.engines:
            failures.setdefault(engine, str(exc))
    meta.update(contract=contract, artifacts=runner.hashes, excluded=failures,
                versions=runner.versions, isolated_rss_bytes=runner.isolated_rss,
                isolated_open_ns=runner.open_ns, status=status)
    save(a.out / "run.json", meta)
    sweep_rounds = meta.get("sweep_rounds", 0)
    table(a, spec, failures, times, runner, best, forwards, samples, status,
          sweep_rounds > 0 and sweep_rounds % 2 == 0)
    primary_tables(a.out)
    if a.choices:
        render(a.out, meta, LABELS, status)
    return status


def main(a):
    if a.self_test:
        from embedding_cpu.self_test import run
        run(experiment, thread_counts)
        return 0
    a.out.mkdir(parents=True)
    info = host.inventory(a.cpus)
    a.threads = thread_counts(info, a.threads)
    quiet = os.environ.get(QUIET_ENV) == "1"
    meta = dict(idle="ambient idle gate requested" if quiet else "idle load: not readable on this host",
                date_utc=datetime.now(timezone.utc).date().isoformat(), release=a.release,
                rounds=a.rounds, warmup=a.warmup, samples=a.samples, control_pairs=a.control_pairs,
                stage="measure" if a.choices else "sweep", primary=a.primary, limits=a.limits)
    built = a.bin_dir / "build.json"
    if built.is_file():
        meta["build"] = json.loads(built.read_bytes())
    if a.release:
        source = meta.get("build", {})
        if error := release_error(a.release, source):
            raise SystemExit(error)
        for engine in ("encoder", "embed"):
            if engine in a.engines and source.get("binaries", {}).get(engine) != digest(getattr(a, engine)):
                raise SystemExit(f"{engine} differs from the release build")
    rc = experiment(a, Runner(a), info, meta)
    print((a.out / "table.csv").read_text(), end="")
    return rc


if __name__ == "__main__":
    sys.path.insert(0, str(SCRIPTS / "lib"))
    from bench_supervision import QUIET_ENV, ensure_python_entrypoint
    cli = arguments()
    if not cli.self_test:
        ensure_python_entrypoint("embedding-cpu", quiet=sys.platform.startswith("linux"))
    sys.exit(main(cli))
