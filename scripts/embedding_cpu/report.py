"""Render the release tables from measured rows. Never publish from this program."""
import csv
import json
import re
from types import SimpleNamespace

from .runner import cases


def grid(head, rows):
    return ["| " + " | ".join(fields) + " |" for fields in (head, ["---"] * len(head), *rows)]


def exclusion(reason):
    text = reason.removeprefix("sweep: ")
    if text.startswith(("copy reference", "encoder reference", "missing vector", "missing case", "missing forward")):
        return "incomplete"
    if text.startswith(("missing ", "not installed")):
        return "unavailable"
    if "cosine " in text or "vector" in text:
        return "vector check"
    if "did not finish" in text:
        return "did not finish"
    if "token mismatch" in text:
        return "token check"
    return "excluded"


def spread(row):
    return [f'{float(row[x + "_ratio"]):.5f}' for x in ("min", "median", "max")]


def write_cases(out, meta, labels, data, count, heading):
    config = meta["contract"]
    engines = ["encoder", "copy"] + [x for x in config["engines"] if x != "encoder"]
    layout = cases(SimpleNamespace(**config))
    if len(data) != count or count != len(layout) * len(engines) * 4:
        raise ValueError("duplicate or incomplete measurement grid")
    lines = ["# CPU embedding · " + heading[0].removeprefix("### "), *heading[1:], "",
             f'Each call embeds the {config["role"]} input through mean pooling and L2 normalization.',
             "L counts tokens including special tokens. B counts texts per call. Mixed batches cycle through",
             ", ".join(map(str, config["lengths"])) + " tokens in order.",
             "T is the requested thread budget. ms·T uses this budget. Actual CPU use can differ.",
             "Ratios use the encoder in the same case, round and setting as the denominator. Lower is faster.",
             "Decisions use unrounded values and the encoder copy. Excluded rows have no time."]
    for setting, title in (("one", "One requested thread"), ("best", "Best tested settings, budgets can differ")):
        lines += ["", "## " + title]
        for source, label in (("ids", "Prepared IDs"), ("text", "Raw text")):
            rows = []
            for case in layout:
                for engine in engines:
                    client = labels[engine]
                    row = data[client, source + ":" + case, setting]
                    if row["reason"] != meta["excluded"].get(engine, "") or bool(row["reason"]) == bool(row["ms"]):
                        raise ValueError("exclusion mismatch")
                    if row["reason"]:
                        rows.append([case, client] + ["—"] * 5 + [exclusion(row["reason"])])
                        continue
                    if engine != "encoder" and not (row["round_ratios"] and row["vs_encoder"]):
                        raise ValueError("missing paired comparison")
                    ratios = " / ".join(spread(row)) if row["round_ratios"] else "—"
                    rows.append([case, client, row["method"], row["threads"], f'{float(row["ms"]):.6g}',
                                 f'{float(row["ms_x_threads"]):.6g}', ratios,
                                 "reference" if engine == "encoder" else row["vs_encoder"]])
            lines += ["", "### " + label, ""]
            lines += grid(["Case", "Client", "Method", "T", "ms", "ms·T", "Min / median / max", "vs encoder"], rows)
    (out / "cpu-embedding-cases.md").write_text("\n".join(lines) + "\n")


def render(out, meta, labels, status):
    config = meta["contract"]
    cpu = config["cpu"].get("cpu") or ""
    if not re.fullmatch(r"(?:Apple|Intel|AMD|ARM|Arm|Raspberry Pi|Ampere|Qualcomm)[a-zA-Z0-9 ()@.+,/-]*", cpu):
        cpu = "Unidentified CPU"
    build = meta.get("build", {})
    revision = build.get("revision", "")
    release = meta.get("release")
    title = release or (revision[:12] if re.fullmatch("[0-9a-f]{40}", revision) else "development")
    date = meta.get("date_utc", "")
    rss = meta["isolated_rss_bytes"]
    with (out / "table.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    data = {(r["engine"], r["case"], r["setting"]): r for r in rows}
    missing = "—"
    setup, times, ratios, history = [], [], [], {}
    columns = [("L26", "one"), ("L100", "one"), ("L512", "one"), ("L512", "best"), ("B32L26", "one")]
    for name in [*config["engines"], "copy"]:
        label = labels[name]
        version = meta["versions"].get(name, {}).get("version", "")
        native = name in ("encoder", "embed", "copy", "llama")
        if name in ("encoder", "embed", "copy"):
            version = title
        version = version if re.fullmatch("[A-Za-z0-9.+-]*", version) else ""
        display = f"{label} {version} ({'native' if native else 'Python'})"
        if name in meta["excluded"]:
            display += " · " + exclusion(meta["excluded"][name])

        def cell(case, setting):
            row = data.get((label, "ids:" + case, setting))
            if not row or not row["ms"] or name in meta["excluded"]:
                return missing
            title = case + (" best" if setting == "best" else "")
            if row["round_ratios"]:
                series = json.loads(row["round_ratios"])
                ratios.append([label, title, ", ".join(f"{v:.5f}" for v in series), *spread(row), row["vs_encoder"]])
            value = f'{float(row["ms"]):.3f}'
            if setting == "best":
                value += f' ({row["threads"]}T, {float(row["ms_x_threads"]):.3f} ms·T)'
            if row["outside_pct"]:
                value += f' ({float(row["outside_pct"]):.1f}% outside)'
            return value + ("†" if row["outside_over_5pct"] == "1" else "")

        row = [cell(*col) for col in columns]
        times.append([display, *row])
        if name == "copy":
            continue
        opened = meta["isolated_open_ns"].get(name)
        peak = f"{rss[name] / 2**20:.1f}" if name in rss else missing
        setup.append([label, f"{opened / 1e6:.3f}" if opened else missing, peak])
        if name in ("encoder", "embed"):
            history[name] = [row[0], row[2], peak]

    ready = (not status and release and date and meta.get("rounds") == 8
             and meta.get("sweep_rounds", 0) > 0 and meta["sweep_rounds"] % 2 == 0
             and meta.get("control_pairs") and config["role"] == "query"
             and cpu != "Unidentified CPU" and len(history) == 2
             and all(missing not in cells for cells in history.values()))
    lines = [f"### {cpu} · {title} · {date} UTC", ""]
    if not ready:
        lines.extend(["Draft only. Verify release, workload, control and run status.", ""])
    lines.append(f'One untimed call, {meta["warmup"]} warmups, {meta["samples"]} samples per round, '
                 f'{meta["rounds"]} rounds.')
    stopped = {}
    for row in meta.get("unfinished", []):
        stopped.setdefault((row["engine"], row["threads"], row["reason"]), []).append(row["case"])
    for (name, threads, reason), found in stopped.items():
        lines.append(f'In the sweep {labels[name]} {reason} with {threads} threads, in two attempts, for '
                     + ", ".join(found) + ". These settings were left out. Its other settings were candidates.")
    write_cases(out, meta, labels, data, len(rows), lines)
    if "llama" in config["engines"] and "llama" not in meta["excluded"]:
        mode = meta["versions"].get("llama", {}).get("attention", "unknown")
        lines.append(f'llama.cpp attention from the runtime log is {mode}. Token cap {config["llama_tokens"]}.')
    opt = meta["artifacts"].get("ort-opt", {}).get("optimizer")
    if opt:
        lines.append(f'ONNX Runtime optimizer {opt["version"]} produced {opt["attention_nodes"]} attention nodes.')
    if meta.get("ort_choices"):
        picks = meta["ort_choices"]
        plain = sum(which == "ort" for pair in picks.values() for which in pair.values())
        lines.append(f'Across both boundaries and settings the sweep selected the original in {plain} of '
                     f'{2 * len(picks)} cells (including ties). Both files remain in the measurement.')
    lines += ["", "[All measured cases, controls and exclusions](cpu-embedding-cases.md)"]
    lines += [""] + grid(["Engine", "26", "100", "512", "512 best", "B32L26"], times)
    lines += [""] + grid(["Fresh process", "Setup ms", "Peak MiB"], setup)
    if ratios:
        lines += ["", "Elapsed time divided by the encoder in the same round. Decisions use unrounded ratios.", ""]
        lines += grid(["Client", "IDs", "Round ratios", "Min", "Median", "Max", "vs encoder"], ratios)
    if ready:
        lines += [""] + grid(["Release", "CPU", "Date", "Encoder 26", "512", "MiB", "Embed 26", "512", "MiB"],
                             [[release, cpu, date, *history["encoder"], *history["embed"]]])
    (out / "table.md").write_text("\n".join(lines).rstrip() + "\n")
