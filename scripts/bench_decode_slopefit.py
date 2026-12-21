#!/usr/bin/env python3
"""ADR-064 GPU/decode gate: robust linear fit of decode throughput vs context length.

Reads stdout lines produced by the `bench_decode_slopefit` binary:
  SLOPEFIT ctx=<N> tokens=<T> warmup_ms=0.0 measure_ms=<M> rep=<R>
  SLOPEFIT_META kv_cache_len=<N> warmup=<N> measure=<N> repeats=<N>   (once)
  SLOPEFIT_META ctx=<N> actual_prompt_tokens=<N>                      (per ctx)
  SLOPEFIT_PREFILL1 ctx=<N> tokens=1 measure_ms=<M> rep=<R> order=<before|after>

Fits  per_tok_ms = intercept_ms + slope_ms_per_ctx_tok * ctx  via Theil-Sen
(rank-based, outlier resistant) on the raw per-repeat pairs, then bootstraps a
1-sided 95% CI (5th/95th percentile bounds) via 2000 resamples from the same
raw pairs. Both series use the requested context as the fit axis. The repro
section lists measured requests, their actual lengths and the source of each
reported throughput point. FULL requires the long contexts even on custom grids.

per_tok_ms is the decode cost per decode step. A full run of T tokens times the
prefill plus T - 1 decode steps, and the one-token run timed beside it in the
same repeat times the prefill alone, so per_tok_ms = (full ms - one-token ms) /
(T - 1). The earlier prefill-inclusive figure, full ms / T, is fitted the same
way and reported under `legacy/prefill_inclusive/` keys so the two series can
be joined; both are also printed per context on stderr.

Mandatory TBV self-checks run BEFORE any success JSON is emitted (see
docs/adr/ADR-064 harness spec). Any failure prints a JSON error object and
exits nonzero -- this is what catches the KV-cache-cap / EOS self-corruption
class of bug where the harness silently reports tokens=1.

The live pipeline reads the local Apple chip from sysctl. When processing a
saved stream elsewhere, set BENCH_SLOPEFIT_ARCH to the producer's Metal label
(e.g. m4pro-metal). SLOPEFIT_ARCH is accepted when the prefixed name is unset.

Emits the ADR-064 perf-baselines-compatible JSON schema (`benches` map keyed
by `<category>/<metric>[/<ctx>]`) to stdout, and to --out if given.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import uuid
from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SLOPEFIT_RE = re.compile(
    r"SLOPEFIT ctx=(\d+) tokens=(\d+) warmup_ms=[\d.]+ measure_ms=([\d.]+) rep=(\d+)"
)
META_RUN_RE = re.compile(
    r"SLOPEFIT_META kv_cache_len=(\d+) warmup=(\d+) measure=(\d+) repeats=(\d+)"
)
META_CTX_RE = re.compile(r"SLOPEFIT_META ctx=(\d+) actual_prompt_tokens=(\d+)")
PREFILL1_RE = re.compile(
    r"SLOPEFIT_PREFILL1 ctx=(\d+) tokens=(\d+) measure_ms=([\d.]+) rep=(\d+) "
    r"order=(before|after)"
)

LEGACY_PREFIX = "legacy/prefill_inclusive/"

FULL_TAIL = (1024, 2048, 4096, 8192, 16384)
REPORT_CTXS = [64, 256, 512, *FULL_TAIL]
N_BOOT = 2000
CI_LOW_PCT = 5.0
CI_HIGH_PCT = 95.0


def fail(msg: str, **extra: object) -> None:
    print(json.dumps({"error": msg, **extra}, indent=2))
    sys.exit(1)


def theil_sen(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return (slope, intercept) via Theil-Sen median-of-slopes."""
    slopes = []
    n = len(x)
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[j] - x[i]
            if dx != 0:
                slopes.append((y[j] - y[i]) / dx)
    if slopes:
        slope = float(np.median(slopes))
    else:
        slope = float((y[-1] - y[0]) / (x[-1] - x[0]))
    intercept = float(np.median(y - slope * x))
    return slope, intercept


def bootstrap_one_sided_ci(
    x: np.ndarray, y: np.ndarray, rng: np.random.Generator
) -> tuple[float | None, float | None]:
    """1-sided 95% CI bounds (5th/95th percentile) for the Theil-Sen slope."""
    boot_slopes: list[float] = []
    n_pairs = len(x)
    for _ in range(N_BOOT):
        idx = rng.integers(0, n_pairs, size=n_pairs)
        bx, by = x[idx], y[idx]
        if len(np.unique(bx)) < 2:
            continue
        bs, _ = theil_sen(bx, by)
        boot_slopes.append(bs)
    if len(boot_slopes) < 100:
        return None, None
    return (
        float(np.percentile(boot_slopes, CI_LOW_PCT)),
        float(np.percentile(boot_slopes, CI_HIGH_PCT)),
    )


def bench_entry(
    value: float | None,
    ci_low: float | None,
    ci_high: float | None,
    unit: str,
    higher_is_better: bool,
) -> dict:
    return {
        "value": value,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "unit": unit,
        "higher_is_better": higher_is_better,
    }


def null_bench(unit: str, higher_is_better: bool) -> dict:
    return bench_entry(None, None, None, unit, higher_is_better)


def parse_stream(
    lines: Iterable[str],
) -> tuple[
    dict[int, list[float]],
    dict[int, list[int]],
    dict[int, int],
    dict[str, int] | None,
    dict[int, dict[int, dict[str, float]]],
]:
    """Collect complete, uniquely identified measurements, ignoring other lines.

    The GPU handoff merges the binary's standard error (progress lines) and the
    supervisor's own notices into the stream, so only the tagged records count.
    """
    raw: dict[int, list[float]] = defaultdict(list)
    tokens_by_ctx: dict[int, list[int]] = defaultdict(list)
    meta_ctx: dict[int, int] = {}
    meta_run: dict[str, int] | None = None
    repeats_by_ctx: dict[int, set[int]] = defaultdict(set)
    prefill1_repeats: dict[int, set[int]] = defaultdict(set)
    paired: dict[int, dict[int, dict[str, float]]] = defaultdict(dict)

    for line in lines:
        m = SLOPEFIT_RE.search(line)
        if m:
            ctx, tokens, measure_ms = int(m.group(1)), int(m.group(2)), float(m.group(3))
            repeat = int(m.group(4))
            if repeat in repeats_by_ctx[ctx]:
                raise ValueError(f"duplicate SLOPEFIT repeat: ctx={ctx} rep={repeat}")
            repeats_by_ctx[ctx].add(repeat)
            tokens_by_ctx[ctx].append(tokens)
            if tokens > 0:
                raw[ctx].append(measure_ms / tokens)
            paired[ctx].setdefault(repeat, {}).update(tokens=tokens, measure_ms=measure_ms)
            continue
        m = PREFILL1_RE.search(line)
        if m:
            ctx, tokens, measure_ms = int(m.group(1)), int(m.group(2)), float(m.group(3))
            repeat, order = int(m.group(4)), m.group(5)
            if repeat in prefill1_repeats[ctx]:
                raise ValueError(f"duplicate SLOPEFIT_PREFILL1 repeat: ctx={ctx} rep={repeat}")
            prefill1_repeats[ctx].add(repeat)
            expected_order = "before" if repeat % 2 == 0 else "after"
            if order != expected_order:
                raise ValueError(
                    f"SLOPEFIT_PREFILL1 order does not alternate: ctx={ctx} rep={repeat} "
                    f"order={order}"
                )
            paired[ctx].setdefault(repeat, {}).update(
                prefill1_tokens=tokens, prefill1_ms=measure_ms
            )
            continue
        m = META_RUN_RE.search(line)
        if m:
            if meta_run is not None:
                raise ValueError("duplicate SLOPEFIT_META run record")
            meta_run = {
                "kv_cache_len": int(m.group(1)),
                "warmup": int(m.group(2)),
                "measure": int(m.group(3)),
                "repeats": int(m.group(4)),
            }
            continue
        m = META_CTX_RE.search(line)
        if m:
            ctx = int(m.group(1))
            if ctx in meta_ctx:
                raise ValueError(f"duplicate SLOPEFIT_META context record: ctx={ctx}")
            meta_ctx[ctx] = int(m.group(2))
            continue

    if meta_run is not None:
        expected_repeats = meta_run["repeats"]
        if expected_repeats <= 0:
            raise ValueError("SLOPEFIT_META repeats must be positive")
        for ctx in sorted(repeats_by_ctx.keys() | meta_ctx.keys() | prefill1_repeats.keys()):
            if ctx not in meta_ctx:
                raise ValueError(f"missing SLOPEFIT_META context record: ctx={ctx}")
            repeats = repeats_by_ctx.get(ctx, set())
            if not repeats:
                raise ValueError(f"missing SLOPEFIT measurements: ctx={ctx}")
            if max(repeats) >= expected_repeats:
                raise ValueError(
                    f"SLOPEFIT repeat outside declared range: ctx={ctx} "
                    f"rep={max(repeats)} repeats={expected_repeats}"
                )
            if len(repeats) != expected_repeats:
                raise ValueError(
                    f"incomplete SLOPEFIT repeats: ctx={ctx} "
                    f"expected={expected_repeats} observed={len(repeats)}"
                )
            prefill1 = prefill1_repeats.get(ctx, set())
            if prefill1 != repeats:
                raise ValueError(
                    f"SLOPEFIT_PREFILL1 repeats do not match SLOPEFIT repeats: ctx={ctx} "
                    f"expected={sorted(repeats)} observed={sorted(prefill1)}"
                )

    return raw, tokens_by_ctx, meta_ctx, meta_run, paired


def decode_only_per_tok_ms(
    paired: dict[int, dict[int, dict[str, float]]],
) -> dict[int, list[float]]:
    """Per-repeat decode cost per decode step, in repeat order.

    A full run of `tokens` tokens is the prefill plus `tokens - 1` decode steps,
    and the one-token run beside it is the prefill alone, so their difference
    over `tokens - 1` is the decode cost per step.
    """
    out: dict[int, list[float]] = {}
    for ctx, by_rep in paired.items():
        values: list[float] = []
        for rep in sorted(by_rep):
            run = by_rep[rep]
            if run["prefill1_tokens"] != 1:
                raise ValueError(
                    f"one-token run produced {run['prefill1_tokens']} tokens: ctx={ctx} rep={rep}"
                )
            if run["tokens"] < 2:
                raise ValueError(
                    f"full run produced {run['tokens']} tokens, no decode step to measure: "
                    f"ctx={ctx} rep={rep}"
                )
            decode_ms = run["measure_ms"] - run["prefill1_ms"]
            if decode_ms <= 0:
                raise ValueError(
                    f"full run not slower than its one-token run: ctx={ctx} rep={rep}"
                )
            values.append(decode_ms / (run["tokens"] - 1))
        out[ctx] = values
    return out


def measurement_arch() -> tuple[str, str]:
    for name in ("BENCH_SLOPEFIT_ARCH", "SLOPEFIT_ARCH"):
        if name in os.environ:
            label = os.environ[name].strip()
            if not label:
                raise ValueError(f"{name} cannot be empty")
            return label, name

    key = "machdep.cpu.brand_string"
    try:
        chip = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        chip = ""
    brand = "".join(chip.removeprefix("Apple ").lower().split())
    if not chip.startswith("Apple ") or not brand:
        raise ValueError("set BENCH_SLOPEFIT_ARCH to the measurement host's Metal label")
    return f"{brand}-metal", f"sysctl {key}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    is_full = os.environ.get("BENCH_SLOPEFIT_FULL", os.environ.get("SLOPEFIT_FULL")) == "1"

    try:
        raw, tokens_by_ctx, meta_ctx, meta_run, paired = parse_stream(sys.stdin)
    except ValueError as error:
        fail(str(error))

    # --- TBV self-checks (ADR-064 harness spec) -----------------------------
    if meta_run is None:
        fail("missing SLOPEFIT_META run line -- binary did not emit expected metadata")

    measure_target = meta_run["measure"]
    kv_cache_len = meta_run["kv_cache_len"]
    warmup_n = meta_run["warmup"]

    for ctx, tok_list in tokens_by_ctx.items():
        for tokens in tok_list:
            if tokens <= 1:
                fail(
                    "tokens<=1 self-corruption detected (EOS/KV-cache-cap class bug)",
                    ctx=ctx,
                    tokens=tokens,
                )
            if tokens < 0.95 * measure_target:
                fail(
                    "measured tokens far below requested measure length",
                    ctx=ctx,
                    tokens=tokens,
                    measure_target=measure_target,
                )

    for ctx, actual_prompt_tokens in meta_ctx.items():
        if actual_prompt_tokens + max(warmup_n, measure_target) + 16 > kv_cache_len:
            fail(
                "KV-cache-cap corruption: prompt + decode horizon exceeds cache_len",
                ctx=ctx,
                actual_prompt_tokens=actual_prompt_tokens,
                kv_cache_len=kv_cache_len,
            )

    if len(raw) < 3:
        fail("fewer than 3 context points measured", n_ctx=len(raw))

    if is_full:
        for ctx, ptm_list in raw.items():
            if len(ptm_list) < 3:
                fail(
                    "fewer than 3 repeats per context in production mode",
                    ctx=ctx,
                    n_repeats=len(ptm_list),
                )
        missing = [ctx for ctx in FULL_TAIL if ctx not in raw]
        if missing:
            fail("missing required contexts in production mode", missing_contexts=missing)

    try:
        decode_raw = decode_only_per_tok_ms(paired)
        arch, arch_source = measurement_arch()
    except ValueError as error:
        fail(str(error))

    benches: dict[str, dict] = {}
    benches.update(fit_benches(decode_raw, ""))
    benches.update(fit_benches(raw, LEGACY_PREFIX))

    ctx_vals = sorted(raw.keys())
    for c in ctx_vals:
        print(
            f"[slopefit] ctx={c} "
            f"per_tok_ms_prefill_inclusive={float(np.mean(raw[c])):.4f} "
            f"per_tok_ms_decode={float(np.mean(decode_raw[c])):.4f}",
            file=sys.stderr,
        )

    # --- Honest-nil rows: producers not yet landed --------------------------
    benches["decode/ttft_ms/4096"] = null_bench("ms", False)
    benches["decode/ttft_ms/16384"] = null_bench("ms", False)
    benches["decode/dispatches_per_token"] = null_bench("count", False)
    benches["decode/command_buffers_per_token"] = null_bench("count", False)
    benches["quality/ppl_delta/f16"] = null_bench("ppl_delta", False)
    benches["quality/ppl_delta/bf16"] = null_bench("ppl_delta", False)
    benches["quality/ppl_delta/q4_kv"] = null_bench("ppl_delta", False)
    benches["quality/greedy_agreement"] = null_bench("ratio", True)
    benches["quality/topk_exact"] = null_bench("ratio", True)
    benches["contention/loss_pp/w4"] = null_bench("pp", False)
    benches["contention/loss_frac/w10"] = null_bench("fraction", False)
    benches["runtime/kv_layout_assertion"] = null_bench("bool01", True)

    repo_root = Path(__file__).resolve().parent.parent
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = "unknown"

    run_id = str(uuid.uuid4())
    total_calls = sum(len(v) for v in tokens_by_ctx.values())

    result = {
        "commit": commit,
        "date": datetime.now(timezone.utc).isoformat(),
        "arch": arch,
        "benches": benches,
        "kernel_metrics": [
            {
                "run_id": run_id,
                "op": "decode_total",
                "layer": None,
                "calls": total_calls,
                "gpu_ns_total": None,
                "modeled_flops_total": None,
                "modeled_bytes_total": None,
                "achieved_gbps": None,
                "achieved_gflops": None,
                "bandwidth_utilization": None,
            }
        ],
        # Honest-nil: no per-kernel dispatch tracing is exposed by the public
        # MetalQwen35State API, so there are no raw events to report.
        "raw_kernel_events_jsonl": [],
        "repro": {
            "model_dir": os.environ.get(
                "LATTICE_MODEL_DIR", str(Path.home() / ".lattice/models/qwen3.5-0.8b")
            ),
            "arch_source": arch_source,
            "timing_mode": "WallClock",
            "timer": "std::time::Instant",
            "fit_axis": "requested_context_tokens",
            "contexts": ctx_vals,
            "tok_s_source_by_context": {
                ctx: "measured" if ctx in raw else "projected"
                for ctx in REPORT_CTXS
                if f"decode/tok_s/{ctx}" in benches
            },
            "actual_prompt_tokens": meta_ctx,
            "generated_tokens_by_repeat": {
                ctx: [runs[rep]["tokens"] for rep in sorted(runs)]
                for ctx, runs in paired.items()
            },
            "warmup": warmup_n,
            "measure": measure_target,
            "repeats": meta_run["repeats"],
            "per_tok_ms": "(full ms - one-token ms) / (tokens - 1); "
            + LEGACY_PREFIX
            + " keys use full ms / tokens",
            "tbv_self_check": "passed",
        },
    }

    out_json = json.dumps(result, indent=2)
    print(out_json)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out_json + "\n")


def fit_benches(raw: dict[int, list[float]], prefix: str) -> dict[str, dict]:
    """Fit one per_tok_ms series; its bench keys start with `prefix`."""
    series = prefix or "decode_only"
    ctx_vals = sorted(raw.keys())
    all_pairs = [(float(ctx), ptm) for ctx in ctx_vals for ptm in raw[ctx]]
    all_x = np.array([p[0] for p in all_pairs])
    all_y = np.array([p[1] for p in all_pairs])

    slope, intercept = theil_sen(all_x, all_y)

    # Each series draws from its own generator with the same seed, so the
    # prefill-inclusive series reproduces what this script reported before the
    # decode-only series was added.
    rng = np.random.default_rng(42)
    # Slope and intercept CIs computed on the same joint bootstrap resample so
    # combined (ctx-scaled) bounds stay internally consistent.
    boot_slopes: list[float] = []
    boot_intercepts: list[float] = []
    n_pairs = len(all_pairs)
    for _ in range(N_BOOT):
        idx = rng.integers(0, n_pairs, size=n_pairs)
        bx, by = all_x[idx], all_y[idx]
        if len(np.unique(bx)) < 2:
            continue
        bs, bi = theil_sen(bx, by)
        boot_slopes.append(bs)
        boot_intercepts.append(bi)

    if len(boot_slopes) < 100:
        slope_lo = slope_hi = intercept_lo = intercept_hi = None
    else:
        slope_lo = float(np.percentile(boot_slopes, CI_LOW_PCT))
        slope_hi = float(np.percentile(boot_slopes, CI_HIGH_PCT))
        intercept_lo = float(np.percentile(boot_intercepts, CI_LOW_PCT))
        intercept_hi = float(np.percentile(boot_intercepts, CI_HIGH_PCT))

    if slope <= 0 or intercept <= 0:
        fail(
            "fitted slope/intercept non-positive -- physically insane fit",
            series=series,
            slope=slope,
            intercept=intercept,
        )

    # --- Per-context tok/s (measured: empirical bootstrap; else: fit-derived) -
    benches: dict[str, dict] = {}

    for c in REPORT_CTXS:
        if c in raw:
            samples = np.array(raw[c])
            point_ms = float(np.mean(samples))
            boot_means = []
            for _ in range(N_BOOT):
                idx = rng.integers(0, len(samples), size=len(samples))
                boot_means.append(float(np.mean(samples[idx])))
            ms_lo = float(np.percentile(boot_means, CI_LOW_PCT))
            ms_hi = float(np.percentile(boot_means, CI_HIGH_PCT))
        else:
            if slope_lo is None:
                continue
            point_ms = slope * c + intercept
            ms_lo = slope_lo * c + intercept_lo
            ms_hi = slope_hi * c + intercept_hi

        tok_s_val = round(1000.0 / point_ms, 4) if point_ms > 0 else None
        tok_s_lo = round(1000.0 / ms_hi, 4) if ms_hi and ms_hi > 0 else None
        tok_s_hi = round(1000.0 / ms_lo, 4) if ms_lo and ms_lo > 0 else None
        if tok_s_val is not None and not (1.0 <= tok_s_val <= 1000.0):
            fail(
                "derived tok/s outside sane [1,1000] range",
                series=series,
                ctx=c,
                tok_s=tok_s_val,
            )

        benches[f"{prefix}decode/tok_s/{c}"] = bench_entry(
            tok_s_val, tok_s_lo, tok_s_hi, "tok_s", True
        )

    benches[f"{prefix}decode/slope_ms_per_ctx_tok"] = bench_entry(
        round(slope, 8), slope_lo, slope_hi, "ms/ctx_tok", False
    )
    benches[f"{prefix}decode/intercept_ms"] = bench_entry(
        round(intercept, 4), intercept_lo, intercept_hi, "ms", False
    )
    return benches


if __name__ == "__main__":
    main()
