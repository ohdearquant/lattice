#!/usr/bin/env python3
"""Stream validation and early failures, without running numerical fitting."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from collections import defaultdict
from pathlib import Path
from unittest import mock


REPO = Path(__file__).resolve().parents[1]


class _UnavailableNumpy(types.ModuleType):
    def __getattr__(self, name):
        raise AssertionError(f"NumPy operation {name!r} is outside stream validation")


def _load_slopefit():
    spec = importlib.util.spec_from_file_location(
        "slopefit_record_validation", REPO / "scripts/bench_decode_slopefit.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"numpy": _UnavailableNumpy("numpy")}):
        spec.loader.exec_module(module)
    return module


def _run_record(repeats=2, measure=16):
    return f"SLOPEFIT_META kv_cache_len=65536 warmup=4 measure={measure} repeats={repeats}"


def _context_record(ctx):
    return f"SLOPEFIT_META ctx={ctx} actual_prompt_tokens={ctx + 6}"


def _measurement(ctx, rep, tokens=16, measure_ms=64.0):
    return (
        f"SLOPEFIT ctx={ctx} tokens={tokens} warmup_ms=0.0 "
        f"measure_ms={measure_ms} rep={rep}"
    )


def _prefill1(ctx, rep, tokens=1, measure_ms=19.0, order=None):
    if order is None:
        order = "before" if rep % 2 == 0 else "after"
    return (
        f"SLOPEFIT_PREFILL1 ctx={ctx} tokens={tokens} "
        f"measure_ms={measure_ms} rep={rep} order={order}"
    )


def _complete_records(repeats=2, contexts=(64, 256, 512)):
    records = [_run_record(repeats)]
    for ctx in contexts:
        records.append(_context_record(ctx))
        for rep in range(repeats):
            records.append(_measurement(ctx, rep))
            records.append(_prefill1(ctx, rep))
    return records


def _interleaved_records():
    return [
        "[slopefit] loading model",
        _measurement(256, 1, tokens=16, measure_ms=88.5),
        _prefill1(64, 1, measure_ms=4.0),
        _measurement(64, 0, tokens=8, measure_ms=24.0),
        _context_record(512),
        _prefill1(512, 0, measure_ms=7.0),
        _measurement(512, 0, tokens=32, measure_ms=224.0),
        _context_record(64),
        _prefill1(256, 1, measure_ms=13.5),
        _measurement(64, 1, tokens=16, measure_ms=64.0),
        "[slopefit] ctx=64 actual_prompt_tokens=9999",
        _prefill1(64, 0, measure_ms=3.0),
        _measurement(256, 0, tokens=32, measure_ms=208.0),
        _context_record(256),
        _prefill1(256, 0, measure_ms=22.0),
        _measurement(512, 1, tokens=16, measure_ms=120.0),
        _prefill1(512, 1, measure_ms=15.0),
        _run_record(),
        "bench-supervision: measured-phase receipt available",
    ]


class SlopefitRecordParsingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.slopefit = _load_slopefit()

    def test_duplicate_repeat_in_complete_stream_is_rejected(self):
        records = _complete_records()
        records.append(_measurement(64, 0))
        with self.assertRaisesRegex(ValueError, r"^duplicate SLOPEFIT repeat: ctx=64 rep=0$"):
            self.slopefit.parse_stream(records)

    def test_duplicate_repeat_with_changed_payload_is_rejected(self):
        records = _complete_records()
        records.append(_measurement(64, 0, tokens=32, measure_ms=96.0))
        with self.assertRaisesRegex(ValueError, r"^duplicate SLOPEFIT repeat: ctx=64 rep=0$"):
            self.slopefit.parse_stream(records)

    def test_duplicate_run_metadata_is_rejected(self):
        for duplicate in (_run_record(), _run_record(repeats=3)):
            with self.subTest(duplicate=duplicate):
                with self.assertRaisesRegex(ValueError, r"^duplicate SLOPEFIT_META run record$"):
                    self.slopefit.parse_stream([*_complete_records(), duplicate])

    def test_duplicate_context_metadata_is_rejected(self):
        for duplicate in (
            _context_record(64),
            "SLOPEFIT_META ctx=64 actual_prompt_tokens=9999",
        ):
            with self.subTest(duplicate=duplicate):
                with self.assertRaisesRegex(
                    ValueError, r"^duplicate SLOPEFIT_META context record: ctx=64$"
                ):
                    self.slopefit.parse_stream([*_complete_records(), duplicate])

    def test_repeat_ids_are_scoped_to_each_context(self):
        raw, tokens, metadata, run, _ = self.slopefit.parse_stream(_complete_records())
        self.assertEqual(dict(raw), {64: [4.0, 4.0], 256: [4.0, 4.0], 512: [4.0, 4.0]})
        self.assertEqual(dict(tokens), {64: [16, 16], 256: [16, 16], 512: [16, 16]})
        self.assertEqual(metadata, {64: 70, 256: 262, 512: 518})
        self.assertEqual(run["repeats"], 2)

    def test_missing_context_metadata_is_rejected(self):
        records = _complete_records()
        records.remove(_context_record(64))
        with self.assertRaisesRegex(ValueError, r"^missing SLOPEFIT_META context record: ctx=64$"):
            self.slopefit.parse_stream(records)

    def test_context_metadata_without_measurements_is_rejected(self):
        records = _complete_records()
        records.remove(_measurement(64, 0))
        records.remove(_measurement(64, 1))
        with self.assertRaisesRegex(ValueError, r"^missing SLOPEFIT measurements: ctx=64$"):
            self.slopefit.parse_stream(records)

    def test_missing_middle_repeat_is_rejected(self):
        records = _complete_records(repeats=3)
        records.remove(_measurement(64, 1))
        with self.assertRaisesRegex(
            ValueError, r"^incomplete SLOPEFIT repeats: ctx=64 expected=3 observed=2$"
        ):
            self.slopefit.parse_stream(records)

    def test_repeat_ids_cannot_start_at_one(self):
        records = _complete_records()
        records.remove(_measurement(64, 0))
        records.append(_measurement(64, 2))
        with self.assertRaisesRegex(
            ValueError, r"^SLOPEFIT repeat outside declared range: ctx=64 rep=2 repeats=2$"
        ):
            self.slopefit.parse_stream(records)

    def test_extra_out_of_range_repeat_is_rejected(self):
        records = [*_complete_records(), _measurement(64, 7)]
        with self.assertRaisesRegex(
            ValueError, r"^SLOPEFIT repeat outside declared range: ctx=64 rep=7 repeats=2$"
        ):
            self.slopefit.parse_stream(records)

    def test_zero_declared_repeats_is_rejected(self):
        with self.assertRaisesRegex(ValueError, r"^SLOPEFIT_META repeats must be positive$"):
            self.slopefit.parse_stream([_run_record(repeats=0)])

    def test_valid_interleaving_preserves_order_shape_and_numeric_values(self):
        result = self.slopefit.parse_stream(iter(_interleaved_records()))
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 5)
        raw, tokens, metadata, run, paired = result
        for values in (raw, tokens):
            self.assertIsInstance(values, defaultdict)
            self.assertIs(values.default_factory, list)
        self.assertEqual(list(raw.items()), [(256, [5.53125, 6.5]), (64, [3.0, 4.0]), (512, [7.0, 7.5])])
        self.assertEqual(list(tokens.items()), [(256, [16, 32]), (64, [8, 16]), (512, [32, 16])])
        self.assertEqual(list(metadata.items()), [(512, 518), (64, 70), (256, 262)])
        self.assertEqual(run, {"kv_cache_len": 65536, "warmup": 4, "measure": 16, "repeats": 2})
        self.assertEqual(
            paired[64],
            {
                1: {"prefill1_tokens": 1, "prefill1_ms": 4.0, "tokens": 16, "measure_ms": 64.0},
                0: {"tokens": 8, "measure_ms": 24.0, "prefill1_tokens": 1, "prefill1_ms": 3.0},
            },
        )
        self.assertEqual(
            self.slopefit.decode_only_per_tok_ms(paired),
            {256: [6.0, 5.0], 64: [3.0, 4.0], 512: [7.0, 7.0]},
        )

    def test_noise_only_stream_retains_empty_parser_shape(self):
        result = self.slopefit.parse_stream([
            "[slopefit] loading model",
            "[slopefit] ctx=64 actual_prompt_tokens=9999",
            "[slopefit] ctx=64 tokens=1 warmup_ms=0.0 measure_ms=1.0 rep=0",
            "bench-supervision: measured-phase receipt available",
        ])
        self.assertEqual(result, ({}, {}, {}, None, {}))
        self.assertIs(result[0].default_factory, list)
        self.assertIs(result[1].default_factory, list)

    def test_empty_stream_retains_empty_parser_shape(self):
        self.assertEqual(self.slopefit.parse_stream([]), ({}, {}, {}, None, {}))

    def test_missing_run_metadata_remains_visible_to_caller(self):
        records = _complete_records()[1:]
        raw, tokens, metadata, run, _ = self.slopefit.parse_stream(records)
        self.assertEqual(set(raw), {64, 256, 512})
        self.assertEqual(set(tokens), {64, 256, 512})
        self.assertEqual(set(metadata), {64, 256, 512})
        self.assertIsNone(run)

    def test_missing_one_token_run_is_rejected(self):
        records = _complete_records()
        records.remove(_prefill1(64, 1))
        with self.assertRaisesRegex(
            ValueError,
            r"^SLOPEFIT_PREFILL1 repeats do not match SLOPEFIT repeats: ctx=64 "
            r"expected=\[0, 1\] observed=\[0\]$",
        ):
            self.slopefit.parse_stream(records)

    def test_duplicate_one_token_run_is_rejected(self):
        records = [*_complete_records(), _prefill1(64, 0, measure_ms=11.0)]
        with self.assertRaisesRegex(
            ValueError, r"^duplicate SLOPEFIT_PREFILL1 repeat: ctx=64 rep=0$"
        ):
            self.slopefit.parse_stream(records)

    def test_one_token_run_position_alternates_by_repeat(self):
        for rep, order in ((0, "after"), (1, "before")):
            with self.subTest(rep=rep, order=order):
                records = _complete_records()
                records[records.index(_prefill1(64, rep))] = _prefill1(64, rep, order=order)
                with self.assertRaisesRegex(
                    ValueError,
                    rf"^SLOPEFIT_PREFILL1 order does not alternate: ctx=64 rep={rep} "
                    rf"order={order}$",
                ):
                    self.slopefit.parse_stream(records)

    def test_decode_only_series_subtracts_the_one_token_run(self):
        raw, _, _, _, paired = self.slopefit.parse_stream(_complete_records())
        self.assertEqual(dict(raw), {64: [4.0, 4.0], 256: [4.0, 4.0], 512: [4.0, 4.0]})
        self.assertEqual(
            self.slopefit.decode_only_per_tok_ms(paired),
            {64: [3.0, 3.0], 256: [3.0, 3.0], 512: [3.0, 3.0]},
        )

    def test_one_token_run_must_produce_one_token(self):
        records = _complete_records()
        records[records.index(_prefill1(256, 1))] = _prefill1(256, 1, tokens=2)
        _, _, _, _, paired = self.slopefit.parse_stream(records)
        with self.assertRaisesRegex(
            ValueError, r"^one-token run produced 2 tokens: ctx=256 rep=1$"
        ):
            self.slopefit.decode_only_per_tok_ms(paired)

    def test_full_run_needs_a_decode_step(self):
        records = _complete_records()
        records[records.index(_measurement(256, 0))] = _measurement(256, 0, tokens=1)
        _, _, _, _, paired = self.slopefit.parse_stream(records)
        with self.assertRaisesRegex(
            ValueError,
            r"^full run produced 1 tokens, no decode step to measure: ctx=256 rep=0$",
        ):
            self.slopefit.decode_only_per_tok_ms(paired)

    def test_full_run_must_be_slower_than_its_one_token_run(self):
        records = _complete_records()
        records[records.index(_prefill1(512, 0))] = _prefill1(512, 0, measure_ms=64.0)
        _, _, _, _, paired = self.slopefit.parse_stream(records)
        with self.assertRaisesRegex(
            ValueError, r"^full run not slower than its one-token run: ctx=512 rep=0$"
        ):
            self.slopefit.decode_only_per_tok_ms(paired)


class SlopefitMainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.slopefit = _load_slopefit()

    def _assert_failure(self, records, expected, output, env=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["bench_decode_slopefit.py", "--out", str(output)]),
            mock.patch.object(sys, "stdin", io.StringIO("\n".join(records) + "\n")),
            mock.patch.dict(os.environ, env or {}, clear=True),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as caught,
        ):
            self.slopefit.main()
        self.assertEqual(caught.exception.code, 1)
        self.assertEqual(json.loads(stdout.getvalue()), expected)
        self.assertEqual(stderr.getvalue(), "")

    def test_parser_failure_emits_only_error_json_and_creates_no_output(self):
        records = [*_complete_records(), _measurement(64, 0)]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new" / "result.json"
            self._assert_failure(records, {"error": "duplicate SLOPEFIT repeat: ctx=64 rep=0"}, output)
            self.assertFalse(output.exists())
            self.assertFalse(output.parent.exists())

    def test_missing_run_metadata_emits_error_json(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            self._assert_failure(_complete_records()[1:], {
                "error": "missing SLOPEFIT_META run line -- binary did not emit expected metadata"
            }, output)
            self.assertFalse(output.exists())

    def test_empty_or_noise_only_stream_fails_before_fitting(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            for records in ([], ["[slopefit] loading model", "supervisor notice"]):
                with self.subTest(records=records):
                    self._assert_failure(records, {
                        "error": "missing SLOPEFIT_META run line -- binary did not emit expected metadata"
                    }, output)
                    self.assertFalse(output.exists())

    def test_run_metadata_without_contexts_emits_error_json(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            self._assert_failure([_run_record()], {
                "error": "fewer than 3 context points measured", "n_ctx": 0
            }, output)
            self.assertFalse(output.exists())

    def test_one_token_run_failure_emits_error_json_before_fitting(self):
        records = _complete_records()
        records[records.index(_prefill1(64, 0))] = _prefill1(64, 0, tokens=2)
        smoke = {"error": "one-token run produced 2 tokens: ctx=64 rep=0"}
        full = {
            "error": "fewer than 3 repeats per context in production mode",
            "ctx": 64,
            "n_repeats": 2,
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            for env, expected in (
                ({}, smoke),
                ({"BENCH_SLOPEFIT_FULL": "1"}, full),
                ({"SLOPEFIT_FULL": "1"}, full),
                ({"BENCH_SLOPEFIT_FULL": "1", "SLOPEFIT_FULL": "0"}, full),
                ({"BENCH_SLOPEFIT_FULL": "0", "SLOPEFIT_FULL": "1"}, smoke),
                ({"BENCH_SLOPEFIT_FULL": "", "SLOPEFIT_FULL": "1"}, smoke),
            ):
                with self.subTest(env=env):
                    self._assert_failure(records, expected, output, env)
                    self.assertFalse(output.exists())

    def test_one_token_full_run_emits_error_json(self):
        records = _complete_records()
        records[records.index(_measurement(64, 0))] = _measurement(64, 0, tokens=1)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            self._assert_failure(records, {
                "error": "tokens<=1 self-corruption detected (EOS/KV-cache-cap class bug)",
                "ctx": 64,
                "tokens": 1,
            }, output)
            self.assertFalse(output.exists())

    def _success_report(self, records, **flags):
        stdout = io.StringIO()
        env = {"BENCH_SLOPEFIT_ARCH": "m4-metal", "SLOPEFIT_ARCH": "other", **flags}
        points = {"decode/tok_s/64": {}, "decode/tok_s/16384": {}}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(sys, "argv", ["bench_decode_slopefit.py"]),
            mock.patch.object(sys, "stdin", io.StringIO("\n".join(records))),
            mock.patch.object(self.slopefit, "fit_benches", return_value=points),
            mock.patch.object(
                self.slopefit, "np", types.SimpleNamespace(mean=lambda xs: sum(xs) / len(xs))
            ),
            mock.patch.object(self.slopefit.subprocess, "check_output", return_value="fixture"),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.slopefit.main()
        return json.loads(stdout.getvalue())

    def test_success_records_only_observed_measurements(self):
        records = [_run_record(measure=20)]
        for ctx in (64, 256, 512):
            records.append(_context_record(ctx))
            for rep in (1, 0):
                records.extend((_measurement(ctx, rep, tokens=19 + rep), _prefill1(ctx, rep)))

        result = self._success_report(records)
        self.assertEqual(result["arch"], "m4-metal")
        self.assertIsNone(result["kernel_metrics"][0]["gpu_ns_total"])
        self.assertEqual(result["raw_kernel_events_jsonl"], [])
        for metric in (
            "runtime/kv_layout_assertion",
            "decode/dispatches_per_token",
            "decode/command_buffers_per_token",
        ):
            for field in ("value", "ci95_low", "ci95_high"):
                self.assertIsNone(result["benches"][metric][field], f"{metric}.{field}")
        layout = result["benches"]["runtime/kv_layout_assertion"]
        self.assertEqual((layout["unit"], layout["higher_is_better"]), ("bool01", True))
        repro = result["repro"]
        self.assertEqual(repro["arch_source"], "BENCH_SLOPEFIT_ARCH")
        self.assertEqual(repro["timing_mode"], "WallClock")
        self.assertEqual(repro["timer"], "std::time::Instant")
        self.assertEqual(repro["fit_axis"], "requested_context_tokens")
        self.assertEqual(repro["contexts"], [64, 256, 512])
        self.assertEqual(repro["tok_s_source_by_context"], {"64": "measured", "16384": "projected"})
        self.assertEqual(repro["actual_prompt_tokens"], {"64": 70, "256": 262, "512": 518})
        self.assertEqual(repro["generated_tokens_by_repeat"]["64"], [19, 20])

    def test_full_grid_refuses_missing_tail_before_writing(self):
        tail = [1024, 2048, 4096, 8192, 16384]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            output.write_bytes(b"previous")
            for missing in [tail] + [[ctx] for ctx in tail]:
                contexts = [64, 256, 512] + [ctx for ctx in tail if ctx not in missing]
                for name in ("BENCH_SLOPEFIT_FULL", "SLOPEFIT_FULL"):
                    with self.subTest(name=name, missing=missing):
                        self._assert_failure(_complete_records(3, contexts), {
                            "error": "missing required contexts in production mode",
                            "missing_contexts": missing,
                        }, output, {name: "1"})
                        self.assertEqual(output.read_bytes(), b"previous")

    def test_full_grid_allows_custom_short_contexts(self):
        contexts = [777, 1024, 2048, 4096, 8192, 16384]
        report = self._success_report(_complete_records(3, contexts), BENCH_SLOPEFIT_FULL="1")
        self.assertEqual(report["repro"]["contexts"], contexts)
        self.assertEqual(
            report["repro"]["tok_s_source_by_context"], {"64": "projected", "16384": "measured"}
        )

    def test_measurement_host_is_declared_or_identified(self):
        with mock.patch.dict(os.environ, {"BENCH_SLOPEFIT_ARCH": " "}, clear=True):
            with self.assertRaisesRegex(ValueError, "BENCH_SLOPEFIT_ARCH cannot be empty"):
                self.slopefit.measurement_arch()
        with mock.patch.dict(os.environ, {"SLOPEFIT_ARCH": "fixture-metal"}, clear=True):
            self.assertEqual(self.slopefit.measurement_arch(), ("fixture-metal", "SLOPEFIT_ARCH"))
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(
                self.slopefit.subprocess, "check_output", return_value="Apple M4 Pro\n"
            ),
        ):
            self.assertEqual(
                self.slopefit.measurement_arch(), ("m4pro-metal", "sysctl machdep.cpu.brand_string")
            )
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(self.slopefit.subprocess, "check_output", side_effect=OSError),
        ):
            output = Path(directory) / "result.json"
            self._assert_failure(_complete_records(), {
                "error": "set BENCH_SLOPEFIT_ARCH to the measurement host's Metal label"
            }, output)
            self.assertFalse(output.exists())

    def test_parser_failure_preserves_existing_output(self):
        records = _complete_records()
        records.remove(_context_record(64))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            original = b"existing report\n"
            output.write_bytes(original)
            self._assert_failure(records, {
                "error": "missing SLOPEFIT_META context record: ctx=64"
            }, output)
            self.assertEqual(output.read_bytes(), original)


class _FailOnEmptyTestProgram(unittest.TestProgram):
    def runTests(self) -> None:
        if self.test.countTestCases() == 0:
            raise SystemExit("no tests collected")
        super().runTests()


if __name__ == "__main__":
    _FailOnEmptyTestProgram()
