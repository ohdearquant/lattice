#!/usr/bin/env python3
"""Synthetic unit and CLI controls for quality_compare; no model required."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import quality_compare as qc

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "fixtures" / "quality_compare"


def load_fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.reference = load_fixture("reference.json")
        self.candidate = load_fixture("candidate.json")

    def test_divergences_and_explicit_denominators(self):
        result = qc.compare(self.reference, self.candidate)
        self.assertEqual([row["id"] for row in result["cases"]], ["a", "b", "c"])
        self.assertEqual(result["cases"][0]["first_divergence"], 9)
        self.assertEqual(result["cases"][0]["exact_prefix_length"], 9)
        self.assertEqual(result["first_divergence_histogram"], {"9": 1, "identical": 2})
        self.assertEqual(result["prefix_matches"]["10"], {"matched": 1, "eligible": 2, "insufficient": 1, "rate": 0.5})
        self.assertEqual(result["prefix_matches"]["50"], {"matched": 0, "eligible": 1, "insufficient": 2, "rate": 0.0})

    def test_first_mismatch_boundaries(self):
        for position in (0, 9, 10, 49):
            with self.subTest(position=position):
                candidate = copy.deepcopy(self.reference)
                candidate["cases"][0]["generated_ids"][position] = 999
                case = qc.compare(self.reference, candidate)["cases"][0]
                self.assertEqual(case["first_divergence"], position)
                self.assertEqual(case["exact_prefix_length"], position)
                self.assertEqual(case["divergence_kind"], "token")

    def test_mismatch_after_fifty_preserves_fifty_token_prefix(self):
        reference = copy.deepcopy(self.reference)
        reference["config"]["max_new_tokens"] = 60
        reference["cases"] = [reference["cases"][0]]
        reference["cases"][0]["generated_ids"] = list(range(60))
        candidate = copy.deepcopy(reference)
        candidate["cases"][0]["generated_ids"][50] = 999
        result = qc.compare(reference, candidate)
        self.assertEqual(result["cases"][0]["first_divergence"], 50)
        self.assertEqual(result["cases"][0]["exact_prefix_length"], 50)
        self.assertEqual(result["prefix_matches"]["50"]["matched"], 1)

    def test_length_and_termination_are_distinct(self):
        candidate = copy.deepcopy(self.reference)
        candidate["cases"][1]["generated_ids"] = list(range(9))
        result = qc.compare(self.reference, candidate)
        self.assertEqual((result["cases"][1]["first_divergence"], result["cases"][1]["divergence_kind"]), (9, "length"))
        self.assertEqual(result["prefix_matches"]["10"], {"matched": 1, "eligible": 2, "insufficient": 1, "rate": 0.5})
        candidate = copy.deepcopy(self.reference)
        candidate["cases"][1]["stop_reason"] = "stop"
        case = qc.compare(self.reference, candidate)["cases"][1]
        self.assertEqual((case["first_divergence"], case["divergence_kind"]), (10, "termination"))

    def test_divergence_before_n_counts_when_a_side_is_shorter_than_n(self):
        candidate = copy.deepcopy(self.reference)
        candidate["cases"][1]["generated_ids"] = self.reference["cases"][1]["generated_ids"][:3] + [999]
        result = qc.compare(self.reference, candidate)
        self.assertEqual((result["cases"][1]["first_divergence"], result["cases"][1]["divergence_kind"]), (3, "token"))
        for n in ("10", "50"):
            with self.subTest(n=n):
                self.assertEqual(result["prefix_matches"][n], {"matched": 1, "eligible": 2, "insufficient": 1, "rate": 0.5})

    def test_no_eligible_cases_report_no_rate(self):
        reference = copy.deepcopy(self.reference)
        reference["cases"] = [reference["cases"][2]]
        result = qc.compare(reference, copy.deepcopy(reference))
        self.assertEqual(result["prefix_matches"]["10"], {"matched": 0, "eligible": 0, "insufficient": 1, "rate": None})

    def test_reordered_cases_are_matched_by_id(self):
        candidate = copy.deepcopy(self.reference)
        candidate["cases"].reverse()
        result = qc.compare(self.reference, candidate)
        self.assertEqual([row["id"] for row in result["cases"]], ["a", "b", "c"])
        self.assertTrue(all(row["divergence_kind"] == "identical" for row in result["cases"]))

    def test_invalid_or_mismatched_inputs_are_refused(self):
        mutations = {
            "schema": lambda d: d.update(schema_version=True),
            "schema float": lambda d: d.update(schema_version=1.0),
            "name": lambda d: d.update(name=""),
            "empty cases": lambda d: d.update(cases=[]),
            "cases not list": lambda d: d.update(cases={}),
            "case not object": lambda d: d["cases"].__setitem__(0, 1),
            "missing case ID": lambda d: d["cases"][0].pop("id"),
            "duplicate ID": lambda d: d["cases"].append(copy.deepcopy(d["cases"][0])),
            "missing ID": lambda d: d["cases"].pop(),
            "extra ID": lambda d: d["cases"][0].update(id="new"),
            "prompt": lambda d: d["cases"][0].update(prompt="changed"),
            "empty prompt": lambda d: d["cases"][0].update(prompt=""),
            "prompt IDs": lambda d: d["cases"][0].update(prompt_ids=[9]),
            "empty prompt IDs": lambda d: d["cases"][0].update(prompt_ids=[]),
            "config": lambda d: d["config"].update(repetition_penalty=1.1),
            "config not object": lambda d: d.update(config=[]),
            "non-greedy": lambda d: d["config"].update(mode="sample"),
            "config JSON type": lambda d: d["config"].update(repetition_penalty=True),
            "stop policy": lambda d: d["config"].update(stop_policy="include-stop-token"),
            "missing stop policy": lambda d: d["config"].pop("stop_policy"),
            "max": lambda d: d["config"].update(max_new_tokens=True),
            "zero max": lambda d: d["config"].update(max_new_tokens=0),
            "nonfinite config": lambda d: d["config"].update(extra=float("nan")),
            "bad token": lambda d: d["cases"][0]["generated_ids"].__setitem__(0, True),
            "token list missing": lambda d: d["cases"][0].pop("generated_ids"),
            "negative token": lambda d: d["cases"][0]["generated_ids"].__setitem__(0, -1),
            "overlong": lambda d: d["cases"][0]["generated_ids"].append(1),
            "truncated length": lambda d: d["cases"][0]["generated_ids"].pop(),
            "bad reason": lambda d: d["cases"][1].update(stop_reason="unknown"),
            "missing completion": lambda d: d["cases"][1].pop("complete"),
            "unsupported logits": lambda d: d["cases"][1].update(logits=[]),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label):
                candidate = copy.deepcopy(self.reference)
                mutate(candidate)
                with self.assertRaises(qc.DumpError):
                    qc.compare(self.reference, candidate)

    def markdown(self, candidate):
        return qc._markdown(qc.compare(self.reference, candidate), self.reference, candidate)

    def test_markdown_sorts_by_position_then_id_and_omits_prompts(self):
        sample = self.reference["cases"][0]
        self.reference["cases"] = [dict(copy.deepcopy(sample), id=key) for key in "lkjihgfedcba"]
        candidate = copy.deepcopy(self.reference)
        for case in candidate["cases"]:
            case["generated_ids"][2 if case["id"] == "l" else 10] = ord(case["id"])
        report = self.markdown(candidate)
        self.assertEqual(report.count("| token |"), 10)
        self.assertIn("| 2 | 1 |\n| 10 | 11 |", report)
        self.assertIn('| `"l"` | 2 | token | ID 2 | ID 108 |\n| `"a"` | 10 | token | ID 10 | ID 97 |', report)
        self.assertIn('| `"i"` | 10 | token |', report)
        self.assertNotIn('`"j"`', report)
        self.assertNotIn(sample["prompt"], report)
        candidate["cases"].reverse()
        self.assertEqual(report, self.markdown(candidate))

    def test_markdown_escapes_labels_and_distinguishes_stops(self):
        self.reference["name"] = "x\n`|<img>\u202e"
        self.reference["cases"][1]["id"] = "b|`\r"
        candidate = copy.deepcopy(self.reference)
        candidate["cases"][1]["generated_ids"].pop()
        candidate["cases"][2]["stop_reason"] = "stop"
        report = self.markdown(candidate)
        self.assertIn(r'x\n\u0060\u007c\u003cimg\u003e\u202e', report)
        self.assertIn(r'| `"b\u007c\u0060\r"` | 9 | length | 10 tokens (eos) | 9 tokens (eos) |', report)
        self.assertIn('| `"c"` | 0 | termination | 0 tokens (eos) | 0 tokens (stop) |', report)
        self.reference["cases"] = self.reference["cases"][2:]
        identical = self.markdown(self.reference)
        self.assertEqual(identical.count("| 0 | 0 | 1 | n/a |"), 2)
        self.assertNotIn("Earliest differences", identical)

    def test_cli_fixture_and_malformed_dump_refuse(self):
        command = [sys.executable, str(ROOT / "quality_compare.py"),
                   str(FIXTURES / "reference.json"), str(FIXTURES / "candidate.json")]
        run = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(run.returncode, 0, run.stderr)
        expected = qc.compare(self.reference, self.candidate)
        self.assertEqual(run.stdout, json.dumps(expected, indent=2, allow_nan=False) + "\n")
        markdown = subprocess.run([*command, "--markdown"], capture_output=True, text=True)
        self.assertEqual(markdown.returncode, 0, markdown.stderr)
        self.assertEqual(markdown.stdout, self.markdown(self.candidate) + "\n")
        self.assertIn("| 10 | 1 | 2 | 1 | 50.00% |", markdown.stdout)
        self.assertIn("| 50 | 0 | 1 | 2 | 0.00% |", markdown.stdout)
        self.assertIn('| `"a"` | 9 | token | ID 9 | ID 99 |', markdown.stdout)
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            for text in ('{"schema_version": 1, "schema_version": 1}', '{"value": NaN}', '{', "[" * 100000 + "]" * 100000):
                with self.subTest(text=text[:40]):
                    bad.write_text(text, encoding="utf-8")
                    failed = subprocess.run([*command[:2], str(FIXTURES / "reference.json"), str(bad)],
                                            capture_output=True, text=True, check=False)
                    self.assertEqual(failed.returncode, 2)
                    self.assertEqual(failed.stdout, "")
                    self.assertIn("refused", failed.stderr)
            bad_report = subprocess.run([*command[:3], str(bad), "--markdown"], capture_output=True, text=True)
            self.assertEqual((bad_report.returncode, bad_report.stdout), (2, ""))
            self.assertIn("refused", bad_report.stderr)
            bad.write_bytes(b"\xff")
            invalid_utf8 = subprocess.run([*command[:2], str(FIXTURES / "reference.json"), str(bad)],
                                          capture_output=True, text=True, check=False)
            self.assertEqual(invalid_utf8.returncode, 2)
            missing = subprocess.run([*command[:2], str(FIXTURES / "reference.json"), str(bad.parent / "missing.json")],
                                     capture_output=True, text=True, check=False)
            self.assertEqual(missing.returncode, 2)


if __name__ == "__main__":
    unittest.main()
