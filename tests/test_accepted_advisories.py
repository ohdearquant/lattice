"""Tests for scripts/check-accepted-advisories.py."""

import datetime
import importlib.util
import unittest
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "check-accepted-advisories.py"
_SPEC = importlib.util.spec_from_file_location("check_accepted_advisories", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

_TODAY = datetime.date(2027, 1, 15)
_ID = "RUSTSEC-2024-0436"


def _problems(reason, audit=(_ID,)):
    row = {"id": _ID, "reason": reason} if reason is not None else _ID
    return _MODULE.problems(
        {"advisories": {"ignore": [row]}}, {"advisories": {"ignore": list(audit)}}, _TODAY
    )


class AcceptedAdvisories(unittest.TestCase):
    def test_a_row_stands_until_the_end_of_its_date(self):
        self.assertEqual(_problems("paste: no upgrade; read again by 2027-01-15"), [])
        [line] = _problems("paste: no upgrade; read again by 2027-01-14")
        self.assertIn("was to be read again by 2027-01-14", line)

    def test_a_row_needs_a_crate_a_reason_and_a_real_date(self):
        for reason in (
            None,
            "",
            "paste: no upgrade",
            "no upgrade; read again by 2027-06-30",
            "paste: no upgrade; read again by 2027-02-30",
            "paste: no upgrade; read again by 2027-06-30, or later",
        ):
            with self.subTest(reason=reason):
                [line] = _problems(reason)
                self.assertIn("write its reason as", line)

    def test_both_files_accept_the_same_ids(self):
        good = "paste: no upgrade; read again by 2027-06-30"
        self.assertIn("only one of", _problems(good, audit=())[0])
        self.assertIn("RUSTSEC-2099-0001", _problems(good, audit=(_ID, "RUSTSEC-2099-0001"))[0])


if __name__ == "__main__":
    unittest.main()
