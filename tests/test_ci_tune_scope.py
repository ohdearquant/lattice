"""Coverage for the optional tune-only route through both macOS selectors."""
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELPER = "scripts/ci-tune-scope.py"
DETECTOR = "scripts/ci-changed-files.sh"
TUNE = "crates/tune/"
SRC = TUNE + "src/"
EDIT = SRC + "checked_edit"
TRAIN = SRC + "pretrain/new.rs"
LIB = SRC + "lib.rs"
MANIFEST = TUNE + "Cargo.toml"
GATES = '#[cfg(test)]\nmod checked_edit;\n#[cfg(feature = "pretrain")]\npub mod pretrain;\n'
FEATURES = "[features]\npretrain = []\n"


class TuneScopeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self.git("init", "-q")
        self.base = self.commit({
            HELPER: (ROOT / HELPER).read_text(),
            DETECTOR: (ROOT / DETECTOR).read_text(),
            LIB: GATES,
            MANIFEST: FEATURES,
            "Cargo.toml": "[workspace]\n",
            EDIT + ".rs": "mod checked_edit;",
            SRC + "pretrain/mod.rs": "use crate::pretrain;",
        })

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=CI",
             "-c", "user.email=ci@example.invalid", *args], cwd=self.repo, text=True
        ).strip()

    def commit(self, files):
        for name, contents in files.items():
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents)
        self.git("add", "--", *files)
        self.git("commit", "-qm", "fixture")
        return self.git("rev-parse", "HEAD")

    def decision(self, rev, *paths):
        changed = self.repo / "paths"
        changed.write_text("\n".join(paths) + "\n")
        result = subprocess.run(
            [sys.executable, "-IS", ROOT / HELPER, rev, changed],
            cwd=self.repo, capture_output=True, text=True
        )
        return result.returncode == 0 and result.stdout.strip() == "isolated"

    def test_one_family_only(self):
        for paths in [(TRAIN,), (EDIT + ".rs", EDIT + "/tests/rank_one.rs")]:
            self.assertTrue(self.decision(self.base, *paths))
        for other in (LIB, "docs/note.md", "Cargo.lock", SRC + "pretrain/Cargo.toml",
                      EDIT + ".rs", HELPER, "crates/serve/src/lib.rs", "unclassified"):
            with self.subTest(other):
                self.assertFalse(self.decision(self.base, TRAIN, other))
        self.assertFalse(self.decision(self.base))
        self.assertFalse(self.decision("0" * 40, TRAIN))

    def test_reachability_is_checked_on_the_supplied_tree(self):
        cases = [
            (LIB, GATES.replace("#[cfg(test)]", "")),
            (LIB, GATES.replace('#[cfg(feature = "pretrain")]', "")),
            (LIB, GATES + "mod checked_edit;\n"),
            ("Cargo.toml", '[dependencies.tune]\nfeatures = ["pretrain"]'),
            (MANIFEST, FEATURES + 'default = ["pretrain"]'),
            (MANIFEST, "broken TOML"),
            ("crates/serve/src/lib.rs", '#[path = "checked_edit.rs"] mod edits;'),
            (SRC + "bin/another.rs", 'include!("../pretrain/mod.rs");'),
        ]
        for kind in ("bin", "test", "example"):
            cases.append((MANIFEST, FEATURES + f'[[{kind}]]\nrequired-features = ["pretrain"]'))
        for path, content in cases:
            with self.subTest(path=path, content=content):
                self.git("read-tree", self.base)
                bad = self.commit({path: content})
                self.assertFalse(self.decision(bad, TRAIN))
                self.assertTrue(self.decision(self.base, TRAIN))

    def test_workflow_routes(self):
        import test_ci_changed_files as ci

        def check(event, head, full, draft="false"):
            output = self.repo / "outputs"
            env = dict(os.environ, GITHUB_EVENT_NAME=event, GITHUB_OUTPUT=str(output),
                       CI_BASE_SHA=self.base, CI_HEAD_SHA=head, CI_DRAFT=draft)
            for workflow, key, other in (
                (ci._APP_BINARIES_WORKFLOW, "bins", "swift"),
                (ci._E2E_PARITY_WORKFLOW, "tune", "engine"),
            ):
                with self.subTest(event=event, head=head, draft=draft, workflow=key):
                    body = ci._workflow_run_script(workflow, "changes", "filter")
                    if sys.platform == "darwin":
                        # The macOS system Python predates tomllib.
                        python = shlex.quote(sys.executable)
                        body = body.replace("/usr/bin/python3 -IS", python + " -IS")
                    output.write_text("")
                    result = subprocess.run(
                        [*ci._FILTER_SHELL_COMMAND, "-c", body],
                        env=env, cwd=self.repo, capture_output=True, text=True
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    expected = [f"{key}={full}", f"{other}=false"]
                    if key == "tune":
                        expected.append("model_parity=false")
                    self.assertCountEqual(output.read_text().splitlines(), expected)

        head = self.commit({TRAIN: "mod replacement;"})
        check("pull_request", head, "false")
        check("pull_request", head, "true", draft="true")
        check("pull_request", head, "true", draft="")
        check("push", head, "true")
        check("merge_group", head, "true")
        check("pull_request", self.commit({"docs/note.md": "mixed"}), "true")
        mixed = self.commit({HELPER: 'print("isolated")'})
        check("pull_request", mixed, "true")

        self.base = self.commit({HELPER: (ROOT / HELPER).read_text()})
        head = self.commit({EDIT + "/tests/rank_one.rs": "fn test() {}"})
        check("pull_request", head, "false")
        self.base = self.commit({MANIFEST: FEATURES + 'default = ["pretrain"]'})
        check("pull_request", self.commit({TRAIN: "mod next;"}), "true")
        self.base = self.commit({HELPER: 'print("isolated")\nraise SystemExit(1)'})
        check("pull_request", self.commit({TRAIN: "mod final_case;"}), "true")


if __name__ == "__main__":
    unittest.main()
