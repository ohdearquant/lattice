"""Coverage for the trusted package and parity selectors."""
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
README = TUNE + "README.md"
BUILD = "scripts/build-app-bins.sh"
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
            README: "before",
            BUILD: 'if ! cargo build --release "$@"; then exit 1; fi\n',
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

    def decision(self, rev, *paths, app=False):
        changed = self.repo / "paths"
        changed.write_text("\n".join(paths) + "\n")
        result = subprocess.run(
            [sys.executable, "-IS", ROOT / HELPER, rev, changed, *([self.base] if app else [])],
            cwd=self.repo, capture_output=True, text=True
        )
        if app:
            self.assertEqual(result.returncode, 0, result.stderr)
        return result.returncode == 0 and result.stdout.strip() == ("app-docs" if app else "isolated")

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

    def test_app_requires_existing_readmes_and_the_entire_change(self):
        model = "crates/models/example/"
        names = ["README.md", model + "README.md", README, "docs/decisions/EMB/ADR.md"]
        self.base = self.commit({model + "Cargo.toml": FEATURES, **dict.fromkeys(names, "base")})
        head = self.commit(dict.fromkeys(names, "updated"))
        self.assertTrue(self.decision(head, *names, app=True))
        self.assertFalse(self.decision(head, *names))
        self.assertFalse(self.decision(head, README, app=True))
        self.git("mv", names[-1], "docs/moved.md")
        renamed = self.commit({README: "after move"})
        self.assertFalse(self.decision(renamed, *names, "docs/moved.md", app=True))
        for extra in (LIB, "Cargo.lock", HELPER, "crates/tune/tests/README.md",
                      "crates/tune/data.md", "crates/other/README.md"):
            with self.subTest(extra=extra):
                self.git("read-tree", self.base)
                head = self.commit({README: "changed", extra: "extra"})
                self.assertFalse(self.decision(head, *sorted([README, extra]), app=True))

    def test_app_rechecks_split_readme_references(self):
        self.base = self.commit({LIB: 'const README: &str = "guide.txt";'})
        self.assertTrue(self.decision(self.commit({README: "plain"}), README, app=True))
        for parts in ('"../README", ".md"', '"../README", ".", "md"', '"../RE", "ADME", ".md"'):
            with self.subTest(parts=parts):
                self.base = self.commit({LIB: f'const DOC: &str = include_str!(concat!({parts}));'})
                self.assertFalse(self.decision(self.commit({README: parts}), README, app=True))

    def test_app_rechecks_modes_and_compiled_inputs(self):
        binary = self.commit({README: "binary\0"})
        self.assertFalse(self.decision(binary, README, app=True))
        self.commit({README: "plain"})
        self.git("update-index", "--chmod=+x", README)
        self.git("commit", "-qm", "mode")
        self.assertFalse(self.decision(self.git("rev-parse", "HEAD"), README, app=True))
        original = self.base
        for path, body in ((LIB, 'const DOC: &str = include_str!(\n    "../README.md"\n);'),
                           (BUILD, "cargo build --release\ncat README.md"),
                           (TUNE + "build.rs", "fn main() {}")):
            with self.subTest(path=path):
                self.git("read-tree", original)
                self.base = self.commit({path: body, README: "base"})
                self.assertFalse(self.decision(self.commit({README: "new"}), README, app=True))

    def test_workflow_routes(self):
        import test_ci_changed_files as ci

        def check(event, head, full, draft="false", docs=False):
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
                    selected = "false" if docs and key == "tune" else full
                    expected = [f"{key}={selected}", f"{other}=false"]
                    if key == "tune":
                        expected.append("model_parity=false")
                    self.assertCountEqual(output.read_text().splitlines(), expected)

        head = self.commit({README: "changed"})
        check("pull_request", head, "false", docs=True)
        check("pull_request", head, "true", draft="true", docs=True)
        check("pull_request", head, "true", draft="", docs=True)
        check("push", head, "true", docs=True)
        check("merge_group", head, "true", docs=True)
        self.base = head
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
