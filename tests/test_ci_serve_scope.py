"""Exercise the service-only exception through the real change filter and gate."""
import json
import os
import re
import shlex
import subprocess
import sys
import unittest

if __package__:
    from . import test_ci_changed_files as ci
else:
    import test_ci_changed_files as ci

FLOW = ci._E2E_PARITY_WORKFLOW
SCRIPT = "scripts/ci-serve-scope.py"
SRC = "crates/serve/src/"
INF, OCR, SERVE, MID = "lattice-inference", "lattice-model-ernie45", "lattice-serve", "bridge"
EXAMPLES = (
    ("serve/systemone/request.rs", "serve/systemone/request/tests.rs"),
    ("serve/systemone/json.rs", "serve/systemone/json/tests.rs"),
    ("serve/systemone/prompt/tests.rs",),
    ("serving_runtime/qwen_metal.rs",),
    ("serving_cpu.rs",),
)
FILE = SRC + EXAMPLES[0][0]
SKIPS = {"parity": "skipped", "paddleocr-metal-gate": "skipped", "cpu": "", "metal": ""}


class ServeScope(ci._GitRepoTestCase):
    def setUp(self):
        super().setUp()
        self.output = self.repo / "output"
        self.model = self.repo / "metadata.json"
        self.packages = {}
        self.write("scripts/ci-changed-files.sh", ci._SCRIPT.read_text())
        self.write(FLOW.relative_to(ci._ROOT), FLOW.read_text())
        for files in EXAMPLES + (
            ("bin/lattice/main.rs", "bin/lattice/serve/tests/cpu_generation_admission.rs"),
            ("lib.rs", "main.rs", "bin/tool.rs", "two words.rs"),
            ("serving_provider/providers/qwen/context.rs", "serving_provider/providers/qwen/worker.rs"),
        ):
            for file in files:
                self.write(SRC + file, "old")
        lock = "version = 4\n"
        for name in (INF, OCR, SERVE, MID):
            directory = self.repo / "crates" / name.removeprefix("lattice-")
            self.packages[name] = {
                "id": name, "name": name, "version": "1", "source": None,
                "manifest_path": str(directory / "Cargo.toml"),
                "targets": [{"src_path": str(directory / "src/lib.rs")}],
                "dependencies": [],
            }
            lock += f'[[package]]\nname = "{name}"\nversion = "1"\n'
            if name == INF:
                lock += 'dependencies = ["bridge"]\n'
        self.edge(INF, MID)
        self.lock = lock
        self.write("Cargo.lock", lock)
        self._git("add", ".")
        self._git("commit", "-qm", "reviewed inputs")
        self.audit = self._git("rev-parse", "HEAD")
        # Only the audit revision and Cargo executable vary in this isolated repo.
        helper = (ci._ROOT / SCRIPT).read_text()
        helper = re.sub(r'(?m)^AUDIT = "[0-9a-f]{40}"$', f'AUDIT = "{self.audit}"', helper)
        stub = self.repo / "stub.py"
        stub.write_text(
            "import pathlib, sys\n"
            "assert sys.argv[1:] == ['metadata', '--locked', '--offline', '--no-deps', '--format-version=1']\n"
            "print(pathlib.Path('metadata.json').read_text())\n"
        )
        self.helper = helper.replace('["cargo",', f'[sys.executable, "-I", {str(stub)!r},')
        self.base = self._commit(SCRIPT, self.helper)
        self.metadata()
        self.filter = ci._workflow_run_script(FLOW, "changes", "filter")
        if sys.platform == "darwin":
            self.filter = self.filter.replace("/usr/bin/python3 -IS", shlex.quote(sys.executable) + " -IS")

    def write(self, file, data):
        path = self.repo / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data)

    def edge(self, src, dst, **kw):
        path = self.packages[dst]["manifest_path"].rsplit("/", 1)[0]
        self.packages[src]["dependencies"].append(
            dict(name=dst, path=path, source=None, **kw)
        )

    def metadata(self):
        self.model.write_text(json.dumps(dict(
            version=1, resolve=None, workspace_root=str(self.repo.resolve()),
            packages=list(self.packages.values()), workspace_members=list(self.packages),
        )))

    def check(self, expected="true", *, base=None, event="pull_request", draft="false", error=False):
        self.output.write_text("")
        result = subprocess.run(
            [*ci._FILTER_SHELL_COMMAND, "-c", self.filter], cwd=self.repo, capture_output=True,
            env=dict(os.environ, GITHUB_OUTPUT=str(self.output), GITHUB_EVENT_NAME=event,
                     CI_BASE_SHA=base or self.base, CI_HEAD_SHA=self._git("rev-parse", "HEAD"),
                     CI_DRAFT=draft),
        )
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(self.output.read_text(), "")
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        tune = "true" if event in ("workflow_dispatch", "schedule") else "false"
        self.assertCountEqual(self.output.read_text().splitlines(), [
            "engine=true", f"tune={tune}", f"model_parity={expected}",
        ])

    def test_ready_and_all_other_events(self):
        for files in EXAMPLES:
            base = self._git("rev-parse", "HEAD")
            for file in files:
                self._commit(SRC + file, "changed")
            self.check("false", base=base)
        for event in ("push", "schedule", "workflow_dispatch", "merge_group"):
            self.check(event=event)
        self.check(draft="true")
        self.check(draft="")

    def test_binary_and_mixed_changes(self):
        rejected = [
            ("bin/lattice/main.rs", "serving_provider/providers/qwen/context.rs",
             "serving_provider/providers/qwen/worker.rs"),
            ("bin/lattice/serve/tests/cpu_generation_admission.rs",),
            ("lib.rs",), ("main.rs",), ("bin/tool.rs",), ("two words.rs",), ("new.rs",),
        ]
        for files in rejected:
            with self.subTest(files=files):
                for file in files:
                    self._commit(SRC + file, "other")
                self.check()
                self._git("restore", "--source", self.base, "--staged", "--worktree", ".")
        for path in ("crates/serve/Cargo.toml", "docs/note.md", "tests/fixtures/a.bin"):
            with self.subTest(path=path):
                self._commit(FILE, "changed")
                self.check("false")
                self._commit(path, "other")
                self.check()
                self._git("restore", "--source", self.base, "--staged", "--worktree", ".")

    def test_tree_changes(self):
        self.check(error=True)
        self._git("mv", FILE, FILE + ".rs")
        self._git("commit", "-qm", "rename")
        self.check()
        self._git("mv", FILE + ".rs", FILE)
        (self.repo / FILE).chmod(0o755)
        self._git("add", FILE)
        self._git("commit", "-qm", "mode")
        self.check()
        self._git("rm", "-q", FILE)
        self._git("commit", "-qm", "delete")
        self.check()
        (self.repo / FILE).symlink_to("elsewhere")
        self._git("add", FILE)
        self._git("commit", "-qm", "link")
        self.check()
        self._commit(SRC + "bad\nname.rs", "quoted")
        self.check(error=True)

    def test_metadata(self):
        self._commit(FILE, "changed")
        self.check("false")
        for opts in ({"optional": True}, {"target": "cfg(windows)"}, {"kind": "dev"},
                     {"kind": "build"}, {"rename": "renamed"}):
            with self.subTest(opts=opts):
                self.edge(MID, SERVE, **opts)
                self.metadata()
                self.check()
                self.packages[MID]["dependencies"].clear()
        self.edge(OCR, SERVE)
        self.metadata()
        self.check()
        self.packages[OCR]["dependencies"].clear()
        self.packages[SERVE]["targets"][0]["src_path"] = str(self.repo / FILE)
        self.metadata()
        self.check()
        del self.packages[OCR]
        self.metadata()
        self.check()
        self.model.write_text("{")
        self.check()
        self.model.unlink()
        self.check()

    def test_proof_must_still_apply(self):
        for path in ("crates/bridge/src/lib.rs", "crates/inference/src/include.txt",
                     "scripts/e2e_parity_check.py", "crates/serve/Cargo.toml",
                     ".github/workflows/e2e-parity.yml", ".cargo/config.toml"):
            with self.subTest(path=path):
                self._git("restore", "--source", self.base, "--staged", "--worktree", ".")
                base = self._commit(path, "other")
                self._commit(FILE, "changed")
                self.check(base=base)

    def test_lock_and_versions(self):
        extra = ('[[package]]\nname = "pkg"\nversion = "1"\nsource = "registry"\n'
                 '[[package]]\nname = "pkg"\nversion = "2"\nsource = "registry"\n')
        for key, tail, want in (
            ("pkg 1", "", "false"), ("pkg 1", 'dependencies = ["lattice-serve"]\n', "true"),
            ("pkg 3", "", "true"), ("pkg", "", "true"),
        ):
            with self.subTest(key=key, tail=tail):
                lock = self.lock + f'dependencies = ["{key}"]\n' + extra + tail
                anchor = self._commit("Cargo.lock", lock)
                base = self._commit(SCRIPT, self.helper.replace(self.audit, anchor))
                self._commit(FILE, anchor)
                self.check(want, base=base)

    def test_detector_and_helper(self):
        self._commit(FILE, "changed")
        self.check(base=self.audit)
        self._commit(SCRIPT, 'print("modules")')
        self.check()
        for code in ('print("modules")\nraise SystemExit(1)', 'print("wrong")'):
            base = self._commit(SCRIPT, code)
            self._commit(FILE, base)
            self.check(base=base)
        base = self._commit("scripts/ci-changed-files.sh", "exit 9\n")
        self._commit(FILE, "final")
        self.check(base=base, error=True)

    def test_detector_inventory_must_match(self):
        self._commit(FILE, "changed")
        self.check("false")
        original = self.filter
        for names in ("", FILE + "\n" + FILE, SRC + "serving_cpu.rs", '"' + FILE + '"'):
            with self.subTest(names=names):
                # Stand in for a stale inventory after the trusted detector ran.
                self.filter = original.replace(
                    "serve_scope=full\n",
                    f'serve_scope=full\nprintf "%s\\n" {shlex.quote(names)} > "$CHANGED_FILE"\n', 1,
                )
                self.check()


class ModelParityGate(unittest.TestCase):
    def test_only_two_job_conditions(self):
        jobs = ci._parse_workflow(FLOW.read_text(), FLOW.name)["jobs"]
        gated = {key for key, value in jobs.items() if "outputs.model_parity" in value.get("if", "")}
        self.assertEqual(gated, {"parity", "paddleocr-metal-gate"})
        for key in gated:
            self.assertEqual(jobs[key]["if"], "needs.changes.outputs.engine == 'true' && "
                             "github.event.pull_request.draft != true && "
                             "needs.changes.outputs.model_parity != 'false'")

    def test_gate(self):
        def passes(results=SKIPS, *, event="pull_request", draft="false", **extra):
            selectors = dict(engine="true", tune="false", model_parity="false")
            gate = ci._run_required_gate(
                FLOW, "parity-gate", {**selectors, **extra}, results, event_name=event, draft=draft,
            )
            if gate.returncode:
                self.assertIn("::error::", gate.stdout)
            return gate.returncode == 0

        self.assertTrue(passes())
        self.assertTrue(passes({}, model_parity="true"))
        self.assertTrue(passes({"metal": "skipped"}, event="merge_group", model_parity="true"))
        for event in ("merge_group", "push", "schedule", "workflow_dispatch"):
            self.assertFalse(passes(event=event))
        for draft in ("", "true"):
            self.assertFalse(passes(draft=draft))
        for decision in ("", "unknown", "true"):
            self.assertFalse(passes(model_parity=decision))
        self.assertFalse(passes(tune="true"))
        self.assertFalse(passes({}))
        for field, valid in SKIPS.items():
            for value in ("", "failure", "cancelled", "skipped", "success"):
                if value != valid:
                    self.assertFalse(passes({**SKIPS, field: value}))
        jobs = ci._parse_workflow(FLOW.read_text(), FLOW.name)["jobs"]
        for job in set(jobs["parity-gate"]["needs"]) - {"layer23-golden"}:
            with self.subTest(job=job):
                self.assertFalse(passes({**SKIPS, job: "failure"}))


if __name__ == "__main__":
    unittest.main()
