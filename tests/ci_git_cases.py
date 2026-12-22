"""Git event and revision cases collected by test_ci_changed_files."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path


_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ci-changed-files.sh"
_ROOT = _SCRIPT.parent.parent
_ZERO_SHA = "0" * 40
_GIT = ("git", "-c", "core.hooksPath=/dev/null")


class _GitRepoTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tempdir = tempfile.TemporaryDirectory()
        self.repo = Path(self._tempdir.name)
        self._git("init", "-q", "-b", "main")
        self._git("config", "user.name", "CI Test")
        self._git("config", "user.email", "ci-test@example.invalid")

    def tearDown(self) -> None:
        self._tempdir.cleanup()

    def _git(self, *args: str) -> str:
        # Test helpers invoking real Git must disable repository hooks.
        result = subprocess.run(
            [*_GIT, *args],
            cwd=self.repo,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    def _commit(self, path: str, contents: str) -> str:
        target = self.repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(contents, encoding="utf-8")
        self._git("add", path)
        self._git("commit", "-q", "-m", f"write {path}")
        return self._git("rev-parse", "HEAD")


class ChangedFilesTests(_GitRepoTestCase):
    def _run(
        self, event: str, base_sha: str, head_sha: str, *, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env.update(GITHUB_EVENT_NAME=event, CI_BASE_SHA=base_sha, CI_HEAD_SHA=head_sha)
        return subprocess.run(
            [str(_SCRIPT)],
            cwd=self.repo,
            env=env,
            check=check,
            capture_output=True,
            text=True,
        )

    def test_merge_group_reports_every_change_in_the_event_range(self) -> None:
        base = self._commit("README.md", "base\n")
        self._commit("docs/queue.md", "docs\n")
        head = self._commit("crates/inference/src/queue.rs", "code\n")

        result = self._run("merge_group", base, head)
        self.assertEqual(
            result.stdout.splitlines(),
            ["crates/inference/src/queue.rs", "docs/queue.md"],
        )

    def test_pull_request_uses_the_event_base(self) -> None:
        base = self._commit("README.md", "base\n")
        head = self._commit("crates/embed/src/change.rs", "code\n")

        result = self._run("pull_request", base, head)
        self.assertEqual(result.stdout.splitlines(), ["crates/embed/src/change.rs"])

    def test_multi_commit_push_is_not_reduced_to_the_last_commit(self) -> None:
        base = self._commit("README.md", "base\n")
        self._commit("crates/fann/src/change.rs", "code\n")
        head = self._commit("docs/followup.md", "docs\n")

        result = self._run("push", base, head)
        self.assertEqual(
            result.stdout.splitlines(),
            ["crates/fann/src/change.rs", "docs/followup.md"],
        )

    def test_studio_member_scope_and_retired_api_scan(self) -> None:
        scripts = self.repo / "scripts"
        scripts.mkdir()
        (scripts / "affected_packages.py").write_bytes((_ROOT / "scripts/affected_packages.py").read_bytes())
        for name in ("lint-rust-fmt-coverage.sh", "lint-docs.sh"):
            tool = scripts / name
            tool.write_text('#!/bin/sh\necho "${0##*/}${*:+ $*}"\n', encoding="utf-8")
            tool.chmod(0o755)
        scan = "test -p lattice-inference --test legacy_generate_removed"
        retired = "lattice_inference" + "::generate"
        cargo = scripts / "cargo"
        cargo.write_text(
            "#!/bin/sh\n"
            'case "$*" in\n'
            '  metadata\\ *) echo \'{"workspace_root":".","workspace_members":["serve"],'
            '"packages":[{"id":"serve","name":"serve","dependencies":[],'
            '"manifest_path":"crates/serve/Cargo.toml"}]}\' ;;\n'
            '  fmt\\ *) echo "$*" ;;\n'
            '  clippy\\ *) echo "$*"; exit 19 ;;\n'
            f'  "{scan}") echo "$*"; if git grep -Fq "{retired}" -- apps/macos/scripts; then exit 7; fi ;;\n'
            '  *) exit 23 ;;\n'
            "esac\n",
            encoding="utf-8",
        )
        cargo.chmod(0o755)

        def check(base, head, scope, ref="integration/studio", event="pull_request", code=0):
            with self.subTest(base=base, head=head, ref=ref, event=event, code=code):
                result = subprocess.run(
                    ["sh", str(_ROOT / "scripts/ci-scoped.sh"), base, head],
                    cwd=self.repo,
                    env={
                        **os.environ,
                        "PATH": f"{scripts}:{os.environ['PATH']}",
                        "GITHUB_EVENT_NAME": event,
                        "GITHUB_BASE_REF": ref,
                    },
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 19 if scope == "--workspace" else code, result)
                self.assertIn(f"scope: {scope}\n", result.stdout)
                lines = result.stdout.splitlines()
                self.assertIn("fmt --all -- --check", lines)
                self.assertIn("lint-rust-fmt-coverage.sh --selftest", lines)
                self.assertIn("lint-rust-fmt-coverage.sh", lines)
                self.assertIn("lint-docs.sh", lines)
                self.assertEqual(lines.count(scan), int(scope == "STUDIO"))
                self.assertEqual("Scoped CI Passed" in result.stdout, scope != "--workspace" and code == 0)
                self.assertEqual("clippy --workspace -- -D warnings" in result.stdout, scope == "--workspace")

        base = self._commit("README.md", "base")
        source = "apps/macos/Sources/LatticeStudio/Screens/ChatScreen.swift"
        app = self._commit(source, "chat")
        self._commit("apps/macos/Tests/LatticeStudioTests/ChatAdapterTests.swift", "test")
        self._commit("apps/macos/DESIGN.md", "design")
        docs = self._commit("apps/macos/INSTALL.md", "install")
        check(base, app, "STUDIO")
        check(base, docs, "STUDIO")
        check(app, app, "NONE")
        for ref in ("main", "integration/other", "integration/studio-extra", ""):
            check(base, app, "--workspace", ref=ref)
        check(base, app, "--workspace", event="push")
        readme = self._commit("README.md", "update")
        check(app, readme, "--workspace")
        self._commit(source, "chat again")
        rust = self._commit("crates/serve/src/lib.rs", "rust")
        check(readme, rust, "--workspace")
        self._commit(source, "edited")
        package = self._commit("apps/macos/Package.swift", "manifest")
        check(rust, package, "--workspace")
        self._git("config", "diff.renames", "true")
        self._git("mv", source, "outside.swift")
        self._git("commit", "-q", "-m", "move out")
        renamed = self._git("rev-parse", "HEAD")
        check(package, renamed, "--workspace")
        check(renamed, package, "--workspace")
        before = renamed
        for extra in (
            "Sources/LatticeStudio/Package.swift",
            "Sources/LatticeStudio/Info.plist",
            "scripts/build.swift",
            "Tests/OtherTests/Test.swift",
            "Tests/arms/nested/q4.tsv",
            "Tests/arms/q4.csv",
            "Resources/logo.png",
        ):
            after = self._commit("apps/macos/" + extra, extra)
            check(before, after, "--workspace")
            before = after
        icon = self._commit("apps/macos/scripts/generate-icon.py", "# icon")
        check(before, icon, "STUDIO")
        script = "apps/macos/scripts/package-app.sh"
        clean = self._commit(script, "# package")
        check(icon, clean, "STUDIO")
        bad = self._commit(script, "# " + retired)
        check(clean, bad, "STUDIO", code=7)
        clean = self._commit(script, "# package")
        arm = "apps/macos/Tests/arms/q4.tsv"
        controls = self._commit(arm, "control")
        check(clean, controls, "STUDIO")
        check(bad, controls, "STUDIO")
        check(clean, controls, "--workspace", ref="integration/other")
        mixed = self._commit("README.md", "notes")
        check(clean, mixed, "--workspace")
        self._git("mv", arm, "outside.tsv")
        self._git("commit", "-q", "-m", "move control out")
        check(mixed, self._git("rev-parse", "HEAD"), "--workspace")

    def test_rename_reports_the_relevant_source_and_destination(self) -> None:
        base = self._commit("crates/embed/src/moved.rs", "code\n")
        (self.repo / "docs").mkdir()
        self._git("mv", "crates/embed/src/moved.rs", "docs/moved.md")
        self._git("commit", "-q", "-m", "move code into docs")
        head = self._git("rev-parse", "HEAD")

        result = self._run("merge_group", base, head)
        self.assertEqual(
            result.stdout.splitlines(),
            ["crates/embed/src/moved.rs", "docs/moved.md"],
        )

    def test_unicode_path_remains_classifiable(self) -> None:
        base = self._commit("README.md", "base\n")
        head = self._commit("crates/inference/src/café.rs", "code\n")

        result = self._run("merge_group", base, head)
        self.assertEqual(result.stdout.splitlines(), ["crates/inference/src/café.rs"])

    def test_control_character_path_fails_closed(self) -> None:
        base = self._commit("README.md", "base\n")
        head = self._commit("crates/inference/src/line\nbreak.rs", "code\n")

        result = self._run("merge_group", base, head, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires Git quoting", result.stderr)

    def test_first_push_reports_root_commit_files(self) -> None:
        head = self._commit("Cargo.toml", "[workspace]\n")

        result = self._run("push", _ZERO_SHA, head)
        self.assertEqual(result.stdout.splitlines(), ["Cargo.toml"])

    def test_first_push_with_history_reports_the_entire_tree(self) -> None:
        self._commit("crates/inference/src/change.rs", "code\n")
        head = self._commit("docs/followup.md", "docs\n")

        result = self._run("push", _ZERO_SHA, head)
        self.assertEqual(
            result.stdout.splitlines(),
            ["crates/inference/src/change.rs", "docs/followup.md"],
        )

    def test_checkout_head_mismatch_fails_closed(self) -> None:
        base = self._commit("README.md", "base\n")
        expected_head = self._commit("docs/change.md", "change\n")
        self._git("checkout", "-q", base)

        result = self._run("merge_group", base, expected_head, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not match event head", result.stderr)

    def test_unavailable_base_is_a_named_range_resolution_failure(self) -> None:
        head = self._commit("README.md", "base\n")

        result = self._run("pull_request", _ZERO_SHA, head, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn(
            f"event base {_ZERO_SHA} is not available as a commit",
            result.stderr,
        )

    def test_degenerate_equal_commit_range_fails_with_named_error(self) -> None:
        head = self._commit("README.md", "base\n")

        for base in (head, head[:12], head.upper()):
            with self.subTest(base=base):
                result = self._run("pull_request", base, head, check=False)

                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertEqual(
                    result.stderr,
                    f"event base {base} and event head {head} resolve to the "
                    "same commit; refusing degenerate range\n",
                )

    def test_distinct_commit_empty_range_succeeds_without_changed_paths(
        self,
    ) -> None:
        base = self._commit("README.md", "base\n")
        self._git("commit", "--allow-empty", "-q", "-m", "empty change")
        head = self._git("rev-parse", "HEAD")

        result = self._run("pull_request", base, head, check=False)
        self.assertNotEqual(base, head)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.strip(), "")
        self.assertEqual(result.stderr, "")

    def test_non_ancestor_base_fails_closed(self) -> None:
        base = self._commit("README.md", "base\n")
        self._git("checkout", "-q", "--orphan", "other")
        head = self._commit("other.txt", "unrelated\n")

        result = self._run("merge_group", base, head, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("is not an ancestor", result.stderr)

    def test_non_hexadecimal_revision_fails_before_git_parsing(self) -> None:
        head = self._commit("README.md", "base\n")

        result = self._run("merge_group", "HEAD^{tree}", head, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn("must be hexadecimal commit IDs", result.stderr)

    def test_schedule_requires_explicit_workflow_policy(self) -> None:
        head = self._commit("README.md", "base\n")

        result = self._run("schedule", head, head, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn("unsupported change-detection event", result.stderr)
