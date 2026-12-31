"""Tests for the fail-closed CI changed-file range selector."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import yaml

if __package__:
    from .ci_yaml import _parse_workflow, _require_mapping
else:
    from ci_yaml import _parse_workflow, _require_mapping


_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ci-changed-files.sh"
_ROOT = _SCRIPT.parent.parent
_ZERO_SHA = "0" * 40
_GIT = ("git", "-c", "core.hooksPath=/dev/null")
_REQUIRED_WORKFLOWS = (
    ".github/workflows/app-binaries.yml",
    ".github/workflows/cargo-audit.yml",
    ".github/workflows/ci.yml",
    ".github/workflows/e2e-parity.yml",
)
_E2E_PARITY_WORKFLOW = _ROOT / ".github/workflows/e2e-parity.yml"
_CI_WORKFLOW = _ROOT / ".github/workflows/ci.yml"
_CARGO_AUDIT_WORKFLOW = _ROOT / ".github/workflows/cargo-audit.yml"
_APP_BINARIES_WORKFLOW = _ROOT / ".github/workflows/app-binaries.yml"
_DETECTOR_EVENTS = ("pull_request", "merge_group")
_FILTER_SHELL_COMMAND = (
    "/usr/bin/env",
    "-u",
    "BASH_ENV",
    "-u",
    "ENV",
    "PATH=/usr/bin:/bin",
    "/bin/bash",
    "--noprofile",
    "--norc",
    "-e",
    "-u",
    "-o",
    "pipefail",
)
_TRUSTED_FILTER_SHELL = " ".join((*_FILTER_SHELL_COMMAND, "{0}"))
_DETECTOR_LOAD = re.compile(
    r"^if /usr/bin/env -i PATH=/usr/bin:/bin /usr/bin/git "
    r"--no-replace-objects(?: -c core\.quotePath=false)? show "
    r'"\$\{CI_BASE_SHA\}:scripts/ci-changed-files\.sh" '
    r'> "\$TRUSTED_DETECTOR"; then$',
    re.MULTILINE,
)
_TRUSTED_DETECTOR_EXECUTION = (
    "/usr/bin/env -i PATH=/usr/bin:/bin "
    'GITHUB_EVENT_NAME="$GITHUB_EVENT_NAME" '
    'CI_BASE_SHA="$CI_BASE_SHA" CI_HEAD_SHA="$CI_HEAD_SHA" '
    '/bin/sh "$TRUSTED_DETECTOR"'
)
_BASE_FORMAT_BLOCK = (
    'if [[ ! "$CI_BASE_SHA" =~ ^[0-9a-fA-F]{40}$ ]]; then',
    'echo "::error::base revision must be a nonempty '
    '40-character hexadecimal commit ID" >&2',
    "exit 2",
    "fi",
)
_PR_CHECKOUT_DEPTH = "${{ github.event_name == 'pull_request' && 3 || 0 }}"
_EXTEND_STALE_BASE = (
    'if [[ "$GITHUB_EVENT_NAME" == pull_request && -s .git/shallow ]] && ! /usr/bin/git --no-replace-objects merge-base --is-ancestor "$CI_BASE_SHA" HEAD 2>/dev/null; then',
    '[[ "$CI_HEAD_SHA" =~ ^[0-9a-fA-F]{40}$ ]]',
    '/usr/bin/git --no-replace-objects fetch --no-tags --no-recurse-submodules --unshallow origin "$CI_HEAD_SHA"',
    'fi',
)
_TEMPORARY_FILE_BLOCK = (
    "TRUSTED_DETECTOR=$(mktemp)",
    "CHANGED_FILE=$(mktemp)",
    '''trap 'rm -f "$TRUSTED_DETECTOR" "$CHANGED_FILE"' EXIT''',
)
_EXPECTED_FILTER_PROLOGUES = {
    ".github/workflows/ci.yml": (
        "set -euo pipefail",
        *_BASE_FORMAT_BLOCK,
        f'if [ "$CI_BASE_SHA" = "{_ZERO_SHA}" ]; then',
        'echo "code=true" >> "$GITHUB_OUTPUT"',
        'echo "harness=true" >> "$GITHUB_OUTPUT"',
        'echo "→ all-zero base revision: full matrix REQUIRED"',
        "exit 0",
        "fi",
        *_EXTEND_STALE_BASE,
        *_TEMPORARY_FILE_BLOCK,
    ),
    ".github/workflows/cargo-audit.yml": (
        "set -euo pipefail",
        'if [ "$GITHUB_EVENT_NAME" = "schedule" ] || '
        '[ "$GITHUB_EVENT_NAME" = "workflow_dispatch" ]; then',
        'echo "deps=true" >> "$GITHUB_OUTPUT"',
        'echo "→ non-diff trigger ($GITHUB_EVENT_NAME): audit REQUIRED"',
        "exit 0",
        "fi",
        *_BASE_FORMAT_BLOCK,
        f'if [ "$CI_BASE_SHA" = "{_ZERO_SHA}" ]; then',
        'echo "deps=true" >> "$GITHUB_OUTPUT"',
        'echo "→ all-zero base revision: audit REQUIRED"',
        "exit 0",
        "fi",
        *_EXTEND_STALE_BASE,
        *_TEMPORARY_FILE_BLOCK,
    ),
    ".github/workflows/app-binaries.yml": (
        "set -euo pipefail",
        'if [ "$GITHUB_EVENT_NAME" = "workflow_dispatch" ]; then',
        'echo "bins=true" >> "$GITHUB_OUTPUT"',
        'echo "swift=true" >> "$GITHUB_OUTPUT"',
        'echo "→ manual dispatch: app-binary and Swift builds REQUIRED"',
        "exit 0",
        "fi",
        *_BASE_FORMAT_BLOCK,
        f'if [ "$CI_BASE_SHA" = "{_ZERO_SHA}" ]; then',
        'echo "bins=true" >> "$GITHUB_OUTPUT"',
        'echo "swift=true" >> "$GITHUB_OUTPUT"',
        'echo "→ all-zero base revision: app-binary and Swift builds REQUIRED"',
        "exit 0",
        "fi",
        *_EXTEND_STALE_BASE,
        *_TEMPORARY_FILE_BLOCK,
    ),
    ".github/workflows/e2e-parity.yml": (
        "set -euo pipefail",
        'if [ "$GITHUB_EVENT_NAME" = "workflow_dispatch" ] || '
        '[ "$GITHUB_EVENT_NAME" = "schedule" ]; then',
        'echo "engine=true" >> "$GITHUB_OUTPUT"',
        'echo "tune=true" >> "$GITHUB_OUTPUT"',
        'echo "model_parity=true" >> "$GITHUB_OUTPUT"',
        'echo "→ $GITHUB_EVENT_NAME trigger: full parity suite REQUIRED"',
        "exit 0",
        "fi",
        *_BASE_FORMAT_BLOCK,
        f'if [ "$CI_BASE_SHA" = "{_ZERO_SHA}" ]; then',
        'echo "engine=true" >> "$GITHUB_OUTPUT"',
        'echo "tune=true" >> "$GITHUB_OUTPUT"',
        'echo "model_parity=true" >> "$GITHUB_OUTPUT"',
        'echo "→ all-zero base revision: full parity suite REQUIRED"',
        "exit 0",
        "fi",
        *_TEMPORARY_FILE_BLOCK,
    ),
}
_EXPECTED_WORKFLOW_ENV_KEYS = {
    ".github/workflows/ci.yml": ("CARGO_TERM_COLOR", "LATTICE_REQUIRE_FIXTURES"),
    ".github/workflows/cargo-audit.yml": ("CARGO_TERM_COLOR",),
    ".github/workflows/app-binaries.yml": (
        "CARGO_TERM_COLOR",
        "CARGO_INCREMENTAL",
    ),
    ".github/workflows/e2e-parity.yml": (
        "CARGO_TERM_COLOR",
        "CARGO_INCREMENTAL",
    ),
}
_EXPECTED_FILTER_ENVIRONMENT = (
    (
        "CI_BASE_SHA",
        "${{ github.event.pull_request.base.sha || "
        "github.event.merge_group.base_sha || github.event.before }}",
    ),
    (
        "CI_HEAD_SHA",
        "${{ github.event.merge_group.head_sha || github.sha }}",
    ),
)
_CHECKOUT_ACTION = (
    "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1"
)
_EXPECTED_CHANGE_JOB_KEYS = frozenset(("name", "runs-on", "outputs", "steps"))
_EXPECTED_CHANGE_JOB_NAMES = {
    ".github/workflows/ci.yml": "detect-code-changes",
    ".github/workflows/cargo-audit.yml": "detect-dependency-changes",
    ".github/workflows/app-binaries.yml": "detect-app-bin-changes",
    ".github/workflows/e2e-parity.yml": "detect-engine-changes",
}
_EXPECTED_SELECTOR_OUTPUTS = {
    ".github/workflows/ci.yml": ("code", "harness"),
    ".github/workflows/cargo-audit.yml": ("deps",),
    ".github/workflows/app-binaries.yml": ("bins", "swift"),
    ".github/workflows/e2e-parity.yml": ("engine", "tune", "model_parity"),
}


def _parsed_workflow_job(
    document: dict[str, object],
    job_id: str,
    workflow: str,
) -> dict[str, object]:
    jobs = _require_mapping(document.get("jobs"), f"{workflow} jobs")
    if job_id not in jobs:
        raise AssertionError(f"workflow job {job_id!r} is missing")
    return _require_mapping(jobs[job_id], f"{workflow} job {job_id!r}")


def _parsed_workflow_step_by_id(
    job: dict[str, object],
    step_id: str,
    workflow: str,
) -> tuple[int, dict[str, object]]:
    steps = job.get("steps")
    if not isinstance(steps, list):
        raise AssertionError(f"{workflow} job steps must be a sequence")
    matches = []
    for index, value in enumerate(steps):
        step = _require_mapping(value, f"{workflow} step {index + 1}")
        if step.get("id") == step_id:
            matches.append((index, step))
    if len(matches) != 1:
        raise AssertionError(
            f"workflow step id {step_id!r} must appear exactly once, "
            f"found {len(matches)}"
        )
    return matches[0]


def _workflow_job(contents: str, job_id: str) -> str:
    start_match = re.search(rf"^  {re.escape(job_id)}:\n", contents, re.MULTILINE)
    if start_match is None:
        raise AssertionError(f"workflow job {job_id!r} is missing")
    next_match = re.search(
        r"^  [a-z0-9][a-z0-9-]*:\n",
        contents[start_match.end() :],
        re.MULTILINE,
    )
    end = (
        len(contents)
        if next_match is None
        else start_match.end() + next_match.start()
    )
    return contents[start_match.start() : end]


def _workflow_step(job: str, step_name: str, *, by: str = "name") -> str:
    marker = f"      - {by}: {step_name}\n"
    start = job.find(marker)
    if start < 0:
        kind = " id" if by == "id" else ""
        raise AssertionError(f"workflow step{kind} {step_name!r} is missing")
    body_start = start + len(marker)
    next_match = re.search(
        r"^(?:      -(?: .*)?| {0,4}\S.*)$",
        job[body_start:],
        re.MULTILINE,
    )
    end = len(job) if next_match is None else body_start + next_match.start()
    return job[start:end]


def _workflow_step_by_id(job: str, step_id: str) -> str:
    return _workflow_step(job, step_id, by="id")


def _workflow_run_script_from_contents(
    contents: str,
    job_id: str,
    step_id: str,
    workflow: str = "workflow",
) -> str:
    document = _parse_workflow(contents, workflow)
    job = _parsed_workflow_job(document, job_id, workflow)
    _, step = _parsed_workflow_step_by_id(job, step_id, workflow)
    script = step.get("run")
    if not isinstance(script, str):
        raise AssertionError(f"workflow step id {step_id!r} has no run script")
    return script


def _workflow_run_script(workflow: Path, job_id: str, step_id: str) -> str:
    contents = workflow.read_text(encoding="utf-8")
    return _workflow_run_script_from_contents(contents, job_id, step_id, workflow.name)


def _workflow_contract_key(workflow: str) -> str:
    matches = tuple(
        path
        for path in _REQUIRED_WORKFLOWS
        if workflow == path or workflow == Path(path).name
    )
    if len(matches) != 1:
        raise AssertionError(f"no unique filter contract for {workflow!r}")
    return matches[0]


def _assert_filter_execution_envelope(contents: str, workflow: str) -> str:
    contract_key = _workflow_contract_key(workflow)
    document = _parse_workflow(contents, workflow)
    if "defaults" in document:
        raise AssertionError(f"{workflow} has workflow defaults reaching filter step")

    workflow_environment = _require_mapping(
        document.get("env"),
        f"{workflow} workflow environment",
    )
    workflow_environment_keys = frozenset(workflow_environment)
    expected_workflow_environment_keys = frozenset(
        _EXPECTED_WORKFLOW_ENV_KEYS[contract_key]
    )
    if workflow_environment_keys != expected_workflow_environment_keys:
        raise AssertionError(
            f"{workflow} workflow environment keys must be exactly "
            f"{_EXPECTED_WORKFLOW_ENV_KEYS[contract_key]!r}, found "
            f"{tuple(workflow_environment)!r}"
        )

    job = _parsed_workflow_job(document, "changes", workflow)
    job_keys = frozenset(job)
    if job_keys != _EXPECTED_CHANGE_JOB_KEYS:
        raise AssertionError(
            f"{workflow} changes job schema must contain exactly "
            f"{tuple(sorted(_EXPECTED_CHANGE_JOB_KEYS))!r}, found "
            f"{tuple(sorted(job_keys))!r}"
        )
    if job.get("name") != _EXPECTED_CHANGE_JOB_NAMES[contract_key]:
        raise AssertionError(
            f"{workflow} changes job name must be "
            f"{_EXPECTED_CHANGE_JOB_NAMES[contract_key]!r}"
        )
    if job.get("runs-on") != "ubuntu-latest":
        raise AssertionError(
            f"{workflow} changes job runs-on must be 'ubuntu-latest'"
        )

    outputs = _require_mapping(job.get("outputs"), f"{workflow} changes outputs")
    expected_outputs = {
        key: "${{ steps.filter.outputs." + key + " }}" for key in _EXPECTED_SELECTOR_OUTPUTS[contract_key]
    }
    if contract_key == ".github/workflows/ci.yml":
        expected_outputs.update(
            oslist="${{ steps.oslist.outputs.oslist }}", featureoslist="${{ steps.oslist.outputs.featureoslist }}"
        )
    if outputs != expected_outputs:
        raise AssertionError(
            f"{workflow} changes job output mappings must be exactly "
            f"{expected_outputs!r}, found {outputs!r}"
        )

    steps = job.get("steps")
    if not isinstance(steps, list):
        raise AssertionError(f"{workflow} changes job steps must be a sequence")
    filter_index, step = _parsed_workflow_step_by_id(job, "filter", workflow)
    if filter_index != 1:
        raise AssertionError(
            f"{workflow} filter step must immediately follow checkout"
        )
    checkout = _require_mapping(steps[0], f"{workflow} checkout step")
    expected_checkout = {
        "uses": _CHECKOUT_ACTION,
        "with": {"fetch-depth": 0 if contract_key == ".github/workflows/e2e-parity.yml" else _PR_CHECKOUT_DEPTH},
    }
    if contract_key == ".github/workflows/app-binaries.yml":
        expected_checkout["timeout-minutes"] = "${{ github.event_name == 'pull_request' && 5 || 360 }}"
    if checkout != expected_checkout:
        raise AssertionError(
            f"{workflow} changes job must start with the canonical checkout step"
        )

    metadata_keys = frozenset(step)
    expected_metadata_keys = frozenset(("id", "env", "shell", "run"))
    if metadata_keys != expected_metadata_keys:
        raise AssertionError(
            f"{workflow} filter step metadata keys must be exactly "
            f"{tuple(sorted(expected_metadata_keys))!r}, found "
            f"{tuple(sorted(metadata_keys))!r}"
        )

    step_environment = _require_mapping(
        step.get("env"),
        f"{workflow} filter environment",
    )
    expected_filter_environment = dict(_EXPECTED_FILTER_ENVIRONMENT)
    if Path(contract_key).name in ("app-binaries.yml", "e2e-parity.yml"):
        expected_filter_environment["CI_DRAFT"] = "${{ github.event.pull_request.draft }}"
    if step_environment != expected_filter_environment:
        raise AssertionError(
            f"{workflow} filter environment must be exactly "
            f"{expected_filter_environment!r}, found {step_environment!r}"
        )

    if step.get("shell") != _TRUSTED_FILTER_SHELL:
        raise AssertionError(
            f"{workflow} filter shell command must be {_TRUSTED_FILTER_SHELL!r}"
        )
    script = step.get("run")
    if not isinstance(script, str):
        raise AssertionError(f"{workflow} filter step must have a run script")
    return script


def _assert_safe_filter_prologue(script: str, workflow: str) -> tuple[str, ...]:
    """Require the declared ordered grammar before a top-level detector load."""
    detector_load = _DETECTOR_LOAD.search(script)
    if detector_load is None:
        raise AssertionError(
            f"{workflow} does not load the base detector with the trusted "
            "/usr/bin/env and /usr/bin/git form; use the declared load shape"
        )
    prefix = script[: detector_load.start()]
    statements = []
    conditional_depth = 0
    for raw_line in prefix.splitlines():
        statement = raw_line.strip()
        if not statement or statement.startswith("#"):
            continue
        statements.append(statement)
        if statement.startswith("if ") and statement.endswith("; then"):
            conditional_depth += 1
        elif statement == "fi":
            if conditional_depth == 0:
                raise AssertionError(
                    f"{workflow} has an unbalanced conditional terminator "
                    "before detector loading"
                )
            conditional_depth -= 1

    if conditional_depth != 0:
        raise AssertionError(
            f"{workflow} must load the base detector at top level; "
            f"conditional nesting depth is {conditional_depth}"
        )

    contract_key = _workflow_contract_key(workflow)
    expected = _EXPECTED_FILTER_PROLOGUES[contract_key]
    actual = tuple(statements)
    if actual != expected:
        mismatch = next(
            (
                index
                for index in range(max(len(actual), len(expected)))
                if index >= len(actual)
                or index >= len(expected)
                or actual[index] != expected[index]
            ),
            0,
        )
        found = "<missing>" if mismatch >= len(actual) else repr(actual[mismatch])
        required = (
            "<end>" if mismatch >= len(expected) else repr(expected[mismatch])
        )
        raise AssertionError(
            f"{workflow} violates the ordered grammar before detector loading "
            f"at statement {mismatch + 1}: expected {required}, found {found}"
        )

    detector_line = detector_load.group(0)
    if detector_line.startswith((" ", "\t")):
        raise AssertionError(
            f"{workflow} must load the base detector at top level without "
            "indentation"
        )
    return actual


def _assert_trusted_detector_execution(script: str, workflow: str) -> None:
    detector_loads = tuple(_DETECTOR_LOAD.finditer(script))
    if len(detector_loads) != 1:
        raise AssertionError(
            f"{workflow} must load the trusted detector exactly once"
        )
    trusted_execution = (
        f'if {_TRUSTED_DETECTOR_EXECUTION} > "$CHANGED_FILE"; then'
    )
    lines = script.splitlines()
    if lines.count(trusted_execution) != 1:
        raise AssertionError(
            f"{workflow} must execute the trusted detector once with a clean "
            "environment and absolute shell"
        )

    detector_load = detector_loads[0].group(0)
    expected = (
        detector_load,
        "  :",
        "else",
        "  DETECTOR_STATUS=$?",
        '  echo "::error::unable to load change detector from base revision '
        '(status $DETECTOR_STATUS)" >&2',
        '  exit "$DETECTOR_STATUS"',
        "fi",
        trusted_execution,
        "  :",
        "else",
        "  DETECTOR_STATUS=$?",
        '  echo "::error::change detector failed with status '
        '$DETECTOR_STATUS" >&2',
        '  exit "$DETECTOR_STATUS"',
        "fi",
        'CHANGED=$(<"$CHANGED_FILE")',
    )
    start = lines.index(detector_load)
    actual = tuple(lines[start : start + len(expected)])
    if actual != expected:
        mismatch = next(
            (
                index
                for index in range(max(len(actual), len(expected)))
                if index >= len(actual)
                or index >= len(expected)
                or actual[index] != expected[index]
            ),
            0,
        )
        found = "<missing>" if mismatch >= len(actual) else repr(actual[mismatch])
        required = (
            "<end>" if mismatch >= len(expected) else repr(expected[mismatch])
        )
        raise AssertionError(
            f"{workflow} violates ordered detector execution at line "
            f"{mismatch + 1}: expected {required}, found {found}"
        )

    contract_key = _workflow_contract_key(workflow)
    classification_lines = lines[start + len(expected) :]
    if any(
        line.lstrip().startswith("#") and line.rstrip().endswith("\\")
        for line in classification_lines
    ):
        raise AssertionError(
            f"{workflow} violates ordered selector classification with a "
            "continued comment"
        )
    classification = tuple(
        line.strip()
        for line in classification_lines
        if line.strip() and not line.lstrip().startswith("#")
    )
    selector_writes = tuple(
        f'echo "{selector}={value}" >> "$GITHUB_OUTPUT"'
        for selector in _EXPECTED_SELECTOR_OUTPUTS[contract_key]
        for value in ("true", "false")
    )
    for statement in classification:
        if re.search(
            r"(?:^|[\s;&|()])(?:exit|return|exec)(?=$|[\s;&|()])",
            statement,
        ):
            raise AssertionError(
                f"{workflow} violates ordered selector classification with "
                f"an early terminating statement: {statement!r}"
            )
        if "GITHUB_OUTPUT" in statement and statement not in selector_writes:
            raise AssertionError(
                f"{workflow} violates ordered selector classification with "
                f"an unrecognized output statement: {statement!r}"
            )
    for write in selector_writes:
        if classification.count(write) != 1:
            raise AssertionError(
                f"{workflow} selector classification must write {write!r} "
                "exactly once after trusted detector execution"
            )


def _assert_safe_filter_workflow(contents: str, workflow: str) -> None:
    script = _assert_filter_execution_envelope(contents, workflow)
    _assert_safe_filter_prologue(script, workflow)
    _assert_trusted_detector_execution(script, workflow)


def _run_required_gate(
    workflow: Path,
    gate_id: str,
    selector_values: dict[str, str],
    result_values: dict[str, str] | None = None,
    *,
    event_name: str = "pull_request",
    draft: str = "false",
) -> subprocess.CompletedProcess[str]:
    contents = workflow.read_text(encoding="utf-8")
    step = _workflow_step(_workflow_job(contents, gate_id), "Resolve gate")
    marker = "        run: |\n"
    if marker not in step:
        raise AssertionError(f"workflow gate {gate_id!r} has no run script")
    script = textwrap.dedent(step.split(marker, maxsplit=1)[1])

    def expression_value(match: re.Match[str]) -> str:
        expression = match.group(1).strip()
        selector_prefix = "needs.changes.outputs."
        if expression == "needs.changes.result":
            return (result_values or {}).get("changes", "success")
        if expression.startswith(selector_prefix):
            return selector_values.get(expression.removeprefix(selector_prefix), "")
        if expression in ("needs.parity.outputs.cpu", "needs.parity.outputs.metal"):
            return (result_values or {}).get(expression.rsplit(".", 1)[1], "success")
        if expression.startswith("needs.") and expression.endswith(".result"):
            job = expression.removeprefix("needs.").removesuffix(".result")
            return (result_values or {}).get(job, "success")
        if expression == "github.event.pull_request.draft":
            return draft
        if expression == "github.event_name":
            return event_name
        raise AssertionError(f"unhandled gate expression: {expression}")

    script = re.sub(r"\$\{\{\s*([^}]+?)\s*\}\}", expression_value, script)
    return subprocess.run(
        [
            "/bin/bash",
            "--noprofile",
            "--norc",
            "-e",
            "-u",
            "-o",
            "pipefail",
            "-c",
            script,
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def _require_tests_collected(test_suite: unittest.TestSuite) -> None:
    if test_suite.countTestCases() == 0:
        raise SystemExit("ERROR: no tests collected")


class _FailOnEmptyTestProgram(unittest.TestProgram):
    def runTests(self) -> None:
        _require_tests_collected(self.test)
        super().runTests()


def _engine_change_pattern(contents: str) -> re.Pattern[str]:
    script = _workflow_run_script_from_contents(
        contents,
        "changes",
        "filter",
        _E2E_PARITY_WORKFLOW.name,
    )
    match = re.search(
        r"""if\ grep\ -E\ '([^']+)'\ <<<"\$CHANGED"\ >/dev/null;\ then
            \s+echo\ "engine=true" """,
        script,
        re.VERBOSE,
    )
    if match is None:
        raise AssertionError("changes job engine classifier is missing")
    return re.compile(match.group(1))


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
        self,
        event: str,
        base_sha: str,
        head_sha: str,
        *,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env.update(
            GITHUB_EVENT_NAME=event,
            CI_BASE_SHA=base_sha,
            CI_HEAD_SHA=head_sha,
        )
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

    def test_dev_consumers_stop_after_one_edge(self) -> None:
        graph = {
            "encoder": [],
            "bert": [("encoder", "dev")],
            "build": [("bert", "dev"), ("bert", "build")],
            "app": [("build", None)],
            "example": [("app", "dev")],
            "other": [("example", None)],
            "lattice-inference": [],
        }
        packages = [
            dict(name=name, id=name, manifest_path=f"crates/{name}/Cargo.toml", features={}, targets=[],
                 dependencies=[dict(name=dep, path=dep, kind=kind) for dep, kind in edges])
            for name, edges in graph.items()
        ]
        meta = dict(workspace_root=".", workspace_members=list(graph), packages=packages)
        (self.repo / "metadata.json").write_text(json.dumps(meta))
        cargo = self.repo / "cargo"
        cargo.write_text("#!/bin/sh\ncat metadata.json\n")
        cargo.chmod(0o755)

        def select(*args):
            result = subprocess.run(
                [sys.executable, _ROOT / "scripts/affected_packages.py", *args],
                cwd=self.repo, capture_output=True, text=True, check=True,
                env={**os.environ, "PATH": f"{self.repo}:{os.environ['PATH']}"},
            )
            return result.stdout.strip()

        base = self._commit("README.md", "base")
        encoder = self._commit("crates/encoder/src/lib.rs", "encoder")
        self.assertEqual(select(base, encoder), "-p bert -p encoder")
        both = self._commit("crates/bert/src/lib.rs", "bert")
        self.assertEqual(select(base, both), "-p app -p bert -p build -p encoder -p example")
        gate = self._commit("scripts/affected_packages.py", "code")
        self.assertEqual(select(both, gate), "--workspace")
        self.assertEqual(select(base, gate), "--workspace")
        self._git("mv", "crates/bert/src/lib.rs", "crates/encoder/src/moved.rs")
        moved = self._commit("README.md", "move")
        self.assertEqual(select(gate, moved), select(base, both))
        self._commit("crates/inference/tests/legacy_generate_removed.rs", "scan tracked files")
        self.assertEqual(select("--contract-tests"), "--test legacy_generate_removed")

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
            "scripts/nested/draw-pages.swift",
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

        before = self._git("rev-parse", "HEAD")
        pages = self._commit("apps/macos/scripts/draw-pages.swift", "draw")
        check(before, pages, "STUDIO")
        check(pages, before, "STUDIO")
        check(before, pages, "--workspace", ref="main")
        check(before, pages, "--workspace", event="push")
        self._commit("apps/macos/scripts/draw-pages.sh", "# render")
        check(before, self._commit(source, "screen"), "STUDIO")
        check(before, self._commit("crates/serve/src/lib.rs", "update"), "--workspace")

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

        self.assertEqual(
            result.stdout.splitlines(), ["crates/inference/src/café.rs"]
        )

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


class SwiftLineRemovalControlsTests(unittest.TestCase):
    path = "Feature File.swift"
    name = "GateTests/testFlag"
    source = "let a = 0  // €\n    value = 12121\nlet b = 2"
    assertion = "Feature.swift:2: error: -[LatticeStudioTests.GateTests testFlag] : XCTAssertEqual failed: (0) != (1)"

    def check(self, scenario, rows, ok=False, *, suite=False, extra=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / self.path
            source.write_text(self.source)
            original = hashlib.sha256(source.read_bytes()).digest()
            (root / "base").write_bytes(source.read_bytes())
            (root / "control.tsv").write_text("# controls\n\n" + "\n".join(rows or []))
            files = ["control.tsv"] if rows is not None else []
            if extra is not None:
                files.append("second file.tsv")
                (root / files[-1]).write_text(extra)
            if suite:
                files.insert(0, "--release-suite")
            proof = root / "proof"
            proof.touch()
            swift = root / "swift"
            swift.write_text(textwrap.dedent("""\
                #!/bin/bash
                set -eu
                kind=$1
                shift
                if [[ "$kind:$1" == test:list ]]; then
                    kind=list
                    shift
                fi
                [[ "$*" != *--skip-build* ]] || exit 84
                [[ "$*" == "-c release --package-path apps/macos --disable-automatic-resolution"* ]] || exit 80
                state=edited
                if cmp -s base "Feature File.swift"; then state=base; fi
                echo "$state $kind" >> calls
                if [[ "$kind" == build || "$kind" == list ]]; then
                    [[ "$scenario" != "$state-build" ]] || exit 2
                    if [[ "$state:$scenario" == edited:interrupt ]]; then kill -TERM "$PPID"; fi
                    exit 0
                fi
                [[ "$kind" == test ]] || exit 81
                if [[ "$state:$EXPECT_FULL" == base:True ]]; then
                    [[ "$*" != *--filter* ]] || exit 82
                else
                    [[ "$*" == *"--filter GateTests/testFlag"* ]] || exit 83
                fi
                pass="Test Case '-[LatticeStudioTests.GateTests testFlag]' passed (0.001 seconds)."
                if [[ "$state" == base ]]; then
                    [[ "$scenario" != missing ]] || exit 0
                    echo "$pass" >&2
                    if [[ "$scenario" == both ]]; then echo "${pass/testFlag/testFlagTwo}"; fi
                    [[ "$scenario" != base-test ]]
                    exit
                fi
                cat "Feature File.swift" >> edits
                case "$scenario" in
                    both)
                        if [[ "$*" == *testFlagTwo ]]; then echo "${assertion/testFlag/testFlagTwo}"; else echo "$assertion"; fi
                        ;;
                    survives) echo "$pass"; exit 0 ;;
                    different) echo "${assertion/testFlag/testOther}" ;;
                    crash) echo "unexpected signal" ;;
                    *) echo "$assertion" ;;
                esac
                exit 1
                """))
            swift.chmod(0o755)
            summary = root / "summary"
            summary.touch()
            result = subprocess.run(
                ["/bin/bash", _ROOT / "scripts/swift-line-removal-controls.sh", *files],
                cwd=root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=20,
                env={"PATH": f"{root}:/usr/bin:/bin", "scenario": scenario,
                     "assertion": self.assertion, "GITHUB_STEP_SUMMARY": str(summary),
                     "EXPECT_FULL": str(suite), "GITHUB_OUTPUT": str(proof)},
            )
            self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), original)
            self.assertEqual(result.returncode == 0, ok, result.stdout)
            expected = []
            if suite and (ok or scenario == "survives"):
                expected.append("baseline=passed")
                if ok and rows:
                    expected.append("controls=passed")
            self.assertEqual(proof.read_text().splitlines(), expected)
            for name in ("calls", "edits"):
                (root / name).touch()
            return result.stdout, (root / "calls").read_text(), (root / "edits").read_text(), summary.read_text()

    def arm(self, old="    value = 12121", new=""):
        return "\t".join((self.path, old, new, self.name))

    def test_requires_a_passing_baseline_for_every_test(self):
        for mode in ("base-build", "base-test", "missing", "partial"):
            with self.subTest(mode=mode):
                log, calls, _, _ = self.check(mode, [self.arm(), self.arm() + "Two"])
                self.assertIn("base build", calls)
                self.assertNotIn("edited", calls)
                self.assertNotIn("KILLED", log)
                if mode == "partial":
                    self.assertIn("baseline did not pass GateTests/testFlagTwo", log)

    def test_one_release_suite_precedes_all_edits(self):
        _, calls, _, _ = self.check("kill", None, ok=True, suite=True)
        self.assertEqual(calls.splitlines(), ["base build", "base test"])
        _, calls, _, _ = self.check("both", [self.arm()], ok=True, suite=True, extra=self.arm() + "Two")
        self.assertEqual(calls.splitlines(), ["base build", "base test"] + ["edited list", "edited test"] * 2)
        self.check("survives", [self.arm()], suite=True)

    def test_release_suite_refuses_incomplete_evidence_before_any_edit(self):
        for mode, extra in (("base-test", None), ("missing", None), ("partial", self.arm() + "Two"), ("kill", "")):
            with self.subTest(mode=mode):
                log, calls, _, _ = self.check(mode, [self.arm()], suite=True, extra=extra)
                self.assertNotIn("edited", calls)
                if mode == "partial":
                    self.assertIn("baseline did not pass GateTests/testFlagTwo", log)

    def test_rejects_stale_controls_and_counts_every_refusal(self):
        stale = [self.arm(old) for old in ("missing", "let", "121")]
        for extra in ([], [self.arm()]):
            log, calls, _, summary = self.check("stale", stale + extra)
            self.assertEqual(log.count(": REFUSED"), 3)
            self.assertIn(f"3 of {len(stale + extra)} arms refused", summary)
            self.assertEqual(calls.count("edited test"), len(extra))
            self.assertEqual(log.count(": KILLED"), len(extra))

    def test_only_a_matching_assertion_kills_the_control(self):
        for mode in ("survives", "different", "crash", "edited-build", "interrupt"):
            with self.subTest(mode=mode):
                log, calls, _, _ = self.check(mode, [self.arm()])
                self.assertIn("edited list", calls)
                self.assertNotIn("KILLED", log)
                if mode in ("edited-build", "interrupt"):
                    self.assertNotIn("edited test", calls)
                else:
                    self.assertIn(f"arm 1 {self.path} {self.name}: SURVIVED", log)

    def test_deletion_and_literal_replacement_quote_the_evidence_and_restore(self):
        new = 'value = "$0 & [x] $(echo ok)"'
        log, calls, edits, summary = self.check("kill", [self.arm(), self.arm("value = 12121", new)], ok=True)
        self.assertEqual(calls.count("edited test"), 2)
        self.assertNotIn("12121", edits)
        self.assertIn("    " + new, edits)
        self.assertEqual(log.count(self.assertion), 2)
        self.assertIn(f"{self.path}:2 value = 12121", log)
        for n in (1, 2):
            self.assertIn(f"arm {n} {self.path} {self.name}: KILLED", log)
        self.assertIn("0 of 2 arms refused", summary)

    def test_preserves_bytes_at_both_ends_without_a_final_newline(self):
        start, end = "let a", "b = 2"
        _, _, edits, _ = self.check("kill", [self.arm(start, "var a"), self.arm(end, "b = 3")], ok=True)
        self.assertEqual(edits, self.source.replace(start, "var a") + self.source.replace(end, "b = 3"))

    def test_invalid_input_never_counts_as_a_control(self):
        for rows in ([], ["bad"], [self.arm() + "\textra"], ["../" + self.arm()]):
            log, calls, _, _ = self.check("kill", rows)
            self.assertNotIn("KILLED", log)
            self.assertNotIn("edited", calls)


class MergeQueueWorkflowTests(unittest.TestCase):
    _PROTECTED = {
        "ci-gate", "parity-gate", "app-binaries-gate", "cargo-audit-gate",
        "cargo-deny", "typos", "actionlint",
    }

    def _check_protected_triggers(self, document: dict, path: str) -> set[str]:
        names = {
            job.get("name", job_id).strip().casefold()
            for job_id, job in document["jobs"].items()
        }
        protected = names & self._PROTECTED
        if protected:
            events = _require_mapping(document.get("on"), path)
            pr = _require_mapping(events.get("pull_request"), path)
            self.assertEqual(pr.get("branches"), ["main"], path)
            self.assertNotIn("branches-ignore", pr, path)
        return protected

    def test_protected_checks_only_run_on_pulls_into_main(self) -> None:
        found = set()
        for path in (_ROOT / ".github/workflows").iterdir():
            if path.suffix in (".yml", ".yaml"):
                document = _parse_workflow(path.read_text(encoding="utf-8"), path.name)
                found.update(self._check_protected_triggers(document, path.name))
        self.assertEqual(found, self._PROTECTED)

    def test_rejects_protected_check_on_an_integration_base(self) -> None:
        for selector in (
            "branches: ['integration/**']",
            "branches: ['**']",
            "branches: [main, 'integration/**']",
            "branches: [main], branches-ignore: [release]",
            "branches-ignore: [release]",
            "",
        ):
            workflow = (
                f"on: {{pull_request: {{{selector}}}}}\n"
                "jobs: {build: {name: ci-gate, runs-on: ubuntu-latest}}\n"
            )
            document = _parse_workflow(workflow, "fixture.yml")
            with self.subTest(selector=selector), self.assertRaises(AssertionError):
                self._check_protected_triggers(document, "fixture.yml")

    def test_integration_checks_cannot_satisfy_main_on_the_same_head(self) -> None:
        path = ".github/workflows/integration-ci.yml"
        document = _parse_workflow((_ROOT / path).read_text(encoding="utf-8"), path)
        self.assertEqual(set(document["on"]), {"pull_request"})
        self.assertEqual(document["on"]["pull_request"]["branches"], ["integration/**"])
        jobs = document["jobs"]
        self.assertEqual(set(jobs), {"linux", "swift", "summary"})
        for job_id, job in jobs.items():
            runner = "macos-latest" if job_id == "swift" else "ubuntu-latest"
            self.assertEqual(job["runs-on"], runner)
            name = job.get("name", job_id)
            self.assertNotIn("${{", name)
            for context in self._PROTECTED:
                self.assertNotIn(context, name.casefold())
        swift = jobs["swift"]
        self.assertEqual(swift["needs"], "linux")
        self.assertEqual(swift["if"], "needs.linux.outputs.swift == 'true'")
        self.assertEqual(swift["steps"][0]["with"]["fetch-depth"], 2)
        suite = next(step for step in swift["steps"] if step.get("id") == "suite")
        self.assertEqual(suite["env"]["ARMS"], "${{ needs.linux.outputs.arms }}")
        save = swift["steps"][-1]
        self.assertTrue(save["uses"].startswith("actions/cache/save@"))
        self.assertIn("needs.linux.outputs.arms == 'false'", save["if"])
        self.assertEqual(jobs["summary"]["needs"], ["linux", "swift"])
        self.assertEqual(jobs["summary"]["if"], "always()")
        step = jobs["summary"]["steps"][0]
        for key in ("baseline", "controls"):
            self.assertEqual(swift["outputs"][key], "${{ steps.suite.outputs." + key + " }}")
            self.assertEqual(step["env"][key.upper()], "${{ needs.swift.outputs." + key + " }}")
        passing = {"false:skipped::false:", "true:success:passed:false:", "true:success:passed:true:passed"}
        for state in (*passing, "true:skipped::true:passed", "true:failure:passed:true:passed",
                      "true:cancelled:passed:true:passed", "true:success::true:passed", "true:success:passed:true:",
                      "true:success::false:", "false:skipped::true:", "bad:skipped::false:", "true:success:passed:bad:",
                      "false:success::false:", "true:success:passed:false:passed"):
            with self.subTest(state=state):
                env = dict(zip(("SWIFT", "BUILD", "BASELINE", "ARMS", "CONTROLS"), state.split(":")))
                result = subprocess.run(
                    ["bash", "-e", "-c", step["run"]], capture_output=True,
                    env=dict(os.environ, RESULT="success", GITHUB_STEP_SUMMARY=os.devnull, **env),
                )
                self.assertEqual(result.returncode == 0, state in passing)

    def test_every_required_workflow_listens_for_merge_group_checks(self) -> None:
        trigger = (
            "  merge_group:\n"
            "    branches: [main]\n"
            "    types: [checks_requested]\n"
        )

        for relative_path in _REQUIRED_WORKFLOWS:
            with self.subTest(workflow=relative_path):
                contents = (_ROOT / relative_path).read_text(encoding="utf-8")
                self.assertIn(trigger, contents)


class ChangeDetectorWorkflowTests(_GitRepoTestCase):
    def test_studio_checks_follow_the_merge_diff(self):
        path = ".github/workflows/integration-ci.yml"
        contents = (_ROOT / path).read_text()
        select = _workflow_run_script_from_contents(contents, "linux", "studio", path)
        run = _workflow_run_script_from_contents(contents, "swift", "suite", path)
        output = self.repo / "output"
        env = dict(os.environ, GITHUB_OUTPUT=str(output), RUNNER_TEMP=str(self.repo))

        def check(expected):
            output.write_text("")
            result = subprocess.run(["bash", "-e", "-c", select], cwd=self.repo, env=env, capture_output=True)
            self.assertEqual(result.returncode == 0, expected is not None)
            self.assertEqual(output.read_text().splitlines(), expected or [])

        self._commit("first", "one")
        check(None)
        self._commit("second", "two")
        check(["swift=false", "arms=false"])
        self._commit("apps/macos/Package.swift", "manifest")
        check(["swift=true", "arms=false"])
        arms = ["apps/macos/Tests/arms/" + name for name in ("a file.tsv", "two\nlines.tsv")]
        ignored = ["apps/macos/Tests/arms/" + name for name in ("q4.csv", "nested/q4.tsv")]
        for path in ignored:
            with self.subTest(path=path):
                self._commit(path, "ignored")
                check(["swift=true", "arms=false"])
        for path in arms + ignored:
            target = self.repo / path
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_text("case")
        self._git("add", "--", *arms, *ignored)
        self._git("commit", "-q", "-m", "add controls")
        check(["swift=true", "arms=true"])
        runner = self.repo / "scripts/swift-line-removal-controls.sh"
        runner.parent.mkdir()
        runner.write_text("#!/bin/bash\nprintf '%s\\0' \"$@\" >> ran\nexit 9\n")
        runner.chmod(0o755)
        result = subprocess.run(["bash", "-e", "-c", run], cwd=self.repo, env=dict(env, ARMS="true"))
        self.assertEqual(result.returncode, 9)
        self.assertEqual((self.repo / "ran").read_text().split("\0"), ["--release-suite", *arms, ""])
        self._commit(arms[0], "edit")
        check(["swift=true", "arms=true"])
        self._git("rm", "-q", "--", *arms)
        self._git("commit", "-q", "-m", "remove controls")
        check(["swift=true", "arms=false"])
        result = subprocess.run(["bash", "-e", "-c", run], cwd=self.repo, env=dict(env, ARMS="true"))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((self.repo / "ran").read_text().split("\0"), ["--release-suite", *arms, ""])

    def _run_filter(
        self,
        workflow: Path,
        base_sha: str,
        head_sha: str,
        *,
        event: str,
        environment: dict[str, str] | None = None,
    ) -> tuple[subprocess.CompletedProcess[str], str]:
        output = self.repo / "github-output"
        output.unlink(missing_ok=True)
        env = os.environ.copy()
        env.update(
            GITHUB_EVENT_NAME=event,
            GITHUB_OUTPUT=str(output),
            CI_BASE_SHA=base_sha,
            CI_HEAD_SHA=head_sha,
        )
        if environment is not None:
            env.update(environment)
        filter_script = self.repo / "filter-step.sh"
        filter_script.write_text(
            _workflow_run_script(workflow, "changes", "filter"),
            encoding="utf-8",
        )
        result = subprocess.run(
            [*_FILTER_SHELL_COMMAND, str(filter_script)],
            cwd=self.repo,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        contents = output.read_text(encoding="utf-8") if output.exists() else ""
        return result, contents

    def test_shallow_pull_request_keeps_the_event_base(self) -> None:
        old = self._commit("scripts/ci-changed-files.sh", _SCRIPT.read_text())
        recent = self._commit("Cargo.toml", "new")
        self._git("checkout", "-qb", "docs")
        self._commit("docs/topic.md", "new")
        self._git("checkout", "-q", "main")
        self._commit("docs/main.md", "new")
        self._git("merge", "-q", "--no-ff", "docs", "-m", "merge")
        head = self._git("rev-parse", "HEAD")
        origin = self.repo.as_uri()
        for workflow, key in (
            (_CI_WORKFLOW, "code"), (_APP_BINARIES_WORKFLOW, "bins"), (_CARGO_AUDIT_WORKFLOW, "deps")
        ):
            with self.subTest(workflow=workflow.name), tempfile.TemporaryDirectory() as work:
                self.repo = Path(work)
                self._git("clone", "-q", "--depth=3", origin, ".")
                self._git("remote", "set-url", "origin", (self.repo / "absent").as_uri())
                result, output = self._run_filter(workflow, recent, head, event="pull_request")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"{key}=false", output.splitlines())
                self.assertEqual(self._git("rev-parse", "--is-shallow-repository"), "true")
                result, output = self._run_filter(workflow, old, head, event="pull_request")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(output, "")
                self._git("remote", "set-url", "origin", origin)
                result, output = self._run_filter(workflow, old, head, event="pull_request")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"{key}=true", output.splitlines())
                self.assertEqual(self._git("rev-parse", "HEAD"), head)

    def test_harness_inputs_do_not_expand_the_rust_matrix(self) -> None:
        base = self._commit("scripts/ci-changed-files.sh", _SCRIPT.read_text())
        runbook = "docs/e2e-parity-frozen-reference.md"
        for path, code, harness in (
            ("README.md", "false", "false"),
            ("docs/bench_results/context_scaling.tsv.bak", "false", "false"),
            ("Cargo.toml", "true", "false"),
            ("scripts/bench.py", "true", "true"),
            ("scripts/foo/README.md", "false", "true"),
            ("scripts-old/README.md", "false", "false"),
            (".gitignore", "false", "true"),
            ("docs/bench_results/context_scaling.tsv", "false", "true"),
            (runbook, "false", "true"),
        ):
            head = self._commit(path, "example\n")
            with self.subTest(path=path):
                result, output = self._run_filter(_CI_WORKFLOW, base, head, event="pull_request")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertCountEqual(output.splitlines(), [f"code={code}", f"harness={harness}"])
            base = head
        for source, dest in (("README.md", "docs/root.md"), (runbook, "docs/moved.md")):
            base = self._git("rev-parse", "HEAD")
            self._git("mv", source, dest)
            self._git("commit", "-qm", f"move {source}")
            result, output = self._run_filter(_CI_WORKFLOW, base, self._git("rev-parse", "HEAD"), event="merge_group")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertCountEqual(output.splitlines(), ["code=false", "harness=true"])
        head = self._commit("src/lib.rs", "mixed change")
        result, output = self._run_filter(_CI_WORKFLOW, base, head, event="push")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertCountEqual(output.splitlines(), ["code=true", "harness=true"])

    def _assert_base_detector_wins(
        self,
        workflow: Path,
        expected_outputs: tuple[str, ...],
    ) -> None:
        base = self._commit(
            "scripts/ci-changed-files.sh",
            _SCRIPT.read_text(encoding="utf-8"),
        )
        head = self._commit(
            "scripts/ci-changed-files.sh",
            "#!/bin/sh\nexit 0\n",
        )

        for event in _DETECTOR_EVENTS:
            with self.subTest(workflow=workflow.name, event=event):
                result, output = self._run_filter(
                    workflow,
                    base,
                    head,
                    event=event,
                )

                self.assertEqual(result.returncode, 0, result.stderr)
                for expected_output in expected_outputs:
                    self.assertIn(expected_output, output)

    def _assert_detector_failure_is_observed(self, workflow: Path) -> None:
        base = self._commit(
            "scripts/ci-changed-files.sh",
            "#!/bin/sh\nexit 23\n",
        )
        head = self._commit("README.md", "change\n")

        for event in _DETECTOR_EVENTS:
            with self.subTest(workflow=workflow.name, event=event):
                result, output = self._run_filter(
                    workflow,
                    base,
                    head,
                    event=event,
                )

                self.assertEqual(result.returncode, 23)
                self.assertEqual(output, "")
                self.assertIn(
                    "change detector failed with status 23",
                    result.stderr,
                )

    def _assert_replacement_ref_is_ignored(
        self,
        workflow: Path,
        expected_outputs: tuple[str, ...],
    ) -> None:
        base = self._commit(
            "scripts/ci-changed-files.sh",
            "#!/bin/sh\necho scripts/ci-changed-files.sh\n",
        )
        self._commit("README.md", "head\n")
        replacement = self._commit(
            "scripts/ci-changed-files.sh",
            "#!/bin/sh\nexit 29\n",
        )
        self._git("replace", base, replacement)

        for event in _DETECTOR_EVENTS:
            with self.subTest(workflow=workflow.name, event=event):
                result, output = self._run_filter(
                    workflow,
                    base,
                    replacement,
                    event=event,
                )

                self.assertEqual(result.returncode, 0, result.stderr)
                for expected_output in expected_outputs:
                    self.assertIn(expected_output, output)

    def _ci_filter_with_added_prologue(self, statement: str) -> str:
        script = _workflow_run_script(_CI_WORKFLOW, "changes", "filter")
        marker = "TRUSTED_DETECTOR=$(mktemp)"
        self.assertIn(marker, script)
        return script.replace(marker, f"{statement}\n{marker}", 1)

    def _ci_workflow_with_filter_step(self, step: str) -> str:
        contents = _CI_WORKFLOW.read_text(encoding="utf-8")
        job = _workflow_job(contents, "changes")
        current = _workflow_step_by_id(job, "filter")
        mutated_job = job.replace(current, step, 1)
        return contents.replace(job, mutated_job, 1)

    def _ci_filter_step(self) -> str:
        contents = _CI_WORKFLOW.read_text(encoding="utf-8")
        return _workflow_step_by_id(_workflow_job(contents, "changes"), "filter")

    def test_ci_runs_the_base_detector_and_classifies_its_change(self) -> None:
        self._assert_base_detector_wins(_CI_WORKFLOW, ("code=true",))

    def test_ci_observes_detector_failure_status(self) -> None:
        self._assert_detector_failure_is_observed(_CI_WORKFLOW)

    def test_cargo_audit_runs_the_base_detector_and_classifies_its_change(
        self,
    ) -> None:
        self._assert_base_detector_wins(_CARGO_AUDIT_WORKFLOW, ("deps=true",))

    def test_cargo_audit_observes_detector_failure_status(self) -> None:
        self._assert_detector_failure_is_observed(_CARGO_AUDIT_WORKFLOW)

    def test_app_binaries_runs_the_base_detector_and_classifies_its_change(
        self,
    ) -> None:
        self._assert_base_detector_wins(
            _APP_BINARIES_WORKFLOW,
            ("bins=true", "swift=true"),
        )

    def test_app_binaries_observes_detector_failure_status(self) -> None:
        self._assert_detector_failure_is_observed(_APP_BINARIES_WORKFLOW)

    def test_parity_checks_each_local_action_it_executes(self) -> None:
        workflow = _E2E_PARITY_WORKFLOW
        doc = _parse_workflow(workflow.read_text(encoding="utf-8"), workflow.name)
        actions: dict[str, set[str]] = {}
        for job, config in doc["jobs"].items():
            for step in config.get("steps", []):
                path = step.get("uses", "")
                if path.startswith("./.github/actions/"):
                    actions.setdefault(path[2:], set()).add(job)
        self.assertIn(".github/actions/rust-setup", actions)
        head = self._commit("scripts/ci-changed-files.sh", _SCRIPT.read_text(encoding="utf-8"))
        for action, jobs in actions.items():
            for leaf in ("action.yml", "scripts/verify.sh"):
                path = f"{action}/{leaf}"
                base, head = head, self._commit(path, "changed\n")
                with self.subTest(path=path):
                    result, output = self._run_filter(workflow, base, head, event="pull_request")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    tune = "true" if "layer23-golden" in jobs else "false"
                    self.assertCountEqual(output.splitlines(), ["engine=true", f"tune={tune}", "model_parity=true"])
            with self.subTest(push=action):
                self.assertIn(f"{action}/**", doc["on"]["push"]["paths"])

    def test_e2e_parity_runs_the_base_detector_and_classifies_its_change(
        self,
    ) -> None:
        self._assert_base_detector_wins(
            _E2E_PARITY_WORKFLOW,
            ("engine=true", "tune=true", "model_parity=true"),
        )

    def test_e2e_parity_observes_detector_failure_status(self) -> None:
        self._assert_detector_failure_is_observed(_E2E_PARITY_WORKFLOW)

    def test_ci_ignores_replacement_ref_when_loading_detector(self) -> None:
        self._assert_replacement_ref_is_ignored(_CI_WORKFLOW, ("code=true",))

    def test_cargo_audit_ignores_replacement_ref_when_loading_detector(
        self,
    ) -> None:
        self._assert_replacement_ref_is_ignored(
            _CARGO_AUDIT_WORKFLOW,
            ("deps=true",),
        )

    def test_app_binaries_ignores_replacement_ref_when_loading_detector(
        self,
    ) -> None:
        self._assert_replacement_ref_is_ignored(
            _APP_BINARIES_WORKFLOW,
            ("bins=true", "swift=true"),
        )

    def test_e2e_parity_ignores_replacement_ref_when_loading_detector(
        self,
    ) -> None:
        self._assert_replacement_ref_is_ignored(
            _E2E_PARITY_WORKFLOW,
            ("engine=true", "tune=true", "model_parity=true"),
        )

    def test_filter_shell_removes_startup_and_path_overrides(self) -> None:
        base = self._commit(
            "scripts/ci-changed-files.sh",
            _SCRIPT.read_text(encoding="utf-8"),
        )
        head = self._commit(
            "scripts/ci-changed-files.sh",
            "#!/bin/sh\nexit 0\n",
        )
        startup = self.repo / "bash-env"
        startup.write_text(
            'echo "startup-file-ran=true" >> "$GITHUB_OUTPUT"\n',
            encoding="utf-8",
        )
        shadow_bin = self.repo / "shadow-bin"
        shadow_bin.mkdir()
        shadow_git = shadow_bin / "git"
        shadow_git.write_text(
            "#!/bin/sh\n"
            'echo "shadow-path-ran=true" >> "$GITHUB_OUTPUT"\n'
            'exec /usr/bin/git "$@"\n',
            encoding="utf-8",
        )
        shadow_git.chmod(0o755)
        environment = {
            "BASH_ENV": str(startup),
            "PATH": f"{shadow_bin}:/usr/bin:/bin",
        }
        cases = (
            (_CI_WORKFLOW, ("code=true",)),
            (_CARGO_AUDIT_WORKFLOW, ("deps=true",)),
            (_APP_BINARIES_WORKFLOW, ("bins=true", "swift=true")),
            (_E2E_PARITY_WORKFLOW, ("engine=true", "tune=true", "model_parity=true")),
        )

        for workflow, expected_outputs in cases:
            for event in _DETECTOR_EVENTS:
                with self.subTest(workflow=workflow.name, event=event):
                    result, output = self._run_filter(
                        workflow,
                        base,
                        head,
                        event=event,
                        environment=environment,
                    )

                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertNotIn("startup-file-ran=true", output)
                    self.assertNotIn("shadow-path-ran=true", output)
                    for expected_output in expected_outputs:
                        self.assertIn(expected_output, output)

    def test_change_jobs_start_filter_immediately_after_checkout(self) -> None:
        self.assertRegex(_CHECKOUT_ACTION, r"^actions/checkout@[0-9a-f]{40}$")
        for relative_path in _REQUIRED_WORKFLOWS:
            with self.subTest(workflow=relative_path):
                contents = (_ROOT / relative_path).read_text(encoding="utf-8")
                document = _parse_workflow(contents, relative_path)
                steps = _parsed_workflow_job(document, "changes", relative_path)["steps"]
                self.assertIsInstance(steps, list)
                self.assertGreaterEqual(len(steps), 2)
                self.assertEqual(steps[0]["uses"], _CHECKOUT_ACTION)
                self.assertEqual(steps[1]["id"], "filter")

    def test_change_filter_prologues_match_declared_ordered_grammar(
        self,
    ) -> None:
        self.assertEqual(
            set(_EXPECTED_FILTER_PROLOGUES),
            set(_REQUIRED_WORKFLOWS),
        )
        for relative_path in _REQUIRED_WORKFLOWS:
            with self.subTest(workflow=relative_path):
                contents = (_ROOT / relative_path).read_text(encoding="utf-8")
                _assert_safe_filter_workflow(
                    contents,
                    relative_path,
                )

    def test_filter_execution_rejects_selector_or_exit_before_trusted_execution(
        self,
    ) -> None:
        contents = _CI_WORKFLOW.read_text(encoding="utf-8")
        _assert_safe_filter_workflow(contents, _CI_WORKFLOW.name)
        trusted_execution = (
            f"          if {_TRUSTED_DETECTOR_EXECUTION} "
            '> "$CHANGED_FILE"; then\n'
        )
        self.assertIn(trusted_execution, contents)
        mutations = {
            "selector write": '          echo "code=false" >> "$GITHUB_OUTPUT"\n',
            "exit": "          exit 0\n",
        }

        for name, statement in mutations.items():
            workflow = contents.replace(
                trusted_execution,
                f"{statement}{trusted_execution}",
                1,
            )
            with self.subTest(mutation=name), self.assertRaisesRegex(
                AssertionError,
                "ordered detector execution",
            ):
                _assert_safe_filter_workflow(workflow, _CI_WORKFLOW.name)

    def test_filter_execution_rejects_preclassification_output_or_exit(
        self,
    ) -> None:
        contents = _CI_WORKFLOW.read_text(encoding="utf-8")
        _assert_safe_filter_workflow(contents, _CI_WORKFLOW.name)
        changed = '          CHANGED=$(<"$CHANGED_FILE")\n'
        self.assertIn(changed, contents)
        mutations = {
            "selector output": (
                '          printf \'code=false\\n\' >> "$GITHUB_OUTPUT"\n'
            ),
            "exit": "          exit 0\n",
        }

        for name, statement in mutations.items():
            workflow = contents.replace(
                changed,
                f"{changed}{statement}",
                1,
            )
            with self.subTest(mutation=name), self.assertRaisesRegex(
                AssertionError,
                "ordered selector classification",
            ):
                _assert_safe_filter_workflow(workflow, _CI_WORKFLOW.name)

    def test_changes_job_rejects_selector_output_literal(self) -> None:
        contents = _CI_WORKFLOW.read_text(encoding="utf-8")
        _assert_safe_filter_workflow(contents, _CI_WORKFLOW.name)
        expected = "      code: ${{ steps.filter.outputs.code }}\n"
        self.assertIn(expected, contents)
        workflow = contents.replace(expected, '      code: "false"\n', 1)

        with self.assertRaisesRegex(AssertionError, "output"):
            _assert_safe_filter_workflow(workflow, _CI_WORKFLOW.name)

    def test_changes_job_rejects_container(self) -> None:
        contents = _CI_WORKFLOW.read_text(encoding="utf-8")
        _assert_safe_filter_workflow(contents, _CI_WORKFLOW.name)
        expected = "    runs-on: ubuntu-latest\n"
        self.assertIn(expected, contents)
        workflow = contents.replace(
            expected,
            f"{expected}    container: ubuntu:24.04\n",
            1,
        )

        with self.assertRaisesRegex(AssertionError, "changes job schema"):
            _assert_safe_filter_workflow(workflow, _CI_WORKFLOW.name)

    def test_changes_job_rejects_unapproved_execution_schema(self) -> None:
        contents = _CI_WORKFLOW.read_text(encoding="utf-8")
        _assert_safe_filter_workflow(contents, _CI_WORKFLOW.name)
        runner = "    runs-on: ubuntu-latest\n"
        self.assertIn(runner, contents)
        mutations = {
            "runner": contents.replace(
                runner,
                "    runs-on: macos-latest\n",
                1,
            ),
            "services": contents.replace(
                runner,
                f"{runner}    services: {{}}\n",
                1,
            ),
            "defaults": contents.replace(
                runner,
                f"{runner}    defaults: {{run: {{shell: bash}}}}\n",
                1,
            ),
            "condition": contents.replace(
                runner,
                f"{runner}    if: github.event_name == 'pull_request'\n",
                1,
            ),
            "continue on error": contents.replace(
                runner,
                f"{runner}    continue-on-error: true\n",
                1,
            ),
        }

        for name, workflow in mutations.items():
            expected_error = "runs-on" if name == "runner" else "changes job schema"
            with self.subTest(field=name), self.assertRaisesRegex(
                AssertionError,
                expected_error,
            ):
                _assert_safe_filter_workflow(workflow, _CI_WORKFLOW.name)

    def test_changes_job_rejects_job_environment_in_block_and_flow_styles(
        self,
    ) -> None:
        contents = _CI_WORKFLOW.read_text(encoding="utf-8")
        _assert_safe_filter_workflow(contents, _CI_WORKFLOW.name)
        expected = "    runs-on: ubuntu-latest\n"
        self.assertIn(expected, contents)
        environments = {
            "block": "    env:\n      PATH: /tmp/filter-bin\n",
            "flow": "    env: {PATH: /tmp/filter-bin}\n",
        }

        for style, environment in environments.items():
            workflow = contents.replace(
                expected,
                f"{expected}{environment}",
                1,
            )
            with self.subTest(style=style), self.assertRaisesRegex(
                AssertionError,
                "changes job schema|job environment",
            ):
                _assert_safe_filter_workflow(workflow, _CI_WORKFLOW.name)

    def test_filter_step_accepts_equivalent_flow_style_environment(self) -> None:
        contents = _CI_WORKFLOW.read_text(encoding="utf-8")
        _assert_safe_filter_workflow(contents, _CI_WORKFLOW.name)
        block_environment = (
            "        env:\n"
            "          CI_BASE_SHA: ${{ github.event.pull_request.base.sha || "
            "github.event.merge_group.base_sha || github.event.before }}\n"
            "          CI_HEAD_SHA: ${{ github.event.merge_group.head_sha || "
            "github.sha }}\n"
        )
        flow_environment = (
            '        env: {CI_BASE_SHA: "${{ github.event.pull_request.base.sha || '
            'github.event.merge_group.base_sha || github.event.before }}", '
            'CI_HEAD_SHA: "${{ github.event.merge_group.head_sha || github.sha }}"}\n'
        )
        self.assertIn(block_environment, contents)
        workflow = contents.replace(block_environment, flow_environment, 1)

        _assert_safe_filter_workflow(workflow, _CI_WORKFLOW.name)

    def test_detector_reader_event_matrix_is_complete(self) -> None:
        self.assertEqual(_DETECTOR_EVENTS, ("pull_request", "merge_group"))

    def test_filter_prologue_rejects_balanced_event_condition_around_detector(
        self,
    ) -> None:
        step = self._ci_filter_step()
        marker = "          TRUSTED_DETECTOR=$(mktemp)\n"
        self.assertIn(marker, step)
        step = step.replace(
            marker,
            "          if [ \"$GITHUB_EVENT_NAME\" = \"pull_request\" ]; then\n"
            f"{marker}",
            1,
        )
        changed = '          CHANGED=$(<"$CHANGED_FILE")\n'
        self.assertIn(changed, step)
        step = step.replace(changed, f"{changed}          fi\n", 1)
        workflow = self._ci_workflow_with_filter_step(step)

        with self.assertRaisesRegex(AssertionError, "top level"):
            _assert_safe_filter_workflow(workflow, _CI_WORKFLOW.name)

    def test_filter_step_rejects_event_dependent_condition(self) -> None:
        step = self._ci_filter_step().replace(
            "      - id: filter\n",
            "      - id: filter\n"
            "        if: github.event_name == 'pull_request'\n",
            1,
        )
        workflow = self._ci_workflow_with_filter_step(step)

        with self.assertRaisesRegex(AssertionError, "step metadata"):
            _assert_safe_filter_workflow(workflow, _CI_WORKFLOW.name)

    def test_filter_step_rejects_bash_env_override(self) -> None:
        step = self._ci_filter_step().replace(
            "        env:\n",
            "        env:\n          BASH_ENV: /tmp/filter-startup\n",
            1,
        )
        workflow = self._ci_workflow_with_filter_step(step)

        with self.assertRaisesRegex(AssertionError, "environment"):
            _assert_safe_filter_workflow(workflow, _CI_WORKFLOW.name)

    def test_filter_step_rejects_path_override(self) -> None:
        step = self._ci_filter_step().replace(
            "        env:\n",
            "        env:\n          PATH: /tmp/filter-bin\n",
            1,
        )
        workflow = self._ci_workflow_with_filter_step(step)

        with self.assertRaisesRegex(AssertionError, "environment"):
            _assert_safe_filter_workflow(workflow, _CI_WORKFLOW.name)

    def test_filter_step_rejects_unapproved_execution_metadata(self) -> None:
        step = self._ci_filter_step()
        mutations = {
            "continue on error": step.replace(
                "      - id: filter\n",
                "      - id: filter\n        continue-on-error: true\n",
                1,
            ),
            "working directory": step.replace(
                "      - id: filter\n",
                "      - id: filter\n        working-directory: /tmp\n",
                1,
            ),
            "alternate shell": step.replace(
                f"        shell: {_TRUSTED_FILTER_SHELL}\n",
                "        shell: bash\n",
                1,
            ),
            "mapping merge": step.replace(
                "      - id: filter\n",
                "      - id: filter\n        <<: *filter-options\n",
                1,
            ),
        }

        for name, mutated_step in mutations.items():
            with self.subTest(metadata=name):
                workflow = self._ci_workflow_with_filter_step(mutated_step)
                with self.assertRaisesRegex(
                    AssertionError,
                    "step metadata|shell command|valid workflow YAML",
                ):
                    _assert_safe_filter_workflow(workflow, _CI_WORKFLOW.name)

    def test_filter_step_rejects_inherited_execution_overrides(self) -> None:
        contents = _CI_WORKFLOW.read_text(encoding="utf-8")
        job = _workflow_job(contents, "changes")
        mutations = {
            "workflow defaults": contents.replace(
                "name: CI\n",
                "name: CI\n\ndefaults:\n  run:\n    shell: bash\n",
                1,
            ),
            "job defaults": contents.replace(
                job,
                job.replace(
                    "  changes:\n",
                    "  changes:\n    defaults:\n      run:\n        shell: bash\n",
                    1,
                ),
                1,
            ),
            "job environment": contents.replace(
                job,
                job.replace(
                    "    runs-on: ubuntu-latest\n",
                    "    runs-on: ubuntu-latest\n"
                    "    env:\n"
                    "      PATH: /tmp/filter-bin\n",
                    1,
                ),
                1,
            ),
            "workflow environment": contents.replace(
                "env:\n",
                "env:\n  BASH_ENV: /tmp/filter-startup\n",
                1,
            ),
            "workflow merge": contents.replace(
                "name: CI\n",
                "name: CI\n<<: *workflow-options\n",
                1,
            ),
            "job merge": contents.replace(
                job,
                job.replace(
                    "  changes:\n",
                    "  changes:\n    <<: *job-options\n",
                    1,
                ),
                1,
            ),
        }

        for name, workflow in mutations.items():
            with self.subTest(scope=name), self.assertRaisesRegex(
                AssertionError,
                "defaults|environment|schema|valid workflow YAML",
            ):
                _assert_safe_filter_workflow(workflow, _CI_WORKFLOW.name)

    def test_filter_steps_declare_the_sanitized_absolute_shell(self) -> None:
        for relative_path in _REQUIRED_WORKFLOWS:
            with self.subTest(workflow=relative_path):
                contents = (_ROOT / relative_path).read_text(encoding="utf-8")
                document = _parse_workflow(contents, relative_path)
                job = _parsed_workflow_job(document, "changes", relative_path)
                _, step = _parsed_workflow_step_by_id(
                    job,
                    "filter",
                    relative_path,
                )
                self.assertEqual(step.get("shell"), _TRUSTED_FILTER_SHELL)

    def test_filter_workflow_rejects_unsanitized_detector_commands(self) -> None:
        contents = _CI_WORKFLOW.read_text(encoding="utf-8")
        trusted_load = (
            "/usr/bin/env -i PATH=/usr/bin:/bin /usr/bin/git "
            "--no-replace-objects show"
        )
        trusted_execution = _TRUSTED_DETECTOR_EXECUTION
        mutations = {
            "relative load command": (
                contents.replace(
                    trusted_load,
                    "git --no-replace-objects show",
                    1,
                ),
                "trusted /usr/bin/env and /usr/bin/git form",
            ),
            "inherited execution environment": (
                contents.replace(
                    trusted_execution,
                    'sh "$TRUSTED_DETECTOR"',
                    1,
                ),
                "clean environment and absolute shell",
            ),
        }

        for name, (workflow, expected_error) in mutations.items():
            with self.subTest(command=name), self.assertRaisesRegex(
                AssertionError,
                expected_error,
            ):
                _assert_safe_filter_workflow(workflow, _CI_WORKFLOW.name)

    def test_filter_prologue_rejects_command_substitution(self) -> None:
        script = self._ci_filter_with_added_prologue(
            "probe=$(git rev-parse --show-toplevel)"
        )

        with self.assertRaisesRegex(AssertionError, "before detector loading"):
            _assert_safe_filter_prologue(script, _CI_WORKFLOW.name)

    def test_filter_prologue_rejects_eval_indirection(self) -> None:
        script = self._ci_filter_with_added_prologue(
            "eval 'git rev-parse --show-toplevel'"
        )

        with self.assertRaisesRegex(AssertionError, "before detector loading"):
            _assert_safe_filter_prologue(script, _CI_WORKFLOW.name)

    def test_filter_prologue_rejects_indirection_in_detector_load(self) -> None:
        script = _workflow_run_script(_CI_WORKFLOW, "changes", "filter")
        script, replacements = re.subn(
            r"/usr/bin/git --no-replace-objects show ",
            '/usr/bin/git "$(scripts/preload-detector)" show ',
            script,
            count=1,
        )
        self.assertEqual(replacements, 1)

        with self.assertRaisesRegex(AssertionError, "base detector"):
            _assert_safe_filter_prologue(script, _CI_WORKFLOW.name)

    def test_filter_prologue_accepts_core_quote_path_git_option(self) -> None:
        script = _workflow_run_script(_CI_WORKFLOW, "changes", "filter")
        script, replacements = re.subn(
            r"/usr/bin/git --no-replace-objects show ",
            "/usr/bin/git --no-replace-objects "
            "-c core.quotePath=false show ",
            script,
            count=1,
        )
        self.assertEqual(replacements, 1)

        _assert_safe_filter_prologue(script, _CI_WORKFLOW.name)

    def test_filter_prologue_rejects_unapproved_git_option_with_guidance(
        self,
    ) -> None:
        script = _workflow_run_script(_CI_WORKFLOW, "changes", "filter")
        script, replacements = re.subn(
            r"/usr/bin/git --no-replace-objects show ",
            "/usr/bin/git --no-replace-objects -C . show ",
            script,
            count=1,
        )
        self.assertEqual(replacements, 1)

        with self.assertRaisesRegex(AssertionError, "use the declared load shape"):
            _assert_safe_filter_prologue(script, _CI_WORKFLOW.name)

    def test_filter_prologue_rejects_unbalanced_conditionals(self) -> None:
        mutations = {
            "unexpected terminator": self._ci_filter_with_added_prologue("fi"),
            "unterminated condition": self._ci_filter_with_added_prologue(
                "if true; then"
            ),
        }

        for name, script in mutations.items():
            expected = "unbalanced" if name == "unexpected terminator" else "top level"
            with self.subTest(structure=name), self.assertRaisesRegex(
                AssertionError,
                expected,
            ):
                _assert_safe_filter_prologue(script, _CI_WORKFLOW.name)

    def test_filter_prologue_rejects_shell_boundary_forms(self) -> None:
        mutations = {
            "semicolon list": "set -euo pipefail; printf unexpected",
            "and list": "set -euo pipefail && printf unexpected",
            "or list": "set -euo pipefail || printf unexpected",
            "pipeline": "set -euo pipefail | printf unexpected",
            "line continuation": "set -euo pipefail \\\nprintf unexpected",
            "trailing comment": "set -euo pipefail # comment",
            "carriage return": "set -euo pipefail\rprintf unexpected",
            "vertical tab": "set -euo pipefail\vprintf unexpected",
            "environment assignment": "MODE=changed printf unexpected",
            "command builtin": "command printf unexpected",
            "brace group": "{ printf unexpected; }",
            "subshell": "(printf unexpected)",
            "coprocess": "coproc printf unexpected",
            "redirection only": '> "$GITHUB_OUTPUT"',
            "for compound": "for x in one; do printf unexpected; done",
            "comment continuation": "# comment \\\nprintf unexpected",
            "unicode lookalike": "ｓｅｔ -euo pipefail",
        }

        for name, statement in mutations.items():
            with self.subTest(form=name):
                script = self._ci_filter_with_added_prologue(statement)
                with self.assertRaisesRegex(
                    AssertionError,
                    "before detector loading",
                ):
                    _assert_safe_filter_prologue(script, _CI_WORKFLOW.name)

    def test_app_binaries_full_selection_exceptions_are_exactly_enumerated(
        self,
    ) -> None:
        script = _workflow_run_script(
            _APP_BINARIES_WORKFLOW,
            "changes",
            "filter",
        )
        prefix, separator, _ = script.partition("TRUSTED_DETECTOR=$(mktemp)")
        self.assertEqual(separator, "TRUSTED_DETECTOR=$(mktemp)")

        exceptions = tuple(
            (
                condition,
                tuple(
                    re.findall(
                        r'^  echo "((?:bins|swift)=true)" '
                        r'>> "\$GITHUB_OUTPUT"$',
                        body,
                        re.MULTILINE,
                    )
                ),
            )
            for condition, body in re.findall(
                r"^if ([^\n]+); then\n(.*?)^fi$",
                prefix,
                re.MULTILINE | re.DOTALL,
            )
            if re.search(r"^  exit 0$", body, re.MULTILINE) is not None
        )

        self.assertEqual(
            exceptions,
            (
                (
                    '[ "$GITHUB_EVENT_NAME" = "workflow_dispatch" ]',
                    ("bins=true", "swift=true"),
                ),
                (
                    f'[ "$CI_BASE_SHA" = "{_ZERO_SHA}" ]',
                    ("bins=true", "swift=true"),
                ),
            ),
        )
        self.assertEqual(prefix.count("  exit 0\n"), 2)

    def test_unavailable_base_fails_without_selector_outputs(self) -> None:
        head = self._commit("README.md", "head\n")

        for workflow in (
            _CI_WORKFLOW,
            _CARGO_AUDIT_WORKFLOW,
            _APP_BINARIES_WORKFLOW,
            _E2E_PARITY_WORKFLOW,
        ):
            for event in _DETECTOR_EVENTS:
                with self.subTest(workflow=workflow.name, event=event):
                    result, output = self._run_filter(
                        workflow,
                        "f" * 40,
                        head,
                        event=event,
                    )

                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(output, "")
                    self.assertIn(
                        "unable to load change detector from base revision",
                        result.stderr,
                    )

    def test_invalid_base_never_executes_checkout_detector(self) -> None:
        head = self._commit(
            "scripts/ci-changed-files.sh",
            "#!/bin/sh\n"
            "echo 'attacker-selected=true' >> \"$GITHUB_OUTPUT\"\n"
            "echo README.md\n",
        )

        for workflow in (
            _CI_WORKFLOW,
            _CARGO_AUDIT_WORKFLOW,
            _APP_BINARIES_WORKFLOW,
            _E2E_PARITY_WORKFLOW,
        ):
            for event in _DETECTOR_EVENTS:
                for base_sha in ("", "a" * 39, "g" * 40):
                    with self.subTest(
                        workflow=workflow.name,
                        event=event,
                        base_sha=base_sha,
                    ):
                        result, output = self._run_filter(
                            workflow,
                            base_sha,
                            head,
                            event=event,
                        )

                        self.assertEqual(result.returncode, 2)
                        self.assertEqual(output, "")
                        self.assertNotIn("attacker-selected=true", output)
                        self.assertIn(
                            "base revision must be a nonempty 40-character "
                            "hexadecimal commit ID",
                            result.stderr,
                        )

    def test_all_zero_base_selects_every_downstream_job(self) -> None:
        head = self._commit(
            "scripts/ci-changed-files.sh",
            "#!/bin/sh\n"
            "echo 'attacker-selected=true' >> \"$GITHUB_OUTPUT\"\n"
            "exit 29\n",
        )
        cases = (
            (_CI_WORKFLOW, "push", ("code=true", "harness=true")),
            (_CARGO_AUDIT_WORKFLOW, "pull_request", ("deps=true",)),
            (
                _APP_BINARIES_WORKFLOW,
                "push",
                ("bins=true", "swift=true"),
            ),
            (
                _E2E_PARITY_WORKFLOW,
                "push",
                ("engine=true", "tune=true", "model_parity=true"),
            ),
        )

        for workflow, event, expected_outputs in cases:
            with self.subTest(workflow=workflow.name, event=event):
                result, output = self._run_filter(
                    workflow,
                    _ZERO_SHA,
                    head,
                    event=event,
                )

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn("attacker-selected=true", output)
                for expected_output in expected_outputs:
                    self.assertIn(expected_output, output)


class RequiredGateSelectorTests(unittest.TestCase):
    _CASES = (
        (_CI_WORKFLOW, "ci-gate", ("code", "harness")),
        (_CARGO_AUDIT_WORKFLOW, "cargo-audit-gate", ("deps",)),
        (
            _APP_BINARIES_WORKFLOW,
            "app-binaries-gate",
            ("bins", "swift"),
        ),
        (_E2E_PARITY_WORKFLOW, "parity-gate", ("engine", "tune", "model_parity")),
    )

    def test_harness_job_and_gate_agree_for_docs_and_code(self) -> None:
        job = "decode-harness-unit-tests"
        spec = yaml.safe_load(_CI_WORKFLOW.read_text())["jobs"][job]
        self.assertEqual(spec["needs"], "changes")
        self.assertEqual(spec["if"], "needs.changes.outputs.code == 'true' || needs.changes.outputs.harness == 'true'")
        for code in ("true", "false"):
            for harness in ("true", "false"):
                selectors = {"code": code, "harness": harness}
                required = "true" in selectors.values()
                for status in ("success", "skipped", "failure", "cancelled"):
                    with self.subTest(**selectors, status=status):
                        result = _run_required_gate(_CI_WORKFLOW, "ci-gate", selectors, {job: status})
                        passes = status == "success" or (not required and status == "skipped")
                        self.assertEqual(result.returncode == 0, passes)
                if code == "false":
                    result = _run_required_gate(_CI_WORKFLOW, "ci-gate", selectors, {"docs-lint": "skipped"})
                    self.assertNotEqual(result.returncode, 0)

    def test_required_gates_reject_missing_selector_outputs(self) -> None:
        for workflow, gate_id, selectors in self._CASES:
            for missing in selectors:
                values = {selector: "false" for selector in selectors}
                values[missing] = ""
                with self.subTest(
                    workflow=workflow.name,
                    selector=missing,
                ):
                    result = _run_required_gate(workflow, gate_id, values)

                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(
                        "selector output",
                        f"{result.stdout}\n{result.stderr}",
                    )

    def test_required_gates_reject_non_boolean_selector_outputs(self) -> None:
        for workflow, gate_id, selectors in self._CASES:
            for invalid in selectors:
                values = {selector: "false" for selector in selectors}
                values[invalid] = "unknown"
                with self.subTest(
                    workflow=workflow.name,
                    selector=invalid,
                ):
                    result = _run_required_gate(workflow, gate_id, values)

                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(
                        "selector output",
                        f"{result.stdout}\n{result.stderr}",
                    )

    def test_required_gates_accept_explicit_negative_selector_outputs(
        self,
    ) -> None:
        for workflow, gate_id, selectors in self._CASES:
            with self.subTest(workflow=workflow.name):
                result = _run_required_gate(
                    workflow,
                    gate_id,
                    {selector: "false" for selector in selectors},
                )

                self.assertEqual(result.returncode, 0, result.stderr)

    def test_required_gates_fail_when_any_needed_job_did_not_succeed(
        self,
    ) -> None:
        """Every job a gate declares in `needs` must be read by its script.

        A gate that lists a job but never inspects its result is decorative:
        the job can turn red, or be deleted outright, and the required check
        stays green. So this walks the declared `needs` of each gate rather
        than a hand-written list of jobs -- a hand-written list would go stale
        the same way the gate script it is meant to protect would.

        `changes` is excluded because the gates read it through its selector
        outputs, which the sibling tests above already cover.
        """
        for workflow, gate_id, selectors in self._CASES:
            declared = yaml.safe_load(workflow.read_text(encoding="utf-8"))
            needs = declared["jobs"][gate_id]["needs"]
            self.assertIsInstance(needs, list)
            upstream = [job for job in needs if job != "changes"]
            self.assertNotEqual(upstream, [])

            for job in upstream:
                with self.subTest(workflow=workflow.name, job=job):
                    result = _run_required_gate(
                        workflow,
                        gate_id,
                        {selector: "true" for selector in selectors},
                        {job: "failure"},
                    )

                    self.assertNotEqual(
                        result.returncode,
                        0,
                        f"{gate_id} passed while {job} reported failure:\n"
                        f"{result.stdout}\n{result.stderr}",
                    )
                    # A non-zero exit alone would also be produced by an
                    # unrelated shell error -- an undefined variable under
                    # `set -u`, say -- so require the gate's own deliberate
                    # refusal. The gates label upstream jobs by prose rather
                    # than by job id, so the id itself is not assertable here.
                    self.assertIn(
                        "::error::",
                        f"{result.stdout}\n{result.stderr}",
                        f"{gate_id} exited non-zero without refusing:\n"
                        f"{result.stdout}\n{result.stderr}",
                    )

    def test_required_gates_accept_explicit_positive_selector_outputs(
        self,
    ) -> None:
        for workflow, gate_id, selectors in self._CASES:
            with self.subTest(workflow=workflow.name):
                result = _run_required_gate(
                    workflow,
                    gate_id,
                    {selector: "true" for selector in selectors},
                )

                self.assertEqual(result.returncode, 0, result.stderr)

    def test_macos_jobs_need_no_label_on_a_ready_pr(self) -> None:
        """A ready pull request runs its macOS jobs without a label. A label
        condition in a job or a gate would defer them again and fail the gate
        until someone added it, which costs a whole second run."""
        for workflow, _gate_id, _selectors in self._CASES:
            with self.subTest(workflow=workflow.name):
                contents = workflow.read_text(encoding="utf-8")
                self.assertNotIn("pull_request.labels", contents)
                declared = yaml.safe_load(contents)
                # PyYAML reads the bare `on:` key as the boolean True.
                triggers = declared.get("on", declared.get(True))
                pull_request = triggers.get("pull_request") or {}
                self.assertNotIn("labeled", pull_request.get("types", []))

    def test_pr_without_a_relevant_change_passes(self) -> None:
        for workflow, gate_id, selectors in self._CASES:
            with self.subTest(workflow=workflow.name):
                result = _run_required_gate(
                    workflow,
                    gate_id,
                    {selector: "false" for selector in selectors},
                )

                self.assertEqual(result.returncode, 0, result.stderr)


class TestRunnerContractTests(unittest.TestCase):
    def test_empty_collection_fails_closed(self) -> None:
        with self.assertRaisesRegex(SystemExit, "no tests collected"):
            _require_tests_collected(unittest.TestSuite())


class E2eReporterWorkflowTests(unittest.TestCase):
    _REPORTING_CONTRACTS = (
        (
            "parity",
            "Post parity report",
            "e2e-parity",
            "Run e2e parity check",
            "python3 scripts/e2e_parity_check.py",
        ),
        (
            "parity",
            "Post Metal parity report",
            "e2e-metal-parity",
            "Run Metal attention/KV parity check",
            "python3 scripts/e2e_parity_check.py --backend metal",
        ),
        (
            "q4-vision-gates",
            "Post PPL gate report",
            "q4-ppl-gate",
            "Run Q4 PPL regression gate",
            "python3 scripts/ppl_gate_check.py",
        ),
    )

    def setUp(self) -> None:
        self.workflow = (
            _ROOT / ".github/workflows/e2e-parity.yml"
        ).read_text(encoding="utf-8")

    def _assert_reporting_contract(self, workflow: str) -> None:
        for job_id, reporter_name, header, gate_name, command in (
            self._REPORTING_CONTRACTS
        ):
            job = _workflow_job(workflow, job_id)
            reporter = _workflow_step(job, reporter_name)
            gate = _workflow_step(job, gate_name)

            self.assertIn("if: github.event_name == 'pull_request' && always()", reporter)
            self.assertIn("continue-on-error: true", reporter)
            self.assertIn("marocchino/sticky-pull-request-comment@", reporter)
            self.assertIn(f"header: {header}", reporter)

            self.assertNotIn("continue-on-error:", gate)
            self.assertNotIn("|| true", gate)
            self.assertRegex(gate, rf"(?m)^        run: {re.escape(command)}$")

    def _mutate_step(
        self,
        workflow: str,
        job_id: str,
        step_name: str,
        old: str,
        new: str,
    ) -> str:
        job = _workflow_job(workflow, job_id)
        step = _workflow_step(job, step_name)
        self.assertIn(old, step)
        mutated_step = step.replace(old, new, 1)
        mutated_job = job.replace(step, mutated_step, 1)
        return workflow.replace(job, mutated_job, 1)

    def test_reporters_are_informational_and_verification_remains_gating(
        self,
    ) -> None:
        self._assert_reporting_contract(self.workflow)

    def test_parity_requires_both_backends_after_shared_setup(self) -> None:
        job = _parse_workflow(self.workflow, "e2e-parity")["jobs"]["parity"]
        steps = {s["id"]: s for s in job["steps"] if "id" in s}
        self.assertEqual(steps["rust"]["uses"], "./.github/actions/rust-setup")
        # Both Metal steps must still run after a CPU error, never after failed setup.
        self.assertEqual(
            steps["build-metal"]["if"],
            "${{ !cancelled() && github.event_name != 'merge_group' && steps.rust.outcome == 'success' }}",
        )
        self.assertEqual(
            steps["metal"]["if"],
            "${{ !cancelled() && steps.build-metal.outcome == 'success' }}",
        )
        for backend in ("cpu", "metal"):
            self.assertIn("scripts/e2e_parity_check.py", steps[backend]["run"])
            self.assertEqual(job["outputs"][backend], "${{ steps." + backend + ".outcome }}")
        for event in ("pull_request", "push", "schedule", "workflow_dispatch", "merge_group"):
            for key in ("parity", "cpu", "metal"):
                for result in ("failure", "cancelled", "skipped", ""):
                    with self.subTest(event=event, key=key, result=result):
                        gate = _run_required_gate(
                            _E2E_PARITY_WORKFLOW, "parity-gate",
                            {"engine": "true", "tune": "false", "model_parity": "true"},
                            {key: result},
                            event_name=event,
                        )
                        allowed = (event, key, result) == ("merge_group", "metal", "skipped")
                        self.assertEqual(gate.returncode, 0 if allowed else 1, gate.stdout)

    def test_contract_rejects_reporter_and_gate_mutations(self) -> None:
        mutations = {}
        for job_id, reporter_name, _, gate_name, command in (
            self._REPORTING_CONTRACTS
        ):
            mutations[f"{reporter_name} made gating"] = self._mutate_step(
                self.workflow,
                job_id,
                reporter_name,
                "continue-on-error: true",
                "continue-on-error: false",
            )
            mutations[f"{gate_name} made non-gating"] = self._mutate_step(
                self.workflow,
                job_id,
                gate_name,
                f"run: {command}",
                f"continue-on-error: true\n        run: {command}",
            )

        for name, mutated in mutations.items():
            with self.subTest(mutation=name), self.assertRaises(AssertionError):
                self._assert_reporting_contract(mutated)


class Q4PplGateProducerDependencyWorkflowTests(unittest.TestCase):
    """issue #1582: the PPL gate step must not run when its input producer
    ("Generate ephemeral Q4 artifact") was skipped or failed. `!cancelled()`
    alone cannot tell "producer ran and succeeded" from "producer was
    skipped because an earlier step in this job failed", so a skipped
    producer used to let this step run anyway and fail on a missing Q4
    directory -- a misattributed error pointing at the wrong subsystem.
    """

    def setUp(self) -> None:
        self.workflow = (
            _ROOT / ".github/workflows/e2e-parity.yml"
        ).read_text(encoding="utf-8")

    def _assert_gate_depends_on_producer(self, workflow: str) -> None:
        job = _workflow_job(workflow, "q4-vision-gates")
        producer = _workflow_step(job, "Generate ephemeral Q4 artifact")
        self.assertIn("id: generate-q4-artifact", producer)
        gate = _workflow_step(job, "Run Q4 PPL regression gate")
        self.assertRegex(
            gate,
            r"(?m)^        if: \$\{\{ !cancelled\(\) && "
            r"steps\.generate-q4-artifact\.outcome == 'success' \}\}$",
        )

    def test_gate_depends_on_the_producer_step_outcome(self) -> None:
        self._assert_gate_depends_on_producer(self.workflow)

    def test_contract_rejects_reverting_to_bare_cancelled_check(self) -> None:
        job = _workflow_job(self.workflow, "q4-vision-gates")
        gate = _workflow_step(job, "Run Q4 PPL regression gate")
        old = (
            "if: ${{ !cancelled() && "
            "steps.generate-q4-artifact.outcome == 'success' }}"
        )
        self.assertIn(old, gate)
        # The pre-fix condition (issue #1582): a skipped producer still let
        # this step run and fail on a missing Q4 directory.
        mutated_gate = gate.replace(old, "if: ${{ !cancelled() }}", 1)
        mutated_job = job.replace(gate, mutated_gate, 1)
        mutated_workflow = self.workflow.replace(job, mutated_job, 1)

        with self.assertRaises(AssertionError):
            self._assert_gate_depends_on_producer(mutated_workflow)


class E2eParityChangeClassificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        contents = _E2E_PARITY_WORKFLOW.read_text(encoding="utf-8")
        cls.engine_pattern = _engine_change_pattern(contents)

    def test_frozen_reference_fixture_change_is_an_engine_change(self) -> None:
        path = (
            "crates/inference/tests/fixtures/"
            "e2e_parity_reference_v1/reference.json"
        )

        self.assertIsNotNone(self.engine_pattern.search(path))

    def test_frozen_reference_contract_test_change_is_an_engine_change(self) -> None:
        self.assertIsNotNone(
            self.engine_pattern.search("tests/test_e2e_parity_reference.py")
        )


class X86EmbedDriftWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.contents = _E2E_PARITY_WORKFLOW.read_text(encoding="utf-8")
        cls.job = _workflow_job(cls.contents, "embed-drift-x86")

    def test_job_selects_x86_64_for_engine_changes(self) -> None:
        self.assertIn("name: embed drift gate (x86_64)", self.job)
        self.assertIn("needs: changes", self.job)
        self.assertIn("if: needs.changes.outputs.engine == 'true'", self.job)
        self.assertIn("runs-on: ubuntu-latest", self.job)
        self.assertIn("""run: test "$(uname -m)" = 'x86_64'""", self.job)

    def test_job_is_required_and_fails_the_workflow(self) -> None:
        self.assertNotIn("continue-on-error", self.job)
        self._assert_provisions_all_four_models(self.job)
        self.assertIn(
            "cargo run --release -p lattice-embed --bin embed-drift "
            "-- --enforce --json",
            self.job,
        )

    def _assert_provisions_all_four_models(self, job: str) -> None:
        provision_step = _workflow_step(job, "Provision embedding model weights")
        for model in (
            "bge-small-en-v1.5",
            "multilingual-e5-small",
            "all-minilm-l6-v2",
            "paraphrase-multilingual-minilm-l12-v2",
        ):
            self.assertIn(model, provision_step)
        self.assertIn(
            "cargo run --release -p lattice-embed --bin embed \\\n"
            '              -- --model "$model" --download-only',
            provision_step,
        )

    def test_both_isa_arms_are_required_by_the_gate(self) -> None:
        arm_job = _workflow_job(self.contents, "embed-drift")
        self.assertIn("runs-on: ubuntu-24.04-arm", arm_job)
        self.assertNotIn("continue-on-error", arm_job)
        self._assert_provisions_all_four_models(arm_job)
        self.assertIn(
            "cargo run --release -p lattice-embed --bin embed-drift "
            "-- --enforce --json",
            arm_job,
        )

        parity_gate = _workflow_job(self.contents, "parity-gate")
        # The needs list is asserted structurally: a substring check would also
        # be satisfied by the job's own echo line and would stay green after the
        # dependency was deleted.
        needs = yaml.safe_load(self.contents)["jobs"]["parity-gate"]["needs"]
        self.assertIn("embed-drift", needs)
        self.assertIn("embed-drift-x86", needs)
        self.assertEqual(needs[needs.index("embed-drift") + 1], "embed-drift-x86")
        self.assertIn('DRIFT_X86_RESULT="${{ needs.embed-drift-x86.result }}"', parity_gate)
        self.assertIn('if [ "$DRIFT_X86_RESULT" != "success" ]; then', parity_gate)
        self.assertIn("Engine changed and embed-drift-x86 gate did not succeed", parity_gate)


class E2eRunnerSpecializationWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.workflow = (
            _ROOT / ".github/workflows/e2e-parity.yml"
        ).read_text(encoding="utf-8")

    def _assert_split_is_fail_closed(self, workflow: str) -> None:
        cpu = _workflow_job(workflow, "vision-cpu-gates")
        artifact = _workflow_job(workflow, "quarot-artifact")
        q4_metal = _workflow_job(workflow, "q4-vision-gates")
        gate = _workflow_job(workflow, "parity-gate")
        s5b_step = _workflow_step(
            q4_metal, "Run S5b macOS f16 gate (fail-closed)"
        )
        cpu_code = "\n".join(
            line for line in cpu.splitlines() if not line.lstrip().startswith("#")
        )
        artifact_code = "\n".join(
            line
            for line in artifact.splitlines()
            if not line.lstrip().startswith("#")
        )
        q4_metal_code = "\n".join(
            line
            for line in q4_metal.splitlines()
            if not line.lstrip().startswith("#")
        )

        condition = (
            "if: needs.changes.outputs.engine == 'true' && "
            "github.event.pull_request.draft != true"
        )
        self.assertIn(condition, cpu_code)
        self.assertIn(condition, artifact_code)
        self.assertIn(condition, q4_metal_code)
        self.assertIn("runs-on: ubuntu-24.04-arm", cpu_code)
        self.assertIn('test "$ARCH" = "aarch64"', cpu_code)
        self.assertIn("LATTICE_VISION_CPU_RUNNER", cpu_code)
        self.assertIn("LATTICE_VISION_S3_GATE_ENFORCE: '1'", cpu_code)
        self.assertIn("--features f16 \\", cpu_code)
        self.assertIn("status=$?", cpu_code)
        self.assertIn('exit "$status"', cpu_code)
        self.assertNotIn("metal-gpu", cpu_code)
        self.assertNotIn("LATTICE_METAL_TEST_ENFORCE", cpu_code)
        self.assertNotIn("quantize_", cpu_code)

        test_targets = (
            "vision_s3_vit_forward_test",
            "vision_s4_merger_test",
        )
        proof_markers = (
            "LATTICE_VISION_S3_COSINE",
            "LATTICE_VISION_S3_MUTATION_COSINE",
            "LATTICE_VISION_S4_COSINE",
            "LATTICE_VISION_S4_MUTATION_COSINE",
            "LATTICE_VISION_S4_E2E_COSINE",
            "LATTICE_VISION_S4_E2E_MUTATION_COSINE",
        )
        for target in test_targets:
            self.assertEqual(cpu_code.count(f"--test {target}"), 1)
            self.assertNotIn(target, q4_metal_code)
        for marker in proof_markers:
            self.assertEqual(cpu_code.count(f"grep -q '{marker}'"), 1)
        self.assertNotIn("vision_s5b_e2e_gate_test", cpu_code)
        self.assertNotIn("LATTICE_VISION_S5B_GREEDY_TOKENS", cpu_code)

        self.assertIn("runs-on: ubuntu-24.04-arm", artifact_code)
        self.assertIn('test "$ARCH" = "aarch64"', artifact_code)
        self.assertIn("LATTICE_QUAROT_ARTIFACT_RUNNER", artifact_code)
        self.assertIn(
            "cargo build --release -p lattice-serve "
            "--bin quantize_quarot --features f16",
            artifact_code,
        )
        self.assertIn("target/release/quantize_quarot", artifact_code)
        self.assertIn("--seed 0xCAFE_BABE_DEAD_BEEF", artifact_code)
        self.assertIn("--num-probe-tokens 4", artifact_code)
        self.assertIn("status=$?", artifact_code)
        self.assertIn('exit "$status"', artifact_code)
        self.assertIn("grep -q '^Forward-equiv:'", artifact_code)
        self.assertIn("quantize_index.json", artifact_code)
        self.assertIn("config.json", artifact_code)
        self.assertIn("LATTICE_QUAROT_ARTIFACT_READY", artifact_code)
        self.assertIn('-cf "$RUNNER_TEMP/quarot-q4.tar" .', artifact_code)
        self.assertIn("shasum -a 256 quarot-q4.tar", artifact_code)
        self.assertIn(
            "actions/upload-artifact@"
            "cf430e030ddbb5b0abf93d22962f4752f3646cd9",
            artifact_code,
        )
        self.assertIn("name: quarot-q4-${{ github.run_id }}\n", artifact_code)
        self.assertNotIn("github.run_attempt", artifact_code)
        self.assertIn("if-no-files-found: error", artifact_code)
        self.assertIn("retention-days: 1", artifact_code)
        self.assertIn("compression-level: 0", artifact_code)
        self.assertIn("overwrite: true", artifact_code)
        self.assertNotIn("metal-gpu", artifact_code)

        self.assertIn("runs-on: macos-latest", q4_metal_code)
        self.assertIn("needs: [changes, quarot-artifact]", q4_metal_code)
        self.assertIn(
            "actions/download-artifact@"
            "9000827ccba6bdab643e8b6fd33ac0654aef8333",
            q4_metal_code,
        )
        self.assertIn("name: quarot-q4-${{ github.run_id }}\n", q4_metal_code)
        self.assertNotIn("github.run_attempt", q4_metal_code)
        self.assertIn("shasum -a 256 -c quarot-q4.tar.sha256", q4_metal_code)
        self.assertIn("-xf quarot-q4.tar", q4_metal_code)
        self.assertIn("LATTICE_QUAROT_ARTIFACT_CONSUMED", q4_metal_code)
        self.assertNotIn("--bin quantize_quarot", q4_metal_code)
        # The injection gate's filter list is pinned in full, and after the
        # `--` separator. `cargo test` accepts one positional TESTNAME, so a
        # multi-term filter written as `--lib a b c` exits 1 at argument
        # parsing before any test binary is built; only libtest, on the far
        # side of `--`, ORs multiple filters. Pinning the separator and every
        # term is what distinguishes the working invocation from that
        # look-alike, and it makes a change to the selected surface land in
        # the same commit as the exact-count grep the gate asserts.
        for metal_gate_anchor in (
            "--test quarot_q4_composed_golden",
            '--features "f16,metal-gpu"',
            "LATTICE_METAL_TEST_ENFORCE: '1'",
            "-- inject emit_head \\\n",
            "cargo test --release -p lattice-serve --features f16,metal-gpu",
            "-- inject vision_runtime_preload \\\n",
            "--test vision_s5b_e2e_gate_test",
            "LATTICE_VISION_S5B_GREEDY_TOKENS",
            '--bin eval_perplexity --features "f16,metal-gpu"',
            '-p lattice-serve \\\n            --bin quantize_q4 --features "f16,metal-gpu"',
            "LATTICE_PPL_GATE_REQUIRE_ARMED: \"1\"",
        ):
            self.assertIn(metal_gate_anchor, q4_metal_code)
        self.assertIn("status=$?", s5b_step)
        self.assertIn('exit "$status"', s5b_step)

        needs = gate.split("    needs:\n", 1)[1].split("    if:", 1)[0]
        self.assertIn("        vision-cpu-gates,\n", needs)
        self.assertIn("        quarot-artifact,\n", needs)
        self.assertIn('VISION_CPU_RESULT="${{ needs.vision-cpu-gates.result }}"', gate)
        self.assertIn('if [ "$VISION_CPU_RESULT" != "success" ]; then', gate)
        self.assertIn('QUAROT_ARTIFACT_RESULT="${{ needs.quarot-artifact.result }}"', gate)
        self.assertIn('if [ "$QUAROT_ARTIFACT_RESULT" != "success" ]; then', gate)

    def test_portable_gates_are_arm_only_and_required(self) -> None:
        self._assert_split_is_fail_closed(self.workflow)

    def test_contract_rejects_runner_coverage_and_gate_mutations(self) -> None:
        def mutate_job(job_id: str, old: str, new: str) -> str:
            job = _workflow_job(self.workflow, job_id)
            self.assertIn(old, job)
            return self.workflow.replace(job, job.replace(old, new, 1), 1)

        def mutate_step(
            job_id: str,
            step_name: str,
            old: str,
            new: str,
        ) -> str:
            job = _workflow_job(self.workflow, job_id)
            step = _workflow_step(job, step_name)
            self.assertIn(old, step)
            mutated_step = step.replace(old, new, 1)
            mutated_job = job.replace(step, mutated_step, 1)
            return self.workflow.replace(job, mutated_job, 1)

        mutations = {
            "runner moved back to macOS": mutate_job(
                "vision-cpu-gates",
                "runs-on: ubuntu-24.04-arm",
                "runs-on: macos-latest",
            ),
            "real-path marker removed": mutate_job(
                "vision-cpu-gates",
                "grep -q 'LATTICE_VISION_S4_E2E_MUTATION_COSINE'",
                "true # marker removed",
            ),
            "Metal feature added to CPU job": mutate_job(
                "vision-cpu-gates",
                "--features f16 \\",
                "--features f16,metal-gpu \\",
            ),
            "cargo failure propagation removed": mutate_job(
                "vision-cpu-gates",
                'exit "$status"',
                "true # cargo status discarded",
            ),
            "S5b cargo failure propagation removed": mutate_step(
                "q4-vision-gates",
                "Run S5b macOS f16 gate (fail-closed)",
                'exit "$status"',
                "true # cargo status discarded",
            ),
            "artifact runner moved to macOS": mutate_job(
                "quarot-artifact",
                "runs-on: ubuntu-24.04-arm",
                "runs-on: macos-latest",
            ),
            "artifact converter failure propagation removed": mutate_step(
                "quarot-artifact",
                "Generate and verify QuaRot Q4 artifact",
                'exit "$status"',
                "true # converter status discarded",
            ),
            "artifact equivalence proof removed": mutate_job(
                "quarot-artifact",
                "grep -q '^Forward-equiv:'",
                "true # equivalence proof removed",
            ),
            "artifact ready marker removed": mutate_job(
                "quarot-artifact",
                'echo "LATTICE_QUAROT_ARTIFACT_READY"',
                "true # artifact marker removed",
            ),
            "artifact producer made attempt-dependent": mutate_job(
                "quarot-artifact",
                "name: quarot-q4-${{ github.run_id }}",
                "name: quarot-q4-${{ github.run_id }}-"
                "${{ github.run_attempt }}",
            ),
            "artifact overwrite disabled": mutate_job(
                "quarot-artifact",
                "overwrite: true",
                "overwrite: false",
            ),
            "artifact consumer made attempt-dependent": mutate_job(
                "q4-vision-gates",
                "name: quarot-q4-${{ github.run_id }}",
                "name: quarot-q4-${{ github.run_id }}-"
                "${{ github.run_attempt }}",
            ),
            "artifact checksum verification removed": mutate_job(
                "q4-vision-gates",
                "shasum -a 256 -c quarot-q4.tar.sha256",
                "true # checksum discarded",
            ),
            "macOS artifact dependency removed": mutate_job(
                "q4-vision-gates",
                "needs: [changes, quarot-artifact]",
                "needs: changes",
            ),
            "CPU required needs edge removed": mutate_job(
                "parity-gate",
                "        vision-cpu-gates,\n",
                "",
            ),
            "artifact required needs edge removed": mutate_job(
                "parity-gate",
                "        quarot-artifact,\n",
                "",
            ),
            "CPU required result check disabled": mutate_job(
                "parity-gate",
                'if [ "$VISION_CPU_RESULT" != "success" ]; then',
                "if false; then",
            ),
            "artifact required result check disabled": mutate_job(
                "parity-gate",
                'if [ "$QUAROT_ARTIFACT_RESULT" != "success" ]; then',
                "if false; then",
            ),
        }
        for name, mutated in mutations.items():
            with self.subTest(mutation=name), self.assertRaises(AssertionError):
                self._assert_split_is_fail_closed(mutated)


if __name__ == "__main__":
    _FailOnEmptyTestProgram()
