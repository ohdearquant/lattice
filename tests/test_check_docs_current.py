#!/usr/bin/env python3
"""Tests for scripts/check-docs-current.py.

Each test copies the files the script reads from this repository, makes one
change and runs the script on the copy, so none depends on the present crates.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "check-docs-current.py"

ARCHITECTURE = "docs/architecture.md"
COMMANDS = "docs/capability-matrix.md"
HTTP_API = "docs/serve-http-api.md"
MODELS = "docs/models.md"
RELEASE = "docs/RELEASE.md"
README = "README.md"
GETTING_STARTED = "docs/getting-started.md"
PUBLISH = "scripts/publish.sh"
EMBEDDING_MODEL = "crates/embed/src/model.rs"
CLI = "crates/serve/src/bin/lattice/main.rs"
CLI_SERVER = "crates/serve/src/bin/lattice/serve.rs"
STUDIO_SERVER = "crates/serve/src/bin/lattice_serve/main.rs"

FILES = (
    "Cargo.toml", ARCHITECTURE, COMMANDS, HTTP_API, MODELS, RELEASE, README,
    GETTING_STARTED, PUBLISH, EMBEDDING_MODEL,
)
FOLDERS = ("crates/serve/src/bin/lattice", "crates/serve/src/bin/lattice_serve")


class CheckDocsCurrentTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="check-docs-current-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "repo"
        manifests = [str(p.relative_to(REPO)) for p in (REPO / "crates").glob("*/Cargo.toml")]
        manifests += [str(p.relative_to(REPO)) for p in (REPO / "crates/models").rglob("Cargo.toml")]
        for name in (*FILES, *manifests):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / name, target)
        for name in FOLDERS:
            shutil.copytree(REPO / name, self.root / name)

    def run_check(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(self.root), *args],
            capture_output=True, text=True, timeout=60,
        )

    def text(self, name: str) -> str:
        return (self.root / name).read_text(encoding="utf-8")

    def write(self, name: str, text: str) -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def edit(self, name: str, old: str, new: str) -> None:
        text = self.text(name)
        self.assertIn(old, text, f"fixture text is gone from {name}")
        self.write(name, text.replace(old, new))

    def drop_line(self, name: str, part: str) -> None:
        lines = self.text(name).splitlines(keepends=True)
        kept = [line for line in lines if part not in line]
        self.assertLess(len(kept), len(lines), f"fixture text is gone from {name}")
        self.write(name, "".join(kept))

    def empty_braces(self, name: str, opening: str) -> None:
        text = self.text(name)
        self.assertEqual(text.count(opening), 1)
        start = text.index(opening) + len(opening)
        self.write(name, text[:start] + text[text.index("\n}\n", start) :])

    def assert_passes(self, *args: str) -> str:
        result = self.run_check(*args)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(result.stdout.splitlines()), 1, result.stdout)
        return result.stdout

    def assert_problems(self, *expected: str, args: tuple[str, ...] = ()) -> None:
        """Exactly these lines, each given by its first characters."""
        result = self.run_check(*args)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), len(expected), result.stdout)
        for start in expected:
            self.assertTrue(any(line.startswith(start) for line in lines), f"{start}\n{result.stdout}")

    def assert_unreadable(self, part: str, *args: str) -> None:
        result = self.run_check(*args)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn(part, result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    # The present tree

    def test_unchanged_copy_passes_and_reports_what_it_compared(self) -> None:
        counts = [int(n) for n in re.findall(r"(\d+) [a-z]", self.assert_passes())]
        self.assertGreaterEqual(len(counts), 6)
        self.assertNotIn(0, counts)

    def test_default_root_is_the_repository_of_the_script(self) -> None:
        script = self.root / "scripts" / SCRIPT.name
        shutil.copyfile(SCRIPT, script)
        self.edit(MODELS, "lattice-model-gemma4", "gone")
        result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("lattice-model-gemma4", result.stdout)

    # Rule 1: models

    def test_new_model_crate_must_be_documented(self) -> None:
        self.write("crates/models/zz-new/Cargo.toml", '[package]\nname = "lattice-model-zz-new"\n')
        self.assert_problems(f"{MODELS}: model crate lattice-model-zz-new (crates/models/zz-new) is missing")
        self.write(MODELS, self.text(MODELS) + "\nSee `crates/models/zz-new/`.\n")
        self.assert_passes()

    def test_longer_name_does_not_document_a_model_crate(self) -> None:
        self.write("crates/models/zz/Cargo.toml", '[package]\nname = "lattice-model-zz"\n')
        self.write(MODELS, self.text(MODELS) + "\n`lattice-model-zz-large` and `zz2`\n")
        self.assert_problems(f"{MODELS}: model crate lattice-model-zz ")

    def test_local_embedding_model_needs_its_identifier_or_variant_name(self) -> None:
        self.edit(MODELS, "`BgeBaseEnV15`", "`gone`")
        self.assert_passes()
        self.edit(MODELS, "BAAI/bge-base-en-v1.5", "gone")
        self.assert_problems(f"{MODELS}: embedding model BgeBaseEnV15 / BAAI/bge-base-en-v1.5 is missing")

    def test_new_embedding_variant_must_be_documented(self) -> None:
        self.edit(EMBEDDING_MODEL, "pub enum EmbeddingModel {", "pub enum EmbeddingModel {\n    ZzNew,")
        self.assert_problems(f"{MODELS}: embedding model ZzNew is missing")

    def test_remote_embedding_variant_is_not_required(self) -> None:
        self.edit(MODELS, "TextEmbedding3Small", "gone")
        self.assert_passes()

    # Rule 2: workspace crates

    def test_published_column_follows_the_manifest(self) -> None:
        text = self.text(ARCHITECTURE)
        for name, wrong, right in (("lattice-lora", "no", "yes"), ("lattice-encoder-e5-small", "yes", "no")):
            with self.subTest(name=name):
                changed, count = re.subn(
                    rf"(?m)^(\| \[`{name}`\].*\| ){right}( *\|)$", rf"\g<1>{wrong}\g<2>", text
                )
                self.assertEqual(count, 1)
                self.write(ARCHITECTURE, changed)
                self.assert_problems(f"{ARCHITECTURE}: Published for {name} must be {right}")

    def test_workspace_crate_without_a_row(self) -> None:
        self.drop_line(ARCHITECTURE, "| [`lattice-lora`]")
        self.assert_problems(f"{ARCHITECTURE}: workspace crate lattice-lora is missing")

    def test_row_for_a_crate_that_does_not_exist(self) -> None:
        self.edit(ARCHITECTURE, "| [`lattice-lora`]", "| `lattice-ghost` | nothing | yes |\n| [`lattice-lora`]")
        self.assert_problems(f"{ARCHITECTURE}: the table names lattice-ghost")

    def test_number_of_workspace_crates(self) -> None:
        self.write(ARCHITECTURE, re.sub(r"\b\d+ crates\b", "9999 crates", self.text(ARCHITECTURE), count=1))
        self.assert_problems(f"{ARCHITECTURE}: the workspace has ")

    def test_new_workspace_member(self) -> None:
        self.edit("Cargo.toml", "members = [", 'members = [\n    "crates/zz-new", # comment')
        self.write("crates/zz-new/Cargo.toml", '[package]\nname = "lattice-zz-new"\npublish = false # local\n')
        self.assert_problems(
            f"{ARCHITECTURE}: workspace crate lattice-zz-new is missing", f"{ARCHITECTURE}: the workspace has "
        )

    # Rule 3: subcommands

    def test_renamed_table_row(self) -> None:
        self.edit(COMMANDS, "| `prune-score` |", "| `prune` |")
        self.assert_problems(
            f"{COMMANDS}: subcommand `prune-score` is missing", f"{COMMANDS}: the table names `prune`"
        )

    def test_nested_subcommand_needs_a_row(self) -> None:
        self.drop_line(COMMANDS, "| `router init` |")
        self.assert_problems(f"{COMMANDS}: subcommand `router init` is missing")

    def test_new_subcommands(self) -> None:
        self.edit(CLI, "\nenum Command {", "\nenum Command {\n    // Commented { out,\n    ZzNew { a: (u8, u8) },")
        self.edit(
            CLI, "\nenum RouterCommand {", '\nenum RouterCommand {\n    #[command(name = "list-all")]\n    ZzList,'
        )
        self.assert_problems(
            f"{COMMANDS}: subcommand `zz-new` is missing", f"{COMMANDS}: subcommand `router list-all` is missing"
        )

    # Rule 4: routes

    def test_new_route_in_each_server(self) -> None:
        for name, server in ((CLI_SERVER, "lattice"), (STUDIO_SERVER, "lattice_serve")):
            with self.subTest(server=server):
                original = self.text(name)
                self.edit(name, '.route("/health"', '.route(\n "/v1/zz-new",\n get(zz)).route("/health"')
                self.assert_problems(f"{HTTP_API}: route /v1/zz-new of {server} is missing")
                self.write(name, original)

    def test_undocumented_routes(self) -> None:
        for path, old, new in (("/", "`GET /`", "`GET`"), ("/v1/lora", "/v1/lora", "/v1/lora/load")):
            with self.subTest(path=path):
                original = self.text(HTTP_API)
                self.write(HTTP_API, re.sub(re.escape(old) + r"(?![\w/])", new, original))
                if path == "/":
                    self.write(HTTP_API, re.sub(r"\b(GET|POST) /(?!\w)", r"\1", self.text(HTTP_API)))
                self.assert_problems(f"{HTTP_API}: route {path} of lattice")
                self.write(HTTP_API, original)

    def test_routes_in_tests_and_comments_are_left_out(self) -> None:
        route = 'fn zz() { Router::new().route("/zz-test", get(zz)); }'
        self.write(
            CLI_SERVER,
            self.text(CLI_SERVER)
            + f"// {route}\n/* /* */ {route} */\n"
            + f"#[cfg(test)]\nmod zz_inline {{ {route} }}\n"
            + f'#[cfg(all(feature = "x", test))]\n#[allow(dead_code)]\n{route}\n'
            + '#[cfg(test)]\n#[path = "zz_file.rs"]\nmod zz_file;\n',
        )
        self.write("crates/serve/src/bin/lattice/zz_file.rs", route)
        self.assert_passes()

    def test_code_after_a_test_item_is_still_read(self) -> None:
        self.write(
            CLI_SERVER,
            self.text(CLI_SERVER)
            + '#[cfg(test)]\nfn zz<A, B>() { let _ = "}"; }\n'
            + 'fn yy() { Router::new().route("/zz-real", get(zz)); }\n',
        )
        self.assert_problems(f"{HTTP_API}: route /zz-real of lattice ")

    def test_routes_of_a_new_module_file_are_read(self) -> None:
        self.write(CLI_SERVER, self.text(CLI_SERVER) + "mod zz_file;\n")
        self.assert_unreadable("no file for mod zz_file")
        self.write("crates/serve/src/bin/lattice/serve/zz_file.rs", 'fn a() { b.route("/zz-file", get(c)); }')
        self.assert_problems(f"{HTTP_API}: route /zz-file of lattice ")

    def test_route_path_that_cannot_be_read(self) -> None:
        self.edit(CLI_SERVER, '.route("/health"', ".route(HEALTH")
        self.assert_unreadable("route path is not a string literal: HEALTH")

    # Rule 5: publishing

    def test_publishable_crate_left_out_of_the_script(self) -> None:
        self.drop_line(PUBLISH, "publish_crate lattice-lora")
        self.assert_problems(f"{PUBLISH}: lattice-lora is not published")

    def test_script_publishes_a_crate_that_must_stay(self) -> None:
        self.edit(PUBLISH, "publish_crate lattice-lora\n", "publish_crate lattice-lora\npublish_crate lattice-encoder-e5-small\n")
        self.assert_problems(f"{PUBLISH}: publishes lattice-encoder-e5-small, which is not a publishable")

    def test_commented_out_publish_does_not_count(self) -> None:
        self.edit(PUBLISH, "publish_crate lattice-lora\n", "# publish_crate lattice-lora\n")
        self.assert_problems(f"{PUBLISH}: lattice-lora is not published")

    def test_number_of_published_crates(self) -> None:
        original = self.text(RELEASE)
        self.write(RELEASE, re.sub(r"\b\d+ crates\b", "9999 crates", original, count=1))
        self.assert_problems(f"{RELEASE}: ")
        self.write(RELEASE, re.sub(r"\b\d+ crates\b", "the crates", original))
        self.assert_problems(f"{RELEASE}: does not state")

    # Rule 6: a release

    def prepare_release(self) -> tuple[str, str]:
        """Make the copy ready to release and return its version and major.minor."""
        manifest = self.text("Cargo.toml")
        version = re.search(r'(?ms)^\[workspace\.package\].*?^version = "([^"]+)"', manifest).group(1)
        minor = version.rsplit(".", 1)[0]
        self.write(f"docs/releases/v{version}.md", "# Notes\n")
        for name in (README, GETTING_STARTED):
            text, count = re.subn(r'lattice-embed = "[^"]+"', f'lattice-embed = "{minor}"', self.text(name))
            self.assertGreater(count, 0)
            self.write(name, text)
        return version, minor

    def test_prepared_release_passes(self) -> None:
        version, _ = self.prepare_release()
        self.assertIn(f"version {version}", self.assert_passes("--release"))

    def test_release_notes_are_required(self) -> None:
        version, _ = self.prepare_release()
        notes = f"docs/releases/v{version}.md"
        self.write(notes, " \n")
        self.assert_passes()
        self.assert_problems(f"{notes}: the release notes of version {version} are empty", args=("--release",))
        (self.root / notes).unlink()
        self.assert_passes()
        self.assert_problems(f"{notes}: the release notes of version {version} are missing", args=("--release",))

    def test_version_pins_are_checked_in_both_files(self) -> None:
        _, minor = self.prepare_release()
        for name in (README, GETTING_STARTED):
            for pin in ('lattice-embed = "9999.0"', 'lattice-embed = { features = [], version = "9999.0" }'):
                with self.subTest(name=name, pin=pin):
                    original = self.text(name)
                    self.edit(name, f'lattice-embed = "{minor}"', pin)
                    self.assert_passes()
                    self.assert_problems(f'{name}: lattice-embed must be "{minor}"', args=("--release",))
                    self.write(name, original)

    def test_file_without_a_version_pin(self) -> None:
        self.prepare_release()
        self.drop_line(README, "lattice-embed = ")
        self.assert_unreadable(f"{README}: no lattice-embed version", "--release")

    # Inputs that cannot be read

    def test_missing_file(self) -> None:
        version, _ = self.prepare_release()
        inputs = (*FILES, CLI, CLI_SERVER, STUDIO_SERVER, "crates/lora/Cargo.toml")
        for name in inputs:
            with self.subTest(name=name):
                original = self.text(name)
                (self.root / name).unlink()
                self.assert_unreadable("", "--release")
                self.write(name, original)
        self.assert_passes("--release")

    def test_missing_model_crates(self) -> None:
        shutil.rmtree(self.root / "crates/models")
        self.assert_unreadable("crates/models")

    def test_emptied_enums(self) -> None:
        for name, opening in (
            (EMBEDDING_MODEL, "pub enum EmbeddingModel {"),
            (CLI, "\nenum Command {"),
            (CLI, "\nenum RouterCommand {"),
        ):
            with self.subTest(enum=opening):
                original = self.text(name)
                self.empty_braces(name, opening)
                self.assert_unreadable("has no variants")
                self.write(name, original)

    def test_other_empty_lists(self) -> None:
        for name, pattern, part in (
            ("Cargo.toml", r"^members = \[[^\]]*\]", "no workspace members"),
            (PUBLISH, r"^publish_crate .*$", "publish_crate"),
            (CLI_SERVER, r"^ *\.route\(\".*$", "no routes found"),
            (ARCHITECTURE, r"^\|.*$", "no table"),
            (ARCHITECTURE, r"\b\d+ crates\b", "above the crate tables"),
            (COMMANDS, r"^\| Subcommand .*$", "no table"),
        ):
            with self.subTest(name=name, pattern=pattern):
                original = self.text(name)
                new = "members = []" if name == "Cargo.toml" else ""
                changed, count = re.subn("(?m)" + pattern, new, original)
                self.assertGreater(count, 0)
                self.write(name, changed)
                self.assert_unreadable(part)
                self.write(name, original)


if __name__ == "__main__":
    unittest.main()
