"""Check standalone library dependencies and the npm prebuild's local inputs."""

import json
from pathlib import Path
import subprocess
import tomllib
import unittest

if __package__:
    from .ci_yaml import _parse_workflow
else:
    from ci_yaml import _parse_workflow

ROOT = Path(__file__).resolve().parents[1]


class LibraryDependencies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Read the declarations, including optional and target-specific dependencies.
        command = ["cargo", "metadata", "--locked", "--offline", "--no-deps", "--format-version", "1"]
        metadata = json.loads(subprocess.check_output(command, cwd=ROOT))
        cls.packages = {p["name"]: p for p in metadata["packages"]}
        cls.members = metadata["workspace_members"]

    def test_standalone_libraries(self):
        encoders = ("lattice-encoder-e5-small", "lattice-encoder-embeddinggemma2")
        for name in ("lattice-encoder", *encoders, "lattice-simd"):
            with self.subTest(package=name):
                self.assertIn(name, self.packages)
                package = self.packages[name]
                self.assertIn(package["id"], self.members)
                for target in package["targets"]:
                    self.assertNotIn("custom-build", target["kind"], target["src_path"])
                for dep in package["dependencies"]:
                    if name == "lattice-simd" and dep["kind"] == "dev":
                        continue
                    if name in encoders and dep["name"] == "lattice-encoder":
                        continue
                    self.fail(
                        f"{name} declares {dep['name']} ({dep['kind'] or 'normal'}, "
                        f"target {dep['target'] or 'all'})"
                    )

    def test_npm_prebuild_inputs(self):
        native = "npm/lattice-embed-native"
        lock = tomllib.loads((ROOT / native / "Cargo.lock").read_text(encoding="utf-8"))
        local = {p["name"] for p in lock["package"] if "source" not in p}
        local.remove("lattice-embed-native")
        workflow = ".github/workflows/npm-prebuild.yml"
        events = _parse_workflow((ROOT / workflow).read_text(encoding="utf-8"), workflow)["on"]
        paths = events["pull_request"]["paths"]
        self.assertEqual(paths, events["push"]["paths"])
        self.assertEqual(paths[-2:], ["!crates/*/README.md", "!crates/models/*/README.md"])
        inputs = [
            "Cargo.toml", "Makefile", workflow, f"{native}/**", "npm/lattice-embed-wasm/**",
            "scripts/publish-npm.sh", "scripts/publish-npm-preflight-selftest.sh",
        ]
        for name in sorted(local):
            manifest = Path(self.packages[name]["manifest_path"])
            inputs.append(manifest.parent.relative_to(ROOT).as_posix() + "/**")
        self.assertCountEqual(paths[:-2], inputs)


if __name__ == "__main__":
    unittest.main()
