"""Keep the two stand-alone libraries free of runtime and build dependencies."""

import json
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LibraryDependencies(unittest.TestCase):
    def test_standalone_libraries(self):
        # Read the declarations, including optional and target-specific dependencies.
        command = ["cargo", "metadata", "--locked", "--offline", "--no-deps", "--format-version", "1"]
        metadata = json.loads(subprocess.check_output(command, cwd=ROOT))
        packages = {p["name"]: p for p in metadata["packages"]}
        for name in ("lattice-encoder", "lattice-simd"):
            with self.subTest(package=name):
                self.assertIn(name, packages)
                package = packages[name]
                self.assertIn(package["id"], metadata["workspace_members"])
                for target in package["targets"]:
                    self.assertNotIn("custom-build", target["kind"], target["src_path"])
                for dep in package["dependencies"]:
                    if name == "lattice-simd" and dep["kind"] == "dev":
                        continue
                    self.fail(
                        f"{name} declares {dep['name']} ({dep['kind'] or 'normal'}, "
                        f"target {dep['target'] or 'all'})"
                    )


if __name__ == "__main__":
    unittest.main()
