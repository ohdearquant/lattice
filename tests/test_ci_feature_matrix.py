"""Pin the ADR-064 exceptions to macOS pull-request coverage."""

from collections import Counter
from pathlib import Path
import unittest

if __package__:
    from .ci_yaml import _parse_workflow
else:
    from ci_yaml import _parse_workflow

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml"
DEFER = "github.event_name != 'pull_request' || matrix.os != 'macos-latest'"
RUSTDOCFLAGS = (
    "-D warnings -D rustdoc::broken_intra_doc_links -D rustdoc::private_intra_doc_links"
)
# The macOS checks that run on the `ios-cross` runner, with the text each one runs.
MACOS_HOST = {
    "inference benches (bench-internals) — macOS only":
        "cargo bench -p lattice-inference --features bench-internals,metal-gpu,f16 --no-run",
    "ERNIE4.5 — PaddleOCR-VL tests (macOS)":
        "cargo test --locked -p lattice-model-ernie45 --all-targets"
        " --features f16,image,paddleocr-vl",
    "ERNIE4.5 — Metal and PaddleOCR-VL tests":
        "cargo test --locked -p lattice-model-ernie45 --lib"
        " --features f16,image,metal-gpu,paddleocr-vl",
    "inference router admission Metal integration clippy":
        "cargo clippy --locked -p lattice-inference --all-targets"
        " --features serving-support,f16,metal-gpu,router-learning -- -D warnings\n"
        "cargo clippy --locked -p lattice-router --all-targets"
        " --features qwen35,serving-support,f16,metal-gpu,router-learning -- -D warnings\n"
        "cargo clippy --locked -p lattice-serve --all-targets"
        " --features f16,metal-gpu,router-learning -- -D warnings",
    "qwen35 model crate — f16 + metal-gpu clippy, isolated (no workspace unification)":
        "cargo clippy --locked -p lattice-model-qwen35 --all-targets"
        " --features f16,metal-gpu -- -D warnings",
    "qwen35 model crate — private Metal rustdoc":
        "cargo doc --locked --no-deps -p lattice-model-qwen35"
        " --features metal-gpu --document-private-items",
    "inference — ADR-092 pipeline boundary contract (metal-gpu)":
        "cargo test --locked -p lattice-inference --features metal-gpu,f16"
        " --test pipeline_boundary_contract -- --nocapture",
}
PORTABLE = (
    "tune — safetensors + inference-hook + serde (compile tests)",
    "tune — safetensors + inference-hook + serde (run lib tests)",
    "lora — safetensors codec (run lib tests)",
    "tune — LoRA validate_against rejection tests (build + run)",
    "tune — train_grad_full argument tests",
    "tune — GDN module selection guards (build + run)",
    "tune — simulated-teacher (build + run tests)",
    "inference — mixture-only LoRA list reports the served router",
    "inference — mixture clippy",
    "serve — mixture clippy",
    "router — storage and selection (CPU, no default features)",
    "inference — image decoding compiled out (CPU, no default features but qwen35)",
    "router — bootstrap publication (CPU, mixture)",
    "inference — router storage clippy (no default features)",
    "router — clippy (no default features, mixture)",
    "inference and router — router-learning clippy",
    "inference and router — router-learning without serving",
    "Router trainer artifact probe unit tests",
    "fann — no default features",
    "inference allocation sampler controls",
    "inference — R03 golden gate and allocation-arm lint (excluded from --all-targets by test = false)",
    "inference — R03 golden gate controls (no checkpoint required)",
    "inference — R03 row D allocation-arm controls (no checkpoint required)",
    "inference - CPU logprobs golden comparator controls",
    "quant — QuaRot rotated+Q4 composed forward gate",
)


class FeatureMatrixTests(unittest.TestCase):
    def test_macos_pull_request_exceptions(self):
        doc = _parse_workflow(WORKFLOW.read_text(encoding="utf-8"), WORKFLOW.name)
        steps = doc["jobs"]["feature-matrix"]["steps"]
        self.assertCountEqual(
            [step["name"] for step in steps if step.get("if") == DEFER],
            PORTABLE,
        )
        # An extra restriction written another way must also be reviewed.
        other = Counter(s["if"] for s in steps if "if" in s and s["if"] != DEFER)
        self.assertEqual(other, {
            "matrix.os == 'macos-latest'": 8,
            "matrix.os == 'ubuntu-latest'": 3,
            "runner.os == 'Linux'": 9,
        })

    def test_macos_host_checks(self):
        jobs = _parse_workflow(WORKFLOW.read_text(encoding="utf-8"), WORKFLOW.name)["jobs"]
        host = jobs["ios-cross"]
        self.assertEqual(host["runs-on"], "macos-latest")
        moved = [s for s in host["steps"] if s.get("name") in MACOS_HOST]
        self.assertCountEqual([s["name"] for s in moved], MACOS_HOST)
        for step in moved:
            self.assertNotIn("if", step)
            self.assertNotIn("continue-on-error", step)
            self.assertEqual(step["run"].strip(), MACOS_HOST[step["name"]])
            env = {"RUSTDOCFLAGS": RUSTDOCFLAGS} if "rustdoc" in step["name"] else {}
            self.assertEqual(step.get("env", {}), env)
        self.assertFalse(any(s.get("name") in MACOS_HOST for s in jobs["feature-matrix"]["steps"]))


if __name__ == "__main__":
    unittest.main()
