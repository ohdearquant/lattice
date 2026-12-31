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
            "matrix.os == 'macos-latest'": 12,
            "matrix.os == 'ubuntu-latest'": 3,
            "runner.os == 'macOS'": 3,
            "runner.os == 'Linux'": 9,
        })


if __name__ == "__main__":
    unittest.main()
