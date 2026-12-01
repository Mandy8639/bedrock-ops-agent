"""The frozen eval set is part of the test suite: 38/38 or the build is red."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_frozen_eval_passes():
    proc = subprocess.run(
        [sys.executable, "-m", "eval.run_eval"],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stdout[-2000:]
    results = json.loads((ROOT / "eval" / "results.json").read_text())
    assert results["passed"] == results["total"] == 38
