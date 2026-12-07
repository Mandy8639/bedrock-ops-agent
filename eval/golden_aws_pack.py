"""Golden-hash lock for the AWS Pack frozen eval set (eval_aws_pack).

eval/golden_hashes_aws_pack.json records the sha256 of
eval/cases_aws_pack.json (the frozen set) and of
eval/results_aws_pack.json (the golden output). This is a SEPARATE lock
from eval/golden.py: the original 38-case suite and its golden file are
untouched by the AWS Pack. CI verifies both locks — a changed case or a
changed golden output fails the build instead of silently re-baselining.

The hash is of the file bytes, so formatting changes count as changes —
that is deliberate for a frozen set.
"""

import hashlib
import json
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
GOLDEN_PATH = EVAL_DIR / "golden_hashes_aws_pack.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_golden() -> dict:
    return json.loads(GOLDEN_PATH.read_text())


def verify_aws_pack_cases_hash() -> str:
    """Return the cases_aws_pack.json sha256, or raise if it drifted."""
    golden = load_golden()
    actual = sha256_file(EVAL_DIR / "cases_aws_pack.json")
    expected = golden["files"]["eval/cases_aws_pack.json"]["sha256"]
    if actual != expected:
        raise RuntimeError(
            "Frozen eval set drift detected: eval/cases_aws_pack.json sha256 is "
            f"{actual}, golden is {expected}. The set is frozen — change "
            "cases only with a version bump, a README note, and a golden "
            "hash update."
        )
    return actual


def verify_aws_pack_results_hash() -> str:
    golden = load_golden()
    actual = sha256_file(EVAL_DIR / "results_aws_pack.json")
    expected = golden["files"]["eval/results_aws_pack.json"]["sha256"]
    if actual != expected:
        raise RuntimeError(
            "AWS Pack golden output drift: eval/results_aws_pack.json sha256 is "
            f"{actual}, golden is {expected}. If the AWS Pack changed "
            "intentionally, re-run the eval, review the diff, and update "
            "the golden hash with a README note."
        )
    return actual
