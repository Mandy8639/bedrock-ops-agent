"""Golden-hash lock for the frozen eval set.

eval/golden_hashes.json records the sha256 of eval/cases.json (the frozen
set itself) and of the local eval/results.json (the local backend's golden
output). Both eval runners verify the cases hash before running, and CI
verifies both hashes as a gate: a changed case or a changed local golden
fails the build instead of silently re-baselining.

The hash is of the file bytes, so formatting changes count as changes —
that is deliberate for a frozen set.
"""

import hashlib
import json
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
GOLDEN_PATH = EVAL_DIR / "golden_hashes.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_golden() -> dict:
    return json.loads(GOLDEN_PATH.read_text())


def verify_cases_hash() -> str:
    """Return the cases.json sha256, or raise RuntimeError if it drifted."""
    golden = load_golden()
    actual = sha256_file(EVAL_DIR / "cases.json")
    expected = golden["files"]["eval/cases.json"]["sha256"]
    if actual != expected:
        raise RuntimeError(
            "Frozen eval set drift detected: eval/cases.json sha256 is "
            f"{actual}, golden is {expected}. The set is frozen — change "
            "cases only with a version bump, a README note, and a golden "
            "hash update."
        )
    return actual


def verify_local_results_hash() -> str:
    golden = load_golden()
    actual = sha256_file(EVAL_DIR / "results.json")
    expected = golden["files"]["eval/results.json"]["sha256"]
    if actual != expected:
        raise RuntimeError(
            "Local golden output drift: eval/results.json sha256 is "
            f"{actual}, golden is {expected}. If the local backend changed "
            "intentionally, re-run the local eval, review the diff, and "
            "update the golden hash with a README note."
        )
    return actual
