"""Golden-hash lock: the frozen eval set and the local golden output must
match eval/golden_hashes.json, or the build is red (CI gate, R40)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.golden import verify_cases_hash, verify_local_results_hash  # noqa: E402


def test_cases_hash_matches_golden():
    assert verify_cases_hash()


def test_local_results_hash_matches_golden():
    assert verify_local_results_hash()
