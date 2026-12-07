"""Golden-hash lock for the AWS Pack suite: the frozen case set and its
golden output must match eval/golden_hashes_aws_pack.json (CI gate, R40).
Separate from the original suite's lock in eval/golden_hashes.json."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.golden_aws_pack import (  # noqa: E402
    verify_aws_pack_cases_hash,
    verify_aws_pack_results_hash,
)


def test_aws_pack_cases_hash_matches_golden():
    assert verify_aws_pack_cases_hash()


def test_aws_pack_results_hash_matches_golden():
    assert verify_aws_pack_results_hash()
