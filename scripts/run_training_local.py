"""Execute the SageMaker-shaped training job LOCALLY and record metrics.

Reads aws_pack/sagemaker_training_job.json (the declarative spec, in
SageMaker's shape) and runs the same job in-process via
app/reranker_training.py, writing aws_pack/training_metrics.json.

This does not submit anything to Amazon SageMaker — there are no AWS
credentials in this environment and the spec's RoleArn/S3Uri/InstanceType
are deliberate local placeholders. The artefact says so, in its own
"execution" and "honest_label" fields.

Usage:  .venv/bin/python scripts/run_training_local.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.reranker_training import METRICS_PATH, train_and_evaluate  # noqa: E402


def main() -> int:
    artefact = train_and_evaluate()
    METRICS_PATH.write_text(json.dumps(artefact, indent=2, sort_keys=True) + "\n")
    v = artefact["validation"]
    print(f"wrote {METRICS_PATH.relative_to(ROOT)}")
    print(f"validation queries: {v['reranker']['queries']}")
    print(f"reranker        hit@1={v['reranker']['hit_at_1']}  mrr={v['reranker']['mrr']}")
    print(f"hybrid baseline hit@1={v['hybrid_rrf_baseline']['hit_at_1']}  "
          f"mrr={v['hybrid_rrf_baseline']['mrr']}")
    print("execution: local — NOT a SageMaker run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
