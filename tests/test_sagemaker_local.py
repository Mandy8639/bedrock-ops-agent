"""SageMaker-shaped training artefact: spec shape, labels, determinism."""

import json
from pathlib import Path

from app.reranker_training import METRICS_PATH, SPEC_PATH, load_spec, train_and_evaluate

ROOT = Path(__file__).resolve().parent.parent


def test_spec_has_sagemaker_shape():
    spec = load_spec()
    job = spec["CreateTrainingJob"]
    for key in ("TrainingJobName", "AlgorithmSpecification", "InputDataConfig",
                "OutputDataConfig", "ResourceConfig", "HyperParameters",
                "StoppingCondition", "RoleArn"):
        assert key in job, key
    channels = {c["ChannelName"] for c in job["InputDataConfig"]}
    assert channels == {"train", "validation"}
    endpoint = spec["CreateEndpointConfig"]
    assert endpoint["ProductionVariants"][0]["ModelName"]


def test_spec_is_honestly_labelled_local():
    spec = load_spec()
    job = spec["CreateTrainingJob"]
    assert spec["_execution"]["executed_on_sagemaker"] is False
    assert job["ResourceConfig"]["InstanceType"] == "local.cpu"
    assert job["RoleArn"].startswith("local://")
    for channel in job["InputDataConfig"]:
        assert channel["DataSource"]["S3DataSource"]["S3Uri"].startswith("local://")


def test_metrics_artefact_matches_a_fresh_local_run():
    """The committed artefact is exactly what the local run produces —
    retraining in the test must reproduce it, or the artefact is stale."""
    committed = json.loads(METRICS_PATH.read_text())
    fresh = train_and_evaluate()
    assert fresh == committed


def test_metrics_record_measured_values():
    metrics = json.loads(METRICS_PATH.read_text())
    assert metrics["execution"].startswith("local run")
    assert "NOT a SageMaker run" in metrics["execution"]
    v = metrics["validation"]
    assert v["reranker"]["queries"] == v["hybrid_rrf_baseline"]["queries"] == 24
    assert v["reranker"]["hit_at_1"] > v["hybrid_rrf_baseline"]["hit_at_1"]
    assert metrics["dataset"]["train_queries"] + metrics["dataset"]["validation_queries"] \
        == metrics["dataset"]["queries_total"]


def test_spec_path_is_the_one_the_metrics_reference():
    metrics = json.loads(METRICS_PATH.read_text())
    assert metrics["spec"]["path"] == "aws_pack/sagemaker_training_job.json"
    assert SPEC_PATH == ROOT / "aws_pack" / "sagemaker_training_job.json"
