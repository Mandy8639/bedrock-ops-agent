"""Local training run for the SageMaker-shaped reranker job.

aws_pack/sagemaker_training_job.json declares a training job + endpoint
config in Amazon SageMaker's shape. THIS module is the local stand-in for
that job: it reads the spec's channels, hyperparameters and split rule
and executes the same job in-process — generate data, train, validate,
record metrics. It was NOT run on SageMaker; no AWS API is called and the
spec's RoleArn / S3Uri / InstanceType values are deliberate local
placeholders (see the spec's "_execution" block).

The model is a pointwise logistic-regression reranker over retrieval
features (BM25, kNN cosine, section/title overlap, exact-phrase,
chunk length), trained on pseudo-queries generated from the corpus
itself: for each chunk, one query from its document title + section
heading and one from its most distinctive sentence. The chunk a query
was generated from is its relevance label. The split is by chunk
(sha256 bucket), so no chunk appears in both channels — the standard
leakage guard, kept even for synthetic data.

Everything is deterministic (zero-init weights, full-batch gradient
descent, fixed seed recorded in the spec): re-running reproduces the
committed metrics artefact byte for byte.
"""

import hashlib
import json
import math
import re
from pathlib import Path

from .kb import tokenize
from .opensearch_retrieval import OpenSearchRetrieval

ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = ROOT / "aws_pack" / "sagemaker_training_job.json"
METRICS_PATH = ROOT / "aws_pack" / "training_metrics.json"

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]")
FEATURES = [
    "bm25_norm", "knn_cosine", "section_overlap", "title_overlap",
    "exact_phrase", "chunk_length",
]


def load_spec() -> dict:
    return json.loads(SPEC_PATH.read_text())


def spec_sha256() -> str:
    return hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest()


def _split_bucket(chunk_id: str) -> float:
    digest = hashlib.sha256(chunk_id.encode()).hexdigest()
    return (int(digest[:8], 16) % 1000) / 1000.0


def _distinctive_sentence(backend: OpenSearchRetrieval, chunk: dict) -> str:
    best, best_score = "", -1.0
    for sentence in _SENTENCE_RE.findall(chunk["text"]):
        toks = tokenize(sentence)
        if len(toks) < 4:
            continue
        score = sum(backend._idf.get(t, 0.0) for t in set(toks)) / len(set(toks))
        if score > best_score:
            best, best_score = sentence.strip().rstrip("."), score
    return best


def generate_queries(backend: OpenSearchRetrieval) -> list[dict]:
    """Two pseudo-queries per chunk, labelled with their source chunk."""
    queries = []
    for chunk in backend.chunks:
        queries.append({
            "query": f"{chunk['title']} {chunk['section']}",
            "kind": "title_section",
            "source_chunk": chunk["chunk_id"],
            "split": "train" if _split_bucket(chunk["chunk_id"]) < 0.70 else "validation",
        })
        sentence = _distinctive_sentence(backend, chunk)
        if sentence:
            queries.append({
                "query": sentence,
                "kind": "distinctive_sentence",
                "source_chunk": chunk["chunk_id"],
                "split": "train" if _split_bucket(chunk["chunk_id"]) < 0.70 else "validation",
            })
    return queries


def _features(backend: OpenSearchRetrieval, query: str, chunk_idx: int,
              bm25: list[float], cosine: list[float]) -> list[float]:
    chunk = backend.chunks[chunk_idx]
    q_tokens = set(tokenize(query))
    denom = max(1, len(q_tokens))
    section_overlap = len(q_tokens & set(tokenize(chunk["section"]))) / denom
    title_overlap = len(q_tokens & set(tokenize(chunk["title"]))) / denom
    exact = 1.0 if query.strip().lower() in chunk["text"].lower() else 0.0
    length = min(1.0, len(backend._toks[chunk_idx]) / 200.0)
    return [
        bm25[chunk_idx] / (bm25[chunk_idx] + 8.0),
        cosine[chunk_idx],
        section_overlap,
        title_overlap,
        exact,
        length,
    ]


def _sigmoid(z: float) -> float:
    if z < -35:
        return 0.0
    if z > 35:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def train_and_evaluate() -> dict:
    """Execute the spec locally; return the metrics artefact dict."""
    spec = load_spec()
    job = spec["CreateTrainingJob"]
    hp = {k: v for k, v in job["HyperParameters"].items()}
    epochs, lr, l2 = int(hp["epochs"]), float(hp["learning_rate"]), float(hp["l2"])

    backend = OpenSearchRetrieval()
    queries = generate_queries(backend)
    n_chunks = len(backend.chunks)
    chunk_index = {c["chunk_id"]: i for i, c in enumerate(backend.chunks)}

    # Precompute per-query score vectors once (features reuse them).
    per_query = []
    for q in queries:
        bm25 = backend._bm25_scores(q["query"])
        cosine = backend._knn_scores(q["query"])
        feats = [
            _features(backend, q["query"], i, bm25, cosine) for i in range(n_chunks)
        ]
        per_query.append((q, feats))

    train_rows = [
        (feats[i], 1.0 if backend.chunks[i]["chunk_id"] == q["source_chunk"] else 0.0)
        for q, feats in per_query if q["split"] == "train"
        for i in range(n_chunks)
    ]

    weights = [0.0] * len(FEATURES)
    bias = 0.0
    for _ in range(epochs):
        grad_w = [0.0] * len(FEATURES)
        grad_b = 0.0
        for feats, label in train_rows:
            pred = _sigmoid(bias + sum(w * x for w, x in zip(weights, feats)))
            err = pred - label
            for j, x in enumerate(feats):
                grad_w[j] += err * x
            grad_b += err
        n = max(1, len(train_rows))
        weights = [
            w - lr * (grad_w[j] / n + l2 * w) for j, w in enumerate(weights)
        ]
        bias -= lr * grad_b / n

    def _rank_metrics(split: str, scorer) -> dict:
        hits, rr_total, count = 0, 0.0, 0
        for q, feats in per_query:
            if q["split"] != split:
                continue
            count += 1
            order = scorer(q, feats)
            rank = order.index(chunk_index[q["source_chunk"]]) + 1
            if rank == 1:
                hits += 1
            rr_total += 1.0 / rank
        return {
            "queries": count,
            "hit_at_1": round(hits / count, 4) if count else 0.0,
            "mrr": round(rr_total / count, 4) if count else 0.0,
        }

    reranker_metrics = _rank_metrics(
        "validation",
        lambda q, feats: sorted(
            range(n_chunks),
            key=lambda i: -_sigmoid(bias + sum(w * x for w, x in zip(weights, feats[i]))),
        ),
    )

    def _hybrid_order(q, _feats):
        ranked = backend.retrieve(q["query"], top_k=n_chunks, mode="hybrid")
        return [chunk_index[c["chunk_id"]] for c in ranked]

    baseline_metrics = _rank_metrics("validation", _hybrid_order)

    return {
        "artefact": "aws_pack/training_metrics.json",
        "generated_by": "scripts/run_training_local.py (app/reranker_training.py)",
        "execution": "local run following aws_pack/sagemaker_training_job.json — NOT a SageMaker run",
        "spec": {
            "path": "aws_pack/sagemaker_training_job.json",
            "sha256": spec_sha256(),
            "training_job_name": job["TrainingJobName"],
            "endpoint_config_name": spec["CreateEndpointConfig"]["EndpointConfigName"],
        },
        "dataset": {
            "chunks": n_chunks,
            "queries_total": len(queries),
            "train_queries": sum(1 for q in queries if q["split"] == "train"),
            "validation_queries": sum(1 for q in queries if q["split"] == "validation"),
            "split_rule": hp["split_rule"],
            "query_generation": "per chunk: document title + section heading, and the "
                                "chunk's most distinctive sentence (highest mean BM25 idf); "
                                "the source chunk is the relevance label",
            "note": "Pseudo-queries are generated from the corpus itself; the metrics "
                    "measure this local pipeline only and say nothing about real user queries.",
        },
        "features": FEATURES,
        "hyperparameters": {
            "epochs": epochs, "learning_rate": lr, "l2": l2, "seed": int(hp["seed"]),
        },
        "weights": {
            "bias": round(bias, 6),
            **{name: round(w, 6) for name, w in zip(FEATURES, weights)},
        },
        "validation": {
            "reranker": reranker_metrics,
            "hybrid_rrf_baseline": baseline_metrics,
        },
        "honest_label": "Trained and evaluated locally in-process. Not trained on "
                        "SageMaker, not deployed to an endpoint, and the corpus is "
                        "synthetic. The SageMaker-shaped spec declares the job; this "
                        "artefact records what the local run measured.",
    }
