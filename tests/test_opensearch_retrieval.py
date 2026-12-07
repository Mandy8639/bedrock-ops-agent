"""OpenSearch-shaped retrieval: modes, shaped API, adapter contract."""

import pytest

from app.kb import KnowledgeBase
from app.opensearch_retrieval import OpenSearchRetrieval

GOLD_BATTERY = "RB-101::Power check::0"
PARAPHRASE = "How long can a site keep running on battery power alone?"


@pytest.fixture(scope="module")
def backend():
    return OpenSearchRetrieval()


def test_index_settings_are_declared_and_local(backend):
    settings = backend.index_settings()
    assert settings["index"] == "network-ops-chunks"
    assert settings["settings"]["index.knn"] is True
    assert settings["documents"] == 13
    assert settings["chunks"] == 40
    assert "no OpenSearch cluster" in settings["executed"]


def test_bm25_only_ranks_exact_code_first(backend):
    top = backend.retrieve("What does alarm ALM-6200 mean?", top_k=5, mode="bm25")
    assert top[0]["chunk_id"] == "RB-105::Route limits::0"


def test_knn_only_misses_the_code_chunk(backend):
    top = backend.retrieve("What does alarm ALM-6200 mean?", top_k=5, mode="knn")
    assert top[0]["chunk_id"] == "RB-104::Alarm codes::0"
    assert [c["chunk_id"] for c in top].index("RB-105::Route limits::0") == 2


def test_hybrid_fixes_the_paraphrase_that_bm25_misses(backend):
    bm25 = backend.retrieve(PARAPHRASE, top_k=5, mode="bm25")
    hybrid = backend.retrieve(PARAPHRASE, top_k=5, mode="hybrid")
    assert bm25[0]["chunk_id"] != GOLD_BATTERY
    assert hybrid[0]["chunk_id"] == GOLD_BATTERY


def test_adapter_matches_kb_result_shape(backend):
    kb = KnowledgeBase()
    kb.sync()
    kb_keys = set(kb.retrieve("fiber cut", top_k=1)[0])
    os_keys = set(backend.retrieve("fiber cut", top_k=1)[0])
    assert kb_keys == os_keys


def test_adapter_doc_type_filter(backend):
    hits = backend.retrieve("packet loss", top_k=5, doc_type="runbook")
    assert hits and all(h["metadata"]["doc_type"] == "runbook" for h in hits)


def test_search_response_shape(backend):
    resp = backend.search({"size": 3, "query": {"match": {"text": {"query": "fiber cut"}}}})
    assert resp["timed_out"] is False
    assert resp["hits"]["total"] == {"value": 40, "relation": "eq"}
    assert len(resp["hits"]["hits"]) == 3
    hit = resp["hits"]["hits"][0]
    assert hit["_index"] == "network-ops-chunks"
    assert hit["_id"] == "RB-103::Detection::0"
    assert "_source" in hit and "_explanation" in hit
    assert "no cluster was contacted" in resp["_local_execution"]


def test_search_hybrid_clause(backend):
    body = {"size": 5, "query": {"hybrid": {"queries": [
        {"match": {"text": {"query": PARAPHRASE}}},
        {"knn": {"embedding": {"query_text": PARAPHRASE, "k": 5}}},
    ]}}}
    resp = backend.search(body)
    assert resp["hits"]["hits"][0]["_id"] == GOLD_BATTERY


def test_search_post_filter(backend):
    body = {"size": 5,
            "query": {"match": {"text": {"query": "packet loss"}}},
            "post_filter": {"term": {"doc_type": "runbook"}}}
    resp = backend.search(body)
    assert resp["hits"]["hits"]
    assert all(h["_source"]["metadata"]["doc_type"] == "runbook"
               for h in resp["hits"]["hits"])


def test_search_rejects_unknown_clause(backend):
    with pytest.raises(ValueError):
        backend.search({"query": {"fuzzy": {"text": "x"}}})


def test_search_knn_clause_requires_query_text(backend):
    with pytest.raises(ValueError):
        backend.search({"query": {"knn": {"embedding": {"vector": [0.1, 0.2]}}}})
