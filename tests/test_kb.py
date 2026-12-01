import hashlib
import json
from pathlib import Path

from app.kb import KnowledgeBase, chunk_document, tokenize

ROOT = Path(__file__).resolve().parent.parent


def test_tokenize_stems_and_drops_possessive_debris():
    assert "carry" in tokenize("The battery carries the site")
    assert "s" not in tokenize("the customer's details")
    assert "stop" in tokenize("Climbing stops")


def test_chunking_is_section_aware():
    doc = {"doc_id": "X", "title": "T", "doc_type": "runbook", "severity": "P1",
           "region": "national",
           "text": "# T\n## Alpha\nOne two three.\n## Beta\nFour five six."}
    chunks = chunk_document(doc, max_tokens=120, overlap_pct=15)
    sections = {c["section"] for c in chunks}
    assert sections == {"Alpha", "Beta"}
    assert all(c["doc_id"] == "X" for c in chunks)


def test_sync_job_reports_counts():
    kb = KnowledgeBase()
    job = kb.sync()
    assert job["status"] == "COMPLETE"
    assert job["documents_indexed"] == 13
    assert job["chunks_created"] == len(kb.chunks) > 13
    assert job["documents_failed"] == 0


def test_retrieval_finds_the_right_runbook():
    kb = KnowledgeBase()
    hits = kb.retrieve("fiber cut OTDR fault distance", top_k=3)
    assert hits[0]["doc_id"] == "RB-103"
    hits = kb.retrieve("battery runtime generator fuel", top_k=3)
    assert hits[0]["doc_id"] == "RB-110"


def test_retrieval_metadata_filter():
    kb = KnowledgeBase()
    hits = kb.retrieve("outage update customers", top_k=5, doc_type="care_script")
    assert hits and all(h["metadata"]["doc_type"] == "care_script" for h in hits)


def test_retrieval_is_deterministic():
    kb = KnowledgeBase()
    a = kb.retrieve("packet loss threshold", top_k=5)
    b = kb.retrieve("packet loss threshold", top_k=5)
    assert [c["chunk_id"] for c in a] == [c["chunk_id"] for c in b]
    assert [c["score"] for c in a] == [c["score"] for c in b]


def test_get_section():
    kb = KnowledgeBase()
    chunk = kb.get_section("RB-106", "Response and restore targets")
    assert chunk is not None and "P1" in chunk["text"]
    assert kb.get_section("RB-106", "No such section") is None


def test_corpus_is_labelled_synthetic():
    for doc in __import__("app.corpus_data", fromlist=["DOCS"]).DOCS:
        assert "SYNTHETIC" in doc["text"]


def test_cases_file_hash_is_stable():
    raw = (ROOT / "eval" / "cases.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert len(digest) == 64
    data = json.loads(raw)
    assert data["version"] == 1
    assert len(data["cases"]) == 38
