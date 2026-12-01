"""Knowledge Base — a local emulation of an Amazon Bedrock Knowledge Base.

The KB is a *managed resource*, declared in config/kb_config.json:
data sources -> ingestion/sync job -> section-aware chunking -> embeddings
-> vector store -> hybrid retrieval with reranking and metadata filters.

No AWS is used. Embeddings are deterministic TF-IDF vectors (a stand-in for
a Bedrock embedding model) so the whole system is reproducible offline.
"""

import json
import math
import re
from collections import Counter
from pathlib import Path

from .corpus_data import DOCS

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "kb_config.json"

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-]*")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are",
    "when", "what", "how", "does", "do", "it", "its", "this", "that", "with",
    "as", "at", "by", "from", "be", "been", "has", "have", "can", "should",
}


def _stem(token: str) -> str:
    """Tiny deterministic stemmer so 'carries'~'carry', 'stops'~'stop'."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    # Single-letter alphabetic tokens are dropped: they are almost always
    # possessive debris ("customer's" -> "s") and poison overlap scores.
    return [
        _stem(t)
        for t in _TOKEN_RE.findall(text.lower())
        if t not in _STOPWORDS and not (len(t) == 1 and t.isalpha())
    ]


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Split a markdown document into (section_title, body) pairs."""
    sections: list[tuple[str, str]] = []
    current_title = "Overview"
    current_lines: list[str] = []
    for line in text.splitlines():
        if line.startswith("## "):
            if current_lines:
                sections.append((current_title, "\n".join(current_lines).strip()))
            current_title = line[3:].strip()
            current_lines = []
        elif line.startswith("# "):
            current_title = "Overview"
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_title, "\n".join(current_lines).strip()))
    return [(t, b) for t, b in sections if b]


def chunk_document(doc: dict, max_tokens: int, overlap_pct: int) -> list[dict]:
    """Section-aware fixed-size chunking, mirroring the KB config."""
    chunks: list[dict] = []
    overlap = max(1, int(max_tokens * overlap_pct / 100))
    for section, body in _split_sections(doc["text"]):
        tokens = body.split()
        if not tokens:
            continue
        start = 0
        idx = 0
        while start < len(tokens):
            window = tokens[start:start + max_tokens]
            chunks.append({
                "chunk_id": f"{doc['doc_id']}::{section}::{idx}",
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "section": section,
                "text": " ".join(window),
                "metadata": {
                    "doc_type": doc["doc_type"],
                    "severity": doc["severity"],
                    "region": doc["region"],
                },
            })
            if start + max_tokens >= len(tokens):
                break
            start += max_tokens - overlap
            idx += 1
    return chunks


class KnowledgeBase:
    """In-memory vector store + retrieval, built by an ingestion sync job."""

    def __init__(self, config: dict | None = None, docs: list[dict] | None = None):
        self.config = config or load_config()
        self.docs = docs if docs is not None else DOCS
        self.chunks: list[dict] = []
        self._idf: dict[str, float] = {}
        self._vectors: list[dict[str, float]] = []
        self._synced = False
        self.last_sync_job: dict | None = None

    # ---- ingestion -----------------------------------------------------
    def sync(self) -> dict:
        """Run an ingestion job: chunk, embed, index. Mirrors a Bedrock
        StartIngestionJob lifecycle (job record with counts and status)."""
        cfg = self.config["chunking"]
        self.chunks = []
        for doc in self.docs:
            self.chunks.extend(
                chunk_document(doc, cfg["max_tokens"], cfg["overlap_percentage"])
            )
        self._build_index()
        self._synced = True
        self.last_sync_job = {
            "job_id": "ingestion-job-0001",
            "status": "COMPLETE",
            "data_sources": [ds["name"] for ds in self.config["data_sources"]],
            "documents_indexed": len(self.docs),
            "chunks_created": len(self.chunks),
            "documents_failed": 0,
        }
        return self.last_sync_job

    def _build_index(self) -> None:
        doc_freq: Counter = Counter()
        tokenized: list[list[str]] = []
        for chunk in self.chunks:
            toks = tokenize(chunk["text"])
            tokenized.append(toks)
            doc_freq.update(set(toks))
        n = max(1, len(self.chunks))
        self._idf = {
            term: math.log((n + 1) / (df + 1)) + 1.0 for term, df in doc_freq.items()
        }
        self._vectors = [self._vectorize(toks) for toks in tokenized]

    def _vectorize(self, toks: list[str]) -> dict[str, float]:
        counts = Counter(toks)
        total = max(1, len(toks))
        return {
            term: (count / total) * self._idf.get(term, 1.0)
            for term, count in counts.items()
        }

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        dot = sum(v * b.get(t, 0.0) for t, v in a.items())
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    def _keyword_score(self, query_terms: list[str], chunk_idx: int) -> float:
        """BM25-lite keyword score, normalised to roughly [0, 1]."""
        toks = tokenize(self.chunks[chunk_idx]["text"])
        counts = Counter(toks)
        length = max(1, len(toks))
        score = 0.0
        for term in set(query_terms):
            tf = counts.get(term, 0)
            if tf:
                score += self._idf.get(term, 1.0) * (tf / (tf + 1.5 + length / 100.0))
        return min(1.0, score / 3.0)

    # ---- retrieval -----------------------------------------------------
    def retrieve(
        self, query: str, top_k: int | None = None, doc_type: str | None = None
    ) -> list[dict]:
        """HYBRID search (keyword + vector) with reranking, per KB config."""
        if not self._synced:
            self.sync()
        rcfg = self.config["retrieval"]
        top_k = top_k or rcfg["number_of_results"]
        q_terms = tokenize(query)
        q_vec = self._vectorize(q_terms)
        scored: list[dict] = []
        for i, chunk in enumerate(self.chunks):
            if doc_type and chunk["metadata"]["doc_type"] != doc_type:
                continue
            vec = self._cosine(q_vec, self._vectors[i])
            kw = self._keyword_score(q_terms, i)
            score = rcfg["vector_weight"] * vec + rcfg["keyword_weight"] * kw
            if rcfg["reranking"]["enabled"]:
                score += self._rerank_boost(query, q_terms, chunk)
            scored.append({**chunk, "score": round(score, 4),
                           "vector_score": round(vec, 4),
                           "keyword_score": round(kw, 4)})
        scored.sort(key=lambda c: c["score"], reverse=True)
        return scored[:top_k]

    @staticmethod
    def _rerank_boost(query: str, q_terms: list[str], chunk: dict) -> float:
        boost = 0.0
        section_terms = set(tokenize(chunk["section"]))
        if section_terms & set(q_terms):
            boost += 0.04
        if query.strip().lower() in chunk["text"].lower():
            boost += 0.04
        title_terms = set(tokenize(chunk["title"]))
        if title_terms & set(q_terms):
            boost += 0.02
        return boost

    def get_section(self, doc_id: str, section: str) -> dict | None:
        if not self._synced:
            self.sync()
        for chunk in self.chunks:
            if chunk["doc_id"] == doc_id and chunk["section"].lower() == section.lower():
                return chunk
        return None

    def status(self) -> dict:
        return {
            "knowledge_base_id": self.config["knowledge_base_id"],
            "synced": self._synced,
            "documents": len(self.docs),
            "chunks": len(self.chunks),
            "last_sync_job": self.last_sync_job,
            "retrieval_config": self.config["retrieval"],
        }
