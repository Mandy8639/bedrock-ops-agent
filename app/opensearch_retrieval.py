"""OpenSearch-shaped retrieval — a LOCAL implementation in the shape of
Amazon OpenSearch Service hybrid search, over the same corpus as the KB.

What this is:
  - An index over the KnowledgeBase's chunks with OpenSearch-style index
    settings (config/aws_pack_config.json), a `search()` API that accepts
    OpenSearch-shaped query bodies (`match`, `knn`, `hybrid`) and returns
    OpenSearch-shaped responses (`hits.hits[]._score`, `_source`, ...).
  - Hybrid search = Okapi BM25 lexical scoring (the `match` clause) plus
    kNN cosine similarity over the KB's TF-IDF vectors (the local embedding
    stand-in — there is no neural embedding model here), fused with
    reciprocal rank fusion.
  - A `retrieve()` adapter with the same signature and result shape as
    KnowledgeBase.retrieve, so the agent's grounded-answer pipeline runs
    against either backend unchanged.

What this is NOT: there is no OpenSearch cluster, no AWS account and no
network call. "OpenSearch-shaped" means the shapes and semantics mirror
the service; the execution is in-process and local. One deliberate
deviation: the `knn` clause takes `query_text` instead of a raw vector,
because this repo's embeddings are TF-IDF vectors derived from text —
supplying a vector would require embedding the query with the same model,
which is exactly what passing the text does here.
"""

import json
import math
import time
from collections import Counter
from pathlib import Path

from .kb import KnowledgeBase, tokenize

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "aws_pack_config.json"


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


class OpenSearchRetrieval:
    """BM25 + kNN index over the KB corpus, with an OpenSearch-shaped API."""

    def __init__(self, kb: KnowledgeBase | None = None, config: dict | None = None):
        self.config = config or load_config()
        self.kb = kb or KnowledgeBase()
        self.kb.sync()
        self._build_index()

    # ---- index -----------------------------------------------------------
    def _build_index(self) -> None:
        self.chunks = self.kb.chunks
        self._toks = [tokenize(c["text"]) for c in self.chunks]
        n = max(1, len(self.chunks))
        self._avgdl = sum(len(t) for t in self._toks) / n
        df: Counter = Counter()
        for toks in self._toks:
            df.update(set(toks))
        # Okapi BM25 idf (non-negative form, as used by Lucene/OpenSearch).
        self._idf = {
            t: math.log(1.0 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()
        }

    def sync(self) -> dict:
        job = self.kb.sync()
        self._build_index()
        return job

    def get_section(self, doc_id: str, section: str) -> dict | None:
        return self.kb.get_section(doc_id, section)

    def index_settings(self) -> dict:
        cfg = self.config["opensearch"]
        return {
            "index": cfg["index_name"],
            "settings": cfg["settings"],
            "documents": len({c["doc_id"] for c in self.chunks}),
            "chunks": len(self.chunks),
            "executed": "locally in-process — no OpenSearch cluster exists",
        }

    # ---- scoring ---------------------------------------------------------
    def _bm25_scores(self, query: str) -> list[float]:
        cfg = self.config["opensearch"]["bm25"]
        k1, b = cfg["k1"], cfg["b"]
        q_terms = set(tokenize(query))
        scores: list[float] = []
        for toks in self._toks:
            counts = Counter(toks)
            dl = max(1, len(toks))
            score = 0.0
            for term in q_terms:
                f = counts.get(term, 0)
                if f:
                    denom = f + k1 * (1.0 - b + b * dl / self._avgdl)
                    score += self._idf.get(term, 0.0) * (f * (k1 + 1.0)) / denom
            scores.append(score)
        return scores

    def _knn_scores(self, query: str) -> list[float]:
        q_vec = self.kb._vectorize(tokenize(query))
        return [self.kb._cosine(q_vec, v) for v in self.kb._vectors]

    @staticmethod
    def _ranks(order: list[int]) -> dict[int, int]:
        return {idx: rank + 1 for rank, idx in enumerate(order)}

    def _rank(self, query: str, mode: str, candidates: list[int]) -> list[tuple[int, float, float, float]]:
        """Return [(chunk_idx, fused_score, bm25, cosine)] in ranked order.

        mode: "bm25" (match only), "knn" (vector only) or "hybrid" (RRF).
        The fused score is on a [0, 1]-ish scale: for hybrid it blends the
        RRF rank strength with the chunk's absolute cosine so downstream
        relevance thresholds keep their meaning (pure RRF scores are
        rank-only and would make every query look maximally relevant).
        """
        bm25 = self._bm25_scores(query)
        cosine = self._knn_scores(query)
        if mode == "bm25":
            order = sorted(candidates, key=lambda i: -bm25[i])
            fused = {i: bm25[i] / (bm25[i] + 8.0) for i in candidates}
        elif mode == "knn":
            order = sorted(candidates, key=lambda i: -cosine[i])
            fused = {i: cosine[i] for i in candidates}
        elif mode == "hybrid":
            k = self.config["opensearch"]["fusion"]["rank_constant"]
            bm25_rank = self._ranks(sorted(candidates, key=lambda i: -bm25[i]))
            knn_rank = self._ranks(sorted(candidates, key=lambda i: -cosine[i]))
            rrf = {
                i: 1.0 / (k + bm25_rank[i]) + 1.0 / (k + knn_rank[i])
                for i in candidates
            }
            order = sorted(candidates, key=lambda i: -rrf[i])
            max_rrf = 2.0 / (k + 1)
            fused = {
                i: 0.5 * cosine[i] + 0.5 * (rrf[i] / max_rrf) for i in candidates
            }
        else:
            raise ValueError(f"unknown retrieval mode: {mode!r}")
        return [(i, fused[i], bm25[i], cosine[i]) for i in order]

    # ---- OpenSearch-shaped search API -------------------------------------
    def search(self, body: dict) -> dict:
        """Execute an OpenSearch-shaped query body; return the shaped response.

        Supported query clauses: `match` (BM25), `knn` (vector), `hybrid`
        (both, RRF-fused). Optional top-level `post_filter`:
        {"term": {"doc_type": "..."}} filters on chunk metadata.
        """
        started = time.perf_counter()
        size = int(body.get("size", 5))
        query = body.get("query", {})
        mode, text = self._parse_query(query)
        candidates = list(range(len(self.chunks)))
        post_filter = body.get("post_filter", {})
        term = post_filter.get("term", {}) if isinstance(post_filter, dict) else {}
        if term:
            candidates = [
                i for i in candidates
                if all(self.chunks[i]["metadata"].get(k) == v for k, v in term.items())
            ]
        ranked = self._rank(text, mode, candidates)
        hits = []
        for idx, fused, bm25, cosine in ranked[:size]:
            chunk = self.chunks[idx]
            hits.append({
                "_index": self.config["opensearch"]["index_name"],
                "_id": chunk["chunk_id"],
                "_score": round(fused, 4),
                "_source": {
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "title": chunk["title"],
                    "section": chunk["section"],
                    "text": chunk["text"],
                    "metadata": chunk["metadata"],
                },
                "_explanation": {
                    "mode": mode,
                    "bm25": round(bm25, 4),
                    "knn_cosine": round(cosine, 4),
                },
            })
        return {
            "took": int((time.perf_counter() - started) * 1000),
            "timed_out": False,
            "_shards": {"total": self.config["opensearch"]["settings"]["number_of_shards"],
                        "successful": self.config["opensearch"]["settings"]["number_of_shards"],
                        "skipped": 0, "failed": 0},
            "hits": {
                "total": {"value": len(ranked), "relation": "eq"},
                "max_score": hits[0]["_score"] if hits else None,
                "hits": hits,
            },
            "_local_execution": "in-process stand-in for OpenSearch; no cluster was contacted",
        }

    @staticmethod
    def _parse_query(query: dict) -> tuple[str, str]:
        if "hybrid" in query:
            texts = []
            for clause in query["hybrid"].get("queries", []):
                _, text = OpenSearchRetrieval._parse_query(clause)
                texts.append(text)
            if not texts:
                raise ValueError("hybrid query has no subqueries")
            return "hybrid", texts[0]
        if "match" in query:
            match = query["match"]
            field = next(iter(match.values()))
            text = field["query"] if isinstance(field, dict) else str(field)
            return "bm25", text
        if "knn" in query:
            knn = query["knn"]
            field = next(iter(knn.values()))
            text = field.get("query_text") if isinstance(field, dict) else None
            if text is None:
                raise ValueError(
                    "knn clause needs query_text (this local stand-in derives "
                    "the TF-IDF vector from text instead of taking a raw vector)"
                )
            return "knn", text
        raise ValueError(f"unsupported query clause: {sorted(query) or 'empty'}")

    # ---- KB-compatible adapter ---------------------------------------------
    def retrieve(
        self, query: str, top_k: int | None = None, doc_type: str | None = None,
        mode: str = "hybrid",
    ) -> list[dict]:
        """Same contract as KnowledgeBase.retrieve: chunk dicts plus scores.

        mode defaults to "hybrid"; "bm25"/"knn" expose the single-signal
        rankings the hybrid is compared against.
        """
        top_k = top_k or self.kb.config["retrieval"]["number_of_results"]
        candidates = [
            i for i, c in enumerate(self.chunks)
            if not doc_type or c["metadata"]["doc_type"] == doc_type
        ]
        ranked = self._rank(query, mode, candidates)
        return [
            {
                **self.chunks[i],
                "score": round(fused, 4),
                "vector_score": round(cosine, 4),
                "keyword_score": round(bm25 / (bm25 + 8.0), 4),
            }
            for i, fused, bm25, cosine in ranked[:top_k]
        ]
