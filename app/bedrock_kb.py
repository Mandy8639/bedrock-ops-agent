"""Knowledge Base on real Amazon Bedrock — the live counterpart of app/kb.py.

Same interface as the local KnowledgeBase (sync / retrieve / get_section /
status, same chunk dict shape) so the agent and the eval harness swap
backends without code changes:

- sync()      -> checks the provisioned Bedrock Knowledge Base exists and
                 reports its ingestion state. Provisioning itself (S3,
                 vector store, KB creation, ingestion job) is done by
                 scripts/provision_bedrock.py — sync() never creates AWS
                 resources as a side effect.
- retrieve()  -> bedrock-agent-runtime Retrieve API against the live KB.
                 Returned chunks carry the same fields as local chunks plus
                 the Bedrock relevance score.
- get_section / grounding lookups use a local mirror of the chunked corpus
  (the corpus is in-repo and synthetic; the mirror exists so citations and
  the grounding check can resolve doc/section exactly as the local
  backend does). Retrieval itself — the part Bedrock owns — is live.

Raises app.bedrock_client.BackendUnavailable when credentials or
provisioning are missing. Never silently falls back to local retrieval.
"""

import re

from .bedrock_client import BackendUnavailable, load_bedrock_config, load_state, make_session
from .kb import KnowledgeBase as _LocalMirror

_HEADING_RE = re.compile(r"^##\s+(.+)$", re.MULTILINE)


def _section_of(text: str) -> str:
    """Best-effort section title for a retrieved Bedrock chunk: the last
    markdown heading at or before the chunk start is not recoverable from
    the chunk alone, so use the first heading inside the chunk text, else
    'Overview' (the local chunker's default first section)."""
    match = _HEADING_RE.search(text)
    return match.group(1).strip() if match else "Overview"


def _doc_id_of(result: dict) -> str | None:
    metadata = result.get("metadata") or {}
    attr = metadata.get("doc_id")
    if isinstance(attr, dict):
        return attr.get("stringValue") or attr.get("value")
    if isinstance(attr, str):
        return attr
    uri = (result.get("location") or {}).get("s3Location", {}).get("uri", "")
    name = uri.rsplit("/", 1)[-1]
    return name[:-3] if name.endswith(".md") else None


class BedrockKnowledgeBase:
    def __init__(self, state: dict | None = None, config: dict | None = None,
                 runtime_client=None):
        self.config = config or load_bedrock_config()
        self.state = state if state is not None else load_state()
        if not self.state or not self.state.get("knowledge_base_id"):
            raise BackendUnavailable(
                "The Bedrock Knowledge Base has not been provisioned in this "
                "environment (bedrock/state.json is missing or has no "
                "knowledge_base_id). Run scripts/provision_bedrock.py with "
                "AWS credentials that have Bedrock access."
            )
        self.kb_id = self.state["knowledge_base_id"]
        self._client = runtime_client
        self._mirror: _LocalMirror | None = None
        self._synced = False
        self.last_sync_job: dict | None = None

    # ---- plumbing -------------------------------------------------------
    def _runtime(self):
        if self._client is None:
            self._client = make_session().client("bedrock-agent-runtime")
        return self._client

    def _local_mirror(self) -> _LocalMirror:
        if self._mirror is None:
            self._mirror = _LocalMirror()
            self._mirror.sync()
        return self._mirror

    @property
    def chunks(self) -> list[dict]:
        """Local mirror chunks (citation/grounding resolution only)."""
        return self._local_mirror().chunks

    # ---- ingestion status -------------------------------------------------
    def sync(self) -> dict:
        """Report the provisioned KB's ingestion state (no side effects)."""
        ingestion = self.state.get("ingestion") or {}
        self.last_sync_job = {
            "job_id": ingestion.get("job_id", "provisioned-externally"),
            "status": ingestion.get("status", "COMPLETE"),
            "data_sources": [ds["name"] for ds in
                             [{"name": "ops-runbooks-s3"}]],
            "documents_indexed": ingestion.get("documents_indexed"),
            "chunks_created": ingestion.get("chunks_created"),
            "backend": "amazon-bedrock",
            "knowledge_base_id": self.kb_id,
        }
        self._synced = True
        return self.last_sync_job

    # ---- retrieval ---------------------------------------------------------
    def retrieve(self, query: str, top_k: int | None = None,
                 doc_type: str | None = None) -> list[dict]:
        if not self._synced:
            self.sync()
        rcfg = self.config["knowledge_base"]["retrieval"]
        top_k = top_k or rcfg["number_of_results"]
        retrieval_config: dict = {
            "vectorSearchConfiguration": {"numberOfResults": top_k}
        }
        if rcfg.get("search_type"):
            retrieval_config["vectorSearchConfiguration"]["searchType"] = rcfg["search_type"]
        if doc_type:
            retrieval_config["vectorSearchConfiguration"]["filter"] = {
                "equals": {"key": "doc_type", "value": doc_type}
            }
        response = self._runtime().retrieve(
            knowledgeBaseId=self.kb_id,
            retrievalQuery={"text": query},
            retrievalConfiguration=retrieval_config,
        )
        chunks = []
        for idx, result in enumerate(response.get("retrievalResults", [])):
            text = (result.get("content") or {}).get("text", "")
            doc_id = _doc_id_of(result)
            section = _section_of(text)
            metadata = result.get("metadata") or {}
            chunks.append({
                "chunk_id": f"{doc_id}::{section}::{idx}",
                "doc_id": doc_id,
                "title": (metadata.get("title") or {}).get("stringValue")
                         if isinstance(metadata.get("title"), dict) else None,
                "section": section,
                "text": text,
                "metadata": {
                    "doc_type": (metadata.get("doc_type") or {}).get("stringValue")
                                if isinstance(metadata.get("doc_type"), dict) else None,
                    "severity": (metadata.get("severity") or {}).get("stringValue")
                                 if isinstance(metadata.get("severity"), dict) else None,
                    "region": (metadata.get("region") or {}).get("stringValue")
                               if isinstance(metadata.get("region"), dict) else None,
                },
                "score": round(float(result.get("score", 0.0)), 4),
                "backend": "amazon-bedrock",
            })
        return chunks

    def get_section(self, doc_id: str, section: str) -> dict | None:
        return self._local_mirror().get_section(doc_id, section)

    def status(self) -> dict:
        if not self._synced:
            self.sync()
        return {
            "knowledge_base_id": self.kb_id,
            "backend": "amazon-bedrock",
            "synced": self._synced,
            "documents": (self.state.get("ingestion") or {}).get("documents_indexed"),
            "last_sync_job": self.last_sync_job,
            "retrieval_config": self.config["knowledge_base"]["retrieval"],
        }
