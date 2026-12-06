"""Export the in-repo corpus to Bedrock-KB-ready S3 objects (local step).

Each document becomes one markdown object plus a Bedrock metadata sidecar
(<key>.metadata.json) carrying doc_id / title / doc_type / severity /
region — the attributes the Bedrock backend filters and cites on, exactly
like the local KB's chunk metadata. Chunk-level attributes (section,
chunk_index) are derived at retrieval time from the markdown headings,
mirroring the local section-aware chunker.

Usage:
  .venv/bin/python scripts/export_corpus.py [--out DIR]
Writes to bedrock/corpus_export/ by default (git-ignored). Uploading these
objects to S3 is part of provisioning (scripts/provision_bedrock.py).
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.corpus_data import DOCS  # noqa: E402


def export_corpus(out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for doc in DOCS:
        key = f"{doc['doc_id']}.md"
        (out_dir / key).write_text(doc["text"])
        metadata = {
            "metadataAttributes": {
                "doc_id": {"value": {"type": "STRING", "stringValue": doc["doc_id"]}},
                "title": {"value": {"type": "STRING", "stringValue": doc["title"]}},
                "doc_type": {"value": {"type": "STRING", "stringValue": doc["doc_type"]}},
                "severity": {"value": {"type": "STRING", "stringValue": doc["severity"]}},
                "region": {"value": {"type": "STRING", "stringValue": doc["region"]}},
            }
        }
        (out_dir / f"{key}.metadata.json").write_text(json.dumps(metadata, indent=2))
        written.append({"doc_id": doc["doc_id"], "key": key})
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "bedrock" / "corpus_export"))
    args = parser.parse_args()
    written = export_corpus(Path(args.out))
    print(f"exported {len(written)} documents to {args.out}")
    for row in written:
        print(f"  {row['doc_id']} -> {row['key']} (+ .metadata.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
