"""Manual retrieval check: index one FinanceBench report with the real embedding model.

Uses in-memory Qdrant (no server needed) and the configured fastembed model (default
`BAAI/bge-base-en-v1.5`, downloaded once into `--cache-dir`). Runs the report's questions from
`eval/financebench_questions.jsonl` through `DocumentStore.search` and reports whether an
evidence page is among the returned pages.

Usage::

    uv run python scripts/fetch_financebench.py        # once, downloads PDFs + questions
    uv run python scripts/try_search.py [--doc AMD_2022_10K] [--questions 3] [--top-k 5]

Not a test: needs the downloaded data and the model (network on first run).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

from qdrant_client import QdrantClient

from assistant.config import Settings
from assistant.embeddings import FastEmbedEmbedder
from assistant.rag.chunking import Chunker
from assistant.rag.pdf import extract_pages
from assistant.rag.store import DocumentStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Index one report and test retrieval.")
    parser.add_argument("--doc", default="AMD_2022_10K", help="FinanceBench doc_name")
    parser.add_argument("--questions", type=int, default=3, help="number of questions (0 = all)")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--docs-dir", type=Path, default=PROJECT_ROOT / "data" / "docs")
    parser.add_argument(
        "--questions-file",
        type=Path,
        default=PROJECT_ROOT / "eval" / "financebench_questions.jsonl",
    )
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / ".cache" / "models")
    args = parser.parse_args(argv)

    logging.getLogger("pypdf").setLevel(logging.ERROR)  # noisy "wrong pointing object" warnings
    settings = Settings(_env_file=None)  # defaults; only model/chunking values are used here

    pdf_path = args.docs_dir / f"{args.doc}.pdf"
    if not pdf_path.exists() or not args.questions_file.exists():
        print("Data missing - run scripts/fetch_financebench.py first.", file=sys.stderr)
        return 1
    with args.questions_file.open(encoding="utf-8") as fh:
        questions = [q for q in map(json.loads, fh) if q["doc_name"] == args.doc]
    if args.questions:
        questions = questions[: args.questions]

    embedder = FastEmbedEmbedder(
        settings.embedding_model, cache_dir=args.cache_dir, dimensions=settings.embedding_dimensions
    )
    t0 = time.perf_counter()
    embedder.embed_query("warm-up")  # downloads (first run) and loads the model
    t_model = time.perf_counter() - t0

    store = DocumentStore(QdrantClient(":memory:"), "try_search", embedder)
    store.ensure_collection()
    source = pdf_path.name

    t0 = time.perf_counter()
    pages = extract_pages(pdf_path)
    t_extract = time.perf_counter() - t0
    chunks = Chunker.from_settings(settings).split(source, pages)
    file_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    t0 = time.perf_counter()
    store.upsert_document(source, file_hash, chunks)
    t_index = time.perf_counter() - t0

    print(f"Model {settings.embedding_model}: load {t_model:.1f} s")
    print(
        f"{source}: {len(pages)} pages with text, {len(chunks)} chunks "
        f"(size {settings.chunk_size}/{settings.chunk_overlap}); "
        f"extract {t_extract:.1f} s, embed+upsert {t_index:.1f} s "
        f"({t_index / max(1, len(chunks)) * 1000:.0f} ms/chunk)"
    )

    hits_total = 0
    for q in questions:
        evidence_pages = sorted({e["page"] for e in q["evidence"] if e["source"] == source})
        t0 = time.perf_counter()
        hits = store.search(q["question"], top_k=args.top_k)
        t_search = (time.perf_counter() - t0) * 1000
        returned = [h.page for h in hits]
        hit = bool(set(evidence_pages) & set(returned))
        hits_total += hit
        print(f"\n[{'HIT ' if hit else 'MISS'}] {q['financebench_id']}: {q['question']}")
        print(f"  evidence pages {evidence_pages}; returned pages {returned} ({t_search:.0f} ms)")
        print(f"  scores {[round(h.score, 3) for h in hits]}")
    if questions:
        print(f"\nHit rate@{args.top_k}: {hits_total}/{len(questions)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
