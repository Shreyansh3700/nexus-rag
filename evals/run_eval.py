"""Run the retrieval eval against a live Nexus stack.

Two steps:

    ingest  Sign up (or log in) an eval user through the API, upload every eval
            document into one chat session, and wait until all are 'ready'.
            Writes evals/results/state.json with the user and session IDs.

    run     For each question in dataset.json, retrieve with each mode and
            score the results. Prints a summary table and writes a JSON report
            to evals/results/.

Modes (all scoped to the eval user's session, same filter as production):
    dense          dense vector search only
    bm25           Milvus BM25 sparse search only
    hybrid         dense + BM25 fused with RRF (production path when the reranker is off or fails)
    hybrid_rerank  hybrid top RERANKER_CANDIDATE_K, then cross-encoder (production default)
    hybrid@cand    hybrid top RERANKER_CANDIDATE_K, unreranked: the ceiling for the reranker

The run step imports the Nexus retrieval code, so run it where the app's
settings resolve (inside the API container is easiest):

    docker compose run --rm --no-deps -v ./evals:/app/evals chatbot \
        python evals/run_eval.py ingest --api-url http://chatbot:8000
    docker compose run --rm --no-deps -v ./evals:/app/evals chatbot \
        python evals/run_eval.py run
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EVALS_DIR = ROOT / "evals"
RESULTS_DIR = EVALS_DIR / "results"
STATE_FILE = RESULTS_DIR / "state.json"
DOC_DIRS = [EVALS_DIR / "docs" / "public", EVALS_DIR / "docs" / "own"]
NOT_EVAL_DOCS = {"fastapi_LICENSE.txt"}

from check_dataset import normalize  # noqa: E402  (same matching rule as the checker)


# --------------------------------------------------------------------------- #
# ingest
# --------------------------------------------------------------------------- #
def eval_documents() -> list[Path]:
    files = []
    for directory in DOC_DIRS:
        files.extend(
            path
            for path in sorted(directory.iterdir())
            if path.is_file() and path.name not in NOT_EVAL_DOCS
        )
    return files


def ingest(api_url: str, email: str, password: str, session_id: str, timeout: float) -> int:
    import httpx

    files = eval_documents()
    if not files:
        print("No documents found. Run download_docs.py and build_handbook.py first.")
        return 1

    with httpx.Client(base_url=api_url, timeout=120) as client:
        response = client.post("/auth/signup", json={"email": email, "password": password})
        if response.status_code == 409:  # already registered
            response = client.post("/auth/login", json={"email": email, "password": password})
        response.raise_for_status()
        auth = response.json()
        headers = {"Authorization": f"Bearer {auth['access_token']}"}
        user_id = auth["user"]["id"]
        print(f"user {email} id={user_id} session={session_id}")

        handles = [path.open("rb") for path in files]
        try:
            response = client.post(
                "/documents/upload",
                headers=headers,
                data={"session_id": session_id},
                files=[("files", (path.name, handle)) for path, handle in zip(files, handles)],
            )
        finally:
            for handle in handles:
                handle.close()
        response.raise_for_status()
        body = response.json()
        documents = body["uploaded"]
        for doc in documents:
            note = " (duplicate, already uploaded)" if doc.get("duplicate") else ""
            print(f"  uploaded {doc['filename']}: {doc['status']}{note}")

        pending = {doc["document_id"]: doc["filename"] for doc in documents}
        deadline = time.monotonic() + timeout
        failed = []
        while pending and time.monotonic() < deadline:
            for document_id in list(pending):
                status = client.get(f"/documents/{document_id}/status", headers=headers).json()
                if status["status"] == "ready":
                    print(f"  ready    {pending.pop(document_id)} chunks={status.get('chunk_count')}")
                elif status["status"] == "failed":
                    failed.append(pending.pop(document_id))
                    print(f"  FAILED   {failed[-1]}: {status.get('failure_reason')}")
            if pending:
                time.sleep(3)

    if pending or failed:
        print(f"Not ready: {sorted(pending.values())} failed: {failed}")
        return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(
        json.dumps({"user_id": user_id, "session_id": session_id, "email": email}, indent=2),
        encoding="utf-8",
    )
    print(f"All {len(files)} documents ready. State written to {STATE_FILE}")
    return 0


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def chunk_matches(chunk: dict, target: dict) -> bool:
    if chunk["filename"] not in target["files"]:
        return False
    if target.get("pages") is not None and chunk.get("page") not in target["pages"]:
        return False
    text = normalize(chunk["text"])
    return any(normalize(item) in text for item in target["evidence"])


def page_matches(chunk: dict, target: dict) -> bool:
    """Looser rule: the right PDF page is enough, as a user sees a citation.

    Targets without pages (non-PDF files) fall back to the evidence rule.
    """
    if target.get("pages") is None:
        return chunk_matches(chunk, target)
    return chunk["filename"] in target["files"] and chunk.get("page") in target["pages"]


def score(chunks: list[dict], targets: list[dict], k: int) -> dict:
    top = chunks[:k]
    first_rank = None
    found = set()
    for rank, chunk in enumerate(top, start=1):
        for index, target in enumerate(targets):
            if chunk_matches(chunk, target):
                found.add(index)
                if first_rank is None:
                    first_rank = rank
    page_hit = any(page_matches(chunk, target) for chunk in top for target in targets)
    return {
        "hit": 1.0 if first_rank else 0.0,
        "hit@1": 1.0 if first_rank == 1 else 0.0,
        "rr": 1.0 / first_rank if first_rank else 0.0,
        "recall": len(found) / len(targets),
        "page_hit": 1.0 if page_hit else 0.0,
        "first_rank": first_rank,
    }


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def _entities(results) -> list[dict]:
    hits = results[0] if results else []
    return [
        {
            "text": entity["text"],
            "filename": entity.get("filename"),
            "page": entity.get("page"),
            "chunk": entity.get("chunk_index"),
        }
        for hit in hits
        if (entity := hit.get("entity", {})).get("text")
    ]


async def run(k: int, only_types: set[str] | None) -> int:
    from src.config.config import create_milvus_client
    from src.config.settings import settings
    from src.documents import retriever
    from src.documents.reranker import close_reranker_client, rerank_chunks
    from src.services.embedding_service import embedding_service

    if not STATE_FILE.exists():
        print("No state file. Run the ingest step first.")
        return 1
    state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    dataset = json.loads((EVALS_DIR / "dataset.json").read_text(encoding="utf-8"))
    questions = [
        q
        for q in dataset["questions"]
        if q["targets"] and (only_types is None or q["type"] in only_types)
    ]

    client = create_milvus_client()
    collection = settings.milvus_collection_name
    filter_expr = retriever._scope_filter(state["user_id"], state["session_id"])
    candidate_k = max(k, settings.reranker_candidate_k)
    min_similarity = 1.0 - settings.retrieval_max_cosine_distance
    output_fields = ["text", "filename", "document_id", "chunk_index", "page"]

    def dense(vector: list[float], limit: int) -> list[dict]:
        return _entities(
            client.search(
                collection_name=collection,
                data=[vector],
                anns_field="dense_vector",
                search_params={
                    "metric_type": "COSINE",
                    "params": {"nprobe": 16, "radius": min_similarity, "range_filter": 1.0},
                },
                limit=limit,
                filter=filter_expr,
                output_fields=output_fields,
            )
        )

    def bm25(query: str, limit: int) -> list[dict]:
        return _entities(
            client.search(
                collection_name=collection,
                data=[query],
                anns_field="sparse_vector",
                search_params={"metric_type": "BM25"},
                limit=limit,
                filter=filter_expr,
                output_fields=output_fields,
            )
        )

    def hybrid(query: str, vector: list[float], limit: int) -> list[dict]:
        return retriever._hybrid_search(client, query, vector, filter_expr, limit)

    # Selection configs to compare: (max chunks per document, version aware).
    # (0, False) is the old behaviour: a plain cut to the top k.
    configs = [(0, False), (0, True), (2, False), (3, False), (2, True), (3, True)]
    prod = (settings.retrieval_max_chunks_per_document, settings.retrieval_version_aware)
    if prod not in configs:
        configs.append(prod)
    pool_k = max(k, settings.milvus_hybrid_candidate_k)

    def label(base: str, config: tuple[int, bool]) -> str:
        cap, version = config
        return f"{base} cap={cap or '-'} ver={'on' if version else 'off'}"

    modes = ["dense", "bm25"]
    for base in ("rrf", "rerank"):
        modes += [label(base, config) for config in configs]
    ceiling = f"hybrid@{candidate_k}"
    modes.append(ceiling)

    per_question = []
    latencies: dict[str, list[float]] = {"dense": [], "bm25": [], "rrf": [], "rerank": []}
    rerank_failures = 0

    print(f"Running {len(questions)} answerable questions, k={k}, candidates={candidate_k}")
    for question in questions:
        query = question["question"]
        vector = await embedding_service.aembed_query(query)
        retrieved: dict[str, list[dict]] = {}

        started = time.perf_counter()
        retrieved["dense"] = await asyncio.to_thread(dense, vector, k)
        latencies["dense"].append(time.perf_counter() - started)

        started = time.perf_counter()
        retrieved["bm25"] = await asyncio.to_thread(bm25, query, k)
        latencies["bm25"].append(time.perf_counter() - started)

        # Same candidate pools as production: RRF path and reranker path.
        started = time.perf_counter()
        rrf_pool = await asyncio.to_thread(hybrid, query, vector, pool_k)
        latencies["rrf"].append(time.perf_counter() - started)

        started = time.perf_counter()
        candidates = await asyncio.to_thread(hybrid, query, vector, candidate_k)
        try:
            reranked = await rerank_chunks(query, candidates, len(candidates))
        except Exception as exc:  # same fallback as production
            rerank_failures += 1
            print(f"  rerank failed for {question['id']}: {exc}")
            reranked = candidates
        latencies["rerank"].append(time.perf_counter() - started)
        retrieved[ceiling] = candidates

        for base, pool in (("rrf", rrf_pool), ("rerank", reranked)):
            for cap, version in configs:
                retrieved[label(base, (cap, version))] = retriever.select_final_chunks(
                    query, pool, k, max_per_document=cap, version_aware=version
                )

        scores = {
            mode: score(chunks, question["targets"], candidate_k if mode == ceiling else k)
            for mode, chunks in retrieved.items()
        }
        per_question.append(
            {
                "id": question["id"],
                "type": question["type"],
                "question": query,
                "scores": scores,
                "top": {
                    mode: [
                        {"filename": c["filename"], "page": c.get("page"), "chunk": c.get("chunk")}
                        for c in chunks[:k]
                    ]
                    for mode, chunks in retrieved.items()
                    if mode != ceiling
                },
            }
        )
        marks = " ".join(
            f"{name}={'-' if scores[mode]['first_rank'] is None else scores[mode]['first_rank']}"
            for name, mode in (
                ("rrf", label("rrf", (0, False))),
                ("rerank", label("rerank", (0, False))),
                ("rrf*", label("rrf", prod)),
                ("rerank*", label("rerank", prod)),
            )
        )
        print(f"  {question['id']:<7} {marks}")

    await close_reranker_client()

    def summarize(rows: list[dict]) -> dict:
        return {
            mode: {
                metric: statistics.mean(r["scores"][mode][key] for r in rows)
                for metric, key in (
                    ("hit@k", "hit"),
                    ("hit@1", "hit@1"),
                    ("mrr", "rr"),
                    ("recall", "recall"),
                    ("page_hit", "page_hit"),
                )
            }
            for mode in modes
        }

    overall = summarize(per_question)
    by_type = {
        qtype: summarize([r for r in per_question if r["type"] == qtype])
        for qtype in sorted({r["type"] for r in per_question})
    }
    latency = {
        mode: {
            "p50_ms": statistics.median(values) * 1000,
            "p95_ms": sorted(values)[max(0, int(round(0.95 * len(values))) - 1)] * 1000,
        }
        for mode, values in latencies.items()
    }

    print(f"\nOverall ({len(per_question)} questions, k={k}); cap = max chunks per document")
    print(f"{'mode':<26}{'Hit@k':>7}{'Hit@1':>7}{'MRR':>7}{'Recall':>8}{'PageHit':>9}")
    for mode in modes:
        m = overall[mode]
        star = " *" if mode in (label("rrf", prod), label("rerank", prod)) else ""
        print(
            f"{mode:<26}{m['hit@k']:>7.3f}{m['hit@1']:>7.3f}{m['mrr']:>7.3f}"
            f"{m['recall']:>8.3f}{m['page_hit']:>9.3f}{star}"
        )
    print("\nLatency (rerank includes the candidate search)")
    for mode, lat in latency.items():
        print(f"  {mode:<8} p50 {lat['p50_ms']:>6.0f} ms   p95 {lat['p95_ms']:>6.0f} ms")

    shown = [
        label("rrf", (0, False)),
        label("rerank", (0, False)),
        label("rrf", prod),
        label("rerank", prod),
    ]
    print(f"\nMRR by question type (k={k}); * = current settings cap={prod[0]} ver={prod[1]}")
    print(f"{'type':<12}{'n':>4}{'rrf':>9}{'rerank':>9}{'rrf*':>9}{'rerank*':>9}")
    for qtype, summary in by_type.items():
        n = sum(1 for r in per_question if r["type"] == qtype)
        print(f"{qtype:<12}{n:>4}" + "".join(f"{summary[mode]['mrr']:>9.3f}" for mode in shown))
    print(
        f"\nNotes: {ceiling} scores the top {candidate_k} candidates (the reranker's ceiling). "
        "PageHit counts the right PDF page as a hit even if the chunk differs. "
        "Unanswerable questions are not scored here."
    )
    if rerank_failures:
        print(f"WARNING: reranker failed {rerank_failures} times; those rows use RRF order.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "created_at": stamp,
        "k": k,
        "candidate_k": candidate_k,
        "settings": {
            "embedding_model": settings.embedding_model,
            "reranker_model": settings.reranker_model,
            "milvus_rrf_k": settings.milvus_rrf_k,
            "milvus_hybrid_candidate_k": settings.milvus_hybrid_candidate_k,
            "retrieval_max_cosine_distance": settings.retrieval_max_cosine_distance,
            "retrieval_max_chunks_per_document": settings.retrieval_max_chunks_per_document,
            "retrieval_version_aware": settings.retrieval_version_aware,
        },
        "rerank_failures": rerank_failures,
        "overall": overall,
        "by_type": by_type,
        "latency": latency,
        "questions": per_question,
    }
    path = RESULTS_DIR / f"retrieval_{stamp}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report written to {path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Nexus retrieval eval")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="upload eval documents through the API")
    p_ingest.add_argument("--api-url", default="http://localhost:8000")
    p_ingest.add_argument("--email", default="eval@nexus.local")
    p_ingest.add_argument("--password", default="eval-password-123")
    p_ingest.add_argument("--session-id", default="eval-session")
    p_ingest.add_argument("--timeout", type=float, default=600)

    p_run = sub.add_parser("run", help="score retrieval for every mode")
    p_run.add_argument("--k", type=int, default=None, help="default: MILVUS_TOP_K")
    p_run.add_argument("--types", default=None, help="comma-separated question types")

    args = parser.parse_args()
    if args.command == "ingest":
        return ingest(args.api_url, args.email, args.password, args.session_id, args.timeout)

    logging.disable(logging.WARNING)
    from src.config.settings import settings

    only_types = set(args.types.split(",")) if args.types else None
    return asyncio.run(run(args.k or settings.milvus_top_k, only_types))


if __name__ == "__main__":
    sys.exit(main())
