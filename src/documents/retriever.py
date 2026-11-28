"""Hybrid document retrieval using Milvus dense vectors, BM25, and RRF.

MilvusClient is synchronous, so every Milvus call runs in a worker thread
(asyncio.to_thread) to keep the FastAPI event loop free.
"""
import asyncio
import re
from dataclasses import dataclass

from pymilvus import AnnSearchRequest, MilvusClient, RRFRanker

from src.config.settings import settings
from src.documents.filters import milvus_filter_value
from src.documents.reranker import rerank_chunks
from src.logger import get_logger
from src.services.embedding_service import embedding_service

logger = get_logger(__name__)


@dataclass(frozen=True)
class RetrievalResult:
    """LLM context plus the exact source metadata used to build it."""

    context: str
    sources: list[dict]


_CITATION_PATTERN = re.compile(r"\\?\[\^?(\d+(?:\s*,\s*\d+)*)\\?]")


def _dedupe_by_page(sources: list[dict]) -> list[dict]:
    """Collapse multiple chunk citations that point at the same
    (filename, page) into a single entry, keeping the first (lowest
    citation number) occurrence. Several retrieved chunks commonly come
    from the same page, which would otherwise list that page once per chunk."""
    seen = set()
    deduped = []
    for source in sources:
        key = (source["filename"], source["page"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(source)
    return deduped


def cited_sources(answer: str, sources: list[dict]) -> list[dict]:
    """Return sources explicitly cited as ``[n]`` in the answer.

    Tolerates the formatting variants models commonly produce alongside
    markdown output: comma-separated citations (``[1, 2]``), adjacent
    brackets (``[1][2]``), markdown-escaped brackets (``\\[1\\]``), and
    footnote-style markers (``[^1]``). If the model retrieved context but
    tagged nothing explicitly, falls back to all retrieved sources rather
    than losing citation/page data entirely. Either way, sources that share
    the same (filename, page) are collapsed to one entry.
    """
    cited_numbers = {
        int(number)
        for group in _CITATION_PATTERN.findall(answer)
        for number in re.split(r"\s*,\s*", group)
    }
    explicitly_cited = [source for source in sources if source["citation"] in cited_numbers]
    return _dedupe_by_page(explicitly_cited or sources)


def _format_context(chunks: list[dict]) -> str:
    if not chunks:
        return ""
    lines = []
    for index, chunk in enumerate(chunks, start=1):
        page = (
            f"PDF page: {chunk['page']}"
            if chunk["page"] is not None
            else "PDF page: unavailable"
        )
        lines.append(
            f"[{index}] Source: {chunk['filename']}\n{page}\n\n{chunk['text'].strip()}"
        )
    return (
        "Relevant document context (use this to answer the user's question):\n\n"
        + "\n\n".join(lines)
    )


# A four-digit year that is not part of a longer number. No \b: filenames such
# as "handbook_2024.docx" have "_" before the year, and "_" is a word character.
_YEAR_PATTERN = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")


def _years(text: str) -> set[str]:
    return set(_YEAR_PATTERN.findall(text or ""))


def select_final_chunks(
    query: str,
    chunks: list[dict],
    top_k: int,
    *,
    max_per_document: int,
    version_aware: bool,
) -> list[dict]:
    """Choose the final *top_k* chunks from a ranked candidate list.

    1. Version awareness: when the query names a year, chunks from files whose
       name contains only other years move behind all other chunks. Order is
       otherwise kept. Files without a year in the name are not affected.
    2. Diversity: at most *max_per_document* chunks per document, so one large
       or duplicated document cannot fill every slot. If there are not enough
       other documents, the remaining slots are filled in rank order.
       0 disables the cap.
    """
    ordered = chunks
    asked_years = _years(query) if version_aware else set()
    if asked_years:

        def other_version(chunk: dict) -> bool:
            file_years = _years(chunk.get("filename", ""))
            return bool(file_years) and not (file_years & asked_years)

        ordered = [c for c in chunks if not other_version(c)] + [
            c for c in chunks if other_version(c)
        ]

    if max_per_document <= 0:
        return ordered[:top_k]

    selected: list[dict] = []
    overflow: list[dict] = []
    per_document: dict[str, int] = {}
    for chunk in ordered:
        if len(selected) == top_k:
            break
        key = chunk.get("document_id") or chunk.get("filename", "")
        if per_document.get(key, 0) < max_per_document:
            per_document[key] = per_document.get(key, 0) + 1
            selected.append(chunk)
        else:
            overflow.append(chunk)
    if len(selected) < top_k:
        selected.extend(overflow[: top_k - len(selected)])
    return selected


def _scope_filter(user_id: str, session_id: str) -> str:
    return (
        f'user_id == "{milvus_filter_value(user_id)}" '
        f'and session_id == "{milvus_filter_value(session_id)}"'
    )


def _has_chunks(milvus_client: MilvusClient, filter_expr: str) -> bool:
    rows = milvus_client.query(
        collection_name=settings.milvus_collection_name,
        filter=filter_expr,
        output_fields=["chunk_id"],
        limit=1,
    )
    return bool(rows)


def _hybrid_search(
    milvus_client: MilvusClient,
    query: str,
    query_vector: list[float],
    filter_expr: str,
    top_k: int,
) -> list[dict]:
    candidate_k = max(top_k, settings.milvus_hybrid_candidate_k)
    # radius/range_filter is Milvus's server-side range search: for COSINE
    # (larger score = more similar), only candidates with
    # radius < similarity <= range_filter survive the ANN search on this
    # leg, before RRF fusion ever sees them.
    min_similarity = 1.0 - settings.retrieval_max_cosine_distance
    dense_request = AnnSearchRequest(
        data=[query_vector],
        anns_field="dense_vector",
        param={
            "metric_type": "COSINE",
            "params": {"nprobe": 16, "radius": min_similarity, "range_filter": 1.0},
        },
        limit=candidate_k,
        expr=filter_expr,
    )
    sparse_request = AnnSearchRequest(
        data=[query],
        anns_field="sparse_vector",
        param={"metric_type": "BM25"},
        limit=candidate_k,
        expr=filter_expr,
    )
    results = milvus_client.hybrid_search(
        collection_name=settings.milvus_collection_name,
        reqs=[dense_request, sparse_request],
        ranker=RRFRanker(k=settings.milvus_rrf_k),
        limit=top_k,
        output_fields=["text", "filename", "document_id", "chunk_index", "page"],
    )
    hits = results[0] if results else []
    return [
        {
            "text": entity["text"],
            "filename": entity.get("filename", "Unknown document"),
            "document_id": entity.get("document_id"),
            "page": entity.get("page"),
            "chunk": entity.get("chunk_index", 0),
        }
        for hit in hits
        if (entity := hit.get("entity", {})).get("text")
    ]


async def retrieve_context(
    query: str,
    session_id: str,
    user_id: str,
    milvus_client: MilvusClient,
    top_k: int | None = None,
) -> RetrievalResult:
    """Retrieve hybrid-ranked context from the active session's documents only.

    *top_k* defaults to MILVUS_TOP_K.
    """
    if not query.strip():
        return RetrievalResult(context="", sources=[])

    top_k = top_k or settings.milvus_top_k
    rerank = settings.reranker_enabled

    filter_expr = _scope_filter(user_id, session_id)
    try:
        if not await asyncio.to_thread(_has_chunks, milvus_client, filter_expr):
            logger.debug(
                "SOURCES-TRACE: no indexed chunks for this session — sources will be empty: "
                "user_id=%s session_id=%s",
                user_id,
                session_id,
            )
            return RetrievalResult(context="", sources=[])

        # Fetch more candidates than we return, so the final selection
        # (version awareness, per-document cap) has room to work.
        candidate_k = (
            settings.reranker_candidate_k
            if rerank
            else max(top_k, settings.milvus_hybrid_candidate_k)
        )
        logger.debug(
            "Running hybrid retrieval: user_id=%s session_id=%s candidates=%s "
            "rerank_enabled=%s max_cosine_distance=%s",
            user_id,
            session_id,
            candidate_k,
            rerank,
            settings.retrieval_max_cosine_distance,
        )
        query_vector = await embedding_service.aembed_query(query)
        chunks = await asyncio.to_thread(
            _hybrid_search,
            milvus_client=milvus_client,
            query=query,
            query_vector=query_vector,
            filter_expr=filter_expr,
            top_k=candidate_k,
        )
        final_k = top_k
        reranked = False
        if rerank:
            final_k = min(settings.reranker_top_k or top_k, top_k)
            try:
                # Score every candidate; the cut to final_k happens below.
                chunks = await rerank_chunks(query=query, chunks=chunks, top_k=len(chunks))
                reranked = True
            except Exception:
                logger.warning(
                    "Reranking failed; using hybrid-ranked candidates: user_id=%s session_id=%s",
                    user_id,
                    session_id,
                    exc_info=True,
                )
                final_k = top_k
        chunks = select_final_chunks(
            query,
            chunks,
            final_k,
            max_per_document=settings.retrieval_max_chunks_per_document,
            version_aware=settings.retrieval_version_aware,
        )
        logger.info(
            "Hybrid retrieval: user_id=%s session_id=%s chunks_returned=%s reranked=%s",
            user_id,
            session_id,
            len(chunks),
            reranked,
        )
        sources = [
            {
                "filename": chunk["filename"],
                "page": chunk["page"],
                "chunk": chunk["chunk"],
                "citation": index,
            }
            for index, chunk in enumerate(chunks, start=1)
        ]
        logger.debug(
            "SOURCES-TRACE: retrieval built sources: user_id=%s session_id=%s sources_count=%s sources=%s",
            user_id,
            session_id,
            len(sources),
            sources,
        )
        return RetrievalResult(context=_format_context(chunks), sources=sources)
    except Exception:
        logger.warning(
            "SOURCES-TRACE: hybrid retrieval raised an exception — falling back to "
            "empty context/sources: user_id=%s session_id=%s",
            user_id,
            session_id,
            exc_info=True,
        )
        return RetrievalResult(context="", sources=[])
