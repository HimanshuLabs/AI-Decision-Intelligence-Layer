"""Search a local NumPy vector index snapshot.

This script is a local-first retrieval smoke path:

query text
    -> deterministic query embedding
    -> saved local NumPy vector index
    -> ranked JSON search results with lineage metadata

It does not call an LLM. Retrieval remains the source of truth.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from project5_ai.api.named_ids import named_ids, record_holds  # noqa: E402
from project5_ai.api.totals import (  # noqa: E402
    is_summary_record,
    is_totals_question,
    summary_rank,
    without_totals_words,
)
from project5_ai.embeddings import deterministic_text_embedding  # noqa: E402
from project5_ai.embeddings.deterministic import DETERMINISTIC_MODEL_VERSION  # noqa: E402
from project5_ai.indexing.index_snapshot import (  # noqa: E402
    MANIFEST_FILENAME,
    IndexSnapshotError,
    LoadedIndexSnapshot,
    load_index_snapshot,
)
from project5_ai.retrieval.coverage import (  # noqa: E402
    TERM_RULE_VERSION,
    CorpusTermStatistics,
    QuestionTerms,
)
from project5_ai.retrieval.filters import RetrievalMetadataFilters  # noqa: E402
from project5_ai.retrieval.hybrid import (  # noqa: E402
    HybridFusionConfig,
    HybridSearchCandidate,
    RetrievalChannel,
    fuse_hybrid_results,
)
from project5_ai.retrieval.keyword import (  # noqa: E402
    KeywordSearchDocument,
    KeywordSearchRequest,
    KeywordSearchResult,
    LocalKeywordIndex,
)
from project5_ai.retrieval.reranker import (  # noqa: E402
    HeuristicReranker,
    RerankCandidate,
)
from project5_ai.retrieval.search_protocol import (  # noqa: E402
    SEARCH_EXIT_FAILED,
    SEARCH_EXIT_INDEX_INCONSISTENT,
    SEARCH_EXIT_INDEX_MISSING,
    SEARCH_RESULT_COVERAGE_KEY,
    build_search_output,
)
from project5_ai.routing import classify_query  # noqa: E402
from project5_ai.vector_store import (  # noqa: E402
    LocalNumpyVectorStore,
    VectorDocument,
    VectorSearchRequest,
    VectorStoreFilter,
)
from project5_ai.vector_store.models import (  # noqa: E402
    RANGE_OPERATORS,
    VectorFilterOperator,
    range_condition_holds,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Search a local NumPy vector index snapshot.",
    )
    parser.add_argument(
        "--index-dir",
        required=True,
        type=Path,
        help="Directory containing vectors.npy, documents.jsonl, and manifest.json.",
    )
    parser.add_argument(
        "--query",
        required=True,
        help="Natural-language query to embed and search.",
    )
    parser.add_argument(
        "--top-k",
        default=5,
        type=int,
        help="Maximum number of search results to return.",
    )
    parser.add_argument(
        "--mode",
        default="vector",
        choices=("vector", "keyword", "hybrid"),
        help="Search mode to use.",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Apply deterministic heuristic reranking to retrieved results.",
    )
    parser.add_argument(
        "--filter",
        action="append",
        default=[],
        help="Metadata equality filter in field=value syntax. Can be repeated.",
    )
    parser.add_argument(
        "--source-project",
        help="Restrict search to one source project, such as project1 or project4.",
    )
    parser.add_argument(
        "--source-system",
        help="Restrict search to one source system, such as local_file.",
    )
    parser.add_argument(
        "--source-table",
        help="Restrict search to one source table/entity metadata value.",
    )
    parser.add_argument(
        "--domain-tag",
        action="append",
        default=[],
        help="Restrict search to one or more domain tags. Can be repeated.",
    )
    parser.add_argument(
        "--event-timestamp-start",
        help="Inclusive ISO-8601 event timestamp lower bound with timezone.",
    )
    parser.add_argument(
        "--event-timestamp-end",
        help="Inclusive ISO-8601 event timestamp upper bound with timezone.",
    )
    parser.add_argument(
        "--schema-version",
        help="Restrict search to one schema version.",
    )
    parser.add_argument(
        "--security-classification",
        help="Restrict search by security classification placeholder.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help=(
            "Print one JSON document and nothing else. The query is not echoed. "
            "Programs that read the output must use this mode."
        ),
    )
    return parser.parse_args()


def parse_filter_mapping(filters: list[str]) -> dict[str, str]:
    """Parse simple field=value metadata filters."""
    parsed: dict[str, str] = {}

    for raw_filter in filters:
        if "=" not in raw_filter:
            raise ValueError("filter must use field=value syntax.")

        field_name, value = raw_filter.split("=", maxsplit=1)
        field_name = field_name.strip()
        value = value.strip()

        if not field_name or not value:
            raise ValueError("filter must use field=value syntax.")

        parsed[field_name] = value

    return parsed


def parse_timezone_aware_datetime(
    value: str | None,
    field_name: str,
) -> datetime | None:
    """Parse an optional timezone-aware ISO-8601 datetime string."""
    if value is None:
        return None

    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be an ISO-8601 datetime.") from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} must include a timezone offset.")

    return parsed


def build_search_filter(
    *,
    args: argparse.Namespace,
    filter_mapping: dict[str, str],
) -> VectorStoreFilter:
    """Build combined generic and typed metadata filters for vector search."""
    generic_filter = VectorStoreFilter.from_mapping(filter_mapping)
    typed_filters = RetrievalMetadataFilters(
        source_project=args.source_project,
        source_system=args.source_system,
        source_entity=args.source_table,
        domain_tags=tuple(args.domain_tag),
        event_timestamp_start=parse_timezone_aware_datetime(
            args.event_timestamp_start,
            "event_timestamp_start",
        ),
        event_timestamp_end=parse_timezone_aware_datetime(
            args.event_timestamp_end,
            "event_timestamp_end",
        ),
        schema_version=args.schema_version,
        security_classification=args.security_classification,
    )
    typed_filter = typed_filters.to_vector_store_filter()

    return VectorStoreFilter(
        conditions=(*generic_filter.conditions, *typed_filter.conditions),
    )


def metadata_matches_filter(
    metadata: dict[str, Any],
    vector_filter: VectorStoreFilter,
) -> bool:
    """Return whether metadata satisfies a vector-store filter."""
    for condition in vector_filter.conditions:
        actual_value = metadata.get(condition.field_name)
        expected_value = condition.value

        if condition.operator is VectorFilterOperator.EQ:
            if actual_value != expected_value:
                return False
        elif condition.operator is VectorFilterOperator.NE:
            if actual_value == expected_value:
                return False
        elif condition.operator is VectorFilterOperator.IN:
            if actual_value not in expected_value:
                return False
        elif condition.operator is VectorFilterOperator.NOT_IN:
            if actual_value in expected_value:
                return False
        elif condition.operator in RANGE_OPERATORS:
            if not range_condition_holds(actual_value, condition.operator, expected_value):
                return False
        else:
            raise ValueError(f"unsupported filter operator: {condition.operator}")

    return True


def build_keyword_index_from_snapshot(
    *,
    snapshot: LoadedIndexSnapshot,
    vector_filter: VectorStoreFilter,
) -> LocalKeywordIndex:
    """Build a local keyword index from one complete index snapshot."""
    documents = snapshot.documents

    keyword_documents: list[KeywordSearchDocument] = []
    for index, document in enumerate(documents):
        document_id = document.get("document_id")
        metadata = document.get("metadata")
        text = document.get("text")

        if not isinstance(document_id, str):
            raise ValueError(f"document row {index} missing document_id.")

        if not isinstance(metadata, dict):
            raise ValueError(f"document row {index} missing metadata object.")

        if text is None:
            continue

        if not isinstance(text, str):
            raise ValueError(f"document row {index} text must be a string or null.")

        if not metadata_matches_filter(metadata, vector_filter):
            continue

        keyword_documents.append(
            KeywordSearchDocument(
                document_id=document_id,
                text=text,
                metadata=metadata,
            )
        )

    return LocalKeywordIndex(keyword_documents)


def query_embedding_model_version(snapshot: LoadedIndexSnapshot) -> str:
    """Return the embedding model version that the query must be embedded with.

    A manifest written with a manifest_version must name the version. An older
    manifest is still readable: the version is taken from the indexed documents.
    """
    manifest = snapshot.manifest
    recorded = manifest.get("embedding_model_version")
    if isinstance(recorded, str) and recorded.strip():
        return recorded.strip()

    if "manifest_version" in manifest:
        raise ValueError(
            "manifest is missing embedding_model_version, so the query cannot be embedded "
            "with the same model as the index. Run the index stage again to rewrite it."
        )

    versions = set()
    for document in snapshot.documents:
        metadata = document.get("metadata")
        version = metadata.get("embedding_model_version") if isinstance(metadata, dict) else None
        if isinstance(version, str) and version.strip():
            versions.add(version.strip())

    if len(versions) > 1:
        raise ValueError(
            "indexed documents name more than one embedding_model_version "
            f"({sorted(versions)}). Rebuild the index."
        )

    return versions.pop() if versions else DETERMINISTIC_MODEL_VERSION


def build_store_from_snapshot(
    *,
    snapshot: LoadedIndexSnapshot,
) -> LocalNumpyVectorStore:
    """Load one complete index snapshot into LocalNumpyVectorStore."""
    manifest = snapshot.manifest
    vectors = snapshot.vectors
    documents = snapshot.documents

    if vectors is None:
        raise ValueError("vector matrix was not loaded.")

    if vectors.ndim != 2:
        raise ValueError("vectors.npy must be a two-dimensional matrix.")

    if len(documents) != vectors.shape[0]:
        raise ValueError(
            "document count must match vector row count: "
            f"documents={len(documents)}, vectors={vectors.shape[0]}."
        )

    expected_dimension = manifest.get("dimension")
    if expected_dimension is not None and int(expected_dimension) != int(vectors.shape[1]):
        raise ValueError(
            "manifest dimension does not match vector matrix: "
            f"manifest={expected_dimension}, vectors={vectors.shape[1]}."
        )

    collection_name = manifest.get("collection_name")
    if not isinstance(collection_name, str) or not collection_name.strip():
        raise ValueError("manifest missing collection_name.")

    store = LocalNumpyVectorStore(collection_name=collection_name)

    vector_documents: list[VectorDocument] = []
    for index, document in enumerate(documents):
        document_id = document.get("document_id")
        metadata = document.get("metadata")
        text = document.get("text")

        if not isinstance(document_id, str):
            raise ValueError(f"document row {index} missing document_id.")

        if not isinstance(metadata, dict):
            raise ValueError(f"document row {index} missing metadata object.")

        if text is not None and not isinstance(text, str):
            raise ValueError(f"document row {index} text must be a string or null.")

        vector_documents.append(
            VectorDocument(
                document_id=document_id,
                vector=vectors[index].tolist(),
                metadata=metadata,
                text=text,
            )
        )

    store.upsert(vector_documents)
    return store


def vector_result_to_hybrid_candidate(
    *,
    document_id: str,
    score: float,
    text: str | None,
    metadata: dict[str, Any],
    rank: int,
) -> HybridSearchCandidate | None:
    """Convert one vector search result into a hybrid fusion candidate."""
    if text is None or not text.strip():
        return None

    return HybridSearchCandidate(
        document_id=document_id,
        score=score,
        text=text,
        metadata=metadata,
        rank=rank,
        channel=RetrievalChannel.VECTOR,
    )


def keyword_result_to_hybrid_candidate(
    *,
    document_id: str,
    score: float,
    text: str,
    metadata: dict[str, Any],
    rank: int,
    matched_terms: list[str],
    term_frequencies: dict[str, int],
) -> HybridSearchCandidate:
    """Convert one keyword search result into a hybrid fusion candidate."""
    return HybridSearchCandidate(
        document_id=document_id,
        score=score,
        text=text,
        metadata=metadata,
        rank=rank,
        channel=RetrievalChannel.KEYWORD,
        score_details={
            "matched_terms": matched_terms,
            "term_frequencies": term_frequencies,
        },
    )


def score_for_output(score: float) -> float:
    """Round and clamp search scores for stable CLI output."""
    rounded = round(float(score), 12)
    if abs(rounded - 1.0) <= 1e-12:
        return 1.0
    if abs(rounded + 1.0) <= 1e-12:
        return -1.0
    return rounded



def infer_rerank_route(query: str) -> str:
    """Infer the controlled route used for heuristic reranking."""
    return classify_query(query).route.value


# With the reranker on, each search fetches this many times top_k candidates,
# reranks them all and returns the first top_k. A reranker that is given only
# top_k candidates can reorder them and nothing else: it cannot bring in a
# record that fits the question better. Two is the smallest whole factor that
# gives it a choice.
#
# The factor is a choice: no outside source gives it. It was checked on the
# tuning questions and is tested on the holdout questions. It is a constant of
# the search and not a setting; nothing reads it from the environment or from
# a request.
RERANK_CANDIDATE_FACTOR = 2


def candidate_pool_size(*, top_k: int, rerank: bool) -> int:
    """Return how many candidates a search fetches before it returns top_k results."""
    return top_k * RERANK_CANDIDATE_FACTOR if rerank else top_k


def maybe_rerank_payloads(
    *,
    query: str,
    payloads: list[dict[str, Any]],
    enabled: bool,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Optionally rerank printable search payloads and keep the first top_k of them."""
    if not enabled:
        return payloads

    route = infer_rerank_route(query)
    payload_by_document_id: dict[str, dict[str, Any]] = {}
    candidates: list[RerankCandidate] = []

    for original_rank, payload in enumerate(payloads, start=1):
        document_id = payload.get("document_id")
        text = payload.get("text")
        metadata = payload.get("metadata")
        score = payload.get("score")

        if not isinstance(document_id, str) or not document_id.strip():
            continue

        if not isinstance(text, str) or not text.strip():
            continue

        if not isinstance(metadata, dict):
            metadata = {}

        if not isinstance(score, int | float):
            continue

        payload_by_document_id[document_id] = payload
        candidates.append(
            RerankCandidate(
                document_id=document_id,
                text=text,
                score=float(score),
                metadata=metadata,
                original_rank=original_rank,
            )
        )

    if not candidates:
        return []

    reranked_results = HeuristicReranker().rerank(
        query=query,
        candidates=candidates,
        route=route,
        top_k=len(candidates),
    )

    reranked_payloads: list[dict[str, Any]] = []
    for result in reranked_results[: top_k or len(reranked_results)]:
        payload = dict(payload_by_document_id[result.candidate.document_id])
        payload["original_score"] = score_for_output(result.original_score)
        payload["rerank_score"] = score_for_output(result.rerank_score)
        payload["rerank_rank"] = result.rerank_rank
        payload["rerank_route"] = route
        payload["rerank_explanation"] = result.explanation.to_dict()
        payload["reranked"] = True
        payload["score"] = score_for_output(result.rerank_score)
        reranked_payloads.append(payload)

    return reranked_payloads


def quoted_query(query: str) -> str:
    """Return the query as one quoted ASCII line.

    Line breaks, quotes and every non-ASCII character are written as escapes,
    so no query can start a second line of output, whichever characters a
    reader treats as line breaks.
    """
    return json.dumps(query)


def term_statistics_for_snapshot(snapshot: LoadedIndexSnapshot) -> CorpusTermStatistics:
    """Return the term statistics of a snapshot without counting when they are stored.

    The stored statistics are used only from a snapshot that was verified by
    hash and only when they were counted under the term rule of this code.
    Otherwise the documents are counted here, as before the statistics were
    stored. Both give the same document count and document frequencies.
    """
    stored = snapshot.term_statistics
    if snapshot.verified and stored is not None and stored.term_rule == TERM_RULE_VERSION:
        return CorpusTermStatistics(
            document_count=stored.document_count,
            document_frequency=stored.document_frequency,
        )
    return CorpusTermStatistics.from_texts(
        document["text"]
        for document in snapshot.documents
        if isinstance(document.get("text"), str)
    )


def emit_results(
    *,
    args: argparse.Namespace,
    summary: str,
    payloads: list[dict[str, Any]],
    statistics: CorpusTermStatistics,
    query_terms: QuestionTerms,
) -> None:
    """Print one JSON document with --json, otherwise a summary line and JSON lines.

    Every result gets its query term coverage first, in both output modes: the
    guarded coverage, the higher of the two rules of the question.
    """
    for payload in payloads:
        payload[SEARCH_RESULT_COVERAGE_KEY] = statistics.guarded_coverage(
            question=query_terms,
            text=str(payload.get("text") or ""),
        )

    if args.json:
        print(
            json.dumps(
                build_search_output(
                    payloads=payloads,
                    mode=args.mode,
                    top_k=args.top_k,
                    rerank=bool(args.rerank),
                ),
                sort_keys=True,
            )
        )
        return

    print(summary)
    for payload in payloads:
        print(json.dumps(payload, sort_keys=True))


def search_snapshot(
    *,
    args: argparse.Namespace,
    snapshot: LoadedIndexSnapshot,
    vector_filter: VectorStoreFilter,
    candidate_count: int,
    keyword_query: str,
    coverage_of: Callable[[str], float],
    summaries_first: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Search one snapshot in the mode of the arguments; return the summary line and the results."""
    summary, payloads = _search_snapshot_pool(
        args=args,
        snapshot=snapshot,
        vector_filter=vector_filter,
        candidate_count=candidate_count,
        keyword_query=keyword_query,
        coverage_of=coverage_of,
        summaries_first=summaries_first,
    )
    return summary, most_covering_first(
        payloads, coverage_of=coverage_of, summaries_first=summaries_first
    )[: args.top_k]


def holds_whole_question(payload: dict[str, Any]) -> bool:
    """Return whether a result holds every content term of the question that the index knows."""
    return payload[SEARCH_RESULT_COVERAGE_KEY] >= 1.0


def most_covering_first(
    payloads: list[dict[str, Any]],
    *,
    coverage_of: Callable[[str], float],
    summaries_first: bool = False,
) -> list[dict[str, Any]]:
    """Order the candidates of one search: records that hold the whole question first.

    A record that holds the whole question (coverage 1) comes before one that
    holds a part of it; otherwise the order the search gave is kept. Each
    result gets its query term coverage here.

    With summaries_first, among the records that hold the whole question the
    summary of a whole source comes first, then a summary of one group of it,
    then a record about one row. This is for a question
    that names no id: "What is the return on ad spend?" asks about the source
    as a whole, and the record of one campaign that happens to rank first (a
    planned campaign with no spend, say) does not answer it. A summary that
    holds only a part of the question is not moved.
    """
    for payload in payloads:
        payload[SEARCH_RESULT_COVERAGE_KEY] = coverage_of(str(payload.get("text") or ""))
    return sorted(
        payloads,
        key=lambda payload: (
            not holds_whole_question(payload),
            summary_rank(str(payload.get("text") or ""))
            if summaries_first and holds_whole_question(payload)
            else 0,
        ),
    )


def keyword_candidates_by_coverage(
    *,
    keyword_index: LocalKeywordIndex,
    query: str,
    candidate_count: int,
    coverage_of: Callable[[str], float],
    summaries_first: bool = False,
) -> list[KeywordSearchResult]:
    """Return the keyword candidates of a search: most of the question first, then keyword score.

    Keyword search scores a record by how often it holds the words of the
    question, so a record that repeats one common word can stand above a record
    that holds every word once. Here every record the keyword search matched is
    ordered by its query term coverage first and by its keyword score second,
    and the first candidate_count of them are the candidates. Their ranks are
    the ranks of that order.
    """
    if keyword_index.document_count == 0:
        return []
    matched = keyword_index.search(
        KeywordSearchRequest(query=query, top_k=keyword_index.document_count)
    )
    ordered = sorted(
        matched,
        key=lambda result: (
            coverage_of(result.text) < 1.0,
            summary_rank(result.text)
            if summaries_first and coverage_of(result.text) >= 1.0
            else 0,
            result.rank,
        ),
    )
    return [
        dataclasses.replace(result, rank=rank)
        for rank, result in enumerate(ordered[:candidate_count], start=1)
    ]


def _search_snapshot_pool(
    *,
    args: argparse.Namespace,
    snapshot: LoadedIndexSnapshot,
    vector_filter: VectorStoreFilter,
    candidate_count: int,
    keyword_query: str,
    coverage_of: Callable[[str], float],
    summaries_first: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Search one snapshot; return the summary line and every candidate, reranked when asked."""
    if args.mode == "hybrid":
        store = build_store_from_snapshot(snapshot=snapshot)

        dimension = snapshot.manifest.get("dimension")
        if not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("manifest dimension must be a positive integer.")

        model_version = query_embedding_model_version(snapshot)
        query_vector = deterministic_text_embedding(
            args.query,
            dimension=dimension,
            model_version=model_version,
        )

        vector_results = store.search(
            VectorSearchRequest(
                query_vector=query_vector,
                top_k=candidate_count,
                filters=vector_filter,
            )
        )

        keyword_index = build_keyword_index_from_snapshot(
            snapshot=snapshot,
            vector_filter=vector_filter,
        )
        keyword_results = keyword_candidates_by_coverage(
            keyword_index=keyword_index,
            query=keyword_query,
            candidate_count=candidate_count,
            coverage_of=coverage_of,
            summaries_first=summaries_first,
        )

        vector_candidates = []
        for rank, result in enumerate(vector_results, start=1):
            candidate = vector_result_to_hybrid_candidate(
                document_id=result.document_id,
                score=result.score,
                text=result.text,
                metadata=dict(result.metadata),
                rank=rank,
            )
            if candidate is not None:
                vector_candidates.append(candidate)

        keyword_candidates = [
            keyword_result_to_hybrid_candidate(
                document_id=result.document_id,
                score=result.score,
                text=result.text,
                metadata=dict(result.metadata),
                rank=result.rank,
                matched_terms=list(result.matched_terms),
                term_frequencies=dict(result.term_frequencies),
            )
            for result in keyword_results
        ]

        hybrid_results = fuse_hybrid_results(
            vector_candidates=vector_candidates,
            keyword_candidates=keyword_candidates,
            config=HybridFusionConfig(top_k=candidate_count),
        )

        payloads = [
            {
                "document_id": result.document_id,
                "score": score_for_output(result.fused_score),
                "fused_score": score_for_output(result.fused_score),
                "text": result.text,
                "metadata": dict(result.metadata),
                "matched_channels": [
                    channel.value for channel in result.matched_channels
                ],
                "vector_score": result.vector_score,
                "keyword_score": result.keyword_score,
                "vector_rank": result.vector_rank,
                "keyword_rank": result.keyword_rank,
                "score_details": dict(result.score_details),
                "search_mode": "hybrid",
            }
            for result in hybrid_results
        ]
        payloads = maybe_rerank_payloads(
            query=args.query,
            payloads=payloads,
            enabled=args.rerank,
        )

        summary = (
            f"query={quoted_query(args.query)} "
            f"collection={store.collection_name} "
            f"backend=hybrid_local "
            f"mode=hybrid "
            f"top_k={args.top_k} "
            f"rerank={str(args.rerank).lower()} "
            f"vector_results={len(vector_results)} "
            f"keyword_results={len(keyword_results)} "
            f"results={len(payloads)}"
        )
        return summary, payloads

    if args.mode == "keyword":
        collection_name = snapshot.manifest.get("collection_name")
        if not isinstance(collection_name, str) or not collection_name.strip():
            raise ValueError("manifest missing collection_name.")

        keyword_index = build_keyword_index_from_snapshot(
            snapshot=snapshot,
            vector_filter=vector_filter,
        )
        keyword_results = keyword_candidates_by_coverage(
            keyword_index=keyword_index,
            query=keyword_query,
            candidate_count=candidate_count,
            coverage_of=coverage_of,
            summaries_first=summaries_first,
        )

        payloads = [
            {
                "document_id": result.document_id,
                "score": score_for_output(result.score),
                "text": result.text,
                "metadata": dict(result.metadata),
                "matched_terms": list(result.matched_terms),
                "term_frequencies": dict(result.term_frequencies),
                "search_mode": "keyword",
            }
            for result in keyword_results
        ]
        payloads = maybe_rerank_payloads(
            query=args.query,
            payloads=payloads,
            enabled=args.rerank,
        )

        summary = (
            f"query={quoted_query(args.query)} "
            f"collection={collection_name} "
            f"backend=local_keyword "
            f"mode=keyword "
            f"top_k={args.top_k} "
            f"rerank={str(args.rerank).lower()} "
            f"results={len(payloads)}"
        )
        return summary, payloads

    store = build_store_from_snapshot(snapshot=snapshot)

    dimension = snapshot.manifest.get("dimension")
    if not isinstance(dimension, int) or dimension <= 0:
        raise ValueError("manifest dimension must be a positive integer.")

    model_version = query_embedding_model_version(snapshot)
    query_vector = deterministic_text_embedding(
        args.query,
        dimension=dimension,
        model_version=model_version,
    )

    request = VectorSearchRequest(
        query_vector=query_vector,
        top_k=candidate_count,
        filters=vector_filter,
    )
    results = store.search(request)

    payloads = [
        {
            "document_id": result.document_id,
            "score": score_for_output(result.score),
            "text": result.text,
            "metadata": dict(result.metadata),
            "search_mode": "vector",
        }
        for result in results
    ]
    payloads = maybe_rerank_payloads(
        query=args.query,
        payloads=payloads,
        enabled=args.rerank,
    )

    summary = (
        f"query={quoted_query(args.query)} "
        f"collection={store.collection_name} "
        f"backend={store.backend_name} "
        f"top_k={args.top_k} "
        f"rerank={str(args.rerank).lower()} "
        f"results={len(payloads)}"
    )
    return summary, payloads


# Key of a result that was placed first because it holds an id the question names.
NAMED_FIRST_KEY = "named_first"


def snapshot_of_named_records(
    *, query: str, snapshot: LoadedIndexSnapshot
) -> LoadedIndexSnapshot | None:
    """Return the part of a snapshot whose records hold an id the question names.

    None when the question names no id, when no record holds one, or when every
    record does: there is then nothing to place first. A record counts when it
    holds at least one named id, by the rules of project5_ai.api.named_ids.
    """
    names = named_ids(query)
    if not names:
        return None
    rows = [
        row
        for row, document in enumerate(snapshot.documents)
        if isinstance(document.get("text"), str)
        and any(record_holds(named, document["text"]) for named in names)
    ]
    if not rows or len(rows) == len(snapshot.documents):
        return None
    return dataclasses.replace(
        snapshot,
        documents=[snapshot.documents[row] for row in rows],
        vectors=None if snapshot.vectors is None else snapshot.vectors[rows],
    )


def snapshot_of_summary_records(snapshot: LoadedIndexSnapshot) -> LoadedIndexSnapshot:
    """Return the part of a snapshot that holds its summary records; it can be empty."""
    rows = [
        row
        for row, document in enumerate(snapshot.documents)
        if isinstance(document.get("text"), str) and is_summary_record(document["text"])
    ]
    return dataclasses.replace(
        snapshot,
        documents=[snapshot.documents[row] for row in rows],
        vectors=None if snapshot.vectors is None else snapshot.vectors[rows],
    )


def named_records_first(
    *,
    args: argparse.Namespace,
    snapshot: LoadedIndexSnapshot,
    vector_filter: VectorStoreFilter,
    candidate_count: int,
    keyword_query: str,
    coverage_of: Callable[[str], float],
    summaries_first: bool = False,
    payloads: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Place the records that hold an id the question names before every other result.

    A question that names something ("user 9", "v008", "campaign 10") is about
    that thing. The same search is run once more over only the records that
    hold a named id, and its results come first, in their own order and marked
    with NAMED_FIRST_KEY; the results of the search over everything follow,
    without those already placed, up to top_k in all. A question that names no
    id, or an id that no record holds, gets the results unchanged.

    The score of a result is the score of the search it came from, so across
    the two parts of the list the scores are not in descending order.
    """
    named_snapshot = snapshot_of_named_records(query=args.query, snapshot=snapshot)
    if named_snapshot is None:
        return payloads
    _summary, first = search_snapshot(
        args=args,
        snapshot=named_snapshot,
        vector_filter=vector_filter,
        candidate_count=candidate_count,
        keyword_query=keyword_query,
        coverage_of=coverage_of,
        summaries_first=summaries_first,
    )
    for payload in first:
        payload[NAMED_FIRST_KEY] = True
    placed = {payload.get("document_id") for payload in first}
    rest = [payload for payload in payloads if payload.get("document_id") not in placed]
    return [*first, *rest][: args.top_k]


def run() -> int:
    """Run local vector index search."""
    args = parse_args()

    try:
        index_dir = args.index_dir
        snapshot = load_index_snapshot(index_dir, require_vectors=args.mode != "keyword")
        if snapshot is None:
            raise FileNotFoundError(f"missing vector index file: {index_dir / MANIFEST_FILENAME}")
        statistics = term_statistics_for_snapshot(snapshot)
        # A totals question is searched in the summary records only, and its
        # totals words are no part of its coverage; see project5_ai.api.totals.
        totals_question = is_totals_question(args.query)
        query_terms = statistics.question_term_pair(
            without_totals_words(args.query) if totals_question else args.query
        )
        candidate_count = candidate_pool_size(top_k=args.top_k, rerank=args.rerank)
        filter_mapping = parse_filter_mapping(args.filter)
        vector_filter = build_search_filter(
            args=args,
            filter_mapping=filter_mapping,
        )

        if totals_question:
            snapshot = snapshot_of_summary_records(snapshot)
        # Keyword search also looks for the forms the question rule gave the
        # words of the question (anomalous: anomaly; trained: training).
        keyword_query = " ".join(
            dict.fromkeys([args.query, *query_terms.question_rule, *query_terms.plural_rule])
        )

        # A question that names no id is about a source as a whole: summary
        # records that hold the whole question come before records of one row.
        summaries_first = not named_ids(args.query)

        @functools.cache
        def coverage_of(text: str) -> float:
            return statistics.guarded_coverage(question=query_terms, text=text)

        summary, payloads = search_snapshot(
            args=args,
            snapshot=snapshot,
            vector_filter=vector_filter,
            candidate_count=candidate_count,
            keyword_query=keyword_query,
            coverage_of=coverage_of,
            summaries_first=summaries_first,
        )
        payloads = named_records_first(
            args=args,
            snapshot=snapshot,
            vector_filter=vector_filter,
            candidate_count=candidate_count,
            keyword_query=keyword_query,
            coverage_of=coverage_of,
            summaries_first=summaries_first,
            payloads=payloads,
        )
        emit_results(
            args=args,
            summary=summary,
            payloads=payloads,
            statistics=statistics,
            query_terms=query_terms,
        )
        return 0

    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return SEARCH_EXIT_INDEX_MISSING
    except IndexSnapshotError as exc:
        print(str(exc), file=sys.stderr)
        return SEARCH_EXIT_INDEX_INCONSISTENT
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return SEARCH_EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(run())
