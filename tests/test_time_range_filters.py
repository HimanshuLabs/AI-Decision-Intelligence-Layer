"""Tests for time bounds: they are compared as instants, not as text."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from project5_ai.retrieval.filters import RetrievalMetadataFilters
from project5_ai.vector_store import (
    MetadataFilter,
    VectorDocument,
    VectorFilterOperator,
    VectorSearchRequest,
    VectorStoreFilter,
)
from project5_ai.vector_store.local_numpy import LocalNumpyVectorStore
from project5_ai.vector_store.models import RANGE_OPERATORS, range_condition_holds

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "search_vector_index.py"
GT = VectorFilterOperator.GT
GTE = VectorFilterOperator.GTE
LT = VectorFilterOperator.LT
LTE = VectorFilterOperator.LTE

# 2026-06-17 08:30:30 UTC, written in two offsets. It lies between the two
# committed sample events, 08:30:00 and 08:31:00 UTC.
BETWEEN_UTC = "2026-06-17T08:30:30+00:00"
BETWEEN_IST = "2026-06-17T14:00:30+05:30"


def load_script_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("search_vector_index_script", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load search_vector_index.py module.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("stored", "operator", "bound", "expected"),
    [
        # a bound in another offset than the stored value
        ("2026-11-26T12:11:33.733486+00:00", GTE, "2026-11-26T17:00:00+05:30", True),
        ("2026-11-26T12:11:33.733486+00:00", LTE, "2026-11-26T12:00:00-01:00", True),
        ("2026-11-26T12:11:33.733486+00:00", LT, "2026-11-26T17:00:00+05:30", False),
        # a stored "Z" and a stored value without seconds
        ("2026-11-26T12:00:00Z", LTE, "2026-11-26T12:00:00+00:00", True),
        ("2026-11-26T12:00+00:00", GTE, "2026-11-26T12:00:00+00:00", True),
        # fractions of a second
        ("2026-06-17T08:30:00+00:00", GTE, "2026-06-17T08:30:00.000001+00:00", False),
        ("2026-11-26T12:11:33.733486+00:00", GTE, "2026-11-26T12:11:33+00:00", True),
        # one instant in two offsets: equal, so only the inclusive operators hold
        ("2026-06-17T08:30:30+00:00", GTE, BETWEEN_IST, True),
        ("2026-06-17T08:30:30+00:00", LTE, BETWEEN_IST, True),
        ("2026-06-17T08:30:30+00:00", GT, BETWEEN_IST, False),
        ("2026-06-17T08:30:30+00:00", LT, BETWEEN_IST, False),
    ],
)
def test_time_bounds_are_compared_as_instants(
    stored: str,
    operator: VectorFilterOperator,
    bound: str,
    expected: bool,
) -> None:
    assert range_condition_holds(stored, operator, bound) is expected


@pytest.mark.parametrize(
    "stored",
    [None, 5, 1.5, "not-a-timestamp", "2026-11-26T12:00:00", "2026-11-26", ""],
)
@pytest.mark.parametrize("operator", sorted(RANGE_OPERATORS))
def test_a_stored_value_that_is_not_an_aware_timestamp_does_not_match_a_time_bound(
    stored: Any,
    operator: VectorFilterOperator,
) -> None:
    assert range_condition_holds(stored, operator, "2026-11-26T12:00:00+00:00") is False


@pytest.mark.parametrize("bound", ["2026-06-01", "2026-06-01T00:00:00"])
def test_a_time_bound_without_an_offset_is_refused(bound: str) -> None:
    with pytest.raises(ValueError, match="a time bound must include a timezone offset"):
        range_condition_holds("2026-06-17T08:30:00+00:00", GTE, bound)


@pytest.mark.parametrize(
    ("stored", "operator", "bound", "expected"),
    [
        (0.93, GTE, 0.9, True),
        (0.85, GTE, 0.9, False),
        (0.9, GT, 0.9, False),
        (0.9, LTE, 0.9, True),
        (3, LT, 4, True),
        (None, GTE, 0.9, False),
        ("b", GT, "a", True),
        ("v004", LT, "v005", True),
        (None, LT, "v005", False),
    ],
)
def test_other_bounds_are_compared_as_before(
    stored: Any,
    operator: VectorFilterOperator,
    bound: Any,
    expected: bool,
) -> None:
    assert range_condition_holds(stored, operator, bound) is expected


@pytest.mark.parametrize(
    "operator",
    [VectorFilterOperator.EQ, VectorFilterOperator.NE, VectorFilterOperator.IN],
)
def test_the_helper_takes_only_range_operators(operator: VectorFilterOperator) -> None:
    with pytest.raises(ValueError, match="not a range operator"):
        range_condition_holds("a", operator, "a")


def test_the_typed_filter_keeps_the_callers_offset_and_it_now_matches() -> None:
    conditions = RetrievalMetadataFilters(
        event_timestamp_start=datetime.fromisoformat(BETWEEN_IST),
    ).to_vector_store_filter().conditions

    assert [(item.operator, item.value) for item in conditions] == [(GTE, BETWEEN_IST)]
    assert range_condition_holds("2026-06-17T08:31:00+00:00", GTE, conditions[0].value)
    assert not range_condition_holds("2026-06-17T08:30:00+00:00", GTE, conditions[0].value)


def vector_document(document_id: str, event_timestamp: str) -> VectorDocument:
    return VectorDocument(
        document_id=document_id,
        vector=[1.0, 0.0, 0.0],
        text=f"Record {document_id}.",
        metadata={
            "source_project": "project1",
            "source_system": "local_file",
            "source_entity": "events_sample",
            "source_record_id": document_id,
            "event_timestamp": event_timestamp,
            "ingestion_timestamp": "2026-06-17T12:29:11.540841+00:00",
            "schema_version": "source_schema_v001",
            "source_document_hash": "a" * 64,
            "chunk_hash": "b" * 64,
            "embedding_model": "deterministic-hash-embedding",
            "embedding_model_version": "local-v001",
            "domain_tag": "streaming_events",
        },
    )


@pytest.mark.parametrize("bound", [BETWEEN_UTC, BETWEEN_IST])
def test_the_local_vector_store_applies_a_bound_in_any_offset(bound: str) -> None:
    store = LocalNumpyVectorStore(collection_name="project5_local")
    store.upsert(
        [
            vector_document("early", "2026-06-17T08:30:00+00:00"),
            vector_document("late", "2026-06-17T08:31:00+00:00"),
        ]
    )

    results = store.search(
        VectorSearchRequest(
            query_vector=[1.0, 0.0, 0.0],
            top_k=5,
            filters=VectorStoreFilter(
                conditions=(
                    MetadataFilter(field_name="event_timestamp", operator=GTE, value=bound),
                )
            ),
        )
    )

    assert [result.document_id for result in results] == ["late"]


@pytest.mark.parametrize("bound", [BETWEEN_UTC, BETWEEN_IST])
def test_the_search_script_filter_applies_a_bound_in_any_offset(bound: str) -> None:
    module = load_script_module()
    vector_filter = VectorStoreFilter(
        conditions=(MetadataFilter(field_name="event_timestamp", operator=GTE, value=bound),)
    )

    assert module.metadata_matches_filter(
        {"event_timestamp": "2026-06-17T08:31:00+00:00"}, vector_filter
    )
    assert not module.metadata_matches_filter(
        {"event_timestamp": "2026-06-17T08:30:00+00:00"}, vector_filter
    )
    assert not module.metadata_matches_filter({}, vector_filter)


def run_script(name: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, f"scripts/{name}.py", *arguments],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.fixture(scope="module")
def sample_index(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the two-record index of the committed sample through the stage scripts."""
    root = tmp_path_factory.mktemp("time_range_filters")
    extract = root / "source_extracts.jsonl"
    documents = root / "documents.jsonl"
    validated = root / "documents_validated.jsonl"
    chunks = root / "chunks.jsonl"
    index_dir = root / "vector_index"
    steps = [
        ("extract_sources", "--mode", "sample", "--output", str(extract)),
        ("generate_documents", "--input", str(extract), "--output", str(documents)),
        ("validate_documents", "--input", str(documents), "--output", str(validated)),
        ("chunk_documents", "--input", str(validated), "--output", str(chunks)),
        (
            "incremental_index",
            "--chunks",
            str(chunks),
            "--index-dir",
            str(index_dir),
            "--state-dir",
            str(root / "state"),
        ),
    ]
    for name, *arguments in steps:
        result = run_script(name, *arguments)
        assert result.returncode == 0, (name, result.stderr)
    return index_dir


def searched_record_ids(index_dir: Path, mode: str, start: str) -> list[str]:
    result = run_script(
        "search_vector_index",
        "--json",
        f"--index-dir={index_dir}",
        f"--mode={mode}",
        "--query=streaming event",
        f"--event-timestamp-start={start}",
    )
    assert result.returncode == 0, result.stderr
    return sorted(
        item["metadata"]["source_record_id"] for item in json.loads(result.stdout)["results"]
    )


@pytest.mark.parametrize("mode", ["keyword", "vector"])
def test_one_instant_in_two_offsets_gives_the_same_search_results(
    sample_index: Path,
    mode: str,
) -> None:
    in_utc = searched_record_ids(sample_index, mode, BETWEEN_UTC)
    in_ist = searched_record_ids(sample_index, mode, BETWEEN_IST)

    assert in_utc == ["evt_sample_002"]
    assert in_ist == in_utc
