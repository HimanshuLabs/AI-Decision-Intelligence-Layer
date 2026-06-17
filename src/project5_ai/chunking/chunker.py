"""Deterministic word-overlap chunking for validated RAG documents."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from project5_ai.chunking.models import (
    ChunkingStrategy,
    RagChunk,
    RagChunkMetadata,
)


@dataclass(frozen=True, slots=True)
class WordChunkingConfig:
    """Configuration for word-overlap document chunking."""

    chunk_size_words: int = 120
    chunk_overlap_words: int = 20
    security_classification: str = "internal"

    def __post_init__(self) -> None:
        if self.chunk_size_words <= 0:
            raise ValueError("chunk_size_words must be greater than 0.")
        if self.chunk_overlap_words < 0:
            raise ValueError("chunk_overlap_words must be greater than or equal to 0.")
        if self.chunk_overlap_words >= self.chunk_size_words:
            raise ValueError("chunk_overlap_words must be less than chunk_size_words.")
        if not self.security_classification.strip():
            raise ValueError("security_classification must not be empty.")


def _require_non_empty_string(payload: Mapping[str, Any], field_name: str) -> str:
    value = payload.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _require_metadata(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    metadata = payload.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("metadata must be an object.")
    return metadata


def _parse_optional_datetime(value: Any, field_name: str) -> datetime | None:
    if value is None:
        return None
    return _parse_datetime(value, field_name)


def _parse_datetime(value: Any, field_name: str) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value.strip():
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        raise ValueError(f"{field_name} must be an ISO-8601 datetime.")

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware.")

    return parsed


def _require_metadata_string(metadata: Mapping[str, Any], field_name: str) -> str:
    value = metadata.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"metadata.{field_name} must be a non-empty string.")
    return value.strip()


def _chunk_text_by_words(
    text: str,
    *,
    chunk_size_words: int,
    chunk_overlap_words: int,
) -> list[str]:
    words = text.split()
    if not words:
        raise ValueError("text must contain at least one word.")

    if len(words) <= chunk_size_words:
        return [" ".join(words)]

    chunks: list[str] = []
    step_size = chunk_size_words - chunk_overlap_words
    start_index = 0

    while start_index < len(words):
        end_index = min(start_index + chunk_size_words, len(words))
        chunks.append(" ".join(words[start_index:end_index]))

        if end_index == len(words):
            break

        start_index += step_size

    return chunks


class DocumentChunker:
    """Chunk validated RAG document payloads into retrieval-ready chunks."""

    def __init__(self, config: WordChunkingConfig | None = None) -> None:
        self.config = config or WordChunkingConfig()

    def chunk_document(self, document: Mapping[str, Any]) -> list[RagChunk]:
        """Return chunks for one validated document payload."""
        document_id = _require_non_empty_string(document, "document_id")
        document_hash = _require_non_empty_string(document, "content_hash")
        text = _require_non_empty_string(document, "text")
        metadata = _require_metadata(document)

        chunk_texts = _chunk_text_by_words(
            text,
            chunk_size_words=self.config.chunk_size_words,
            chunk_overlap_words=self.config.chunk_overlap_words,
        )

        return [
            self._build_chunk(
                document_id=document_id,
                document_hash=document_hash,
                source_metadata=metadata,
                chunk_text=chunk_text,
                chunk_index=chunk_index,
                chunk_count=len(chunk_texts),
                document_status=document.get("status"),
                generated_at=document.get("generated_at"),
            )
            for chunk_index, chunk_text in enumerate(chunk_texts)
        ]

    def _build_chunk(
        self,
        *,
        document_id: str,
        document_hash: str,
        source_metadata: Mapping[str, Any],
        chunk_text: str,
        chunk_index: int,
        chunk_count: int,
        document_status: Any,
        generated_at: Any,
    ) -> RagChunk:
        chunk_metadata = RagChunkMetadata(
            parent_document_id=document_id,
            parent_document_hash=document_hash,
            source_id=_require_metadata_string(source_metadata, "source_id"),
            source_project=_require_metadata_string(source_metadata, "source_project"),
            source_system=_require_metadata_string(source_metadata, "source_system"),
            source_entity=_require_metadata_string(source_metadata, "source_entity"),
            source_record_id=_require_metadata_string(
                source_metadata,
                "source_record_id",
            ),
            domain_tag=_require_metadata_string(source_metadata, "domain_tag"),
            schema_version=_require_metadata_string(source_metadata, "schema_version"),
            source_document_hash=_require_metadata_string(
                source_metadata,
                "source_document_hash",
            ),
            event_timestamp=_parse_optional_datetime(
                source_metadata.get("event_timestamp"),
                "metadata.event_timestamp",
            ),
            ingestion_timestamp=_parse_datetime(
                source_metadata.get("ingestion_timestamp"),
                "metadata.ingestion_timestamp",
            ),
            pipeline_run_id=source_metadata.get("pipeline_run_id"),
            chunk_index=chunk_index,
            chunk_count=chunk_count,
            chunking_strategy=ChunkingStrategy.WORD_OVERLAP,
            chunk_size_words=self.config.chunk_size_words,
            chunk_overlap_words=self.config.chunk_overlap_words,
            security_classification=self.config.security_classification,
            embedding_model=_require_metadata_string(source_metadata, "embedding_model"),
            embedding_model_version=_require_metadata_string(
                source_metadata,
                "embedding_model_version",
            ),
            extra={
                "document_status": document_status,
                "generated_at": generated_at,
            },
        )

        return RagChunk(
            chunk_id=f"chunk_{document_id}_{chunk_index:04d}",
            text=chunk_text,
            metadata=chunk_metadata,
        )


def chunk_document(
    document: Mapping[str, Any],
    config: WordChunkingConfig | None = None,
) -> list[RagChunk]:
    """Convenience function for chunking one validated document payload."""
    return DocumentChunker(config=config).chunk_document(document)
