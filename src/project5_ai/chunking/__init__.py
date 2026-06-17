"""Chunking models and utilities for RAG-ready documents."""

from project5_ai.chunking.chunker import (
    DocumentChunker,
    WordChunkingConfig,
    chunk_document,
)
from project5_ai.chunking.models import (
    ChunkingStrategy,
    RagChunk,
    RagChunkMetadata,
)

__all__ = [
    "ChunkingStrategy",
    "DocumentChunker",
    "RagChunk",
    "RagChunkMetadata",
    "WordChunkingConfig",
    "chunk_document",
]
