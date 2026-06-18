"""Retrieval engine contracts and implementation."""

from project5_ai.retrieval.engine import RetrievalEngine
from project5_ai.retrieval.filters import (
    MetadataFilterValidationError,
    RetrievalMetadataFilters,
    SecurityClassification,
)
from project5_ai.retrieval.hybrid import (
    HybridFusionConfig,
    HybridSearchCandidate,
    HybridSearchResult,
    HybridSearchValidationError,
    RetrievalChannel,
    fuse_hybrid_results,
    reciprocal_rank_fusion_score,
)
from project5_ai.retrieval.keyword import (
    KeywordSearchDocument,
    KeywordSearchRequest,
    KeywordSearchResult,
    KeywordSearchValidationError,
    LocalKeywordIndex,
    tokenize_keyword_text,
)
from project5_ai.retrieval.models import (
    RetrievalRequest,
    RetrievalResponse,
    RetrievalSourceCitation,
    RetrievalStatus,
    RetrievalTrace,
    RetrievalValidationError,
    RetrievedChunk,
)

__all__ = [
    "HybridFusionConfig",
    "HybridSearchCandidate",
    "HybridSearchResult",
    "HybridSearchValidationError",
    "KeywordSearchDocument",
    "KeywordSearchRequest",
    "KeywordSearchResult",
    "KeywordSearchValidationError",
    "LocalKeywordIndex",
    "MetadataFilterValidationError",
    "RetrievalChannel",
    "RetrievalEngine",
    "RetrievalMetadataFilters",
    "RetrievalRequest",
    "RetrievalResponse",
    "RetrievalSourceCitation",
    "RetrievalStatus",
    "RetrievalTrace",
    "RetrievalValidationError",
    "SecurityClassification",
    "RetrievedChunk",
    "fuse_hybrid_results",
    "reciprocal_rank_fusion_score",
    "tokenize_keyword_text",
]
