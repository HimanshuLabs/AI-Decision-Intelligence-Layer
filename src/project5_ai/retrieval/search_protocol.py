"""The contract between the search script and the code that runs it.

The script and the API both import these values, so the output schema and the
exit codes cannot drift apart.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Final

SEARCH_OUTPUT_SCHEMA_VERSION: Final[str] = "search_results.v2"
# Every result object carries this key: a number from 0 to 1. See retrieval/coverage.py.
SEARCH_RESULT_COVERAGE_KEY: Final[str] = "query_term_coverage"
SEARCH_EXIT_FAILED: Final[int] = 1
SEARCH_EXIT_INDEX_MISSING: Final[int] = 3
SEARCH_EXIT_INDEX_INCONSISTENT: Final[int] = 4


def build_search_output(
    *,
    payloads: Iterable[Mapping[str, Any]],
    mode: str = "hybrid",
    top_k: int = 5,
    rerank: bool = False,
) -> dict[str, Any]:
    """Return the one JSON document the search script prints with --json.

    The query is deliberately not part of it.
    """
    results = [dict(payload) for payload in payloads]
    return {
        "schema_version": SEARCH_OUTPUT_SCHEMA_VERSION,
        "mode": mode,
        "top_k": top_k,
        "rerank": rerank,
        "result_count": len(results),
        "results": results,
    }
