"""Scan tracked files for secret-looking literal values.

The CI repository guard runs this file, and tests/test_secret_guard.py imports
it, so the tests exercise the same code that CI runs.

A hit is reported as path:line plus the key name and the rule. The matched
value is never printed.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

QUOTE: Final[str] = "[\"']"
KEYWORD: Final[str] = (
    "(?:passw(?:or)?d|pwd|secret|token(?!s|iz)|api[_-]?key|access[_-]?key)"
)
ASSIGNMENT: Final[re.Pattern[str]] = re.compile(
    "(?<![A-Za-z0-9_$.-])(?P<key>[A-Za-z0-9_.-]*"
    + KEYWORD
    + "[A-Za-z0-9_-]*)"
    + QUOTE
    + "?\\s*(?:=(?!=)|:(?!//))",
    re.IGNORECASE,
)
CREDENTIAL_PAIR: Final[re.Pattern[str]] = re.compile(
    "(?<![A-Za-z0-9_$.-])(?P<key>[A-Za-z0-9_]*SIMPLE_AUTH_MANAGER_USERS)"
    + QUOTE
    + "?\\s*(?:=(?!=)|:(?!//))"
)
QUOTED: Final[re.Pattern[str]] = re.compile(
    "[rRbBuUfF]{0,2}(?P<q>" + QUOTE + ")(?P<v>.*?)(?P=q)"
)
BARE: Final[re.Pattern[str]] = re.compile("[^\\s,;#)\\]}]*")
NUMBER: Final[re.Pattern[str]] = re.compile("[0-9][0-9_.]*")
ANNOTATION: Final[re.Pattern[str]] = re.compile(
    "[A-Za-z_][\\w\\[\\]. |]*=(?!=)\\s*(?P<rest>.*)$"
)
URL_CREDENTIALS: Final[re.Pattern[str]] = re.compile(
    "[A-Za-z][A-Za-z0-9+.-]*://[^\\s/:@\"']+:(?P<pw>[^\\s/@\"']+)@"
)
FIXED_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("private-key-header", re.compile("-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("github-token", re.compile("\\bghp_[A-Za-z0-9]{20,}")),
    ("github-pat", re.compile("\\bgithub_pat_[A-Za-z0-9_]{20,}")),
    ("aws-access-key-id", re.compile("\\bAKIA[0-9A-Z]{16}\\b")),
    ("sk-token", re.compile("(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{20,}")),
)
NON_LITERAL_WORDS: Final[frozenset[str]] = frozenset(
    {"null", "none", "~", "true", "false", "|", ">", "|-", ">-", "|+", ">+"}
)
CODE_SUFFIXES: Final[frozenset[str]] = frozenset({".py"})

# Files that hold the guard test fixtures. They contain sample lines on purpose.
EXCLUDED_PATHS: Final[frozenset[str]] = frozenset({"tests/test_secret_guard.py"})

# Hits that are already recorded as open findings. Each entry is removed by the
# change that fixes the finding. A full scan fails if an entry stops matching.
KNOWN_FINDINGS: Final[dict[tuple[str, str], str]] = {
    ("docker-compose.observability.yml", "GF_SECURITY_ADMIN_PASSWORD"): "P5-07",
    (
        "scripts/start_airflow_local.sh",
        "AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_USERS",
    ): "P5-37",
    (
        "docs/airflow_local_runtime.md",
        "AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_USERS",
    ): "P5-37",
}


@dataclass(frozen=True)
class Hit:
    """One secret-looking line. It never carries the matched value."""

    path: str
    line_number: int
    key: str
    rule: str

    def describe(self) -> str:
        return f"{self.path}:{self.line_number}: {self.key} [{self.rule}]"


def is_literal(value: str) -> bool:
    """Return True when a value is a literal, not empty and not a reference."""
    text = value.strip()
    if not text or text.lower() in NON_LITERAL_WORDS:
        return False
    if text[0] in "${<`" or set(text) <= set("*."):
        return False
    return "os.environ" not in text and "getenv" not in text


def assigned_literal(rest: str, *, is_code: bool) -> bool:
    """Return True when the text after the operator starts with a literal."""
    rest = rest.lstrip()
    if is_code and not QUOTED.match(rest):
        annotation = ANNOTATION.match(rest)
        if annotation:
            rest = annotation["rest"].lstrip()
    quoted = QUOTED.match(rest)
    if quoted:
        return is_literal(quoted["v"]) and "{" not in quoted["v"]
    if is_code:
        return False
    bare = BARE.match(rest)[0]
    return is_literal(bare) and not NUMBER.fullmatch(bare)


def scan_line(path: str, line: str) -> list[tuple[str, str]]:
    """Return (key, rule) for every secret-looking item on one line."""
    is_code = Path(path).suffix.lower() in CODE_SUFFIXES
    found: list[tuple[str, str]] = []
    for match in ASSIGNMENT.finditer(line):
        if line[: match.start()].endswith("${"):
            continue
        if assigned_literal(line[match.end() :], is_code=is_code):
            found.append((match["key"], "assignment"))
    for match in CREDENTIAL_PAIR.finditer(line):
        rest = line[match.end() :].lstrip()
        quoted = QUOTED.match(rest)
        value = quoted["v"] if quoted else BARE.match(rest)[0]
        if ":" in value and is_literal(value):
            found.append((match["key"], "credential-pair"))
    for match in URL_CREDENTIALS.finditer(line):
        if is_literal(match["pw"]):
            found.append(("url", "url-credentials"))
    for name, pattern in FIXED_PATTERNS:
        if pattern.search(line):
            found.append((name, "known-token-format"))
    return found


def scan_file(path: Path, display_path: str) -> list[Hit]:
    """Scan one text file. Binary and unreadable files give no hits."""
    try:
        data = path.read_bytes()
    except OSError:
        return []
    if b"\0" in data:
        return []
    text = data.decode("utf-8", errors="replace")
    return [
        Hit(display_path, number, key, rule)
        for number, line in enumerate(text.splitlines(), 1)
        for key, rule in scan_line(display_path, line)
    ]


def tracked_files() -> list[str]:
    """Return the paths that git tracks, relative to the repository root."""
    output = subprocess.run(
        ["git", "ls-files", "-z"], check=True, capture_output=True
    ).stdout
    return [name for name in output.decode("utf-8").split("\0") if name]


def main(argv: Sequence[str] | None = None) -> int:
    """Scan the given paths, or every tracked file when no path is given."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    full_scan = not arguments
    new_hits: list[Hit] = []
    matched_known: set[tuple[str, str]] = set()
    for name in tracked_files() if full_scan else arguments:
        if name in EXCLUDED_PATHS:
            continue
        for hit in scan_file(Path(name), name):
            finding = KNOWN_FINDINGS.get((hit.path, hit.key))
            if finding is None:
                new_hits.append(hit)
            else:
                matched_known.add((hit.path, hit.key))
                print(f"known finding {finding}: {hit.describe()}")
    stale = sorted(set(KNOWN_FINDINGS) - matched_known) if full_scan else []
    for hit in new_hits:
        print(f"secret-looking value: {hit.describe()}")
    for path, key in stale:
        print(f"stale known finding, remove it from KNOWN_FINDINGS: {path} {key}")
    if new_hits or stale:
        return 1
    print("No new secret-looking tracked content found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
