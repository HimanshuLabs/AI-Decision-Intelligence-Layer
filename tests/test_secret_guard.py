"""Behaviour tests for the CI secret guard script."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT_PATH = Path("scripts/check_secret_patterns.py")


def load_guard() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_secret_patterns", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


GUARD = load_guard()

# Token-shaped samples are built at runtime so that no token-shaped literal
# appears in this file.
PRIVATE_KEY_HEADER = " ".join(("-----BEGIN", "OPENSSH", "PRIVATE", "KEY-----"))
GITHUB_TOKEN_SAMPLE = "ghp" + "_" + "a" * 36
GITHUB_PAT_SAMPLE = "github" + "_pat_" + "A1" * 20
AWS_KEY_ID_SAMPLE = "AK" + "IA" + "ABCDEFGH" * 2
SK_TOKEN_SAMPLE = "sk" + "-" + "a1B2" * 8

MUST_FLAG = (
    ("x.env", "password=x"),
    ("x.py", 'password = "x"'),
    ("x.yml", "  password: x"),
    ("x.env", "PASSWORD=x"),
    ("x.yml", "PASSWORD: x"),
    ("x.yml", "      GF_SECURITY_ADMIN_PASSWORD: admin"),
    ("x.py", 'db_password = "x"'),
    ("x.env", "PGPASSWORD=x"),
    ("x.env", "PROJECT5_P4_PG_PASSWORD=x"),
    ("x.json", '"password": "x"'),
    ("x.env", "passwd=x"),
    ("x.py", 'secret = "x"'),
    ("x.env", "client_secret=x"),
    ("x.py", 'api_key="x"'),
    ("x.py", 'token = "x"'),
    ("x.md", "postgresql://project5_reader:x@127.0.0.1:5435/project4_ml"),
    ("x.sh", 'export AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_USERS="admin:admin"'),
    ("x.py", 'connect(user=name, token="abc123")'),
    ("x.py", 'password: str = "hunter2"'),
    ("x.toml", 'api-key = "abc"'),
    ("x.yml", "apikey: abc"),
    ("x.env", "POSTGRES_PASSWORD=changeme"),
    ("x.env", "DB_PWD=abc"),
    ("x.env", "AWS_ACCESS_KEY_ID=abc"),
    ("x.txt", PRIVATE_KEY_HEADER),
    ("x.txt", GITHUB_TOKEN_SAMPLE),
    ("x.txt", GITHUB_PAT_SAMPLE),
    ("x.txt", AWS_KEY_ID_SAMPLE),
    ("x.txt", SK_TOKEN_SAMPLE),
    ("x.yml", "url: https://user:hunter2@example.test/path"),
)

MUST_NOT_FLAG = (
    ("x.py", 'dsn = f"host=h password={pw}"'),
    ("x.py", 'conn = connect(password=os.environ["X"])'),
    ("x.env", "# OPENAI_API_KEY="),
    ("x.env", "PASSWORD="),
    ("x.yml", 'password: ""'),
    ("x.yml", "password: ${DB_PASSWORD}"),
    ("x.sh", "PGPASSWORD=$PGPASSWORD psql"),
    ("x.sh", 'export DB_PASSWORD="$(cat /run/secret)"'),
    ("x.yml", "token: ${{ secrets.GITHUB_TOKEN }}"),
    ("x.py", 'password = os.getenv("DB_PASSWORD")'),
    ("x.py", 'password=os.environ.get("X", "")'),
    ("x.py", "def test_secret_guard_uses_identifier_boundary() -> None:"),
    ("x.py", 'is_env_secret = path == ".env" or ('),
    ("x.py", "    max_output_tokens: int = 512"),
    ("x.py", '        "max_output_tokens": 512,'),
    ("x.yml", "    max_output_tokens: 512"),
    ("x.yml", "    token_budget: 512"),
    ("x.py", 'TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_:-]+")'),
    ("x.py", '    features.extend(f"token:{token}" for token in tokens)'),
    ("x.py", "def connect(password: str, timeout: float = 1.0) -> None:"),
    ("x.py", "def tokenize_keyword_text(text: str) -> tuple[str, ...]:"),
    ("x.md", "Never put the ML-Pipeline-Anomaly-Detection password in this file or in .env."),
    ("x.md", "The role has no password variable: libpq reads a pgpass file."),
    ("x.sh", 'docker run --rm -v "$PWD":/src:ro python:3.14-slim'),
    ("x.yml", "      secretKeyRef:"),
    ("x.txt", "standalone_admin_password.txt"),
    ("x.md", "postgresql://project5_reader@127.0.0.1:5435/project4_ml"),
    ("x.py", 'url = f"postgresql://{user}:{password}@{host}/db"'),
    ("x.md", "PGPASSWORD=<SECRET> psql -h 127.0.0.1"),
    ("x.py", 'if kind == "token":'),
    ("x.txt", "this task-" + "a" * 24 + " is not a key"),
)


@pytest.mark.parametrize(("path", "line"), MUST_FLAG)
def test_guard_flags_secret_looking_line(path: str, line: str) -> None:
    assert GUARD.scan_line(path, line)


@pytest.mark.parametrize(("path", "line"), MUST_NOT_FLAG)
def test_guard_does_not_flag_safe_line(path: str, line: str) -> None:
    assert GUARD.scan_line(path, line) == []


def test_main_reports_path_line_and_key_but_never_the_value(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    leaked = tmp_path / "settings.py"
    leaked.write_text(
        'name = "ok"\ndb_password = "hunter2-unique-value"\n',
        encoding="utf-8",
    )

    assert GUARD.main([str(leaked)]) == 1

    output = capsys.readouterr().out
    assert f"{leaked}:2: db_password [assignment]" in output
    assert "hunter2" not in output


def test_main_never_prints_a_url_password(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    leaked = tmp_path / "notes.md"
    leaked.write_text(
        "dsn: postgresql://reader:hunter2-unique-value@127.0.0.1:5435/db\n",
        encoding="utf-8",
    )

    assert GUARD.main([str(leaked)]) == 1

    output = capsys.readouterr().out
    assert f"{leaked}:1: url [url-credentials]" in output
    assert "hunter2" not in output


def test_main_returns_zero_for_clean_files(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clean = tmp_path / "compose.yml"
    clean.write_text("password: ${DB_PASSWORD}\nPASSWORD=\n", encoding="utf-8")

    assert GUARD.main([str(clean)]) == 0
    assert "No new secret-looking tracked content found." in capsys.readouterr().out


def test_binary_files_are_skipped(tmp_path: Path) -> None:
    binary = tmp_path / "blob.bin"
    binary.write_bytes(b"\0password=x\n")

    assert GUARD.scan_file(binary, "blob.bin") == []


def test_known_findings_are_exactly_the_recorded_open_findings() -> None:
    assert GUARD.KNOWN_FINDINGS == {
        (
            "scripts/start_airflow_local.sh",
            "AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_USERS",
        ): "FINDING-37",
        (
            "docs/airflow_local_runtime.md",
            "AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_USERS",
        ): "FINDING-37",
    }


@pytest.mark.parametrize(("path", "key"), sorted(GUARD.KNOWN_FINDINGS))
def test_known_finding_still_matches_its_file(path: str, key: str) -> None:
    keys = {hit.key for hit in GUARD.scan_file(Path(path), path)}

    assert key in keys


def test_observability_compose_has_no_secret_looking_values() -> None:
    path = "docker-compose.observability.yml"

    assert GUARD.scan_file(Path(path), path) == []


def test_full_scan_fails_on_a_stale_known_finding(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(GUARD, "tracked_files", lambda: [])

    assert GUARD.main([]) == 1
    assert "stale known finding" in capsys.readouterr().out
