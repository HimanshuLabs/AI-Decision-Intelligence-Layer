"""The Airflow start script runs with its own settings, interpreter and sessions."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
START_SCRIPT = REPO_ROOT / "scripts" / "start_airflow_local.sh"
UNSET_LOOP = "done < <(compgen -e | grep '^AIRFLOW__' || true)"
COMPONENTS = ("scheduler", "dag-processor", "triggerer", "api-server")


def code_lines() -> list[str]:
    """Return the script lines that are not comments."""
    lines = START_SCRIPT.read_text(encoding="utf-8").splitlines()
    return [line for line in lines if not line.lstrip().startswith("#")]


def test_inherited_airflow_settings_are_dropped_before_the_first_export() -> None:
    lines = code_lines()
    unset_at = lines.index(UNSET_LOOP)
    first_export = next(
        index for index, line in enumerate(lines) if line.startswith("export AIRFLOW")
    )

    assert 'unset "${name}"' in lines[unset_at - 1]
    assert unset_at < first_export


def test_the_project_venv_is_first_on_path() -> None:
    assert 'export PATH="${REPO_ROOT}/.venv/bin:${PATH}"' in code_lines()


def test_each_component_starts_in_its_own_session() -> None:
    lines = code_lines()

    for component in COMPONENTS:
        started = [line for line in lines if f'"${{AIRFLOW_BIN}}" {component}' in line]
        assert len(started) == 1, component
        assert started[0].startswith(f'setsid nohup "${{AIRFLOW_BIN}}" {component} ')
    assert not [line for line in lines if line.startswith("nohup ")]


def test_the_health_check_uses_the_airflow_interpreter() -> None:
    text = "\n".join(code_lines())

    assert '"${REPO_ROOT}/.venv-airflow/bin/python" -c' in text
    assert not re.search(r"(^|[\s;(])python3?\s", text, flags=re.MULTILINE)
