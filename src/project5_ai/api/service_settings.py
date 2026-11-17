"""Settings of the API service that an operator may change.

One rule holds for every setting of the API process: it is read from the
environment of the process, once, when the application is created or the
server starts. No .env file and no config file is read for it, and nothing a
client sends can set or change it.

The two settings here decide where prompts are sent and which evidence may be
used. A value that is present but wrong is therefore never replaced by the
default: the process refuses to start, because a silent default would hide the
mistake. The error names the variable and the rule that was broken. It never
repeats the value, which for an address could hold a credential.

A variable that is not set, or is set to nothing but spaces, gives the default,
and the default is the behaviour the service had before the setting existed.
"""

from __future__ import annotations

import ipaddress
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final
from urllib.parse import urlsplit

from project5_ai.api.relevance import DEFAULT_MIN_QUERY_TERM_COVERAGE
from project5_ai.llm.ollama_provider import OLLAMA_DEFAULT_BASE_URL

OLLAMA_BASE_URL_VARIABLE: Final[str] = "PROJECT5_OLLAMA_BASE_URL"
MIN_QUERY_TERM_COVERAGE_VARIABLE: Final[str] = "PROJECT5_MIN_QUERY_TERM_COVERAGE"
LOCAL_HOST_NAME: Final[str] = "localhost"


class ServiceSettingsError(ValueError):
    """A setting of the API service has a value the service refuses to run with."""


@dataclass(frozen=True, slots=True)
class ServiceSettings:
    """The operator settings of one API process."""

    ollama_base_url: str = OLLAMA_DEFAULT_BASE_URL
    min_query_term_coverage: float = DEFAULT_MIN_QUERY_TERM_COVERAGE

    @property
    def ollama_host(self) -> str:
        """Return the host of the Ollama address. It never holds a credential."""
        return urlsplit(self.ollama_base_url).hostname or ""

    @property
    def ollama_port(self) -> int | None:
        """Return the port of the Ollama address."""
        return urlsplit(self.ollama_base_url).port


def _refuse(variable: str, rule: str) -> ServiceSettingsError:
    return ServiceSettingsError(f"{variable} is not usable: {rule}")


def _is_loopback_host(host: str) -> bool:
    if host == LOCAL_HOST_NAME:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def parse_ollama_base_url(value: str) -> str:
    """Return the Ollama address in its one accepted form, or refuse it.

    Accepted: http, a loopback host (127.0.0.0/8, ::1 or the name localhost),
    an explicit port, and nothing else. Refused: any other scheme, a user name
    or password, a host that is not loopback, a missing port, a path, a query
    and a fragment. The provider adds its own paths to the returned address.
    """
    variable = OLLAMA_BASE_URL_VARIABLE
    text = value.strip()
    if any(character.isspace() or ord(character) < 0x20 for character in text):
        raise _refuse(variable, "it must not contain spaces or control characters.")

    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError:
        raise _refuse(variable, "it is not a valid address.") from None

    if parts.scheme != "http":
        raise _refuse(variable, "the scheme must be http.")
    if "@" in parts.netloc or parts.username is not None or parts.password is not None:
        raise _refuse(variable, "it must not contain a user name or a password.")
    host = (parts.hostname or "").lower()
    if not host or not _is_loopback_host(host):
        raise _refuse(variable, "the host must be a loopback address or localhost.")
    if port is None or not 0 < port < 65536:
        raise _refuse(variable, "it must name a port between 1 and 65535.")
    if parts.path not in ("", "/"):
        raise _refuse(variable, "it must not contain a path.")
    if parts.query or parts.fragment or "?" in text or "#" in text:
        raise _refuse(variable, "it must not contain a query or a fragment.")

    shown_host = f"[{host}]" if ":" in host else host
    return f"http://{shown_host}:{port}"


def parse_min_query_term_coverage(value: str) -> float:
    """Return the relevance floor, or refuse it. It must be above 0 and at most 1."""
    variable = MIN_QUERY_TERM_COVERAGE_VARIABLE
    try:
        floor = float(value.strip())
    except ValueError:
        raise _refuse(variable, "it must be a decimal number.") from None

    if not math.isfinite(floor) or not 0.0 < floor <= 1.0:
        raise _refuse(variable, "it must be greater than 0 and at most 1.")
    return floor


def read_service_settings(environ: Mapping[str, str] | None = None) -> ServiceSettings:
    """Read the operator settings from the process environment.

    A variable that is missing or blank gives its default. A variable with any
    other value is parsed, and a value that does not parse raises
    ServiceSettingsError.
    """
    source = os.environ if environ is None else environ

    ollama_text = source.get(OLLAMA_BASE_URL_VARIABLE, "")
    floor_text = source.get(MIN_QUERY_TERM_COVERAGE_VARIABLE, "")

    return ServiceSettings(
        ollama_base_url=(
            parse_ollama_base_url(ollama_text) if ollama_text.strip() else OLLAMA_DEFAULT_BASE_URL
        ),
        min_query_term_coverage=(
            parse_min_query_term_coverage(floor_text)
            if floor_text.strip()
            else DEFAULT_MIN_QUERY_TERM_COVERAGE
        ),
    )
