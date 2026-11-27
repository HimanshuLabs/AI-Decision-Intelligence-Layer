"""Tests for the local Prometheus and Grafana observability stack config."""

from __future__ import annotations

import re
from pathlib import Path

PROMETHEUS_CONFIG = Path("monitoring/prometheus/project5-prometheus.yml")
GRAFANA_DATASOURCE = Path(
    "monitoring/grafana/provisioning/datasources/project5-prometheus.yml"
)
GRAFANA_DASHBOARD_PROVIDER = Path(
    "monitoring/grafana/provisioning/dashboards/project5-dashboards.yml"
)
COMPOSE_FILE = Path("docker-compose.observability.yml")
API_COMPOSE_FILE = Path("docker-compose.api.yml")
DASHBOARD_JSON = Path("monitoring/grafana/dashboards/project5-api-observability.json")


def test_prometheus_scrapes_project5_api_metrics_endpoint() -> None:
    text = PROMETHEUS_CONFIG.read_text()

    assert "job_name: project5-api" in text
    assert "metrics_path: /metrics" in text
    assert "- api:8005" in text
    assert "host.docker.internal" not in text
    assert "0.0.0.0" not in text
    assert "scrape_interval: 5s" in text
    assert "environment: local" in text


def test_grafana_datasource_points_to_local_prometheus_service() -> None:
    text = GRAFANA_DATASOURCE.read_text()

    assert "name: Prometheus" in text
    assert "uid: prometheus" in text
    assert "type: prometheus" in text
    assert "url: http://prometheus:9090" in text
    assert "isDefault: true" in text


def test_grafana_dashboard_provider_loads_project5_dashboard_directory() -> None:
    text = GRAFANA_DASHBOARD_PROVIDER.read_text()

    assert "name: AI-Decision-Intelligence-Layer Dashboards" in text
    assert "folder: AI-Decision-Intelligence-Layer" in text
    assert "type: file" in text
    assert "path: /var/lib/grafana/dashboards/project5" in text


def test_observability_compose_uses_project5_ports_and_mounts() -> None:
    text = COMPOSE_FILE.read_text()

    assert "project5-prometheus" in text
    assert "project5-grafana" in text
    assert '"127.0.0.1:9095:9090"' in text
    assert '"127.0.0.1:3005:3000"' in text
    assert "host.docker.internal" not in text
    assert "extra_hosts" not in text
    assert "--web.enable-lifecycle" not in text
    assert (
        "./monitoring/prometheus/project5-prometheus.yml:"
        "/etc/prometheus/prometheus.yml:ro"
        in text
    )
    assert (
        "./monitoring/grafana/provisioning:/etc/grafana/provisioning:ro"
        in text
    )
    assert (
        "./monitoring/grafana/dashboards:"
        "/var/lib/grafana/dashboards/project5:ro"
        in text
    )


def test_observability_stack_reuses_existing_dashboard_json() -> None:
    assert DASHBOARD_JSON.exists()

    dashboard_text = DASHBOARD_JSON.read_text()
    compose_text = COMPOSE_FILE.read_text()

    assert "AI-Decision-Intelligence-Layer API Observability" in dashboard_text
    assert "project5-api-observability.json" in compose_text


def test_observability_compose_publishes_ports_on_loopback_only() -> None:
    text = COMPOSE_FILE.read_text()
    published = re.findall(
        r'^\s*- "((?:[\d.]+:)?\d+:\d+)"\s*$',
        text,
        flags=re.MULTILINE,
    )

    assert published == ["127.0.0.1:9095:9090", "127.0.0.1:3005:3000"]


def test_observability_compose_never_restarts_on_its_own() -> None:
    text = COMPOSE_FILE.read_text()

    assert text.count('restart: "no"') == 2
    assert len(re.findall(r"^\s*restart:", text, flags=re.MULTILINE)) == 2


def test_observability_compose_pins_image_tags() -> None:
    text = COMPOSE_FILE.read_text()
    images = re.findall(r"^\s*image:\s*(\S+)\s*$", text, flags=re.MULTILINE)

    assert images == ["prom/prometheus:v3.5.4", "grafana/grafana-oss:13.0.2"]


def test_grafana_admin_password_is_required_and_has_no_default() -> None:
    text = COMPOSE_FILE.read_text()
    values = re.findall(
        r"^\s*GF_SECURITY_ADMIN_PASSWORD:\s*(.+?)\s*$",
        text,
        flags=re.MULTILINE,
    )

    assert len(values) == 1
    assert values[0].startswith("${PROJECT5_GRAFANA_ADMIN_PASSWORD:?")
    assert values[0].endswith("}")
    assert ":-" not in values[0]


def test_prometheus_reaches_the_api_over_the_api_compose_network() -> None:
    compose_text = COMPOSE_FILE.read_text()
    api_text = API_COMPOSE_FILE.read_text()
    api_project = re.findall(r"^name:\s*(\S+)\s*$", api_text, flags=re.MULTILINE)

    assert api_project == ["project5-api-local"]
    assert re.search(r"^  api:\s*$", api_text, flags=re.MULTILINE)
    assert "external: true" in compose_text
    assert f"name: {api_project[0]}_default" in compose_text
    assert "- api:8005" in PROMETHEUS_CONFIG.read_text()
