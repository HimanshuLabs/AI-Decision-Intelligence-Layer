"""Tests for the local Prometheus and Grafana observability stack config."""

from __future__ import annotations

from pathlib import Path

PROMETHEUS_CONFIG = Path("monitoring/prometheus/project5-prometheus.yml")
GRAFANA_DATASOURCE = Path(
    "monitoring/grafana/provisioning/datasources/project5-prometheus.yml"
)
GRAFANA_DASHBOARD_PROVIDER = Path(
    "monitoring/grafana/provisioning/dashboards/project5-dashboards.yml"
)
COMPOSE_FILE = Path("docker-compose.observability.yml")
DASHBOARD_JSON = Path("monitoring/grafana/dashboards/project5-api-observability.json")


def test_prometheus_scrapes_project5_api_metrics_endpoint() -> None:
    text = PROMETHEUS_CONFIG.read_text()

    assert "job_name: project5-api" in text
    assert "metrics_path: /metrics" in text
    assert "host.docker.internal:8005" in text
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

    assert "name: Project 5 Dashboards" in text
    assert "folder: Project 5" in text
    assert "type: file" in text
    assert "path: /var/lib/grafana/dashboards/project5" in text


def test_observability_compose_uses_project5_ports_and_mounts() -> None:
    text = COMPOSE_FILE.read_text()

    assert "project5-prometheus" in text
    assert "project5-grafana" in text
    assert '"9095:9090"' in text
    assert '"3005:3000"' in text
    assert "host.docker.internal:host-gateway" in text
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

    assert "Project 5 API Observability" in dashboard_text
    assert "project5-api-observability.json" in compose_text
