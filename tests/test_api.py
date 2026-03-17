"""Tests for the FastAPI endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


class TestHealthEndpoint:

    def test_health_ok(self, client: TestClient) -> None:
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"

    def test_health_model_loaded(self, client: TestClient) -> None:
        resp = client.get("/api/v1/health")
        data = resp.json()
        assert data["model_loaded"] is True

    def test_health_audit_ready(self, client: TestClient) -> None:
        resp = client.get("/api/v1/health")
        data = resp.json()
        assert data["audit_ready"] is True


class TestAuditEndpoint:

    def test_audit_returns_data(self, client: TestClient) -> None:
        resp = client.get("/api/v1/audit")
        assert resp.status_code == 200
        data = resp.json()
        assert "metrics" in data
        assert "group_stats" in data
        assert isinstance(data["overall_pass"], bool)

    def test_audit_has_metrics(self, client: TestClient) -> None:
        resp = client.get("/api/v1/audit")
        data = resp.json()
        assert len(data["metrics"]) > 0

    def test_audit_has_group_stats(self, client: TestClient) -> None:
        resp = client.get("/api/v1/audit")
        data = resp.json()
        assert len(data["group_stats"]) > 0


class TestModelInfoEndpoint:

    def test_model_info(self, client: TestClient) -> None:
        resp = client.get("/api/v1/model/info")
        assert resp.status_code == 200
        data = resp.json()
        assert "model_name" in data
        assert data["n_features"] > 0

    def test_model_info_has_features(self, client: TestClient) -> None:
        resp = client.get("/api/v1/model/info")
        data = resp.json()
        assert len(data["feature_names"]) > 0
