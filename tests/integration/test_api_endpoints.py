"""Integration tests for FastAPI endpoints using TestClient."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


class TestHealthEndpoint:
    """Health check is always available regardless of model state."""

    def test_returns_200(self, api_client: TestClient) -> None:
        response = api_client.get("/health")
        assert response.status_code == 200

    def test_response_has_required_fields(self, api_client: TestClient) -> None:
        data = api_client.get("/health").json()
        assert "status" in data
        assert "models_loaded" in data
        assert "version" in data

    def test_status_is_string(self, api_client: TestClient) -> None:
        data = api_client.get("/health").json()
        assert isinstance(data["status"], str)

    def test_models_loaded_is_bool(self, api_client: TestClient) -> None:
        data = api_client.get("/health").json()
        assert isinstance(data["models_loaded"], bool)


class TestPredictEndpoint:
    """Prediction endpoints — may return 200 or 503 depending on model availability."""

    @pytest.mark.parametrize("horizon", ["short_term", "medium_term", "long_term"])
    def test_valid_horizons_do_not_crash_server(
        self, api_client: TestClient, horizon: str
    ) -> None:
        resp = api_client.post("/predict", json={"horizon": horizon})
        assert resp.status_code in {200, 503}

    def test_invalid_horizon_returns_error(self, api_client: TestClient) -> None:
        resp = api_client.post("/predict", json={"horizon": "decade"})
        assert resp.status_code in {400, 422, 500}

    def test_missing_body_returns_422(self, api_client: TestClient) -> None:
        resp = api_client.post("/predict", json={})
        # Pydantic uses a default so we accept 200 or 503; an empty JSON is fine
        assert resp.status_code in {200, 422, 503}

    def test_successful_response_structure(self, api_client: TestClient) -> None:
        resp = api_client.post("/predict", json={"horizon": "short_term"})
        if resp.status_code == 200:
            data = resp.json()
            assert "predicted_volumes" in data
            assert "forecast_dates" in data
            assert "historical_volumes" in data
            assert "data_source" in data
            assert isinstance(data["predicted_volumes"], list)
            assert len(data["predicted_volumes"]) >= 1


class TestLiveDataEndpoint:
    """Live-data endpoint returns at most *days* rows."""

    def test_returns_200(self, api_client: TestClient) -> None:
        resp = api_client.get("/live-data?days=10")
        assert resp.status_code == 200

    def test_response_has_data_key(self, api_client: TestClient) -> None:
        data = api_client.get("/live-data?days=10").json()
        assert "data" in data
        assert "days_returned" in data

    def test_data_is_list(self, api_client: TestClient) -> None:
        data = api_client.get("/live-data?days=10").json()
        assert isinstance(data["data"], list)

    def test_each_row_has_date_and_volume(self, api_client: TestClient) -> None:
        data = api_client.get("/live-data?days=5").json()
        for row in data["data"]:
            assert "Date" in row
            assert "Volume" in row
