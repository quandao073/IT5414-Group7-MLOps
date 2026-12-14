"""Unit tests for the FastAPI retrain HTTP service (contract C15)."""

from typing import Any

import pytest
from fastapi.testclient import TestClient

from hotel_booking import retrain_service


def test_health_reports_ok_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """`GET /health` reports liveness, lock state and environment flags."""
    monkeypatch.setenv("DATABASE_URL", "sqlite:///tmp.db")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    client = TestClient(retrain_service.create_app())
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["busy"] is False
    assert body["database"] is True
    assert body["mlflow_tracking_uri"] == "http://mlflow:5000"


def test_retrain_endpoint_returns_promotion_decision(monkeypatch: pytest.MonkeyPatch) -> None:
    """`POST /retrain` forwards overrides to `load_config` and returns the promotion summary."""
    captured: dict[str, Any] = {}

    def fake_load_config(overrides: list[str] | None = None) -> dict[str, Any]:
        captured["overrides"] = overrides
        return {"fake": True}

    def fake_retrain(cfg: Any) -> dict[str, Any]:
        captured["cfg"] = cfg
        return {
            "metrics": {"roc_auc": 0.87, "pr_auc": 0.83, "f1": 0.70},
            "promoted": True,
            "comparison": {"metric": "roc_auc", "challenger": 0.87, "champion": 0.84, "reason": "better"},
            "eval_window": "2017-07",
        }

    monkeypatch.setattr(retrain_service, "load_config", fake_load_config)
    monkeypatch.setattr(retrain_service, "retrain", fake_retrain)

    client = TestClient(retrain_service.create_app())
    response = client.post(
        "/retrain",
        json={"reason": "drift", "window": "2017-07", "drift_share": 0.73, "overrides": ["model=logreg"]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["promoted"] is True
    assert body["eval_window"] == "2017-07"
    assert body["reason"] == "drift"
    assert body["metrics"]["roc_auc"] == pytest.approx(0.87)
    assert captured["overrides"] == ["model=logreg"]


def test_retrain_returns_409_when_already_running() -> None:
    """Concurrent retrain requests are rejected with HTTP 409."""
    client = TestClient(retrain_service.create_app())
    assert retrain_service._RETRAIN_LOCK.acquire(blocking=False)
    try:
        response = client.post("/retrain", json={"reason": "manual"})
        assert response.status_code == 409
    finally:
        retrain_service._RETRAIN_LOCK.release()
