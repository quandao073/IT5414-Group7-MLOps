"""HTTP service exposing the retraining pipeline for the Airflow `retrain` DAG (contract C15).

Like the drift service (`drift_service.py`), this keeps all ML dependencies out of the Airflow image: the DAG
orchestrates over HTTP (`POST /retrain`) and then tells the API to reload (`POST /reload`).

Run locally: `uv run invoke serve-retrain` (port 8002).
"""

import os
import threading
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from loguru import logger
from pydantic import BaseModel, Field

from hotel_booking.retrain import retrain
from hotel_booking.train import load_config

load_dotenv()

_RETRAIN_LOCK = threading.Lock()


class RetrainRequest(BaseModel):
    """Payload accepted by `POST /retrain`."""

    reason: str = Field(default="manual", description="Trigger source: drift, schedule or manual.")
    window: str | None = Field(default=None, description="Optional drift window YYYY-MM that triggered retraining.")
    drift_share: float | None = Field(default=None, description="Optional drift share reported by the drift service.")
    overrides: list[str] = Field(default_factory=list, description="Optional Hydra config overrides.")


class RetrainResponse(BaseModel):
    """Result returned by `POST /retrain`."""

    reason: str
    window: str | None
    eval_window: str
    promoted: bool
    metrics: dict[str, float]
    comparison: dict[str, Any]


def create_app() -> FastAPI:
    """Build the FastAPI application for triggering retraining jobs.

    Returns:
        Configured FastAPI app with `/health` and `/retrain`.
    """
    app = FastAPI(title="Hotel Booking Retrain Service", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        """Liveness check used by Docker healthcheck and the `stack_health` DAG."""
        return {
            "status": "ok",
            "busy": _RETRAIN_LOCK.locked(),
            "database": bool(os.getenv("DATABASE_URL")),
            "mlflow_tracking_uri": os.getenv("MLFLOW_TRACKING_URI", ""),
        }

    @app.post("/retrain", response_model=RetrainResponse)
    def trigger_retrain(payload: RetrainRequest | None = None) -> RetrainResponse:
        """Run `retrain()` with optional Hydra overrides and return the promotion decision."""
        request = payload or RetrainRequest()
        if not _RETRAIN_LOCK.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="A retrain job is already running.")
        try:
            logger.info(
                f"Retrain requested: reason={request.reason}, window={request.window}, "
                f"drift_share={request.drift_share}, overrides={request.overrides}"
            )
            cfg = load_config(overrides=request.overrides)
            result = retrain(cfg)
            return RetrainResponse(
                reason=request.reason,
                window=request.window,
                eval_window=str(result["eval_window"]),
                promoted=bool(result["promoted"]),
                metrics={k: float(v) for k, v in result["metrics"].items()},
                comparison=result["comparison"],
            )
        except HTTPException:
            raise
        except Exception as error:
            logger.exception("Retrain job failed")
            raise HTTPException(status_code=500, detail=str(error)) from error
        finally:
            _RETRAIN_LOCK.release()

    return app


app = create_app()
