"""Retrain the cancellation model on a schedule or when triggered by `monitor_drift`, then reload the API.

Like every DAG here it only orchestrates over HTTP: training runs in the `retrain` service (`retrain_service.py`,
contract C15) and model serving runs in `api` (contract C7), so the Airflow image needs no project dependencies.

Environment:
- `RETRAIN_SERVICE_URL` (default `http://retrain:8002`)
- `API_URL` (default `http://api:8000`)
- `RELOAD_TOKEN` (optional `X-Reload-Token` header for `POST /reload`)
- `RETRAIN_SCHEDULE` (default `@weekly`; set `none` to disable scheduled runs and use drift/manual triggers only)
- `RETRAIN_TIMEOUT_SECONDS` (default `1800`)
"""

import json
import os
import urllib.request
from datetime import datetime
from typing import Any

from airflow.sdk import dag, task

RETRAIN_SERVICE_URL = os.getenv("RETRAIN_SERVICE_URL", "http://retrain:8002")
API_URL = os.getenv("API_URL", "http://api:8000")
RELOAD_TOKEN = os.getenv("RELOAD_TOKEN", "")
RETRAIN_TIMEOUT_SECONDS = int(os.getenv("RETRAIN_TIMEOUT_SECONDS", "1800"))


def parse_schedule(raw: str | None) -> str | None:
    """Convert an environment schedule string into an Airflow schedule argument.

    Args:
        raw: Cron string, preset such as `@weekly`, or empty/`none`.

    Returns:
        Normalized schedule string, or `None` for manual/trigger-only execution.
    """
    if raw is None:
        return "@weekly"
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() == "none":
        return None
    return cleaned


SCHEDULE = parse_schedule(os.getenv("RETRAIN_SCHEDULE", "@weekly"))


def build_retrain_payload(conf: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize a DAG run's `conf` dictionary into the JSON body expected by `POST /retrain`.

    Args:
        conf: Trigger configuration (e.g. from `monitor_drift` or manual trigger), or `None` on scheduled runs.

    Returns:
        JSON-serializable dict for the retrain service.
    """
    data = conf or {}
    payload: dict[str, Any] = {
        "reason": str(data.get("reason") or "schedule"),
        "window": data.get("window") or None,
        "overrides": list(data.get("overrides") or []),
    }
    raw_share = data.get("drift_share")
    if raw_share not in (None, ""):
        payload["drift_share"] = float(raw_share)
    return payload


def build_reload_headers(token: str) -> dict[str, str]:
    """Build HTTP headers for `POST /reload` (contract C7).

    Args:
        token: Value of `RELOAD_TOKEN`, or empty string when authentication is disabled.

    Returns:
        Headers dictionary.
    """
    return {"X-Reload-Token": token} if token else {}


def should_reload(retrain_result: dict[str, Any]) -> bool:
    """Decide whether to reload the API after retraining.

    Args:
        retrain_result: JSON response from `POST /retrain`.

    Returns:
        True only when the challenger was promoted to champion.
    """
    return bool(retrain_result.get("promoted"))


@dag(
    dag_id="retrain",
    schedule=SCHEDULE,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["training", "ct"],
)
def retrain() -> None:
    """Trigger retraining, promote if better than champion, and hot-reload the serving API."""

    @task
    def run_retrain(dag_run: Any = None) -> dict[str, Any]:
        conf = getattr(dag_run, "conf", None) if dag_run is not None else None
        payload = build_retrain_payload(conf)
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{RETRAIN_SERVICE_URL}/retrain",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=RETRAIN_TIMEOUT_SECONDS) as response:
            result: dict[str, Any] = json.loads(response.read().decode())
        print(
            f"retrain finished: reason={result.get('reason')} eval_window={result.get('eval_window')} "
            f"promoted={result.get('promoted')} comparison={result.get('comparison')}"
        )
        return result

    @task.short_circuit
    def was_promoted(result: dict[str, Any]) -> bool:
        decision = should_reload(result)
        print(f"promoted={decision}; reload_api will {'run' if decision else 'be skipped'}")
        return decision

    @task
    def reload_api() -> dict[str, Any]:
        request = urllib.request.Request(
            f"{API_URL}/reload",
            data=b"",
            headers=build_reload_headers(RELOAD_TOKEN),
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            result: dict[str, Any] = json.loads(response.read().decode())
        print(
            f"reloaded API: {result.get('previous_version')} -> {result.get('current_version')} "
            f"(changed={result.get('changed')})"
        )
        return result

    @task
    def verify_api(reload_result: dict[str, Any]) -> dict[str, Any]:
        with urllib.request.urlopen(f"{API_URL}/health", timeout=30) as response:
            health: dict[str, Any] = json.loads(response.read().decode())
        expected = reload_result.get("current_version")
        actual = health.get("model_version")
        print(f"API /health: status={health.get('status')} model_version={actual}")
        if expected and actual != expected:
            raise RuntimeError(f"API model_version mismatch after reload: expected {expected}, got {actual}")
        return health

    result = run_retrain()
    promoted = was_promoted(result)
    reloaded = reload_api()
    verified = verify_api(reloaded)
    promoted >> reloaded >> verified


retrain()
