"""Unit tests for the `retrain` Airflow DAG (Airflow stubbed out, mirroring `test_monitor_drift_dag.py`)."""

import importlib.util
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

DAG_FILE = Path(__file__).resolve().parents[1] / "airflow" / "dags" / "retrain.py"


class _Chain:
    """Stand-in for a task or operator: accepts `>>` and ignores everything else."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Accept any arguments."""

    def __rshift__(self, other: Any) -> Any:
        """Chain tasks."""
        return other


def _decorator(function: Callable[..., Any] | None = None, **kwargs: Any) -> Any:
    """Stand-in for `@dag` and `@task`: calling the decorated function returns a chainable object."""
    if function is None:
        return _decorator
    return lambda *args, **kw: _Chain()


@pytest.fixture(scope="module")
def dag_module() -> types.ModuleType:
    """The `retrain` DAG module imported with `airflow.sdk` stubbed out."""
    sdk = types.ModuleType("airflow.sdk")
    sdk.dag = _decorator  # type: ignore[attr-defined]
    sdk.task = type("Task", (), {"__call__": staticmethod(_decorator), "short_circuit": staticmethod(_decorator)})()  # type: ignore[attr-defined]
    stubs = {
        "airflow": types.ModuleType("airflow"),
        "airflow.sdk": sdk,
    }
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location("retrain_dag", DAG_FILE)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, original in saved.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original
    return module


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "@weekly"),
        ("@weekly", "@weekly"),
        ("0 2 * * 0", "0 2 * * 0"),
        ("none", None),
        ("None", None),
        ("   ", None),
    ],
)
def test_parse_schedule(dag_module: types.ModuleType, raw: str | None, expected: str | None) -> None:
    """Empty or `none` disables scheduled runs; valid expressions pass through."""
    assert dag_module.parse_schedule(raw) == expected


def test_build_retrain_payload_from_drift_trigger(dag_module: types.ModuleType) -> None:
    """String XCom values from `monitor_drift` are converted to the JSON types expected by `/retrain`."""
    payload = dag_module.build_retrain_payload({"reason": "drift", "window": "2017-07", "drift_share": "0.73"})
    assert payload == {"reason": "drift", "window": "2017-07", "overrides": [], "drift_share": 0.73}


def test_build_retrain_payload_defaults_for_scheduled_run(dag_module: types.ModuleType) -> None:
    """A scheduled run without conf sends reason='schedule' and no drift_share."""
    payload = dag_module.build_retrain_payload(None)
    assert payload == {"reason": "schedule", "window": None, "overrides": []}


def test_reload_helpers_and_defaults(dag_module: types.ModuleType) -> None:
    """Reload runs only on promotion, attaches token header when set, and targets compose services."""
    assert dag_module.should_reload({"promoted": True}) is True
    assert dag_module.should_reload({"promoted": False}) is False
    assert dag_module.build_reload_headers("") == {}
    assert dag_module.build_reload_headers("secret") == {"X-Reload-Token": "secret"}
    assert dag_module.RETRAIN_SERVICE_URL.endswith(":8002")
    assert dag_module.API_URL.endswith(":8000")
