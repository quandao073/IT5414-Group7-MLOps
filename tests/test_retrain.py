from pathlib import Path

import mlflow
import pytest

from hotel_booking import retrain, train
from tests.test_registry import alias_version
from tests.test_train import make_config


@pytest.fixture(autouse=True)
def sqlite_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A SQLite tracking store and registry per test."""
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)


def test_promotion_threshold_is_in_the_hydra_config() -> None:
    """The metric and the minimum improvement are config values that can be overridden."""
    cfg = train.load_config(overrides=["promotion.min_delta=0.01"])
    assert cfg.promotion.metric == "roc_auc" and cfg.promotion.min_delta == 0.01
    assert train.load_config().promotion.min_delta == 0.0


def test_first_retrain_becomes_champion_even_when_tracking_is_off(tmp_path: Path, processed_dir: Path) -> None:
    """Retraining forces tracking and registration, and with no champion the new model is promoted."""
    cfg = make_config(tmp_path, processed_dir, "train.tracking=false", "train.register=false")
    result = retrain.retrain(cfg)
    assert result["promoted"] is True and result["comparison"]["reason"] == "no champion yet"
    assert alias_version("champion") == 1
    assert {"roc_auc", "pr_auc", "f1"} <= result["metrics"].keys()


def test_min_delta_from_config_decides_the_promotion(tmp_path: Path, processed_dir: Path) -> None:
    """A margin no model can reach keeps the champion; a negative margin lets the challenger win."""
    retrain.retrain(make_config(tmp_path, processed_dir))
    strict = retrain.retrain(make_config(tmp_path, processed_dir, "promotion.min_delta=0.5"))
    assert strict["promoted"] is False
    assert alias_version("champion") == 1
    assert alias_version("challenger") == 2
    lenient = retrain.retrain(make_config(tmp_path, processed_dir, "promotion.min_delta=-1.0"))
    assert lenient["promoted"] is True
    assert alias_version("champion") == 3


def test_only_a_promoted_model_replaces_the_served_artifacts(tmp_path: Path, processed_dir: Path) -> None:
    """The API serves `train.output_dir`, so a challenger that loses must leave it untouched."""
    served = tmp_path / "models" / "model_card.json"
    retrain.retrain(make_config(tmp_path, processed_dir))
    champion_card = served.read_text(encoding="utf-8")
    assert retrain.retrain(make_config(tmp_path, processed_dir, "promotion.min_delta=0.5"))["promoted"] is False
    assert served.read_text(encoding="utf-8") == champion_card
    assert retrain.retrain(make_config(tmp_path, processed_dir, "promotion.min_delta=-1.0"))["promoted"] is True
    assert served.read_text(encoding="utf-8") != champion_card


def test_retrain_uses_labeled_production_month_when_database_has_labels(
    tmp_path: Path, processed_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When `DATABASE_URL` has logged inputs and released labels, the latest month is used as the shared eval split."""
    from hotel_booking import data, prediction_log

    db_url = f"sqlite:///{tmp_path / 'hotel.db'}"
    engine = prediction_log.connect(db_url)
    test_df = data.read_split(processed_dir, "test").head(60).reset_index(drop=True)
    record = prediction_log.PredictionRecord(
        endpoint="/predict/batch",
        model_version="v1",
        backend="joblib",
        threshold=0.5,
        latency_ms=12.0,
        inputs=test_df[data.INPUT_COLUMNS + ["rooms_in_booking"]],
        probabilities=[0.5] * len(test_df),
        booking_ids=test_df["booking_id"].tolist(),
        replay_month="2017-07",
        warnings=[],
    )
    prediction_log.PredictionLog(engine).write(record)
    prediction_log.write_labels(engine, test_df, month="2017-07", id_column="booking_id", target="is_canceled")
    engine.dispose()

    monkeypatch.setenv("DATABASE_URL", db_url)
    first = retrain.retrain(make_config(tmp_path, processed_dir))
    assert first["promoted"] is True
    assert first["eval_window"] == "2017-07"

    second = retrain.retrain(make_config(tmp_path, processed_dir, "promotion.min_delta=0.5"))
    assert second["promoted"] is False
    assert second["eval_window"] == "2017-07"
    assert "champion" in second["comparison"]
