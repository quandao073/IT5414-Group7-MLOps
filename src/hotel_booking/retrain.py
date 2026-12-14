"""Retrain the model and promote it when it beats the champion by the margin set in `configs/promotion/`.

Run `uv run invoke retrain` or `uv run src/hotel_booking/retrain.py promotion.min_delta=0.002`. The Airflow `retrain`
DAG calls the retrain HTTP service (`retrain_service.py`), which invokes `retrain()` here.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from sqlalchemy import func, select

from hotel_booking.config import (
    GROUP_SIZE_COLUMN,
    ID_COLUMN,
    MODEL_INPUT_COLUMNS,
    RAW_NUMERIC_INPUTS,
    TARGET,
    TIME_COLUMN,
)
from hotel_booking.data import arrival_dates, read_split
from hotel_booking.evaluate import binary_metrics
from hotel_booking.prediction_log import connect, labels, prediction_logs
from hotel_booking.registry import (
    CHAMPION,
    CHALLENGER,
    MODEL_NAME,
    evaluate_and_promote,
    get_version_by_alias,
    load_model_by_alias,
    promote_challenger,
)
from hotel_booking.tracking import configure_logging
from hotel_booking.train import load_config, run_training

MIN_EVAL_ROWS = 20


def load_labeled_production_data(database_url: str) -> pd.DataFrame:
    """Load the latest logged input for every booking that has a released label (contract C9).

    Args:
        database_url: SQLAlchemy database URL containing `prediction_logs` and `labels`.

    Returns:
        DataFrame with `MODEL_INPUT_COLUMNS`, `TARGET`, `TIME_COLUMN`, `ID_COLUMN` and `month`, or empty DataFrame.
    """
    engine = connect(database_url)
    try:
        latest_per_booking = (
            select(
                prediction_logs.c.booking_id,
                func.max(prediction_logs.c.id).label("max_id"),
            )
            .where(prediction_logs.c.booking_id.is_not(None))
            .group_by(prediction_logs.c.booking_id)
            .subquery()
        )
        stmt = (
            select(
                prediction_logs.c.booking_id,
                prediction_logs.c.input,
                labels.c.is_canceled,
                labels.c.month,
            )
            .join(latest_per_booking, prediction_logs.c.id == latest_per_booking.c.max_id)
            .join(labels, prediction_logs.c.booking_id == labels.c.booking_id)
        )
        with engine.connect() as conn:
            rows = conn.execute(stmt).fetchall()
    finally:
        engine.dispose()

    if not rows:
        return pd.DataFrame()

    records: list[dict[str, Any]] = []
    for booking_id, raw_input, target_value, month in rows:
        record = dict(raw_input) if isinstance(raw_input, dict) else {}
        record[ID_COLUMN] = int(booking_id)
        record[TARGET] = int(target_value)
        record["month"] = str(month)
        records.append(record)

    frame = pd.DataFrame(records)
    missing = [col for col in MODEL_INPUT_COLUMNS if col not in frame.columns]
    if missing:
        logger.warning(f"Skipping labeled production rows: missing columns {missing}")
        return pd.DataFrame()

    for col in RAW_NUMERIC_INPUTS + [GROUP_SIZE_COLUMN]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame[TIME_COLUMN] = arrival_dates(frame)
    return frame


def prepare_retrain_splits(
    processed_dir: Path, database_url: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, str | None]:
    """Build train and evaluation splits, incorporating labeled production data when available.

    When `database_url` contains released labels with at least `MIN_EVAL_ROWS` rows and both target classes in the
    latest labeled month, that month becomes the evaluation split and all earlier labeled data (base train, base test
    and older labeled months) is combined for training. Otherwise falls back to `train.csv` and `test.csv`.

    Args:
        processed_dir: Folder containing `train.csv` and `test.csv`.
        database_url: Optional SQLAlchemy URL for PostgreSQL / SQLite prediction logs and labels.

    Returns:
        `(train_df, eval_df, eval_month)` where `eval_month` is `YYYY-MM` or `None` for the static test split.
    """
    base_train = read_split(processed_dir, "train")
    base_test = read_split(processed_dir, "test")
    if not database_url:
        return base_train, base_test, None

    try:
        labeled = load_labeled_production_data(database_url)
    except Exception as error:
        logger.warning(f"Could not read labeled production data ({error}); falling back to processed splits")
        return base_train, base_test, None

    if labeled.empty:
        return base_train, base_test, None

    latest_month = str(labeled["month"].max())
    eval_df = labeled[labeled["month"] == latest_month].drop(columns=["month"]).reset_index(drop=True)
    if len(eval_df) < MIN_EVAL_ROWS or eval_df[TARGET].nunique() < 2:
        logger.info(f"Latest labeled month {latest_month} has too few rows or one class; using static test split")
        return base_train, base_test, None

    older_labeled = labeled[labeled["month"] < latest_month].drop(columns=["month"])
    parts = [base_train, base_test]
    if not older_labeled.empty:
        parts.append(older_labeled)
    common_cols = [c for c in base_train.columns if all(c in p.columns for p in parts)]
    combined_train = pd.concat([p[common_cols] for p in parts], ignore_index=True)
    if ID_COLUMN in combined_train.columns:
        combined_train = combined_train.drop_duplicates(subset=[ID_COLUMN], keep="last").reset_index(drop=True)

    logger.info(
        f"Using labeled production data: train={len(combined_train)} rows, eval={latest_month} ({len(eval_df)} rows)"
    )
    return combined_train, eval_df, latest_month


def compare_and_promote_on_split(
    eval_df: pd.DataFrame,
    challenger_metrics: dict[str, float],
    metric: str = "roc_auc",
    min_delta: float = 0.0,
    name: str = MODEL_NAME,
) -> tuple[bool, dict[str, Any]]:
    """Evaluate the existing champion on `eval_df` and promote the challenger when it beats it by `min_delta`.

    Args:
        eval_df: Shared evaluation split (the latest labeled production month).
        challenger_metrics: Metrics of the newly trained challenger on `eval_df`.
        metric: Metric name to compare (`roc_auc`, `pr_auc`, `f1`, ...).
        min_delta: Minimum improvement required to promote.
        name: Registered model name.

    Returns:
        `(promoted, comparison_info)`.
    """
    challenger = get_version_by_alias(CHALLENGER, name)
    if challenger is None:
        raise ValueError(f"{name} has no {CHALLENGER} version.")
    champion = get_version_by_alias(CHAMPION, name)
    challenger_value = float(challenger_metrics[metric])
    info: dict[str, Any] = {"metric": metric, "challenger": challenger_value, "challenger_version": challenger.version}

    if champion is None:
        promoted = True
        info["reason"] = "no champion yet"
    else:
        champion_model = load_model_by_alias(CHAMPION, name)
        champion_proba = champion_model.predict_proba(eval_df[MODEL_INPUT_COLUMNS])[:, 1]
        champ_metrics = binary_metrics(eval_df[TARGET], champion_proba)
        champ_metrics["pr_auc"] = champ_metrics["average_precision"]
        champion_value = float(champ_metrics[metric])
        info.update({"champion": champion_value, "champion_version": champion.version})
        promoted = challenger_value > champion_value + min_delta
        info["reason"] = f"{metric} {challenger_value:.4f} vs {champion_value:.4f} (min delta {min_delta})"

    if promoted:
        promote_challenger(name)
    logger.info(f"Promote challenger v{challenger.version} on production split: {promoted} ({info['reason']})")
    return promoted, info


def retrain(
    cfg: DictConfig,
    train: pd.DataFrame | None = None,
    test: pd.DataFrame | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Train a new model, register it as challenger and promote it if it is better than the champion.

    Tracking and registration are always on here, whatever `train.tracking` and `train.register` say, because the
    comparison reads or updates the MLflow Model Registry. When `train` and `test` are omitted and `database_url`
    (or `DATABASE_URL`) holds released production labels, the latest labeled month is used as the shared evaluation
    split for both champion and challenger.

    Args:
        cfg: Composed config with `model`, `data`, `train` and `promotion` groups.
        train: Training split; read from `cfg.data.processed_dir` (plus labeled DB data) when `None`.
        test: Evaluation split; read from `cfg.data.processed_dir` (or latest labeled DB month) when `None`.
        database_url: Optional database URL override; defaults to `DATABASE_URL` env var.

    Returns:
        The evaluation `metrics`, whether the challenger was `promoted`, `comparison`, and `eval_window`.
    """
    eval_month: str | None = None
    if train is None and test is None:
        db_url = database_url if database_url is not None else os.getenv("DATABASE_URL")
        train, test, eval_month = prepare_retrain_splits(Path(cfg.data.processed_dir), db_url)

    # Train into a staging folder: `train.output_dir` is what the API serves, so it only changes on promotion.
    staging = Path(tempfile.mkdtemp(prefix="retrain-"))
    try:
        overrides = {"train": {"tracking": True, "register": True, "output_dir": str(staging)}}
        forced = OmegaConf.merge(cfg, overrides)
        assert isinstance(forced, DictConfig)
        metrics = run_training(forced, train, test)
        if eval_month is not None and test is not None:
            promoted, comparison = compare_and_promote_on_split(
                test, metrics, metric=cfg.promotion.metric, min_delta=cfg.promotion.min_delta
            )
        else:
            promoted, comparison = evaluate_and_promote(metric=cfg.promotion.metric, min_delta=cfg.promotion.min_delta)
        if promoted:
            shutil.copytree(staging, Path(cfg.train.output_dir), dirs_exist_ok=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    logger.info(f"Retrain finished, promoted={promoted}, eval_window={eval_month or 'test'}")
    return {"metrics": metrics, "promoted": promoted, "comparison": comparison, "eval_window": eval_month or "test"}


def main() -> None:
    """Command line entry point: `retrain.py [hydra overrides]`."""
    load_dotenv()
    cfg = load_config(overrides=sys.argv[1:])
    configure_logging(Path(cfg.train.log_dir) if cfg.train.log_dir else None)
    retrain(cfg)


if __name__ == "__main__":
    main()
