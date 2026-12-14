"""Baseline model training pipeline for MOVIQ ETA prediction (Experiments A and B)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from backend.app.ml.evaluation.metrics import evaluate_regression, is_xgboost_available
from backend.app.ml.features.eta_features import (
    ETA_TARGET_COL,
    add_eta_engineered_features,
    get_eta_feature_columns,
)
from backend.app.ml.preprocessing.splits import RANDOM_SEED, SplitResult
from backend.app.ml.preprocessing.tabular import build_tabular_preprocessor
from backend.app.ml.training.baselines import PhysicsEtaBaseline


@dataclass
class EtaExperimentResult:
    """Results and metadata for one ETA baseline experiment."""

    experiment_id: str
    experiment_label: str
    feature_names: list[str]
    metrics_rows: list[dict[str, object]]
    xgboost_status: str


def _save_preprocessed_split(
    matrix: np.ndarray,
    feature_names: list[str],
    target_series: pd.Series,
    record_ids: pd.Series,
    output_path: Path,
) -> None:
    """Persist transformed split features alongside record_id and target."""
    out_df = pd.DataFrame(matrix, columns=feature_names)
    out_df.insert(0, "record_id", record_ids.to_numpy())
    out_df[ETA_TARGET_COL] = target_series.to_numpy()
    out_df.to_csv(output_path, index=False)


def _run_eta_experiment(
    split: SplitResult,
    include_telemetry_speed: bool,
    experiment_id: str,
    experiment_label: str,
    processed_dir: Path,
    artifacts_dir: Path,
) -> EtaExperimentResult:
    """Fit preprocessor on train split and evaluate deterministic + ML baselines."""
    train_feat_df = add_eta_engineered_features(split.train_df)
    val_feat_df = add_eta_engineered_features(split.val_df)
    test_feat_df = add_eta_engineered_features(split.test_df)

    num_cols, cat_cols = get_eta_feature_columns(include_telemetry_speed=include_telemetry_speed)
    preprocessor = build_tabular_preprocessor(num_cols, cat_cols, scale_numeric=True)

    X_train = preprocessor.fit_transform(train_feat_df[num_cols + cat_cols])
    X_val = preprocessor.transform(val_feat_df[num_cols + cat_cols])
    X_test = preprocessor.transform(test_feat_df[num_cols + cat_cols])
    feature_names = preprocessor.get_feature_names_out().tolist()

    y_train = train_feat_df[ETA_TARGET_COL].to_numpy(dtype=float)
    y_val = val_feat_df[ETA_TARGET_COL].to_numpy(dtype=float)
    y_test = test_feat_df[ETA_TARGET_COL].to_numpy(dtype=float)

    prefix = f"eta_{experiment_id.lower()}"
    _save_preprocessed_split(
        X_train, feature_names, train_feat_df[ETA_TARGET_COL], train_feat_df["record_id"], processed_dir / f"{prefix}_train.csv"
    )
    _save_preprocessed_split(
        X_val, feature_names, val_feat_df[ETA_TARGET_COL], val_feat_df["record_id"], processed_dir / f"{prefix}_val.csv"
    )
    _save_preprocessed_split(
        X_test, feature_names, test_feat_df[ETA_TARGET_COL], test_feat_df["record_id"], processed_dir / f"{prefix}_test.csv"
    )

    metrics_rows: list[dict[str, object]] = []

    # 1. Deterministic physics baseline (fitted only on train_feat_df)
    physics = PhysicsEtaBaseline(use_telemetry_speed=include_telemetry_speed).fit(train_feat_df)
    for split_name, eval_df, y_eval in [("val", val_feat_df, y_val), ("test", test_feat_df, y_test)]:
        preds = physics.predict(eval_df)
        scores = evaluate_regression(y_eval, preds)
        metrics_rows.append(
            {
                "experiment": experiment_label,
                "model": "Physics ETA Baseline",
                "split": split_name,
                **scores,
            }
        )

    # 2. Linear Regression & Random Forest Regressor baselines
    models: dict[str, object] = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
    }

    xgb_ok, xgb_info = is_xgboost_available()
    xgb_status = f"installed ({xgb_info})" if xgb_ok else f"skipped ({xgb_info})"
    if xgb_ok:
        import xgboost as xgb

        models["XGBoost Regressor"] = xgb.XGBRegressor(
            n_estimators=100,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        for split_name, X_eval, y_eval in [("val", X_val, y_val), ("test", X_test, y_test)]:
            preds = model.predict(X_eval)
            scores = evaluate_regression(y_eval, preds)
            metrics_rows.append(
                {
                    "experiment": experiment_label,
                    "model": model_name,
                    "split": split_name,
                    **scores,
                }
            )
        slug = model_name.lower().replace(" ", "_")
        joblib.dump({"preprocessor": preprocessor, "model": model}, artifacts_dir / f"{prefix}_{slug}.joblib")

    return EtaExperimentResult(
        experiment_id=experiment_id,
        experiment_label=experiment_label,
        feature_names=feature_names,
        metrics_rows=metrics_rows,
        xgboost_status=xgb_status,
    )


def run_eta_baselines(
    split: SplitResult,
    processed_dir: Path,
    artifacts_dir: Path,
) -> list[EtaExperimentResult]:
    """Run Experiment A (Strict Pre-trip) and Experiment B (Telemetry-assisted) on the same splits."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    exp_a = _run_eta_experiment(
        split=split,
        include_telemetry_speed=False,
        experiment_id="exp_a",
        experiment_label="Exp A: Strict Pre-trip",
        processed_dir=processed_dir,
        artifacts_dir=artifacts_dir,
    )
    exp_b = _run_eta_experiment(
        split=split,
        include_telemetry_speed=True,
        experiment_id="exp_b",
        experiment_label="Exp B: Telemetry-assisted",
        processed_dir=processed_dir,
        artifacts_dir=artifacts_dir,
    )
    return [exp_a, exp_b]
