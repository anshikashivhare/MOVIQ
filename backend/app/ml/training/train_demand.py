"""Baseline model training pipeline for MOVIQ Passenger Demand forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from backend.app.ml.evaluation.metrics import evaluate_regression, is_xgboost_available
from backend.app.ml.features.demand_features import (
    DEMAND_TARGET_COL,
    add_demand_engineered_features,
    get_demand_feature_columns,
)
from backend.app.ml.preprocessing.splits import RANDOM_SEED, SplitResult
from backend.app.ml.preprocessing.tabular import build_tabular_preprocessor
from backend.app.ml.training.baselines import DemandGroupMeanBaseline


@dataclass
class DemandTrainingResult:
    """Results and diagnostics from Passenger Demand baseline training."""

    feature_names: list[str]
    area_redundancy_val_rows: list[dict[str, object]]
    metrics_rows: list[dict[str, object]]
    selected_include_area_label: bool
    xgboost_status: str


def _evaluate_area_label_redundancy_on_val(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> list[dict[str, object]]:
    """Compare stop_id alone vs. stop_id + area_label strictly on the validation set."""
    y_train = train_df[DEMAND_TARGET_COL].to_numpy(dtype=float)
    y_val = val_df[DEMAND_TARGET_COL].to_numpy(dtype=float)

    rows = []
    for include_area in (False, True):
        num_cols, cat_cols = get_demand_feature_columns(include_area_label=include_area)
        pre = build_tabular_preprocessor(num_cols, cat_cols, scale_numeric=True)
        X_train = pre.fit_transform(train_df[num_cols + cat_cols])
        X_val = pre.transform(val_df[num_cols + cat_cols])

        lr = LinearRegression().fit(X_train, y_train)
        rf = RandomForestRegressor(n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1).fit(X_train, y_train)

        for model_name, model in [("Linear Regression", lr), ("Random Forest Regressor", rf)]:
            scores = evaluate_regression(y_val, model.predict(X_val))
            rows.append(
                {
                    "location_features": "stop_id + area_label" if include_area else "stop_id only",
                    "feature_dim": int(X_train.shape[1]),
                    "model": model_name,
                    "split": "val",
                    **scores,
                }
            )
    return rows


def run_demand_baselines(
    split: SplitResult,
    processed_dir: Path,
    artifacts_dir: Path,
) -> DemandTrainingResult:
    """Train and evaluate Passenger Demand baseline models on group-aware splits."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_feat_df = add_demand_engineered_features(split.train_df)
    val_feat_df = add_demand_engineered_features(split.val_df)
    test_feat_df = add_demand_engineered_features(split.test_df)

    # Evaluate area_label redundancy on validation set only (test set untouched)
    redundancy_rows = _evaluate_area_label_redundancy_on_val(train_feat_df, val_feat_df)

    # Select stop_id-only (avoids 1:1 collinearity between stop_id and area_label)
    selected_include_area = False
    num_cols, cat_cols = get_demand_feature_columns(include_area_label=selected_include_area)
    preprocessor = build_tabular_preprocessor(num_cols, cat_cols, scale_numeric=True)

    X_train = preprocessor.fit_transform(train_feat_df[num_cols + cat_cols])
    X_val = preprocessor.transform(val_feat_df[num_cols + cat_cols])
    X_test = preprocessor.transform(test_feat_df[num_cols + cat_cols])
    feature_names = preprocessor.get_feature_names_out().tolist()

    y_train = train_feat_df[DEMAND_TARGET_COL].to_numpy(dtype=float)
    y_val = val_feat_df[DEMAND_TARGET_COL].to_numpy(dtype=float)
    y_test = test_feat_df[DEMAND_TARGET_COL].to_numpy(dtype=float)

    for split_name, mat, ref_df in [("train", X_train, train_feat_df), ("val", X_val, val_feat_df), ("test", X_test, test_feat_df)]:
        out_df = pd.DataFrame(mat, columns=feature_names)
        out_df.insert(0, "record_id", ref_df["record_id"].to_numpy())
        out_df[DEMAND_TARGET_COL] = ref_df[DEMAND_TARGET_COL].to_numpy()
        out_df.to_csv(processed_dir / f"demand_{split_name}.csv", index=False)

    metrics_rows: list[dict[str, object]] = []

    # 1. Group-mean baseline on (hour_regime, is_weekend, stop_id)
    mean_baseline = DemandGroupMeanBaseline().fit(train_feat_df, target_col=DEMAND_TARGET_COL)
    for split_name, eval_df, y_eval in [("val", val_feat_df, y_val), ("test", test_feat_df, y_test)]:
        scores = evaluate_regression(y_eval, mean_baseline.predict(eval_df))
        metrics_rows.append({"model": "Group Mean Baseline", "split": split_name, **scores})

    # 2. Linear Regression & Random Forest Regressor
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
            scores = evaluate_regression(y_eval, model.predict(X_eval))
            metrics_rows.append({"model": model_name, "split": split_name, **scores})
        slug = model_name.lower().replace(" ", "_")
        joblib.dump({"preprocessor": preprocessor, "model": model}, artifacts_dir / f"demand_{slug}.joblib")

    return DemandTrainingResult(
        feature_names=feature_names,
        area_redundancy_val_rows=redundancy_rows,
        metrics_rows=metrics_rows,
        selected_include_area_label=selected_include_area,
        xgboost_status=xgb_status,
    )
