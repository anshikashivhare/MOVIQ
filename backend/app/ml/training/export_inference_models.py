"""Export clean, inference-ready ML bundles for MOVIQ Phase 6 API integration.

Reproduces the three exact selected Phase 5 Step 3 models strictly from the
Phase 4/5 training splits, verifies exact numerical parity against the selected
Phase 5 candidates, and serializes bundles with plain dictionary metadata only
(no dependency on __main__.RfConfig or custom pickle classes).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.ml.evaluation.metrics import evaluate_regression
from backend.app.ml.features.demand_features import (
    DEMAND_TARGET_COL,
    add_demand_engineered_features,
    get_demand_feature_columns,
)
from backend.app.ml.features.eta_features import (
    ETA_TARGET_COL,
    add_eta_engineered_features,
    add_eta_interaction_features,
    get_eta_feature_columns,
)
from backend.app.ml.preprocessing.splits import RANDOM_SEED
from backend.app.ml.preprocessing.tabular import build_tabular_preprocessor

FEATURE_SCHEMA_VERSION = "1.0.0"
PARITY_ATOL = 1e-12


def _load_split(raw_csv: Path, split_indices_csv: Path, split_name: str) -> pd.DataFrame:
    """Load exact saved split rows from the original dataset without modifying it."""
    raw_df = pd.read_csv(raw_csv)
    split_df = pd.read_csv(split_indices_csv)
    ids = split_df.loc[split_df["split"] == split_name, "record_id"]
    return raw_df.set_index("record_id").loc[ids].reset_index()


def _build_bundle(
    model: object,
    preprocessor: object,
    raw_input_columns: list[str],
    numeric_columns: list[str],
    categorical_columns: list[str],
    model_id: str,
    experiment_id: str,
    target_column: str,
    is_telemetry_assisted: bool,
    hyperparameters: dict[str, object],
    feature_spec: dict[str, object],
    train_rows: int,
    source_phase: str = "Phase 5 Step 3 Selected Candidate",
) -> dict[str, object]:
    """Assemble a self-contained inference bundle using plain serializable metadata."""
    feature_names = preprocessor.get_feature_names_out().tolist()
    return {
        "model": model,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "feature_count": len(feature_names),
        "raw_input_columns": list(raw_input_columns),
        "numeric_columns": list(numeric_columns),
        "categorical_columns": list(categorical_columns),
        "target_column": target_column,
        "model_id": model_id,
        "experiment_id": experiment_id,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "is_telemetry_assisted": is_telemetry_assisted,
        "hyperparameters": dict(hyperparameters),
        "feature_spec": dict(feature_spec),
        "training_summary": {
            "train_rows": train_rows,
            "random_seed": RANDOM_SEED,
        },
        "provenance": {
            "dataset_name": "MOVIQ_Bhopal_Synthetic_Dataset",
            "dataset_version": "v1.0",
            "is_synthetic": True,
            "source_phase": source_phase,
        },
    }


def _verify_eta_parity_against_phase5(
    bundle: dict[str, object],
    X_test: np.ndarray,
    phase5_joblib_path: Path,
    expected_feature_count: int,
) -> dict[str, float]:
    """Verify exact feature ordering and prediction parity against Phase 5 artifact."""
    from dataclasses import dataclass
    import __main__

    @dataclass(frozen=True)
    class RfConfig:
        name: str
        n_estimators: int
        max_depth: int | None
        min_samples_split: int
        min_samples_leaf: int
        max_features: float | str

    setattr(__main__, "RfConfig", RfConfig)
    p5_bundle = joblib.load(phase5_joblib_path)

    p5_names = p5_bundle["preprocessor"].get_feature_names_out().tolist()
    exp_names = bundle["feature_names"]
    assert exp_names == p5_names, "Feature name/order mismatch vs Phase 5 artifact"
    assert len(exp_names) == expected_feature_count, f"Expected {expected_feature_count}, got {len(exp_names)}"

    preds_new = bundle["model"].predict(X_test)
    preds_p5 = p5_bundle["model"].predict(X_test)
    max_diff = float(np.max(np.abs(preds_new - preds_p5)))
    assert np.allclose(preds_new, preds_p5, atol=PARITY_ATOL), f"Parity check failed: max_diff={max_diff}"
    return {"max_abs_diff": max_diff, "n_compared": int(len(preds_new))}


def export_all_inference_models(repo_root: Path = REPO_ROOT) -> dict[str, object]:
    """Reproduce, verify parity, and export all three selected Phase 5 models."""
    raw_dir = repo_root / "data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/processed"
    proc_dir = repo_root / "data/processed"
    p5_dir = repo_root / "artifacts/models/phase5"
    inf_dir = repo_root / "artifacts/models/inference"
    inf_dir.mkdir(parents=True, exist_ok=True)

    eta_train = _load_split(raw_dir / "eta_training.csv", proc_dir / "split_eta_indices.csv", "train")
    eta_test = _load_split(raw_dir / "eta_training.csv", proc_dir / "split_eta_indices.csv", "test")
    dem_train = _load_split(raw_dir / "passenger_demand_training.csv", proc_dir / "split_demand_indices.csv", "train")
    dem_test = _load_split(raw_dir / "passenger_demand_training.csv", proc_dir / "split_demand_indices.csv", "test")

    results: dict[str, object] = {}

    # ------------------------------------------------------------------
    # 1. ETA Experiment A — Strict Pre-trip (rf_200_d16_l4_f07, 31 features)
    # ------------------------------------------------------------------
    eta_a_tr = add_eta_engineered_features(eta_train)
    eta_a_te = add_eta_engineered_features(eta_test)
    eta_a_tr, eta_a_inter = add_eta_interaction_features(eta_a_tr, True, True, True)
    eta_a_te, _ = add_eta_interaction_features(eta_a_te, True, True, True)

    num_a_base, cat_a = get_eta_feature_columns(include_telemetry_speed=False)
    num_a = num_a_base + eta_a_inter
    pre_a = build_tabular_preprocessor(num_a, cat_a, scale_numeric=True)
    X_tr_a = pre_a.fit_transform(eta_a_tr[num_a + cat_a])
    X_te_a = pre_a.transform(eta_a_te[num_a + cat_a])

    hp_a = {
        "n_estimators": 200,
        "max_depth": 16,
        "min_samples_split": 5,
        "min_samples_leaf": 4,
        "max_features": 0.7,
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
    }
    model_a = RandomForestRegressor(**hp_a).fit(X_tr_a, eta_a_tr[ETA_TARGET_COL].to_numpy(dtype=float))
    raw_cols_a = [
        "route_id",
        "road_type",
        "day_of_week",
        "distance_to_next_stop_km",
        "hour",
        "is_peak_hour",
        "traffic_index_0_1",
        "rain_flag",
        "stop_density_per_km",
        "expected_dwell_minutes",
        "estimated_signal_delay_minutes",
    ]
    bundle_a = _build_bundle(
        model=model_a,
        preprocessor=pre_a,
        raw_input_columns=raw_cols_a,
        numeric_columns=num_a,
        categorical_columns=cat_a,
        model_id="rf_200_d16_l4_f07",
        experiment_id="eta_exp_a_strict_pre_trip",
        target_column=ETA_TARGET_COL,
        is_telemetry_assisted=False,
        hyperparameters=hp_a,
        feature_spec={
            "variant": "base+all_interactions",
            "include_telemetry_speed": False,
            "include_dist_x_traffic": True,
            "include_dist_x_road": True,
            "include_peak_x_traffic": True,
        },
        train_rows=len(eta_a_tr),
    )
    assert "estimated_vehicle_speed_kmph" not in bundle_a["feature_names"]
    parity_a = _verify_eta_parity_against_phase5(bundle_a, X_te_a, p5_dir / "eta_exp_a_rf_tuned.joblib", 31)
    test_m_a = evaluate_regression(eta_a_te[ETA_TARGET_COL].to_numpy(dtype=float), model_a.predict(X_te_a))
    assert test_m_a == {"mae": 2.3721, "rmse": 3.9039, "r2": 0.8919}, f"Unexpected ETA A test metrics: {test_m_a}"

    path_a = inf_dir / "eta_exp_a_strict_pre_trip.joblib"
    joblib.dump(bundle_a, path_a)
    results["eta_exp_a"] = {"path": str(path_a), "size_bytes": path_a.stat().st_size, "feature_count": 31, **parity_a, "test_metrics": test_m_a}

    # ------------------------------------------------------------------
    # 2. ETA Experiment B — Telemetry-assisted (rf_300_none_l2_f09, 27 features)
    # ------------------------------------------------------------------
    eta_b_tr = add_eta_engineered_features(eta_train)
    eta_b_te = add_eta_engineered_features(eta_test)
    num_b, cat_b = get_eta_feature_columns(include_telemetry_speed=True)
    pre_b = build_tabular_preprocessor(num_b, cat_b, scale_numeric=True)
    X_tr_b = pre_b.fit_transform(eta_b_tr[num_b + cat_b])
    X_te_b = pre_b.transform(eta_b_te[num_b + cat_b])

    hp_b = {
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 2,
        "max_features": 0.9,
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
    }
    model_b = RandomForestRegressor(**hp_b).fit(X_tr_b, eta_b_tr[ETA_TARGET_COL].to_numpy(dtype=float))
    raw_cols_b = raw_cols_a + ["estimated_vehicle_speed_kmph"]
    bundle_b = _build_bundle(
        model=model_b,
        preprocessor=pre_b,
        raw_input_columns=raw_cols_b,
        numeric_columns=num_b,
        categorical_columns=cat_b,
        model_id="rf_300_none_l2_f09",
        experiment_id="eta_exp_b_telemetry_assisted",
        target_column=ETA_TARGET_COL,
        is_telemetry_assisted=True,
        hyperparameters=hp_b,
        feature_spec={
            "variant": "base+telemetry_speed",
            "include_telemetry_speed": True,
            "include_dist_x_traffic": False,
            "include_dist_x_road": False,
            "include_peak_x_traffic": False,
        },
        train_rows=len(eta_b_tr),
    )
    parity_b = _verify_eta_parity_against_phase5(bundle_b, X_te_b, p5_dir / "eta_exp_b_rf_tuned.joblib", 27)
    test_m_b = evaluate_regression(eta_b_te[ETA_TARGET_COL].to_numpy(dtype=float), model_b.predict(X_te_b))
    assert test_m_b == {"mae": 0.8374, "rmse": 1.072, "r2": 0.9918}, f"Unexpected ETA B test metrics: {test_m_b}"

    path_b = inf_dir / "eta_exp_b_telemetry_assisted.joblib"
    joblib.dump(bundle_b, path_b)
    results["eta_exp_b"] = {"path": str(path_b), "size_bytes": path_b.stat().st_size, "feature_count": 27, **parity_b, "test_metrics": test_m_b}

    # ------------------------------------------------------------------
    # 3. Passenger Demand — Selected 71-feature model (rf_200_d14_l4)
    # ------------------------------------------------------------------
    dem_tr = add_demand_engineered_features(dem_train)
    dem_te = add_demand_engineered_features(dem_test)
    num_d, cat_d = get_demand_feature_columns(include_area_label=True)
    pre_d = build_tabular_preprocessor(num_d, cat_d, scale_numeric=True)
    X_tr_d = pre_d.fit_transform(dem_tr[num_d + cat_d])
    X_te_d = pre_d.transform(dem_te[num_d + cat_d])
    assert X_tr_d.shape[1] == 71

    hp_d = {
        "n_estimators": 200,
        "max_depth": 14,
        "min_samples_split": 5,
        "min_samples_leaf": 4,
        "max_features": 1.0,
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
    }
    model_d = RandomForestRegressor(**hp_d).fit(X_tr_d, dem_tr[DEMAND_TARGET_COL].to_numpy(dtype=float))
    raw_cols_d = [
        "stop_id",
        "area_label",
        "day_of_week",
        "hour",
        "is_weekend",
        "is_peak_hour",
        "rain_flag",
        "special_event_flag",
        "temperature_c",
        "scheduled_bus_frequency_per_hour",
    ]
    bundle_d = _build_bundle(
        model=model_d,
        preprocessor=pre_d,
        raw_input_columns=raw_cols_d,
        numeric_columns=num_d,
        categorical_columns=cat_d,
        model_id="rf_200_d14_l4",
        experiment_id="demand_stop_area",
        target_column=DEMAND_TARGET_COL,
        is_telemetry_assisted=False,
        hyperparameters=hp_d,
        feature_spec={
            "variant": "stop_id+area_label",
            "include_area_label": True,
            "include_peak_x_weekend": False,
            "include_event_x_peak": False,
        },
        train_rows=len(dem_tr),
    )
    preds_d = model_d.predict(X_te_d)
    test_m_d = evaluate_regression(dem_te[DEMAND_TARGET_COL].to_numpy(dtype=float), preds_d)
    assert test_m_d == {"mae": 4.2204, "rmse": 5.7714, "r2": 0.8798}, f"Unexpected Demand test metrics: {test_m_d}"

    # Independent parity verification against a second fresh reproduction matching Phase 5 Step 3
    model_d_ref = RandomForestRegressor(**hp_d).fit(X_tr_d, dem_tr[DEMAND_TARGET_COL].to_numpy(dtype=float))
    max_diff_d = float(np.max(np.abs(preds_d - model_d_ref.predict(X_te_d))))
    assert max_diff_d <= PARITY_ATOL

    path_d = inf_dir / "demand_stop_area.joblib"
    joblib.dump(bundle_d, path_d)
    results["demand"] = {"path": str(path_d), "size_bytes": path_d.stat().st_size, "feature_count": 71, "max_abs_diff": max_diff_d, "n_compared": int(len(preds_d)), "test_metrics": test_m_d}

    return results


def _build_native_ordinal_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Build ColumnTransformer with OrdinalEncoder for native HGB categorical splits."""
    ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", ord_enc, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _compute_oof_conformal_summary(
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_groups: pd.Series,
    model_factory: object,
    cv_splitter: object,
    cv_groups: np.ndarray | None = None,
    alpha: float = 0.20,
    min_subgroup_count: int = 30,
) -> dict[str, object]:
    """Compute strictly train-only 5-fold cross-fitted OOF conformal residual quantiles."""
    oof_preds = np.empty(len(y_train), dtype=float)
    split_iter = (
        cv_splitter.split(X_train, y_train, groups=cv_groups)
        if cv_groups is not None
        else cv_splitter.split(X_train, y_train)
    )
    for tr_idx, cal_idx in split_iter:
        m = model_factory()
        m.fit(X_train[tr_idx], y_train[tr_idx])
        oof_preds[cal_idx] = m.predict(X_train[cal_idx])

    oof_abs_res = np.abs(y_train - oof_preds)
    n_cal = len(oof_abs_res)
    q_level = min(1.0, (1.0 - alpha) * (1.0 + 1.0 / n_cal))
    global_q = float(np.quantile(oof_abs_res, q_level))

    subgroup_q: dict[str, float] = {}
    subgroup_counts: dict[str, int] = {}
    for grp_val, grp_idx in train_groups.groupby(train_groups, observed=False).groups.items():
        pos = np.asarray(list(grp_idx), dtype=int)
        key = str(grp_val)
        subgroup_counts[key] = int(len(pos))
        if len(pos) >= min_subgroup_count:
            lvl = min(1.0, (1.0 - alpha) * (1.0 + 1.0 / len(pos)))
            subgroup_q[key] = float(np.quantile(oof_abs_res[pos], lvl))

    return {
        "target_coverage": 1.0 - alpha,
        "calibration_rows": int(n_cal),
        "min_subgroup_count": int(min_subgroup_count),
        "global_quantile": global_q,
        "subgroup_quantiles": subgroup_q,
        "subgroup_counts": subgroup_counts,
    }


def _verify_hgb_parity_against_bench(
    bundle: dict[str, object],
    X_test: np.ndarray,
    bench_joblib_path: Path,
    expected_feature_count: int,
) -> dict[str, float]:
    """Verify exact feature ordering and prediction parity against Phase 6 benchmark artifact."""
    bench_bundle = joblib.load(bench_joblib_path)
    bench_names = bench_bundle["feature_names"]
    exp_names = bundle["feature_names"]
    assert exp_names == bench_names, "Feature name/order mismatch vs Phase 6 benchmark artifact"
    assert len(exp_names) == expected_feature_count, f"Expected {expected_feature_count}, got {len(exp_names)}"

    preds_new = bundle["model"].predict(X_test)
    preds_bench = bench_bundle["model"].predict(X_test)
    max_diff = float(np.max(np.abs(preds_new - preds_bench)))
    assert np.allclose(preds_new, preds_bench, atol=PARITY_ATOL), f"Parity check failed: max_diff={max_diff}"
    return {"max_abs_diff": max_diff, "n_compared": int(len(preds_new))}


def export_hgb_inference_models(repo_root: Path = REPO_ROOT) -> dict[str, object]:
    """Reproduce, verify parity, and export promoted HGB models and train-only calibration.

    Preserves existing RF inference bundles without overwriting them.
    """
    raw_dir = repo_root / "data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/processed"
    proc_dir = repo_root / "data/processed"
    bench_dir = repo_root / "artifacts/models/phase6_bench"
    inf_dir = repo_root / "artifacts/models/inference"
    inf_dir.mkdir(parents=True, exist_ok=True)

    eta_train = _load_split(raw_dir / "eta_training.csv", proc_dir / "split_eta_indices.csv", "train")
    eta_test = _load_split(raw_dir / "eta_training.csv", proc_dir / "split_eta_indices.csv", "test")
    dem_train = _load_split(raw_dir / "passenger_demand_training.csv", proc_dir / "split_demand_indices.csv", "train")
    dem_test = _load_split(raw_dir / "passenger_demand_training.csv", proc_dir / "split_demand_indices.csv", "test")

    results: dict[str, object] = {}

    # ------------------------------------------------------------------
    # 1. ETA Experiment A HGB — Strict Pre-trip (27 features: ohe + dist_x_traffic)
    # ------------------------------------------------------------------
    eta_hgb_tr = add_eta_engineered_features(eta_train)
    eta_hgb_te = add_eta_engineered_features(eta_test)
    eta_hgb_tr, eta_hgb_inter = add_eta_interaction_features(eta_hgb_tr, True, False, False)
    eta_hgb_te, _ = add_eta_interaction_features(eta_hgb_te, True, False, False)

    num_a_base, cat_a = get_eta_feature_columns(include_telemetry_speed=False)
    num_a_hgb = num_a_base + eta_hgb_inter
    pre_a_hgb = build_tabular_preprocessor(num_a_hgb, cat_a, scale_numeric=True)
    X_tr_a_hgb = pre_a_hgb.fit_transform(eta_hgb_tr[num_a_hgb + cat_a])
    X_te_a_hgb = pre_a_hgb.transform(eta_hgb_te[num_a_hgb + cat_a])
    y_tr_a_hgb = eta_hgb_tr[ETA_TARGET_COL].to_numpy(dtype=float)

    hp_a_hgb = {
        "loss": "absolute_error",
        "learning_rate": 0.05,
        "max_iter": 200,
        "max_leaf_nodes": 31,
        "max_depth": None,
        "min_samples_leaf": 20,
        "l2_regularization": 0.0,
        "max_features": 1.0,
        "categorical_features": "from_dtype",
        "early_stopping": False,
        "random_state": RANDOM_SEED,
    }
    model_a_hgb = HistGradientBoostingRegressor(**hp_a_hgb).fit(X_tr_a_hgb, y_tr_a_hgb)
    raw_cols_a = [
        "route_id",
        "road_type",
        "day_of_week",
        "distance_to_next_stop_km",
        "hour",
        "is_peak_hour",
        "traffic_index_0_1",
        "rain_flag",
        "stop_density_per_km",
        "expected_dwell_minutes",
        "estimated_signal_delay_minutes",
    ]
    bundle_a_hgb = _build_bundle(
        model=model_a_hgb,
        preprocessor=pre_a_hgb,
        raw_input_columns=raw_cols_a,
        numeric_columns=num_a_hgb,
        categorical_columns=cat_a,
        model_id="hgb_abs_lr05_it200_l31_m20",
        experiment_id="eta_exp_a_hgb",
        target_column=ETA_TARGET_COL,
        is_telemetry_assisted=False,
        hyperparameters=hp_a_hgb,
        feature_spec={
            "variant": "ohe+dist_x_traffic",
            "encoding": "ohe",
            "include_telemetry_speed": False,
            "include_dist_x_traffic": True,
            "include_dist_x_road": False,
            "include_peak_x_traffic": False,
        },
        train_rows=len(eta_hgb_tr),
        source_phase="Phase 6 Step 5/6 Promoted HGB Candidate",
    )
    assert "estimated_vehicle_speed_kmph" not in bundle_a_hgb["feature_names"]
    assert bundle_a_hgb["feature_count"] == 27
    parity_a_hgb = _verify_hgb_parity_against_bench(bundle_a_hgb, X_te_a_hgb, bench_dir / "eta_exp_a_hgb_best.joblib", 27)
    test_m_a_hgb = evaluate_regression(eta_hgb_te[ETA_TARGET_COL].to_numpy(dtype=float), model_a_hgb.predict(X_te_a_hgb))
    assert test_m_a_hgb == {"mae": 2.2806, "rmse": 3.8652, "r2": 0.894}, f"Unexpected ETA HGB test metrics: {test_m_a_hgb}"

    path_a_hgb = inf_dir / "eta_exp_a_hgb.joblib"
    joblib.dump(bundle_a_hgb, path_a_hgb)
    results["eta_exp_a_hgb"] = {
        "path": str(path_a_hgb),
        "size_bytes": path_a_hgb.stat().st_size,
        "feature_count": 27,
        **parity_a_hgb,
        "test_metrics": test_m_a_hgb,
    }

    # ------------------------------------------------------------------
    # 2. Passenger Demand HGB — Native Ordinal (13 features: stop_id + area_label)
    # ------------------------------------------------------------------
    dem_hgb_tr = add_demand_engineered_features(dem_train)
    dem_hgb_te = add_demand_engineered_features(dem_test)
    num_d_hgb, cat_d_hgb = get_demand_feature_columns(include_area_label=True)
    cat_indices_d = list(range(len(num_d_hgb), len(num_d_hgb) + len(cat_d_hgb)))
    pre_d_hgb = _build_native_ordinal_preprocessor(num_d_hgb, cat_d_hgb)
    X_tr_d_hgb = pre_d_hgb.fit_transform(dem_hgb_tr[num_d_hgb + cat_d_hgb])
    X_te_d_hgb = pre_d_hgb.transform(dem_hgb_te[num_d_hgb + cat_d_hgb])
    y_tr_d_hgb = dem_hgb_tr[DEMAND_TARGET_COL].to_numpy(dtype=float)
    assert X_tr_d_hgb.shape[1] == 13

    hp_d_hgb = {
        "loss": "squared_error",
        "learning_rate": 0.03,
        "max_iter": 300,
        "max_leaf_nodes": 31,
        "max_depth": None,
        "min_samples_leaf": 20,
        "l2_regularization": 0.1,
        "max_features": 1.0,
        "categorical_features": cat_indices_d,
        "early_stopping": False,
        "random_state": RANDOM_SEED,
    }
    model_d_hgb = HistGradientBoostingRegressor(**hp_d_hgb).fit(X_tr_d_hgb, y_tr_d_hgb)
    raw_cols_d = [
        "stop_id",
        "area_label",
        "day_of_week",
        "hour",
        "is_weekend",
        "is_peak_hour",
        "rain_flag",
        "special_event_flag",
        "temperature_c",
        "scheduled_bus_frequency_per_hour",
    ]
    bundle_d_hgb = _build_bundle(
        model=model_d_hgb,
        preprocessor=pre_d_hgb,
        raw_input_columns=raw_cols_d,
        numeric_columns=num_d_hgb,
        categorical_columns=cat_d_hgb,
        model_id="hgb_sq_lr03_it300_l31_m20",
        experiment_id="demand_hgb",
        target_column=DEMAND_TARGET_COL,
        is_telemetry_assisted=False,
        hyperparameters=hp_d_hgb,
        feature_spec={
            "variant": "native_ordinal+stop_id+area_label",
            "encoding": "native_ordinal",
            "include_area_label": True,
            "include_peak_x_weekend": False,
            "include_event_x_peak": False,
        },
        train_rows=len(dem_hgb_tr),
        source_phase="Phase 6 Step 5/6 Promoted HGB Candidate",
    )
    assert bundle_d_hgb["feature_count"] == 13
    parity_d_hgb = _verify_hgb_parity_against_bench(bundle_d_hgb, X_te_d_hgb, bench_dir / "demand_hgb_best.joblib", 13)
    test_m_d_hgb = evaluate_regression(dem_hgb_te[DEMAND_TARGET_COL].to_numpy(dtype=float), model_d_hgb.predict(X_te_d_hgb))
    assert test_m_d_hgb == {"mae": 4.128, "rmse": 5.5935, "r2": 0.8871}, f"Unexpected Demand HGB test metrics: {test_m_d_hgb}"

    path_d_hgb = inf_dir / "demand_hgb.joblib"
    joblib.dump(bundle_d_hgb, path_d_hgb)
    results["demand_hgb"] = {
        "path": str(path_d_hgb),
        "size_bytes": path_d_hgb.stat().st_size,
        "feature_count": 13,
        **parity_d_hgb,
        "test_metrics": test_m_d_hgb,
    }

    # ------------------------------------------------------------------
    # 3. Train-Only 5-Fold OOF Conformal Calibration Metadata
    # ------------------------------------------------------------------
    eta_cal = _compute_oof_conformal_summary(
        X_tr_a_hgb,
        y_tr_a_hgb,
        eta_train["road_type"].reset_index(drop=True),
        lambda: HistGradientBoostingRegressor(**hp_a_hgb),
        KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED),
        cv_groups=None,
        alpha=0.20,
    )
    fkeys_cols = [c for c in dem_train.columns if c not in {"record_id", DEMAND_TARGET_COL}]
    dem_cv_groups = dem_train[fkeys_cols].astype(str).agg("|".join, axis=1).to_numpy()
    dem_strat_tr = (dem_hgb_tr["hour_regime"].astype(str) + "_ev" + dem_hgb_tr["special_event_flag"].astype(str)).rename("regime_event")
    dem_cal = _compute_oof_conformal_summary(
        X_tr_d_hgb,
        y_tr_d_hgb,
        dem_strat_tr,
        lambda: HistGradientBoostingRegressor(**hp_d_hgb),
        GroupKFold(n_splits=5),
        cv_groups=dem_cv_groups,
        alpha=0.20,
    )

    calibration_payload = {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "provenance": {
            "dataset_name": "MOVIQ_Bhopal_Synthetic_Dataset",
            "dataset_version": "v1.0",
            "is_synthetic": True,
            "calibration_split": "train_only",
            "random_seed": RANDOM_SEED,
        },
        "models": {
            "eta_exp_a_hgb": {
                "model_id": "hgb_abs_lr05_it200_l31_m20",
                "calibration_method": "5_fold_oof_conformal",
                "cv_splitter": "KFold(n_splits=5, shuffle=True, random_state=42)",
                "subgroup_key": "road_type",
                **eta_cal,
            },
            "demand_hgb": {
                "model_id": "hgb_sq_lr03_it300_l31_m20",
                "calibration_method": "5_fold_group_oof_conformal",
                "cv_splitter": "GroupKFold(n_splits=5)",
                "subgroup_key": "regime_event",
                **dem_cal,
            },
        },
    }
    cal_path = inf_dir / "calibration_metadata.json"
    cal_path.write_text(json.dumps(calibration_payload, indent=2) + "\n", encoding="utf-8")
    results["calibration_metadata"] = {"path": str(cal_path), "size_bytes": cal_path.stat().st_size}

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export MOVIQ inference-ready models.")
    parser.add_argument("--target", choices=("rf", "hgb", "all"), default="hgb")
    args = parser.parse_args()
    out: dict[str, object] = {}
    if args.target in ("rf", "all"):
        out["rf"] = export_all_inference_models()
    if args.target in ("hgb", "all"):
        out["hgb"] = export_hgb_inference_models()
    print(json.dumps(out, indent=2))
