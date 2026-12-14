"""Verification tests for Phase 6 inference-ready exported model bundles."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
INF_DIR = REPO_ROOT / "artifacts/models/inference"
P5_DIR = REPO_ROOT / "artifacts/models/phase5"
RAW_DIR = REPO_ROOT / "data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/processed"
PROC_DIR = REPO_ROOT / "data/processed"


def _load_test_rows(raw_name: str, split_name: str, n: int = 25) -> pd.DataFrame:
    raw_df = pd.read_csv(RAW_DIR / raw_name)
    split_df = pd.read_csv(PROC_DIR / split_name)
    ids = split_df.loc[split_df["split"] == "test", "record_id"].head(n)
    return raw_df.set_index("record_id").loc[ids].reset_index()


def test_fresh_process_loading_without_rfconfig() -> None:
    """Load all three inference bundles in an isolated subprocess without phase5_tuning."""
    probe = """
import json, joblib
from pathlib import Path
paths = [
    ("eta_a_rf", Path("artifacts/models/inference/eta_exp_a_strict_pre_trip.joblib"), 31),
    ("eta_a_hgb", Path("artifacts/models/inference/eta_exp_a_hgb.joblib"), 27),
    ("eta_b", Path("artifacts/models/inference/eta_exp_b_telemetry_assisted.joblib"), 27),
    ("demand_rf", Path("artifacts/models/inference/demand_stop_area.joblib"), 71),
    ("demand_hgb", Path("artifacts/models/inference/demand_hgb.joblib"), 13),
]
out = {}
for key, p, expected_cnt in paths:
    b = joblib.load(p)
    assert b["feature_count"] == expected_cnt
    assert len(b["feature_names"]) == expected_cnt
    assert b["model"].n_features_in_ == expected_cnt
    assert b["provenance"]["is_synthetic"] is True
    out[key] = {
        "model_id": b["model_id"],
        "experiment_id": b["experiment_id"],
        "feature_count": b["feature_count"],
        "schema_version": b["feature_schema_version"],
    }
print(json.dumps(out))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    loaded = json.loads(proc.stdout)
    assert loaded["eta_a_rf"]["feature_count"] == 31
    assert loaded["eta_a_hgb"]["feature_count"] == 27
    assert loaded["eta_b"]["feature_count"] == 27
    assert loaded["demand_rf"]["feature_count"] == 71
    assert loaded["demand_hgb"]["feature_count"] == 13


def test_inference_artifacts_ignored_by_git() -> None:
    """Confirm all exported inference artifacts remain ignored by .gitignore."""
    files = [
        "artifacts/models/inference/eta_exp_a_strict_pre_trip.joblib",
        "artifacts/models/inference/eta_exp_a_hgb.joblib",
        "artifacts/models/inference/eta_exp_b_telemetry_assisted.joblib",
        "artifacts/models/inference/demand_stop_area.joblib",
        "artifacts/models/inference/demand_hgb.joblib",
        "artifacts/models/inference/calibration_metadata.json",
    ]
    proc = subprocess.run(
        ["git", "check-ignore", "-v", *files],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert len(proc.stdout.strip().splitlines()) == 6


def test_metadata_ordering_and_sample_predictions() -> None:
    """Verify feature ordering, exclusion of speed in Exp A, and finite non-negative predictions."""
    from backend.app.ml.features.demand_features import add_demand_engineered_features
    from backend.app.ml.features.eta_features import add_eta_engineered_features, add_eta_interaction_features

    b_a = joblib.load(INF_DIR / "eta_exp_a_strict_pre_trip.joblib")
    b_b = joblib.load(INF_DIR / "eta_exp_b_telemetry_assisted.joblib")
    b_d = joblib.load(INF_DIR / "demand_stop_area.joblib")

    assert "estimated_vehicle_speed_kmph" not in b_a["feature_names"]
    assert "estimated_vehicle_speed_kmph" not in b_a["raw_input_columns"]
    assert "estimated_vehicle_speed_kmph" in b_b["feature_names"]
    assert b_a["is_telemetry_assisted"] is False
    assert b_b["is_telemetry_assisted"] is True
    assert b_d["feature_spec"]["variant"] == "stop_id+area_label"
    assert b_d["feature_names"] == b_d["preprocessor"].get_feature_names_out().tolist()

    eta_sample = _load_test_rows("eta_training.csv", "split_eta_indices.csv", n=25)
    eta_a_df = add_eta_engineered_features(eta_sample)
    eta_a_df, _ = add_eta_interaction_features(eta_a_df, True, True, True)
    preds_a = b_a["model"].predict(b_a["preprocessor"].transform(eta_a_df[b_a["numeric_columns"] + b_a["categorical_columns"]]))
    assert np.all(np.isfinite(preds_a)) and np.all(preds_a >= 0.0)

    eta_b_df = add_eta_engineered_features(eta_sample)
    preds_b = b_b["model"].predict(b_b["preprocessor"].transform(eta_b_df[b_b["numeric_columns"] + b_b["categorical_columns"]]))
    assert np.all(np.isfinite(preds_b)) and np.all(preds_b >= 0.0)

    dem_sample = _load_test_rows("passenger_demand_training.csv", "split_demand_indices.csv", n=25)
    dem_df = add_demand_engineered_features(dem_sample)
    preds_d = b_d["model"].predict(b_d["preprocessor"].transform(dem_df[b_d["numeric_columns"] + b_d["categorical_columns"]]))
    assert np.all(np.isfinite(preds_d)) and np.all(preds_d >= 0.0)


def test_prediction_parity_with_phase5_selected_candidates() -> None:
    """Verify exported bundles match Phase 5 selected candidates within 1e-12 tolerance."""
    from dataclasses import dataclass
    import __main__
    from backend.app.ml.evaluation.metrics import evaluate_regression
    from backend.app.ml.features.demand_features import DEMAND_TARGET_COL, add_demand_engineered_features
    from backend.app.ml.features.eta_features import add_eta_engineered_features, add_eta_interaction_features

    @dataclass(frozen=True)
    class RfConfig:
        name: str
        n_estimators: int
        max_depth: int | None
        min_samples_split: int
        min_samples_leaf: int
        max_features: float | str

    had_attr = hasattr(__main__, "RfConfig")
    prev_attr = getattr(__main__, "RfConfig", None)
    setattr(__main__, "RfConfig", RfConfig)
    try:
        eta_te = _load_test_rows("eta_training.csv", "split_eta_indices.csv", n=3600)
        eta_a_df = add_eta_engineered_features(eta_te)
        eta_a_df, _ = add_eta_interaction_features(eta_a_df, True, True, True)

        inf_a = joblib.load(INF_DIR / "eta_exp_a_strict_pre_trip.joblib")
        p5_a = joblib.load(P5_DIR / "eta_exp_a_rf_tuned.joblib")
        cols_a = inf_a["numeric_columns"] + inf_a["categorical_columns"]
        assert np.allclose(
            inf_a["model"].predict(inf_a["preprocessor"].transform(eta_a_df[cols_a])),
            p5_a["model"].predict(p5_a["preprocessor"].transform(eta_a_df[cols_a])),
            atol=1e-12,
        )

        eta_b_df = add_eta_engineered_features(eta_te)
        inf_b = joblib.load(INF_DIR / "eta_exp_b_telemetry_assisted.joblib")
        p5_b = joblib.load(P5_DIR / "eta_exp_b_rf_tuned.joblib")
        cols_b = inf_b["numeric_columns"] + inf_b["categorical_columns"]
        assert np.allclose(
            inf_b["model"].predict(inf_b["preprocessor"].transform(eta_b_df[cols_b])),
            p5_b["model"].predict(p5_b["preprocessor"].transform(eta_b_df[cols_b])),
            atol=1e-12,
        )

        dem_te = _load_test_rows("passenger_demand_training.csv", "split_demand_indices.csv", n=2698)
        dem_df = add_demand_engineered_features(dem_te)
        inf_d = joblib.load(INF_DIR / "demand_stop_area.joblib")
        cols_d = inf_d["numeric_columns"] + inf_d["categorical_columns"]
        preds_d = inf_d["model"].predict(inf_d["preprocessor"].transform(dem_df[cols_d]))
        metrics_d = evaluate_regression(dem_df[DEMAND_TARGET_COL].to_numpy(dtype=float), preds_d)
        assert metrics_d == {"mae": 4.2204, "rmse": 5.7714, "r2": 0.8798}

        # HGB parity against Phase 6 benchmark artifacts
        bench_dir = REPO_ROOT / "artifacts/models/phase6_bench"
        eta_hgb_df = add_eta_engineered_features(eta_te)
        eta_hgb_df, _ = add_eta_interaction_features(eta_hgb_df, True, False, False)
        inf_a_hgb = joblib.load(INF_DIR / "eta_exp_a_hgb.joblib")
        bench_a_hgb = joblib.load(bench_dir / "eta_exp_a_hgb_best.joblib")
        cols_a_hgb = inf_a_hgb["numeric_columns"] + inf_a_hgb["categorical_columns"]
        preds_a_hgb = inf_a_hgb["model"].predict(inf_a_hgb["preprocessor"].transform(eta_hgb_df[cols_a_hgb]))
        assert np.allclose(
            preds_a_hgb,
            bench_a_hgb["model"].predict(bench_a_hgb["preprocessor"].transform(eta_hgb_df[cols_a_hgb])),
            atol=1e-12,
        )
        assert evaluate_regression(eta_te["actual_time_to_next_stop_minutes"].to_numpy(dtype=float), preds_a_hgb) == {
            "mae": 2.2806,
            "rmse": 3.8652,
            "r2": 0.894,
        }

        inf_d_hgb = joblib.load(INF_DIR / "demand_hgb.joblib")
        bench_d_hgb = joblib.load(bench_dir / "demand_hgb_best.joblib")
        cols_d_hgb = inf_d_hgb["numeric_columns"] + inf_d_hgb["categorical_columns"]
        preds_d_hgb = inf_d_hgb["model"].predict(inf_d_hgb["preprocessor"].transform(dem_df[cols_d_hgb]))
        assert np.allclose(
            preds_d_hgb,
            bench_d_hgb["model"].predict(bench_d_hgb["preprocessor"].transform(dem_df[cols_d_hgb])),
            atol=1e-12,
        )
        assert evaluate_regression(dem_df[DEMAND_TARGET_COL].to_numpy(dtype=float), preds_d_hgb) == {
            "mae": 4.128,
            "rmse": 5.5935,
            "r2": 0.8871,
        }
    finally:
        if had_attr:
            setattr(__main__, "RfConfig", prev_attr)
        elif hasattr(__main__, "RfConfig"):
            delattr(__main__, "RfConfig")
