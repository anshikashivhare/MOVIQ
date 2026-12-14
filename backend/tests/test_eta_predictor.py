"""Unit and parity tests for MOVIQ ETA prediction wrappers and model loader."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from backend.app.ml.features.eta_features import (
    add_eta_engineered_features,
    add_eta_interaction_features,
)
from backend.app.ml.prediction import (
    ModelArtifactNotFoundError,
    ModelBundleValidationError,
    ModelLoadError,
    PredictionInputError,
    clear_model_cache,
    load_calibration_metadata,
    load_inference_bundle,
    predict_pre_trip,
    predict_telemetry_assisted,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
INF_DIR = REPO_ROOT / "artifacts/models/inference"
RAW_ETA = REPO_ROOT / "data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/processed/eta_training.csv"
SPLIT_ETA = REPO_ROOT / "data/processed/split_eta_indices.csv"

VALID_PRE_TRIP = {
    "route_id": "R01",
    "road_type": "arterial",
    "day_of_week": 2,
    "distance_to_next_stop_km": 3.4,
    "hour": 9,
    "is_peak_hour": 1,
    "traffic_index_0_1": 0.72,
    "rain_flag": 0,
    "stop_density_per_km": 2.4,
    "expected_dwell_minutes": 0.65,
    "estimated_signal_delay_minutes": 1.2,
}


def test_predict_pre_trip_default_hgb_and_rf_fallback() -> None:
    res_hgb = predict_pre_trip(VALID_PRE_TRIP)
    assert np.isfinite(res_hgb.predicted_eta_minutes) and res_hgb.predicted_eta_minutes >= 0.0
    assert res_hgb.experiment_id == "eta_exp_a_hgb"
    assert res_hgb.model_id == "hgb_abs_lr05_it200_l31_m20"
    assert res_hgb.feature_count == 27
    assert res_hgb.is_telemetry_assisted is False
    assert res_hgb.is_synthetic_prototype is True
    assert res_hgb.unseen_categories == {}
    assert any("synthetic-data prototype" in w for w in res_hgb.warnings)
    assert res_hgb.interval_80_lower is not None and res_hgb.interval_80_upper is not None
    assert 0.0 <= res_hgb.interval_80_lower <= res_hgb.predicted_eta_minutes <= res_hgb.interval_80_upper
    assert res_hgb.calibration_source is not None and "train_only" in res_hgb.calibration_source

    res_rf = predict_pre_trip(VALID_PRE_TRIP, model_version="rf")
    assert np.isfinite(res_rf.predicted_eta_minutes) and res_rf.predicted_eta_minutes >= 0.0
    assert res_rf.experiment_id == "eta_exp_a_strict_pre_trip"
    assert res_rf.model_id == "rf_200_d16_l4_f07"
    assert res_rf.feature_count == 31
    assert res_rf.is_telemetry_assisted is False
    assert res_rf.is_synthetic_prototype is True
    assert res_rf.unseen_categories == {}
    assert res_rf.interval_80_lower is None and res_rf.interval_80_upper is None

    with pytest.raises(PredictionInputError, match="Unsupported model_version"):
        predict_pre_trip(VALID_PRE_TRIP, model_version="xgb")  # type: ignore[arg-type]


def test_predict_telemetry_assisted_valid_and_kwargs() -> None:
    res = predict_telemetry_assisted(**VALID_PRE_TRIP, estimated_vehicle_speed_kmph=18.5)
    assert np.isfinite(res.predicted_eta_minutes) and res.predicted_eta_minutes >= 0.0
    assert res.experiment_id == "eta_exp_b_telemetry_assisted"
    assert res.model_id == "rf_300_none_l2_f09"
    assert res.feature_count == 27
    assert res.is_telemetry_assisted is True
    assert res.is_synthetic_prototype is True
    assert res.interval_80_lower is None and res.interval_80_upper is None
    assert any("Telemetry-assisted" in w for w in res.warnings)


def test_experiment_a_and_b_separation() -> None:
    with pytest.raises(PredictionInputError, match="forbidden in strict pre-trip mode"):
        predict_pre_trip({**VALID_PRE_TRIP, "estimated_vehicle_speed_kmph": 20.0})

    with pytest.raises(PredictionInputError, match="forbidden in strict pre-trip mode"):
        predict_pre_trip({**VALID_PRE_TRIP, "estimated_vehicle_speed_kmph": 20.0}, model_version="rf")

    with pytest.raises(PredictionInputError, match="Missing required"):
        predict_telemetry_assisted(VALID_PRE_TRIP)


@pytest.mark.parametrize("missing_key", ["distance_to_next_stop_km", "route_id", "traffic_index_0_1", "hour"])
def test_eta_missing_fields(missing_key: str) -> None:
    payload = dict(VALID_PRE_TRIP)
    payload.pop(missing_key)
    with pytest.raises(PredictionInputError, match="Missing required"):
        predict_pre_trip(payload)


@pytest.mark.parametrize(
    "bad_updates",
    [
        {"distance_to_next_stop_km": -0.5},
        {"traffic_index_0_1": -0.01},
        {"traffic_index_0_1": 1.05},
        {"hour": 4},
        {"hour": 23},
        {"hour": 9.5},
        {"hour": True},
        {"day_of_week": -1},
        {"day_of_week": 7},
        {"is_peak_hour": 2},
        {"is_peak_hour": True},
        {"rain_flag": -1},
        {"stop_density_per_km": -1.0},
        {"expected_dwell_minutes": -0.1},
        {"estimated_signal_delay_minutes": float("nan")},
        {"distance_to_next_stop_km": "3.4"},
        {"route_id": ""},
    ],
)
def test_eta_invalid_types_and_ranges(bad_updates: dict[str, object]) -> None:
    payload = {**VALID_PRE_TRIP, **bad_updates}
    with pytest.raises(PredictionInputError):
        predict_pre_trip(payload)


@pytest.mark.parametrize("bad_speed", [-5.0, 0.0, float("inf"), True, "18.0"])
def test_eta_telemetry_invalid_speed(bad_speed: object) -> None:
    with pytest.raises(PredictionInputError):
        predict_telemetry_assisted({**VALID_PRE_TRIP, "estimated_vehicle_speed_kmph": bad_speed})


def test_eta_unseen_categories_produce_warnings() -> None:
    res_hgb = predict_pre_trip({**VALID_PRE_TRIP, "route_id": "R99", "road_type": "expressway"})
    assert np.isfinite(res_hgb.predicted_eta_minutes) and res_hgb.predicted_eta_minutes >= 0.0
    assert res_hgb.unseen_categories == {"route_id": ["R99"], "road_type": ["expressway"]}
    assert any("Unseen category for 'route_id'" in w for w in res_hgb.warnings)
    assert any("Unseen category for 'road_type'" in w for w in res_hgb.warnings)
    assert res_hgb.calibration_source is not None and "global_fallback" in res_hgb.calibration_source

    res_rf = predict_pre_trip({**VALID_PRE_TRIP, "route_id": "R99", "road_type": "expressway"}, model_version="rf")
    assert np.isfinite(res_rf.predicted_eta_minutes) and res_rf.predicted_eta_minutes >= 0.0
    assert res_rf.unseen_categories == {"route_id": ["R99"], "road_type": ["expressway"]}


def test_eta_model_loader_failures(tmp_path: Path) -> None:
    clear_model_cache()
    with pytest.raises(ModelArtifactNotFoundError):
        load_inference_bundle("eta_pre_trip", artifacts_dir=tmp_path, use_cache=False)

    corrupt = tmp_path / "eta_exp_a_strict_pre_trip.joblib"
    corrupt.write_text("not a joblib archive", encoding="utf-8")
    with pytest.raises(ModelLoadError):
        load_inference_bundle("eta_pre_trip", artifacts_dir=tmp_path, use_cache=False)

    bad_bundle = joblib.load(INF_DIR / "eta_exp_a_strict_pre_trip.joblib")
    bad_bundle["feature_schema_version"] = "9.9.9"
    joblib.dump(bad_bundle, corrupt)
    with pytest.raises(ModelBundleValidationError, match="Unsupported feature_schema_version"):
        load_inference_bundle("eta_pre_trip", artifacts_dir=tmp_path, use_cache=False)

    bad_count = joblib.load(INF_DIR / "eta_exp_b_telemetry_assisted.joblib")
    joblib.dump(bad_count, corrupt)
    with pytest.raises(ModelBundleValidationError, match="Unexpected experiment_id"):
        load_inference_bundle("eta_pre_trip", artifacts_dir=tmp_path, use_cache=False)


def test_eta_prediction_parity_against_inference_and_benchmark_artifacts() -> None:
    raw_df = pd.read_csv(RAW_ETA)
    split_df = pd.read_csv(SPLIT_ETA)
    test_ids = split_df.loc[split_df["split"] == "test", "record_id"].head(15)
    sample_df = raw_df.set_index("record_id").loc[test_ids].reset_index()

    b_a_hgb = load_inference_bundle("eta_pre_trip_hgb")
    bench_a_hgb = joblib.load(REPO_ROOT / "artifacts/models/phase6_bench/eta_exp_a_hgb_best.joblib")
    b_a_rf = load_inference_bundle("eta_pre_trip")
    b_b = load_inference_bundle("eta_telemetry_assisted")

    df_a_hgb = add_eta_engineered_features(sample_df)
    df_a_hgb, _ = add_eta_interaction_features(df_a_hgb, True, False, False)
    cols_a_hgb = b_a_hgb["numeric_columns"] + b_a_hgb["categorical_columns"]
    expected_a_hgb = bench_a_hgb["model"].predict(bench_a_hgb["preprocessor"].transform(df_a_hgb[cols_a_hgb]))

    df_a_rf = add_eta_engineered_features(sample_df)
    df_a_rf, _ = add_eta_interaction_features(df_a_rf, True, True, True)
    expected_a_rf = b_a_rf["model"].predict(b_a_rf["preprocessor"].transform(df_a_rf[b_a_rf["numeric_columns"] + b_a_rf["categorical_columns"]]))

    df_b = add_eta_engineered_features(sample_df)
    expected_b = b_b["model"].predict(b_b["preprocessor"].transform(df_b[b_b["numeric_columns"] + b_b["categorical_columns"]]))

    cal_meta = load_calibration_metadata()
    assert cal_meta is not None and "eta_exp_a_hgb" in cal_meta["models"]

    for idx, row in sample_df.iterrows():
        payload_a = {k: row[k].item() if hasattr(row[k], "item") else row[k] for k in b_a_hgb["raw_input_columns"]}
        pred_a_hgb = predict_pre_trip(payload_a).predicted_eta_minutes
        assert np.isclose(pred_a_hgb, float(expected_a_hgb[idx]), atol=1e-12)

        pred_a_rf = predict_pre_trip(payload_a, model_version="rf").predicted_eta_minutes
        assert np.isclose(pred_a_rf, float(expected_a_rf[idx]), atol=1e-12)

        payload_b = {k: row[k].item() if hasattr(row[k], "item") else row[k] for k in b_b["raw_input_columns"]}
        pred_b = predict_telemetry_assisted(payload_b).predicted_eta_minutes
        assert np.isclose(pred_b, float(expected_b[idx]), atol=1e-12)


def test_eta_graceful_fallback_without_calibration_file(tmp_path: Path) -> None:
    import shutil

    clear_model_cache()
    shutil.copyfile(INF_DIR / "eta_exp_a_hgb.joblib", tmp_path / "eta_exp_a_hgb.joblib")
    res = predict_pre_trip(VALID_PRE_TRIP, artifacts_dir=tmp_path)
    assert np.isfinite(res.predicted_eta_minutes) and res.predicted_eta_minutes >= 0.0
    assert res.interval_80_lower is None and res.interval_80_upper is None and res.calibration_source is None
