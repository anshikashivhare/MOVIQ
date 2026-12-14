"""Unit and parity tests for the MOVIQ 71-feature Passenger Demand prediction wrapper."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from backend.app.ml.features.demand_features import add_demand_engineered_features
from backend.app.ml.prediction import (
    ModelArtifactNotFoundError,
    ModelBundleValidationError,
    ModelLoadError,
    PredictionInputError,
    clear_model_cache,
    load_calibration_metadata,
    load_inference_bundle,
    predict_demand,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
INF_DIR = REPO_ROOT / "artifacts/models/inference"
RAW_DEM = REPO_ROOT / "data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/processed/passenger_demand_training.csv"
SPLIT_DEM = REPO_ROOT / "data/processed/split_demand_indices.csv"

VALID_DEMAND = {
    "stop_id": "ST017",
    "area_label": "MP_Nagar",
    "day_of_week": 1,
    "hour": 8,
    "is_weekend": 0,
    "is_peak_hour": 1,
    "rain_flag": 0,
    "special_event_flag": 0,
    "temperature_c": 24.5,
    "scheduled_bus_frequency_per_hour": 4,
}


def test_predict_demand_default_hgb_and_rf_fallback() -> None:
    res_hgb = predict_demand(VALID_DEMAND)
    assert np.isfinite(res_hgb.predicted_boardings_per_hour) and res_hgb.predicted_boardings_per_hour >= 0.0
    assert res_hgb.rounded_boardings_per_hour == int(round(res_hgb.predicted_boardings_per_hour))
    assert res_hgb.hour_regime == "peak"
    assert res_hgb.experiment_id == "demand_hgb"
    assert res_hgb.model_id == "hgb_sq_lr03_it300_l31_m20"
    assert res_hgb.feature_count == 13
    assert res_hgb.is_synthetic_prototype is True
    assert res_hgb.unseen_categories == {}
    assert any("synthetic-data prototype" in w for w in res_hgb.warnings)
    assert res_hgb.interval_80_lower is not None and res_hgb.interval_80_upper is not None
    assert 0.0 <= res_hgb.interval_80_lower <= res_hgb.predicted_boardings_per_hour <= res_hgb.interval_80_upper
    assert res_hgb.calibration_source is not None and "peak_ev0" in res_hgb.calibration_source

    event_hgb = predict_demand({**VALID_DEMAND, "special_event_flag": 1})
    assert event_hgb.calibration_source is not None and "peak_ev1" in event_hgb.calibration_source
    assert (event_hgb.interval_80_upper - event_hgb.predicted_boardings_per_hour) > (
        res_hgb.interval_80_upper - res_hgb.predicted_boardings_per_hour
    )

    res_rf = predict_demand(VALID_DEMAND, model_version="rf")
    assert np.isfinite(res_rf.predicted_boardings_per_hour) and res_rf.predicted_boardings_per_hour >= 0.0
    assert res_rf.rounded_boardings_per_hour == int(round(res_rf.predicted_boardings_per_hour))
    assert res_rf.hour_regime == "peak"
    assert res_rf.experiment_id == "demand_stop_area"
    assert res_rf.model_id == "rf_200_d14_l4"
    assert res_rf.feature_count == 71
    assert res_rf.is_synthetic_prototype is True
    assert res_rf.interval_80_lower is None and res_rf.interval_80_upper is None

    midday = predict_demand({**VALID_DEMAND, "hour": 13, "is_peak_hour": 0})
    assert midday.hour_regime == "midday"
    early_late = predict_demand({**VALID_DEMAND, "hour": 21, "is_peak_hour": 0})
    assert early_late.hour_regime == "early_late"

    with pytest.raises(PredictionInputError, match="Unsupported model_version"):
        predict_demand(VALID_DEMAND, model_version="xgb")  # type: ignore[arg-type]


@pytest.mark.parametrize("missing_key", ["stop_id", "area_label", "hour", "temperature_c"])
def test_demand_missing_fields(missing_key: str) -> None:
    payload = dict(VALID_DEMAND)
    payload.pop(missing_key)
    with pytest.raises(PredictionInputError, match="Missing required"):
        predict_demand(payload)


@pytest.mark.parametrize(
    "bad_updates",
    [
        {"stop_id": ""},
        {"area_label": 123},
        {"hour": 4},
        {"hour": 23},
        {"hour": 8.0},
        {"hour": True},
        {"day_of_week": -1},
        {"day_of_week": 7},
        {"is_weekend": 2},
        {"is_peak_hour": True},
        {"rain_flag": -1},
        {"special_event_flag": 1.0},
        {"temperature_c": float("nan")},
        {"temperature_c": "24.5"},
        {"scheduled_bus_frequency_per_hour": -1},
        {"scheduled_bus_frequency_per_hour": 3.5},
    ],
)
def test_demand_invalid_types_and_ranges(bad_updates: dict[str, object]) -> None:
    payload = {**VALID_DEMAND, **bad_updates}
    with pytest.raises(PredictionInputError):
        predict_demand(payload)


def test_demand_unseen_stop_and_area_warnings() -> None:
    res_hgb = predict_demand({**VALID_DEMAND, "stop_id": "ST999", "area_label": "Unknown_Zone"})
    assert np.isfinite(res_hgb.predicted_boardings_per_hour) and res_hgb.predicted_boardings_per_hour >= 0.0
    assert res_hgb.unseen_categories == {"stop_id": ["ST999"], "area_label": ["Unknown_Zone"]}
    assert any("Unseen category for 'stop_id'" in w and "OrdinalEncoder" in w for w in res_hgb.warnings)
    assert any("Unseen category for 'area_label'" in w and "OrdinalEncoder" in w for w in res_hgb.warnings)

    res_rf = predict_demand({**VALID_DEMAND, "stop_id": "ST999", "area_label": "Unknown_Zone"}, model_version="rf")
    assert np.isfinite(res_rf.predicted_boardings_per_hour) and res_rf.predicted_boardings_per_hour >= 0.0
    assert res_rf.unseen_categories == {"stop_id": ["ST999"], "area_label": ["Unknown_Zone"]}
    assert any("Unseen category for 'stop_id'" in w and "OneHotEncoder" in w for w in res_rf.warnings)


def test_demand_loader_rejects_73_feature_and_corrupt_bundles(tmp_path: Path) -> None:
    import shutil

    p5_bundle_path = REPO_ROOT / "artifacts/models/phase5/demand_rf_tuned.joblib"
    target = tmp_path / "demand_stop_area.joblib"
    shutil.copyfile(p5_bundle_path, target)

    # Raw Phase 5 bundle cannot load cleanly without __main__.RfConfig
    with pytest.raises(ModelLoadError):
        load_inference_bundle("demand", artifacts_dir=tmp_path, use_cache=False)

    # Even a cleanly serialized 73-feature bundle must fail feature-count validation
    clean_bundle = joblib.load(INF_DIR / "demand_stop_area.joblib")
    clean_bundle["feature_count"] = 73
    joblib.dump(clean_bundle, target)
    with pytest.raises(ModelBundleValidationError, match="Expected 71 features"):
        load_inference_bundle("demand", artifacts_dir=tmp_path, use_cache=False)

    corrupt = tmp_path / "demand_stop_area.joblib"
    corrupt.write_text("corrupted", encoding="utf-8")
    with pytest.raises(ModelLoadError):
        load_inference_bundle("demand", artifacts_dir=tmp_path, use_cache=False)

    corrupt.unlink()
    with pytest.raises(ModelArtifactNotFoundError):
        load_inference_bundle("demand", artifacts_dir=tmp_path, use_cache=False)


def test_demand_prediction_parity_against_hgb_and_rf_artifacts() -> None:
    raw_df = pd.read_csv(RAW_DEM)
    split_df = pd.read_csv(SPLIT_DEM)
    test_ids = split_df.loc[split_df["split"] == "test", "record_id"].head(20)
    sample_df = raw_df.set_index("record_id").loc[test_ids].reset_index()

    b_hgb = load_inference_bundle("demand_hgb")
    bench_hgb = joblib.load(REPO_ROOT / "artifacts/models/phase6_bench/demand_hgb_best.joblib")
    assert b_hgb["feature_count"] == 13

    b_rf = load_inference_bundle("demand")
    assert b_rf["feature_count"] == 71

    feat_df = add_demand_engineered_features(sample_df)
    cols_hgb = b_hgb["numeric_columns"] + b_hgb["categorical_columns"]
    expected_hgb = bench_hgb["model"].predict(bench_hgb["preprocessor"].transform(feat_df[cols_hgb]))
    expected_rf = b_rf["model"].predict(
        b_rf["preprocessor"].transform(feat_df[b_rf["numeric_columns"] + b_rf["categorical_columns"]])
    )

    cal_meta = load_calibration_metadata()
    assert cal_meta is not None and "demand_hgb" in cal_meta["models"]

    for idx, row in sample_df.iterrows():
        payload = {k: row[k].item() if hasattr(row[k], "item") else row[k] for k in b_hgb["raw_input_columns"]}
        pred_hgb = predict_demand(payload).predicted_boardings_per_hour
        assert np.isclose(pred_hgb, float(expected_hgb[idx]), atol=1e-12)

        pred_rf = predict_demand(payload, model_version="rf").predicted_boardings_per_hour
        assert np.isclose(pred_rf, float(expected_rf[idx]), atol=1e-12)


def test_demand_graceful_fallback_without_calibration_file(tmp_path: Path) -> None:
    import shutil

    clear_model_cache()
    shutil.copyfile(INF_DIR / "demand_hgb.joblib", tmp_path / "demand_hgb.joblib")
    res = predict_demand(VALID_DEMAND, artifacts_dir=tmp_path)
    assert np.isfinite(res.predicted_boardings_per_hour) and res.predicted_boardings_per_hour >= 0.0
    assert res.interval_80_lower is None and res.interval_80_upper is None and res.calibration_source is None
