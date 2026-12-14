"""Framework-independent ETA prediction wrappers for MOVIQ (Experiment A & B)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

import numpy as np
import pandas as pd

from backend.app.ml.features.eta_features import (
    add_eta_engineered_features,
    add_eta_interaction_features,
)
from backend.app.ml.prediction._validation import (
    SUPPORTED_HOUR_MAX,
    SUPPORTED_HOUR_MIN,
    SYNTHETIC_PROVENANCE_WARNING,
    PredictionInputError,
    compute_conformal_interval,
    detect_unseen_categories,
    merge_payload,
    require_keys,
    validate_binary_flag,
    validate_int_range,
    validate_non_empty_str,
    validate_real_number,
)
from backend.app.ml.prediction.model_loader import load_calibration_metadata, load_inference_bundle

ETA_PRE_TRIP_REQUIRED_FIELDS = [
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

ETA_TELEMETRY_REQUIRED_FIELDS = ETA_PRE_TRIP_REQUIRED_FIELDS + ["estimated_vehicle_speed_kmph"]


@dataclass(frozen=True)
class EtaPrediction:
    """Structured prediction output for MOVIQ ETA models."""

    predicted_eta_minutes: float
    experiment_id: str
    model_id: str
    feature_count: int
    is_telemetry_assisted: bool
    is_synthetic_prototype: bool
    unseen_categories: dict[str, list[str]]
    warnings: list[str]
    provenance: dict[str, Any]
    interval_80_lower: float | None = None
    interval_80_upper: float | None = None
    calibration_source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert the prediction result into a plain serializable dictionary."""
        return asdict(self)


def _validate_eta_payload(payload: dict[str, Any], include_telemetry_speed: bool) -> dict[str, Any]:
    """Validate ETA prediction inputs strictly without silent clipping."""
    if not include_telemetry_speed and "estimated_vehicle_speed_kmph" in payload:
        raise PredictionInputError(
            "Field 'estimated_vehicle_speed_kmph' is forbidden in strict pre-trip mode (Experiment A). "
            "Use predict_telemetry_assisted() for telemetry-assisted predictions."
        )

    required = ETA_TELEMETRY_REQUIRED_FIELDS if include_telemetry_speed else ETA_PRE_TRIP_REQUIRED_FIELDS
    require_keys(payload, required)

    cleaned: dict[str, Any] = {
        "route_id": validate_non_empty_str("route_id", payload["route_id"]),
        "road_type": validate_non_empty_str("road_type", payload["road_type"]),
        "day_of_week": validate_int_range("day_of_week", payload["day_of_week"], 0, 6),
        "distance_to_next_stop_km": validate_real_number(
            "distance_to_next_stop_km", payload["distance_to_next_stop_km"], min_val=0.0
        ),
        "hour": validate_int_range("hour", payload["hour"], SUPPORTED_HOUR_MIN, SUPPORTED_HOUR_MAX),
        "is_peak_hour": validate_binary_flag("is_peak_hour", payload["is_peak_hour"]),
        "traffic_index_0_1": validate_real_number(
            "traffic_index_0_1", payload["traffic_index_0_1"], min_val=0.0, max_val=1.0
        ),
        "rain_flag": validate_binary_flag("rain_flag", payload["rain_flag"]),
        "stop_density_per_km": validate_real_number(
            "stop_density_per_km", payload["stop_density_per_km"], min_val=0.0
        ),
        "expected_dwell_minutes": validate_real_number(
            "expected_dwell_minutes", payload["expected_dwell_minutes"], min_val=0.0
        ),
        "estimated_signal_delay_minutes": validate_real_number(
            "estimated_signal_delay_minutes", payload["estimated_signal_delay_minutes"], min_val=0.0
        ),
    }

    if include_telemetry_speed:
        speed = validate_real_number(
            "estimated_vehicle_speed_kmph", payload["estimated_vehicle_speed_kmph"], min_val=0.0
        )
        if speed <= 0.0:
            raise PredictionInputError(
                f"Field 'estimated_vehicle_speed_kmph' must be > 0 in telemetry-assisted mode, got {speed}."
            )
        cleaned["estimated_vehicle_speed_kmph"] = speed

    return cleaned


def _predict_eta_common(
    payload: dict[str, Any],
    model_key: str,
    include_telemetry_speed: bool,
    artifacts_dir: Path | None = None,
) -> EtaPrediction:
    """Shared ETA inference pipeline for Experiment A and Experiment B."""
    cleaned = _validate_eta_payload(payload, include_telemetry_speed=include_telemetry_speed)
    bundle = load_inference_bundle(model_key, artifacts_dir=artifacts_dir)

    raw_df = pd.DataFrame([cleaned])
    feat_df = add_eta_engineered_features(raw_df)
    if not include_telemetry_speed:
        feature_spec = bundle.get("feature_spec", {})
        feat_df, _ = add_eta_interaction_features(
            feat_df,
            include_dist_x_traffic=bool(feature_spec.get("include_dist_x_traffic", True)),
            include_dist_x_road=bool(feature_spec.get("include_dist_x_road", True)),
            include_peak_x_traffic=bool(feature_spec.get("include_peak_x_traffic", True)),
        )

    unseen, unseen_warnings = detect_unseen_categories(feat_df, bundle)
    warnings = list(unseen_warnings)
    if include_telemetry_speed:
        warnings.append("Telemetry-assisted prediction (Experiment B): requires live/observed speed and is NOT strict pre-trip.")
    warnings.append(SYNTHETIC_PROVENANCE_WARNING)

    cols = bundle["numeric_columns"] + bundle["categorical_columns"]
    X = bundle["preprocessor"].transform(feat_df[cols])
    pred = float(bundle["model"].predict(X)[0])
    if not np.isfinite(pred) or pred < 0.0:
        raise RuntimeError(f"Invalid non-finite or negative ETA prediction produced: {pred}.")

    cal_meta = load_calibration_metadata(artifacts_dir=artifacts_dir)
    lo, hi, cal_src = compute_conformal_interval(
        pred=pred,
        subgroup_value=cleaned["road_type"],
        experiment_id=bundle["experiment_id"],
        calibration_metadata=cal_meta,
    )

    return EtaPrediction(
        predicted_eta_minutes=pred,
        experiment_id=bundle["experiment_id"],
        model_id=bundle["model_id"],
        feature_count=bundle["feature_count"],
        is_telemetry_assisted=bool(bundle["is_telemetry_assisted"]),
        is_synthetic_prototype=bool(bundle["provenance"]["is_synthetic"]),
        unseen_categories=unseen,
        warnings=warnings,
        provenance=dict(bundle["provenance"]),
        interval_80_lower=lo,
        interval_80_upper=hi,
        calibration_source=cal_src,
    )


def predict_pre_trip(
    features: Mapping[str, Any] | None = None,
    *,
    model_version: Literal["hgb", "rf"] = "hgb",
    artifacts_dir: Path | None = None,
    **kwargs: Any,
) -> EtaPrediction:
    """Predict travel time (minutes) using Experiment A strict pre-trip ('hgb' default or 'rf' fallback)."""
    version_map = {
        "hgb": "eta_pre_trip_hgb",
        "rf": "eta_pre_trip",
    }
    if model_version not in version_map:
        raise PredictionInputError(
            f"Unsupported model_version '{model_version}' for pre-trip ETA; expected one of {sorted(version_map)}."
        )
    payload = merge_payload(features, kwargs)
    return _predict_eta_common(
        payload=payload,
        model_key=version_map[model_version],
        include_telemetry_speed=False,
        artifacts_dir=artifacts_dir,
    )


def predict_telemetry_assisted(
    features: Mapping[str, Any] | None = None,
    *,
    artifacts_dir: Path | None = None,
    **kwargs: Any,
) -> EtaPrediction:
    """Predict travel time (minutes) using the Experiment B telemetry-assisted model (27 features)."""
    payload = merge_payload(features, kwargs)
    return _predict_eta_common(
        payload=payload,
        model_key="eta_telemetry_assisted",
        include_telemetry_speed=True,
        artifacts_dir=artifacts_dir,
    )
