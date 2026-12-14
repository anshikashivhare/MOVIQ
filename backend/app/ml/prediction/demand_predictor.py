"""Framework-independent Passenger Demand prediction wrapper for MOVIQ ('hgb' default or 'rf' fallback)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

import numpy as np
import pandas as pd

from backend.app.ml.features.demand_features import add_demand_engineered_features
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

DEMAND_REQUIRED_FIELDS = [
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


@dataclass(frozen=True)
class DemandPrediction:
    """Structured prediction output for MOVIQ Passenger Demand models."""

    predicted_boardings_per_hour: float
    rounded_boardings_per_hour: int
    hour_regime: str
    experiment_id: str
    model_id: str
    feature_count: int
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


def _validate_demand_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate Passenger Demand inputs strictly without silent clipping."""
    require_keys(payload, DEMAND_REQUIRED_FIELDS)

    return {
        "stop_id": validate_non_empty_str("stop_id", payload["stop_id"]),
        "area_label": validate_non_empty_str("area_label", payload["area_label"]),
        "day_of_week": validate_int_range("day_of_week", payload["day_of_week"], 0, 6),
        "hour": validate_int_range("hour", payload["hour"], SUPPORTED_HOUR_MIN, SUPPORTED_HOUR_MAX),
        "is_weekend": validate_binary_flag("is_weekend", payload["is_weekend"]),
        "is_peak_hour": validate_binary_flag("is_peak_hour", payload["is_peak_hour"]),
        "rain_flag": validate_binary_flag("rain_flag", payload["rain_flag"]),
        "special_event_flag": validate_binary_flag("special_event_flag", payload["special_event_flag"]),
        "temperature_c": validate_real_number("temperature_c", payload["temperature_c"]),
        "scheduled_bus_frequency_per_hour": validate_int_range(
            "scheduled_bus_frequency_per_hour", payload["scheduled_bus_frequency_per_hour"], 0, 1000
        ),
    }


def predict_demand(
    features: Mapping[str, Any] | None = None,
    *,
    model_version: Literal["hgb", "rf"] = "hgb",
    artifacts_dir: Path | None = None,
    **kwargs: Any,
) -> DemandPrediction:
    """Predict hourly passenger boardings using Demand HGB (13 native-ordinal features, default) or RF (71 features, fallback)."""
    version_map = {
        "hgb": "demand_hgb",
        "rf": "demand",
    }
    if model_version not in version_map:
        raise PredictionInputError(
            f"Unsupported model_version '{model_version}' for Demand; expected one of {sorted(version_map)}."
        )

    payload = merge_payload(features, kwargs)
    cleaned = _validate_demand_payload(payload)
    bundle = load_inference_bundle(version_map[model_version], artifacts_dir=artifacts_dir)

    raw_df = pd.DataFrame([cleaned])
    feat_df = add_demand_engineered_features(raw_df)

    unseen, unseen_warnings = detect_unseen_categories(feat_df, bundle)
    warnings = list(unseen_warnings)
    warnings.append(SYNTHETIC_PROVENANCE_WARNING)

    cols = bundle["numeric_columns"] + bundle["categorical_columns"]
    X = bundle["preprocessor"].transform(feat_df[cols])
    pred = float(bundle["model"].predict(X)[0])
    if not np.isfinite(pred) or pred < 0.0:
        raise RuntimeError(f"Invalid non-finite or negative demand prediction produced: {pred}.")

    hour_regime = str(feat_df["hour_regime"].iloc[0])
    regime_event = f"{hour_regime}_ev{cleaned['special_event_flag']}"
    cal_meta = load_calibration_metadata(artifacts_dir=artifacts_dir)
    lo, hi, cal_src = compute_conformal_interval(
        pred=pred,
        subgroup_value=regime_event,
        experiment_id=bundle["experiment_id"],
        calibration_metadata=cal_meta,
    )

    return DemandPrediction(
        predicted_boardings_per_hour=pred,
        rounded_boardings_per_hour=int(round(pred)),
        hour_regime=hour_regime,
        experiment_id=bundle["experiment_id"],
        model_id=bundle["model_id"],
        feature_count=bundle["feature_count"],
        is_synthetic_prototype=bool(bundle["provenance"]["is_synthetic"]),
        unseen_categories=unseen,
        warnings=warnings,
        provenance=dict(bundle["provenance"]),
        interval_80_lower=lo,
        interval_80_upper=hi,
        calibration_source=cal_src,
    )
