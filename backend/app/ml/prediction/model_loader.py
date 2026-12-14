"""Thread-safe cached loader and validator for MOVIQ inference model bundles."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import joblib

EXPECTED_SCHEMA_VERSION = "1.0.0"

MODEL_REGISTRY: dict[str, tuple[str, int, str]] = {
    "eta_pre_trip": (
        "eta_exp_a_strict_pre_trip.joblib",
        31,
        "eta_exp_a_strict_pre_trip",
    ),
    "eta_pre_trip_hgb": (
        "eta_exp_a_hgb.joblib",
        27,
        "eta_exp_a_hgb",
    ),
    "eta_telemetry_assisted": (
        "eta_exp_b_telemetry_assisted.joblib",
        27,
        "eta_exp_b_telemetry_assisted",
    ),
    "demand": (
        "demand_stop_area.joblib",
        71,
        "demand_stop_area",
    ),
    "demand_hgb": (
        "demand_hgb.joblib",
        13,
        "demand_hgb",
    ),
}

REQUIRED_BUNDLE_KEYS = frozenset(
    {
        "model",
        "preprocessor",
        "feature_names",
        "feature_count",
        "raw_input_columns",
        "numeric_columns",
        "categorical_columns",
        "target_column",
        "model_id",
        "experiment_id",
        "feature_schema_version",
        "is_telemetry_assisted",
        "provenance",
    }
)


class ModelArtifactError(Exception):
    """Base exception for inference artifact loading and validation failures."""


class ModelArtifactNotFoundError(ModelArtifactError):
    """Raised when a required inference bundle file does not exist."""


class ModelLoadError(ModelArtifactError):
    """Raised when an inference bundle cannot be deserialized."""


class ModelBundleValidationError(ModelArtifactError):
    """Raised when a loaded inference bundle fails schema or integrity checks."""


def _default_inference_dir() -> Path:
    """Resolve the default artifacts/models/inference directory from repository root."""
    repo_root = Path(__file__).resolve().parents[4]
    return repo_root / "artifacts/models/inference"


def _validate_bundle(
    bundle: Any,
    expected_feature_count: int,
    expected_experiment_id: str,
    artifact_path: Path,
) -> dict[str, Any]:
    """Validate structure, schema version, experiment ID, and feature ordering."""
    if not isinstance(bundle, dict):
        raise ModelBundleValidationError(
            f"Inference bundle at '{artifact_path}' must be a dict, got {type(bundle).__name__}."
        )

    missing_keys = sorted(REQUIRED_BUNDLE_KEYS - set(bundle.keys()))
    if missing_keys:
        raise ModelBundleValidationError(
            f"Inference bundle at '{artifact_path}' is missing required keys: {missing_keys}."
        )

    schema_ver = bundle["feature_schema_version"]
    if schema_ver != EXPECTED_SCHEMA_VERSION:
        raise ModelBundleValidationError(
            f"Unsupported feature_schema_version '{schema_ver}' in '{artifact_path}'; "
            f"expected '{EXPECTED_SCHEMA_VERSION}'."
        )

    if bundle["experiment_id"] != expected_experiment_id:
        raise ModelBundleValidationError(
            f"Unexpected experiment_id '{bundle['experiment_id']}' in '{artifact_path}'; "
            f"expected '{expected_experiment_id}'."
        )

    feature_names = bundle["feature_names"]
    feature_count = bundle["feature_count"]
    if feature_count != expected_feature_count or len(feature_names) != expected_feature_count:
        raise ModelBundleValidationError(
            f"Expected {expected_feature_count} features in '{artifact_path}', "
            f"got feature_count={feature_count}, len(feature_names)={len(feature_names)}."
        )

    model = bundle["model"]
    preprocessor = bundle["preprocessor"]
    if getattr(model, "n_features_in_", None) != expected_feature_count:
        raise ModelBundleValidationError(
            f"Model n_features_in_={getattr(model, 'n_features_in_', None)} does not match "
            f"expected {expected_feature_count} in '{artifact_path}'."
        )

    try:
        pre_names = preprocessor.get_feature_names_out().tolist()
    except Exception as exc:
        raise ModelBundleValidationError(
            f"Failed to inspect preprocessor feature names in '{artifact_path}': {exc}"
        ) from exc

    if pre_names != list(feature_names):
        raise ModelBundleValidationError(
            f"Preprocessor output feature order does not match bundle['feature_names'] in '{artifact_path}'."
        )

    return bundle


@lru_cache(maxsize=8)
def _load_cached_bundle(
    artifact_path_str: str,
    expected_feature_count: int,
    expected_experiment_id: str,
) -> dict[str, Any]:
    """Load and validate an inference bundle from disk, cached by resolved path."""
    artifact_path = Path(artifact_path_str)
    if not artifact_path.is_file():
        raise ModelArtifactNotFoundError(f"Inference model artifact not found: '{artifact_path}'.")

    try:
        bundle = joblib.load(artifact_path)
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to load inference artifact '{artifact_path}': {type(exc).__name__}: {exc}"
        ) from exc

    return _validate_bundle(
        bundle=bundle,
        expected_feature_count=expected_feature_count,
        expected_experiment_id=expected_experiment_id,
        artifact_path=artifact_path,
    )


def _validate_calibration_metadata(data: Any, cal_path: Path) -> dict[str, Any]:
    """Validate structure and schema version of calibration_metadata.json."""
    if not isinstance(data, dict):
        raise ModelBundleValidationError(
            f"Calibration metadata at '{cal_path}' must be a JSON object, got {type(data).__name__}."
        )
    schema_ver = data.get("schema_version")
    if schema_ver != EXPECTED_SCHEMA_VERSION:
        raise ModelBundleValidationError(
            f"Unsupported calibration schema_version '{schema_ver}' in '{cal_path}'; "
            f"expected '{EXPECTED_SCHEMA_VERSION}'."
        )
    if not isinstance(data.get("models"), dict):
        raise ModelBundleValidationError(f"Calibration metadata at '{cal_path}' is missing 'models' mapping.")
    return data


@lru_cache(maxsize=4)
def _load_cached_calibration(cal_path_str: str) -> dict[str, Any] | None:
    """Load and validate calibration_metadata.json if present, cached by resolved path."""
    cal_path = Path(cal_path_str)
    if not cal_path.is_file():
        return None
    try:
        data = json.loads(cal_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to load calibration metadata '{cal_path}': {type(exc).__name__}: {exc}"
        ) from exc
    return _validate_calibration_metadata(data, cal_path)


def clear_model_cache() -> None:
    """Clear the in-memory cached inference bundles and calibration metadata."""
    _load_cached_bundle.cache_clear()
    _load_cached_calibration.cache_clear()


def load_calibration_metadata(
    artifacts_dir: Path | None = None,
    use_cache: bool = True,
) -> dict[str, Any] | None:
    """Load train-only OOF conformal calibration metadata if present alongside inference artifacts."""
    base_dir = Path(artifacts_dir) if artifacts_dir is not None else _default_inference_dir()
    cal_path = (base_dir / "calibration_metadata.json").resolve()

    if use_cache:
        return _load_cached_calibration(str(cal_path))

    if not cal_path.is_file():
        return None
    try:
        data = json.loads(cal_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to load calibration metadata '{cal_path}': {type(exc).__name__}: {exc}"
        ) from exc
    return _validate_calibration_metadata(data, cal_path)


def load_inference_bundle(
    model_key: str,
    artifacts_dir: Path | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Load and validate one of the registered MOVIQ inference bundles.

    Valid model_key values: 'eta_pre_trip', 'eta_pre_trip_hgb',
    'eta_telemetry_assisted', 'demand', 'demand_hgb'.
    """
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_key '{model_key}'. Valid keys: {sorted(MODEL_REGISTRY)}.")

    filename, expected_count, expected_exp_id = MODEL_REGISTRY[model_key]
    base_dir = Path(artifacts_dir) if artifacts_dir is not None else _default_inference_dir()
    artifact_path = (base_dir / filename).resolve()

    if use_cache:
        return _load_cached_bundle(str(artifact_path), expected_count, expected_exp_id)

    if not artifact_path.is_file():
        raise ModelArtifactNotFoundError(f"Inference model artifact not found: '{artifact_path}'.")
    try:
        bundle = joblib.load(artifact_path)
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to load inference artifact '{artifact_path}': {type(exc).__name__}: {exc}"
        ) from exc
    return _validate_bundle(bundle, expected_count, expected_exp_id, artifact_path)
