"""Inference and prediction interfaces for MOVIQ ML models."""

from backend.app.ml.prediction._validation import PredictionInputError
from backend.app.ml.prediction.demand_predictor import DemandPrediction, predict_demand
from backend.app.ml.prediction.eta_predictor import (
    EtaPrediction,
    predict_pre_trip,
    predict_telemetry_assisted,
)
from backend.app.ml.prediction.model_loader import (
    ModelArtifactError,
    ModelArtifactNotFoundError,
    ModelBundleValidationError,
    ModelLoadError,
    clear_model_cache,
    load_calibration_metadata,
    load_inference_bundle,
)

__all__ = [
    "DemandPrediction",
    "EtaPrediction",
    "ModelArtifactError",
    "ModelArtifactNotFoundError",
    "ModelBundleValidationError",
    "ModelLoadError",
    "PredictionInputError",
    "clear_model_cache",
    "load_calibration_metadata",
    "load_inference_bundle",
    "predict_demand",
    "predict_pre_trip",
    "predict_telemetry_assisted",
]
