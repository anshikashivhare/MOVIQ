"""Shared regression evaluation metrics for MOVIQ ML experiments."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and R^2 on continuous or count regression predictions."""
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def is_xgboost_available() -> tuple[bool, str]:
    """Check whether xgboost is installed and usable in the active environment."""
    try:
        import xgboost as xgb  # noqa: F401

        return True, getattr(xgb, "__version__", "unknown")
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
