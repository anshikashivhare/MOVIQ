"""Feature definitions and transformations for MOVIQ ETA prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd

ETA_TARGET_COL = "actual_time_to_next_stop_minutes"
ETA_EXCLUDED_BASE_COLS = ("record_id", "data_origin", "observation_date")
ETA_REDUNDANT_COLS = ("is_weekend", "minute")

ETA_CATEGORICAL_COLS = ["route_id", "road_type", "day_of_week"]

ETA_STRICT_NUMERIC_COLS = [
    "distance_to_next_stop_km",
    "hour",
    "hour_sin",
    "hour_cos",
    "is_peak_hour",
    "traffic_index_0_1",
    "rain_flag",
    "stop_density_per_km",
    "expected_dwell_minutes",
    "estimated_signal_delay_minutes",
]

ETA_TELEMETRY_EXTRA_COLS = ["estimated_vehicle_speed_kmph"]


def add_eta_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the ETA DataFrame with cyclical hour encodings added.

    Does not touch the target or mutate the input DataFrame.
    """
    out = df.copy()
    angle = 2.0 * np.pi * (out["hour"].astype(float) / 24.0)
    out["hour_sin"] = np.sin(angle)
    out["hour_cos"] = np.cos(angle)
    out["day_of_week"] = out["day_of_week"].astype(str)
    return out


def get_eta_feature_columns(include_telemetry_speed: bool) -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols) for Experiment A or Experiment B."""
    num_cols = list(ETA_STRICT_NUMERIC_COLS)
    if include_telemetry_speed:
        num_cols.extend(ETA_TELEMETRY_EXTRA_COLS)
    return num_cols, list(ETA_CATEGORICAL_COLS)


def add_eta_interaction_features(
    df: pd.DataFrame,
    include_dist_x_traffic: bool = False,
    include_dist_x_road: bool = False,
    include_peak_x_traffic: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Add controlled pre-trip interaction features and return (df_copy, added_col_names)."""
    out = df.copy()
    added: list[str] = []

    if include_dist_x_traffic:
        out["distance_x_traffic"] = out["distance_to_next_stop_km"].astype(float) * out["traffic_index_0_1"].astype(float)
        added.append("distance_x_traffic")

    if include_dist_x_road:
        dist = out["distance_to_next_stop_km"].astype(float)
        for road_val in ("arterial", "collector", "local"):
            col = f"distance_x_{road_val}"
            out[col] = dist * (out["road_type"] == road_val).astype(float)
            added.append(col)

    if include_peak_x_traffic:
        out["peak_x_traffic"] = out["is_peak_hour"].astype(float) * out["traffic_index_0_1"].astype(float)
        added.append("peak_x_traffic")

    return out, added
