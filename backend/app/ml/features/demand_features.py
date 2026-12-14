"""Feature definitions and transformations for MOVIQ Passenger Demand forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd

DEMAND_TARGET_COL = "passenger_boardings_in_hour"
DEMAND_EXCLUDED_BASE_COLS = ("record_id", "data_origin")

DEMAND_NUMERIC_COLS = [
    "hour",
    "hour_sin",
    "hour_cos",
    "is_weekend",
    "is_peak_hour",
    "rain_flag",
    "special_event_flag",
    "temperature_c",
    "scheduled_bus_frequency_per_hour",
]


def assign_hour_regime(hours: pd.Series) -> pd.Series:
    """Map hour-of-day into the three empirical demand regimes observed in EDA."""
    conditions = [
        hours.isin([7, 8, 9, 10, 16, 17, 18, 19]),
        hours.isin([11, 12, 13, 14, 15]),
    ]
    choices = ["peak", "midday"]
    return pd.Series(np.select(conditions, choices, default="early_late"), index=hours.index, dtype="object")


def add_demand_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the Demand DataFrame with hour_regime and cyclical hour encodings."""
    out = df.copy()
    angle = 2.0 * np.pi * (out["hour"].astype(float) / 24.0)
    out["hour_sin"] = np.sin(angle)
    out["hour_cos"] = np.cos(angle)
    out["hour_regime"] = assign_hour_regime(out["hour"])
    out["day_of_week"] = out["day_of_week"].astype(str)
    return out


def get_demand_feature_columns(include_area_label: bool = False) -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols) for Demand forecasting."""
    cat_cols = ["stop_id", "day_of_week", "hour_regime"]
    if include_area_label:
        cat_cols.append("area_label")
    return list(DEMAND_NUMERIC_COLS), cat_cols


def add_demand_interaction_features(
    df: pd.DataFrame,
    include_peak_x_weekend: bool = False,
    include_event_x_peak: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Add controlled demand interaction features and return (df_copy, added_col_names)."""
    out = df.copy()
    added: list[str] = []

    if include_peak_x_weekend:
        out["peak_x_weekend"] = out["is_peak_hour"].astype(float) * out["is_weekend"].astype(float)
        added.append("peak_x_weekend")

    if include_event_x_peak:
        out["event_x_peak"] = out["special_event_flag"].astype(float) * out["is_peak_hour"].astype(float)
        added.append("event_x_peak")

    return out, added
