"""Simple deterministic and group-mean baseline models for MOVIQ Phase 4."""

from __future__ import annotations

import numpy as np
import pandas as pd


class PhysicsEtaBaseline:
    """Deterministic physics-based ETA baseline: (distance / speed) * 60 + dwell + signal.

    In Experiment A (use_telemetry_speed=False), nominal speed is estimated per
    road_type from the training split only. In Experiment B (use_telemetry_speed=True),
    the observed/telemetry estimated_vehicle_speed_kmph column is used directly.
    """

    def __init__(self, use_telemetry_speed: bool = False) -> None:
        self.use_telemetry_speed = use_telemetry_speed
        self.road_type_speed_kmph_: dict[str, float] = {}
        self.global_speed_kmph_: float = 15.0

    def fit(self, df: pd.DataFrame) -> "PhysicsEtaBaseline":
        """Learn fallback nominal speeds from training data only."""
        if "estimated_vehicle_speed_kmph" in df.columns:
            self.global_speed_kmph_ = float(df["estimated_vehicle_speed_kmph"].mean())
            self.road_type_speed_kmph_ = (
                df.groupby("road_type")["estimated_vehicle_speed_kmph"].mean().to_dict()
            )
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Compute deterministic travel-time estimates in minutes."""
        if self.use_telemetry_speed:
            speed = df["estimated_vehicle_speed_kmph"].astype(float)
        else:
            speed = (
                df["road_type"]
                .map(self.road_type_speed_kmph_)
                .fillna(self.global_speed_kmph_)
                .astype(float)
            )
        kinematic_min = (df["distance_to_next_stop_km"].astype(float) / speed) * 60.0
        eta_min = (
            kinematic_min
            + df["expected_dwell_minutes"].astype(float)
            + df["estimated_signal_delay_minutes"].astype(float)
        )
        return eta_min.to_numpy(dtype=float)


class DemandGroupMeanBaseline:
    """Mean-based demand baseline grouped by (hour_regime, is_weekend, stop_id)."""

    def __init__(self) -> None:
        self.group_means_: dict[tuple[str, int, str], float] = {}
        self.regime_weekend_means_: dict[tuple[str, int], float] = {}
        self.global_mean_: float = 0.0

    def fit(self, df: pd.DataFrame, target_col: str = "passenger_boardings_in_hour") -> "DemandGroupMeanBaseline":
        """Compute group means strictly on the training split with hierarchical fallbacks."""
        self.global_mean_ = float(df[target_col].mean())
        self.regime_weekend_means_ = (
            df.groupby(["hour_regime", "is_weekend"])[target_col].mean().to_dict()
        )
        self.group_means_ = (
            df.groupby(["hour_regime", "is_weekend", "stop_id"])[target_col].mean().to_dict()
        )
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict demand using (hour_regime, is_weekend, stop_id) mean with fallbacks."""
        preds = []
        for regime, wknd, stop_id in zip(df["hour_regime"], df["is_weekend"], df["stop_id"]):
            key = (str(regime), int(wknd), str(stop_id))
            if key in self.group_means_:
                preds.append(self.group_means_[key])
            elif (str(regime), int(wknd)) in self.regime_weekend_means_:
                preds.append(self.regime_weekend_means_[(str(regime), int(wknd))])
            else:
                preds.append(self.global_mean_)
        return np.asarray(preds, dtype=float)
