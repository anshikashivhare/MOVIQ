# MOVIQ Phase 5, Step 1 — Combined Feature Importance & Error Analysis Summary

> **Synthetic Data & Validation Scope Notice:** All metrics and diagnostic findings below are computed strictly on the saved Phase 4 validation splits (`eta_val n=3,600`, `demand_val n=2,698`) using the existing Phase 4 Random Forest artifacts without retraining, without modifying datasets, and without using test splits.

## 1. Validation Baseline Benchmarks (Existing Phase 4 Random Forests)
- **ETA Exp A (Strict Pre-trip):** `MAE=2.4389` min, `RMSE=3.8147` min, `R^2=0.8961`, `Bias=-0.0326` min, `P95 |Error|=8.4646` min
- **ETA Exp B (Telemetry-assisted):** `MAE=0.8535` min, `RMSE=1.0935` min, `R^2=0.9915`, `Bias=0.048` min, `P95 |Error|=2.1447` min
- **Passenger Demand:** `MAE=4.3168` boardings/hr, `RMSE=5.7634`, `R^2=0.8759`, `Bias=-0.1154`, `P95 |Error|=11.853`

## 2. Top 5 Features by Model
### ETA Exp A (Strict Pre-trip)
| rank | feature | importance | importance_pct | cumulative_pct |
| --- | --- | --- | --- | --- |
| 1 | distance_to_next_stop_km | 0.640311 | 64.031 | 64.031 |
| 2 | traffic_index_0_1 | 0.161492 | 16.149 | 80.18 |
| 3 | road_type_local | 0.081743 | 8.174 | 88.355 |
| 4 | estimated_signal_delay_minutes | 0.020079 | 2.008 | 90.362 |
| 5 | road_type_arterial | 0.016479 | 1.648 | 92.01 |

### ETA Exp B (Telemetry-assisted)
| rank | feature | importance | importance_pct | cumulative_pct |
| --- | --- | --- | --- | --- |
| 1 | distance_to_next_stop_km | 0.626783 | 62.678 | 62.678 |
| 2 | estimated_vehicle_speed_kmph | 0.360991 | 36.099 | 98.777 |
| 3 | estimated_signal_delay_minutes | 0.006154 | 0.615 | 99.393 |
| 4 | expected_dwell_minutes | 0.001914 | 0.191 | 99.584 |
| 5 | stop_density_per_km | 0.001045 | 0.104 | 99.689 |

### Passenger Demand
| rank | feature | importance | importance_pct | cumulative_pct |
| --- | --- | --- | --- | --- |
| 1 | is_peak_hour | 0.285185 | 28.518 | 28.518 |
| 2 | hour_regime_peak | 0.24203 | 24.203 | 52.721 |
| 3 | is_weekend | 0.13172 | 13.172 | 65.893 |
| 4 | special_event_flag | 0.087013 | 8.701 | 74.595 |
| 5 | temperature_c | 0.037299 | 3.73 | 78.325 |

## 3. Diagnostic Findings for Next-Step Tuning
1. **ETA Exp A (Strict Pre-trip):** Errors scale sharply on `local` roads, high traffic (`traffic_index_0_1 > 0.65`), and long distances where `road_type` + `traffic_index_0_1` + `rain_flag` interact nonlinearly. Regularizing/tuning tree depth, `min_samples_leaf`, or gradient-boosted trees (if added) and testing interaction terms (`distance * traffic`) are promising candidates on validation.
2. **ETA Exp B (Telemetry-assisted):** Near-ceiling accuracy (`MAE ≈ 0.85` min) because `distance_to_next_stop_km` and `estimated_vehicle_speed_kmph` dominate (>95% importance). Error tails come primarily from hard clipping at `75.0` minutes.
3. **Passenger Demand:** Validation errors concentrate during peak hours, weekdays, high-volume hubs (`MP_Nagar`, `Board_Office`, `ISBT`), and rare `special_event_flag=1` surges (`3.7%` of rows). Adding `area_label` as a coarse grouping feature (shown in Phase 4 validation to reduce RF MAE from `4.3168` to `4.2395`) or tuning `max_depth`/`min_samples_leaf`/`max_features` on validation are clear next-step levers.

## 4. Detailed Phase 5 Reports
- [eta_feature_importance_report.md](eta_feature_importance_report.md)
- [eta_error_analysis_report.md](eta_error_analysis_report.md)
- [demand_feature_importance_report.md](demand_feature_importance_report.md)
- [demand_error_analysis_report.md](demand_error_analysis_report.md)
