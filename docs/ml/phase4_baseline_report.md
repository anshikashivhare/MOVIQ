# MOVIQ Phase 4 — Preprocessing & Baseline ML Report

> **Synthetic Data Limitation:** All splits, preprocessing pipelines, and baseline metrics in this report are computed solely on the synthetic prototype dataset (`data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/`, v1.0). These results must **not** be interpreted as validated real-world Bhopal prediction accuracy.

## 1. Reproducibility & Splitting Strategy
- **Fixed Random Seed:** `42`
- **ETA Split (`split_eta_indices.csv`):** Stratified 70% / 15% / 15% (`train=16,800`, `val=3,600`, `test=3,600`) stratified by `route_id` + 5-quantile target bins (chronological split avoided because `observation_date` and `day_of_week` are misaligned in the synthetic data).
- **Demand Split (`split_demand_indices.csv`):** Removed `4` exact non-ID duplicate rows (`18,000 -> 17,996`), followed by `GroupShuffleSplit` (70% / 15% / 15%: `train=12,600`, `val=2,698`, `test=2,698`) grouped by full input feature tuple so identical feature combinations never cross splits (`cross_split_group_overlap=0`).
- **Leakage Control:** All `ColumnTransformer` preprocessors (`StandardScaler`, `OneHotEncoder`) and baseline group/speed statistics were fitted strictly on training data; held-out test sets were used only for final reporting.
- **XGBoost Environment Check:** `skipped (ModuleNotFoundError: No module named 'xgboost')`.

## 2. ETA Prediction Baselines (`processed/eta_training.csv`)
- **Excluded from both experiments:** `record_id`, `data_origin`, `observation_date`, `is_weekend` (100% deterministic from `day_of_week`), `minute` (uniform noise).
- **Experiment A — Strict Pre-trip:** Uses `route_id`, `road_type`, `day_of_week`, `distance_to_next_stop_km`, `hour`, `hour_sin`, `hour_cos`, `is_peak_hour`, `traffic_index_0_1`, `rain_flag`, `stop_density_per_km`, `expected_dwell_minutes`, `estimated_signal_delay_minutes` (excludes `estimated_vehicle_speed_kmph`).
- **Experiment B — Telemetry-assisted (NOT strict pre-trip):** Same features as Experiment A plus `estimated_vehicle_speed_kmph`.
- **Physics ETA Baseline Formula & Assumptions:** Uses `(distance_to_next_stop_km / speed) * 60 + expected_dwell_minutes + estimated_signal_delay_minutes` without post-hoc `[1.0, 75.0]` target clipping. In Experiment A, `speed` is a pre-trip historical prior (training-set mean speed per `road_type`); in Experiment B, `speed` is the per-observation telemetry `estimated_vehicle_speed_kmph`.

### Held-Out Test Comparison (ETA)
| experiment | model | split | mae | rmse | r2 |
| --- | --- | --- | --- | --- | --- |
| Exp A: Strict Pre-trip | Physics ETA Baseline | test | 3.8505 | 6.2991 | 0.7185 |
| Exp A: Strict Pre-trip | Linear Regression | test | 3.2877 | 4.8907 | 0.8303 |
| Exp A: Strict Pre-trip | Random Forest Regressor | test | 2.4593 | 4.0056 | 0.8862 |
| Exp B: Telemetry-assisted | Physics ETA Baseline | test | 0.8725 | 1.147 | 0.9907 |
| Exp B: Telemetry-assisted | Linear Regression | test | 2.9011 | 4.4044 | 0.8624 |
| Exp B: Telemetry-assisted | Random Forest Regressor | test | 0.8447 | 1.0826 | 0.9917 |

### Full Validation & Test Comparison (ETA)
| experiment | model | split | mae | rmse | r2 |
| --- | --- | --- | --- | --- | --- |
| Exp A: Strict Pre-trip | Physics ETA Baseline | val | 3.7885 | 6.0917 | 0.735 |
| Exp A: Strict Pre-trip | Physics ETA Baseline | test | 3.8505 | 6.2991 | 0.7185 |
| Exp A: Strict Pre-trip | Linear Regression | val | 3.249 | 4.6482 | 0.8457 |
| Exp A: Strict Pre-trip | Linear Regression | test | 3.2877 | 4.8907 | 0.8303 |
| Exp A: Strict Pre-trip | Random Forest Regressor | val | 2.4389 | 3.8147 | 0.8961 |
| Exp A: Strict Pre-trip | Random Forest Regressor | test | 2.4593 | 4.0056 | 0.8862 |
| Exp B: Telemetry-assisted | Physics ETA Baseline | val | 0.8959 | 1.2976 | 0.988 |
| Exp B: Telemetry-assisted | Physics ETA Baseline | test | 0.8725 | 1.147 | 0.9907 |
| Exp B: Telemetry-assisted | Linear Regression | val | 2.8541 | 4.1715 | 0.8757 |
| Exp B: Telemetry-assisted | Linear Regression | test | 2.9011 | 4.4044 | 0.8624 |
| Exp B: Telemetry-assisted | Random Forest Regressor | val | 0.8535 | 1.0935 | 0.9915 |
| Exp B: Telemetry-assisted | Random Forest Regressor | test | 0.8447 | 1.0826 | 0.9917 |

## 3. Passenger Demand Forecasting (`processed/passenger_demand_training.csv`)
- **Excluded:** `record_id`, `data_origin`, and unmapped `route_id`.
- **Features Used:** `stop_id`, `day_of_week`, `hour_regime` (`early_late`, `midday`, `peak`), `hour`, `hour_sin`, `hour_cos`, `is_weekend`, `is_peak_hour`, `rain_flag`, `special_event_flag`, `temperature_c`, `scheduled_bus_frequency_per_hour`.

### Location Feature Redundancy Evaluation (Validation Set Only)
| location_features | feature_dim | model | split | mae | rmse | r2 |
| --- | --- | --- | --- | --- | --- | --- |
| stop_id only | 55 | Linear Regression | val | 5.9746 | 7.7605 | 0.7749 |
| stop_id only | 55 | Random Forest Regressor | val | 4.3168 | 5.7634 | 0.8759 |
| stop_id + area_label | 71 | Linear Regression | val | 5.9746 | 7.7605 | 0.7749 |
| stop_id + area_label | 71 | Random Forest Regressor | val | 4.2395 | 5.6213 | 0.8819 |

### Held-Out Test Comparison (Passenger Demand)
| model | split | mae | rmse | r2 |
| --- | --- | --- | --- | --- |
| Group Mean Baseline | test | 4.8554 | 7.8364 | 0.7785 |
| Linear Regression | test | 5.9943 | 7.9673 | 0.771 |
| Random Forest Regressor | test | 4.4244 | 6.0553 | 0.8677 |

### Full Validation & Test Comparison (Passenger Demand)
| model | split | mae | rmse | r2 |
| --- | --- | --- | --- | --- |
| Group Mean Baseline | val | 4.7873 | 7.4615 | 0.792 |
| Group Mean Baseline | test | 4.8554 | 7.8364 | 0.7785 |
| Linear Regression | val | 5.9746 | 7.7605 | 0.7749 |
| Linear Regression | test | 5.9943 | 7.9673 | 0.771 |
| Random Forest Regressor | val | 4.3168 | 5.7634 | 0.8759 |
| Random Forest Regressor | test | 4.4244 | 6.0553 | 0.8677 |

## 4. Saved Outputs
- **Preprocessed splits & split metadata (`data/processed/`, Git-ignored):** `eta_exp_a_{train,val,test}.csv`, `eta_exp_b_{train,val,test}.csv`, `demand_{train,val,test}.csv`, `split_eta_indices.csv`, `split_demand_indices.csv`, `split_metadata.json`
- **Baseline comparison tables & report (`docs/ml/`):** `phase4_eta_comparison.csv`, `phase4_demand_comparison.csv`, `phase4_demand_location_redundancy_val.csv`, `phase4_baseline_report.md`
- **Model artifacts (`artifacts/models/`, Git-ignored):** `*.joblib` baseline bundles
