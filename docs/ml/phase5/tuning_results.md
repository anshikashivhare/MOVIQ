# MOVIQ Phase 5, Step 2 — Feature Refinement & Hyperparameter Tuning Results

> **Synthetic Data & Validation-Only Notice:** All feature decisions and hyperparameter selections were performed exclusively on the Phase 4 training and validation splits (`eta_val n=3,600`, `demand_val n=2,698`) with `random_state=42`. The held-out test set was **not** touched. Phase 4 baseline `.joblib` artifacts remain unmodified.

## 1. Summary Comparison (Phase 4 RF Baseline vs. Best Tuned Candidate)
| experiment | baseline_val_mae | baseline_val_rmse | baseline_val_r2 | best_feature_set | best_config | best_train_mae | best_val_mae | best_val_rmse | best_val_r2 | mae_improvement_abs | mae_improvement_pct | train_val_mae_gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETA Exp A (Strict Pre-trip) | 2.4389 | 3.8147 | 0.8961 | base+all_interactions | rf_200_d16_l4_f07 | 1.4976 | 2.3772 | 3.6858 | 0.903 | 0.0617 | 2.53 | 0.8796 |
| ETA Exp B (Telemetry-assisted) | 0.8535 | 1.0935 | 0.9915 | base+telemetry_speed | rf_300_none_l2_f09 | 0.3668 | 0.85 | 1.0872 | 0.9916 | 0.0035 | 0.41 | 0.4832 |
| Passenger Demand | 4.3168 | 5.7634 | 0.8759 | stop_id+area_label+interactions | rf_200_d14_l4 | 3.3582 | 4.0793 | 5.4071 | 0.8907 | 0.2375 | 5.5 | 0.7211 |

## 2. ETA Prediction — Experiment A (Strict Pre-trip) & Experiment B (Telemetry-assisted)
- **Experiment A Rule Compliance:** `estimated_vehicle_speed_kmph` was strictly excluded from all Experiment A feature matrices.
- **Experiment B Labeling:** Experiment B includes `estimated_vehicle_speed_kmph` and is explicitly marked **Telemetry-assisted (not strict pre-trip)**; the deterministic `Physics ETA Baseline` (`val MAE = 0.8959`) is preserved alongside it.
| experiment | stage | feature_set | n_features | config_name | n_estimators | max_depth | min_samples_split | min_samples_leaf | max_features | train_mae | val_mae | val_rmse | val_r2 | mae_gap_val_minus_train |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Exp A: Strict Pre-trip | feature_ablation | base | 26 | rf_default_100 | 100 | None | 2 | 1 | 1.0 | 0.9018 | 2.4389 | 3.8147 | 0.8961 | 1.5371 |
| Exp A: Strict Pre-trip | feature_ablation | base+dist_x_traffic | 27 | rf_default_100 | 100 | None | 2 | 1 | 1.0 | 0.8994 | 2.4116 | 3.7515 | 0.8995 | 1.5122 |
| Exp A: Strict Pre-trip | feature_ablation | base+dist_x_road | 29 | rf_default_100 | 100 | None | 2 | 1 | 1.0 | 0.901 | 2.443 | 3.817 | 0.8959 | 1.542 |
| Exp A: Strict Pre-trip | feature_ablation | base+peak_x_traffic | 27 | rf_default_100 | 100 | None | 2 | 1 | 1.0 | 0.9025 | 2.4471 | 3.8235 | 0.8956 | 1.5446 |
| Exp A: Strict Pre-trip | feature_ablation | base+all_interactions | 31 | rf_default_100 | 100 | None | 2 | 1 | 1.0 | 0.9009 | 2.4075 | 3.7386 | 0.9002 | 1.5066 |
| Exp A: Strict Pre-trip | hp_tuning | base+all_interactions | 31 | rf_200_default | 200 | None | 2 | 1 | 1.0 | 0.8904 | 2.393 | 3.7233 | 0.901 | 1.5026 |
| Exp A: Strict Pre-trip | hp_tuning | base+all_interactions | 31 | rf_200_d12_l4 | 200 | 12 | 5 | 4 | 1.0 | 1.7066 | 2.3949 | 3.7033 | 0.902 | 0.6883 |
| Exp A: Strict Pre-trip | hp_tuning | base+all_interactions | 31 | rf_200_d14_l3 | 200 | 14 | 4 | 3 | 1.0 | 1.4343 | 2.3831 | 3.7038 | 0.902 | 0.9488 |
| Exp A: Strict Pre-trip | hp_tuning | base+all_interactions | 31 | rf_200_d16_l2 | 200 | 16 | 4 | 2 | 1.0 | 1.166 | 2.3858 | 3.7161 | 0.9014 | 1.2198 |
| Exp A: Strict Pre-trip | hp_tuning | base+all_interactions | 31 | rf_200_d16_l4_f07 | 200 | 16 | 5 | 4 | 0.7 | 1.4976 | 2.3772 | 3.6858 | 0.903 | 0.8796 |
| Exp A: Strict Pre-trip | hp_tuning | base+all_interactions | 31 | rf_200_d12_l5_f08 | 200 | 12 | 6 | 5 | 0.8 | 1.7809 | 2.39 | 3.6903 | 0.9027 | 0.6091 |
| Exp A: Strict Pre-trip | hp_tuning | base+all_interactions | 31 | rf_250_d10_l5_f08 | 250 | 10 | 6 | 5 | 0.8 | 1.9848 | 2.4155 | 3.7049 | 0.902 | 0.4307 |
| Exp A: Strict Pre-trip | hp_tuning | base+all_interactions | 31 | rf_300_d14_l5_f07 | 300 | 14 | 5 | 5 | 0.7 | 1.6705 | 2.3809 | 3.6948 | 0.9025 | 0.7104 |
| Exp A: Strict Pre-trip | hp_tuning | base+all_interactions | 31 | rf_200_d18_l4_sqrt | 200 | 18 | 4 | 4 | sqrt | 1.7439 | 2.3959 | 3.7146 | 0.9014 | 0.652 |
| Exp B: Telemetry-assisted | reference_baseline | physics_formula | 4 | Physics ETA Baseline | - | - | - | - | - | nan | 0.8959 | 1.2976 | 0.988 | nan |
| Exp B: Telemetry-assisted | baseline | base+telemetry_speed | 27 | rf_default_100 | 100 | None | 2 | 1 | 1.0 | 0.3199 | 0.8535 | 1.0935 | 0.9915 | 0.5336 |
| Exp B: Telemetry-assisted | hp_tuning | base+telemetry_speed | 27 | rf_200_default | 200 | None | 2 | 1 | 1.0 | 0.3164 | 0.8531 | 1.091 | 0.9915 | 0.5367 |
| Exp B: Telemetry-assisted | hp_tuning | base+telemetry_speed | 27 | rf_200_d18_l2 | 200 | 18 | 2 | 2 | 1.0 | 0.3674 | 0.8508 | 1.0892 | 0.9915 | 0.4834 |
| Exp B: Telemetry-assisted | hp_tuning | base+telemetry_speed | 27 | rf_200_d22_l2 | 200 | 22 | 4 | 2 | 1.0 | 0.3655 | 0.8509 | 1.0892 | 0.9915 | 0.4854 |
| Exp B: Telemetry-assisted | hp_tuning | base+telemetry_speed | 27 | rf_200_d16_l3_f08 | 200 | 16 | 4 | 3 | 0.8 | 0.4524 | 0.8573 | 1.0969 | 0.9914 | 0.4049 |
| Exp B: Telemetry-assisted | hp_tuning | base+telemetry_speed | 27 | rf_300_d20_l2_f08 | 300 | 20 | 4 | 2 | 0.8 | 0.3715 | 0.8522 | 1.0892 | 0.9915 | 0.4807 |
| Exp B: Telemetry-assisted | hp_tuning | base+telemetry_speed | 27 | rf_200_d14_l4_f07 | 200 | 14 | 5 | 4 | 0.7 | 0.5413 | 0.8727 | 1.1205 | 0.991 | 0.3314 |
| Exp B: Telemetry-assisted | hp_tuning | base+telemetry_speed | 27 | rf_300_none_l2_f09 | 300 | None | 2 | 2 | 0.9 | 0.3668 | 0.85 | 1.0872 | 0.9916 | 0.4832 |

## 3. Passenger Demand Forecasting — Feature & Hyperparameter Tuning
- **Route Exclusion:** `route_id` was excluded due to incomplete stop-to-route coverage in `raw/route_stops.csv`.
- **`stop_id` vs. `stop_id + area_label` & Interactions:** Controlled feature ablations evaluated on the validation set (`n = 2,698`) with default Random Forest (`rf_default_100`) before bounded hyperparameter tuning.
| experiment | stage | feature_set | n_features | config_name | n_estimators | max_depth | min_samples_split | min_samples_leaf | max_features | train_mae | val_mae | val_rmse | val_r2 | mae_gap_val_minus_train |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Passenger Demand | reference_baseline | regime_weekend_stop | 3 | Group Mean Baseline | - | - | - | - | - | nan | 4.7873 | 7.4615 | 0.792 | nan |
| Passenger Demand | feature_ablation | stop_id_only | 55 | rf_default_100 | 100 | None | 2 | 1 | 1.0 | 1.5766 | 4.3168 | 5.7634 | 0.8759 | 2.7402 |
| Passenger Demand | feature_ablation | stop_id+area_label | 71 | rf_default_100 | 100 | None | 2 | 1 | 1.0 | 1.5578 | 4.2395 | 5.6213 | 0.8819 | 2.6817 |
| Passenger Demand | feature_ablation | stop_id+interactions | 57 | rf_default_100 | 100 | None | 2 | 1 | 1.0 | 1.5775 | 4.321 | 5.7717 | 0.8755 | 2.7435 |
| Passenger Demand | feature_ablation | stop_id+area_label+interactions | 73 | rf_default_100 | 100 | None | 2 | 1 | 1.0 | 1.5571 | 4.2385 | 5.6143 | 0.8822 | 2.6814 |
| Passenger Demand | hp_tuning | stop_id+area_label+interactions | 73 | rf_200_default | 200 | None | 2 | 1 | 1.0 | 1.5496 | 4.2324 | 5.5996 | 0.8828 | 2.6828 |
| Passenger Demand | hp_tuning | stop_id+area_label+interactions | 73 | rf_200_d14_l4 | 200 | 14 | 5 | 4 | 1.0 | 3.3582 | 4.0793 | 5.4071 | 0.8907 | 0.7211 |
| Passenger Demand | hp_tuning | stop_id+area_label+interactions | 73 | rf_200_d18_l3 | 200 | 18 | 4 | 3 | 1.0 | 2.9629 | 4.1314 | 5.4582 | 0.8887 | 1.1685 |
| Passenger Demand | hp_tuning | stop_id+area_label+interactions | 73 | rf_200_d22_l3_f07 | 200 | 22 | 4 | 3 | 0.7 | 2.8945 | 4.1324 | 5.459 | 0.8886 | 1.2379 |
| Passenger Demand | hp_tuning | stop_id+area_label+interactions | 73 | rf_250_d16_l4_f06 | 250 | 16 | 5 | 4 | 0.6 | 3.3593 | 4.0852 | 5.4209 | 0.8902 | 0.7259 |
| Passenger Demand | hp_tuning | stop_id+area_label+interactions | 73 | rf_250_d20_l5_f05 | 250 | 20 | 6 | 5 | 0.5 | 3.3852 | 4.101 | 5.4641 | 0.8884 | 0.7158 |
| Passenger Demand | hp_tuning | stop_id+area_label+interactions | 73 | rf_300_d18_l4_f05 | 300 | 18 | 4 | 4 | 0.5 | 3.3335 | 4.0926 | 5.4345 | 0.8896 | 0.7591 |
| Passenger Demand | hp_tuning | stop_id+area_label+interactions | 73 | rf_300_none_l3_f05 | 300 | None | 4 | 3 | 0.5 | 2.7945 | 4.1341 | 5.4822 | 0.8877 | 1.3396 |
| Passenger Demand | hp_tuning | stop_id+area_label+interactions | 73 | rf_250_d24_l4_sqrt | 250 | 24 | 4 | 4 | sqrt | 3.6385 | 4.1634 | 5.6719 | 0.8798 | 0.5249 |

## 4. Saved Candidate Artifacts & Visualizations
- Candidate bundles (Git-ignored): `artifacts/models/phase5/{eta_exp_a_rf_tuned.joblib, eta_exp_b_rf_tuned.joblib, demand_rf_tuned.joblib}`
- Comparison CSVs: `docs/ml/phase5/eta_tuning_comparison.csv`, `docs/ml/phase5/demand_tuning_comparison.csv`
- Plots: `docs/ml/phase5/tuning/{eta_exp_a_tuning.png, eta_exp_b_tuning.png, demand_tuning.png}`
