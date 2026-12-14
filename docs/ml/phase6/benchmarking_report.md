# MOVIQ Phase 6, Step 4 — Advanced ML Benchmarking Report (Validation-Only)

> **Scope & Synthetic Notice:** All benchmarks use ONLY the saved Phase 4 training and validation splits (`eta_train=16,800`, `eta_val=3,600`; `demand_train=12,600`, `demand_val=2,698`) with `random_state=42` on `MOVIQ_Bhopal_Synthetic_Dataset` (`v1.0`). The held-out test set was **never** accessed or used. All Phase 4, Phase 5, and verified `artifacts/models/inference/` bundles remain unmodified.

## 1. ETA Experiment A (Strict Pre-trip) — Random Forest vs. HGB
- **Selected Phase 5 RF (`rf_200_d16_l4_f07`):** `val_mae=2.3772`, `val_rmse=3.6858`, `val_r2=0.903`
- **Best HGB (`hgb_abs_lr05_it200_l31_m20`, `ohe`, `dist_x_traffic`):** `val_mae=2.2838`, `val_rmse=3.6533`, `val_r2=0.9047` (MAE improvement over RF: `0.0934` min)
| stage | model_family | encoding | feature_set | n_features | config_name | train_mae | val_mae | val_rmse | val_r2 | val_p95_ae | mae_gap_val_minus_train | fit_time_s | single_row_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| selected_rf_baseline | RandomForest | ohe | all_interactions | 31 | rf_200_d16_l4_f07 | 1.4976 | 2.3772 | 3.6858 | 0.903 | 7.9676 | 0.8796 | 2.119 | 13.275 |
| feature_ablation | HGB | ohe | base | 26 | hgb_sq_lr05_it200_l31_m20 | 1.9765 | 2.2982 | 3.5885 | 0.908 | 7.8393 | 0.3217 | 0.763 | 2.089 |
| feature_ablation | HGB | ohe | dist_x_traffic | 27 | hgb_sq_lr05_it200_l31_m20 | 1.9774 | 2.2869 | 3.5682 | 0.9091 | 7.7832 | 0.3095 | 0.788 | 2.017 |
| feature_ablation | HGB | ohe | all_interactions | 31 | hgb_sq_lr05_it200_l31_m20 | 1.9595 | 2.2934 | 3.5767 | 0.9086 | 7.6645 | 0.3339 | 0.76 | 2.141 |
| feature_ablation | HGB | native_ordinal | all_interactions | 18 | hgb_sq_lr05_it200_l31_m20 | 1.9454 | 2.2899 | 3.5746 | 0.9087 | 7.6886 | 0.3445 | 0.622 | 2.575 |
| hp_tuning | HGB | ohe | dist_x_traffic | 27 | hgb_sq_lr03_it300_l31_m20 | 1.9995 | 2.2942 | 3.5795 | 0.9085 | 7.6828 | 0.2947 | 1.133 | 3.194 |
| hp_tuning | HGB | ohe | dist_x_traffic | 27 | hgb_sq_lr05_it300_l63_m20 | 1.5963 | 2.325 | 3.6575 | 0.9045 | 7.7685 | 0.7287 | 1.716 | 3.131 |
| hp_tuning | HGB | ohe | dist_x_traffic | 27 | hgb_sq_lr08_it250_l31_m10 | 1.7684 | 2.336 | 3.6503 | 0.9048 | 7.9999 | 0.5676 | 0.805 | 2.82 |
| hp_tuning | HGB | ohe | dist_x_traffic | 27 | hgb_sq_lr05_it400_l31_m30_l2 | 1.821 | 2.3123 | 3.619 | 0.9065 | 7.9407 | 0.4913 | 1.282 | 11.541 |
| hp_tuning | HGB | ohe | dist_x_traffic | 27 | hgb_abs_lr05_it200_l31_m20 | 2.0642 | 2.2838 | 3.6533 | 0.9047 | 7.8492 | 0.2196 | 1.067 | 13.824 |
| hp_tuning | HGB | ohe | dist_x_traffic | 27 | hgb_abs_lr05_it300_l63_m20 | 1.8144 | 2.2885 | 3.6262 | 0.9061 | 7.7283 | 0.4741 | 2.036 | 3.353 |
| hp_tuning | HGB | ohe | dist_x_traffic | 27 | hgb_abs_lr03_it400_l63_m15 | 1.8585 | 2.2915 | 3.6607 | 0.9043 | 7.7818 | 0.433 | 3.684 | 4.576 |
| hp_tuning | HGB | ohe | dist_x_traffic | 27 | hgb_abs_lr08_it300_l31_m15 | 1.8967 | 2.2888 | 3.623 | 0.9063 | 7.7541 | 0.3921 | 1.311 | 5.224 |
| hp_tuning | HGB | ohe | dist_x_traffic | 27 | hgb_abs_lr05_it400_l31_m30_l2 | 1.9238 | 2.2848 | 3.6216 | 0.9063 | 7.6189 | 0.361 | 2.014 | 4.359 |

### ETA Subgroup Error Comparison (Road Type, Peak Hours, Traffic Level)
| model | subgroup | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Selected RF | road_type=arterial | 1618 | 16.4328 | 16.4586 | 1.8351 | 2.7608 | -0.0257 | 5.5497 |
| Selected RF | road_type=collector | 1488 | 19.3484 | 19.3519 | 2.3512 | 3.5686 | -0.0035 | 7.5071 |
| Selected RF | road_type=local | 494 | 27.8776 | 27.5965 | 4.2309 | 5.9729 | 0.2811 | 13.1296 |
| Selected RF | is_peak_hour=0 | 2013 | 17.0503 | 16.961 | 1.887 | 2.8987 | 0.0893 | 5.8044 |
| Selected RF | is_peak_hour=1 | 1587 | 21.9458 | 22.0011 | 2.9989 | 4.4898 | -0.0554 | 9.9403 |
| Selected RF | traffic_level=Low | 904 | 14.8945 | 14.9269 | 1.5229 | 2.1017 | -0.0324 | 4.2731 |
| Selected RF | traffic_level=Medium | 1659 | 18.2989 | 18.3003 | 2.1034 | 3.2166 | -0.0014 | 6.7039 |
| Selected RF | traffic_level=High | 1037 | 24.424 | 24.3049 | 3.5599 | 5.1727 | 0.1191 | 11.4142 |
| Best HGB | road_type=arterial | 1618 | 16.4328 | 16.2965 | 1.7122 | 2.6353 | 0.1363 | 5.4167 |
| Best HGB | road_type=collector | 1488 | 19.3484 | 18.9939 | 2.2646 | 3.4864 | 0.3545 | 7.0798 |
| Best HGB | road_type=local | 494 | 27.8776 | 26.5382 | 4.2136 | 6.1566 | 1.3394 | 13.703 |
| Best HGB | is_peak_hour=0 | 2013 | 17.0503 | 16.7767 | 1.8144 | 2.8333 | 0.2736 | 5.6925 |
| Best HGB | is_peak_hour=1 | 1587 | 21.9458 | 21.4045 | 2.8792 | 4.4826 | 0.5413 | 9.939 |
| Best HGB | traffic_level=Low | 904 | 14.8945 | 14.7852 | 1.4331 | 1.9525 | 0.1094 | 3.9737 |
| Best HGB | traffic_level=Medium | 1659 | 18.2989 | 18.0204 | 2.0144 | 3.1464 | 0.2785 | 6.3392 |
| Best HGB | traffic_level=High | 1037 | 24.424 | 23.6055 | 3.4564 | 5.2127 | 0.8185 | 11.7713 |

## 2. Passenger Demand — Random Forest vs. HGB
- **Poisson Target Check (`demand_train`):** `min=1.0`, `negative_count=0`, `zero_count=0`. Poisson loss enabled: `True`.
- **Selected Phase 5 71-Feature RF (`rf_200_d14_l4`):** `val_mae=4.0799`, `val_rmse=5.4113`, `val_r2=0.8906`
- **Best HGB (`hgb_sq_lr03_it300_l31_m20`, `native_ordinal`, `stop_area`):** `val_mae=4.0001`, `val_rmse=5.2503`, `val_r2=0.897` (MAE improvement over RF: `0.0798` boardings/hr)
| stage | model_family | encoding | feature_set | n_features | config_name | train_mae | val_mae | val_rmse | val_r2 | val_p95_ae | mae_gap_val_minus_train | fit_time_s | single_row_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| selected_rf_baseline | RandomForest | ohe | stop_area | 71 | rf_200_d14_l4 | 3.3584 | 4.0799 | 5.4113 | 0.8906 | 10.9933 | 0.7215 | 0.889 | 13.161 |
| feature_ablation | HGB | ohe | stop_only | 55 | hgb_sq_lr05_it200_l31_m20 | 3.7349 | 4.068 | 5.5153 | 0.8863 | 10.8894 | 0.3331 | 1.57 | 5.867 |
| feature_ablation | HGB | ohe | stop_area | 71 | hgb_sq_lr05_it200_l31_m20 | 3.6674 | 4.0095 | 5.3196 | 0.8943 | 10.7771 | 0.3421 | 1.4 | 5.488 |
| feature_ablation | HGB | ohe | stop_area_interactions | 73 | hgb_sq_lr05_it200_l31_m20 | 3.676 | 4.0173 | 5.3527 | 0.8929 | 10.7555 | 0.3413 | 1.075 | 2.115 |
| feature_ablation | HGB | native_ordinal | stop_area | 13 | hgb_sq_lr05_it200_l31_m20 | 3.5132 | 4.0061 | 5.2597 | 0.8966 | 10.8892 | 0.4929 | 0.608 | 7.148 |
| hp_tuning | HGB | native_ordinal | stop_area | 13 | hgb_sq_lr03_it300_l31_m20 | 3.5498 | 4.0001 | 5.2503 | 0.897 | 10.721 | 0.4503 | 0.865 | 3.728 |
| hp_tuning | HGB | native_ordinal | stop_area | 13 | hgb_sq_lr05_it300_l63_m15 | 2.9668 | 4.0775 | 5.3506 | 0.893 | 11.1677 | 1.1107 | 1.758 | 6.446 |
| hp_tuning | HGB | native_ordinal | stop_area | 13 | hgb_sq_lr05_it400_l31_m30_l2 | 3.2489 | 4.0652 | 5.329 | 0.8939 | 10.9989 | 0.8163 | 1.607 | 4.831 |
| hp_tuning | HGB | native_ordinal | stop_area | 13 | hgb_abs_lr05_it200_l31_m20 | 3.5482 | 4.0064 | 5.3 | 0.895 | 10.833 | 0.4582 | 0.813 | 2.626 |
| hp_tuning | HGB | native_ordinal | stop_area | 13 | hgb_abs_lr05_it300_l63_m15 | 3.0908 | 4.0447 | 5.3581 | 0.8927 | 10.8337 | 0.9539 | 1.691 | 4.349 |
| hp_tuning | HGB | native_ordinal | stop_area | 13 | hgb_abs_lr03_it400_l63_m20 | 3.2071 | 4.0545 | 5.3631 | 0.8925 | 10.9681 | 0.8474 | 2.447 | 4.302 |
| hp_tuning | HGB | native_ordinal | stop_area | 13 | hgb_abs_lr08_it300_l31_m15 | 3.2437 | 4.0546 | 5.3549 | 0.8928 | 10.8048 | 0.8109 | 1.214 | 4.406 |
| hp_tuning | HGB | native_ordinal | stop_area | 13 | hgb_poi_lr05_it200_l31_m20 | 3.5316 | 4.0021 | 5.2534 | 0.8969 | 10.8402 | 0.4705 | 0.512 | 2.302 |
| hp_tuning | HGB | native_ordinal | stop_area | 13 | hgb_poi_lr05_it300_l63_m15 | 2.9415 | 4.0601 | 5.3388 | 0.8935 | 11.0089 | 1.1186 | 1.353 | 2.819 |
| hp_tuning | HGB | native_ordinal | stop_area | 13 | hgb_poi_lr03_it400_l31_m20_l2 | 3.4679 | 4.0214 | 5.2853 | 0.8956 | 10.8706 | 0.5535 | 0.88 | 3.641 |

### Demand Subgroup Error Comparison (Special Event, Hour Regime, Weekend)
| model | subgroup | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Selected RF | special_event_flag=0 | 2592 | 24.9942 | 25.1698 | 3.8808 | 5.0337 | -0.1756 | 10.2651 |
| Selected RF | special_event_flag=1 | 106 | 47.0943 | 45.6008 | 8.9477 | 11.2124 | 1.4935 | 21.4491 |
| Selected RF | hour_regime=early_late | 702 | 10.7137 | 10.7818 | 2.8953 | 3.7611 | -0.0682 | 7.0879 |
| Selected RF | hour_regime=midday | 764 | 19.1558 | 19.1092 | 3.7033 | 4.7295 | 0.0466 | 9.365 |
| Selected RF | hour_regime=peak | 1232 | 38.6534 | 38.8843 | 4.9884 | 6.4957 | -0.2309 | 12.6035 |
| Selected RF | is_weekend=0 | 1938 | 28.1832 | 28.4066 | 4.2411 | 5.6142 | -0.2234 | 11.3207 |
| Selected RF | is_weekend=1 | 760 | 19.9447 | 19.7655 | 3.6687 | 4.8556 | 0.1793 | 9.7558 |
| Best HGB | special_event_flag=0 | 2592 | 24.9942 | 25.1785 | 3.8525 | 5.0 | -0.1843 | 10.3527 |
| Best HGB | special_event_flag=1 | 106 | 47.0943 | 46.3273 | 7.6104 | 9.5018 | 0.7671 | 18.0666 |
| Best HGB | hour_regime=early_late | 702 | 10.7137 | 10.838 | 2.8696 | 3.6933 | -0.1243 | 6.7603 |
| Best HGB | hour_regime=midday | 764 | 19.1558 | 19.0703 | 3.5938 | 4.5464 | 0.0855 | 8.8692 |
| Best HGB | hour_regime=peak | 1232 | 38.6534 | 38.9574 | 4.8963 | 6.3068 | -0.304 | 12.6673 |
| Best HGB | is_weekend=0 | 1938 | 28.1832 | 28.4443 | 4.1793 | 5.4884 | -0.2611 | 11.2204 |
| Best HGB | is_weekend=1 | 760 | 19.9447 | 19.8007 | 3.5431 | 4.5875 | 0.1441 | 9.1681 |

### Top 5 Highest-MAE Validation Stops (RF vs. HGB)
| stop_id | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error | model |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ST005 | 70 | 32.4857 | 32.7503 | 5.1472 | 6.566 | -0.2646 | 13.0031 | Best HGB |
| ST017 | 68 | 34.2941 | 34.7026 | 5.1209 | 6.4546 | -0.4085 | 11.2456 | Best HGB |
| ST004 | 79 | 32.7975 | 34.8621 | 4.9566 | 6.412 | -2.0646 | 13.3521 | Best HGB |
| ST018 | 88 | 31.4886 | 31.9489 | 4.7427 | 6.4507 | -0.4602 | 10.1608 | Best HGB |
| ST007 | 70 | 24.2143 | 23.0605 | 4.6809 | 6.15 | 1.1537 | 13.2852 | Best HGB |
| ST005 | 70 | 32.4857 | 32.6455 | 5.5748 | 7.1275 | -0.1598 | 13.8316 | Selected RF |
| ST021 | 82 | 32.6951 | 32.8611 | 5.2256 | 6.997 | -0.166 | 13.2119 | Selected RF |
| ST017 | 68 | 34.2941 | 34.4918 | 5.196 | 6.8447 | -0.1977 | 10.6459 | Selected RF |
| ST020 | 97 | 29.8969 | 29.8904 | 4.8206 | 6.4854 | 0.0065 | 13.0542 | Selected RF |
| ST004 | 79 | 32.7975 | 34.7911 | 4.8133 | 6.3631 | -1.9937 | 11.555 | Selected RF |

## 3. Validation Permutation Importance (`neg_mean_absolute_error`, `n_repeats=10`)
### ETA Exp A — Grouped Source-Feature Permutation Importance
| model | source_feature | mae_importance_mean |
| --- | --- | --- |
| Selected RF | distance_x_traffic | 4.986088 |
| Selected RF | distance_to_next_stop_km | 2.302469 |
| Selected RF | distance_x_local | 0.825044 |
| Selected RF | distance_x_collector | 0.299487 |
| Selected RF | estimated_signal_delay_minutes | 0.230976 |
| Selected RF | rain_flag | 0.205162 |
| Selected RF | road_type | 0.138612 |
| Selected RF | distance_x_arterial | 0.12137 |
| Selected RF | expected_dwell_minutes | 0.055681 |
| Selected RF | day_of_week | 0.021589 |
| Selected RF | stop_density_per_km | 0.013669 |
| Selected RF | hour_sin | 0.000882 |
| Selected RF | traffic_index_0_1 | 0.000834 |
| Selected RF | hour_cos | 0.000618 |
| Selected RF | route_id | 0.00047 |
| Selected RF | is_peak_hour | -0.000344 |
| Selected RF | hour | -0.000401 |
| Selected RF | peak_x_traffic | -0.005023 |
| Best HGB | distance_to_next_stop_km | 4.382413 |
| Best HGB | distance_x_traffic | 4.064851 |
| Best HGB | road_type | 1.95168 |
| Best HGB | estimated_signal_delay_minutes | 0.286523 |
| Best HGB | rain_flag | 0.234366 |
| Best HGB | expected_dwell_minutes | 0.080004 |
| Best HGB | day_of_week | 0.078922 |
| Best HGB | traffic_index_0_1 | 0.021169 |
| Best HGB | stop_density_per_km | 0.013131 |
| Best HGB | hour_sin | 0.001818 |
| Best HGB | hour | 2.8e-05 |
| Best HGB | hour_cos | -0.000463 |
| Best HGB | is_peak_hour | -0.000673 |
| Best HGB | route_id | -0.001128 |

### Passenger Demand — Grouped Source-Feature Permutation Importance
| model | source_feature | mae_importance_mean |
| --- | --- | --- |
| Selected RF | hour_regime | 4.7419 |
| Selected RF | area_label | 3.778092 |
| Selected RF | is_peak_hour | 3.499562 |
| Selected RF | is_weekend | 2.772451 |
| Selected RF | special_event_flag | 1.293766 |
| Selected RF | hour_cos | 0.231163 |
| Selected RF | rain_flag | 0.151133 |
| Selected RF | temperature_c | 0.019084 |
| Selected RF | scheduled_bus_frequency_per_hour | 0.00861 |
| Selected RF | stop_id | -0.001798 |
| Selected RF | day_of_week | -0.002354 |
| Selected RF | hour | -0.0096 |
| Selected RF | hour_sin | -0.013287 |
| Best HGB | hour_regime | 10.547663 |
| Best HGB | stop_id | 2.951369 |
| Best HGB | day_of_week | 2.078829 |
| Best HGB | special_event_flag | 1.371978 |
| Best HGB | is_weekend | 0.177211 |
| Best HGB | rain_flag | 0.158762 |
| Best HGB | scheduled_bus_frequency_per_hour | 0.008035 |
| Best HGB | hour | 0.002276 |
| Best HGB | temperature_c | -0.000244 |
| Best HGB | is_peak_hour | -0.000285 |
| Best HGB | hour_cos | -0.000504 |
| Best HGB | hour_sin | -0.004438 |
| Best HGB | area_label | -0.008731 |

## 4. Prediction Uncertainty Benchmarking (80% Prediction Intervals)
- **Calibration Methodology & Limitations:** RF tree quantiles use empirical 10th/90th tree spread (uncalibrated); HGB quantile regression uses separate `loss='quantile'` models (`q=0.10, 0.90`); conformal intervals use **5-fold cross-fitted out-of-fold (OOF) training residuals** (`KFold` for ETA, `GroupKFold` for Demand) stratified by `road_type` / `(hour_regime, special_event_flag)`—never in-sample residuals. Note that OOF conformal calibration assumes exchangeability across folds and approximates finite-sample split-conformal coverage.
| task | method | subgroup | count | coverage_80_pct | mean_width | pinball_q10 | pinball_q90 | point_mae |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETA Exp A | RF Tree Quantiles (p10-p90) | overall | 3600 | 69.0 | 5.9982 | 0.4741 | 0.633 | 2.3772 |
| ETA Exp A | RF Tree Quantiles (p10-p90) | road_type=arterial | 1618 | 67.31 | 4.4285 | 0.39 | 0.49 | 1.8351 |
| ETA Exp A | RF Tree Quantiles (p10-p90) | road_type=collector | 1488 | 71.91 | 6.132 | 0.4644 | 0.6035 | 2.3512 |
| ETA Exp A | RF Tree Quantiles (p10-p90) | road_type=local | 494 | 65.79 | 10.7363 | 0.7791 | 1.1907 | 4.2309 |
| ETA Exp A | HGB Quantile Regression (q10/q90) | overall | 3600 | 74.39 | 6.6724 | 0.4484 | 0.5954 | 2.2838 |
| ETA Exp A | HGB Quantile Regression (q10/q90) | road_type=arterial | 1618 | 73.3 | 4.8103 | 0.3465 | 0.4546 | 1.7122 |
| ETA Exp A | HGB Quantile Regression (q10/q90) | road_type=collector | 1488 | 76.34 | 6.8096 | 0.4418 | 0.5747 | 2.2646 |
| ETA Exp A | HGB Quantile Regression (q10/q90) | road_type=local | 494 | 72.06 | 12.3577 | 0.8022 | 1.1186 | 4.2136 |
| ETA Exp A | 5-Fold OOF Conformal (by road_type) | overall | 3600 | 80.08 | 6.7658 | 0.5221 | 0.7418 | 2.2838 |
| ETA Exp A | 5-Fold OOF Conformal (by road_type) | road_type=arterial | 1618 | 79.17 | 4.9221 | 0.419 | 0.5254 | 1.7122 |
| ETA Exp A | 5-Fold OOF Conformal (by road_type) | road_type=collector | 1488 | 81.59 | 6.9437 | 0.5172 | 0.7391 | 2.2646 |
| ETA Exp A | 5-Fold OOF Conformal (by road_type) | road_type=local | 494 | 78.54 | 12.2683 | 0.8745 | 1.4585 | 4.2136 |
| Demand | RF Tree Quantiles (p10-p90) | overall | 2698 | 36.32 | 5.4469 | 1.3715 | 1.2847 | 4.0799 |
| Demand | RF Tree Quantiles (p10-p90) | regime_event=early_late_ev0 | 668 | 34.28 | 3.5778 | 0.9363 | 0.858 | 2.7723 |
| Demand | RF Tree Quantiles (p10-p90) | regime_event=early_late_ev1 | 34 | 47.06 | 7.9573 | 0.9304 | 1.9818 | 5.3126 |
| Demand | RF Tree Quantiles (p10-p90) | regime_event=midday_ev0 | 741 | 32.93 | 4.2841 | 1.2236 | 1.1832 | 3.5712 |
| Demand | RF Tree Quantiles (p10-p90) | regime_event=midday_ev1 | 23 | 43.48 | 13.479 | 1.5333 | 2.3075 | 7.9605 |
| Demand | RF Tree Quantiles (p10-p90) | regime_event=peak_ev0 | 1183 | 38.55 | 6.2568 | 1.6438 | 1.4923 | 4.7007 |
| Demand | RF Tree Quantiles (p10-p90) | regime_event=peak_ev1 | 49 | 51.02 | 23.4453 | 3.1983 | 2.6596 | 11.9334 |
| Demand | HGB Quantile Regression (q10/q90) | overall | 2698 | 75.98 | 12.1366 | 0.8881 | 0.9173 | 4.0001 |
| Demand | HGB Quantile Regression (q10/q90) | regime_event=early_late_ev0 | 668 | 73.8 | 7.8011 | 0.6235 | 0.6269 | 2.7443 |
| Demand | HGB Quantile Regression (q10/q90) | regime_event=early_late_ev1 | 34 | 55.88 | 9.6683 | 0.8863 | 1.5296 | 5.3313 |
| Demand | HGB Quantile Regression (q10/q90) | regime_event=midday_ev0 | 741 | 76.52 | 10.3887 | 0.7499 | 0.8118 | 3.5205 |
| Demand | HGB Quantile Regression (q10/q90) | regime_event=midday_ev1 | 23 | 60.87 | 18.3429 | 1.5617 | 1.2827 | 5.9539 |
| Demand | HGB Quantile Regression (q10/q90) | regime_event=peak_ev0 | 1183 | 77.51 | 14.6533 | 1.0477 | 1.0829 | 4.6862 |
| Demand | HGB Quantile Regression (q10/q90) | regime_event=peak_ev1 | 49 | 81.63 | 35.7104 | 2.4183 | 1.8736 | 9.9693 |
| Demand | 5-Fold Group OOF Conformal (by regime_event) | overall | 2698 | 80.76 | 13.012 | 0.874 | 0.9113 | 4.0001 |
| Demand | 5-Fold Group OOF Conformal (by regime_event) | regime_event=early_late_ev0 | 668 | 76.8 | 8.3752 | 0.5857 | 0.6279 | 2.7443 |
| Demand | 5-Fold Group OOF Conformal (by regime_event) | regime_event=early_late_ev1 | 34 | 64.71 | 11.7088 | 1.0766 | 1.4853 | 5.3313 |
| Demand | 5-Fold Group OOF Conformal (by regime_event) | regime_event=midday_ev0 | 741 | 80.16 | 10.8745 | 0.7477 | 0.8157 | 3.5205 |
| Demand | 5-Fold Group OOF Conformal (by regime_event) | regime_event=midday_ev1 | 23 | 91.3 | 20.634 | 1.2471 | 0.8433 | 5.9539 |
| Demand | 5-Fold Group OOF Conformal (by regime_event) | regime_event=peak_ev0 | 1183 | 83.35 | 15.971 | 1.0512 | 1.0771 | 4.6862 |
| Demand | 5-Fold Group OOF Conformal (by regime_event) | regime_event=peak_ev1 | 49 | 87.76 | 34.4363 | 2.119 | 1.8524 | 9.9693 |

## 5. Artifacts & Plots
- Temporary benchmark models (Git-ignored): `artifacts/models/phase6_bench/{eta_exp_a_hgb_best.joblib, demand_hgb_best.joblib}`
- Comparison CSVs: `docs/ml/phase6/{eta_benchmark_comparison.csv, demand_benchmark_comparison.csv, uncertainty_comparison.csv, permutation_importance_eta.csv, permutation_importance_demand.csv}`
- Plots (`docs/ml/phase6/plots/`): `eta_rf_vs_hgb.png`, `demand_rf_vs_hgb.png`, `permutation_importance_comparison.png`, `uncertainty_intervals_comparison.png`
