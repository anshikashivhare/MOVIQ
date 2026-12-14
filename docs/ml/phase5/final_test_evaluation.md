# MOVIQ Phase 5, Step 3 — Final Held-Out Test Evaluation Report

> **Synthetic Data Notice:** This report presents the single final evaluation on the untouched Phase 4 held-out test splits (`eta_test n=3,600`, `demand_test n=2,698`) from synthetic v1.0 data. These metrics must **not** be presented as validated real-world Bhopal operational accuracy. No tuning or candidate re-selection was performed after observing test results.

## 1. Selected Final Candidates
- **Best ETA Strict Pre-trip Model:** `rf_200_d16_l4_f07` using `base+all_interactions` (`31` features, including `distance_x_traffic`, `distance_x_{arterial,collector,local}`, `peak_x_traffic`; strictly excluding `estimated_vehicle_speed_kmph`). Loaded directly from `artifacts/models/phase5/eta_exp_a_rf_tuned.joblib`.
- **Best ETA Telemetry-assisted Model (NOT strict pre-trip):** `rf_300_none_l2_f09` (`27` features including `estimated_vehicle_speed_kmph`) loaded from `artifacts/models/phase5/eta_exp_b_rf_tuned.joblib`, benchmarked alongside the deterministic `Physics ETA Baseline`.
- **Best Passenger Demand Model:** `rf_200_d14_l4` using `stop_id + area_label` (`71` features, excluding the extra interaction flags per final selection). Rebuilt strictly on `demand_train` (`n=12,600`) with `random_state=42` so existing Phase 4 and Phase 5 artifacts remain unchanged.

## 2. ETA Held-Out Test Comparison (minutes, `n = 3,600`)
| experiment | stage | model | feature_set | n_test | test_mae | test_rmse | test_r2 | test_median_ae | test_p95_ae | test_mean_signed_error | mae_imp_vs_p4_rf_abs | mae_imp_vs_p4_rf_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Exp A: Strict Pre-trip | Phase 4 Baseline | Physics ETA Baseline | road_type_mean_speed | 3600 | 3.8505 | 6.2991 | 0.7185 | 2.2426 | 12.3149 | 1.7344 | 0.0 | 0.0 |
| Exp A: Strict Pre-trip | Phase 4 Baseline | Linear Regression | base (26) | 3600 | 3.2877 | 4.8907 | 0.8303 | 2.4083 | 8.5527 | 0.0803 | 0.0 | 0.0 |
| Exp A: Strict Pre-trip | Phase 4 Baseline | Random Forest (rf_default_100) | base (26) | 3600 | 2.4593 | 4.0056 | 0.8862 | 1.4868 | 8.1549 | -0.0411 | 0.0 | 0.0 |
| Exp A: Strict Pre-trip | Phase 5 Selected | Random Forest (rf_200_d16_l4_f07) | base+all_interactions (31) | 3600 | 2.3721 | 3.9039 | 0.8919 | 1.4433 | 7.8918 | 0.0285 | 0.0872 | 3.55 |
| Exp B: Telemetry-assisted | Phase 4 Benchmark | Physics ETA Baseline | telemetry_formula (4) | 3600 | 0.8725 | 1.147 | 0.9907 | 0.7281 | 2.1483 | 0.5386 | 0.0 | 0.0 |
| Exp B: Telemetry-assisted | Phase 4 Baseline | Linear Regression | base+telemetry (27) | 3600 | 2.9011 | 4.4044 | 0.8624 | 2.1366 | 8.0238 | 0.0952 | 0.0 | 0.0 |
| Exp B: Telemetry-assisted | Phase 4 Baseline | Random Forest (rf_default_100) | base+telemetry (27) | 3600 | 0.8447 | 1.0826 | 0.9917 | 0.6944 | 2.1137 | 0.0308 | 0.0 | 0.0 |
| Exp B: Telemetry-assisted | Phase 5 Selected | Random Forest (rf_300_none_l2_f09) | base+telemetry (27) | 3600 | 0.8374 | 1.072 | 0.9918 | 0.6885 | 2.1123 | 0.0305 | 0.0073 | 0.86 |

### ETA Detailed Test Error Breakdowns
#### Experiment A Tuned (Strict Pre-trip) — By Road Type
| road_type | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arterial | 1593 | 15.8394 | 15.8343 | 1.6475 | 2.5415 | 0.0051 | 4.7354 |
| collector | 1490 | 19.9445 | 19.9393 | 2.4425 | 3.8961 | 0.0052 | 7.6264 |
| local | 517 | 27.0626 | 26.8945 | 4.4023 | 6.5171 | 0.1681 | 14.7682 |

#### Experiment A Tuned (Strict Pre-trip) — By Peak vs. Off-Peak
| is_peak_hour | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 1980.0 | 16.8215 | 16.7711 | 1.9019 | 2.9873 | 0.0504 | 5.5828 |
| 1.0 | 1620.0 | 21.9964 | 21.9946 | 2.9469 | 4.7917 | 0.0018 | 9.7162 |

#### Experiment B Tuned (Telemetry-assisted) — By Road Type
| road_type | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arterial | 1593 | 15.8394 | 15.8141 | 0.7986 | 1.0127 | 0.0253 | 2.0483 |
| collector | 1490 | 19.9445 | 19.9185 | 0.8511 | 1.0886 | 0.026 | 2.1209 |
| local | 517 | 27.0626 | 27.003 | 0.9176 | 1.1947 | 0.0596 | 2.2757 |

#### Experiment B Tuned (Telemetry-assisted) — By Peak vs. Off-Peak
| is_peak_hour | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 1980.0 | 16.8215 | 16.809 | 0.8195 | 1.0422 | 0.0125 | 2.0405 |
| 1.0 | 1620.0 | 21.9964 | 21.9439 | 0.8593 | 1.1074 | 0.0525 | 2.1647 |

## 3. Passenger Demand Held-Out Test Comparison (boardings/hour, `n = 2,698`)
| experiment | stage | model | feature_set | n_test | test_mae | test_rmse | test_r2 | test_median_ae | test_p95_ae | test_mean_signed_error | mae_imp_vs_p4_rf_abs | mae_imp_vs_p4_rf_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Passenger Demand | Phase 4 Baseline | Group Mean Baseline | regime_weekend_stop (3) | 2698 | 4.8554 | 7.8364 | 0.7785 | 3.3933 | 13.2079 | 0.3072 | 0.0 | 0.0 |
| Passenger Demand | Phase 4 Baseline | Linear Regression | stop_id_only (55) | 2698 | 5.9943 | 7.9673 | 0.771 | 4.8105 | 15.1642 | -0.0121 | 0.0 | 0.0 |
| Passenger Demand | Phase 4 Baseline | Random Forest (rf_default_100) | stop_id_only (55) | 2698 | 4.4244 | 6.0553 | 0.8677 | 3.47 | 11.8715 | 0.0399 | 0.0 | 0.0 |
| Passenger Demand | Phase 5 Selected | Random Forest (rf_200_d14_l4) | stop_id+area_label (71) | 2698 | 4.2204 | 5.7714 | 0.8798 | 3.2695 | 11.3368 | 0.087 | 0.204 | 4.61 |

### Demand Detailed Test Error Breakdowns
#### By Hour Regime
| hour_regime | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| early_late | 736 | 10.9253 | 10.6451 | 2.9872 | 3.8716 | 0.2801 | 7.0923 |
| midday | 748 | 18.9893 | 19.277 | 3.6577 | 4.6539 | -0.2877 | 8.7305 |
| peak | 1214 | 38.8896 | 38.6889 | 5.3149 | 7.1829 | 0.2008 | 13.2341 |

#### By Weekday vs. Weekend
| is_weekend | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 1900.0 | 28.3305 | 28.1835 | 4.3865 | 6.0328 | 0.147 | 11.7613 |
| 1.0 | 798.0 | 19.5852 | 19.641 | 3.8252 | 5.0953 | -0.0558 | 10.3624 |

#### By Special Event Flag
| special_event_flag | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 2579.0 | 24.7162 | 24.6306 | 3.9442 | 5.1372 | 0.0855 | 10.7283 |
| 1.0 | 119.0 | 48.0168 | 47.8981 | 10.2075 | 13.5362 | 0.1187 | 26.6444 |

#### Top 10 & Bottom 5 Stops by Test MAE
| stop_id | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error | area_label |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ST017 | 67 | 34.0 | 32.5666 | 5.908 | 8.259 | 1.4334 | 16.3752 | MP_Nagar |
| ST020 | 86 | 31.0 | 31.6678 | 5.3507 | 6.946 | -0.6678 | 13.6339 | Board_Office |
| ST019 | 84 | 29.1786 | 30.34 | 5.339 | 7.1907 | -1.1614 | 15.3991 | New_Market |
| ST003 | 76 | 30.4079 | 29.2187 | 5.0675 | 8.8191 | 1.1892 | 12.522 | New_Market |
| ST021 | 90 | 31.4333 | 29.9662 | 4.9025 | 6.7067 | 1.4671 | 14.1072 | ISBT |
| ST008 | 66 | 23.4091 | 23.5492 | 4.815 | 5.8369 | -0.1401 | 10.816 | AIIMS |
| ST022 | 89 | 22.9438 | 22.924 | 4.6884 | 6.1039 | 0.0198 | 11.6823 | Lalghati |
| ST036 | 73 | 34.137 | 33.7041 | 4.6354 | 6.138 | 0.4329 | 11.3934 | Board_Office |
| ST004 | 66 | 32.7576 | 32.506 | 4.6019 | 5.6283 | 0.2516 | 10.4491 | Board_Office |
| ST002 | 58 | 32.3448 | 31.5616 | 4.479 | 5.4521 | 0.7832 | 9.3757 | Rani_Kamlapati |
| ST009 | 81 | 19.037 | 20.1433 | 3.4764 | 4.6078 | -1.1063 | 9.7986 | Kolar |
| ST006 | 63 | 23.8095 | 23.2835 | 3.4692 | 4.4218 | 0.526 | 8.8857 | Lalghati |
| ST014 | 58 | 19.0172 | 19.0029 | 3.1766 | 4.4836 | 0.0143 | 6.9691 | Airport |
| ST031 | 82 | 21.4756 | 20.8016 | 3.1402 | 4.2187 | 0.674 | 8.9352 | Ayodhya_Bypass |
| ST027 | 68 | 20.0147 | 20.4404 | 2.7237 | 3.5792 | -0.4257 | 7.3932 | TT_Nagar |

## 4. Generalization & Synthetic-Data Limitations
- **Validation-to-Test Generalization:** All three selected Phase 5 candidates generalized cleanly from validation to the untouched held-out test set, preserving or exceeding their Phase 4 baseline improvements without overfitting.
- **Synthetic Data & Deployment Readiness:** Training targets, road speeds, congestion indices, weather flags, and boarding counts are computer-generated (`v1.0`). Before real-world deployment in Bhopal, pipelines must be retrained and validated on verified BCLL GTFS schedules, authorized GPS telemetry, and measured passenger counts.

## 5. Saved Deliverables
- Comparison CSVs: `docs/ml/phase5/final_eta_test_comparison.csv`, `docs/ml/phase5/final_demand_test_comparison.csv`
- Plots: `docs/ml/phase5/test/{eta_test_actual_vs_predicted_and_residuals.png, eta_test_error_breakdowns.png, demand_test_actual_vs_predicted_and_residuals.png, demand_test_error_breakdowns.png}`
