# MOVIQ Phase 6, Step 5 — Final Held-Out Test Evaluation Report

> **Synthetic Data & Final Evaluation Notice:** Evaluated once on the exact saved Phase 4 held-out test splits (`eta_test=3,600`, `demand_test=2,698`) from `MOVIQ_Bhopal_Synthetic_Dataset` (`v1.0`). Zero hyperparameter tuning, zero feature reselection, and zero test-set calibration occurred. Existing Phase 4, Phase 5, and `artifacts/models/inference/` bundles remain unmodified.

## 1. ETA Experiment A (Strict Pre-trip) — Held-Out Test Results (`n = 3,600`)
- **Outcome:** HGB (`2.2806` min) outperforms RF (`2.3721` min) by `0.0915` min (`3.86%`). Recommend promoting HGB after explicit user approval.
| model_label | model_family | features | n_features | n_test | test_mae | test_rmse | test_r2 | test_median_ae | test_p95_ae | test_mean_signed_error | fit_time_s | single_row_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Selected Phase 5 RF | RandomForest | ohe + all_interactions | 31 | 3600 | 2.3721 | 3.9039 | 0.8919 | 1.4433 | 7.8918 | 0.0285 | 2.07 | 13.12 |
| Selected Phase 6 HGB | HGB | ohe + distance_x_traffic | 27 | 3600 | 2.2806 | 3.8652 | 0.894 | 1.3587 | 7.6055 | 0.4087 | 0.899 | 1.998 |

### ETA Test Subgroup Errors (Road Type, Peak Hours, Traffic Level)
| model | subgroup | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Selected RF | road_type=arterial | 1593 | 15.8394 | 15.8343 | 1.6475 | 2.5415 | 0.0051 | 4.7354 |
| Selected RF | road_type=collector | 1490 | 19.9445 | 19.9393 | 2.4425 | 3.8961 | 0.0052 | 7.6264 |
| Selected RF | road_type=local | 517 | 27.0626 | 26.8945 | 4.4023 | 6.5171 | 0.1681 | 14.7682 |
| Selected RF | is_peak_hour=0 | 1980 | 16.8215 | 16.7711 | 1.9019 | 2.9873 | 0.0504 | 5.5828 |
| Selected RF | is_peak_hour=1 | 1620 | 21.9964 | 21.9946 | 2.9469 | 4.7917 | 0.0018 | 9.7162 |
| Selected RF | traffic_level=Low | 903 | 14.7912 | 14.942 | 1.5403 | 2.1892 | -0.1508 | 4.3638 |
| Selected RF | traffic_level=Medium | 1690 | 18.2136 | 18.1136 | 2.1507 | 3.3773 | 0.1001 | 6.1877 |
| Selected RF | traffic_level=High | 1007 | 24.6309 | 24.5616 | 3.4896 | 5.5717 | 0.0693 | 11.9743 |
| Candidate HGB | road_type=arterial | 1593 | 15.8394 | 15.6739 | 1.5526 | 2.409 | 0.1654 | 4.6031 |
| Candidate HGB | road_type=collector | 1490 | 19.9445 | 19.5663 | 2.3603 | 3.8393 | 0.3782 | 7.0849 |
| Candidate HGB | road_type=local | 517 | 27.0626 | 25.8163 | 4.2944 | 6.6082 | 1.2463 | 14.8164 |
| Candidate HGB | is_peak_hour=0 | 1980 | 16.8215 | 16.5587 | 1.792 | 2.8809 | 0.2628 | 5.4327 |
| Candidate HGB | is_peak_hour=1 | 1620 | 21.9964 | 21.4094 | 2.8779 | 4.8017 | 0.587 | 9.8029 |
| Candidate HGB | traffic_level=Low | 903 | 14.7912 | 14.7619 | 1.4065 | 2.0137 | 0.0292 | 3.9756 |
| Candidate HGB | traffic_level=Medium | 1690 | 18.2136 | 17.8578 | 2.0897 | 3.3562 | 0.3558 | 6.1576 |
| Candidate HGB | traffic_level=High | 1007 | 24.6309 | 23.7931 | 3.385 | 5.5561 | 0.8378 | 12.0623 |

## 2. Passenger Demand Forecasting — Held-Out Test Results (`n = 2,698`)
- **Outcome:** HGB (`4.128` boardings/hr) outperforms RF (`4.2204`) by `0.0924` (`2.19%`). Recommend promoting HGB after explicit user approval.
| model_label | model_family | features | n_features | n_test | test_mae | test_rmse | test_r2 | test_median_ae | test_p95_ae | test_mean_signed_error | fit_time_s | single_row_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Selected Phase 5 RF | RandomForest | ohe + stop_id + area_label | 71 | 2698 | 4.2204 | 5.7714 | 0.8798 | 3.2695 | 11.3368 | 0.087 | 0.885 | 13.174 |
| Selected Phase 6 HGB | HGB | native_ordinal + stop_id + area_label | 13 | 2698 | 4.128 | 5.5935 | 0.8871 | 3.2202 | 10.9976 | 0.0849 | 0.847 | 6.04 |

### Demand Test Subgroup Errors (Special Event, Hour Regime, Weekend, Stop Group)
| model | subgroup | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Selected RF | special_event_flag=0 | 2579 | 24.7162 | 24.6306 | 3.9442 | 5.1372 | 0.0855 | 10.7283 |
| Selected RF | special_event_flag=1 | 119 | 48.0168 | 47.8981 | 10.2075 | 13.5362 | 0.1187 | 26.6444 |
| Selected RF | hour_regime=early_late | 736 | 10.9253 | 10.6451 | 2.9872 | 3.8716 | 0.2801 | 7.0923 |
| Selected RF | hour_regime=midday | 748 | 18.9893 | 19.277 | 3.6577 | 4.6539 | -0.2877 | 8.7305 |
| Selected RF | hour_regime=peak | 1214 | 38.8896 | 38.6889 | 5.3149 | 7.1829 | 0.2008 | 13.2341 |
| Selected RF | is_weekend=0 | 1900 | 28.3305 | 28.1835 | 4.3865 | 6.0328 | 0.147 | 11.7613 |
| Selected RF | is_weekend=1 | 798 | 19.5852 | 19.641 | 3.8252 | 5.0953 | -0.0558 | 10.3624 |
| Selected RF | stop_group=High-Volume Hub | 886 | 31.7562 | 31.5695 | 4.7687 | 6.3851 | 0.1867 | 12.5454 |
| Selected RF | stop_group=Mid-Volume Stop | 917 | 24.0338 | 23.8526 | 4.1949 | 5.8763 | 0.1812 | 11.0856 |
| Selected RF | stop_group=Outer/Low-Volume Stop | 895 | 21.5441 | 21.6524 | 3.7039 | 4.967 | -0.1082 | 9.9411 |
| Candidate HGB | special_event_flag=0 | 2579 | 24.7162 | 24.6405 | 3.9003 | 5.0717 | 0.0756 | 10.4473 |
| Candidate HGB | special_event_flag=1 | 119 | 48.0168 | 47.732 | 9.0638 | 12.3248 | 0.2848 | 22.5398 |
| Candidate HGB | hour_regime=early_late | 736 | 10.9253 | 10.7613 | 2.8813 | 3.6794 | 0.164 | 6.8951 |
| Candidate HGB | hour_regime=midday | 748 | 18.9893 | 19.2682 | 3.5661 | 4.5029 | -0.2789 | 8.4716 |
| Candidate HGB | hour_regime=peak | 1214 | 38.8896 | 38.6286 | 5.2301 | 6.988 | 0.2611 | 13.2535 |
| Candidate HGB | is_weekend=0 | 1900 | 28.3305 | 28.1997 | 4.3287 | 5.8991 | 0.1308 | 11.4653 |
| Candidate HGB | is_weekend=1 | 798 | 19.5852 | 19.6097 | 3.6503 | 4.788 | -0.0245 | 9.97 |
| Candidate HGB | stop_group=High-Volume Hub | 886 | 31.7562 | 31.7229 | 4.5814 | 6.1962 | 0.0333 | 12.2771 |
| Candidate HGB | stop_group=Mid-Volume Stop | 917 | 24.0338 | 23.7765 | 4.0998 | 5.6299 | 0.2573 | 10.8166 |
| Candidate HGB | stop_group=Outer/Low-Volume Stop | 895 | 21.5441 | 21.5849 | 3.7081 | 4.8821 | -0.0408 | 9.8062 |

## 3. Uncertainty Estimation — Held-Out Test Results (80% Intervals, Training-Calibrated Only)
- **Rule Compliance:** Quantile HGB models and 5-fold cross-fitted OOF conformal quantiles were calibrated strictly from `train` splits only and applied directly to `test` without recalibration.
| task | method | subgroup | count | coverage_80_pct | mean_width | pinball_q10 | pinball_q90 | point_mae |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETA Exp A | RF Tree Quantiles (p10-p90) | overall | 3600 | 71.86 | 6.0863 | 0.4894 | 0.6482 | 2.3721 |
| ETA Exp A | RF Tree Quantiles (p10-p90) | road_type=arterial | 1593 | 72.63 | 4.3483 | 0.3489 | 0.4394 | 1.6475 |
| ETA Exp A | RF Tree Quantiles (p10-p90) | road_type=collector | 1490 | 72.42 | 6.3274 | 0.5105 | 0.6638 | 2.4425 |
| ETA Exp A | RF Tree Quantiles (p10-p90) | road_type=local | 517 | 67.89 | 10.7463 | 0.8616 | 1.2463 | 4.4023 |
| ETA Exp A | HGB Quantile Regression (q10/q90) | overall | 3600 | 76.64 | 6.7252 | 0.4529 | 0.6152 | 2.2806 |
| ETA Exp A | HGB Quantile Regression (q10/q90) | road_type=arterial | 1593 | 77.4 | 4.7184 | 0.3353 | 0.4041 | 1.5526 |
| ETA Exp A | HGB Quantile Regression (q10/q90) | road_type=collector | 1490 | 76.44 | 7.0344 | 0.4675 | 0.637 | 2.3603 |
| ETA Exp A | HGB Quantile Regression (q10/q90) | road_type=local | 517 | 74.85 | 12.0177 | 0.7731 | 1.2029 | 4.2944 |
| ETA Exp A | 5-Fold OOF Conformal (by road_type) | overall | 3600 | 80.75 | 6.8117 | 0.5313 | 0.7517 | 2.2806 |
| ETA Exp A | 5-Fold OOF Conformal (by road_type) | road_type=arterial | 1593 | 82.3 | 4.9219 | 0.3746 | 0.4695 | 1.5526 |
| ETA Exp A | 5-Fold OOF Conformal (by road_type) | road_type=collector | 1490 | 80.07 | 6.9488 | 0.5422 | 0.7847 | 2.3603 |
| ETA Exp A | 5-Fold OOF Conformal (by road_type) | road_type=local | 517 | 77.95 | 12.2395 | 0.9825 | 1.5261 | 4.2944 |
| Demand | RF Tree Quantiles (p10-p90) | overall | 2698 | 35.14 | 5.3143 | 1.3504 | 1.4421 | 4.2204 |
| Demand | RF Tree Quantiles (p10-p90) | regime_event=early_late_ev0 | 700 | 32.86 | 3.4111 | 0.8809 | 0.9534 | 2.7992 |
| Demand | RF Tree Quantiles (p10-p90) | regime_event=early_late_ev1 | 36 | 27.78 | 7.7364 | 1.262 | 2.9354 | 6.6431 |
| Demand | RF Tree Quantiles (p10-p90) | regime_event=midday_ev0 | 722 | 34.07 | 4.274 | 1.2177 | 1.174 | 3.5276 |
| Demand | RF Tree Quantiles (p10-p90) | regime_event=midday_ev1 | 26 | 57.69 | 13.7864 | 2.4965 | 1.3538 | 7.2685 |
| Demand | RF Tree Quantiles (p10-p90) | regime_event=peak_ev0 | 1157 | 36.47 | 5.9555 | 1.5976 | 1.7296 | 4.8969 |
| Demand | RF Tree Quantiles (p10-p90) | regime_event=peak_ev1 | 57 | 43.86 | 23.4519 | 3.3107 | 4.0998 | 13.7992 |
| Demand | HGB Quantile Regression (q10/q90) | overall | 2698 | 73.61 | 12.0727 | 0.8889 | 0.9727 | 4.128 |
| Demand | HGB Quantile Regression (q10/q90) | regime_event=early_late_ev0 | 700 | 70.86 | 7.669 | 0.557 | 0.655 | 2.7435 |
| Demand | HGB Quantile Regression (q10/q90) | regime_event=early_late_ev1 | 36 | 50.0 | 10.6382 | 1.1775 | 1.5498 | 5.5624 |
| Demand | HGB Quantile Regression (q10/q90) | regime_event=midday_ev0 | 722 | 76.18 | 10.4099 | 0.7368 | 0.7703 | 3.4665 |
| Demand | HGB Quantile Regression (q10/q90) | regime_event=midday_ev1 | 26 | 65.38 | 20.6238 | 1.7339 | 1.2771 | 6.332 |
| Demand | HGB Quantile Regression (q10/q90) | regime_event=peak_ev0 | 1157 | 74.85 | 14.5353 | 1.0753 | 1.1537 | 4.8709 |
| Demand | HGB Quantile Regression (q10/q90) | regime_event=peak_ev1 | 57 | 68.42 | 34.232 | 2.5395 | 3.2604 | 12.5214 |
| Demand | 5-Fold Group OOF Conformal (by regime_event) | overall | 2698 | 78.72 | 13.0146 | 0.8742 | 0.969 | 4.128 |
| Demand | 5-Fold Group OOF Conformal (by regime_event) | regime_event=early_late_ev0 | 700 | 78.29 | 8.3752 | 0.5395 | 0.6407 | 2.7435 |
| Demand | 5-Fold Group OOF Conformal (by regime_event) | regime_event=early_late_ev1 | 36 | 55.56 | 11.7088 | 1.1027 | 1.5627 | 5.5624 |
| Demand | 5-Fold Group OOF Conformal (by regime_event) | regime_event=midday_ev0 | 722 | 79.22 | 10.8745 | 0.7434 | 0.7605 | 3.4665 |
| Demand | 5-Fold Group OOF Conformal (by regime_event) | regime_event=midday_ev1 | 26 | 76.92 | 20.634 | 1.3374 | 1.4798 | 6.332 |
| Demand | 5-Fold Group OOF Conformal (by regime_event) | regime_event=peak_ev0 | 1157 | 79.69 | 15.971 | 1.0534 | 1.1639 | 4.8709 |
| Demand | 5-Fold Group OOF Conformal (by regime_event) | regime_event=peak_ev1 | 57 | 73.68 | 34.4363 | 2.6457 | 3.0764 | 12.5214 |

## 4. Saved Deliverables
- CSVs: `docs/ml/phase6/{final_test_eta_comparison.csv, final_test_demand_comparison.csv, final_test_uncertainty_comparison.csv}`
- Plots (`docs/ml/phase6/plots/`): `final_test_eta_rf_vs_hgb.png`, `final_test_demand_rf_vs_hgb.png`, `final_test_uncertainty.png`
