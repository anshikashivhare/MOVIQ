# MOVIQ Phase 5 — Passenger Demand Feature Importance Report

> **Synthetic Data Notice:** Computed strictly on the saved Phase 4 validation split (`n = 2,698`) using the existing `demand_random_forest_regressor.joblib` artifact on synthetic v1.0 data.

## 1. Top 10 Encoded Features (out of 55)
| rank | feature | importance | importance_pct | cumulative_pct |
| --- | --- | --- | --- | --- |
| 1 | is_peak_hour | 0.285185 | 28.518 | 28.518 |
| 2 | hour_regime_peak | 0.24203 | 24.203 | 52.721 |
| 3 | is_weekend | 0.13172 | 13.172 | 65.893 |
| 4 | special_event_flag | 0.087013 | 8.701 | 74.595 |
| 5 | temperature_c | 0.037299 | 3.73 | 78.325 |
| 6 | hour_cos | 0.019106 | 1.911 | 80.235 |
| 7 | hour_regime_midday | 0.015203 | 1.52 | 81.756 |
| 8 | scheduled_bus_frequency_per_hour | 0.010777 | 1.078 | 82.833 |
| 9 | hour_regime_early_late | 0.010577 | 1.058 | 83.891 |
| 10 | stop_id_ST017 | 0.010297 | 1.03 | 84.921 |

## 2. Grouped Source-Feature Importance
| rank | source_feature | importance | importance_pct |
| --- | --- | --- | --- |
| 1 | is_peak_hour | 0.285185 | 28.519 |
| 2 | hour_regime | 0.26781 | 26.781 |
| 3 | is_weekend | 0.13172 | 13.172 |
| 4 | stop_id | 0.126721 | 12.672 |
| 5 | special_event_flag | 0.087013 | 8.701 |
| 6 | temperature_c | 0.037299 | 3.73 |
| 7 | hour_cos | 0.019106 | 1.911 |
| 8 | day_of_week | 0.015567 | 1.557 |
| 9 | scheduled_bus_frequency_per_hour | 0.010777 | 1.078 |
| 10 | hour_sin | 0.006425 | 0.643 |
| 11 | hour | 0.006247 | 0.625 |
| 12 | rain_flag | 0.006128 | 0.613 |

## 3. Top 25 Encoded Features
| rank | feature | importance | importance_pct | cumulative_pct |
| --- | --- | --- | --- | --- |
| 1 | is_peak_hour | 0.285185 | 28.518 | 28.518 |
| 2 | hour_regime_peak | 0.24203 | 24.203 | 52.721 |
| 3 | is_weekend | 0.13172 | 13.172 | 65.893 |
| 4 | special_event_flag | 0.087013 | 8.701 | 74.595 |
| 5 | temperature_c | 0.037299 | 3.73 | 78.325 |
| 6 | hour_cos | 0.019106 | 1.911 | 80.235 |
| 7 | hour_regime_midday | 0.015203 | 1.52 | 81.756 |
| 8 | scheduled_bus_frequency_per_hour | 0.010777 | 1.078 | 82.833 |
| 9 | hour_regime_early_late | 0.010577 | 1.058 | 83.891 |
| 10 | stop_id_ST017 | 0.010297 | 1.03 | 84.921 |
| 11 | stop_id_ST001 | 0.009527 | 0.953 | 85.873 |
| 12 | stop_id_ST033 | 0.009353 | 0.935 | 86.809 |
| 13 | stop_id_ST004 | 0.008664 | 0.866 | 87.675 |
| 14 | stop_id_ST036 | 0.008468 | 0.847 | 88.522 |
| 15 | stop_id_ST020 | 0.008435 | 0.844 | 89.365 |
| 16 | stop_id_ST005 | 0.007906 | 0.791 | 90.156 |
| 17 | stop_id_ST021 | 0.007627 | 0.763 | 90.919 |
| 18 | stop_id_ST002 | 0.006468 | 0.647 | 91.565 |
| 19 | hour_sin | 0.006425 | 0.643 | 92.208 |
| 20 | stop_id_ST018 | 0.006365 | 0.636 | 92.844 |
| 21 | hour | 0.006247 | 0.625 | 93.469 |
| 22 | rain_flag | 0.006128 | 0.613 | 94.082 |
| 23 | stop_id_ST035 | 0.005828 | 0.583 | 94.665 |
| 24 | stop_id_ST019 | 0.005604 | 0.56 | 95.225 |
| 25 | stop_id_ST034 | 0.005579 | 0.558 | 95.783 |

## 4. Stop-Wise & Hour-Wise Error Overview
### Hour-Wise Validation Errors (`hour` 5–22)
| hour | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5.0 | 141.0 | 11.0142 | 11.0307 | 3.3095 | 4.3853 | -0.0166 | 7.13 |
| 6.0 | 137.0 | 10.2555 | 10.4936 | 3.2073 | 4.0862 | -0.2381 | 8.606 |
| 7.0 | 161.0 | 40.3602 | 39.9349 | 5.7088 | 7.8527 | 0.4254 | 16.71 |
| 8.0 | 176.0 | 38.6705 | 39.129 | 5.4323 | 7.1578 | -0.4586 | 14.1825 |
| 9.0 | 136.0 | 39.6397 | 39.5728 | 5.8581 | 7.5009 | 0.0669 | 15.0725 |
| 10.0 | 161.0 | 36.5217 | 37.5515 | 4.594 | 6.1612 | -1.0298 | 13.23 |
| 11.0 | 162.0 | 18.6605 | 18.7393 | 3.8769 | 4.9199 | -0.0788 | 8.778 |
| 12.0 | 142.0 | 19.838 | 19.6159 | 3.7143 | 4.6588 | 0.2221 | 8.7075 |
| 13.0 | 154.0 | 19.3182 | 19.2587 | 4.3071 | 5.3777 | 0.0594 | 10.002 |
| 14.0 | 145.0 | 19.469 | 19.0291 | 3.8518 | 4.9365 | 0.4399 | 9.392 |
| 15.0 | 161.0 | 18.6149 | 19.0713 | 3.6708 | 4.9667 | -0.4564 | 10.32 |
| 16.0 | 148.0 | 39.2635 | 39.284 | 5.4639 | 6.7276 | -0.0205 | 12.485 |
| 17.0 | 132.0 | 38.5682 | 38.9872 | 5.6373 | 7.3644 | -0.419 | 15.354 |
| 18.0 | 154.0 | 38.2403 | 38.2819 | 4.8345 | 6.2545 | -0.0417 | 11.8355 |
| 19.0 | 164.0 | 38.1402 | 38.3817 | 5.2029 | 6.6313 | -0.2415 | 13.781 |
| 20.0 | 151.0 | 10.6424 | 10.8006 | 2.8499 | 3.5688 | -0.1582 | 6.645 |
| 21.0 | 139.0 | 10.6547 | 10.5032 | 2.8673 | 4.0384 | 0.1515 | 8.284 |
| 22.0 | 134.0 | 11.0075 | 11.1463 | 2.8469 | 3.5251 | -0.1388 | 7.213 |

### Top 10 Highest-MAE Stops
| stop_id | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error | area_label |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ST005 | 70 | 32.4857 | 32.6644 | 5.833 | 7.5526 | -0.1787 | 15.8465 | ISBT |
| ST021 | 82 | 32.6951 | 32.624 | 5.6555 | 7.5981 | 0.0711 | 15.2205 | ISBT |
| ST017 | 68 | 34.2941 | 34.6503 | 5.3991 | 6.9489 | -0.3562 | 12.248 | MP_Nagar |
| ST033 | 78 | 36.4359 | 35.2969 | 5.2874 | 6.8966 | 1.1389 | 14.7975 | MP_Nagar |
| ST019 | 70 | 29.6429 | 29.4944 | 5.0413 | 7.1433 | 0.1484 | 13.674 | New_Market |
| ST004 | 79 | 32.7975 | 34.9991 | 5.0252 | 6.6617 | -2.2016 | 11.154 | Board_Office |
| ST032 | 68 | 21.6324 | 22.6546 | 4.9815 | 6.0708 | -1.0222 | 11.6955 | Mandideep_Junction |
| ST035 | 66 | 30.6212 | 30.2174 | 4.8113 | 6.0373 | 0.4038 | 10.085 | New_Market |
| ST013 | 69 | 23.8551 | 22.8421 | 4.7911 | 6.3872 | 1.013 | 12.046 | Karond |
| ST002 | 73 | 32.1096 | 31.4528 | 4.7736 | 6.2592 | 0.6568 | 12.184 | Rani_Kamlapati |

## 5. Key Insights
- Demand splits are overwhelmingly driven by temporal regime indicators (`is_peak_hour`, `hour_regime_early_late`, `hour`, `hour_sin`/`hour_cos`), weekday/weekend (`is_weekend`), and `special_event_flag`.
- Individual `stop_id` indicators divide importance across 36 one-hot columns, with major hubs (`ST001`, `ST004`, `ST005`, `ST017`, `ST033`, `ST036`) carrying higher individual importance than lower-volume outer stops.
- `scheduled_bus_frequency_per_hour` has minimal predictive contribution, consistent with EDA (`r = 0.0057`).

## 6. Visualization
- `docs/ml/phase5/demand/demand_feature_importance.png`
