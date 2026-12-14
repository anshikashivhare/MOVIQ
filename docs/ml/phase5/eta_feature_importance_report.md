# MOVIQ Phase 5 — ETA Feature Importance Report

> **Synthetic Data Notice:** Computed strictly on the saved Phase 4 validation split (`n = 3,600`) using existing Random Forest artifacts (`artifacts/models/eta_exp_a_random_forest_regressor.joblib` and `eta_exp_b_random_forest_regressor.joblib`) on synthetic v1.0 data.

## 1. Experiment A (Strict Pre-trip) — Top 10 Features
| rank | feature | importance | importance_pct | cumulative_pct |
| --- | --- | --- | --- | --- |
| 1 | distance_to_next_stop_km | 0.640311 | 64.031 | 64.031 |
| 2 | traffic_index_0_1 | 0.161492 | 16.149 | 80.18 |
| 3 | road_type_local | 0.081743 | 8.174 | 88.355 |
| 4 | estimated_signal_delay_minutes | 0.020079 | 2.008 | 90.362 |
| 5 | road_type_arterial | 0.016479 | 1.648 | 92.01 |
| 6 | expected_dwell_minutes | 0.013592 | 1.359 | 93.37 |
| 7 | road_type_collector | 0.013138 | 1.314 | 94.683 |
| 8 | stop_density_per_km | 0.012452 | 1.245 | 95.929 |
| 9 | rain_flag | 0.011876 | 1.188 | 97.116 |
| 10 | hour_cos | 0.00423 | 0.423 | 97.539 |

### Full Encoded Ranking (Experiment A, 26 Features)
| rank | feature | importance | importance_pct | cumulative_pct |
| --- | --- | --- | --- | --- |
| 1 | distance_to_next_stop_km | 0.640311 | 64.031 | 64.031 |
| 2 | traffic_index_0_1 | 0.161492 | 16.149 | 80.18 |
| 3 | road_type_local | 0.081743 | 8.174 | 88.355 |
| 4 | estimated_signal_delay_minutes | 0.020079 | 2.008 | 90.362 |
| 5 | road_type_arterial | 0.016479 | 1.648 | 92.01 |
| 6 | expected_dwell_minutes | 0.013592 | 1.359 | 93.37 |
| 7 | road_type_collector | 0.013138 | 1.314 | 94.683 |
| 8 | stop_density_per_km | 0.012452 | 1.245 | 95.929 |
| 9 | rain_flag | 0.011876 | 1.188 | 97.116 |
| 10 | hour_cos | 0.00423 | 0.423 | 97.539 |
| 11 | hour_sin | 0.00407 | 0.407 | 97.946 |
| 12 | hour | 0.003645 | 0.365 | 98.311 |
| 13 | day_of_week_6 | 0.001429 | 0.143 | 98.454 |
| 14 | day_of_week_3 | 0.001391 | 0.139 | 98.593 |
| 15 | day_of_week_0 | 0.001369 | 0.137 | 98.73 |
| 16 | day_of_week_4 | 0.001358 | 0.136 | 98.865 |
| 17 | route_id_R06 | 0.001328 | 0.133 | 98.998 |
| 18 | route_id_R04 | 0.001294 | 0.129 | 99.128 |
| 19 | day_of_week_5 | 0.001292 | 0.129 | 99.257 |
| 20 | day_of_week_2 | 0.001213 | 0.121 | 99.378 |
| 21 | route_id_R05 | 0.001213 | 0.121 | 99.499 |
| 22 | day_of_week_1 | 0.001139 | 0.114 | 99.613 |
| 23 | route_id_R01 | 0.001092 | 0.109 | 99.723 |
| 24 | route_id_R03 | 0.001088 | 0.109 | 99.831 |
| 25 | route_id_R02 | 0.001046 | 0.105 | 99.936 |
| 26 | is_peak_hour | 0.000641 | 0.064 | 100.0 |

## 2. Experiment B (Telemetry-assisted, Not Strict Pre-trip) — Top 10 Features
| rank | feature | importance | importance_pct | cumulative_pct |
| --- | --- | --- | --- | --- |
| 1 | distance_to_next_stop_km | 0.626783 | 62.678 | 62.678 |
| 2 | estimated_vehicle_speed_kmph | 0.360991 | 36.099 | 98.777 |
| 3 | estimated_signal_delay_minutes | 0.006154 | 0.615 | 99.393 |
| 4 | expected_dwell_minutes | 0.001914 | 0.191 | 99.584 |
| 5 | stop_density_per_km | 0.001045 | 0.104 | 99.689 |
| 6 | traffic_index_0_1 | 0.000764 | 0.076 | 99.765 |
| 7 | hour_cos | 0.00035 | 0.035 | 99.8 |
| 8 | hour_sin | 0.000339 | 0.034 | 99.834 |
| 9 | hour | 0.000321 | 0.032 | 99.866 |
| 10 | route_id_R02 | 9.2e-05 | 0.009 | 99.875 |

### Full Encoded Ranking (Experiment B, 27 Features)
| rank | feature | importance | importance_pct | cumulative_pct |
| --- | --- | --- | --- | --- |
| 1 | distance_to_next_stop_km | 0.626783 | 62.678 | 62.678 |
| 2 | estimated_vehicle_speed_kmph | 0.360991 | 36.099 | 98.777 |
| 3 | estimated_signal_delay_minutes | 0.006154 | 0.615 | 99.393 |
| 4 | expected_dwell_minutes | 0.001914 | 0.191 | 99.584 |
| 5 | stop_density_per_km | 0.001045 | 0.104 | 99.689 |
| 6 | traffic_index_0_1 | 0.000764 | 0.076 | 99.765 |
| 7 | hour_cos | 0.00035 | 0.035 | 99.8 |
| 8 | hour_sin | 0.000339 | 0.034 | 99.834 |
| 9 | hour | 0.000321 | 0.032 | 99.866 |
| 10 | route_id_R02 | 9.2e-05 | 0.009 | 99.875 |
| 11 | route_id_R01 | 8.5e-05 | 0.009 | 99.884 |
| 12 | route_id_R05 | 8.4e-05 | 0.008 | 99.892 |
| 13 | route_id_R06 | 8.4e-05 | 0.008 | 99.901 |
| 14 | day_of_week_4 | 8.2e-05 | 0.008 | 99.909 |
| 15 | route_id_R03 | 8.1e-05 | 0.008 | 99.917 |
| 16 | day_of_week_2 | 8.1e-05 | 0.008 | 99.925 |
| 17 | route_id_R04 | 8.1e-05 | 0.008 | 99.933 |
| 18 | day_of_week_6 | 7.8e-05 | 0.008 | 99.941 |
| 19 | day_of_week_5 | 7.8e-05 | 0.008 | 99.949 |
| 20 | day_of_week_0 | 7.6e-05 | 0.008 | 99.956 |
| 21 | day_of_week_1 | 7.5e-05 | 0.008 | 99.964 |
| 22 | road_type_collector | 7.1e-05 | 0.007 | 99.971 |
| 23 | day_of_week_3 | 7.1e-05 | 0.007 | 99.978 |
| 24 | rain_flag | 6.3e-05 | 0.006 | 99.984 |
| 25 | is_peak_hour | 6.1e-05 | 0.006 | 99.991 |
| 26 | road_type_arterial | 5.3e-05 | 0.005 | 99.996 |
| 27 | road_type_local | 4.1e-05 | 0.004 | 100.0 |

## 3. Experiment A vs. Experiment B Comparison (Grouped by Source Feature)
| source_feature | importance_pct_exp_a_pct | importance_pct_exp_b_pct | delta_pct_b_minus_a |
| --- | --- | --- | --- |
| distance_to_next_stop_km | 64.031 | 62.678 | -1.353 |
| traffic_index_0_1 | 16.149 | 0.076 | -16.073 |
| road_type | 11.136 | 0.016 | -11.12 |
| estimated_signal_delay_minutes | 2.008 | 0.615 | -1.393 |
| expected_dwell_minutes | 1.359 | 0.191 | -1.168 |
| stop_density_per_km | 1.245 | 0.104 | -1.141 |
| rain_flag | 1.188 | 0.006 | -1.182 |
| day_of_week | 0.919 | 0.054 | -0.865 |
| route_id | 0.706 | 0.051 | -0.655 |
| hour_cos | 0.423 | 0.035 | -0.388 |
| hour_sin | 0.407 | 0.034 | -0.373 |
| hour | 0.364 | 0.032 | -0.332 |
| is_peak_hour | 0.064 | 0.006 | -0.058 |
| estimated_vehicle_speed_kmph | 0.0 | 36.099 | 36.099 |

## 4. Key Insights
- **Experiment A (Strict Pre-trip):** Predictions are driven primarily by `distance_to_next_stop_km`, `traffic_index_0_1`, and `road_type` (especially `road_type_arterial` / `road_type_local`), followed by signal/dwell delays and weather (`rain_flag`). Because vehicle speed is withheld, the tree splits heavily on congestion (`traffic_index_0_1`) and road hierarchy (`road_type`) as speed proxies.
- **Experiment B (Telemetry-assisted):** Including `estimated_vehicle_speed_kmph` collapses feature importance onto just two variables (`distance_to_next_stop_km` and `estimated_vehicle_speed_kmph`), which together account for the vast majority of variance—confirming that telemetry speed directly encodes the kinematic travel-time formula.

## 5. Visualization
- `docs/ml/phase5/eta/eta_feature_importance.png`
