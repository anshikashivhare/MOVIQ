# ETA Dataset Exploratory Data Analysis (EDA)

> **Synthetic Data Notice:** All findings below are derived from `data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/processed/eta_training.csv` (v1.0). All schedules, speeds, traffic indices, and travel times are synthetic.

## 1. Dataset Overview & Data Quality
- **Rows:** `24,000`
- **Columns:** `18`
- **Target Variable:** `actual_time_to_next_stop_minutes`
- **Missing Values (Total):** `0`
- **Exact Duplicate Rows:** `0`
- **Duplicate Rows (excluding `record_id`):** `0`
- **Observation Date Range:** `2025-01-01` to `2025-12-31` (`365` unique dates)

## 2. Column-Wise Schema Summary
| column | dtype | non_null_count | null_count | null_pct | n_unique | sample_values |
| --- | --- | --- | --- | --- | --- | --- |
| record_id | object | 24000 | 0 | 0.0 | 24000 | ETA000001, ETA000002, ETA000003 |
| route_id | object | 24000 | 0 | 0.0 | 6 | R06, R04, R05 |
| distance_to_next_stop_km | float64 | 24000 | 0 | 0.0 | 7490 | 4.523, 3.652, 5.778 |
| hour | int64 | 24000 | 0 | 0.0 | 18 | 10, 21, 22 |
| minute | int64 | 24000 | 0 | 0.0 | 60 | 26, 9, 15 |
| day_of_week | int64 | 24000 | 0 | 0.0 | 7 | 4, 3, 5 |
| is_weekend | int64 | 24000 | 0 | 0.0 | 2 | 0, 1 |
| is_peak_hour | int64 | 24000 | 0 | 0.0 | 2 | 1, 0 |
| traffic_index_0_1 | float64 | 24000 | 0 | 0.0 | 951 | 0.707, 0.363, 0.221 |
| rain_flag | int64 | 24000 | 0 | 0.0 | 2 | 0, 1 |
| road_type | object | 24000 | 0 | 0.0 | 3 | arterial, collector, local |
| estimated_vehicle_speed_kmph | float64 | 24000 | 0 | 0.0 | 2407 | 16.64, 13.67, 25.41 |
| stop_density_per_km | float64 | 24000 | 0 | 0.0 | 401 | 2.35, 3.3, 1.21 |
| expected_dwell_minutes | float64 | 24000 | 0 | 0.0 | 282 | 0.33, 0.14, 1.05 |
| estimated_signal_delay_minutes | float64 | 24000 | 0 | 0.0 | 554 | 0.81, 0.34, 1.13 |
| observation_date | object | 24000 | 0 | 0.0 | 365 | 2025-11-25, 2025-09-12, 2025-01-08 |
| actual_time_to_next_stop_minutes | float64 | 24000 | 0 | 0.0 | 4712 | 17.54, 16.9, 14.79 |
| data_origin | object | 24000 | 0 | 0.0 | 1 | synthetic |

## 3. Numerical Statistical Summary & Outliers
| column | count | mean | std | min | p01 | q25 | median | q75 | p99 | max | skewness | kurtosis | iqr | iqr_lower_fence | iqr_upper_fence | iqr_outlier_count | iqr_outlier_pct | z3_outlier_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| distance_to_next_stop_km | 24000 | 4.0611 | 2.2671 | 0.15 | 0.228 | 2.082 | 4.0345 | 6.0265 | 7.927 | 8.0 | 0.015 | -1.207 | 3.9445 | -3.8347 | 11.9432 | 0 | 0.0 | 0 |
| hour | 24000 | 13.4523 | 5.1872 | 5.0 | 5.0 | 9.0 | 13.0 | 18.0 | 22.0 | 22.0 | 0.0168 | -1.211 | 9.0 | -4.5 | 31.5 | 0 | 0.0 | 0 |
| minute | 24000 | 29.5216 | 17.2767 | 0.0 | 0.0 | 15.0 | 30.0 | 44.0 | 59.0 | 59.0 | -0.0045 | -1.1967 | 29.0 | -28.5 | 87.5 | 0 | 0.0 | 0 |
| day_of_week | 24000 | 2.9994 | 2.0039 | 0.0 | 0.0 | 1.0 | 3.0 | 5.0 | 6.0 | 6.0 | -0.0038 | -1.2602 | 4.0 | -5.0 | 11.0 | 0 | 0.0 | 0 |
| is_weekend | 24000 | 0.2872 | 0.4524 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 1.0 | 1.0 | 0.9409 | -1.1148 | 1.0 | -1.5 | 2.5 | 0 | 0.0 | 0 |
| is_peak_hour | 24000 | 0.4477 | 0.4973 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 1.0 | 1.0 | 0.2105 | -1.9559 | 1.0 | -1.5 | 2.5 | 0 | 0.0 | 0 |
| traffic_index_0_1 | 24000 | 0.5149 | 0.2222 | 0.05 | 0.05 | 0.351 | 0.51 | 0.676 | 1.0 | 1.0 | 0.068 | -0.6372 | 0.325 | -0.1365 | 1.1635 | 0 | 0.0 | 0 |
| rain_flag | 24000 | 0.1182 | 0.3228 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 1.0 | 2.3659 | 3.5976 | 0.0 | 0.0 | 0.0 | 2836 | 11.817 | 0 |
| estimated_vehicle_speed_kmph | 24000 | 16.2487 | 4.9732 | 5.0 | 5.9798 | 12.62 | 16.06 | 19.67 | 28.11 | 34.1 | 0.2043 | -0.35 | 7.05 | 2.045 | 30.245 | 49 | 0.204 | 18 |
| stop_density_per_km | 24000 | 2.5074 | 1.1509 | 0.5 | 0.54 | 1.51 | 2.52 | 3.5 | 4.46 | 4.5 | -0.0139 | -1.1921 | 1.99 | -1.475 | 6.485 | 0 | 0.0 | 0 |
| expected_dwell_minutes | 24000 | 0.6972 | 0.4903 | 0.1 | 0.1 | 0.33 | 0.59 | 0.94 | 2.3 | 3.0 | 1.33 | 2.1704 | 0.61 | -0.585 | 1.855 | 770 | 3.208 | 341 |
| estimated_signal_delay_minutes | 24000 | 1.2266 | 0.9363 | 0.0 | 0.07 | 0.54 | 0.99 | 1.66 | 4.4101 | 6.0 | 1.5047 | 2.9631 | 1.12 | -1.14 | 3.34 | 881 | 3.671 | 386 |
| actual_time_to_next_stop_minutes | 24000 | 19.1945 | 11.8347 | 1.0 | 2.4399 | 10.19 | 17.44 | 25.4625 | 57.4302 | 75.0 | 1.1521 | 1.9976 | 15.2725 | -12.7187 | 48.3712 | 604 | 2.517 | 307 |

## 4. Target Correlations (Pearson & Spearman)
| feature | pearson_r_with_target | spearman_rho_with_target |
| --- | --- | --- |
| actual_time_to_next_stop_minutes | 1.0 | 1.0 |
| distance_to_next_stop_km | 0.7867 | 0.869 |
| estimated_vehicle_speed_kmph | -0.4874 | -0.4228 |
| traffic_index_0_1 | 0.3315 | 0.2857 |
| is_peak_hour | 0.2145 | 0.187 |
| estimated_signal_delay_minutes | 0.1489 | 0.1344 |
| rain_flag | 0.0988 | 0.0827 |
| is_weekend | -0.0502 | -0.0475 |
| expected_dwell_minutes | 0.0366 | 0.0396 |
| day_of_week | -0.0351 | -0.0328 |
| hour | -0.0162 | -0.0147 |
| stop_density_per_km | 0.0159 | 0.0197 |
| minute | -0.0034 | -0.0002 |

## 5. Route-Wise & Road-Type Summaries
### Route-Wise Summary
| route_id | rows | mean_eta | std_eta | mean_distance_km | mean_speed_kmph | mean_traffic |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | 3983 | 19.2015 | 11.7976 | 4.0758 | 16.324 | 0.508 |
| R02 | 3985 | 19.019 | 11.67 | 4.0087 | 16.2306 | 0.5171 |
| R03 | 4035 | 19.2371 | 11.6276 | 4.0803 | 16.1776 | 0.5162 |
| R04 | 3874 | 19.4477 | 11.9522 | 4.0981 | 16.1615 | 0.5155 |
| R05 | 4036 | 19.0715 | 12.1093 | 4.0328 | 16.2889 | 0.5157 |
| R06 | 4087 | 19.1984 | 11.8492 | 4.0717 | 16.306 | 0.5167 |

### Road-Type Summary
| road_type | rows | mean_eta | mean_speed_kmph | mean_traffic | mean_signal_delay |
| --- | --- | --- | --- | --- | --- |
| arterial | 10770 | 16.1649 | 19.0779 | 0.5146 | 1.2229 |
| collector | 9679 | 19.8525 | 15.0551 | 0.5138 | 1.2239 |
| local | 3551 | 26.5896 | 10.9213 | 0.5187 | 1.2452 |

## 6. Leakage & Synthetic Pattern Diagnostics
- **Kinematic term `(distance / speed) * 60` Pearson r with target:** `0.991961`
- **Composite formula `(distance / speed) * 60 + expected_dwell + estimated_signal_delay` vs. target:**
  - Pearson `r`: `0.995878`
  - `R^2`: `0.989638`
  - `MAE`: `0.8852` min | `RMSE`: `1.2047` min
  - Residual (`actual - composite`): mean `0.5344`, std `1.0797`, range `[-24.866, 5.1943]`
- **`observation_date` vs. `day_of_week` consistency:** `14.47%`
- **`is_weekend` vs. `day_of_week >= 5` consistency:** `100.0%`
- **Peak hours (`is_peak_hour == 1`):** `[7, 8, 9, 10, 16, 17, 18, 19]` (overlap with off-peak: `[]`)
- **`estimated_vehicle_speed_kmph` vs. `traffic_index_0_1` Pearson `r`:** `-0.659`
- **Mean `traffic_index_0_1` (peak vs. off-peak):** `0.6781` vs. `0.3826`

## 7. Generated Visualizations
- `docs/ml/eda/eta/eta_target_distribution.png`
- `docs/ml/eda/eta/eta_correlation_heatmap.png`
- `docs/ml/eda/eta/eta_feature_distributions.png`
- `docs/ml/eda/eta/eta_outlier_boxplots.png`
- `docs/ml/eda/eta/eta_route_comparison.png`
- `docs/ml/eda/eta/eta_relationships_and_formula.png`
