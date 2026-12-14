# Passenger Demand Dataset Exploratory Data Analysis (EDA)

> **Synthetic Data Notice:** All findings below are derived from `data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/processed/passenger_demand_training.csv` (v1.0). All boarding counts, frequencies, and weather indicators are synthetic.

## 1. Dataset Overview & Data Quality
- **Rows:** `18,000`
- **Columns:** `13`
- **Target Variable:** `passenger_boardings_in_hour`
- **Missing Values (Total):** `0`
- **Exact Duplicate Rows:** `0`
- **Duplicate Rows (excluding `record_id`):** `4`
- **Duplicate Rows on Feature Keys Only (same features excl. `record_id` & target):** `38`
- **`stop_id` <-> `area_label` mismatches vs. `raw/stops.csv`:** `0`

## 2. Column-Wise Schema Summary
| column | dtype | non_null_count | null_count | null_pct | n_unique | sample_values |
| --- | --- | --- | --- | --- | --- | --- |
| record_id | object | 18000 | 0 | 0.0 | 18000 | DEM000001, DEM000002, DEM000003 |
| stop_id | object | 18000 | 0 | 0.0 | 36 | ST012, ST025, ST003 |
| area_label | object | 18000 | 0 | 0.0 | 16 | Berasia_Road, Kolar, New_Market |
| hour | int64 | 18000 | 0 | 0.0 | 18 | 22, 19, 8 |
| day_of_week | int64 | 18000 | 0 | 0.0 | 7 | 5, 4, 0 |
| is_weekend | int64 | 18000 | 0 | 0.0 | 2 | 1, 0 |
| is_peak_hour | int64 | 18000 | 0 | 0.0 | 2 | 0, 1 |
| rain_flag | int64 | 18000 | 0 | 0.0 | 2 | 0, 1 |
| special_event_flag | int64 | 18000 | 0 | 0.0 | 2 | 0, 1 |
| temperature_c | float64 | 18000 | 0 | 0.0 | 294 | 26.7, 19.8, 20.5 |
| scheduled_bus_frequency_per_hour | int64 | 18000 | 0 | 0.0 | 4 | 4, 2, 3 |
| passenger_boardings_in_hour | int64 | 18000 | 0 | 0.0 | 122 | 4, 38, 36 |
| data_origin | object | 18000 | 0 | 0.0 | 1 | synthetic |

## 3. Numerical Statistical Summary & Outliers
| column | count | mean | std | min | p01 | q25 | median | q75 | p99 | max | skewness | kurtosis | iqr | iqr_lower_fence | iqr_upper_fence | iqr_outlier_count | iqr_outlier_pct | z3_outlier_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hour | 18000 | 13.4852 | 5.1731 | 5.0 | 5.0 | 9.0 | 13.0 | 18.0 | 22.0 | 22.0 | 0.0019 | -1.2035 | 9.0 | -4.5 | 31.5 | 0 | 0.0 | 0 |
| day_of_week | 18000 | 3.0004 | 2.0084 | 0.0 | 0.0 | 1.0 | 3.0 | 5.0 | 6.0 | 6.0 | 0.0029 | -1.2604 | 4.0 | -5.0 | 11.0 | 0 | 0.0 | 0 |
| is_weekend | 18000 | 0.2865 | 0.4521 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 1.0 | 1.0 | 0.9445 | -1.108 | 1.0 | -1.5 | 2.5 | 0 | 0.0 | 0 |
| is_peak_hour | 18000 | 0.4475 | 0.4972 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 1.0 | 1.0 | 0.2112 | -1.9556 | 1.0 | -1.5 | 2.5 | 0 | 0.0 | 0 |
| rain_flag | 18000 | 0.1243 | 0.33 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 1.0 | 2.2772 | 3.1861 | 0.0 | 0.0 | 0.0 | 2238 | 12.433 | 0 |
| special_event_flag | 18000 | 0.0371 | 0.1889 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 1.0 | 4.9019 | 22.0314 | 0.0 | 0.0 | 0.0 | 667 | 3.706 | 667 |
| temperature_c | 18000 | 23.6656 | 4.61 | 8.1 | 13.3 | 20.4 | 23.6 | 26.8 | 34.5 | 41.0 | 0.0993 | -0.1269 | 6.4 | 10.8 | 36.4 | 68 | 0.378 | 35 |
| scheduled_bus_frequency_per_hour | 18000 | 3.7347 | 1.3315 | 2.0 | 2.0 | 3.0 | 4.0 | 4.0 | 6.0 | 6.0 | 0.4749 | -0.7548 | 1.0 | 1.5 | 5.5 | 3518 | 19.544 | 0 |
| passenger_boardings_in_hour | 18000 | 25.5728 | 16.416 | 1.0 | 4.0 | 13.0 | 21.0 | 35.0 | 71.0 | 149.0 | 1.2024 | 2.0578 | 22.0 | -20.0 | 68.0 | 224 | 1.244 | 141 |

## 4. Target Correlations (Pearson & Spearman)
| feature | pearson_r_with_target | spearman_rho_with_target |
| --- | --- | --- |
| passenger_boardings_in_hour | 1.0 | 1.0 |
| is_peak_hour | 0.7229 | 0.7682 |
| special_event_flag | 0.2749 | 0.1752 |
| is_weekend | -0.2428 | -0.1914 |
| day_of_week | -0.1928 | -0.1522 |
| hour | -0.0897 | -0.1072 |
| temperature_c | -0.067 | -0.0314 |
| rain_flag | 0.0646 | 0.0602 |
| scheduled_bus_frequency_per_hour | 0.0057 | 0.0037 |

## 5. Peak, Off-Peak, Weekday & Event Patterns
- **Peak vs. Off-Peak Mean Demand:** `38.7587` vs. `14.8928`
- **Weekday vs. Weekend Mean Demand:** `28.098` vs. `19.2839`
- **Special Event vs. Non-Event Mean Demand:** `48.5727` vs. `24.6877`
- **Rain vs. Dry Mean Demand:** `28.3883` vs. `25.173`
- **Peak hours (`is_peak_hour == 1`):** `[7, 8, 9, 10, 16, 17, 18, 19]` (overlap with off-peak: `[]`)

### Hourly Summary
| hour | rows | mean_demand | median_demand | std_demand | max_demand |
| --- | --- | --- | --- | --- | --- |
| 5.0 | 990.0 | 10.7384 | 10.0 | 4.364 | 43.0 |
| 6.0 | 1006.0 | 10.4533 | 10.0 | 4.1673 | 34.0 |
| 7.0 | 1010.0 | 39.6079 | 38.0 | 16.139 | 123.0 |
| 8.0 | 967.0 | 38.6236 | 37.0 | 14.4339 | 101.0 |
| 9.0 | 985.0 | 39.4812 | 38.0 | 15.2716 | 124.0 |
| 10.0 | 1077.0 | 38.0093 | 37.0 | 13.8098 | 117.0 |
| 11.0 | 999.0 | 18.952 | 18.0 | 6.2856 | 56.0 |
| 12.0 | 975.0 | 19.3549 | 18.0 | 6.9831 | 61.0 |
| 13.0 | 1007.0 | 19.2304 | 18.0 | 6.6614 | 56.0 |
| 14.0 | 998.0 | 19.1353 | 18.0 | 6.7523 | 64.0 |
| 15.0 | 1013.0 | 18.9092 | 18.0 | 6.5798 | 56.0 |
| 16.0 | 1025.0 | 39.3512 | 38.0 | 15.9486 | 149.0 |
| 17.0 | 957.0 | 38.1442 | 36.0 | 14.7718 | 131.0 |
| 18.0 | 1016.0 | 38.1102 | 36.0 | 14.5419 | 116.0 |
| 19.0 | 1018.0 | 38.7662 | 37.0 | 15.249 | 127.0 |
| 20.0 | 1020.0 | 10.648 | 10.0 | 4.1948 | 34.0 |
| 21.0 | 954.0 | 10.653 | 10.0 | 4.6477 | 40.0 |
| 22.0 | 983.0 | 10.6989 | 10.0 | 4.4193 | 40.0 |

### Day-of-Week Summary
| day_of_week | rows | mean_demand | median_demand | std_demand |
| --- | --- | --- | --- | --- |
| 0.0 | 2578.0 | 27.95 | 24.0 | 17.9316 |
| 1.0 | 2641.0 | 28.4301 | 25.0 | 17.7742 |
| 2.0 | 2495.0 | 27.988 | 23.0 | 18.0691 |
| 3.0 | 2551.0 | 28.1478 | 24.0 | 18.206 |
| 4.0 | 2578.0 | 27.9631 | 24.0 | 17.8994 |
| 5.0 | 2530.0 | 19.1573 | 18.0 | 8.7586 |
| 6.0 | 2627.0 | 19.4058 | 18.0 | 9.2011 |

## 6. Stop-Wise & Route-Wise Coverage Notes
- **Unique `stop_id` in demand dataset:** `36`
- **Stops mapped in `raw/route_stops.csv`:** `15` of `36` (`7,436` rows mapped; `10,564` rows belong to 21 stops absent from `route_stops.csv`, and 8 stops serve multiple routes).

### Top 10 Stops by Mean Demand
| stop_id | area_label | rows | mean_demand | median_demand | max_demand | mean_bus_freq |
| --- | --- | --- | --- | --- | --- | --- |
| ST017 | MP_Nagar | 453 | 33.3201 | 27.0 | 127 | 3.702 |
| ST004 | Board_Office | 489 | 33.2474 | 27.0 | 112 | 3.7894 |
| ST036 | Board_Office | 517 | 32.8104 | 28.0 | 113 | 3.8356 |
| ST033 | MP_Nagar | 528 | 32.6648 | 26.0 | 131 | 3.7879 |
| ST005 | ISBT | 490 | 32.4612 | 26.0 | 113 | 3.6694 |
| ST001 | MP_Nagar | 498 | 32.2309 | 27.0 | 127 | 3.7008 |
| ST020 | Board_Office | 537 | 31.8343 | 26.0 | 106 | 3.6797 |
| ST021 | ISBT | 517 | 31.1702 | 26.0 | 117 | 3.6886 |
| ST002 | Rani_Kamlapati | 520 | 30.4712 | 26.0 | 116 | 3.6481 |
| ST018 | Rani_Kamlapati | 527 | 29.8748 | 25.0 | 119 | 3.6907 |

### Route-Wise Summary (Subset of 15 Mapped Stops via `raw/route_stops.csv`)
| route_id | route_name | mapped_stop_count | joined_rows | mean_demand | median_demand | max_demand |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | MP Nagar - Lalghati synthetic corridor | 4 | 1965 | 28.9929 | 24.0 | 149 |
| R02 | ISBT - BHEL synthetic corridor | 4 | 1997 | 28.2359 | 23.0 | 123 |
| R03 | Kolar - MP Nagar synthetic corridor | 4 | 2015 | 26.4278 | 22.0 | 127 |
| R04 | Airport - New Market synthetic corridor | 4 | 1938 | 22.6672 | 19.0 | 149 |
| R05 | Karond - ISBT synthetic corridor | 4 | 1983 | 26.9244 | 22.0 | 113 |
| R06 | Mandideep - MP Nagar synthetic corridor | 4 | 1998 | 25.964 | 21.0 | 127 |

## 7. Duplicate Records (Excluding `record_id`)
| record_id | stop_id | area_label | hour | day_of_week | is_weekend | is_peak_hour | rain_flag | special_event_flag | temperature_c | scheduled_bus_frequency_per_hour | passenger_boardings_in_hour | data_origin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DEM006522 | ST008 | AIIMS | 15 | 5 | 1 | 0 | 0 | 0 | 26.9 | 6 | 21 | synthetic |
| DEM008285 | ST008 | AIIMS | 15 | 5 | 1 | 0 | 0 | 0 | 26.9 | 6 | 21 | synthetic |
| DEM014795 | ST019 | New_Market | 21 | 6 | 1 | 0 | 0 | 0 | 23.4 | 6 | 7 | synthetic |
| DEM015211 | ST019 | New_Market | 21 | 6 | 1 | 0 | 0 | 0 | 23.4 | 6 | 7 | synthetic |
| DEM007282 | ST020 | Board_Office | 11 | 5 | 1 | 0 | 0 | 0 | 28.6 | 2 | 25 | synthetic |
| DEM008097 | ST020 | Board_Office | 11 | 5 | 1 | 0 | 0 | 0 | 28.6 | 2 | 25 | synthetic |
| DEM005624 | ST026 | Bittan_Market | 19 | 3 | 0 | 1 | 0 | 0 | 18.6 | 4 | 32 | synthetic |
| DEM017950 | ST026 | Bittan_Market | 19 | 3 | 0 | 1 | 0 | 0 | 18.6 | 4 | 32 | synthetic |

## 8. Generated Visualizations
- `docs/ml/eda/demand/demand_target_distribution.png`
- `docs/ml/eda/demand/demand_correlation_heatmap.png`
- `docs/ml/eda/demand/demand_feature_distributions.png`
- `docs/ml/eda/demand/demand_outlier_boxplots.png`
- `docs/ml/eda/demand/demand_hourly_trends.png`
- `docs/ml/eda/demand/demand_weekday_trends.png`
- `docs/ml/eda/demand/demand_route_and_stop_comparison.png`
- `docs/ml/eda/demand/demand_feature_relationships.png`
