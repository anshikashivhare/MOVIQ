# MOVIQ Phase 5 — Passenger Demand Validation Error Analysis Report

> **Synthetic Data Notice:** Computed strictly on the Phase 4 validation split (`n = 2,698`) without retraining or touching the held-out test set. Sign convention: `signed_error = actual - predicted` (`+` = underpredicted, `-` = overpredicted).

## 1. Overall Validation Error Summary
| n_rows | mae | rmse | r2 | mean_signed_error | median_abs_error | p90_abs_error | p95_abs_error | max_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2698.0 | 4.3168 | 5.7634 | 0.8759 | -0.1154 | 3.34 | 9.186 | 11.853 | 30.53 |

## 2. Peak vs. Off-Peak & Hour-Regime Errors
### By `is_peak_hour`
| is_peak_hour | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 1466.0 | 15.1132 | 15.1393 | 3.4684 | 4.5098 | -0.026 | 8.87 |
| 1.0 | 1232.0 | 38.6534 | 38.8752 | 5.3264 | 6.9671 | -0.2218 | 14.1215 |

### By `hour_regime`
| hour_regime | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| early_late | 702 | 10.7137 | 10.794 | 3.0148 | 3.9321 | -0.0803 | 7.65 |
| midday | 764 | 19.1558 | 19.1319 | 3.8852 | 4.9819 | 0.0239 | 9.677 |
| peak | 1232 | 38.6534 | 38.8752 | 5.3264 | 6.9671 | -0.2218 | 14.1215 |

## 3. Weekday vs. Weekend Errors
| is_weekend | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 1938.0 | 28.1832 | 28.3994 | 4.51 | 6.0042 | -0.2163 | 12.4435 |
| 1.0 | 760.0 | 19.9447 | 19.803 | 3.8243 | 5.0981 | 0.1417 | 10.147 |

## 4. Special Event Cases (`special_event_flag`)
| special_event_flag | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 2592.0 | 24.9942 | 25.1719 | 4.1241 | 5.3989 | -0.1777 | 11.1735 |
| 1.0 | 106.0 | 47.0943 | 45.6876 | 9.0299 | 11.5193 | 1.4067 | 21.5975 |

## 5. Stop-Wise Validation Errors (All 36 Stops, Sorted by MAE Descending)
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
| ST020 | 97 | 29.8969 | 29.4104 | 4.7589 | 6.3759 | 0.4865 | 14.866 | Board_Office |
| ST007 | 70 | 24.2143 | 22.9176 | 4.7412 | 6.3924 | 1.2967 | 12.962 | BHEL |
| ST008 | 72 | 27.6667 | 28.1588 | 4.7159 | 6.2015 | -0.4922 | 12.972 | AIIMS |
| ST018 | 88 | 31.4886 | 31.319 | 4.5631 | 6.2898 | 0.1697 | 13.1285 | Rani_Kamlapati |
| ST036 | 83 | 32.2892 | 32.3256 | 4.5292 | 5.8399 | -0.0364 | 11.369 | Board_Office |
| ST029 | 72 | 23.7222 | 23.9466 | 4.5236 | 5.8089 | -0.2244 | 11.9245 | Karond |
| ST006 | 73 | 20.1096 | 21.377 | 4.3466 | 6.1274 | -1.2675 | 14.512 | Lalghati |
| ST024 | 75 | 26.5333 | 26.6868 | 4.3457 | 5.8314 | -0.1535 | 11.08 | AIIMS |
| ST034 | 58 | 28.6724 | 27.4343 | 4.1219 | 5.5993 | 1.2381 | 11.2725 | Rani_Kamlapati |
| ST010 | 72 | 20.2778 | 21.4864 | 4.0714 | 5.2335 | -1.2086 | 11.097 | Bittan_Market |
| ST026 | 82 | 23.7927 | 23.9655 | 4.0588 | 4.9152 | -0.1728 | 9.0755 | Bittan_Market |
| ST003 | 80 | 27.8125 | 27.5749 | 4.0506 | 5.4264 | 0.2376 | 10.516 | New_Market |
| ST022 | 76 | 19.0658 | 21.187 | 4.0245 | 5.367 | -2.1212 | 10.7625 | Lalghati |
| ST001 | 92 | 29.6957 | 29.6601 | 3.9939 | 5.1266 | 0.0355 | 10.004 | MP_Nagar |
| ST009 | 74 | 22.7432 | 23.4054 | 3.8681 | 4.9522 | -0.6622 | 9.7285 | Kolar |
| ST025 | 63 | 23.9206 | 23.9374 | 3.831 | 5.2336 | -0.0167 | 10.65 | Kolar |
| ST031 | 78 | 21.9231 | 22.2959 | 3.8053 | 4.8774 | -0.3729 | 9.171 | Ayodhya_Bypass |
| ST030 | 82 | 18.7317 | 19.7445 | 3.6879 | 4.9763 | -1.0128 | 10.335 | Airport |
| ST016 | 81 | 20.7901 | 21.4555 | 3.6452 | 4.839 | -0.6653 | 9.65 | Mandideep_Junction |
| ST023 | 80 | 23.0 | 22.5098 | 3.6192 | 4.7346 | 0.4902 | 8.711 | BHEL |
| ST011 | 58 | 19.2069 | 20.2755 | 3.59 | 4.9415 | -1.0686 | 10.382 | TT_Nagar |
| ST027 | 63 | 22.0635 | 22.1047 | 3.4801 | 4.9781 | -0.0412 | 8.519 | TT_Nagar |
| ST028 | 79 | 21.0253 | 20.4063 | 3.4708 | 4.3927 | 0.6191 | 7.662 | Berasia_Road |
| ST012 | 77 | 20.6494 | 20.2461 | 3.3789 | 4.5576 | 0.4033 | 9.082 | Berasia_Road |
| ST015 | 79 | 22.0 | 21.5606 | 3.3645 | 4.2924 | 0.4394 | 8.41 | Ayodhya_Bypass |
| ST014 | 71 | 19.1972 | 18.9152 | 3.2239 | 4.1452 | 0.282 | 7.185 | Airport |

## 6. Highest-Error Validation Cases (Top 12)
| record_id | stop_id | area_label | hour | day_of_week | is_weekend | is_peak_hour | rain_flag | special_event_flag | passenger_boardings_in_hour | predicted | signed_error | abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DEM002361 | ST019 | New_Market | 7 | 3 | 0 | 1 | 0 | 1 | 112 | 81.47 | 30.53 | 30.53 |
| DEM006933 | ST021 | ISBT | 7 | 4 | 0 | 1 | 0 | 1 | 108 | 77.8 | 30.2 | 30.2 |
| DEM000191 | ST017 | MP_Nagar | 8 | 1 | 0 | 1 | 0 | 1 | 80 | 107.71 | -27.71 | 27.71 |
| DEM008357 | ST004 | Board_Office | 7 | 2 | 0 | 1 | 0 | 1 | 112 | 85.42 | 26.58 | 26.58 |
| DEM004735 | ST002 | Rani_Kamlapati | 17 | 2 | 0 | 1 | 0 | 0 | 68 | 44.81 | 23.19 | 23.19 |
| DEM012124 | ST033 | MP_Nagar | 17 | 1 | 0 | 1 | 0 | 1 | 131 | 107.87 | 23.13 | 23.13 |
| DEM003051 | ST020 | Board_Office | 5 | 1 | 0 | 0 | 1 | 1 | 43 | 21.14 | 21.86 | 21.86 |
| DEM013162 | ST003 | New_Market | 10 | 1 | 0 | 1 | 0 | 0 | 62 | 40.6 | 21.4 | 21.4 |
| DEM001262 | ST013 | Karond | 16 | 5 | 1 | 1 | 0 | 1 | 26 | 46.81 | -20.81 | 20.81 |
| DEM008835 | ST027 | TT_Nagar | 7 | 0 | 0 | 1 | 0 | 1 | 59 | 79.48 | -20.48 | 20.48 |
| DEM012881 | ST029 | Karond | 18 | 1 | 0 | 1 | 0 | 1 | 57 | 76.61 | -19.61 | 19.61 |
| DEM002346 | ST036 | Board_Office | 19 | 0 | 0 | 1 | 0 | 0 | 71 | 51.49 | 19.51 | 19.51 |

## 7. Visualizations
- `docs/ml/phase5/demand/demand_actual_vs_predicted_and_residuals.png`
- `docs/ml/phase5/demand/demand_error_by_hour_and_regime.png`
- `docs/ml/phase5/demand/demand_error_by_stop_and_event.png`
