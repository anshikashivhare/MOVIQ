# MOVIQ Phase 5 — ETA Validation Error Analysis Report

> **Synthetic Data Notice:** All metrics are computed strictly on the Phase 4 validation split (`n = 3,600`) without retraining or touching the held-out test set. Sign convention: `signed_error = actual - predicted` (`+` = model underpredicted, `-` = model overpredicted).

## 1. Overall Validation Error Summary
| experiment | n_rows | mae | rmse | r2 | mean_signed_error | median_abs_error | p90_abs_error | p95_abs_error | max_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Exp A: Strict Pre-trip | 3600 | 2.4389 | 3.8147 | 0.8961 | -0.0326 | 1.4948 | 5.8201 | 8.4646 | 32.2292 |
| Exp B: Telemetry-assisted | 3600 | 0.8535 | 1.0935 | 0.9915 | 0.048 | 0.7007 | 1.7645 | 2.1447 | 5.1521 |

## 2. Error Breakdown — Experiment A (Strict Pre-trip)
### By Route (`route_id`)
| route_id | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R01 | 597 | 19.0215 | 19.1659 | 2.3813 | 3.7003 | -0.1444 | 8.1416 |
| R02 | 598 | 19.1508 | 19.0484 | 2.3854 | 3.7606 | 0.1025 | 8.4476 |
| R03 | 606 | 19.183 | 19.323 | 2.3192 | 3.4761 | -0.14 | 7.118 |
| R04 | 581 | 19.5863 | 19.8088 | 2.5472 | 3.982 | -0.2224 | 9.0976 |
| R05 | 606 | 19.2701 | 19.1818 | 2.5263 | 4.0955 | 0.0883 | 8.6507 |
| R06 | 612 | 19.0523 | 18.941 | 2.4763 | 3.8467 | 0.1113 | 8.4205 |

### By Road Type (`road_type`)
| road_type | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arterial | 1618 | 16.4328 | 16.4748 | 1.8883 | 2.8963 | -0.042 | 6.0521 |
| collector | 1488 | 19.3484 | 19.3925 | 2.413 | 3.6906 | -0.0441 | 7.7456 |
| local | 494 | 27.8776 | 27.8449 | 4.32 | 6.1274 | 0.0327 | 12.7061 |

### By Peak vs. Off-Peak (`is_peak_hour`)
| is_peak_hour | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 2013.0 | 17.0503 | 17.0461 | 1.9225 | 2.9479 | 0.0042 | 5.8637 |
| 1.0 | 1587.0 | 21.9458 | 22.0251 | 3.0938 | 4.6891 | -0.0793 | 10.673 |

### By Traffic Level (`traffic_index_0_1`)
| traffic_level | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Low (<=0.35) | 904 | 14.8945 | 15.0187 | 1.5387 | 2.1305 | -0.1242 | 4.359 |
| Medium (0.35-0.65) | 1659 | 18.2989 | 18.3805 | 2.1462 | 3.31 | -0.0816 | 6.8897 |
| High (>0.65) | 1037 | 24.424 | 24.2984 | 3.6918 | 5.3882 | 0.1256 | 11.7425 |

## 3. Error Breakdown — Experiment B (Telemetry-assisted)
### By Route (`route_id`)
| route_id | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R01 | 597 | 19.0215 | 18.9123 | 0.8665 | 1.118 | 0.1092 | 2.1148 |
| R02 | 598 | 19.1508 | 19.0871 | 0.9024 | 1.1674 | 0.0637 | 2.3762 |
| R03 | 606 | 19.183 | 19.124 | 0.8605 | 1.0867 | 0.059 | 2.138 |
| R04 | 581 | 19.5863 | 19.629 | 0.8203 | 1.0505 | -0.0427 | 2.0478 |
| R05 | 606 | 19.2701 | 19.1987 | 0.8323 | 1.0763 | 0.0714 | 2.0603 |
| R06 | 612 | 19.0523 | 19.0272 | 0.8386 | 1.0577 | 0.0251 | 2.1262 |

### By Road Type (`road_type`)
| road_type | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arterial | 1618 | 16.4328 | 16.3821 | 0.8254 | 1.0521 | 0.0507 | 2.0638 |
| collector | 1488 | 19.3484 | 19.3293 | 0.8431 | 1.0757 | 0.0191 | 2.1323 |
| local | 494 | 27.8776 | 27.7515 | 0.977 | 1.2662 | 0.1262 | 2.4108 |

### By Peak vs. Off-Peak (`is_peak_hour`)
| is_peak_hour | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 2013.0 | 17.0503 | 17.0061 | 0.826 | 1.0533 | 0.0442 | 2.091 |
| 1.0 | 1587.0 | 21.9458 | 21.893 | 0.8884 | 1.1424 | 0.0528 | 2.2446 |

### By Traffic Level (`traffic_index_0_1`)
| traffic_level | count | mean_actual | mean_pred | mae | rmse | mean_signed_error | p95_abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Low (<=0.35) | 904 | 14.8945 | 14.8563 | 0.8169 | 1.0424 | 0.0382 | 2.0152 |
| Medium (0.35-0.65) | 1659 | 18.2989 | 18.255 | 0.8296 | 1.0572 | 0.0439 | 2.1056 |
| High (>0.65) | 1037 | 24.424 | 24.361 | 0.9236 | 1.1898 | 0.063 | 2.4416 |

## 4. Highest Validation Error Cases (Top 10)
### Experiment A (Strict Pre-trip)
| record_id | route_id | road_type | distance_to_next_stop_km | traffic_index_0_1 | rain_flag | is_peak_hour | estimated_vehicle_speed_kmph | actual_time_to_next_stop_minutes | predicted | signed_error | abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETA005245 | R05 | collector | 6.636 | 0.794 | 1 | 1 | 6.11 | 72.6 | 40.371 | 32.229 | 32.229 |
| ETA021260 | R05 | local | 5.48 | 0.526 | 1 | 0 | 5.56 | 61.99 | 32.074 | 29.916 | 29.916 |
| ETA010692 | R06 | local | 4.948 | 0.815 | 0 | 1 | 5.0 | 61.37 | 36.03 | 25.34 | 25.34 |
| ETA004810 | R06 | local | 4.534 | 0.697 | 0 | 1 | 5.28 | 56.1 | 35.563 | 20.537 | 20.537 |
| ETA022935 | R02 | collector | 7.908 | 0.921 | 1 | 1 | 10.4 | 48.49 | 68.939 | -20.449 | 20.449 |
| ETA002573 | R04 | collector | 7.506 | 0.92 | 0 | 1 | 6.81 | 67.91 | 47.683 | 20.227 | 20.227 |
| ETA007455 | R06 | collector | 7.872 | 0.953 | 0 | 1 | 12.83 | 38.82 | 58.531 | -19.711 | 19.711 |
| ETA004874 | R03 | collector | 6.18 | 0.655 | 0 | 1 | 7.36 | 51.24 | 32.112 | 19.128 | 19.128 |
| ETA019860 | R05 | arterial | 6.551 | 1.0 | 0 | 1 | 7.5 | 54.17 | 35.363 | 18.807 | 18.807 |
| ETA014500 | R02 | arterial | 7.736 | 0.92 | 0 | 1 | 7.43 | 66.64 | 48.03 | 18.61 | 18.61 |

### Experiment B (Telemetry-assisted)
| record_id | route_id | road_type | distance_to_next_stop_km | traffic_index_0_1 | rain_flag | is_peak_hour | estimated_vehicle_speed_kmph | actual_time_to_next_stop_minutes | predicted | signed_error | abs_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETA008266 | R05 | arterial | 7.942 | 0.184 | 0 | 0 | 24.02 | 27.52 | 22.368 | 5.152 | 5.152 |
| ETA011711 | R01 | arterial | 2.525 | 0.643 | 1 | 1 | 15.06 | 19.15 | 14.099 | 5.051 | 5.051 |
| ETA019885 | R05 | local | 7.666 | 0.815 | 1 | 1 | 6.77 | 75.0 | 70.073 | 4.927 | 4.927 |
| ETA018432 | R01 | local | 7.858 | 0.68 | 0 | 1 | 8.46 | 61.26 | 56.766 | 4.494 | 4.494 |
| ETA006738 | R02 | collector | 6.477 | 0.243 | 0 | 0 | 19.45 | 27.95 | 23.493 | 4.457 | 4.457 |
| ETA016328 | R01 | local | 3.846 | 0.439 | 0 | 0 | 11.8 | 26.39 | 21.974 | 4.416 | 4.416 |
| ETA020978 | R02 | local | 4.633 | 0.897 | 0 | 1 | 7.11 | 38.18 | 42.544 | -4.364 | 4.364 |
| ETA021786 | R04 | collector | 5.735 | 0.774 | 0 | 1 | 11.72 | 37.06 | 32.833 | 4.227 | 4.227 |
| ETA004777 | R05 | collector | 7.89 | 0.915 | 0 | 1 | 8.26 | 61.67 | 57.504 | 4.166 | 4.166 |
| ETA014500 | R02 | arterial | 7.736 | 0.92 | 0 | 1 | 7.43 | 66.64 | 62.72 | 3.92 | 3.92 |

## 5. Visualizations
- `docs/ml/phase5/eta/eta_actual_vs_predicted_and_residuals.png`
- `docs/ml/phase5/eta/eta_error_breakdowns.png`
