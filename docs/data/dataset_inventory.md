# MOVIQ Dataset Inventory

Inventory and schema reference for the synthetic mobility datasets integrated into the **MOVIQ** (*AI-Powered Unified Multimodal Urban Mobility Platform*) repository for the **Bhopal, Madhya Pradesh, India** pilot.

---

## 1. Source & Provenance

- **Bundle Name:** MOVIQ Bhopal Synthetic Dataset (`v1.0`)
- **Source Archive:** `MOVIQ_Bhopal_Synthetic_Dataset_v1.zip` (`851 KB` compressed; `3,590,243` bytes across 10 extracted files)
- **Local Workspace Location:** `data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/`
- **Version Control Policy:** All dataset files (including CSVs, metadata CSVs, and archives) are excluded from Git tracking via `.gitignore` (`data/raw/synthetic/*`, `*.csv`, `*.zip`). Only directory placeholders (`.gitkeep`) and repository documentation are committed.
- **Data Integrity:** Extracted directly from the original archive without modifying any dataset values.

---

## 2. File Inventory, Sizes, Row Counts & Schemas

### Documentation & Metadata

| File Path (relative to `data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/`) | Size (bytes) | Data Rows | Columns | Column Names |
| --- | ---: | ---: | ---: | --- |
| `README.md` | 2,632 | — | — | Dataset overview, ML targets, caveats, and usage notes |
| `metadata/dataset_summary.csv` | 449 | 8 | 3 | `file`, `rows`, `description` |

### Raw Synthetic Transit & Telemetry Files (`raw/`)

| File Path | Size (bytes) | Data Rows | Columns | Column Names |
| --- | ---: | ---: | ---: | --- |
| `raw/routes.csv` | 464 | 6 | 5 | `route_id`, `route_name`, `mode`, `operator_label`, `is_synthetic` |
| `raw/stops.csv` | 3,044 | 36 | 7 | `stop_id`, `stop_name`, `area_label`, `latitude`, `longitude`, `accessibility_status`, `is_synthetic` |
| `raw/route_stops.csv` | 319 | 24 | 3 | `route_id`, `stop_id`, `stop_sequence` |
| `raw/schedules.csv` | 56,638 | 744 | 7 | `trip_id`, `route_id`, `direction`, `scheduled_start_time`, `service_day_type`, `headway_minutes`, `is_synthetic` |
| `raw/simulated_gps_observations.csv` | 173,706 | 1,728 | 9 | `vehicle_id`, `trip_id`, `route_id`, `timestamp`, `latitude`, `longitude`, `speed_kmph`, `heading_degrees`, `data_origin` |
| `raw/synthetic_disruptions.csv` | 475 | 4 | 9 | `disruption_id`, `route_id`, `disruption_type`, `severity`, `start_time`, `end_time`, `delay_minutes`, `area_label`, `data_origin` |

### Preprocessed ML Training Files (`processed/`)

| File Path | Size (bytes) | Data Rows | Columns | Column Names |
| --- | ---: | ---: | ---: | --- |
| `processed/eta_training.csv` | 2,288,889 | 24,000 | 18 | `record_id`, `route_id`, `distance_to_next_stop_km`, `hour`, `minute`, `day_of_week`, `is_weekend`, `is_peak_hour`, `traffic_index_0_1`, `rain_flag`, `road_type`, `estimated_vehicle_speed_kmph`, `stop_density_per_km`, `expected_dwell_minutes`, `estimated_signal_delay_minutes`, `observation_date`, `actual_time_to_next_stop_minutes`, `data_origin` |
| `processed/passenger_demand_training.csv` | 1,063,627 | 18,000 | 13 | `record_id`, `stop_id`, `area_label`, `hour`, `day_of_week`, `is_weekend`, `is_peak_hour`, `rain_flag`, `special_event_flag`, `temperature_c`, `scheduled_bus_frequency_per_hour`, `passenger_boardings_in_hour`, `data_origin` |

---

## 3. Machine Learning Target Variables

### 3.1 ETA Prediction (`processed/eta_training.csv`)
- **Task:** Regression
- **Target Variable:** `actual_time_to_next_stop_minutes`
- **Suggested Features:** `route_id`, `distance_to_next_stop_km`, `hour`, `minute`, `day_of_week`, `is_weekend`, `is_peak_hour`, `traffic_index_0_1`, `rain_flag`, `road_type`, `estimated_vehicle_speed_kmph`, `stop_density_per_km`, `expected_dwell_minutes`, `estimated_signal_delay_minutes`
- **Non-Feature / Identifier Columns to Drop:** `record_id`, `observation_date`, `data_origin`
- **Encoding & Evaluation Notes:** One-hot encode categorical columns (`route_id`, `road_type`) and compare against a simple baseline.

### 3.2 Passenger Demand Forecasting (`processed/passenger_demand_training.csv`)
- **Task:** Regression (hourly passenger boarding counts)
- **Target Variable:** `passenger_boardings_in_hour`
- **Suggested Features:** `stop_id`, `area_label`, `hour`, `day_of_week`, `is_weekend`, `is_peak_hour`, `rain_flag`, `special_event_flag`, `temperature_c`, `scheduled_bus_frequency_per_hour`
- **Non-Feature / Identifier Columns to Drop:** `record_id`, `data_origin`
- **Evaluation Metrics:** Mean Absolute Error (`MAE`) and Root Mean Squared Error (`RMSE`).

---

## 4. Synthetic-Data Limitations

1. **Non-Official Data:** All records are computer-generated for academic prototyping. They do **not** represent official Bhopal City Link Limited (BCLL) schedules, verified bus routes, real GPS telemetry, or measured passenger counts.
2. **Approximate Geography:** Area labels and coordinates approximate selected Bhopal locations solely for geographic demonstration.
3. **Simulated Signals & Attributes:**
   - `traffic_index_0_1` is a synthetic congestion score (`0` = low, `1` = high).
   - GPS timestamps, coordinates, speeds, and headings are simulated rather than recorded from live vehicles.
   - `accessibility_status` values in `stops.csv` are placeholders, not verified accessibility audits.
   - Both target variables (`actual_time_to_next_stop_minutes` and `passenger_boardings_in_hour`) are synthetic labels.
4. **Reporting Discipline:** Metrics computed from these files must be explicitly reported as synthetic-data experiments and must not be claimed as validated real-world Bhopal operational performance.
