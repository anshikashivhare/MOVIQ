# MOVIQ Machine Learning Module Documentation (Phases 1–6)

> **Synthetic Data & Deployment Notice:** All models, metrics, conformal calibration quantiles, and benchmarks in this repository were trained and evaluated exclusively on the synthetic prototype dataset ([MOVIQ_Bhopal_Synthetic_Dataset v1.0](../../data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/README.md)) generated for **Bhopal, Madhya Pradesh, India**. These metrics must **not** be reported or deployed as validated real-world operational accuracy without training and re-validating on empirical Bhopal transit telemetry and boarding logs.

---

## 1. Completed ML Lifecycle Summary (Phases 1–6)

| Phase | Scope & Deliverables | Commit / Status | Primary Artifacts & Docs |
| --- | --- | --- | --- |
| **Phase 1** | Monorepo architecture initialization (`backend/app/ml/`, `docs/ml/`, `data/`) | `ca9f496` (pushed) | [backend/README.md](../../backend/README.md) |
| **Phase 2** | Synthetic Bhopal dataset extraction (`eta_training.csv`: 24,000 rows; `passenger_demand_training.csv`: 18,000 rows) & provenance audit | Verified (`git`-ignored) | [dataset_inventory.md](../data/dataset_inventory.md) |
| **Phase 3** | Exploratory Data Analysis (EDA), leakage checks, duplicate & split recommendations | `89de686` (pushed) | [eda/README.md](eda/README.md), [eta_eda_report.md](eda/eta_eda_report.md), [demand_eda_report.md](eda/demand_eda_report.md) |
| **Phase 4** | Leakage-free preprocessing, stratified/group-aware 70/15/15 splits (`random_state=42`), deterministic physics/group-mean & Linear/RF baselines | `89de686` (pushed) | [phase4_baseline_report.md](phase4_baseline_report.md) |
| **Phase 5** | Feature importance, residual error analysis, validation-only hyperparameter tuning, and held-out test evaluation (RF candidates) | `d6127c9` (pushed) | [phase5/phase5_analysis_summary.md](phase5/phase5_analysis_summary.md), [phase5/tuning_results.md](phase5/tuning_results.md), [phase5/final_test_evaluation.md](phase5/final_test_evaluation.md) |
| **Phase 6** | Clean inference exports, pure-Python prediction wrappers, HGB benchmarking, held-out HGB vs. RF test evaluation, HGB promotion with RF fallback, and OOF conformal calibration | Local working tree (uncommitted) | [phase6/benchmarking_report.md](phase6/benchmarking_report.md), [phase6/final_test_evaluation.md](phase6/final_test_evaluation.md) |

---

## 2. Inference Model Registry & Primary/Fallback Selection

Exported runtime bundles live under `artifacts/models/inference/` (excluded from Git via `.gitignore`) and are loaded by [model_loader.py](../../backend/app/ml/prediction/model_loader.py) with schema validation (`feature_schema_version == "1.0.0"`), feature-count checks, and zero dependency on `__main__` pickle classes (`RfConfig`).

| Predictor Function | `model_version` | Registry Key (`model_loader.py`) | Bundle File | Estimator & Hyperparameters | Features | Role |
| --- | --- | --- | --- | --- | ---: | --- |
| `predict_pre_trip()` | `"hgb"` *(default)* | `eta_pre_trip_hgb` | `eta_exp_a_hgb.joblib` | `HistGradientBoostingRegressor` (`loss='absolute_error'`, `lr=0.05`, `max_iter=200`, `max_leaf_nodes=31`, `min_samples_leaf=20`, `random_state=42`) | 27 | **Primary** (Strict Pre-trip) |
| `predict_pre_trip()` | `"rf"` *(fallback)* | `eta_pre_trip` | `eta_exp_a_strict_pre_trip.joblib` | `RandomForestRegressor` (`n_estimators=200`, `max_depth=16`, `min_samples_split=5`, `min_samples_leaf=4`, `max_features=0.7`, `random_state=42`) | 31 | Fallback (Strict Pre-trip) |
| `predict_telemetry_assisted()` | — | `eta_telemetry_assisted` | `eta_exp_b_telemetry_assisted.joblib` | `RandomForestRegressor` (`n_estimators=300`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=2`, `max_features=0.9`, `random_state=42`) | 27 | Experiment B (Telemetry-assisted; **not** strict pre-trip) |
| `predict_demand()` | `"hgb"` *(default)* | `demand_hgb` | `demand_hgb.joblib` | `HistGradientBoostingRegressor` (`loss='squared_error'`, `lr=0.03`, `max_iter=300`, `max_leaf_nodes=31`, `min_samples_leaf=20`, `l2_regularization=0.1`, `categorical_features=[9,10,11,12]`, `random_state=42`) | 13 | **Primary** (Passenger Demand) |
| `predict_demand()` | `"rf"` *(fallback)* | `demand` | `demand_stop_area.joblib` | `RandomForestRegressor` (`n_estimators=200`, `max_depth=14`, `min_samples_split=5`, `min_samples_leaf=4`, `max_features=1.0`, `random_state=42`) | 71 | Fallback (Passenger Demand) |

- **Experiment A vs. Experiment B Separation:** Strict pre-trip (`predict_pre_trip`) strictly **rejects** `estimated_vehicle_speed_kmph` (`PredictionInputError`), whereas telemetry-assisted (`predict_telemetry_assisted`) **requires** `estimated_vehicle_speed_kmph > 0`.
- **Legacy Benchmark Preservation:** Original Phase 4 (`artifacts/models/*.joblib`), Phase 5 (`artifacts/models/phase5/*.joblib`), Phase 6 Step 4 benchmark (`artifacts/models/phase6_bench/*.joblib`), and RF inference bundles are never overwritten during HGB promotion.

---

## 3. Input Schema, Feature Engineering & Preprocessing

All input validation is enforced strictly without silent clipping in [\_validation.py](../../backend/app/ml/prediction/_validation.py).

### A. ETA Prediction (`backend/app/ml/features/eta_features.py`)

**Required Raw Inputs (`predict_pre_trip`, 11 fields):**
- Categoricals (`non-empty str` / `int`): `route_id` (`str`), `road_type` (`str`, trained on `arterial`, `collector`, `local`), `day_of_week` (`int` in `0..6`, cast to `str` before encoding).
- Numerics: `distance_to_next_stop_km` (`>= 0`), `hour` (`int` in `5..22`), `is_peak_hour` (`0|1`), `traffic_index_0_1` (`0.0..1.0`), `rain_flag` (`0|1`), `stop_density_per_km` (`>= 0`), `expected_dwell_minutes` (`>= 0`), `estimated_signal_delay_minutes` (`>= 0`).
- Experiment B adds `estimated_vehicle_speed_kmph` (`> 0`).
- **Excluded Base/Redundant Columns:** `record_id`, `data_origin`, `observation_date`, `is_weekend`, `minute`.

**Engineered Features & Preprocessing (`ColumnTransformer`, fitted strictly on `eta_train n=16,800`):**
1. Cyclical time features: `hour_sin = sin(2*pi*hour/24)`, `hour_cos = cos(2*pi*hour/24)`.
2. Interaction features (read dynamically from `bundle["feature_spec"]`):
   - **HGB Primary (27 transformed features):** Adds only `distance_x_traffic = distance_to_next_stop_km * traffic_index_0_1`. Encoded via `StandardScaler` (`11` numeric cols) + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` (`route_id`, `road_type`, `day_of_week`).
   - **RF Fallback (31 transformed features):** Adds `distance_x_traffic`, `distance_x_arterial`, `distance_x_collector`, `distance_x_local`, and `peak_x_traffic` (`15` numeric cols + same OHE categoricals).
   - **Experiment B Telemetry RF (27 transformed features):** `10` strict numeric cols + `estimated_vehicle_speed_kmph` + OHE categoricals (no interaction terms).

### B. Passenger Demand Forecasting (`backend/app/ml/features/demand_features.py`)

**Required Raw Inputs (`predict_demand`, 10 fields):**
- Categoricals: `stop_id` (`str`), `area_label` (`str`), `day_of_week` (`int` in `0..6`, cast to `str`).
- Numerics: `hour` (`int` in `5..22`), `is_weekend` (`0|1`), `is_peak_hour` (`0|1`), `rain_flag` (`0|1`), `special_event_flag` (`0|1`), `temperature_c` (finite real number), `scheduled_bus_frequency_per_hour` (`int` in `0..1000`).
- **Excluded Columns:** `record_id`, `data_origin`, and `route_id` (excluded because `raw/route_stops.csv` covers only a subset of stops).

**Engineered Features & Preprocessing (`ColumnTransformer`, fitted strictly on `demand_train n=12,600`):**
1. Cyclical time + regime: `hour_sin`, `hour_cos`, and `hour_regime` (`"peak"` for hours `7..10, 16..19`; `"midday"` for `11..15`; `"early_late"` for remaining supported hours `5..6, 20..22`).
2. Preprocessing by model version (`9` numeric cols + `4` categorical cols `stop_id`, `day_of_week`, `hour_regime`, `area_label`):
   - **HGB Primary (13 features):** `StandardScaler` on the `9` numeric columns + `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)` on the `4` categorical columns, passed to `HistGradientBoostingRegressor(categorical_features=[9, 10, 11, 12])` for native categorical splits.
   - **RF Fallback (71 features):** `StandardScaler` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.

---

## 4. Python Runtime Inference Usage

Prediction wrappers live in `backend/app/ml/prediction/` and are framework-independent (no FastAPI/DB/UI coupling):

```python
from backend.app.ml.prediction import (
    predict_demand,
    predict_pre_trip,
    predict_telemetry_assisted,
)

# 1. ETA Experiment A — Strict pre-trip (defaults to promoted HGB; optional model_version="rf")
eta_hgb = predict_pre_trip(
    route_id="R01",
    road_type="arterial",
    day_of_week=2,
    distance_to_next_stop_km=3.4,
    hour=9,
    is_peak_hour=1,
    traffic_index_0_1=0.72,
    rain_flag=0,
    stop_density_per_km=2.4,
    expected_dwell_minutes=0.65,
    estimated_signal_delay_minutes=1.2,
)
eta_rf_fallback = predict_pre_trip(
    route_id="R01", road_type="arterial", day_of_week=2,
    distance_to_next_stop_km=3.4, hour=9, is_peak_hour=1,
    traffic_index_0_1=0.72, rain_flag=0, stop_density_per_km=2.4,
    expected_dwell_minutes=0.65, estimated_signal_delay_minutes=1.2,
    model_version="rf",
)

# 2. ETA Experiment B — Telemetry-assisted (requires live speed; NOT strict pre-trip)
eta_live = predict_telemetry_assisted(
    route_id="R01", road_type="arterial", day_of_week=2,
    distance_to_next_stop_km=3.4, hour=9, is_peak_hour=1,
    traffic_index_0_1=0.72, rain_flag=0, stop_density_per_km=2.4,
    expected_dwell_minutes=0.65, estimated_signal_delay_minutes=1.2,
    estimated_vehicle_speed_kmph=18.5,
)

# 3. Passenger Demand — Defaults to promoted HGB; optional model_version="rf"
demand_hgb = predict_demand(
    stop_id="ST017",
    area_label="MP_Nagar",
    day_of_week=1,
    hour=8,
    is_weekend=0,
    is_peak_hour=1,
    rain_flag=0,
    special_event_flag=0,
    temperature_c=24.5,
    scheduled_bus_frequency_per_hour=4,
)
```

Outputs are immutable dataclasses (`EtaPrediction`, `DemandPrediction` with `.to_dict()`) containing point predictions, model/experiment IDs, unseen-category diagnostics, synthetic provenance warnings, and (for HGB when `calibration_metadata.json` is present) `interval_80_lower`, `interval_80_upper`, and `calibration_source`.

---

## 5. Held-Out Test Metrics & Evolution Across Phases (Synthetic Data)

Evaluated strictly once per model generation on identical held-out splits (`eta_test = 3,600`, `demand_test = 2,698`):

### ETA Prediction (minutes, `n = 3,600`)

| Experiment | Phase & Model | Features | Test MAE | Test RMSE | Test R² | P95 Abs Err | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Exp A (Strict Pre-trip)** | Phase 4 Physics Baseline | 1 prior (`road_type` speed) | 3.8505 | 6.2991 | 0.7185 | 12.3149 | Baseline |
| **Exp A (Strict Pre-trip)** | Phase 4 Linear Regression | 26 (`base`) | 3.2877 | 4.8907 | 0.8303 | 8.5527 | Baseline |
| **Exp A (Strict Pre-trip)** | Phase 4 Random Forest (`rf_default_100`) | 26 (`base`) | 2.4593 | 4.0056 | 0.8862 | 8.1549 | Baseline |
| **Exp A (Strict Pre-trip)** | Phase 5 Tuned RF (`rf_200_d16_l4_f07`) | 31 (`+all_interactions`) | 2.3721 | 3.9039 | 0.8919 | 7.8918 | **Fallback (`rf`)** |
| **Exp A (Strict Pre-trip)** | **Phase 6 Promoted HGB (`hgb_abs_lr05_it200_l31_m20`)** | 27 (`+dist_x_traffic`) | **2.2806** | **3.8652** | **0.8940** | **7.6055** | **Primary (`hgb`, default)** |
| **Exp B (Telemetry-assisted)** | Phase 4 Physics Baseline | 4 (`telemetry_formula`) | 0.8725 | 1.1470 | 0.9907 | 2.1483 | Benchmark |
| **Exp B (Telemetry-assisted)** | Phase 4 Linear Regression | 27 (`base+telemetry`) | 2.9011 | 4.4044 | 0.8624 | 8.0238 | Baseline |
| **Exp B (Telemetry-assisted)** | **Phase 5 Tuned RF (`rf_300_none_l2_f09`)** | 27 (`base+telemetry`) | **0.8374** | **1.0720** | **0.9918** | **2.1123** | **Active (`predict_telemetry_assisted`)** |

### Passenger Demand Forecasting (boardings/hour, `n = 2,698`)

| Phase & Model | Features | Test MAE | Test RMSE | Test R² | P95 Abs Err | Special Event MAE (`flag=1`, `n=119`) | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Phase 4 Group Mean Baseline | 3 (`regime+weekend+stop`) | 4.8554 | 7.8364 | 0.7785 | 13.2079 | — | Baseline |
| Phase 4 Linear Regression | 55 (`stop_id`) | 5.9943 | 7.9673 | 0.7710 | 15.1642 | — | Baseline |
| Phase 4 Random Forest (`rf_default_100`) | 55 (`stop_id`) | 4.4244 | 6.0553 | 0.8677 | 11.8715 | — | Baseline |
| Phase 5 Tuned RF (`rf_200_d14_l4`) | 71 (`ohe + stop_id + area_label`) | 4.2204 | 5.7714 | 0.8798 | 11.3368 | 10.2075 | **Fallback (`rf`)** |
| **Phase 6 Promoted HGB (`hgb_sq_lr03_it300_l31_m20`)** | 13 (`native_ordinal + stop + area`) | **4.1280** | **5.5935** | **0.8871** | **10.9976** | **9.0638** | **Primary (`hgb`, default)** |

*(Additional runtime gain observed in Phase 6 Step 5: single-row HGB inference latency dropped to `1.998 ms` for ETA vs `13.120 ms` for RF, and `6.040 ms` for Demand vs `13.174 ms` for RF, while shrinking serialized bundle sizes from `53 MB` / `19 MB` to `728 KB` / `1.3 MB`.)*

---

## 6. Train-Only 5-Fold OOF Conformal Uncertainty Calibration

Target 80% prediction intervals (`alpha = 0.20`) are stored in `artifacts/models/inference/calibration_metadata.json` and computed **exclusively from out-of-fold residuals on training splits** (zero test leakage; `lower = max(0.0, pred - q)`):

- **ETA Exp A HGB (`eta_train = 16,800`, 5-fold `KFold(shuffle=True, random_state=42)` grouped by `road_type`, min subgroup `n >= 30`):**
  - Half-widths (min): `arterial=2.4621`, `collector=3.4806`, `local=6.1685`, `global_fallback=3.2899`.
  - **Held-out Test Empirical Coverage:** `80.75%` overall (`mean_width=6.8117` min): `arterial=82.30%`, `collector=80.07%`, `local=77.95%`.
- **Demand HGB (`demand_train = 12,600`, 5-fold `GroupKFold` keeping identical feature tuples together, grouped by `regime_event`):**
  - Half-widths (boardings/hr): `early_late_ev0=4.1876`, `early_late_ev1=5.8544`, `midday_ev0=5.4372`, `midday_ev1=10.3170`, `peak_ev0=7.9855`, `peak_ev1=17.2181`, `global_fallback=6.2079`.
  - **Held-out Test Empirical Coverage:** `78.72%` overall (`mean_width=13.0146` boardings/hr). Subgroups: `early_late_ev0=78.29%`, `midday_ev0=79.22%`, `peak_ev0=79.69%`, `midday_ev1=76.92%`, `peak_ev1=73.68%`, `early_late_ev1=55.56%` (`n=36`).

If `calibration_metadata.json` is missing in an isolated deployment directory, or when `model_version="rf"` / `predict_telemetry_assisted()` is called, `interval_80_lower`, `interval_80_upper`, and `calibration_source` cleanly return `None`.

---

## 7. Known Limitations & Release Audit Considerations

1. **Synthetic Training Data (`v1.0`):** All model behavior reflects synthetic data assumptions (e.g., misaligned `observation_date` vs. `day_of_week` in ETA; supported operating hours `5..22`; clipped synthetic target bounds). Real Bhopal deployment requires fresh training and conformal calibration on verified field data.
2. **Incomplete Route-Stop Mapping for Demand:** `route_id` is omitted from Demand modeling because `raw/route_stops.csv` only maps a subset of the 36 stops.
3. **Unseen Categorical Handling Trade-off (`Demand HGB`):** For `OrdinalEncoder(unknown_value=-1)`, an unseen `stop_id` combined with a known `area_label` falls into `stop_id=-1` fallback tree routing rather than weighting `area_label` one-hot columns as RF does; callers should inspect `res.unseen_categories` and `res.warnings`.
4. **Rare Subgroup Conformal Undercoverage:** `early_late_ev1` (`n=113` train, `n=36` test) achieves `55.56%` test coverage because rare special-event residuals vary strongly across small counts.
5. **ETA HGB Local-Road Residual Bias:** While overall ETA MAE improves (`2.2806` vs `2.3721`), `loss='absolute_error'` median-fits skewed local-road durations, yielding `mean_signed_error=+1.2463` min on `road_type=local` (`MAE=4.2944`).
6. **Backend API & Plotting Environment Separation:** Pure-Python wrappers are complete and verified, while FastAPI HTTP endpoints (`backend/app/api/v1/`) are intentionally out of scope for this ML milestone. Plotting utilities in Phase 3–5 offline scripts import `matplotlib`/`seaborn` unconditionally (run via an environment with plotting libs such as Anaconda), whereas `.venv` pins lean inference/API packages (`fastapi`, `uvicorn`, `pydantic`, `httpx` are currently unused by `backend/app/ml/`).

---

## 8. Reproducibility & Verification Commands

Run inside `MOVIQ/`:

```bash
# Re-export HGB inference bundles + train-only conformal calibration (preserves RF bundles)
PYTHONPATH=. .venv/bin/python -m backend.app.ml.training.export_inference_models --target hgb

# Run full ML artifact, ETA, and Demand test suite (62 tests)
PYTHONPATH=. .venv/bin/python -m pytest -v backend/tests/
```
