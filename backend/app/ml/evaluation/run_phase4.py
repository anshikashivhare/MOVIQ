"""End-to-end Phase 4 runner for MOVIQ preprocessing, splits, and baseline ML models."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

EVALUATION_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVALUATION_DIR.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(EVALUATION_DIR) not in sys.path:
    sys.path.insert(0, str(EVALUATION_DIR))

from _eda_utils import format_markdown_table
from backend.app.ml.preprocessing.splits import (
    RANDOM_SEED,
    SplitResult,
    deduplicate_and_split_demand,
    split_eta_dataset,
)
from backend.app.ml.training.train_demand import run_demand_baselines
from backend.app.ml.training.train_eta import run_eta_baselines


def _save_split_indices(split: SplitResult, output_path: Path) -> None:
    """Save reproducible record_id -> split mapping to CSV."""
    frames = []
    for name, df in [("train", split.train_df), ("val", split.val_df), ("test", split.test_df)]:
        frames.append(pd.DataFrame({"record_id": df["record_id"].to_numpy(), "split": name}))
    pd.concat(frames, ignore_index=True).to_csv(output_path, index=False)


def main() -> None:
    """Execute Phase 4 preprocessing, baselines, evaluation, and reporting."""
    data_base = REPO_ROOT / "data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/processed"
    processed_dir = REPO_ROOT / "data/processed"
    docs_ml_dir = REPO_ROOT / "docs/ml"
    artifacts_dir = REPO_ROOT / "artifacts/models"

    processed_dir.mkdir(parents=True, exist_ok=True)
    docs_ml_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    eta_raw = pd.read_csv(data_base / "eta_training.csv")
    demand_raw = pd.read_csv(data_base / "passenger_demand_training.csv")

    eta_split = split_eta_dataset(eta_raw, random_seed=RANDOM_SEED)
    demand_split = deduplicate_and_split_demand(demand_raw, random_seed=RANDOM_SEED)

    _save_split_indices(eta_split, processed_dir / "split_eta_indices.csv")
    _save_split_indices(demand_split, processed_dir / "split_demand_indices.csv")

    split_meta = {"eta": eta_split.metadata, "demand": demand_split.metadata}
    (processed_dir / "split_metadata.json").write_text(json.dumps(split_meta, indent=2) + "\n", encoding="utf-8")

    eta_results = run_eta_baselines(eta_split, processed_dir=processed_dir, artifacts_dir=artifacts_dir)
    demand_result = run_demand_baselines(demand_split, processed_dir=processed_dir, artifacts_dir=artifacts_dir)

    eta_metrics_df = pd.DataFrame([row for res in eta_results for row in res.metrics_rows])
    demand_metrics_df = pd.DataFrame(demand_result.metrics_rows)
    redundancy_df = pd.DataFrame(demand_result.area_redundancy_val_rows)

    eta_metrics_df.to_csv(docs_ml_dir / "phase4_eta_comparison.csv", index=False)
    demand_metrics_df.to_csv(docs_ml_dir / "phase4_demand_comparison.csv", index=False)
    redundancy_df.to_csv(docs_ml_dir / "phase4_demand_location_redundancy_val.csv", index=False)

    eta_test_df = eta_metrics_df[eta_metrics_df["split"] == "test"].reset_index(drop=True)
    demand_test_df = demand_metrics_df[demand_metrics_df["split"] == "test"].reset_index(drop=True)

    report_lines = [
        "# MOVIQ Phase 4 — Preprocessing & Baseline ML Report",
        "",
        "> **Synthetic Data Limitation:** All splits, preprocessing pipelines, and baseline metrics in this report are computed solely on the synthetic prototype dataset (`data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/`, v1.0). These results must **not** be interpreted as validated real-world Bhopal prediction accuracy.",
        "",
        "## 1. Reproducibility & Splitting Strategy",
        f"- **Fixed Random Seed:** `{RANDOM_SEED}`",
        "- **ETA Split (`split_eta_indices.csv`):** Stratified 70% / 15% / 15% (`train=16,800`, `val=3,600`, `test=3,600`) stratified by `route_id` + 5-quantile target bins (chronological split avoided because `observation_date` and `day_of_week` are misaligned in the synthetic data).",
        f"- **Demand Split (`split_demand_indices.csv`):** Removed `{demand_split.metadata['exact_non_id_duplicates_removed']}` exact non-ID duplicate rows (`18,000 -> {demand_split.metadata['dedup_rows']:,}`), followed by `GroupShuffleSplit` (70% / 15% / 15%: `train={demand_split.metadata['train_rows']:,}`, `val={demand_split.metadata['val_rows']:,}`, `test={demand_split.metadata['test_rows']:,}`) grouped by full input feature tuple so identical feature combinations never cross splits (`cross_split_group_overlap={demand_split.metadata['cross_split_group_overlap']}`).",
        "- **Leakage Control:** All `ColumnTransformer` preprocessors (`StandardScaler`, `OneHotEncoder`) and baseline group/speed statistics were fitted strictly on training data; held-out test sets were used only for final reporting.",
        f"- **XGBoost Environment Check:** `{eta_results[0].xgboost_status}`.",
        "",
        "## 2. ETA Prediction Baselines (`processed/eta_training.csv`)",
        "- **Excluded from both experiments:** `record_id`, `data_origin`, `observation_date`, `is_weekend` (100% deterministic from `day_of_week`), `minute` (uniform noise).",
        "- **Experiment A — Strict Pre-trip:** Uses `route_id`, `road_type`, `day_of_week`, `distance_to_next_stop_km`, `hour`, `hour_sin`, `hour_cos`, `is_peak_hour`, `traffic_index_0_1`, `rain_flag`, `stop_density_per_km`, `expected_dwell_minutes`, `estimated_signal_delay_minutes` (excludes `estimated_vehicle_speed_kmph`).",
        "- **Experiment B — Telemetry-assisted (NOT strict pre-trip):** Same features as Experiment A plus `estimated_vehicle_speed_kmph`.",
        "- **Physics ETA Baseline Formula & Assumptions:** Uses `(distance_to_next_stop_km / speed) * 60 + expected_dwell_minutes + estimated_signal_delay_minutes` without post-hoc `[1.0, 75.0]` target clipping. In Experiment A, `speed` is a pre-trip historical prior (training-set mean speed per `road_type`); in Experiment B, `speed` is the per-observation telemetry `estimated_vehicle_speed_kmph`.",
        "",
        "### Held-Out Test Comparison (ETA)",
        format_markdown_table(eta_test_df),
        "",
        "### Full Validation & Test Comparison (ETA)",
        format_markdown_table(eta_metrics_df),
        "",
        "## 3. Passenger Demand Forecasting (`processed/passenger_demand_training.csv`)",
        "- **Excluded:** `record_id`, `data_origin`, and unmapped `route_id`.",
        "- **Features Used:** `stop_id`, `day_of_week`, `hour_regime` (`early_late`, `midday`, `peak`), `hour`, `hour_sin`, `hour_cos`, `is_weekend`, `is_peak_hour`, `rain_flag`, `special_event_flag`, `temperature_c`, `scheduled_bus_frequency_per_hour`.",
        "",
        "### Location Feature Redundancy Evaluation (Validation Set Only)",
        format_markdown_table(redundancy_df),
        "",
        "### Held-Out Test Comparison (Passenger Demand)",
        format_markdown_table(demand_test_df),
        "",
        "### Full Validation & Test Comparison (Passenger Demand)",
        format_markdown_table(demand_metrics_df),
        "",
        "## 4. Saved Outputs",
        "- **Preprocessed splits & split metadata (`data/processed/`, Git-ignored):** `eta_exp_a_{train,val,test}.csv`, `eta_exp_b_{train,val,test}.csv`, `demand_{train,val,test}.csv`, `split_eta_indices.csv`, `split_demand_indices.csv`, `split_metadata.json`",
        "- **Baseline comparison tables & report (`docs/ml/`):** `phase4_eta_comparison.csv`, `phase4_demand_comparison.csv`, `phase4_demand_location_redundancy_val.csv`, `phase4_baseline_report.md`",
        "- **Model artifacts (`artifacts/models/`, Git-ignored):** `*.joblib` baseline bundles",
    ]
    (docs_ml_dir / "phase4_baseline_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("=== ETA RESULTS ===")
    print(eta_metrics_df.to_string(index=False))
    print("\n=== DEMAND LOCATION REDUNDANCY (VAL) ===")
    print(redundancy_df.to_string(index=False))
    print("\n=== DEMAND RESULTS ===")
    print(demand_metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
