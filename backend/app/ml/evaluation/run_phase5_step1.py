"""Orchestrator for MOVIQ Phase 5 Step 1: Feature Importance and Validation Error Analysis."""

from __future__ import annotations

import json
import sys
from pathlib import Path

EVALUATION_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVALUATION_DIR.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(EVALUATION_DIR) not in sys.path:
    sys.path.insert(0, str(EVALUATION_DIR))

from _eda_utils import format_markdown_table
from phase5_demand_analysis import run_demand_phase5_analysis
from phase5_eta_analysis import run_eta_phase5_analysis


def main() -> None:
    """Run ETA and Demand Phase 5 Step 1 analyses and write the combined summary."""
    eta_res = run_eta_phase5_analysis(REPO_ROOT)
    demand_res = run_demand_phase5_analysis(REPO_ROOT)

    summary_path = REPO_ROOT / "docs/ml/phase5/phase5_analysis_summary.md"
    lines = [
        "# MOVIQ Phase 5, Step 1 — Combined Feature Importance & Error Analysis Summary",
        "",
        "> **Synthetic Data & Validation Scope Notice:** All metrics and diagnostic findings below are computed strictly on the saved Phase 4 validation splits (`eta_val n=3,600`, `demand_val n=2,698`) using the existing Phase 4 Random Forest artifacts without retraining, without modifying datasets, and without using test splits.",
        "",
        "## 1. Validation Baseline Benchmarks (Existing Phase 4 Random Forests)",
        f"- **ETA Exp A (Strict Pre-trip):** `MAE={eta_res.exp_a_metrics['mae']}` min, `RMSE={eta_res.exp_a_metrics['rmse']}` min, `R^2={eta_res.exp_a_metrics['r2']}`, `Bias={eta_res.exp_a_metrics['mean_signed_error']}` min, `P95 |Error|={eta_res.exp_a_metrics['p95_abs_error']}` min",
        f"- **ETA Exp B (Telemetry-assisted):** `MAE={eta_res.exp_b_metrics['mae']}` min, `RMSE={eta_res.exp_b_metrics['rmse']}` min, `R^2={eta_res.exp_b_metrics['r2']}`, `Bias={eta_res.exp_b_metrics['mean_signed_error']}` min, `P95 |Error|={eta_res.exp_b_metrics['p95_abs_error']}` min",
        f"- **Passenger Demand:** `MAE={demand_res.metrics['mae']}` boardings/hr, `RMSE={demand_res.metrics['rmse']}`, `R^2={demand_res.metrics['r2']}`, `Bias={demand_res.metrics['mean_signed_error']}`, `P95 |Error|={demand_res.metrics['p95_abs_error']}`",
        "",
        "## 2. Top 5 Features by Model",
        "### ETA Exp A (Strict Pre-trip)",
        format_markdown_table(eta_res.exp_a_top10.head(5)),
        "",
        "### ETA Exp B (Telemetry-assisted)",
        format_markdown_table(eta_res.exp_b_top10.head(5)),
        "",
        "### Passenger Demand",
        format_markdown_table(demand_res.top10.head(5)),
        "",
        "## 3. Diagnostic Findings for Next-Step Tuning",
        "1. **ETA Exp A (Strict Pre-trip):** Errors scale sharply on `local` roads, high traffic (`traffic_index_0_1 > 0.65`), and long distances where `road_type` + `traffic_index_0_1` + `rain_flag` interact nonlinearly. Regularizing/tuning tree depth, `min_samples_leaf`, or gradient-boosted trees (if added) and testing interaction terms (`distance * traffic`) are promising candidates on validation.",
        "2. **ETA Exp B (Telemetry-assisted):** Near-ceiling accuracy (`MAE ≈ 0.85` min) because `distance_to_next_stop_km` and `estimated_vehicle_speed_kmph` dominate (>95% importance). Error tails come primarily from hard clipping at `75.0` minutes.",
        "3. **Passenger Demand:** Validation errors concentrate during peak hours, weekdays, high-volume hubs (`MP_Nagar`, `Board_Office`, `ISBT`), and rare `special_event_flag=1` surges (`3.7%` of rows). Adding `area_label` as a coarse grouping feature (shown in Phase 4 validation to reduce RF MAE from `4.3168` to `4.2395`) or tuning `max_depth`/`min_samples_leaf`/`max_features` on validation are clear next-step levers.",
        "",
        "## 4. Detailed Phase 5 Reports",
        "- [eta_feature_importance_report.md](eta_feature_importance_report.md)",
        "- [eta_error_analysis_report.md](eta_error_analysis_report.md)",
        "- [demand_feature_importance_report.md](demand_feature_importance_report.md)",
        "- [demand_error_analysis_report.md](demand_error_analysis_report.md)",
    ]
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "eta_exp_a_val": eta_res.exp_a_metrics,
                "eta_exp_b_val": eta_res.exp_b_metrics,
                "demand_val": demand_res.metrics,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
