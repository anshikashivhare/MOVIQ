"""Phase 5 Step 1: ETA Feature Importance and Validation Error Analysis."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

EVALUATION_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVALUATION_DIR.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(EVALUATION_DIR) not in sys.path:
    sys.path.insert(0, str(EVALUATION_DIR))

from _eda_utils import format_markdown_table
from _phase5_utils import (
    attach_error_columns,
    extract_feature_importances,
    load_validation_dataframe,
    plot_actual_vs_pred_and_residuals,
    summarize_grouped_errors,
    summarize_overall_errors,
)
from backend.app.ml.features.eta_features import (
    ETA_CATEGORICAL_COLS,
    ETA_TARGET_COL,
    add_eta_engineered_features,
    get_eta_feature_columns,
)


@dataclass
class EtaPhase5Result:
    """Summary outputs from ETA Phase 5 feature importance and error analysis."""

    importance_report_path: Path
    error_report_path: Path
    exp_a_metrics: dict[str, float]
    exp_b_metrics: dict[str, float]
    exp_a_top10: pd.DataFrame
    exp_b_top10: pd.DataFrame


def _score_experiment(
    val_raw_df: pd.DataFrame,
    bundle_path: Path,
    include_telemetry_speed: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Score validation split using an existing saved joblib bundle without retraining."""
    bundle = joblib.load(bundle_path)
    feat_df = add_eta_engineered_features(val_raw_df)
    num_cols, cat_cols = get_eta_feature_columns(include_telemetry_speed=include_telemetry_speed)

    X_val = bundle["preprocessor"].transform(feat_df[num_cols + cat_cols])
    preds = bundle["model"].predict(X_val)

    scored = val_raw_df.copy()
    scored["predicted"] = preds
    scored = attach_error_columns(scored, ETA_TARGET_COL)
    scored["traffic_level"] = pd.cut(
        scored["traffic_index_0_1"],
        bins=[0.0, 0.35, 0.65, 1.01],
        labels=["Low (<=0.35)", "Medium (0.35-0.65)", "High (>0.65)"],
        include_lowest=True,
    )

    encoded_imp, grouped_imp = extract_feature_importances(bundle, ETA_CATEGORICAL_COLS)
    return scored, encoded_imp, grouped_imp


def _plot_eta_feature_importance(
    imp_a: pd.DataFrame,
    imp_b: pd.DataFrame,
    grp_a: pd.DataFrame,
    grp_b: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot Top 10 encoded and grouped source-feature importances for Exp A and Exp B."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    top_a = imp_a.head(10).iloc[::-1]
    axes[0, 0].barh(top_a["feature"], top_a["importance_pct"], color="#2563eb")
    axes[0, 0].set_title("Exp A (Strict Pre-trip): Top 10 Encoded Features", fontsize=11, fontweight="bold")
    axes[0, 0].set_xlabel("Importance (%)")

    top_b = imp_b.head(10).iloc[::-1]
    axes[0, 1].barh(top_b["feature"], top_b["importance_pct"], color="#0d9488")
    axes[0, 1].set_title("Exp B (Telemetry-assisted): Top 10 Encoded Features", fontsize=11, fontweight="bold")
    axes[0, 1].set_xlabel("Importance (%)")

    comp = grp_a[["source_feature", "importance_pct"]].merge(
        grp_b[["source_feature", "importance_pct"]],
        on="source_feature",
        how="outer",
        suffixes=("_exp_a", "_exp_b"),
    ).fillna(0.0)
    comp = comp.sort_values("importance_pct_exp_a", ascending=True)
    y_pos = range(len(comp))
    axes[1, 0].barh([y - 0.18 for y in y_pos], comp["importance_pct_exp_a"], height=0.35, color="#2563eb", label="Exp A (Strict Pre-trip)")
    axes[1, 0].barh([y + 0.18 for y in y_pos], comp["importance_pct_exp_b"], height=0.35, color="#0d9488", label="Exp B (Telemetry-assisted)")
    axes[1, 0].set_yticks(list(y_pos))
    axes[1, 0].set_yticklabels(comp["source_feature"])
    axes[1, 0].set_title("Grouped Source-Feature Importance: Exp A vs. Exp B", fontsize=11, fontweight="bold")
    axes[1, 0].set_xlabel("Importance (%)")
    axes[1, 0].legend()

    top_a_cum = imp_a.head(10)
    top_b_cum = imp_b.head(10)
    axes[1, 1].plot(top_a_cum["rank"], top_a_cum["cumulative_pct"], marker="o", color="#2563eb", label="Exp A (Strict Pre-trip)")
    axes[1, 1].plot(top_b_cum["rank"], top_b_cum["cumulative_pct"], marker="s", color="#0d9488", label="Exp B (Telemetry-assisted)")
    axes[1, 1].set_title("Cumulative Importance of Top 10 Features", fontsize=11, fontweight="bold")
    axes[1, 1].set_xlabel("Feature Rank")
    axes[1, 1].set_ylabel("Cumulative Importance (%)")
    axes[1, 1].set_xticks(range(1, 11))
    axes[1, 1].set_ylim(0, 105)
    axes[1, 1].legend()

    fig.suptitle("MOVIQ ETA Random Forest — Feature Importance Analysis (Validation, Synthetic)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_eta_error_breakdowns(
    scored_a: pd.DataFrame,
    scored_b: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot validation MAE across route, road_type, peak/off-peak, and traffic level."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))

    specs = [
        ("route_id", "MAE by Route", axes[0, 0]),
        ("road_type", "MAE by Road Type", axes[0, 1]),
        ("is_peak_hour", "MAE by Peak vs. Off-Peak (0=Off, 1=Peak)", axes[1, 0]),
        ("traffic_level", "MAE by Traffic Level", axes[1, 1]),
    ]

    for col, title, ax in specs:
        g_a = summarize_grouped_errors(scored_a, col, ETA_TARGET_COL)[["mae", col]].assign(experiment="Exp A: Strict Pre-trip")
        g_b = summarize_grouped_errors(scored_b, col, ETA_TARGET_COL)[["mae", col]].assign(experiment="Exp B: Telemetry-assisted")
        combined = pd.concat([g_a, g_b], ignore_index=True)
        combined[col] = combined[col].astype(str)
        sns.barplot(
            data=combined,
            x=col,
            y="mae",
            hue="experiment",
            ax=ax,
            palette={"Exp A: Strict Pre-trip": "#2563eb", "Exp B: Telemetry-assisted": "#0d9488"},
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Validation MAE (minutes)")
        ax.set_xlabel(col)

    fig.suptitle("MOVIQ ETA Random Forest — Validation Error Breakdown (Synthetic)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_eta_phase5_analysis(repo_root: Path = REPO_ROOT) -> EtaPhase5Result:
    """Run Phase 5 Step 1 ETA feature importance and validation error analysis."""
    raw_path = repo_root / "data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/processed/eta_training.csv"
    split_path = repo_root / "data/processed/split_eta_indices.csv"
    artifacts_dir = repo_root / "artifacts/models"
    out_dir = repo_root / "docs/ml/phase5"
    fig_dir = out_dir / "eta"
    fig_dir.mkdir(parents=True, exist_ok=True)

    val_raw_df = load_validation_dataframe(raw_path, split_path)

    scored_a, imp_a, grp_a = _score_experiment(
        val_raw_df, artifacts_dir / "eta_exp_a_random_forest_regressor.joblib", include_telemetry_speed=False
    )
    scored_b, imp_b, grp_b = _score_experiment(
        val_raw_df, artifacts_dir / "eta_exp_b_random_forest_regressor.joblib", include_telemetry_speed=True
    )

    metrics_a = summarize_overall_errors(scored_a, ETA_TARGET_COL)
    metrics_b = summarize_overall_errors(scored_b, ETA_TARGET_COL)

    # Visualizations
    _plot_eta_feature_importance(imp_a, imp_b, grp_a, grp_b, fig_dir / "eta_feature_importance.png")
    plot_actual_vs_pred_and_residuals(
        [
            ("Exp A (Strict Pre-trip)", scored_a, ETA_TARGET_COL),
            ("Exp B (Telemetry-assisted)", scored_b, ETA_TARGET_COL),
        ],
        "MOVIQ ETA Random Forest — Actual vs. Predicted & Residual Analysis (Validation, Synthetic)",
        fig_dir / "eta_actual_vs_predicted_and_residuals.png",
    )
    _plot_eta_error_breakdowns(scored_a, scored_b, fig_dir / "eta_error_breakdowns.png")

    # Feature importance comparison table
    grp_comp = grp_a[["source_feature", "importance_pct"]].merge(
        grp_b[["source_feature", "importance_pct"]],
        on="source_feature",
        how="outer",
        suffixes=("_exp_a_pct", "_exp_b_pct"),
    ).fillna(0.0)
    grp_comp["delta_pct_b_minus_a"] = (grp_comp["importance_pct_exp_b_pct"] - grp_comp["importance_pct_exp_a_pct"]).round(3)
    grp_comp = grp_comp.sort_values("importance_pct_exp_a_pct", ascending=False).reset_index(drop=True)

    # Write Feature Importance Report
    imp_report_path = out_dir / "eta_feature_importance_report.md"
    imp_lines = [
        "# MOVIQ Phase 5 — ETA Feature Importance Report",
        "",
        "> **Synthetic Data Notice:** Computed strictly on the saved Phase 4 validation split (`n = 3,600`) using existing Random Forest artifacts (`artifacts/models/eta_exp_a_random_forest_regressor.joblib` and `eta_exp_b_random_forest_regressor.joblib`) on synthetic v1.0 data.",
        "",
        "## 1. Experiment A (Strict Pre-trip) — Top 10 Features",
        format_markdown_table(imp_a.head(10)),
        "",
        "### Full Encoded Ranking (Experiment A, 26 Features)",
        format_markdown_table(imp_a),
        "",
        "## 2. Experiment B (Telemetry-assisted, Not Strict Pre-trip) — Top 10 Features",
        format_markdown_table(imp_b.head(10)),
        "",
        "### Full Encoded Ranking (Experiment B, 27 Features)",
        format_markdown_table(imp_b),
        "",
        "## 3. Experiment A vs. Experiment B Comparison (Grouped by Source Feature)",
        format_markdown_table(grp_comp),
        "",
        "## 4. Key Insights",
        "- **Experiment A (Strict Pre-trip):** Predictions are driven primarily by `distance_to_next_stop_km`, `traffic_index_0_1`, and `road_type` (especially `road_type_arterial` / `road_type_local`), followed by signal/dwell delays and weather (`rain_flag`). Because vehicle speed is withheld, the tree splits heavily on congestion (`traffic_index_0_1`) and road hierarchy (`road_type`) as speed proxies.",
        "- **Experiment B (Telemetry-assisted):** Including `estimated_vehicle_speed_kmph` collapses feature importance onto just two variables (`distance_to_next_stop_km` and `estimated_vehicle_speed_kmph`), which together account for the vast majority of variance—confirming that telemetry speed directly encodes the kinematic travel-time formula.",
        "",
        "## 5. Visualization",
        "- `docs/ml/phase5/eta/eta_feature_importance.png`",
    ]
    imp_report_path.write_text("\n".join(imp_lines) + "\n", encoding="utf-8")

    # Error breakdowns & high-error cases
    overall_df = pd.DataFrame(
        [
            {"experiment": "Exp A: Strict Pre-trip", **metrics_a},
            {"experiment": "Exp B: Telemetry-assisted", **metrics_b},
        ]
    )
    high_err_cols = [
        "record_id",
        "route_id",
        "road_type",
        "distance_to_next_stop_km",
        "traffic_index_0_1",
        "rain_flag",
        "is_peak_hour",
        "estimated_vehicle_speed_kmph",
        ETA_TARGET_COL,
        "predicted",
        "signed_error",
        "abs_error",
    ]
    top_err_a = scored_a.sort_values("abs_error", ascending=False).head(10)[high_err_cols].round(3)
    top_err_b = scored_b.sort_values("abs_error", ascending=False).head(10)[high_err_cols].round(3)

    err_report_path = out_dir / "eta_error_analysis_report.md"
    err_lines = [
        "# MOVIQ Phase 5 — ETA Validation Error Analysis Report",
        "",
        "> **Synthetic Data Notice:** All metrics are computed strictly on the Phase 4 validation split (`n = 3,600`) without retraining or touching the held-out test set. Sign convention: `signed_error = actual - predicted` (`+` = model underpredicted, `-` = model overpredicted).",
        "",
        "## 1. Overall Validation Error Summary",
        format_markdown_table(overall_df),
        "",
        "## 2. Error Breakdown — Experiment A (Strict Pre-trip)",
        "### By Route (`route_id`)",
        format_markdown_table(summarize_grouped_errors(scored_a, "route_id", ETA_TARGET_COL)),
        "",
        "### By Road Type (`road_type`)",
        format_markdown_table(summarize_grouped_errors(scored_a, "road_type", ETA_TARGET_COL)),
        "",
        "### By Peak vs. Off-Peak (`is_peak_hour`)",
        format_markdown_table(summarize_grouped_errors(scored_a, "is_peak_hour", ETA_TARGET_COL)),
        "",
        "### By Traffic Level (`traffic_index_0_1`)",
        format_markdown_table(summarize_grouped_errors(scored_a, "traffic_level", ETA_TARGET_COL)),
        "",
        "## 3. Error Breakdown — Experiment B (Telemetry-assisted)",
        "### By Route (`route_id`)",
        format_markdown_table(summarize_grouped_errors(scored_b, "route_id", ETA_TARGET_COL)),
        "",
        "### By Road Type (`road_type`)",
        format_markdown_table(summarize_grouped_errors(scored_b, "road_type", ETA_TARGET_COL)),
        "",
        "### By Peak vs. Off-Peak (`is_peak_hour`)",
        format_markdown_table(summarize_grouped_errors(scored_b, "is_peak_hour", ETA_TARGET_COL)),
        "",
        "### By Traffic Level (`traffic_index_0_1`)",
        format_markdown_table(summarize_grouped_errors(scored_b, "traffic_level", ETA_TARGET_COL)),
        "",
        "## 4. Highest Validation Error Cases (Top 10)",
        "### Experiment A (Strict Pre-trip)",
        format_markdown_table(top_err_a),
        "",
        "### Experiment B (Telemetry-assisted)",
        format_markdown_table(top_err_b),
        "",
        "## 5. Visualizations",
        "- `docs/ml/phase5/eta/eta_actual_vs_predicted_and_residuals.png`",
        "- `docs/ml/phase5/eta/eta_error_breakdowns.png`",
    ]
    err_report_path.write_text("\n".join(err_lines) + "\n", encoding="utf-8")

    return EtaPhase5Result(
        importance_report_path=imp_report_path,
        error_report_path=err_report_path,
        exp_a_metrics=metrics_a,
        exp_b_metrics=metrics_b,
        exp_a_top10=imp_a.head(10),
        exp_b_top10=imp_b.head(10),
    )


if __name__ == "__main__":
    res = run_eta_phase5_analysis()
    print("Exp A Val Metrics:", res.exp_a_metrics)
    print("Exp B Val Metrics:", res.exp_b_metrics)
