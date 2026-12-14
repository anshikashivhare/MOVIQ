"""Phase 5 Step 1: Passenger Demand Feature Importance and Validation Error Analysis."""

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
from backend.app.ml.features.demand_features import (
    DEMAND_TARGET_COL,
    add_demand_engineered_features,
    get_demand_feature_columns,
)


@dataclass
class DemandPhase5Result:
    """Summary outputs from Passenger Demand Phase 5 analysis."""

    importance_report_path: Path
    error_report_path: Path
    metrics: dict[str, float]
    top10: pd.DataFrame


def _plot_demand_feature_importance(
    imp_df: pd.DataFrame,
    grp_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot Top 10 encoded features and grouped source-feature importances for Demand RF."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    top10 = imp_df.head(10).iloc[::-1]
    axes[0].barh(top10["feature"], top10["importance_pct"], color="#2563eb")
    axes[0].set_title("Top 10 Encoded Features (55 Total)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Importance (%)")

    grp_sorted = grp_df.iloc[::-1]
    axes[1].barh(grp_sorted["source_feature"], grp_sorted["importance_pct"], color="#0d9488")
    axes[1].set_title("Grouped Importance by Source Feature", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Importance (%)")

    fig.suptitle("MOVIQ Demand Random Forest — Feature Importance Analysis (Validation, Synthetic)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_demand_temporal_errors(scored_df: pd.DataFrame, output_path: Path) -> None:
    """Plot hour-wise, peak/off-peak, and weekday/weekend validation errors."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    hr_err = summarize_grouped_errors(scored_df, "hour", DEMAND_TARGET_COL)
    axes[0].plot(hr_err["hour"], hr_err["mae"], marker="o", color="#2563eb", label="MAE")
    axes[0].plot(hr_err["hour"], hr_err["mean_signed_error"], marker="s", linestyle="--", color="#dc2626", label="Mean Signed Error")
    axes[0].axhline(0.0, color="#64748b", linewidth=1.0)
    axes[0].set_title("Hour-Wise MAE & Signed Bias", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Hour of Day")
    axes[0].set_ylabel("Boardings / Hour")
    axes[0].set_xticks(range(5, 23, 2))
    axes[0].legend()

    pk_err = summarize_grouped_errors(scored_df, "is_peak_hour", DEMAND_TARGET_COL)
    pk_err["label"] = pk_err["is_peak_hour"].map({0: "Off-Peak (0)", 1: "Peak (1)"})
    sns.barplot(data=pk_err, x="label", y="mae", ax=axes[1], color="#f59e0b")
    axes[1].set_title("MAE: Peak vs. Off-Peak", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Validation MAE")

    wk_err = summarize_grouped_errors(scored_df, "is_weekend", DEMAND_TARGET_COL)
    wk_err["label"] = wk_err["is_weekend"].map({0: "Weekday (0)", 1: "Weekend (1)"})
    sns.barplot(data=wk_err, x="label", y="mae", ax=axes[2], color="#10b981")
    axes[2].set_title("MAE: Weekday vs. Weekend", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("")
    axes[2].set_ylabel("Validation MAE")

    fig.suptitle("MOVIQ Demand Random Forest — Temporal Error Analysis (Validation, Synthetic)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_demand_stop_and_event_errors(scored_df: pd.DataFrame, output_path: Path) -> None:
    """Plot highest/lowest error stops and special-event error impact."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    stop_err = summarize_grouped_errors(scored_df, "stop_id", DEMAND_TARGET_COL).sort_values("mae")
    extremos = pd.concat([stop_err.head(6), stop_err.tail(6)])
    axes[0].barh(extremos["stop_id"], extremos["mae"], color=["#10b981"] * 6 + ["#ef4444"] * 6)
    axes[0].set_title("Bottom 6 vs. Top 6 Stops by Validation MAE", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Validation MAE (boardings/hr)")

    ev_err = summarize_grouped_errors(scored_df, "special_event_flag", DEMAND_TARGET_COL)
    ev_err["label"] = ev_err["special_event_flag"].map({0: "Regular (0)", 1: "Special Event (1)"})
    sns.barplot(data=ev_err, x="label", y="mae", ax=axes[1], color="#7c3aed")
    axes[1].set_title("MAE: Regular vs. Special Event Hours", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Validation MAE (boardings/hr)")

    fig.suptitle("MOVIQ Demand Random Forest — Stop & Special Event Errors (Validation, Synthetic)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_demand_phase5_analysis(repo_root: Path = REPO_ROOT) -> DemandPhase5Result:
    """Run Phase 5 Step 1 Passenger Demand feature importance and validation error analysis."""
    raw_path = repo_root / "data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/processed/passenger_demand_training.csv"
    split_path = repo_root / "data/processed/split_demand_indices.csv"
    bundle_path = repo_root / "artifacts/models/demand_random_forest_regressor.joblib"
    out_dir = repo_root / "docs/ml/phase5"
    fig_dir = out_dir / "demand"
    fig_dir.mkdir(parents=True, exist_ok=True)

    val_raw_df = load_validation_dataframe(raw_path, split_path)
    bundle = joblib.load(bundle_path)

    feat_df = add_demand_engineered_features(val_raw_df)
    num_cols, cat_cols = get_demand_feature_columns(include_area_label=False)
    X_val = bundle["preprocessor"].transform(feat_df[num_cols + cat_cols])

    scored = val_raw_df.copy()
    scored["hour_regime"] = feat_df["hour_regime"]
    scored["predicted"] = bundle["model"].predict(X_val)
    scored = attach_error_columns(scored, DEMAND_TARGET_COL)

    metrics = summarize_overall_errors(scored, DEMAND_TARGET_COL)
    imp_df, grp_df = extract_feature_importances(bundle, ["stop_id", "day_of_week", "hour_regime"])

    # Breakdowns
    hour_err = summarize_grouped_errors(scored, "hour", DEMAND_TARGET_COL)
    peak_err = summarize_grouped_errors(scored, "is_peak_hour", DEMAND_TARGET_COL)
    weekend_err = summarize_grouped_errors(scored, "is_weekend", DEMAND_TARGET_COL)
    regime_err = summarize_grouped_errors(scored, "hour_regime", DEMAND_TARGET_COL)
    event_err = summarize_grouped_errors(scored, "special_event_flag", DEMAND_TARGET_COL)
    stop_area_map = scored[["stop_id", "area_label"]].drop_duplicates()
    stop_err = (
        summarize_grouped_errors(scored, "stop_id", DEMAND_TARGET_COL)
        .merge(stop_area_map, on="stop_id", how="left")
        .sort_values("mae", ascending=False)
        .reset_index(drop=True)
    )

    # Plots
    _plot_demand_feature_importance(imp_df, grp_df, fig_dir / "demand_feature_importance.png")
    plot_actual_vs_pred_and_residuals(
        [("Demand RF", scored, DEMAND_TARGET_COL)],
        "MOVIQ Demand Random Forest — Actual vs. Predicted & Residual Analysis (Validation, Synthetic)",
        fig_dir / "demand_actual_vs_predicted_and_residuals.png",
    )
    _plot_demand_temporal_errors(scored, fig_dir / "demand_error_by_hour_and_regime.png")
    _plot_demand_stop_and_event_errors(scored, fig_dir / "demand_error_by_stop_and_event.png")

    # Feature importance report
    imp_report_path = out_dir / "demand_feature_importance_report.md"
    imp_lines = [
        "# MOVIQ Phase 5 — Passenger Demand Feature Importance Report",
        "",
        "> **Synthetic Data Notice:** Computed strictly on the saved Phase 4 validation split (`n = 2,698`) using the existing `demand_random_forest_regressor.joblib` artifact on synthetic v1.0 data.",
        "",
        "## 1. Top 10 Encoded Features (out of 55)",
        format_markdown_table(imp_df.head(10)),
        "",
        "## 2. Grouped Source-Feature Importance",
        format_markdown_table(grp_df),
        "",
        "## 3. Top 25 Encoded Features",
        format_markdown_table(imp_df.head(25)),
        "",
        "## 4. Stop-Wise & Hour-Wise Error Overview",
        "### Hour-Wise Validation Errors (`hour` 5–22)",
        format_markdown_table(hour_err),
        "",
        "### Top 10 Highest-MAE Stops",
        format_markdown_table(stop_err.head(10)),
        "",
        "## 5. Key Insights",
        "- Demand splits are overwhelmingly driven by temporal regime indicators (`is_peak_hour`, `hour_regime_early_late`, `hour`, `hour_sin`/`hour_cos`), weekday/weekend (`is_weekend`), and `special_event_flag`.",
        "- Individual `stop_id` indicators divide importance across 36 one-hot columns, with major hubs (`ST001`, `ST004`, `ST005`, `ST017`, `ST033`, `ST036`) carrying higher individual importance than lower-volume outer stops.",
        "- `scheduled_bus_frequency_per_hour` has minimal predictive contribution, consistent with EDA (`r = 0.0057`).",
        "",
        "## 6. Visualization",
        "- `docs/ml/phase5/demand/demand_feature_importance.png`",
    ]
    imp_report_path.write_text("\n".join(imp_lines) + "\n", encoding="utf-8")

    # Error analysis report
    high_err_cols = [
        "record_id",
        "stop_id",
        "area_label",
        "hour",
        "day_of_week",
        "is_weekend",
        "is_peak_hour",
        "rain_flag",
        "special_event_flag",
        DEMAND_TARGET_COL,
        "predicted",
        "signed_error",
        "abs_error",
    ]
    top_err_cases = scored.sort_values("abs_error", ascending=False).head(12)[high_err_cols].round(3)

    err_report_path = out_dir / "demand_error_analysis_report.md"
    err_lines = [
        "# MOVIQ Phase 5 — Passenger Demand Validation Error Analysis Report",
        "",
        "> **Synthetic Data Notice:** Computed strictly on the Phase 4 validation split (`n = 2,698`) without retraining or touching the held-out test set. Sign convention: `signed_error = actual - predicted` (`+` = underpredicted, `-` = overpredicted).",
        "",
        "## 1. Overall Validation Error Summary",
        format_markdown_table(pd.DataFrame([metrics])),
        "",
        "## 2. Peak vs. Off-Peak & Hour-Regime Errors",
        "### By `is_peak_hour`",
        format_markdown_table(peak_err),
        "",
        "### By `hour_regime`",
        format_markdown_table(regime_err),
        "",
        "## 3. Weekday vs. Weekend Errors",
        format_markdown_table(weekend_err),
        "",
        "## 4. Special Event Cases (`special_event_flag`)",
        format_markdown_table(event_err),
        "",
        "## 5. Stop-Wise Validation Errors (All 36 Stops, Sorted by MAE Descending)",
        format_markdown_table(stop_err),
        "",
        "## 6. Highest-Error Validation Cases (Top 12)",
        format_markdown_table(top_err_cases),
        "",
        "## 7. Visualizations",
        "- `docs/ml/phase5/demand/demand_actual_vs_predicted_and_residuals.png`",
        "- `docs/ml/phase5/demand/demand_error_by_hour_and_regime.png`",
        "- `docs/ml/phase5/demand/demand_error_by_stop_and_event.png`",
    ]
    err_report_path.write_text("\n".join(err_lines) + "\n", encoding="utf-8")

    return DemandPhase5Result(
        importance_report_path=imp_report_path,
        error_report_path=err_report_path,
        metrics=metrics,
        top10=imp_df.head(10),
    )


if __name__ == "__main__":
    res = run_demand_phase5_analysis()
    print("Demand Val Metrics:", res.metrics)
