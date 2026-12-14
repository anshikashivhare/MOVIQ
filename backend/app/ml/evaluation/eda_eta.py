"""Reusable Exploratory Data Analysis (EDA) module for the MOVIQ ETA dataset."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from _eda_utils import (
    build_column_summary,
    compute_numeric_stats,
    format_markdown_table,
    plot_boxplots_grid,
    plot_correlation_heatmap,
    plot_target_distribution,
    resolve_repo_root,
)

ETA_TARGET = "actual_time_to_next_stop_minutes"
ETA_NUMERIC_COLS = [
    "distance_to_next_stop_km",
    "hour",
    "minute",
    "day_of_week",
    "is_weekend",
    "is_peak_hour",
    "traffic_index_0_1",
    "rain_flag",
    "estimated_vehicle_speed_kmph",
    "stop_density_per_km",
    "expected_dwell_minutes",
    "estimated_signal_delay_minutes",
    ETA_TARGET,
]
ETA_CONTINUOUS_COLS = [
    "distance_to_next_stop_km",
    "traffic_index_0_1",
    "estimated_vehicle_speed_kmph",
    "stop_density_per_km",
    "expected_dwell_minutes",
    "estimated_signal_delay_minutes",
    ETA_TARGET,
]


@dataclass
class EtaEdaArtifacts:
    """Paths and summary metrics produced by the ETA EDA pipeline."""

    report_path: Path
    figures_dir: Path
    processed_dir: Path
    metrics: dict[str, object]


def _check_synthetic_and_leakage_signals(df: pd.DataFrame) -> dict[str, object]:
    """Inspect kinematic consistency, deterministic flags, and synthetic patterns."""
    kinematic_min = (df["distance_to_next_stop_km"] / df["estimated_vehicle_speed_kmph"]) * 60.0
    composite_min = kinematic_min + df["expected_dwell_minutes"] + df["estimated_signal_delay_minutes"]
    residual = df[ETA_TARGET] - composite_min

    ss_res = float((residual**2).sum())
    ss_tot = float(((df[ETA_TARGET] - df[ETA_TARGET].mean()) ** 2).sum())
    composite_r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float("nan")

    obs_dt = pd.to_datetime(df["observation_date"])
    dow_match_rate = float((obs_dt.dt.dayofweek == df["day_of_week"]).mean())
    weekend_match_rate = float(((df["day_of_week"] >= 5).astype(int) == df["is_weekend"]).mean())
    peak_hours = sorted(df.loc[df["is_peak_hour"] == 1, "hour"].unique().tolist())
    off_peak_hours = sorted(df.loc[df["is_peak_hour"] == 0, "hour"].unique().tolist())
    peak_overlap = sorted(set(peak_hours) & set(off_peak_hours))

    # Check if speed is strongly driven by traffic/rain/road_type
    speed_traffic_corr = float(df["estimated_vehicle_speed_kmph"].corr(df["traffic_index_0_1"]))
    traffic_peak_mean = float(df.loc[df["is_peak_hour"] == 1, "traffic_index_0_1"].mean())
    traffic_offpeak_mean = float(df.loc[df["is_peak_hour"] == 0, "traffic_index_0_1"].mean())

    return {
        "kinematic_only_pearson_r": round(float(kinematic_min.corr(df[ETA_TARGET])), 6),
        "composite_eta_pearson_r": round(float(composite_min.corr(df[ETA_TARGET])), 6),
        "composite_eta_mae_min": round(float(residual.abs().mean()), 4),
        "composite_eta_rmse_min": round(float(np.sqrt((residual**2).mean())), 4),
        "composite_eta_r2": round(composite_r2, 6),
        "residual_mean": round(float(residual.mean()), 4),
        "residual_std": round(float(residual.std(ddof=1)), 4),
        "residual_min": round(float(residual.min()), 4),
        "residual_max": round(float(residual.max()), 4),
        "obs_date_dow_exact_match_pct": round(dow_match_rate * 100.0, 2),
        "weekend_flag_exact_match_pct": round(weekend_match_rate * 100.0, 2),
        "peak_hours": peak_hours,
        "peak_offpeak_overlap_hours": peak_overlap,
        "speed_traffic_pearson_r": round(speed_traffic_corr, 4),
        "traffic_peak_mean": round(traffic_peak_mean, 4),
        "traffic_offpeak_mean": round(traffic_offpeak_mean, 4),
        "non_positive_distance_count": int((df["distance_to_next_stop_km"] <= 0).sum()),
        "non_positive_speed_count": int((df["estimated_vehicle_speed_kmph"] <= 0).sum()),
        "non_positive_target_count": int((df[ETA_TARGET] <= 0).sum()),
    }


def _plot_feature_distributions(df: pd.DataFrame, output_path: Path) -> None:
    """Plot distributions of numerical and categorical ETA features."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    ax_list = axes.ravel()

    hist_cols = [
        "distance_to_next_stop_km",
        "traffic_index_0_1",
        "estimated_vehicle_speed_kmph",
        "stop_density_per_km",
        "expected_dwell_minutes",
        "estimated_signal_delay_minutes",
        "hour",
    ]
    for idx, col in enumerate(hist_cols):
        bins = 24 if col == "hour" else 35
        sns.histplot(df[col], bins=bins, kde=(col != "hour"), ax=ax_list[idx], color="#0ea5e9", edgecolor="white")
        ax_list[idx].set_title(col, fontsize=10, fontweight="bold")

    sns.countplot(data=df, x="route_id", order=sorted(df["route_id"].unique()), ax=ax_list[7], color="#2563eb")
    ax_list[7].set_title("route_id counts", fontsize=10, fontweight="bold")

    sns.countplot(data=df, x="road_type", order=df["road_type"].value_counts().index, ax=ax_list[8], color="#10b981")
    ax_list[8].set_title("road_type counts", fontsize=10, fontweight="bold")

    fig.suptitle("ETA Dataset — Feature Distributions (Synthetic)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_route_comparisons(df: pd.DataFrame, output_path: Path) -> None:
    """Plot route-wise and road-type comparisons for ETA, speed, and traffic."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    route_order = sorted(df["route_id"].unique())

    sns.boxplot(data=df, x="route_id", y=ETA_TARGET, order=route_order, ax=axes[0], color="#3b82f6", fliersize=2)
    axes[0].set_title("Travel Time by Route", fontsize=11, fontweight="bold")

    sns.boxplot(data=df, x="route_id", y="estimated_vehicle_speed_kmph", order=route_order, ax=axes[1], color="#10b981", fliersize=2)
    axes[1].set_title("Estimated Speed by Route", fontsize=11, fontweight="bold")

    sns.boxplot(data=df, x="road_type", y=ETA_TARGET, order=["arterial", "collector", "local"], ax=axes[2], color="#f59e0b", fliersize=2)
    axes[2].set_title("Travel Time by Road Type", fontsize=11, fontweight="bold")

    fig.suptitle("ETA Dataset — Route & Road-Type Comparisons (Synthetic)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_relationships_and_formula(df: pd.DataFrame, output_path: Path) -> None:
    """Plot distance/speed/traffic relationships and kinematic composite ETA alignment."""
    sample = df.sample(n=min(4000, len(df)), random_state=42).copy()
    kinematic_min = (sample["distance_to_next_stop_km"] / sample["estimated_vehicle_speed_kmph"]) * 60.0
    sample["composite_eta_minutes"] = (
        kinematic_min + sample["expected_dwell_minutes"] + sample["estimated_signal_delay_minutes"]
    )
    sample["residual_minutes"] = sample[ETA_TARGET] - sample["composite_eta_minutes"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    sc1 = axes[0, 0].scatter(
        sample["distance_to_next_stop_km"],
        sample[ETA_TARGET],
        c=sample["traffic_index_0_1"],
        cmap="viridis",
        alpha=0.45,
        s=12,
    )
    plt.colorbar(sc1, ax=axes[0, 0], label="traffic_index_0_1")
    axes[0, 0].set_title("Distance vs. Actual Travel Time (colored by Traffic)", fontsize=10.5, fontweight="bold")
    axes[0, 0].set_xlabel("distance_to_next_stop_km")
    axes[0, 0].set_ylabel(ETA_TARGET)

    sc2 = axes[0, 1].scatter(
        sample["traffic_index_0_1"],
        sample["estimated_vehicle_speed_kmph"],
        c=sample["rain_flag"],
        cmap="coolwarm",
        alpha=0.45,
        s=12,
    )
    plt.colorbar(sc2, ax=axes[0, 1], label="rain_flag")
    axes[0, 1].set_title("Traffic Index vs. Estimated Vehicle Speed", fontsize=10.5, fontweight="bold")
    axes[0, 1].set_xlabel("traffic_index_0_1")
    axes[0, 1].set_ylabel("estimated_vehicle_speed_kmph")

    axes[1, 0].scatter(
        sample["composite_eta_minutes"],
        sample[ETA_TARGET],
        alpha=0.35,
        s=10,
        color="#2563eb",
    )
    max_val = max(sample["composite_eta_minutes"].max(), sample[ETA_TARGET].max())
    axes[1, 0].plot([0, max_val], [0, max_val], color="#dc2626", linestyle="--", linewidth=1.5, label="y = x")
    axes[1, 0].set_title("Composite Formula ETA vs. Actual Target", fontsize=10.5, fontweight="bold")
    axes[1, 0].set_xlabel("composite_eta_minutes = (dist/speed)*60 + dwell + signal")
    axes[1, 0].set_ylabel(ETA_TARGET)
    axes[1, 0].legend()

    sns.histplot(sample["residual_minutes"], bins=45, kde=True, ax=axes[1, 1], color="#7c3aed", edgecolor="white")
    axes[1, 1].axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.2)
    axes[1, 1].set_title("Residual (Actual - Composite Formula ETA)", fontsize=10.5, fontweight="bold")
    axes[1, 1].set_xlabel("residual_minutes")

    fig.suptitle("ETA Dataset — Physics Relationships & Leakage Diagnostic (Synthetic)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_eta_eda(repo_root: Path | None = None) -> EtaEdaArtifacts:
    """Run complete EDA for eta_training.csv and write reports, plots, and summary CSVs."""
    root = repo_root or resolve_repo_root()
    dataset_path = root / "data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/processed/eta_training.csv"
    figures_dir = root / "docs/ml/eda/eta"
    processed_dir = root / "data/processed"
    figures_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_path)

    # 1-5: Schema, nulls, duplicates, stats, outliers
    col_summary = build_column_summary(df)
    stats_df = compute_numeric_stats(df, ETA_NUMERIC_COLS)
    exact_dups = int(df.duplicated().sum())
    feature_dups = int(df.drop(columns=["record_id"]).duplicated().sum())

    # 6: Correlations
    pearson_corr = df[ETA_NUMERIC_COLS].corr(method="pearson").round(4)
    spearman_corr = df[ETA_NUMERIC_COLS].corr(method="spearman").round(4)

    # 7-8: Categorical and route/road_type aggregations
    route_summary = (
        df.groupby("route_id", as_index=False)
        .agg(
            rows=("record_id", "count"),
            mean_eta=(ETA_TARGET, "mean"),
            std_eta=(ETA_TARGET, "std"),
            mean_distance_km=("distance_to_next_stop_km", "mean"),
            mean_speed_kmph=("estimated_vehicle_speed_kmph", "mean"),
            mean_traffic=("traffic_index_0_1", "mean"),
        )
        .round(4)
    )
    road_summary = (
        df.groupby("road_type", as_index=False)
        .agg(
            rows=("record_id", "count"),
            mean_eta=(ETA_TARGET, "mean"),
            mean_speed_kmph=("estimated_vehicle_speed_kmph", "mean"),
            mean_traffic=("traffic_index_0_1", "mean"),
            mean_signal_delay=("estimated_signal_delay_minutes", "mean"),
        )
        .round(4)
    )

    # 9-10: Leakage & synthetic patterns
    checks = _check_synthetic_and_leakage_signals(df)

    # Derived analysis CSVs (read-only analysis outputs saved to data/processed/)
    col_summary.to_csv(processed_dir / "eda_eta_column_summary.csv", index=False)
    stats_df.to_csv(processed_dir / "eda_eta_numeric_stats.csv", index=False)
    pearson_corr.to_csv(processed_dir / "eda_eta_correlation_pearson.csv")
    spearman_corr.to_csv(processed_dir / "eda_eta_correlation_spearman.csv")
    route_summary.to_csv(processed_dir / "eda_eta_route_summary.csv", index=False)

    # Visualizations
    plot_target_distribution(
        df[ETA_TARGET],
        ETA_TARGET,
        "ETA Target Distribution (Synthetic)",
        figures_dir / "eta_target_distribution.png",
    )
    plot_correlation_heatmap(
        pearson_corr,
        "ETA Dataset — Pearson Correlation Heatmap (Synthetic)",
        figures_dir / "eta_correlation_heatmap.png",
    )
    _plot_feature_distributions(df, figures_dir / "eta_feature_distributions.png")
    plot_boxplots_grid(
        df,
        ETA_CONTINUOUS_COLS,
        "ETA Dataset — Continuous Feature & Target Outlier Boxplots (Synthetic)",
        figures_dir / "eta_outlier_boxplots.png",
    )
    _plot_route_comparisons(df, figures_dir / "eta_route_comparison.png")
    _plot_relationships_and_formula(df, figures_dir / "eta_relationships_and_formula.png")

    target_corr_table = (
        pd.DataFrame(
            {
                "feature": pearson_corr.index,
                "pearson_r_with_target": pearson_corr[ETA_TARGET].values,
                "spearman_rho_with_target": spearman_corr[ETA_TARGET].values,
            }
        )
        .sort_values("pearson_r_with_target", key=lambda s: s.abs(), ascending=False)
        .reset_index(drop=True)
    )

    report_path = root / "docs/ml/eda/eta_eda_report.md"
    report_lines = [
        "# ETA Dataset Exploratory Data Analysis (EDA)",
        "",
        "> **Synthetic Data Notice:** All findings below are derived from `data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/processed/eta_training.csv` (v1.0). All schedules, speeds, traffic indices, and travel times are synthetic.",
        "",
        "## 1. Dataset Overview & Data Quality",
        f"- **Rows:** `{len(df):,}`",
        f"- **Columns:** `{len(df.columns)}`",
        f"- **Target Variable:** `{ETA_TARGET}`",
        f"- **Missing Values (Total):** `{int(df.isna().sum().sum())}`",
        f"- **Exact Duplicate Rows:** `{exact_dups}`",
        f"- **Duplicate Rows (excluding `record_id`):** `{feature_dups}`",
        f"- **Observation Date Range:** `{df['observation_date'].min()}` to `{df['observation_date'].max()}` (`{df['observation_date'].nunique()}` unique dates)",
        "",
        "## 2. Column-Wise Schema Summary",
        format_markdown_table(col_summary),
        "",
        "## 3. Numerical Statistical Summary & Outliers",
        format_markdown_table(stats_df),
        "",
        "## 4. Target Correlations (Pearson & Spearman)",
        format_markdown_table(target_corr_table),
        "",
        "## 5. Route-Wise & Road-Type Summaries",
        "### Route-Wise Summary",
        format_markdown_table(route_summary),
        "",
        "### Road-Type Summary",
        format_markdown_table(road_summary),
        "",
        "## 6. Leakage & Synthetic Pattern Diagnostics",
        f"- **Kinematic term `(distance / speed) * 60` Pearson r with target:** `{checks['kinematic_only_pearson_r']}`",
        f"- **Composite formula `(distance / speed) * 60 + expected_dwell + estimated_signal_delay` vs. target:**",
        f"  - Pearson `r`: `{checks['composite_eta_pearson_r']}`",
        f"  - `R^2`: `{checks['composite_eta_r2']}`",
        f"  - `MAE`: `{checks['composite_eta_mae_min']}` min | `RMSE`: `{checks['composite_eta_rmse_min']}` min",
        f"  - Residual (`actual - composite`): mean `{checks['residual_mean']}`, std `{checks['residual_std']}`, range `[{checks['residual_min']}, {checks['residual_max']}]`",
        f"- **`observation_date` vs. `day_of_week` consistency:** `{checks['obs_date_dow_exact_match_pct']}%`",
        f"- **`is_weekend` vs. `day_of_week >= 5` consistency:** `{checks['weekend_flag_exact_match_pct']}%`",
        f"- **Peak hours (`is_peak_hour == 1`):** `{checks['peak_hours']}` (overlap with off-peak: `{checks['peak_offpeak_overlap_hours']}`)",
        f"- **`estimated_vehicle_speed_kmph` vs. `traffic_index_0_1` Pearson `r`:** `{checks['speed_traffic_pearson_r']}`",
        f"- **Mean `traffic_index_0_1` (peak vs. off-peak):** `{checks['traffic_peak_mean']}` vs. `{checks['traffic_offpeak_mean']}`",
        "",
        "## 7. Generated Visualizations",
        "- `docs/ml/eda/eta/eta_target_distribution.png`",
        "- `docs/ml/eda/eta/eta_correlation_heatmap.png`",
        "- `docs/ml/eda/eta/eta_feature_distributions.png`",
        "- `docs/ml/eda/eta/eta_outlier_boxplots.png`",
        "- `docs/ml/eda/eta/eta_route_comparison.png`",
        "- `docs/ml/eda/eta/eta_relationships_and_formula.png`",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return EtaEdaArtifacts(
        report_path=report_path,
        figures_dir=figures_dir,
        processed_dir=processed_dir,
        metrics={
            "rows": int(len(df)),
            "cols": int(len(df.columns)),
            "nulls": int(df.isna().sum().sum()),
            "exact_dups": exact_dups,
            "feature_dups": feature_dups,
            **checks,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run EDA on MOVIQ ETA dataset.")
    parser.add_argument("--repo-root", type=Path, default=None, help="Path to MOVIQ repository root.")
    args = parser.parse_args()
    artifacts = run_eta_eda(args.repo_root)
    print(f"ETA EDA report written to: {artifacts.report_path}")
    print("Metrics:", artifacts.metrics)
