"""Reusable Exploratory Data Analysis (EDA) module for the MOVIQ Passenger Demand dataset."""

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

DEMAND_TARGET = "passenger_boardings_in_hour"
DEMAND_NUMERIC_COLS = [
    "hour",
    "day_of_week",
    "is_weekend",
    "is_peak_hour",
    "rain_flag",
    "special_event_flag",
    "temperature_c",
    "scheduled_bus_frequency_per_hour",
    DEMAND_TARGET,
]
DEMAND_CONTINUOUS_BOXPLOT_COLS = [
    "temperature_c",
    "scheduled_bus_frequency_per_hour",
    DEMAND_TARGET,
]


@dataclass
class DemandEdaArtifacts:
    """Paths and summary metrics produced by the Passenger Demand EDA pipeline."""

    report_path: Path
    figures_dir: Path
    processed_dir: Path
    metrics: dict[str, object]


def _check_synthetic_and_quality_signals(
    df: pd.DataFrame,
    stops_df: pd.DataFrame,
    route_stops_df: pd.DataFrame,
) -> dict[str, object]:
    """Check deterministic flags, duplicates, stop-area consistency, and route mapping coverage."""
    feature_cols_excl_id = [c for c in df.columns if c != "record_id"]
    feature_cols_excl_id_target = [c for c in df.columns if c not in {"record_id", DEMAND_TARGET}]

    dup_excl_id = int(df.duplicated(subset=feature_cols_excl_id).sum())
    dup_features_only = int(df.duplicated(subset=feature_cols_excl_id_target).sum())

    # Check whether stop_id <-> area_label matches raw/stops.csv 1:1
    merged_stops = df[["stop_id", "area_label"]].drop_duplicates().merge(
        stops_df[["stop_id", "area_label"]],
        on="stop_id",
        how="outer",
        suffixes=("_dem", "_raw"),
    )
    stop_area_mismatch_count = int((merged_stops["area_label_dem"] != merged_stops["area_label_raw"]).sum())

    weekend_match_rate = float(((df["day_of_week"] >= 5).astype(int) == df["is_weekend"]).mean())
    peak_hours = sorted(df.loc[df["is_peak_hour"] == 1, "hour"].unique().tolist())
    off_peak_hours = sorted(df.loc[df["is_peak_hour"] == 0, "hour"].unique().tolist())
    peak_overlap = sorted(set(peak_hours) & set(off_peak_hours))

    mapped_stops = set(route_stops_df["stop_id"].unique())
    demand_stops = set(df["stop_id"].unique())
    mapped_rows = int(df["stop_id"].isin(mapped_stops).sum())

    return {
        "exact_dups": int(df.duplicated().sum()),
        "dups_excl_record_id": dup_excl_id,
        "dups_on_feature_keys_only": dup_features_only,
        "stop_area_mismatch_count": stop_area_mismatch_count,
        "weekend_flag_exact_match_pct": round(weekend_match_rate * 100.0, 2),
        "peak_hours": peak_hours,
        "peak_offpeak_overlap_hours": peak_overlap,
        "zero_target_count": int((df[DEMAND_TARGET] == 0).sum()),
        "negative_target_count": int((df[DEMAND_TARGET] < 0).sum()),
        "unique_stops_in_demand": len(demand_stops),
        "stops_mapped_in_route_stops": len(demand_stops & mapped_stops),
        "rows_with_route_mapping": mapped_rows,
        "rows_without_route_mapping": int(len(df) - mapped_rows),
        "peak_mean_demand": round(float(df.loc[df["is_peak_hour"] == 1, DEMAND_TARGET].mean()), 4),
        "offpeak_mean_demand": round(float(df.loc[df["is_peak_hour"] == 0, DEMAND_TARGET].mean()), 4),
        "weekday_mean_demand": round(float(df.loc[df["is_weekend"] == 0, DEMAND_TARGET].mean()), 4),
        "weekend_mean_demand": round(float(df.loc[df["is_weekend"] == 1, DEMAND_TARGET].mean()), 4),
        "event_mean_demand": round(float(df.loc[df["special_event_flag"] == 1, DEMAND_TARGET].mean()), 4),
        "non_event_mean_demand": round(float(df.loc[df["special_event_flag"] == 0, DEMAND_TARGET].mean()), 4),
        "rain_mean_demand": round(float(df.loc[df["rain_flag"] == 1, DEMAND_TARGET].mean()), 4),
        "dry_mean_demand": round(float(df.loc[df["rain_flag"] == 0, DEMAND_TARGET].mean()), 4),
    }


def _plot_feature_distributions(df: pd.DataFrame, output_path: Path) -> None:
    """Plot distributions of numerical, binary, and categorical demand features."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    ax_list = axes.ravel()

    sns.histplot(df["hour"], bins=24, ax=ax_list[0], color="#0ea5e9", edgecolor="white")
    ax_list[0].set_title("hour distribution", fontsize=10, fontweight="bold")

    sns.histplot(df["temperature_c"], bins=30, kde=True, ax=ax_list[1], color="#f97316", edgecolor="white")
    ax_list[1].set_title("temperature_c distribution", fontsize=10, fontweight="bold")

    sns.countplot(data=df, x="scheduled_bus_frequency_per_hour", ax=ax_list[2], color="#2563eb")
    ax_list[2].set_title("scheduled_bus_frequency_per_hour", fontsize=10, fontweight="bold")

    sns.countplot(data=df, x="day_of_week", ax=ax_list[3], color="#10b981")
    ax_list[3].set_title("day_of_week counts (0=Mon..6=Sun)", fontsize=10, fontweight="bold")

    flag_rates = pd.Series(
        {
            "is_weekend": df["is_weekend"].mean() * 100,
            "is_peak_hour": df["is_peak_hour"].mean() * 100,
            "rain_flag": df["rain_flag"].mean() * 100,
            "special_event_flag": df["special_event_flag"].mean() * 100,
        }
    )
    flag_rates.plot(kind="bar", ax=ax_list[4], color="#6366f1")
    ax_list[4].set_title("Binary Flag Positive Rates (%)", fontsize=10, fontweight="bold")
    ax_list[4].set_ylabel("Percentage (%)")
    ax_list[4].tick_params(axis="x", rotation=20)

    area_counts = df["area_label"].value_counts().sort_values()
    area_counts.plot(kind="barh", ax=ax_list[5], color="#0d9488")
    ax_list[5].set_title("Row Counts by area_label", fontsize=10, fontweight="bold")

    fig.suptitle("Passenger Demand Dataset — Feature Distributions (Synthetic)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_hourly_trends(df: pd.DataFrame, output_path: Path) -> None:
    """Plot hourly demand trends overall and segmented by weekday/weekend."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    hourly_overall = df.groupby("hour", as_index=False)[DEMAND_TARGET].agg(["mean", "median", "std"]).reset_index()
    axes[0].plot(hourly_overall["hour"], hourly_overall["mean"], marker="o", color="#2563eb", label="Mean")
    axes[0].plot(hourly_overall["hour"], hourly_overall["median"], marker="s", linestyle="--", color="#16a34a", label="Median")
    axes[0].fill_between(
        hourly_overall["hour"],
        np.maximum(0, hourly_overall["mean"] - hourly_overall["std"]),
        hourly_overall["mean"] + hourly_overall["std"],
        alpha=0.18,
        color="#60a5fa",
        label="±1 SD",
    )
    axes[0].set_title("Hourly Demand Trend (Overall)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Hour of Day")
    axes[0].set_ylabel(DEMAND_TARGET)
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].legend()

    hourly_wknd = df.groupby(["hour", "is_weekend"], as_index=False)[DEMAND_TARGET].mean()
    for flag, label, color in [(0, "Weekday (is_weekend=0)", "#2563eb"), (1, "Weekend (is_weekend=1)", "#dc2626")]:
        sub = hourly_wknd[hourly_wknd["is_weekend"] == flag]
        axes[1].plot(sub["hour"], sub[DEMAND_TARGET], marker="o", color=color, label=label)
    axes[1].set_title("Hourly Demand: Weekday vs. Weekend", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Hour of Day")
    axes[1].set_ylabel(f"Mean {DEMAND_TARGET}")
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].legend()

    fig.suptitle("Passenger Demand — Hourly & Peak/Off-Peak Trends (Synthetic)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_weekday_trends(df: pd.DataFrame, output_path: Path) -> None:
    """Plot weekday demand patterns and peak/off-peak interaction."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    day_labels = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
    plot_df = df.copy()
    plot_df["day_name"] = plot_df["day_of_week"].map(day_labels)
    order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    sns.boxplot(data=plot_df, x="day_name", y=DEMAND_TARGET, order=order, ax=axes[0], color="#3b82f6", fliersize=2)
    axes[0].set_title("Demand Distribution by Day of Week", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Day of Week")

    sns.barplot(
        data=plot_df,
        x="day_name",
        y=DEMAND_TARGET,
        hue="is_peak_hour",
        order=order,
        ax=axes[1],
        palette={0: "#94a3b8", 1: "#ef4444"},
    )
    axes[1].set_title("Mean Demand by Day & Peak Status", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Day of Week")
    axes[1].legend(title="is_peak_hour")

    fig.suptitle("Passenger Demand — Weekday & Peak/Off-Peak Patterns (Synthetic)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_route_and_stop_comparisons(
    df: pd.DataFrame,
    mapped_route_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot area-level, top/bottom stop-level, and mapped-route demand comparisons."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))

    area_means = df.groupby("area_label")[DEMAND_TARGET].mean().sort_values()
    area_means.plot(kind="barh", ax=axes[0], color="#0ea5e9")
    axes[0].set_title("Mean Demand by Area (All 16 Areas)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel(f"Mean {DEMAND_TARGET}")

    stop_means = df.groupby("stop_id")[DEMAND_TARGET].mean().sort_values()
    top_bottom = pd.concat([stop_means.head(6), stop_means.tail(6)])
    top_bottom.plot(kind="barh", ax=axes[1], color=["#94a3b8"] * 6 + ["#2563eb"] * 6)
    axes[1].set_title("Top 6 vs. Bottom 6 Stops by Mean Demand", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel(f"Mean {DEMAND_TARGET}")

    route_order = sorted(mapped_route_df["route_id"].unique())
    sns.boxplot(
        data=mapped_route_df,
        x="route_id",
        y=DEMAND_TARGET,
        order=route_order,
        ax=axes[2],
        color="#10b981",
        fliersize=2,
    )
    axes[2].set_title("Mapped-Stop Demand by Route\n(15/36 stops via route_stops.csv)", fontsize=10.5, fontweight="bold")
    axes[2].set_xlabel("route_id (subset)")

    fig.suptitle("Passenger Demand — Area, Stop, and Mapped-Route Comparisons (Synthetic)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_relationships(df: pd.DataFrame, output_path: Path) -> None:
    """Plot demand relationships with bus frequency, weather, special events, and temperature."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    sns.boxplot(
        data=df,
        x="scheduled_bus_frequency_per_hour",
        y=DEMAND_TARGET,
        ax=axes[0, 0],
        color="#3b82f6",
        fliersize=2,
    )
    axes[0, 0].set_title("Scheduled Bus Frequency vs. Demand", fontsize=10.5, fontweight="bold")

    sns.boxplot(
        data=df,
        x="special_event_flag",
        y=DEMAND_TARGET,
        hue="is_peak_hour",
        ax=axes[0, 1],
        palette={0: "#94a3b8", 1: "#ef4444"},
        fliersize=2,
    )
    axes[0, 1].set_title("Special Event & Peak Hour vs. Demand", fontsize=10.5, fontweight="bold")

    sns.boxplot(
        data=df,
        x="rain_flag",
        y=DEMAND_TARGET,
        hue="is_peak_hour",
        ax=axes[1, 0],
        palette={0: "#60a5fa", 1: "#1d4ed8"},
        fliersize=2,
    )
    axes[1, 0].set_title("Rain Flag & Peak Hour vs. Demand", fontsize=10.5, fontweight="bold")

    sample = df.sample(n=min(4000, len(df)), random_state=42)
    axes[1, 1].scatter(sample["temperature_c"], sample[DEMAND_TARGET], alpha=0.3, s=10, color="#f97316")
    axes[1, 1].set_title("Temperature (C) vs. Demand", fontsize=10.5, fontweight="bold")
    axes[1, 1].set_xlabel("temperature_c")
    axes[1, 1].set_ylabel(DEMAND_TARGET)

    fig.suptitle("Passenger Demand — Feature Relationships (Synthetic)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_demand_eda(repo_root: Path | None = None) -> DemandEdaArtifacts:
    """Run complete EDA for passenger_demand_training.csv and write reports, plots, and summary CSVs."""
    root = repo_root or resolve_repo_root()
    base = root / "data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset"
    figures_dir = root / "docs/ml/eda/demand"
    processed_dir = root / "data/processed"
    figures_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(base / "processed/passenger_demand_training.csv")
    stops_df = pd.read_csv(base / "raw/stops.csv")
    route_stops_df = pd.read_csv(base / "raw/route_stops.csv")
    routes_df = pd.read_csv(base / "raw/routes.csv")

    col_summary = build_column_summary(df)
    stats_df = compute_numeric_stats(df, DEMAND_NUMERIC_COLS)
    pearson_corr = df[DEMAND_NUMERIC_COLS].corr(method="pearson").round(4)
    spearman_corr = df[DEMAND_NUMERIC_COLS].corr(method="spearman").round(4)

    hourly_summary = (
        df.groupby("hour", as_index=False)
        .agg(
            rows=("record_id", "count"),
            mean_demand=(DEMAND_TARGET, "mean"),
            median_demand=(DEMAND_TARGET, "median"),
            std_demand=(DEMAND_TARGET, "std"),
            max_demand=(DEMAND_TARGET, "max"),
        )
        .round(4)
    )
    weekday_summary = (
        df.groupby("day_of_week", as_index=False)
        .agg(
            rows=("record_id", "count"),
            mean_demand=(DEMAND_TARGET, "mean"),
            median_demand=(DEMAND_TARGET, "median"),
            std_demand=(DEMAND_TARGET, "std"),
        )
        .round(4)
    )
    stop_summary = (
        df.groupby(["stop_id", "area_label"], as_index=False)
        .agg(
            rows=("record_id", "count"),
            mean_demand=(DEMAND_TARGET, "mean"),
            median_demand=(DEMAND_TARGET, "median"),
            max_demand=(DEMAND_TARGET, "max"),
            mean_bus_freq=("scheduled_bus_frequency_per_hour", "mean"),
        )
        .sort_values("mean_demand", ascending=False)
        .round(4)
    )

    # Mapped route-wise analysis (explicitly scoped to the 15 stops in raw/route_stops.csv)
    mapped_route_df = df.merge(route_stops_df[["stop_id", "route_id"]], on="stop_id", how="inner").merge(
        routes_df[["route_id", "route_name"]], on="route_id", how="left"
    )
    route_summary = (
        mapped_route_df.groupby(["route_id", "route_name"], as_index=False)
        .agg(
            mapped_stop_count=("stop_id", "nunique"),
            joined_rows=("record_id", "count"),
            mean_demand=(DEMAND_TARGET, "mean"),
            median_demand=(DEMAND_TARGET, "median"),
            max_demand=(DEMAND_TARGET, "max"),
        )
        .round(4)
    )

    checks = _check_synthetic_and_quality_signals(df, stops_df, route_stops_df)

    # Inspect duplicate feature rows (excluding record_id)
    feat_cols_no_id = [c for c in df.columns if c != "record_id"]
    dup_rows_sample = df[df.duplicated(subset=feat_cols_no_id, keep=False)].sort_values(feat_cols_no_id)

    # Save derived analysis CSVs
    col_summary.to_csv(processed_dir / "eda_demand_column_summary.csv", index=False)
    stats_df.to_csv(processed_dir / "eda_demand_numeric_stats.csv", index=False)
    pearson_corr.to_csv(processed_dir / "eda_demand_correlation_pearson.csv")
    spearman_corr.to_csv(processed_dir / "eda_demand_correlation_spearman.csv")
    hourly_summary.to_csv(processed_dir / "eda_demand_hourly_summary.csv", index=False)
    weekday_summary.to_csv(processed_dir / "eda_demand_weekday_summary.csv", index=False)
    stop_summary.to_csv(processed_dir / "eda_demand_stop_summary.csv", index=False)
    route_summary.to_csv(processed_dir / "eda_demand_route_mapped_summary.csv", index=False)

    # Visualizations
    plot_target_distribution(
        df[DEMAND_TARGET],
        DEMAND_TARGET,
        "Passenger Demand Target Distribution (Synthetic)",
        figures_dir / "demand_target_distribution.png",
        discrete=True,
    )
    plot_correlation_heatmap(
        pearson_corr,
        "Passenger Demand Dataset — Pearson Correlation Heatmap (Synthetic)",
        figures_dir / "demand_correlation_heatmap.png",
    )
    _plot_feature_distributions(df, figures_dir / "demand_feature_distributions.png")
    plot_boxplots_grid(
        df,
        DEMAND_CONTINUOUS_BOXPLOT_COLS,
        "Passenger Demand Dataset — Outlier Boxplots (Synthetic)",
        figures_dir / "demand_outlier_boxplots.png",
        ncols=3,
    )
    _plot_hourly_trends(df, figures_dir / "demand_hourly_trends.png")
    _plot_weekday_trends(df, figures_dir / "demand_weekday_trends.png")
    _plot_route_and_stop_comparisons(df, mapped_route_df, figures_dir / "demand_route_and_stop_comparison.png")
    _plot_feature_relationships(df, figures_dir / "demand_feature_relationships.png")

    target_corr_table = (
        pd.DataFrame(
            {
                "feature": pearson_corr.index,
                "pearson_r_with_target": pearson_corr[DEMAND_TARGET].values,
                "spearman_rho_with_target": spearman_corr[DEMAND_TARGET].values,
            }
        )
        .sort_values("pearson_r_with_target", key=lambda s: s.abs(), ascending=False)
        .reset_index(drop=True)
    )

    report_path = root / "docs/ml/eda/demand_eda_report.md"
    report_lines = [
        "# Passenger Demand Dataset Exploratory Data Analysis (EDA)",
        "",
        "> **Synthetic Data Notice:** All findings below are derived from `data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/processed/passenger_demand_training.csv` (v1.0). All boarding counts, frequencies, and weather indicators are synthetic.",
        "",
        "## 1. Dataset Overview & Data Quality",
        f"- **Rows:** `{len(df):,}`",
        f"- **Columns:** `{len(df.columns)}`",
        f"- **Target Variable:** `{DEMAND_TARGET}`",
        f"- **Missing Values (Total):** `{int(df.isna().sum().sum())}`",
        f"- **Exact Duplicate Rows:** `{checks['exact_dups']}`",
        f"- **Duplicate Rows (excluding `record_id`):** `{checks['dups_excl_record_id']}`",
        f"- **Duplicate Rows on Feature Keys Only (same features excl. `record_id` & target):** `{checks['dups_on_feature_keys_only']}`",
        f"- **`stop_id` <-> `area_label` mismatches vs. `raw/stops.csv`:** `{checks['stop_area_mismatch_count']}`",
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
        "## 5. Peak, Off-Peak, Weekday & Event Patterns",
        f"- **Peak vs. Off-Peak Mean Demand:** `{checks['peak_mean_demand']}` vs. `{checks['offpeak_mean_demand']}`",
        f"- **Weekday vs. Weekend Mean Demand:** `{checks['weekday_mean_demand']}` vs. `{checks['weekend_mean_demand']}`",
        f"- **Special Event vs. Non-Event Mean Demand:** `{checks['event_mean_demand']}` vs. `{checks['non_event_mean_demand']}`",
        f"- **Rain vs. Dry Mean Demand:** `{checks['rain_mean_demand']}` vs. `{checks['dry_mean_demand']}`",
        f"- **Peak hours (`is_peak_hour == 1`):** `{checks['peak_hours']}` (overlap with off-peak: `{checks['peak_offpeak_overlap_hours']}`)",
        "",
        "### Hourly Summary",
        format_markdown_table(hourly_summary),
        "",
        "### Day-of-Week Summary",
        format_markdown_table(weekday_summary),
        "",
        "## 6. Stop-Wise & Route-Wise Coverage Notes",
        f"- **Unique `stop_id` in demand dataset:** `{checks['unique_stops_in_demand']}`",
        f"- **Stops mapped in `raw/route_stops.csv`:** `{checks['stops_mapped_in_route_stops']}` of `{checks['unique_stops_in_demand']}` (`{checks['rows_with_route_mapping']:,}` rows mapped; `{checks['rows_without_route_mapping']:,}` rows belong to 21 stops absent from `route_stops.csv`, and 8 stops serve multiple routes).",
        "",
        "### Top 10 Stops by Mean Demand",
        format_markdown_table(stop_summary.head(10)),
        "",
        "### Route-Wise Summary (Subset of 15 Mapped Stops via `raw/route_stops.csv`)",
        format_markdown_table(route_summary),
        "",
        "## 7. Duplicate Records (Excluding `record_id`)",
        format_markdown_table(dup_rows_sample) if not dup_rows_sample.empty else "None.",
        "",
        "## 8. Generated Visualizations",
        "- `docs/ml/eda/demand/demand_target_distribution.png`",
        "- `docs/ml/eda/demand/demand_correlation_heatmap.png`",
        "- `docs/ml/eda/demand/demand_feature_distributions.png`",
        "- `docs/ml/eda/demand/demand_outlier_boxplots.png`",
        "- `docs/ml/eda/demand/demand_hourly_trends.png`",
        "- `docs/ml/eda/demand/demand_weekday_trends.png`",
        "- `docs/ml/eda/demand/demand_route_and_stop_comparison.png`",
        "- `docs/ml/eda/demand/demand_feature_relationships.png`",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return DemandEdaArtifacts(
        report_path=report_path,
        figures_dir=figures_dir,
        processed_dir=processed_dir,
        metrics={
            "rows": int(len(df)),
            "cols": int(len(df.columns)),
            "nulls": int(df.isna().sum().sum()),
            **checks,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run EDA on MOVIQ Passenger Demand dataset.")
    parser.add_argument("--repo-root", type=Path, default=None, help="Path to MOVIQ repository root.")
    args = parser.parse_args()
    artifacts = run_demand_eda(args.repo_root)
    print(f"Demand EDA report written to: {artifacts.report_path}")
    print("Metrics:", artifacts.metrics)
