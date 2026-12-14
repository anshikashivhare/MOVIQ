"""Shared statistical and plotting utilities for MOVIQ EDA modules."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


def resolve_repo_root(start_path: Path | None = None) -> Path:
    """Locate the MOVIQ repository root containing the data/ and backend/ directories."""
    current = (start_path or Path(__file__)).resolve()
    for parent in [current, *current.parents]:
        if (parent / "data").is_dir() and (parent / "backend").is_dir():
            return parent
    raise FileNotFoundError("Could not locate MOVIQ repository root.")


def build_column_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a per-column schema, null, cardinality, and sample summary table."""
    rows = []
    n_rows = len(df)
    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        n_unique = int(series.nunique(dropna=True))
        sample_vals = series.dropna().unique()[:3].tolist()
        rows.append(
            {
                "column": col,
                "dtype": str(series.dtype),
                "non_null_count": int(n_rows - null_count),
                "null_count": null_count,
                "null_pct": round((null_count / n_rows) * 100.0, 4) if n_rows else 0.0,
                "n_unique": n_unique,
                "sample_values": ", ".join(str(v) for v in sample_vals),
            }
        )
    return pd.DataFrame(rows)


def compute_numeric_stats(df: pd.DataFrame, numeric_cols: Iterable[str]) -> pd.DataFrame:
    """Compute descriptive statistics and IQR/z-score outlier metrics for numeric columns."""
    rows = []
    for col in numeric_cols:
        s = df[col].dropna().astype(float)
        if s.empty:
            continue
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        iqr_outliers = int(((s < lower_fence) | (s > upper_fence)).sum())
        std = float(s.std(ddof=1))
        if std > 0:
            z_outliers = int((((s - float(s.mean())).abs() / std) > 3.0).sum())
        else:
            z_outliers = 0
        rows.append(
            {
                "column": col,
                "count": int(s.count()),
                "mean": round(float(s.mean()), 4),
                "std": round(std, 4),
                "min": round(float(s.min()), 4),
                "p01": round(float(s.quantile(0.01)), 4),
                "q25": round(q1, 4),
                "median": round(float(s.median()), 4),
                "q75": round(q3, 4),
                "p99": round(float(s.quantile(0.99)), 4),
                "max": round(float(s.max()), 4),
                "skewness": round(float(s.skew()), 4),
                "kurtosis": round(float(s.kurtosis()), 4),
                "iqr": round(iqr, 4),
                "iqr_lower_fence": round(lower_fence, 4),
                "iqr_upper_fence": round(upper_fence, 4),
                "iqr_outlier_count": iqr_outliers,
                "iqr_outlier_pct": round((iqr_outliers / len(s)) * 100.0, 3),
                "z3_outlier_count": z_outliers,
            }
        )
    return pd.DataFrame(rows)


def plot_correlation_heatmap(
    corr_df: pd.DataFrame,
    title: str,
    output_path: Path,
    figsize: tuple[int, int] = (12, 9),
) -> None:
    """Render and save a clean annotated correlation heatmap."""
    fig, ax = plt.subplots(figsize=figsize)
    mask = np.triu(np.ones_like(corr_df, dtype=bool), k=1)
    sns.heatmap(
        corr_df,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=False,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    plt.xticks(rotation=35, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_boxplots_grid(
    df: pd.DataFrame,
    columns: list[str],
    title: str,
    output_path: Path,
    ncols: int = 3,
) -> None:
    """Render a multi-panel grid of horizontal boxplots for outlier inspection."""
    nrows = int(np.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.2 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, col in enumerate(columns):
        ax = axes_flat[idx]
        sns.boxplot(x=df[col].dropna(), ax=ax, color="#3b82f6", fliersize=2.5)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel("")
    for idx in range(len(columns), len(axes_flat)):
        axes_flat[idx].axis("off")
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_target_distribution(
    series: pd.Series,
    target_name: str,
    title: str,
    output_path: Path,
    discrete: bool = False,
) -> None:
    """Render a combined histogram+KDE and boxplot for a target variable."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    if discrete:
        sns.histplot(series, bins=40, kde=True, ax=axes[0], color="#2563eb", edgecolor="white")
    else:
        sns.histplot(series, bins=45, kde=True, ax=axes[0], color="#2563eb", edgecolor="white")
    axes[0].axvline(series.mean(), color="#dc2626", linestyle="--", linewidth=1.5, label=f"Mean: {series.mean():.2f}")
    axes[0].axvline(series.median(), color="#16a34a", linestyle="-.", linewidth=1.5, label=f"Median: {series.median():.2f}")
    axes[0].set_title(f"{target_name} Histogram & KDE", fontsize=11, fontweight="bold")
    axes[0].set_xlabel(target_name)
    axes[0].set_ylabel("Count")
    axes[0].legend()

    sns.boxplot(x=series, ax=axes[1], color="#60a5fa", fliersize=2.5)
    axes[1].set_title(f"{target_name} Boxplot", fontsize=11, fontweight="bold")
    axes[1].set_xlabel(target_name)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def format_markdown_table(df: pd.DataFrame) -> str:
    """Convert a DataFrame into a GitHub-flavored Markdown table without extra dependencies."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [str(row[c]).replace("|", "\\|") for c in df.columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
