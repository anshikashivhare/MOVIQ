"""Shared helpers for MOVIQ Phase 5 feature importance and validation error analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

sns.set_theme(style="whitegrid", context="notebook")


def load_validation_dataframe(raw_csv_path: Path, split_indices_path: Path) -> pd.DataFrame:
    """Load exact validation split rows from the original dataset using saved split indices."""
    raw_df = pd.read_csv(raw_csv_path)
    split_df = pd.read_csv(split_indices_path)
    val_ids = split_df.loc[split_df["split"] == "val", "record_id"]
    return raw_df.set_index("record_id").loc[val_ids].reset_index()


def extract_feature_importances(
    bundle: dict[str, object],
    categorical_prefixes: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per_encoded_feature_df, grouped_source_feature_df) sorted descending."""
    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    names = preprocessor.get_feature_names_out().tolist()
    importances = model.feature_importances_

    encoded_df = (
        pd.DataFrame({"feature": names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    encoded_df["rank"] = np.arange(1, len(encoded_df) + 1)
    encoded_df["importance_pct"] = (encoded_df["importance"] * 100.0).round(3)
    encoded_df["cumulative_pct"] = (encoded_df["importance"].cumsum() * 100.0).round(3)
    encoded_df["importance"] = encoded_df["importance"].round(6)
    encoded_df = encoded_df[["rank", "feature", "importance", "importance_pct", "cumulative_pct"]]

    def _source_group(col_name: str) -> str:
        for prefix in categorical_prefixes:
            if col_name.startswith(f"{prefix}_"):
                return prefix
        return col_name

    grouped_df = encoded_df.copy()
    grouped_df["source_feature"] = grouped_df["feature"].map(_source_group)
    grouped_df = (
        grouped_df.groupby("source_feature", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    grouped_df["rank"] = np.arange(1, len(grouped_df) + 1)
    grouped_df["importance_pct"] = (grouped_df["importance"] * 100.0).round(3)
    grouped_df["importance"] = grouped_df["importance"].round(6)
    grouped_df = grouped_df[["rank", "source_feature", "importance", "importance_pct"]]

    return encoded_df, grouped_df


def attach_error_columns(df: pd.DataFrame, actual_col: str, pred_col: str = "predicted") -> pd.DataFrame:
    """Add signed_error = actual - predicted and abs_error = |actual - predicted|."""
    out = df.copy()
    out["signed_error"] = out[actual_col].astype(float) - out[pred_col].astype(float)
    out["abs_error"] = out["signed_error"].abs()
    return out


def summarize_overall_errors(df: pd.DataFrame, actual_col: str, pred_col: str = "predicted") -> dict[str, float]:
    """Compute overall accuracy and signed/absolute error distribution metrics."""
    y_true = df[actual_col].to_numpy(dtype=float)
    y_pred = df[pred_col].to_numpy(dtype=float)
    signed = y_true - y_pred
    abs_err = np.abs(signed)
    return {
        "n_rows": int(len(df)),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mean_signed_error": round(float(np.mean(signed)), 4),
        "median_abs_error": round(float(np.median(abs_err)), 4),
        "p90_abs_error": round(float(np.percentile(abs_err, 90)), 4),
        "p95_abs_error": round(float(np.percentile(abs_err, 95)), 4),
        "max_abs_error": round(float(np.max(abs_err)), 4),
    }


def summarize_grouped_errors(
    df: pd.DataFrame,
    group_col: str,
    actual_col: str,
    pred_col: str = "predicted",
) -> pd.DataFrame:
    """Compute error metrics grouped by a categorical or binned column."""
    rows = []
    for key, sub in df.groupby(group_col, observed=False):
        y_true = sub[actual_col].to_numpy(dtype=float)
        y_pred = sub[pred_col].to_numpy(dtype=float)
        signed = y_true - y_pred
        abs_err = np.abs(signed)
        rows.append(
            {
                group_col: key,
                "count": int(len(sub)),
                "mean_actual": round(float(np.mean(y_true)), 4),
                "mean_pred": round(float(np.mean(y_pred)), 4),
                "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
                "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
                "mean_signed_error": round(float(np.mean(signed)), 4),
                "p95_abs_error": round(float(np.percentile(abs_err, 95)), 4),
            }
        )
    return pd.DataFrame(rows)


def plot_actual_vs_pred_and_residuals(
    panels: list[tuple[str, pd.DataFrame, str]],
    title: str,
    output_path: Path,
) -> None:
    """Render Actual vs. Predicted, Residual vs. Predicted, and Residual Histogram per panel."""
    nrows = len(panels)
    fig, axes = plt.subplots(nrows, 3, figsize=(16, 4.6 * nrows), squeeze=False)

    for row_idx, (label, df, actual_col) in enumerate(panels):
        y_true = df[actual_col].to_numpy(dtype=float)
        y_pred = df["predicted"].to_numpy(dtype=float)
        res = df["signed_error"].to_numpy(dtype=float)

        ax0, ax1, ax2 = axes[row_idx]
        ax0.scatter(y_pred, y_true, alpha=0.32, s=10, color="#2563eb")
        lim_max = max(float(np.max(y_true)), float(np.max(y_pred)))
        lim_min = min(float(np.min(y_true)), float(np.min(y_pred)))
        ax0.plot([lim_min, lim_max], [lim_min, lim_max], color="#dc2626", linestyle="--", linewidth=1.4, label="y = x")
        ax0.set_title(f"{label}: Actual vs. Predicted", fontsize=10.5, fontweight="bold")
        ax0.set_xlabel("Predicted")
        ax0.set_ylabel("Actual")
        ax0.legend()

        ax1.scatter(y_pred, res, alpha=0.32, s=10, color="#7c3aed")
        ax1.axhline(0.0, color="#dc2626", linestyle="--", linewidth=1.3)
        ax1.set_title(f"{label}: Residual (Actual - Pred) vs. Predicted", fontsize=10.5, fontweight="bold")
        ax1.set_xlabel("Predicted")
        ax1.set_ylabel("Signed Error (Actual - Pred)")

        sns.histplot(res, bins=40, kde=True, ax=ax2, color="#0ea5e9", edgecolor="white")
        ax2.axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.3)
        ax2.axvline(float(np.mean(res)), color="#16a34a", linestyle="-.", linewidth=1.3, label=f"Bias: {np.mean(res):.3f}")
        ax2.set_title(f"{label}: Residual Distribution", fontsize=10.5, fontweight="bold")
        ax2.set_xlabel("Signed Error (Actual - Pred)")
        ax2.legend()

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
