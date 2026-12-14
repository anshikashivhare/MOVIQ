"""Phase 6, Step 4: Advanced ML Benchmarking (Validation-Only).

Benchmarks HistGradientBoostingRegressor against the selected Phase 5 Random
Forest models for ETA Experiment A (strict pre-trip) and Passenger Demand
forecasting using ONLY the saved Phase 4 training and validation splits.
Includes controlled feature/encoding ablations, bounded hyperparameter search,
validation permutation importance, and 80% uncertainty interval benchmarking.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_pinball_loss
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    HAS_PLOTTING = True
    sns.set_theme(style="whitegrid", context="notebook")
except ImportError:
    HAS_PLOTTING = False

REPO_ROOT = Path(__file__).resolve().parents[4]
EVALUATION_DIR = Path(__file__).resolve().parents[1] / "evaluation"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(EVALUATION_DIR) not in sys.path:
    sys.path.insert(0, str(EVALUATION_DIR))

from _eda_utils import format_markdown_table
from _phase5_utils import attach_error_columns, summarize_grouped_errors, summarize_overall_errors
from backend.app.ml.evaluation.metrics import evaluate_regression
from backend.app.ml.features.demand_features import (
    DEMAND_TARGET_COL,
    add_demand_engineered_features,
    get_demand_feature_columns,
)
from backend.app.ml.features.eta_features import (
    ETA_TARGET_COL,
    add_eta_engineered_features,
    add_eta_interaction_features,
    get_eta_feature_columns,
)
from backend.app.ml.preprocessing.splits import RANDOM_SEED
from backend.app.ml.preprocessing.tabular import build_tabular_preprocessor


@dataclass(frozen=True)
class HgbConfig:
    """Immutable HistGradientBoostingRegressor configuration."""

    name: str
    loss: str = "squared_error"
    learning_rate: float = 0.05
    max_iter: int = 200
    max_leaf_nodes: int = 31
    max_depth: int | None = None
    min_samples_leaf: int = 20
    l2_regularization: float = 0.0
    max_features: float = 1.0


ETA_HGB_GRID: list[HgbConfig] = [
    HgbConfig("hgb_sq_lr05_it200_l31_m20", "squared_error", 0.05, 200, 31, None, 20, 0.0),
    HgbConfig("hgb_sq_lr03_it300_l31_m20", "squared_error", 0.03, 300, 31, None, 20, 0.1),
    HgbConfig("hgb_sq_lr05_it300_l63_m20", "squared_error", 0.05, 300, 63, None, 20, 0.1),
    HgbConfig("hgb_sq_lr08_it250_l31_m10", "squared_error", 0.08, 250, 31, 10, 10, 0.1),
    HgbConfig("hgb_sq_lr05_it400_l31_m30_l2", "squared_error", 0.05, 400, 31, None, 30, 1.0),
    HgbConfig("hgb_abs_lr05_it200_l31_m20", "absolute_error", 0.05, 200, 31, None, 20, 0.0),
    HgbConfig("hgb_abs_lr05_it300_l63_m20", "absolute_error", 0.05, 300, 63, None, 20, 0.1),
    HgbConfig("hgb_abs_lr03_it400_l63_m15", "absolute_error", 0.03, 400, 63, None, 15, 0.1),
    HgbConfig("hgb_abs_lr08_it300_l31_m15", "absolute_error", 0.08, 300, 31, 10, 15, 0.5),
    HgbConfig("hgb_abs_lr05_it400_l31_m30_l2", "absolute_error", 0.05, 400, 31, None, 30, 1.0),
]

DEMAND_HGB_GRID: list[HgbConfig] = [
    HgbConfig("hgb_sq_lr05_it200_l31_m20", "squared_error", 0.05, 200, 31, None, 20, 0.0),
    HgbConfig("hgb_sq_lr03_it300_l31_m20", "squared_error", 0.03, 300, 31, None, 20, 0.1),
    HgbConfig("hgb_sq_lr05_it300_l63_m15", "squared_error", 0.05, 300, 63, None, 15, 0.1),
    HgbConfig("hgb_sq_lr05_it400_l31_m30_l2", "squared_error", 0.05, 400, 31, None, 30, 1.0),
    HgbConfig("hgb_abs_lr05_it200_l31_m20", "absolute_error", 0.05, 200, 31, None, 20, 0.0),
    HgbConfig("hgb_abs_lr05_it300_l63_m15", "absolute_error", 0.05, 300, 63, None, 15, 0.1),
    HgbConfig("hgb_abs_lr03_it400_l63_m20", "absolute_error", 0.03, 400, 63, None, 20, 0.1),
    HgbConfig("hgb_abs_lr08_it300_l31_m15", "absolute_error", 0.08, 300, 31, 10, 15, 0.5),
    HgbConfig("hgb_poi_lr05_it200_l31_m20", "poisson", 0.05, 200, 31, None, 20, 0.0),
    HgbConfig("hgb_poi_lr05_it300_l63_m15", "poisson", 0.05, 300, 63, None, 15, 0.1),
    HgbConfig("hgb_poi_lr03_it400_l31_m20_l2", "poisson", 0.03, 400, 31, None, 20, 1.0),
]


def _load_train_val_strict(raw_csv: Path, split_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load ONLY train and validation rows; test rows are never loaded."""
    raw_df = pd.read_csv(raw_csv)
    split_df = pd.read_csv(split_csv)
    train_ids = split_df.loc[split_df["split"] == "train", "record_id"]
    val_ids = split_df.loc[split_df["split"] == "val", "record_id"]
    indexed = raw_df.set_index("record_id")
    train_df = indexed.loc[train_ids].reset_index()
    val_df = indexed.loc[val_ids].reset_index()
    assert set(train_df["record_id"]).isdisjoint(val_df["record_id"]), "Train/val ID leakage"
    return train_df, val_df


def _build_native_cat_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Build ColumnTransformer with OrdinalEncoder for native HGB categorical splits."""
    ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", ord_enc, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _make_hgb(cfg: HgbConfig, cat_indices: list[int] | None) -> HistGradientBoostingRegressor:
    """Instantiate a reproducible HistGradientBoostingRegressor with early_stopping=False."""
    return HistGradientBoostingRegressor(
        loss=cfg.loss,
        learning_rate=cfg.learning_rate,
        max_iter=cfg.max_iter,
        max_leaf_nodes=cfg.max_leaf_nodes,
        max_depth=cfg.max_depth,
        min_samples_leaf=cfg.min_samples_leaf,
        l2_regularization=cfg.l2_regularization,
        max_features=cfg.max_features,
        categorical_features=cat_indices if cat_indices is not None else "from_dtype",
        early_stopping=False,
        random_state=RANDOM_SEED,
    )


def _measure_inference_latency_ms(model: Any, X_val: np.ndarray) -> tuple[float, float]:
    """Return (batch_val_ms, single_row_ms) averaged over 5 runs."""
    t0 = time.perf_counter()
    for _ in range(5):
        model.predict(X_val)
    batch_ms = ((time.perf_counter() - t0) / 5.0) * 1000.0

    one_row = X_val[:1]
    t1 = time.perf_counter()
    for _ in range(25):
        model.predict(one_row)
    single_ms = ((time.perf_counter() - t1) / 25.0) * 1000.0
    return round(batch_ms, 3), round(single_ms, 3)


def _evaluate_candidate(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    fit_time_s: float,
    experiment: str,
    stage: str,
    model_family: str,
    encoding: str,
    feature_set: str,
    n_features: int,
    config_name: str,
    hyperparams: dict[str, Any],
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate a fitted candidate on train and validation splits."""
    tr_m = evaluate_regression(y_train, model.predict(X_train))
    val_preds = model.predict(X_val)
    val_df = pd.DataFrame({"actual": y_val, "predicted": val_preds})
    val_df = attach_error_columns(val_df, "actual")
    val_overall = summarize_overall_errors(val_df, "actual")
    batch_ms, single_ms = _measure_inference_latency_ms(model, X_val)

    row = {
        "experiment": experiment,
        "stage": stage,
        "model_family": model_family,
        "encoding": encoding,
        "feature_set": feature_set,
        "n_features": n_features,
        "config_name": config_name,
        "hyperparams_json": json.dumps(hyperparams, sort_keys=True),
        "train_mae": tr_m["mae"],
        "val_mae": val_overall["mae"],
        "val_rmse": val_overall["rmse"],
        "val_r2": val_overall["r2"],
        "val_median_ae": val_overall["median_abs_error"],
        "val_p95_ae": val_overall["p95_abs_error"],
        "val_mean_signed_error": val_overall["mean_signed_error"],
        "mae_gap_val_minus_train": round(val_overall["mae"] - tr_m["mae"], 4),
        "fit_time_s": round(fit_time_s, 3),
        "val_batch_latency_ms": batch_ms,
        "single_row_latency_ms": single_ms,
    }
    return row, val_preds


def _prepare_eta_variant(
    eta_train: pd.DataFrame,
    eta_val: pd.DataFrame,
    variant_name: str,
    encoding: str,
) -> tuple[ColumnTransformer, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[int] | None]:
    """Prepare strict pre-trip ETA Experiment A feature matrices."""
    tr = add_eta_engineered_features(eta_train)
    va = add_eta_engineered_features(eta_val)

    use_dt = variant_name in {"dist_x_traffic", "all_interactions"}
    use_all = variant_name == "all_interactions"
    tr, added = add_eta_interaction_features(tr, use_dt, use_all, use_all)
    va, _ = add_eta_interaction_features(va, use_dt, use_all, use_all)

    num_base, cat_cols = get_eta_feature_columns(include_telemetry_speed=False)
    num_cols = num_base + added
    assert "estimated_vehicle_speed_kmph" not in num_cols

    if encoding == "native_ordinal":
        pre = _build_native_cat_preprocessor(num_cols, cat_cols)
        cat_indices = list(range(len(num_cols), len(num_cols) + len(cat_cols)))
    else:
        pre = build_tabular_preprocessor(num_cols, cat_cols, scale_numeric=True)
        cat_indices = None

    X_tr = pre.fit_transform(tr[num_cols + cat_cols])
    X_va = pre.transform(va[num_cols + cat_cols])
    y_tr = tr[ETA_TARGET_COL].to_numpy(dtype=float)
    y_va = va[ETA_TARGET_COL].to_numpy(dtype=float)
    return pre, X_tr, y_tr, X_va, y_va, pre.get_feature_names_out().tolist(), cat_indices


def _prepare_demand_variant(
    dem_train: pd.DataFrame,
    dem_val: pd.DataFrame,
    variant_name: str,
    encoding: str,
) -> tuple[ColumnTransformer, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[int] | None]:
    """Prepare Passenger Demand feature matrices (strictly excluding route_id)."""
    from backend.app.ml.features.demand_features import add_demand_interaction_features

    tr = add_demand_engineered_features(dem_train)
    va = add_demand_engineered_features(dem_val)

    inc_area = variant_name in {"stop_area", "stop_area_interactions"}
    inc_inter = variant_name == "stop_area_interactions"
    tr, added = add_demand_interaction_features(tr, inc_inter, inc_inter)
    va, _ = add_demand_interaction_features(va, inc_inter, inc_inter)

    num_base, cat_cols = get_demand_feature_columns(include_area_label=inc_area)
    num_cols = num_base + added

    if encoding == "native_ordinal":
        pre = _build_native_cat_preprocessor(num_cols, cat_cols)
        cat_indices = list(range(len(num_cols), len(num_cols) + len(cat_cols)))
    else:
        pre = build_tabular_preprocessor(num_cols, cat_cols, scale_numeric=True)
        cat_indices = None

    X_tr = pre.fit_transform(tr[num_cols + cat_cols])
    X_va = pre.transform(va[num_cols + cat_cols])
    y_tr = tr[DEMAND_TARGET_COL].to_numpy(dtype=float)
    y_va = va[DEMAND_TARGET_COL].to_numpy(dtype=float)
    return pre, X_tr, y_tr, X_va, y_va, pre.get_feature_names_out().tolist(), cat_indices


def _compute_perm_importance(
    model: Any,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: list[str],
    cat_prefixes: list[str],
    model_label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute validation permutation importance (neg_mean_absolute_error, n_repeats=10)."""
    perm = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="neg_mean_absolute_error",
        n_repeats=10,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    df = (
        pd.DataFrame(
            {
                "model": model_label,
                "feature": feature_names,
                "mae_importance_mean": perm.importances_mean.round(6),
                "mae_importance_std": perm.importances_std.round(6),
            }
        )
        .sort_values("mae_importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    df["rank"] = np.arange(1, len(df) + 1)

    def _grp(name: str) -> str:
        for p in cat_prefixes:
            if name == p or name.startswith(f"{p}_"):
                return p
        return name

    grp = df.copy()
    grp["source_feature"] = grp["feature"].map(_grp)
    grp = (
        grp.groupby(["model", "source_feature"], as_index=False)["mae_importance_mean"]
        .sum()
        .sort_values("mae_importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    grp["mae_importance_mean"] = grp["mae_importance_mean"].round(6)
    return df, grp


def _interval_metrics(
    y_true: np.ndarray,
    point_pred: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    method: str,
    task: str,
    subgroup_series: pd.Series | None = None,
    subgroup_name: str = "overall",
) -> list[dict[str, Any]]:
    """Compute 80% coverage, mean interval width, and quantile pinball losses."""
    rows = []
    lo_c = np.minimum(lower, upper)
    hi_c = np.maximum(lower, upper)
    covered = (y_true >= lo_c) & (y_true <= hi_c)
    width = hi_c - lo_c

    rows.append(
        {
            "task": task,
            "method": method,
            "subgroup": subgroup_name,
            "count": int(len(y_true)),
            "coverage_80_pct": round(float(np.mean(covered)) * 100.0, 2),
            "mean_width": round(float(np.mean(width)), 4),
            "pinball_q10": round(float(mean_pinball_loss(y_true, lo_c, alpha=0.10)), 4),
            "pinball_q90": round(float(mean_pinball_loss(y_true, hi_c, alpha=0.90)), 4),
            "point_mae": round(float(np.mean(np.abs(y_true - point_pred))), 4),
        }
    )

    if subgroup_series is not None:
        for grp_val, idx in subgroup_series.groupby(subgroup_series, observed=False).groups.items():
            pos = np.asarray(list(idx), dtype=int)
            rows.append(
                {
                    "task": task,
                    "method": method,
                    "subgroup": f"{subgroup_series.name}={grp_val}",
                    "count": int(len(pos)),
                    "coverage_80_pct": round(float(np.mean(covered[pos])) * 100.0, 2),
                    "mean_width": round(float(np.mean(width[pos])), 4),
                    "pinball_q10": round(float(mean_pinball_loss(y_true[pos], lo_c[pos], alpha=0.10)), 4),
                    "pinball_q90": round(float(mean_pinball_loss(y_true[pos], hi_c[pos], alpha=0.90)), 4),
                    "point_mae": round(float(np.mean(np.abs(y_true[pos] - point_pred[pos]))), 4),
                }
            )
    return rows


def _cross_fitted_conformal_intervals(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    point_pred_val: np.ndarray,
    train_groups: pd.Series,
    val_groups: pd.Series,
    model_factory: Any,
    cv_splitter: Any,
    cv_groups: np.ndarray | None = None,
    alpha: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 5-fold cross-fitted OOF residual conformal 80% intervals (global & subgroup).

    Uses strictly out-of-fold training residuals (never in-sample residuals).
    """
    oof_preds = np.empty(len(y_train), dtype=float)
    split_iter = cv_splitter.split(X_train, y_train, groups=cv_groups) if cv_groups is not None else cv_splitter.split(X_train, y_train)
    for tr_idx, cal_idx in split_iter:
        m = model_factory()
        m.fit(X_train[tr_idx], y_train[tr_idx])
        oof_preds[cal_idx] = m.predict(X_train[cal_idx])

    oof_abs_res = np.abs(y_train - oof_preds)
    n_cal = len(oof_abs_res)
    q_level = min(1.0, (1.0 - alpha) * (1.0 + 1.0 / n_cal))
    global_q = float(np.quantile(oof_abs_res, q_level))

    # Subgroup-stratified OOF quantiles where calibration n >= 30
    subgroup_q: dict[Any, float] = {}
    for grp_val, grp_idx in train_groups.groupby(train_groups, observed=False).groups.items():
        pos = np.asarray(list(grp_idx), dtype=int)
        if len(pos) >= 30:
            lvl = min(1.0, (1.0 - alpha) * (1.0 + 1.0 / len(pos)))
            subgroup_q[grp_val] = float(np.quantile(oof_abs_res[pos], lvl))

    half_widths = np.array([subgroup_q.get(g, global_q) for g in val_groups], dtype=float)
    lower = np.maximum(0.0, point_pred_val - half_widths)
    upper = point_pred_val + half_widths
    return lower, upper


def _generate_plots(
    eta_df: pd.DataFrame,
    dem_df: pd.DataFrame,
    eta_sub_df: pd.DataFrame,
    dem_sub_df: pd.DataFrame,
    perm_eta_grp: pd.DataFrame,
    perm_dem_grp: pd.DataFrame,
    unc_df: pd.DataFrame,
    plots_dir: Path,
) -> None:
    """Render Phase 6 Step 4 benchmarking visualizations if matplotlib is available."""
    if not HAS_PLOTTING:
        return
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. ETA RF vs HGB & subgroups
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    eta_plot = eta_df.sort_values("val_mae", ascending=False)
    labels = eta_plot["model_family"] + " | " + eta_plot["feature_set"] + " | " + eta_plot["config_name"]
    colors = ["#0d9488" if mf == "HGB" else "#2563eb" for mf in eta_plot["model_family"]]
    axes[0].barh(labels, eta_plot["val_mae"], color=colors)
    axes[0].set_title("ETA Exp A Validation MAE (RF vs. HGB)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Validation MAE (minutes)")
    axes[0].tick_params(axis="y", labelsize=8)

    sns.barplot(data=eta_sub_df, x="subgroup", y="mae", hue="model", ax=axes[1], palette={"Selected RF": "#2563eb", "Best HGB": "#0d9488"})
    axes[1].set_title("ETA Exp A Subgroup MAE (Road Type & Peak)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Validation MAE (minutes)")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(plots_dir / "eta_rf_vs_hgb.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. Demand RF vs HGB & subgroups
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    dem_plot = dem_df.sort_values("val_mae", ascending=False)
    labels_d = dem_plot["model_family"] + " | " + dem_plot["feature_set"] + " | " + dem_plot["config_name"]
    colors_d = ["#0d9488" if mf == "HGB" else "#2563eb" for mf in dem_plot["model_family"]]
    axes[0].barh(labels_d, dem_plot["val_mae"], color=colors_d)
    axes[0].set_title("Demand Validation MAE (RF vs. HGB)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Validation MAE (boardings/hr)")
    axes[0].tick_params(axis="y", labelsize=8)

    sns.barplot(data=dem_sub_df, x="subgroup", y="mae", hue="model", ax=axes[1], palette={"Selected RF": "#2563eb", "Best HGB": "#0d9488"})
    axes[1].set_title("Demand Subgroup MAE (Special Event & Regimes)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Validation MAE (boardings/hr)")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(plots_dir / "demand_rf_vs_hgb.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. Permutation Importance Comparison
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    top_eta = perm_eta_grp[perm_eta_grp["source_feature"].isin(perm_eta_grp.groupby("source_feature")["mae_importance_mean"].max().nlargest(10).index)]
    sns.barplot(data=top_eta, y="source_feature", x="mae_importance_mean", hue="model", ax=axes[0], palette="Set2")
    axes[0].set_title("ETA Exp A Validation Permutation Importance", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Mean MAE Increase on Permutation")

    top_dem = perm_dem_grp[perm_dem_grp["source_feature"].isin(perm_dem_grp.groupby("source_feature")["mae_importance_mean"].max().nlargest(10).index)]
    sns.barplot(data=top_dem, y="source_feature", x="mae_importance_mean", hue="model", ax=axes[1], palette="Set2")
    axes[1].set_title("Demand Validation Permutation Importance", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Mean MAE Increase on Permutation")
    fig.tight_layout()
    fig.savefig(plots_dir / "permutation_importance_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 4. Uncertainty Interval Coverage & Width
    overall_unc = unc_df[unc_df["subgroup"] == "overall"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(data=overall_unc, x="task", y="coverage_80_pct", hue="method", ax=axes[0])
    axes[0].axhline(80.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Target 80%")
    axes[0].set_title("80% Interval Empirical Coverage (Validation)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Coverage (%)")
    axes[0].legend(fontsize=8)

    sns.barplot(data=overall_unc, x="task", y="mean_width", hue="method", ax=axes[1])
    axes[1].set_title("Mean 80% Interval Width (Validation)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Mean Interval Width")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "uncertainty_intervals_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_phase6_benchmarking(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Execute validation-only Phase 6 Step 4 advanced ML benchmarking."""
    raw_dir = repo_root / "data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/processed"
    proc_dir = repo_root / "data/processed"
    inf_dir = repo_root / "artifacts/models/inference"
    bench_dir = repo_root / "artifacts/models/phase6_bench"
    docs_dir = repo_root / "docs/ml/phase6"
    plots_dir = docs_dir / "plots"
    bench_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    eta_train, eta_val = _load_train_val_strict(raw_dir / "eta_training.csv", proc_dir / "split_eta_indices.csv")
    dem_train, dem_val = _load_train_val_strict(raw_dir / "passenger_demand_training.csv", proc_dir / "split_demand_indices.csv")
    assert len(eta_train) == 16800 and len(eta_val) == 3600
    assert len(dem_train) == 12600 and len(dem_val) == 2698

    # Verify group disjointness on Demand train vs val
    fkeys_cols = [c for c in dem_train.columns if c not in {"record_id", DEMAND_TARGET_COL}]
    tr_g = set(dem_train[fkeys_cols].astype(str).agg("|".join, axis=1))
    va_g = set(dem_val[fkeys_cols].astype(str).agg("|".join, axis=1))
    assert tr_g.isdisjoint(va_g), "Demand train/val feature-group overlap detected"

    # Verify Demand targets before Poisson
    y_dem_tr_check = dem_train[DEMAND_TARGET_COL].to_numpy(dtype=float)
    dem_target_min = float(np.min(y_dem_tr_check))
    dem_neg_count = int(np.sum(y_dem_tr_check < 0))
    dem_zero_count = int(np.sum(y_dem_tr_check == 0))
    poisson_allowed = dem_neg_count == 0

    # ------------------------------------------------------------------
    # PART 1: ETA EXPERIMENT A (STRICT PRE-TRIP)
    # ------------------------------------------------------------------
    eta_rows: list[dict[str, Any]] = []

    # Selected Phase 5 RF baseline (re-fit cleanly with same seed for fair fit_time_s, and verify exact match to inference bundle)
    rf_a_bundle = joblib.load(inf_dir / "eta_exp_a_strict_pre_trip.joblib")
    pre_a_rf, X_tr_a_rf, y_tr_a, X_va_a_rf, y_va_a, fnames_a_rf, _ = _prepare_eta_variant(eta_train, eta_val, "all_interactions", "ohe")
    t0 = time.perf_counter()
    rf_a_timed = RandomForestRegressor(**rf_a_bundle["hyperparameters"]).fit(X_tr_a_rf, y_tr_a)
    rf_a_fit_s = time.perf_counter() - t0
    assert np.allclose(rf_a_timed.predict(X_va_a_rf), rf_a_bundle["model"].predict(X_va_a_rf), atol=1e-12)
    rf_a_row, rf_a_val_preds = _evaluate_candidate(
        rf_a_bundle["model"], X_tr_a_rf, y_tr_a, X_va_a_rf, y_va_a, rf_a_fit_s,
        "ETA Exp A (Strict Pre-trip)", "selected_rf_baseline", "RandomForest", "ohe", "all_interactions", len(fnames_a_rf),
        rf_a_bundle["model_id"], rf_a_bundle["hyperparameters"],
    )
    eta_rows.append(rf_a_row)

    # HGB Feature & Encoding Ablations
    anchor_hgb = ETA_HGB_GRID[0]
    eta_ablations = [
        ("base", "ohe"),
        ("dist_x_traffic", "ohe"),
        ("all_interactions", "ohe"),
        ("all_interactions", "native_ordinal"),
    ]
    best_eta_feat_spec = eta_ablations[0]
    best_eta_abl_mae = float("inf")
    for var_name, enc in eta_ablations:
        pre, X_tr, y_tr, X_va, y_va, fnames, cat_idx = _prepare_eta_variant(eta_train, eta_val, var_name, enc)
        hgb = _make_hgb(anchor_hgb, cat_idx)
        t0 = time.perf_counter()
        hgb.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        row, _ = _evaluate_candidate(
            hgb, X_tr, y_tr, X_va, y_va, fit_s,
            "ETA Exp A (Strict Pre-trip)", "feature_ablation", "HGB", enc, var_name, len(fnames),
            anchor_hgb.name, vars(anchor_hgb),
        )
        eta_rows.append(row)
        if row["val_mae"] < best_eta_abl_mae:
            best_eta_abl_mae = row["val_mae"]
            best_eta_feat_spec = (var_name, enc)

    # HGB Bounded Hyperparameter Search on best ETA feature variant
    best_eta_var, best_eta_enc = best_eta_feat_spec
    pre_a_hgb, X_tr_a_hgb, y_tr_a_hgb, X_va_a_hgb, y_va_a_hgb, fnames_a_hgb, cat_idx_a = _prepare_eta_variant(
        eta_train, eta_val, best_eta_var, best_eta_enc
    )
    best_hgb_eta_model, best_hgb_eta_cfg, best_hgb_eta_row, best_hgb_eta_preds = None, None, None, None
    for cfg in ETA_HGB_GRID:
        hgb = _make_hgb(cfg, cat_idx_a)
        t0 = time.perf_counter()
        hgb.fit(X_tr_a_hgb, y_tr_a_hgb)
        fit_s = time.perf_counter() - t0
        row, preds = _evaluate_candidate(
            hgb, X_tr_a_hgb, y_tr_a_hgb, X_va_a_hgb, y_va_a_hgb, fit_s,
            "ETA Exp A (Strict Pre-trip)", "hp_tuning", "HGB", best_eta_enc, best_eta_var, len(fnames_a_hgb),
            cfg.name, vars(cfg),
        )
        if cfg.name != anchor_hgb.name:
            eta_rows.append(row)
        if best_hgb_eta_row is None or row["val_mae"] < best_hgb_eta_row["val_mae"]:
            best_hgb_eta_model, best_hgb_eta_cfg, best_hgb_eta_row, best_hgb_eta_preds = hgb, cfg, row, preds

    joblib.dump(
        {"model": best_hgb_eta_model, "preprocessor": pre_a_hgb, "feature_names": fnames_a_hgb, "config": vars(best_hgb_eta_cfg)},
        bench_dir / "eta_exp_a_hgb_best.joblib",
    )

    # ETA Subgroup Breakdown Comparison (Selected RF vs Best HGB)
    eta_val_scored = eta_val.copy()
    eta_val_scored["traffic_level"] = pd.cut(
        eta_val_scored["traffic_index_0_1"],
        bins=[0.0, 0.35, 0.65, 1.01],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    )
    eta_sub_frames = []
    for label, preds in [("Selected RF", rf_a_val_preds), ("Best HGB", best_hgb_eta_preds)]:
        sub_df = attach_error_columns(eta_val_scored.assign(predicted=preds), ETA_TARGET_COL)
        for grp_col in ("road_type", "is_peak_hour", "traffic_level"):
            g = summarize_grouped_errors(sub_df, grp_col, ETA_TARGET_COL)
            g["subgroup"] = grp_col + "=" + g[grp_col].astype(str)
            g["model"] = label
            eta_sub_frames.append(g[["model", "subgroup", "count", "mean_actual", "mean_pred", "mae", "rmse", "mean_signed_error", "p95_abs_error"]])
    eta_sub_df = pd.concat(eta_sub_frames, ignore_index=True)

    # ------------------------------------------------------------------
    # PART 2: PASSENGER DEMAND FORECASTING
    # ------------------------------------------------------------------
    dem_rows: list[dict[str, Any]] = []
    rf_d_bundle = joblib.load(inf_dir / "demand_stop_area.joblib")
    pre_d_rf, X_tr_d_rf, y_tr_d, X_va_d_rf, y_va_d, fnames_d_rf, _ = _prepare_demand_variant(dem_train, dem_val, "stop_area", "ohe")
    t0 = time.perf_counter()
    rf_d_timed = RandomForestRegressor(**rf_d_bundle["hyperparameters"]).fit(X_tr_d_rf, y_tr_d)
    rf_d_fit_s = time.perf_counter() - t0
    assert np.allclose(rf_d_timed.predict(X_va_d_rf), rf_d_bundle["model"].predict(X_va_d_rf), atol=1e-12)
    rf_d_row, rf_d_val_preds = _evaluate_candidate(
        rf_d_bundle["model"], X_tr_d_rf, y_tr_d, X_va_d_rf, y_va_d, rf_d_fit_s,
        "Passenger Demand", "selected_rf_baseline", "RandomForest", "ohe", "stop_area", len(fnames_d_rf),
        rf_d_bundle["model_id"], rf_d_bundle["hyperparameters"],
    )
    dem_rows.append(rf_d_row)

    dem_ablations = [
        ("stop_only", "ohe"),
        ("stop_area", "ohe"),
        ("stop_area_interactions", "ohe"),
        ("stop_area", "native_ordinal"),
    ]
    anchor_dem = DEMAND_HGB_GRID[0]
    best_dem_feat_spec = dem_ablations[0]
    best_dem_abl_mae = float("inf")
    for var_name, enc in dem_ablations:
        pre, X_tr, y_tr, X_va, y_va, fnames, cat_idx = _prepare_demand_variant(dem_train, dem_val, var_name, enc)
        hgb = _make_hgb(anchor_dem, cat_idx)
        t0 = time.perf_counter()
        hgb.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        row, _ = _evaluate_candidate(
            hgb, X_tr, y_tr, X_va, y_va, fit_s,
            "Passenger Demand", "feature_ablation", "HGB", enc, var_name, len(fnames),
            anchor_dem.name, vars(anchor_dem),
        )
        dem_rows.append(row)
        if row["val_mae"] < best_dem_abl_mae:
            best_dem_abl_mae = row["val_mae"]
            best_dem_feat_spec = (var_name, enc)

    best_dem_var, best_dem_enc = best_dem_feat_spec
    pre_d_hgb, X_tr_d_hgb, y_tr_d_hgb, X_va_d_hgb, y_va_d_hgb, fnames_d_hgb, cat_idx_d = _prepare_demand_variant(
        dem_train, dem_val, best_dem_var, best_dem_enc
    )
    best_hgb_dem_model, best_hgb_dem_cfg, best_hgb_dem_row, best_hgb_dem_preds = None, None, None, None
    for cfg in DEMAND_HGB_GRID:
        if cfg.loss == "poisson" and not poisson_allowed:
            continue
        hgb = _make_hgb(cfg, cat_idx_d)
        t0 = time.perf_counter()
        hgb.fit(X_tr_d_hgb, y_tr_d_hgb)
        fit_s = time.perf_counter() - t0
        row, preds = _evaluate_candidate(
            hgb, X_tr_d_hgb, y_tr_d_hgb, X_va_d_hgb, y_va_d_hgb, fit_s,
            "Passenger Demand", "hp_tuning", "HGB", best_dem_enc, best_dem_var, len(fnames_d_hgb),
            cfg.name, vars(cfg),
        )
        if cfg.name != anchor_dem.name:
            dem_rows.append(row)
        if best_hgb_dem_row is None or row["val_mae"] < best_hgb_dem_row["val_mae"]:
            best_hgb_dem_model, best_hgb_dem_cfg, best_hgb_dem_row, best_hgb_dem_preds = hgb, cfg, row, preds

    joblib.dump(
        {"model": best_hgb_dem_model, "preprocessor": pre_d_hgb, "feature_names": fnames_d_hgb, "config": vars(best_hgb_dem_cfg)},
        bench_dir / "demand_hgb_best.joblib",
    )

    dem_val_eng = add_demand_engineered_features(dem_val)
    dem_sub_frames = []
    for label, preds in [("Selected RF", rf_d_val_preds), ("Best HGB", best_hgb_dem_preds)]:
        sub_df = attach_error_columns(dem_val_eng.assign(predicted=preds), DEMAND_TARGET_COL)
        for grp_col in ("special_event_flag", "hour_regime", "is_weekend"):
            g = summarize_grouped_errors(sub_df, grp_col, DEMAND_TARGET_COL)
            g["subgroup"] = grp_col + "=" + g[grp_col].astype(str)
            g["model"] = label
            dem_sub_frames.append(g[["model", "subgroup", "count", "mean_actual", "mean_pred", "mae", "rmse", "mean_signed_error", "p95_abs_error"]])
    dem_sub_df = pd.concat(dem_sub_frames, ignore_index=True)

    # Top/bottom stop errors comparison
    stop_comp_rows = []
    for label, preds in [("Selected RF", rf_d_val_preds), ("Best HGB", best_hgb_dem_preds)]:
        sub_df = attach_error_columns(dem_val_eng.assign(predicted=preds), DEMAND_TARGET_COL)
        st = summarize_grouped_errors(sub_df, "stop_id", DEMAND_TARGET_COL)
        st["model"] = label
        stop_comp_rows.append(st)
    stop_comp_df = pd.concat(stop_comp_rows, ignore_index=True)

    # ------------------------------------------------------------------
    # PART 3: PERMUTATION IMPORTANCE (VALIDATION ONLY, n_repeats=10)
    # ------------------------------------------------------------------
    eta_cat_prefixes = ["route_id", "road_type", "day_of_week"]
    dem_cat_prefixes = ["stop_id", "area_label", "day_of_week", "hour_regime"]

    perm_eta_rf, perm_eta_rf_grp = _compute_perm_importance(rf_a_bundle["model"], X_va_a_rf, y_va_a, fnames_a_rf, eta_cat_prefixes, "Selected RF")
    perm_eta_hgb, perm_eta_hgb_grp = _compute_perm_importance(best_hgb_eta_model, X_va_a_hgb, y_va_a_hgb, fnames_a_hgb, eta_cat_prefixes, "Best HGB")
    perm_eta_all = pd.concat([perm_eta_rf, perm_eta_hgb], ignore_index=True)
    perm_eta_grp = pd.concat([perm_eta_rf_grp, perm_eta_hgb_grp], ignore_index=True)

    perm_dem_rf, perm_dem_rf_grp = _compute_perm_importance(rf_d_bundle["model"], X_va_d_rf, y_va_d, fnames_d_rf, dem_cat_prefixes, "Selected RF")
    perm_dem_hgb, perm_dem_hgb_grp = _compute_perm_importance(best_hgb_dem_model, X_va_d_hgb, y_va_d_hgb, fnames_d_hgb, dem_cat_prefixes, "Best HGB")
    perm_dem_all = pd.concat([perm_dem_rf, perm_dem_hgb], ignore_index=True)
    perm_dem_grp = pd.concat([perm_dem_rf_grp, perm_dem_hgb_grp], ignore_index=True)

    # ------------------------------------------------------------------
    # PART 4: UNCERTAINTY INTERVAL BENCHMARKING (80% INTERVALS)
    # ------------------------------------------------------------------
    unc_rows: list[dict[str, Any]] = []

    # --- ETA Uncertainty ---
    eta_road_val = eta_val["road_type"].reset_index(drop=True)
    eta_road_tr = eta_train["road_type"].reset_index(drop=True)

    # 1. RF tree prediction quantiles (10th / 90th across 200 trees)
    rf_a_tree_preds = np.column_stack([tree.predict(X_va_a_rf) for tree in rf_a_bundle["model"].estimators_])
    rf_a_q10 = np.percentile(rf_a_tree_preds, 10, axis=1)
    rf_a_q90 = np.percentile(rf_a_tree_preds, 90, axis=1)
    unc_rows.extend(_interval_metrics(y_va_a, rf_a_val_preds, rf_a_q10, rf_a_q90, "RF Tree Quantiles (p10-p90)", "ETA Exp A", eta_road_val))

    # 2. HGB Quantile Regression (q=0.10, q=0.90)
    hgb_eta_q10_m = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.10, learning_rate=best_hgb_eta_cfg.learning_rate,
        max_iter=best_hgb_eta_cfg.max_iter, max_leaf_nodes=best_hgb_eta_cfg.max_leaf_nodes,
        max_depth=best_hgb_eta_cfg.max_depth, min_samples_leaf=best_hgb_eta_cfg.min_samples_leaf,
        l2_regularization=best_hgb_eta_cfg.l2_regularization,
        categorical_features=cat_idx_a if cat_idx_a is not None else "from_dtype",
        early_stopping=False, random_state=RANDOM_SEED,
    ).fit(X_tr_a_hgb, y_tr_a_hgb)
    hgb_eta_q90_m = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.90, learning_rate=best_hgb_eta_cfg.learning_rate,
        max_iter=best_hgb_eta_cfg.max_iter, max_leaf_nodes=best_hgb_eta_cfg.max_leaf_nodes,
        max_depth=best_hgb_eta_cfg.max_depth, min_samples_leaf=best_hgb_eta_cfg.min_samples_leaf,
        l2_regularization=best_hgb_eta_cfg.l2_regularization,
        categorical_features=cat_idx_a if cat_idx_a is not None else "from_dtype",
        early_stopping=False, random_state=RANDOM_SEED,
    ).fit(X_tr_a_hgb, y_tr_a_hgb)
    unc_rows.extend(_interval_metrics(
        y_va_a, best_hgb_eta_preds,
        np.maximum(0.0, hgb_eta_q10_m.predict(X_va_a_hgb)),
        np.maximum(0.0, hgb_eta_q90_m.predict(X_va_a_hgb)),
        "HGB Quantile Regression (q10/q90)", "ETA Exp A", eta_road_val,
    ))

    # 3. 5-Fold Cross-Fitted OOF Residual Conformal (stratified by road_type)
    eta_kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    eta_conf_lo, eta_conf_hi = _cross_fitted_conformal_intervals(
        X_tr_a_hgb, y_tr_a_hgb, X_va_a_hgb, best_hgb_eta_preds,
        eta_road_tr, eta_road_val,
        lambda: _make_hgb(best_hgb_eta_cfg, cat_idx_a),
        eta_kf, cv_groups=None, alpha=0.20,
    )
    unc_rows.extend(_interval_metrics(y_va_a, best_hgb_eta_preds, eta_conf_lo, eta_conf_hi, "5-Fold OOF Conformal (by road_type)", "ETA Exp A", eta_road_val))

    # --- Demand Uncertainty ---
    dem_tr_eng = add_demand_engineered_features(dem_train)
    dem_strat_tr = (dem_tr_eng["hour_regime"].astype(str) + "_ev" + dem_tr_eng["special_event_flag"].astype(str)).rename("regime_event")
    dem_strat_va = (dem_val_eng["hour_regime"].astype(str) + "_ev" + dem_val_eng["special_event_flag"].astype(str)).rename("regime_event")

    rf_d_tree_preds = np.column_stack([tree.predict(X_va_d_rf) for tree in rf_d_bundle["model"].estimators_])
    rf_d_q10 = np.percentile(rf_d_tree_preds, 10, axis=1)
    rf_d_q90 = np.percentile(rf_d_tree_preds, 90, axis=1)
    unc_rows.extend(_interval_metrics(y_va_d, rf_d_val_preds, rf_d_q10, rf_d_q90, "RF Tree Quantiles (p10-p90)", "Demand", dem_strat_va))

    hgb_dem_q10_m = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.10, learning_rate=best_hgb_dem_cfg.learning_rate,
        max_iter=best_hgb_dem_cfg.max_iter, max_leaf_nodes=best_hgb_dem_cfg.max_leaf_nodes,
        max_depth=best_hgb_dem_cfg.max_depth, min_samples_leaf=best_hgb_dem_cfg.min_samples_leaf,
        l2_regularization=best_hgb_dem_cfg.l2_regularization,
        categorical_features=cat_idx_d if cat_idx_d is not None else "from_dtype",
        early_stopping=False, random_state=RANDOM_SEED,
    ).fit(X_tr_d_hgb, y_tr_d_hgb)
    hgb_dem_q90_m = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.90, learning_rate=best_hgb_dem_cfg.learning_rate,
        max_iter=best_hgb_dem_cfg.max_iter, max_leaf_nodes=best_hgb_dem_cfg.max_leaf_nodes,
        max_depth=best_hgb_dem_cfg.max_depth, min_samples_leaf=best_hgb_dem_cfg.min_samples_leaf,
        l2_regularization=best_hgb_dem_cfg.l2_regularization,
        categorical_features=cat_idx_d if cat_idx_d is not None else "from_dtype",
        early_stopping=False, random_state=RANDOM_SEED,
    ).fit(X_tr_d_hgb, y_tr_d_hgb)
    unc_rows.extend(_interval_metrics(
        y_va_d, best_hgb_dem_preds,
        np.maximum(0.0, hgb_dem_q10_m.predict(X_va_d_hgb)),
        np.maximum(0.0, hgb_dem_q90_m.predict(X_va_d_hgb)),
        "HGB Quantile Regression (q10/q90)", "Demand", dem_strat_va,
    ))

    # GroupKFold OOF conformal so identical feature combinations stay in the same fold
    dem_cv_groups = dem_train[fkeys_cols].astype(str).agg("|".join, axis=1).to_numpy()
    dem_gkf = GroupKFold(n_splits=5)
    dem_conf_lo, dem_conf_hi = _cross_fitted_conformal_intervals(
        X_tr_d_hgb, y_tr_d_hgb, X_va_d_hgb, best_hgb_dem_preds,
        dem_strat_tr, dem_strat_va,
        lambda: _make_hgb(best_hgb_dem_cfg, cat_idx_d),
        dem_gkf, cv_groups=dem_cv_groups, alpha=0.20,
    )
    unc_rows.extend(_interval_metrics(y_va_d, best_hgb_dem_preds, dem_conf_lo, dem_conf_hi, "5-Fold Group OOF Conformal (by regime_event)", "Demand", dem_strat_va))

    # Save tables
    eta_df = pd.DataFrame(eta_rows)
    dem_df = pd.DataFrame(dem_rows)
    unc_df = pd.DataFrame(unc_rows)
    eta_df.to_csv(docs_dir / "eta_benchmark_comparison.csv", index=False)
    dem_df.to_csv(docs_dir / "demand_benchmark_comparison.csv", index=False)
    unc_df.to_csv(docs_dir / "uncertainty_comparison.csv", index=False)
    perm_eta_all.to_csv(docs_dir / "permutation_importance_eta.csv", index=False)
    perm_dem_all.to_csv(docs_dir / "permutation_importance_demand.csv", index=False)

    _generate_plots(eta_df, dem_df, eta_sub_df, dem_sub_df, perm_eta_grp, perm_dem_grp, unc_df, plots_dir)

    # Write detailed report
    eta_display_cols = ["stage", "model_family", "encoding", "feature_set", "n_features", "config_name", "train_mae", "val_mae", "val_rmse", "val_r2", "val_p95_ae", "mae_gap_val_minus_train", "fit_time_s", "single_row_latency_ms"]
    dem_display_cols = eta_display_cols

    eta_mae_delta = round(rf_a_row["val_mae"] - best_hgb_eta_row["val_mae"], 4)
    dem_mae_delta = round(rf_d_row["val_mae"] - best_hgb_dem_row["val_mae"], 4)

    report_lines = [
        "# MOVIQ Phase 6, Step 4 — Advanced ML Benchmarking Report (Validation-Only)",
        "",
        "> **Scope & Synthetic Notice:** All benchmarks use ONLY the saved Phase 4 training and validation splits (`eta_train=16,800`, `eta_val=3,600`; `demand_train=12,600`, `demand_val=2,698`) with `random_state=42` on `MOVIQ_Bhopal_Synthetic_Dataset` (`v1.0`). The held-out test set was **never** accessed or used. All Phase 4, Phase 5, and verified `artifacts/models/inference/` bundles remain unmodified.",
        "",
        "## 1. ETA Experiment A (Strict Pre-trip) — Random Forest vs. HGB",
        f"- **Selected Phase 5 RF (`{rf_a_row['config_name']}`):** `val_mae={rf_a_row['val_mae']}`, `val_rmse={rf_a_row['val_rmse']}`, `val_r2={rf_a_row['val_r2']}`",
        f"- **Best HGB (`{best_hgb_eta_row['config_name']}`, `{best_hgb_eta_row['encoding']}`, `{best_hgb_eta_row['feature_set']}`):** `val_mae={best_hgb_eta_row['val_mae']}`, `val_rmse={best_hgb_eta_row['val_rmse']}`, `val_r2={best_hgb_eta_row['val_r2']}` (MAE improvement over RF: `{eta_mae_delta}` min)",
        format_markdown_table(eta_df[eta_display_cols]),
        "",
        "### ETA Subgroup Error Comparison (Road Type, Peak Hours, Traffic Level)",
        format_markdown_table(eta_sub_df),
        "",
        "## 2. Passenger Demand — Random Forest vs. HGB",
        f"- **Poisson Target Check (`demand_train`):** `min={dem_target_min}`, `negative_count={dem_neg_count}`, `zero_count={dem_zero_count}`. Poisson loss enabled: `{poisson_allowed}`.",
        f"- **Selected Phase 5 71-Feature RF (`{rf_d_row['config_name']}`):** `val_mae={rf_d_row['val_mae']}`, `val_rmse={rf_d_row['val_rmse']}`, `val_r2={rf_d_row['val_r2']}`",
        f"- **Best HGB (`{best_hgb_dem_row['config_name']}`, `{best_hgb_dem_row['encoding']}`, `{best_hgb_dem_row['feature_set']}`):** `val_mae={best_hgb_dem_row['val_mae']}`, `val_rmse={best_hgb_dem_row['val_rmse']}`, `val_r2={best_hgb_dem_row['val_r2']}` (MAE improvement over RF: `{dem_mae_delta}` boardings/hr)",
        format_markdown_table(dem_df[dem_display_cols]),
        "",
        "### Demand Subgroup Error Comparison (Special Event, Hour Regime, Weekend)",
        format_markdown_table(dem_sub_df),
        "",
        "### Top 5 Highest-MAE Validation Stops (RF vs. HGB)",
        format_markdown_table(stop_comp_df.sort_values(["model", "mae"], ascending=[True, False]).groupby("model").head(5)),
        "",
        "## 3. Validation Permutation Importance (`neg_mean_absolute_error`, `n_repeats=10`)",
        "### ETA Exp A — Grouped Source-Feature Permutation Importance",
        format_markdown_table(perm_eta_grp),
        "",
        "### Passenger Demand — Grouped Source-Feature Permutation Importance",
        format_markdown_table(perm_dem_grp),
        "",
        "## 4. Prediction Uncertainty Benchmarking (80% Prediction Intervals)",
        "- **Calibration Methodology & Limitations:** RF tree quantiles use empirical 10th/90th tree spread (uncalibrated); HGB quantile regression uses separate `loss='quantile'` models (`q=0.10, 0.90`); conformal intervals use **5-fold cross-fitted out-of-fold (OOF) training residuals** (`KFold` for ETA, `GroupKFold` for Demand) stratified by `road_type` / `(hour_regime, special_event_flag)`—never in-sample residuals. Note that OOF conformal calibration assumes exchangeability across folds and approximates finite-sample split-conformal coverage.",
        format_markdown_table(unc_df),
        "",
        "## 5. Artifacts & Plots",
        "- Temporary benchmark models (Git-ignored): `artifacts/models/phase6_bench/{eta_exp_a_hgb_best.joblib, demand_hgb_best.joblib}`",
        "- Comparison CSVs: `docs/ml/phase6/{eta_benchmark_comparison.csv, demand_benchmark_comparison.csv, uncertainty_comparison.csv, permutation_importance_eta.csv, permutation_importance_demand.csv}`",
        "- Plots (`docs/ml/phase6/plots/`): `eta_rf_vs_hgb.png`, `demand_rf_vs_hgb.png`, `permutation_importance_comparison.png`, `uncertainty_intervals_comparison.png`" if HAS_PLOTTING else "- Plots: skipped (matplotlib not installed in current interpreter)",
    ]
    (docs_dir / "benchmarking_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return {
        "eta_rf_val": rf_a_row,
        "eta_hgb_best_val": best_hgb_eta_row,
        "demand_rf_val": rf_d_row,
        "demand_hgb_best_val": best_hgb_dem_row,
        "demand_target_checks": {"min": dem_target_min, "negatives": dem_neg_count, "zeros": dem_zero_count},
        "uncertainty_overall": unc_df[unc_df["subgroup"] == "overall"].to_dict(orient="records"),
    }


if __name__ == "__main__":
    summary = run_phase6_benchmarking()
    print(json.dumps(summary, indent=2))
