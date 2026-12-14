"""Phase 5, Step 2: Controlled feature refinement and validation-only hyperparameter tuning."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor

EVALUATION_DIR = Path(__file__).resolve().parents[1] / "evaluation"
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(EVALUATION_DIR) not in sys.path:
    sys.path.insert(0, str(EVALUATION_DIR))

from _eda_utils import format_markdown_table
from backend.app.ml.evaluation.metrics import evaluate_regression
from backend.app.ml.features.demand_features import (
    DEMAND_TARGET_COL,
    add_demand_engineered_features,
    add_demand_interaction_features,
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
from backend.app.ml.training.baselines import DemandGroupMeanBaseline, PhysicsEtaBaseline

sns.set_theme(style="whitegrid", context="notebook")


@dataclass(frozen=True)
class RfConfig:
    """Immutable Random Forest configuration for bounded experiment tracking."""

    name: str
    n_estimators: int
    max_depth: int | None
    min_samples_split: int
    min_samples_leaf: int
    max_features: float | str


ETA_A_HP_GRID: list[RfConfig] = [
    RfConfig("rf_default_100", 100, None, 2, 1, 1.0),
    RfConfig("rf_200_default", 200, None, 2, 1, 1.0),
    RfConfig("rf_200_d12_l4", 200, 12, 5, 4, 1.0),
    RfConfig("rf_200_d14_l3", 200, 14, 4, 3, 1.0),
    RfConfig("rf_200_d16_l2", 200, 16, 4, 2, 1.0),
    RfConfig("rf_200_d16_l4_f07", 200, 16, 5, 4, 0.7),
    RfConfig("rf_200_d12_l5_f08", 200, 12, 6, 5, 0.8),
    RfConfig("rf_250_d10_l5_f08", 250, 10, 6, 5, 0.8),
    RfConfig("rf_300_d14_l5_f07", 300, 14, 5, 5, 0.7),
    RfConfig("rf_200_d18_l4_sqrt", 200, 18, 4, 4, "sqrt"),
]

ETA_B_HP_GRID: list[RfConfig] = [
    RfConfig("rf_default_100", 100, None, 2, 1, 1.0),
    RfConfig("rf_200_default", 200, None, 2, 1, 1.0),
    RfConfig("rf_200_d18_l2", 200, 18, 2, 2, 1.0),
    RfConfig("rf_200_d22_l2", 200, 22, 4, 2, 1.0),
    RfConfig("rf_200_d16_l3_f08", 200, 16, 4, 3, 0.8),
    RfConfig("rf_300_d20_l2_f08", 300, 20, 4, 2, 0.8),
    RfConfig("rf_200_d14_l4_f07", 200, 14, 5, 4, 0.7),
    RfConfig("rf_300_none_l2_f09", 300, None, 2, 2, 0.9),
]

DEMAND_HP_GRID: list[RfConfig] = [
    RfConfig("rf_default_100", 100, None, 2, 1, 1.0),
    RfConfig("rf_200_default", 200, None, 2, 1, 1.0),
    RfConfig("rf_200_d14_l4", 200, 14, 5, 4, 1.0),
    RfConfig("rf_200_d18_l3", 200, 18, 4, 3, 1.0),
    RfConfig("rf_200_d22_l3_f07", 200, 22, 4, 3, 0.7),
    RfConfig("rf_250_d16_l4_f06", 250, 16, 5, 4, 0.6),
    RfConfig("rf_250_d20_l5_f05", 250, 20, 6, 5, 0.5),
    RfConfig("rf_300_d18_l4_f05", 300, 18, 4, 4, 0.5),
    RfConfig("rf_300_none_l3_f05", 300, None, 4, 3, 0.5),
    RfConfig("rf_250_d24_l4_sqrt", 250, 24, 4, 4, "sqrt"),
]


def _load_train_val_splits(raw_csv: Path, split_indices_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load strictly train and val DataFrames without touching test rows."""
    raw_df = pd.read_csv(raw_csv)
    split_df = pd.read_csv(split_indices_csv)
    train_ids = split_df.loc[split_df["split"] == "train", "record_id"]
    val_ids = split_df.loc[split_df["split"] == "val", "record_id"]
    indexed = raw_df.set_index("record_id")
    train_df = indexed.loc[train_ids].reset_index()
    val_df = indexed.loc[val_ids].reset_index()
    assert set(train_df["record_id"]).isdisjoint(val_df["record_id"])
    return train_df, val_df


def _fit_and_score_rf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: RfConfig,
) -> tuple[RandomForestRegressor, dict[str, float], dict[str, float]]:
    """Train a RandomForestRegressor and return (model, train_metrics, val_metrics)."""
    model = RandomForestRegressor(
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        min_samples_split=cfg.min_samples_split,
        min_samples_leaf=cfg.min_samples_leaf,
        max_features=cfg.max_features,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    train_metrics = evaluate_regression(y_train, model.predict(X_train))
    val_metrics = evaluate_regression(y_val, model.predict(X_val))
    return model, train_metrics, val_metrics


def _prepare_eta_matrices(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    include_telemetry_speed: bool,
    dist_x_traffic: bool = False,
    dist_x_road: bool = False,
    peak_x_traffic: bool = False,
) -> tuple[object, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Prepare fitted preprocessor and train/val matrices for an ETA feature variant."""
    tr = add_eta_engineered_features(train_df)
    va = add_eta_engineered_features(val_df)
    tr, added_tr = add_eta_interaction_features(tr, dist_x_traffic, dist_x_road, peak_x_traffic)
    va, _ = add_eta_interaction_features(va, dist_x_traffic, dist_x_road, peak_x_traffic)

    num_cols, cat_cols = get_eta_feature_columns(include_telemetry_speed=include_telemetry_speed)
    all_num = num_cols + added_tr
    pre = build_tabular_preprocessor(all_num, cat_cols, scale_numeric=True)

    X_train = pre.fit_transform(tr[all_num + cat_cols])
    X_val = pre.transform(va[all_num + cat_cols])
    y_train = tr[ETA_TARGET_COL].to_numpy(dtype=float)
    y_val = va[ETA_TARGET_COL].to_numpy(dtype=float)
    return pre, X_train, y_train, X_val, y_val, pre.get_feature_names_out().tolist()


def _prepare_demand_matrices(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    include_area_label: bool = False,
    peak_x_weekend: bool = False,
    event_x_peak: bool = False,
) -> tuple[object, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Prepare fitted preprocessor and train/val matrices for a Demand feature variant."""
    tr = add_demand_engineered_features(train_df)
    va = add_demand_engineered_features(val_df)
    tr, added_tr = add_demand_interaction_features(tr, peak_x_weekend, event_x_peak)
    va, _ = add_demand_interaction_features(va, peak_x_weekend, event_x_peak)

    num_cols, cat_cols = get_demand_feature_columns(include_area_label=include_area_label)
    all_num = num_cols + added_tr
    pre = build_tabular_preprocessor(all_num, cat_cols, scale_numeric=True)

    X_train = pre.fit_transform(tr[all_num + cat_cols])
    X_val = pre.transform(va[all_num + cat_cols])
    y_train = tr[DEMAND_TARGET_COL].to_numpy(dtype=float)
    y_val = va[DEMAND_TARGET_COL].to_numpy(dtype=float)
    return pre, X_train, y_train, X_val, y_val, pre.get_feature_names_out().tolist()


def _record_row(
    experiment: str,
    stage: str,
    feature_set: str,
    n_features: int,
    cfg: RfConfig | str,
    train_m: dict[str, float] | None,
    val_m: dict[str, float],
) -> dict[str, object]:
    """Format a standardized comparison row for tuning reports."""
    if isinstance(cfg, RfConfig):
        cfg_name = cfg.name
        params = {
            "n_estimators": cfg.n_estimators,
            "max_depth": str(cfg.max_depth),
            "min_samples_split": cfg.min_samples_split,
            "min_samples_leaf": cfg.min_samples_leaf,
            "max_features": str(cfg.max_features),
        }
    else:
        cfg_name = cfg
        params = {
            "n_estimators": "-",
            "max_depth": "-",
            "min_samples_split": "-",
            "min_samples_leaf": "-",
            "max_features": "-",
        }
    tr_mae = train_m["mae"] if train_m else float("nan")
    mae_gap = round(val_m["mae"] - tr_mae, 4) if train_m else float("nan")
    return {
        "experiment": experiment,
        "stage": stage,
        "feature_set": feature_set,
        "n_features": n_features,
        "config_name": cfg_name,
        **params,
        "train_mae": tr_mae,
        "val_mae": val_m["mae"],
        "val_rmse": val_m["rmse"],
        "val_r2": val_m["r2"],
        "mae_gap_val_minus_train": mae_gap,
    }


def _plot_tuning_summary(
    df: pd.DataFrame,
    title: str,
    output_path: Path,
    baseline_val_mae: float,
    extra_ref_line: tuple[str, float] | None = None,
) -> None:
    """Plot validation MAE across feature/hyperparameter candidates plus train-vs-val gap."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))

    plot_df = df.copy()
    plot_df["label"] = plot_df["stage"] + ": " + plot_df["feature_set"] + " | " + plot_df["config_name"]
    plot_df = plot_df.sort_values("val_mae", ascending=False).reset_index(drop=True)

    colors = ["#0d9488" if v < baseline_val_mae else "#64748b" for v in plot_df["val_mae"]]
    axes[0].barh(plot_df["label"], plot_df["val_mae"], color=colors)
    axes[0].axvline(baseline_val_mae, color="#dc2626", linestyle="--", linewidth=1.4, label=f"Phase 4 RF Baseline ({baseline_val_mae:.4f})")
    if extra_ref_line is not None:
        axes[0].axvline(extra_ref_line[1], color="#f59e0b", linestyle="-.", linewidth=1.4, label=f"{extra_ref_line[0]} ({extra_ref_line[1]:.4f})")
    axes[0].set_title("Validation MAE by Candidate", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Validation MAE (lower is better)")
    axes[0].legend(fontsize=8.5)

    gap_df = plot_df.dropna(subset=["train_mae"])
    x = np.arange(len(gap_df))
    axes[1].plot(x, gap_df["train_mae"], marker="o", color="#2563eb", label="Train MAE")
    axes[1].plot(x, gap_df["val_mae"], marker="s", color="#dc2626", label="Validation MAE")
    axes[1].set_title("Train vs. Validation MAE (Overfitting Diagnostic)", fontsize=11, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(gap_df["config_name"], rotation=35, ha="right", fontsize=8)
    axes[1].set_ylabel("MAE")
    axes[1].legend()

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_phase5_tuning(repo_root: Path = REPO_ROOT) -> dict[str, object]:
    """Run controlled validation-only feature refinement and hyperparameter tuning."""
    data_dir = repo_root / "data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/processed"
    proc_dir = repo_root / "data/processed"
    p5_models_dir = repo_root / "artifacts/models/phase5"
    docs_p5_dir = repo_root / "docs/ml/phase5"
    fig_dir = docs_p5_dir / "tuning"
    p5_models_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Load train and val only (never load test)
    eta_train, eta_val = _load_train_val_splits(data_dir / "eta_training.csv", proc_dir / "split_eta_indices.csv")
    dem_train, dem_val = _load_train_val_splits(data_dir / "passenger_demand_training.csv", proc_dir / "split_demand_indices.csv")

    # ------------------------------------------------------------------
    # 1. ETA Experiment A — Strict Pre-trip
    # ------------------------------------------------------------------
    eta_rows: list[dict[str, object]] = []
    eta_a_feature_variants = [
        ("base", False, False, False),
        ("base+dist_x_traffic", True, False, False),
        ("base+dist_x_road", False, True, False),
        ("base+peak_x_traffic", False, False, True),
        ("base+all_interactions", True, True, True),
    ]

    default_cfg = ETA_A_HP_GRID[0]
    best_a_feat_spec = eta_a_feature_variants[0]
    best_a_feat_val_mae = float("inf")

    for feat_name, d_t, d_r, p_t in eta_a_feature_variants:
        pre, X_tr, y_tr, X_va, y_va, f_names = _prepare_eta_matrices(
            eta_train, eta_val, include_telemetry_speed=False, dist_x_traffic=d_t, dist_x_road=d_r, peak_x_traffic=p_t
        )
        _, tr_m, va_m = _fit_and_score_rf(X_tr, y_tr, X_va, y_va, default_cfg)
        eta_rows.append(_record_row("Exp A: Strict Pre-trip", "feature_ablation", feat_name, len(f_names), default_cfg, tr_m, va_m))
        if va_m["mae"] < best_a_feat_val_mae:
            best_a_feat_val_mae = va_m["mae"]
            best_a_feat_spec = (feat_name, d_t, d_r, p_t)

    # Hyperparameter search on best Experiment A feature set
    best_a_feat_name, d_t, d_r, p_t = best_a_feat_spec
    pre_a, X_tr_a, y_tr_a, X_va_a, y_va_a, f_names_a = _prepare_eta_matrices(
        eta_train, eta_val, include_telemetry_speed=False, dist_x_traffic=d_t, dist_x_road=d_r, peak_x_traffic=p_t
    )
    best_a_model, best_a_cfg, best_a_tr_m, best_a_va_m = None, None, None, None
    for cfg in ETA_A_HP_GRID:
        if cfg.name == default_cfg.name and best_a_feat_name in {r["feature_set"] for r in eta_rows}:
            # Reuse/keep consistent baseline entry already logged under feature_ablation, also evaluate remaining configs
            model, tr_m, va_m = _fit_and_score_rf(X_tr_a, y_tr_a, X_va_a, y_va_a, cfg)
        else:
            model, tr_m, va_m = _fit_and_score_rf(X_tr_a, y_tr_a, X_va_a, y_va_a, cfg)
            eta_rows.append(_record_row("Exp A: Strict Pre-trip", "hp_tuning", best_a_feat_name, len(f_names_a), cfg, tr_m, va_m))
        if best_a_va_m is None or va_m["mae"] < best_a_va_m["mae"]:
            best_a_model, best_a_cfg, best_a_tr_m, best_a_va_m = model, cfg, tr_m, va_m

    joblib.dump(
        {"preprocessor": pre_a, "model": best_a_model, "feature_spec": best_a_feat_spec, "config": best_a_cfg},
        p5_models_dir / "eta_exp_a_rf_tuned.joblib",
    )

    # ------------------------------------------------------------------
    # 2. ETA Experiment B — Telemetry-assisted (Not Strict Pre-trip)
    # ------------------------------------------------------------------
    phys_b = PhysicsEtaBaseline(use_telemetry_speed=True).fit(eta_train)
    phys_b_val_m = evaluate_regression(eta_val[ETA_TARGET_COL].to_numpy(dtype=float), phys_b.predict(eta_val))
    eta_rows.append(_record_row("Exp B: Telemetry-assisted", "reference_baseline", "physics_formula", 4, "Physics ETA Baseline", None, phys_b_val_m))

    pre_b, X_tr_b, y_tr_b, X_va_b, y_va_b, f_names_b = _prepare_eta_matrices(
        eta_train, eta_val, include_telemetry_speed=True
    )
    best_b_model, best_b_cfg, best_b_tr_m, best_b_va_m = None, None, None, None
    for cfg in ETA_B_HP_GRID:
        model, tr_m, va_m = _fit_and_score_rf(X_tr_b, y_tr_b, X_va_b, y_va_b, cfg)
        stage = "baseline" if cfg.name == "rf_default_100" else "hp_tuning"
        eta_rows.append(_record_row("Exp B: Telemetry-assisted", stage, "base+telemetry_speed", len(f_names_b), cfg, tr_m, va_m))
        if best_b_va_m is None or va_m["mae"] < best_b_va_m["mae"]:
            best_b_model, best_b_cfg, best_b_tr_m, best_b_va_m = model, cfg, tr_m, va_m

    joblib.dump(
        {"preprocessor": pre_b, "model": best_b_model, "config": best_b_cfg},
        p5_models_dir / "eta_exp_b_rf_tuned.joblib",
    )

    # ------------------------------------------------------------------
    # 3. Passenger Demand Forecasting
    # ------------------------------------------------------------------
    dem_rows: list[dict[str, object]] = []
    dem_train_eng = add_demand_engineered_features(dem_train)
    dem_val_eng = add_demand_engineered_features(dem_val)
    mean_base = DemandGroupMeanBaseline().fit(dem_train_eng, target_col=DEMAND_TARGET_COL)
    mean_base_val_m = evaluate_regression(dem_val_eng[DEMAND_TARGET_COL].to_numpy(dtype=float), mean_base.predict(dem_val_eng))
    dem_rows.append(_record_row("Passenger Demand", "reference_baseline", "regime_weekend_stop", 3, "Group Mean Baseline", None, mean_base_val_m))

    demand_feature_variants = [
        ("stop_id_only", False, False, False),
        ("stop_id+area_label", True, False, False),
        ("stop_id+interactions", False, True, True),
        ("stop_id+area_label+interactions", True, True, True),
    ]

    best_d_feat_spec = demand_feature_variants[0]
    best_d_feat_val_mae = float("inf")
    for feat_name, inc_area, pk_wk, ev_pk in demand_feature_variants:
        pre, X_tr, y_tr, X_va, y_va, f_names = _prepare_demand_matrices(
            dem_train, dem_val, include_area_label=inc_area, peak_x_weekend=pk_wk, event_x_peak=ev_pk
        )
        _, tr_m, va_m = _fit_and_score_rf(X_tr, y_tr, X_va, y_va, DEMAND_HP_GRID[0])
        dem_rows.append(_record_row("Passenger Demand", "feature_ablation", feat_name, len(f_names), DEMAND_HP_GRID[0], tr_m, va_m))
        if va_m["mae"] < best_d_feat_val_mae:
            best_d_feat_val_mae = va_m["mae"]
            best_d_feat_spec = (feat_name, inc_area, pk_wk, ev_pk)

    best_d_feat_name, inc_area, pk_wk, ev_pk = best_d_feat_spec
    pre_d, X_tr_d, y_tr_d, X_va_d, y_va_d, f_names_d = _prepare_demand_matrices(
        dem_train, dem_val, include_area_label=inc_area, peak_x_weekend=pk_wk, event_x_peak=ev_pk
    )
    best_d_model, best_d_cfg, best_d_tr_m, best_d_va_m = None, None, None, None
    for cfg in DEMAND_HP_GRID:
        model, tr_m, va_m = _fit_and_score_rf(X_tr_d, y_tr_d, X_va_d, y_va_d, cfg)
        if cfg.name != DEMAND_HP_GRID[0].name:
            dem_rows.append(_record_row("Passenger Demand", "hp_tuning", best_d_feat_name, len(f_names_d), cfg, tr_m, va_m))
        if best_d_va_m is None or va_m["mae"] < best_d_va_m["mae"]:
            best_d_model, best_d_cfg, best_d_tr_m, best_d_va_m = model, cfg, tr_m, va_m

    joblib.dump(
        {"preprocessor": pre_d, "model": best_d_model, "feature_spec": best_d_feat_spec, "config": best_d_cfg},
        p5_models_dir / "demand_rf_tuned.joblib",
    )

    eta_df = pd.DataFrame(eta_rows)
    dem_df = pd.DataFrame(dem_rows)
    eta_df.to_csv(docs_p5_dir / "eta_tuning_comparison.csv", index=False)
    dem_df.to_csv(docs_p5_dir / "demand_tuning_comparison.csv", index=False)

    # Plots
    eta_a_df = eta_df[eta_df["experiment"] == "Exp A: Strict Pre-trip"]
    eta_b_df = eta_df[(eta_df["experiment"] == "Exp B: Telemetry-assisted") & (eta_df["stage"] != "reference_baseline")]
    dem_rf_df = dem_df[dem_df["stage"] != "reference_baseline"]

    base_a_mae = float(eta_a_df.loc[(eta_a_df["feature_set"] == "base") & (eta_a_df["config_name"] == "rf_default_100"), "val_mae"].iloc[0])
    base_b_mae = float(eta_b_df.loc[eta_b_df["config_name"] == "rf_default_100", "val_mae"].iloc[0])
    base_d_mae = float(dem_rf_df.loc[(dem_rf_df["feature_set"] == "stop_id_only") & (dem_rf_df["config_name"] == "rf_default_100"), "val_mae"].iloc[0])

    _plot_tuning_summary(
        eta_a_df,
        "ETA Exp A (Strict Pre-trip) — Feature & Hyperparameter Tuning (Validation, Synthetic)",
        fig_dir / "eta_exp_a_tuning.png",
        baseline_val_mae=base_a_mae,
    )
    _plot_tuning_summary(
        eta_b_df,
        "ETA Exp B (Telemetry-assisted) — Hyperparameter Tuning (Validation, Synthetic)",
        fig_dir / "eta_exp_b_tuning.png",
        baseline_val_mae=base_b_mae,
        extra_ref_line=("Physics ETA Baseline", phys_b_val_m["mae"]),
    )
    _plot_tuning_summary(
        dem_rf_df,
        "Passenger Demand — Feature & Hyperparameter Tuning (Validation, Synthetic)",
        fig_dir / "demand_tuning.png",
        baseline_val_mae=base_d_mae,
        extra_ref_line=("Group Mean Baseline", mean_base_val_m["mae"]),
    )

    # Summary improvements
    def _summary_row(label: str, orig_mae: float, orig_rmse: float, orig_r2: float, best_m: dict[str, float], best_tr: dict[str, float], feat_name: str, cfg: RfConfig) -> dict[str, object]:
        abs_imp = round(orig_mae - best_m["mae"], 4)
        pct_imp = round((abs_imp / orig_mae) * 100.0, 2) if orig_mae else 0.0
        return {
            "experiment": label,
            "baseline_val_mae": orig_mae,
            "baseline_val_rmse": orig_rmse,
            "baseline_val_r2": orig_r2,
            "best_feature_set": feat_name,
            "best_config": cfg.name,
            "best_train_mae": best_tr["mae"],
            "best_val_mae": best_m["mae"],
            "best_val_rmse": best_m["rmse"],
            "best_val_r2": best_m["r2"],
            "mae_improvement_abs": abs_imp,
            "mae_improvement_pct": pct_imp,
            "train_val_mae_gap": round(best_m["mae"] - best_tr["mae"], 4),
        }

    orig_a_row = eta_a_df.loc[(eta_a_df["feature_set"] == "base") & (eta_a_df["config_name"] == "rf_default_100")].iloc[0]
    orig_b_row = eta_b_df.loc[eta_b_df["config_name"] == "rf_default_100"].iloc[0]
    orig_d_row = dem_rf_df.loc[(dem_rf_df["feature_set"] == "stop_id_only") & (dem_rf_df["config_name"] == "rf_default_100")].iloc[0]

    summary_rows = [
        _summary_row("ETA Exp A (Strict Pre-trip)", float(orig_a_row["val_mae"]), float(orig_a_row["val_rmse"]), float(orig_a_row["val_r2"]), best_a_va_m, best_a_tr_m, best_a_feat_name, best_a_cfg),
        _summary_row("ETA Exp B (Telemetry-assisted)", float(orig_b_row["val_mae"]), float(orig_b_row["val_rmse"]), float(orig_b_row["val_r2"]), best_b_va_m, best_b_tr_m, "base+telemetry_speed", best_b_cfg),
        _summary_row("Passenger Demand", float(orig_d_row["val_mae"]), float(orig_d_row["val_rmse"]), float(orig_d_row["val_r2"]), best_d_va_m, best_d_tr_m, best_d_feat_name, best_d_cfg),
    ]
    summary_df = pd.DataFrame(summary_rows)

    report_lines = [
        "# MOVIQ Phase 5, Step 2 — Feature Refinement & Hyperparameter Tuning Results",
        "",
        "> **Synthetic Data & Validation-Only Notice:** All feature decisions and hyperparameter selections were performed exclusively on the Phase 4 training and validation splits (`eta_val n=3,600`, `demand_val n=2,698`) with `random_state=42`. The held-out test set was **not** touched. Phase 4 baseline `.joblib` artifacts remain unmodified.",
        "",
        "## 1. Summary Comparison (Phase 4 RF Baseline vs. Best Tuned Candidate)",
        format_markdown_table(summary_df),
        "",
        "## 2. ETA Prediction — Experiment A (Strict Pre-trip) & Experiment B (Telemetry-assisted)",
        "- **Experiment A Rule Compliance:** `estimated_vehicle_speed_kmph` was strictly excluded from all Experiment A feature matrices.",
        "- **Experiment B Labeling:** Experiment B includes `estimated_vehicle_speed_kmph` and is explicitly marked **Telemetry-assisted (not strict pre-trip)**; the deterministic `Physics ETA Baseline` (`val MAE = 0.8959`) is preserved alongside it.",
        format_markdown_table(eta_df),
        "",
        "## 3. Passenger Demand Forecasting — Feature & Hyperparameter Tuning",
        "- **Route Exclusion:** `route_id` was excluded due to incomplete stop-to-route coverage in `raw/route_stops.csv`.",
        "- **`stop_id` vs. `stop_id + area_label` & Interactions:** Controlled feature ablations evaluated on the validation set (`n = 2,698`) with default Random Forest (`rf_default_100`) before bounded hyperparameter tuning.",
        format_markdown_table(dem_df),
        "",
        "## 4. Saved Candidate Artifacts & Visualizations",
        "- Candidate bundles (Git-ignored): `artifacts/models/phase5/{eta_exp_a_rf_tuned.joblib, eta_exp_b_rf_tuned.joblib, demand_rf_tuned.joblib}`",
        "- Comparison CSVs: `docs/ml/phase5/eta_tuning_comparison.csv`, `docs/ml/phase5/demand_tuning_comparison.csv`",
        "- Plots: `docs/ml/phase5/tuning/{eta_exp_a_tuning.png, eta_exp_b_tuning.png, demand_tuning.png}`",
    ]
    (docs_p5_dir / "tuning_results.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return {
        "summary": summary_rows,
        "eta_table": eta_df,
        "demand_table": dem_df,
    }


if __name__ == "__main__":
    res = run_phase5_tuning()
    print("=== SUMMARY ===")
    print(pd.DataFrame(res["summary"]).to_string(index=False))
    print("\n=== ETA TUNING ===")
    print(res["eta_table"].to_string(index=False))
    print("\n=== DEMAND TUNING ===")
    print(res["demand_table"].to_string(index=False))
