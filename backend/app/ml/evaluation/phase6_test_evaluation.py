"""Phase 6, Step 5: Final Held-Out Test Evaluation (RF vs. HistGradientBoosting).

Evaluates the selected Phase 5 Random Forest models and the selected Phase 6
HistGradientBoostingRegressor candidates once on the exact saved Phase 4
held-out test splits, without tuning, feature reselection, or test recalibration.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GroupKFold, KFold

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
EVALUATION_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(EVALUATION_DIR) not in sys.path:
    sys.path.insert(0, str(EVALUATION_DIR))

from _eda_utils import format_markdown_table
from _phase5_utils import attach_error_columns, summarize_grouped_errors, summarize_overall_errors
from backend.app.ml.features.demand_features import DEMAND_TARGET_COL, add_demand_engineered_features
from backend.app.ml.features.eta_features import (
    ETA_TARGET_COL,
    add_eta_engineered_features,
    add_eta_interaction_features,
)
from backend.app.ml.preprocessing.splits import RANDOM_SEED
from backend.app.ml.training.phase6_benchmarking import (
    HgbConfig,
    _cross_fitted_conformal_intervals,
    _interval_metrics,
    _make_hgb,
    _measure_inference_latency_ms,
    _prepare_demand_variant,
    _prepare_eta_variant,
)


def _load_split(raw_csv: Path, split_csv: Path, split_name: str) -> pd.DataFrame:
    """Load exact saved split rows from original dataset without modifying it."""
    raw_df = pd.read_csv(raw_csv)
    split_df = pd.read_csv(split_csv)
    ids = split_df.loc[split_df["split"] == split_name, "record_id"]
    return raw_df.set_index("record_id").loc[ids].reset_index()


def _assign_stop_volume_tier(stop_series: pd.Series, train_df: pd.DataFrame) -> pd.Series:
    """Group stops into High/Mid/Low volume tiers based strictly on training mean demand."""
    train_means = train_df.groupby("stop_id")[DEMAND_TARGET_COL].mean()
    q33, q67 = np.quantile(train_means.values, [1 / 3, 2 / 3])

    def _tier(sid: str) -> str:
        val = float(train_means.get(sid, train_means.mean()))
        if val >= q67:
            return "High-Volume Hub"
        if val >= q33:
            return "Mid-Volume Stop"
        return "Outer/Low-Volume Stop"

    return stop_series.map(_tier).rename("stop_group")


def _plot_task_test_comparison(
    task_title: str,
    y_true: np.ndarray,
    rf_preds: np.ndarray,
    hgb_preds: np.ndarray,
    sub_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot Actual vs Predicted, Residual comparison, and Subgroup MAE for RF vs HGB."""
    if not HAS_PLOTTING:
        return
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    axes[0].scatter(rf_preds, y_true, alpha=0.25, s=10, color="#2563eb", label="Selected RF")
    axes[0].scatter(hgb_preds, y_true, alpha=0.25, s=10, color="#0d9488", label="Candidate HGB")
    lim_max = max(float(np.max(y_true)), float(np.max(rf_preds)), float(np.max(hgb_preds)))
    lim_min = min(float(np.min(y_true)), float(np.min(rf_preds)), float(np.min(hgb_preds)))
    axes[0].plot([lim_min, lim_max], [lim_min, lim_max], color="#dc2626", linestyle="--", linewidth=1.4, label="y = x")
    axes[0].set_title(f"{task_title}: Actual vs. Predicted (Test)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    axes[0].legend(fontsize=8.5)

    sns.kdeplot(y_true - rf_preds, ax=axes[1], color="#2563eb", linewidth=2, label="Selected RF")
    sns.kdeplot(y_true - hgb_preds, ax=axes[1], color="#0d9488", linewidth=2, label="Candidate HGB")
    axes[1].axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.2)
    axes[1].set_title(f"{task_title}: Test Residual Density", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Signed Error (Actual - Pred)")
    axes[1].legend(fontsize=8.5)

    sns.barplot(
        data=sub_df,
        x="subgroup",
        y="mae",
        hue="model",
        ax=axes[2],
        palette={"Selected RF": "#2563eb", "Candidate HGB": "#0d9488"},
    )
    axes[2].set_title(f"{task_title}: Held-Out Test Subgroup MAE", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("Test MAE")
    axes[2].tick_params(axis="x", rotation=30)

    fig.suptitle(f"MOVIQ Phase 6 Final Test Evaluation — {task_title} (Synthetic)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_uncertainty_test(unc_df: pd.DataFrame, output_path: Path) -> None:
    """Plot 80% empirical coverage and interval width on the held-out test splits."""
    if not HAS_PLOTTING:
        return
    overall = unc_df[unc_df["subgroup"] == "overall"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.barplot(data=overall, x="task", y="coverage_80_pct", hue="method", ax=axes[0])
    axes[0].axhline(80.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Target 80%")
    axes[0].set_title("Held-Out Test: 80% Empirical Coverage", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Coverage (%)")
    axes[0].legend(fontsize=8)

    sns.barplot(data=overall, x="task", y="mean_width", hue="method", ax=axes[1])
    axes[1].set_title("Held-Out Test: Mean Interval Width", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Mean Width")
    axes[1].legend(fontsize=8)

    fig.suptitle("MOVIQ Phase 6 Final Test — 80% Prediction Interval Evaluation (Synthetic)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _score_model_on_test(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    fit_time_s: float,
    experiment: str,
    model_label: str,
    model_family: str,
    feature_desc: str,
    n_features: int,
    hyperparams: dict[str, Any],
) -> tuple[dict[str, Any], np.ndarray]:
    """Score a pre-fitted model once on the held-out test matrix."""
    preds = model.predict(X_test)
    scored = attach_error_columns(pd.DataFrame({"actual": y_test, "predicted": preds}), "actual")
    overall = summarize_overall_errors(scored, "actual")
    batch_ms, single_ms = _measure_inference_latency_ms(model, X_test)

    row = {
        "experiment": experiment,
        "model_label": model_label,
        "model_family": model_family,
        "features": feature_desc,
        "n_features": n_features,
        "hyperparams_json": json.dumps(hyperparams, sort_keys=True),
        "n_test": overall["n_rows"],
        "test_mae": overall["mae"],
        "test_rmse": overall["rmse"],
        "test_r2": overall["r2"],
        "test_median_ae": overall["median_abs_error"],
        "test_p95_ae": overall["p95_abs_error"],
        "test_mean_signed_error": overall["mean_signed_error"],
        "fit_time_s": round(fit_time_s, 3),
        "test_batch_latency_ms": batch_ms,
        "single_row_latency_ms": single_ms,
    }
    return row, preds


def run_phase6_final_test_evaluation(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Run the single final held-out test evaluation for Phase 6 Step 5."""
    raw_dir = repo_root / "data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/processed"
    proc_dir = repo_root / "data/processed"
    inf_dir = repo_root / "artifacts/models/inference"
    bench_dir = repo_root / "artifacts/models/phase6_bench"
    docs_dir = repo_root / "docs/ml/phase6"
    plots_dir = docs_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    eta_train = _load_split(raw_dir / "eta_training.csv", proc_dir / "split_eta_indices.csv", "train")
    eta_test = _load_split(raw_dir / "eta_training.csv", proc_dir / "split_eta_indices.csv", "test")
    dem_train = _load_split(raw_dir / "passenger_demand_training.csv", proc_dir / "split_demand_indices.csv", "train")
    dem_test = _load_split(raw_dir / "passenger_demand_training.csv", proc_dir / "split_demand_indices.csv", "test")

    assert len(eta_train) == 16800 and len(eta_test) == 3600
    assert len(dem_train) == 12600 and len(dem_test) == 2698
    assert set(eta_train["record_id"]).isdisjoint(eta_test["record_id"])
    assert set(dem_train["record_id"]).isdisjoint(dem_test["record_id"])

    # ------------------------------------------------------------------
    # A. ETA EXPERIMENT A (STRICT PRE-TRIP) — HELD-OUT TEST
    # ------------------------------------------------------------------
    rf_a_bundle = joblib.load(inf_dir / "eta_exp_a_strict_pre_trip.joblib")
    assert "estimated_vehicle_speed_kmph" not in rf_a_bundle["feature_names"]
    eta_test_eng = add_eta_engineered_features(eta_test)
    eta_test_inter, _ = add_eta_interaction_features(eta_test_eng, True, True, True)
    X_te_a_rf = rf_a_bundle["preprocessor"].transform(eta_test_inter[rf_a_bundle["numeric_columns"] + rf_a_bundle["categorical_columns"]])
    y_te_a = eta_test[ETA_TARGET_COL].to_numpy(dtype=float)

    # Reproducible in-memory fit timing for RF (verified parity)
    _, X_tr_a_rf, y_tr_a, _, _, _, _ = _prepare_eta_variant(eta_train, eta_test, "all_interactions", "ohe")
    t0 = time.perf_counter()
    rf_a_timed = RandomForestRegressor(**rf_a_bundle["hyperparameters"]).fit(X_tr_a_rf, y_tr_a)
    rf_a_fit_s = time.perf_counter() - t0
    assert np.allclose(rf_a_timed.predict(X_te_a_rf), rf_a_bundle["model"].predict(X_te_a_rf), atol=1e-12)

    rf_a_row, rf_a_test_preds = _score_model_on_test(
        rf_a_bundle["model"], X_te_a_rf, y_te_a, rf_a_fit_s,
        "ETA Exp A (Strict Pre-trip)", "Selected Phase 5 RF", "RandomForest",
        "ohe + all_interactions", 31, rf_a_bundle["hyperparameters"],
    )

    # Selected Phase 6 HGB (loaded from phase6_bench artifact, verified config)
    hgb_a_bundle = joblib.load(bench_dir / "eta_exp_a_hgb_best.joblib")
    assert hgb_a_bundle["config"]["name"] == "hgb_abs_lr05_it200_l31_m20"
    assert "estimated_vehicle_speed_kmph" not in hgb_a_bundle["feature_names"]
    pre_a_hgb, X_tr_a_hgb, y_tr_a_hgb, X_te_a_hgb, y_te_a_hgb, fnames_a_hgb, _ = _prepare_eta_variant(
        eta_train, eta_test, "dist_x_traffic", "ohe"
    )
    assert fnames_a_hgb == hgb_a_bundle["feature_names"]
    cfg_eta = HgbConfig(**hgb_a_bundle["config"])
    t0 = time.perf_counter()
    hgb_a_timed = _make_hgb(cfg_eta, None).fit(X_tr_a_hgb, y_tr_a_hgb)
    hgb_a_fit_s = time.perf_counter() - t0
    assert np.allclose(hgb_a_timed.predict(X_te_a_hgb), hgb_a_bundle["model"].predict(X_te_a_hgb), atol=1e-12)

    hgb_a_row, hgb_a_test_preds = _score_model_on_test(
        hgb_a_bundle["model"], X_te_a_hgb, y_te_a_hgb, hgb_a_fit_s,
        "ETA Exp A (Strict Pre-trip)", "Selected Phase 6 HGB", "HGB",
        "ohe + distance_x_traffic", 27, hgb_a_bundle["config"],
    )

    eta_test_comp_df = pd.DataFrame([rf_a_row, hgb_a_row])

    eta_test_scored = eta_test.copy()
    eta_test_scored["traffic_level"] = pd.cut(
        eta_test_scored["traffic_index_0_1"],
        bins=[0.0, 0.35, 0.65, 1.01],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    )
    eta_sub_frames = []
    for label, preds in [("Selected RF", rf_a_test_preds), ("Candidate HGB", hgb_a_test_preds)]:
        sub_df = attach_error_columns(eta_test_scored.assign(predicted=preds), ETA_TARGET_COL)
        for grp_col in ("road_type", "is_peak_hour", "traffic_level"):
            g = summarize_grouped_errors(sub_df, grp_col, ETA_TARGET_COL)
            g["subgroup"] = grp_col + "=" + g[grp_col].astype(str)
            g["model"] = label
            eta_sub_frames.append(g[["model", "subgroup", "count", "mean_actual", "mean_pred", "mae", "rmse", "mean_signed_error", "p95_abs_error"]])
    eta_sub_df = pd.concat(eta_sub_frames, ignore_index=True)

    # ------------------------------------------------------------------
    # B. PASSENGER DEMAND — HELD-OUT TEST
    # ------------------------------------------------------------------
    rf_d_bundle = joblib.load(inf_dir / "demand_stop_area.joblib")
    assert rf_d_bundle["feature_count"] == 71
    dem_test_eng = add_demand_engineered_features(dem_test)
    X_te_d_rf = rf_d_bundle["preprocessor"].transform(dem_test_eng[rf_d_bundle["numeric_columns"] + rf_d_bundle["categorical_columns"]])
    y_te_d = dem_test[DEMAND_TARGET_COL].to_numpy(dtype=float)

    _, X_tr_d_rf, y_tr_d, _, _, _, _ = _prepare_demand_variant(dem_train, dem_test, "stop_area", "ohe")
    t0 = time.perf_counter()
    rf_d_timed = RandomForestRegressor(**rf_d_bundle["hyperparameters"]).fit(X_tr_d_rf, y_tr_d)
    rf_d_fit_s = time.perf_counter() - t0
    assert np.allclose(rf_d_timed.predict(X_te_d_rf), rf_d_bundle["model"].predict(X_te_d_rf), atol=1e-12)

    rf_d_row, rf_d_test_preds = _score_model_on_test(
        rf_d_bundle["model"], X_te_d_rf, y_te_d, rf_d_fit_s,
        "Passenger Demand", "Selected Phase 5 RF", "RandomForest",
        "ohe + stop_id + area_label", 71, rf_d_bundle["hyperparameters"],
    )

    hgb_d_bundle = joblib.load(bench_dir / "demand_hgb_best.joblib")
    assert hgb_d_bundle["config"]["name"] == "hgb_sq_lr03_it300_l31_m20"
    pre_d_hgb, X_tr_d_hgb, y_tr_d_hgb, X_te_d_hgb, y_te_d_hgb, fnames_d_hgb, cat_idx_d = _prepare_demand_variant(
        dem_train, dem_test, "stop_area", "native_ordinal"
    )
    assert fnames_d_hgb == hgb_d_bundle["feature_names"]
    cfg_dem = HgbConfig(**hgb_d_bundle["config"])
    t0 = time.perf_counter()
    hgb_d_timed = _make_hgb(cfg_dem, cat_idx_d).fit(X_tr_d_hgb, y_tr_d_hgb)
    hgb_d_fit_s = time.perf_counter() - t0
    assert np.allclose(hgb_d_timed.predict(X_te_d_hgb), hgb_d_bundle["model"].predict(X_te_d_hgb), atol=1e-12)

    hgb_d_row, hgb_d_test_preds = _score_model_on_test(
        hgb_d_bundle["model"], X_te_d_hgb, y_te_d_hgb, hgb_d_fit_s,
        "Passenger Demand", "Selected Phase 6 HGB", "HGB",
        "native_ordinal + stop_id + area_label", 13, hgb_d_bundle["config"],
    )

    dem_test_comp_df = pd.DataFrame([rf_d_row, hgb_d_row])

    dem_test_eng["stop_group"] = _assign_stop_volume_tier(dem_test_eng["stop_id"], dem_train)
    dem_sub_frames = []
    for label, preds in [("Selected RF", rf_d_test_preds), ("Candidate HGB", hgb_d_test_preds)]:
        sub_df = attach_error_columns(dem_test_eng.assign(predicted=preds), DEMAND_TARGET_COL)
        for grp_col in ("special_event_flag", "hour_regime", "is_weekend", "stop_group"):
            g = summarize_grouped_errors(sub_df, grp_col, DEMAND_TARGET_COL)
            g["subgroup"] = grp_col + "=" + g[grp_col].astype(str)
            g["model"] = label
            dem_sub_frames.append(g[["model", "subgroup", "count", "mean_actual", "mean_pred", "mae", "rmse", "mean_signed_error", "p95_abs_error"]])
    dem_sub_df = pd.concat(dem_sub_frames, ignore_index=True)

    # ------------------------------------------------------------------
    # C. UNCERTAINTY EVALUATION ON HELD-OUT TEST (NO TEST RECALIBRATION)
    # ------------------------------------------------------------------
    unc_rows: list[dict[str, Any]] = []

    # ETA Uncertainty
    eta_road_tr = eta_train["road_type"].reset_index(drop=True)
    eta_road_te = eta_test["road_type"].reset_index(drop=True)

    rf_a_trees = np.column_stack([t.predict(X_te_a_rf) for t in rf_a_bundle["model"].estimators_])
    unc_rows.extend(_interval_metrics(
        y_te_a, rf_a_test_preds, np.percentile(rf_a_trees, 10, axis=1), np.percentile(rf_a_trees, 90, axis=1),
        "RF Tree Quantiles (p10-p90)", "ETA Exp A", eta_road_te,
    ))

    hgb_eta_q10 = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.10, learning_rate=cfg_eta.learning_rate, max_iter=cfg_eta.max_iter,
        max_leaf_nodes=cfg_eta.max_leaf_nodes, max_depth=cfg_eta.max_depth, min_samples_leaf=cfg_eta.min_samples_leaf,
        l2_regularization=cfg_eta.l2_regularization, early_stopping=False, random_state=RANDOM_SEED,
    ).fit(X_tr_a_hgb, y_tr_a_hgb)
    hgb_eta_q90 = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.90, learning_rate=cfg_eta.learning_rate, max_iter=cfg_eta.max_iter,
        max_leaf_nodes=cfg_eta.max_leaf_nodes, max_depth=cfg_eta.max_depth, min_samples_leaf=cfg_eta.min_samples_leaf,
        l2_regularization=cfg_eta.l2_regularization, early_stopping=False, random_state=RANDOM_SEED,
    ).fit(X_tr_a_hgb, y_tr_a_hgb)
    unc_rows.extend(_interval_metrics(
        y_te_a, hgb_a_test_preds,
        np.maximum(0.0, hgb_eta_q10.predict(X_te_a_hgb)),
        np.maximum(0.0, hgb_eta_q90.predict(X_te_a_hgb)),
        "HGB Quantile Regression (q10/q90)", "ETA Exp A", eta_road_te,
    ))

    eta_conf_lo, eta_conf_hi = _cross_fitted_conformal_intervals(
        X_tr_a_hgb, y_tr_a_hgb, X_te_a_hgb, hgb_a_test_preds,
        eta_road_tr, eta_road_te,
        lambda: _make_hgb(cfg_eta, None),
        KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED), cv_groups=None, alpha=0.20,
    )
    unc_rows.extend(_interval_metrics(y_te_a, hgb_a_test_preds, eta_conf_lo, eta_conf_hi, "5-Fold OOF Conformal (by road_type)", "ETA Exp A", eta_road_te))

    # Demand Uncertainty
    dem_tr_eng = add_demand_engineered_features(dem_train)
    dem_strat_tr = (dem_tr_eng["hour_regime"].astype(str) + "_ev" + dem_tr_eng["special_event_flag"].astype(str)).rename("regime_event")
    dem_strat_te = (dem_test_eng["hour_regime"].astype(str) + "_ev" + dem_test_eng["special_event_flag"].astype(str)).rename("regime_event")

    rf_d_trees = np.column_stack([t.predict(X_te_d_rf) for t in rf_d_bundle["model"].estimators_])
    unc_rows.extend(_interval_metrics(
        y_te_d, rf_d_test_preds, np.percentile(rf_d_trees, 10, axis=1), np.percentile(rf_d_trees, 90, axis=1),
        "RF Tree Quantiles (p10-p90)", "Demand", dem_strat_te,
    ))

    hgb_dem_q10 = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.10, learning_rate=cfg_dem.learning_rate, max_iter=cfg_dem.max_iter,
        max_leaf_nodes=cfg_dem.max_leaf_nodes, max_depth=cfg_dem.max_depth, min_samples_leaf=cfg_dem.min_samples_leaf,
        l2_regularization=cfg_dem.l2_regularization, categorical_features=cat_idx_d, early_stopping=False, random_state=RANDOM_SEED,
    ).fit(X_tr_d_hgb, y_tr_d_hgb)
    hgb_dem_q90 = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.90, learning_rate=cfg_dem.learning_rate, max_iter=cfg_dem.max_iter,
        max_leaf_nodes=cfg_dem.max_leaf_nodes, max_depth=cfg_dem.max_depth, min_samples_leaf=cfg_dem.min_samples_leaf,
        l2_regularization=cfg_dem.l2_regularization, categorical_features=cat_idx_d, early_stopping=False, random_state=RANDOM_SEED,
    ).fit(X_tr_d_hgb, y_tr_d_hgb)
    unc_rows.extend(_interval_metrics(
        y_te_d, hgb_d_test_preds,
        np.maximum(0.0, hgb_dem_q10.predict(X_te_d_hgb)),
        np.maximum(0.0, hgb_dem_q90.predict(X_te_d_hgb)),
        "HGB Quantile Regression (q10/q90)", "Demand", dem_strat_te,
    ))

    fkeys_cols = [c for c in dem_train.columns if c not in {"record_id", DEMAND_TARGET_COL}]
    dem_cv_groups = dem_train[fkeys_cols].astype(str).agg("|".join, axis=1).to_numpy()
    dem_conf_lo, dem_conf_hi = _cross_fitted_conformal_intervals(
        X_tr_d_hgb, y_tr_d_hgb, X_te_d_hgb, hgb_d_test_preds,
        dem_strat_tr, dem_strat_te,
        lambda: _make_hgb(cfg_dem, cat_idx_d),
        GroupKFold(n_splits=5), cv_groups=dem_cv_groups, alpha=0.20,
    )
    unc_rows.extend(_interval_metrics(y_te_d, hgb_d_test_preds, dem_conf_lo, dem_conf_hi, "5-Fold Group OOF Conformal (by regime_event)", "Demand", dem_strat_te))

    unc_df = pd.DataFrame(unc_rows)

    # Save CSV tables
    eta_test_comp_df.to_csv(docs_dir / "final_test_eta_comparison.csv", index=False)
    dem_test_comp_df.to_csv(docs_dir / "final_test_demand_comparison.csv", index=False)
    unc_df.to_csv(docs_dir / "final_test_uncertainty_comparison.csv", index=False)

    # Generate plots
    _plot_task_test_comparison("ETA Exp A (Strict Pre-trip)", y_te_a, rf_a_test_preds, hgb_a_test_preds, eta_sub_df, plots_dir / "final_test_eta_rf_vs_hgb.png")
    _plot_task_test_comparison("Passenger Demand", y_te_d, rf_d_test_preds, hgb_d_test_preds, dem_sub_df, plots_dir / "final_test_demand_rf_vs_hgb.png")
    _plot_uncertainty_test(unc_df, plots_dir / "final_test_uncertainty.png")

    # Compute exact test deltas and recommendations
    eta_mae_imp = round(rf_a_row["test_mae"] - hgb_a_row["test_mae"], 4)
    eta_mae_pct = round((eta_mae_imp / rf_a_row["test_mae"]) * 100.0, 2)
    dem_mae_imp = round(rf_d_row["test_mae"] - hgb_d_row["test_mae"], 4)
    dem_mae_pct = round((dem_mae_imp / rf_d_row["test_mae"]) * 100.0, 2)

    eta_rec = (
        f"HGB (`{hgb_a_row['test_mae']}` min) outperforms RF (`{rf_a_row['test_mae']}` min) by `{eta_mae_imp}` min (`{eta_mae_pct}%`). Recommend promoting HGB after explicit user approval."
        if hgb_a_row["test_mae"] < rf_a_row["test_mae"]
        else f"HGB (`{hgb_a_row['test_mae']}` min) does not beat RF (`{rf_a_row['test_mae']}` min). Retain Random Forest."
    )
    dem_rec = (
        f"HGB (`{hgb_d_row['test_mae']}` boardings/hr) outperforms RF (`{rf_d_row['test_mae']}`) by `{dem_mae_imp}` (`{dem_mae_pct}%`). Recommend promoting HGB after explicit user approval."
        if hgb_d_row["test_mae"] < rf_d_row["test_mae"]
        else f"HGB (`{hgb_d_row['test_mae']}`) does not beat RF (`{rf_d_row['test_mae']}`). Retain Random Forest."
    )

    eta_disp = ["model_label", "model_family", "features", "n_features", "n_test", "test_mae", "test_rmse", "test_r2", "test_median_ae", "test_p95_ae", "test_mean_signed_error", "fit_time_s", "single_row_latency_ms"]
    report_lines = [
        "# MOVIQ Phase 6, Step 5 — Final Held-Out Test Evaluation Report",
        "",
        "> **Synthetic Data & Final Evaluation Notice:** Evaluated once on the exact saved Phase 4 held-out test splits (`eta_test=3,600`, `demand_test=2,698`) from `MOVIQ_Bhopal_Synthetic_Dataset` (`v1.0`). Zero hyperparameter tuning, zero feature reselection, and zero test-set calibration occurred. Existing Phase 4, Phase 5, and `artifacts/models/inference/` bundles remain unmodified.",
        "",
        "## 1. ETA Experiment A (Strict Pre-trip) — Held-Out Test Results (`n = 3,600`)",
        f"- **Outcome:** {eta_rec}",
        format_markdown_table(eta_test_comp_df[eta_disp]),
        "",
        "### ETA Test Subgroup Errors (Road Type, Peak Hours, Traffic Level)",
        format_markdown_table(eta_sub_df),
        "",
        "## 2. Passenger Demand Forecasting — Held-Out Test Results (`n = 2,698`)",
        f"- **Outcome:** {dem_rec}",
        format_markdown_table(dem_test_comp_df[eta_disp]),
        "",
        "### Demand Test Subgroup Errors (Special Event, Hour Regime, Weekend, Stop Group)",
        format_markdown_table(dem_sub_df),
        "",
        "## 3. Uncertainty Estimation — Held-Out Test Results (80% Intervals, Training-Calibrated Only)",
        "- **Rule Compliance:** Quantile HGB models and 5-fold cross-fitted OOF conformal quantiles were calibrated strictly from `train` splits only and applied directly to `test` without recalibration.",
        format_markdown_table(unc_df),
        "",
        "## 4. Saved Deliverables",
        "- CSVs: `docs/ml/phase6/{final_test_eta_comparison.csv, final_test_demand_comparison.csv, final_test_uncertainty_comparison.csv}`",
        "- Plots (`docs/ml/phase6/plots/`): `final_test_eta_rf_vs_hgb.png`, `final_test_demand_rf_vs_hgb.png`, `final_test_uncertainty.png`" if HAS_PLOTTING else "- Plots: skipped (matplotlib unavailable)",
    ]
    (docs_dir / "final_test_evaluation.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return {
        "eta_test": eta_test_comp_df[eta_disp].to_dict(orient="records"),
        "demand_test": dem_test_comp_df[eta_disp].to_dict(orient="records"),
        "eta_mae_improvement": {"abs": eta_mae_imp, "pct": eta_mae_pct},
        "demand_mae_improvement": {"abs": dem_mae_imp, "pct": dem_mae_pct},
        "uncertainty_overall": unc_df[unc_df["subgroup"] == "overall"].to_dict(orient="records"),
    }


if __name__ == "__main__":
    out = run_phase6_final_test_evaluation()
    print(json.dumps(out, indent=2))
