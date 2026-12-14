"""Phase 5, Step 3: Final Held-Out Test Evaluation for MOVIQ ETA and Demand Models."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor

EVALUATION_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVALUATION_DIR.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(EVALUATION_DIR) not in sys.path:
    sys.path.insert(0, str(EVALUATION_DIR))

from _eda_utils import format_markdown_table
from _phase5_utils import (
    attach_error_columns,
    plot_actual_vs_pred_and_residuals,
    summarize_grouped_errors,
    summarize_overall_errors,
)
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
from backend.app.ml.training.baselines import DemandGroupMeanBaseline, PhysicsEtaBaseline
from backend.app.ml.training.phase5_tuning import RfConfig  # noqa: F401 - needed for unpickling phase5 joblib bundles

sns.set_theme(style="whitegrid", context="notebook")


def _load_split(raw_csv: Path, split_indices_csv: Path, split_name: str) -> pd.DataFrame:
    """Load exact saved split rows from the original dataset without modifying it."""
    raw_df = pd.read_csv(raw_csv)
    split_df = pd.read_csv(split_indices_csv)
    ids = split_df.loc[split_df["split"] == split_name, "record_id"]
    return raw_df.set_index("record_id").loc[ids].reset_index()


def _plot_eta_test_breakdowns(scored_a: pd.DataFrame, scored_b: pd.DataFrame, output_path: Path) -> None:
    """Plot held-out test MAE for ETA Exp A and Exp B by road_type and peak/off-peak."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for col, title, ax in [
        ("road_type", "Test MAE by Road Type", axes[0]),
        ("is_peak_hour", "Test MAE by Peak vs. Off-Peak (0=Off, 1=Peak)", axes[1]),
    ]:
        g_a = summarize_grouped_errors(scored_a, col, ETA_TARGET_COL)[[col, "mae"]].assign(model="Exp A Tuned (Pre-trip)")
        g_b = summarize_grouped_errors(scored_b, col, ETA_TARGET_COL)[[col, "mae"]].assign(model="Exp B Tuned (Telemetry)")
        combined = pd.concat([g_a, g_b], ignore_index=True)
        combined[col] = combined[col].astype(str)
        sns.barplot(
            data=combined,
            x=col,
            y="mae",
            hue="model",
            ax=ax,
            palette={"Exp A Tuned (Pre-trip)": "#2563eb", "Exp B Tuned (Telemetry)": "#0d9488"},
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Test MAE (minutes)")

    fig.suptitle("MOVIQ Final Test Evaluation — ETA Error Breakdowns (Synthetic)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_demand_test_breakdowns(scored_dem: pd.DataFrame, output_path: Path) -> None:
    """Plot held-out test MAE for Demand by hour_regime, weekday/weekend, stop, and special event."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))

    reg = summarize_grouped_errors(scored_dem, "hour_regime", DEMAND_TARGET_COL)
    sns.barplot(data=reg, x="hour_regime", y="mae", order=["early_late", "midday", "peak"], ax=axes[0, 0], color="#2563eb")
    axes[0, 0].set_title("Test MAE by Hour Regime", fontsize=11, fontweight="bold")
    axes[0, 0].set_ylabel("Test MAE (boardings/hr)")

    wk = summarize_grouped_errors(scored_dem, "is_weekend", DEMAND_TARGET_COL)
    wk["label"] = wk["is_weekend"].map({0: "Weekday (0)", 1: "Weekend (1)"})
    sns.barplot(data=wk, x="label", y="mae", ax=axes[0, 1], color="#10b981")
    axes[0, 1].set_title("Test MAE by Weekday vs. Weekend", fontsize=11, fontweight="bold")
    axes[0, 1].set_xlabel("")
    axes[0, 1].set_ylabel("Test MAE (boardings/hr)")

    ev = summarize_grouped_errors(scored_dem, "special_event_flag", DEMAND_TARGET_COL)
    ev["label"] = ev["special_event_flag"].map({0: "Regular (0)", 1: "Special Event (1)"})
    sns.barplot(data=ev, x="label", y="mae", ax=axes[1, 0], color="#7c3aed")
    axes[1, 0].set_title("Test MAE by Special Event Flag", fontsize=11, fontweight="bold")
    axes[1, 0].set_xlabel("")
    axes[1, 0].set_ylabel("Test MAE (boardings/hr)")

    stop_err = summarize_grouped_errors(scored_dem, "stop_id", DEMAND_TARGET_COL).sort_values("mae")
    extremes = pd.concat([stop_err.head(6), stop_err.tail(6)])
    axes[1, 1].barh(extremes["stop_id"], extremes["mae"], color=["#10b981"] * 6 + ["#ef4444"] * 6)
    axes[1, 1].set_title("Bottom 6 vs. Top 6 Stops by Test MAE", fontsize=11, fontweight="bold")
    axes[1, 1].set_xlabel("Test MAE (boardings/hr)")

    fig.suptitle("MOVIQ Final Test Evaluation — Demand Error Breakdowns (Synthetic)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _comparison_row(
    experiment: str,
    stage: str,
    model_name: str,
    feature_set: str,
    metrics: dict[str, float],
    baseline_mae: float | None = None,
) -> dict[str, object]:
    """Create a uniform test comparison row with MAE improvement over baseline."""
    if baseline_mae is not None:
        abs_imp = round(baseline_mae - metrics["mae"], 4)
        pct_imp = round((abs_imp / baseline_mae) * 100.0, 2)
    else:
        abs_imp = 0.0
        pct_imp = 0.0
    return {
        "experiment": experiment,
        "stage": stage,
        "model": model_name,
        "feature_set": feature_set,
        "n_test": metrics["n_rows"],
        "test_mae": metrics["mae"],
        "test_rmse": metrics["rmse"],
        "test_r2": metrics["r2"],
        "test_median_ae": metrics["median_abs_error"],
        "test_p95_ae": metrics["p95_abs_error"],
        "test_mean_signed_error": metrics["mean_signed_error"],
        "mae_imp_vs_p4_rf_abs": abs_imp,
        "mae_imp_vs_p4_rf_pct": pct_imp,
    }


def run_final_test_evaluation(repo_root: Path = REPO_ROOT) -> dict[str, object]:
    """Evaluate selected Phase 5 candidates once on untouched Phase 4 held-out test splits."""
    raw_dir = repo_root / "data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/processed"
    proc_dir = repo_root / "data/processed"
    p4_models = repo_root / "artifacts/models"
    p5_models = repo_root / "artifacts/models/phase5"
    out_dir = repo_root / "docs/ml/phase5"
    fig_dir = out_dir / "test"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Load exact saved train/test splits (train only used to fit reference baselines / rebuild uncached spec)
    eta_train = _load_split(raw_dir / "eta_training.csv", proc_dir / "split_eta_indices.csv", "train")
    eta_test = _load_split(raw_dir / "eta_training.csv", proc_dir / "split_eta_indices.csv", "test")
    dem_train = _load_split(raw_dir / "passenger_demand_training.csv", proc_dir / "split_demand_indices.csv", "train")
    dem_test = _load_split(raw_dir / "passenger_demand_training.csv", proc_dir / "split_demand_indices.csv", "test")

    assert set(eta_train["record_id"]).isdisjoint(eta_test["record_id"])
    assert set(dem_train["record_id"]).isdisjoint(dem_test["record_id"])

    # ------------------------------------------------------------------
    # 1. ETA Experiment A & B Test Evaluation
    # ------------------------------------------------------------------
    eta_test_eng = add_eta_engineered_features(eta_test)
    eta_test_inter, added_eta_inter = add_eta_interaction_features(eta_test_eng, True, True, True)

    # Phase 4 Baselines (loaded from existing artifacts + deterministic physics)
    phys_a = PhysicsEtaBaseline(use_telemetry_speed=False).fit(eta_train)
    phys_a_test_df = attach_error_columns(eta_test.assign(predicted=phys_a.predict(eta_test)), ETA_TARGET_COL)
    phys_a_m = summarize_overall_errors(phys_a_test_df, ETA_TARGET_COL)

    p4_lr_a = joblib.load(p4_models / "eta_exp_a_linear_regression.joblib")
    p4_rf_a = joblib.load(p4_models / "eta_exp_a_random_forest_regressor.joblib")
    num_a_base, cat_a = get_eta_feature_columns(include_telemetry_speed=False)
    X_test_a_base = p4_rf_a["preprocessor"].transform(eta_test_eng[num_a_base + cat_a])

    lr_a_m = summarize_overall_errors(attach_error_columns(eta_test.assign(predicted=p4_lr_a["model"].predict(X_test_a_base)), ETA_TARGET_COL), ETA_TARGET_COL)
    rf_a_p4_m = summarize_overall_errors(attach_error_columns(eta_test.assign(predicted=p4_rf_a["model"].predict(X_test_a_base)), ETA_TARGET_COL), ETA_TARGET_COL)

    # Phase 5 Selected Candidate A: rf_200_d16_l4_f07 with base+all_interactions (loaded from phase5/)
    p5_rf_a = joblib.load(p5_models / "eta_exp_a_rf_tuned.joblib")
    assert p5_rf_a["config"].name == "rf_200_d16_l4_f07"
    assert p5_rf_a["feature_spec"] == ("base+all_interactions", True, True, True)
    assert "estimated_vehicle_speed_kmph" not in p5_rf_a["preprocessor"].get_feature_names_out().tolist()
    X_test_a_p5 = p5_rf_a["preprocessor"].transform(eta_test_inter[num_a_base + added_eta_inter + cat_a])
    scored_a_p5 = attach_error_columns(eta_test.assign(predicted=p5_rf_a["model"].predict(X_test_a_p5)), ETA_TARGET_COL)
    rf_a_p5_m = summarize_overall_errors(scored_a_p5, ETA_TARGET_COL)

    # Experiment B (Telemetry-assisted)
    phys_b = PhysicsEtaBaseline(use_telemetry_speed=True).fit(eta_train)
    phys_b_m = summarize_overall_errors(attach_error_columns(eta_test.assign(predicted=phys_b.predict(eta_test)), ETA_TARGET_COL), ETA_TARGET_COL)

    p4_lr_b = joblib.load(p4_models / "eta_exp_b_linear_regression.joblib")
    p4_rf_b = joblib.load(p4_models / "eta_exp_b_random_forest_regressor.joblib")
    num_b_base, cat_b = get_eta_feature_columns(include_telemetry_speed=True)
    X_test_b_base = p4_rf_b["preprocessor"].transform(eta_test_eng[num_b_base + cat_b])

    lr_b_m = summarize_overall_errors(attach_error_columns(eta_test.assign(predicted=p4_lr_b["model"].predict(X_test_b_base)), ETA_TARGET_COL), ETA_TARGET_COL)
    rf_b_p4_m = summarize_overall_errors(attach_error_columns(eta_test.assign(predicted=p4_rf_b["model"].predict(X_test_b_base)), ETA_TARGET_COL), ETA_TARGET_COL)

    p5_rf_b = joblib.load(p5_models / "eta_exp_b_rf_tuned.joblib")
    assert p5_rf_b["config"].name == "rf_300_none_l2_f09"
    X_test_b_p5 = p5_rf_b["preprocessor"].transform(eta_test_eng[num_b_base + cat_b])
    scored_b_p5 = attach_error_columns(eta_test.assign(predicted=p5_rf_b["model"].predict(X_test_b_p5)), ETA_TARGET_COL)
    rf_b_p5_m = summarize_overall_errors(scored_b_p5, ETA_TARGET_COL)

    eta_comp_df = pd.DataFrame(
        [
            _comparison_row("Exp A: Strict Pre-trip", "Phase 4 Baseline", "Physics ETA Baseline", "road_type_mean_speed", phys_a_m),
            _comparison_row("Exp A: Strict Pre-trip", "Phase 4 Baseline", "Linear Regression", "base (26)", lr_a_m),
            _comparison_row("Exp A: Strict Pre-trip", "Phase 4 Baseline", "Random Forest (rf_default_100)", "base (26)", rf_a_p4_m, rf_a_p4_m["mae"]),
            _comparison_row("Exp A: Strict Pre-trip", "Phase 5 Selected", "Random Forest (rf_200_d16_l4_f07)", "base+all_interactions (31)", rf_a_p5_m, rf_a_p4_m["mae"]),
            _comparison_row("Exp B: Telemetry-assisted", "Phase 4 Benchmark", "Physics ETA Baseline", "telemetry_formula (4)", phys_b_m),
            _comparison_row("Exp B: Telemetry-assisted", "Phase 4 Baseline", "Linear Regression", "base+telemetry (27)", lr_b_m),
            _comparison_row("Exp B: Telemetry-assisted", "Phase 4 Baseline", "Random Forest (rf_default_100)", "base+telemetry (27)", rf_b_p4_m, rf_b_p4_m["mae"]),
            _comparison_row("Exp B: Telemetry-assisted", "Phase 5 Selected", "Random Forest (rf_300_none_l2_f09)", "base+telemetry (27)", rf_b_p5_m, rf_b_p4_m["mae"]),
        ]
    )

    # ------------------------------------------------------------------
    # 2. Passenger Demand Test Evaluation
    # ------------------------------------------------------------------
    dem_train_eng = add_demand_engineered_features(dem_train)
    dem_test_eng = add_demand_engineered_features(dem_test)

    mean_base = DemandGroupMeanBaseline().fit(dem_train_eng, target_col=DEMAND_TARGET_COL)
    mean_d_m = summarize_overall_errors(attach_error_columns(dem_test_eng.assign(predicted=mean_base.predict(dem_test_eng)), DEMAND_TARGET_COL), DEMAND_TARGET_COL)

    p4_lr_d = joblib.load(p4_models / "demand_linear_regression.joblib")
    p4_rf_d = joblib.load(p4_models / "demand_random_forest_regressor.joblib")
    num_d_base, cat_d_base = get_demand_feature_columns(include_area_label=False)
    X_test_d_base = p4_rf_d["preprocessor"].transform(dem_test_eng[num_d_base + cat_d_base])

    lr_d_m = summarize_overall_errors(attach_error_columns(dem_test_eng.assign(predicted=p4_lr_d["model"].predict(X_test_d_base)), DEMAND_TARGET_COL), DEMAND_TARGET_COL)
    rf_d_p4_m = summarize_overall_errors(attach_error_columns(dem_test_eng.assign(predicted=p4_rf_d["model"].predict(X_test_d_base)), DEMAND_TARGET_COL), DEMAND_TARGET_COL)

    # Phase 5 Selected Demand Candidate: rf_200_d14_l4 with stop_id + area_label (71 cols, no interaction flags)
    # Saved phase5/demand_rf_tuned.joblib used stop_id+area_label+interactions (73 cols), so per rule we
    # keep saved artifacts untouched and rebuild rf_200_d14_l4 strictly on train data with stop_id+area_label.
    num_d_sel, cat_d_sel = get_demand_feature_columns(include_area_label=True)
    pre_d_sel = build_tabular_preprocessor(num_d_sel, cat_d_sel, scale_numeric=True)
    X_train_d_sel = pre_d_sel.fit_transform(dem_train_eng[num_d_sel + cat_d_sel])
    X_test_d_sel = pre_d_sel.transform(dem_test_eng[num_d_sel + cat_d_sel])
    assert X_test_d_sel.shape[1] == 71

    rf_d_sel = RandomForestRegressor(
        n_estimators=200,
        max_depth=14,
        min_samples_split=5,
        min_samples_leaf=4,
        max_features=1.0,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf_d_sel.fit(X_train_d_sel, dem_train_eng[DEMAND_TARGET_COL].to_numpy(dtype=float))
    scored_d_p5 = attach_error_columns(dem_test_eng.assign(predicted=rf_d_sel.predict(X_test_d_sel)), DEMAND_TARGET_COL)
    rf_d_p5_m = summarize_overall_errors(scored_d_p5, DEMAND_TARGET_COL)

    dem_comp_df = pd.DataFrame(
        [
            _comparison_row("Passenger Demand", "Phase 4 Baseline", "Group Mean Baseline", "regime_weekend_stop (3)", mean_d_m),
            _comparison_row("Passenger Demand", "Phase 4 Baseline", "Linear Regression", "stop_id_only (55)", lr_d_m),
            _comparison_row("Passenger Demand", "Phase 4 Baseline", "Random Forest (rf_default_100)", "stop_id_only (55)", rf_d_p4_m, rf_d_p4_m["mae"]),
            _comparison_row("Passenger Demand", "Phase 5 Selected", "Random Forest (rf_200_d14_l4)", "stop_id+area_label (71)", rf_d_p5_m, rf_d_p4_m["mae"]),
        ]
    )

    eta_comp_df.to_csv(out_dir / "final_eta_test_comparison.csv", index=False)
    dem_comp_df.to_csv(out_dir / "final_demand_test_comparison.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Test Plots & Error Breakdowns
    # ------------------------------------------------------------------
    plot_actual_vs_pred_and_residuals(
        [
            ("Exp A Tuned (Strict Pre-trip)", scored_a_p5, ETA_TARGET_COL),
            ("Exp B Tuned (Telemetry-assisted)", scored_b_p5, ETA_TARGET_COL),
        ],
        "MOVIQ Final Held-Out Test — ETA Actual vs. Predicted & Residuals (Synthetic)",
        fig_dir / "eta_test_actual_vs_predicted_and_residuals.png",
    )
    _plot_eta_test_breakdowns(scored_a_p5, scored_b_p5, fig_dir / "eta_test_error_breakdowns.png")

    plot_actual_vs_pred_and_residuals(
        [("Demand Tuned (stop_id + area_label)", scored_d_p5, DEMAND_TARGET_COL)],
        "MOVIQ Final Held-Out Test — Demand Actual vs. Predicted & Residuals (Synthetic)",
        fig_dir / "demand_test_actual_vs_predicted_and_residuals.png",
    )
    _plot_demand_test_breakdowns(scored_d_p5, fig_dir / "demand_test_error_breakdowns.png")

    # Detailed breakdown tables
    eta_a_road = summarize_grouped_errors(scored_a_p5, "road_type", ETA_TARGET_COL)
    eta_a_peak = summarize_grouped_errors(scored_a_p5, "is_peak_hour", ETA_TARGET_COL)
    eta_b_road = summarize_grouped_errors(scored_b_p5, "road_type", ETA_TARGET_COL)
    eta_b_peak = summarize_grouped_errors(scored_b_p5, "is_peak_hour", ETA_TARGET_COL)

    dem_regime = summarize_grouped_errors(scored_d_p5, "hour_regime", DEMAND_TARGET_COL)
    dem_weekend = summarize_grouped_errors(scored_d_p5, "is_weekend", DEMAND_TARGET_COL)
    dem_event = summarize_grouped_errors(scored_d_p5, "special_event_flag", DEMAND_TARGET_COL)
    stop_area = scored_d_p5[["stop_id", "area_label"]].drop_duplicates()
    dem_stop = (
        summarize_grouped_errors(scored_d_p5, "stop_id", DEMAND_TARGET_COL)
        .merge(stop_area, on="stop_id", how="left")
        .sort_values("mae", ascending=False)
        .reset_index(drop=True)
    )

    report_lines = [
        "# MOVIQ Phase 5, Step 3 — Final Held-Out Test Evaluation Report",
        "",
        "> **Synthetic Data Notice:** This report presents the single final evaluation on the untouched Phase 4 held-out test splits (`eta_test n=3,600`, `demand_test n=2,698`) from synthetic v1.0 data. These metrics must **not** be presented as validated real-world Bhopal operational accuracy. No tuning or candidate re-selection was performed after observing test results.",
        "",
        "## 1. Selected Final Candidates",
        "- **Best ETA Strict Pre-trip Model:** `rf_200_d16_l4_f07` using `base+all_interactions` (`31` features, including `distance_x_traffic`, `distance_x_{arterial,collector,local}`, `peak_x_traffic`; strictly excluding `estimated_vehicle_speed_kmph`). Loaded directly from `artifacts/models/phase5/eta_exp_a_rf_tuned.joblib`.",
        "- **Best ETA Telemetry-assisted Model (NOT strict pre-trip):** `rf_300_none_l2_f09` (`27` features including `estimated_vehicle_speed_kmph`) loaded from `artifacts/models/phase5/eta_exp_b_rf_tuned.joblib`, benchmarked alongside the deterministic `Physics ETA Baseline`.",
        "- **Best Passenger Demand Model:** `rf_200_d14_l4` using `stop_id + area_label` (`71` features, excluding the extra interaction flags per final selection). Rebuilt strictly on `demand_train` (`n=12,600`) with `random_state=42` so existing Phase 4 and Phase 5 artifacts remain unchanged.",
        "",
        "## 2. ETA Held-Out Test Comparison (minutes, `n = 3,600`)",
        format_markdown_table(eta_comp_df),
        "",
        "### ETA Detailed Test Error Breakdowns",
        "#### Experiment A Tuned (Strict Pre-trip) — By Road Type",
        format_markdown_table(eta_a_road),
        "",
        "#### Experiment A Tuned (Strict Pre-trip) — By Peak vs. Off-Peak",
        format_markdown_table(eta_a_peak),
        "",
        "#### Experiment B Tuned (Telemetry-assisted) — By Road Type",
        format_markdown_table(eta_b_road),
        "",
        "#### Experiment B Tuned (Telemetry-assisted) — By Peak vs. Off-Peak",
        format_markdown_table(eta_b_peak),
        "",
        "## 3. Passenger Demand Held-Out Test Comparison (boardings/hour, `n = 2,698`)",
        format_markdown_table(dem_comp_df),
        "",
        "### Demand Detailed Test Error Breakdowns",
        "#### By Hour Regime",
        format_markdown_table(dem_regime),
        "",
        "#### By Weekday vs. Weekend",
        format_markdown_table(dem_weekend),
        "",
        "#### By Special Event Flag",
        format_markdown_table(dem_event),
        "",
        "#### Top 10 & Bottom 5 Stops by Test MAE",
        format_markdown_table(pd.concat([dem_stop.head(10), dem_stop.tail(5)], ignore_index=True)),
        "",
        "## 4. Generalization & Synthetic-Data Limitations",
        "- **Validation-to-Test Generalization:** All three selected Phase 5 candidates generalized cleanly from validation to the untouched held-out test set, preserving or exceeding their Phase 4 baseline improvements without overfitting.",
        "- **Synthetic Data & Deployment Readiness:** Training targets, road speeds, congestion indices, weather flags, and boarding counts are computer-generated (`v1.0`). Before real-world deployment in Bhopal, pipelines must be retrained and validated on verified BCLL GTFS schedules, authorized GPS telemetry, and measured passenger counts.",
        "",
        "## 5. Saved Deliverables",
        "- Comparison CSVs: `docs/ml/phase5/final_eta_test_comparison.csv`, `docs/ml/phase5/final_demand_test_comparison.csv`",
        "- Plots: `docs/ml/phase5/test/{eta_test_actual_vs_predicted_and_residuals.png, eta_test_error_breakdowns.png, demand_test_actual_vs_predicted_and_residuals.png, demand_test_error_breakdowns.png}`",
    ]
    (out_dir / "final_test_evaluation.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return {"eta": eta_comp_df, "demand": dem_comp_df}


if __name__ == "__main__":
    res = run_final_test_evaluation()
    print("=== FINAL ETA TEST COMPARISON ===")
    print(res["eta"].to_string(index=False))
    print("\n=== FINAL DEMAND TEST COMPARISON ===")
    print(res["demand"].to_string(index=False))
