# MOVIQ Phase 3 — Exploratory Data Analysis (EDA) Index

> **Synthetic Data Notice:** Both analyses examine the synthetic academic prototype datasets in `data/raw/synthetic/MOVIQ_Bhopal_Synthetic_Dataset/` (v1.0). No models have been trained, and original CSV files have not been modified.

## Reports

- **Part 1 — ETA Dataset (`processed/eta_training.csv`):** [eta_eda_report.md](eta_eda_report.md)
- **Part 2 — Passenger Demand Dataset (`processed/passenger_demand_training.csv`):** [demand_eda_report.md](demand_eda_report.md)

## Reusable EDA Scripts (`backend/app/ml/evaluation/`)

- `_eda_utils.py`: Shared schema, statistics, outlier, and plotting helpers
- `eda_eta.py`: Standalone ETA EDA pipeline
- `eda_demand.py`: Standalone Passenger Demand EDA pipeline
- `run_eda.py`: Orchestrator executing both independent pipelines

## Visualizations

### ETA (`docs/ml/eda/eta/`)
- `eta_target_distribution.png`
- `eta_correlation_heatmap.png`
- `eta_feature_distributions.png`
- `eta_outlier_boxplots.png`
- `eta_route_comparison.png`
- `eta_relationships_and_formula.png`

### Passenger Demand (`docs/ml/eda/demand/`)
- `demand_target_distribution.png`
- `demand_correlation_heatmap.png`
- `demand_feature_distributions.png`
- `demand_outlier_boxplots.png`
- `demand_hourly_trends.png`
- `demand_weekday_trends.png`
- `demand_route_and_stop_comparison.png`
- `demand_feature_relationships.png`

## Derived Summary Tables (`data/processed/`, ignored in Git)

- `eda_eta_column_summary.csv`, `eda_eta_numeric_stats.csv`, `eda_eta_correlation_pearson.csv`, `eda_eta_correlation_spearman.csv`, `eda_eta_route_summary.csv`
- `eda_demand_column_summary.csv`, `eda_demand_numeric_stats.csv`, `eda_demand_correlation_pearson.csv`, `eda_demand_correlation_spearman.csv`, `eda_demand_hourly_summary.csv`, `eda_demand_weekday_summary.csv`, `eda_demand_stop_summary.csv`, `eda_demand_route_mapped_summary.csv`
