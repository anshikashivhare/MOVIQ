"""Orchestrator script to run MOVIQ Phase 3 EDA independently for ETA and Demand datasets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

EVALUATION_DIR = Path(__file__).resolve().parent
if str(EVALUATION_DIR) not in sys.path:
    sys.path.insert(0, str(EVALUATION_DIR))

from _eda_utils import resolve_repo_root
from eda_demand import run_demand_eda
from eda_eta import run_eta_eda


def main() -> None:
    """Execute ETA and Demand EDA pipelines independently and print summary metrics."""
    root = resolve_repo_root(EVALUATION_DIR)
    eta_artifacts = run_eta_eda(root)
    demand_artifacts = run_demand_eda(root)

    summary = {
        "eta": eta_artifacts.metrics,
        "demand": demand_artifacts.metrics,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
