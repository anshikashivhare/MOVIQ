"""Reproducible 70/15/15 dataset splitting utilities for MOVIQ Phase 4."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

RANDOM_SEED = 42


@dataclass
class SplitResult:
    """Container holding split DataFrames and reproducibility metadata."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    metadata: dict[str, object]


def split_eta_dataset(df: pd.DataFrame, random_seed: int = RANDOM_SEED) -> SplitResult:
    """Perform a stratified 70/15/15 train/val/test split on the ETA dataset.

    Stratifies on route_id combined with quantile bins of the target variable so
    route and travel-time distributions remain balanced across splits.
    """
    work = df.copy().reset_index(drop=True)
    target_bins = pd.qcut(work["actual_time_to_next_stop_minutes"], q=5, labels=False, duplicates="drop")
    strat_key = work["route_id"].astype(str) + "_" + target_bins.astype(str)

    train_idx, temp_idx = train_test_split(
        np.arange(len(work)),
        test_size=0.30,
        random_state=random_seed,
        stratify=strat_key,
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=random_seed,
        stratify=strat_key.iloc[temp_idx],
    )

    train_df = work.iloc[train_idx].copy()
    val_df = work.iloc[val_idx].copy()
    test_df = work.iloc[test_idx].copy()

    assert set(train_df["record_id"]).isdisjoint(val_df["record_id"])
    assert set(train_df["record_id"]).isdisjoint(test_df["record_id"])
    assert set(val_df["record_id"]).isdisjoint(test_df["record_id"])

    metadata = {
        "strategy": "stratified_70_15_15",
        "stratify_key": "route_id + 5-quantile target bin",
        "random_seed": random_seed,
        "total_rows": int(len(work)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
    }
    return SplitResult(train_df=train_df, val_df=val_df, test_df=test_df, metadata=metadata)


def deduplicate_and_split_demand(df: pd.DataFrame, random_seed: int = RANDOM_SEED) -> SplitResult:
    """Deduplicate exact non-ID demand rows and perform a group-aware 70/15/15 split.

    Groups rows by their full input feature tuple (excluding record_id and target)
    so identical feature combinations never cross between train, val, and test.
    """
    raw_rows = len(df)
    non_id_cols = [c for c in df.columns if c != "record_id"]
    dedup_df = df.drop_duplicates(subset=non_id_cols, keep="first").reset_index(drop=True)
    removed_dups = int(raw_rows - len(dedup_df))

    feature_key_cols = [c for c in dedup_df.columns if c not in {"record_id", "passenger_boardings_in_hour"}]
    group_keys = dedup_df[feature_key_cols].astype(str).agg("|".join, axis=1)

    gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=random_seed)
    train_idx, temp_idx = next(gss_outer.split(dedup_df, groups=group_keys))

    temp_df = dedup_df.iloc[temp_idx].reset_index(drop=True)
    temp_groups = group_keys.iloc[temp_idx].reset_index(drop=True)
    gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=random_seed + 1)
    val_rel_idx, test_rel_idx = next(gss_inner.split(temp_df, groups=temp_groups))

    train_df = dedup_df.iloc[train_idx].copy()
    val_df = temp_df.iloc[val_rel_idx].copy()
    test_df = temp_df.iloc[test_rel_idx].copy()

    train_groups = set(group_keys.iloc[train_idx])
    val_groups = set(temp_groups.iloc[val_rel_idx])
    test_groups = set(temp_groups.iloc[test_rel_idx])

    assert train_groups.isdisjoint(val_groups), "Feature-group leakage between train and val"
    assert train_groups.isdisjoint(test_groups), "Feature-group leakage between train and test"
    assert val_groups.isdisjoint(test_groups), "Feature-group leakage between val and test"

    metadata = {
        "strategy": "dedup_then_group_shuffle_split_70_15_15",
        "group_key": "full input feature tuple excluding record_id and target",
        "random_seed": random_seed,
        "raw_rows": int(raw_rows),
        "exact_non_id_duplicates_removed": removed_dups,
        "dedup_rows": int(len(dedup_df)),
        "unique_feature_groups": int(group_keys.nunique()),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "cross_split_group_overlap": 0,
    }
    return SplitResult(train_df=train_df, val_df=val_df, test_df=test_df, metadata=metadata)
