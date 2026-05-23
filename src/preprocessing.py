"""Feature preparation utilities for the FaaS cold-start experiment."""

from __future__ import annotations

from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = [
    "timestamp_sec",
    "hour_sin",
    "hour_cos",
    "idle_gap_sec",
    "log_idle_gap",
    "same_minute_invocations",
    "memory_mb",
    "base_runtime_ms",
    "burstiness",
    "rolling_function_load",
    "tenant_group_analytics",
    "tenant_group_batch",
    "tenant_group_public_api",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add model features to an invocation trace."""
    data = df.copy()
    hour = (data["timestamp_sec"] / 3600.0) % 24
    data["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    data["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    data["log_idle_gap"] = np.log1p(data["idle_gap_sec"])

    data = data.sort_values(["function_id", "timestamp_sec"]).reset_index(drop=True)
    data["rolling_function_load"] = (
        data.groupby("function_id")["same_minute_invocations"]
        .rolling(window=5, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    data = pd.get_dummies(data, columns=["tenant_group"], dtype=int)
    for col in ["tenant_group_analytics", "tenant_group_batch", "tenant_group_public_api"]:
        if col not in data.columns:
            data[col] = 0

    return data


def make_train_test_split(
    feature_df: pd.DataFrame,
    test_size: float = 0.30,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a stratified train/test split for cold-start prediction."""
    X = feature_df[FEATURE_COLUMNS]
    y = feature_df["cold_start"].astype(int)
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
