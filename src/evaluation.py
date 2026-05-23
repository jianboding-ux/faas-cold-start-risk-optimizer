"""Evaluation utilities for prediction and budgeted pre-warming."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def prediction_metrics(y_true: pd.Series, risk_scores: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute standard binary classification metrics."""
    y_pred = (risk_scores >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, risk_scores),
        "avg_precision": average_precision_score(y_true, risk_scores),
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
    }


def budgeted_prewarming_simulation(
    test_records: pd.DataFrame,
    risk_scores: np.ndarray,
    budget_rate: float = 0.10,
) -> dict:
    """Estimate latency saved by pre-warming the highest-risk invocations.

    The simulation assumes each selected cold-start invocation avoids a synthetic
    cold-start penalty equal to observed latency minus estimated base runtime.
    It is a decision-quality estimate, not a production scheduler.
    """
    if not 0 < budget_rate <= 1:
        raise ValueError("budget_rate must be in (0, 1].")

    n_selected = max(1, int(len(test_records) * budget_rate))
    selected_idx = np.argsort(risk_scores)[-n_selected:]
    selected = test_records.iloc[selected_idx].copy()

    prevented = int(selected["cold_start"].sum())
    penalty = (selected["latency_ms"] - selected["base_runtime_ms"]).clip(lower=0)
    latency_saved = float((penalty * selected["cold_start"]).sum())

    total_cold = int(test_records["cold_start"].sum())
    return {
        "budget_rate": budget_rate,
        "selected_invocations": n_selected,
        "prevented_cold_starts": prevented,
        "total_cold_starts": total_cold,
        "cold_start_capture_rate": prevented / total_cold if total_cold else 0.0,
        "latency_ms_saved": latency_saved,
        "avg_latency_ms_saved_per_selected": latency_saved / n_selected,
    }
