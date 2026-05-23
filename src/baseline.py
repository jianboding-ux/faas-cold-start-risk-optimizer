"""Transparent baseline model for cold-start risk prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd


class IdleGapBaseline:
    """Predict cold-start risk from time since previous invocation.

    The baseline is intentionally simple: it normalizes idle gap around a chosen
    threshold and turns the result into a smooth risk score.
    """

    def __init__(self, threshold_seconds: float = 300.0):
        self.threshold_seconds = threshold_seconds

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "IdleGapBaseline":
        """Fit method for API consistency; no parameters are learned."""
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return two-column class probabilities."""
        gap = X["idle_gap_sec"].to_numpy(dtype=float)
        risk = 1.0 / (1.0 + np.exp(-(gap - self.threshold_seconds) / 90.0))
        risk = np.clip(risk, 0.001, 0.999)
        return np.column_stack([1.0 - risk, risk])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return binary labels using a 0.5 risk threshold."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
