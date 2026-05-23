"""Improved lightweight machine learning model."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_random_forest_model(random_state: int = 42) -> Pipeline:
    """Build a compact random forest model for cold-start risk scoring.

    A scaler is included for easy model substitution, even though random forests
    do not require feature scaling.
    """
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=120,
                    max_depth=8,
                    min_samples_leaf=8,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
