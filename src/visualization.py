"""Visualization helpers for experiment outputs."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay


def plot_metric_comparison(metrics_df: pd.DataFrame, output_path: str | Path) -> None:
    """Save a bar chart comparing ROC-AUC and average precision."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ax = metrics_df.set_index("method")[["roc_auc", "avg_precision", "f1"]].plot(kind="bar", figsize=(8, 4))
    ax.set_ylim(0, 1)
    ax.set_ylabel("score")
    ax.set_title("Cold-start prediction metrics")
    ax.figure.tight_layout()
    ax.figure.savefig(output_path, dpi=150)
    plt.close(ax.figure)


def plot_curves(y_true, score_dict: dict, output_dir: str | Path) -> None:
    """Save ROC and precision-recall curves."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig_roc, ax_roc = plt.subplots(figsize=(6, 4))
    fig_pr, ax_pr = plt.subplots(figsize=(6, 4))
    for method, scores in score_dict.items():
        RocCurveDisplay.from_predictions(y_true, scores, name=method, ax=ax_roc)
        PrecisionRecallDisplay.from_predictions(y_true, scores, name=method, ax=ax_pr)

    ax_roc.set_title("ROC curve")
    ax_pr.set_title("Precision-recall curve")
    fig_roc.tight_layout()
    fig_pr.tight_layout()
    fig_roc.savefig(output_dir / "roc_curve.png", dpi=150)
    fig_pr.savefig(output_dir / "precision_recall_curve.png", dpi=150)
    plt.close(fig_roc)
    plt.close(fig_pr)
