"""Run the complete FaaS cold-start risk experiment."""

from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import IdleGapBaseline
from src.data_generator import GeneratorConfig, generate_trace
from src.evaluation import budgeted_prewarming_simulation, prediction_metrics
from src.model import build_random_forest_model
from src.preprocessing import build_features, make_train_test_split
from src.visualization import plot_curves, plot_metric_comparison


def main() -> None:
    """Execute data generation, training, evaluation, and visualization."""
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    config = GeneratorConfig(n_functions=36, n_invocations=9000, random_state=42)
    raw_df = generate_trace(config)
    feature_df = build_features(raw_df)

    X_train, X_test, y_train, y_test = make_train_test_split(feature_df, random_state=42)
    test_records = feature_df.loc[X_test.index].copy().reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    baseline = IdleGapBaseline(threshold_seconds=config.warm_ttl_seconds).fit(X_train, y_train)
    baseline_scores = baseline.predict_proba(X_test)[:, 1]

    improved = build_random_forest_model(random_state=42)
    improved.fit(X_train, y_train)
    improved_scores = improved.predict_proba(X_test)[:, 1]

    metrics_df = pd.DataFrame(
        [
            {"method": "Idle-gap baseline", **prediction_metrics(y_test, baseline_scores)},
            {"method": "Random forest", **prediction_metrics(y_test, improved_scores)},
        ]
    )

    sim_df = pd.DataFrame(
        [
            {"method": "Idle-gap baseline", **budgeted_prewarming_simulation(test_records, baseline_scores)},
            {"method": "Random forest", **budgeted_prewarming_simulation(test_records, improved_scores)},
        ]
    )

    raw_df.to_csv(output_dir / "synthetic_faas_trace.csv", index=False)
    metrics_df.to_csv(output_dir / "prediction_metrics.csv", index=False)
    sim_df.to_csv(output_dir / "prewarming_simulation.csv", index=False)

    plot_metric_comparison(metrics_df, output_dir / "metric_comparison.png")
    plot_curves(y_test, {"Idle-gap baseline": baseline_scores, "Random forest": improved_scores}, output_dir)

    print("\n=== Prediction metrics ===")
    print(metrics_df.round(4).to_string(index=False))
    print("\n=== Budgeted pre-warming simulation ===")
    print(sim_df.round(4).to_string(index=False))
    print(f"\nOutputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
