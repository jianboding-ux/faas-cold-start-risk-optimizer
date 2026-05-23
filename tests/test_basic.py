"""Basic tests for the FaaS cold-start risk prototype."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import IdleGapBaseline
from src.data_generator import GeneratorConfig, generate_trace
from src.evaluation import budgeted_prewarming_simulation, prediction_metrics
from src.model import build_random_forest_model
from src.preprocessing import FEATURE_COLUMNS, build_features, make_train_test_split


def test_data_generation_has_expected_columns():
    df = generate_trace(GeneratorConfig(n_functions=8, n_invocations=500, random_state=7))
    expected = {"timestamp_sec", "function_id", "idle_gap_sec", "cold_start", "latency_ms"}
    assert expected.issubset(df.columns)
    assert len(df) == 500
    assert set(df["cold_start"].unique()).issubset({0, 1})


def test_feature_pipeline_and_baseline_scores():
    df = generate_trace(GeneratorConfig(n_functions=8, n_invocations=500, random_state=7))
    features = build_features(df)
    for col in FEATURE_COLUMNS:
        assert col in features.columns

    X_train, X_test, y_train, y_test = make_train_test_split(features, random_state=7)
    baseline = IdleGapBaseline().fit(X_train, y_train)
    scores = baseline.predict_proba(X_test)[:, 1]
    assert len(scores) == len(y_test)
    assert ((scores >= 0) & (scores <= 1)).all()


def test_model_and_evaluation_run_end_to_end():
    df = generate_trace(GeneratorConfig(n_functions=10, n_invocations=700, random_state=9))
    features = build_features(df)
    X_train, X_test, y_train, y_test = make_train_test_split(features, random_state=9)

    model = build_random_forest_model(random_state=9)
    model.fit(X_train, y_train)
    scores = model.predict_proba(X_test)[:, 1]
    metrics = prediction_metrics(y_test, scores)
    assert 0 <= metrics["roc_auc"] <= 1

    test_records = features.loc[X_test.index].reset_index(drop=True)
    sim = budgeted_prewarming_simulation(test_records, scores, budget_rate=0.1)
    assert sim["selected_invocations"] >= 1
