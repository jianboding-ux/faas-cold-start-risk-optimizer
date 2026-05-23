# FaaS Cold-Start Risk Optimizer

## Project overview

This repository is a small research prototype for studying cold-start latency risk in Function-as-a-Service (FaaS) platforms. It generates a synthetic but realistic serverless invocation trace, trains a baseline and an improved model to predict cold-start risk, and evaluates whether model-guided pre-warming can reduce expected latency under a limited warm-capacity budget.

The project is intentionally narrow. It does not attempt to build a full cloud platform scheduler. Instead, it focuses on one reproducible research question: can lightweight machine learning improve cold-start risk scoring compared with a simple idle-time heuristic?

## Research problem

**Narrow research problem:** Predict invocation-level cold-start risk for serverless functions and use the risk score to prioritize a small pre-warming budget.

In FaaS platforms, a function invocation may experience additional latency when no warm container is available. A platform operator often cannot keep every function warm because warm containers consume memory and compute resources. This prototype studies a constrained decision-support problem: rank function invocations by predicted cold-start risk and select the highest-risk cases for pre-warming.

## Why the topic matters

Cold starts affect user-perceived latency, especially for bursty or infrequently called functions. At the same time, aggressive pre-warming wastes cloud resources. A compact risk-scoring prototype helps examine the trade-off between latency reduction and resource use without relying on heavyweight infrastructure.

## Repository structure

```text
faas-cold-start-risk-optimizer/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

Create and activate a virtual environment, then install the required packages.

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Quick start

Run the complete reproducible experiment from the repository root:

```bash
python experiments/run_experiment.py
```

The script will:

1. Generate a synthetic FaaS invocation trace.
2. Build time-gap, function, memory, and traffic features.
3. Train a baseline idle-gap heuristic.
4. Train an improved random forest risk model.
5. Evaluate prediction quality and pre-warming usefulness.
6. Save figures to the `outputs/` folder.

## Methodology summary

The synthetic trace represents multiple serverless functions with heterogeneous memory sizes, runtimes, burstiness levels, and invocation frequencies. A cold-start label is assigned when a function has not been invoked within its warm time-to-live window or when a burst exceeds available warm capacity.

Two methods are compared:

- **Baseline:** A transparent idle-gap heuristic that predicts high cold-start risk when the time since the previous invocation is greater than a fixed threshold.
- **Improved method:** A lightweight `RandomForestClassifier` using invocation timing, function metadata, rolling traffic, burst indicators, and memory/runtime features.

The evaluation reports ROC-AUC, average precision, F1 score, precision, recall, and a budgeted pre-warming simulation. The simulation estimates how many milliseconds of latency can be avoided when only a fixed percentage of invocations can be pre-warmed.

More details are available in [`docs/methodology.md`](docs/methodology.md).

## Example output

A typical run prints a table similar to this:

```text
=== Prediction metrics ===
method             roc_auc  avg_precision  f1  precision  recall
Idle-gap baseline  0.74     0.62           ... ...        ...
Random forest      0.88     0.80           ... ...        ...

=== Budgeted pre-warming simulation ===
method             budget_rate  prevented_cold_starts  latency_ms_saved
Idle-gap baseline  0.10         ...                    ...
Random forest      0.10         ...                    ...
```

Exact values may vary slightly by Python and library version, but the experiment uses a fixed random seed for reproducibility.

## Limitations

This project uses synthetic data and simplified assumptions. It does not model all details of production FaaS systems, such as multi-region placement, queueing, container image caching, real autoscaler internals, or hardware-level interference. The pre-warming simulation estimates decision quality rather than deploying a real scheduler.

See [`docs/limitations.md`](docs/limitations.md) for a fuller discussion.

## Future work

Possible extensions include:

- Testing on public serverless traces where available.
- Adding time-series cross-validation by day or workload phase.
- Comparing more interpretable models, such as calibrated logistic regression or monotonic tree models.
- Adding resource-isolation features, such as memory pressure or tenant-level contention.
- Evaluating fairness of warm-resource allocation across function classes or tenants.

## Disclaimer

This repository is a research prototype. It is designed for reproducible experimentation and technical demonstration, not for direct production use in a cloud platform.
