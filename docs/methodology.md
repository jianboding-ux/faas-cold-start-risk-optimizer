# Methodology

## Research question

Can a lightweight model improve invocation-level cold-start risk prediction for Function-as-a-Service workloads compared with a transparent idle-gap heuristic, and can that risk score support a simple pre-warming decision under a constrained budget?

## Data design

The project uses synthetic invocation traces because production cloud traces are often unavailable, incomplete, or difficult to share. The generator creates multiple serverless functions with different:

- memory allocations,
- average runtime levels,
- traffic popularity,
- burstiness levels,
- tenant or workload groups,
- invocation timestamps over a one-day period.

A cold-start label is assigned when one of two simplified conditions occurs:

1. the function has been idle longer than the warm container time-to-live window; or
2. short-term burst pressure exceeds the assumed warm capacity for the function.

The observed latency is generated from base runtime plus a cold-start penalty that partly depends on memory size.

## Features

The feature preparation step creates:

- cyclic hour-of-day features,
- raw and log-transformed idle gap,
- same-minute invocation count,
- rolling function-level traffic load,
- function memory and base runtime,
- burstiness score,
- one-hot encoded workload group indicators.

These features are simple enough to audit and are appropriate for a laptop-scale research prototype.

## Baseline method

The baseline is an idle-gap heuristic. It assigns higher cold-start risk when the time since the previous invocation exceeds the warm time-to-live threshold. This baseline is included because it is transparent, easy to implement, and represents a plausible rule-based approach.

## Improved method

The improved method is a random forest classifier. It is lightweight, runs quickly on a normal laptop, and can model nonlinear interactions between idle gaps, burstiness, memory size, and local traffic load without requiring deep learning infrastructure.

## Evaluation metrics

The experiment reports:

- ROC-AUC for ranking quality,
- average precision for performance under class imbalance,
- F1 score,
- precision,
- recall.

The repository also includes a budgeted pre-warming simulation. Given a fixed budget rate, the methods rank invocations by risk score. The highest-risk invocations are selected for pre-warming, and the simulation estimates how many cold starts and how much latency would have been avoided.

## Reproducibility

The experiment uses fixed random seeds and deterministic synthetic-data settings. Running:

```bash
python experiments/run_experiment.py
```

from the repository root will regenerate the data, train both methods, produce evaluation tables, and save figures under `outputs/`.
