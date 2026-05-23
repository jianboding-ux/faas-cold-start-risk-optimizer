# Limitations

This repository is a research prototype and should be interpreted cautiously.

## Synthetic data

The experiment uses synthetic invocation traces. The generator is designed to capture common FaaS patterns such as idle gaps, burstiness, heterogeneous functions, and memory-dependent latency penalties, but it cannot fully represent a production cloud environment.

## Simplified cold-start mechanism

Cold-start labels are generated from simplified assumptions about warm container time-to-live and burst pressure. Real systems may also depend on container image size, runtime language, host-level cache state, region placement, scheduler decisions, and hardware contention.

## Simplified pre-warming simulation

The pre-warming simulation estimates decision quality rather than implementing a real scheduler. It does not model queueing, concurrent execution slots, eviction policies, host failures, or multi-tenant placement constraints.

## Limited model comparison

The project compares one transparent baseline and one improved lightweight model. It does not exhaustively benchmark all possible approaches, such as gradient boosting, survival models, reinforcement learning, or time-series forecasting.

## No production claims

The prototype is not a production system. It is intended to demonstrate a focused, reproducible technical implementation around one cloud computing research problem.
