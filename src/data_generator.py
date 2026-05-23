"""Synthetic FaaS invocation trace generator.

The generator creates invocation-level records for a small serverless platform.
It is intentionally compact, deterministic, and suitable for laptop-scale
experiments. The data are synthetic and should not be treated as production
measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GeneratorConfig:
    """Configuration for synthetic trace generation."""

    n_functions: int = 36
    n_invocations: int = 9000
    random_state: int = 42
    warm_ttl_seconds: int = 300


def _sample_function_catalog(config: GeneratorConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Create function-level metadata with heterogeneous workload patterns."""
    function_ids = [f"fn_{i:03d}" for i in range(config.n_functions)]
    memory_mb = rng.choice([128, 256, 512, 1024, 2048], size=config.n_functions, p=[0.18, 0.28, 0.28, 0.18, 0.08])
    base_runtime_ms = rng.lognormal(mean=4.2, sigma=0.45, size=config.n_functions)
    burstiness = rng.beta(a=2.0, b=5.0, size=config.n_functions)
    popularity = rng.dirichlet(alpha=np.linspace(3.0, 0.5, config.n_functions))
    tenant_group = rng.choice(["public_api", "batch", "analytics"], size=config.n_functions, p=[0.5, 0.3, 0.2])

    return pd.DataFrame(
        {
            "function_id": function_ids,
            "memory_mb": memory_mb,
            "base_runtime_ms": base_runtime_ms,
            "burstiness": burstiness,
            "popularity": popularity,
            "tenant_group": tenant_group,
        }
    )


def generate_trace(config: GeneratorConfig | None = None) -> pd.DataFrame:
    """Generate a synthetic invocation-level FaaS trace.

    Parameters
    ----------
    config:
        Optional generator configuration. A default deterministic configuration
        is used when no value is provided.

    Returns
    -------
    pandas.DataFrame
        Invocation records with timestamps, function metadata, cold-start labels,
        and observed latency.
    """
    config = config or GeneratorConfig()
    rng = np.random.default_rng(config.random_state)
    catalog = _sample_function_catalog(config, rng)

    # Non-homogeneous traffic: daytime peaks plus occasional burst windows.
    base_times = np.sort(rng.uniform(0, 24 * 3600, size=config.n_invocations))
    hour = base_times / 3600.0
    daytime_weight = 0.65 + 0.35 * np.sin((hour - 7.0) / 24.0 * 2 * np.pi) ** 2
    keep_prob = daytime_weight / daytime_weight.max()
    sampled_times = base_times[rng.uniform(size=config.n_invocations) < keep_prob]

    while len(sampled_times) < config.n_invocations:
        extra = np.sort(rng.uniform(0, 24 * 3600, size=config.n_invocations - len(sampled_times)))
        sampled_times = np.concatenate([sampled_times, extra])
    sampled_times = np.sort(sampled_times[: config.n_invocations])

    function_choices = rng.choice(
        catalog["function_id"].to_numpy(),
        size=config.n_invocations,
        p=catalog["popularity"].to_numpy(),
    )

    records = pd.DataFrame({"timestamp_sec": sampled_times, "function_id": function_choices})
    records = records.merge(catalog, on="function_id", how="left")
    records = records.sort_values(["timestamp_sec", "function_id"]).reset_index(drop=True)

    records["prev_timestamp_sec"] = records.groupby("function_id")["timestamp_sec"].shift(1)
    records["idle_gap_sec"] = records["timestamp_sec"] - records["prev_timestamp_sec"]
    records["idle_gap_sec"] = records["idle_gap_sec"].fillna(config.warm_ttl_seconds * 2)

    # Local burst proxy: number of invocations by the same function in a short interval.
    records["minute_bucket"] = (records["timestamp_sec"] // 60).astype(int)
    burst_count = records.groupby(["function_id", "minute_bucket"])["timestamp_sec"].transform("count")
    records["same_minute_invocations"] = burst_count

    # Cold starts arise from long idle gaps and burst pressure. Memory increases
    # container-start penalty but does not directly create the label.
    long_idle = records["idle_gap_sec"] > config.warm_ttl_seconds
    burst_pressure_prob = np.clip(records["burstiness"] * (records["same_minute_invocations"] - 1) / 6.0, 0.0, 0.55)
    burst_cold = rng.uniform(size=len(records)) < burst_pressure_prob
    records["cold_start"] = (long_idle | burst_cold).astype(int)

    cold_penalty_ms = 150 + 0.18 * records["memory_mb"] + rng.normal(0, 30, size=len(records))
    warm_noise = rng.normal(0, 8, size=len(records))
    records["latency_ms"] = (
        records["base_runtime_ms"] + warm_noise + records["cold_start"] * np.maximum(cold_penalty_ms, 50)
    ).clip(lower=5)

    return records.drop(columns=["prev_timestamp_sec"])


if __name__ == "__main__":
    df = generate_trace()
    print(df.head())
    print(df["cold_start"].mean())
