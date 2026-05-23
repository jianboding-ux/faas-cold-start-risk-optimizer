# Research Positioning

## Relation to the person's research or professional field

The visible publication background emphasizes cloud platforms, Function-as-a-Service cold-start latency, geo-distributed data systems, resource isolation, and robust cloud security. This prototype is positioned directly within that cloud-systems research area. It focuses on a narrow operational problem in serverless computing: identifying which function invocations are most likely to suffer cold-start latency.

The project also connects with resource-isolation and multi-tenant platform concerns. Pre-warming every function is unrealistic because warm containers consume resources. A risk-based strategy can be studied as a lightweight decision-support tool for allocating limited warm capacity.

## Practical relevance of the problem

Cold-start latency is a practical issue in FaaS platforms because it can increase tail latency for user-facing applications and event-driven workloads. Platform operators must balance latency improvement against resource cost. A small, reproducible prototype can help explore this trade-off without requiring access to a real cloud control plane.

## Demonstration of technical implementation ability

This repository demonstrates the ability to translate a cloud-systems research question into a working implementation. It includes:

- synthetic workload generation,
- modular preprocessing,
- a transparent baseline method,
- an improved machine learning method,
- quantitative evaluation metrics,
- a budgeted decision simulation,
- visualization outputs,
- test coverage for core components,
- methodology and limitation documentation.

The project remains intentionally small and clear. It avoids broad platform claims and instead provides a concrete experimental pipeline that can be extended with real traces, richer scheduling assumptions, or additional resource-isolation features.
