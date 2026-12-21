# ADR-002: Model Registry with Lineage

The decision was accepted on 2025-12-20. This local copy is retired.
See [ADR-029](../../../docs/adr/ADR-029-model-registry.md) for the maintained record.

The registry tracks model versions and deployment status. Callers maintain both
sides of each parent and child relationship and decide when to promote a model.
