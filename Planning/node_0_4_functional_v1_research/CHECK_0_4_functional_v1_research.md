---
id: graph_model.functional_v1_research.check
---

# CHECK — graph_model.functional_v1_research

1. `Research/functional_v1/test_functional_v1_modules.py` passes all unit and Z3/MITM integration tests inside Cloud Tower (`localhost/sandbox-runner:latest` via `tower-submit`) with zero PlanPlan lexical violations.
2. `v1_orchestrator.py --colab-smoke` verifies live `48`-layer KV handle encoding, `64`-dim `sig64` normalization, `kv_snapshots/` persistence, and `0` backend encode calls on disk-reloaded cache hits against `Qwen/Qwen2.5-Coder-14B-Instruct`.
