---
id: graph_model.pyramid_unified_five_module_mind.rcg_connectors_and_active_circuit.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.rcg_connectors_and_active_circuit

1. **Shared Archetype & Binding Compactness:** Deterministic unit tests verify `RCGConnectorRegistry` stores each relational archetype once, binds endpoints via compact `ConnectorBinding` rows, persists/reloads cleanly from `RCG 1`, and stays synchronized with `ActiveRCGCircuit` through `project_to_active_circuit` / `import_from_active_circuit`.
2. **Active Propagation & Zero-Bypass `received_context` Consumption:** Automated tests verify `ActiveRCGCircuit.propagate_messages(rounds=2, ...)` populates neighbor `circuit.received_context` buffers across typed connectors and that `M3A`, `M3B`, and `M3C` actually receive and consume non-empty propagated `received_context` payloads whenever connected upstream/co-node facts exist.
3. **Typed Conflict & Blame Edges:** Automated tests verify `M3A` dependency-deduplication emits typed `depends_on` edges, `M3C` writes `M3B-vs-M3C` disagreements as explicit `m3b_vs_m3c_conflict` nodes/edges, and `M4` routes empirical failures along typed `blames_sub_node` connectors straight to the implicated `sub_node`.
4. **Learned Operator Hook Stability:** Unit tests verify `ConnectorOperatorHook.attach_learned_operator` / `detach_learned_operator` / `forward_latent` preserve identity-compatible fallback today while exposing a clean interface for `[0_0_0]` learned latent translators and `[0_2_0]` online sparse plasticity.
5. **Raw Intermediate-Artifact Inspection Gate:** On every live run, inspect persisted connector registries, `ActiveRCGCircuit` headers/edges, and stage logs to confirm: (a) typed edges actually link `M1` specs/data, `M3A` architecture, `M3B` code, `M3C` tests/conflicts, and `M4` blame targets, (b) `circuit.received_context` is genuinely consumed by `M3A`/`M3B`/`M3C` rather than dropped, and (c) `0` falsified nodes leak active positive gains.
