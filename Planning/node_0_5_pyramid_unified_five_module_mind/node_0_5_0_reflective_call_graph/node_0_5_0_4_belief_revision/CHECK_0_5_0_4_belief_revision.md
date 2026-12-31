---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision

1. **Sacred `Rung 0` & `StratifiedMaxSAT` Peeling Gate:** Verify `revise_stratified_beliefs` issues `0` LLM calls, keeps `Rung 0` (`DIRECT=1.00`) strictly separate from advisory `M3A` diagnoses (`DIRECT=0.30`), and peels `Rung 3` assumptions before `Rung 2` / `Rung 1`.
2. **Falsification Archiving & Zero Positive-Gain Leak:** Verify `archive_falsified_node` writes `falsified_rcg_nodes.jsonl.gz` + `falsified_by` connectors, sets `WarmHeader.falsified = True`, and guarantees `0` falsified nodes leak positive `attention_gain_v1` weights.
3. **Conflict Preservation Integrity:** Verify `record_m3b_vs_m3c_conflict` preserves `CONFLICT_FLAGGED_M3B_VS_M3C` nodes and `m3b_vs_m3c_conflict` connectors in `ActiveRCGCircuit` and surfaces them transparently in `M4`/`M5` reports without silent test deletion.
