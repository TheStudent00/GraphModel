---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision.revise_stratified_beliefs.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision.revise_stratified_beliefs

1. **Rung-0 Sacred & Peeling Order Test (Cloud Tower Z3):** Construct contradicting `Rung 0` (`sacred=True`, `Not(x)`), `Rung 1` (`0.80`), `Rung 2` (`0.55`), and `Rung 3` (`0.30`, `M3A`) atoms; verify `hard_consistent is True`, `Rung 0` survives, `Rung 3` peels before `Rung 2`/`Rung 1`, `unsat_cores` contains minimal conflicting IDs, and `ActiveRCGCircuit.apply_maxsat_revision` marks retracted non-sacred nodes `falsified` + CoW differentiated.
2. **Hard Rung-0 Conflict Detection:** Assert two contradictory `sacred=True` atoms yield `hard_consistent is False` with populated `hard_unsat_core`.
