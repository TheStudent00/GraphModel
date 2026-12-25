---
id: graph_model.certainty_rungs_and_solver.stratified_maxsat_belief_revision.check
---

# CHECK — graph_model.certainty_rungs_and_solver.stratified_maxsat_belief_revision

1. `Rung 0` verified I/O tuples are never dropped under any `UNSAT` recovery path.
2. `Rung 3` working step guesses peel first, `Rung 2` over-trimmed boxes auto-relax (`+{0, 1, -1}` literals, `max_ops + 1`, co-domain ops) second, and `Rung 1` contract nodes flag `[needs_reevaluation]` if and only if `Rung 0 + Rung 1` alone are `UNSAT`.
