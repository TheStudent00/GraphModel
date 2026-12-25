---
id: graph_model.certainty_rungs_and_solver.seam_splitting_and_witness_loop.check
---

# CHECK — graph_model.certainty_rungs_and_solver.seam_splitting_and_witness_loop

1. Every solver sub-frame produced by `planplan_seam_splitter.py` + `interacting_pairs` slicing satisfies $V \le 6$ and $k \le 5$ (`median < 1 s` on Cloud Tower).
2. `AMBIGUOUS` version spaces ($|\mathcal{V}| \ge 2$) trigger a single `distinguishing_witness` $x^*$ disambiguation query collapsing $|\mathcal{V}| \to 1$.
