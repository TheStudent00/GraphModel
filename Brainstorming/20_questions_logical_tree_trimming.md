# 20 Questions — Logical Bisection Tree-Trimming Development Tool

- **Date:** 2026-12-20
- **Origin:** `@dee` & `@host-vc` discussion in `#virtual-containers` `[admin/GraphModel]` (`seq 8102`–`8105`)
- **Status:** Brainstorming / Concept Note

## Core Idea

Most human and AI development workflows explore unknown design spaces or root-cause bug regions via **linear forward search** (`O(N)`: guess one specific hypothesis -> test/implement -> fail -> try another guess, often drifting back into variations of already-disproven regions).

A **"20 Questions" logical tree-trimming tool** instead applies **maximum-entropy space partitioning** (`O(log2 N)` — `20` binary cuts narrow `2^20 = 1,048,576` candidate states down to `1`) by maintaining an explicit hierarchical map of what has and has not been ruled out, zooming strictly into surviving regions.

## Core State Model

To prevent LLM mode-collapse and repeated re-testing of dead hypotheses, the tool tracks three explicit sets:

1. **`frontier` (Unruled-Out Regions):** Active candidate branches in the design or fault tree, weighted by remaining ambiguity / probability mass.
2. **`ruled_out` (Pruned Subtrees + Killing Evidence):** Branches eliminated so far paired with the exact answer, assertion, or measurement that ruled them out (mechanically preventing agents or discussions from wandering back into dead subtrees).
3. **`next_cut` (Maximum-Information-Gain Probe):** The single 50/50 split (either one crisp fork question for a human or one automated diagnostic assertion/command across a causal boundary) that eliminates the largest fraction of `frontier` in one step.

## Three Natural Operating Modes

1. **Interactive Spec & Architecture Elicitation (Human-in-the-Loop):**
   - Instead of dumping a 15-item questionnaire or guessing unspoken requirements, present *one* high-leverage fork question at a time chosen to split remaining design ambiguity ~50/50, visibly collapsing ruled-out architectural branches after each answer.
2. **Automated Causal-Boundary Fault Bisection (Agent/Machine-in-the-Loop):**
   - Generalized `git bisect` over runtime dataflow / call-graph boundaries rather than commit history (e.g., *"Does invariant `I` still hold at the boundary between Module A and Module B?"*), cutting half the system out per probe before reading leaf implementation files.
3. **PlanPlan Hierarchy Zooming (`0 -> 0_1 -> 0_1_2`):**
   - Directly leverages a PlanPlan `CORE_*.md` tree (`super_node -> sub_node`) as the spatial coordinate system, ruling out whole level-1 subtrees in 2–3 cuts before ever descending into level-3 leaf nodes.
