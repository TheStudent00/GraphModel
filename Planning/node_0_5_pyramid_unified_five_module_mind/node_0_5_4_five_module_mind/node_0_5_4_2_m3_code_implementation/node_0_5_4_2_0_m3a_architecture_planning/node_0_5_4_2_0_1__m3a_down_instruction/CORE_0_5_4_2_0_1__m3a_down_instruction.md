---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning._m3a_down_instruction
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: _m3a_down_instruction
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_0_m3a_architecture_planning/node_0_5_4_2_0_1__m3a_down_instruction/CORE_0_5_4_2_0_1__m3a_down_instruction.md
super_node:
    name: m3a_architecture_planning
    path: ../CORE_0_5_4_2_0_m3a_architecture_planning.md
sub_nodes: []
---

# CORE 0_5_4_2_0_1 — _m3a_down_instruction

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning._m3a_down_instruction
- **level:** 5
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m3a_architecture_planning](../CORE_0_5_4_2_0_m3a_architecture_planning.md)

## sub_nodes

*(none — leaf node)*

## definition

Canonical downward `mix_batch` instruction factory for `M3A` (`_m3a_down_instruction`). Centralizes every top-down architectural refinement instruction—Pass-1 apex downward decomposition, Pass-1 seed binding, Pass-1 branch and sub-pyramid downward expansion, Pass-2 architectural settling, and in-place resplit refinement—by delegating directly to `unified_down_instruction` (`[0_5_2_0]`), guaranteeing canonical `B3` conflict-marking (`Conflict:`) and `E4b` anti-overwrite fidelity.

## signature_and_data_shapes

```python
def _m3a_down_instruction(
    focus: str = "",
    *,
    module_identity: str = _M3A_ENGINEER_IDENTITY,
) -> str:
    ...
```
- `focus`: Optional plain-English refinement clause appended as `Focus: <clause>` after the `B3` stem.
- `module_identity`: Keyword-only persona string defaulting to `_M3A_ENGINEER_IDENTITY`.
- Return value: Canonical `B3` + `E4b` downward `mix_batch` instruction string carrying `Conflict:` and `PRIOR NOTES & DEFINITIONS` rules.

## rcg_reads_and_writes

- **Reads:** Pure deterministic formatter delegating to `unified_down_instruction` (`[0_5_2_0]`); does not read mutable `ActiveRCGCircuit` state directly.
- **Writes:** None directly. Consumed by `M3ATwoPassOntologyPyramid` downward `mix_batch` calls whose resulting latent KV handles and conflict markers flow into `RCG 2` and `ActiveRCGCircuit` (`[0_5_0_2]`).

## algorithm_and_branching

1. Call `unified_down_instruction(module_identity=module_identity)` in `pyramid` (`[0_5_2_0]`) to obtain the verbatim `B3` downward update prompt preserving `SECTION TO UPDATE` invariants, enforcing `Conflict:` markers on any mismatch with `BROADER CONTEXT`, and attaching the `E4b` `PRIOR NOTES & DEFINITIONS` clause.
2. Normalize `focus` via `str(focus or "").strip()`.
3. Append `f" Focus: {focus_s}"` when non-empty; otherwise return the unmodified `B3` base string.
4. Route all downward `M3A` mix operations (`m3a_pass1_apex_down`, `m3a_pass1_seed_bind`, `m3a_pass1_global_down`, `m3a_pass1_subpyramid_down`, `m3a_pass2_settle_down`, and resplit down) through this single entry point.

## edge_cases_and_invariants

- **Mandatory `Conflict:` & `E4b` Preservation:** Downstream `M3A` mix calls rely on the `B3` `Conflict:` directive and `E4b` `PRIOR NOTES & DEFINITIONS` anti-overwrite wording to surface schema mismatches without silently dropping `M1` rules, constants, operators, or exceptions.
- **Null/Whitespace Focus Handling:** `None` or blank `focus` produces no dangling `Focus:` suffix.
- **Lexical Hygiene:** Never introduces `PlanPlan`-internal vocabulary or socio-familial terms.

## design

```yaml
inputs:
  - name: focus
    type: str
    default: '""'
    description: "Optional plain-English focus clause appended to the canonical B3 downward instruction."
  - name: module_identity
    type: str
    default: "_M3A_ENGINEER_IDENTITY"
    kw_only: true
    description: "Plain-English role persona passed to unified_down_instruction."
outputs:
  name: instruction
  type: str
  description: "Canonical B3 + E4b downward mix_batch instruction string with Conflict: and PRIOR NOTES clauses."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid
    name: pyramid
    contract: "Provides unified_down_instruction implementing the locked B3 + E4b downward template."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning._m3a_up_instruction
    name: _m3a_up_instruction
    contract: "Peer instruction builder for canonical V6 upward mix_batch operations."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3a_architecture_planning.py` (`_m3a_down_instruction`).
