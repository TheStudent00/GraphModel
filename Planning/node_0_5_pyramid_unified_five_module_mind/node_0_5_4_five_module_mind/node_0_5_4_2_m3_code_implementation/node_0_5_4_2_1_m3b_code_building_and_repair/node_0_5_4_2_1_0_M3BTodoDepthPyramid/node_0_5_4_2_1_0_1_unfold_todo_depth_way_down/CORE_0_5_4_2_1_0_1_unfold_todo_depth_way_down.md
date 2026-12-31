---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.unfold_todo_depth_way_down
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: unfold_todo_depth_way_down
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_1_m3b_code_building_and_repair/node_0_5_4_2_1_0_M3BTodoDepthPyramid/node_0_5_4_2_1_0_1_unfold_todo_depth_way_down/CORE_0_5_4_2_1_0_1_unfold_todo_depth_way_down.md
super_node:
    name: M3BTodoDepthPyramid
    path: ../CORE_0_5_4_2_1_0_M3BTodoDepthPyramid.md
sub_nodes: []
---

# CORE 0_5_4_2_1_0_1 — unfold_todo_depth_way_down

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.unfold_todo_depth_way_down
- **level:** 6
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [M3BTodoDepthPyramid](../CORE_0_5_4_2_1_0_M3BTodoDepthPyramid.md)

## sub_nodes

*(none — leaf node)*

## definition

Round-0 `Way DOWN` `ToDo` indentation-depth unfolding method (`unfold_todo_depth_way_down`, backing `synthesize_node`'s downward synthesis loop). Takes the `Way UP` `anchor_3d` apex, surviving evidence handles, and `node` contract alignment block, emits an initial Round-0 skeleton or direct implementation with positive stdlib import guidance, unfolds any remaining `"""ToDo: ..."""` docstring slots round by round (`max_todo_depth`) via isolated single-slot AST splicing (`splice_isolated_todo_slot`), enforces strict single-helper scoping, flat return-shape fidelity, locked signature preservation, and required `sub_node` delegation, and saves clean idiomatic Round-0 Python with zero `_step_k`/`_cond_k`/`_wcond_k` artifacts.

## signature_and_data_shapes

```python
def unfold_todo_depth_way_down(
    self,
    node: OntologyNodeSpec | PlanPlanNodeSpec,
    backend: Any,
    bridge: TwoRCGBridge,
    *,
    section_0: str,
    apex_id: str,
    section0_id: str,
    surviving_ev_ids: Sequence[str],
    latent_gains: Dict[str, float],
    direct_sub_nodes: Sequence[Any] = (),
    one_hop_stubs: Sequence[str] = (),
    worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
    m4_lab_toolset: Optional[Any] = None,
    max_todo_depth: int = 3,
    temperature: float = 0.0,
    forbidden_unbuilt_ancestors: Sequence[str] = (),
) -> M3BSynthesisResult:
    ...
```
- Return artifact: `M3BSynthesisResult` carrying `node_id`, `symbol_name`, clean sanitized `code`, `ast_valid`, `open_slots_remaining`, `todo_rounds_used`, `mechanical_solved_slots`, `delegated_sub_nodes`, `bypassed_sub_nodes`, and `line_count`.

## rcg_reads_and_writes

- **Reads:** Uses `apex_id`, `section0_id`, `surviving_ev_ids`, `latent_gains` (`4D` `attention_gain_v1`), `_build_node_contract_alignment_block` (harvesting `co_node_contracts` and `received_context` callable profiles), and front-door `E4b` prior notes (`_apply_front_door_context`).
- **Writes:** Persists synthesized Round-0 `code` onto the target node record inside `[0_5_0]` (`RCG 2` deep payload + `WarmHeader` signature/status) via Write-Before-Send before emitting any `@rcg/...` ref.

## algorithm_and_branching

1. **Contract & Scoping Framing:** Build `_build_node_contract_alignment_block` and plain-English `role_guidance` tailored to exception classes, OOP component methods (`self.<method>(...)`), thin wrappers, focused leaf helpers (strict single-helper scoping + flat return shape), or composers. Include positive stdlib import guidance (omitting optional typing pragma imports).
2. **Depth-1 Frame Generation & Cleanup:** Generate `depth_1_frame` (`ast_grammar_mode=True` with fallback), sanitize via `sanitize_generated_code` (stripping fences, echoes, future-annotation imports, and redefined `forbidden_defs`), unwrap owner-class-wrapped methods, and sync `ToDo` return placeholders.
3. **Iterative `ToDo` Depth Unfolding (`1..max_todo_depth`):** While `find_open_todo_slots(current_code)` is non-empty, rank slots easy-first (`rank_todo_slots_easy_first`), run `unified_down_instruction` `mix_batch`, dispatch mechanical solver (`m4_lab_toolset.run_mechanical_solver_tool`) if `>= 2` worked examples exist, otherwise generate replacement statements and splice via `splice_isolated_todo_slot`.
4. **Post-Unfold Guards:** Run Anti-Placeholder Crystallization Guard (rejecting bare `pass`, `...`, `placeholder_*`), Composer `sub_node` Delegation Check (repairing bypassed stage helpers), Forbidden Later-Wave Call Guard (`_find_forbidden_ancestor_calls`), Locked Signature Header Guard (`_signature_matches_locked` / `_restore_locked_def_header`), and final `sanitize_generated_code` pass (with NO Round-0 `_step_k` expansion).

## edge_cases_and_invariants

- **Zero `_step_k`/`_cond_k`/`_wcond_k` on Round 0:** Round-0 saved code remains clean idiomatic Python; compound-line simplification stays dormant until escalation.
- **Flat Return-Shape Fidelity:** Leaf helpers returning scalar, tuple, list, dict, or object shapes are checked against their signature so single values are never double-wrapped in extra tuples.
- **Locked Signature Invariance:** Parameter names, defaults, and annotations in the locked signature header are restored deterministically if generation drifts.

## design

```yaml
inputs:
  - name: self
    type: M3BTodoDepthPyramid
    description: "Active M3B engine instance."
  - name: node
    type: "Union[OntologyNodeSpec, PlanPlanNodeSpec]"
    description: "Target node specification to synthesize."
  - name: backend
    type: Any
    description: "48-layer KV backend supporting mix_batch and generate."
  - name: bridge
    type: TwoRCGBridge
    description: "Active RCG Hub bridge."
  - name: section_0
    type: str
    kw_only: true
    description: "Target contract anchor text built by build_way_up_context_slots."
  - name: apex_id
    type: str
    kw_only: true
    description: "Way UP anchor_3d apex latent KV handle."
  - name: section0_id
    type: str
    kw_only: true
    description: "Latent KV handle for Section 0."
  - name: surviving_ev_ids
    type: Sequence[str]
    kw_only: true
    description: "Pairwise evidence handles surviving Way UP gain gating."
  - name: latent_gains
    type: Dict[str, float]
    kw_only: true
    description: "4D attention_gain_v1 weights per latent handle."
  - name: direct_sub_nodes
    type: Sequence[Any]
    default: "()"
    kw_only: true
    description: "Sub_nodes that a composer node must delegate to."
  - name: one_hop_stubs
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Verified 1-hop helper signatures."
  - name: worked_examples
    type: Optional[Sequence[Dict[str, Any]]]
    default: "None"
    kw_only: true
    description: "Optional worked examples for mechanical slot solving."
  - name: m4_lab_toolset
    type: Optional[Any]
    default: "None"
    kw_only: true
    description: "Optional mechanical solver toolset invoked on multi-example leaves."
  - name: max_todo_depth
    type: int
    default: "3"
    kw_only: true
    description: "Maximum ToDo-depth unfolding rounds."
  - name: temperature
    type: float
    default: "0.0"
    kw_only: true
    description: "Sampling temperature for code generation."
  - name: forbidden_unbuilt_ancestors
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Later-wave super_node symbols that must not be called prematurely."
outputs:
  name: synthesis_result
  type: M3BSynthesisResult
  description: "Clean Round-0 Python synthesis result with delegation and signature telemetry."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.build_way_up_context_slots
    name: build_way_up_context_slots
    contract: "Supplies Section 0, 7-axis certainty slots, and 4D attention_gain_v1 weights."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.sanitize_generated_code
    name: sanitize_generated_code
    contract: "Strips fences, echoes, future pragmas, and redefined dependency shadows while locking headers."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3b_code_building_and_repair.py` (`M3BTodoDepthPyramid.unfold_todo_depth_way_down`).
