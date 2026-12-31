---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision.MaxSATRevisionResult
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: MaxSATRevisionResult
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_4_belief_revision/node_0_5_0_4_1_MaxSATRevisionResult/CORE_0_5_0_4_1_MaxSATRevisionResult.md
super_node:
    name: belief_revision
    path: ../CORE_0_5_0_4_belief_revision.md
sub_nodes: []
---

# CORE 0_5_0_4_1 — MaxSATRevisionResult

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision.MaxSATRevisionResult
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [belief_revision](../CORE_0_5_0_4_belief_revision.md)

## sub_nodes

*(none — leaf node)*

## definition

Structured `@dataclass` encapsulating the deterministic output of `StratifiedMaxSAT` belief revision (`revise_stratified_beliefs`), including hard-constraint consistency (`hard_consistent`), surviving and retracted belief/node IDs, integer stiffness weights, total retraction penalty, per-retraction minimal `unsat_core` certificates, hard `unsat_core` (when `Rung 0` axioms conflict), Z3 model variable assignments, and JSON-safe `to_dict()` serialization.

## rcg_reads_and_writes

- **Reads:** Populated by `solve_with_stratified_assumptions` and `relax_rung2_structural_box`.
- **Writes:** Consumed by `ActiveRCGCircuit.apply_maxsat_revision` (to falsify `retracted_node_ids`, add `+0.50` `mismatch_tension`, and trigger CoW differentiation), `M4LabToolset.revise_beliefs`, and `PerNodeLabVerifier` telemetry.

## algorithm_and_branching

1. Store fields with deterministic defaults: `hard_consistent: bool`, `surviving_belief_ids: List[str] = []`, `retracted_belief_ids: List[str] = []`, `retracted_node_ids: List[str] = []`, `stiffness_weights: Dict[str, int] = {}`, `total_penalty: int = 0`, `unsat_cores: Dict[str, List[str]] = {}`, `hard_unsat_core: List[str] = []`, `model_assignments: Dict[str, str] = {}`.
2. Implement `to_dict(self) -> Dict[str, Any]` via `dataclasses.asdict(self)` for JSON transport across `tower-submit` boundaries.

## edge_cases_and_invariants

- **Zero-Secret Wire Serialization:** `model_assignments` stores stringified Z3 declarations excluding internal `__keep__*` indicator symbols, ensuring `to_dict()` is pure JSON with no Z3 C-pointer objects.
- **Hard Unsat State:** When `hard_consistent=False`, `hard_unsat_core` contains sorted conflicting hard belief IDs while `retracted_belief_ids` remains empty (refusing to silently drop sacred `Rung 0` facts).

## design

```yaml
decorator: dataclass
bases: []
inputs:
  - name: hard_consistent
    type: bool
  - name: surviving_belief_ids
    type: List[str]
    default: []
  - name: retracted_belief_ids
    type: List[str]
    default: []
  - name: retracted_node_ids
    type: List[str]
    default: []
  - name: stiffness_weights
    type: Dict[str, int]
    default: {}
  - name: total_penalty
    type: int
    default: 0
  - name: unsat_cores
    type: Dict[str, List[str]]
    default: {}
  - name: hard_unsat_core
    type: List[str]
    default: []
  - name: model_assignments
    type: Dict[str, str]
    default: {}
outputs:
  - name: result
    type: MaxSATRevisionResult
raises: []
co_nodes:
  - BeliefAtom
  - revise_stratified_beliefs
sub_nodes: []
```

**Python Signature:**
```python
@dataclass
class MaxSATRevisionResult:
    hard_consistent: bool
    surviving_belief_ids: List[str] = field(default_factory=list)
    retracted_belief_ids: List[str] = field(default_factory=list)
    retracted_node_ids: List[str] = field(default_factory=list)
    stiffness_weights: Dict[str, int] = field(default_factory=dict)
    total_penalty: int = 0
    unsat_cores: Dict[str, List[str]] = field(default_factory=dict)
    hard_unsat_core: List[str] = field(default_factory=list)
    model_assignments: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]: ...
```

Phase B target: `Research/pyramid_graph_model/rcg/belief_revision.py` (compat: `Research/proto_graph_model/stratified_maxsat.py`).
