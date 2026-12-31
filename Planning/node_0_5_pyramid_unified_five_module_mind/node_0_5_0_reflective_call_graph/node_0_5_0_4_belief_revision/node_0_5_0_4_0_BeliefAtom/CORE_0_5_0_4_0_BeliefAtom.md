---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision.BeliefAtom
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: BeliefAtom
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_4_belief_revision/node_0_5_0_4_0_BeliefAtom/CORE_0_5_0_4_0_BeliefAtom.md
super_node:
    name: belief_revision
    path: ../CORE_0_5_0_4_belief_revision.md
sub_nodes: []
---

# CORE 0_5_0_4_0 — BeliefAtom

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision.BeliefAtom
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

Z3-backed belief constraint `@dataclass` tagging a symbolic `z3.BoolRef` formula with continuous certainty $u \in [0, 1]$, optional `sacred: bool = False` `Rung 0` immutability flag, human-readable `description`, and optional `Reflective Call Graph` `node_id` binding for retraction back-propagation.

## rcg_reads_and_writes

- **Reads:** `certainty` (from `certainty` `[0_5_0_3]` or `M4` Laboratory verdicts), Z3 formula expressions, and `@rcg/...` `node_id`.
- **Writes:** Consumed as input sequence to `revise_stratified_beliefs` (`solve_with_stratified_assumptions`, `relax_rung2_structural_box`, `escalate_rung1_premise_reevaluation`), mapping retracted beliefs back onto `ActiveRCGCircuit` nodes.

## algorithm_and_branching

1. Store fields: `belief_id: str`, `formula: Any` (`z3.BoolRef`), `certainty: float`, `sacred: bool = False`, `description: str = ""`, `node_id: Optional[str] = None`.
2. In `__post_init__`, clamp `self.certainty = max(0.0, min(1.0, float(self.certainty)))`.
3. Expose `@property def is_hard(self) -> bool`: return `bool(self.sacred) or self.certainty >= 0.95`.
4. Expose `@property def rung_band(self) -> int`: return `0 if self.is_hard else rung_band_from_certainty(self.certainty)`.

## edge_cases_and_invariants

- **Sacred Isolation:** Any `Rung 0` empirical witness (`sacred=True` or `certainty >= 0.95`) evaluates `is_hard == True` and `rung_band == 0`, so `StratifiedMaxSAT` asserts it as an inviolable hard constraint.
- **Advisory M3A Separation:** `M3A` structural diagnoses carry `certainty = 0.30` and `sacred = False` (`is_hard == False`, `rung_band == 3`), preventing speculative diagnoses from acting as hard axioms.
- **Clamping Safety:** Out-of-range certainties (`< 0.0` or `> 1.0`) are normalized safely in `__post_init__`.

## design

```yaml
decorator: dataclass
bases: []
inputs:
  - name: belief_id
    type: str
  - name: formula
    type: Any
  - name: certainty
    type: float
  - name: sacred
    type: bool
    default: false
  - name: description
    type: str
    default: ""
  - name: node_id
    type: Optional[str]
    default: null
outputs:
  - name: atom
    type: BeliefAtom
raises: []
co_nodes:
  - MaxSATRevisionResult
  - revise_stratified_beliefs
sub_nodes: []
```

**Python Signature:**
```python
@dataclass
class BeliefAtom:
    belief_id: str
    formula: Any
    certainty: float
    sacred: bool = False
    description: str = ""
    node_id: Optional[str] = None

    def __post_init__(self) -> None: ...
    @property
    def is_hard(self) -> bool: ...
    @property
    def rung_band(self) -> int: ...
```

Phase B target: `Research/pyramid_graph_model/rcg/belief_revision.py` (compat: `Research/proto_graph_model/stratified_maxsat.py`).
