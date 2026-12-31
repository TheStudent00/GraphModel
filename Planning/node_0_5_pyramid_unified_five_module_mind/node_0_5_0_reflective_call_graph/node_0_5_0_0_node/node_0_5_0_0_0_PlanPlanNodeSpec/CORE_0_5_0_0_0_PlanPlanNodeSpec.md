---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.PlanPlanNodeSpec
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: PlanPlanNodeSpec
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_0_node/node_0_5_0_0_0_PlanPlanNodeSpec/CORE_0_5_0_0_0_PlanPlanNodeSpec.md
super_node:
    name: node
    path: ../CORE_0_5_0_0_node.md
sub_nodes: []
---

# CORE 0_5_0_0_0 — PlanPlanNodeSpec

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.PlanPlanNodeSpec
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [node](../CORE_0_5_0_0_node.md)

## sub_nodes

*(none — leaf node)*

## definition

Model-agnostic `@dataclass` representing a single `PlanPlan` node record persisted in `RCG 1` and translated into `RCG 2`. Carries all 19 structural, epistemic, callable-profile, negative-constraint, diagnosis, and lab-verdict fields, migrating legacy `in_file: bool = False` to `has_core: bool = True` under a Phase B temporary ban enforcing `has_core=True` for every node.

## rcg_reads_and_writes

- **Reads:** Instantiated by `M1`, `M3A`, `M4`, `M5`, `load_rcg1_planplan_tree`, and `register_self_mind_nodes_in_rcg`.
- **Writes:** Serialized into `CORE_<addr>_<name>.md` + `.rcg1_<plan_subdir>_sidecar.json` by `write_rcg1_planplan_tree` and into `WarmHeader` + `DeepStackEntry` in `TwoTierLatentVault` / `ActiveRCGCircuit` by `rcg2_project` (`translate_node_to_rcg2`).

## algorithm_and_branching

1. **19 Canonical Dataclass Fields:**
   - Identity & Grammar: `node_id: str`, `name: str`, `level: int`, `designation: str = 'grouping'`, `status: str = 'draft'`, `settled_by: str = 'project-lead'`, `has_core: bool = True` (migrating legacy `in_file: bool = False`).
   - Graph Topology: `super_node_id: Optional[str] = None`, `sub_node_ids: List[str] = field(default_factory=list)`, `co_node_ids: List[str] = field(default_factory=list)`.
   - Specification & Certainty: `definition: str = ''`, `contract_signature: str = ''`, `certainty_u: float = 0.65`, `verified_rung0: bool = False`.
   - Epistemic Evidence & Constraints: `callable_profiles: List[Dict[str, Any]] = field(default_factory=list)`, `partial_sub_nodes: List[Dict[str, Any]] = field(default_factory=list)`, `negative_constraints: List[Dict[str, Any]] = field(default_factory=list)`, `diagnoses: List[Dict[str, Any]] = field(default_factory=list)`, `lab_verdicts: List[Dict[str, Any]] = field(default_factory=list)`.
2. **Legacy `in_file` Migration & Temporary `has_core=True` Ban:**
   - In Phase B, `has_core: bool = True` replaces legacy `in_file: bool = False`. Compat callers passing `in_file=False` map transparently to `has_core=True`.
   - Temporary ban guard: if `has_core is False` or legacy `in_file is True` is supplied, raise `ValueError('Temporary Phase B ban: PlanPlanNodeSpec requires has_core=True (folder-backed nodes only).')`.

## edge_cases_and_invariants

- **Designation Allowlist:** `designation` must belong to `_VALID_PLANPLAN_DESIGNATIONS` (`'grouping'`, `'code (package)'`, `'code (module)'`, `'code (class)'`, `'code (function)'`, `'code (method)'`, `'code (instance)'`, `'co-node'`).
- **Mutable Default Isolation:** All 8 list fields use `field(default_factory=list)` so separate instances never alias shared lists.
- **Certainty Range:** `certainty_u` defaults to `0.65` (`task_spec` prior in `rcg_epistemic_engine.SOURCE_PRIORS`) and is clamped to `[0.0, 1.0]` on projection.

## design

```yaml
decorator: dataclass
inputs:
  - name: node_id
    type: str
    kind: positional_or_keyword
    description: "Unique PlanPlan or @rcg/... identifier for this node."
  - name: name
    type: str
    kind: positional_or_keyword
    description: "Short code/module identifier matching final segment of node_id."
  - name: level
    type: int
    kind: positional_or_keyword
    description: "Non-negative PlanPlan tree depth (0 = root)."
  - name: designation
    type: str
    default: "grouping"
    kind: positional_or_keyword
    description: "PlanPlan node kind from _VALID_PLANPLAN_DESIGNATIONS."
  - name: status
    type: str
    default: "draft"
    kind: positional_or_keyword
    description: "Lifecycle status ('draft', 'settled', or 'superseded')."
  - name: settled_by
    type: str
    default: "project-lead"
    kind: positional_or_keyword
    description: "Authority that settled or owns this node specification."
  - name: has_core
    type: bool
    default: true
    kind: positional_or_keyword
    description: "Folder-backed CORE flag migrating legacy in_file; temporary Phase B ban enforces has_core=True."
  - name: super_node_id
    type: Optional[str]
    default: null
    kind: positional_or_keyword
    description: "Enclosing super_node node_id (None solely at level 0 root)."
  - name: sub_node_ids
    type: List[str]
    default: "[]"
    kind: positional_or_keyword
    description: "Ordered list of owned sub_node node_ids."
  - name: co_node_ids
    type: List[str]
    default: "[]"
    kind: positional_or_keyword
    description: "Associative co-node node_ids coupled via co_node_of/produces_input_for_conode."
  - name: definition
    type: str
    default: ""
    kind: positional_or_keyword
    description: "Single-source plain-English docstring definition of the node."
  - name: contract_signature
    type: str
    default: ""
    kind: positional_or_keyword
    description: "Typed Python signature or @rcg/... contract string."
  - name: certainty_u
    type: float
    default: 0.65
    kind: positional_or_keyword
    description: "Base composite certainty u in [0.0, 1.0]."
  - name: verified_rung0
    type: bool
    default: false
    kind: positional_or_keyword
    description: "True when backed by an empirical behavioral Rung 0 witness."
  - name: callable_profiles
    type: List[Dict[str, Any]]
    default: "[]"
    kind: positional_or_keyword
    description: "Observed callable signature and behavioral I/O profiles."
  - name: partial_sub_nodes
    type: List[Dict[str, Any]]
    default: "[]"
    kind: positional_or_keyword
    description: "Incomplete sub_node drafts tracked during M3B/M4 iteration."
  - name: negative_constraints
    type: List[Dict[str, Any]]
    default: "[]"
    kind: positional_or_keyword
    description: "Falsified approaches and hard-veto constraints projected at certainty_u >= 0.88."
  - name: diagnoses
    type: List[Dict[str, Any]]
    default: "[]"
    kind: positional_or_keyword
    description: "Structured M3A/M4 root-cause diagnosis records."
  - name: lab_verdicts
    type: List[Dict[str, Any]]
    default: "[]"
    kind: positional_or_keyword
    description: "Zero-LLM M4 laboratory verification verdicts attached to this node."
raises:
  - type: ValueError
    description: "Raised during Phase B temporary ban if has_core=False or legacy in_file=True."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge
    name: TwoRCGBridge
    contract: "Persists, loads, and projects PlanPlanNodeSpec records between RCG 1 and RCG 2."
```

```python
@dataclass
class PlanPlanNodeSpec:
    node_id: str
    name: str
    level: int
    designation: str = "grouping"
    status: str = "draft"
    settled_by: str = "project-lead"
    has_core: bool = True  # migrates legacy in_file: bool = False; temporary ban requires True
    super_node_id: Optional[str] = None
    sub_node_ids: List[str] = field(default_factory=list)
    co_node_ids: List[str] = field(default_factory=list)
    definition: str = ""
    contract_signature: str = ""
    certainty_u: float = 0.65
    verified_rung0: bool = False
    callable_profiles: List[Dict[str, Any]] = field(default_factory=list)
    partial_sub_nodes: List[Dict[str, Any]] = field(default_factory=list)
    negative_constraints: List[Dict[str, Any]] = field(default_factory=list)
    diagnoses: List[Dict[str, Any]] = field(default_factory=list)
    lab_verdicts: List[Dict[str, Any]] = field(default_factory=list)
```

Phase B target: `Research/pyramid_graph_model/rcg/node.py` (compat: `Research/pyramid_graph_model/two_rcg_bridge.py`).
