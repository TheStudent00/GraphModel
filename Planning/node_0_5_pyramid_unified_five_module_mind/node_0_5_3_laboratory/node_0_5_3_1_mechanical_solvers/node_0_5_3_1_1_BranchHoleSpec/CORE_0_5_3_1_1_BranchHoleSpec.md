---
id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.BranchHoleSpec
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: BranchHoleSpec
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_1_mechanical_solvers/node_0_5_3_1_1_BranchHoleSpec/CORE_0_5_3_1_1_BranchHoleSpec.md
super_node:
    name: mechanical_solvers
    path: ../CORE_0_5_3_1_mechanical_solvers.md
sub_nodes: []
---

# CORE 0_5_3_1_1 — BranchHoleSpec

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.BranchHoleSpec
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [mechanical_solvers](../CORE_0_5_3_1_mechanical_solvers.md)

## sub_nodes

*(none yet)*

## definition

Typed synthesis hole contract (`@dataclass`) specifying the target callable signature, seed and abundant `LeafWitness` pools, preamble namespace, exported board predicates/partial terms, extra constants, and `@rcg/...` neighborhood context.

## rcg_reads_and_writes

- **Reads:** Binds dereferenced `@rcg/...` target records, one-hop `co-node` signatures/bodies (`one_hop_context`), `M1` data witnesses, and `M3C` `IO_CASES` from `TwoRCGBridge` (`[0_5_0_0]`) and `DereferencedEnvelopeBundle` (`[0_5_1_1_1]`) with `m4_llm_calls == 0`.
- **Writes:** Supplies immutable-shape specification inputs to `SharedSolverBoard`; does not directly mutate `ActiveRCGCircuit` (`[0_5_0_2]`) prior to solver dispatch.

## algorithm_and_logic

1. **Dataclass Schema:** Defines `hole_id: str`, `super_node_id: str`, `fn_name: str`, `param_names: Tuple[str, ...]`, `signature: str`, `seed_witnesses: List[LeafWitness]`, `abundant_pool: List[LeafWitness]`, `one_hop_context: str = ""`, `preamble_code: str = ""`, `board_predicates: List[str] = field(default_factory=list)`, `board_partial_terms: List[str] = field(default_factory=list)`, `extra_constants: List[Any] = field(default_factory=list)`, and `boundary_categories: int = 5`.
2. **Deterministic Factory (`build_hole_spec_from_witnesses`):**
   - Signature: `build_hole_spec_from_witnesses(hole_id: str, super_node_id: str, fn_name: str, param_names: Sequence[str], signature: str, witnesses: Sequence[LeafWitness], *, abundant_pool: Optional[Sequence[LeafWitness]] = None, one_hop_context: str = "", preamble_code: str = "", board_predicates: Sequence[str] = (), board_partial_terms: Sequence[str] = (), extra_constants: Sequence[Any] = (), boundary_categories: int = 5) -> BranchHoleSpec`.
   - Coerces `param_names` to `Tuple[str, ...]` and `seed_witnesses` to `list(witnesses)`.
   - Copies `abundant_pool` if provided, otherwise falls back to `list(witnesses)`.
   - Normalizes `signature`: if empty, synthesizes `f"def {fn_name}({', '.join(pnames)}):"`.
3. **Context Binding (`@rcg/...`):** Encodes `@rcg/...` target and `super_node` URIs in `hole_id` and `super_node_id` (e.g., `@rcg/code/<symbol>` or `node::<symbol>`) and embeds dereferenced `1`-hop helper definitions in `one_hop_context` / `preamble_code` so `SharedSolverBoard` evaluates helper calls deterministically in-process.

## edge_cases_and_invariants

- **Disjoint Seed vs. Abundant Pool Support:** `seed_witnesses` seeds the initial `SharedSolverBoard` CEGIS loop while `abundant_pool` acts as the held-out empirical verifier pool; when `abundant_pool` is omitted, `seed_witnesses` serves both roles cleanly.
- **Signature Fallback Safety:** Blank `signature` strings never cause `ast.parse` failures because `build_hole_spec_from_witnesses` synthesizes a valid Python `def` header from `fn_name` and `param_names`.
- **Zero-LLM Construction:** All witness normalization, signature fallback, and `@rcg/...` context binding run deterministically (`m4_llm_calls == 0`).

## co_node_boundaries

- **Upstream Premises:** Built from dereferenced `@rcg/...` contracts (`[0_5_1_1]`) and `LeafWitness` rows (`[0_5_3_1_0]`) extracted by `extract_worked_examples_for_board` (`[0_5_3_1_3]`).
- **Co-Nodes:** Consumed directly by `MechanicalSolverBoard.dispatch_shared_solver_board` (`[0_5_3_1_4_0]`).
- **Downstream Dependents:** Drives `SharedSolverBoard` initialization and `7`-axis certainty `super_node` / `hole_id` attribution in `MechanicalLeafSolveResult` (`[0_5_3_1_2]`).

## design

```yaml
decorator: dataclass
inputs:
  - name: hole_id
    type: str
    description: "Canonical @rcg/... or node identifier for the synthesis hole."
  - name: super_node_id
    type: str
    description: "Enclosing super_node @rcg/... identifier for blame and certainty scoping."
  - name: fn_name
    type: str
    description: "Target Python function name to synthesize."
  - name: param_names
    type: Tuple[str, ...]
    description: "Ordered parameter names matching the callable signature."
  - name: signature
    type: str
    description: "Python def signature string for the target callable."
  - name: seed_witnesses
    type: List[LeafWitness]
    description: "Initial positive and exception LeafWitness rows seeding SharedSolverBoard."
  - name: abundant_pool
    type: List[LeafWitness]
    description: "Held-out or expanded LeafWitness pool verified per CEGIS round."
  - name: one_hop_context
    type: str
    default: "\"\""
    description: "Dereferenced 1-hop co-node context and helper signatures."
  - name: preamble_code
    type: str
    default: "\"\""
    description: "Executable helper/constant preamble evaluated into board extra_namespace."
  - name: board_predicates
    type: List[str]
    default: "field(default_factory=list)"
    description: "Pre-seeded predicate expressions exported onto SharedSolverBoard."
  - name: board_partial_terms
    type: List[str]
    default: "field(default_factory=list)"
    description: "Pre-seeded partial expression terms exported onto SharedSolverBoard."
  - name: extra_constants
    type: List[Any]
    default: "field(default_factory=list)"
    description: "Additional literal constants supplied to enumerative solvers."
  - name: boundary_categories
    type: int
    default: "5"
    description: "Number of boundary categories represented across witnesses for certainty scoring."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.LeafWitness
    name: LeafWitness
    contract: "Element type of seed_witnesses and abundant_pool."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.MechanicalSolverBoard.dispatch_shared_solver_board
    name: dispatch_shared_solver_board
    contract: "Consumes BranchHoleSpec to configure SharedSolverBoard and run CyclicCoordinator."
```

Phase B target: `Research/pyramid_graph_model/laboratory/mechanical_solvers.py` (`BranchHoleSpec`, `build_hole_spec_from_witnesses`; compat `Research/pyramid_graph_model/leaf_solver_witness_bridge.py`).
