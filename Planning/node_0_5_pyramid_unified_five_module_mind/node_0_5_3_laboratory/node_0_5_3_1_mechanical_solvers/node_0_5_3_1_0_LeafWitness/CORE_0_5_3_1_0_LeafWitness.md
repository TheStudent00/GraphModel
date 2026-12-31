---
id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.LeafWitness
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: LeafWitness
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_1_mechanical_solvers/node_0_5_3_1_0_LeafWitness/CORE_0_5_3_1_0_LeafWitness.md
super_node:
    name: mechanical_solvers
    path: ../CORE_0_5_3_1_mechanical_solvers.md
sub_nodes: []
---

# CORE 0_5_3_1_0 — LeafWitness

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.LeafWitness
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

Canonical deterministic `(input -> expected / observed / exception)` witness dataclass (`@dataclass`) with `__RCG_RAISE__:` sentinel encoding, strict float-tolerant equality, and lossless typed JSON round-trip conversion helpers.

## rcg_reads_and_writes

- **Reads:** Consumes decoded input arguments, expected return values, or exception contracts extracted from `@rcg/input_analysis/data/*` nodes, `M3C` `IO_CASES`, and `WITNESS_TABLE_JSON:` payloads (`m4_llm_calls == 0`).
- **Writes:** Produces canonical dictionary payloads serialized by `emit_distinguishing_witness` (`[0_5_3_1_4_1]`) into sacred `Rung 0` `@rcg/lab/witness/<node_id>/<sha>` nodes inside `ActiveRCGCircuit` (`[0_5_0_2]`).

## algorithm_and_logic

1. **Dataclass Fields:** Defines `fn_name: str`, `param_names: Tuple[str, ...]`, `args: Tuple[Any, ...]`, `kwargs: Dict[str, Any] = field(default_factory=dict)`, `expected: Any = None`, `expected_exc: Optional[str] = None`, `exc_tag: str = ""`, `observed: Any = None`, `observed_exc: Optional[str] = None`, `passed: Optional[bool] = None`, and `origin: str = "spec_seed"`.
2. **Exception Sentinel Protocol:** Defines `EXCEPTION_SENTINEL_PREFIX = "__RCG_RAISE__:"` with `encode_exception_sentinel(exc_type, exc_tag="") -> str` producing `"__RCG_RAISE__:<ExcName>"` or `"__RCG_RAISE__:<ExcName>:<tag>"` and `decode_exception_sentinel(val) -> Optional[Tuple[str, str]]`.
3. **Strict Float-Tolerant Equality (`_strict_values_equal(a, b, float_tol=1e-6)`):** Rejects `bool` vs `int` conflation (`type(a) is type(b)` for booleans), handles `float` `NaN == NaN`, `Inf` exact sign match, and `abs(float(a) - float(b)) <= float_tol`, and recurses elementwise across `list`, `tuple`, and `dict` (matching exact container type).
4. **Lossless Typed JSON Round-Trip (`_encode_typed_json` / `_decode_typed_json`):** Tags `bool`, `int`, finite/non-finite `float` (`float_str`), `tuple` (`items`), `dict` (`entries` preserving non-string keys), and fallback `repr` using `{"__rcg_t__": "<tag>", ...}` envelopes so `WITNESS_TABLE_JSON:` serialization never collapses `True`/`1` or `tuple`/`list`.
5. **Conversion Methods:**
   - `is_exception_witness() -> bool`: returns `bool(self.expected_exc)`.
   - `bound_inputs() -> Dict[str, Any]`: zips `param_names` with `args` and merges `kwargs` into `{param_name: value}`.
   - `to_witness_dict() -> Dict[str, Any]`: returns structured diagnostic dict keyed for either exception (`expected_exc`, `exc_tag`, `observed_exc`) or value (`expected`, `observed`) verification.
   - `to_shared_board_row() -> Dict[str, Any]`: returns `{"inputs": self.bound_inputs(), "output": encode_exception_sentinel(...) | self.expected, "origin": self.origin}` for `SharedSolverBoard`.
   - `to_abundant_verifier_row() -> Dict[str, Any]`: returns `{"inputs": self.bound_inputs(), "output": {"__type__": "exception", "exc_type": ..., "exc_tag": ...} | self.expected, "origin": self.origin}`.

## edge_cases_and_invariants

- **Strict `bool` vs `int` Isolation:** `True == 1` and `False == 0` MUST evaluate to `False` in both `_strict_values_equal` and JSON round-tripping.
- **Zero-LLM Purity:** All equality checks, sentinel encoding/decoding, and JSON conversions are purely deterministic (`m4_llm_calls == 0`).
- **Non-String Dict Keys & Non-Finite Floats:** Typed JSON encoding preserves `tuple`, `int`, and `bool` dictionary keys as `[key, value]` pairs and preserves `nan`, `inf`, `-inf` via `float_str`.

## co_node_boundaries

- **Upstream Premises:** Populated by `extract_worked_examples_for_board` (`[0_5_3_1_3]`) and `emit_distinguishing_witness` (`[0_5_3_1_4_1]`).
- **Co-Nodes:** Carried inside `BranchHoleSpec.seed_witnesses` and `BranchHoleSpec.abundant_pool` (`[0_5_3_1_1]`).
- **Downstream Dependents:** Consumed by `MechanicalSolverBoard.dispatch_shared_solver_board` (`[0_5_3_1_4_0]`) and serialized into `WITNESS_TABLE_JSON:` reports.

## design

```yaml
decorator: dataclass
inputs:
  - name: fn_name
    type: str
    description: "Target callable identifier."
  - name: param_names
    type: Tuple[str, ...]
    description: "Ordered positional parameter names for binding args."
  - name: args
    type: Tuple[Any, ...]
    description: "Positional argument values supplied to the callable."
  - name: kwargs
    type: Dict[str, Any]
    default: "field(default_factory=dict)"
    description: "Keyword argument overrides."
  - name: expected
    type: Any
    default: "None"
    description: "Expected return value when expected_exc is None."
  - name: expected_exc
    type: Optional[str]
    default: "None"
    description: "Expected exception class name for negative/guard cases."
  - name: exc_tag
    type: str
    default: "\"\""
    description: "Optional substring or tag expected inside the raised exception message."
  - name: observed
    type: Any
    default: "None"
    description: "Actual return value observed during verification."
  - name: observed_exc
    type: Optional[str]
    default: "None"
    description: "Actual exception class name observed during execution."
  - name: passed
    type: Optional[bool]
    default: "None"
    description: "Deterministic verification verdict for this witness."
  - name: origin
    type: str
    default: "\"spec_seed\""
    description: "Provenance tag such as spec_seed, cegis_cex, test_ast, or witness_probe."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.BranchHoleSpec
    name: BranchHoleSpec
    contract: "Stores seed_witnesses and abundant_pool lists of LeafWitness instances."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.extract_worked_examples_for_board
    name: extract_worked_examples_for_board
    contract: "Constructs and normalizes worked examples into LeafWitness records."
```

Phase B target: `Research/pyramid_graph_model/laboratory/mechanical_solvers.py` (`LeafWitness`; compat `Research/pyramid_graph_model/leaf_solver_witness_bridge.py`).
