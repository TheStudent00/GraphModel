---
id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.extract_worked_examples_for_board
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: extract_worked_examples_for_board
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_1_mechanical_solvers/node_0_5_3_1_3_extract_worked_examples_for_board/CORE_0_5_3_1_3_extract_worked_examples_for_board.md
super_node:
    name: mechanical_solvers
    path: ../CORE_0_5_3_1_mechanical_solvers.md
sub_nodes: []
---

# CORE 0_5_3_1_3 — extract_worked_examples_for_board

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.extract_worked_examples_for_board
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [mechanical_solvers](../CORE_0_5_3_1_mechanical_solvers.md)

## sub_nodes

*(none yet)*

## definition

Deterministic AST-safe extractor gathering worked `(inputs -> expected / expected_exc)` examples from `M3C` `IO_CASES`, `M1` `@rcg/input_analysis/data/*` nodes, and `WITNESS_TABLE_JSON:` reports under the `>= 2` dispatch gate.

## rcg_reads_and_writes

- **Reads:** Dereferences `M3C` `IO_CASES` source blocks, `M1` `@rcg/input_analysis/data/*` verbatim data nodes via `TwoRCGBridge` (`[0_5_0_0]`), target function signatures, and prior `WITNESS_TABLE_JSON:` / `expected_io(...)` reports (`m4_llm_calls == 0`).
- **Writes:** Pure extraction function returning `{symbol: List[LeafWitness]}` (and board-ready `(examples, dispatch_eligible)` views) without mutating `ActiveRCGCircuit` (`[0_5_0_2]`).

## algorithm_and_logic

1. **Signature & Defaults Resolution (`_parse_sig_params_with_defaults`):** Parses each symbol's Python signature string via `ast.parse` to extract positional parameter names (skipping `self` and `cls`) and literal default values via `ast.literal_eval`.
2. **Multi-Source Extraction (`m4_llm_calls == 0`):**
   - **Source A (`WITNESS_TABLE_JSON:` & `expected_io(...)`):** Calls `parse_structured_witness_report(report_text)` to losslessly decode `_encode_typed_json` rows and `__RCG_RAISE__:<ExcName>[:<tag>]` exception sentinels into `LeafWitness` objects.
   - **Source B (`M1` `@rcg/input_analysis/data/*`):** Converts dereferenced `M1` verbatim input/output records into `LeafWitness(..., origin="m1_data")` using signature parameter binding and defaults.
   - **Source C (`M3C` `IO_CASES` & Python Test AST):** Walks `ast.parse` over `test_source` (and nested string-literal test harnesses after stripping `__CANDIDATE_JSON__`), resolves local literal bindings and symbol aliases via `_safe_eval_ast_with_env` (strictly `ast.literal_eval` + literal `UnaryOp`/`List`/`Tuple`/`Set`/`Dict` — never `eval()`), and extracts `assert fn(...) == expected`, `assert fn(...) is True/False/None`, `assert fn(...)`, `assert not fn(...)`, `assertEqual`, and `pytest.raises(...)` / `assertRaises(...)` exception cases.
3. **Deduplication & Cap:** Binds positional and keyword arguments into canonical sorted parameter keys (filling omitted defaults), deduplicates per symbol by canonical JSON/typed input key (`_canon_witness_for_json`), and caps each symbol at `max_per_symbol: int = 24`.
4. **Dispatch Gate (`>= 2` Worked Examples):** Evaluates per-symbol eligibility (`len(examples) >= 2`) so downstream `MechanicalSolverBoard.dispatch_shared_solver_board` (`[0_5_3_1_4_0]`) launches multi-solver synthesis ONLY for symbols satisfying the `>= 2` witness threshold.

## edge_cases_and_invariants

- **AST-Safe Literal Evaluation Only:** Non-literal call expressions (dynamic fixtures, lambdas, external I/O) are skipped safely without executing untrusted test code (`_safe_eval_ast_with_env` returns `(False, None)`).
- **SyntaxError & Empty Source Resilience:** Malformed or empty `test_source` / `raw_report` blocks are skipped gracefully so valid `M1` data nodes or `WITNESS_TABLE_JSON:` rows still populate the witness list.
- **Strict `>= 2` Gate Enforcement:** Symbols with `0` or `1` extracted examples are returned in the extracted map for inspection but flagged ineligible for solver board dispatch (`len(examples) < 2`), preventing single-example overfitting.

## co_node_boundaries

- **Upstream Premises:** Consumes `M1` `@rcg/input_analysis/data/*` nodes (`[0_5_4_0]`), `M3C` `IO_CASES` (`[0_5_4_2_2]`), and `parse_structured_witness_report` (`[0_5_3_1_0]`).
- **Co-Nodes:** Produces `LeafWitness` lists packaged into `BranchHoleSpec` (`[0_5_3_1_1]`).
- **Downstream Dependents:** Invoked by `MechanicalSolverBoard.dispatch_shared_solver_board` (`[0_5_3_1_4_0]`) and `m4_laboratory_verification` (`[0_5_4_3]`).

## design

```yaml
inputs:
  - name: test_source
    type: str
    default: "\"\""
    description: "Python test or M3C IO_CASES source text."
  - name: target_symbols
    type: Sequence[str]
    description: "Candidate callable symbol names to extract examples for."
  - name: raw_report
    type: str
    default: "\"\""
    description: "Optional WITNESS_TABLE_JSON or failure report text."
  - name: m1_data_records
    type: Optional[Dict[str, Sequence[Dict[str, Any]]]]
    default: "None"
    description: "Dereferenced M1 @rcg/input_analysis/data/* records keyed by symbol."
  - name: signatures_by_symbol
    type: Optional[Dict[str, str]]
    default: "None"
    description: "Mapping of symbol name to Python def signature string."
  - name: max_per_symbol
    type: int
    default: "24"
    description: "Maximum deduplicated LeafWitness records retained per symbol."
outputs:
  name: extracted_by_symbol
  type: Dict[str, List[LeafWitness]]
  description: "Deduplicated positive and exception LeafWitness lists per symbol; callers enforce len(examples) >= 2 before solver dispatch."
raises:
  - type: ValueError
    description: "Raised only if max_per_symbol < 1."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.LeafWitness
    name: LeafWitness
    contract: "Output record type produced for each extracted worked example."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.MechanicalSolverBoard.dispatch_shared_solver_board
    name: dispatch_shared_solver_board
    contract: "Enforces len(examples) >= 2 dispatch gate on extracted witnesses."
```

Phase B target: `Research/pyramid_graph_model/laboratory/mechanical_solvers.py` (`extract_worked_examples_for_board`; compat `Research/proto_graph_model/m4_lab_toolset.py::extract_worked_examples_from_tests`, `Research/pyramid_graph_model/leaf_solver_witness_bridge.py::parse_structured_witness_report`).
