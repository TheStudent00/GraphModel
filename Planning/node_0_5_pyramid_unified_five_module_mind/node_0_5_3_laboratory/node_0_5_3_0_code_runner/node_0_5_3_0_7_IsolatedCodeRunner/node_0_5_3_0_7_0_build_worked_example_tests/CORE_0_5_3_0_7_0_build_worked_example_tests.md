---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.IsolatedCodeRunner.build_worked_example_tests
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: build_worked_example_tests
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_0_code_runner/node_0_5_3_0_7_IsolatedCodeRunner/node_0_5_3_0_7_0_build_worked_example_tests/CORE_0_5_3_0_7_0_build_worked_example_tests.md
super_node:
    name: IsolatedCodeRunner
    path: ../CORE_0_5_3_0_7_IsolatedCodeRunner.md
sub_nodes: []
---

# CORE 0_5_3_0_7_0 — build_worked_example_tests

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.IsolatedCodeRunner.build_worked_example_tests
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [IsolatedCodeRunner](../CORE_0_5_3_0_7_IsolatedCodeRunner.md)

## sub_nodes

*(none yet)*

## definition

Deterministic zero-LLM method on `IsolatedCodeRunner` (`m4_llm_calls == 0`) that lowers `M1` `@rcg/input_analysis/data/*` worked-example records into valid Python `IO_CASES = [...]` test source for `build_isolated_runner_script` (`[0_5_3_0_5]`). Immediately returns `""` when `worked_examples` is empty or `target_node` is an exception-class node (`kind == "exception"` or name ending in `"Error"`/`"Exception"`).

## rcg_reads_and_writes

- **Reads via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`):** Resolves `@rcg/input_analysis/data/*` verbatim artifact payloads (when `worked_examples` carries `@rcg/...` URIs or `worked_examples_by_symbol` maps) via `data_for` connectors (`[0_5_0_1]`).
- **Writes:** Returns synthesized `IO_CASES = [...]` Python source string directly to `IsolatedCodeRunner` for execution by `execute_behavioral_cases` (`[0_5_3_0_7_1]`).

## algorithm_and_logic

1. If `worked_examples` is `None` or empty, or `is_exception_node(target_node)` is `True`, return `""`.
2. If `worked_examples` contains `@rcg/input_analysis/data/*` string refs and `self.bridge` is present, dereference them via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`) to obtain verbatim example dictionaries.
3. Extract `target_name = str(_spec_attr(target_node, "name", "") or "").strip()`.
4. Iterate over each dict `ex` in `worked_examples`:
   - Determine `fn_name = str(ex.get("fn") or ex.get("fn_name") or target_name)`.
   - Normalize arguments: use `(ex["args"], ex.get("kwargs", {}))` when `"args"` is present; `list(ex["inputs"].values())` when `inputs` is a dict; `list(ex["inputs"])` when `inputs` is a list/tuple; skip malformed non-dict entries lacking inputs.
   - Normalize expectation: check `ex.get("expected_exc")`, then structured `{"__type__": "exception", "exc_type": ...}`, then `decode_exception_sentinel(out_val)` (`__RCG_RAISE__:Exc:tag`); otherwise assign `entry["expected"] = out_val`.
5. Emit `code = f"IO_CASES = {repr(cases)}\n"`, validate with `ast.parse(code)`, and return `code` (or `""` on empty cases or `SyntaxError`).

## edge_cases_and_invariants

1. **Exception Node Short-Circuit:** Exception-class declarations return `""` so they are never forced through callable `IO_CASES` execution.
2. **AST Validity Gate:** Non-literal or un-repr-able payloads caught by `ast.parse` safely return `""` instead of emitting broken test source.
3. **Zero-LLM Execution:** Pure deterministic data lowering (`m4_llm_calls == 0`).

## co_node_boundaries

- **Upstream Premises:** Verbatim `@rcg/input_analysis/data/*` artifacts registered by `M1` (`[0_5_4_0]`) and dereferenced via `[0_5_0_0]`.
- **Co-Nodes:** Feeds `execute_behavioral_cases` (`[0_5_3_0_7_1]`) via `build_isolated_runner_script` (`[0_5_3_0_5]`).
- **Downstream Dependents:** Enables zero-LLM empirical verification whenever `M3C` has not supplied a separate suite.

## design

```yaml
inputs:
  - name: self
    type: IsolatedCodeRunner
    kind: positional_or_keyword
    description: "Enclosing IsolatedCodeRunner instance."
  - name: target_node
    type: Any
    kind: positional_or_keyword
    description: "Target node specification dict or object."
  - name: worked_examples
    type: "Optional[Sequence[Dict[str, Any] | str]]"
    kind: positional_or_keyword
    description: "Worked-example dicts or @rcg/input_analysis/data/* refs."
outputs:
  name: io_cases_source
  type: str
  description: "Valid Python source defining IO_CASES = [...], or '' for empty inputs or exception nodes."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node
    name: TwoRCGBridge
    contract: "dereference_rcg_refs(ref_ids)"
    description: "Dereferences @rcg/input_analysis/data/* worked-example payloads."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.IsolatedCodeRunner.execute_behavioral_cases
    name: execute_behavioral_cases
    contract: "BehavioralVerificationResult"
    description: "Executes the generated IO_CASES source in an isolated subprocess."
```

Phase B target: `Research/pyramid_graph_model/laboratory/code_runner.py` (`IsolatedCodeRunner.build_worked_example_tests`).
