---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.normalize_example_cases.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.normalize_example_cases

1. JSON, JSONL, CSV (with numeric & JSON cell coercion), Python literal, markdown call-line, and markdown pipe-table fixtures all normalize into canonical `{fn, input_args, input_kwargs, expected, raises_type}` records.
2. Exception expectations encoded as `expected_exc`, `raises_type`, or `{'__type__': 'exception', 'exc_type': ...}` preserve exact exception type names.
3. Untrusted non-literal Python calls inside fenced `python` blocks fail `ast.literal_eval` safely without executing code (`parse_ok == False`).
