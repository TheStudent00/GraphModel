# RCG Reference-Only Stage Transcript

- tick=1 | input_analysis -> operations_coordinating | relation=supplies_context | intent=ingest_complete | routed_via=direct_contact | refs=[@rcg/input_analysis/overview]
- tick=2 | operations_coordinating -> code_builder | relation=dispatches | intent=plan_architecture | routed_via=m2_liaison:implementation_liaison | refs=[@rcg/input_analysis/overview] | control=@rcg/ops/wave_queue
- tick=3 | code_builder -> operations_coordinating | relation=supplies_context | intent=plan_architecture | routed_via=direct_contact | refs=[@rcg/m3a/plan/mini_query_dsl, @rcg/plan/mini_query_dsl, @rcg/plan/mini_query_dsl.querysyntaxerror, @rcg/plan/mini_query_dsl.queryevalerror, @rcg/plan/mini_query_dsl.tokenize_query, @rcg/plan/mini_query_dsl.evaluate_query, @rcg/plan/mini_query_dsl.tokenize_query.tokenize_string, @rcg/plan/mini_query_dsl.tokenize_query.tokenize_number, @rcg/plan/mini_query_dsl.tokenize_query.tokenize_operator, @rcg/plan/mini_query_dsl.evaluate_query.parse_expression, @rcg/plan/mini_query_dsl.evaluate_query.evaluate_ast, @rcg/plan/mini_query_dsl.evaluate_query.resolve_value, @rcg/plan/mini_query_dsl.evaluate_query.compare_values, @rcg/plan/mini_query_dsl.evaluate_query.compare_values.is_comparable, @rcg/plan/mini_query_dsl.evaluate_query.compare_values.compare_numbers, @rcg/plan/mini_query_dsl.tokenize_query__component_class, @rcg/plan/mini_query_dsl.evaluate_query__component_class]

## Outer Door Events
- tick=0 | door=m1_entry | target_ref=@rcg/input_analysis/overview
