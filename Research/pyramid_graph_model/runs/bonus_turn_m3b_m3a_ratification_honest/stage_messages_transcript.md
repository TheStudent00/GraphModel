# RCG Reference-Only Stage Transcript

- tick=1 | input_analysis -> operations_coordinating | relation=supplies_context | intent=ingest_complete | routed_via=direct_contact | refs=[@rcg/input_analysis/overview]
- tick=2 | operations_coordinating -> code_builder | relation=dispatches | intent=plan_architecture | routed_via=m2_liaison:implementation_liaison | refs=[@rcg/input_analysis/overview] | control=@rcg/ops/wave_queue

## Outer Door Events
- tick=0 | door=m1_entry | target_ref=@rcg/input_analysis/overview
