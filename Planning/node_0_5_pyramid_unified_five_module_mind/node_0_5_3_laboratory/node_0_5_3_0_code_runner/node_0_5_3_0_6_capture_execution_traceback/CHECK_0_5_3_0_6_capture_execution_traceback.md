---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.capture_execution_traceback.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.capture_execution_traceback

1. Verify `capture_execution_traceback` parses `GENERAL_LAB_JSON:` payloads, `File "...", line N, in <fn>` frames, and `-> in <fn> line N` frames into ordered unique non-test offending symbols.
2. Verify `timed_out=True` yields `TimeoutExpired` and missing `GENERAL_LAB_JSON:` yields `RunnerError` with bounded trace and `0` LLM calls.
