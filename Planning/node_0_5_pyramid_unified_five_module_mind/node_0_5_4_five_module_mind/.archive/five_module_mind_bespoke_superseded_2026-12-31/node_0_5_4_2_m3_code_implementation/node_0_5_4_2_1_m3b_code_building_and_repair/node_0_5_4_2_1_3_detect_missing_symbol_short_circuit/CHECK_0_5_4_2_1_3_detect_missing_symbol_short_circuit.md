---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.detect_missing_symbol_short_circuit.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.detect_missing_symbol_short_circuit

1. Verify `NameError` for a missing stdlib import (e.g., `re` or `deque`) or unambiguous typo against `known_symbols` is resolved deterministically with `ast.parse`-valid `patched_code`.
2. Verify `AssertionError` behavioral failures, syntax errors, and ambiguous multi-candidate symbol mismatches return `None` so full 3D Repair Report runs.
3. Verify zero LLM or `mix_batch` calls occur inside `detect_missing_symbol_short_circuit`.
