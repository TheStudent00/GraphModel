---
id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.LeafWitness.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.LeafWitness

1. Verify `LeafWitness` exposes all 11 fields (`fn_name`, `param_names`, `args`, `kwargs`, `expected`, `expected_exc`, `exc_tag`, `observed`, `observed_exc`, `passed`, `origin`) and methods `is_exception_witness`, `bound_inputs`, `to_witness_dict`, `to_shared_board_row`, and `to_abundant_verifier_row`.
2. Verify `encode_exception_sentinel` / `decode_exception_sentinel` round-trip `__RCG_RAISE__:<ExcName>[:<tag>]`, and `_strict_values_equal` separates `True` from `1`, `False` from `0`, `tuple` from `list`, and matches floats within `1e-6` plus `NaN`/`Inf`.
3. Verify `_encode_typed_json` / `_decode_typed_json` preserve `bool`, `int`, `float`, `NaN`/`Inf`, `tuple`, and non-string-keyed `dict` losslessly with `m4_llm_calls == 0`.
