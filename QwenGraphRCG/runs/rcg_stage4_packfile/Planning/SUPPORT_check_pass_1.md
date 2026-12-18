---
id: rcg_stage1_packfile.support.check_pass_1
---
# SUPPORT Stage 4 CHECK Pass 1

- round: 1
- score: 2/10
- all_passed: False
- attributed_failing_sub_nodes: gear_cdc, pack_io
- repaired_sub_nodes_after_pass: gear_cdc, pack_io

## Test Results

- PASS test_constants_and_dataclasses
- PASS test_gear_table_and_mask
- FAIL test_fixed_and_cdc_reassembly [owner=gear_cdc]: AssertionError: offset mismatch 140000 != 5764
- FAIL test_write_read_roundtrip [owner=pack_io]: NameError: name '_validate_rel_path' is not defined
- FAIL test_dedup_and_zlib_threshold [owner=pack_io]: NameError: name '_validate_rel_path' is not defined
- FAIL test_canonical_manifest_determinism [owner=pack_io]: NameError: name '_validate_rel_path' is not defined
- FAIL test_path_validation [owner=pack_io]: NameError: name '_validate_rel_path' is not defined
- FAIL test_integrity_errors [owner=pack_io]: NameError: name '_validate_rel_path' is not defined
- FAIL test_verify_pack [owner=pack_io]: NameError: name '_validate_rel_path' is not defined
- FAIL test_diff_packs [owner=pack_io]: NameError: name '_validate_rel_path' is not defined

## Lab Feedback

```text
[FEEDBACK] 
- gear_cdc: Fix the offset mismatch in the `test_fixed_and_cdc_reassembly` test.
- pack_io: Define the `_validate_rel_path` variable or ensure it is imported correctly in all affected test files.
```
