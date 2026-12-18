---
id: rcg_stage1_packfile.gear_cdc.check
---
# CHECK 0_1 — gear_cdc

- [x] All 7 owned `in_file: true` symbols (`ChunkEntry`, `ManifestEntry`, `gear_table`, `mask_for_average`, `iter_fixed`, `iter_content_defined`, `iter_cdc`) are implemented.
- [x] Zero co-node excluded symbols are redefined inside this slice.
- [x] `CORE` frontmatter, `## sub_nodes` projection, and links pass `plan.sh check --strict`.

## Stage 4 sub_node Audit

- status: settled
- attributed_tests: test_gear_table_and_mask, test_fixed_and_cdc_reassembly
- repaired_in_stage4: True
- repair_rounds: [1]
