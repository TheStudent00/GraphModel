---
id: rcg_stage1_packfile.constants_and_types.check
---
# CHECK 0_0 — constants_and_types

- [x] All 9 owned `in_file: true` symbols (`GLOBAL_ENDIAN_AND_MAGIC`, `MASK64`, `GEAR_SEED`, `MIN_CHUNK`, `AVG_CHUNK`, `MAX_CHUNK`, `READ_BLOCK`, `FLAG_RAW`, `FLAG_ZLIB`) are implemented.
- [x] Zero co-node excluded symbols are redefined inside this slice.
- [x] `CORE` frontmatter, `## sub_nodes` projection, and links pass `plan.sh check --strict`.

## Stage 4 sub_node Audit

- status: settled
- attributed_tests: test_constants_and_dataclasses
- repaired_in_stage4: False
- repair_rounds: []
