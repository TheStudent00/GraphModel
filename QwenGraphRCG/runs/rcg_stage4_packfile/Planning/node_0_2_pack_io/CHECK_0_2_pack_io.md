---
id: rcg_stage1_packfile.pack_io.check
---
# CHECK 0_2 — pack_io

- [x] All 2 owned `in_file: true` symbols (`write_pack`, `read_pack`) are implemented.
- [x] Zero co-node excluded symbols are redefined inside this slice.
- [x] `CORE` frontmatter, `## sub_nodes` projection, and links pass `plan.sh check --strict`.

## Stage 4 sub_node Audit

- status: settled
- attributed_tests: test_write_read_roundtrip, test_dedup_and_zlib_threshold, test_canonical_manifest_determinism, test_path_validation, test_integrity_errors
- repaired_in_stage4: True
- repair_rounds: [1, 2]
