---
id: gst_revlog_rcg.core_data_validation.check
---
# CHECK 0_0 — core_data_validation

- [x] All 5 owned `in_file: true` symbols (`REVLOG_MAGIC`, `INDEX_ENTRY_STRUCT`, `NULL_REV`, `RevlogIntegrityError`, `KIND_SNAPSHOT`) are implemented.
- [x] Zero co-node excluded symbols are redefined inside this slice.
- [x] `CORE` frontmatter, `## sub_nodes` projection, and links pass `plan.sh check --strict`.

## Stage 4 sub_node Audit

- status: settled
- attributed_tests: PASS test_constants_and_dataclasses, PASS test_node_oid_parent_order, PASS test_delta_encode_apply_roundtrip, PASS test_delta_corrupt_rejection, PASS test_append_checkout_delta_chain_cap, PASS test_write_read_revlog_roundtrip, PASS test_revlog_integrity_corruption, PASS test_cycle_detection_on_checkout, PASS test_verify_revlog_metrics, PASS test_branch_merge_and_diff_lines
- repaired_in_stage4: False
- repair_rounds: []
