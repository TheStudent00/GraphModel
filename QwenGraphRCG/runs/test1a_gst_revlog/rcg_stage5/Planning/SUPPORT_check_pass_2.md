---
id: gst_revlog_rcg.support.check_pass_2
---
# SUPPORT Stage 4 CHECK Pass 2

- round: 2
- score: 4/10
- all_passed: False
- attributed_failing_sub_nodes: public_api, revlog_management
- repaired_sub_nodes_after_pass: public_api, revlog_management

## Test Results

- PASS test_constants_and_dataclasses
- PASS test_node_oid_parent_order
- PASS test_delta_encode_apply_roundtrip
- PASS test_delta_corrupt_rejection
- FAIL test_append_checkout_delta_chain_cap [owner=revlog_management, sym=append_revision]: RevlogIntegrityError: Invalid parent_rev
- FAIL test_write_read_revlog_roundtrip [owner=revlog_management, sym=append_revision]: RevlogIntegrityError: Invalid parent_rev
- FAIL test_revlog_integrity_corruption [owner=revlog_management, sym=append_revision]: RevlogIntegrityError: Invalid parent_rev
- FAIL test_cycle_detection_on_checkout [owner=revlog_management, sym=append_revision]: IndexError: list index out of range
- FAIL test_verify_revlog_metrics [owner=revlog_management, sym=append_revision]: RevlogIntegrityError: Invalid parent_rev
- FAIL test_branch_merge_and_diff_lines [owner=revlog_management, sym=append_revision]: RevlogIntegrityError: Invalid parent_rev
