---
id: gst_revlog_rcg.support.check_pass_4
---
# SUPPORT Stage 4 CHECK Pass 4

- round: 4
- score: 9/10
- all_passed: False
- attributed_failing_sub_nodes: revlog_management
- repaired_sub_nodes_after_pass: revlog_management

## Test Results

- PASS test_constants_and_dataclasses
- PASS test_node_oid_parent_order
- PASS test_delta_encode_apply_roundtrip
- PASS test_delta_corrupt_rejection
- PASS test_append_checkout_delta_chain_cap
- PASS test_write_read_revlog_roundtrip
- PASS test_revlog_integrity_corruption
- PASS test_cycle_detection_on_checkout
- FAIL test_verify_revlog_metrics [owner=revlog_management, sym=verify_revlog]: AssertionError: 
- PASS test_branch_merge_and_diff_lines
