---
id: gst_revlog_rcg.support.answer_canvas
---
# SUPPORT — Answer Canvas

## Required Symbol Contract (`ANSWER_CANVAS`)

```text
REQUIRED_CANVAS_SYMBOLS: REVLOG_MAGIC, KIND_SNAPSHOT, KIND_DELTA, NULL_REV, MAX_DELTA_CHAIN, INDEX_ENTRY_STRUCT, RevlogIntegrityError, DeltaOp, RevRecord, compute_node_oid, encode_delta, apply_delta, append_revision, checkout_revision, write_revlog, read_revlog, verify_revlog, branch_diff_lines
```

### Extracted Symbols (50)

- `GitSpaceTime`
- `parent_rev`
- `base_rev`
- `node_oid`
- `gst_sqlite_v0`
- `BLOB`
- `gst_bson_lzma`
- `gst_symmerge`
- `compute_node_oid`
- `GSTRVL`
- `second_parent_rev`
- `KIND_DELTA`
- `KIND_SNAPSHOT`
- `payload_sha256`
- `COPY`
- `INSERT`
- `base_bytes`
- `encode_delta`
- `apply_delta`
- `parent_oid`
- `second_parent_oid`
- `NULL_REV`
- `target_bytes`
- `DeltaOp`
- `get_matching_blocks`
- `RevlogIntegrityError`
- `op_count`
- `expected_base_len`
- `expected_target_len`
- `INDEX_ENTRY_STRUCT`
- `append_revision`
- `checkout_revision`
- `parent_hops`
- `rev_id`
- `snap_rec`
- `cur_id`
- `write_revlog`
- `read_revlog`
- `verify_revlog`
- `REVLOG_MAGIC`
- `Path`
- `count_snap`
- `count_delta`
- `rev_count`
- `raw_len`
- `branch_diff_lines`
- `lines_a`
- `lines_b`
- `SNAPSHOT`
- `DELTA`

## `input_module` `[INTSUM]` Summary

**System-Wide Requirements:**
- Ensure data integrity through checksums and validation.
- Implement robust error handling for invalid inputs and states.
- Data integrity via SHA-256 hashes.
- Consistent binary formats for index entries and revlog files.

**Shared Constants/Formats:**
- `NULL_REV`: Constant representing a null revision ID (`b"\x00" * 32`).

**Public APIs:**
- `checkout_revision`: Validates, walks back, decompresses, and returns raw bytes.
- `branch_diff_lines`: Computes differences between two revisions in a revlog.

**Cross-Cutting Invariants:**
- Opcode Validation: Ensure only known opcodes (0 and 1) are used in delta operations.
- Length Assertions: Validate lengths of input and output buffers to prevent buffer overflows and underflows.
- Record kinds (`SNAPSHOT`, `DELTA`) must be correctly handled.
- Base revisions must reference valid records.
- Payload lengths and node OIDs must match computed values.
- Index entry structure fixed binary format.
- Footer verification appends SHA-256 hash.
- Checkout and base revision resolution during verification.
