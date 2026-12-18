---
id: gst_revlog_rcg.public_api.support.co_node_scaffold
---
# SUPPORT — Co Node Scaffold

Sub-node `public_api` (`gst_revlog_rcg.public_api`)

## Owned `in_file: true` Symbols (implement ONLY these symbols)

- `checkout_revision`
- `branch_diff_lines`

## Co-Node Exclusion List (owned by co-nodes — import/assume from shared header, DO NOT redefine)

- `REVLOG_MAGIC`
- `KIND_SNAPSHOT`
- `KIND_DELTA`
- `NULL_REV`
- `MAX_DELTA_CHAIN`
- `INDEX_ENTRY_STRUCT`
- `RevlogIntegrityError`
- `DeltaOp`
- `RevRecord`
- `compute_node_oid`
- `encode_delta`
- `apply_delta`
- `append_revision`
- `write_revlog`
- `read_revlog`
- `verify_revlog`

## Dependencies & Liaison Brief

- **Dependencies (`DEPS`):** `revlog_management`
- **Contract Brief:** Provides public API functions for interacting with revlogs.

### `coder_cluster_liaison` Notes

SUB_NODE: core_data_validation | deps: None | symbols: REVLOG_MAGIC, INDEX_ENTRY_STRUCT, NULL_REV, RevlogIntegrityError | brief: Handles fundamental data structures and validation checks.

SUB_NODE: delta_operations | deps: core_data_validation | symbols: DeltaOp, compute_node_oid, encode_delta, apply_delta | brief: Manages delta encoding and decoding operations.

SUB_NODE: revlog_management | deps: delta_operations | symbols: append_revision, write_revlog, read_revlog, verify_revlog | brief: Manages the creation, reading, and verification of revlogs.

SUB_NODE: public_api | deps: revlog_management | symbols: checkout_revision, branch_diff_lines | brief: Provides public API functions for interacting with revlogs.

SUB_NODE: utility_functions | deps: None | symbols: MAX_DELTA_CHAIN | brief: Contains utility functions and constants not directly related to the main operations.

### `lab_cluster_liaison` QA Notes

10-test deterministic CHECK verification plan

### `output_cluster_liaison` Readiness Notes

Settle Answer Canvas across all LLM-chosen sub_nodes

## Matched `SUPPORT_factoid_leaves.md` Excerpts

### S11 (section_chars=1697, leaf_chars=1953)

**Factoid Specification Unit:**

**Purpose:** To specify the logic for appending a revision to a list of revisions (`append_revision`) and checking out a revision (`checkout_revision`).

**Dependencies:**
- Constants: `REVLOG_MAGIC`, `KIND_SNAPSHOT`, `KIND_DELTA`, `NULL_REV`
- Error Class: `RevlogIntegrityError`
- Helper Functions: `validate_parent`, `validate_second_parent`, `validate_index`, `compute_node_oid`, `is_snapshot`, `is_delta`

**Function: `append_revision(records: List[RevRecord], raw_bytes: bytes, parent_rev: int = NULL_REV, second_parent_rev: int = NULL_REV) -> RevRecord`**

**Logic:**
1. **Validation:**
   - Ensure `second_parent_rev` is either `NULL_REV` or within valid bounds (`0 <= second_parent_rev < len(records)`).
   
2. **OID Calculation:**
   - Compute `parent_oid` based on `parent_rev`.
   - Compute `second_parent_oid` based on `second_parent_rev`.

3. **Node OID Computation:**
   - Calculate `node_oid` using `compute_node_oid`.

4. **Compression:**
   - Compress `raw_bytes` to `snap_zlib`.

5. **Delta Eligibility Determination:**
   - If `parent_rev` is not `NULL_REV`, determine if appending a delta is eligible by walking up the ancestor chain to count delta hops and comparing compressed sizes.

6. **Revision Record Construction:**
   - Create a new `RevRecord` with appropriate fields and append it to `records`.

7. **Return Value:**
   - Return the newly created `RevRecord`.

**Function: `checkout_revision(records: List[RevRecord], rev_id: int) -> bytes`**

**Logic:**
1. **Validation:**
   - Ensure `rev_id` is within valid bounds (`0 <= rev_id < len(records)`).

2. **Checkout Process:**
   - Traverse the revision chain starting from `rev_id` until reaching a `KIND_SNAPSHOT`.
   - Handle both `KIND_SNAPSHOT` and `KIND_DELTA` records appropriately.

3. **Decompression:**
   - Decompress the payload of the final `KIND_SNAPSHOT` record.

4. **Return Value:**
   - Return the decompressed raw bytes.

### S18 (section_chars=1688, leaf_chars=1440)

**Factoid Specification Unit:**

To validate the integrity of a revision log stored at `revlog_path`, perform the following steps:

1. **Read Records**: Load all records from the revision log using `read_revlog(revlog_path)`.
2. **Verify Each Record**:
   - For each record `rec` in the loaded records:
     - Retrieve the revision content by calling `checkout_revision(records, rec.rev_id)`. This function ensures the delta chain is verified, decompression occurs, and the correct `node_oid` is returned.
     - Traverse the `base_rev` chain to ensure it does not exceed `MAX_DELTA_CHAIN` hops. If it does, raise a `RevlogIntegrityError`.
3. **Calculate Statistics**:
   - Count the number of snapshots (`snaps`) and deltas (`deltas`) in the records.
   - Sum up the raw lengths of all records (`sum_raw_len`).
4. **Return Validation Result**:
   - Return a dictionary containing:
     - `ok`: Set to `True` indicating successful validation.
     - `revisions`: Total number of revisions.
     - `snapshots`: Number of snapshot revisions.
     - `deltas`: Number of delta revisions.
     - `raw_bytes`: Total raw byte length of all revisions.
     - `stored_bytes`: Total byte length of the stored revision log.
     - `compression_ratio`: Ratio of raw bytes to stored bytes, rounded to three decimal places.

This process ensures that the revision log is correctly structured and free of integrity issues before further processing or use.
