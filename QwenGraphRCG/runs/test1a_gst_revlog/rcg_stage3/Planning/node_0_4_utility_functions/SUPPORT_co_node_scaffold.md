---
id: gst_revlog_rcg.utility_functions.support.co_node_scaffold
---
# SUPPORT — Co Node Scaffold

Sub-node `utility_functions` (`gst_revlog_rcg.utility_functions`)

## Owned `in_file: true` Symbols (implement ONLY these symbols)

- `MAX_DELTA_CHAIN`

## Co-Node Exclusion List (owned by co-nodes — import/assume from shared header, DO NOT redefine)

- `REVLOG_MAGIC`
- `KIND_SNAPSHOT`
- `KIND_DELTA`
- `NULL_REV`
- `INDEX_ENTRY_STRUCT`
- `RevlogIntegrityError`
- `DeltaOp`
- `RevRecord`
- `compute_node_oid`
- `encode_delta`
- `apply_delta`
- `append_revision`
- `checkout_revision`
- `write_revlog`
- `read_revlog`
- `verify_revlog`
- `branch_diff_lines`

## Dependencies & Liaison Brief

- **Dependencies (`DEPS`):** `none`
- **Contract Brief:** Contains utility functions and constants not directly related to the main operations.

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

### S0 (section_chars=1737, leaf_chars=1736)

# GitSpaceTime Binary Revlog & Line-Block Delta-Chain Snapshot Store (`gst_revlog.py`)

## 1. Purpose, Scope, and Pure-Stdlib Mandate

`gst_revlog.py` implements an immutable, single-file binary revision log (`revlog`) and line-block delta-chain snapshot store for `GitSpaceTime`. Every revision stores either a full `zlib`-compressed base snapshot or a `zlib`-compressed binary delta patch anchored to its `parent_rev` (`base_rev`), bounded by a hard delta-chain depth cap (`MAX_DELTA_CHAIN = 4`) and protected end-to-end by per-record SHA-256 payload digests, Merkle-chained parent-ordered `node_oid` hashes, and a whole-file SHA-256 integrity trailer.

Implementation MUST use **pure Python standard library only**:
`dataclasses`, `difflib`, `hashlib`, `pathlib`, `struct`, `typing`, `zlib` (plus `__future__.annotations`).
No third-party packages (`numpy`, `zstandard`, `lz4`, `msgpack`, `pydantic`, etc.) and no external subprocess calls are permitted.

### Exact Public Export Contract (18 Required Symbols)

1. `REVLOG_MAGIC = b"GSTRVL\x01\x00"`
2. `KIND_SNAPSHOT = 0`
3. `KIND_DELTA = 1`
4. `NULL_REV = -1`
5. `MAX_DELTA_CHAIN = 4`
6. `INDEX_ENTRY_STRUCT = ">iiiiII32s32s"`
7. `class RevlogIntegrityError(ValueError): pass`
8. `@dataclass(frozen=True) class DeltaOp` (`op: int`, `offset: int`, `length: int`, `literal: bytes`)
9. `@dataclass(frozen=True) class RevRecord` (`rev_id: int`, `parent_rev: int`, `second_parent_rev: int`, `base_rev: int`, `kind: int`, `raw_len: int`, `payload_len: int`, `node_oid: bytes`, `payload: bytes`)
10. `compute_node_oid(raw_bytes: bytes, parent_oid: bytes = b"\x00" * 32, second_parent_oid: bytes = b"\x00" * 32) -> bytes`
11. `encode_delta(base_bytes: bytes, target_bytes: bytes) -> bytes`

### S5 (section_chars=1734, leaf_chars=2278)

**Constants:**
- `NULL_REV = -1` — signed `int32` sentinel used when `parent_rev` or `second_parent_rev` has no parent.
- `MAX_DELTA_CHAIN = 4` — maximum consecutive `KIND_DELTA` hops allowed above the nearest `KIND_SNAPSHOT` ancestor.

**Structures:**
- `INDEX_ENTRY_STRUCT = ">iiiiII32s32s"` — 88-byte big-endian fixed index record with fields in exact order:
  `(rev_id: int32, parent_rev: int32, second_parent_rev: int32, base_rev: int32, kind: uint32, payload_len: uint32, node_oid: 32s, payload_sha256: 32s)`.
  Notice `struct.calcsize(">iiiiII32s32s") == 88`.

**Exceptions:**
- `class RevlogIntegrityError(ValueError): pass` — raised on every structural, bounds, cycle, magic, truncation, trailing-byte, `zlib`, `payload_sha256`, `node_oid`, or delta-opcode integrity failure.

**Data Classes:**
- `@dataclass(frozen=True) class DeltaOp`:
  - `op: int` (`0` for `COPY`, `1` for `INSERT`)
  - `offset: int` (byte offset in `base_bytes` for `COPY`; `0` for `INSERT`)
  - `length: int` (byte length copied for `COPY`; `len(literal)` for `INSERT`)
  - `literal: bytes` (`b""` for `COPY`; inserted byte slice for `INSERT`)
- `@dataclass(frozen=True) class RevRecord`:
  - `rev_id: int`
  - `parent_rev: int`
  - `second_parent_rev: int`
  - `base_rev: int`
  - `kind: int`
  - `raw_len: int`
  - `payload_len: int`
  - `node_oid: bytes` (32-byte SHA-256 revision object ID)
  - `payload: bytes` (`zlib`-compressed snapshot or delta bytes)

**Functions:**

- **`compute_node_oid(raw_bytes: bytes, parent_oid: bytes = b"\x00" * 32, second_parent_oid: bytes = b"\x00" * 32) -> bytes`**
  - Computes the 32-byte raw SHA-256 digest:
    ```python
    import hashlib
    def compute_node_oid(raw_bytes: bytes, parent_oid: bytes = b"\x00" * 32, second_parent_oid: bytes = b"\x00" * 32) -> bytes:
        return hashlib.sha256(b"gst-node\x00" + parent_oid + second_parent_oid + raw_bytes).digest()
    ```

- **`encode_delta(base_bytes: bytes, target_bytes: bytes) -> bytes`**
  - Encodes a binary delta from `base_bytes` to `target_bytes` using `difflib.SequenceMatcher` and returns serialized delta operations.

- **`apply_delta(base_bytes: bytes, delta_bytes: bytes) -> bytes`**
  - Applies a binary delta encoded by `encode_delta` to `base_bytes` and returns the resulting bytes.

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
