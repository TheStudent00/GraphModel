---
id: gst_revlog_rcg.delta_operations.support.co_node_scaffold
---
# SUPPORT — Co Node Scaffold

Sub-node `delta_operations` (`gst_revlog_rcg.delta_operations`)

## Owned `in_file: true` Symbols (implement ONLY these symbols)

- `DeltaOp`
- `compute_node_oid`
- `encode_delta`
- `apply_delta`
- `KIND_DELTA`

## Co-Node Exclusion List (owned by co-nodes — import/assume from shared header, DO NOT redefine)

- `REVLOG_MAGIC`
- `KIND_SNAPSHOT`
- `NULL_REV`
- `MAX_DELTA_CHAIN`
- `INDEX_ENTRY_STRUCT`
- `RevlogIntegrityError`
- `RevRecord`
- `append_revision`
- `checkout_revision`
- `write_revlog`
- `read_revlog`
- `verify_revlog`
- `branch_diff_lines`

## Dependencies & Liaison Brief

- **Dependencies (`DEPS`):** `core_data_validation`
- **Contract Brief:** Manages delta encoding and decoding operations.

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

### S2 (section_chars=1469, leaf_chars=700)

### Function: `apply_delta(base_bytes: bytes, delta_bytes: bytes) -> bytes`

Applies a delta-encoded revision to a base revision.

#### Parameters:
- `base_bytes`: The original base revision as bytes.
- `delta_bytes`: The delta-encoded changes as bytes.

#### Returns:
- The resulting revision after applying the delta as bytes.

#### Implementation Notes:
- This function decodes the delta operations and applies them to the base bytes to produce the final revision.
- It uses the `DeltaOp` data class to parse the delta operations.
- The `apply_delta` function ensures that the delta operations are correctly applied to the base bytes, handling insertions, deletions, and substitutions efficiently.

### S3 (section_chars=1462, leaf_chars=1009)

### STORED_LOCAL_UP Factoid Specification

**REJECTED Storage Methods:**
- **SQLite WAL Blob Store (`gst_sqlite_v0`):** Rejected due to multi-file sidecars breaking atomic single-file snapshot shipping and adding `sqlite3` lock contention.
- **BSON + LZMA Envelope (`gst_bson_lzma`):** Rejected due to 18x slower random-access checkout on small text revisions and requiring third-party `bson` codecs.
- **Sorted-Parent Symmetric Merge IDs (`gst_symmerge`):** Rejected as sorting `[parent_oid, second_parent_oid]` lexicographically hid merge direction.

**Global Context:**
- `REVLOG_MAGIC = b"GSTRVL\x01\x00"` — 8-byte ASCII+version magic prefix (`GSTRVL`, major `1`, minor `0`).
- `KIND_SNAPSHOT = 0` — `uint8`/`uint32` record kind indicating `payload` is `zlib.compress(raw_bytes, 6)` of the full revision content (`base_rev == rev_id`).
- `KIND_DELTA = 1` — `uint8`/`uint32` record kind indicating `payload` is `zlib.compress(encode_delta(parent_bytes, raw_bytes), 6)` anchored to `base_rev == parent_rev`.

### S4 (section_chars=1768, leaf_chars=356)

### Sorted-Parent Symmetric Merge IDs (`gst_symmerge` — REJECTED)

Sorting `[parent_oid, second_parent_oid]` lexicographically before hashing hid which branch was merged *into* which (`first-parent` vs `second-parent` asymmetry). That idea was abandoned permanently: `compute_node_oid` MUST hash `(parent_oid, second_parent_oid)` in exact positional order!
