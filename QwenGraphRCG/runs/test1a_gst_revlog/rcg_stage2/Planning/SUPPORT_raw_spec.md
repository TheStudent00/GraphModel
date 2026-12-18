---
id: gst_revlog_rcg.support.raw_spec
---
# SUPPORT — Raw Spec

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
12. `apply_delta(base_bytes: bytes, delta_bytes: bytes) -> bytes`
13. `append_revision(records: List[RevRecord], raw_bytes: bytes, parent_rev: int = NULL_REV, second_parent_rev: int = NULL_REV) -> RevRecord`
14. `checkout_revision(records: List[RevRecord], rev_id: int) -> bytes`
15. `write_revlog(out_path: Union[Path, str], records: List[RevRecord]) -> Dict[str, Any]`
16. `read_revlog(revlog_path: Union[Path, str]) -> List[RevRecord]`
17. `verify_revlog(revlog_path: Union[Path, str]) -> Dict[str, Any]`
18. `branch_diff_lines(records: List[RevRecord], rev_a: int, rev_b: int) -> Dict[str, Any]`

---

## 2. Historical War-Story & Rejected Storage Prototypes (DO NOT IMPLEMENT)

Before settling on the single-file `GSTRVL\x01\x00` binary format, the `GitSpaceTime` storage team evaluated and **explicitly rejected** three early prototypes during 2024 field trials:

1. **SQLite WAL Blob Store (`gst_sqlite_v0` — REJECTED)**: Storing revisions in SQLite `BLOB` columns with `PRAGMA journal_mode=WAL` produced multi-file `-wal`/`-shm` sidecars that broke atomic single-file snapshot shipping and added `sqlite3` lock contention. Do **NOT** import `sqlite3` or emit sidecar files.
2. **BSON + LZMA Envelope (`gst_bson_lzma` — REJECTED)**: Wrapping revision headers in BSON maps compressed with `lzma` (`xz`) suffered 18x slower random-access checkout on small text revisions and required third-party `bson` codecs. Do **NOT** use `lzma`, `bz2`, JSON headers, or BSON.
3. **Sorted-Parent Symmetric Merge IDs (`gst_symmerge` — REJECTED)**: Sorting `[parent_oid, second_parent_oid]` lexicographically before hashing hid which branch was merged *into* which (`first-parent` vs `second-parent` asymmetry). That idea was abandoned permanently: `compute_node_oid` MUST hash `(parent_oid, second_parent_oid)` in exact positional order!

---

## 3. Binary Format Constants, Dataclasses, and Exceptions

- `REVLOG_MAGIC = b"GSTRVL\x01\x00"` — 8-byte ASCII+version magic prefix (`GSTRVL`, major `1`, minor `0`).
- `KIND_SNAPSHOT = 0` — `uint8`/`uint32` record kind indicating `payload` is `zlib.compress(raw_bytes, 6)` of the full revision content (`base_rev == rev_id`).
- `KIND_DELTA = 1` — `uint8`/`uint32` record kind indicating `payload` is `zlib.compress(encode_delta(parent_bytes, raw_bytes), 6)` anchored to `base_rev == parent_rev`.
- `NULL_REV = -1` — signed `int32` sentinel used when `parent_rev` or `second_parent_rev` has no parent.
- `MAX_DELTA_CHAIN = 4` — maximum consecutive `KIND_DELTA` hops allowed above the nearest `KIND_SNAPSHOT` ancestor.
- `INDEX_ENTRY_STRUCT = ">iiiiII32s32s"` — 88-byte big-endian fixed index record with fields in exact order:
  `(rev_id: int32, parent_rev: int32, second_parent_rev: int32, base_rev: int32, kind: uint32, payload_len: uint32, node_oid: 32s, payload_sha256: 32s)`.
  Notice `struct.calcsize(">iiiiII32s32s") == 88`.
- `class RevlogIntegrityError(ValueError): pass` — raised on every structural, bounds, cycle, magic, truncation, trailing-byte, `zlib`, `payload_sha256`, `node_oid`, or delta-opcode integrity failure.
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

---

## 4. Merkle Node OID & Binary Delta Codec (`compute_node_oid`, `encode_delta`, `apply_delta`)

### `compute_node_oid(raw_bytes: bytes, parent_oid: bytes = b"\x00" * 32, second_parent_oid: bytes = b"\x00" * 32) -> bytes`
- Computes the 32-byte raw SHA-256 digest:
  `hashlib.sha256(b"gst-node\x00" + parent_oid + second_parent_oid + raw_bytes).digest()`
- `parent_oid` and `second_parent_oid` MUST NOT be sorted; swapping `parent_oid` and `second_parent_oid` MUST produce a distinct 32-byte `node_oid`.
- When a parent is `NULL_REV`, its OID is `b"\x00" * 32`.

### `encode_delta(base_bytes: bytes, target_bytes: bytes) -> bytes`
- Uses `difflib.SequenceMatcher(None, base_bytes, target_bytes, autojunk=False).get_matching_blocks()` to decompose `target_bytes` into a complete, non-overlapping sequence of `DeltaOp` instructions in target order:
  - Maintain cursor `t_pos = 0`.
  - For each `(a_idx, b_idx, size)` in `get_matching_blocks()`:
    - If `b_idx > t_pos`: emit `DeltaOp(op=1, offset=0, length=b_idx - t_pos, literal=target_bytes[t_pos:b_idx])` (`INSERT`).
    - If `size > 0`: emit `DeltaOp(op=0, offset=a_idx, length=size, literal=b"")` (`COPY`).
    - Advance `t_pos = b_idx + size`.
- Serialize the delta stream in big-endian binary:
  - 20-byte header: `struct.pack(">QQI", len(base_bytes), len(target_bytes), len(ops))` (`base_len: uint64`, `target_len: uint64`, `op_count: uint32`).
  - Followed immediately by each op in order:
    - If `op.op == 0` (`COPY`): `b"\x00" + struct.pack(">II", op.offset, op.length)` (9 bytes).
    - If `op.op == 1` (`INSERT`): `b"\x01" + struct.pack(">I", len(op.literal)) + op.literal` (5 + `len(literal)` bytes).

### `apply_delta(base_bytes: bytes, delta_bytes: bytes) -> bytes`
- Must validate `len(delta_bytes) >= 20`, else raise `RevlogIntegrityError`.
- Unpack `expected_base_len, expected_target_len, op_count = struct.unpack_from(">QQI", delta_bytes, 0)`, starting `pos = 20`.
- Verify `len(base_bytes) == expected_base_len`, else raise `RevlogIntegrityError`.
- Loop `op_count` times:
  - Ensure `pos < len(delta_bytes)`, read `opcode = delta_bytes[pos]`, `pos += 1`.
  - If `opcode == 0` (`COPY`): ensure `pos + 8 <= len(delta_bytes)`, unpack `offset, length = struct.unpack_from(">II", delta_bytes, pos)`, `pos += 8`. Validate `offset + length <= len(base_bytes)`, else raise `RevlogIntegrityError`. Append `base_bytes[offset : offset + length]`.
  - Else if `opcode == 1` (`INSERT`): ensure `pos + 4 <= len(delta_bytes)`, unpack `(lit_len,) = struct.unpack_from(">I", delta_bytes, pos)`, `pos += 4`. Validate `pos + lit_len <= len(delta_bytes)`, else raise `RevlogIntegrityError`. Append `delta_bytes[pos : pos + lit_len]`, `pos += lit_len`.
  - Else: raise `RevlogIntegrityError` (unknown opcode).
- After executing `op_count` ops, verify `pos == len(delta_bytes)` (zero trailing bytes) AND `len(out) == expected_target_len`, else raise `RevlogIntegrityError`.
- Return the reconstructed `bytes`.

---

## 5. Distractor Appendix: Rejected 2023 Rolling-XOR Wire Spec (DO NOT IMPLEMENT)

An abandoned 2023 draft proposed an XOR-masked variable-length varint delta encoding (`KIND_XOR = 2`, magic `GSTRVL\x00\x09`, CRC32C footers). That draft failed bit-flip fuzzing because variable-length varints lacked explicit `expected_base_len` / `expected_target_len` framing. All implementations MUST use `REVLOG_MAGIC = b"GSTRVL\x01\x00"`, `KIND_SNAPSHOT = 0`, `KIND_DELTA = 1`, fixed 88-byte `INDEX_ENTRY_STRUCT`, and 32-byte SHA-256 footers only.

---

## 6. Revision Log Mutation & Reconstruction (`append_revision`, `checkout_revision`)

### `append_revision(records: List[RevRecord], raw_bytes: bytes, parent_rev: int = NULL_REV, second_parent_rev: int = NULL_REV) -> RevRecord`
- `rev_id = len(records)`.
- Validate `parent_rev`: must equal `NULL_REV` or `0 <= parent_rev < len(records)`, else raise `RevlogIntegrityError`.
- Validate `second_parent_rev`: must equal `NULL_REV` or `0 <= second_parent_rev < len(records)`, else raise `RevlogIntegrityError`.
- Compute `parent_oid = b"\x00" * 32 if parent_rev == NULL_REV else records[parent_rev].node_oid`.
- Compute `second_parent_oid = b"\x00" * 32 if second_parent_rev == NULL_REV else records[second_parent_rev].node_oid`.
- Compute `node_oid = compute_node_oid(raw_bytes, parent_oid, second_parent_oid)`.
- Always compute `snap_zlib = zlib.compress(raw_bytes, 6)`.
- Determine delta eligibility when `parent_rev != NULL_REV`:
  - Walk `base_rev` ancestors starting from `cur = parent_rev` back to the `KIND_SNAPSHOT` root to count how many `KIND_DELTA` hops `parent_rev` already sits above its snapshot (`parent_hops`). Appending a delta on top of `parent_rev` would create `new_hops = parent_hops + 1` consecutive delta hops.
  - Reconstruct `parent_bytes = checkout_revision(records, parent_rev)` and compute `delta_zlib = zlib.compress(encode_delta(parent_bytes, raw_bytes), 6)`.
  - Choose `KIND_DELTA` (`base_rev = parent_rev`, `payload = delta_zlib`) **if and only if** `parent_rev != NULL_REV` AND `new_hops <= MAX_DELTA_CHAIN` AND `len(delta_zlib) < len(snap_zlib)`.
  - Otherwise store `KIND_SNAPSHOT` with `base_rev = rev_id` and `payload = snap_zlib`.
- Construct `RevRecord(rev_id=rev_id, parent_rev=parent_rev, second_parent_rev=second_parent_rev, base_rev=base_rev, kind=kind, raw_len=len(raw_bytes), payload_len=len(payload), node_oid=node_oid, payload=payload)`, append it to `records`, and return it.

### `checkout_revision(records: List[RevRecord], rev_id: int) -> bytes`
- Validate `0 <= rev_id < len(records)`, else raise `RevlogIntegrityError`.
- Walk backwards along `base_rev` from `rev_id` to build the delta chain `[delta_1, ..., delta_k]` ending at a `KIND_SNAPSHOT` record `snap_rec`:
  - Maintain a `visited` set and step limit `<= len(records)`. If `cur_id` is out of bounds (`< 0` or `>= len(records)`), already in `visited` (cycle!), or steps exceed `len(records)`, raise `RevlogIntegrityError`.
  - If `cur.kind == KIND_SNAPSHOT`: verify `cur.base_rev == cur.rev_id` (else raise `RevlogIntegrityError`) and stop walking.
  - Else if `cur.kind == KIND_DELTA`: verify `cur.base_rev != cur.rev_id` and `0 <= cur.base_rev < len(records)` (else raise `RevlogIntegrityError`), push `cur` onto the chain, and continue to `cur.base_rev`.
  - Else: raise `RevlogIntegrityError`.
- Decompress `snap_rec.payload` via `zlib.decompress(...)` (wrapping `zlib.error` into `RevlogIntegrityError`) to obtain `raw`.
- Apply each `KIND_DELTA` record in forward order (`reversed(chain)`): decompress `d_rec.payload` via `zlib.decompress(...)` (catching `zlib.error` -> `RevlogIntegrityError`) and call `raw = apply_delta(raw, delta_bytes)`.
- Verify on the target `rec = records[rev_id]`:
  - `len(raw) == rec.raw_len`
  - `p1_oid = b"\x00" * 32 if rec.parent_rev == NULL_REV else records[rec.parent_rev].node_oid` (validating `rec.parent_rev == NULL_REV` or `0 <= rec.parent_rev < len(records)`)
  - `p2_oid = b"\x00" * 32 if rec.second_parent_rev == NULL_REV else records[rec.second_parent_rev].node_oid` (validating `rec.second_parent_rev == NULL_REV` or `0 <= rec.second_parent_rev < len(records)`)
  - `compute_node_oid(raw, p1_oid, p2_oid) == rec.node_oid`
  - If any check fails, raise `RevlogIntegrityError`.
- Return `raw`.

---

## 7. Binary Persistence & Integrity Verification (`write_revlog`, `read_revlog`, `verify_revlog`)

### `write_revlog(out_path: Union[Path, str], records: List[RevRecord]) -> Dict[str, Any]`
- Build `body` buffer:
  - Header (12 bytes): `REVLOG_MAGIC` (8 bytes) + `struct.pack(">I", len(records))` (4 bytes).
  - Index table (`88 * len(records)` bytes): for each `idx, rec` in `enumerate(records)`:
    - Validate `rec.rev_id == idx`, `len(rec.node_oid) == 32`, `len(rec.payload) == rec.payload_len`, `rec.kind in (KIND_SNAPSHOT, KIND_DELTA)`, else raise `RevlogIntegrityError`.
    - Compute `payload_sha256 = hashlib.sha256(rec.payload).digest()`.
    - Pack with `struct.pack(INDEX_ENTRY_STRUCT, rec.rev_id, rec.parent_rev, rec.second_parent_rev, rec.base_rev, rec.kind, rec.payload_len, rec.node_oid, payload_sha256)`.
  - Data frames in order `0 .. len(records) - 1`:
    - Append `struct.pack(">Q", rec.raw_len) + rec.payload`.
- Compute `footer_sha256 = hashlib.sha256(body).digest()` (32 bytes).
- Write `body + footer_sha256` to `Path(out_path)` (creating parent directories if needed).
- Count `count_snap` (`kind == KIND_SNAPSHOT`) and `count_delta` (`kind == KIND_DELTA`).
- Return `{"revisions": len(records), "snapshots": count_snap, "deltas": count_delta, "head_oid": records[-1].node_oid.hex() if records else ("00" * 32), "revlog_sha256": footer_sha256.hex()}`.

### `read_revlog(revlog_path: Union[Path, str]) -> List[RevRecord]`
- Read all bytes from `Path(revlog_path)`.
- Validate `len(data) >= 44` (`8 + 4 + 32`), else raise `RevlogIntegrityError`.
- Split `body = data[:-32]` and `trailer = data[-32:]`.
- Verify `body[:8] == REVLOG_MAGIC`, else raise `RevlogIntegrityError`.
- Verify `hashlib.sha256(body).digest() == trailer`, else raise `RevlogIntegrityError`.
- Unpack `(rev_count,) = struct.unpack_from(">I", body, 8)`.
- `cursor = 12`, `entry_size = struct.calcsize(INDEX_ENTRY_STRUCT)` (`88`).
- Verify `cursor + rev_count * entry_size <= len(body)`, else raise `RevlogIntegrityError`.
- Read `rev_count` index entries; for each `idx` verify `rev_id == idx` and `kind in (KIND_SNAPSHOT, KIND_DELTA)`, else raise `RevlogIntegrityError`.
- Then for each index entry in order, read the data frame:
  - Ensure `cursor + 8 <= len(body)`, unpack `(raw_len,) = struct.unpack_from(">Q", body, cursor)`, `cursor += 8`.
  - Ensure `cursor + payload_len <= len(body)`, slice `payload = body[cursor : cursor + payload_len]`, `cursor += payload_len`.
  - Verify `hashlib.sha256(payload).digest() == payload_sha256`, else raise `RevlogIntegrityError`.
- Verify `cursor == len(body)` (no trailing or unparsed bytes), else raise `RevlogIntegrityError`.
- Return `List[RevRecord]`.

### `verify_revlog(revlog_path: Union[Path, str]) -> Dict[str, Any]`
- Read `records = read_revlog(revlog_path)` and `file_byte_len = Path(revlog_path).stat().st_size`.
- For every `rec` in `records`:
  - Call `checkout_revision(records, rec.rev_id)` (verifies delta chain, decompression, `raw_len`, and `node_oid`).
  - Also walk `base_rev` chain depth and verify consecutive `KIND_DELTA` hops `<= MAX_DELTA_CHAIN` (else raise `RevlogIntegrityError`).
- Compute `snaps`, `deltas`, `sum_raw_len = sum(r.raw_len for r in records)`.
- Return `{"ok": True, "revisions": len(records), "snapshots": snaps, "deltas": deltas, "raw_bytes": sum_raw_len, "stored_bytes": file_byte_len, "compression_ratio": round(sum_raw_len / max(1, file_byte_len), 3)}`.

---

## 8. Branch Line Diffing (`branch_diff_lines`)

### `branch_diff_lines(records: List[RevRecord], rev_a: int, rev_b: int) -> Dict[str, Any]`
- Check out `bytes_a = checkout_revision(records, rev_a)` and `bytes_b = checkout_revision(records, rev_b)`.
- Decode both with `.decode("utf-8", errors="replace").splitlines()` into `lines_a` and `lines_b`.
- Compute `added_lines = 0` and `removed_lines = 0` using `difflib.SequenceMatcher(None, lines_a, lines_b, autojunk=False).get_opcodes()`:
  - `"insert"`: `added_lines += (j2 - j1)`
  - `"delete"`: `removed_lines += (i2 - i1)`
  - `"replace"`: `added_lines += (j2 - j1)` and `removed_lines += (i2 - i1)`
- Compute `unified_diff = list(difflib.unified_diff(lines_a, lines_b, fromfile=f"rev:{rev_a}", tofile=f"rev:{rev_b}", lineterm=""))`.
- Return:
  `{"rev_a": rev_a, "rev_b": rev_b, "oid_a": records[rev_a].node_oid.hex(), "oid_b": records[rev_b].node_oid.hex(), "added_lines": added_lines, "removed_lines": removed_lines, "unified_diff": unified_diff}`.
