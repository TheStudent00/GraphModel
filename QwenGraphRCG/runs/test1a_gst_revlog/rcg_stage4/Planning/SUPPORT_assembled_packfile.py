# Shared Interface Header
from __future__ import annotations

from dataclasses import dataclass
import difflib
import hashlib
from pathlib import Path
import struct
from typing import Any, Dict, List, Optional, Tuple, Union
import zlib
import dataclasses
import pathlib
import typing

# === FROZEN CO-NODE INTERFACE SIGNATURES ===

# REVLOG_MAGIC = b"GSTRVL\x01\x00"
# KIND_SNAPSHOT = 0
# KIND_DELTA = 1
# NULL_REV = -1
# MAX_DELTA_CHAIN = 4
# INDEX_ENTRY_STRUCT = ">iiiiII32s32s"
# class RevlogIntegrityError(ValueError): pass
# @dataclass(frozen=True) class DeltaOp: ...
# @dataclass(frozen=True) class RevRecord: ...
# compute_node_oid(raw_bytes: bytes, parent_oid: bytes = b"\x00" * 32, second_parent_oid: bytes = b"\x00" * 32) -> bytes
# encode_delta(base_bytes: bytes, target_bytes: bytes) -> bytes
# apply_delta(base_bytes: bytes, delta_bytes: bytes) -> bytes
# append_revision(records: List[RevRecord], raw_bytes: bytes, parent_rev: int = NULL_REV, second_parent_rev: int = NULL_REV) -> RevRecord
# checkout_revision(records: List[RevRecord], rev_id: int) -> bytes
# write_revlog(out_path: Union[Path, str], records: List[RevRecord]) -> Dict[str, Any]
# read_revlog(revlog_path: Union[Path, str]) -> List[RevRecord]
# verify_revlog(revlog_path: Union[Path, str]) -> Dict[str, Any]
# branch_diff_lines(records: List[RevRecord], rev_a: int, rev_b: int) -> Dict[str, Any]


# --- sub_node: core_data_validation ---
REVLOG_MAGIC = b"GSTRVL\x01\x00"
INDEX_ENTRY_STRUCT = ">iiiiII32s32s"
NULL_REV = -1
class RevlogIntegrityError(ValueError): pass
KIND_SNAPSHOT = 0


# --- sub_node: delta_operations ---
# Define DeltaOp dataclass
@dataclass(frozen=True)
class DeltaOp:
    op: int
    offset: int
    length: int
    literal: bytes

# Compute the node OID based on raw bytes and parent OIDs
def compute_node_oid(raw_bytes: bytes, parent_oid: bytes = b"\x00" * 32, second_parent_oid: bytes = b"\x00" * 32) -> bytes:
    return hashlib.sha256(b"gst-node\x00" + parent_oid + second_parent_oid + raw_bytes).digest()

# Encode a delta between base_bytes and target_bytes
def encode_delta(base_bytes: bytes, target_bytes: bytes) -> bytes:
    matcher = difflib.SequenceMatcher(None, base_bytes, target_bytes, autojunk=False)
    ops = []
    t_pos = 0
    for a_idx, b_idx, size in matcher.get_matching_blocks():
        if b_idx > t_pos:
            ops.append(DeltaOp(op=1, offset=0, length=b_idx - t_pos, literal=target_bytes[t_pos:b_idx]))
        if size > 0:
            ops.append(DeltaOp(op=0, offset=a_idx, length=size, literal=b""))
        t_pos = b_idx + size
    header = struct.pack(">QQI", len(base_bytes), len(target_bytes), len(ops))
    return header + b"".join(struct.pack(">BII", op.op, op.offset, op.length) if op.op == 0 else struct.pack(">BI", op.op, len(op.literal)) + op.literal for op in ops)

# Apply a delta to a base_bytes to reconstruct target_bytes
def apply_delta(base_bytes: bytes, delta_bytes: bytes) -> bytes:
    if len(delta_bytes) < 20:
        raise RevlogIntegrityError("Invalid delta_bytes length")
    expected_base_len, expected_target_len, op_count = struct.unpack_from(">QQI", delta_bytes, 0)
    if len(base_bytes) != expected_base_len:
        raise RevlogIntegrityError("Base length mismatch")
    pos = 20
    out = bytearray()
    for _ in range(op_count):
        if pos >= len(delta_bytes):
            raise RevlogIntegrityError("Unexpected end of delta_bytes")
        opcode = delta_bytes[pos]
        pos += 1
        if opcode == 0:
            if pos + 8 > len(delta_bytes):
                raise RevlogIntegrityError("Unexpected end of delta_bytes")
            offset, length = struct.unpack_from(">II", delta_bytes, pos)
            pos += 8
            if offset + length > len(base_bytes):
                raise RevlogIntegrityError("Offset and length out of bounds")
            out.extend(base_bytes[offset:offset + length])
        elif opcode == 1:
            if pos + 4 > len(delta_bytes):
                raise RevlogIntegrityError("Unexpected end of delta_bytes")
            lit_len, = struct.unpack_from(">I", delta_bytes, pos)
            pos += 4
            if pos + lit_len > len(delta_bytes):
                raise RevlogIntegrityError("Literal length out of bounds")
            out.extend(delta_bytes[pos:pos + lit_len])
            pos += lit_len
        else:
            raise RevlogIntegrityError("Unknown opcode")
    if pos != len(delta_bytes):
        raise RevlogIntegrityError("Trailing bytes in delta_bytes")
    if len(out) != expected_target_len:
        raise RevlogIntegrityError("Target length mismatch")
    return bytes(out)

# Define KIND_DELTA constant
KIND_DELTA = 1


# --- sub_node: revlog_management ---
from typing import List

@dataclass(frozen=True)
class RevRecord:
    rev_id: int
    parent_rev: int
    second_parent_rev: int
    base_rev: int
    kind: int
    raw_len: int
    payload_len: int
    node_oid: bytes
    payload: bytes

def append_revision(records: List[RevRecord], raw_bytes: bytes, parent_rev: int = NULL_REV, second_parent_rev: int = NULL_REV) -> RevRecord:
    rev_id = len(records)
    if parent_rev != NULL_REV and not (0 <= parent_rev < len(records)):
        raise RevlogIntegrityError("Invalid parent_rev")
    if second_parent_rev != NULL_REV and not (0 <= second_parent_rev < len(records)):
        raise RevlogIntegrityError("Invalid second_parent_rev")
    parent_oid = b"\x00" * 32 if parent_rev == NULL_REV else records[parent_rev].node_oid
    second_parent_oid = b"\x00" * 32 if second_parent_rev == NULL_REV else records[second_parent_rev].node_oid
    node_oid = compute_node_oid(raw_bytes, parent_oid, second_parent_oid)
    snap_zlib = zlib.compress(raw_bytes, 6)
    if parent_rev != NULL_REV:
        cur = parent_rev
        parent_hops = 0
        while cur != NULL_REV and records[cur].kind != KIND_SNAPSHOT:
            if records[cur].kind == KIND_DELTA:
                parent_hops += 1
            cur = records[cur].parent_rev
        new_hops = parent_hops + 1
        parent_bytes = checkout_revision(records, parent_rev)
        delta_zlib = zlib.compress(encode_delta(parent_bytes, raw_bytes), 6)
        if new_hops <= MAX_DELTA_CHAIN and len(delta_zlib) < len(snap_zlib):
            records.append(RevRecord(rev_id, parent_rev, second_parent_rev, parent_rev, KIND_DELTA, len(raw_bytes), len(delta_zlib), node_oid, delta_zlib))
            return records[-1]
    records.append(RevRecord(rev_id, parent_rev, second_parent_rev, rev_id, KIND_SNAPSHOT, len(raw_bytes), len(snap_zlib), node_oid, snap_zlib))
    return records[-1]

def write_revlog(out_path: Union[Path, str], records: List[RevRecord]) -> Dict[str, Any]:
    body = b""
    body += REVLOG_MAGIC + struct.pack(">I", len(records))
    for idx, rec in enumerate(records):
        if rec.rev_id != idx or len(rec.node_oid) != 32 or len(rec.payload) != rec.payload_len or rec.kind not in (KIND_SNAPSHOT, KIND_DELTA):
            raise RevlogIntegrityError("Invalid record")
        payload_sha256 = hashlib.sha256(rec.payload).digest()
        body += struct.pack(INDEX_ENTRY_STRUCT, rec.rev_id, rec.parent_rev, rec.second_parent_rev, rec.base_rev, rec.kind, rec.payload_len, rec.node_oid, payload_sha256)
        body += struct.pack(">Q", rec.raw_len) + rec.payload
    footer_sha256 = hashlib.sha256(body).digest()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_bytes(body + footer_sha256)
    count_snap = sum(1 for rec in records if rec.kind == KIND_SNAPSHOT)
    count_delta = sum(1 for rec in records if rec.kind == KIND_DELTA)
    return {"revisions": len(records), "snapshots": count_snap, "deltas": count_delta, "head_oid": records[-1].node_oid.hex() if records else ("00" * 32), "revlog_sha256": footer_sha256.hex()}

def read_revlog(revlog_path: Union[Path, str]) -> List[RevRecord]:
    data = Path(revlog_path).read_bytes()
    if len(data) < 44:
        raise RevlogIntegrityError("Invalid revlog file")
    body = data[:-32]
    trailer = data[-32:]
    if body[:8] != REVLOG_MAGIC:
        raise RevlogIntegrityError("Invalid revlog magic")
    if hashlib.sha256(body).digest() != trailer:
        raise RevlogIntegrityError("Invalid revlog checksum")
    rev_count, = struct.unpack_from(">I", body, 8)
    cursor = 12
    entry_size = struct.calcsize(INDEX_ENTRY_STRUCT)
    if cursor + rev_count * entry_size > len(body):
        raise RevlogIntegrityError("Invalid revlog index")
    records = []
    for _ in range(rev_count):
        idx, parent_rev, second_parent_rev, base_rev, kind, payload_len, node_oid, payload_sha256 = struct.unpack_from(INDEX_ENTRY_STRUCT, body, cursor)
        cursor += entry_size
        if cursor + 8 > len(body):
            raise RevlogIntegrityError("Invalid revlog payload length")
        raw_len, = struct.unpack_from(">Q", body, cursor)
        cursor += 8
        if cursor + payload_len > len(body):
            raise RevlogIntegrityError("Invalid revlog payload")
        payload = body[cursor : cursor + payload_len]
        cursor += payload_len
        if hashlib.sha256(payload).digest() != payload_sha256:
            raise RevlogIntegrityError("Invalid revlog payload checksum")
        records.append(RevRecord(idx, parent_rev, second_parent_rev, base_rev, kind, raw_len, payload_len, node_oid, payload))
    if cursor != len(body):
        raise RevlogIntegrityError("Invalid revlog trailing bytes")
    return records

def verify_revlog(revlog_path: Union[Path, str]) -> Dict[str, Any]:
    records = read_revlog(revlog_path)
    file_byte_len = Path(revlog_path).stat().st_size
    snaps, deltas, sum_raw_len = 0, 0, 0

    for rec in records:
        checkout_revision(records, rec.rev_id)
        sum_raw_len += rec.raw_len

        if rec.kind == KIND_SNAPSHOT:
            snaps += 1
        elif rec.kind == KIND_DELTA:
            deltas += 1

            base_rev = rec.base_rev
            hops = 0
            while base_rev != NULL_REV and records[base_rev].kind == KIND_DELTA and hops < MAX_DELTA_CHAIN:
                base_rev = records[base_rev].base_rev
                hops += 1

            if hops >= MAX_DELTA_CHAIN:
                raise RevlogIntegrityError("Delta chain exceeds maximum allowed length")

    return {
        "ok": True,
        "revisions": len(records),
        "snapshots": snaps,
        "deltas": deltas,
        "raw_bytes": sum_raw_len,
        "stored_bytes": file_byte_len,
        "compression_ratio": round(sum_raw_len / max(1, file_byte_len), 3)
    }


# --- sub_node: public_api ---
def checkout_revision(records: List[RevRecord], rev_id: int) -> bytes:
    if not (0 <= rev_id < len(records)):
        raise RevlogIntegrityError("Invalid revision ID")

    visited = set()
    chain = []

    def walk(cur_id: int):
        if cur_id in visited or cur_id < 0 or cur_id >= len(records):
            raise RevlogIntegrityError("Invalid revision chain")
        visited.add(cur_id)
        cur = records[cur_id]
        if cur.kind == KIND_SNAPSHOT:
            if cur.base_rev != cur.rev_id:
                raise RevlogIntegrityError("Snapshot base revision mismatch")
            chain.append(cur)
            return
        elif cur.kind == KIND_DELTA:
            if cur.base_rev == cur.rev_id or cur.base_rev < 0 or cur.base_rev >= len(records):
                raise RevlogIntegrityError("Delta base revision invalid")
            chain.append(cur)
            walk(cur.base_rev)
        else:
            raise RevlogIntegrityError("Unknown revision type")

    walk(rev_id)

    snap_rec = chain[-1]
    try:
        raw = zlib.decompress(snap_rec.payload)
    except zlib.error as e:
        raise RevlogIntegrityError(f"Decompression error: {e}")

    for d_rec in reversed(chain[:-1]):
        try:
            delta_bytes = zlib.decompress(d_rec.payload)
        except zlib.error as e:
            raise RevlogIntegrityError(f"Decompression error: {e}")
        raw = apply_delta(raw, delta_bytes)

    rec = records[rev_id]
    if len(raw) != rec.raw_len:
        raise RevlogIntegrityError("Raw length mismatch")
    p1_oid = b"\x00" * 32 if rec.parent_rev == NULL_REV else records[rec.parent_rev].node_oid
    p2_oid = b"\x00" * 32 if rec.second_parent_rev == NULL_REV else records[rec.second_parent_rev].node_oid
    if compute_node_oid(raw, p1_oid, p2_oid) != rec.node_oid:
        raise RevlogIntegrityError("Node OID mismatch")

    return raw


def branch_diff_lines(records: List[RevRecord], rev_a: int, rev_b: int) -> Dict[str, Any]:
    bytes_a = checkout_revision(records, rev_a).decode("utf-8", errors="replace").splitlines()
    bytes_b = checkout_revision(records, rev_b).decode("utf-8", errors="replace").splitlines()

    matcher = difflib.SequenceMatcher(None, bytes_a, bytes_b, autojunk=False)
    opcodes = matcher.get_opcodes()
    added_lines = 0
    removed_lines = 0

    for opcode in opcodes:
        tag, i1, i2, j1, j2 = opcode
        if tag == 'insert':
            added_lines += (j2 - j1)
        elif tag == 'delete':
            removed_lines += (i2 - i1)
        elif tag == 'replace':
            added_lines += (j2 - j1)
            removed_lines += (i2 - i1)

    unified_diff = list(difflib.unified_diff(bytes_a, bytes_b, fromfile=f"rev:{rev_a}", tofile=f"rev:{rev_b}", lineterm=""))

    return {
        "rev_a": rev_a,
        "rev_b": rev_b,
        "oid_a": records[rev_a].node_oid.hex(),
        "oid_b": records[rev_b].node_oid.hex(),
        "added_lines": added_lines,
        "removed_lines": removed_lines,
        "unified_diff": unified_diff
    }


# --- sub_node: utility_functions ---
MAX_DELTA_CHAIN = 4
