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

def append_revision(records: List[RevRecord], raw_bytes: bytes, parent_rev: int = -1, second_parent_rev: int = -1) -> RevRecord:
    rev_id = len(records)
    if parent_rev != -1 and not (0 <= parent_rev < len(records)):
        raise ValueError("Invalid parent_rev")
    if second_parent_rev != -1 and not (0 <= second_parent_rev < len(records)):
        raise ValueError("Invalid second_parent_rev")
    parent_oid = b"\x00" * 32 if parent_rev == -1 else records[parent_rev].node_oid
    second_parent_oid = b"\x00" * 32 if second_parent_rev == -1 else records[second_parent_rev].node_oid
    node_oid = hashlib.sha256(raw_bytes + parent_oid + second_parent_oid).digest()
    snap_zlib = zlib.compress(raw_bytes, 6)
    if parent_rev != -1:
        parent_bytes = checkout_revision(records, parent_rev)
        delta_zlib = zlib.compress(encode_delta(parent_bytes, raw_bytes), 6)
        if len(delta_zlib) < len(snap_zlib):
            return RevRecord(rev_id, parent_rev, second_parent_rev, parent_rev, 1, len(raw_bytes), len(delta_zlib), node_oid, delta_zlib)
    return RevRecord(rev_id, parent_rev, second_parent_rev, rev_id, 0, len(raw_bytes), len(snap_zlib), node_oid, snap_zlib)

def write_revlog(out_path: Union[Path, str], records: List[RevRecord]) -> Dict[str, Any]:
    body = b""
    body += b"GSTRVL\x01\x00" + struct.pack(">I", len(records))
    for idx, rec in enumerate(records):
        if rec.rev_id != idx or len(rec.node_oid) != 32 or len(rec.payload) != rec.payload_len or rec.kind not in (0, 1):
            raise ValueError("Invalid record")
        payload_sha256 = hashlib.sha256(rec.payload).digest()
        body += struct.pack(">iiiiII32s32s", rec.rev_id, rec.parent_rev, rec.second_parent_rev, rec.base_rev, rec.kind, rec.payload_len, rec.node_oid, payload_sha256)
        body += struct.pack(">Q", rec.raw_len) + rec.payload
    footer_sha256 = hashlib.sha256(body).digest()
    Path(out_path).write_bytes(body + footer_sha256)
    count_snap = sum(1 for rec in records if rec.kind == 0)
    count_delta = sum(1 for rec in records if rec.kind == 1)
    return {"revisions": len(records), "snapshots": count_snap, "deltas": count_delta, "head_oid": records[-1].node_oid.hex() if records else ("00" * 32), "revlog_sha256": footer_sha256.hex()}

def read_revlog(revlog_path: Union[Path, str]) -> List[RevRecord]:
    data = Path(revlog_path).read_bytes()
    if len(data) < 44:
        raise ValueError("Invalid revlog file")
    body = data[:-32]
    trailer = data[-32:]
    if body[:8] != b"GSTRVL\x01\x00":
        raise ValueError("Invalid revlog magic")
    if hashlib.sha256(body).digest() != trailer:
        raise ValueError("Invalid revlog checksum")
    rev_count, = struct.unpack_from(">I", body, 8)
    cursor = 12
    entry_size = struct.calcsize(">iiiiII32s32s")
    if cursor + rev_count * entry_size > len(body):
        raise ValueError("Invalid revlog index")
    records = []
    for _ in range(rev_count):
        idx, parent_rev, second_parent_rev, base_rev, kind, payload_len, node_oid, payload_sha256 = struct.unpack_from(">iiiiII32s32s", body, cursor)
        cursor += entry_size
        if cursor + 8 > len(body):
            raise ValueError("Invalid revlog payload length")
        raw_len, = struct.unpack_from(">Q", body, cursor)
        cursor += 8
        if cursor + payload_len > len(body):
            raise ValueError("Invalid revlog payload")
        payload = body[cursor : cursor + payload_len]
        cursor += payload_len
        if hashlib.sha256(payload).digest() != payload_sha256:
            raise ValueError("Invalid revlog payload checksum")
        records.append(RevRecord(idx, parent_rev, second_parent_rev, base_rev, kind, raw_len, payload_len, node_oid, payload))
    if cursor != len(body):
        raise ValueError("Invalid revlog trailing bytes")
    return records

def verify_revlog(revlog_path: Union[Path, str]) -> Dict[str, Any]:
    records = read_revlog(revlog_path)
    file_byte_len = Path(revlog_path).stat().st_size
    for rec in records:
        checkout_revision(records, rec.rev_id)
        base_rev = rec.base_rev
        hops = 0
        while base_rev != -1 and records[base_rev].kind == 1:
            base_rev = records[base_rev].base_rev
            hops += 1
        if hops > 4:
            raise ValueError("Too many delta hops")
    snaps = sum(1 for rec in records if rec.kind == 0)
    deltas = sum(1 for rec in records if rec.kind == 1)
    sum_raw_len = sum(rec.raw_len for rec in records)
    return {"ok": True, "revisions": len(records), "snapshots": snaps, "deltas": deltas, "raw_bytes": sum_raw_len, "stored_bytes": file_byte_len, "compression_ratio": round(sum_raw_len / max(1, file_byte_len), 3)}
