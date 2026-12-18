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
