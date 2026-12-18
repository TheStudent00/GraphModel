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
