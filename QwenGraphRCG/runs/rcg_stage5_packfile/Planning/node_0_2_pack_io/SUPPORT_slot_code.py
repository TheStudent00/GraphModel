def _validate_rel_path(rel_path: str) -> str:
    if not isinstance(rel_path, str) or not rel_path or rel_path.startswith('/') or '\\' in rel_path or '\x00' in rel_path or any(p in ('', '.', '..') for p in rel_path.split('/')):
        raise ValueError('bad path')
    return rel_path

def _encode_manifest(entries: List[ManifestEntry]) -> bytes:
    parts = [struct.pack('>Q', len(entries))]
    for e in sorted(entries, key=lambda x: x.rel_path.encode('utf-8')):
        pb = e.rel_path.encode('utf-8')
        parts.append(struct.pack('>Q', len(pb)) + pb + struct.pack('>IQQQ', e.mode, e.mtime_ns, e.total_size, len(e.chunk_oids)) + b''.join(e.chunk_oids))
    return b''.join(parts)

def _decode_manifest(raw: bytes) -> List[ManifestEntry]:
    if len(raw) < 8:
        raise PackIntegrityError
    (n,) = struct.unpack('>Q', raw[:8])
    pos = 8
    out = []
    for _ in range(n):
        if pos + 8 > len(raw):
            raise PackIntegrityError
        (pl,) = struct.unpack('>Q', raw[pos:pos + 8])
        pos += 8
        if pos + pl + 28 > len(raw):
            raise PackIntegrityError
        try:
            rp = raw[pos:pos + pl].decode('utf-8')
        except UnicodeDecodeError:
            raise PackIntegrityError
        rp = _validate_rel_path(rp)
        pos += pl
        m, mt, ts, no = struct.unpack('>IQQQ', raw[pos:pos + 28])
        pos += 28
        if pos + 32 * no > len(raw):
            raise PackIntegrityError
        oids = tuple(raw[pos + 32 * i:pos + 32 * (i + 1)] for i in range(no))
        pos += 32 * no
        out.append(ManifestEntry(rp, m, mt, ts, oids))
    if pos != len(raw):
        raise PackIntegrityError
    return out

def write_pack(out_path, files_map: Dict[str, bytes], mtime_ns: Optional[int] = None, mode: int = 0o644) -> Dict[str, Any]:
    files_map = {rp: bytes(raw) for rp, raw in files_map.items()}
    ts = 0 if mtime_ns is None else int(mtime_ns)
    chunks_dict = {}
    entries = []
    for rp in sorted(files_map.keys()):
        rp = _validate_rel_path(rp)
        raw = files_map[rp]
        if not isinstance(raw, (bytes, bytearray)):
            raise TypeError
        oids = []
        for _, ch in iter_cdc(io.BytesIO(raw)):
            oid = hashlib.sha256(b'chunk\x00' + ch).digest()
            oids.append(oid)
            if oid not in chunks_dict:
                z = zlib.compress(ch, 6)
                uz = len(z) + 8 <= len(ch)
                pay = z if uz else ch
                chunks_dict[oid] = ChunkEntry(oid, len(ch), len(pay), FLAG_ZLIB if uz else FLAG_RAW, pay)
        entries.append(ManifestEntry(rp, mode, ts, len(raw), tuple(oids)))
    man = _encode_manifest(entries)
    mz = zlib.compress(man, 6)
    cl = list(chunks_dict.values())
    body = GLOBAL_ENDIAN_AND_MAGIC + struct.pack('>I', len(cl)) + b''.join(struct.pack('>32sIIB', c.oid, c.raw_len, c.comp_len, c.flags) + c.payload for c in cl) + struct.pack('>Q', len(mz)) + mz
    psha = hashlib.sha256(body).digest()
    Path(out_path).write_bytes(body + psha)
    return {
        'manifest_oid': hashlib.sha256(b'manifest\x00' + man).hexdigest(),
        'chunks': len(cl),
        'files': len(entries),
        'pack_sha256': psha.hex()
    }

def _parse_pack_bytes(data: bytes, decompress_chunks: bool = True) -> Tuple[List[ChunkEntry], Dict[bytes, bytes], List[ManifestEntry], bytes, bytes]:
    if len(data) < 52 or data[:8] != GLOBAL_ENDIAN_AND_MAGIC:
        raise PackIntegrityError
    body = data[:-32]
    psha = data[-32:]
    if hashlib.sha256(body).digest() != psha:
        raise PackIntegrityError
    (nc,) = struct.unpack('>I', body[8:12])
    pos = 12
    cl = []
    rbo = {}
    for _ in range(nc):
        if pos + 41 > len(body):
            raise PackIntegrityError
        oid, rl, clen, fl = struct.unpack('>32sIIB', body[pos:pos + 41])
        pos += 41
        if pos + clen > len(body):
            raise PackIntegrityError
        pay = body[pos:pos + clen]
        pos += clen
        if fl not in (FLAG_RAW, FLAG_ZLIB) or (fl == FLAG_RAW and clen != rl):
            raise PackIntegrityError
        if decompress_chunks:
            try:
                raw = zlib.decompress(pay) if fl == FLAG_ZLIB else pay
            except zlib.error:
                raise PackIntegrityError
            if len(raw) != rl or hashlib.sha256(b'chunk\x00' + raw).digest() != oid:
                raise PackIntegrityError
            rbo[oid] = raw
        cl.append(ChunkEntry(oid, rl, clen, fl, pay))
    if pos + 8 > len(body):
        raise PackIntegrityError
    (ml,) = struct.unpack('>Q', body[pos:pos + 8])
    pos += 8
    if pos + ml != len(body):
        raise PackIntegrityError
    try:
        man = zlib.decompress(body[pos:pos + ml])
    except zlib.error:
        raise PackIntegrityError
    entries = _decode_manifest(man)
    by_oid = {c.oid: c for c in cl}
    for e in entries:
        if not all(o in by_oid for o in e.chunk_oids) or (sum(len(rbo[o]) for o in e.chunk_oids) if decompress_chunks else sum(by_oid[o].raw_len for o in e.chunk_oids)) != e.total_size:
            raise PackIntegrityError
    return cl, rbo, entries, man, psha

def read_pack(pack_path) -> Tuple[Dict[str, bytes], Dict[str, Any]]:
    cl, rbo, entries, man, psha = _parse_pack_bytes(Path(pack_path).read_bytes(), True)
    return (
        {e.rel_path: b''.join(rbo[o] for o in e.chunk_oids) for e in entries},
        {
            'manifest_oid': hashlib.sha256(b'manifest\x00' + man).hexdigest(),
            'chunks': len(cl),
            'files': len(entries),
            'pack_sha256': psha.hex()
        }
    )
