def write_pack(out_path: Union[Path, str], files_map: Dict[str, bytes], mtime_ns: Optional[int] = None, mode: int = 0o644) -> Dict[str, Any]:
    if not isinstance(out_path, (Path, str)):
        raise TypeError("out_path must be a Path or str")
    if not isinstance(files_map, dict):
        raise TypeError("files_map must be a dict")
    if mtime_ns is not None and not isinstance(mtime_ns, int):
        raise TypeError("mtime_ns must be an int or None")
    if not isinstance(mode, int):
        raise TypeError("mode must be an int")

    entries = []
    for rel_path, content in files_map.items():
        _validate_rel_path(rel_path)
        oid = hashlib.sha256(b'chunk\x00' + content).digest()
        raw_len = len(content)
        comp = zlib.compress(content, level=6)
        comp_len = len(comp)
        flags = FLAG_ZLIB if comp_len + 8 <= raw_len else FLAG_RAW
        payload = comp if flags == FLAG_ZLIB else content
        entries.append(ChunkEntry(oid, raw_len, comp_len, flags, payload))

    entries.sort(key=lambda e: e.rel_path.encode('utf-8'))
    canonical_manifest = _encode_manifest(entries)
    manifest_oid = hashlib.sha256(b'manifest\x00' + canonical_manifest).hexdigest()

    chunks = []
    for entry in entries:
        chunks.append(entry.payload)

    chunk_oids = [entry.oid for entry in entries]
    chunk_data = b''.join(chunk_oids)
    chunk_len = len(chunk_data)
    chunk_payload = struct.pack('>32sIIB', b'chunk\x00', chunk_len, chunk_len, 0) + chunk_data
    chunk_entry = ChunkEntry(hashlib.sha256(chunk_payload).digest(), chunk_len, chunk_len, 0, chunk_payload)
    chunks.append(chunk_entry.payload)

    pack_data = GLOBAL_ENDIAN_AND_MAGIC + struct.pack('>I', len(chunks)) + b''.join(chunks) + struct.pack('>Q', len(canonical_manifest)) + canonical_manifest + hashlib.sha256(canonical_manifest).digest()
    pack_sha256 = hashlib.sha256(pack_data).hexdigest()

    with open(out_path, 'wb') as f:
        f.write(pack_data)

    return {
        'manifest_oid': manifest_oid,
        'chunks': len(chunks),
        'files': len(entries),
        'pack_sha256': pack_sha256
    }

def read_pack(pack_path: Union[Path, str]) -> Tuple[Dict[str, bytes], Dict[str, Any]]:
    if not isinstance(pack_path, (Path, str)):
        raise TypeError("pack_path must be a Path or str")

    with open(pack_path, 'rb') as f:
        data = f.read()

    chunks, raw_by_oid, entries, canonical_manifest, pack_sha256 = _parse_pack_bytes(data)

    files_map = {}
    for entry in entries:
        files_map[entry.rel_path] = raw_by_oid[entry.oid]

    return files_map, {
        'manifest_oid': hashlib.sha256(b'manifest\x00' + canonical_manifest).hexdigest(),
        'chunks': len(chunks),
        'files': len(entries),
        'pack_sha256': pack_sha256
    }
