class PackIntegrityError(ValueError):
    pass

def verify_pack(pack_path: Union[Path, str]) -> Dict[str, Any]:
    chunks, raw_by_oid, entries, canonical_manifest, pack_sha256 = _parse_pack_bytes(Path(pack_path).read_bytes(), decompress_chunks=True)
    by_oid = {c.oid: c for c in chunks}
    for e in entries:
        if not all(oid in by_oid for oid in e.chunk_oids) or sum(by_oid[oid].raw_len for oid in e.chunk_oids) != e.total_size:
            raise PackIntegrityError("Pack integrity error")
    raw_bytes = sum(e.total_size for e in entries)
    stored_bytes = len(canonical_manifest)
    return {
        'ok': True,
        'chunks': len(chunks),
        'files': len(entries),
        'raw_bytes': raw_bytes,
        'stored_bytes': stored_bytes,
        'dedup_ratio': round(raw_bytes / max(1, stored_bytes), 3)
    }

def diff_packs(old_pack: Union[Path, str], new_pack: Union[Path, str]) -> Dict[str, Any]:
    old_chunks, _, old_entries, _, _ = _parse_pack_bytes(Path(old_pack).read_bytes(), decompress_chunks=False)
    new_chunks, _, new_entries, _, _ = _parse_pack_bytes(Path(new_pack).read_bytes(), decompress_chunks=False)

    old_files = {e.rel_path: e.chunk_oids for e in old_entries}
    new_files = {e.rel_path: e.chunk_oids for e in new_entries}

    old_c = {c.oid for c in old_chunks}
    new_c = {c.oid for c in new_chunks}

    return {
        'added': sorted(p for p in new_files if p not in old_files),
        'removed': sorted(p for p in old_files if p not in new_files),
        'modified': sorted(p for p in new_files if p in old_files and new_files[p] != old_files[p]),
        'reused_chunks': len(old_c & new_c),
        'new_chunks': len(new_c - old_c)
    }
