class PackIntegrityError(ValueError):
    pass

def verify_pack(pack_path: Union[Path, str]) -> Dict[str, Any]:
    chunks, raw_by_oid, entries, canonical_manifest, pack_sha256 = _parse_pack_bytes(Path(pack_path).read_bytes(), decompress_chunks=True)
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
    old_chunks, old_raw_by_oid, old_entries, old_canonical_manifest, old_pack_sha256 = _parse_pack_bytes(Path(old_pack).read_bytes(), decompress_chunks=False)
    new_chunks, new_raw_by_oid, new_entries, new_canonical_manifest, new_pack_sha256 = _parse_pack_bytes(Path(new_pack).read_bytes(), decompress_chunks=False)

    old_oids = {e.oid for e in old_entries}
    new_oids = {e.oid for e in new_entries}

    added = sorted([e for e in new_entries if e.oid not in old_oids], key=lambda e: e.rel_path.encode('utf-8'))
    removed = sorted([e for e in old_entries if e.oid not in new_oids], key=lambda e: e.rel_path.encode('utf-8'))
    modified = sorted([e for e in new_entries if e.oid in old_oids and e.total_size != old_raw_by_oid[e.oid]], key=lambda e: e.rel_path.encode('utf-8'))

    return {
        'added': added,
        'removed': removed,
        'modified': modified,
        'reused_chunks': len(old_oids & new_oids),
        'new_chunks': len(new_oids - old_oids)
    }
