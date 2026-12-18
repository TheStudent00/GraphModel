# Shared Interface Header (Stage 3 coder_module freeze — pure stdlib only)
from __future__ import annotations

import hashlib
import io
import os
import random
import struct
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterator, List, Optional, Tuple, Union

# === FROZEN CO-NODE INTERFACE SIGNATURES (reference contract; zero duplicate defs) ===
# Constants (9):
#   GLOBAL_ENDIAN_AND_MAGIC = b'CASPK\x00\x01\x00'  # 8 bytes
#   MASK64 = (1 << 64) - 1
#   GEAR_SEED = 0x9E3779B97F4A7C15
#   MIN_CHUNK = 4096
#   AVG_CHUNK = 16384
#   MAX_CHUNK = 65536
#   READ_BLOCK = 1 << 20  # 1048576
#   FLAG_RAW = 0x00
#   FLAG_ZLIB = 0x01
# Exception & Dataclasses (exact positional field order):
#   class PackIntegrityError(ValueError): pass
#   @dataclass(frozen=True) class ChunkEntry: oid: bytes; raw_len: int; comp_len: int; flags: int; payload: bytes
#   @dataclass(frozen=True) class ManifestEntry: rel_path: str; mode: int; mtime_ns: int; total_size: int; chunk_oids: Tuple[bytes, ...]
# Gear-CDC:
#   gear_table(seed: int = GEAR_SEED) -> List[int]
#   mask_for_average(avg_size: int) -> int  # bits = max(1, avg_size.bit_length() - 1); return (1 << bits) - 1
#   iter_fixed(handle: BinaryIO, chunk_size: int = MIN_CHUNK) -> Iterator[Tuple[int, bytes]]
#   iter_cdc(handle: BinaryIO, min_size: int = MIN_CHUNK, avg_size: int = AVG_CHUNK, max_size: int = MAX_CHUNK) -> Iterator[Tuple[int, bytes]]
#   iter_content_defined(handle: BinaryIO, min_size: int = MIN_CHUNK, avg_size: int = AVG_CHUNK, max_size: int = MAX_CHUNK) -> Iterator[Tuple[int, bytes]]
# Pack I/O (CASPK\x00\x01\x00 big-endian layout; min 52 bytes):
#   _validate_rel_path(rel_path: str) -> str
#   _encode_manifest(entries: List[ManifestEntry]) -> bytes  # sorted by rel_path.encode('utf-8'); >Q len + (>Q plen + pb + >IQQQ + chunk_oids)
#   _decode_manifest(raw_manifest: bytes) -> List[ManifestEntry]
#   _parse_pack_bytes(data: bytes, decompress_chunks: bool = True) -> Tuple[List[ChunkEntry], Dict[bytes, bytes], List[ManifestEntry], bytes, bytes]
#     # returns (chunks, raw_by_oid, entries, canonical_manifest_bytes, pack_sha256); >I n_chunks + >32sIIB+payload + >Q man_len+zlib + 32B sha256(body)
#   write_pack(out_path: Union[Path, str], files_map: Dict[str, bytes], mtime_ns: Optional[int] = None, mode: int = 0o644) -> Dict[str, Any]
#     # keys: manifest_oid, chunks, files, pack_sha256
#   read_pack(pack_path: Union[Path, str]) -> Tuple[Dict[str, bytes], Dict[str, Any]]  # returns (files_map, meta)
# Verify & Diff:
#   verify_pack(pack_path: Union[Path, str]) -> Dict[str, Any]  # keys: ok, chunks, files, raw_bytes, stored_bytes, dedup_ratio
#   diff_packs(old_pack: Union[Path, str], new_pack: Union[Path, str]) -> Dict[str, Any]  # keys: added, removed, modified, reused_chunks, new_chunks

# === SUB_NODE: constants_and_types ===
GLOBAL_ENDIAN_AND_MAGIC = b'CASPK\x00\x01\x00'
MASK64 = (1 << 64) - 1
GEAR_SEED = 0x9E3779B97F4A7C15
MIN_CHUNK = 4096
AVG_CHUNK = 16384
MAX_CHUNK = 65536
READ_BLOCK = 1 << 20
FLAG_RAW = 0x00
FLAG_ZLIB = 0x01

# === SUB_NODE: gear_cdc ===
from typing import Iterator, Tuple

@dataclass(frozen=True)
class ChunkEntry:
    oid: bytes
    raw_len: int
    comp_len: int
    flags: int
    payload: bytes

@dataclass(frozen=True)
class ManifestEntry:
    rel_path: str
    mode: int
    mtime_ns: int
    total_size: int
    chunk_oids: Tuple[bytes, ...]

def gear_table(seed: int = GEAR_SEED) -> List[int]:
    rng = random.Random(seed)
    return [rng.getrandbits(64) for _ in range(256)]

def mask_for_average(avg_size: int) -> int:
    bits = max(1, avg_size.bit_length() - 1)
    return (1 << bits) - 1

def iter_fixed(handle: BinaryIO, chunk_size: int = MIN_CHUNK) -> Iterator[Tuple[int, bytes]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    offset = 0
    while True:
        chunk_bytes = handle.read(chunk_size)
        if not chunk_bytes:
            break
        yield offset, chunk_bytes
        offset += len(chunk_bytes)

def iter_cdc(handle: BinaryIO, min_size: int = MIN_CHUNK, avg_size: int = AVG_CHUNK, max_size: int = MAX_CHUNK) -> Iterator[Tuple[int, bytes]]:
    if not (0 < min_size <= avg_size <= max_size):
        raise ValueError("Invalid chunk size range")
    table = gear_table(GEAR_SEED)
    mask = mask_for_average(avg_size)
    h = 0
    buf = bytearray()
    offset = 0
    while True:
        chunk_bytes = handle.read(READ_BLOCK)
        if not chunk_bytes:
            break
        for b in chunk_bytes:
            h = ((h << 1) + table[b]) & MASK64
            buf.append(b)
            if len(buf) >= max_size or (len(buf) >= min_size and (h & mask) == 0):
                yield offset, bytes(buf)
                buf.clear()
                h = 0
                offset += len(chunk_bytes)
    if buf:
        yield offset, bytes(buf)

def iter_content_defined(handle: BinaryIO, min_size: int = MIN_CHUNK, avg_size: int = AVG_CHUNK, max_size: int = MAX_CHUNK) -> Iterator[Tuple[int, bytes]]:
    return iter_cdc(handle, min_size, avg_size, max_size)

# === SUB_NODE: pack_io ===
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

# === SUB_NODE: verify_and_diff ===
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
