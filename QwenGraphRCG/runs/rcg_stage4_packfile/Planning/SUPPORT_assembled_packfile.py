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

def gear_table(seed=GEAR_SEED):
    rng = random.Random(seed)
    return [rng.getrandbits(64) for _ in range(256)]

def mask_for_average(avg_size):
    return (1 << max(1, avg_size.bit_length() - 1)) - 1

def iter_fixed(handle, chunk_size=MIN_CHUNK):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    emit_offset = 0
    while True:
        data = handle.read(chunk_size)
        if not data:
            break
        yield (emit_offset, data)
        emit_offset += len(data)

def iter_cdc(handle, min_size=MIN_CHUNK, avg_size=AVG_CHUNK, max_size=MAX_CHUNK):
    if not (0 < min_size <= avg_size <= max_size):
        raise ValueError("Invalid chunk size range")
    offset = 0
    h = 0
    buf = bytearray()
    table = gear_table()
    mask = mask_for_average(avg_size)
    while True:
        block = handle.read(READ_BLOCK)
        if not block:
            break
        for b in block:
            h = ((h << 1) + table[b]) & MASK64
            buf.append(b)
            if len(buf) >= max_size or (len(buf) >= min_size and (h & mask) == 0):
                out = bytes(buf)
                yield (offset, out)
                offset += len(out)
                buf.clear()
                h = 0
    if buf:
        yield (offset, bytes(buf))

def iter_content_defined(handle, min_size=MIN_CHUNK, avg_size=AVG_CHUNK, max_size=MAX_CHUNK):
    return iter_cdc(handle, min_size, avg_size, max_size)

# === SUB_NODE: pack_io ===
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

# === SUB_NODE: verify_and_diff ===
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
