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
