#!/usr/bin/env python3
"""Stage 4 Runner: `lab_module` Deterministic `CHECK` + Per-`sub_node` Attribution -> Surgical `sub_node`-Only Slot Repair.

Reads Stage 3's `stage3_coder_rcg_trace.json` and `rcg_stage3_packfile/` (or `--mock` equivalents),
runs deterministic 10-test `CHECK` with per-`sub_node` failure attribution (including traceback frame
ownership so upstream crashes don't falsely blame green downstream `sub_node`s), runs `lab_module`
Trinity + `d=1` Digestion Pyramid + `Service Core` emitting `[FEEDBACK]` (`lab_module -> coder_module`)
for failing `sub_node`s only, executes surgical `sub_node`-only slot repair in `coder_module` gated
by `0ms` `validate_slot_ast_gate`, reassembles `SUPPORT_assembled_packfile.py` keeping green slots
byte-for-byte untouched, iterates up to 3 repair rounds until 10/10 PASS, emits `[VERDICT]`
(`lab_module -> executive_module`), materializes `rcg_stage4_packfile/` (`plan.sh check --strict`),
and writes `stage4_lab_rcg_trace.json` + `lab_module_trace.json` (`chain_order=40`, `chain_exclude=False`).
"""

from __future__ import annotations

import ast
import dataclasses
import datetime as dt
import hashlib
import importlib.util
import io
import json
import os
import random
import re
import socket
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

RUN_DIR = Path("./state/five_module_mind_runs")
SPEC_PATH = RUN_DIR / "SUPPORT_multi_density_spec.md"

LIVE_INPUT_TRACE_PATH = RUN_DIR / "stage3_coder_rcg_trace.json"
MOCK_INPUT_TRACE_PATH = RUN_DIR / "stage3_coder_rcg_mock_trace.json"
LIVE_SOURCE_RCG_WORKSPACE = RUN_DIR / "rcg_stage3_packfile"
MOCK_SOURCE_RCG_WORKSPACE = RUN_DIR / "rcg_stage3_packfile_mock"

LIVE_RCG_WORKSPACE = RUN_DIR / "rcg_stage4_packfile"
MOCK_RCG_WORKSPACE = RUN_DIR / "rcg_stage4_packfile_mock"
LIVE_OUT_TRACE_PATH = RUN_DIR / "stage4_lab_rcg_trace.json"
MOCK_OUT_TRACE_PATH = RUN_DIR / "stage4_lab_rcg_mock_trace.json"
LAB_TRACE_JSON_PATH = RUN_DIR / "lab_module_trace.json"
LLM_CACHE_PATH = RUN_DIR / "stage4_lab_llm_cache.json"

COLAB_URL = os.environ.get(
    "QWEN_COLAB_URL",
    "https://example-colab-tunnel.trycloudflare.com",
)
COLAB_BRIDGE_AUTH = os.environ.get("QWEN_COLAB_TOKEN", "<REDACTED_COLAB_BRIDGE_AUTH>")
MODEL_NAME = os.environ.get("QWEN_MODEL_NAME", "Qwen/Qwen2.5-Coder-7B-Instruct")

MAX_REPAIRS = 3
MAX_AST_RETRIES = 3
MAX_PROMPT_CHARS = 8800

REQUIRED_CANVAS_SYMBOLS: List[str] = [
    "GLOBAL_ENDIAN_AND_MAGIC",
    "MASK64",
    "GEAR_SEED",
    "MIN_CHUNK",
    "AVG_CHUNK",
    "MAX_CHUNK",
    "READ_BLOCK",
    "FLAG_RAW",
    "FLAG_ZLIB",
    "PackIntegrityError",
    "ChunkEntry",
    "ManifestEntry",
    "gear_table",
    "mask_for_average",
    "iter_fixed",
    "iter_content_defined",
    "iter_cdc",
    "write_pack",
    "read_pack",
    "verify_pack",
    "diff_packs",
]

TEST_TO_SUBNODE: Dict[str, str] = {
    "test_constants_and_dataclasses": "constants_and_types",
    "test_gear_table_and_mask": "gear_cdc",
    "test_fixed_and_cdc_reassembly": "gear_cdc",
    "test_write_read_roundtrip": "pack_io",
    "test_dedup_and_zlib_threshold": "pack_io",
    "test_canonical_manifest_determinism": "pack_io",
    "test_path_validation": "pack_io",
    "test_integrity_errors": "pack_io",
    "test_verify_pack": "verify_and_diff",
    "test_diff_packs": "verify_and_diff",
}

SLOT_TOKEN_BUDGETS: Dict[str, int] = {
    "constants_and_types": 600,
    "gear_cdc": 950,
    "pack_io": 1750,
    "verify_and_diff": 1100,
}

SLOT_REQUIRED_HELPERS: Dict[str, List[str]] = {
    "pack_io": ["_validate_rel_path", "_encode_manifest", "_decode_manifest", "_parse_pack_bytes"],
}

SLOT_CONTRACT_HINTS: Dict[str, str] = {
    "constants_and_types": (
        "Define ONLY the 9 constants: GLOBAL_ENDIAN_AND_MAGIC = b'CASPK\\x00\\x01\\x00', MASK64 = (1 << 64) - 1, "
        "GEAR_SEED = 0x9E3779B97F4A7C15, MIN_CHUNK = 4096, AVG_CHUNK = 16384, MAX_CHUNK = 65536, "
        "READ_BLOCK = 1 << 20, FLAG_RAW = 0x00, FLAG_ZLIB = 0x01."
    ),
    "gear_cdc": (
        "CRITICAL BUG FIX: NEVER call buf.clear() before advancing offset! At every cut in iter_cdc: chunk = bytes(buf); yield (offset, chunk); offset += len(chunk); buf = bytearray(); h = 0. "
        "Define @dataclass(frozen=True) ChunkEntry(oid: bytes, raw_len: int, comp_len: int, flags: int, payload: bytes) and "
        "@dataclass(frozen=True) ManifestEntry(rel_path: str, mode: int, mtime_ns: int, total_size: int, chunk_oids: Tuple[bytes, ...]). "
        "gear_table(seed=GEAR_SEED): rng = random.Random(seed); return [rng.getrandbits(64) for _ in range(256)]. "
        "mask_for_average(avg_size): return (1 << max(1, avg_size.bit_length() - 1)) - 1. "
        "iter_fixed(handle, chunk_size=MIN_CHUNK): if chunk_size <= 0 raise ValueError; emit_offset = 0; read chunk_size until EOF, yield (emit_offset, data), emit_offset += len(data). "
        "iter_cdc(handle, min_size=MIN_CHUNK, avg_size=AVG_CHUNK, max_size=MAX_CHUNK): if not (0 < min_size <= avg_size <= max_size) raise ValueError; "
        "offset = 0; h = 0; buf = bytearray(); loop block = handle.read(READ_BLOCK): for b in block: "
        "h = ((h << 1) + table[b]) & MASK64; buf.append(b); "
        "if len(buf) >= max_size or (len(buf) >= min_size and (h & mask) == 0): "
        "When cutting a chunk: out = bytes(buf); yield (offset, out); offset += len(out); buf.clear(); h = 0 "
        "(MUST increment offset += len(out) BEFORE buf.clear()! NEVER += len(block) or READ_BLOCK!). "
        "After EOF, if buf: yield (offset, bytes(buf)). "
        "iter_content_defined(handle, min_size=MIN_CHUNK, avg_size=AVG_CHUNK, max_size=MAX_CHUNK): return iter_cdc(handle, min_size, avg_size, max_size)."
    ),
    "pack_io": (
        "Define ONLY these 6 functions (NO class defs/docstrings/comments): "
        "1) _validate_rel_path(rel_path: str) -> str: if not isinstance(rel_path, str) or not rel_path or rel_path.startswith('/') or '\\\\' in rel_path or '\\x00' in rel_path or any(p in ('', '.', '..') for p in rel_path.split('/')): raise ValueError('bad path'); return rel_path. "
        "2) _encode_manifest(entries: List[ManifestEntry]) -> bytes: parts=[struct.pack('>Q',len(entries))]; for e in sorted(entries, key=lambda x: x.rel_path.encode('utf-8')): pb=e.rel_path.encode('utf-8'); parts.append(struct.pack('>Q',len(pb))+pb+struct.pack('>IQQQ',e.mode,e.mtime_ns,e.total_size,len(e.chunk_oids))+b''.join(e.chunk_oids)); return b''.join(parts). "
        "3) _decode_manifest(raw: bytes) -> List[ManifestEntry]: if len(raw)<8: raise PackIntegrityError; (n,)=struct.unpack('>Q',raw[:8]); pos=8; out=[]; for _ in range(n): check pos+8<=len(raw), (pl,)=struct.unpack('>Q',raw[pos:pos+8]); pos+=8; check pos+pl+28<=len(raw); decode utf-8+_validate_rel_path (UnicodeDecodeError/ValueError->PackIntegrityError); pos+=pl; m,mt,ts,no=struct.unpack('>IQQQ',raw[pos:pos+28]); pos+=28; check pos+32*no<=len(raw); oids=tuple(raw[pos+32*i:pos+32*(i+1)] for i in range(no)); pos+=32*no; out.append(ManifestEntry(rp,m,mt,ts,oids)); if pos!=len(raw): raise PackIntegrityError; return out. "
        "4) write_pack(out_path, files_map: Dict[str, bytes], mtime_ns: Optional[int]=None, mode: int=0o644) -> Dict[str, Any]: files_map maps rel_path->raw_bytes! ts=0 if mtime_ns is None else int(mtime_ns); chunks_dict={}; entries=[]; for rp in sorted(files_map, key=lambda s: s.encode('utf-8')): _validate_rel_path(rp); raw=files_map[rp]; if not isinstance(raw,(bytes,bytearray)): raise TypeError; raw=bytes(raw); oids=[]; for _,ch in iter_cdc(io.BytesIO(raw)): oid=hashlib.sha256(b'chunk\\x00'+ch).digest(); oids.append(oid); if oid not in chunks_dict: z=zlib.compress(ch,6); uz=len(z)+8<=len(ch); pay=z if uz else ch; chunks_dict[oid]=ChunkEntry(oid,len(ch),len(pay),FLAG_ZLIB if uz else FLAG_RAW,pay); entries.append(ManifestEntry(rp,mode,ts,len(raw),tuple(oids))). man=_encode_manifest(entries); mz=zlib.compress(man,6); cl=list(chunks_dict.values()); body=GLOBAL_ENDIAN_AND_MAGIC+struct.pack('>I',len(cl))+b''.join(struct.pack('>32sIIB',c.oid,c.raw_len,c.comp_len,c.flags)+c.payload for c in cl)+struct.pack('>Q',len(mz))+mz; psha=hashlib.sha256(body).digest(); Path(out_path).write_bytes(body+psha); return {'manifest_oid':hashlib.sha256(b'manifest\\x00'+man).hexdigest(),'chunks':len(cl),'files':len(entries),'pack_sha256':psha.hex()}. "
        "5) _parse_pack_bytes(data: bytes, decompress_chunks: bool=True) -> Tuple[List[ChunkEntry], Dict[bytes, bytes], List[ManifestEntry], bytes, bytes]: check len(data)>=52 and data[:8]==GLOBAL_ENDIAN_AND_MAGIC; body=data[:-32]; psha=data[-32:]; check hashlib.sha256(body).digest()==psha; (nc,)=struct.unpack('>I',body[8:12]); pos=12; cl=[]; rbo={}; for _ in range(nc): check pos+41<=len(body); oid,rl,clen,fl=struct.unpack('>32sIIB',body[pos:pos+41]); pos+=41; check pos+clen<=len(body); pay=body[pos:pos+clen]; pos+=clen; check fl in (FLAG_RAW,FLAG_ZLIB) and not (fl==FLAG_RAW and clen!=rl); if decompress_chunks: raw=zlib.decompress(pay) (zlib.error->PackIntegrityError) if fl==FLAG_ZLIB else pay; check len(raw)==rl and hashlib.sha256(b'chunk\\x00'+raw).digest()==oid; rbo[oid]=raw; cl.append(ChunkEntry(oid,rl,clen,fl,pay)); check pos+8<=len(body); (ml,)=struct.unpack('>Q',body[pos:pos+8]); pos+=8; check pos+ml==len(body); man=zlib.decompress(body[pos:pos+ml]) (zlib.error->PackIntegrityError); entries=_decode_manifest(man); by_oid={c.oid:c for c in cl}; for e in entries: check all(o in by_oid for o in e.chunk_oids) and (sum(len(rbo[o]) for o in e.chunk_oids) if decompress_chunks else sum(by_oid[o].raw_len for o in e.chunk_oids))==e.total_size; raise PackIntegrityError on ANY failure; return (cl,rbo,entries,man,psha). "
        "6) read_pack(pack_path) -> Tuple[Dict[str, bytes], Dict[str, Any]]: cl,rbo,entries,man,psha=_parse_pack_bytes(Path(pack_path).read_bytes(),True); return ({e.rel_path:b''.join(rbo[o] for o in e.chunk_oids) for e in entries},{'manifest_oid':hashlib.sha256(b'manifest\\x00'+man).hexdigest(),'chunks':len(cl),'files':len(entries),'pack_sha256':psha.hex()})."
    ),
    "verify_and_diff": (
        "Define `class PackIntegrityError(ValueError): pass`. Do NOT use itertools.chain (not imported). "
        "verify_pack(pack_path: Union[Path, str]) -> Dict[str, Any]: data = Path(pack_path).read_bytes(); "
        "chunks, raw_by_oid, entries, canonical_manifest, pack_sha256 = _parse_pack_bytes(data, decompress_chunks=True); by_oid = {c.oid: c for c in chunks}; "
        "verify for every e in entries that all(oid in by_oid for oid in e.chunk_oids) and sum(by_oid[oid].raw_len for oid in e.chunk_oids) == e.total_size (else raise PackIntegrityError; NEVER check total_size != len(data)!); "
        "raw_bytes = sum(e.total_size for e in entries); stored_bytes = len(data); dedup_ratio = round(raw_bytes / max(1, stored_bytes), 3); "
        "return {'ok': True, 'chunks': len(chunks), 'files': len(entries), 'raw_bytes': raw_bytes, 'stored_bytes': stored_bytes, 'dedup_ratio': dedup_ratio}. "
        "diff_packs(old_pack: Union[Path, str], new_pack: Union[Path, str]) -> Dict[str, Any]: "
        "old_chunks, _, old_entries, _, _ = _parse_pack_bytes(Path(old_pack).read_bytes(), decompress_chunks=False); "
        "new_chunks, _, new_entries, _, _ = _parse_pack_bytes(Path(new_pack).read_bytes(), decompress_chunks=False); "
        "old_files = {e.rel_path: e.chunk_oids for e in old_entries}; new_files = {e.rel_path: e.chunk_oids for e in new_entries}; "
        "old_c = {c.oid for c in old_chunks}; new_c = {c.oid for c in new_chunks}; "
        "return {'added': sorted(p for p in new_files if p not in old_files), 'removed': sorted(p for p in old_files if p not in new_files), "
        "'modified': sorted(p for p in new_files if p in old_files and new_files[p] != old_files[p]), "
        "'reused_chunks': len(old_c & new_c), 'new_chunks': len(new_c - old_c)}."
    ),
}

SLOT_DOMAIN_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "constants_and_types": ("GLOBAL_ENDIAN_AND_MAGIC", "MASK64", "GEAR_SEED", "MIN_CHUNK", "AVG_CHUNK", "MAX_CHUNK", "READ_BLOCK", "FLAG_RAW", "FLAG_ZLIB"),
    "gear_cdc": ("gear_table", "mask_for_average", "iter_fixed", "iter_content_defined", "iter_cdc", "ChunkEntry", "ManifestEntry"),
    "pack_io": ("write_pack", "read_pack", "_validate_rel_path", "_encode_manifest", "_decode_manifest", "_parse_pack_bytes", "footer", "manifest\\x00", ">32sIIB"),
    "verify_and_diff": ("PackIntegrityError", "verify_pack", "diff_packs", "_parse_pack_bytes", "raw_bytes", "stored_bytes", "dedup_ratio", "reused_chunks", "new_chunks"),
}

spec = importlib.util.spec_from_file_location("five_module_mind", RUN_DIR / "five_module_mind.py")
assert spec and spec.loader
fmm = importlib.util.module_from_spec(spec)
sys.modules["five_module_mind"] = fmm
spec.loader.exec_module(fmm)

LiveMindStreamRecorder = fmm.LiveMindStreamRecorder
Message = fmm.Message
PlanPlanRCGWorkspace = fmm.PlanPlanRCGWorkspace
QwenBackend = fmm.QwenBackend
_LiveProgressTracker = fmm._LiveProgressTracker
_ProgressBackendProxy = fmm._ProgressBackendProxy


class CachedStage4Backend:
    """Thread-safe disk cache + HTTP 5xx fast-trim wrapper for Colab T4 calls."""

    def __init__(self, inner: Any, cache_path: Path) -> None:
        self.inner = inner
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self._cache: Dict[str, str] = {}
        if cache_path.is_file():
            try:
                loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._cache = {str(k): str(v) for k, v in loaded.items()}
                    print(f"[CACHE] Loaded {len(self._cache)} cached LLM calls from {cache_path}", flush=True)
            except Exception as exc:
                print(f"[CACHE] Warning: could not load {cache_path}: {exc}", flush=True)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    @staticmethod
    def _key(role: str, system_prompt: str, user_prompt: str, max_new_tokens: int) -> str:
        raw = json.dumps([role, system_prompt, user_prompt, int(max_new_tokens)], ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _save_cache_locked(self) -> None:
        tmp = self.cache_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._cache, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.cache_path)

    @staticmethod
    def _trim_prompt_preserving_end(user_prompt: str, max_chars: int) -> str:
        if len(user_prompt) <= max_chars:
            return user_prompt
        marker = "\n\n...[trimmed for T4 fast-trim]...\n\n"
        if max_chars <= len(marker) + 200:
            return user_prompt[-max_chars:]
        head_len = min(1400, (max_chars - len(marker)) // 4)
        tail_len = max_chars - len(marker) - head_len
        return user_prompt[:head_len].rstrip() + marker + user_prompt[-tail_len:].lstrip()

    @staticmethod
    def _is_gateway_timeout(exc: Exception) -> bool:
        if isinstance(exc, urllib.error.HTTPError):
            return 500 <= exc.code < 600
        if isinstance(exc, (urllib.error.URLError, TimeoutError, socket.timeout)):
            return True
        msg = str(exc)
        if re.search(r"\bHTTP\s*5\d\d\b", msg, re.IGNORECASE):
            return True
        return "timed out" in msg.lower() or "timeout" in msg.lower()

    def complete(self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 512) -> str:
        key = self._key(role, system_prompt, user_prompt, max_new_tokens)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        try:
            resp = self.inner.complete(role, system_prompt, user_prompt, max_new_tokens=max_new_tokens)
        except Exception as exc:
            if not self._is_gateway_timeout(exc):
                raise
            trimmed = self._trim_prompt_preserving_end(user_prompt, 4200)
            capped_toks = min(int(max_new_tokens), 900)
            print(f"[T4_FAST_TRIM] role={role} fallback len={len(trimmed)} tok={capped_toks}", flush=True)
            resp = self.inner.complete(role, system_prompt, trimmed, max_new_tokens=capped_toks)
        with self._lock:
            self._cache[key] = resp
            self._save_cache_locked()
        return resp


class MockStage4Backend:
    """Offline deterministic mock for `--mock` verifying Stage 4 attribution + surgical repair + 10/10 PASS."""

    def __init__(self) -> None:
        self.repaired_slots: List[str] = []

    def complete(self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 512) -> str:
        if role.endswith(".state"):
            return f"{role}: tracking CHECK round and sub_node health."
        if role.endswith(".context"):
            return f"{role}: preserving pure-stdlib packfile contracts and sub_node isolation."
        if role == "local_mixer":
            return "LOCAL_DIGEST: " + user_prompt.splitlines()[0][:100]
        if role == "global_mixer":
            return "GLOBAL_DIGEST: " + user_prompt.splitlines()[0][:100]
        if role == "global_infuser":
            return "GLOBAL_INFUSE: attribute failures to owning sub_node without touching green nodes."
        if role == "local_infuser":
            return "LOCAL_INFUSE: " + user_prompt.splitlines()[-1][:100]
        if role == "lab_module.service":
            if "ALL_PASSED=True" in user_prompt:
                return "[VERDICT]\n10/10 CHECK tests PASSED.\nVERDICT: PASS\nNEXT_RECEIVER: executive_module"
            return (
                "[FEEDBACK]\nCHECK failures attributed to failing sub_node(s). "
                "Repair ONLY failing sub_node(s); keep green sub_nodes untouched.\n"
                "NEXT_RECEIVER: coder_module"
            )
        if role.startswith("coder_module.slot_"):
            slug = role.split("coder_module.slot_", 1)[1]
            self.repaired_slots.append(slug)
            return f"```python\n{_MOCK_FIXED_SLOTS[slug]}\n```"
        return f"[{role}] ok"


_MOCK_FIXED_SLOTS: Dict[str, str] = {
    "constants_and_types": (
        "GLOBAL_ENDIAN_AND_MAGIC = b'CASPK\\x00\\x01\\x00'\n"
        "MASK64 = (1 << 64) - 1\n"
        "GEAR_SEED = 0x9E3779B97F4A7C15\n"
        "MIN_CHUNK = 4096\n"
        "AVG_CHUNK = 16384\n"
        "MAX_CHUNK = 65536\n"
        "READ_BLOCK = 1 << 20\n"
        "FLAG_RAW = 0x00\n"
        "FLAG_ZLIB = 0x01\n"
    ),
    "gear_cdc": '''@dataclass(frozen=True)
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
    return (1 << max(1, avg_size.bit_length() - 1)) - 1

def iter_fixed(handle: BinaryIO, chunk_size: int = MIN_CHUNK) -> Iterator[Tuple[int, bytes]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    offset = 0
    while True:
        block = handle.read(chunk_size)
        if not block:
            break
        yield (offset, block)
        offset += len(block)

def iter_cdc(
    handle: BinaryIO,
    min_size: int = MIN_CHUNK,
    avg_size: int = AVG_CHUNK,
    max_size: int = MAX_CHUNK,
) -> Iterator[Tuple[int, bytes]]:
    if not (0 < min_size <= avg_size <= max_size):
        raise ValueError("Require 0 < min_size <= avg_size <= max_size")
    table = gear_table(GEAR_SEED)
    mask = mask_for_average(avg_size)
    buf = bytearray()
    h = 0
    chunk_start = 0
    while True:
        block = handle.read(READ_BLOCK)
        if not block:
            break
        for b in block:
            buf.append(b)
            h = ((h << 1) + table[b]) & MASK64
            if len(buf) >= max_size or (len(buf) >= min_size and (h & mask) == 0):
                out = bytes(buf)
                yield (chunk_start, out)
                chunk_start += len(out)
                buf.clear()
                h = 0
    if buf:
        yield (chunk_start, bytes(buf))

def iter_content_defined(
    handle: BinaryIO,
    min_size: int = MIN_CHUNK,
    avg_size: int = AVG_CHUNK,
    max_size: int = MAX_CHUNK,
) -> Iterator[Tuple[int, bytes]]:
    yield from iter_cdc(handle, min_size=min_size, avg_size=avg_size, max_size=max_size)
''',
    "pack_io": '''def _validate_rel_path(rel_path: str) -> str:
    if not isinstance(rel_path, str) or not rel_path:
        raise ValueError("rel_path must be non-empty str")
    if rel_path.startswith("/") or "\\\\" in rel_path or "\\x00" in rel_path:
        raise ValueError(f"Invalid rel_path: {rel_path!r}")
    parts = rel_path.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Invalid path segment in {rel_path!r}")
    return rel_path

def _encode_manifest(entries: List[ManifestEntry]) -> bytes:
    ordered = sorted(entries, key=lambda item: item.rel_path.encode("utf-8"))
    out = bytearray(struct.pack(">Q", len(ordered)))
    for e in ordered:
        pb = e.rel_path.encode("utf-8")
        out.extend(struct.pack(">Q", len(pb)))
        out.extend(pb)
        out.extend(struct.pack(">IQQQ", e.mode, e.mtime_ns, e.total_size, len(e.chunk_oids)))
        for oid in e.chunk_oids:
            out.extend(oid)
    return bytes(out)

def _decode_manifest(raw_manifest: bytes) -> List[ManifestEntry]:
    if len(raw_manifest) < 8:
        raise PackIntegrityError("Truncated manifest")
    pos = 8
    (count,) = struct.unpack(">Q", raw_manifest[:8])
    entries: List[ManifestEntry] = []
    for _ in range(count):
        if pos + 8 > len(raw_manifest):
            raise PackIntegrityError("Truncated manifest path length")
        (plen,) = struct.unpack(">Q", raw_manifest[pos : pos + 8])
        pos += 8
        if pos + plen + 28 > len(raw_manifest):
            raise PackIntegrityError("Truncated manifest entry")
        try:
            rel_path = raw_manifest[pos : pos + plen].decode("utf-8")
            _validate_rel_path(rel_path)
        except (UnicodeDecodeError, ValueError) as exc:
            raise PackIntegrityError(f"Invalid manifest path: {exc}") from exc
        pos += plen
        mode, mtime_ns, total_size, n_oids = struct.unpack(">IQQQ", raw_manifest[pos : pos + 28])
        pos += 28
        if pos + 32 * n_oids > len(raw_manifest):
            raise PackIntegrityError("Truncated manifest chunk_oids")
        oids = tuple(raw_manifest[pos + 32 * i : pos + 32 * (i + 1)] for i in range(n_oids))
        pos += 32 * n_oids
        entries.append(ManifestEntry(rel_path, mode, mtime_ns, total_size, oids))
    if pos != len(raw_manifest):
        raise PackIntegrityError("Trailing manifest bytes")
    return entries

def _parse_pack_bytes(
    data: bytes, decompress_chunks: bool = True
) -> Tuple[List[ChunkEntry], Dict[bytes, bytes], List[ManifestEntry], bytes, bytes]:
    if len(data) < 52:
        raise PackIntegrityError("Pack shorter than minimum 52 bytes")
    if data[:8] != GLOBAL_ENDIAN_AND_MAGIC:
        raise PackIntegrityError("Bad magic header")
    body = data[:-32]
    pack_sha256 = data[-32:]
    if hashlib.sha256(body).digest() != pack_sha256:
        raise PackIntegrityError("Footer SHA-256 mismatch")
    (chunk_count,) = struct.unpack(">I", body[8:12])
    pos = 12
    chunks: List[ChunkEntry] = []
    raw_by_oid: Dict[bytes, bytes] = {}
    chunk_by_oid: Dict[bytes, ChunkEntry] = {}
    for _ in range(chunk_count):
        if pos + 41 > len(body):
            raise PackIntegrityError("Truncated chunk header")
        oid, raw_len, comp_len, flags = struct.unpack(">32sIIB", body[pos : pos + 41])
        pos += 41
        if pos + comp_len > len(body):
            raise PackIntegrityError("Truncated chunk payload")
        payload = body[pos : pos + comp_len]
        pos += comp_len
        if flags not in (FLAG_RAW, FLAG_ZLIB):
            raise PackIntegrityError(f"Unknown chunk flags: {flags}")
        if decompress_chunks:
            if flags == FLAG_ZLIB:
                try:
                    raw_chunk = zlib.decompress(payload)
                except zlib.error as exc:
                    raise PackIntegrityError(f"Corrupt zlib chunk: {exc}") from exc
            else:
                raw_chunk = payload
            if len(raw_chunk) != raw_len:
                raise PackIntegrityError("Chunk raw_len mismatch")
            if hashlib.sha256(b"chunk\\x00" + raw_chunk).digest() != oid:
                raise PackIntegrityError("Chunk OID SHA-256 mismatch")
            raw_by_oid[oid] = raw_chunk
        ce = ChunkEntry(oid, raw_len, comp_len, flags, payload)
        chunks.append(ce)
        chunk_by_oid[oid] = ce
    if pos + 8 > len(body):
        raise PackIntegrityError("Truncated manifest length")
    (man_len,) = struct.unpack(">Q", body[pos : pos + 8])
    pos += 8
    if pos + man_len != len(body):
        raise PackIntegrityError("Manifest length mismatch or trailing bytes")
    man_zlib = body[pos : pos + man_len]
    try:
        canonical_manifest = zlib.decompress(man_zlib)
    except zlib.error as exc:
        raise PackIntegrityError(f"Corrupt zlib manifest: {exc}") from exc
    entries = _decode_manifest(canonical_manifest)
    for e in entries:
        total = 0
        for oid in e.chunk_oids:
            if oid not in chunk_by_oid:
                raise PackIntegrityError(f"Missing chunk OID: {oid.hex()}")
            total += chunk_by_oid[oid].raw_len
        if total != e.total_size:
            raise PackIntegrityError("Entry total_size mismatch")
    return chunks, raw_by_oid, entries, canonical_manifest, pack_sha256

def write_pack(
    out_path: Union[Path, str],
    files_map: Dict[str, bytes],
    mtime_ns: Optional[int] = None,
    mode: int = 0o644,
) -> Dict[str, Any]:
    ts = int(mtime_ns if mtime_ns is not None else time.time_ns())
    chunks_dict: Dict[bytes, ChunkEntry] = {}
    entries: List[ManifestEntry] = []
    for rel_path in sorted(files_map.keys(), key=lambda p: p.encode("utf-8")):
        _validate_rel_path(rel_path)
        raw_bytes = files_map[rel_path]
        file_oids: List[bytes] = []
        for _, raw_chunk in iter_cdc(io.BytesIO(raw_bytes)):
            oid = hashlib.sha256(b"chunk\\x00" + raw_chunk).digest()
            file_oids.append(oid)
            if oid not in chunks_dict:
                comp = zlib.compress(raw_chunk, level=6)
                if len(comp) + 8 <= len(raw_chunk):
                    chunks_dict[oid] = ChunkEntry(oid, len(raw_chunk), len(comp), FLAG_ZLIB, comp)
                else:
                    chunks_dict[oid] = ChunkEntry(oid, len(raw_chunk), len(raw_chunk), FLAG_RAW, raw_chunk)
        entries.append(ManifestEntry(rel_path, mode, ts, len(raw_bytes), tuple(file_oids)))
    canonical_manifest = _encode_manifest(entries)
    man_zlib = zlib.compress(canonical_manifest, 6)
    manifest_oid = hashlib.sha256(b"manifest\\x00" + canonical_manifest).hexdigest()
    body = bytearray(GLOBAL_ENDIAN_AND_MAGIC)
    body.extend(struct.pack(">I", len(chunks_dict)))
    for ce in chunks_dict.values():
        body.extend(struct.pack(">32sIIB", ce.oid, ce.raw_len, ce.comp_len, ce.flags))
        body.extend(ce.payload)
    body.extend(struct.pack(">Q", len(man_zlib)))
    body.extend(man_zlib)
    footer = hashlib.sha256(body).digest()
    Path(out_path).write_bytes(bytes(body) + footer)
    return {
        "manifest_oid": manifest_oid,
        "chunks": len(chunks_dict),
        "files": len(entries),
        "pack_sha256": footer.hex(),
    }

def read_pack(pack_path: Union[Path, str]) -> Tuple[Dict[str, bytes], Dict[str, Any]]:
    data = Path(pack_path).read_bytes()
    chunks, raw_by_oid, entries, canonical_manifest, pack_sha256 = _parse_pack_bytes(data, decompress_chunks=True)
    files_map: Dict[str, bytes] = {}
    for e in entries:
        joined = b"".join(raw_by_oid[oid] for oid in e.chunk_oids)
        if len(joined) != e.total_size:
            raise PackIntegrityError("Entry total_size mismatch")
        files_map[e.rel_path] = joined
    return files_map, {
        "manifest_oid": hashlib.sha256(b"manifest\\x00" + canonical_manifest).hexdigest(),
        "chunks": len(chunks),
        "files": len(entries),
        "pack_sha256": pack_sha256.hex(),
    }
''',
    "verify_and_diff": '''class PackIntegrityError(ValueError):
    pass

def verify_pack(pack_path: Union[Path, str]) -> Dict[str, Any]:
    data = Path(pack_path).read_bytes()
    chunks, _, entries, _, _ = _parse_pack_bytes(data, decompress_chunks=True)
    by_oid = {ce.oid: ce for ce in chunks}
    for e in entries:
        total = 0
        for oid in e.chunk_oids:
            if oid not in by_oid:
                raise PackIntegrityError(f"Missing chunk OID: {oid.hex()}")
            total += by_oid[oid].raw_len
        if total != e.total_size:
            raise PackIntegrityError("Entry total_size mismatch")
    raw_bytes = sum(e.total_size for e in entries)
    stored_bytes = len(data)
    return {
        "ok": True,
        "chunks": len(chunks),
        "files": len(entries),
        "raw_bytes": raw_bytes,
        "stored_bytes": stored_bytes,
        "dedup_ratio": round(raw_bytes / max(1, stored_bytes), 3),
    }

def diff_packs(old_pack: Union[Path, str], new_pack: Union[Path, str]) -> Dict[str, Any]:
    old_chunks, _, old_entries, _, _ = _parse_pack_bytes(Path(old_pack).read_bytes(), decompress_chunks=False)
    new_chunks, _, new_entries, _, _ = _parse_pack_bytes(Path(new_pack).read_bytes(), decompress_chunks=False)
    old_map = {e.rel_path: e.chunk_oids for e in old_entries}
    new_map = {e.rel_path: e.chunk_oids for e in new_entries}
    added = sorted(p for p in new_map if p not in old_map)
    removed = sorted(p for p in old_map if p not in new_map)
    modified = sorted(p for p in old_map if p in new_map and old_map[p] != new_map[p])
    old_oids = {c.oid for c in old_chunks}
    new_oids = {c.oid for c in new_chunks}
    return {
        "added": added,
        "removed": removed,
        "modified": modified,
        "reused_chunks": len(old_oids & new_oids),
        "new_chunks": len(new_oids - old_oids),
    }
''',
}


def _extract_python_code(raw_text: str) -> str:
    py_blocks = re.findall(r"```python\s*\n(.*?)```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    if py_blocks:
        return max(py_blocks, key=len).strip()
    any_blocks = re.findall(r"```\s*\n(.*?)```", raw_text, flags=re.DOTALL)
    if any_blocks:
        return max(any_blocks, key=len).strip()
    m_open = re.search(r"```(?:python)?\s*\n(.*)", raw_text, flags=re.DOTALL | re.IGNORECASE)
    if m_open:
        return m_open.group(1).strip()
    return raw_text.strip()


def _strip_duplicate_header_imports(slot_code: str, shared_header_py: str) -> str:
    header_imports = {
        line.strip()
        for line in shared_header_py.splitlines()
        if line.strip().startswith(("import ", "from "))
    }
    kept: List[str] = []
    for line in slot_code.splitlines():
        if line.strip() in header_imports:
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def _prune_excluded_top_level_defs(slot_code: str, excluded_symbols: List[str]) -> Tuple[str, List[str]]:
    excluded_set = {s.strip() for s in excluded_symbols if s and s.strip()}
    if not excluded_set or not slot_code.strip():
        return slot_code, []
    try:
        tree = ast.parse(slot_code)
    except SyntaxError:
        return slot_code, []
    kept_segments: List[str] = []
    pruned: List[str] = []
    for stmt in tree.body:
        drop_name: Optional[str] = None
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if stmt.name in excluded_set:
                drop_name = stmt.name
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            if stmt.targets[0].id in excluded_set:
                drop_name = stmt.targets[0].id
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if stmt.target.id in excluded_set:
                drop_name = stmt.target.id
        if drop_name is not None:
            pruned.append(drop_name)
            continue
        seg = ast.get_source_segment(slot_code, stmt)
        if seg is None or not seg.strip():
            seg = ast.unparse(stmt)
        kept_segments.append(seg.rstrip())
    if not pruned:
        return slot_code, []
    return "\n\n".join(kept_segments).strip(), pruned


def _assemble_module_with_spans(
    shared_header_py: str,
    slot_results: List[Dict[str, Any]],
) -> Tuple[str, List[Tuple[int, int, str]]]:
    parts: List[str] = [shared_header_py.rstrip()]
    cur_line = len(parts[0].splitlines()) + 1
    spans: List[Tuple[int, int, str]] = []
    for sr in slot_results:
        block = f"# === SUB_NODE: {sr['slug']} ===\n{sr['slot_code_py'].strip()}"
        n_lines = len(block.splitlines())
        start_line = cur_line + 1  # blank separator line before block
        end_line = start_line + n_lines - 1
        spans.append((start_line, end_line, str(sr["slug"])))
        parts.append(block)
        cur_line = end_line
    assembled = "\n\n".join(parts) + "\n"
    return assembled, spans


def _unwrap_chunk(item: Any) -> bytes:
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], (bytes, bytearray)):
        return bytes(item[1])
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    raise TypeError(f"Unexpected chunk type: {type(item).__name__}")


def _owner_for_line(lineno: int, spans: List[Tuple[int, int, str]]) -> Optional[str]:
    for start, end, slug in spans:
        if start <= lineno <= end:
            return slug
    return None


def _run_deterministic_10_check(
    assembled_module_py: str,
    spans: List[Tuple[int, int, str]],
    slot_results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Execute the 10-test CHECK suite and attribute each failure to its owning sub_node."""
    symbol_owner: Dict[str, str] = {}
    for sr in slot_results:
        for sym in sr.get("owned_symbols") or []:
            symbol_owner[str(sym)] = str(sr["slug"])

    try:
        tree = ast.parse(assembled_module_py, filename="cas_pack.py")
        stdlib = sys.stdlib_module_names
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] not in stdlib:
                        raise RuntimeError(f"Non-stdlib import: {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] not in stdlib:
                    raise RuntimeError(f"Non-stdlib import-from: {node.module}")
    except Exception as exc:
        lineno = getattr(exc, "lineno", None)
        owner = _owner_for_line(int(lineno), spans) if lineno else "pack_io"
        return {
            "all_passed": False,
            "passed_count": 0,
            "total_count": 10,
            "test_results": [
                {"name": tname, "passed": False, "error": f"{type(exc).__name__}: {exc}", "attributed_sub_node": owner or TEST_TO_SUBNODE[tname], "traceback": ""}
                for tname in TEST_TO_SUBNODE
            ],
            "failing_sub_nodes": [owner or "pack_io"],
            "test_lines": [f"FAIL {tname}: {type(exc).__name__}: {exc}" for tname in TEST_TO_SUBNODE],
        }

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        mod_path = tmp / "cas_pack.py"
        mod_path.write_text(assembled_module_py, encoding="utf-8")
        sys.modules.pop("cas_pack_stage4", None)
        spec_mod = importlib.util.spec_from_file_location("cas_pack_stage4", mod_path)
        assert spec_mod and spec_mod.loader
        mod = importlib.util.module_from_spec(spec_mod)
        sys.modules["cas_pack_stage4"] = mod
        try:
            spec_mod.loader.exec_module(mod)
        except Exception as exc:
            tb_list = traceback.extract_tb(exc.__traceback__)
            cas_frames = [f for f in tb_list if f.filename == str(mod_path)]
            owner = _owner_for_line(cas_frames[-1].lineno, spans) if cas_frames else "pack_io"
            return {
                "all_passed": False,
                "passed_count": 0,
                "total_count": 10,
                "test_results": [
                    {"name": tname, "passed": False, "error": f"ImportError: {exc}", "attributed_sub_node": owner or TEST_TO_SUBNODE[tname], "traceback": ""}
                    for tname in TEST_TO_SUBNODE
                ],
                "failing_sub_nodes": [owner or "pack_io"],
                "test_lines": [f"FAIL {tname}: {type(exc).__name__}: {exc}" for tname in TEST_TO_SUBNODE],
            }

        missing = [sym for sym in REQUIRED_CANVAS_SYMBOLS if not hasattr(mod, sym)]
        if missing:
            owners = sorted({symbol_owner.get(sym, "pack_io") for sym in missing})
            return {
                "all_passed": False,
                "passed_count": 0,
                "total_count": 10,
                "test_results": [
                    {"name": tname, "passed": False, "error": f"Missing symbols: {missing}", "attributed_sub_node": owners[0], "traceback": ""}
                    for tname in TEST_TO_SUBNODE
                ],
                "failing_sub_nodes": owners,
                "test_lines": [f"FAIL {tname}: Missing symbols: {missing}" for tname in TEST_TO_SUBNODE],
            }

        def _t_constants_and_dataclasses() -> None:
            assert mod.GLOBAL_ENDIAN_AND_MAGIC == b"CASPK\x00\x01\x00", "bad GLOBAL_ENDIAN_AND_MAGIC"
            assert mod.MASK64 == (1 << 64) - 1, "bad MASK64"
            assert mod.GEAR_SEED == 0x9E3779B97F4A7C15, "bad GEAR_SEED"
            assert mod.MIN_CHUNK == 4096, "bad MIN_CHUNK"
            assert mod.AVG_CHUNK == 16384, "bad AVG_CHUNK"
            assert mod.MAX_CHUNK == 65536, "bad MAX_CHUNK"
            assert mod.READ_BLOCK == 1 << 20, "bad READ_BLOCK"
            assert mod.FLAG_RAW == 0x00, "bad FLAG_RAW"
            assert mod.FLAG_ZLIB == 0x01, "bad FLAG_ZLIB"
            assert issubclass(mod.PackIntegrityError, ValueError), "PackIntegrityError must subclass ValueError"
            assert dataclasses.is_dataclass(mod.ChunkEntry), "ChunkEntry must be dataclass"
            assert dataclasses.is_dataclass(mod.ManifestEntry), "ManifestEntry must be dataclass"
            ce = mod.ChunkEntry(b"a" * 32, 3, 3, mod.FLAG_RAW, b"abc")
            me = mod.ManifestEntry("a/b.txt", 0o644, 123, 3, (b"a" * 32,))
            for obj in (ce, me):
                try:
                    setattr(obj, next(iter(dataclasses.fields(obj))).name, None)
                    raise AssertionError(f"{type(obj).__name__} must be frozen")
                except (dataclasses.FrozenInstanceError, AttributeError):
                    pass

        def _t_gear_table_and_mask() -> None:
            t1 = mod.gear_table()
            t2 = mod.gear_table(mod.GEAR_SEED)
            rng = random.Random(0x9E3779B97F4A7C15)
            expected = [rng.getrandbits(64) for _ in range(256)]
            assert isinstance(t1, list) and len(t1) == 256, "gear_table length != 256"
            assert t1 == t2 == expected, "gear_table mismatch against golden-ratio seed PRNG"
            assert mod.mask_for_average(16384) == 0x3FFF, f"mask_for_average(16384)={mod.mask_for_average(16384)}"

        def _t_fixed_and_cdc_reassembly() -> None:
            rng = random.Random(42)
            data = rng.randbytes(140_000)
            fixed = [_unwrap_chunk(c) for c in mod.iter_fixed(io.BytesIO(data), 4096)]
            assert b"".join(fixed) == data, "iter_fixed reassembly mismatch"
            assert all(len(c) == 4096 for c in fixed[:-1]), "iter_fixed non-final chunk size != 4096"
            cdc1 = list(mod.iter_cdc(io.BytesIO(data)))
            cdc2 = list(mod.iter_cdc(io.BytesIO(data)))
            assert cdc1 == cdc2, "iter_cdc not deterministic"
            assert len(cdc1) >= 2, "iter_cdc did not split 140KB payload"
            off_expected = 0
            for idx, item in enumerate(cdc1):
                assert isinstance(item, tuple) and len(item) == 2, "iter_cdc must emit (offset, bytes)"
                off, chunk = item
                assert off == off_expected, f"offset mismatch {off} != {off_expected}"
                assert isinstance(chunk, (bytes, bytearray))
                if idx < len(cdc1) - 1:
                    assert mod.MIN_CHUNK <= len(chunk) <= mod.MAX_CHUNK, f"chunk len {len(chunk)} out of bounds"
                off_expected += len(chunk)
            assert b"".join(c for _, c in cdc1) == data, "iter_cdc reassembly mismatch"
            for bad_args in ((0, 4096, 8192), (8192, 4096, 16384), (4096, 32768, 16384)):
                try:
                    list(mod.iter_cdc(io.BytesIO(b"abc"), *bad_args))
                    raise AssertionError(f"iter_cdc failed to raise ValueError for {bad_args}")
                except ValueError:
                    pass
            cd = [_unwrap_chunk(c) for c in mod.iter_content_defined(io.BytesIO(data))]
            assert b"".join(cd) == data, "iter_content_defined reassembly mismatch"

        def _t_write_read_roundtrip() -> None:
            rng = random.Random(99)
            files = {
                "a/hello.txt": b"hello cas_pack\n" * 400,
                "b/rand.bin": rng.randbytes(48_000),
                "c/empty.bin": b"",
            }
            p = tmp / "roundtrip.caspk"
            wmeta = mod.write_pack(p, files, mtime_ns=1700000000000000000)
            assert isinstance(wmeta, dict) and len(str(wmeta.get("manifest_oid", ""))) == 64
            raw = p.read_bytes()
            assert len(raw) >= 52, "pack too small"
            assert raw[:8] == b"CASPK\x00\x01\x00", "bad header magic"
            assert hashlib.sha256(raw[:-32]).digest() == raw[-32:], "bad 32-byte footer SHA-256"
            res = mod.read_pack(p)
            assert isinstance(res, tuple) and len(res) == 2, "read_pack must return (files_map, meta)"
            got_files, rmeta = res
            assert got_files == files, "round-trip files_map mismatch"
            assert isinstance(rmeta, dict)

        def _t_dedup_and_zlib_threshold() -> None:
            big_rep = (b"COMPRESSIBLE_BLOCK_0123456789ABCDEF_" * 1024)
            files_dup = {"dup1.bin": big_rep, "dup2.bin": big_rep}
            files_one = {"dup1.bin": big_rep}
            p_dup = tmp / "dup.caspk"
            p_one = tmp / "one.caspk"
            m_dup = mod.write_pack(p_dup, files_dup, mtime_ns=1)
            m_one = mod.write_pack(p_one, files_one, mtime_ns=1)
            assert m_dup["chunks"] == m_one["chunks"], "deduplication failed for identical files"
            assert p_dup.stat().st_size < len(big_rep), "zlib compression not applied on compressible chunks"
            tiny = os.urandom(32)
            p_tiny = tmp / "tiny.caspk"
            mod.write_pack(p_tiny, {"tiny.bin": tiny}, mtime_ns=1)
            got_tiny, _ = mod.read_pack(p_tiny)
            assert got_tiny == {"tiny.bin": tiny}

        def _t_canonical_manifest_determinism() -> None:
            b1 = b"alpha" * 5000
            b2 = b"omega" * 5000
            p1 = tmp / "det1.caspk"
            p2 = tmp / "det2.caspk"
            m1 = mod.write_pack(p1, {"z/last.txt": b1, "a/first.txt": b2}, mtime_ns=123456789)
            m2 = mod.write_pack(p2, {"a/first.txt": b2, "z/last.txt": b1}, mtime_ns=123456789)
            assert m1["manifest_oid"] == m2["manifest_oid"], "manifest_oid not canonical across input order"
            assert p1.read_bytes() == p2.read_bytes(), "pack bytes not deterministic across input order"

        def _t_path_validation() -> None:
            bad_paths = ["", "/abs/path", "win\\path", "nul\x00byte", "../escape", "a/./b"]
            for bp in bad_paths:
                try:
                    mod.write_pack(tmp / "bad_path.caspk", {bp: b"x"}, mtime_ns=1)
                    raise AssertionError(f"write_pack failed to reject invalid rel_path {bp!r}")
                except ValueError:
                    pass

        def _t_integrity_errors() -> None:
            p = tmp / "valid.caspk"
            mod.write_pack(p, {"f.bin": b"integrity test payload" * 500}, mtime_ns=1)
            raw = bytearray(p.read_bytes())
            cases = [
                ("bad_magic", b"BADMG" + raw[5:]),
                ("truncated_short", raw[:40]),
                ("truncated_mid", raw[:-10]),
                ("trailing_bytes", raw + b"\x00\xff"),
                ("bit_flip_body", raw[:14] + bytes([raw[14] ^ 0xFF]) + raw[15:]),
            ]
            body_corrupt = bytearray(raw[:-32])
            body_corrupt[20] ^= 0x55
            signed_corrupt = bytes(body_corrupt) + hashlib.sha256(body_corrupt).digest()
            cases.append(("corrupt_chunk_with_valid_footer", signed_corrupt))
            for cname, bad_bytes in cases:
                bp = tmp / f"bad_{cname}.caspk"
                bp.write_bytes(bad_bytes)
                try:
                    mod.read_pack(bp)
                    raise AssertionError(f"read_pack did not raise PackIntegrityError for {cname}")
                except mod.PackIntegrityError:
                    pass

        def _t_verify_pack() -> None:
            p = tmp / "ver.caspk"
            rep_data = b"VERIFY_BLOCK_" * 4000
            mod.write_pack(p, {"a.bin": rep_data, "b.bin": rep_data}, mtime_ns=1)
            v = mod.verify_pack(p)
            for k in ("ok", "chunks", "files", "raw_bytes", "stored_bytes", "dedup_ratio"):
                assert k in v, f"verify_pack missing key {k}"
            assert v["ok"] is True
            assert v["files"] == 2
            assert v["raw_bytes"] == len(rep_data) * 2
            assert v["dedup_ratio"] == round(v["raw_bytes"] / max(1, v["stored_bytes"]), 3)
            p_trail = tmp / "ver_trail.caspk"
            p_trail.write_bytes(p.read_bytes() + b"JUNK")
            try:
                mod.verify_pack(p_trail)
                raise AssertionError("verify_pack failed to reject trailing bytes")
            except mod.PackIntegrityError:
                pass

        def _t_diff_packs() -> None:
            rng = random.Random(777)
            keep = rng.randbytes(40_000)
            mod_a = rng.randbytes(40_000)
            mod_b = rng.randbytes(40_000)
            rem = rng.randbytes(20_000)
            add = rng.randbytes(20_000)
            p_old = tmp / "old.caspk"
            p_new = tmp / "new.caspk"
            mod.write_pack(p_old, {"keep.bin": keep, "mod.bin": mod_a, "del.bin": rem}, mtime_ns=1)
            mod.write_pack(p_new, {"keep.bin": keep, "mod.bin": mod_b, "add.bin": add}, mtime_ns=2)
            d = mod.diff_packs(p_old, p_new)
            assert d["added"] == ["add.bin"], f"added={d.get('added')}"
            assert d["removed"] == ["del.bin"], f"removed={d.get('removed')}"
            assert d["modified"] == ["mod.bin"], f"modified={d.get('modified')}"
            assert d["reused_chunks"] >= 1, f"reused_chunks={d.get('reused_chunks')}"
            assert d["new_chunks"] >= 1, f"new_chunks={d.get('new_chunks')}"

        tests = [
            ("test_constants_and_dataclasses", _t_constants_and_dataclasses),
            ("test_gear_table_and_mask", _t_gear_table_and_mask),
            ("test_fixed_and_cdc_reassembly", _t_fixed_and_cdc_reassembly),
            ("test_write_read_roundtrip", _t_write_read_roundtrip),
            ("test_dedup_and_zlib_threshold", _t_dedup_and_zlib_threshold),
            ("test_canonical_manifest_determinism", _t_canonical_manifest_determinism),
            ("test_path_validation", _t_path_validation),
            ("test_integrity_errors", _t_integrity_errors),
            ("test_verify_pack", _t_verify_pack),
            ("test_diff_packs", _t_diff_packs),
        ]

        test_results: List[Dict[str, Any]] = []
        test_lines: List[str] = []
        failing_sub_nodes_order: List[str] = []
        passed_count = 0

        for tname, tfn in tests:
            default_owner = TEST_TO_SUBNODE[tname]
            try:
                tfn()
                passed_count += 1
                test_lines.append(f"PASS {tname}")
                test_results.append({
                    "name": tname,
                    "passed": True,
                    "error": "",
                    "attributed_sub_node": default_owner,
                    "traceback": "",
                })
            except Exception as exc:
                tb_frames = traceback.extract_tb(exc.__traceback__)
                cas_frames = [f for f in tb_frames if f.filename == str(mod_path)]
                attributed = default_owner
                if cas_frames:
                    frame_owner = _owner_for_line(cas_frames[-1].lineno, spans)
                    if frame_owner is not None:
                        attributed = frame_owner
                tb_str = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
                err_str = f"{type(exc).__name__}: {exc}"
                test_lines.append(f"FAIL {tname} [owner={attributed}]: {err_str}")
                test_results.append({
                    "name": tname,
                    "passed": False,
                    "error": err_str,
                    "attributed_sub_node": attributed,
                    "traceback": tb_str[-1400:],
                })
                if attributed not in failing_sub_nodes_order:
                    failing_sub_nodes_order.append(attributed)

        return {
            "all_passed": passed_count == len(tests),
            "passed_count": passed_count,
            "total_count": len(tests),
            "test_results": test_results,
            "failing_sub_nodes": failing_sub_nodes_order,
            "test_lines": test_lines,
        }


def _extract_subnode_spec_slice(
    raw_spec_text: str,
    scaffold_text: str,
    slug: str,
    owned_symbols: List[str],
    max_chars: int = 2400,
) -> str:
    keywords = list(SLOT_DOMAIN_KEYWORDS.get(slug, ())) + list(owned_symbols)
    blocks = [b.strip() for b in raw_spec_text.split("\n\n") if b.strip()]
    scored: List[Tuple[int, int, str]] = []
    for idx, blk in enumerate(blocks):
        low = blk.lower()
        hits = sum(2 if sym in blk else (1 if sym.lower() in low else 0) for sym in keywords)
        if hits > 0:
            scored.append((hits, idx, blk))
    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen = sorted(idx for _, idx, _ in scored[:7])
    excerpt = "\n\n".join(blocks[i] for i in chosen).strip() or raw_spec_text[:1800]
    if scaffold_text and "## Matched `SUPPORT_factoid_leaves.md` Excerpts" in scaffold_text:
        sc = scaffold_text.split("## Matched `SUPPORT_factoid_leaves.md` Excerpts", 1)[1].strip()
        excerpt = f"{excerpt}\n\n[SCAFFOLD]\n{sc}"
    return excerpt[:max_chars]


def _run_lab_d1_and_service(
    wrapped: Any,
    recorder: LiveMindStreamRecorder,
    tick: int,
    round_idx: int,
    check_res: Dict[str, Any],
    failing_sub_nodes: List[str],
) -> Tuple[Dict[str, Any], str, str, str]:
    """Run lab_module Trinity (state, context, d=1 Digestion Pyramid) + Service Core ([FEEDBACK] or [VERDICT])."""
    report_body = (
        f"[CHECK_ROUND {round_idx}]\n"
        f"score: {check_res['passed_count']}/{check_res['total_count']} ALL_PASSED={check_res['all_passed']}\n"
        f"failing_sub_nodes: {', '.join(failing_sub_nodes) if failing_sub_nodes else 'none'}\n"
        + "\n".join(check_res["test_lines"])
    )
    sections = [report_body[:3200]]
    if len(report_body) > 3200:
        sections.append(report_body[1600:4800])

    state_out = wrapped.complete(
        "lab_module.state",
        "You are lab_module State Core. Track deterministic CHECK score and failing sub_nodes in 2 concise bullets.",
        report_body[:2400],
        max_new_tokens=200,
    )
    ctx_out = wrapped.complete(
        "lab_module.context",
        "You are lab_module Context Core. Summarize sub_node attribution invariants in 2 bullets.",
        report_body[:2400],
        max_new_tokens=200,
    )

    local_up: List[str] = []
    for idx, sec in enumerate(sections):
        local_up.append(
            wrapped.complete(
                "local_mixer",
                "Summarize CHECK test pass/fail lines and exact failing sub_node assertions.",
                f"[CHECK Section {idx + 1}/{len(sections)}]\n{sec}",
                max_new_tokens=260,
            )
        )
    global_apex = wrapped.complete(
        "global_mixer",
        "Synthesize global CHECK verification verdict and failing sub_node attribution.",
        "\n\n".join(local_up)[:3200],
        max_new_tokens=260,
    )
    global_down = wrapped.complete(
        "global_infuser",
        "Project CHECK diagnosis back onto individual sub_nodes without touching green sub_nodes.",
        global_apex[:2000],
        max_new_tokens=220,
    )
    local_down: List[str] = []
    for idx, lu in enumerate(local_up):
        local_down.append(
            wrapped.complete(
                "local_infuser",
                "Emit exact actionable failure diagnosis for attributed sub_nodes.",
                f"[GLOBAL]\n{global_down[:1000]}\n\n[LOCAL]\n{lu[:1200]}",
                max_new_tokens=220,
            )
        )

    recorder.pyramid_shapes[f"lab_module_round_{round_idx}"] = {
        "K": len(sections),
        "local_depth": 1,
        "global_depth": 1,
        "local_up": [len(local_up)],
        "global_up": [1],
        "global_down": [1],
        "local_down": [len(local_down)],
    }

    if check_res["all_passed"]:
        svc_prompt = (
            f"ALL_PASSED=True\n"
            f"All {check_res['passed_count']}/{check_res['total_count']} deterministic CHECK tests passed.\n"
            f"[LAB DIGEST]\n{global_apex[:1500]}\n\n"
            "Emit a crisp [VERDICT] (lab_module -> executive_module) confirming 10/10 PASS and settled sub_nodes."
        )
        svc_sys = "You are lab_module.service. Emit [VERDICT] confirming 10/10 PASS with NEXT_RECEIVER: executive_module."
    else:
        fail_details = "\n".join(
            f"- {tr['name']} (owner={tr['attributed_sub_node']}): {tr['error']}"
            for tr in check_res["test_results"]
            if not tr["passed"]
        )
        svc_prompt = (
            f"ALL_PASSED=False ({check_res['passed_count']}/{check_res['total_count']})\n"
            f"ATTRIBUTED_FAILING_SUB_NODES: {', '.join(failing_sub_nodes)}\n"
            f"[FAILURES]\n{fail_details[:1800]}\n\n"
            f"[LAB DIGEST]\n{global_apex[:1200]}\n\n"
            "Emit a crisp [FEEDBACK] (lab_module -> coder_module) naming ONLY the failing sub_nodes above and exact fixes needed."
        )
        svc_sys = "You are lab_module.service. Emit [FEEDBACK] naming only failing sub_nodes with NEXT_RECEIVER: coder_module."

    svc_out = wrapped.complete("lab_module.service", svc_sys, svc_prompt, max_new_tokens=360)
    pyr_layers = {
        "sections": sections,
        "local_up": [local_up],
        "global_up": [[global_apex]],
        "global_down": [[global_down]],
        "local_down": [local_down],
    }
    return pyr_layers, state_out, ctx_out, svc_out


def main() -> int:
    use_mock = "--mock" in sys.argv
    max_repairs = MAX_REPAIRS
    api_url = COLAB_URL
    args = sys.argv[1:]
    for idx, arg in enumerate(args):
        if arg.startswith("http"):
            api_url = arg
        elif arg == "--max-repairs" and idx + 1 < len(args):
            max_repairs = max(0, int(args[idx + 1]))
        elif arg.startswith("--max-repairs="):
            max_repairs = max(0, int(arg.split("=", 1)[1]))

    input_trace_path = MOCK_INPUT_TRACE_PATH if use_mock else LIVE_INPUT_TRACE_PATH
    source_rcg_ws = MOCK_SOURCE_RCG_WORKSPACE if use_mock else LIVE_SOURCE_RCG_WORKSPACE
    rcg_target = MOCK_RCG_WORKSPACE if use_mock else LIVE_RCG_WORKSPACE
    out_trace_path = MOCK_OUT_TRACE_PATH if use_mock else LIVE_OUT_TRACE_PATH

    for p in (SPEC_PATH, input_trace_path, source_rcg_ws / "Planning" / "SUPPORT_shared_interface_header.py"):
        if not p.exists():
            raise FileNotFoundError(f"Missing required Stage 3 input: {p}")

    raw_spec_text = SPEC_PATH.read_text(encoding="utf-8")
    stage3_trace = json.loads(input_trace_path.read_text(encoding="utf-8"))
    shared_header_py = (source_rcg_ws / "Planning" / "SUPPORT_shared_interface_header.py").read_text(encoding="utf-8")

    slot_results: List[Dict[str, Any]] = []
    for sr in stage3_trace.get("slot_results") or []:
        sr_copy = dict(sr)
        slot_file = source_rcg_ws / "Planning" / str(sr_copy["folder"]) / "SUPPORT_slot_code.py"
        if slot_file.is_file():
            sr_copy["slot_code_py"] = slot_file.read_text(encoding="utf-8")
        scaffold_file = source_rcg_ws / "Planning" / str(sr_copy["folder"]) / "SUPPORT_co_node_scaffold.md"
        sr_copy["scaffold_text"] = scaffold_file.read_text(encoding="utf-8") if scaffold_file.is_file() else ""
        slot_results.append(sr_copy)

    if len(slot_results) != 4:
        raise RuntimeError(f"Expected 4 sub_node slots from Stage 3, found {len(slot_results)}")

    if use_mock:
        backend: Any = MockStage4Backend()
        model_label = "MockStage4Backend"
    else:
        raw_backend = QwenBackend(
            api_url=api_url,
            bridge_auth=COLAB_BRIDGE_AUTH,
            model_name=MODEL_NAME,
            gpu_batch_size=1,
            max_concurrency=1,
        )
        backend = CachedStage4Backend(raw_backend, LLM_CACHE_PATH)
        model_label = MODEL_NAME

    run_id = f"stage4_lab_rcg_{'mock' if use_mock else 'live'}_{int(time.time())}"
    print(
        f"[TOWER_PLAN] stage=4 mode={'mock' if use_mock else 'live'} model={model_label} "
        f"slots={len(slot_results)} max_repairs={max_repairs} source_ws={source_rcg_ws.name}",
        flush=True,
    )

    recorder = LiveMindStreamRecorder(
        run_id=run_id,
        title=f"Stage 4 · lab_module CHECK + Surgical SubNode Repair ({model_label})",
        model=model_label,
        enabled=True,
    )
    recorder.sub_modules["coder_module"] = [f"slot_{s['slug']}" for s in slot_results]
    recorder.sub_modules["lab_module"] = ["check_runner", "sub_node_attributor", "d1_pyramid", "service_core"]
    recorder.start(total_calls_est=20)

    sitrep_in = ((stage3_trace.get("outputs") or {}).get("service_output") or "Stage 3 SITREP").strip()
    recorder.record_pathway(3, "coder_module", "lab_module", "service", len(sitrep_in), sitrep_in, doc_form="SITREP")

    tracker = _LiveProgressTracker(max_ticks=max_repairs + 2, recorder=recorder)
    wrapped = _ProgressBackendProxy(backend, tracker)
    orig_complete = wrapped.complete
    call_counter = 0
    call_bar = tqdm(total=20, desc="Stage 4 Calls", unit="call") if tqdm is not None else None

    def _logging_complete(role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 512) -> str:
        nonlocal call_counter
        t0 = time.monotonic()
        resp = orig_complete(role, system_prompt, user_prompt, max_new_tokens=max_new_tokens)
        elapsed = time.monotonic() - t0
        call_counter += 1
        est_total = max(20, call_counter)
        if call_bar is not None:
            if call_counter > call_bar.total:
                call_bar.total = call_counter
            call_bar.update(1)
            call_bar.set_postfix_str(f"{role} {elapsed:.1f}s")
        print(
            f"[TOWER_PROGRESS {call_counter}/{est_total} calls] role={role} dt={elapsed:.2f}s "
            f"in={len(user_prompt)}c out={len(resp)}c",
            flush=True,
        )
        return resp

    wrapped.complete = _logging_complete  # type: ignore[method-assign]

    check_passes: List[Dict[str, Any]] = []
    repair_history: List[Dict[str, Any]] = []
    sub_node_audits: Dict[str, Dict[str, Any]] = {
        str(sr["slug"]): {
            "passed": False,
            "repaired": False,
            "repair_rounds": [],
            "tests": [t for t, owner in TEST_TO_SUBNODE.items() if owner == sr["slug"]],
        }
        for sr in slot_results
    }

    t_start = time.monotonic()
    finished_cleanly = False
    final_verdict_text = ""
    final_lab_state = ""
    final_lab_ctx = ""
    last_pyr_layers: Dict[str, Any] = {}
    assembled_module_py = ""

    try:
        for round_idx in range(1, max_repairs + 2):
            tick = 2 + round_idx
            tracker.start_module(tick, "lab_module", 1)
            assembled_module_py, spans = _assemble_module_with_spans(shared_header_py, slot_results)
            check_res = _run_deterministic_10_check(assembled_module_py, spans, slot_results)
            failing_nodes = list(check_res["failing_sub_nodes"])
            tracker.set_tests(f"{check_res['passed_count']}/{check_res['total_count']} {'PASS' if check_res['all_passed'] else 'FAIL'}")

            print(
                f"[TOWER_STEP] round={round_idx} module=lab_module score={check_res['passed_count']}/{check_res['total_count']} "
                f"failing_sub_nodes={failing_nodes}",
                flush=True,
            )

            pyr_layers, lab_state, lab_ctx, svc_out = _run_lab_d1_and_service(
                wrapped, recorder, tick, round_idx, check_res, failing_nodes
            )
            last_pyr_layers = pyr_layers
            final_lab_state = lab_state
            final_lab_ctx = lab_ctx

            for slug in sub_node_audits:
                owned_tests = sub_node_audits[slug]["tests"]
                node_failed = (slug in failing_nodes) or any(
                    (not tr["passed"]) and (tr["name"] in owned_tests and tr["attributed_sub_node"] == slug)
                    for tr in check_res["test_results"]
                )
                sub_node_audits[slug]["passed"] = not node_failed

            pass_record: Dict[str, Any] = {
                "round": round_idx,
                "passed_count": check_res["passed_count"],
                "total_count": check_res["total_count"],
                "all_passed": check_res["all_passed"],
                "failing_sub_nodes": failing_nodes,
                "repaired_slugs": [],
                "test_lines": list(check_res["test_lines"]),
                "test_results": list(check_res["test_results"]),
                "feedback_text": svc_out,
            }
            check_passes.append(pass_record)

            if check_res["all_passed"]:
                final_verdict_text = svc_out
                out_msg = Message(
                    sender="lab_module",
                    receiver="executive_module",
                    kind="service",
                    doc_form="VERDICT",
                    response_recipients=["lab_module", "output_module"],
                    suggested_contacts=["executive_module", "output_module"],
                    payload=f"[VERDICT]\n{svc_out}\n\n```python\n{assembled_module_py.rstrip()}\n```",
                    tick=tick,
                )
                recorder.record_pathway(tick, out_msg.sender, out_msg.receiver, out_msg.kind, len(out_msg.payload), out_msg.payload, doc_form="VERDICT")
                tracker.finish_module()
                break

            out_fb = Message(
                sender="lab_module",
                receiver="coder_module",
                kind="feedback",
                doc_form="FEEDBACK",
                response_recipients=["lab_module"],
                suggested_contacts=["coder_module"],
                payload=svc_out,
                tick=tick,
            )
            recorder.record_pathway(tick, out_fb.sender, out_fb.receiver, out_fb.kind, len(out_fb.payload), out_fb.payload, doc_form="FEEDBACK")
            tracker.finish_module()

            if round_idx > max_repairs:
                print(f"[WARN] Max repairs ({max_repairs}) exhausted at {check_res['passed_count']}/{check_res['total_count']}", flush=True)
                final_verdict_text = svc_out
                break

            # Surgical sub_node-only slot repair in coder_module
            tracker.start_module(tick, "coder_module", 1)
            repaired_here: List[str] = []
            for s_idx, sr in enumerate(slot_results):
                slug = str(sr["slug"])
                if slug not in failing_nodes:
                    print(f"[SURGICAL_SKIP] sub_node={slug} is GREEN — left byte-for-byte untouched", flush=True)
                    continue

                desk_name = f"coder_module.slot_{slug}"
                owned = list(sr["owned_symbols"])
                required_owned = owned + [s for s in SLOT_REQUIRED_HELPERS.get(slug, []) if s not in owned]
                excluded = list(sr["co_node_excluded_symbols"])
                max_tok = SLOT_TOKEN_BUDGETS.get(slug, 950)
                attr_failures = []
                for tr in check_res["test_results"]:
                    if (not tr["passed"]) and tr["attributed_sub_node"] == slug:
                        tb_tail = " | ".join(line.strip() for line in tr["traceback"].strip().splitlines()[-2:] if line.strip())
                        attr_failures.append(f"- {tr['name']}: {tr['error']} [{tb_tail[:180]}]")
                fail_txt = "\n".join(attr_failures)[: (350 if slug == "pack_io" else 1100)]
                contract_hint = SLOT_CONTRACT_HINTS.get(slug, "")
                compact_header = "\n".join(
                    line for line in shared_header_py.splitlines()
                    if (not line.lstrip().startswith("#") if slug == "pack_io" else (not line.startswith("#   ") or slug in line or any(k in line for k in ("GLOBAL_", "ChunkEntry", "ManifestEntry", "PackIntegrityError", "_parse_pack_bytes", "iter_cdc"))))
                )
                prior_code = sr["slot_code_py"][: (250 if slug == "pack_io" else 1800)]
                if slug == "gear_cdc":
                    prior_code = "# (omitted buggy prior code that called buf.clear() before offset += len(chunk); write fresh iter_cdc advancing offset += len(chunk) BEFORE resetting buf!)"

                base_prompt = (
                    f"SURGICAL REPAIR of ONLY `sub_node` `{slug}` (pure Python stdlib, compact code).\n"
                    f"OWNED_SYMBOLS: {', '.join(required_owned)}\n"
                    f"CO_NODE_EXCLUDED_SYMBOLS: {', '.join(excluded)}\n"
                    f"EXACT_SLOT_CONTRACT: {contract_hint}\n"
                    f"RULES:\n"
                    f"1. Define ALL OWNED_SYMBOLS.\n"
                    f"2. NEVER redefine CO_NODE_EXCLUDED_SYMBOLS.\n"
                    f"3. Do NOT repeat stdlib imports from Shared Interface Header.\n"
                    f"4. Return ONLY ONE ```python ... ``` block (no docstrings/comments).\n\n"
                    f"[LAB FEEDBACK]\n{svc_out[: (150 if slug == 'pack_io' else 300)]}\n\n"
                    f"[FAILING CHECKS FOR {slug}]\n{fail_txt}\n\n"
                    f"[PRIOR FAILING SLOT CODE FOR {slug}]\n```python\n{prior_code}\n```\n\n"
                    f"[FROZEN SHARED INTERFACE HEADER]\n{compact_header}\n"
                )
                if len(base_prompt) >= 7500:
                    raise AssertionError(f"Repair prompt for {slug} exceeded 7500 chars: {len(base_prompt)}")
                print(f"[REPAIR_PROMPT] round={round_idx} sub_node={slug} prompt_len={len(base_prompt)}", flush=True)
                sys_prompt = f"You are {desk_name} in coder_module. Fix sub_node `{slug}` cleanly inside one ```python ... ``` block."

                cur_prompt = base_prompt
                best_code = sr["slot_code_py"]
                best_diag = ""
                ast_ok = False
                attempts = 0
                for attempt in range(1, MAX_AST_RETRIES + 2):
                    attempts = attempt
                    raw_reply = wrapped.complete(desk_name, sys_prompt, cur_prompt, max_new_tokens=max_tok)
                    stripped = _strip_duplicate_header_imports(_extract_python_code(raw_reply), shared_header_py)
                    candidate, pruned = _prune_excluded_top_level_defs(stripped, excluded)
                    ok, diag, defined_names = fmm.validate_slot_ast_gate(
                        shared_header_py=shared_header_py,
                        slot_code_py=candidate,
                        owned_symbols=required_owned,
                        co_node_excluded_symbols=excluded,
                    )
                    best_diag = diag
                    print(f"[REPAIR_AST] round={round_idx} sub_node={slug} attempt={attempt} ok={ok} pruned={pruned} diag={diag}", flush=True)
                    if ok:
                        best_code = candidate
                        ast_ok = True
                        sr["defined_symbols"] = defined_names
                        break
                    cur_prompt = (
                        f"{base_prompt[:7000]}\n\n[AST REPAIR attempt {attempt + 1}]\n"
                        f"Previous candidate failed validate_slot_ast_gate: {diag}\n"
                        f"Previous:\n```python\n{candidate[:1200]}\n```\nOutput one valid ```python ... ``` block."
                    )[:MAX_PROMPT_CHARS]

                if not ast_ok:
                    raise RuntimeError(f"Surgical repair of {slug} failed AST gate: {best_diag}")

                sr["slot_code_py"] = best_code
                sr["line_count"] = len(best_code.splitlines())
                sr["attempts"] = int(sr.get("attempts", 1)) + attempts
                repaired_here.append(slug)
                sub_node_audits[slug]["repaired"] = True
                sub_node_audits[slug]["repair_rounds"].append(round_idx)

            pass_record["repaired_slugs"] = repaired_here
            repair_history.append({"round": round_idx, "repaired_slugs": repaired_here})

            assembled_module_py, _ = _assemble_module_with_spans(shared_header_py, slot_results)
            ast.parse(assembled_module_py)
            sitrep_msg = Message(
                sender="coder_module",
                receiver="lab_module",
                kind="service",
                doc_form="SITREP",
                response_recipients=["coder_module"],
                suggested_contacts=["lab_module"],
                payload=f"[SITREP round={round_idx}] Surgically repaired sub_nodes: {', '.join(repaired_here)}",
                tick=tick,
            )
            recorder.record_pathway(tick, sitrep_msg.sender, sitrep_msg.receiver, sitrep_msg.kind, len(sitrep_msg.payload), sitrep_msg.payload, doc_form="SITREP")
            tracker.finish_module()

        stage4_info = PlanPlanRCGWorkspace(rcg_target).materialize_stage4_lab_check(
            source_workspace=source_rcg_ws,
            shared_header_py=shared_header_py,
            slot_results=slot_results,
            assembled_module_py=assembled_module_py,
            check_passes=check_passes,
            sub_node_audits=sub_node_audits,
            verdict_text=final_verdict_text,
        )
        recorder.finish("completed" if check_passes[-1]["all_passed"] else "partial")
        finished_cleanly = True
    finally:
        if not finished_cleanly:
            recorder.finish("error")
        tracker.finish_module()
        tracker.close(final_ticks=max_repairs + 2)
        if call_bar is not None:
            call_bar.close()

    wall_s = round(time.monotonic() - t_start, 3)
    final_cp = check_passes[-1]
    base_metadata: Dict[str, Any] = {
        "run_id": run_id,
        "stage": "stage4_lab_rcg",
        "mode": "mock" if use_mock else "live",
        "module_name": "lab_module",
        "tick": 2 + len(check_passes),
        "model_name": model_label,
        "wall_time_s": wall_s,
        "total_calls": call_counter,
        "local_depth": 1,
        "local_depth_used": 1,
        "global_depth_used": 1,
        "final_score": f"{final_cp['passed_count']}/{final_cp['total_count']}",
        "all_passed": bool(final_cp["all_passed"]),
        "repair_rounds": len(repair_history),
        "repaired_sub_nodes": sorted({s for rh in repair_history for s in rh["repaired_slugs"]}),
        "in_sender": "coder_module",
        "in_doc_form": "SITREP",
        "out_receiver": "executive_module" if final_cp["all_passed"] else "coder_module",
        "out_doc_form": "VERDICT" if final_cp["all_passed"] else "FEEDBACK",
        "sub_modules": dict(recorder.sub_modules),
        "chain_order": 40,
        "chain_exclude": True,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    trace_doc: Dict[str, Any] = {
        "metadata": base_metadata,
        "sub_modules": dict(recorder.sub_modules),
        "raw_input": {
            "stage3_trace": str(input_trace_path),
            "source_rcg_workspace": str(source_rcg_ws),
        },
        "pyramid_layers": last_pyr_layers,
        "pyramid_shapes": dict(recorder.pyramid_shapes),
        "pathways": list(recorder.pathways),
        "calls": recorder.events,
        "check_passes": check_passes,
        "repair_history": repair_history,
        "sub_node_audits": sub_node_audits,
        "slot_results": [
            {k: v for k, v in sr.items() if k != "scaffold_text"}
            for sr in slot_results
        ],
        "rcg_workspace": stage4_info,
        "outputs": {
            "new_state": final_lab_state,
            "new_ctx": final_lab_ctx,
            "assembled_module_py": assembled_module_py,
            "service_output": final_verdict_text,
            "all_passed": bool(final_cp["all_passed"]),
            "final_score": f"{final_cp['passed_count']}/{final_cp['total_count']}",
        },
    }

    out_trace_path.write_text(json.dumps(trace_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    if not use_mock:
        live_chain_doc = dict(trace_doc)
        live_chain_doc["metadata"] = dict(base_metadata)
        live_chain_doc["metadata"]["chain_exclude"] = False
        LAB_TRACE_JSON_PATH.write_text(json.dumps(live_chain_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"\n[DONE] Stage 4 ({'MOCK' if use_mock else 'LIVE'}) complete in {wall_s:.2f}s | calls={call_counter} "
        f"| score={final_cp['passed_count']}/{final_cp['total_count']} | all_passed={final_cp['all_passed']} "
        f"| repairs={repair_history} | check_strict={stage4_info['check_strict_passed']}\n"
        f"  rcg_workspace={rcg_target}\n"
        f"  trace={out_trace_path}",
        flush=True,
    )
    return 0 if final_cp["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
