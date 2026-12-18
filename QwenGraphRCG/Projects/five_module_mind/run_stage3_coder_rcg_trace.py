#!/usr/bin/env python3
"""Stage 3 Runner: `coder_module` — Shared Interface Header Freeze + Per-`sub_node` Codegen Slots + `0ms` AST Gate.

Reads Stage 2's `stage2_logistics_rcg_trace.json` and `rcg_stage2_packfile/` (or mock equivalents under `--mock`),
runs `coder_module` Trinity + `d=1` Digestion Pyramid + `shared_header_freeze`, synthesizes each `sub_node` in
topological dependency order (`constants_and_types` -> `gear_cdc` -> `pack_io` -> `verify_and_diff`) with compact
prompts (<= 7,500 chars) and immediate `0ms` `ast.parse` + co-node ownership retry gate (up to 3 retries),
deterministically assembles the pure-stdlib packfile module, materializes `rcg_stage3_packfile/` via
`PlanPlanRCGWorkspace.materialize_stage3_coder_slots` (verifying `plan.sh check --strict`), and emits `[SITREP]`
to `lab_module`.
"""

from __future__ import annotations

import ast
import datetime as dt
import hashlib
import importlib.util
import json
import re
import shutil
import socket
import sys
import threading
import time
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

RUN_DIR = Path("./state/five_module_mind_runs")
LIVE_INPUT_TRACE_PATH = RUN_DIR / "stage2_logistics_rcg_trace.json"
MOCK_INPUT_TRACE_PATH = RUN_DIR / "stage2_logistics_rcg_mock_trace.json"
LIVE_SOURCE_RCG_WORKSPACE = RUN_DIR / "rcg_stage2_packfile"
MOCK_SOURCE_RCG_WORKSPACE = RUN_DIR / "rcg_stage2_packfile_mock"

LIVE_RCG_WORKSPACE = RUN_DIR / "rcg_stage3_packfile"
MOCK_RCG_WORKSPACE = RUN_DIR / "rcg_stage3_packfile_mock"

TRACE_JSON_PATH = RUN_DIR / "stage3_coder_rcg_trace.json"
MOCK_TRACE_JSON_PATH = RUN_DIR / "stage3_coder_rcg_mock_trace.json"
CODER_TRACE_JSON_PATH = RUN_DIR / "coder_module_trace.json"
LEGACY_WORKER_TRACE_PATH = RUN_DIR / "worker_module_trace.json"
BACKUP_WORKER_TRACE_PATH = RUN_DIR / "worker_module_trace_pre_stage3.json"
LLM_CACHE_PATH = RUN_DIR / "stage3_coder_llm_cache.json"

COLAB_URL = "https://example-colab-tunnel.trycloudflare.com"
COLAB_BRIDGE_AUTH = "<REDACTED_COLAB_BRIDGE_AUTH>"
MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"

MAX_SLOT_PROMPT_CHARS = 8800
MAX_AST_RETRIES = 3

SLOT_CONTRACT_HINTS: Dict[str, str] = {
    "constants_and_types": (
        "Define ONLY the 9 constants: GLOBAL_ENDIAN_AND_MAGIC = b'CASPK\\x00\\x01\\x00', MASK64 = (1 << 64) - 1, "
        "GEAR_SEED = 0x9E3779B97F4A7C15, MIN_CHUNK = 4096, AVG_CHUNK = 16384, MAX_CHUNK = 65536, "
        "READ_BLOCK = 1 << 20, FLAG_RAW = 0x00, FLAG_ZLIB = 0x01."
    ),
    "gear_cdc": (
        "gear_table(seed=GEAR_SEED) -> List[int] via random.Random(seed).getrandbits(64) for 256 entries; "
        "mask_for_average(avg_size) -> (1 << max(1, avg_size.bit_length() - 1)) - 1; "
        "iter_fixed(handle, chunk_size=MIN_CHUNK) raises ValueError if chunk_size <= 0 and yields (offset, chunk_bytes); "
        "iter_cdc(handle, min_size=MIN_CHUNK, avg_size=AVG_CHUNK, max_size=MAX_CHUNK) validates 0 < min_size <= avg_size <= max_size, "
        "reads READ_BLOCK, updates h = ((h << 1) + table[b]) & MASK64 per byte, cuts at len(buf) >= max_size or "
        "(len(buf) >= min_size and (h & mask) == 0), yields (offset, bytes(buf)), advances offset += len(buf), resets buf & h=0, flushes tail; "
        "iter_content_defined delegates to iter_cdc."
    ),
    "pack_io": (
        "_validate_rel_path(rel_path) -> str raises ValueError on non-str, '', leading '/', '\\\\', '\\x00', or '.', '..', '' segment; "
        "_encode_manifest(entries) sorts by rel_path.encode('utf-8'), packs >Q len(entries) + per-entry (>Q len(pb) + pb + >IQQQ(mode, mtime_ns, total_size, len(chunk_oids)) + b''.join(chunk_oids)); "
        "_decode_manifest(raw_manifest) raises PackIntegrityError on truncation/bad utf-8/invalid path/trailing bytes; "
        "write_pack(out_path, files_map, mtime_ns=None, mode=0o644) uses iter_cdc(io.BytesIO(content)), oid=sha256(b'chunk\\x00'+raw).digest(), "
        "FLAG_ZLIB iff len(zlib.compress(raw, 6)) + 8 <= len(raw) else FLAG_RAW, deduplicates ChunkEntry by oid, writes "
        "GLOBAL_ENDIAN_AND_MAGIC + >I len(chunks) + b''.join(>32sIIB + payload) + >Q len(man_zlib) + man_zlib + sha256(body), "
        "returns {'manifest_oid': sha256(b'manifest\\x00'+canonical_manifest).hexdigest(), 'chunks': len(chunks), 'files': len(entries), 'pack_sha256': pack_sha256.hex()}; "
        "_parse_pack_bytes(data, decompress_chunks=True) -> (chunks, raw_by_oid, entries, canonical_manifest, pack_sha256) raises PackIntegrityError on len<52, bad magic, bad footer sha256, truncation, bad flags, zlib error, raw_len/oid mismatch, missing oid, size mismatch, or cursor != len(data)-32; "
        "read_pack(pack_path) -> (files_map, {'manifest_oid': ..., 'chunks': ..., 'files': ..., 'pack_sha256': ...})."
    ),
    "verify_and_diff": (
        "verify_pack(pack_path) calls _parse_pack_bytes(Path(pack_path).read_bytes(), decompress_chunks=True), "
        "verifies all chunk OIDs and sum(raw_len) == e.total_size for every manifest entry, sets raw_bytes = sum(e.total_size for e in entries), "
        "stored_bytes = len(data), returns {'ok': True, 'chunks': len(chunks), 'files': len(entries), 'raw_bytes': raw_bytes, 'stored_bytes': stored_bytes, 'dedup_ratio': round(raw_bytes / max(1, stored_bytes), 3)}; "
        "diff_packs(old_pack, new_pack) calls _parse_pack_bytes(data, decompress_chunks=False) on both packs, compares old/new ManifestEntry maps, "
        "returns {'added': sorted_added, 'removed': sorted_removed, 'modified': sorted_modified, 'reused_chunks': len(old_oids & new_oids), 'new_chunks': len(new_oids - old_oids)}."
    ),
}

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

SLOT_TOKEN_BUDGETS: Dict[str, int] = {
    "constants_and_types": 600,
    "gear_cdc": 850,
    "pack_io": 1100,
    "verify_and_diff": 850,
}

SLOT_DOMAIN_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "constants_and_types": (
        "GLOBAL_ENDIAN_AND_MAGIC",
        "MASK64",
        "GEAR_SEED",
        "MIN_CHUNK",
        "AVG_CHUNK",
        "MAX_CHUNK",
        "READ_BLOCK",
        "FLAG_RAW",
        "FLAG_ZLIB",
        "CASPK",
        "endian",
        "magic",
    ),
    "gear_cdc": (
        "gear_table",
        "mask_for_average",
        "iter_fixed",
        "iter_content_defined",
        "iter_cdc",
        "ChunkEntry",
        "ManifestEntry",
        "Gear",
        "bitmask",
        "64-bit",
        "random.Random",
    ),
    "pack_io": (
        "write_pack",
        "read_pack",
        "_validate_rel_path",
        "_encode_manifest",
        "_decode_manifest",
        "_parse_pack_bytes",
        "CASPK",
        "zlib",
        "footer",
        "chunk\\x00",
        "manifest\\x00",
        ">32sIIB",
        ">IQQQ",
        "manifest_oid",
        "pack_sha256",
    ),
    "verify_and_diff": (
        "PackIntegrityError",
        "verify_pack",
        "diff_packs",
        "_parse_pack_bytes",
        "decompress_chunks",
        "raw_bytes",
        "stored_bytes",
        "dedup_ratio",
        "reused_chunks",
        "new_chunks",
        "added",
        "removed",
        "modified",
    ),
}

spec = importlib.util.spec_from_file_location("five_module_mind", RUN_DIR / "five_module_mind.py")
assert spec and spec.loader
fmm = importlib.util.module_from_spec(spec)
sys.modules["five_module_mind"] = fmm
spec.loader.exec_module(fmm)

AnswerCanvas = fmm.AnswerCanvas
FiveModuleMind = fmm.FiveModuleMind
LiveMindStreamRecorder = fmm.LiveMindStreamRecorder
Message = fmm.Message
MockDeterministicBackend = fmm.MockDeterministicBackend
PlanPlanRCGWorkspace = fmm.PlanPlanRCGWorkspace
QwenBackend = fmm.QwenBackend
_LiveProgressTracker = fmm._LiveProgressTracker
_ProgressBackendProxy = fmm._ProgressBackendProxy


class CachedCoderBackend:
    """Thread-safe disk cache + immediate attempt-1 HTTP 524 fast-trim wrapper for Colab tunnel calls."""

    def __init__(self, inner: Any, cache_path: Path) -> None:
        self.inner = inner
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self.t0 = time.monotonic()
        self.calls = 0
        self.cache_hits = 0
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
        marker = "\n\n...[truncated middle for T4 fast-trim]...\n\n"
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
        if any(f" {c}" in msg for c in (500, 502, 503, 504, 520, 521, 522, 523, 524)):
            return True
        low = msg.lower()
        return "timed out" in low or "timeout" in low

    def _complete_with_gateway_fallback(
        self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int
    ) -> str:
        try:
            return self.inner.complete(role, system_prompt, user_prompt, max_new_tokens=max_new_tokens)
        except Exception as exc:
            if not self._is_gateway_timeout(exc):
                raise
            last_exc = exc
            fallbacks = (
                (9500, min(max_new_tokens, 950)),
                (7500, min(max_new_tokens, 800)),
                (5800, min(max_new_tokens, 650)),
            )
            for prompt_cap, tok_cap in fallbacks:
                trimmed = self._trim_prompt_preserving_end(user_prompt, prompt_cap)
                if len(trimmed) == len(user_prompt) and tok_cap == max_new_tokens:
                    continue
                ts = time.monotonic() - self.t0
                print(
                    f"[CACHE] +{ts:6.1f}s | FAST-TRIM RETRY role={role} err={last_exc} "
                    f"prompt_chars={len(trimmed)}/{len(user_prompt)} max_tokens={tok_cap}",
                    flush=True,
                )
                try:
                    return self.inner.complete(role, system_prompt, trimmed, max_new_tokens=tok_cap)
                except Exception as retry_exc:
                    if not self._is_gateway_timeout(retry_exc):
                        raise
                    last_exc = retry_exc
            raise last_exc

    def complete(self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 512) -> str:
        key = self._key(role, system_prompt, user_prompt, max_new_tokens)
        with self._lock:
            if key in self._cache:
                self.calls += 1
                self.cache_hits += 1
                out = self._cache[key]
                ts = time.monotonic() - self.t0
                print(f"[CACHE] +{ts:6.1f}s | HIT role={role} calls={self.calls} hits={self.cache_hits}", flush=True)
                return out
        out = self._complete_with_gateway_fallback(role, system_prompt, user_prompt, max_new_tokens)
        with self._lock:
            self.calls += 1
            self._cache[key] = out
            self._save_cache_locked()
        return out

    @staticmethod
    def _unpack_batch_item(item: Any) -> Tuple[str, str, str, int]:
        if isinstance(item, dict):
            return (
                str(item.get("role", "")),
                str(item.get("system_prompt", "")),
                str(item.get("user_prompt", "")),
                int(item.get("max_new_tokens", 512)),
            )
        return (str(item[0]), str(item[1]), str(item[2]), int(item[3]) if len(item) > 3 else 512)

    def complete_batch(self, items: List[Any]) -> List[str]:
        if not items:
            return []
        unpacked = [self._unpack_batch_item(it) for it in items]
        keys = [self._key(*u) for u in unpacked]
        results: List[str] = [""] * len(items)
        miss_indices: List[int] = []
        with self._lock:
            for idx, (key, u) in enumerate(zip(keys, unpacked)):
                if key in self._cache:
                    self.calls += 1
                    self.cache_hits += 1
                    results[idx] = self._cache[key]
                    ts = time.monotonic() - self.t0
                    print(f"[CACHE] +{ts:6.1f}s | BATCH HIT role={u[0]} calls={self.calls} hits={self.cache_hits}", flush=True)
                else:
                    miss_indices.append(idx)
        if not miss_indices:
            return results

        miss_raw = [items[i] for i in miss_indices]
        batch_fn = getattr(self.inner, "complete_batch", None)
        if callable(batch_fn) and len(miss_indices) > 1:
            try:
                miss_outs = [str(r) for r in batch_fn(miss_raw)]
            except Exception as exc:
                if not self._is_gateway_timeout(exc):
                    raise
                miss_outs = [self._complete_with_gateway_fallback(*unpacked[i]) for i in miss_indices]
        else:
            miss_outs = [self._complete_with_gateway_fallback(*unpacked[i]) for i in miss_indices]

        with self._lock:
            for idx, out in zip(miss_indices, miss_outs):
                self.calls += 1
                results[idx] = out
                self._cache[keys[idx]] = out
            self._save_cache_locked()
        return results


def build_shared_interface_header() -> str:
    """Build the frozen pure-stdlib Shared Interface Header (zero duplicate top-level symbol defs)."""
    return (
        "# Shared Interface Header (Stage 3 coder_module freeze — pure stdlib only)\n"
        "from __future__ import annotations\n\n"
        "import hashlib\n"
        "import io\n"
        "import os\n"
        "import random\n"
        "import struct\n"
        "import time\n"
        "import zlib\n"
        "from dataclasses import dataclass\n"
        "from pathlib import Path\n"
        "from typing import Any, BinaryIO, Dict, Iterator, List, Optional, Tuple, Union\n\n"
        "# === FROZEN CO-NODE INTERFACE SIGNATURES (reference contract; zero duplicate defs) ===\n"
        "# Constants (9):\n"
        "#   GLOBAL_ENDIAN_AND_MAGIC = b'CASPK\\x00\\x01\\x00'  # 8 bytes\n"
        "#   MASK64 = (1 << 64) - 1\n"
        "#   GEAR_SEED = 0x9E3779B97F4A7C15\n"
        "#   MIN_CHUNK = 4096\n"
        "#   AVG_CHUNK = 16384\n"
        "#   MAX_CHUNK = 65536\n"
        "#   READ_BLOCK = 1 << 20  # 1048576\n"
        "#   FLAG_RAW = 0x00\n"
        "#   FLAG_ZLIB = 0x01\n"
        "# Exception & Dataclasses (exact positional field order):\n"
        "#   class PackIntegrityError(ValueError): pass\n"
        "#   @dataclass(frozen=True) class ChunkEntry: oid: bytes; raw_len: int; comp_len: int; flags: int; payload: bytes\n"
        "#   @dataclass(frozen=True) class ManifestEntry: rel_path: str; mode: int; mtime_ns: int; total_size: int; chunk_oids: Tuple[bytes, ...]\n"
        "# Gear-CDC:\n"
        "#   gear_table(seed: int = GEAR_SEED) -> List[int]\n"
        "#   mask_for_average(avg_size: int) -> int  # bits = max(1, avg_size.bit_length() - 1); return (1 << bits) - 1\n"
        "#   iter_fixed(handle: BinaryIO, chunk_size: int = MIN_CHUNK) -> Iterator[Tuple[int, bytes]]\n"
        "#   iter_cdc(handle: BinaryIO, min_size: int = MIN_CHUNK, avg_size: int = AVG_CHUNK, max_size: int = MAX_CHUNK) -> Iterator[Tuple[int, bytes]]\n"
        "#   iter_content_defined(handle: BinaryIO, min_size: int = MIN_CHUNK, avg_size: int = AVG_CHUNK, max_size: int = MAX_CHUNK) -> Iterator[Tuple[int, bytes]]\n"
        "# Pack I/O (CASPK\\x00\\x01\\x00 big-endian layout; min 52 bytes):\n"
        "#   _validate_rel_path(rel_path: str) -> str\n"
        "#   _encode_manifest(entries: List[ManifestEntry]) -> bytes  # sorted by rel_path.encode('utf-8'); >Q len + (>Q plen + pb + >IQQQ + chunk_oids)\n"
        "#   _decode_manifest(raw_manifest: bytes) -> List[ManifestEntry]\n"
        "#   _parse_pack_bytes(data: bytes, decompress_chunks: bool = True) -> Tuple[List[ChunkEntry], Dict[bytes, bytes], List[ManifestEntry], bytes, bytes]\n"
        "#     # returns (chunks, raw_by_oid, entries, canonical_manifest_bytes, pack_sha256); >I n_chunks + >32sIIB+payload + >Q man_len+zlib + 32B sha256(body)\n"
        "#   write_pack(out_path: Union[Path, str], files_map: Dict[str, bytes], mtime_ns: Optional[int] = None, mode: int = 0o644) -> Dict[str, Any]\n"
        "#     # keys: manifest_oid, chunks, files, pack_sha256\n"
        "#   read_pack(pack_path: Union[Path, str]) -> Tuple[Dict[str, bytes], Dict[str, Any]]  # returns (files_map, meta)\n"
        "# Verify & Diff:\n"
        "#   verify_pack(pack_path: Union[Path, str]) -> Dict[str, Any]  # keys: ok, chunks, files, raw_bytes, stored_bytes, dedup_ratio\n"
        "#   diff_packs(old_pack: Union[Path, str], new_pack: Union[Path, str]) -> Dict[str, Any]  # keys: added, removed, modified, reused_chunks, new_chunks\n"
    )


def _load_stage2_sub_nodes(stage2_trace: Dict[str, Any], source_planning: Path) -> List[Dict[str, Any]]:
    """Load dependency-ordered Stage 2 sub_nodes from trace + Planning/CORE_0_k_*.md."""
    rcg_ws = stage2_trace.get("rcg_workspace") or {}
    raw_nodes = list(rcg_ws.get("sub_nodes") or [])
    if not raw_nodes:
        raw_nodes = list((stage2_trace.get("sub_node_partition") or {}).get("sub_nodes") or [])

    order_hint = {"constants_and_types": 0, "gear_cdc": 1, "pack_io": 2, "verify_and_diff": 3}
    nodes: List[Dict[str, Any]] = []
    for pos, sn in enumerate(raw_nodes):
        slug = str(sn.get("slug") or "").strip()
        idx = int(sn.get("index", order_hint.get(slug, pos)))
        folder = str(sn.get("folder") or f"node_0_{idx}_{slug}").strip()
        owned = [str(s).strip() for s in (sn.get("owned_symbols") or []) if str(s).strip()]
        excluded = [str(s).strip() for s in (sn.get("co_node_excluded_symbols") or []) if str(s).strip()]
        scaffold_path = source_planning / folder / "SUPPORT_co_node_scaffold.md"
        scaffold_txt = scaffold_path.read_text(encoding="utf-8") if scaffold_path.is_file() else ""
        nodes.append(
            {
                "index": idx,
                "slug": slug,
                "node_id": str(sn.get("node_id") or f"rcg_stage1_packfile.{slug}"),
                "folder": folder,
                "deps": list(sn.get("deps") or []),
                "brief": str(sn.get("brief") or "").strip(),
                "owned_symbols": owned,
                "co_node_excluded_symbols": excluded,
                "scaffold_text": scaffold_txt,
            }
        )
    nodes.sort(key=lambda d: (order_hint.get(d["slug"], 99), d["index"]))
    return nodes


def _split_sections(text: str, section_size: int = 3600, overlap_ratio: float = 0.5) -> List[str]:
    """Deterministic overlapping section splitter mirroring DigestionPyramid."""
    clean = text.strip()
    if not clean:
        return [""]
    if len(clean) <= section_size:
        return [clean]
    step = max(400, int(section_size * (1.0 - overlap_ratio)))
    out: List[str] = []
    pos = 0
    while pos < len(clean):
        out.append(clean[pos : pos + section_size])
        if pos + section_size >= len(clean):
            break
        pos += step
    return out


def _extract_subnode_spec_slice(
    raw_spec_text: str,
    scaffold_text: str,
    slug: str,
    owned_symbols: List[str],
    max_chars: int = 3500,
) -> str:
    """Extract a targeted, bounded specification slice for a single sub_node."""
    keywords = list(SLOT_DOMAIN_KEYWORDS.get(slug, ())) + list(owned_symbols)
    lines = raw_spec_text.splitlines()
    blocks: List[str] = []
    cur: List[str] = []
    for line in lines:
        if line.strip() == "" and cur:
            blocks.append("\n".join(cur))
            cur = []
        else:
            cur.append(line)
    if cur:
        blocks.append("\n".join(cur))

    scored: List[Tuple[int, int, str]] = []
    for idx, blk in enumerate(blocks):
        low = blk.lower()
        hits = sum(2 if sym in blk else (1 if sym.lower() in low else 0) for sym in keywords)
        if hits > 0:
            scored.append((hits, idx, blk))
    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen_indices = sorted(idx for _, idx, _ in scored[:10])
    spec_excerpt = "\n\n".join(blocks[i] for i in chosen_indices).strip()
    if not spec_excerpt:
        spec_excerpt = raw_spec_text[:2000].strip()

    scaffold_excerpt = ""
    if "## Matched `SUPPORT_factoid_leaves.md` Excerpts" in scaffold_text:
        scaffold_excerpt = scaffold_text.split("## Matched `SUPPORT_factoid_leaves.md` Excerpts", 1)[1].strip()
    elif scaffold_text:
        scaffold_excerpt = scaffold_text.strip()

    combined = spec_excerpt
    if scaffold_excerpt:
        combined = f"{spec_excerpt}\n\n[CO-NODE SCAFFOLD NOTES]\n{scaffold_excerpt}"
    if len(combined) > max_chars:
        combined = combined[: max_chars - 32].rstrip() + "\n...[trimmed slice]"
    return combined


def _extract_python_code(raw_text: str) -> str:
    """Extract Python code block from an LLM reply."""
    py_blocks = re.findall(r"```python\s*\n(.*?)```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    if py_blocks:
        return max(py_blocks, key=len).strip()
    any_blocks = re.findall(r"```\s*\n(.*?)```", raw_text, flags=re.DOTALL)
    if any_blocks:
        return max(any_blocks, key=len).strip()
    return raw_text.strip()


def _strip_duplicate_header_imports(slot_code: str, shared_header_py: str) -> str:
    """Strip accidental stdlib import lines in a slot that duplicate Shared Interface Header imports."""
    header_imports = {
        line.strip()
        for line in shared_header_py.splitlines()
        if line.strip().startswith(("import ", "from "))
    }
    kept: List[str] = []
    for line in slot_code.splitlines():
        stripped = line.strip()
        if stripped in header_imports:
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def _build_slot_contract_hint(slug: str, owned_symbols: List[str]) -> str:
    """Build exact slot contract hints keyed dynamically off owned_symbols (never hardcoded guesses)."""
    owned_set = {s.strip() for s in owned_symbols if s and s.strip()}
    parts: List[str] = []
    base_hint = SLOT_CONTRACT_HINTS.get(slug, "")
    if base_hint:
        parts.append(base_hint)
    if "PackIntegrityError" in owned_set:
        parts.append("Define `class PackIntegrityError(ValueError): pass`.")
    if "ChunkEntry" in owned_set:
        parts.append(
            "Define `@dataclass(frozen=True) class ChunkEntry` with exact fields: "
            "`oid: bytes`, `raw_len: int`, `comp_len: int`, `flags: int`, `payload: bytes`."
        )
    if "ManifestEntry" in owned_set:
        parts.append(
            "Define `@dataclass(frozen=True) class ManifestEntry` with exact fields: "
            "`rel_path: str`, `mode: int`, `mtime_ns: int`, `total_size: int`, `chunk_oids: Tuple[bytes, ...]`."
        )
    return " ".join(parts).strip()


def _prune_excluded_top_level_defs(slot_code: str, excluded_symbols: List[str]) -> Tuple[str, List[str]]:
    """Deterministically drop top-level AST definitions whose symbol name is in excluded_symbols."""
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


def _run_coder_d1_pyramid(
    wrapped: Any,
    recorder: LiveMindStreamRecorder,
    opord_brief: str,
) -> Tuple[Dict[str, Any], str, str]:
    """Run coder_module Trinity State/Context cores + d=1 Digestion Pyramid over bounded OPORD brief."""
    sections = _split_sections(opord_brief, section_size=3600, overlap_ratio=0.5)
    state_out = wrapped.complete(
        "coder_module.state",
        "You are coder_module State Core. Track slot synthesis readiness in 2 concise bullets.",
        opord_brief[:2400],
        max_new_tokens=220,
    )
    ctx_out = wrapped.complete(
        "coder_module.context",
        "You are coder_module Context Core. Summarize pure-stdlib packfile architectural constraints in 3 bullets.",
        opord_brief[:2400],
        max_new_tokens=260,
    )

    local_up_l0: List[str] = []
    for idx, sec in enumerate(sections):
        local_up_l0.append(
            wrapped.complete(
                "local_mixer",
                "Compress this OPORD/partition section preserving all symbol names, constants, and struct formats.",
                f"[Section {idx + 1}/{len(sections)}]\n{sec}",
                max_new_tokens=320,
            )
        )

    global_apex = wrapped.complete(
        "global_mixer",
        "Synthesize global architectural digest across all OPORD sections for coder_module.",
        "\n\n".join(local_up_l0)[:4500],
        max_new_tokens=350,
    )
    global_down_l0 = wrapped.complete(
        "global_infuser",
        "Project global architectural digest down to sub_node codegen lanes.",
        f"[GLOBAL_APEX]\n{global_apex}\n\n[STATE]\n{state_out}",
        max_new_tokens=320,
    )

    local_down_l0: List[str] = []
    for idx, sec_sum in enumerate(local_up_l0):
        local_down_l0.append(
            wrapped.complete(
                "local_infuser",
                "Infuse global co-node contract into this section summary.",
                f"[GLOBAL_DOWN]\n{global_down_l0}\n\n[LOCAL_SECTION {idx + 1}]\n{sec_sum}",
                max_new_tokens=320,
            )
        )

    layers = {
        "sections": sections,
        "local_up": [[{"text": x, "chars": len(x)} for x in local_up_l0]],
        "global_up": [[{"text": global_apex, "chars": len(global_apex)}]],
        "global_down": [[{"text": global_down_l0, "chars": len(global_down_l0)}]],
        "local_down": [[{"text": x, "chars": len(x)} for x in local_down_l0]],
    }
    recorder.pyramid_shapes["coder_module"] = {
        "sections": len(sections),
        "local_depth_used": 1,
        "global_depth_used": 1,
    }
    return layers, state_out, ctx_out


def main() -> int:
    use_mock = "--mock" in sys.argv
    api_url = COLAB_URL
    for arg in sys.argv[1:]:
        if arg.startswith("http"):
            api_url = arg

    if use_mock and MOCK_INPUT_TRACE_PATH.is_file() and (MOCK_SOURCE_RCG_WORKSPACE / "Planning" / "CORE_0.md").is_file():
        input_trace_path = MOCK_INPUT_TRACE_PATH
        source_rcg_ws = MOCK_SOURCE_RCG_WORKSPACE
    else:
        input_trace_path = LIVE_INPUT_TRACE_PATH
        source_rcg_ws = LIVE_SOURCE_RCG_WORKSPACE

    if not input_trace_path.is_file():
        raise FileNotFoundError(f"Missing Stage 2 trace: {input_trace_path}")
    source_planning = source_rcg_ws / "Planning"
    if not (source_planning / "CORE_0.md").is_file():
        raise FileNotFoundError(f"Missing Stage 2 Planning CORE_0.md: {source_planning / 'CORE_0.md'}")

    stage2_trace = json.loads(input_trace_path.read_text(encoding="utf-8"))
    raw_spec_text = (source_planning / "SUPPORT_raw_spec.md").read_text(encoding="utf-8")
    sub_nodes = _load_stage2_sub_nodes(stage2_trace, source_planning)
    if not sub_nodes:
        raise RuntimeError("No sub_nodes found in Stage 2 trace/workspace")

    opord_raw = str(((stage2_trace.get("outputs") or {}).get("service_output")) or "").strip()
    opord_brief = opord_raw[:6800]

    mind = FiveModuleMind(coder_section_size=3600)
    if use_mock:
        backend: Any = MockDeterministicBackend()
        model_label = "MockDeterministicBackend"
        out_trace_path = MOCK_TRACE_JSON_PATH
        rcg_target = MOCK_RCG_WORKSPACE
    else:
        raw_backend = QwenBackend(
            api_url=api_url,
            bridge_auth=COLAB_BRIDGE_AUTH,
            model_name=MODEL_NAME,
            gpu_batch_size=2,
            max_concurrency=1,
        )
        backend = CachedCoderBackend(raw_backend, LLM_CACHE_PATH)
        model_label = MODEL_NAME
        out_trace_path = TRACE_JSON_PATH
        rcg_target = LIVE_RCG_WORKSPACE

    sub_desk_names = ["shared_header_freeze"] + [f"slot_{sn['index']}_{sn['slug']}" for sn in sub_nodes]
    run_id = f"stage3_coder_rcg_{int(time.time())}"
    recorder = LiveMindStreamRecorder(
        run_id=run_id,
        title=f"Stage 3 · coder_module Shared Header + Per-SubNode Slots ({model_label})",
        model=model_label,
        enabled=True,
    )
    recorder.sub_modules["coder_module"] = list(sub_desk_names)
    recorder.start(total_calls_est=18)
    recorder.record_pathway(
        1,
        "logistics_module",
        "coder_module",
        "service",
        len(opord_brief),
        opord_brief,
        doc_form="OPORD",
    )

    tracker = _LiveProgressTracker(max_ticks=2, recorder=recorder)
    wrapped = _ProgressBackendProxy(backend, tracker)
    orig_complete = wrapped.complete
    call_counter = 0
    call_bar = tqdm(total=18, desc="Stage 3 Calls", unit="call") if tqdm is not None else None

    def _logging_complete(role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 512) -> str:
        nonlocal call_counter
        t0 = time.monotonic()
        resp = orig_complete(role, system_prompt, user_prompt, max_new_tokens=max_new_tokens)
        elapsed = time.monotonic() - t0
        call_counter += 1
        est_total = max(18, call_counter)
        if call_bar is not None:
            if call_counter > call_bar.total:
                call_bar.total = call_counter
            call_bar.update(1)
            call_bar.set_postfix_str(f"{role} {elapsed:.1f}s")
        print(
            f"\n[TOWER_PROGRESS {call_counter}/{est_total} calls] role={role} dt={elapsed:.2f}s\n"
            f"[STAGE3_CALL {call_counter}] role={role} in={len(user_prompt)}c out={len(resp)}c dt={elapsed:.2f}s",
            flush=True,
        )
        return resp

    wrapped.complete = _logging_complete  # type: ignore[method-assign]

    t_start = time.monotonic()
    tracker.start_module(2, "coder_module", 1)
    finished_cleanly = False
    try:
        # Pillar 1: Trinity + d=1 Digestion Pyramid + Shared Interface Header Freeze
        pyramid_layers, new_state, new_ctx = _run_coder_d1_pyramid(wrapped, recorder, opord_brief)
        shared_header_py = build_shared_interface_header()

        freeze_query = (
            f"[STAFF_QUERY coder_module -> shared_header_freeze]\n"
            f"Audit and confirm cross-co-node shared header contract and helper conventions:\n\n"
            f"{shared_header_py}\n\n"
            f"[SUB_NODE PARTITION]\n"
            + "\n".join(
                f"- {sn['slug']}: owned={sn['owned_symbols']} | deps={sn['deps']}"
                for sn in sub_nodes
            )
        )[:MAX_SLOT_PROMPT_CHARS]
        recorder.record_pathway(
            2,
            "coder_module",
            "coder_module.shared_header_freeze",
            "staff_query",
            len(freeze_query),
            freeze_query,
            doc_form="STAFF_QUERY",
        )
        header_audit_report = wrapped.complete(
            "coder_module.shared_header_freeze",
            "You are coder_module.shared_header_freeze. Confirm the frozen co-node interface header, struct layouts, and cross-slot conventions concisely.",
            freeze_query,
            max_new_tokens=450,
        )
        recorder.record_pathway(
            2,
            "coder_module.shared_header_freeze",
            "coder_module",
            "staff_report",
            len(header_audit_report),
            header_audit_report,
            doc_form="STAFF_REPORT",
        )

        # Pillars 2 & 3: Per-sub_node codegen slots + 0ms local ast.parse + co-node ownership retry gate
        slot_results: List[Dict[str, Any]] = []
        upstream_helpers_summary: List[str] = []
        slot_codes_ordered: List[str] = []

        for sn in sub_nodes:
            slug = sn["slug"]
            idx = sn["index"]
            owned = sn["owned_symbols"]
            excluded = sn["co_node_excluded_symbols"]
            desk_name = f"coder_module.slot_{slug}"
            max_tok = SLOT_TOKEN_BUDGETS.get(slug, 850)

            spec_slice = _extract_subnode_spec_slice(
                raw_spec_text, sn["scaffold_text"], slug, owned, max_chars=3400
            )
            local_digest = ""
            if len(spec_slice) > 1200:
                local_digest = wrapped.complete(
                    "local_mixer",
                    f"Extract exact constants, struct formats, and edge-case invariants for sub_node `{slug}`.",
                    f"[sub_node={slug}]\n{spec_slice[:2800]}",
                    max_new_tokens=240,
                )[:1000]

            upstream_txt = ("\n\n".join(slot_codes_ordered))[-2200:] if slot_codes_ordered else "(none)"
            contract_hint = _build_slot_contract_hint(slug, owned)
            base_prompt = (
                f"Implement ONLY `sub_node` `{slug}` (pure Python stdlib, compact code, no docstrings needed).\n"
                f"OWNED_SYMBOLS: {', '.join(owned)}\n"
                f"CO_NODE_EXCLUDED_SYMBOLS: {', '.join(excluded)}\n"
                + (f"EXACT_SLOT_CONTRACT: {contract_hint}\n" if contract_hint else "")
                + f"RULES:\n"
                f"1. Define ALL symbols in OWNED_SYMBOLS (plus `_private` helpers if needed).\n"
                f"2. NEVER redefine any symbol in CO_NODE_EXCLUDED_SYMBOLS.\n"
                f"3. Do NOT repeat stdlib imports from the Shared Interface Header.\n"
                f"4. No placeholders (`...`, `NotImplementedError`, `TODO`).\n"
                f"5. Return ONLY a single ```python ... ``` code block.\n\n"
                f"[FROZEN SHARED INTERFACE HEADER]\n{shared_header_py}\n\n"
                f"[UPSTREAM CO-NODE DEFINITIONS AVAILABLE AT RUNTIME]\n{upstream_txt}\n\n"
                f"[TARGETED SPEC SLICE FOR {slug}]\n{spec_slice[:2200]}\n"
            )
            if local_digest:
                base_prompt += f"\n[MINI D=1 FACTOID DIGEST]\n{local_digest[:700]}\n"
            if len(base_prompt) > MAX_SLOT_PROMPT_CHARS:
                base_prompt = base_prompt[:MAX_SLOT_PROMPT_CHARS]

            sys_prompt = (
                f"You are {desk_name} in coder_module. Write clean, exact, pure-stdlib Python for sub_node `{slug}` "
                "inside one ```python ... ``` block."
            )

            recorder.record_pathway(
                2,
                "coder_module",
                desk_name,
                "staff_query",
                len(base_prompt),
                base_prompt,
                doc_form="STAFF_QUERY",
            )

            cur_prompt = base_prompt
            last_diag = ""
            best_code = ""
            best_defined: List[str] = []
            best_pruned: List[str] = []
            ast_ok = False
            attempts = 0

            for attempt in range(1, MAX_AST_RETRIES + 2):
                attempts = attempt
                raw_reply = wrapped.complete(desk_name, sys_prompt, cur_prompt, max_new_tokens=max_tok)
                stripped_candidate = _strip_duplicate_header_imports(_extract_python_code(raw_reply), shared_header_py)
                candidate, pruned_excluded = _prune_excluded_top_level_defs(stripped_candidate, excluded)
                ok, diag, defined_names = fmm.validate_slot_ast_gate(
                    shared_header_py=shared_header_py,
                    slot_code_py=candidate,
                    owned_symbols=owned,
                    co_node_excluded_symbols=excluded,
                )
                best_code = candidate
                best_defined = defined_names
                best_pruned = pruned_excluded
                last_diag = diag
                print(
                    f"[AST_GATE] sub_node={slug} attempt={attempt} ok={ok} "
                    f"lines={len(candidate.splitlines())} pruned={pruned_excluded} diag={diag}",
                    flush=True,
                )
                if ok:
                    ast_ok = True
                    break
                cur_prompt = (
                    f"{base_prompt[:5400]}\n\n"
                    f"[Attempt {attempt + 1}/{MAX_AST_RETRIES + 1}]\n"
                    f"[AST GATE REPAIR FEEDBACK (attempt {attempt})]\n"
                    f"Previous candidate failed `validate_slot_ast_gate`: {diag}\n"
                    f"Previous code:\n```python\n{candidate[:1400]}\n```\n"
                    "Fix ONLY this sub_node slot and output one clean ```python ... ``` block."
                )[:MAX_SLOT_PROMPT_CHARS]

            if not ast_ok:
                raise RuntimeError(f"Slot {slug} failed AST gate after {attempts} attempts: {last_diag}")

            recorder.record_pathway(
                2,
                desk_name,
                "coder_module",
                "staff_report",
                len(best_code),
                f"[AST_VALID lines={len(best_code.splitlines())} attempts={attempts}]\n{best_code}",
                doc_form="STAFF_REPORT",
            )

            upstream_helpers_summary.append(
                f"- {slug}: defines {', '.join(best_defined)}"
            )
            slot_codes_ordered.append(best_code)
            slot_results.append(
                {
                    "index": idx,
                    "slug": slug,
                    "node_id": sn["node_id"],
                    "folder": sn["folder"],
                    "deps": sn["deps"],
                    "owned_symbols": owned,
                    "co_node_excluded_symbols": excluded,
                    "defined_symbols": best_defined,
                    "pruned_excluded": best_pruned,
                    "slot_code_py": best_code,
                    "line_count": len(best_code.splitlines()),
                    "attempts": attempts,
                    "ast_valid": ast_ok,
                    "ast_diagnostic": last_diag,
                    "mini_digest": local_digest,
                }
            )

        # Deterministic Module Assembly + Final 0ms Whole-Module AST & 21/21 Symbol Verification
        assembled_module_py = (
            shared_header_py.rstrip()
            + "\n\n"
            + "\n\n".join(
                f"# === SUB_NODE: {sr['slug']} ===\n{sr['slot_code_py'].strip()}"
                for sr in slot_results
            )
            + "\n"
        )
        whole_tree = ast.parse(assembled_module_py)
        whole_defined = fmm._extract_top_level_defined_names(whole_tree)
        whole_defined_set = set(whole_defined)
        missing_21 = [sym for sym in REQUIRED_CANVAS_SYMBOLS if sym not in whole_defined_set]
        if missing_21:
            raise RuntimeError(f"Assembled module missing REQUIRED_CANVAS_SYMBOLS: {missing_21}")

        slot_summary_lines = [
            f"- {sr['slug']} ({sr['folder']}): {sr['line_count']} lines, attempts={sr['attempts']}, "
            f"ast_valid={sr['ast_valid']}, owned={len(sr['owned_symbols'])}/{len(sr['owned_symbols'])}"
            for sr in slot_results
        ]
        sitrep_body = (
            "[SITREP]\n"
            "1. Situation: Stage 3 `coder_module` froze Shared Interface Header and synthesized 4 `sub_node` slots.\n"
            "2. Slot Synthesis Summary:\n"
            + "\n".join(slot_summary_lines)
            + f"\n3. Whole-Module AST Check: PASS ({len(assembled_module_py.splitlines())} lines, "
            f"{len(REQUIRED_CANVAS_SYMBOLS) - len(missing_21)}/{len(REQUIRED_CANVAS_SYMBOLS)} Answer Canvas symbols).\n"
            "4. Command & Signal:\n"
            "NEXT_RECEIVER: lab_module\n"
            "RESPOND_TO: coder_module, output_module\n"
            "SUGGESTED_CONTACTS: lab_module, output_module\n"
        )

        stage3_info = PlanPlanRCGWorkspace(rcg_target).materialize_stage3_coder_slots(
            source_workspace=source_rcg_ws,
            shared_header_py=shared_header_py,
            slot_results=slot_results,
            assembled_module_py=assembled_module_py,
            sitrep_text=sitrep_body,
        )

        slots_block = (
            "=== RCG_STAGE3_SLOTS ===\n"
            f"workspace_root: {stage3_info['workspace_root']}\n"
            f"shared_header: {stage3_info['shared_header_path']}\n"
            f"assembled_module: {stage3_info['assembled_module_path']}\n"
            f"check_strict_passed: {stage3_info['check_strict_passed']}\n"
            + "\n".join(
                f"SLOT {s['index']} {s['slug']}: lines={s['line_count']} attempts={s['attempts']} path={s['slot_path']}"
                for s in stage3_info["sub_node_slots"]
            )
        )
        sitrep_payload = (
            f"{sitrep_body}\n"
            f"{slots_block}\n\n"
            f"```python\n{assembled_module_py.rstrip()}\n```\n"
        )

        out_msg = Message(
            sender="coder_module",
            receiver="lab_module",
            kind="service",
            doc_form="SITREP",
            response_recipients=["coder_module", "output_module"],
            suggested_contacts=["lab_module", "output_module"],
            payload=sitrep_payload,
            tick=2,
        )
        recorder.record_pathway(
            2,
            out_msg.sender,
            out_msg.receiver,
            out_msg.kind,
            len(out_msg.payload),
            out_msg.payload,
            doc_form=out_msg.doc_form,
        )
        recorder.finish("completed")
        finished_cleanly = True
    finally:
        if not finished_cleanly:
            recorder.finish("error")
        tracker.finish_module()
        tracker.close(final_ticks=2)
        if call_bar is not None:
            call_bar.close()

    wall_s = round(time.monotonic() - t_start, 3)
    base_metadata: Dict[str, Any] = {
        "run_id": run_id,
        "stage": "stage3_coder_rcg",
        "mode": "mock" if use_mock else "live",
        "module_name": "coder_module",
        "tick": 2,
        "model_name": model_label,
        "wall_time_s": wall_s,
        "total_calls": call_counter,
        "local_depth": 1,
        "local_depth_used": 1,
        "global_depth_used": 1,
        "required_symbol_count": len(REQUIRED_CANVAS_SYMBOLS),
        "assembled_symbol_count": len(REQUIRED_CANVAS_SYMBOLS) - len(missing_21),
        "assembled_lines": len(assembled_module_py.splitlines()),
        "in_sender": "logistics_module",
        "in_doc_form": "OPORD",
        "out_receiver": out_msg.receiver,
        "out_doc_form": out_msg.doc_form,
        "sub_modules": {"coder_module": list(sub_desk_names)},
        "chain_order": 30,
        "chain_exclude": True,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    trace_doc: Dict[str, Any] = {
        "metadata": base_metadata,
        "sub_modules": {"coder_module": list(sub_desk_names)},
        "raw_input": {
            "stage2_trace": str(input_trace_path),
            "source_rcg_workspace": str(source_rcg_ws),
            "opord_brief_chars": len(opord_brief),
            "opord_brief": opord_brief,
        },
        "sections": [
            {"index": i, "chars": len(s), "lines": len(s.splitlines()), "text": s}
            for i, s in enumerate(pyramid_layers["sections"])
        ],
        "pyramid_layers": {
            "local_up": pyramid_layers["local_up"],
            "global_up": pyramid_layers["global_up"],
            "global_down": pyramid_layers["global_down"],
            "local_down": pyramid_layers["local_down"],
        },
        "pyramid_shapes": dict(recorder.pyramid_shapes),
        "pathways": list(recorder.pathways),
        "calls": recorder.events,
        "shared_interface_header": {
            "chars": len(shared_header_py),
            "lines": len(shared_header_py.splitlines()),
            "header_py": shared_header_py,
            "audit_report": header_audit_report,
        },
        "slot_results": slot_results,
        "rcg_workspace": stage3_info,
        "outputs": {
            "new_state": new_state,
            "new_ctx": new_ctx,
            "assembled_module_py": assembled_module_py,
            "service_output": out_msg.payload,
            "outbound_message": {
                "sender": out_msg.sender,
                "receiver": out_msg.receiver,
                "kind": out_msg.kind,
                "doc_form": out_msg.doc_form,
                "response_recipients": out_msg.response_recipients,
                "suggested_contacts": out_msg.suggested_contacts,
                "chars": len(out_msg.payload),
                "payload": out_msg.payload,
                "plain": out_msg.to_plain(),
            },
        },
    }

    out_trace_path.write_text(json.dumps(trace_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    if not use_mock:
        if LEGACY_WORKER_TRACE_PATH.exists() and not BACKUP_WORKER_TRACE_PATH.exists():
            shutil.copy2(LEGACY_WORKER_TRACE_PATH, BACKUP_WORKER_TRACE_PATH)
            print(f"[BACKUP] Saved pre-Stage-3 trace to {BACKUP_WORKER_TRACE_PATH}", flush=True)
        live_chain_doc = dict(trace_doc)
        live_chain_doc["metadata"] = dict(base_metadata)
        live_chain_doc["metadata"]["chain_exclude"] = False
        CODER_TRACE_JSON_PATH.write_text(json.dumps(live_chain_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"\n[DONE] Stage 3 ({'MOCK' if use_mock else 'LIVE'}) complete in {wall_s:.2f}s | calls={call_counter} "
        f"| slots={len(slot_results)} | symbols={len(REQUIRED_CANVAS_SYMBOLS) - len(missing_21)}/{len(REQUIRED_CANVAS_SYMBOLS)} "
        f"| assembled_lines={len(assembled_module_py.splitlines())} | check_strict={stage3_info['check_strict_passed']} "
        f"| out={out_msg.sender}->{out_msg.receiver} ({out_msg.doc_form})\n"
        f"  rcg_workspace={rcg_target}\n"
        f"  trace={out_trace_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
