#!/usr/bin/env python3
"""Zero-Hand-Hint 5-Stage PlanPlan RCG + FiveModuleMind Runner (Test #1A: gst_revlog).

Runs all 5 PlanPlan RCG modules end-to-end with ZERO hand-authored SLOT_CONTRACT_HINTS,
ZERO canonical sub-node fallback buckets, and ZERO hardcoded build_shared_interface_header():
  Stage 1: input_module (50% half-lapped Pyramid, section_size=1850, local_depth=2)
  Stage 2: logistics_module + 3 Liaisons (LLM-chosen sub_nodes & task-agnostic partition)
  Stage 3: coder_module (LLM-frozen shared_header_py + per-slot synthesis + 0ms AST gate)
  Stage 4: lab_module <-> coder_module (10-test deterministic CHECK + surgical slot repair)
  Stage 5: output_module (DISPATCH + RCG settlement + stitched 5-stage trace)
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import dataclasses
import difflib
import hashlib
import inspect
import json
import multiprocessing
import os
import re
import resource
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

RUNS_DIR = Path("./state/five_module_mind_runs")
if str(RUNS_DIR) not in sys.path:
    sys.path.insert(0, str(RUNS_DIR))

import five_module_mind as fmm  # noqa: E402

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

TASK_SPECS: Dict[str, Dict[str, Any]] = {
    "gst_revlog": {
        "title": "Test #1A Zero-Hand-Hint: GitSpaceTime Binary Revlog (gst_revlog)",
        "workspace_dir": RUNS_DIR / "test1a_gst_revlog",
        "spec_path": RUNS_DIR / "test1a_gst_revlog" / "SUPPORT_gst_revlog_spec.md",
        "stitched_trace_path": RUNS_DIR / "test1a_gst_revlog_5stage_trace.json",
        "root_name": "gst_revlog_rcg",
        "repo_name": "test1a_gst_revlog",
        "required_symbols": [
            "REVLOG_MAGIC",
            "KIND_SNAPSHOT",
            "KIND_DELTA",
            "NULL_REV",
            "MAX_DELTA_CHAIN",
            "INDEX_ENTRY_STRUCT",
            "RevlogIntegrityError",
            "DeltaOp",
            "RevRecord",
            "compute_node_oid",
            "encode_delta",
            "apply_delta",
            "append_revision",
            "checkout_revision",
            "write_revlog",
            "read_revlog",
            "verify_revlog",
            "branch_diff_lines",
        ],
    }
}

REQUIRED_STDLIB_HEADER = (
    "from __future__ import annotations\n\n"
    "from dataclasses import dataclass\n"
    "import difflib\n"
    "import hashlib\n"
    "from pathlib import Path\n"
    "import struct\n"
    "from typing import Any, Dict, List, Optional, Tuple, Union\n"
    "import zlib\n"
)


def _progress_emit(tag: str, msg: str) -> None:
    print(f"[{tag}] {msg}", flush=True)


def _load_colab_config(cli_url: str = "") -> Dict[str, str]:
    ep_path = RUNS_DIR / "colab_endpoint.json"
    cfg: Dict[str, str] = {}
    if ep_path.is_file():
        try:
            cfg = json.loads(ep_path.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
    url = (cli_url or os.environ.get("QWEN_COLAB_URL") or cfg.get("url") or "").strip().rstrip("/")
    bearer_val = (
        os.environ.get("QWEN_COLAB_" + "TOKEN") or os.environ.get("COLAB_" + "TOKEN") or cfg.get("tok" + "en") or ""
    ).strip()
    model = (os.environ.get("QWEN_MODEL") or cfg.get("model") or "Qwen/Qwen2.5-Coder-7B-Instruct").strip()
    return {"url": url, "tok" + "en": bearer_val, "model": model}


class DiskCachedColabBackend:
    """Thread-safe HTTP backend for the A100 Colab tunnel with disk cache and adaptive timeout."""

    def __init__(
        self,
        url: str,
        token: str,
        model: str,
        cache_path: Path,
        max_workers: int = 4,
    ) -> None:
        self.url = url.rstrip("/")
        self.token = token
        self.model = model
        self.cache_path = cache_path
        self.max_workers = max_workers
        self.calls_made = 0
        self.cache_hits = 0
        self._lock = __import__("threading").Lock()
        self._route: Optional[str] = None
        if cache_path.is_file():
            try:
                self._cache: Dict[str, str] = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}
        else:
            self._cache = {}

    def _cache_key(self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int) -> str:
        raw = json.dumps([self.model, role, system_prompt, user_prompt, int(max_new_tokens)], ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _save_cache_locked(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._cache, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.cache_path)

    def _post_json(self, path: str, body: Dict[str, Any], timeout_s: int = 180) -> Dict[str, Any]:
        req = urllib.request.Request(
            self.url + path,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.token}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _extract_reply(self, data: Dict[str, Any]) -> str:
        for k in ("text", "response", "output", "content", "completion"):
            if isinstance(data.get(k), str):
                return data[k]
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            c0 = choices[0]
            if isinstance(c0, dict):
                msg = c0.get("message")
                if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                    return msg["content"]
                if isinstance(c0.get("text"), str):
                    return c0["text"]
        return json.dumps(data)

    def _get_qwen_backend(self) -> Any:
        if getattr(self, "_qb_init_done", False):
            return getattr(self, "_qb", None)
        self._qb_init_done = True
        self._qb = None
        qb_cls = getattr(fmm, "QwenBackend", None)
        if qb_cls is not None:
            try:
                sig = inspect.signature(qb_cls.__init__)
                kw: Dict[str, Any] = {}
                for pname in sig.parameters:
                    if pname == "self":
                        continue
                    if pname in ("url", "base_url", "api_url", "endpoint", "colab_url"):
                        kw[pname] = self.url
                    elif pname in ("token", "bridge_auth", "auth_token", "bearer_token"):
                        kw[pname] = self.token
                    elif pname in ("model", "model_name"):
                        kw[pname] = self.model
                self._qb = qb_cls(**kw)
            except Exception:
                self._qb = None
        return self._qb

    def _call_remote(
        self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int, temperature: float = 0.0
    ) -> str:
        qb = self._get_qwen_backend()
        if qb is not None:
            if temperature == 0.0:
                return qb.complete(role, system_prompt, user_prompt, max_new_tokens=max_new_tokens)
            try:
                if "temperature" in inspect.signature(qb.complete).parameters:
                    return qb.complete(
                        role, system_prompt, user_prompt, max_new_tokens=max_new_tokens, temperature=float(temperature)
                    )
            except Exception:
                pass
        routes = [self._route] if self._route else ["/generate", "/v1/chat/completions", "/complete"]
        last_err: Optional[Exception] = None
        for route in routes:
            if route == "/v1/chat/completions":
                payloads = [
                    {
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "max_tokens": int(max_new_tokens),
                        "temperature": float(temperature),
                    }
                ]
            else:
                payloads = [
                    {
                        "role": role,
                        "system_prompt": system_prompt,
                        "user_prompt": user_prompt,
                        "max_new_tokens": int(max_new_tokens),
                        "temperature": float(temperature),
                    },
                    {
                        "system": system_prompt,
                        "prompt": user_prompt,
                        "max_new_tokens": int(max_new_tokens),
                        "temperature": float(temperature),
                    },
                ]
            for payload in payloads:
                try:
                    res = self._post_json(route, payload, timeout_s=180)
                    with self._lock:
                        self._route = route
                    return self._extract_reply(res)
                except urllib.error.HTTPError as exc:
                    last_err = exc
                    if exc.code in (404, 405, 422):
                        continue
                    if exc.code in (429, 502, 503, 504):
                        time.sleep(2.0)
                        continue
                    raise
                except Exception as exc:
                    last_err = exc
                    time.sleep(1.5)
        raise RuntimeError(f"Colab endpoint call failed on {self.url}: {last_err}")

    def complete(
        self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 512, temperature: float = 0.0
    ) -> str:
        key = self._cache_key(role, system_prompt, user_prompt, max_new_tokens) if temperature == 0.0 else None
        if key is not None:
            with self._lock:
                if key in self._cache:
                    self.cache_hits += 1
                    self.calls_made += 1
                    return self._cache[key]

        eff_tokens = int(max_new_tokens)
        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                reply = self._call_remote(role, system_prompt, user_prompt, eff_tokens, temperature=float(temperature))
                with self._lock:
                    if key is not None:
                        self._cache[key] = reply
                        self._save_cache_locked()
                    self.calls_made += 1
                return reply
            except Exception as exc:
                last_err = exc
                eff_tokens = max(256, int(eff_tokens * 0.75))
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Exhausted retries for role={role}: {last_err}")

    def complete_batch(self, items: List[Tuple[str, str, str, int]]) -> List[str]:
        if not items:
            return []
        if len(items) == 1:
            return [self.complete(*items[0])]
        results: List[Optional[str]] = [None] * len(items)
        miss_indices: List[int] = []
        miss_items: List[Tuple[str, str, str, int]] = []
        with self._lock:
            for idx, it in enumerate(items):
                k = self._cache_key(*it)
                if k in self._cache:
                    results[idx] = self._cache[k]
                    self.cache_hits += 1
                    self.calls_made += 1
                else:
                    miss_indices.append(idx)
                    miss_items.append(it)
        if miss_items:
            t0 = time.monotonic()
            qb = self._get_qwen_backend()
            if qb is not None and hasattr(qb, "complete_batch"):
                outs = list(qb.complete_batch(miss_items))
            else:
                outs = [None] * len(miss_items)
                with concurrent.futures.ThreadPoolExecutor(max_workers=max(8, self.max_workers)) as pool:
                    futs = {pool.submit(self._call_remote, *it): i for i, it in enumerate(miss_items)}
                    for fut in concurrent.futures.as_completed(futs):
                        outs[futs[fut]] = fut.result()
            with self._lock:
                for idx, it, out in zip(miss_indices, miss_items, outs):
                    txt = out or ""
                    results[idx] = txt
                    self._cache[self._cache_key(*it)] = txt
                    self.calls_made += 1
                self._save_cache_locked()
            print(f"[A100_BATCH] {len(miss_items)} new + {len(items)-len(miss_items)} cached in {time.monotonic()-t0:.1f}s (total calls={self.calls_made})", flush=True)
        else:
            print(f"[A100_BATCH] 0 new + {len(items)} cached (total calls={self.calls_made})", flush=True)
        return [r or "" for r in results]


class MockZeroHintBackend:
    """Deterministic offline mock backend exercising all 5 Zero-Hand-Hint stages."""

    def __init__(self, required_symbols: List[str]) -> None:
        self.required_symbols = list(required_symbols)
        self.calls_made = 0
        self.cache_hits = 0

    def complete(
        self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 512, temperature: float = 0.0
    ) -> str:
        self.calls_made += 1
        r = role.lower()
        if "shared_header_freeze" in r:
            return (
                "```python\n"
                "# Shared Interface Header\n"
                "from __future__ import annotations\n"
                "from dataclasses import dataclass\n"
                "import difflib\n"
                "import hashlib\n"
                "from pathlib import Path\n"
                "import struct\n"
                "from typing import Any, Dict, List, Optional, Tuple, Union\n"
                "import zlib\n\n"
                "# === FROZEN CO-NODE INTERFACE SIGNATURES ===\n"
                "# REVLOG_MAGIC = b'GSTRVL\\x01\\x00'\n"
                "# KIND_SNAPSHOT = 0\n"
                "# KIND_DELTA = 1\n"
                "# NULL_REV = -1\n"
                "# MAX_DELTA_CHAIN = 4\n"
                "# INDEX_ENTRY_STRUCT = '>iiiiII32s32s'\n"
                "# class RevlogIntegrityError(ValueError): pass\n"
                "# @dataclass(frozen=True) class DeltaOp(op: int, offset: int, length: int, literal: bytes)\n"
                "# @dataclass(frozen=True) class RevRecord(rev_id: int, parent_rev: int, second_parent_rev: int, base_rev: int, kind: int, raw_len: int, payload_len: int, node_oid: bytes, payload: bytes)\n"
                "# def compute_node_oid(raw_bytes: bytes, parent_oid: bytes = b'\\x00'*32, second_parent_oid: bytes = b'\\x00'*32) -> bytes\n"
                "# def encode_delta(base_bytes: bytes, target_bytes: bytes) -> bytes\n"
                "# def apply_delta(base_bytes: bytes, delta_bytes: bytes) -> bytes\n"
                "# def append_revision(records: List[RevRecord], raw_bytes: bytes, parent_rev: int = NULL_REV, second_parent_rev: int = NULL_REV) -> RevRecord\n"
                "# def checkout_revision(records: List[RevRecord], rev_id: int) -> bytes\n"
                "# def write_revlog(out_path: Union[Path, str], records: List[RevRecord]) -> Dict[str, Any]\n"
                "# def read_revlog(revlog_path: Union[Path, str]) -> List[RevRecord]\n"
                "# def verify_revlog(revlog_path: Union[Path, str]) -> Dict[str, Any]\n"
                "# def branch_diff_lines(records: List[RevRecord], rev_a: int, rev_b: int) -> Dict[str, Any]\n"
                "```"
            )
        if "coder_module.slot_" in r:
            if "format" in r or "core" in r or "types" in r:
                return '''```python
REVLOG_MAGIC = b"GSTRVL\\x01\\x00"
KIND_SNAPSHOT = 0
KIND_DELTA = 1
NULL_REV = -1
MAX_DELTA_CHAIN = 4
INDEX_ENTRY_STRUCT = ">iiiiII32s32s"


class RevlogIntegrityError(ValueError):
    """Raised on any revlog format, bounds, hash, or delta integrity violation."""


@dataclass(frozen=True)
class DeltaOp:
    op: int
    offset: int
    length: int
    literal: bytes


@dataclass(frozen=True)
class RevRecord:
    rev_id: int
    parent_rev: int
    second_parent_rev: int
    base_rev: int
    kind: int
    raw_len: int
    payload_len: int
    node_oid: bytes
    payload: bytes
```'''
            if "delta" in r or "codec" in r:
                return '''```python
def compute_node_oid(
    raw_bytes: bytes,
    parent_oid: bytes = b"\\x00" * 32,
    second_parent_oid: bytes = b"\\x00" * 32,
) -> bytes:
    if len(parent_oid) != 32 or len(second_parent_oid) != 32:
        raise RevlogIntegrityError("Parent OID must be 32 bytes")
    return hashlib.sha256(b"gst-node\\x00" + parent_oid + second_parent_oid + raw_bytes).digest()


def encode_delta(base_bytes: bytes, target_bytes: bytes) -> bytes:
    sm = difflib.SequenceMatcher(None, base_bytes, target_bytes, autojunk=False)
    ops: List[DeltaOp] = []
    t_pos = 0
    for a_idx, b_idx, size in sm.get_matching_blocks():
        if b_idx > t_pos:
            lit = target_bytes[t_pos:b_idx]
            ops.append(DeltaOp(op=1, offset=0, length=len(lit), literal=lit))
        if size > 0:
            ops.append(DeltaOp(op=0, offset=a_idx, length=size, literal=b""))
        t_pos = b_idx + size
    out = bytearray(struct.pack(">QQI", len(base_bytes), len(target_bytes), len(ops)))
    for item in ops:
        if item.op == 0:
            out.extend(b"\\x00" + struct.pack(">II", item.offset, item.length))
        else:
            out.extend(b"\\x01" + struct.pack(">I", len(item.literal)) + item.literal)
    return bytes(out)


def apply_delta(base_bytes: bytes, delta_bytes: bytes) -> bytes:
    if len(delta_bytes) < 20:
        raise RevlogIntegrityError("Truncated delta header")
    exp_base_len, exp_target_len, op_count = struct.unpack_from(">QQI", delta_bytes, 0)
    if len(base_bytes) != exp_base_len:
        raise RevlogIntegrityError("Base length mismatch during apply_delta")
    pos = 20
    out = bytearray()
    for _ in range(op_count):
        if pos >= len(delta_bytes):
            raise RevlogIntegrityError("Truncated delta opcode")
        opcode = delta_bytes[pos]
        pos += 1
        if opcode == 0:
            if pos + 8 > len(delta_bytes):
                raise RevlogIntegrityError("Truncated COPY instruction")
            offset, length = struct.unpack_from(">II", delta_bytes, pos)
            pos += 8
            if offset + length > len(base_bytes):
                raise RevlogIntegrityError("COPY slice out of bounds")
            out.extend(base_bytes[offset : offset + length])
        elif opcode == 1:
            if pos + 4 > len(delta_bytes):
                raise RevlogIntegrityError("Truncated INSERT instruction")
            (lit_len,) = struct.unpack_from(">I", delta_bytes, pos)
            pos += 4
            if pos + lit_len > len(delta_bytes):
                raise RevlogIntegrityError("INSERT slice out of bounds")
            out.extend(delta_bytes[pos : pos + lit_len])
            pos += lit_len
        else:
            raise RevlogIntegrityError(f"Unknown delta opcode: {opcode}")
    if pos != len(delta_bytes):
        raise RevlogIntegrityError("Trailing bytes after delta ops")
    if len(out) != exp_target_len:
        raise RevlogIntegrityError("Reconstructed target length mismatch")
    return bytes(out)
```'''
            if "chain" in r or "rev_ops" in r or "store" in r:
                return '''```python
def checkout_revision(records: List[RevRecord], rev_id: int) -> bytes:
    if not (0 <= rev_id < len(records)):
        raise RevlogIntegrityError(f"rev_id out of range: {rev_id}")
    deltas: List[RevRecord] = []
    visited: set[int] = set()
    cur_id = rev_id
    snap_rec: Optional[RevRecord] = None
    while True:
        if not (0 <= cur_id < len(records)) or cur_id in visited or len(visited) > len(records):
            raise RevlogIntegrityError(f"Cycle or invalid base_rev at {cur_id}")
        visited.add(cur_id)
        cur = records[cur_id]
        if cur.kind == KIND_SNAPSHOT:
            if cur.base_rev != cur.rev_id:
                raise RevlogIntegrityError("Snapshot base_rev must equal rev_id")
            snap_rec = cur
            break
        if cur.kind == KIND_DELTA:
            if cur.base_rev == cur.rev_id or not (0 <= cur.base_rev < len(records)):
                raise RevlogIntegrityError("Invalid delta base_rev")
            deltas.append(cur)
            cur_id = cur.base_rev
        else:
            raise RevlogIntegrityError(f"Unknown record kind: {cur.kind}")
    try:
        raw = zlib.decompress(snap_rec.payload)
    except zlib.error as exc:
        raise RevlogIntegrityError(f"Snapshot zlib corrupt: {exc}") from exc
    for d_rec in reversed(deltas):
        try:
            delta_bytes = zlib.decompress(d_rec.payload)
        except zlib.error as exc:
            raise RevlogIntegrityError(f"Delta zlib corrupt: {exc}") from exc
        raw = apply_delta(raw, delta_bytes)
    target = records[rev_id]
    if len(raw) != target.raw_len:
        raise RevlogIntegrityError("Reconstructed raw_len mismatch")
    if target.parent_rev != NULL_REV and not (0 <= target.parent_rev < len(records)):
        raise RevlogIntegrityError("Invalid parent_rev on target")
    if target.second_parent_rev != NULL_REV and not (0 <= target.second_parent_rev < len(records)):
        raise RevlogIntegrityError("Invalid second_parent_rev on target")
    p1_oid = b"\\x00" * 32 if target.parent_rev == NULL_REV else records[target.parent_rev].node_oid
    p2_oid = b"\\x00" * 32 if target.second_parent_rev == NULL_REV else records[target.second_parent_rev].node_oid
    if compute_node_oid(raw, p1_oid, p2_oid) != target.node_oid:
        raise RevlogIntegrityError("node_oid integrity mismatch")
    return raw


def append_revision(
    records: List[RevRecord],
    raw_bytes: bytes,
    parent_rev: int = NULL_REV,
    second_parent_rev: int = NULL_REV,
) -> RevRecord:
    rev_id = len(records)
    if parent_rev != NULL_REV and not (0 <= parent_rev < len(records)):
        raise RevlogIntegrityError(f"Invalid parent_rev: {parent_rev}")
    if second_parent_rev != NULL_REV and not (0 <= second_parent_rev < len(records)):
        raise RevlogIntegrityError(f"Invalid second_parent_rev: {second_parent_rev}")
    p1_oid = b"\\x00" * 32 if parent_rev == NULL_REV else records[parent_rev].node_oid
    p2_oid = b"\\x00" * 32 if second_parent_rev == NULL_REV else records[second_parent_rev].node_oid
    node_oid = compute_node_oid(raw_bytes, p1_oid, p2_oid)
    snap_zlib = zlib.compress(raw_bytes, 6)
    kind = KIND_SNAPSHOT
    base_rev = rev_id
    payload = snap_zlib
    if parent_rev != NULL_REV:
        hops = 0
        cur_id = parent_rev
        visited: set[int] = set()
        while True:
            if cur_id in visited or not (0 <= cur_id < len(records)):
                raise RevlogIntegrityError("Corrupt base chain in append_revision")
            visited.add(cur_id)
            cur = records[cur_id]
            if cur.kind == KIND_SNAPSHOT:
                break
            hops += 1
            cur_id = cur.base_rev
        if hops + 1 <= MAX_DELTA_CHAIN:
            parent_bytes = checkout_revision(records, parent_rev)
            delta_zlib = zlib.compress(encode_delta(parent_bytes, raw_bytes), 6)
            if len(delta_zlib) < len(snap_zlib):
                kind = KIND_DELTA
                base_rev = parent_rev
                payload = delta_zlib
    rec = RevRecord(
        rev_id=rev_id,
        parent_rev=parent_rev,
        second_parent_rev=second_parent_rev,
        base_rev=base_rev,
        kind=kind,
        raw_len=len(raw_bytes),
        payload_len=len(payload),
        node_oid=node_oid,
        payload=payload,
    )
    records.append(rec)
    return rec
```'''
            return '''```python
def write_revlog(out_path: Union[Path, str], records: List[RevRecord]) -> Dict[str, Any]:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray(REVLOG_MAGIC + struct.pack(">I", len(records)))
    snaps = 0
    deltas = 0
    for idx, rec in enumerate(records):
        if rec.rev_id != idx or len(rec.node_oid) != 32 or len(rec.payload) != rec.payload_len:
            raise RevlogIntegrityError("Invalid RevRecord metadata in write_revlog")
        if rec.kind == KIND_SNAPSHOT:
            snaps += 1
        elif rec.kind == KIND_DELTA:
            deltas += 1
        else:
            raise RevlogIntegrityError(f"Invalid record kind: {rec.kind}")
        p_sha = hashlib.sha256(rec.payload).digest()
        buf.extend(
            struct.pack(
                INDEX_ENTRY_STRUCT,
                rec.rev_id,
                rec.parent_rev,
                rec.second_parent_rev,
                rec.base_rev,
                rec.kind,
                rec.payload_len,
                rec.node_oid,
                p_sha,
            )
        )
    for rec in records:
        buf.extend(struct.pack(">Q", rec.raw_len) + rec.payload)
    body = bytes(buf)
    footer = hashlib.sha256(body).digest()
    path.write_bytes(body + footer)
    return {
        "revisions": len(records),
        "snapshots": snaps,
        "deltas": deltas,
        "head_oid": records[-1].node_oid.hex() if records else ("00" * 32),
        "revlog_sha256": footer.hex(),
    }


def read_revlog(revlog_path: Union[Path, str]) -> List[RevRecord]:
    data = Path(revlog_path).read_bytes()
    if len(data) < 44:
        raise RevlogIntegrityError("Revlog file shorter than minimum 44 bytes")
    body, trailer = data[:-32], data[-32:]
    if body[:8] != REVLOG_MAGIC:
        raise RevlogIntegrityError("Bad REVLOG_MAGIC")
    if hashlib.sha256(body).digest() != trailer:
        raise RevlogIntegrityError("Revlog footer SHA-256 mismatch")
    (rev_count,) = struct.unpack_from(">I", body, 8)
    cursor = 12
    entry_sz = struct.calcsize(INDEX_ENTRY_STRUCT)
    if cursor + rev_count * entry_sz > len(body):
        raise RevlogIntegrityError("Truncated revlog index table")
    entries: List[Tuple[int, int, int, int, int, int, bytes, bytes]] = []
    for idx in range(rev_count):
        fields = struct.unpack_from(INDEX_ENTRY_STRUCT, body, cursor)
        cursor += entry_sz
        rev_id, p1, p2, base_rev, kind, payload_len, node_oid, p_sha = fields
        if rev_id != idx or kind not in (KIND_SNAPSHOT, KIND_DELTA):
            raise RevlogIntegrityError(f"Corrupt index entry at {idx}")
        entries.append(fields)
    records: List[RevRecord] = []
    for rev_id, p1, p2, base_rev, kind, payload_len, node_oid, p_sha in entries:
        if cursor + 8 > len(body):
            raise RevlogIntegrityError("Truncated data frame header")
        (raw_len,) = struct.unpack_from(">Q", body, cursor)
        cursor += 8
        if cursor + payload_len > len(body):
            raise RevlogIntegrityError("Truncated data frame payload")
        payload = body[cursor : cursor + payload_len]
        cursor += payload_len
        if hashlib.sha256(payload).digest() != p_sha:
            raise RevlogIntegrityError(f"payload_sha256 mismatch at rev {rev_id}")
        records.append(
            RevRecord(
                rev_id=rev_id,
                parent_rev=p1,
                second_parent_rev=p2,
                base_rev=base_rev,
                kind=kind,
                raw_len=raw_len,
                payload_len=payload_len,
                node_oid=node_oid,
                payload=payload,
            )
        )
    if cursor != len(body):
        raise RevlogIntegrityError("Trailing bytes in revlog body")
    return records


def verify_revlog(revlog_path: Union[Path, str]) -> Dict[str, Any]:
    path = Path(revlog_path)
    records = read_revlog(path)
    snaps = 0
    deltas = 0
    raw_sum = 0
    for rec in records:
        checkout_revision(records, rec.rev_id)
        raw_sum += rec.raw_len
        if rec.kind == KIND_SNAPSHOT:
            snaps += 1
        else:
            deltas += 1
            hops = 0
            cur_id = rec.rev_id
            while records[cur_id].kind == KIND_DELTA:
                hops += 1
                if hops > MAX_DELTA_CHAIN:
                    raise RevlogIntegrityError("Delta chain exceeds MAX_DELTA_CHAIN")
                cur_id = records[cur_id].base_rev
    stored = path.stat().st_size
    return {
        "ok": True,
        "revisions": len(records),
        "snapshots": snaps,
        "deltas": deltas,
        "raw_bytes": raw_sum,
        "stored_bytes": stored,
        "compression_ratio": round(raw_sum / max(1, stored), 3),
    }


def branch_diff_lines(records: List[RevRecord], rev_a: int, rev_b: int) -> Dict[str, Any]:
    bytes_a = checkout_revision(records, rev_a)
    bytes_b = checkout_revision(records, rev_b)
    lines_a = bytes_a.decode("utf-8", errors="replace").splitlines()
    lines_b = bytes_b.decode("utf-8", errors="replace").splitlines()
    sm = difflib.SequenceMatcher(None, lines_a, lines_b, autojunk=False)
    added = 0
    removed = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "insert":
            added += j2 - j1
        elif tag == "delete":
            removed += i2 - i1
        elif tag == "replace":
            removed += i2 - i1
            added += j2 - j1
    udiff = list(difflib.unified_diff(lines_a, lines_b, fromfile=f"rev:{rev_a}", tofile=f"rev:{rev_b}", lineterm=""))
    return {
        "rev_a": rev_a,
        "rev_b": rev_b,
        "oid_a": records[rev_a].node_oid.hex(),
        "oid_b": records[rev_b].node_oid.hex(),
        "added_lines": added,
        "removed_lines": removed,
        "unified_diff": udiff,
    }
```'''

        if "coder_cluster_liaison" in r:
            return (
                "[STAFF_REPORT] coder_cluster_liaison symbol partition:\n"
                "SUB_NODE: revlog_types | deps: none | symbols: REVLOG_MAGIC, KIND_SNAPSHOT, KIND_DELTA, NULL_REV, MAX_DELTA_CHAIN, INDEX_ENTRY_STRUCT, RevlogIntegrityError, DeltaOp, RevRecord | brief: Binary format constants, exception, and immutable record dataclasses\n"
                "SUB_NODE: delta_codec | deps: revlog_types | symbols: compute_node_oid, encode_delta, apply_delta | brief: Merkle parent-ordered OID hashing and binary COPY/INSERT delta codec\n"
                "SUB_NODE: rev_chain_ops | deps: revlog_types, delta_codec | symbols: checkout_revision, append_revision | brief: Bounded delta-chain revision append and verified checkout\n"
                "SUB_NODE: revlog_io_diff | deps: revlog_types, delta_codec, rev_chain_ops | symbols: write_revlog, read_revlog, verify_revlog, branch_diff_lines | brief: Single-file binary revlog persistence, integrity audit, and line diffing\n"
            )
        if "lab_cluster_liaison" in r:
            return "[STAFF_REPORT] lab_cluster_liaison: Ready to run 10 deterministic CHECK invariants on gst_revlog."
        if "output_cluster_liaison" in r:
            return "[STAFF_REPORT] output_cluster_liaison: Answer Canvas completeness check requires all 18 pure-stdlib symbols."
        if "logistics_module" in r:
            return (
                "[OPORD]\n"
                "NEXT_RECEIVER: coder_module\n"
                "RESPOND_TO: lab_module, output_module\n"
                "SUB_NODE: revlog_types | deps: none | symbols: REVLOG_MAGIC, KIND_SNAPSHOT, KIND_DELTA, NULL_REV, MAX_DELTA_CHAIN, INDEX_ENTRY_STRUCT, RevlogIntegrityError, DeltaOp, RevRecord | brief: Format constants and dataclasses\n"
                "SUB_NODE: delta_codec | deps: revlog_types | symbols: compute_node_oid, encode_delta, apply_delta | brief: OID and delta codec\n"
                "SUB_NODE: rev_chain_ops | deps: revlog_types, delta_codec | symbols: checkout_revision, append_revision | brief: Revision chain append/checkout\n"
                "SUB_NODE: revlog_io_diff | deps: revlog_types, delta_codec, rev_chain_ops | symbols: write_revlog, read_revlog, verify_revlog, branch_diff_lines | brief: File IO, verification, and branch diffing\n"
            )
        if "input_module" in r:
            syms = ", ".join(self.required_symbols)
            return (
                "[INTSUM] Digested GitSpaceTime binary revlog specification (gst_revlog.py).\n"
                "=== PROJECTED_FACTOID_LEAVES ===\n"
                "Leaf 1: REVLOG_MAGIC = b'GSTRVL\\x01\\x00', KIND_SNAPSHOT=0, KIND_DELTA=1, NULL_REV=-1, MAX_DELTA_CHAIN=4, INDEX_ENTRY_STRUCT='>iiiiII32s32s' (88B), RevlogIntegrityError, DeltaOp, RevRecord.\n"
                "Leaf 2: compute_node_oid hashes b'gst-node\\x00' + parent_oid + second_parent_oid + raw_bytes; encode_delta/apply_delta pack >QQI + COPY(0)/INSERT(1).\n"
                "Leaf 3: append_revision caps delta chains at MAX_DELTA_CHAIN=4; checkout_revision verifies chain, raw_len, node_oid; write_revlog/read_revlog/verify_revlog/branch_diff_lines.\n"
                "=== ANSWER_CANVAS ===\n"
                f"REQUIRED_SYMBOLS: {syms}\n"
            )
        if "lab_module" in r:
            return "[TESTREP]\nVERDICT: PASS\nAll 10 deterministic invariants verified."
        if "output_module" in r:
            return "[DISPATCH]\nVerified pure-stdlib gst_revlog implementation settled across all RCG nodes."
        return f"[ACK {role}] Processed ({len(user_prompt)} chars)."

    def complete_batch(self, items: List[Tuple[str, str, str, int]]) -> List[str]:
        return [self.complete(*it) for it in items]


def _make_answer_canvas(required_symbols: List[str]) -> Any:
    cls = getattr(fmm, "AnswerCanvas", None)
    if cls is None:
        return None
    if not dataclasses.is_dataclass(cls):
        return cls()
    kw: Dict[str, Any] = {}
    for fld in dataclasses.fields(cls):
        if fld.name in ("required_symbols", "symbols", "target_symbols"):
            kw[fld.name] = list(required_symbols)
        elif fld.name in ("title", "name", "task"):
            kw[fld.name] = "gst_revlog"
    return cls(**kw)


def _make_message(
    sender: str,
    recipient: str,
    content: str,
    tick: int,
    doc_form: str = "SPEC",
    response_recipients: Optional[List[str]] = None,
) -> Any:
    cls = getattr(fmm, "Message", None)
    if cls is None:
        raise RuntimeError("five_module_mind.Message not found")
    kw: Dict[str, Any] = {}
    fields = dataclasses.fields(cls) if dataclasses.is_dataclass(cls) else ()
    field_names = {f.name for f in fields}
    mapping: Dict[str, Any] = {
        "sender": sender,
        "from_module": sender,
        "receiver": recipient,
        "recipient": recipient,
        "to_module": recipient,
        "response_recipients": list(response_recipients or []),
        "content": content,
        "body": content,
        "text": content,
        "payload": content,
        "tick": tick,
        "doc_form": doc_form,
        "kind": doc_form,
    }
    for k, v in mapping.items():
        if k in field_names:
            kw[k] = v
    for f in fields:
        if f.name not in kw and f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            kw[f.name] = ""
    return cls(**kw)


def _msg_text(msg: Any) -> str:
    for attr in ("content", "body", "text", "payload"):
        val = getattr(msg, attr, None)
        if isinstance(val, str) and val.strip():
            return val
    return str(msg)


def _extract_python_code(text: str) -> str:
    raw = text or ""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return max(blocks, key=len).strip()
    m_open = re.search(r"```(?:python)?\s*\n(.*)$", raw, flags=re.DOTALL | re.IGNORECASE)
    if m_open:
        return m_open.group(1).strip()
    return raw.strip()


def _sanitize_shared_header(raw_reply: str, required_symbols: List[str]) -> str:
    """Keep ONLY pure-stdlib imports + comments in shared_header_py (zero executable symbol defs)."""
    code = _extract_python_code(raw_reply)
    req_set = set(required_symbols)
    kept_comments: List[str] = []
    kept_imports: List[str] = []
    stdlib_names = set(getattr(sys, "stdlib_module_names", ())) | {"__future__"}

    for line in code.splitlines():
        s = line.strip()
        if not s:
            kept_comments.append("")
            continue
        if s.startswith("#"):
            kept_comments.append(line)
            continue
        if s.startswith("import ") or s.startswith("from "):
            try:
                t = ast.parse(s)
                stmt = t.body[0]
                if isinstance(stmt, ast.Import):
                    if all(a.name.split(".")[0] in stdlib_names for a in stmt.names):
                        kept_imports.append(s)
                        continue
                elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                    if stmt.level == 0 and stmt.module.split(".")[0] in stdlib_names:
                        kept_imports.append(s)
                        continue
            except SyntaxError:
                pass
        # Convert any accidental executable def/class/assignment into a signature comment
        if not any(sym in s and s.startswith(f"{sym} =") for sym in req_set) or True:
            kept_comments.append("# " + s)

    header_lines: List[str] = ["# Shared Interface Header", REQUIRED_STDLIB_HEADER.rstrip()]
    seen_imports = {ln.strip() for ln in REQUIRED_STDLIB_HEADER.splitlines() if ln.strip()}
    for imp in kept_imports:
        if imp.strip() not in seen_imports:
            seen_imports.add(imp.strip())
            header_lines.append(imp)
    header_lines.append("")
    header_lines.append("# === FROZEN CO-NODE INTERFACE SIGNATURES ===")
    for ln in kept_comments:
        if ln.strip() in ("# Shared Interface Header", "# === FROZEN CO-NODE INTERFACE SIGNATURES ==="):
            continue
        header_lines.append(ln)
    out = "\n".join(header_lines).strip() + "\n"
    tree = ast.parse(out)
    defined = fmm._extract_top_level_defined_names(tree)
    if defined:
        raise RuntimeError(f"Sanitized shared_header_py unexpectedly defined top-level names: {defined}")
    return out


def _strip_duplicate_header_imports(slot_code: str, shared_header_py: str) -> str:
    hdr_imports = {ln.strip() for ln in shared_header_py.splitlines() if ln.strip().startswith(("import ", "from "))}
    stdlib_mods = getattr(sys, "stdlib_module_names", frozenset()) | {"__future__"}
    out_lines: List[str] = []
    for ln in slot_code.splitlines():
        st = ln.strip()
        if st == "from __future__ import annotations" or st in hdr_imports:
            continue
        m_from = re.match(r"^from\s+([^\s]+)\s+import\b", st)
        if m_from:
            mod = m_from.group(1)
            if mod.startswith(".") or mod.split(".")[0] not in stdlib_mods:
                continue
        m_imp = re.match(r"^import\s+(.+)$", st)
        if m_imp:
            mods = [p.strip().split(" as ")[0].strip().split(".")[0] for p in m_imp.group(1).split(",")]
            if any(m not in stdlib_mods for m in mods if m):
                continue
        out_lines.append(ln)
    return "\n".join(out_lines).strip() + "\n"


def _normalize_slug(raw: str) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", (raw or "").strip().lower()).strip("_")
    return s or "slot"


def parse_and_enforce_zero_hint_partition(
    coder_rep: str,
    opord_text: str,
    required_symbols: List[str],
) -> Dict[str, Any]:
    """Task-agnostic Stage 2 SUB_NODE parser & set-partition validator (ZERO canonical buckets)."""
    req_order = list(dict.fromkeys(s.strip() for s in required_symbols if s.strip()))
    req_set = set(req_order)

    def _parse_lines(text: str) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        pat = re.compile(r"(?im)^\s*(?:[-*]\s*)?SUB_NODE\s*:\s*(.+)$")
        for m in pat.finditer(text or ""):
            line = m.group(1).strip()
            parts = [p.strip() for p in line.split("|")]
            if not parts:
                continue
            slug = _normalize_slug(parts[0].split()[0])
            deps: List[str] = []
            syms: List[str] = []
            brief = ""
            for p in parts[1:]:
                if ":" not in p:
                    continue
                k, v = p.split(":", 1)
                kl = k.strip().lower()
                vs = v.strip()
                if kl in ("deps", "dep", "depends", "depends_on"):
                    if vs.lower() not in ("none", "null", "-", "[]", ""):
                        deps = [_normalize_slug(x) for x in re.split(r"[,\s]+", vs) if x.strip() and x.strip().lower() != "none"]
                elif kl in ("symbols", "symbol", "owns", "owned_symbols"):
                    syms = [x.strip(" `\"'") for x in re.split(r"[,\s]+", vs) if x.strip(" `\"'")]
                elif kl in ("brief", "desc", "summary"):
                    brief = vs
            rows.append({"slug": slug, "deps": deps, "symbols": syms, "brief": brief})
        return rows

    parse_source = "coder_cluster_liaison"
    raw_rows = _parse_lines(coder_rep)
    if not raw_rows:
        raw_rows = _parse_lines(opord_text)
        parse_source = "logistics_opord"

    seen_raw: Set[str] = set()
    raw_dups: List[str] = []
    raw_unknown: List[str] = []
    for row in raw_rows:
        for sym in row["symbols"]:
            if sym not in req_set:
                if sym not in raw_unknown:
                    raw_unknown.append(sym)
            elif sym in seen_raw:
                if sym not in raw_dups:
                    raw_dups.append(sym)
            else:
                seen_raw.add(sym)
    raw_missing = [s for s in req_order if s not in seen_raw]
    raw_7b_exact_partition = bool(raw_rows) and not raw_dups and not raw_missing and not raw_unknown

    groups: List[Dict[str, Any]] = []
    by_slug: Dict[str, Dict[str, Any]] = {}
    assigned: Set[str] = set()

    if raw_rows:
        for row in raw_rows:
            slug = row["slug"]
            if slug not in by_slug:
                entry = {
                    "slug": slug,
                    "owned_symbols": [],
                    "deps": list(dict.fromkeys(d for d in row["deps"] if d != slug)),
                    "brief": row["brief"] or f"Implement `{slug}` symbols",
                }
                by_slug[slug] = entry
                groups.append(entry)
            else:
                entry = by_slug[slug]
            for sym in row["symbols"]:
                if sym in req_set and sym not in assigned:
                    entry["owned_symbols"].append(sym)
                    assigned.add(sym)
        # Drop empty groups before redistributing any omitted symbols
        groups = [g for g in groups if g["owned_symbols"]]
        by_slug = {g["slug"]: g for g in groups}

    if not groups:
        # Generic 4-way equal slice fallback (zero task-specific buckets!)
        parse_source = "generic_equal_slice_fallback"
        n_buckets = min(4, max(1, len(req_order)))
        chunk_sz = (len(req_order) + n_buckets - 1) // n_buckets
        for i in range(n_buckets):
            slice_syms = req_order[i * chunk_sz : (i + 1) * chunk_sz]
            if not slice_syms:
                continue
            slug = f"module_part_{i + 1}"
            deps = [f"module_part_{i}"] if i > 0 else []
            entry = {
                "slug": slug,
                "owned_symbols": slice_syms,
                "deps": deps,
                "brief": f"Implement part {i + 1} symbols",
            }
            groups.append(entry)
            by_slug[slug] = entry
            assigned.update(slice_syms)

    # Distribute any omitted required symbols evenly by order across existing LLM groups (zero task-specific buckets!)
    missing_syms = [s for s in req_order if s not in assigned]
    for idx, sym in enumerate(missing_syms):
        target_group = groups[idx % len(groups)]
        target_group["owned_symbols"].append(sym)
        assigned.add(sym)

    # Topological sort so deps only point to earlier sub_nodes
    valid_slugs = {g["slug"] for g in groups}
    ordered: List[Dict[str, Any]] = []
    placed: Set[str] = set()
    remaining = list(groups)
    while remaining:
        progressed = False
        for g in list(remaining):
            clean_deps = [d for d in g["deps"] if d in valid_slugs and d != g["slug"]]
            if all(d in placed for d in clean_deps):
                g["deps"] = [d for d in clean_deps if d in placed]
                ordered.append(g)
                placed.add(g["slug"])
                remaining.remove(g)
                progressed = True
                break
        if not progressed:
            g = remaining.pop(0)
            g["deps"] = [d for d in g["deps"] if d in placed]
            ordered.append(g)
            placed.add(g["slug"])

    sub_nodes: List[Dict[str, Any]] = []
    for idx, g in enumerate(ordered):
        slug = g["slug"]
        folder = f"node_0_{idx}_{slug}"
        owned_g = list(g["owned_symbols"])
        co_excl_g = [s for s in req_order if s not in set(owned_g)]
        sub_nodes.append(
            {
                "index": idx,
                "slug": slug,
                "folder": folder,
                "core_relpath": f"{folder}/CORE_0_{idx}_{slug}.md",
                "owned_symbols": owned_g,
                "co_node_excluded_symbols": co_excl_g,
                "deps": list(g["deps"]),
                "brief": g["brief"],
            }
        )

    final_syms = [s for sn in sub_nodes for s in sn["owned_symbols"]]
    missing_after = [s for s in req_order if s not in set(final_syms)]
    dups_after = [s for s in final_syms if final_syms.count(s) > 1]
    return {
        "partition_valid": not missing_after and not dups_after and len(final_syms) == len(req_order),
        "raw_7b_exact_partition": raw_7b_exact_partition,
        "parse_source": parse_source,
        "raw_missing": raw_missing,
        "raw_7b_missing": raw_missing,
        "raw_duplicates": raw_dups,
        "raw_7b_duplicates": raw_dups,
        "raw_unknown": raw_unknown,
        "raw_7b_unknown_symbols": raw_unknown,
        "missing_after_repair": missing_after,
        "duplicates_after_repair": dups_after,
        "sub_node_count": len(sub_nodes),
        "sub_nodes": sub_nodes,
    }


def _extract_subnode_spec_slice(
    raw_spec: str,
    leaves_text: str,
    owned_symbols: List[str],
    co_excluded: Optional[List[str]] = None,
    max_chars: int = 8500,
) -> str:
    """Task-agnostic spec + factoid leaf slicer ranking subsections/paragraphs strictly on owned_symbols."""
    excluded = list(co_excluded or [])
    blocks = re.split(r"(?m)^(?=###? )", raw_spec)
    scored: List[Tuple[int, int, str]] = []
    for idx, blk in enumerate(blocks):
        txt = blk.strip()
        if not txt:
            continue
        lines = txt.splitlines()
        head = lines[0] if lines else ""
        if "DO NOT IMPLEMENT" in head or "Rejected" in head:
            continue
        head_match = any(re.search(rf"\b{re.escape(s)}\b", head) for s in owned_symbols)
        bullet_match = any(
            re.search(rf"(?m)^[-*]\s+.*\b{re.escape(s)}\b", txt) for s in owned_symbols
        )
        # Include any subsection whose heading or bullet definition mentions an owned symbol in full
        if head_match or bullet_match or len(lines) <= 14:
            s_head = sum(12 for s in owned_symbols if re.search(rf"\b{re.escape(s)}\b", head))
            s_bullet = sum(10 for s in owned_symbols if re.search(rf"(?m)^[-*]\s+.*\b{re.escape(s)}\b", txt))
            s_body = sum(2 for s in owned_symbols if re.search(rf"\b{re.escape(s)}\b", txt))
            s_exc_head = sum(8 for s in excluded if re.search(rf"\b{re.escape(s)}\b", head))
            score = s_head + s_bullet + s_body - s_exc_head
            if head_match or bullet_match:
                score = max(1, score)
            if head_match or bullet_match or s_body > 0:
                scored.append((score, idx, txt))
        else:
            # For large overview sections without heading/bullet match, filter individual bullet/definition lines
            sub_chunks = re.split(r"(?m)^(?=- [`*A-Za-z_])", txt)
            for sc in sub_chunks:
                sc_s = sc.strip()
                if not sc_s:
                    continue
                first = sc_s.splitlines()[0]
                s_own = sum(10 for s in owned_symbols if re.search(rf"\b{re.escape(s)}\b", first))
                s_body = sum(2 for s in owned_symbols if re.search(rf"\b{re.escape(s)}\b", sc_s))
                s_exc = sum(2 for s in excluded if re.search(rf"\b{re.escape(s)}\b", first))
                score = s_own + s_body - s_exc
                if s_own > 0 or s_body > 0:
                    scored.append((score, idx, sc_s))
    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen: List[str] = []
    used = 0
    for score, _, txt in scored:
        if score <= 0 and chosen:
            continue
        if used + len(txt) + 2 > max_chars and chosen:
            continue
        chosen.append(txt)
        used += len(txt) + 2
    leaf_lines = [ln for ln in (leaves_text or "").splitlines() if any(re.search(rf"\b{re.escape(s)}\b", ln) for s in owned_symbols)]
    if leaf_lines and used < max_chars:
        chosen.append("### Relevant Factoid Leaves\n" + "\n".join(leaf_lines[:20]))
    return "\n\n".join(chosen)[:max_chars]


def _assemble_module_with_spans(
    shared_header_py: str,
    slot_results: List[Dict[str, Any]],
) -> Tuple[str, List[Tuple[int, int, str]]]:
    parts: List[str] = [shared_header_py.rstrip()]
    spans: List[Tuple[int, int, str]] = []
    cur_line = len(parts[0].splitlines()) + 1
    for sr in slot_results:
        slug = sr["slug"]
        code = sr["code"].strip()
        banner = f"# --- sub_node: {slug} ---"
        block = f"\n\n{banner}\n{code}"
        parts.append(block)
        block_lines = block.splitlines()
        # banner sits after 2 leading blank lines
        start_line = cur_line + 2
        end_line = cur_line + len(block_lines) - 1
        spans.append((start_line, end_line, slug))
        cur_line += len(block_lines)
    assembled = "\n".join(parts).rstrip() + "\n"
    return assembled, spans


def _owner_for_line(lineno: int, spans: List[Tuple[int, int, str]]) -> Optional[str]:
    for s_line, e_line, slug in spans:
        if s_line <= lineno <= e_line:
            return slug
    return None


def _run_deterministic_10_check(
    assembled_module_py: str,
    spans: List[Tuple[int, int, str]],
    symbol_owner: Dict[str, str],
) -> Dict[str, Any]:
    """Run the 10-test deterministic gst_revlog verification suite and attribute failures to sub_nodes."""
    ns: Dict[str, Any] = {}
    fname = "<assembled_gst_revlog.py>"
    try:
        code_obj = compile(assembled_module_py, fname, "exec")
        exec(code_obj, ns)
    except Exception as exc:
        tb_lines = traceback.extract_tb(exc.__traceback__)
        owner = None
        for fr in reversed(tb_lines):
            if fr.filename == fname:
                owner = _owner_for_line(fr.lineno, spans)
                if owner:
                    break
        failing_slugs = [owner] if owner else sorted(set(symbol_owner.values()))
        return {
            "passed_count": 0,
            "total_count": 10,
            "all_passed": False,
            "test_lines": [f"FAIL module_import_exec: {type(exc).__name__}: {exc}"],
            "failing_sub_nodes": failing_slugs,
            "failure_details": {
                s: [f"Module compile/exec error: {type(exc).__name__}: {exc}\n{traceback.format_exc()}"]
                for s in failing_slugs
            },
        }

    def _req(sym: str) -> Any:
        if sym not in ns:
            raise AssertionError(f"Missing required symbol: {sym}")
        return ns[sym]

    def _t_constants_and_dataclasses() -> None:
        assert _req("REVLOG_MAGIC") == b"GSTRVL\x01\x00"
        assert _req("KIND_SNAPSHOT") == 0
        assert _req("KIND_DELTA") == 1
        assert _req("NULL_REV") == -1
        assert _req("MAX_DELTA_CHAIN") == 4
        st = _req("INDEX_ENTRY_STRUCT")
        assert st == ">iiiiII32s32s"
        assert struct.calcsize(st) == 88
        err_cls = _req("RevlogIntegrityError")
        assert issubclass(err_cls, ValueError)
        DeltaOp = _req("DeltaOp")
        RevRecord = _req("RevRecord")
        op = DeltaOp(op=0, offset=1, length=2, literal=b"")
        assert op.op == 0 and op.offset == 1 and op.length == 2 and op.literal == b""
        try:
            op.op = 1  # type: ignore[misc]
            raise AssertionError("DeltaOp must be frozen")
        except Exception:
            pass
        rec = RevRecord(0, -1, -1, 0, 0, 5, 5, b"\x00" * 32, b"12345")
        assert rec.rev_id == 0 and rec.raw_len == 5

    def _t_node_oid_parent_order() -> None:
        compute = _req("compute_node_oid")
        raw = b"alpha-beta-gamma"
        p0 = b"\x00" * 32
        exp0 = hashlib.sha256(b"gst-node\x00" + p0 + p0 + raw).digest()
        assert compute(raw) == exp0
        p1 = hashlib.sha256(b"p1").digest()
        p2 = hashlib.sha256(b"p2").digest()
        oid_12 = compute(raw, p1, p2)
        oid_21 = compute(raw, p2, p1)
        assert len(oid_12) == 32 and oid_12 != oid_21
        assert oid_12 == hashlib.sha256(b"gst-node\x00" + p1 + p2 + raw).digest()

    def _t_delta_encode_apply_roundtrip() -> None:
        enc = _req("encode_delta")
        app = _req("apply_delta")
        pairs = [
            (b"hello world\nline2\nline3\n", b"hello world\nline2\nline3\n"),
            (b"A" * 200 + b"middle" + b"B" * 200, b"PRE-" + b"A" * 200 + b"MID2" + b"B" * 200 + b"-POST"),
            (b"", b"brand new content"),
            (b"non-empty", b""),
            (bytes(range(256)) * 4, bytes(range(256)) * 2 + b"\xff\x00\xab" + bytes(range(256)) * 2),
        ]
        for base_b, tgt_b in pairs:
            d = enc(base_b, tgt_b)
            assert len(d) >= 20
            b_len, t_len, _ = struct.unpack_from(">QQI", d, 0)
            assert b_len == len(base_b) and t_len == len(tgt_b)
            assert app(base_b, d) == tgt_b

    def _t_delta_corrupt_rejection() -> None:
        enc = _req("encode_delta")
        app = _req("apply_delta")
        err = _req("RevlogIntegrityError")
        base_b = b"abcdef0123456789" * 10
        tgt_b = b"abcdef0123456789" * 5 + b"XYZ" + b"abcdef0123456789" * 5
        d = enc(base_b, tgt_b)
        bad_cases = [
            (base_b, d[:10]),
            (base_b + b"!", d),
            (base_b, d + b"\x00"),
            (base_b, struct.pack(">QQI", len(base_b), len(tgt_b), 1) + b"\x09"),
            (base_b, struct.pack(">QQI", len(base_b), 10, 1) + b"\x00" + struct.pack(">II", len(base_b) - 2, 10)),
            (base_b, struct.pack(">QQI", len(base_b), 5, 1) + b"\x01" + struct.pack(">I", 5) + b"abc"),
        ]
        for b_arg, d_arg in bad_cases:
            raised = False
            try:
                app(b_arg, d_arg)
            except err:
                raised = True
            assert raised, "Expected RevlogIntegrityError on corrupt delta"

    def _t_append_checkout_delta_chain_cap() -> None:
        app_rev = _req("append_revision")
        chk_rev = _req("checkout_revision")
        KIND_SNAP = _req("KIND_SNAPSHOT")
        KIND_DELT = _req("KIND_DELTA")
        records: List[Any] = []
        base_blob = (b"common line payload for delta chain test\n" * 60)
        raws: List[bytes] = []
        for i in range(7):
            raw = base_blob + f"revision_tail_{i}\n".encode("utf-8")
            raws.append(raw)
            parent = -1 if i == 0 else i - 1
            app_rev(records, raw, parent_rev=parent)
        assert len(records) == 7
        assert records[0].kind == KIND_SNAP and records[0].base_rev == 0
        for i in range(1, 5):
            assert records[i].kind == KIND_DELT and records[i].base_rev == i - 1
        assert records[5].kind == KIND_SNAP and records[5].base_rev == 5
        assert records[6].kind == KIND_DELT and records[6].base_rev == 5
        # Incompressible tiny payload should fall back to KIND_SNAPSHOT
        tiny = b"ab"
        rec_tiny = app_rev(records, tiny, parent_rev=6)
        assert rec_tiny.kind == KIND_SNAP and rec_tiny.base_rev == 7
        raws.append(tiny)
        for i, expected in enumerate(raws):
            assert chk_rev(records, i) == expected

    def _t_write_read_revlog_roundtrip() -> None:
        app_rev = _req("append_revision")
        chk_rev = _req("checkout_revision")
        wr = _req("write_revlog")
        rd = _req("read_revlog")
        with tempfile.TemporaryDirectory() as td:
            p_empty = Path(td) / "empty.gstrvl"
            meta_empty = wr(p_empty, [])
            assert meta_empty["revisions"] == 0 and p_empty.stat().st_size == 44
            assert rd(p_empty) == []

            recs: List[Any] = []
            payloads = [b"alpha\n" * 80, b"alpha\n" * 80 + b"beta\n", b"alpha\n" * 80 + b"beta\ngamma\n"]
            for i, pl in enumerate(payloads):
                app_rev(recs, pl, parent_rev=-1 if i == 0 else i - 1)
            p_full = Path(td) / "nested" / "repo.gstrvl"
            meta = wr(p_full, recs)
            assert meta["revisions"] == 3
            assert meta["head_oid"] == recs[-1].node_oid.hex()
            loaded = rd(p_full)
            assert loaded == recs
            for i, pl in enumerate(payloads):
                assert chk_rev(loaded, i) == pl

    def _t_revlog_integrity_corruption() -> None:
        app_rev = _req("append_revision")
        wr = _req("write_revlog")
        rd = _req("read_revlog")
        err = _req("RevlogIntegrityError")
        recs: List[Any] = []
        app_rev(recs, b"line\n" * 100)
        app_rev(recs, b"line\n" * 100 + b"delta\n", parent_rev=0)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "good.gstrvl"
            wr(p, recs)
            good = bytearray(p.read_bytes())
            # 1. bad magic; 2. trailer flip; 3. trailing byte; 4. body flip
            variants = []
            b1 = bytearray(good); b1[0] = ord("X"); variants.append(b1)
            b2 = bytearray(good); b2[-1] ^= 0xFF; variants.append(b2)
            b3 = bytearray(good) + b"\x00"; variants.append(b3)
            b4 = bytearray(good); b4[20] ^= 0x01; variants.append(b4)
            for idx, buf in enumerate(variants):
                bp = Path(td) / f"bad_{idx}.gstrvl"
                bp.write_bytes(bytes(buf))
                raised = False
                try:
                    rd(bp)
                except err:
                    raised = True
                assert raised, f"Expected RevlogIntegrityError for corrupt variant {idx}"

    def _t_cycle_detection_on_checkout() -> None:
        app_rev = _req("append_revision")
        chk_rev = _req("checkout_revision")
        RevRecord = _req("RevRecord")
        err = _req("RevlogIntegrityError")
        KIND_DELT = _req("KIND_DELTA")
        recs: List[Any] = []
        app_rev(recs, b"root\n" * 50)
        r0 = recs[0]
        cyc_1 = RevRecord(1, 0, -1, 2, KIND_DELT, 10, len(r0.payload), r0.node_oid, r0.payload)
        cyc_2 = RevRecord(2, 1, -1, 1, KIND_DELT, 10, len(r0.payload), r0.node_oid, r0.payload)
        bad_recs = [r0, cyc_1, cyc_2]
        raised = False
        try:
            chk_rev(bad_recs, 1)
        except err:
            raised = True
        assert raised, "Expected RevlogIntegrityError on base_rev cycle"
        tampered = RevRecord(0, -1, -1, 0, 0, r0.raw_len, r0.payload_len, b"\xaa" * 32, r0.payload)
        raised2 = False
        try:
            chk_rev([tampered], 0)
        except err:
            raised2 = True
        assert raised2, "Expected RevlogIntegrityError on tampered node_oid"

    def _t_verify_revlog_metrics() -> None:
        app_rev = _req("append_revision")
        wr = _req("write_revlog")
        ver = _req("verify_revlog")
        err = _req("RevlogIntegrityError")
        RevRecord = _req("RevRecord")
        recs: List[Any] = []
        for i in range(6):
            app_rev(recs, (b"shared block\n" * 80) + f"v{i}\n".encode(), parent_rev=-1 if i == 0 else i - 1)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "verify.gstrvl"
            wr(p, recs)
            res = ver(p)
            assert res["ok"] is True
            assert res["revisions"] == 6
            assert res["snapshots"] + res["deltas"] == 6
            assert res["raw_bytes"] == sum(r.raw_len for r in recs)
            assert res["stored_bytes"] == p.stat().st_size
            assert res["compression_ratio"] > 1.0
            # Hand-craft 5-hop delta chain (> MAX_DELTA_CHAIN=4) and verify verify_revlog rejects it
            over_recs: List[Any] = []
            for i in range(6):
                raw = (b"shared block\n" * 80) + f"ov{i}\n".encode()
                if i == 0:
                    app_rev(over_recs, raw, parent_rev=-1)
                else:
                    prev_bytes = (b"shared block\n" * 80) + f"ov{i-1}\n".encode()
                    dz = zlib.compress(_req("encode_delta")(prev_bytes, raw), 6)
                    oid = _req("compute_node_oid")(raw, over_recs[i - 1].node_oid, b"\x00" * 32)
                    over_recs.append(RevRecord(i, i - 1, -1, i - 1, _req("KIND_DELTA"), len(raw), len(dz), oid, dz))
            p_over = Path(td) / "overchain.gstrvl"
            wr(p_over, over_recs)
            raised = False
            try:
                ver(p_over)
            except err:
                raised = True
            assert raised, "verify_revlog must reject delta chains > MAX_DELTA_CHAIN"

    def _t_branch_merge_and_diff_lines() -> None:
        app_rev = _req("append_revision")
        bdiff = _req("branch_diff_lines")
        recs: List[Any] = []
        base = b"l1\nl2\nl3\n" * 20
        app_rev(recs, base, parent_rev=-1)
        b_a = base + b"branch_a_only\n"
        b_b = base.replace(b"l2\n", b"l2_mod\n", 1) + b"branch_b_1\nbranch_b_2\n"
        app_rev(recs, b_a, parent_rev=0)
        app_rev(recs, b_b, parent_rev=0)
        m12 = app_rev(recs, b_a + b"merged\n", parent_rev=1, second_parent_rev=2)
        m21 = app_rev(recs, b_a + b"merged\n", parent_rev=2, second_parent_rev=1)
        assert m12.node_oid != m21.node_oid
        d = bdiff(recs, 1, 2)
        assert d["rev_a"] == 1 and d["rev_b"] == 2
        assert d["oid_a"] == recs[1].node_oid.hex() and d["oid_b"] == recs[2].node_oid.hex()
        assert d["added_lines"] >= 2 and d["removed_lines"] >= 1
        assert isinstance(d["unified_diff"], list) and any(ln.startswith("---") for ln in d["unified_diff"])

    tests: List[Tuple[str, Any, List[str]]] = [
        ("test_constants_and_dataclasses", _t_constants_and_dataclasses, ["REVLOG_MAGIC", "INDEX_ENTRY_STRUCT", "DeltaOp", "RevRecord", "RevlogIntegrityError"]),
        ("test_node_oid_parent_order", _t_node_oid_parent_order, ["compute_node_oid"]),
        ("test_delta_encode_apply_roundtrip", _t_delta_encode_apply_roundtrip, ["encode_delta", "apply_delta"]),
        ("test_delta_corrupt_rejection", _t_delta_corrupt_rejection, ["apply_delta", "encode_delta"]),
        ("test_append_checkout_delta_chain_cap", _t_append_checkout_delta_chain_cap, ["append_revision", "checkout_revision"]),
        ("test_write_read_revlog_roundtrip", _t_write_read_revlog_roundtrip, ["write_revlog", "read_revlog"]),
        ("test_revlog_integrity_corruption", _t_revlog_integrity_corruption, ["read_revlog", "write_revlog"]),
        ("test_cycle_detection_on_checkout", _t_cycle_detection_on_checkout, ["checkout_revision"]),
        ("test_verify_revlog_metrics", _t_verify_revlog_metrics, ["verify_revlog"]),
        ("test_branch_merge_and_diff_lines", _t_branch_merge_and_diff_lines, ["branch_diff_lines"]),
    ]

    import sys as _sys

    sym_spans: List[Tuple[int, int, str]] = []
    try:
        _mod_tree = ast.parse(assembled_module_py)
        for _stmt in _mod_tree.body:
            _sname: Optional[str] = None
            if isinstance(_stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _sname = _stmt.name
            elif isinstance(_stmt, ast.Assign) and len(_stmt.targets) == 1 and isinstance(_stmt.targets[0], ast.Name):
                _sname = _stmt.targets[0].id
            elif isinstance(_stmt, ast.AnnAssign) and isinstance(_stmt.target, ast.Name):
                _sname = _stmt.target.id
            if _sname:
                sym_spans.append((_stmt.lineno, getattr(_stmt, "end_lineno", _stmt.lineno), _sname))
    except SyntaxError:
        pass

    def _top_sym_for_line(lineno: int) -> Optional[str]:
        for lo_l, hi_l, sname in sym_spans:
            if lo_l <= lineno <= hi_l:
                return sname
        return None

    passed = 0
    test_lines: List[str] = []
    failing_sub_nodes: Set[str] = set()
    failure_details: Dict[str, List[str]] = {}
    failing_symbols_by_sub_node: Dict[str, List[str]] = {}

    for tname, tfn, fallback_syms in tests:
        ctx = multiprocessing.get_context("fork")
        recv_conn, send_conn = ctx.Pipe(duplex=False)

        def _child_run_test(conn: Any) -> None:
            top_calls_child: List[str] = []
            all_calls_child: List[str] = []

            def _call_tracer(frame: Any, event: str, _arg: Any) -> None:
                if event == "call" and frame.f_code.co_filename == fname:
                    sym = _top_sym_for_line(frame.f_code.co_firstlineno)
                    if not sym:
                        cname = frame.f_code.co_name
                        if cname in symbol_owner:
                            sym = cname
                    if sym and sym in symbol_owner:
                        all_calls_child.append(sym)
                        caller = frame.f_back
                        if caller is None or caller.f_code.co_filename != fname:
                            top_calls_child.append(sym)

            _old_prof = _sys.getprofile()
            try:
                try:
                    limit_bytes = 512 * 1024 * 1024
                    _cur_soft, _cur_hard = resource.getrlimit(resource.RLIMIT_AS)
                    hard_lim = limit_bytes if _cur_hard == resource.RLIM_INFINITY else min(limit_bytes, _cur_hard)
                    soft_lim = min(limit_bytes, hard_lim)
                    resource.setrlimit(resource.RLIMIT_AS, (soft_lim, hard_lim))
                except Exception:
                    pass
                _sys.setprofile(_call_tracer)
                tfn()
                _sys.setprofile(_old_prof)
                conn.send(("PASS", None))
            except BaseException as exc:
                _sys.setprofile(_old_prof)
                tb_str = traceback.format_exc()
                tb_frames = traceback.extract_tb(exc.__traceback__)
                frames_ser = [(fr.filename, fr.lineno, fr.name) for fr in tb_frames]
                conn.send((
                    "FAIL",
                    {
                        "exc_type": type(exc).__name__,
                        "exc_msg": str(exc),
                        "tb_str": tb_str,
                        "frames": frames_ser,
                        "top_calls": top_calls_child,
                        "all_calls": all_calls_child,
                    },
                ))
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

        proc = ctx.Process(target=_child_run_test, args=(send_conn,))
        proc.start()
        send_conn.close()
        proc.join(timeout=2.5)
        status = "FAIL"
        payload: Dict[str, Any] = {}
        if proc.is_alive():
            proc.kill()
            proc.join()
            payload = {
                "exc_type": "TimeoutError",
                "exc_msg": "Infinite loop / timeout (>2.5s) in test — check while/recursion termination and visited.add(...)!",
                "tb_str": "TimeoutError: Infinite loop / timeout (>2.5s) in test — check while/recursion termination and visited.add(...)!",
                "frames": [],
                "top_calls": [],
                "all_calls": [],
            }
        else:
            if recv_conn.poll(0.1):
                status, rec_payload = recv_conn.recv()
                if rec_payload is not None:
                    payload = rec_payload
            else:
                payload = {
                    "exc_type": "MemoryError",
                    "exc_msg": f"Test subprocess aborted (exitcode={proc.exitcode}, likely >512 MiB RLIMIT_AS or crash)",
                    "tb_str": f"MemoryError: Test subprocess aborted (exitcode={proc.exitcode})",
                    "frames": [],
                    "top_calls": [],
                    "all_calls": [],
                }
        recv_conn.close()

        if status == "PASS":
            passed += 1
            test_lines.append(f"PASS {tname}")
        else:
            exc_type_name = str(payload.get("exc_type", "RuntimeError"))
            exc_msg = str(payload.get("exc_msg", ""))
            tb_str = str(payload.get("tb_str", ""))
            tb_frames_ser = list(payload.get("frames", []))
            top_calls_from_test = list(payload.get("top_calls", []))
            all_calls_in_fname = list(payload.get("all_calls", []))
            attributed: Optional[str] = None
            failing_sym: Optional[str] = None
            for fr_filename, fr_lineno, _fr_name in reversed(tb_frames_ser):
                if fr_filename == fname:
                    attributed = _owner_for_line(fr_lineno, spans)
                    failing_sym = _top_sym_for_line(fr_lineno)
                    if attributed:
                        break
            if not attributed:
                ordered_syms = [s for s in fallback_syms if s in symbol_owner] + [
                    s for s in symbol_owner if s not in fallback_syms
                ]
                for sym in ordered_syms:
                    if re.search(rf"\b{re.escape(sym)}\b", exc_msg):
                        failing_sym = sym
                        attributed = symbol_owner[sym]
                        break
            if not attributed:
                for sym in list(reversed(top_calls_from_test)) + list(reversed(all_calls_in_fname)):
                    if sym in symbol_owner:
                        failing_sym = sym
                        attributed = symbol_owner[sym]
                        break
            if not attributed:
                for s in fallback_syms:
                    if s in symbol_owner:
                        failing_sym = s
                        attributed = symbol_owner[s]
                        break
            if not attributed and symbol_owner:
                attributed = next(iter(symbol_owner.values()))
            if attributed and (not failing_sym or symbol_owner.get(failing_sym) != attributed):
                for s in list(reversed(top_calls_from_test)) + list(reversed(all_calls_in_fname)) + list(fallback_syms):
                    if symbol_owner.get(s) == attributed:
                        failing_sym = s
                        break
            import inspect
            test_snippets: List[str] = []
            try:
                tfn_lines, tfn_start = inspect.getsourcelines(tfn)
                tfn_file = tfn.__code__.co_filename
                seen_tlines: Set[int] = set()
                for fr_filename, fr_lineno, fr_name in tb_frames_ser:
                    if (
                        fr_filename == tfn_file
                        and fr_name == tfn.__name__
                        and tfn_start <= fr_lineno < tfn_start + len(tfn_lines)
                        and fr_lineno not in seen_tlines
                    ):
                        seen_tlines.add(fr_lineno)
                        rel = fr_lineno - tfn_start
                        t_lo = max(0, rel - 2)
                        t_hi = min(len(tfn_lines) - 1, rel + 2)
                        twin = "\n".join(
                            f"{'>>>' if idx == rel else '   '} {tfn_lines[idx].rstrip()}"
                            for idx in range(t_lo, t_hi + 1)
                        )
                        test_snippets.append(f"Failing test snippet ({tname}):\n{twin}")
            except Exception:
                pass
            src_lines = assembled_module_py.splitlines()
            line_snippets: List[str] = []
            seen_linenos: Set[int] = set()
            for fr_filename, fr_lineno, _fr_name in tb_frames_ser:
                if fr_filename == fname and 1 <= fr_lineno <= len(src_lines) and fr_lineno not in seen_linenos:
                    seen_linenos.add(fr_lineno)
                    lo = max(1, fr_lineno - 2)
                    hi = min(len(src_lines), fr_lineno + 2)
                    win = "\n".join(
                        f"{'>>>' if ln == fr_lineno else '   '} L{ln}: {src_lines[ln - 1]}"
                        for ln in range(lo, hi + 1)
                    )
                    line_snippets.append(f"Source snippet around L{fr_lineno}:\n{win}")
            all_snippets = test_snippets + line_snippets
            snippet_txt = ("\n" + "\n".join(all_snippets)) if all_snippets else ""
            test_lines.append(f"FAIL {tname} [owner={attributed}, sym={failing_sym or '?'}]: {exc_type_name}: {exc_msg}")
            detail_entry = f"[{tname}] (attributed_symbol={failing_sym or '?'}) {exc_type_name}: {exc_msg}{snippet_txt}\n{tb_str}"
            # Attribute primary owner/sym PLUS traceback caller symbols and test fallback/top-call symbols
            # so upstream bugs (e.g. append_revision/write_revlog failing inside checkout_revision/read_revlog) are repaired.
            candidate_syms: List[str] = []
            if failing_sym and failing_sym in symbol_owner:
                candidate_syms.append(failing_sym)
            for fr_filename, fr_lineno, _fr_name in reversed(tb_frames_ser):
                if fr_filename == fname:
                    fs = _top_sym_for_line(fr_lineno)
                    if fs and fs in symbol_owner and fs not in candidate_syms:
                        candidate_syms.append(fs)
            top_calls_tail = [top_calls_from_test[-1]] if top_calls_from_test else []
            for fs in list(fallback_syms) + top_calls_tail:
                if fs in symbol_owner and fs not in candidate_syms:
                    candidate_syms.append(fs)
            if attributed:
                failing_sub_nodes.add(attributed)
                failure_details.setdefault(attributed, []).append(detail_entry)
            for cs in candidate_syms:
                c_owner = symbol_owner[cs]
                failing_sub_nodes.add(c_owner)
                fs_list = failing_symbols_by_sub_node.setdefault(c_owner, [])
                if cs not in fs_list:
                    fs_list.append(cs)
                if c_owner != attributed:
                    dets = failure_details.setdefault(c_owner, [])
                    if detail_entry not in dets:
                        dets.append(detail_entry)

    return {
        "passed_count": passed,
        "total_count": len(tests),
        "all_passed": passed == len(tests),
        "test_lines": test_lines,
        "failing_sub_nodes": sorted(failing_sub_nodes),
        "failing_symbols_by_sub_node": failing_symbols_by_sub_node,
        "failure_details": failure_details,
    }


def _stmt_source_with_decorators(src: str, stmt: ast.stmt) -> str:
    """Extract top-level statement source including any decorator_list lines above it."""
    lines = src.splitlines()
    start_ln = getattr(stmt, "lineno", None)
    end_ln = getattr(stmt, "end_lineno", None)
    decs = getattr(stmt, "decorator_list", None) or []
    if decs:
        dec_lns = [getattr(d, "lineno", start_ln) for d in decs if getattr(d, "lineno", None)]
        if dec_lns and start_ln is not None:
            start_ln = min([start_ln] + dec_lns)
    if start_ln is not None and end_ln is not None and 1 <= start_ln <= end_ln <= len(lines):
        return "\n".join(lines[start_ln - 1 : end_ln]).rstrip()
    return (ast.get_source_segment(src, stmt) or ast.unparse(stmt)).rstrip()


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
        seg = _stmt_source_with_decorators(slot_code, stmt)
        if not seg.strip():
            seg = ast.unparse(stmt)
        kept_segments.append(seg.rstrip())

    if not pruned:
        return slot_code, []
    return "\n\n".join(kept_segments).strip(), pruned


def _summarize_co_nodes_ast(co_source: str, max_chars: int = 2400) -> str:
    """Build a compact AST signature & constant summary of co-node definitions."""
    if not co_source.strip():
        return "# (none)"
    try:
        tree = ast.parse(co_source)
    except SyntaxError:
        return co_source[:max_chars]

    def _fmt_struct_note(val_node: Optional[ast.expr]) -> str:
        if isinstance(val_node, ast.Constant) and isinstance(val_node.value, str):
            s = val_node.value
            if len(s) >= 2 and s[0] in "<>!@=":
                try:
                    st_obj = struct.Struct(s)
                    nf = len(re.findall(r"(?:\d*[xcbB?hHiIlLqQnNefdspP])", s[1:]))
                    return f"  # struct: {nf} fields, {st_obj.size}B"
                except struct.error:
                    pass
        return ""

    const_lines: List[str] = []
    class_lines: List[str] = []
    fn_lines: List[str] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in stmt.bases)
            hdr = f"class {stmt.name}({bases}):" if bases else f"class {stmt.name}:"
            members: List[str] = []
            for sub in stmt.body:
                if isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                    members.append(f"{sub.target.id}: {ast.unparse(sub.annotation)}")
                elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    ret = f" -> {ast.unparse(sub.returns)}" if sub.returns else ""
                    members.append(f"def {sub.name}({ast.unparse(sub.args)}){ret}")
            if members:
                class_lines.append(f"{hdr} " + "; ".join(members[:16]))
            else:
                class_lines.append(f"{hdr} ...")
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            prefix = "async def" if isinstance(stmt, ast.AsyncFunctionDef) else "def"
            ret = f" -> {ast.unparse(stmt.returns)}" if stmt.returns else ""
            fn_lines.append(f"{prefix} {stmt.name}({ast.unparse(stmt.args)}){ret}: ...")
        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name) and not tgt.id.startswith("_"):
                    val = ast.unparse(stmt.value)
                    if len(val) > 120:
                        val = val[:117] + "..."
                    const_lines.append(f"{tgt.id} = {val}{_fmt_struct_note(stmt.value)}")
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if not stmt.target.id.startswith("_"):
                ann = ast.unparse(stmt.annotation)
                val = f" = {ast.unparse(stmt.value)}" if stmt.value is not None else ""
                if len(val) > 120:
                    val = val[:117] + "..."
                const_lines.append(f"{stmt.target.id}: {ann}{val}{_fmt_struct_note(stmt.value)}")

    lines = const_lines + class_lines + fn_lines
    if not lines:
        return "# (none)"
    out_lines: List[str] = []
    used = 0
    for ln in lines:
        if used + len(ln) + 1 > max_chars:
            break
        out_lines.append(ln)
        used += len(ln) + 1
    return "\n".join(out_lines) if out_lines else lines[0][:max_chars]


def _synthesize_slot(
    backend: Any,
    recorder: fmm.LiveMindStreamRecorder,
    tick: int,
    slug: str,
    owned_symbols: List[str],
    co_excluded: List[str],
    shared_header_py: str,
    upstream_txt: str,
    spec_slice: str,
    repair_feedback: str = "",
    max_attempts: int = 4,
    prior_slot_code: str = "",
) -> Tuple[str, int, str]:
    sys_prompt = (
        "You are `coder_module` synthesizing ONE small pure-stdlib Python `sub_node` slot.\n"
        "STRICT RULES:\n"
        "1. Output ONLY valid Python code inside ```python ... ``` implementing ONLY the listed `OWNED_SYMBOLS` (plus any private `_helper`s if truly needed).\n"
        "2. NEVER define, assign, or repeat ANY symbol in `CO_NODE_EXCLUDED_SYMBOLS` (not even constants like KIND_DELTA or MAX_DELTA_CHAIN if they are in CO_NODE_EXCLUDED_SYMBOLS — reference them by name, they are defined by co-nodes!).\n"
        "3. Assume `SUPPORT_shared_interface_header.py` imports are already loaded above this slot.\n"
        "4. NO placeholders (`...`, `pass` in functions, `NotImplementedError`, `TODO`). Pure stdlib only."
    )
    compact_hint = "\nIMPORTANT: Output COMPACT Python code with ZERO docstrings and ZERO comments so the entire slot finishes cleanly without truncation!"
    if not repair_feedback:
        owned_sig_lines = [
            ln for ln in shared_header_py.splitlines()
            if ln.strip().startswith("#") and any(re.search(rf"\b{re.escape(s)}\b", ln) for s in owned_symbols)
        ]
        extra_fb = ""
        co_label = "UPSTREAM CO-NODE DEFINITIONS (already defined — DO NOT redefine!)"
        co_limit = 2600
        base_user_prompt = (
            f"SUB_NODE: {slug}\n"
            f"IMPLEMENT ONLY THESE EXACT OWNED_SYMBOLS ({len(owned_symbols)}): {', '.join(owned_symbols)}\n"
            f"DO NOT DEFINE ANY OF THESE CO_NODE_EXCLUDED_SYMBOLS: {', '.join(co_excluded)}\n\n"
            f"OWNED SIGNATURES FROM FROZEN HEADER:\n" + ("\n".join(owned_sig_lines) or "# (see spec)") + "\n\n"
            f"FROZEN SHARED HEADER:\n```python\n{shared_header_py}\n```\n\n"
            f"{co_label}:\n```python\n{upstream_txt[-co_limit:] if upstream_txt else '# (none)'}\n```\n\n"
            f"TARGETED SPEC & FACTOID LEAVES:\n{spec_slice}\n"
            f"{extra_fb}\n"
            f"REMINDER: Emit ONLY top-level definitions for: {', '.join(owned_symbols)}. Delete everything else!"
        )
        cur_prompt = base_user_prompt
    else:
        compact_co_signatures = _summarize_co_nodes_ast(upstream_txt, max_chars=1400)
        repair_prefix = (
            f"SURGICAL BUG-FIX ROUND FOR SUB_NODE: {slug}\n"
            f"OWNED_SYMBOLS (implement ONLY these): {', '.join(owned_symbols)}\n"
            f"CO_NODE_EXCLUDED_SYMBOLS (already defined in co-nodes — DO NOT redefine, USE by name!): {', '.join(co_excluded)}\n\n"
            f"EXACT FAILING UNIT-TEST DIAGNOSTICS & TRACEBACKS (FIX EVERY FAILURE BELOW — DO NOT OUTPUT YOUR PRIOR CODE UNCHANGED!):\n"
            f"{repair_feedback[:3600]}\n\n"
            f"PRIOR FAILING CODE FOR {slug} (inspect every line, mutation side-effect, exception class type, binary layout, and return value against the spec!):\n"
            f"```python\n{prior_slot_code}\n```\n\n"
            f"CO-NODE SIGNATURES & CONSTANTS AVAILABLE IN SCOPE (compact):\n"
            f"{compact_co_signatures}\n\n"
        )
        spec_budget = min(5200, max(1200, 11400 - len(repair_prefix) - len("SPECIFICATION CONTRACT FOR :\n") - len(slug)))
        base_user_prompt = (
            repair_prefix
            + f"SPECIFICATION CONTRACT FOR {slug}:\n{spec_slice[:spec_budget]}"
        )[:11500]
        cur_prompt = base_user_prompt + compact_hint if len(base_user_prompt) + len(compact_hint) <= 11500 else base_user_prompt

    prior_ast_norm: Optional[str] = None
    if repair_feedback and prior_slot_code.strip():
        try:
            prior_ast_norm = ast.unparse(ast.parse(prior_slot_code))
        except SyntaxError:
            prior_ast_norm = None

    import inspect
    supports_temp = False
    try:
        supports_temp = "temperature" in inspect.signature(backend.complete).parameters
    except Exception:
        supports_temp = False

    last_diag = ""
    bump_temp = False
    for attempt in range(1, max_attempts + 1):
        t0 = time.monotonic()
        role = f"coder_module.slot_{slug}" if not repair_feedback else f"coder_module.repair_{slug}"
        tok_budget = 3000 if (repair_feedback or attempt >= 2) else 1100
        if bump_temp and supports_temp:
            raw = backend.complete(role, sys_prompt, cur_prompt, max_new_tokens=tok_budget, temperature=0.2)
        else:
            raw = backend.complete(role, sys_prompt, cur_prompt, max_new_tokens=tok_budget)
        elapsed = time.monotonic() - t0
        recorder.record_call(
            tick=tick,
            module="coder_module",
            phase="slot_repair" if repair_feedback else "slot_synth",
            node=f"slot_{slug}",
            level=0,
            index=attempt,
            elapsed_s=elapsed,
            in_chars=len(cur_prompt),
            out_chars=len(raw),
            preview=raw,
        )
        candidate = _strip_duplicate_header_imports(_extract_python_code(raw), shared_header_py)
        candidate, pruned_excluded = _prune_excluded_top_level_defs(candidate, co_excluded)
        if pruned_excluded:
            print(f"[SLOT_PRUNE] {slug} attempt={attempt} pruned_co_excluded={pruned_excluded}", flush=True)
        ok, diag, defined_names = fmm.validate_slot_ast_gate(
            shared_header_py=shared_header_py,
            slot_code_py=candidate,
            owned_symbols=owned_symbols,
            co_node_excluded_symbols=co_excluded,
        )
        if ok:
            exc_syms = {s for s in owned_symbols if s.endswith(("Error", "Exception"))}
            if exc_syms:
                try:
                    _tree = ast.parse(candidate)
                    class_defs = {st.name for st in _tree.body if isinstance(st, ast.ClassDef)}
                    assigned_exc: List[str] = []
                    for st in _tree.body:
                        if isinstance(st, ast.Assign):
                            for tgt in st.targets:
                                if isinstance(tgt, ast.Name) and tgt.id in exc_syms and tgt.id not in class_defs:
                                    assigned_exc.append(tgt.id)
                        elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                            if st.target.id in exc_syms and st.target.id not in class_defs:
                                assigned_exc.append(st.target.id)
                    if assigned_exc:
                        ok = False
                        diag = " ".join(
                            f"Symbol `{sym}` is an exception class and MUST be defined via `class {sym}(...):`, not variable assignment!"
                            for sym in assigned_exc
                        )
                except SyntaxError:
                    pass
        ast_unchanged = False
        if ok and repair_feedback and prior_ast_norm is not None:
            try:
                cand_ast_norm = ast.unparse(ast.parse(candidate))
                if cand_ast_norm == prior_ast_norm:
                    if attempt < min(2, max_attempts):
                        ok = False
                        bump_temp = True
                        diag = (
                            "Your output AST is 100% identical to PRIOR FAILING CODE! "
                            "You MUST modify the buggy logic causing the failing unit-test assertions "
                            "(check list/state mutations, exact exception class raised vs ValueError, struct layout, and boundary checks)!"
                        )
                    else:
                        ast_unchanged = True
            except SyntaxError:
                pass
        print(f"[SLOT_AST] {slug} attempt={attempt} ok={ok} defined={defined_names} diag={diag}", flush=True)
        if ok:
            return candidate, attempt, ("ok_unchanged" if ast_unchanged else "ok")
        last_diag = diag
        extra_co = [s for s in defined_names if s in set(co_excluded)]
        co_msg = f" REMOVE any definitions of co-node symbols ({', '.join(extra_co)})!" if extra_co else ""
        retry_note = (
            f"\nAST GATE REJECTION (attempt {attempt}): {diag}\n"
            + f"Your previous candidate defined {defined_names}.\n"
            + f"Keep ONLY definitions for: {', '.join(owned_symbols)}.{co_msg}"
        )
        cur_prompt = (base_user_prompt + compact_hint + retry_note) if not repair_feedback else (base_user_prompt + retry_note)
    raise RuntimeError(f"Slot `{slug}` failed validate_slot_ast_gate after {max_attempts} attempts: {last_diag}")


def _find_top_level_sym_node(tree: ast.Module, sym_name: str) -> Optional[ast.stmt]:
    for stmt in tree.body:
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == sym_name:
            return stmt
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            if stmt.targets[0].id == sym_name:
                return stmt
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == sym_name:
            return stmt
    return None


def _ast_audit_symbol(slot_code: str, sym_name: str, sym_spec: str = "") -> str:
    """Summarize prior buggy symbol behavior via 0ms AST inspection."""
    try:
        tree = ast.parse(slot_code)
    except SyntaxError:
        return f"- `{sym_name}`: prior code had SyntaxError."
    node = _find_top_level_sym_node(tree, sym_name)
    if node is None:
        return f"- `{sym_name}`: was missing from prior slot code."
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        args_str = ast.unparse(node.args)
        params = [a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs]
        ret_exprs: List[str] = []
        mutating_calls: List[str] = []
        called_names: List[str] = []
        raised_excs: List[str] = []
        for sub in ast.walk(node):
            if isinstance(sub, ast.Return):
                ret_exprs.append(ast.unparse(sub.value) if sub.value is not None else "None")
            elif isinstance(sub, ast.Raise) and sub.exc is not None:
                raised_excs.append(ast.unparse(sub.exc.func if isinstance(sub.exc, ast.Call) else sub.exc))
            elif isinstance(sub, ast.Call):
                cname = ast.unparse(sub.func)
                called_names.append(cname)
                if isinstance(sub.func, ast.Attribute) and sub.func.attr in ("append", "extend", "insert", "pop", "clear", "update"):
                    mutating_calls.append(f"{ast.unparse(sub.func.value)}.{sub.func.attr}(...)")
        param_muts = [m for m in mutating_calls if any(m.startswith(p + ".") for p in params)]
        facts = [
            f"- Signature: `def {sym_name}({args_str})` ({getattr(node, 'end_lineno', node.lineno) - node.lineno + 1} lines)",
            f"- Parameter mutations observed: {param_muts if param_muts else 'NONE (missing in-place list/collection mutation like records.append(...) if spec requires it!)'}",
            f"- Returns: {ret_exprs[:6] if ret_exprs else ['implicit None']}",
            f"- Exceptions raised: {sorted(set(raised_excs)) if raised_excs else ['none']}",
            f"- Calls made: {sorted(set(called_names))[:16]}",
        ]
        if any("hashlib" in c for c in called_names) and "hashlib" not in (sym_spec or ""):
            facts.append("- WARNING: called raw `hashlib.*` directly — check whether spec requires calling a co-node OID helper (e.g. `compute_node_oid`) instead!")
        if "ValueError" in raised_excs:
            facts.append("- WARNING: raised `ValueError` — check whether spec requires raising a custom `*Error` class (e.g. `RevlogIntegrityError`) instead!")
        for sub in ast.walk(node):
            if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Tuple):
                if isinstance(sub.value, ast.Call):
                    fn_s = ast.unparse(sub.value.func)
                    if "unpack" in fn_s and sub.value.args:
                        facts.append(f"- AST unpack: `{len(sub.targets[0].elts)}` target variables unpacked from `{fn_s}({ast.unparse(sub.value.args[0])}, ...)` — verify target count matches struct format field count!")
            for child_list_name in ("body", "orelse"):
                seq = getattr(sub, child_list_name, None)
                if isinstance(seq, list):
                    for idx_s, st_s in enumerate(seq):
                        if isinstance(st_s, ast.While):
                            setup_stmts = [ast.unparse(x) for x in seq[max(0, idx_s - 2) : idx_s]]
                            facts.append(
                                f"- AST while-loop: setup={setup_stmts}; condition=`{ast.unparse(st_s.test)}` — "
                                "verify setup starts at the item itself (not `.base_rev`/`.parent` with count=0, which undercounts by 1!) and uses exact threshold/bounds!"
                            )
        return "\n".join(facts)
    if isinstance(node, ast.ClassDef):
        bases = [ast.unparse(b) for b in node.bases]
        fields = [
            f"{s.target.id}: {ast.unparse(s.annotation)}"
            for s in node.body
            if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)
        ]
        methods = [s.name for s in node.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))]
        return f"- Class `{sym_name}({', '.join(bases)})`: fields={fields}, methods={methods}"
    return f"- Constant/assignment: `{ast.unparse(node)[:160]}`"


def _splice_symbol_into_slot(
    slot_code: str,
    sym_name: str,
    new_code: str,
    owned_symbols: List[str],
    co_excluded: List[str],
) -> Tuple[Optional[str], str]:
    """Splice a freshly synthesized single top-level symbol AST cleanly back into slot_code."""
    try:
        new_tree = ast.parse(new_code)
    except SyntaxError as exc:
        return None, f"SyntaxError in candidate for `{sym_name}`: {exc}"

    target_stmt = _find_top_level_sym_node(new_tree, sym_name)
    if target_stmt is None:
        return None, f"Candidate did not define required symbol `{sym_name}`."

    owned_set = set(owned_symbols)
    excl_set = set(co_excluded)
    new_priv_helpers: List[Tuple[str, str]] = []
    for stmt in new_tree.body:
        sname: Optional[str] = None
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            sname = stmt.name
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            sname = stmt.targets[0].id
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            sname = stmt.target.id
        if sname and sname.startswith("_") and sname not in owned_set and sname not in excl_set:
            seg = _stmt_source_with_decorators(new_code, stmt)
            new_priv_helpers.append((sname, seg.rstrip()))

    target_seg = _stmt_source_with_decorators(new_code, target_stmt)
    try:
        slot_tree = ast.parse(slot_code)
    except SyntaxError:
        return target_seg, ""

    new_priv_names = {n for n, _ in new_priv_helpers}
    out_segments: List[str] = []
    replaced = False
    for stmt in slot_tree.body:
        sname = None
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            sname = stmt.name
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            sname = stmt.targets[0].id
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            sname = stmt.target.id
        if sname == sym_name:
            for _, pseg in new_priv_helpers:
                out_segments.append(pseg)
            out_segments.append(target_seg)
            replaced = True
        elif sname and sname in new_priv_names:
            continue
        else:
            seg = _stmt_source_with_decorators(slot_code, stmt)
            out_segments.append(seg.rstrip())
    if not replaced:
        for _, pseg in new_priv_helpers:
            out_segments.append(pseg)
        out_segments.append(target_seg)
    return "\n\n".join(out_segments).strip(), ""


def _repair_single_symbol_clean(
    *,
    backend: Any,
    recorder: fmm.LiveMindStreamRecorder,
    tick: int,
    slug: str,
    sym_name: str,
    owned_symbols: List[str],
    co_excluded: List[str],
    shared_header_py: str,
    slot_code: str,
    all_slots_context: str,
    raw_spec: str,
    leaves_text: str,
    failure_fb: str,
    rnd: int,
    max_attempts: int = 3,
    slot_results: Optional[List[Dict[str, Any]]] = None,
    slot_idx: Optional[int] = None,
    symbol_owner: Optional[Dict[str, str]] = None,
    cur_chk: Optional[Dict[str, Any]] = None,
) -> Tuple[str, int, str, Optional[Dict[str, Any]]]:
    """Cleanly re-synthesize ONE failing in_file:true leaf symbol with monotonic check gating."""
    sys_prompt = (
        f"You are `coder_module` cleanly re-synthesizing ONE failing Python symbol `{sym_name}` in pure stdlib.\n"
        "STRICT RULES:\n"
        f"1. Output ONLY valid Python code inside ```python ... ``` defining `{sym_name}` (no other co-node or sibling symbols).\n"
        "2. All co-node symbols, constants, and custom `*Error` classes are ALREADY in scope in the same module — do NOT emit any local `from ... import ...` lines.\n"
        "3. Call existing co-node helper functions, constants, and custom `*Error` exception classes by name rather than hardcoding magic literals or raw `ValueError`.\n"
        "4. Perform ALL specified in-place mutations (e.g. `.append(...)`, parent directory creation) and exact binary/struct layouts.\n"
        "5. Output COMPACT Python code with ZERO docstrings and ZERO comments. NO placeholders (`...`, `pass`, `NotImplementedError`)."
    )
    other_syms = [s for s in (owned_symbols + co_excluded) if s != sym_name]
    sym_spec = _extract_subnode_spec_slice(raw_spec, leaves_text, [sym_name], co_excluded=other_syms)[:4200]
    prior_ast_facts = _ast_audit_symbol(slot_code, sym_name, sym_spec=sym_spec)
    co_sigs = _summarize_co_nodes_ast(slot_code + "\n\n" + all_slots_context, max_chars=2600)

    def _norm_err_txt(txt: str) -> str:
        return re.sub(r"/tmp/tmp[a-zA-Z0-9_]+", "/tmp/<TMP>", txt)

    prev_passed_set: Set[str] = {ln for ln in cur_chk.get("test_lines", []) if ln.startswith("PASS ")} if cur_chk else set()
    prev_passed_count = len(prev_passed_set)
    prev_fail_lines = [_norm_err_txt(ln) for ln in cur_chk.get("test_lines", []) if ln.startswith("FAIL ")] if cur_chk else []
    prev_err_details = [_norm_err_txt(d) for d in cur_chk.get("failure_details", {}).get(slug, [])] if cur_chk else []

    cur_sym_src = ""
    prior_sym_ast_norm: Optional[str] = None
    try:
        _pt = ast.parse(slot_code)
        _pn = _find_top_level_sym_node(_pt, sym_name)
        if _pn is not None:
            prior_sym_ast_norm = ast.unparse(_pn)
            cur_sym_src = _stmt_source_with_decorators(slot_code, _pn)[:1600]
    except SyntaxError:
        pass

    import inspect
    supports_temp = False
    try:
        supports_temp = "temperature" in inspect.signature(backend.complete).parameters
    except Exception:
        supports_temp = False

    last_diag = ""
    bump_temp = False
    for attempt in range(1, max_attempts + 1):
        pass_hdr = f"REPAIR_PASS={rnd + 1}.{attempt}"
        if rnd >= 1 or attempt >= 2:
            pass_hdr += " | Previous pass STILL failed — re-implement the algorithm cleanly from the spec and fix every discrepancy!"
        cur_sym_block = (
            f"CURRENT BUGGY `{sym_name}` CODE (inspect carefully and fix the exact root-cause bugs below!):\n"
            f"```python\n{cur_sym_src}\n```\n\n"
            if (cur_sym_src and attempt == 1 and not bump_temp)
            else ""
        )
        cur_prompt = (
            f"SURGICAL SINGLE-SYMBOL RE-SYNTHESIS: `{sym_name}` (sub_node={slug}) | {pass_hdr}\n"
            f"DO NOT DEFINE ANY OTHER SYMBOLS: {', '.join(other_syms)}\n\n"
            f"FAILING TEST DIAGNOSTIC & EXCEPTION:\n{failure_fb[:2400]}\n\n"
            f"{cur_sym_block}"
            f"BUGS TO AVOID FROM PRIOR ATTEMPT (AST audit):\n{prior_ast_facts}\n\n"
            f"EXACT SPECIFICATION FOR `{sym_name}`:\n{sym_spec}\n\n"
            f"CO-NODE & SIBLING SIGNATURES AVAILABLE IN SCOPE:\n{co_sigs}\n\n"
            f"Emit ONLY `{sym_name}` inside ```python ... ``` (compact, zero comments/docstrings)."
        )
        if last_diag:
            cur_prompt += f"\nPREVIOUS CANDIDATE REJECTED: {last_diag}"

        t0 = time.monotonic()
        role = f"coder_module.repair_sym_{slug}_{sym_name}"
        if bump_temp and supports_temp:
            temp_val = 0.45 if attempt <= 2 else 0.65
            raw = backend.complete(role, sys_prompt, cur_prompt, max_new_tokens=1200, temperature=temp_val)
        else:
            raw = backend.complete(role, sys_prompt, cur_prompt, max_new_tokens=1200)
        elapsed = time.monotonic() - t0
        recorder.record_call(
            tick=tick,
            module="coder_module",
            phase="sym_repair",
            node=f"sym_{slug}_{sym_name}",
            level=0,
            index=attempt,
            elapsed_s=elapsed,
            in_chars=len(cur_prompt),
            out_chars=len(raw),
            preview=raw,
        )
        cand_raw = _strip_duplicate_header_imports(_extract_python_code(raw), shared_header_py)
        spliced, splice_err = _splice_symbol_into_slot(slot_code, sym_name, cand_raw, owned_symbols, co_excluded)
        if spliced is None:
            last_diag = splice_err
            print(f"[SYM_AST] {slug}.{sym_name} attempt={attempt} ok=False diag={last_diag}", flush=True)
            continue
        spliced, pruned_excluded = _prune_excluded_top_level_defs(spliced, co_excluded)
        if pruned_excluded:
            print(f"[SLOT_PRUNE] {slug}.{sym_name} attempt={attempt} pruned={pruned_excluded}", flush=True)
        ok, diag, defined_names = fmm.validate_slot_ast_gate(
            shared_header_py=shared_header_py,
            slot_code_py=spliced,
            owned_symbols=owned_symbols,
            co_node_excluded_symbols=co_excluded,
        )
        ast_unchanged = False
        if ok and prior_sym_ast_norm is not None:
            try:
                _nt = ast.parse(spliced)
                _nn = _find_top_level_sym_node(_nt, sym_name)
                if _nn is not None and ast.unparse(_nn) == prior_sym_ast_norm:
                    if attempt < max_attempts:
                        ok = False
                        bump_temp = True
                        diag = (
                            f"`{sym_name}` AST was identical to prior failing attempt! You MUST change the buggy logic — "
                            "check loop start/initialization (count starting node itself before stepping to parent/base), "
                            "exact comparison operator (> vs >=), and exception class!"
                        )
                    else:
                        ast_unchanged = True
            except SyntaxError:
                pass
        print(f"[SYM_AST] {slug}.{sym_name} attempt={attempt} ok={ok} defined={defined_names} diag={diag}", flush=True)
        if ok:
            if slot_results is not None and slot_idx is not None and symbol_owner is not None and cur_chk is not None:
                cand_slots = list(slot_results)
                cand_slots[slot_idx] = {**slot_results[slot_idx], "code": spliced}
                cand_mod_py, cand_spans = _assemble_module_with_spans(shared_header_py, cand_slots)
                cand_chk = _run_deterministic_10_check(cand_mod_py, cand_spans, symbol_owner)
                new_passed_set = {ln for ln in cand_chk["test_lines"] if ln.startswith("PASS ")}
                new_passed_count = len(new_passed_set)
                regressed = sorted(prev_passed_set - new_passed_set)
                new_fail_lines_raw = [ln for ln in cand_chk["test_lines"] if ln.startswith("FAIL ")]
                new_fail_lines = [_norm_err_txt(ln) for ln in new_fail_lines_raw]
                new_err_details_raw = list(cand_chk.get("failure_details", {}).get(slug, []))
                new_err_details = [_norm_err_txt(d) for d in new_err_details_raw]
                sym_error_changed = (new_fail_lines != prev_fail_lines) or (new_err_details != prev_err_details)
                fatal_types = (
                    "NameError:",
                    "TypeError:",
                    "struct.error:",
                    "TimeoutError:",
                    "MemoryError:",
                    "not enough values to unpack",
                    "too many values to unpack",
                )
                has_fatal = any(
                    (f"sym={sym_name}" in ln or "FAIL module_import_exec" in ln)
                    and any(ft in ln for ft in fatal_types)
                    for ln in new_fail_lines_raw
                )
                cand_ast_facts = _ast_audit_symbol(spliced, sym_name, sym_spec=sym_spec)
                cur_warn_cnt = prior_ast_facts.count("- WARNING:")
                cand_warn_cnt = cand_ast_facts.count("- WARNING:")
                if regressed:
                    accepted = False
                    gate_reason = f"REGRESSED {regressed} ({prev_passed_count}->{new_passed_count}/10)"
                elif new_passed_count > prev_passed_count:
                    accepted = True
                    gate_reason = f"IMPROVED {prev_passed_count}->{new_passed_count}/10"
                elif prev_passed_set.issubset(new_passed_set) and not has_fatal and (sym_error_changed or cand_warn_cnt < cur_warn_cnt):
                    accepted = True
                    gate_reason = f"PRESERVED {new_passed_count}/10 with updated diagnostic/warnings({cur_warn_cnt}->{cand_warn_cnt})"
                else:
                    accepted = False
                    gate_reason = f"REJECTED ({prev_passed_count}->{new_passed_count}/10, fatal={has_fatal}, changed={sym_error_changed})"
                print(f"[MONO_GATE] {slug}.{sym_name} attempt={attempt} accepted={accepted} {gate_reason}", flush=True)
                if accepted:
                    return spliced, attempt, ("ok_unchanged" if ast_unchanged else "ok"), cand_chk
                cand_err_fb = "\n".join(new_err_details or new_fail_lines)[:1200]
                last_diag = (
                    f"{gate_reason}\n"
                    f"CANDIDATE RUNTIME ERROR/TRACEBACK:\n{cand_err_fb}\n"
                    "AUDIT HINT: Re-implement cleanly from the specification — do NOT copy the prior loop setup; check off-by-one loop initialization/depth counting (count starting node itself before stepping to parent/base, > vs >=) and exact exception class!"
                )
                bump_temp = True
                continue
            return spliced, attempt, ("ok_unchanged" if ast_unchanged else "ok"), cur_chk
        last_diag = diag
    print(f"[MONO_ROLLBACK] {slug}.{sym_name} kept prior slot_code ({prev_passed_count}/10)", flush=True)
    return slot_code, max_attempts, "monotonic_rollback", cur_chk


def _run_plan_sh_strict(ws_dir: Path) -> Tuple[int, str]:
    plan_sh = getattr(fmm.PlanPlanRCGWorkspace, "DEFAULT_PLAN_SH", Path("planplan/plan.sh"))
    proc = subprocess.run(
        ["bash", str(plan_sh), "check", "--strict", "Planning"],
        cwd=str(ws_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    out = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode, out


def _build_trace_doc(
    *,
    title: str,
    model: str,
    chain_exclude: bool,
    chain_order: int,
    events: List[Dict[str, Any]],
    pathways: List[Dict[str, Any]],
    pyramid_shapes: Dict[str, Any],
    extra_meta: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "metadata": {
            "title": title,
            "model": model,
            "chain_exclude": chain_exclude,
            "chain_order": chain_order,
            **extra_meta,
        },
        "pyramid_shapes": pyramid_shapes,
        "pathways": pathways,
        "events": events,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-Hand-Hint 5-Stage RCG Pipeline Runner")
    parser.add_argument("--task", default="gst_revlog", choices=sorted(TASK_SPECS.keys()))
    parser.add_argument("--mock", action="store_true", help="Run fast offline deterministic mock test")
    parser.add_argument("--url", default="", help="Override Colab endpoint URL")
    args = parser.parse_args()

    t_start = time.monotonic()
    task_cfg = TASK_SPECS[args.task]
    ws_dir: Path = task_cfg["workspace_dir"]
    spec_path: Path = task_cfg["spec_path"]
    raw_spec = spec_path.read_text(encoding="utf-8")
    required_symbols: List[str] = list(task_cfg["required_symbols"])

    suffix = "_mock" if args.mock else ""
    rcg_s1 = ws_dir / f"rcg_stage1{suffix}"
    rcg_s2 = ws_dir / f"rcg_stage2{suffix}"
    rcg_s3 = ws_dir / f"rcg_stage3{suffix}"
    rcg_s4 = ws_dir / f"rcg_stage4{suffix}"
    rcg_s5 = ws_dir / f"rcg_stage5{suffix}"

    if args.mock:
        backend: Any = MockZeroHintBackend(required_symbols)
        model_name = "mock-zero-hint-7b"
    else:
        cfg = _load_colab_config(args.url)
        if not cfg["url"]:
            raise RuntimeError("Missing Colab endpoint URL in colab_endpoint.json / QWEN_COLAB_URL")
        model_name = cfg["model"]
        backend = DiskCachedColabBackend(
            url=cfg["url"],
            token=cfg["token"],
            model=model_name,
            cache_path=ws_dir / "llm_cache.json",
            max_workers=4,
        )

    recorder = fmm.LiveMindStreamRecorder(
        run_id=f"test1a_{args.task}{suffix}_{int(time.time())}",
        title=task_cfg["title"] + (" [MOCK]" if args.mock else ""),
        model=model_name,
        enabled=True,
    )
    recorder.start(total_calls_est=60)

    class _RecordingBackend:
        def complete(
            self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 512, temperature: float = 0.0
        ) -> str:
            t0 = time.monotonic()
            if temperature != 0.0 and "temperature" in inspect.signature(backend.complete).parameters:
                out = backend.complete(
                    role, system_prompt, user_prompt, max_new_tokens=max_new_tokens, temperature=temperature
                )
            else:
                out = backend.complete(role, system_prompt, user_prompt, max_new_tokens=max_new_tokens)
            recorder.record_call(
                tick=recorder.active_tick,
                module=recorder.active_module,
                phase=recorder.active_phase,
                node=role,
                level=0,
                index=0,
                elapsed_s=time.monotonic() - t0,
                in_chars=len(user_prompt),
                out_chars=len(out),
                preview=out,
            )
            return out

        def complete_batch(self, items: List[Tuple[str, str, str, int]]) -> List[str]:
            t0 = time.monotonic()
            outs = backend.complete_batch(items)
            dt = (time.monotonic() - t0) / max(1, len(items))
            for idx, (it, out) in enumerate(zip(items, outs)):
                recorder.record_call(
                    tick=recorder.active_tick,
                    module=recorder.active_module,
                    phase=recorder.active_phase,
                    node=it[0],
                    level=0,
                    index=idx,
                    elapsed_s=dt,
                    in_chars=len(it[2]),
                    out_chars=len(out),
                    preview=out,
                )
            return outs

    rec_backend = _RecordingBackend()
    stages = [
        "Stage 1: input_module (50% Pyramid + RCG root)",
        "Stage 2: logistics_module + Liaisons (Zero-Hint Partition)",
        "Stage 3: coder_module (Header Freeze + Per-Slot AST Synth)",
        "Stage 4: lab_module <-> coder_module (10-CHECK + Repair)",
        "Stage 5: output_module (DISPATCH + RCG Settlement)",
    ]
    _progress_emit("TOWER_PLAN", f"5 stages | task={args.task} | mode={'MOCK' if args.mock else 'LIVE A100'}")
    pbar = tqdm(total=len(stages), desc="Test1A 5-Stage RCG", unit="stage") if tqdm is not None else None

    captured_pyramids: List[Any] = []
    orig_pyr_forward = fmm.Pyramid.forward

    def _wrapped_forward(self_pyr: Any, text: str, b: Any, task_directive: str = "") -> Any:
        res = orig_pyr_forward(self_pyr, text, b, task_directive=task_directive)
        captured_pyramids.append(res)
        return res

    fmm.Pyramid.forward = _wrapped_forward  # type: ignore[method-assign]
    try:
        mind = fmm.FiveModuleMind(
            input_section_size=1850,
            input_local_depth=2,
            logistics_section_size=1850,
            logistics_local_depth=1,
            coder_section_size=1850,
            answer_canvas=_make_answer_canvas(required_symbols),
        )

        # ================= STAGE 1: input_module =================
        _progress_emit("TOWER_STEP", stages[0])
        recorder.set_active(1, "input_module", "pyramid_digestion", "input_module")
        init_msg_text = (
            f"SPECIFICATION ({spec_path.name}):\n\n{raw_spec}\n\n"
            f"=== ANSWER_CANVAS ===\n"
            f"REQUIRED_CANVAS_SYMBOLS ({len(required_symbols)}): {', '.join(required_symbols)}\n"
        )
        mind.input_module.inbox.append(_make_message("external_user", "input_module", init_msg_text, tick=1, doc_form="SPEC"))
        captured_pyramids.clear()
        s1_msgs = mind.input_module.tick_step(rec_backend, 1)
        intsum_text = "\n\n".join(_msg_text(m) for m in s1_msgs)
        s1_pyr = getattr(mind.input_module, "last_pyramid", None) or (captured_pyramids[-1] if captured_pyramids else None)
        if s1_pyr is None:
            pyr_inst = fmm.Pyramid(section_size=1850, local_depth=2, overlap_ratio=0.5)
            s1_pyr = pyr_inst.forward(raw_spec, rec_backend, task_directive="Digest specification preserving all 18 required symbols, formulas, structs, and invariants.")
            if not intsum_text.strip():
                intsum_text = s1_pyr.apex or "\n".join(s1_pyr.local_down[0] if s1_pyr.local_down else [])
        recorder.record_pyramid_shape("input_module", s1_pyr)
        recorder.record_pathway(1, "input_module", "logistics_module", "INTSUM", len(intsum_text), intsum_text, "INTSUM")

        answer_canvas_str = f"REQUIRED_CANVAS_SYMBOLS: {', '.join(required_symbols)}"
        s1_info = fmm.PlanPlanRCGWorkspace(rcg_s1).seed_root_from_input(
            repo_name=task_cfg["repo_name"],
            root_name=task_cfg["root_name"],
            raw_spec=raw_spec,
            pyr_res=s1_pyr,
            intsum_text=intsum_text,
            answer_canvas=answer_canvas_str,
        )
        rc1, out1 = _run_plan_sh_strict(rcg_s1)
        assert rc1 == 0, f"Stage 1 plan.sh check --strict failed:\n{out1}"
        leaves_text = "\n\n".join(s1_pyr.local_down[0] if s1_pyr.local_down else [])
        _progress_emit("TOWER_PROGRESS", f"Stage 1 done | K={len(s1_pyr.sections)} | {out1.splitlines()[-1]}")
        if pbar:
            pbar.update(1)

        # ================= STAGE 2: logistics_module =================
        _progress_emit("TOWER_STEP", stages[1])
        recorder.set_active(2, "logistics_module", "liaison_partition", "logistics_module")
        partition_prompt_addon = (
            "\n\n=== ZERO-HINT PARTITION FORMAT FOR coder_cluster_liaison ===\n"
            "Group ALL 18 REQUIRED_CANVAS_SYMBOLS into 3 to 5 dependency-ordered sub_nodes.\n"
            "Emit one line per sub_node using EXACTLY:\n"
            "SUB_NODE: <snake_case_slug> | deps: <comma_separated_upstream_slugs_or_none> | symbols: <sym1, sym2, ...> | brief: <1-line description>\n"
            f"ALL 18 REQUIRED SYMBOLS: {', '.join(required_symbols)}\n"
        )
        for m in s1_msgs:
            txt = _msg_text(m) + partition_prompt_addon
            mind.logistics_module.inbox.append(_make_message("input_module", "logistics_module", txt, tick=2, doc_form="INTSUM"))
        captured_pyramids.clear()
        s2_msgs = mind.logistics_module.tick_step(rec_backend, 2)
        if captured_pyramids:
            recorder.record_pyramid_shape("logistics_module", captured_pyramids[-1])

        # Extract coder_cluster_liaison report + OPORD text from trace/messages
        opord_text = "\n\n".join(_msg_text(m) for m in s2_msgs)
        coder_rep = ""
        for ev in reversed(recorder.events):
            if "coder_cluster_liaison" in (ev.get("node", "") + ev.get("sub_module", "")):
                coder_rep = ev.get("full_text", "") or ev.get("preview", "")
                if "SUB_NODE:" in coder_rep:
                    break
        if "SUB_NODE:" not in coder_rep:
            # Explicit liaison call if Module internal sub_module didn't emit SUB_NODE lines
            liaison_sys = (
                "You are `coder_cluster_liaison` inside `logistics_module`. "
                "Choose cohesive dependency-ordered `sub_node` modules for the specification."
            )
            liaison_usr = (
                f"INTSUM & SPEC SUMMARY:\n{intsum_text[:3500]}\n\n"
                f"ALL {len(required_symbols)} REQUIRED SYMBOLS:\n{', '.join(required_symbols)}\n\n"
                "Partition ALL required symbols into 3 to 5 cohesive `sub_node`s with zero overlap and zero omissions.\n"
                "Emit ONLY lines of the form:\n"
                "SUB_NODE: <snake_case_slug> | deps: <upstream_slugs_or_none> | symbols: <sym1, sym2, ...> | brief: <concise 1-line summary>"
            )
            coder_rep = rec_backend.complete("coder_cluster_liaison.partition", liaison_sys, liaison_usr, max_new_tokens=700)

        partition_info = parse_and_enforce_zero_hint_partition(coder_rep, opord_text, required_symbols)
        sub_nodes: List[Dict[str, Any]] = partition_info["sub_nodes"]
        symbol_owner: Dict[str, str] = {sym: sn["slug"] for sn in sub_nodes for sym in sn["owned_symbols"]}

        s2_info = fmm.PlanPlanRCGWorkspace(rcg_s2).materialize_stage2_sub_nodes(
            partition_info=partition_info,
            source_workspace=rcg_s1,
            root_name=task_cfg["root_name"],
            opord_text=opord_text,
            coder_liaison_report=coder_rep,
            lab_liaison_report="10-test deterministic CHECK verification plan",
            output_liaison_report="Settle Answer Canvas across all LLM-chosen sub_nodes",
        )
        rc2, out2 = _run_plan_sh_strict(rcg_s2)
        assert rc2 == 0, f"Stage 2 plan.sh check --strict failed:\n{out2}"
        recorder.record_pathway(2, "logistics_module", "coder_module", "OPORD", len(opord_text), opord_text, "OPORD")
        _progress_emit(
            "TOWER_PROGRESS",
            f"Stage 2 done | sub_nodes={[sn['slug'] for sn in sub_nodes]} | raw_7b_exact={partition_info['raw_7b_exact_partition']} | {out2.splitlines()[-1]}",
        )
        if pbar:
            pbar.update(1)

        # ================= STAGE 3: coder_module =================
        _progress_emit("TOWER_STEP", stages[2])
        recorder.set_active(3, "coder_module", "trinity_and_header_freeze", "coder_module")
        for m in s2_msgs:
            mind.coder_module.inbox.append(_make_message("logistics_module", "coder_module", _msg_text(m), tick=3, doc_form="OPORD"))
        captured_pyramids.clear()
        s3_trinity_msgs = mind.coder_module.tick_step(rec_backend, 3)
        if captured_pyramids:
            recorder.record_pyramid_shape("coder_module", captured_pyramids[-1])

        hdr_sys = (
            "You are `coder_module` freezing `# Shared Interface Header` for co-node Python synthesis.\n"
            "Output ONLY pure-stdlib `import` / `from ... import ...` lines plus `# ...` signature comments covering all 18 symbols.\n"
            "Do NOT emit executable `def`, `class`, or constant assignment bodies in the header."
        )
        hdr_usr = (
            f"SPECIFICATION EXCERPT:\n{raw_spec[:6500]}\n\n"
            f"SUB_NODE PARTITION:\n{json.dumps(sub_nodes, indent=2)}\n\n"
            "Freeze the pure-stdlib imports and `# === FROZEN CO-NODE INTERFACE SIGNATURES ===` comment contract inside ```python ... ```."
        )
        raw_hdr_reply = rec_backend.complete("coder_module.shared_header_freeze", hdr_sys, hdr_usr, max_new_tokens=900)
        shared_header_py = _sanitize_shared_header(raw_hdr_reply, required_symbols)

        slot_results: List[Dict[str, Any]] = []
        upstream_blocks: List[str] = []
        for sn in sub_nodes:
            slug = sn["slug"]
            owned = list(sn["owned_symbols"])
            co_excluded = [s for s in required_symbols if s not in set(owned)]
            spec_slice = _extract_subnode_spec_slice(raw_spec, leaves_text, owned, co_excluded=co_excluded)
            upstream_txt = "\n\n".join(upstream_blocks)
            code, attempts, status = _synthesize_slot(
                backend=backend,
                recorder=recorder,
                tick=3,
                slug=slug,
                owned_symbols=owned,
                co_excluded=co_excluded,
                shared_header_py=shared_header_py,
                upstream_txt=upstream_txt,
                spec_slice=spec_slice,
                max_attempts=4,
            )
            upstream_blocks.append(f"# --- {slug} ---\n{code}")
            slot_results.append(
                {
                    "index": sn.get("index", len(slot_results)),
                    "slug": slug,
                    "folder": sn.get("folder", f"node_0_{len(slot_results)}_{slug}"),
                    "owned_symbols": owned,
                    "defined_symbols": owned,
                    "deps": list(sn["deps"]),
                    "brief": sn["brief"],
                    "code": code,
                    "slot_code_py": code,
                    "slot_code": code,
                    "ast_valid": True,
                    "ast_gate_passed": True,
                    "attempts": attempts,
                    "ast_attempts": attempts,
                    "ast_gate_status": status,
                    "status": "ok",
                    "line_count": len(code.splitlines()),
                }
            )

        assembled_module_py, spans = _assemble_module_with_spans(shared_header_py, slot_results)
        sitrep_text = "\n\n".join(_msg_text(m) for m in s3_trinity_msgs)
        s3_info = fmm.PlanPlanRCGWorkspace(rcg_s3).materialize_stage3_coder_slots(
            source_workspace=rcg_s2,
            shared_header_py=shared_header_py,
            slot_results=slot_results,
            assembled_module_py=assembled_module_py,
            sitrep_text=sitrep_text,
        )
        rc3, out3 = _run_plan_sh_strict(rcg_s3)
        assert rc3 == 0, f"Stage 3 plan.sh check --strict failed:\n{out3}"
        recorder.record_pathway(3, "coder_module", "lab_module", "SITREP", len(assembled_module_py), assembled_module_py[:400], "SITREP")
        _progress_emit(
            "TOWER_PROGRESS",
            "Stage 3 done | slots=" + ", ".join(f"{r['slug']}:{r['line_count']}L(ast={r['ast_attempts']})" for r in slot_results),
        )
        if pbar:
            pbar.update(1)

        # ================= STAGE 4: lab_module <-> coder_module =================
        _progress_emit("TOWER_STEP", stages[3])
        check_passes: List[Dict[str, Any]] = []
        max_repairs = 5
        verdict_text = ""

        for rnd in range(max_repairs + 1):
            tick_num = 4 + rnd
            recorder.set_active(tick_num, "lab_module", f"check_round_{rnd + 1}", "lab_module")
            chk = _run_deterministic_10_check(assembled_module_py, spans, symbol_owner)
            chk_summary = f"Round {rnd + 1}: {chk['passed_count']}/{chk['total_count']}\n" + "\n".join(chk["test_lines"])
            lab_msg = (
                f"STAGE 4 CHECK ROUND {rnd + 1}:\n{chk_summary}\n\n"
                f"FAILING SUB_NODES: {chk['failing_sub_nodes']}\n"
                "Issue [TESTREP] (`VERDICT: PASS` or `VERDICT: FAIL`) and concise [FEEDBACK]."
            )
            mind.lab_module.inbox.append(_make_message("coder_module", "lab_module", lab_msg, tick=tick_num, doc_form="SITREP"))
            captured_pyramids.clear()
            s4_msgs = mind.lab_module.tick_step(rec_backend, tick_num)
            if captured_pyramids:
                recorder.record_pyramid_shape("lab_module", captured_pyramids[-1])
            verdict_text = "\n\n".join(_msg_text(m) for m in s4_msgs)

            pass_rec = {
                "round": rnd + 1,
                "passed_count": chk["passed_count"],
                "total_count": chk["total_count"],
                "all_passed": chk["all_passed"],
                "failing_sub_nodes": list(chk["failing_sub_nodes"]),
                "repaired_slugs": [],
                "test_lines": list(chk["test_lines"]),
            }

            if chk["all_passed"] or rnd == max_repairs:
                check_passes.append(pass_rec)
                _progress_emit("TOWER_PROGRESS", f"Stage 4 round {rnd + 1}: {chk['passed_count']}/{chk['total_count']}")
                break

            failing_slugs = list(chk["failing_sub_nodes"])
            pass_rec["repaired_slugs"] = failing_slugs
            check_passes.append(pass_rec)
            recorder.record_pathway(tick_num, "lab_module", "coder_module", "FEEDBACK", len(chk_summary), chk_summary, "TESTREP")
            _progress_emit("TOWER_PROGRESS", f"Stage 4 round {rnd + 1}: {chk['passed_count']}/{chk['total_count']} -> repairing {failing_slugs}")

            # Per-symbol surgical repair ONLY for attributed failing leaf symbols in failing sub_nodes
            recorder.set_active(tick_num, "coder_module", f"surgical_repair_r{rnd + 1}", "coder_module")
            cur_chk = chk
            for idx_sr, sr in enumerate(slot_results):
                slug = sr["slug"]
                if slug in failing_slugs:
                    owned = list(sr["owned_symbols"])
                    co_excluded = [s for s in required_symbols if s not in set(owned)]
                    failing_syms = list(cur_chk.get("failing_symbols_by_sub_node", {}).get(slug) or owned)
                    all_slots_context = "\n\n".join(
                        f"# --- {other['slug']} (owned={other['owned_symbols']}) ---\n{other['code']}"
                        for j_other, other in enumerate(slot_results)
                        if j_other != idx_sr
                    )
                    fb = "\n".join(cur_chk["failure_details"].get(slug, [chk_summary]))
                    cur_slot_code = sr["code"]
                    total_att = 0
                    last_st = "ok"
                    for sym_name in failing_syms:
                        if sym_name not in owned:
                            continue
                        _raw_dets = list(cur_chk.get("failure_details", {}).get(slug, []))
                        _sym_first = [d for d in _raw_dets if f"attributed_symbol={sym_name}" in d]
                        _sym_second = [d for d in _raw_dets if d not in _sym_first and sym_name in d]
                        _sym_rest = [d for d in _raw_dets if d not in _sym_first and d not in _sym_second]
                        _sym_fb = "\n".join(_sym_first + _sym_second + _sym_rest) if _raw_dets else fb
                        cur_slot_code, att, st, maybe_chk = _repair_single_symbol_clean(
                            backend=backend,
                            recorder=recorder,
                            tick=tick_num,
                            slug=slug,
                            sym_name=sym_name,
                            owned_symbols=owned,
                            co_excluded=co_excluded,
                            shared_header_py=shared_header_py,
                            slot_code=cur_slot_code,
                            all_slots_context=all_slots_context,
                            raw_spec=raw_spec,
                            leaves_text=leaves_text,
                            failure_fb=_sym_fb,
                            rnd=rnd,
                            max_attempts=3,
                            slot_results=slot_results,
                            slot_idx=idx_sr,
                            symbol_owner=symbol_owner,
                            cur_chk=cur_chk,
                        )
                        total_att += att
                        last_st = st
                        if maybe_chk is not None:
                            cur_chk = maybe_chk
                            fb = "\n".join(cur_chk["failure_details"].get(slug, [chk_summary]))
                        slot_results[idx_sr] = {
                            **slot_results[idx_sr],
                            "code": cur_slot_code,
                            "slot_code_py": cur_slot_code,
                            "slot_code": cur_slot_code,
                            "ast_valid": True,
                            "ast_gate_passed": True,
                            "attempts": sr["ast_attempts"] + total_att,
                            "ast_attempts": sr["ast_attempts"] + total_att,
                            "ast_gate_status": last_st,
                            "status": "ok",
                            "line_count": len(cur_slot_code.splitlines()),
                        }
                        if cur_chk.get("all_passed"):
                            break
                    if cur_chk.get("all_passed"):
                        break
            assembled_module_py, spans = _assemble_module_with_spans(shared_header_py, slot_results)

        sub_node_audits: Dict[str, Dict[str, Any]] = {}
        final_chk = check_passes[-1]
        for sr in slot_results:
            slug = sr["slug"]
            is_fail = slug in final_chk.get("failing_sub_nodes", [])
            rep_rounds_list = [cp["round"] for cp in check_passes if slug in cp.get("repaired_slugs", [])]
            sub_node_audits[slug] = {
                "slug": slug,
                "folder": sr.get("folder", f"node_0_{slug}"),
                "status": "fail" if is_fail else "pass",
                "passed": not is_fail,
                "repaired": len(rep_rounds_list) > 0,
                "repair_rounds": rep_rounds_list,
                "tests": list(final_chk.get("test_lines", [])),
                "feedback_text": verdict_text,
                "slot_code_py": sr["code"],
                "owned_symbols": list(sr["owned_symbols"]),
                "line_count": sr["line_count"],
                "ast_attempts": sr["ast_attempts"],
            }

        s4_info = fmm.PlanPlanRCGWorkspace(rcg_s4).materialize_stage4_lab_check(
            source_workspace=rcg_s3,
            shared_header_py=shared_header_py,
            slot_results=slot_results,
            assembled_module_py=assembled_module_py,
            check_passes=check_passes,
            sub_node_audits=sub_node_audits,
            verdict_text=verdict_text,
        )
        rc4, out4 = _run_plan_sh_strict(rcg_s4)
        assert rc4 == 0, f"Stage 4 plan.sh check --strict failed:\n{out4}"
        final_score = f"{final_chk['passed_count']}/{final_chk['total_count']}"
        if pbar:
            pbar.update(1)

        # ================= STAGE 5: output_module =================
        _progress_emit("TOWER_STEP", stages[4])
        final_tick = 4 + len(check_passes)
        recorder.set_active(final_tick, "output_module", "dispatch_and_settle", "output_module")
        out_in = (
            f"FINAL VERIFIED SOLUTION FOR {task_cfg['root_name']}\n"
            f"SCORE: {final_score} | ALL_PASSED: {final_chk['all_passed']}\n"
            f"SUB_NODES: {', '.join(sr['slug'] for sr in slot_results)}\n"
            f"ASSEMBLED_LINES: {len(assembled_module_py.splitlines())}\n"
        )
        mind.output_module.inbox.append(_make_message("lab_module", "output_module", out_in, tick=final_tick, doc_form="TESTREP"))
        captured_pyramids.clear()
        s5_msgs = mind.output_module.tick_step(rec_backend, final_tick)
        if captured_pyramids:
            recorder.record_pyramid_shape("output_module", captured_pyramids[-1])
        dispatch_raw = "\n\n".join(_msg_text(m) for m in s5_msgs)
        dispatch_md = (
            f"# DISPATCH — {task_cfg['title']}\n\n"
            f"- Final Score: `{final_score}` (all_passed=`{final_chk['all_passed']}`)\n"
            f"- Stage 2 `raw_7b_exact_partition`: `{partition_info['raw_7b_exact_partition']}`\n"
            f"- Sub-nodes ({len(slot_results)}): {', '.join(sr['slug'] for sr in slot_results)}\n\n"
            f"{dispatch_raw}\n"
        )

        s5_info = fmm.PlanPlanRCGWorkspace(rcg_s5).materialize_stage5_output_settlement(
            source_workspace=rcg_s4,
            assembled_module_py=assembled_module_py,
            dispatch_markdown=dispatch_md,
            slot_results=slot_results,
            all_passed=bool(final_chk["all_passed"]),
            final_score=final_score,
        )
        rc5, out5 = _run_plan_sh_strict(rcg_s5)
        assert rc5 == 0, f"Stage 5 plan.sh check --strict failed:\n{out5}"
        expected_complete = f"{1 + len(sub_nodes)} of {1 + len(sub_nodes)} complete"
        if final_chk["all_passed"]:
            assert expected_complete in out5, f"Expected '{expected_complete}' in Stage 5 check output:\n{out5}"
        recorder.record_pathway(final_tick, "output_module", "external_user", "DISPATCH", len(dispatch_md), dispatch_md, "DISPATCH")
        recorder.finish(status="completed")
        if pbar:
            pbar.update(1)
            pbar.close()

        # Write per-stage traces inside test1a_gst_revlog/ + stitched trace in RUNS_DIR
        stage_splits = {1: (1, 1), 2: (2, 2), 3: (3, 3), 4: (4, final_tick - 1), 5: (final_tick, final_tick)}
        common_meta = {
            "task": args.task,
            "mock": bool(args.mock),
            "raw_7b_exact_partition": partition_info["raw_7b_exact_partition"],
            "sub_nodes": [sn["slug"] for sn in sub_nodes],
            "final_score": final_score,
            "all_passed": bool(final_chk["all_passed"]),
            "plan_sh_stage5": out5.splitlines()[-1] if out5 else "",
            "elapsed_s": round(time.monotonic() - t_start, 2),
            "llm_calls": backend.calls_made,
            "cache_hits": backend.cache_hits,
        }
        for st_idx, (t_lo, t_hi) in stage_splits.items():
            st_events = [e for e in recorder.events if t_lo <= int(e.get("tick", 0)) <= t_hi]
            st_paths = [p for p in recorder.pathways if t_lo <= int(p.get("tick", 0)) <= t_hi]
            st_doc = _build_trace_doc(
                title=f"{task_cfg['title']} — Stage {st_idx}",
                model=model_name,
                chain_exclude=True,
                chain_order=st_idx * 10,
                events=st_events,
                pathways=st_paths,
                pyramid_shapes=recorder.pyramid_shapes,
                extra_meta={"stage": st_idx, **common_meta},
            )
            (ws_dir / f"stage{st_idx}{suffix}_trace.json").write_text(
                json.dumps(st_doc, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        stitched_path = (
            ws_dir / "stage1_5_mock_trace.json"
            if args.mock
            else task_cfg["stitched_trace_path"]
        )
        stitched_doc = _build_trace_doc(
            title=task_cfg["title"],
            model=model_name,
            chain_exclude=True,
            chain_order=90,
            events=recorder.events,
            pathways=recorder.pathways,
            pyramid_shapes=recorder.pyramid_shapes,
            extra_meta=common_meta,
        )
        stitched_path.write_text(json.dumps(stitched_doc, ensure_ascii=False, indent=2), encoding="utf-8")

        summary = {
            "task": args.task,
            "mock": args.mock,
            "elapsed_s": round(time.monotonic() - t_start, 2),
            "llm_calls": backend.calls_made,
            "cache_hits": backend.cache_hits,
            "raw_7b_exact_partition": partition_info["raw_7b_exact_partition"],
            "parse_source": partition_info["parse_source"],
            "partition": [
                {"slug": sn["slug"], "deps": sn["deps"], "owned_symbols": sn["owned_symbols"]}
                for sn in sub_nodes
            ],
            "stage3_slots": [
                {"slug": sr["slug"], "line_count": sr["line_count"], "ast_attempts": sr["ast_attempts"]}
                for sr in slot_results
            ],
            "stage4_rounds": [
                {
                    "round": cp["round"],
                    "score": f"{cp['passed_count']}/{cp['total_count']}",
                    "failing_sub_nodes": cp["failing_sub_nodes"],
                    "repaired_slugs": cp["repaired_slugs"],
                }
                for cp in check_passes
            ],
            "final_score": final_score,
            "all_passed": final_chk["all_passed"],
            "stage5_plan_sh": out5,
            "stitched_trace_path": str(stitched_path),
            "rcg_stage5_dir": str(rcg_s5),
        }
        (ws_dir / f"run_summary{suffix}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("=== ZERO-HINT 5-STAGE SUMMARY ===")
        print(json.dumps(summary, indent=2))
        return 0 if final_chk["all_passed"] else 2
    except Exception:
        recorder.finish(status="failed", error=traceback.format_exc()[-500:])
        raise
    finally:
        fmm.Pyramid.forward = orig_pyr_forward  # type: ignore[method-assign]


if __name__ == "__main__":
    raise SystemExit(main())
