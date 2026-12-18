#!/usr/bin/env python3
"""Stage 2 Runner: `logistics_module` + 3 Cluster Liaisons -> Validated PlanPlan Sub-Nodes (`in_file: true` Leaves).

Reads Stage 1's `stage1_input_rcg_trace.json` and `rcg_stage1_packfile/`, builds a bounded
`intsum_payload` (<= 9,500 chars) covering all 21 `REQUIRED_CANVAS_SYMBOLS`, runs `logistics_module.tick_step`
(which consults `coder_cluster_liaison`, `lab_cluster_liaison`, and `output_cluster_liaison` before HQ `[OPORD]`),
enforces a 100% exact symbol partition across PlanPlan `sub_nodes` with `in_file: true` leaves and co-node
exclusion scaffolds, verifies `plan.sh check --strict` (`0 error(s), 0 warning(s)`), appends
`=== RCG_SUBNODE_PARTITION ===` to the outbound `[OPORD]` for `coder_module`, and writes trace JSON.

Supports `--mock` for fast local verification (`MockDeterministicBackend`) writing to
`stage2_logistics_rcg_mock_trace.json` and `rcg_stage2_packfile_mock/` without overwriting live traces.
"""

from __future__ import annotations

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
INPUT_TRACE_PATH = RUN_DIR / "stage1_input_rcg_trace.json"
SOURCE_RCG_WORKSPACE = RUN_DIR / "rcg_stage1_packfile"

LIVE_RCG_WORKSPACE = RUN_DIR / "rcg_stage2_packfile"
MOCK_RCG_WORKSPACE = RUN_DIR / "rcg_stage2_packfile_mock"

TRACE_JSON_PATH = RUN_DIR / "stage2_logistics_rcg_trace.json"
MOCK_TRACE_JSON_PATH = RUN_DIR / "stage2_logistics_rcg_mock_trace.json"
LEGACY_TRACE_JSON_PATH = RUN_DIR / "logistics_module_trace.json"
BACKUP_TRACE_JSON_PATH = RUN_DIR / "logistics_module_trace_pre_stage2.json"
LLM_CACHE_PATH = RUN_DIR / "stage2_logistics_llm_cache.json"

COLAB_URL = "https://example-colab-tunnel.trycloudflare.com"
COLAB_BRIDGE_AUTH = "<REDACTED_COLAB_BRIDGE_AUTH>"
MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"

MAX_INTSUM_PAYLOAD_CHARS = 9500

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


class CachedLogisticsBackend:
    """Thread-safe disk cache + gateway timeout fallback wrapper for Colab tunnel calls."""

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
        marker = "\n\n...[truncated middle for T4 VRAM cap]...\n\n"
        if max_chars <= len(marker) + 200:
            return user_prompt[-max_chars:]
        head_len = min(1500, (max_chars - len(marker)) // 5)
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
                (10000, min(max_new_tokens, 1100)),
                (8000, min(max_new_tokens, 900)),
                (6000, min(max_new_tokens, 750)),
            )
            for prompt_cap, tok_cap in fallbacks:
                trimmed = self._trim_prompt_preserving_end(user_prompt, prompt_cap)
                if len(trimmed) == len(user_prompt) and tok_cap == max_new_tokens:
                    continue
                ts = time.monotonic() - self.t0
                print(
                    f"[CACHE] +{ts:6.1f}s | RETRY role={role} err={last_exc} "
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


def build_stage2_intsum_payload(
    stage1_trace_path: Path,
    source_rcg_root: Path,
    max_chars: int = MAX_INTSUM_PAYLOAD_CHARS,
) -> Tuple[str, AnswerCanvas]:
    """Build bounded `[INTSUM]` + leaf digest + 21-symbol `ANSWER_CANVAS` payload (<= 9,500 chars)."""
    tr = json.loads(stage1_trace_path.read_text(encoding="utf-8"))
    outputs = tr.get("outputs") or {}
    layers = tr.get("pyramid_layers") or {}
    local_down = layers.get("local_down") or []
    leaf_nodes = local_down[0] if local_down else []

    svc_out = str(outputs.get("service_output") or "").strip()
    if not svc_out:
        svc_out = str((outputs.get("outbound_message") or {}).get("payload") or "").strip()
    svc_out = svc_out.split("=== RCG_WORKSPACE ===")[0].strip()

    canvas = AnswerCanvas(
        mode="packfile_module_synthesis",
        expected_format="pure-stdlib Python module inside a single ```python ... ``` block",
        required_symbols=list(REQUIRED_CANVAS_SYMBOLS),
        fields={
            "target_domain": "Binary CAS packfile writer/reader with fixed & Gear-CDC chunking, SHA-256 footer, verify_pack, and diff_packs",
            "constraints": "Pure Python stdlib only; raise PackIntegrityError on corrupt/truncated/trailing data",
            "rcg_stage1_leaves": str(source_rcg_root / "Planning" / "SUPPORT_factoid_leaves.md"),
        },
    )
    canvas_block = canvas.to_plain()
    ref_line = (
        f"RCG Stage 1 Leaves Ref: {source_rcg_root / 'Planning' / 'SUPPORT_factoid_leaves.md'} "
        f"(slices={len(leaf_nodes)})"
    )

    overhead = len("[INTSUM]\n\n\n=== PROJECTED_FACTOID_LEAVES ===\n\n\n") + len(ref_line) + len(canvas_block) + 64
    svc_cap = min(len(svc_out), max(1200, (max_chars - overhead) // 2))
    svc_trimmed = svc_out[:svc_cap].rstrip()
    if len(svc_out) > svc_cap:
        svc_trimmed += "\n...[trimmed; full INTSUM in stage1_input_rcg_trace.json]"

    leaf_budget = max(800, max_chars - overhead - len(svc_trimmed))
    per_leaf_cap = max(140, (leaf_budget // max(1, len(leaf_nodes))) - 18)
    leaf_lines: List[str] = []
    used = 0
    for i, node in enumerate(leaf_nodes):
        txt = str(node.get("text") or node.get("raw_text") or "").strip() if isinstance(node, dict) else str(node).strip()
        if not txt:
            continue
        snippet = txt[:per_leaf_cap].rstrip()
        if len(txt) > per_leaf_cap:
            snippet += "..."
        line = f"Leaf {i + 1}: {snippet}"
        if used + len(line) + 1 > leaf_budget:
            break
        leaf_lines.append(line)
        used += len(line) + 1

    parts = [
        "[INTSUM]",
        svc_trimmed,
        ref_line,
        "",
        "=== PROJECTED_FACTOID_LEAVES ===",
        "\n".join(leaf_lines),
        "",
        canvas_block,
    ]
    payload = "\n".join(parts)
    if len(payload) > max_chars:
        excess = len(payload) - max_chars
        leaves_joined = "\n".join(leaf_lines)
        leaves_joined = leaves_joined[: max(200, len(leaves_joined) - excess - 32)].rstrip() + "..."
        payload = "\n".join(
            [
                "[INTSUM]",
                svc_trimmed,
                ref_line,
                "",
                "=== PROJECTED_FACTOID_LEAVES ===",
                leaves_joined,
                "",
                canvas_block,
            ]
        )
    return payload, canvas


def main() -> int:
    use_mock = "--mock" in sys.argv
    api_url = COLAB_URL
    for arg in sys.argv[1:]:
        if arg.startswith("http"):
            api_url = arg

    if not INPUT_TRACE_PATH.is_file():
        raise FileNotFoundError(f"Missing Stage 1 trace: {INPUT_TRACE_PATH}")
    if not (SOURCE_RCG_WORKSPACE / "Planning" / "CORE_0.md").is_file():
        raise FileNotFoundError(f"Missing Stage 1 RCG workspace: {SOURCE_RCG_WORKSPACE}")

    intsum_payload, canvas = build_stage2_intsum_payload(INPUT_TRACE_PATH, SOURCE_RCG_WORKSPACE)
    assert len(intsum_payload) <= MAX_INTSUM_PAYLOAD_CHARS, f"Payload exceeded cap: {len(intsum_payload)}"
    print(
        f"[stage2_logistics] Built bounded INTSUM payload: {len(intsum_payload)} chars "
        f"(<= {MAX_INTSUM_PAYLOAD_CHARS}), required_symbols={len(REQUIRED_CANVAS_SYMBOLS)}",
        flush=True,
    )

    mind = FiveModuleMind(
        logistics_section_size=4500,
        logistics_local_depth=1,
        answer_canvas=canvas,
    )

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
        backend = CachedLogisticsBackend(raw_backend, LLM_CACHE_PATH)
        model_label = MODEL_NAME
        out_trace_path = TRACE_JSON_PATH
        rcg_target = LIVE_RCG_WORKSPACE

    run_id = f"stage2_logistics_rcg_{int(time.time())}"
    recorder = LiveMindStreamRecorder(
        run_id=run_id,
        title=f"Stage 2 · logistics_module + 3 Liaisons -> PlanPlan Sub-Nodes ({model_label})",
        model=model_label,
        enabled=True,
    )
    recorder.sub_modules["logistics_module"] = list(mind.logistics_module.sub_modules.keys())
    recorder.start(total_calls_est=24)
    recorder.record_pathway(
        0,
        "input_module",
        "logistics_module",
        "service",
        len(intsum_payload),
        intsum_payload,
        doc_form="INTSUM",
    )

    tracker = _LiveProgressTracker(max_ticks=1, recorder=recorder)
    wrapped = _ProgressBackendProxy(backend, tracker)
    mind.logistics_module._live_recorder = recorder
    mind.logistics_module._live_tracker = tracker

    orig_complete = wrapped.complete
    call_counter = 0
    call_bar = tqdm(total=24, desc="Stage 2 Calls", unit="call") if tqdm is not None else None

    def _logging_complete(role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 512) -> str:
        nonlocal call_counter
        t0 = time.monotonic()
        resp = orig_complete(role, system_prompt, user_prompt, max_new_tokens=max_new_tokens)
        elapsed = time.monotonic() - t0
        call_counter += 1
        if call_bar is not None:
            if call_counter > call_bar.total:
                call_bar.total = call_counter
            call_bar.update(1)
            call_bar.set_postfix_str(f"{role} {elapsed:.1f}s")
        print(
            f"[STAGE2_CALL {call_counter}] role={role} in={len(user_prompt)}c out={len(resp)}c dt={elapsed:.2f}s",
            flush=True,
        )
        return resp

    wrapped.complete = _logging_complete  # type: ignore[method-assign]

    in_msg = Message(
        sender="input_module",
        receiver="logistics_module",
        kind="service",
        doc_form="INTSUM",
        response_recipients=["output_module"],
        payload=intsum_payload,
        tick=0,
    )
    mind.logistics_module.inbox.append(in_msg)

    t_start = time.monotonic()
    tracker.start_module(1, "logistics_module", mind.logistics_module.local_depth)
    outbound: List[Message] = []
    try:
        outbound = mind.logistics_module.tick_step(wrapped, tick=1)
        if mind.logistics_module.last_pyramid is not None:
            recorder.record_pyramid_shape("logistics_module", mind.logistics_module.last_pyramid)
    finally:
        tracker.finish_module()
        mind.logistics_module._live_recorder = None
        mind.logistics_module._live_tracker = None
        tracker.close(final_ticks=1)
        if call_bar is not None:
            call_bar.close()

    if not outbound:
        raise RuntimeError("logistics_module.tick_step produced no outbound message")
    out_msg = outbound[0]
    if out_msg.receiver != "coder_module":
        raise RuntimeError(f"Expected outbound receiver 'coder_module', got {out_msg.receiver!r}")

    coder_rep = mind.logistics_module.last_sub_reports.get("coder_cluster_liaison", "")
    lab_rep = mind.logistics_module.last_sub_reports.get("lab_cluster_liaison", "")
    output_rep = mind.logistics_module.last_sub_reports.get("output_cluster_liaison", "")
    hq_opord_raw = (
        mind.logistics_module.trinity.service.public_stack[-1]
        if mind.logistics_module.trinity.service.public_stack
        else out_msg.payload
    )

    partition_info = fmm.parse_and_enforce_subnode_partition(coder_rep, hq_opord_raw, REQUIRED_CANVAS_SYMBOLS)
    stage2_info = PlanPlanRCGWorkspace(rcg_target).materialize_stage2_sub_nodes(
        partition_info=partition_info,
        source_workspace=SOURCE_RCG_WORKSPACE,
        opord_text=hq_opord_raw,
        coder_liaison_report=coder_rep,
        lab_liaison_report=lab_rep,
        output_liaison_report=output_rep,
    )

    part_block = fmm.format_rcg_subnode_partition_block(stage2_info)
    if fmm._RCG_SUBNODE_MARKER not in out_msg.payload:
        out_msg.payload = out_msg.payload.rstrip() + "\n\n" + part_block

    for m in outbound:
        recorder.record_pathway(1, m.sender, m.receiver, m.kind, len(m.payload), m.payload, doc_form=m.doc_form)
    recorder.finish("completed")

    wall_s = round(time.monotonic() - t_start, 3)
    pyr = mind.logistics_module.last_pyramid
    sections_meta = [
        {"index": i, "chars": len(s), "lines": len(s.splitlines()), "text": s}
        for i, s in enumerate(pyr.sections if pyr else [])
    ]

    trace_doc: Dict[str, Any] = {
        "metadata": {
            "run_id": run_id,
            "stage": "stage2_logistics_rcg",
            "mode": "mock" if use_mock else "live",
            "module_name": "logistics_module",
            "tick": 1,
            "model_name": model_label,
            "wall_time_s": wall_s,
            "total_calls": call_counter,
            "local_depth": mind.logistics_module.local_depth,
            "local_depth_used": pyr.local_depth_used if pyr else 0,
            "global_depth_used": pyr.global_depth_used if pyr else 0,
            "combined_payload_chars": len(intsum_payload),
            "required_symbol_count": len(REQUIRED_CANVAS_SYMBOLS),
            "in_sender": "input_module",
            "in_doc_form": "INTSUM",
            "out_receiver": out_msg.receiver,
            "out_doc_form": out_msg.doc_form,
            "sub_modules": {"logistics_module": list(mind.logistics_module.sub_modules.keys())},
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "sub_modules": {"logistics_module": list(mind.logistics_module.sub_modules.keys())},
        "raw_input": {
            "stage1_trace": str(INPUT_TRACE_PATH),
            "source_rcg_workspace": str(SOURCE_RCG_WORKSPACE),
            "combined_payload": intsum_payload,
        },
        "sections": sections_meta,
        "pyramid_layers": {
            "local_up": [[{"text": x, "chars": len(x)} for x in row] for row in (pyr.local_up if pyr else [])],
            "global_up": [[{"text": x, "chars": len(x)} for x in row] for row in (pyr.global_up if pyr else [])],
            "global_down": [[{"text": x, "chars": len(x)} for x in row] for row in (pyr.global_down if pyr else [])],
            "local_down": [[{"text": x, "chars": len(x)} for x in row] for row in (pyr.local_down if pyr else [])],
        },
        "pyramid_shapes": dict(recorder.pyramid_shapes),
        "pathways": list(recorder.pathways),
        "calls": recorder.events,
        "sub_module_reports": dict(mind.logistics_module.last_sub_reports),
        "sub_node_partition": partition_info,
        "rcg_workspace": stage2_info,
        "outputs": {
            "new_state": mind.logistics_module.trinity.state.public_stack[-1] if mind.logistics_module.trinity.state.public_stack else "",
            "new_ctx": mind.logistics_module.trinity.context.public_stack[-1] if mind.logistics_module.trinity.context.public_stack else "",
            "hq_opord_raw": hq_opord_raw,
            "service_output": out_msg.payload,
            "outbound_message": {
                "sender": out_msg.sender,
                "receiver": out_msg.receiver,
                "kind": out_msg.kind,
                "doc_form": out_msg.doc_form,
                "response_recipients": out_msg.response_recipients,
                "priority": out_msg.priority,
                "eta_ticks": out_msg.eta_ticks,
                "fund_share": out_msg.fund_share,
                "suggested_contacts": out_msg.suggested_contacts,
                "chars": len(out_msg.payload),
                "payload": out_msg.payload,
                "plain": out_msg.to_plain(),
            },
        },
    }

    serialized = json.dumps(trace_doc, ensure_ascii=False, indent=2)
    out_trace_path.write_text(serialized, encoding="utf-8")
    if not use_mock:
        if LEGACY_TRACE_JSON_PATH.exists() and not BACKUP_TRACE_JSON_PATH.exists():
            shutil.copy2(LEGACY_TRACE_JSON_PATH, BACKUP_TRACE_JSON_PATH)
            print(f"[BACKUP] Saved pre-Stage-2 trace to {BACKUP_TRACE_JSON_PATH}", flush=True)
        LEGACY_TRACE_JSON_PATH.write_text(serialized, encoding="utf-8")

    print(
        f"\n[DONE] Stage 2 ({'MOCK' if use_mock else 'LIVE'}) complete in {wall_s:.2f}s | calls={call_counter} "
        f"| sub_nodes={stage2_info['sub_node_count']} | in_file_leaves={stage2_info['in_file_leaf_count']}/{len(REQUIRED_CANVAS_SYMBOLS)} "
        f"| partition_valid={stage2_info['partition_valid']} | raw_7b_exact={stage2_info['raw_7b_exact_partition']} "
        f"| check_strict={stage2_info['check_strict_passed']} | out={out_msg.sender}->{out_msg.receiver} ({out_msg.doc_form})\n"
        f"  rcg_workspace={rcg_target}\n"
        f"  trace={out_trace_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
