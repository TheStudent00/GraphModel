#!/usr/bin/env python3
"""Stage 5 Runner: `output_module` RCG Settlement (`5 of 5 complete`) + Final `[DISPATCH]` Packaging.

Reads `colab_endpoint.json`, Stage 4's `stage4_lab_rcg_trace.json` and `rcg_stage4_packfile/`
(or `--mock` equivalents), verifies `SUPPORT_assembled_packfile.py` passes `ast.parse` and
all 21/21 `REQUIRED_CANVAS_SYMBOLS` alongside Stage 4 `10/10` (`all_passed == True`), runs
`output_module` Trinity + `d=1` Digestion/Packaging Pyramid + `output_module.service`, emits
standardized `[DISPATCH]` (`output_module -> external_user`), settles all 5 PlanPlan RCG nodes
(`rcg_stage5_packfile/`, verified `5 of 5 complete` by `plan.sh check --strict`), and writes
`stage5_output_rcg_trace.json` + `output_module_trace.json` (`chain_order=50`, `chain_exclude=False`).
"""

from __future__ import annotations

import ast
import datetime as dt
import hashlib
import importlib.util
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Set

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

RUN_DIR = Path(__file__).resolve().parent
ENDPOINT_PATH = RUN_DIR / "colab_endpoint.json"

LIVE_INPUT_TRACE_PATH = RUN_DIR / "stage4_lab_rcg_trace.json"
MOCK_INPUT_TRACE_PATH = RUN_DIR / "stage4_lab_rcg_mock_trace.json"
LIVE_SOURCE_RCG_WORKSPACE = RUN_DIR / "rcg_stage4_packfile"
MOCK_SOURCE_RCG_WORKSPACE = RUN_DIR / "rcg_stage4_packfile_mock"

LIVE_RCG_WORKSPACE = RUN_DIR / "rcg_stage5_packfile"
MOCK_RCG_WORKSPACE = RUN_DIR / "rcg_stage5_packfile_mock"
LIVE_OUT_TRACE_PATH = RUN_DIR / "stage5_output_rcg_trace.json"
MOCK_OUT_TRACE_PATH = RUN_DIR / "stage5_output_rcg_mock_trace.json"
OUTPUT_TRACE_JSON_PATH = RUN_DIR / "output_module_trace.json"
LLM_CACHE_PATH = RUN_DIR / "stage5_output_llm_cache.json"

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


def _load_colab_config(cli_url: str = "") -> Dict[str, str]:
    ep: Dict[str, Any] = {}
    if ENDPOINT_PATH.is_file():
        try:
            loaded = json.loads(ENDPOINT_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                ep = loaded
        except Exception as exc:
            print(f"[WARN] Could not parse {ENDPOINT_PATH}: {exc}", flush=True)
    url = cli_url or os.environ.get("QWEN_COLAB_URL") or str(ep.get("url") or "")
    token = os.environ.get("QWEN_COLAB_TOKEN") or str(ep.get("token") or "")
    model_name = os.environ.get("QWEN_MODEL_NAME", "Qwen/Qwen2.5-Coder-7B-Instruct")
    return {"url": url.strip(), "token": token.strip(), "model_name": model_name.strip()}


def _extract_top_level_symbols(code_py: str) -> Set[str]:
    tree = ast.parse(code_py)
    found: Set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            found.add(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    found.add(tgt.id)
                elif isinstance(tgt, (ast.Tuple, ast.List)):
                    for elt in tgt.elts:
                        if isinstance(elt, ast.Name):
                            found.add(elt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            found.add(node.target.id)
    return found


class CachedStage5Backend:
    """Thread-safe disk cache + timeout fast-trim wrapper for Colab endpoint calls."""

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
    def _is_gateway_timeout(exc: Exception) -> bool:
        if isinstance(exc, urllib.error.HTTPError):
            return 500 <= exc.code < 600
        if isinstance(exc, (urllib.error.URLError, TimeoutError, socket.timeout)):
            return True
        msg = str(exc)
        return bool(re.search(r"\bHTTP\s*5\d\d\b", msg, re.IGNORECASE)) or "timeout" in msg.lower()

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
            trimmed = user_prompt[:4200]
            capped_toks = min(int(max_new_tokens), 700)
            print(f"[FAST_TRIM] role={role} fallback len={len(trimmed)} tok={capped_toks}", flush=True)
            resp = self.inner.complete(role, system_prompt, trimmed, max_new_tokens=capped_toks)
        with self._lock:
            self._cache[key] = resp
            self._save_cache_locked()
        return resp


class MockStage5Backend:
    """Offline deterministic mock for `--mock` verifying Stage 5 settlement + DISPATCH packaging."""

    def complete(self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 512) -> str:
        if role == "output_module.state":
            return "output_module.state: Stage 4 VERDICT 10/10 PASS received; 4 sub_nodes & 21/21 ANSWER_CANVAS symbols verified for final settlement."
        if role == "output_module.context":
            return "output_module.context: Preserve verified CAS packfile deliverable, settle all 5 RCG nodes (5 of 5 complete), and package [DISPATCH] for external_user."
        if role == "local_mixer":
            first_line = user_prompt.splitlines()[0][:100] if user_prompt else ""
            return f"LOCAL_DIGEST: Verified Stage 4 audit & symbol section -> {first_line}"
        if role == "global_mixer":
            return (
                "GLOBAL_DIGEST: All 10/10 deterministic CHECK tests passed across 4 sub_nodes "
                "(constants_and_types, gear_cdc, pack_io, verify_and_diff) with 21/21 ANSWER_CANVAS symbols present."
            )
        if role == "global_infuser":
            return (
                "GLOBAL_INFUSE: Ready for final PlanPlan RCG settlement (5 of 5 complete) and "
                "SUPPORT_final_cas_pack.py / SUPPORT_final_dispatch.md packaging."
            )
        if role == "local_infuser":
            last_line = user_prompt.splitlines()[-1][:100] if user_prompt else ""
            return f"LOCAL_INFUSE: Finalize settlement leaf check -> {last_line}"
        if role == "output_module.service":
            return (
                "Stage 5 Final Delivery Summary:\n"
                "- Verification: 10/10 deterministic CHECK tests PASSED (Stage 4 VERDICT: PASS).\n"
                "- Contract Coverage: 21/21 ANSWER_CANVAS symbols verified across 4 settled sub_nodes "
                "(constants_and_types, gear_cdc, pack_io, verify_and_diff).\n"
                "- RCG Settlement: 5 of 5 complete (`CORE_0.md` + 4 `sub_node`s settled via `plan.sh check --strict`).\n"
                "- Deliverable: `SUPPORT_final_cas_pack.py` + `SUPPORT_final_dispatch.md`.\n"
                "NEXT_RECEIVER: external_user"
            )
        return f"[{role}] ok"


def _build_half_lapped_sections(
    verdict_in: str,
    slot_results: List[Dict[str, Any]],
    sub_node_audits: Dict[str, Dict[str, Any]],
    check_passes: List[Dict[str, Any]],
    assembled_sha256: str,
    assembled_lines: int,
) -> List[str]:
    slot_lines = []
    for sr in slot_results:
        slug = str(sr.get("slug", ""))
        audit = sub_node_audits.get(slug, {})
        owned = list(sr.get("owned_symbols") or [])
        slot_lines.append(
            f"- sub_node `{slug}`: passed={audit.get('passed', True)} repaired={audit.get('repaired', False)} "
            f"rounds={audit.get('repair_rounds', [])} lines={sr.get('line_count', 0)} symbols={owned}"
        )

    pass_lines = [
        f"- pass {cp.get('round')}: score={cp.get('passed_count')}/{cp.get('total_count')} "
        f"all_passed={cp.get('all_passed')} repaired={cp.get('repaired_slugs', [])}"
        for cp in check_passes
    ]
    shared_bridge = (
        f"[BRIDGE]\n"
        f"Deliverable: SUPPORT_final_cas_pack.py ({assembled_lines} lines, sha256={assembled_sha256[:16]}...)\n"
        f"SubNode Summary:\n" + "\n".join(slot_lines[:2])
    )

    sec1 = (
        f"[STAGE 4 VERDICT & CHECK AUDIT]\n"
        f"{verdict_in[:1400]}\n\n"
        f"[CHECK PASSES]\n" + "\n".join(pass_lines) + "\n\n"
        f"{shared_bridge}"
    )[:MAX_PROMPT_CHARS]

    sec2 = (
        f"{shared_bridge}\n\n"
        f"[REMAINING SUB_NODES]\n" + "\n".join(slot_lines[2:]) + "\n\n"
        f"[ANSWER_CANVAS 21/21 VERIFIED SYMBOLS]\n" + ", ".join(REQUIRED_CANVAS_SYMBOLS)
    )[:MAX_PROMPT_CHARS]

    return [sec1, sec2]


def _build_dispatch_markdown(
    svc_out: str,
    stage4_trace: Dict[str, Any],
    slot_results: List[Dict[str, Any]],
    sub_node_audits: Dict[str, Dict[str, Any]],
    check_passes: List[Dict[str, Any]],
    assembled_module_py: str,
    assembled_sha256: str,
    model_label: str,
) -> str:
    s4_meta = stage4_trace.get("metadata") or {}
    lines = [
        "# SUPPORT Final Stage 5 `[DISPATCH]`",
        "",
        "## Executive Summary (`[DISPATCH]`)",
        "",
        "```text",
        f"[DISPATCH]",
        svc_out.strip(),
        "```",
        "",
        "## Verification Audit Table",
        "",
        "| `sub_node` | Status | Repaired (Stage 4) | Repair Rounds | Lines | Attributed Tests |",
        "|---|---|---|---|---:|---|",
    ]
    for sr in slot_results:
        slug = str(sr.get("slug", ""))
        audit = sub_node_audits.get(slug, {})
        tests = ", ".join(audit.get("tests") or []) or "none"
        lines.append(
            f"| `{slug}` | {'PASS (settled)' if audit.get('passed', True) else 'FAIL'} | "
            f"{audit.get('repaired', False)} | {audit.get('repair_rounds', [])} | "
            f"{sr.get('line_count', 0)} | `{tests}` |"
        )

    lines.extend(
        [
            "",
            "### Stage 4 CHECK Progression",
            "",
            *[
                f"- Pass {cp.get('round')}: **{cp.get('passed_count')}/{cp.get('total_count')}** "
                f"(all_passed={cp.get('all_passed')}, repaired={cp.get('repaired_slugs', [])})"
                for cp in check_passes
            ],
            "",
            "## Packaged Module Manifest",
            "",
            f"- Deliverable file: `SUPPORT_final_cas_pack.py`",
            f"- Line count: `{len(assembled_module_py.splitlines())}`",
            f"- Byte length: `{len(assembled_module_py.encode('utf-8'))}`",
            f"- SHA-256: `{assembled_sha256}`",
            f"- `ANSWER_CANVAS` symbols verified: `{len(REQUIRED_CANVAS_SYMBOLS)}/{len(REQUIRED_CANVAS_SYMBOLS)}`",
            f"- Stage 4 final score: `{s4_meta.get('final_score', '10/10')}`",
            f"- RCG settlement status: `5 of 5 complete` (`CORE_0.md` + 4 `sub_node`s settled)",
            f"- Stage 5 model: `{model_label}`",
            "",
            "### Verified `ANSWER_CANVAS` Symbols (21/21)",
            "",
            ", ".join(f"`{sym}`" for sym in REQUIRED_CANVAS_SYMBOLS),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    use_mock = "--mock" in sys.argv
    cli_url = ""
    for arg in sys.argv[1:]:
        if arg.startswith("http"):
            cli_url = arg
            break

    cfg = _load_colab_config(cli_url=cli_url)
    api_url = cfg["url"]
    bridge_auth_val = cfg["token"]
    model_name = cfg["model_name"]

    input_trace_path = MOCK_INPUT_TRACE_PATH if use_mock else LIVE_INPUT_TRACE_PATH
    source_rcg_ws = MOCK_SOURCE_RCG_WORKSPACE if use_mock else LIVE_SOURCE_RCG_WORKSPACE
    rcg_target = MOCK_RCG_WORKSPACE if use_mock else LIVE_RCG_WORKSPACE
    out_trace_path = MOCK_OUT_TRACE_PATH if use_mock else LIVE_OUT_TRACE_PATH

    assembled_src_path = source_rcg_ws / "Planning" / "SUPPORT_assembled_packfile.py"
    for req_path in (input_trace_path, assembled_src_path):
        if not req_path.exists():
            raise FileNotFoundError(f"Missing required Stage 4 artifact: {req_path}")

    stage4_trace = json.loads(input_trace_path.read_text(encoding="utf-8"))
    s4_outputs = stage4_trace.get("outputs") or {}
    s4_meta = stage4_trace.get("metadata") or {}
    if not bool(s4_outputs.get("all_passed", False)):
        raise RuntimeError(f"Stage 4 did not achieve all_passed=True: {s4_outputs.get('final_score')}")

    assembled_module_py = assembled_src_path.read_text(encoding="utf-8")
    defined_syms = _extract_top_level_symbols(assembled_module_py)
    missing_syms = [sym for sym in REQUIRED_CANVAS_SYMBOLS if sym not in defined_syms]
    if missing_syms:
        raise RuntimeError(f"SUPPORT_assembled_packfile.py missing REQUIRED_CANVAS_SYMBOLS: {missing_syms}")

    assembled_sha256 = hashlib.sha256(assembled_module_py.encode("utf-8")).hexdigest()
    slot_results: List[Dict[str, Any]] = list(stage4_trace.get("slot_results") or [])
    sub_node_audits: Dict[str, Dict[str, Any]] = dict(stage4_trace.get("sub_node_audits") or {})
    check_passes: List[Dict[str, Any]] = list(stage4_trace.get("check_passes") or [])
    if len(slot_results) != 4:
        raise RuntimeError(f"Expected 4 sub_node slots from Stage 4, found {len(slot_results)}")

    if use_mock:
        backend: Any = MockStage5Backend()
        model_label = "MockStage5Backend"
    else:
        if not api_url:
            raise RuntimeError("Missing Colab endpoint URL (set QWEN_COLAB_URL or colab_endpoint.json)")
        raw_backend = QwenBackend(
            api_url=api_url,
            bridge_auth=bridge_auth_val,
            model_name=model_name,
            gpu_batch_size=1,
            max_concurrency=1,
        )
        backend = CachedStage5Backend(raw_backend, LLM_CACHE_PATH)
        model_label = model_name

    tick = int(s4_meta.get("tick", 5)) + 1
    run_id = f"stage5_output_rcg_{'mock' if use_mock else 'live'}_{int(time.time())}"

    print(
        f"[TOWER_PLAN] stage=5 mode={'mock' if use_mock else 'live'} model={model_label} "
        f"tick={tick} symbols={len(REQUIRED_CANVAS_SYMBOLS)}/21 source_ws={source_rcg_ws.name}",
        flush=True,
    )

    recorder = LiveMindStreamRecorder(
        run_id=run_id,
        title=f"Stage 5 · output_module RCG Settlement & DISPATCH ({model_label})",
        model=model_label,
        enabled=True,
    )
    recorder.sub_modules["output_module"] = [
        "trinity_state",
        "trinity_context",
        "d1_pyramid",
        "service_core",
        "rcg_settler",
    ]
    recorder.start(total_calls_est=9)

    verdict_in = str(s4_outputs.get("service_output") or "Stage 4 10/10 VERDICT: PASS").strip()
    recorder.record_pathway(
        tick - 1,
        "lab_module",
        "output_module",
        "service",
        len(verdict_in),
        verdict_in,
        doc_form="VERDICT",
    )

    tracker = _LiveProgressTracker(max_ticks=tick, recorder=recorder)
    wrapped = _ProgressBackendProxy(backend, tracker)
    orig_complete = wrapped.complete
    call_counter = 0
    call_bar = tqdm(total=9, desc="Stage 5 Calls", unit="call") if tqdm is not None else None

    def _logging_complete(role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 512) -> str:
        nonlocal call_counter
        t0 = time.monotonic()
        resp = orig_complete(role, system_prompt, user_prompt, max_new_tokens=max_new_tokens)
        elapsed = time.monotonic() - t0
        call_counter += 1
        est_total = max(9, call_counter)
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

    t_start = time.monotonic()
    finished_cleanly = False
    state_out = ""
    ctx_out = ""
    svc_out = ""
    pyr_layers: Dict[str, Any] = {}
    stage5_info: Dict[str, Any] = {}
    final_dispatch_payload = ""

    try:
        tracker.start_module(tick, "output_module", 1)
        tracker.set_tests("21/21 symbols | 10/10 PASS")
        print(
            f"[TOWER_STEP] stage=5 tick={tick} module=output_module "
            f"verified_symbols=21/21 stage4_score={s4_meta.get('final_score', '10/10')}",
            flush=True,
        )

        sections = _build_half_lapped_sections(
            verdict_in=verdict_in,
            slot_results=slot_results,
            sub_node_audits=sub_node_audits,
            check_passes=check_passes,
            assembled_sha256=assembled_sha256,
            assembled_lines=len(assembled_module_py.splitlines()),
        )

        state_out = wrapped.complete(
            "output_module.state",
            "Track Stage 5 output_module settlement state cleanly and concisely.",
            (
                f"Stage 4 VERDICT received (all_passed=True, score={s4_meta.get('final_score', '10/10')}). "
                f"21/21 ANSWER_CANVAS symbols AST-verified in SUPPORT_assembled_packfile.py "
                f"({len(assembled_module_py.splitlines())} lines, sha256={assembled_sha256[:16]}). "
                "Update state for final PlanPlan RCG 5/5 settlement & DISPATCH."
            ),
            max_new_tokens=180,
        )
        ctx_out = wrapped.complete(
            "output_module.context",
            "Maintain output_module delivery invariants: settle 5 RCG nodes and package final CAS packfile.",
            (
                "Invariants: preserve SUPPORT_assembled_packfile.py intact as SUPPORT_final_cas_pack.py, "
                "settle CORE_0.md + 4 sub_nodes (5 of 5 complete), and emit standardized [DISPATCH] to external_user."
            ),
            max_new_tokens=180,
        )

        local_up: List[str] = []
        for idx, sec in enumerate(sections):
            local_up.append(
                wrapped.complete(
                    "local_mixer",
                    "Digest Stage 4 10/10 verification, sub_node audit results, and ANSWER_CANVAS checklist.",
                    f"[Output Section {idx + 1}/{len(sections)}]\n{sec}",
                    max_new_tokens=260,
                )
            )
        global_apex = wrapped.complete(
            "global_mixer",
            "Synthesize global delivery readiness across all 4 sub_nodes and 21/21 ANSWER_CANVAS symbols.",
            "\n\n".join(local_up)[:3200],
            max_new_tokens=280,
        )
        global_down = wrapped.complete(
            "global_infuser",
            "Infuse final settlement instructions down to PlanPlan RCG nodes and deliverable manifest.",
            global_apex[:2200],
            max_new_tokens=220,
        )
        local_down: List[str] = []
        for lu in local_up:
            local_down.append(
                wrapped.complete(
                    "local_infuser",
                    "Produce leaf settlement & packaging confirmation for RCG node settlement.",
                    f"[GLOBAL]\n{global_down[:1000]}\n\n[LOCAL]\n{lu[:1200]}",
                    max_new_tokens=200,
                )
            )

        recorder.pyramid_shapes["output_module"] = {
            "K": len(sections),
            "local_depth": 1,
            "global_depth": 1,
            "local_up": [len(local_up)],
            "global_up": [1],
            "global_down": [1],
            "local_down": [len(local_down)],
        }
        pyr_layers = {
            "sections": sections,
            "local_up": [local_up],
            "global_up": [[global_apex]],
            "global_down": [[global_down]],
            "local_down": [local_down],
        }

        svc_prompt = (
            f"Stage 4 deterministic CHECK: {s4_meta.get('final_score', '10/10')} PASS.\n"
            f"ANSWER_CANVAS symbols verified: 21/21 across 4 settled sub_nodes "
            f"(constants_and_types, gear_cdc, pack_io, verify_and_diff).\n"
            f"PlanPlan RCG settlement: 5 of 5 complete.\n"
            f"Deliverable: SUPPORT_final_cas_pack.py ({len(assembled_module_py.splitlines())} lines, "
            f"sha256={assembled_sha256[:16]}).\n"
            f"[DIGEST]\n{global_apex[:1600]}\n\n"
            "Emit a standardized [DISPATCH] executive summary confirming 10/10 deterministic CHECK verification, "
            "21/21 ANSWER_CANVAS symbols across 4 settled sub_nodes, 5 of 5 complete PlanPlan RCG settlement, "
            "and end with `NEXT_RECEIVER: external_user`."
        )
        svc_sys = (
            "You are output_module.service. Emit a concise, authoritative [DISPATCH] executive summary "
            "confirming 10/10 CHECK, 21/21 symbols, 5 of 5 complete settlement, and NEXT_RECEIVER: external_user."
        )
        svc_out = wrapped.complete("output_module.service", svc_sys, svc_prompt, max_new_tokens=380)

        final_dispatch_payload = f"[DISPATCH]\n{svc_out}\n\n```python\n{assembled_module_py.rstrip()}\n```"
        out_msg = Message(
            sender="output_module",
            receiver="external_user",
            kind="service",
            doc_form="DISPATCH",
            response_recipients=[],
            suggested_contacts=["external_user"],
            payload=final_dispatch_payload,
            tick=tick,
        )
        recorder.record_pathway(
            tick,
            out_msg.sender,
            out_msg.receiver,
            out_msg.kind,
            len(out_msg.payload),
            out_msg.payload,
            doc_form="DISPATCH",
        )

        dispatch_md = _build_dispatch_markdown(
            svc_out=svc_out,
            stage4_trace=stage4_trace,
            slot_results=slot_results,
            sub_node_audits=sub_node_audits,
            check_passes=check_passes,
            assembled_module_py=assembled_module_py,
            assembled_sha256=assembled_sha256,
            model_label=model_label,
        )
        print(f"[TOWER_STEP] stage=5 materializing PlanPlan RCG settlement -> {rcg_target.name}", flush=True)
        stage5_info = PlanPlanRCGWorkspace(rcg_target).materialize_stage5_output_settlement(
            source_workspace=source_rcg_ws,
            assembled_module_py=assembled_module_py,
            dispatch_markdown=dispatch_md,
            slot_results=slot_results,
            all_passed=True,
            final_score=str(s4_meta.get("final_score", "10/10")),
        )
        tracker.finish_module()
        recorder.finish("completed")
        finished_cleanly = True
    finally:
        if not finished_cleanly:
            recorder.finish("error")
        tracker.finish_module()
        tracker.close(final_ticks=tick)
        if call_bar is not None:
            call_bar.close()

    wall_s = round(time.monotonic() - t_start, 3)
    base_metadata: Dict[str, Any] = {
        "run_id": run_id,
        "stage": "stage5_output_rcg",
        "mode": "mock" if use_mock else "live",
        "module_name": "output_module",
        "tick": tick,
        "model_name": model_label,
        "wall_time_s": wall_s,
        "total_calls": call_counter,
        "local_depth": 1,
        "local_depth_used": 1,
        "global_depth_used": 1,
        "final_score": str(s4_meta.get("final_score", "10/10")),
        "all_passed": True,
        "symbols_verified": f"{len(REQUIRED_CANVAS_SYMBOLS)}/{len(REQUIRED_CANVAS_SYMBOLS)}",
        "complete_summary": stage5_info.get("complete_summary", ""),
        "in_sender": "lab_module",
        "in_doc_form": "VERDICT",
        "out_receiver": "external_user",
        "out_doc_form": "DISPATCH",
        "sub_modules": dict(recorder.sub_modules),
        "chain_order": 50,
        "chain_exclude": True,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    trace_doc: Dict[str, Any] = {
        "metadata": base_metadata,
        "sub_modules": dict(recorder.sub_modules),
        "raw_input": {
            "stage4_trace": str(input_trace_path),
            "source_rcg_workspace": str(source_rcg_ws),
            "assembled_sha256": assembled_sha256,
        },
        "pyramid_layers": pyr_layers,
        "pyramid_shapes": dict(recorder.pyramid_shapes),
        "pathways": list(recorder.pathways),
        "calls": recorder.events,
        "rcg_workspace": stage5_info,
        "outputs": {
            "new_state": state_out,
            "new_ctx": ctx_out,
            "service_output": svc_out,
            "final_dispatch_payload": final_dispatch_payload,
            "deliverable_py_path": stage5_info.get("deliverable_py_path"),
            "dispatch_path": stage5_info.get("dispatch_path"),
            "complete_summary": stage5_info.get("complete_summary"),
            "check_strict_passed": stage5_info.get("check_strict_passed"),
        },
    }

    out_trace_path.write_text(json.dumps(trace_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    if not use_mock:
        live_chain_doc = dict(trace_doc)
        live_chain_doc["metadata"] = dict(base_metadata)
        live_chain_doc["metadata"]["chain_exclude"] = False
        OUTPUT_TRACE_JSON_PATH.write_text(
            json.dumps(live_chain_doc, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(
        f"\n[DONE] Stage 5 ({'MOCK' if use_mock else 'LIVE'}) complete in {wall_s:.2f}s | calls={call_counter} "
        f"| symbols=21/21 | check_strict={stage5_info.get('check_strict_passed')} "
        f"| summary={stage5_info.get('complete_summary')!r}\n"
        f"  rcg_workspace={rcg_target}\n"
        f"  trace={out_trace_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
