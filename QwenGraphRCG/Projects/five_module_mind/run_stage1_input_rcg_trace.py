#!/usr/bin/env python3
"""Stage 1 Live Runner: `input_module` Tick 1 with 50% half-lapped overlap + PlanPlan RCG Root Seeding.

Runs `input_module` (`section_size=1850`, `local_depth=2`, `overlap_ratio=0.5`) on
`SUPPORT_multi_density_spec.md` against `Qwen/Qwen2.5-Coder-7B-Instruct` via the Colab tunnel,
deterministically seeds `state/five_module_mind_runs/rcg_stage1_packfile/Planning/` via
`PlanPlanRCGWorkspace`, verifies `plan.sh check --strict` (`0 errors, 0 warnings`), appends
`=== RCG_WORKSPACE ===` to the outbound `[INTSUM]` message for `logistics_module`, streams
live telemetry to `mind_flow_live.json`, and saves `stage1_input_rcg_trace.json` +
`input_module_trace.json` (backing up any prior `input_module_trace.json` to
`input_module_trace_pre_stage1.json`).
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

RUN_DIR = Path("./state/five_module_mind_runs")
CONTRACT_PATH = RUN_DIR / "SUPPORT_multi_density_spec.md"
TRACE_JSON_PATH = RUN_DIR / "stage1_input_rcg_trace.json"
LEGACY_TRACE_JSON_PATH = RUN_DIR / "input_module_trace.json"
BACKUP_TRACE_JSON_PATH = RUN_DIR / "input_module_trace_pre_stage1.json"
RCG_WORKSPACE_ROOT = RUN_DIR / "rcg_stage1_packfile"

TUNNEL_URL = "https://example-colab-tunnel.trycloudflare.com"
TUNNEL_BRIDGE_AUTH = "<REDACTED_COLAB_BRIDGE_AUTH>"
MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"

SECTION_SIZE = 1850
LOCAL_DEPTH = 2
OVERLAP_RATIO = 0.5
MIXER_MAX_TOKENS = 640
LOCAL_INFUSER_MAX_TOKENS = 1280
GLOBAL_INFUSER_MAX_TOKENS = 640
SERVICE_LEAF_BUDGET = 6800
SVC_MAX_TOKENS = 900

REQUIRED_CANVAS_SYMBOLS = [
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


def _line_count(text: str) -> int:
    return len(text.splitlines()) if text else 0


class Stage1TracingBackend:
    """Wraps QwenBackend to record verbatim prompts, responses, timings, and dual tqdm bars."""

    def __init__(
        self,
        inner: fmm.QwenBackend,
        call_bar: Any,
        total_est: int,
        recorder: Optional[fmm.LiveMindStreamRecorder] = None,
        module_name: str = "input_module",
        tick: int = 1,
    ) -> None:
        self.inner = inner
        self.call_bar = call_bar
        self.total_est = total_est
        self.recorder = recorder
        self.module_name = module_name
        self.tick = tick
        self.records: List[Dict[str, Any]] = []
        self._pending_meta: List[Dict[str, Any]] = []

    def set_pending_meta(self, meta_list: List[Dict[str, Any]]) -> None:
        self._pending_meta = list(meta_list)

    def _next_meta(self, role: str) -> Dict[str, Any]:
        if self._pending_meta:
            return self._pending_meta.pop(0)
        return {
            "phase": role.split(".")[-1] if "." in role else role,
            "level": role,
            "index": None,
            "node_label": role,
        }

    @staticmethod
    def _norm_node(meta: Dict[str, Any]) -> Tuple[str, int, Any]:
        phase = str(meta.get("phase") or "")
        lvl_raw = str(meta.get("level") or "")
        idx = meta.get("index")
        m_lvl = fmm.re.search(r"(\d+)", lvl_raw)
        lvl_num = int(m_lvl.group(1)) if m_lvl else 0
        if phase in ("state", "context", "service"):
            return phase, 0, idx
        if phase == "local_up":
            return f"{lvl_raw}[{idx}]", lvl_num, idx
        if phase == "global_up":
            lbl = str(meta.get("node_label") or "")
            node = "Apex" if "Apex" in lbl else f"{lvl_raw}[{idx}]"
            return node, lvl_num, idx
        if phase in ("global_down", "local_down"):
            return f"{lvl_raw}_down[{idx}]", lvl_num, idx
        return str(meta.get("node_label") or phase), lvl_num, idx

    def complete(self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 512) -> str:
        meta = self._next_meta(role)
        node_name, lvl_num, idx = self._norm_node(meta)
        if self.call_bar is not None:
            self.call_bar.set_description(f"LLM Calls | {meta.get('node_label', role)}")
        if self.recorder is not None:
            self.recorder.set_active(
                self.tick,
                self.module_name,
                phase=str(meta.get("phase") or ""),
                node=node_name,
                total_calls_est=self.total_est,
            )
        t0 = time.monotonic()
        raw = self.inner.complete(role, system_prompt, user_prompt, max_new_tokens=max_new_tokens)
        elapsed = time.monotonic() - t0
        call_idx = len(self.records) + 1
        rec = {
            "call_index": call_idx,
            "phase": meta["phase"],
            "role": role,
            "level": meta["level"],
            "index": meta["index"],
            "node_label": meta["node_label"],
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "max_new_tokens": int(max_new_tokens),
            "raw_response": raw,
            "parsed_outputs": None,
            "elapsed_s": round(elapsed, 3),
            "prompt_chars": len(system_prompt) + len(user_prompt),
            "prompt_lines": _line_count(system_prompt) + _line_count(user_prompt),
            "response_chars": len(raw),
            "response_lines": _line_count(raw),
        }
        self.records.append(rec)
        if self.recorder is not None:
            self.recorder.record_call(
                tick=self.tick,
                module=self.module_name,
                phase=str(meta.get("phase") or ""),
                node=node_name,
                level=lvl_num,
                index=idx,
                elapsed_s=elapsed,
                in_chars=len(system_prompt) + len(user_prompt),
                out_chars=len(raw),
                preview=raw,
            )
        if self.call_bar is not None:
            if call_idx > self.call_bar.total:
                self.call_bar.total = call_idx
            self.call_bar.update(1)
            self.call_bar.set_postfix_str(f"last={elapsed:.1f}s ({len(raw)}c)")
        print(
            f"[STAGE1_CALL {call_idx}/{max(self.total_est, call_idx)}] "
            f"{meta['phase']} | {meta['node_label']} | {elapsed:.2f}s | out={len(raw)} chars",
            flush=True,
        )
        return raw

    def complete_batch(self, items: List[Tuple[str, str, str, int]]) -> List[str]:
        if not items:
            return []
        metas = [self._next_meta(role) for role, _, _, _ in items]
        if self.call_bar is not None:
            self.call_bar.set_description(f"LLM Batch ({len(items)}) | {metas[0].get('node_label', items[0][0])}")
        if self.recorder is not None:
            first_node, _, _ = self._norm_node(metas[0])
            self.recorder.set_active(
                self.tick,
                self.module_name,
                phase=str(metas[0].get("phase") or ""),
                node=first_node,
                total_calls_est=self.total_est,
            )
        t0 = time.monotonic()
        max_tok_in_batch = max(it[3] for it in items)
        sub_sz = 2 if max_tok_in_batch >= 1000 else 4
        raws: List[str] = []
        for s_idx in range(0, len(items), sub_sz):
            sub_items = items[s_idx : s_idx + sub_sz]
            sub_metas = metas[s_idx : s_idx + sub_sz]
            st0 = time.monotonic()
            sub_raws = self.inner.complete_batch(sub_items)
            sub_elapsed = time.monotonic() - st0
            per_item_elapsed = round(sub_elapsed / len(sub_items), 3)
            raws.extend(sub_raws)
            for (role, system_prompt, user_prompt, max_new_tokens), raw, meta in zip(sub_items, sub_raws, sub_metas):
                call_idx = len(self.records) + 1
                rec = {
                    "call_index": call_idx,
                    "phase": meta["phase"],
                    "role": role,
                    "level": meta["level"],
                    "index": meta["index"],
                    "node_label": meta["node_label"],
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "max_new_tokens": int(max_new_tokens),
                    "raw_response": raw,
                    "parsed_outputs": None,
                    "elapsed_s": per_item_elapsed,
                    "batch_elapsed_s": round(sub_elapsed, 3),
                    "batch_size": len(sub_items),
                    "prompt_chars": len(system_prompt) + len(user_prompt),
                    "prompt_lines": _line_count(system_prompt) + _line_count(user_prompt),
                    "response_chars": len(raw),
                    "response_lines": _line_count(raw),
                }
                self.records.append(rec)
                if self.recorder is not None:
                    node_name, lvl_num, idx = self._norm_node(meta)
                    self.recorder.record_call(
                        tick=self.tick,
                        module=self.module_name,
                        phase=str(meta.get("phase") or ""),
                        node=node_name,
                        level=lvl_num,
                        index=idx,
                        elapsed_s=per_item_elapsed,
                        in_chars=len(system_prompt) + len(user_prompt),
                        out_chars=len(raw),
                        preview=raw,
                    )
                if self.call_bar is not None:
                    if call_idx > self.call_bar.total:
                        self.call_bar.total = call_idx
                    self.call_bar.update(1)
                    self.call_bar.set_postfix_str(f"sub={sub_elapsed:.1f}s/{len(sub_items)} ({len(raw)}c)")
                print(
                    f"[STAGE1_CALL {call_idx}/{max(self.total_est, call_idx)}] "
                    f"{meta['phase']} | {meta['node_label']} | {per_item_elapsed:.2f}s (sub-batch {sub_elapsed:.2f}s/{len(sub_items)}) | out={len(raw)} chars",
                    flush=True,
                )
        return raws


class Stage1TracedPyramid(fmm.Pyramid):
    """Paradigm 1B Section Pyramid with 50% half-lapped overlap and layer metadata."""

    @staticmethod
    def _local_mixer_item(
        left: str, right: str, level: int, index: int, module_identity: str = ""
    ) -> Tuple[str, str, str, int]:
        return fmm.Pyramid._local_mixer_item(
            left, right, level, index, max_tokens=MIXER_MAX_TOKENS, module_identity=module_identity
        )

    @staticmethod
    def _global_mixer_item(
        left: str, right: str, level: int, index: int, module_identity: str = ""
    ) -> Tuple[str, str, str, int]:
        return fmm.Pyramid._global_mixer_item(
            left, right, level, index, max_tokens=MIXER_MAX_TOKENS, module_identity=module_identity
        )

    @staticmethod
    def _global_infuser_item(
        super_directive: str,
        branch_up: str,
        level: int,
        index: int,
        co_node_up: Optional[str] = None,
        module_identity: str = "",
    ) -> Tuple[str, str, str, int]:
        return fmm.Pyramid._global_infuser_item(
            super_directive,
            branch_up,
            level,
            index,
            sibling_up=co_node_up,
            max_tokens=GLOBAL_INFUSER_MAX_TOKENS,
            module_identity=module_identity,
        )

    @staticmethod
    def _local_infuser_item(
        left_above: Optional[str],
        right_above: Optional[str],
        self_up: str,
        level: int,
        index: int,
        module_identity: str = "",
    ) -> Tuple[str, str, str, int]:
        return fmm.Pyramid._local_infuser_item(
            left_above,
            right_above,
            self_up,
            level,
            index,
            max_tokens=LOCAL_INFUSER_MAX_TOKENS,
            module_identity=module_identity,
        )

    def forward_traced(
        self,
        text: str,
        backend: Stage1TracingBackend,
        task_directive: str = "",
        stage_bar: Any = None,
    ) -> Tuple[fmm.PyramidResult, Dict[str, Any]]:
        sections = fmm.slice_sections(text, self.section_size, overlap_ratio=self.overlap_ratio)
        k = len(sections)
        counts = {"local_up": 0, "global_up": 0, "global_down": 0, "local_down": 0}
        local_calls_per_layer: List[int] = []
        batched_steps = 0

        d = min(self.local_depth, max(0, k - 1))
        local_up: List[List[str]] = [list(sections)]
        if stage_bar is not None:
            stage_bar.set_description("Stage 3/8 | Pyramid Way Up (Local)")
        print("[STAGE1_STEP 3/8] Pyramid Way Up (Local)", flush=True)
        for lvl in range(1, d + 1):
            prev = local_up[lvl - 1]
            items = [
                self._local_mixer_item(prev[idx], prev[idx + 1], lvl, idx, module_identity=self.module_identity)
                for idx in range(len(prev) - 1)
            ]
            backend.set_pending_meta(
                [
                    {
                        "phase": "local_up",
                        "level": f"L{lvl}",
                        "index": idx,
                        "node_label": f"Local Mix L{lvl} #{idx} (L{lvl-1}[{idx}]+L{lvl-1}[{idx+1}])",
                    }
                    for idx in range(len(prev) - 1)
                ]
            )
            nxt = [r.strip() for r in backend.complete_batch(items)]
            counts["local_up"] += len(items)
            batched_steps += 1
            local_up.append(nxt)
        if stage_bar is not None:
            stage_bar.update(1)

        if stage_bar is not None:
            stage_bar.set_description("Stage 4/8 | Pyramid Way Up (Global -> Apex)")
        print("[STAGE1_STEP 4/8] Pyramid Way Up (Global -> Apex)", flush=True)
        global_up: List[List[str]] = [list(local_up[d])]
        global_up_promotions: List[Optional[int]] = [None]
        g_lvl = 0
        while len(global_up[-1]) > 1:
            g_lvl += 1
            cur = global_up[-1]
            n = len(cur)
            items = [
                self._global_mixer_item(cur[2 * idx], cur[2 * idx + 1], g_lvl, idx, module_identity=self.module_identity)
                for idx in range(n // 2)
            ]
            backend.set_pending_meta(
                [
                    {
                        "phase": "global_up",
                        "level": f"G{g_lvl}",
                        "index": idx,
                        "node_label": (
                            f"Global Mix G{g_lvl} #{idx} -> Apex"
                            if (n // 2 == 1 and n % 2 == 0)
                            else f"Global Mix G{g_lvl} #{idx} (G{g_lvl-1}[{2*idx}]+G{g_lvl-1}[{2*idx+1}])"
                        ),
                    }
                    for idx in range(n // 2)
                ]
            )
            nxt = [r.strip() for r in backend.complete_batch(items)]
            counts["global_up"] += len(items)
            batched_steps += 1
            promoted_idx = None
            if n % 2 == 1:
                nxt.append(cur[-1])
                promoted_idx = len(nxt) - 1
            global_up.append(nxt)
            global_up_promotions.append(promoted_idx)
        if stage_bar is not None:
            stage_bar.update(1)

        g = len(global_up) - 1
        apex = global_up[g][0]
        overview_parts = [f"APEX: {apex}"]
        if g >= 1 and len(global_up[g - 1]) > 1:
            overview_parts.append("TOP_BRANCHES: " + " | ".join(global_up[g - 1]))
        overview = "\n".join(overview_parts)

        if stage_bar is not None:
            stage_bar.set_description("Stage 5/8 | Pyramid Way Down (Global Infuse 1->1)")
        print("[STAGE1_STEP 5/8] Pyramid Way Down (Global Infuse 1->1)", flush=True)
        global_down: List[List[str]] = [[] for _ in range(g + 1)]
        top_seed = f"{task_directive}\n{apex}".strip() if task_directive else apex
        global_down[g] = [top_seed]
        for lvl in range(g, 0, -1):
            above = global_down[lvl]
            below_up = global_up[lvl - 1]
            n = len(below_up)
            items = []
            meta = []
            for sub_idx in range(n):
                super_node = above[sub_idx // 2]
                co_node = (
                    below_up[sub_idx + 1]
                    if (sub_idx % 2 == 0 and sub_idx + 1 < n)
                    else (below_up[sub_idx - 1] if sub_idx % 2 == 1 else None)
                )
                items.append(
                    self._global_infuser_item(
                        super_node,
                        below_up[sub_idx],
                        lvl - 1,
                        sub_idx,
                        co_node_up=co_node,
                        module_identity=self.module_identity,
                    )
                )
                meta.append(
                    {
                        "phase": "global_down",
                        "level": f"G{lvl-1}",
                        "index": sub_idx,
                        "node_label": f"Global Infuse 1->1 G{lvl}->{lvl-1} #{sub_idx} (G{lvl}[{sub_idx//2}] + G{lvl-1}[{sub_idx}])",
                    }
                )
            backend.set_pending_meta(meta)
            below_down = [self._clean_local_infuser_output(r) for r in backend.complete_batch(items)]
            counts["global_down"] += len(items)
            batched_steps += 1
            global_down[lvl - 1] = below_down
        if stage_bar is not None:
            stage_bar.update(1)

        if stage_bar is not None:
            stage_bar.set_description("Stage 6/8 | Pyramid Way Down (Local Infuse 2->1)")
        print("[STAGE1_STEP 6/8] Pyramid Way Down (Local Infuse 2->1)", flush=True)
        local_down: List[List[str]] = [[] for _ in range(d + 1)]
        local_down[d] = list(global_down[0])
        for lvl in range(d, 0, -1):
            above = local_down[lvl]
            below_up = local_up[lvl - 1]
            m = len(above)
            assert len(below_up) == m + 1
            items = []
            meta = []
            for idx in range(m + 1):
                if idx == 0:
                    l_abv, r_abv = above[0], None
                    cover_desc = f"L{lvl}[0]"
                elif idx == m:
                    l_abv, r_abv = None, above[m - 1]
                    cover_desc = f"L{lvl}[{m-1}]"
                else:
                    l_abv, r_abv = above[idx - 1], above[idx]
                    cover_desc = f"L{lvl}[{idx-1},{idx}]"
                items.append(
                    self._local_infuser_item(
                        l_abv, r_abv, below_up[idx], lvl - 1, idx, module_identity=self.module_identity
                    )
                )
                meta.append(
                    {
                        "phase": "local_down",
                        "level": f"L{lvl-1}",
                        "index": idx,
                        "node_label": f"Local Infuse 2->1 L{lvl-1} #{idx} ({cover_desc} + L{lvl-1}[{idx}])",
                    }
                )
            backend.set_pending_meta(meta)
            below_down = [self._clean_local_infuser_output(r) for r in backend.complete_batch(items)]
            counts["local_down"] += len(items)
            batched_steps += 1
            local_down[lvl - 1] = below_down
            local_calls_per_layer.append(len(items))
        if stage_bar is not None:
            stage_bar.update(1)

        pyr_res = fmm.PyramidResult(
            sections=sections,
            local_depth_used=d,
            global_depth_used=g,
            local_up=local_up,
            global_up=global_up,
            global_down=global_down,
            local_down=local_down,
            apex=apex,
            overview=overview,
            call_counts=counts,
            local_infusion_calls_per_layer=local_calls_per_layer,
            batched_steps=batched_steps,
            overlap_ratio=self.overlap_ratio,
        )
        return pyr_res, {
            "top_seed": top_seed,
            "global_up_promotions": global_up_promotions,
        }


def _pack_nodes(layers: List[List[str]], prefix: str, promotions: Optional[List[Optional[int]]] = None) -> List[List[Dict[str, Any]]]:
    packed: List[List[Dict[str, Any]]] = []
    for lvl, nodes in enumerate(layers):
        promo = promotions[lvl] if promotions and lvl < len(promotions) else None
        row = []
        for idx, text in enumerate(nodes):
            row.append(
                {
                    "layer": f"{prefix}{lvl}",
                    "index": idx,
                    "chars": len(text),
                    "lines": _line_count(text),
                    "promoted_odd": (promo == idx),
                    "text": text,
                }
            )
        packed.append(row)
    return packed


def _estimate_pyramid_calls(k: int, local_depth: int) -> int:
    d_est = min(local_depth, max(0, k - 1))
    lu_c = sum(k - lvl for lvl in range(1, d_est + 1))
    g_n = max(1, k - d_est)
    gu_c = 0
    gd_c = 0
    while g_n > 1:
        gu_c += g_n // 2
        gd_c += g_n
        g_n = (g_n // 2) + (g_n % 2)
    ld_c = sum(k - lvl + 1 for lvl in range(1, d_est + 1))
    return 2 + lu_c + gu_c + gd_c + ld_c + 1


def main() -> None:
    raw_spec = CONTRACT_PATH.read_text(encoding="utf-8")
    in_msg = fmm.Message(
        sender="user",
        receiver="input_module",
        kind="service",
        response_recipients=["output_module"],
        payload=raw_spec,
        tick=0,
    )
    svc_msgs = [in_msg]
    combined_payload = "\n\n".join(
        f"[From {m.sender} | respond_to={m.response_recipients}]\n{m.payload}" for m in svc_msgs
    )

    sections_preview = fmm.slice_sections(combined_payload, SECTION_SIZE, overlap_ratio=OVERLAP_RATIO)
    k = len(sections_preview)
    est_calls = _estimate_pyramid_calls(k, LOCAL_DEPTH)
    run_id = f"stage1_input_rcg_{int(time.time())}"

    print(
        f"[STAGE1_PLAN] run_id={run_id} total_stages=8 est_calls={est_calls} "
        f"K={k} section_size={SECTION_SIZE} overlap_ratio={OVERLAP_RATIO} local_depth={LOCAL_DEPTH}",
        flush=True,
    )

    raw_backend = fmm.QwenBackend(
        api_url=TUNNEL_URL,
        bridge_auth=TUNNEL_BRIDGE_AUTH,
        model_name=MODEL_NAME,
        max_concurrency=1,
        gpu_batch_size=4,
    )

    stage_bar = (
        tqdm(total=8, desc="Stage 1 input_module | Init", unit="stage", position=0, leave=True)
        if tqdm is not None
        else fmm._make_bar(total=8, desc="Stage 1 input_module | Init", unit="stage", position=0, leave=True)
    )
    call_bar = (
        tqdm(total=est_calls, desc="LLM Calls | idle", unit="call", position=1, leave=True)
        if tqdm is not None
        else fmm._make_bar(total=est_calls, desc="LLM Calls | idle", unit="call", position=1, leave=True)
    )

    answer_canvas = fmm.AnswerCanvas(
        mode="packfile_module_synthesis",
        expected_format="pure-stdlib Python module inside a single ```python ... ``` block",
        required_symbols=list(REQUIRED_CANVAS_SYMBOLS),
        fields={
            "target_domain": "Binary CAS packfile writer/reader with fixed & Gear-CDC chunking + SHA-256 footer (cas_pack.py)",
            "constraints": "Pure Python stdlib only; raise PackIntegrityError(ValueError) on corrupt/truncated/trailing data",
            "downstream_coder": "coder_module",
        },
    )
    canvas_plain = answer_canvas.to_plain()

    recorder = fmm.LiveMindStreamRecorder(
        run_id=run_id,
        title=f"Stage 1 input_module + RCG (K={k}, d={LOCAL_DEPTH}, ov={OVERLAP_RATIO})",
        model=MODEL_NAME,
        enabled=True,
    )

    mind = fmm.FiveModuleMind(
        input_section_size=SECTION_SIZE,
        coder_section_size=420,
        input_local_depth=LOCAL_DEPTH,
        answer_canvas=answer_canvas,
    )
    mod = mind.input_module
    mod.local_depth = LOCAL_DEPTH
    mod.trinity.service.local_depth = LOCAL_DEPTH
    mod.trinity.service.pyramid.local_depth = LOCAL_DEPTH
    mod.trinity._active_answer_canvas = canvas_plain
    trinity = mod.trinity

    traced_pyr = Stage1TracedPyramid(
        section_size=SECTION_SIZE,
        local_depth=LOCAL_DEPTH,
        role_label="service",
        module_identity=mod.module_identity,
        overlap_ratio=OVERLAP_RATIO,
    )
    id_prefix = f"Module Identity: {mod.module_identity}\n" if mod.module_identity else ""

    t_wall0 = time.monotonic()
    with recorder:
        recorder.start(total_calls_est=est_calls)
        recorder.record_pathway(0, "user", "input_module", "service", len(combined_payload), combined_payload, doc_form="RAW_TASK")
        backend = Stage1TracingBackend(raw_backend, call_bar=call_bar, total_est=est_calls, recorder=recorder)

        try:
            # Stage 1: State Core
            stage_bar.set_description("Stage 1/8 | State Core")
            print("[STAGE1_STEP 1/8] State Core", flush=True)
            prev_state = "\n".join(trinity.state.private_stack[-2:])
            prev_svc = trinity.service.public_stack[-1] if trinity.service.public_stack else ""
            state_prompt = (
                f"Module: {mod.name} (tick 1)\n"
                f"Role: {mod.role_brief}\n"
                f"Previous RCG/State:\n{prev_state}\n"
                f"Recent Service Output:\n{prev_svc[:400]}\n"
                f"Incoming State Messages:\nnone\n"
                "Summarize the current module RCG (components, active status, addresses) in 3-5 plain-language lines."
            )
            backend.set_pending_meta(
                [{"phase": "state", "level": "state", "index": None, "node_label": "State Core (Tick 1)"}]
            )
            new_state = backend.complete(
                f"{mod.name}.state",
                f"{id_prefix}You maintain a module's Reflective Call Graph (RCG) and active state in crisp plain language.",
                state_prompt,
                max_new_tokens=200,
            ).strip()
            trinity.state.private_stack.append(new_state)
            trinity.state.public_stack.append(new_state)
            stage_bar.update(1)

            # Stage 2: Context Core
            stage_bar.set_description("Stage 2/8 | Context Core")
            print("[STAGE1_STEP 2/8] Context Core", flush=True)
            prev_ctx = trinity.context.private_stack[-1] if trinity.context.private_stack else ""
            ctx_prompt = (
                f"Module: {mod.name} (tick 1)\n"
                f"State Summary:\n{new_state}\n"
                f"Previous Context:\n{prev_ctx}\n"
                f"Incoming Context Messages:\nnone\n"
                f"Incoming Service Senders: {[m.sender for m in svc_msgs]}\n"
                "State the active situational constraints and routing invariants in 3-5 plain-language lines."
            )
            backend.set_pending_meta(
                [{"phase": "context", "level": "context", "index": None, "node_label": "Context Core (Tick 1)"}]
            )
            new_ctx = backend.complete(
                f"{mod.name}.context",
                f"{id_prefix}You distill situational constraints and invariants for the Service Core in plain language.",
                ctx_prompt,
                max_new_tokens=200,
            ).strip()
            trinity.context.private_stack.append(new_ctx)
            trinity.context.public_stack.append(new_ctx)
            stage_bar.update(1)

            # Stages 3..6: Half-Lapped Pyramid Forward
            task_directive = ""
            pyr_res, pyr_extra = traced_pyr.forward_traced(
                combined_payload,
                backend,
                task_directive=task_directive,
                stage_bar=stage_bar,
            )
            recorder.record_pyramid_shape("input_module", pyr_res)

            # Stage 7: Service Core + Outbound routing
            stage_bar.set_description("Stage 7/8 | Service Core & Outbound")
            print("[STAGE1_STEP 7/8] Service Core & Outbound", flush=True)
            leaves = pyr_res.local_down[0] if pyr_res.local_down else []
            per_leaf_cap = max(120, SERVICE_LEAF_BUDGET // max(1, len(leaves)))
            infused_joined = "\n\n".join(
                f"[{i}] {leaf[:per_leaf_cap].rstrip()}" + ("..." if len(leaf) > per_leaf_cap else "")
                for i, leaf in enumerate(leaves)
            )
            action_line = (
                "Synthesize ALL `local_down[0]` Infused Base Leaves (covering every leaf 0..K-1, NOT just the final leaf) into `input_module`'s complete structured `[INTSUM]` task brief "
                "for `logistics_module` (which will dispatch to `coder_module`, `lab_module`, `output_module`), preserving EVERY exact constant, function signature, binary layout, formula, "
                "and ALL 21 `ANSWER_CANVAS` symbols (`GLOBAL_ENDIAN_AND_MAGIC`, `MASK64`, `GEAR_SEED`, `MIN_CHUNK`, `AVG_CHUNK`, `MAX_CHUNK`, `READ_BLOCK`, `FLAG_RAW`, `FLAG_ZLIB`, "
                "`PackIntegrityError`, `ChunkEntry`, `ManifestEntry`, `gear_table`, `mask_for_average`, `iter_fixed`, `iter_content_defined`, `iter_cdc`, `write_pack`, `read_pack`, `verify_pack`, `diff_packs`). "
                "Do NOT write Python implementation code and do NOT describe `input_module`'s own internal architecture. "
                "Include `NEXT_RECEIVER: logistics_module` and `SUGGESTED_CONTACTS: logistics_module, coder_module, lab_module`."
            )
            svc_prompt = (
                f"Module: {mod.name} (tick 1)\n"
                f"Role: {mod.role_brief}\n"
                f"State RCG:\n{new_state}\n"
                f"Context Invariants:\n{new_ctx}\n"
                f"Pyramid Overview:\n{pyr_res.overview}\n"
                f"Infused Sections (local_down[0], count={len(leaves)}):\n{infused_joined}\n\n"
                f"{canvas_plain}\n\n"
                f"{action_line}"
            )
            backend.set_pending_meta(
                [{"phase": "service", "level": "service", "index": None, "node_label": "Service Core (Tick 1)"}]
            )
            svc_out = backend.complete(
                f"{mod.name}.service",
                f"{id_prefix}You execute the Service Core of a standardized module in a Multi-Module Mind (Mix of Experts / MoE).",
                svc_prompt,
                max_new_tokens=SVC_MAX_TOKENS,
            ).strip()
            trinity.service.private_stack.append(svc_out)
            trinity.service.public_stack.append(svc_out)

            outbound = trinity._route_outbound(svc_out, svc_msgs, tick=1, tool_passed=None, tool_report="", pyr_res=pyr_res)
            stage_bar.update(1)

            # Stage 8: PlanPlan RCG Root Seeding + strict verification
            stage_bar.set_description("Stage 8/8 | PlanPlan RCG Root Seeding")
            print("[STAGE1_STEP 8/8] PlanPlan RCG Root Seeding & check --strict", flush=True)
            rcg_ws = fmm.PlanPlanRCGWorkspace(RCG_WORKSPACE_ROOT)
            rcg_info = rcg_ws.seed_root_from_input(
                repo_name="rcg_stage1_packfile",
                root_name="rcg_stage1_packfile",
                raw_spec=raw_spec,
                pyr_res=pyr_res,
                intsum_text=svc_out,
                answer_canvas=canvas_plain,
            )
            rcg_block = fmm.format_rcg_workspace_block(rcg_info)
            out_msg = outbound[0]
            out_msg.payload = f"{out_msg.payload.rstrip()}\n\n{rcg_block}"

            recorder.record_pathway(
                1,
                out_msg.sender,
                out_msg.receiver,
                out_msg.kind,
                len(out_msg.payload),
                out_msg.payload,
                doc_form=out_msg.doc_form or "INTSUM",
            )
            recorder.finish("completed")
            stage_bar.update(1)
        finally:
            call_bar.close()
            stage_bar.close()

    wall_time = time.monotonic() - t_wall0

    call_counts = {
        "state": sum(1 for r in backend.records if r["phase"] == "state"),
        "context": sum(1 for r in backend.records if r["phase"] == "context"),
        **pyr_res.call_counts,
        "service": sum(1 for r in backend.records if r["phase"] == "service"),
    }

    trace_doc = {
        "metadata": {
            "run_id": run_id,
            "stage": "stage1_input_rcg",
            "model_name": MODEL_NAME,
            "backend": "QwenBackend(OpenAI HTTP via Colab Cloudflare tunnel)",
            "api_url": TUNNEL_URL,
            "module_name": mod.name,
            "module_identity": mod.module_identity,
            "role_brief": mod.role_brief,
            "initial_rcg": trinity.state.private_stack[0] if trinity.state.private_stack else "",
            "tick": 1,
            "section_size": SECTION_SIZE,
            "overlap_ratio": OVERLAP_RATIO,
            "local_depth": LOCAL_DEPTH,
            "local_depth_used": pyr_res.local_depth_used,
            "global_depth_used": pyr_res.global_depth_used,
            "mixer_max_tokens": MIXER_MAX_TOKENS,
            "local_infuser_max_tokens": LOCAL_INFUSER_MAX_TOKENS,
            "global_infuser_max_tokens": GLOBAL_INFUSER_MAX_TOKENS,
            "service_leaf_budget": SERVICE_LEAF_BUDGET,
            "per_leaf_cap": per_leaf_cap,
            "wall_time_s": round(wall_time, 3),
            "total_llm_calls": len(backend.records),
            "call_counts": call_counts,
            "raw_spec_bytes": len(raw_spec.encode("utf-8")),
            "raw_spec_chars": len(raw_spec),
            "raw_spec_lines": _line_count(raw_spec),
            "combined_payload_bytes": len(combined_payload.encode("utf-8")),
            "combined_payload_chars": len(combined_payload),
            "combined_payload_lines": _line_count(combined_payload),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "raw_input": {
            "source_file": str(CONTRACT_PATH),
            "raw_spec_text": raw_spec,
            "message_envelope": in_msg.to_plain(),
            "combined_payload": combined_payload,
        },
        "sections": [
            {
                "index": idx,
                "chars": len(sec),
                "lines": _line_count(sec),
                "text": sec,
            }
            for idx, sec in enumerate(pyr_res.sections)
        ],
        "pyramid_layers": {
            "local_up": _pack_nodes(pyr_res.local_up, "L"),
            "global_up": _pack_nodes(pyr_res.global_up, "G", promotions=pyr_extra["global_up_promotions"]),
            "apex": {"chars": len(pyr_res.apex), "lines": _line_count(pyr_res.apex), "text": pyr_res.apex},
            "top_seed": pyr_extra["top_seed"],
            "overview": pyr_res.overview,
            "global_down": _pack_nodes(pyr_res.global_down, "G_down_"),
            "local_down": _pack_nodes(pyr_res.local_down, "L_down_"),
        },
        "rcg_workspace": rcg_info,
        "calls": backend.records,
        "outputs": {
            "new_state": new_state,
            "new_ctx": new_ctx,
            "task_directive": task_directive,
            "service_output": svc_out,
            "outbound_message": {
                "sender": out_msg.sender,
                "receiver": out_msg.receiver,
                "kind": out_msg.kind,
                "doc_form": out_msg.doc_form,
                "response_recipients": out_msg.response_recipients,
                "suggested_contacts": out_msg.suggested_contacts,
                "tick": out_msg.tick,
                "chars": len(out_msg.payload),
                "lines": _line_count(out_msg.payload),
                "payload": out_msg.payload,
                "plain": out_msg.to_plain(),
            },
        },
    }

    if LEGACY_TRACE_JSON_PATH.exists() and not BACKUP_TRACE_JSON_PATH.exists():
        shutil.copy2(LEGACY_TRACE_JSON_PATH, BACKUP_TRACE_JSON_PATH)
        print(f"[BACKUP] Saved pre-Stage-1 trace to {BACKUP_TRACE_JSON_PATH}", flush=True)

    serialized = json.dumps(trace_doc, indent=2, ensure_ascii=False)
    TRACE_JSON_PATH.write_text(serialized, encoding="utf-8")
    LEGACY_TRACE_JSON_PATH.write_text(serialized, encoding="utf-8")

    retained = [s for s in REQUIRED_CANVAS_SYMBOLS if s in svc_out]
    missing = [s for s in REQUIRED_CANVAS_SYMBOLS if s not in svc_out]
    print(
        f"\n[DONE] Stage 1 complete in {wall_time:.2f}s | run_id={run_id} | calls={len(backend.records)} "
        f"| K={k} (ov={OVERLAP_RATIO}) | RCG check_strict={rcg_info['check_strict_passed']}\n"
        f"  counts={call_counts}\n"
        f"  canvas_symbols_in_intsum={len(retained)}/{len(REQUIRED_CANVAS_SYMBOLS)} missing={missing}\n"
        f"  wrote {TRACE_JSON_PATH} ({TRACE_JSON_PATH.stat().st_size} bytes) & {LEGACY_TRACE_JSON_PATH}",
        flush=True,
    )


if __name__ == "__main__":
    main()
