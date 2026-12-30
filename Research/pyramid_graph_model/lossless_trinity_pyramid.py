"""Canonical Multi-Basis Lossless Pyramid + Trinity + M1/M2 in 48-Layer Latent-ese."""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import time
import urllib.error
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
_RESEARCH_DIR = Path(os.path.dirname(str(_THIS_DIR)))
_REPO_ROOT = Path(os.path.dirname(str(_RESEARCH_DIR)))
_DEFAULT_DEPS = Path(
    os.environ.get("GRAPHMODEL_DEPS_DIR", "").strip()
    or str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs")
)
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_THIS_DIR), str(_DEFAULT_DEPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rcg_epistemic_engine as rcg_ee  # noqa: E402
from Research.proto_graph_model.active_rcg_circuit import compute_key_sig64, cosine_sim  # noqa: E402
from Research.pyramid_graph_model.mind_logistics import (  # noqa: E402
    MODULE_M1,
    MODULE_M2,
    MODULE_M3,
    MODULE_M4,
    MODULE_M5,
    strip_eta_from_payload,
    strip_eta_from_text,
)
from Research.pyramid_graph_model.rcg_input_certainty import evaluate_multi_axis_input_certainty  # noqa: E402
from Research.pyramid_graph_model.two_rcg_bridge import PlanPlanNodeSpec, TwoRCGBridge  # noqa: E402

_TECH_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_STOP_TOKENS: Set[str] = {
    "the", "and", "for", "with", "from", "that", "this", "into", "when", "then",
    "else", "none", "true", "false", "return", "def", "class", "str", "int",
    "float", "bool", "list", "dict", "tuple", "set", "any", "optional",
}


def _split_atomic_lines(text: str, max_chars: int) -> List[str]:
    pieces: List[str] = []
    for line in text.splitlines(keepends=True):
        if len(line) <= max_chars:
            pieces.append(line)
        else:
            for i in range(0, len(line), max_chars):
                pieces.append(line[i : i + max_chars])
    return pieces or [text]


def _pack_line_blocks(pieces: Sequence[str], target_chars: int) -> List[str]:
    blocks: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for p in pieces:
        if cur and cur_len + len(p) > target_chars:
            blocks.append("".join(cur))
            cur = [p]
            cur_len = len(p)
        else:
            cur.append(p)
            cur_len += len(p)
    if cur:
        blocks.append("".join(cur))
    return blocks


def slice_half_lapped_sections(text: str, section_size: int = 480, overlap_ratio: float = 0.5) -> List[str]:
    """Slice text on line boundaries with half-lapped overlap matching graph_model_v2.slice_sections."""
    if section_size <= 0 or len(text) <= section_size:
        return [text]
    if overlap_ratio <= 0.0:
        return _pack_line_blocks(_split_atomic_lines(text, section_size), section_size) or [text]
    ratio = min(0.95, float(overlap_ratio))
    if abs(ratio - 0.5) < 1e-9:
        half_size = max(1, section_size // 2)
        half_blocks = _pack_line_blocks(_split_atomic_lines(text, half_size), half_size)
        if len(half_blocks) >= 2:
            return [half_blocks[i] + half_blocks[i + 1] for i in range(len(half_blocks) - 1)]
        return [text]

    stride = max(1, int(round(section_size * (1.0 - ratio))))
    pieces = _split_atomic_lines(text, stride)
    sections: List[str] = []
    start = 0
    n_pieces = len(pieces)
    while start < n_pieces:
        end = start
        win_len = 0
        while end < n_pieces and (end == start or win_len + len(pieces[end]) <= section_size):
            win_len += len(pieces[end])
            end += 1
        sections.append("".join(pieces[start:end]))
        if end >= n_pieces:
            break
        adv = 0
        nxt = start
        while nxt < end and adv < stride:
            adv += len(pieces[nxt])
            nxt += 1
        start = max(start + 1, nxt)
    return sections or [text]


CANONICAL_MODULE_IDENTITIES: Dict[str, str] = {
    "input_analysis": "You are the lead input analyst in a modular engineering organization.",
    "operations_coordinating": "You are the lead operations coordinator in a modular engineering organization.",
    "code_implementation": "You are the lead implementation engineer in a modular engineering organization.",
    "laboratory": "You are the lead verification and research analyst in a modular engineering organization.",
    "final_delivery": "You are the lead delivery reviewer in a modular engineering organization.",
    "code_implementation_liaison": "You are the code implementation liaison coordinator in a modular engineering organization.",
    "coder_liaison": "You are the code implementation liaison coordinator in a modular engineering organization.",
    "laboratory_liaison": "You are the laboratory verification liaison coordinator in a modular engineering organization.",
    "lab_liaison": "You are the laboratory verification liaison coordinator in a modular engineering organization.",
    "final_delivery_liaison": "You are the final delivery liaison coordinator in a modular engineering organization.",
    "output_liaison": "You are the final delivery liaison coordinator in a modular engineering organization.",
    "node_design": "You are the node_design sub-module inside Code Implementation.",
    "node_implementation": "You are the node_implementation sub-module inside Code Implementation.",
    "verification": "You are the deterministic verification sub-module inside Laboratory.",
}

_PRIOR_NOTES_CANON_HDR = "--- PRIOR NOTES & DEFINITIONS ---"
_PRIOR_NOTES_E4B_CAVEAT = (
    "(Prior working knowledge only — never silently overwrite explicit facts in the section below; "
    "explicitly note `Conflict:` on any discrepancy.)"
)


def resolve_module_identity(module_identity: str = "") -> str:
    """Resolve a module/liaison key or sentence to its canonical plain-English identity."""
    raw = str(module_identity or "").strip()
    if not raw:
        return ""
    if raw in CANONICAL_MODULE_IDENTITIES:
        return CANONICAL_MODULE_IDENTITIES[raw]
    if raw.startswith("You are "):
        return raw
    if "." in raw:
        tail = raw.rsplit(".", 1)[-1]
        if tail in CANONICAL_MODULE_IDENTITIES:
            return CANONICAL_MODULE_IDENTITIES[tail]
        head = raw.split(".", 1)[0]
        if head in CANONICAL_MODULE_IDENTITIES:
            return CANONICAL_MODULE_IDENTITIES[head]
    return ""


def unified_up_instruction(
    module_identity: str = "",
    stage_label: str = "",
    *,
    focus_note: str = "",
) -> str:
    """Return canonical empirically-proven V6 UP instruction with E4b prior-notes policy."""
    del stage_label
    resolved_id = resolve_module_identity(module_identity)
    id_prefix = f"Module Identity: {resolved_id}\n" if resolved_id else ""
    focus_prefix = f"{focus_note.strip()} " if focus_note and focus_note.strip() else ""
    instr = (
        f"{id_prefix}"
        f"{focus_prefix}"
        "Your core responsibility is to abstract the provided sections into one dense higher-level technical brief. "
        "State exact rules, cross-section couplings, constants, operators, and signatures directly—never waste characters on meta-openers or historical filler, and do not write solution code. "
        "If PRIOR NOTES & DEFINITIONS are provided, treat them as prior working knowledge rather than infallible truth: never silently overwrite explicit facts in the sections, and end with "
        "`Relation to Prior Notes: agrees | conditional special case | contradiction` and `Needs Verification: none | <note_id> — <short reason>` when prior notes are present."
    )
    rcg_ee.assert_lexical_purity(instr, context_label="unified_up_instruction")
    return instr


def unified_down_instruction(
    module_identity: str = "",
    stage_label: str = "",
    *,
    focus_note: str = "",
) -> str:
    """Return canonical empirically-proven B3 DOWN instruction with Conflict and E4b prior-notes policy."""
    del stage_label
    resolved_id = resolve_module_identity(module_identity)
    id_prefix = f"Module Identity: {resolved_id}\n" if resolved_id else ""
    focus_prefix = f"{focus_note.strip()} " if focus_note and focus_note.strip() else ""
    instr = (
        f"{id_prefix}"
        f"{focus_prefix}"
        "Your core responsibility is to update the technical brief for SECTION TO UPDATE using BROADER CONTEXT. "
        "Preserve all verified rules, constants, operators, exceptions, signatures, and backward-compatibility constraints in SECTION TO UPDATE, "
        "and pull in details from BROADER CONTEXT that apply to, clarify, connect to, reprioritize, or conflict with SECTION TO UPDATE (leaving out details about unrelated components). "
        "When space is tight, let concrete technical requirements crowd out purely narrative background stories. "
        "Explicitly note `Conflict:` on any value discrepancy, avoid meta-openers, and do not write solution code. "
        "If PRIOR NOTES & DEFINITIONS are provided, treat them as prior working knowledge rather than infallible truth: never silently overwrite explicit facts in SECTION TO UPDATE, and end with "
        "`Relation to Prior Notes: agrees | conditional special case | contradiction` and `Needs Verification: none | <note_id> — <short reason>` when prior notes are present."
    )
    rcg_ee.assert_lexical_purity(instr, context_label="unified_down_instruction")
    return instr


def format_templated_leaf_section(
    section_text: str,
    section_idx: int,
    total_sections: int,
    module_identity: str,
    prior_rcg_summary: str = "",
) -> str:
    """Wrap a split section in plain-English section framing with canonical E4b prior-notes header."""
    rcg_ee.assert_lexical_purity(section_text, context_label=f"leaf_section[{section_idx}]")
    rcg_ee.assert_lexical_purity(module_identity, context_label="module_identity")
    prior_s = prior_rcg_summary.strip()
    if prior_s:
        if prior_s.startswith(_PRIOR_NOTES_CANON_HDR):
            if "never silently overwrite" not in prior_s:
                rest = prior_s[len(_PRIOR_NOTES_CANON_HDR) :].lstrip("\n")
                prior_blk = f"{_PRIOR_NOTES_CANON_HDR}\n{_PRIOR_NOTES_E4B_CAVEAT}\n{rest}\n\n"
            else:
                prior_blk = f"{prior_s}\n\n"
        else:
            prior_blk = f"{_PRIOR_NOTES_CANON_HDR}\n{_PRIOR_NOTES_E4B_CAVEAT}\n{prior_s}\n\n"
    else:
        prior_blk = ""
    return (
        f"Section {section_idx + 1} of {total_sections}\n"
        "Goal: Capture every exact rule, constant, operator, error condition, and function signature in this section.\n"
        f"{prior_blk}--- Section Text ---\n{section_text}"
    )


def _merge_front_door_prior(
    prior_rcg_summary: str,
    prior_latent_ids: Sequence[str],
    front_door_scan: Dict[str, Any],
) -> Tuple[str, List[str]]:
    """Merge front-door scanner prior notes and latent IDs without duplicate lines or headers."""
    prior_s = str(prior_rcg_summary or "").strip()
    block = str(front_door_scan.get("prior_notes_block", "") or "").strip()
    if block and prior_s:
        header = _PRIOR_NOTES_CANON_HDR
        legacy_hdr = "Prior Notes & Definitions:"
        skip_headers = {header, legacy_hdr, _PRIOR_NOTES_E4B_CAVEAT, "Defined Terms:", "Prior Notes:"}
        block_lines = [ln.strip() for ln in block.splitlines() if ln.strip() and ln.strip() not in skip_headers]
        existing_lines = {ln.strip() for ln in prior_s.splitlines() if ln.strip()}
        new_lines = [ln for ln in block_lines if ln not in existing_lines]
        if not new_lines:
            merged_summary = prior_s
        elif prior_s.startswith(header) or prior_s.startswith(legacy_hdr):
            merged_summary = prior_s + "\n" + "\n".join(new_lines)
        else:
            merged_summary = f"{header}\n" + "\n".join(new_lines) + f"\n{prior_s}"
    elif block:
        merged_summary = block
    else:
        merged_summary = prior_s

    merged_lids: List[str] = []
    seen_lids: Set[str] = set()
    for lid in (*prior_latent_ids, *(front_door_scan.get("latent_ids") or ())):
        lid_s = str(lid)
        if lid_s and lid_s not in seen_lids:
            seen_lids.add(lid_s)
            merged_lids.append(lid_s)
    return merged_summary, merged_lids


def _extract_tech_tokens(text: str) -> Set[str]:
    return {t for t in _TECH_TOKEN_RE.findall(text or "") if t.lower() not in _STOP_TOKENS}


def _compute_pair_relevance(
    sec_i: str,
    sec_j: str,
    h_i: Any,
    h_j: Any,
) -> float:
    sig_i = compute_key_sig64(sec_i)
    sig_j = compute_key_sig64(sec_j)
    sim = max(0.0, cosine_sim(sig_i, sig_j))
    toks_i = _extract_tech_tokens(sec_i)
    toks_j = _extract_tech_tokens(sec_j)
    if toks_i and toks_j:
        overlap = len(toks_i & toks_j) / min(len(toks_i), len(toks_j))
    else:
        overlap = 0.0
    return 0.45 * sim + 0.55 * overlap


@dataclass
class LosslessPyramidResult:
    """Outputs and handle lineage across all 5 stages of a 48-layer KV Pyramid run."""

    sections: List[str]
    templated_sections: List[str]
    basis: str
    local_depth_used: int
    global_depth_used: int
    section_handles: List[Any]
    local_up_layers: List[List[Any]]
    global_up_layers: List[List[Any]]
    global_down_layers: List[List[Any]]
    local_down_layers: List[List[Any]]
    apex_handle: Any
    leaf_handles: List[Any]
    pairwise_grid_handles: Dict[Tuple[int, int], Any] = field(default_factory=dict)
    relevance_gains: Dict[str, float] = field(default_factory=dict)
    call_counts: Dict[str, int] = field(default_factory=dict)
    elapsed_ms: float = 0.0


class LosslessMultiBasisPyramid:
    """Multi-basis (2d, block_3d, directed_3d, anchor_3d) 48-layer KV Pyramid."""

    VALID_BASES = ("2d", "block_3d", "directed_3d", "anchor_3d")

    def __init__(
        self,
        section_size: int = 480,
        local_depth: int = 1,
        overlap_ratio: float = 0.5,
        pyramid_basis: str = "2d",
        module_identity: str = "",
        recurrent_steps: int = 4,
        super_section_size: int = 4,
        distractor_sim_threshold: float = 0.12,
        project_recurrent_steps: int = 0,
        tag_prefix: str = "",
    ) -> None:
        if pyramid_basis not in self.VALID_BASES:
            raise ValueError(f"Unsupported pyramid_basis {pyramid_basis!r}; expected {self.VALID_BASES}")
        self.section_size = int(section_size)
        self.local_depth = max(0, int(local_depth))
        self.overlap_ratio = float(overlap_ratio)
        self.pyramid_basis = pyramid_basis
        self.module_identity = module_identity
        self.tag_prefix = tag_prefix or (
            re.sub(r"[^A-Za-z0-9_.-]+", "_", str(module_identity)).strip("_")[:40]
            if module_identity
            else "pyr"
        )
        self.recurrent_steps = max(1, int(recurrent_steps))
        self.super_section_size = max(2, int(super_section_size))
        self.distractor_sim_threshold = float(distractor_sim_threshold)
        self.project_recurrent_steps = max(0, int(project_recurrent_steps))

    def _mix_op(
        self,
        role: str,
        instruction: str,
        inputs: Sequence[Any],
        anchor: Any,
        recurrent_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        return {
            "role": role,
            "instruction": instruction,
            "inputs": [h.latent_id for h in inputs],
            "anchor_id": anchor.latent_id,
            "max_vecs": 0,
            "recurrent_steps": int(recurrent_steps or self.recurrent_steps),
        }

    def _reduce_pairwise_list(
        self,
        handles: List[Any],
        anchor_handle: Any,
        backend: Any,
        counts: Dict[str, int],
        role: str,
        instr: str,
    ) -> Any:
        if not handles:
            return anchor_handle
        cur = list(handles)
        while len(cur) > 1:
            ops: List[Dict[str, Any]] = []
            nxt_passthrough: List[Any] = []
            for i in range(0, len(cur), 2):
                if i + 1 < len(cur):
                    ops.append(self._mix_op(role, instr, [cur[i], cur[i + 1]], anchor_handle))
                else:
                    nxt_passthrough.append(cur[i])
            mixed = self._chunked_mix_batch(backend, ops) if ops else []
            counts[role] = counts.get(role, 0) + len(mixed)
            cur = list(mixed) + nxt_passthrough
        # ResNet z=0 skip directly to anchor_handle.
        res = self._chunked_mix_batch(backend, [self._mix_op(role, instr, [cur[0], anchor_handle], anchor_handle)])[0]
        counts[role] = counts.get(role, 0) + 1
        return res

    _TRANSIENT_HTTP_CODES = frozenset({429, 502, 503, 504, 520, 522, 524})

    @classmethod
    def _retry_transient_backend_call(cls, fn: Callable[[], Any], max_retries: int = 3) -> Any:
        """Retry transient HTTP gateway/timeout errors with exponential backoff."""
        for attempt in range(max_retries + 1):
            try:
                return fn()
            except urllib.error.HTTPError as exc:
                if getattr(exc, "code", None) not in cls._TRANSIENT_HTTP_CODES or attempt >= max_retries:
                    raise
            except (urllib.error.URLError, TimeoutError):
                if attempt >= max_retries:
                    raise
            time.sleep(2.0 * (2 ** attempt))

    @classmethod
    def _chunked_encode_batch(
        cls,
        backend: Any,
        items: List[Dict[str, Any]],
        max_chunk_items: int = 12,
    ) -> List[Any]:
        if not items:
            return []
        chunk = max(1, int(max_chunk_items))

        def _encode_one(sub_items: List[Dict[str, Any]]) -> List[Any]:
            try:
                return list(cls._retry_transient_backend_call(lambda: backend.encode_batch(sub_items, max_vecs=0)))
            except TypeError:
                return list(cls._retry_transient_backend_call(lambda: backend.encode_batch(sub_items)))

        if len(items) <= chunk:
            return _encode_one(items)
        out: List[Any] = []
        for idx in range(0, len(items), chunk):
            out.extend(_encode_one(items[idx : idx + chunk]))
        return out

    @classmethod
    def _is_splittable_gateway_error(cls, exc: BaseException) -> bool:
        if isinstance(exc, urllib.error.HTTPError):
            return getattr(exc, "code", None) in cls._TRANSIENT_HTTP_CODES
        if isinstance(exc, (urllib.error.URLError, TimeoutError)):
            return True
        msg = str(exc or "").lower()
        return any(tok in msg for tok in (" 524", "524:", "504", "502", "timed out", "timeout"))

    @classmethod
    def _chunked_mix_batch(cls, backend: Any, ops: List[Dict[str, Any]], max_chunk_ops: int = 2) -> List[Any]:
        if not ops:
            return []
        chunk = max(1, int(max_chunk_ops))

        def _run_chunk(sub_ops: List[Dict[str, Any]]) -> List[Any]:
            if len(sub_ops) <= 1:
                return list(cls._retry_transient_backend_call(lambda: backend.mix_batch(sub_ops)))
            try:
                return list(backend.mix_batch(sub_ops))
            except Exception as exc:
                if not cls._is_splittable_gateway_error(exc):
                    raise
                mid = len(sub_ops) // 2
                return _run_chunk(sub_ops[:mid]) + _run_chunk(sub_ops[mid:])

        if len(ops) <= chunk:
            return _run_chunk(ops)
        out: List[Any] = []
        for idx in range(0, len(ops), chunk):
            out.extend(_run_chunk(ops[idx : idx + chunk]))
        return out

    def _run_2d_stages(
        self,
        l0_handles: List[Any],
        backend: Any,
        counts: Dict[str, int],
    ) -> Tuple[List[List[Any]], List[List[Any]], List[List[Any]], List[List[Any]], Any]:
        n_sec = len(l0_handles)
        d = min(self.local_depth, max(0, n_sec - 1))
        up_instr = unified_up_instruction(self.module_identity, "UP")
        down_instr = unified_down_instruction(self.module_identity, "DOWN")

        local_up_layers: List[List[Any]] = [list(l0_handles)]
        cur = list(l0_handles)
        for lvl in range(1, d + 1):
            ops = [
                self._mix_op("local_up", up_instr, [cur[i], cur[i + 1]], cur[i])
                for i in range(len(cur) - 1)
            ]
            cur = self._chunked_mix_batch(backend, ops)
            counts["local_up"] += len(cur)
            local_up_layers.append(cur)

        global_up_layers: List[List[Any]] = [list(cur)]
        while len(cur) > 1:
            ops = []
            carry: List[Any] = []
            for i in range(0, len(cur), 2):
                if i + 1 < len(cur):
                    ops.append(self._mix_op("global_up", up_instr, [cur[i], cur[i + 1]], cur[i]))
                else:
                    carry.append(cur[i])
            cur = self._chunked_mix_batch(backend, ops) + carry
            counts["global_up"] += len(ops)
            global_up_layers.append(cur)

        apex_handle = cur[0]
        global_down_layers: List[List[Any]] = [[apex_handle]]
        cur_down = [apex_handle]
        for lvl in range(len(global_up_layers) - 1, 0, -1):
            target_up = global_up_layers[lvl - 1]
            ops = []
            for idx, uh in enumerate(target_up):
                above_h = cur_down[min(idx // 2, len(cur_down) - 1)]
                inputs = [above_h, uh]
                co_idx = idx ^ 1
                if co_idx < len(target_up):
                    inputs.append(target_up[co_idx])
                ops.append(self._mix_op("global_down", down_instr, inputs, uh))
            cur_down = self._chunked_mix_batch(backend, ops)
            counts["global_down"] += len(cur_down)
            global_down_layers.append(cur_down)

        local_down_layers: List[List[Any]] = [list(cur_down)]
        for lvl in range(d, 0, -1):
            target_up = local_up_layers[lvl - 1]
            m_above = len(cur_down)
            ops = []
            for idx, uh in enumerate(target_up):
                if m_above == 1:
                    above_list = [cur_down[0]]
                elif idx == 0:
                    above_list = [cur_down[0]]
                elif idx >= m_above:
                    above_list = [cur_down[m_above - 1]]
                else:
                    above_list = [cur_down[idx - 1], cur_down[idx]]
                inputs = [*above_list, uh]
                if lvl == 1 and l0_handles[idx].latent_id not in {h.latent_id for h in inputs}:
                    inputs.append(l0_handles[idx])
                ops.append(self._mix_op("local_down", down_instr, inputs, l0_handles[idx] if lvl == 1 else uh))
            cur_down = self._chunked_mix_batch(backend, ops)
            counts["local_down"] += len(cur_down)
            local_down_layers.append(cur_down)

        return local_up_layers, global_up_layers, global_down_layers, local_down_layers, apex_handle

    def forward(
        self,
        text: str,
        backend: Any,
        *,
        prior_rcg_summary: str = "",
        prior_latent_ids: Sequence[str] = (),
        evidence_sections: Optional[Sequence[str]] = None,
        relevance_scorer: Optional[Callable[[str, str, Any, Any], float]] = None,
        bridge: Any = None,
        exclude_node_ids: Sequence[str] = (),
        scope_node_id: str = "@rcg/global",
        source_node_id: str = "",
    ) -> LosslessPyramidResult:
        """Execute multi-basis 48-layer KV Pyramid forward + downward pass."""
        t0 = time.perf_counter()
        eff_prior_summary = prior_rcg_summary
        eff_prior_latent_ids = list(prior_latent_ids)
        if bridge is not None and hasattr(bridge, "attach_core_front_door_context"):
            eff_scope = (scope_node_id or "@rcg/global").strip() or "@rcg/global"
            head_tok = self.tag_prefix.split(".")[0] if self.tag_prefix else ""
            eff_source = source_node_id.strip() or (
                f"@rcg/{head_tok}" if re.match(r"^[A-Za-z0-9_.-]+$", head_tok) else "@rcg/scanner"
            )
            try:
                fd_scan = bridge.attach_core_front_door_context(
                    text,
                    backend=backend,
                    exclude_node_ids=exclude_node_ids,
                    scope_node_id=eff_scope,
                    source_node_id=eff_source,
                )
            except TypeError:
                fd_scan = bridge.attach_core_front_door_context(
                    text,
                    backend=backend,
                    exclude_node_ids=exclude_node_ids,
                )
            eff_prior_summary, eff_prior_latent_ids = _merge_front_door_prior(
                eff_prior_summary,
                eff_prior_latent_ids,
                fd_scan,
            )
        sections = slice_half_lapped_sections(text, self.section_size, self.overlap_ratio)
        templated = [
            format_templated_leaf_section(sec, i, len(sections), self.module_identity, eff_prior_summary)
            for i, sec in enumerate(sections)
        ]
        counts: Dict[str, int] = {
            "encode_raw": 0,
            "pairwise_3d": 0,
            "local_up": 0,
            "global_up": 0,
            "global_down": 0,
            "local_down": 0,
        }
        l0_handles = self._chunked_encode_batch(
            backend,
            [{"text": tmpl, "tag": f"{self.tag_prefix}.L0[{i}]"} for i, tmpl in enumerate(templated)],
        )
        counts["encode_raw"] += len(l0_handles)

        if self.project_recurrent_steps > 0 and hasattr(backend, "mix_batch"):
            up_instr = unified_up_instruction(self.module_identity, "L0_project")
            proj_ops = [
                self._mix_op("local_up", up_instr, [h], h, recurrent_steps=self.project_recurrent_steps)
                for h in l0_handles
            ]
            l0_handles = self._chunked_mix_batch(backend, proj_ops)
            counts["local_up"] += len(l0_handles)

        if eff_prior_latent_ids:
            live_map = getattr(backend, "local_handles", {}) or {}
            prior_handles = [live_map[lid] for lid in eff_prior_latent_ids if lid in live_map]
            if prior_handles:
                down_instr = unified_down_instruction(self.module_identity, "prior_rcg_attach")
                l0_handles = self._chunked_mix_batch(backend, [
                    self._mix_op("local_up", down_instr, [h, *prior_handles[:2]], h) for h in l0_handles
                ])
                counts["local_up"] += len(l0_handles)

        if self.pyramid_basis == "2d":
            local_up, global_up, global_down, local_down, apex = self._run_2d_stages(l0_handles, backend, counts)
            return LosslessPyramidResult(
                sections=sections,
                templated_sections=templated,
                basis=self.pyramid_basis,
                local_depth_used=max(0, len(local_up) - 1),
                global_depth_used=max(0, len(global_up) - 1),
                section_handles=l0_handles,
                local_up_layers=local_up,
                global_up_layers=global_up,
                global_down_layers=global_down,
                local_down_layers=local_down,
                apex_handle=apex,
                leaf_handles=list(local_down[-1]),
                call_counts=counts,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 3D pairwise interaction modes: anchor_3d, block_3d, directed_3d
        up_instr = unified_up_instruction(self.module_identity, f"{self.pyramid_basis}_z0")
        ev_secs = list(evidence_sections) if evidence_sections is not None else sections
        if evidence_sections is not None:
            ev_tmpl = [
                format_templated_leaf_section(sec, j, len(ev_secs), f"{self.module_identity}.evidence", eff_prior_summary)
                for j, sec in enumerate(ev_secs)
            ]
            ev_handles = self._chunked_encode_batch(
                backend,
                [{"text": tmpl, "tag": f"{self.tag_prefix}.EV[{j}]"} for j, tmpl in enumerate(ev_tmpl)],
            )
            counts["encode_raw"] += len(ev_handles)
        else:
            ev_handles = l0_handles

        grid_handles: Dict[Tuple[int, int], Any] = {}
        relevance_gains: Dict[str, float] = {}
        row_indices = [0] if self.pyramid_basis == "anchor_3d" else list(range(len(l0_handles)))

        pair_ops: List[Dict[str, Any]] = []
        pair_keys: List[Tuple[int, int]] = []
        for i in row_indices:
            for j in range(len(ev_handles)):
                if evidence_sections is None and i == j:
                    continue
                score = (
                    float(relevance_scorer(sections[i], ev_secs[j], l0_handles[i], ev_handles[j]))
                    if relevance_scorer is not None
                    else _compute_pair_relevance(sections[i], ev_secs[j], l0_handles[i], ev_handles[j])
                )
                gain = 0.02 if score < self.distractor_sim_threshold else min(2.0, round(1.0 + score, 6))
                relevance_gains[f"{i}<-{j}"] = gain
                if self.pyramid_basis == "anchor_3d":
                    relevance_gains[f"sec_{j}"] = gain
                pair_keys.append((i, j))
                pair_ops.append(self._mix_op("pairwise_3d", up_instr, [l0_handles[i], ev_handles[j]], l0_handles[i]))

        mixed_pairs = self._chunked_mix_batch(backend, pair_ops) if pair_ops else []
        counts["pairwise_3d"] += len(mixed_pairs)
        for pk, mh in zip(pair_keys, mixed_pairs):
            grid_handles[pk] = mh

        # Collapse each row keeping ResNet z=0 skip to L0[i], keeping high-gain pairs prioritized.
        row_handles: List[Any] = []
        for i in range(len(l0_handles)):
            active_j = [
                grid_handles[(i, j)]
                for j in range(len(ev_handles))
                if (i, j) in grid_handles and relevance_gains.get(f"{i}<-{j}", 0.0) > 0.05
            ]
            if not active_j and any(k[0] == i for k in grid_handles):
                active_j = [h for (ri, _), h in grid_handles.items() if ri == i]
            if active_j:
                row_handles.append(
                    self._reduce_pairwise_list(active_j, l0_handles[i], backend, counts, "pairwise_3d", up_instr)
                )
            else:
                row_handles.append(l0_handles[i])

        local_up, global_up, global_down, local_down, apex = self._run_2d_stages(row_handles, backend, counts)
        # Final ResNet z=0 anchor skip onto leaf handles so L0 anchors remain preserved.
        down_instr = unified_down_instruction(self.module_identity, "resnet_z0_anchor_skip")
        anchored_leaves = self._chunked_mix_batch(backend, [
            self._mix_op("local_down", down_instr, [lh, l0_handles[idx]], l0_handles[idx])
            for idx, lh in enumerate(local_down[-1])
        ])
        counts["local_down"] += len(anchored_leaves)
        local_down.append(anchored_leaves)

        return LosslessPyramidResult(
            sections=sections,
            templated_sections=templated,
            basis=self.pyramid_basis,
            local_depth_used=max(0, len(local_up) - 1),
            global_depth_used=max(0, len(global_up) - 1),
            section_handles=l0_handles,
            local_up_layers=local_up,
            global_up_layers=global_up,
            global_down_layers=global_down,
            local_down_layers=local_down,
            apex_handle=apex,
            leaf_handles=anchored_leaves,
            pairwise_grid_handles=grid_handles,
            relevance_gains=relevance_gains,
            call_counts=counts,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )


class LosslessTrinity:
    """Standardized 3-Core (state, context, service) wrapper in 48-layer Latent-ese."""

    def __init__(
        self,
        module_name: str,
        section_size: int = 480,
        local_depth: int = 1,
        overlap_ratio: float = 0.5,
        pyramid_basis: str = "2d",
        recurrent_steps: int = 4,
    ) -> None:
        self.module_name = str(module_name)
        rcg_ee.assert_lexical_purity(self.module_name, context_label="LosslessTrinity.module_name")
        canonical_id = resolve_module_identity(self.module_name)
        self.state = LosslessMultiBasisPyramid(
            section_size=max(320, section_size),
            local_depth=0,
            overlap_ratio=overlap_ratio,
            pyramid_basis="2d",
            module_identity=canonical_id or f"{self.module_name}.state",
            recurrent_steps=recurrent_steps,
            tag_prefix=f"{self.module_name}.state",
        )
        self.context = LosslessMultiBasisPyramid(
            section_size=max(320, section_size),
            local_depth=0,
            overlap_ratio=overlap_ratio,
            pyramid_basis="2d",
            module_identity=canonical_id or f"{self.module_name}.context",
            recurrent_steps=recurrent_steps,
            tag_prefix=f"{self.module_name}.context",
        )
        self.service = LosslessMultiBasisPyramid(
            section_size=section_size,
            local_depth=local_depth,
            overlap_ratio=overlap_ratio,
            pyramid_basis=pyramid_basis,
            module_identity=canonical_id or f"{self.module_name}.service",
            recurrent_steps=recurrent_steps,
            tag_prefix=f"{self.module_name}.service",
        )

    def step(
        self,
        service_text: str,
        backend: Any,
        *,
        state_text: str = "State: ready.",
        context_text: str = "Context: active.",
        prior_rcg_summary: str = "",
        prior_latent_ids: Sequence[str] = (),
        evidence_sections: Optional[Sequence[str]] = None,
        bridge: Any = None,
        exclude_node_ids: Sequence[str] = (),
        scope_node_id: str = "@rcg/global",
        source_node_id: str = "",
    ) -> Dict[str, Any]:
        """Run State, Context, and Service Cores and return 48-layer apex + leaf handles."""
        front_door_scans: Dict[str, Dict[str, Any]] = {}
        eff_summaries: Dict[str, str] = {
            "state": prior_rcg_summary,
            "context": prior_rcg_summary,
            "service": prior_rcg_summary,
        }
        eff_latents: Dict[str, List[str]] = {
            "state": list(prior_latent_ids),
            "context": list(prior_latent_ids),
            "service": list(prior_latent_ids),
        }
        if bridge is not None and hasattr(bridge, "attach_core_front_door_context"):
            eff_scope = (scope_node_id or "@rcg/global").strip() or "@rcg/global"
            eff_source = source_node_id.strip() or (
                f"@rcg/{self.module_name}" if re.match(r"^[A-Za-z0-9_.-]+$", self.module_name) else "@rcg/scanner"
            )
            for core_name, core_text in (("state", state_text), ("context", context_text), ("service", service_text)):
                try:
                    fd_scan = bridge.attach_core_front_door_context(
                        core_text,
                        backend=backend,
                        exclude_node_ids=exclude_node_ids,
                        scope_node_id=eff_scope,
                        source_node_id=eff_source,
                    )
                except TypeError:
                    fd_scan = bridge.attach_core_front_door_context(
                        core_text,
                        backend=backend,
                        exclude_node_ids=exclude_node_ids,
                    )
                front_door_scans[core_name] = fd_scan
                merged_summary, merged_lids = _merge_front_door_prior(
                    prior_rcg_summary,
                    prior_latent_ids,
                    fd_scan,
                )
                eff_summaries[core_name] = merged_summary
                eff_latents[core_name] = merged_lids

        st_res = self.state.forward(
            state_text,
            backend,
            prior_rcg_summary=eff_summaries["state"],
            prior_latent_ids=eff_latents["state"],
        )
        ctx_res = self.context.forward(
            context_text,
            backend,
            prior_rcg_summary=eff_summaries["context"],
            prior_latent_ids=eff_latents["context"],
        )
        svc_res = self.service.forward(
            service_text,
            backend,
            prior_rcg_summary=eff_summaries["service"],
            prior_latent_ids=eff_latents["service"],
            evidence_sections=evidence_sections,
        )
        return {
            "module_name": self.module_name,
            "apex_handle": svc_res.apex_handle,
            "leaf_handles": svc_res.leaf_handles,
            "core_results": {"state": st_res, "context": ctx_res, "service": svc_res},
            "front_door_scans": front_door_scans,
        }


_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")
_NUMBERED_SEC_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)[.)]\s+(.+?)\s*$")
_SYMBOL_DEF_RE = re.compile(r"^\s*(?:async\s+)?(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(\([^)]*\))?")
_DEFINE_LINE_RE = re.compile(r"^\s*DEFINE\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.+)$")
_REQUIRED_SYMS_RE = re.compile(r"^\s*REQUIRED_SYMBOLS\s*:\s*(.+)$")
_RULE_LINE_RE = re.compile(r"^\s*(?:[-*]\s*)?(Rule|Contract|Invariant|Requirement)\s*:\s*(.+)$", re.IGNORECASE)
_GLOSSARY_COLON_RE = re.compile(r"^\s*(?:[-*]\s*)?(?:\*\*([A-Za-z_][A-Za-z0-9_ .-]{1,40})\*\*|`([A-Za-z_][A-Za-z0-9_.-]{1,40})`|([A-Za-z_][A-Za-z0-9_]{2,40}))\s*(?::|-|=)\s+(.+)$")
_ENTRYPOINT_RE = re.compile(r"(?:[A-Za-z0-9_./-]+\.py|@rcg(?:/[A-Za-z0-9_.-]+)+)")
_OBJECTIVE_SKIP_RE = re.compile(r"^\s*(?:DEFINE\s+[A-Za-z_]|REQUIRED_SYMBOLS\s*:|===|(?:async\s+)?(?:def|class)\s+|[-*]\s+|\d+[.)]\s+)")
_SPEC_GROUNDING_DECL_RE = re.compile(
    r"(?:\bDEFINE\s+[A-Za-z_][A-Za-z0-9_]*\s*:|\bREQUIRED_SYMBOLS\s*:|(?:async\s+)?\b(?:def|class)\s+[A-Za-z_][A-Za-z0-9_]*\s*[:(]|->\s*[A-Za-z_\[])"
)
_SPEC_GROUNDING_RULE_RE = re.compile(
    r"(?:\braise\s+[A-Za-z_][A-Za-z0-9_]*|\b(?:Rule|Contract|Invariant|Requirement)\s*:|\b(?:must|shall|never|always|invariant|otherwise)\b|`[^`]+`|(?:==|!=|<=|>=))",
    re.IGNORECASE,
)


def _has_spec_grounding(text: str) -> bool:
    """Return True when text contains explicit declarations, signatures, types, or normative spec rules."""
    src = str(text or "")
    return bool(_SPEC_GROUNDING_DECL_RE.search(src) or _SPEC_GROUNDING_RULE_RE.search(src))


def _truncate_title(raw: str, max_len: int = 80) -> str:
    """Normalize whitespace and bound title length cleanly at a word boundary."""
    clean = re.sub(r"\s+", " ", str(raw or "").lstrip("#").strip()).rstrip(":").strip()
    if not clean:
        return "Untitled Task Specification"
    if len(clean) <= max_len:
        return clean
    clipped = clean[: max_len - 3].rsplit(" ", 1)[0].rstrip(",;:")
    if not clipped:
        clipped = clean[: max_len - 3]
    return f"{clipped}..."


def _extract_entrypoints(task_spec: str) -> List[str]:
    """Extract entrypoint symbols from REQUIRED_SYMBOLS, DEFINE, def/class, and file/@rcg refs."""
    entrypoints: List[str] = []
    for raw_line in (task_spec or "").splitlines():
        req_m = _REQUIRED_SYMS_RE.match(raw_line)
        if req_m:
            for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", req_m.group(1)):
                entrypoints.append(tok)
        def_m = _DEFINE_LINE_RE.match(raw_line)
        if def_m:
            entrypoints.append(def_m.group(1))
        sym_m = _SYMBOL_DEF_RE.match(raw_line)
        if sym_m:
            entrypoints.append(sym_m.group(2))
    for inline_m in re.finditer(r"(?:^|\b)(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\s*[:(]", task_spec or ""):
        entrypoints.append(inline_m.group(1))
    for path_ref in _ENTRYPOINT_RE.findall(task_spec or ""):
        entrypoints.append(path_ref)
    return list(dict.fromkeys(entrypoints))


def _slugify_concept(label: str, fallback: str = "concept") -> str:
    slug = re.sub(r"[^a-z0-9_]+", "_", str(label or "").strip().lower()).strip("_")
    return (slug[:48] if slug else fallback) or fallback


def _is_lexical_pure(text: str) -> bool:
    try:
        rcg_ee.assert_lexical_purity(text, context_label="lexical_probe")
        return True
    except ValueError:
        return False


_FENCED_BLOCK_RE = re.compile(r"```([A-Za-z0-9_-]*)[ \t]*\n(.*?)```", re.DOTALL)
_EXAMPLES_HDR_RE = re.compile(r"^\s*(?:#{1,6}\s*(?:Worked\s+)?Examples?\b.*|(?:Worked\s+)?Examples?\s*:.*)$", re.IGNORECASE)
_CALL_EXAMPLE_RE = re.compile(
    r"^\s*(?:[-*]\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)\s*(->|=>|==|=|:|\braises?\b)\s*(.+?)\s*$"
)
_EXT_DATA_FILE_RE = re.compile(
    r'(?:^|[\s`"\'(])((?:[A-Za-z]:)?(?:\./|\.\./|/)?[A-Za-z0-9_./-]+\.(?:jsonl|json|csv))(?=$|[\s`"\'),;:])'
)


def _normalize_example_cases(parsed: Any, default_sym: str = "") -> Tuple[Dict[str, List[Dict[str, Any]]], int]:
    """Normalize parsed JSON/Python/CSV structures into worked_examples_by_symbol."""
    by_sym: Dict[str, List[Dict[str, Any]]] = {}
    items: List[Tuple[str, Dict[str, Any]]] = []
    row_count = 0

    if isinstance(parsed, dict):
        if any(k in parsed for k in ("fn", "fn_name", "symbol", "function")):
            items.append((default_sym, parsed))
            row_count = 1
        elif any(isinstance(parsed.get(k), list) for k in ("examples", "cases", "rows")):
            for k in ("examples", "cases", "rows"):
                if isinstance(parsed.get(k), list):
                    row_count = len(parsed[k])
                    for el in parsed[k]:
                        if isinstance(el, dict):
                            items.append((default_sym, el))
                    break
        else:
            for sym_k, val in parsed.items():
                if isinstance(val, list):
                    row_count += len(val)
                    for el in val:
                        if isinstance(el, dict):
                            items.append((str(sym_k), el))
    elif isinstance(parsed, list):
        row_count = len(parsed)
        for el in parsed:
            if isinstance(el, dict):
                items.append((default_sym, el))

    for fallback_sym, item in items:
        sym = str(item.get("fn") or item.get("fn_name") or item.get("symbol") or item.get("function") or fallback_sym or "").strip()
        if not sym:
            continue
        if "args" in item:
            raw_args = item.get("args")
            args = list(raw_args) if isinstance(raw_args, (list, tuple)) else ([] if raw_args is None else [raw_args])
            kwargs = dict(item.get("kwargs") or {}) if isinstance(item.get("kwargs"), dict) else {}
        elif "inputs" in item or "input" in item:
            inp = item["inputs"] if "inputs" in item else item["input"]
            if isinstance(inp, (list, tuple)):
                args = list(inp)
                kwargs = dict(item.get("kwargs") or {}) if isinstance(item.get("kwargs"), dict) else {}
            elif isinstance(inp, dict):
                args, kwargs = [], dict(inp)
            else:
                args = [inp]
                kwargs = dict(item.get("kwargs") or {}) if isinstance(item.get("kwargs"), dict) else {}
        elif isinstance(item.get("kwargs"), dict):
            args, kwargs = [], dict(item["kwargs"])
        else:
            continue

        case: Dict[str, Any] = {"fn": sym, "args": args, "kwargs": kwargs}
        if item.get("expected_exc"):
            case["expected_exc"] = str(item["expected_exc"]).strip()
        elif "expected" in item or "output" in item:
            exp = item["expected"] if "expected" in item else item["output"]
            if isinstance(exp, dict) and exp.get("__type__") == "exception":
                case["expected_exc"] = str(exp.get("exc_type") or "Exception")
            else:
                case["expected"] = exp
        else:
            continue
        by_sym.setdefault(sym, []).append(case)
    return by_sym, row_count


def _parse_structured_text_cases(raw_text: str, fmt: str) -> Tuple[Dict[str, List[Dict[str, Any]]], int, bool]:
    """Parse raw text in json/jsonl/csv/python/markdown_examples format into normalized cases."""
    txt = str(raw_text or "").strip()
    if not txt:
        return {}, 0, False
    fmt_low = fmt.lower()

    if fmt_low == "csv":
        rows = list(csv.DictReader(io.StringIO(txt)))
        if not rows:
            return {}, 0, False
        decoded_rows: List[Dict[str, Any]] = []
        for row in rows:
            d_row: Dict[str, Any] = {}
            for k, v in row.items():
                if k is None:
                    continue
                vs = str(v or "").strip()
                if vs.startswith(("[", "{")) or vs in ("true", "false", "null"):
                    try:
                        d_row[k] = json.loads(vs)
                        continue
                    except Exception:
                        pass
                if k in ("expected", "output") and re.fullmatch(r"-?\d+(?:\.\d+)?", vs):
                    d_row[k] = float(vs) if "." in vs else int(vs)
                else:
                    d_row[k] = vs
            decoded_rows.append(d_row)
        sym_map, cnt = _normalize_example_cases(decoded_rows)
        return sym_map, cnt, True

    if fmt_low in ("json", "jsonl", "data", "examples"):
        if fmt_low != "jsonl":
            for loader in (json.loads, ast.literal_eval):
                try:
                    parsed = loader(txt)
                    if isinstance(parsed, (dict, list)):
                        sym_map, cnt = _normalize_example_cases(parsed)
                        return sym_map, max(cnt, 1 if isinstance(parsed, dict) else len(parsed)), True
                except Exception:
                    pass
        jl_rows: List[Any] = []
        for ln in txt.splitlines():
            s = ln.strip()
            if not s:
                continue
            try:
                jl_rows.append(json.loads(s))
            except Exception:
                jl_rows = []
                break
        if jl_rows:
            sym_map, cnt = _normalize_example_cases(jl_rows)
            return sym_map, cnt, True
        return {}, 0, False

    if fmt_low == "python":
        try:
            tree = ast.parse(txt)
            val_node: Optional[ast.AST] = None
            if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
                val_node = tree.body[0].value
            elif len(tree.body) == 1 and isinstance(tree.body[0], ast.Assign):
                val_node = tree.body[0].value
            if val_node is not None:
                parsed = ast.literal_eval(val_node)
                if isinstance(parsed, (dict, list)):
                    sym_map, cnt = _normalize_example_cases(parsed)
                    return sym_map, cnt, bool(sym_map)
        except Exception:
            pass
        return {}, 0, False

    if fmt_low == "markdown_examples":
        by_sym: Dict[str, List[Dict[str, Any]]] = {}
        cnt = 0
        for ln in txt.splitlines():
            s = ln.strip()
            if not s:
                continue
            if s.startswith("{") and s.endswith("}"):
                try:
                    parsed = json.loads(s)
                    s_map, n_r = _normalize_example_cases(parsed)
                    for k, v in s_map.items():
                        by_sym.setdefault(k, []).extend(v)
                    cnt += n_r
                    continue
                except Exception:
                    pass
            cm = _CALL_EXAMPLE_RE.match(ln)
            if not cm:
                continue
            sym, arg_src, sep, rhs = cm.group(1), cm.group(2), cm.group(3), cm.group(4).strip()
            try:
                call_expr = ast.parse(f"_f({arg_src})", mode="eval").body
                if not isinstance(call_expr, ast.Call):
                    continue
                args = [ast.literal_eval(a) for a in call_expr.args]
                kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call_expr.keywords if kw.arg}
                case: Dict[str, Any] = {"fn": sym, "args": args, "kwargs": kwargs}
                exc_m = re.match(r"^(?:raises?\s+)?([A-Za-z_][A-Za-z0-9_]*)\b", rhs)
                if sep.lower().startswith("raise") or re.match(r"^raises?\s+[A-Za-z_]", rhs, re.IGNORECASE):
                    if exc_m:
                        case["expected_exc"] = exc_m.group(1)
                    else:
                        continue
                else:
                    try:
                        case["expected"] = ast.literal_eval(rhs)
                    except Exception:
                        case["expected"] = json.loads(rhs)
                by_sym.setdefault(sym, []).append(case)
                cnt += 1
            except Exception:
                continue
        return by_sym, cnt, bool(by_sym)

    return {}, 0, False


class M1InputAnalysisModule:
    """M1 Input Analysis: @rcg/@rcg/glossary scan + Trinity Pyramid + zero-call replay cache."""

    def __init__(
        self,
        section_size: int = 480,
        local_depth: int = 1,
        pyramid_basis: str = "2d",
        recurrent_steps: int = 4,
    ) -> None:
        self.trinity = LosslessTrinity(
            "input_analysis",
            section_size=section_size,
            local_depth=local_depth,
            pyramid_basis=pyramid_basis,
            recurrent_steps=recurrent_steps,
        )
        self._replay_cache: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}

    @staticmethod
    def _extract_verbatim_data_artifacts(
        task_spec: str,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
        """Deterministically isolate inline structured blocks, markdown examples, and external data files."""
        src = str(task_spec or "")
        artifacts: List[Dict[str, Any]] = []
        aggregated: Dict[str, List[Dict[str, Any]]] = {}
        seen_cases: Dict[str, Set[str]] = {}
        used_slugs: Set[str] = set()
        fenced_spans: List[Tuple[int, int]] = []

        def _alloc_slug(raw_label: str) -> str:
            base = _slugify_concept(raw_label, fallback="data_artifact")
            cand, idx = base, 2
            while cand in used_slugs:
                cand = f"{base}_{idx}"
                idx += 1
            used_slugs.add(cand)
            return cand

        def _merge_sym_map(sym_map: Dict[str, List[Dict[str, Any]]]) -> None:
            for sym, cases in sym_map.items():
                bucket = seen_cases.setdefault(sym, set())
                dest = aggregated.setdefault(sym, [])
                for c in cases:
                    sig = json.dumps(c, sort_keys=True, default=str)
                    if sig not in bucket:
                        bucket.add(sig)
                        dest.append(c)

        # (a1) Inline fenced data/example blocks
        for idx, m in enumerate(_FENCED_BLOCK_RE.finditer(src), 1):
            fenced_spans.append((m.start(), m.end()))
            tag = (m.group(1) or "").strip().lower()
            body = (m.group(2) or "").strip()
            if tag not in ("json", "jsonl", "examples", "data", "csv", "python", ""):
                continue
            fmt = tag if tag else "python"
            sym_map, row_count, ok = _parse_structured_text_cases(body, fmt)
            if not ok or (fmt == "python" and not sym_map):
                continue
            slug = _alloc_slug(f"inline_{fmt}_{idx}")
            _merge_sym_map(sym_map)
            artifacts.append({
                "node_id": f"@rcg/input_analysis/data/{slug}",
                "name": slug,
                "kind": "inline_data",
                "format": fmt,
                "description": f"Inline {fmt} data block ({row_count} row(s))",
                "file_path": None,
                "raw_text": body[:2000],
                "row_count": row_count,
                "worked_examples_by_symbol": sym_map,
            })

        # (a2) Explicit Examples / Worked Examples markdown sections outside fenced blocks
        masked = list(src)
        for s_i, e_i in fenced_spans:
            for p_i in range(s_i, e_i):
                if masked[p_i] != "\n":
                    masked[p_i] = " "
        masked_lines = "".join(masked).splitlines()
        ln_idx = 0
        ex_sec_idx = 0
        while ln_idx < len(masked_lines):
            if _EXAMPLES_HDR_RE.match(masked_lines[ln_idx]):
                block_lines: List[str] = []
                j = ln_idx + 1
                while j < len(masked_lines):
                    nxt = masked_lines[j]
                    if _HEADING_RE.match(nxt):
                        break
                    if not nxt.strip() and block_lines and j + 1 < len(masked_lines):
                        peek = masked_lines[j + 1].strip()
                        if peek and not peek.startswith(("-", "*", "{")) and not _CALL_EXAMPLE_RE.match(peek):
                            break
                    block_lines.append(nxt)
                    j += 1
                raw_sec = "\n".join(block_lines).strip()
                sym_map, row_count, ok = _parse_structured_text_cases(raw_sec, "markdown_examples")
                if ok and sym_map:
                    ex_sec_idx += 1
                    slug = _alloc_slug(f"worked_examples_{ex_sec_idx}")
                    _merge_sym_map(sym_map)
                    artifacts.append({
                        "node_id": f"@rcg/input_analysis/data/{slug}",
                        "name": slug,
                        "kind": "inline_data",
                        "format": "markdown_examples",
                        "description": f"Markdown worked examples section ({row_count} case(s))",
                        "file_path": None,
                        "raw_text": raw_sec[:2000],
                        "row_count": row_count,
                        "worked_examples_by_symbol": sym_map,
                    })
                ln_idx = j
            else:
                ln_idx += 1

        # (b) External .json / .jsonl / .csv data file paths
        seen_paths: Set[str] = set()
        for pm in _EXT_DATA_FILE_RE.finditer(src):
            fp = pm.group(1).strip()
            if not fp or fp in seen_paths:
                continue
            seen_paths.add(fp)
            fmt = Path(fp).suffix.lstrip(".").lower() or "json"
            sym_map: Dict[str, List[Dict[str, Any]]] = {}
            row_count = 0
            raw_preview = ""
            readable = False
            try:
                p = Path(fp)
                if p.is_file():
                    raw_preview = p.read_text(encoding="utf-8", errors="replace")[:524288]
                    readable = True
                    sym_map, row_count, _ = _parse_structured_text_cases(raw_preview, fmt)
            except OSError:
                readable = False
            slug = _alloc_slug(f"file_{Path(fp).stem}")
            _merge_sym_map(sym_map)
            status_note = f"{row_count} row(s)" if readable else "referenced path"
            artifacts.append({
                "node_id": f"@rcg/input_analysis/data/{slug}",
                "name": slug,
                "kind": "external_file",
                "format": fmt,
                "description": f"External {fmt} data file {fp} ({status_note})",
                "file_path": fp,
                "raw_text": raw_preview[:2000],
                "row_count": row_count,
                "worked_examples_by_symbol": sym_map,
            })

        return artifacts, aggregated

    @staticmethod
    def _extract_overview_and_concepts(
        task_spec: str,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Tuple[str, str]]]:
        """Deterministically extract overview, named concepts, glossary pairs, and isolated data artifacts."""
        data_artifacts, worked_examples_by_symbol = M1InputAnalysisModule._extract_verbatim_data_artifacts(task_spec)
        data_raw_bodies = {str(a.get("raw_text") or "").strip() for a in data_artifacts if a.get("kind") == "inline_data" and a.get("raw_text")}
        cleaned_spec = _FENCED_BLOCK_RE.sub(
            lambda m: "" if (m.group(2) or "").strip()[:2000] in data_raw_bodies else m.group(0),
            task_spec or "",
        )
        lines = cleaned_spec.splitlines()
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        entrypoints = _extract_entrypoints(cleaned_spec)

        requirements: List[str] = []
        concepts: List[Dict[str, Any]] = []
        glossary_pairs: List[Tuple[str, str]] = []
        seen_terms: Set[str] = set()
        used_slugs: Set[str] = set()

        def _unique_slug(raw: str) -> str:
            base = _slugify_concept(raw)
            cand = base
            idx = 2
            while cand in used_slugs:
                cand = f"{base}_{idx}"
                idx += 1
            used_slugs.add(cand)
            return cand

        def _finalize_heading(heading_rec: Optional[Dict[str, Any]]) -> None:
            if heading_rec is None:
                return
            lbl_low = str(heading_rec.get("title") or "").lower()
            grounded = (
                "rule" in lbl_low
                or "contract" in lbl_low
                or _has_spec_grounding(str(heading_rec.get("definition") or ""))
            )
            heading_rec["source_kind"] = "spec_axiom" if grounded else "partial_sub_node"
            heading_rec["is_spec_locked"] = grounded
            concepts.append(heading_rec)

        current_heading: Optional[Dict[str, Any]] = None
        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                continue

            h_match = _HEADING_RE.match(raw_line)
            n_match = _NUMBERED_SEC_RE.match(raw_line) if not h_match else None
            s_match = _SYMBOL_DEF_RE.match(raw_line)
            d_match = _DEFINE_LINE_RE.match(raw_line)
            r_match = _RULE_LINE_RE.match(raw_line)

            if h_match or n_match:
                _finalize_heading(current_heading)
                heading_label = (h_match.group(2) if h_match else n_match.group(2)).strip()
                slug = _unique_slug(heading_label)
                current_heading = {
                    "node_id": f"@rcg/input_analysis/concept/{slug}",
                    "slug": slug,
                    "name": slug,
                    "title": heading_label,
                    "designation": "grouping",
                    "definition": stripped,
                    "contract_signature": "",
                    "source_kind": "spec_axiom" if "rule" in heading_label.lower() or "contract" in heading_label.lower() else "partial_sub_node",
                    "is_spec_locked": ("rule" in heading_label.lower() or "contract" in heading_label.lower()),
                }
                continue

            if current_heading is not None:
                current_heading["definition"] = f"{current_heading['definition']}\n{stripped}"

            if d_match:
                sym_name, sym_body = d_match.group(1), d_match.group(2).strip()
                slug = _unique_slug(sym_name)
                body_low = sym_body.lower()
                desig = "code (class)" if any(k in body_low for k in ("exception", "subclass", "class ")) else "code (function)"
                sig_m = re.search(rf"({re.escape(sym_name)}\([^)]*\)(?:\s*->\s*[^.\n`]+)?)", sym_body)
                concepts.append({
                    "node_id": f"@rcg/input_analysis/concept/{slug}",
                    "slug": slug,
                    "name": slug,
                    "title": sym_name,
                    "designation": desig,
                    "definition": stripped,
                    "contract_signature": sig_m.group(1).strip() if sig_m else stripped,
                    "source_kind": "spec_axiom",
                    "is_spec_locked": True,
                })
                if sym_name.lower() not in seen_terms:
                    seen_terms.add(sym_name.lower())
                    glossary_pairs.append((sym_name, sym_body))

            if s_match:
                kind_kw, sym_name, sym_sig = s_match.group(1), s_match.group(2), (s_match.group(3) or "")
                slug = _unique_slug(sym_name)
                desig = "code (class)" if kind_kw == "class" else "code (function)"
                concepts.append({
                    "node_id": f"@rcg/input_analysis/concept/{slug}",
                    "slug": slug,
                    "name": slug,
                    "title": sym_name,
                    "designation": desig,
                    "definition": stripped,
                    "contract_signature": f"{kind_kw} {sym_name}{sym_sig}".strip(),
                    "source_kind": "callable_profile",
                    "is_spec_locked": True,
                })
                if sym_name.lower() not in seen_terms:
                    seen_terms.add(sym_name.lower())
                    glossary_pairs.append((sym_name, stripped))

            if r_match:
                rule_kind, rule_body = r_match.group(1).strip(), r_match.group(2).strip()
                requirements.append(stripped)
                slug = _unique_slug(f"{rule_kind}_{len(concepts) + 1}")
                concepts.append({
                    "node_id": f"@rcg/input_analysis/concept/{slug}",
                    "slug": slug,
                    "name": slug,
                    "title": f"{rule_kind}: {rule_body}",
                    "designation": "co-node",
                    "definition": stripped,
                    "contract_signature": rule_body,
                    "source_kind": "spec_axiom",
                    "is_spec_locked": True,
                })
            elif stripped.startswith(("-", "*")) or re.search(r"\b(?:must|shall|require[sd]?|invariant|never|always)\b", stripped, re.IGNORECASE):
                requirements.append(stripped.lstrip("-* ").strip())

            g_match = _GLOSSARY_COLON_RE.match(raw_line)
            if g_match:
                term = next((g for g in (g_match.group(1), g_match.group(2), g_match.group(3)) if g), "").strip()
                defn = g_match.group(4).strip()
                if term and defn and term.lower() not in seen_terms and term.lower() not in _STOP_TOKENS:
                    seen_terms.add(term.lower())
                    glossary_pairs.append((term, defn))

        _finalize_heading(current_heading)

        heading_line = next((ln for ln in non_empty if _HEADING_RE.match(ln)), "")
        objective_line = next((ln for ln in non_empty if not _OBJECTIVE_SKIP_RE.match(ln)), "")
        if heading_line:
            title = _truncate_title(heading_line, 80)
        elif objective_line:
            title = _truncate_title(objective_line, 80)
        elif entrypoints:
            title = _truncate_title(f"Specification defining {', '.join(entrypoints)}", 80)
        elif non_empty:
            title = _truncate_title(non_empty[0], 80)
        else:
            title = "Untitled Task Specification"

        if not concepts:
            slug = _unique_slug("primary_task_contract")
            fallback_grounded = bool(requirements) or bool(entrypoints) or _has_spec_grounding(task_spec or "")
            concepts.append({
                "node_id": f"@rcg/input_analysis/concept/{slug}",
                "slug": slug,
                "name": slug,
                "title": title,
                "designation": "grouping",
                "definition": task_spec,
                "contract_signature": "",
                "source_kind": "spec_axiom" if fallback_grounded else "partial_sub_node",
                "is_spec_locked": fallback_grounded,
            })

        overview = {
            "title": title,
            "summary": task_spec,
            "requirements": list(dict.fromkeys(requirements)),
            "entrypoints": entrypoints,
            "concept_count": len(concepts),
            "data_artifacts": data_artifacts,
            "worked_examples_by_symbol": worked_examples_by_symbol,
        }
        return overview, concepts, glossary_pairs

    def analyze(
        self,
        task_spec: str,
        backend: Any,
        bridge: TwoRCGBridge,
        prior_rcg_summary: str = "",
        force_recompute: bool = False,
        logistics_bus: Any = None,
        write_rcg1: bool = True,
    ) -> Dict[str, Any]:
        """Analyze full untruncated task_spec, build 7-axis certainty, RCG 1/2 graphs, and optional M2 handoff."""
        rcg_ee.assert_lexical_purity(task_spec, context_label="M1InputAnalysisModule.task_spec")
        spec_sha = hashlib.sha256(task_spec.encode("utf-8")).hexdigest()
        cfg_sha = hashlib.sha256(
            f"{self.trinity.service.section_size}|{self.trinity.service.local_depth}|{self.trinity.service.pyramid_basis}|{prior_rcg_summary}".encode("utf-8")
        ).hexdigest()
        key = (bridge.model_id, bridge.session_epoch, spec_sha, cfg_sha)

        cached = self._replay_cache.get(key)
        if not force_recompute and cached is not None:
            apex_id = cached["apex_handle"].latent_id
            local_h = getattr(backend, "local_handles", {}) or {}
            store = getattr(backend, "latent_store", {}) or {}
            if apex_id in local_h or apex_id in store:
                return {**cached, "cache_hit": True}

        overview, concept_nodes, glossary_pairs = self._extract_overview_and_concepts(task_spec)
        data_artifacts: List[Dict[str, Any]] = list(overview.get("data_artifacts") or [])
        worked_examples_by_symbol: Dict[str, List[Dict[str, Any]]] = dict(overview.get("worked_examples_by_symbol") or {})
        registered_glossary_terms: List[Dict[str, Any]] = []
        for term, defn in glossary_pairs:
            if _is_lexical_pure(f"{term} {defn}"):
                try:
                    registered_glossary_terms.append(
                        bridge.register_glossary_term(
                            term,
                            defn,
                            backend=backend,
                            scope_node_id="@rcg/global",
                            source_node_id="@rcg/input_analysis",
                        )
                    )
                except TypeError:
                    registered_glossary_terms.append(bridge.register_glossary_term(term, defn, backend=backend))
        registered_data_artifacts: List[Dict[str, Any]] = []
        for art in data_artifacts:
            registered_data_artifacts.append(bridge.register_data_artifact(art, backend=None))

        scan = bridge.scan_input_glossary_and_rcg_matches(task_spec, backend=backend)
        trinity_out = self.trinity.step(
            task_spec,
            backend,
            state_text=f"M1 state: matched_nodes={len(scan['matched_node_ids'])} concepts={len(concept_nodes)}",
            context_text=f"M1 glossary_hits={len(scan['glossary_matches'])} rcg_refs={len(scan['rcg_refs'])}",
            prior_rcg_summary=prior_rcg_summary,
            prior_latent_ids=scan["latent_ids"],
            bridge=bridge,
        )

        spec_grounded = bool(overview["requirements"]) or bool(overview["entrypoints"]) or _has_spec_grounding(task_spec)
        overview_cert = evaluate_multi_axis_input_certainty(
            "spec_axiom" if spec_grounded else "partial_sub_node",
            source_node_id="@rcg/input_analysis/overview",
            focal_node_id="@rcg/input_analysis/overview",
            circuit=bridge.circuit,
            is_spec_locked=spec_grounded,
            statement_text=task_spec,
            current_commit_sha=bridge.current_commit_sha,
        )

        svc_res: LosslessPyramidResult = trinity_out["core_results"]["service"]
        concept_ids = [c["node_id"] for c in concept_nodes]
        section_ids = [f"@rcg/input_analysis/section_{i}" for i in range(len(svc_res.sections))]

        concept_certs: List[Dict[str, Any]] = []
        concept_specs: List[PlanPlanNodeSpec] = []
        for c in concept_nodes:
            c_cert = evaluate_multi_axis_input_certainty(
                c.get("source_kind", "partial_sub_node"),
                source_node_id=c["node_id"],
                focal_node_id="@rcg/input_analysis/overview",
                circuit=bridge.circuit,
                is_spec_locked=bool(c.get("is_spec_locked", False)),
                statement_text=c["definition"],
                current_commit_sha=bridge.current_commit_sha,
            )
            concept_certs.append(asdict(c_cert))
            concept_specs.append(
                PlanPlanNodeSpec(
                    node_id=c["node_id"],
                    name=c["name"],
                    level=2,
                    designation=c["designation"],
                    in_file=True,
                    super_node_id="@rcg/input_analysis/overview",
                    definition=c["definition"],
                    contract_signature=c.get("contract_signature", ""),
                    certainty_u=c_cert.composite_u,
                )
            )

        section_certs: List[Dict[str, Any]] = []
        section_specs: List[PlanPlanNodeSpec] = []
        for i, sec in enumerate(svc_res.sections):
            sid = section_ids[i]
            sec_grounded = _has_spec_grounding(sec)
            s_cert = evaluate_multi_axis_input_certainty(
                "spec_axiom" if sec_grounded else "partial_sub_node",
                source_node_id=sid,
                focal_node_id="@rcg/input_analysis/overview",
                circuit=bridge.circuit,
                is_spec_locked=sec_grounded,
                statement_text=sec,
                current_commit_sha=bridge.current_commit_sha,
            )
            section_certs.append(asdict(s_cert))
            section_specs.append(
                PlanPlanNodeSpec(
                    node_id=sid,
                    name=f"section_{i}",
                    level=2,
                    designation="code (module)",
                    in_file=True,
                    super_node_id="@rcg/input_analysis/overview",
                    definition=sec,
                    certainty_u=s_cert.composite_u,
                )
            )

        all_u = [overview_cert.composite_u] + [c["composite_u"] for c in concept_certs] + [s["composite_u"] for s in section_certs]
        input_certainty = {
            "mean_composite_u": round(sum(all_u) / max(1, len(all_u)), 4),
            "min_composite_u": round(min(all_u), 4),
            "max_composite_u": round(max(all_u), 4),
            "overview": asdict(overview_cert),
            "concepts": concept_certs,
            "sections": section_certs,
        }

        apex_spec = PlanPlanNodeSpec(
            node_id="@rcg/input_analysis/apex",
            name="input_analysis_apex",
            level=0,
            designation="grouping",
            super_node_id=None,
            sub_node_ids=["@rcg/input_analysis/overview"],
            definition=f"Input analysis apex for: {overview['title']}",
            certainty_u=overview_cert.composite_u,
        )
        overview_spec = PlanPlanNodeSpec(
            node_id="@rcg/input_analysis/overview",
            name="input_analysis_overview",
            level=1,
            designation="grouping",
            super_node_id="@rcg/input_analysis/apex",
            sub_node_ids=[*concept_ids, *section_ids],
            definition=task_spec,
            contract_signature="; ".join(overview["entrypoints"][:6]),
            certainty_u=overview_cert.composite_u,
        )

        all_m1_specs = [apex_spec, overview_spec, *concept_specs, *section_specs]
        for spec in all_m1_specs:
            bridge.translate_node_to_rcg2(spec, backend)

        registered_connectors: List[Dict[str, str]] = []

        def _bind_conn(slug: str, src: str, dst: str) -> None:
            b = bridge.connector_registry.bind(slug, src, dst, commit_epoch=bridge.current_commit_sha)
            registered_connectors.append({"connector_id": b.connector_id, "src": src, "dst": dst})

        _bind_conn("sub_node_of", "@rcg/input_analysis/overview", "@rcg/input_analysis/apex")
        for c_spec in concept_specs:
            _bind_conn("sub_node_of", c_spec.node_id, "@rcg/input_analysis/overview")
            edge_slug = "guards_reachability_of" if c_spec.designation == "co-node" else "defines_to_uses_var"
            for s_spec in section_specs:
                _bind_conn(edge_slug, c_spec.node_id, s_spec.node_id)
        for s_spec in section_specs:
            _bind_conn("sub_node_of", s_spec.node_id, "@rcg/input_analysis/overview")
        bridge.persist_connector_registry()

        rcg1_plan_path: Optional[Path] = None
        if write_rcg1:
            rcg1_plan_path = bridge.write_rcg1_planplan_tree(all_m1_specs, plan_subdir="Planning")

        data_artifact_ids = [str(a["node_id"]) for a in data_artifacts if isinstance(a, dict) and a.get("node_id")]
        handoff_message: Optional[Dict[str, Any]] = None
        if logistics_bus is not None:
            handoff_payload: Dict[str, Any] = {
                "overview": overview,
                "concept_ids": concept_ids,
                "section_ids": section_ids,
                "input_certainty": {
                    "mean_composite_u": input_certainty["mean_composite_u"],
                    "rung_band": overview_cert.rung_band,
                    "action_directive": overview_cert.action_directive,
                },
                "task_spec_chars": len(task_spec),
            }
            if data_artifacts:
                handoff_payload["data_artifacts"] = data_artifacts
            if worked_examples_by_symbol:
                handoff_payload["worked_examples_by_symbol"] = worked_examples_by_symbol
            msg = logistics_bus.route_and_send(
                sender=MODULE_M1,
                candidate_receiver=MODULE_M2,
                kind="m1_handoff",
                rcg_links=["@rcg/input_analysis/overview", *concept_ids, *data_artifact_ids],
                payload=handoff_payload,
                plain_summary=(
                    f"Input analysis completed for '{overview['title']}' with "
                    f"{len(concept_nodes)} concept nodes and mean certainty {input_certainty['mean_composite_u']:.2f}."
                ),
                urgency_llm=0.85,
                section_text=task_spec,
            )
            handoff_message = msg.to_dict()

        result = {
            "cache_hit": False,
            "scan": scan,
            "apex_handle": trinity_out["apex_handle"],
            "leaf_handles": trinity_out["leaf_handles"],
            "core_results": trinity_out["core_results"],
            "task_spec_full": task_spec,
            "task_spec_chars": len(task_spec),
            "overview": overview,
            "concept_nodes": concept_nodes,
            "data_artifacts": data_artifacts,
            "worked_examples_by_symbol": worked_examples_by_symbol,
            "registered_data_artifacts": registered_data_artifacts,
            "input_certainty": input_certainty,
            "registered_glossary_terms": registered_glossary_terms,
            "registered_connectors": registered_connectors,
            "rcg1_plan_path": str(rcg1_plan_path) if rcg1_plan_path is not None else None,
            "handoff_message": handoff_message,
        }
        self._replay_cache[key] = result
        return dict(result)


class M2OperationsCoordinatingModule:
    """M2 Operations Coordinator: ChronologyInertGate + hidden ETA + Global-Up/Down liaisons."""

    LIAISON_NAMES = ("coder_liaison", "lab_liaison", "output_liaison")
    _LIAISON_TARGETS: Dict[str, str] = {
        "coder_liaison": MODULE_M3,
        "lab_liaison": MODULE_M4,
        "output_liaison": MODULE_M5,
    }

    def __init__(
        self,
        liaison_local_depth: int = 0,
        allow_single_local_layer: bool = False,
        min_chronology_runs: int = 8,
    ) -> None:
        max_allowed = 1 if allow_single_local_layer else 0
        if liaison_local_depth < 0 or liaison_local_depth > max_allowed:
            raise ValueError(
                f"M2 liaisons must run Global Up/Down only (local_depth <= {max_allowed}), got {liaison_local_depth}"
            )
        self.chronology_gate = rcg_ee.ChronologyInertGate(
            name="m2_eta_chronology",
            min_runs=max(1, int(min_chronology_runs)),
        )
        self._last_base_build = 4.0
        self._last_base_debug = 2.0
        self._hidden_budget_ledger: Dict[str, Any] = {
            "eta_build": 0.0,
            "eta_debug": 0.0,
            "buffer": 0.0,
            "gate_g": 0.0,
            "turns_elapsed": 0,
            "overrun_escalated": False,
        }
        self.liaisons: Dict[str, LosslessMultiBasisPyramid] = {
            name: LosslessMultiBasisPyramid(
                section_size=480,
                local_depth=int(liaison_local_depth),
                pyramid_basis="2d",
                module_identity=CANONICAL_MODULE_IDENTITIES.get(name, f"operations_coordinating.{name}"),
                recurrent_steps=2,
                tag_prefix=f"operations_coordinating.{name}",
            )
            for name in self.LIAISON_NAMES
        }

    def get_hidden_budget_snapshot(self) -> Dict[str, Any]:
        """Return a read-only copy of hidden ETA telemetry for M2/MindsEye (never M3)."""
        return dict(self._hidden_budget_ledger)

    def update_hidden_eta(self, base_build: float, base_debug: float, learned_delta: float = 1.5) -> None:
        """Compute hidden (eta_build, eta_debug, buffer) via ChronologyInertGate (g == 0.0 until verified)."""
        self._last_base_build = float(base_build)
        self._last_base_debug = float(base_debug)
        g = float(self.chronology_gate.gate)
        eta_build = self.chronology_gate.apply(base_build, learned_delta)
        eta_debug = self.chronology_gate.apply(base_debug, learned_delta * 0.5)
        self._hidden_budget_ledger = {
            "eta_build": round(eta_build, 4),
            "eta_debug": round(eta_debug, 4),
            "buffer": round(0.15 * (eta_build + eta_debug), 4),
            "gate_g": round(g, 6),
            "turns_elapsed": int(self._hidden_budget_ledger.get("turns_elapsed", 0)),
            "overrun_escalated": bool(self._hidden_budget_ledger.get("overrun_escalated", False)),
        }

    def record_cycle_telemetry(
        self,
        *,
        turns_elapsed: int,
        snr_delta: float = 0.0,
        base_build: Optional[float] = None,
        base_debug: Optional[float] = None,
        learned_delta: float = 1.5,
    ) -> Dict[str, Any]:
        """Advance chronology gate telemetry and recompute hidden budget overrun status."""
        self.chronology_gate.observe_run(snr_delta)
        b_build = float(base_build) if base_build is not None else self._last_base_build
        b_debug = float(base_debug) if base_debug is not None else self._last_base_debug
        self.update_hidden_eta(b_build, b_debug, learned_delta=learned_delta)
        self._hidden_budget_ledger["turns_elapsed"] = int(turns_elapsed)
        total_budget = (
            self._hidden_budget_ledger["eta_build"]
            + self._hidden_budget_ledger["eta_debug"]
            + self._hidden_budget_ledger["buffer"]
        )
        overrun = int(turns_elapsed) > total_budget
        return {
            "recorded_runs": self.chronology_gate.recorded_runs,
            "gate_g": self.chronology_gate.gate,
            "turns_elapsed": int(turns_elapsed),
            "total_budget": round(total_budget, 4),
            "overrun": overrun,
        }

    def plan_and_dispatch(
        self,
        m1_result: Dict[str, Any],
        active_liaisons: Sequence[str],
        backend: Any,
        *,
        base_build_eta: float = 4.0,
        base_debug_eta: float = 2.0,
        logistics_bus: Any = None,
        turns_elapsed: int = 0,
        escalation_reason: str = "",
        bridge: Any = None,
    ) -> Dict[str, Any]:
        """Triage M1 output, selectively wake Global-Up/Down liaisons, and emit ETA-safe work orders."""
        self.update_hidden_eta(base_build_eta, base_debug_eta)
        self._hidden_budget_ledger["turns_elapsed"] = int(turns_elapsed)
        total_budget = (
            self._hidden_budget_ledger["eta_build"]
            + self._hidden_budget_ledger["eta_debug"]
            + self._hidden_budget_ledger["buffer"]
        )
        overrun = int(turns_elapsed) > total_budget

        overview = dict(m1_result.get("overview") or {})
        concept_nodes = list(m1_result.get("concept_nodes") or [])
        input_certainty = dict(m1_result.get("input_certainty") or {})
        mean_u = float(input_certainty.get("mean_composite_u", 0.65))
        clarify_needed = mean_u < 0.45

        concept_handles = [c["node_id"] for c in concept_nodes if isinstance(c, dict) and "node_id" in c]
        rcg_handles = ["@rcg/input_analysis/apex", "@rcg/input_analysis/overview", *concept_handles]

        svc_res: LosslessPyramidResult = m1_result["core_results"]["service"]
        triage = {
            "title": overview.get("title", "Task"),
            "concept_count": len(concept_nodes),
            "section_count": len(svc_res.sections),
            "mean_composite_u": round(mean_u, 4),
            "clarify_needed": clarify_needed,
            "rcg_handles": rcg_handles,
        }

        dispatched: Dict[str, Dict[str, Any]] = {}
        work_orders: Dict[str, Dict[str, Any]] = {}
        messages: List[Dict[str, Any]] = []

        for name in active_liaisons:
            if name not in self.liaisons:
                raise ValueError(f"Unknown M2 liaison {name!r}; expected one of {self.LIAISON_NAMES}")

            if name == "coder_liaison":
                raw_order: Dict[str, Any] = {
                    "target": MODULE_M3,
                    "title": triage["title"],
                    "objective": "Implement verified solution matching RCG concept contracts.",
                    "requirements": list(overview.get("requirements", []))[:8],
                    "entrypoints": list(overview.get("entrypoints", []))[:8],
                    "rcg_handles": rcg_handles,
                }
                work_order, _ = strip_eta_from_payload(raw_order)
                plain_summary, _ = strip_eta_from_text(
                    f"Builder work order for '{triage['title']}' covering {len(concept_handles)} concepts."
                )
                raw_brief, _ = strip_eta_from_text(
                    f"Implementation brief for {triage['title']}: "
                    f"cover {len(svc_res.sections)} specification sections and {len(concept_handles)} defined components."
                )
                brief = raw_brief
            elif name == "lab_liaison":
                work_order = {
                    "target": MODULE_M4,
                    "title": triage["title"],
                    "objective": "Verify builder output with Rung-0 checks and falsification tests.",
                    "mean_certainty_u": triage["mean_composite_u"],
                    "rcg_handles": rcg_handles,
                }
                plain_summary = (
                    f"Testing Lab work order for '{triage['title']}' "
                    f"(mean certainty {triage['mean_composite_u']:.2f})."
                )
                brief = (
                    f"Verification brief for {triage['title']}: "
                    f"check implementation against specification tests (confidence score {triage['mean_composite_u']:.2f})."
                )
            else:
                work_order = {
                    "target": MODULE_M5,
                    "title": triage["title"],
                    "objective": "Assemble final delivery package and partial-progress delivery report if escalated.",
                    "overrun": overrun,
                    "turns_elapsed": int(turns_elapsed),
                    "escalation_reason": escalation_reason,
                    "rcg_handles": rcg_handles,
                }
                plain_summary = (
                    f"Final Delivery work order for '{triage['title']}'"
                    + (f" (escalated: {escalation_reason})" if escalation_reason else ".")
                )
                brief = (
                    f"Delivery brief for {triage['title']}: "
                    + (
                        f"escalated after turn limit ({escalation_reason})."
                        if overrun and escalation_reason
                        else (
                            "escalated after turn limit; compile verified progress report."
                            if overrun
                            else "assemble final verified delivery package."
                        )
                    )
                )

            rcg_ee.assert_lexical_purity(brief, context_label=f"M2.{name}.brief")
            pyr = self.liaisons[name]
            l_res = pyr.forward(brief, backend, bridge=bridge)
            dispatched[name] = {
                "liaison": name,
                "woken": True,
                "local_depth_used": l_res.local_depth_used,
                "apex_latent_id": l_res.apex_handle.latent_id,
                "leaf_latent_ids": [h.latent_id for h in l_res.leaf_handles],
            }
            work_orders[name] = work_order

            if logistics_bus is not None:
                msg = logistics_bus.route_and_send(
                    sender=MODULE_M2,
                    candidate_receiver=self._LIAISON_TARGETS[name],
                    liaison=name,
                    kind="work_order",
                    payload=work_order,
                    rcg_links=rcg_handles,
                    plain_summary=plain_summary,
                    urgency_llm=0.9,
                )
                messages.append(msg.to_dict())

        if clarify_needed and logistics_bus is not None:
            c_msg = logistics_bus.route_and_send(
                sender=MODULE_M2,
                candidate_receiver=MODULE_M1,
                kind="clarify_request",
                payload={
                    "reason": "Low 7-axis input certainty requires specification clarification.",
                    "mean_composite_u": triage["mean_composite_u"],
                    "rcg_handles": rcg_handles,
                },
                rcg_links=["@rcg/input_analysis/overview"],
                plain_summary=(
                    f"Coordinator requested clarification from Input Module (mean certainty {mean_u:.2f} < 0.45)."
                ),
                urgency_llm=0.88,
            )
            messages.append(c_msg.to_dict())

        return {
            "active_liaisons": list(active_liaisons),
            "dormant_liaisons": [n for n in self.LIAISON_NAMES if n not in active_liaisons],
            "dispatched": dispatched,
            "chronology_gate_g": self.chronology_gate.gate,
            "triage": triage,
            "work_orders": work_orders,
            "messages": messages,
            "overrun": overrun,
            "clarify_needed": clarify_needed,
        }

    def check_and_escalate_if_overrun(
        self,
        m1_result: Dict[str, Any],
        backend: Any,
        *,
        turns_elapsed: int,
        solved_nodes: Sequence[str],
        open_nodes: Sequence[str],
        logistics_bus: Any = None,
        reason: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Wake output_liaison -> final_delivery if turns_elapsed exceeds hidden ETA budget + buffer."""
        self._hidden_budget_ledger["turns_elapsed"] = int(turns_elapsed)
        total_budget = (
            self._hidden_budget_ledger["eta_build"]
            + self._hidden_budget_ledger["eta_debug"]
            + self._hidden_budget_ledger["buffer"]
        )
        if int(turns_elapsed) <= total_budget:
            return None

        self._hidden_budget_ledger["overrun_escalated"] = True
        eff_reason = reason.strip() or (
            f"Turn budget overrun ({turns_elapsed} > {total_budget:.2f}); "
            f"solved={len(solved_nodes)}, open={len(open_nodes)}."
        )
        out = self.plan_and_dispatch(
            m1_result,
            ["output_liaison"],
            backend,
            base_build_eta=self._last_base_build,
            base_debug_eta=self._last_base_debug,
            logistics_bus=logistics_bus,
            turns_elapsed=turns_elapsed,
            escalation_reason=eff_reason,
        )
        out["solved_nodes"] = list(solved_nodes)
        out["open_nodes"] = list(open_nodes)
        out["escalation_reason"] = eff_reason
        return out
