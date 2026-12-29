"""Canonical Multi-Basis Lossless Pyramid + Trinity + M1/M2 in 48-Layer Latent-ese."""

from __future__ import annotations

import hashlib
import math
import os
import re
import sys
import time
import urllib.error
from dataclasses import dataclass, field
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


def unified_up_instruction(module_identity: str = "", stage_label: str = "") -> str:
    """Return lexical-pure Unified UP instruction preserving super_node/sub_node/co-node terms."""
    id_line = f"Module Identity: {module_identity}\n" if module_identity else ""
    stage_note = f"Stage: {stage_label}. " if stage_label else ""
    instr = (
        f"{id_line}{stage_note}"
        "Abstract the provided sub_node and co-node sections into one dense enclosing super_node "
        "latent representation. Preserve exact rules, cross-section couplings, constants, operators, "
        "exceptions, and signatures directly without narrative filler."
    )
    rcg_ee.assert_lexical_purity(instr, context_label="unified_up_instruction")
    return instr


def unified_down_instruction(module_identity: str = "", stage_label: str = "") -> str:
    """Return lexical-pure Unified DOWN instruction preserving enclosing super_node context."""
    id_line = f"Module Identity: {module_identity}\n" if module_identity else ""
    stage_note = f"Stage: {stage_label}. " if stage_label else ""
    instr = (
        f"{id_line}{stage_note}"
        "Update the target sub_node latent state using broader context from the enclosing super_node "
        "and aligned co-node neighbors. Preserve all verified rules, constants, operators, exceptions, "
        "and signatures in the target sub_node while pulling in relevant constraints."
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
    """Wrap a split section in the invariant Module Identity + Unified UP leaf template form."""
    rcg_ee.assert_lexical_purity(section_text, context_label=f"leaf_section[{section_idx}]")
    rcg_ee.assert_lexical_purity(module_identity, context_label="module_identity")
    prior_blk = f"PRIOR RCG & GLOSSARY CONTEXT:\n{prior_rcg_summary.strip()}\n\n" if prior_rcg_summary.strip() else ""
    return (
        f"Module Identity: {module_identity or 'trinity.service'}\n"
        f"Leaf Slot: sub_node {section_idx + 1} of {total_sections}\n"
        "Unified UP Projection Objective: Extract exact rules, constants, operators, exceptions, and signatures.\n"
        f"{prior_blk}--- SECTION CONTENT ---\n{section_text}"
    )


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
    ) -> None:
        if pyramid_basis not in self.VALID_BASES:
            raise ValueError(f"Unsupported pyramid_basis {pyramid_basis!r}; expected {self.VALID_BASES}")
        self.section_size = int(section_size)
        self.local_depth = max(0, int(local_depth))
        self.overlap_ratio = float(overlap_ratio)
        self.pyramid_basis = pyramid_basis
        self.module_identity = module_identity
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
    def _chunked_mix_batch(cls, backend: Any, ops: List[Dict[str, Any]], max_chunk_ops: int = 8) -> List[Any]:
        if not ops:
            return []
        chunk = max(1, int(max_chunk_ops))
        if len(ops) <= chunk:
            return list(cls._retry_transient_backend_call(lambda: backend.mix_batch(ops)))
        out: List[Any] = []
        for idx in range(0, len(ops), chunk):
            batch = ops[idx : idx + chunk]
            out.extend(cls._retry_transient_backend_call(lambda b=batch: backend.mix_batch(b)))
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
    ) -> LosslessPyramidResult:
        """Execute multi-basis 48-layer KV Pyramid forward + downward pass."""
        t0 = time.perf_counter()
        sections = slice_half_lapped_sections(text, self.section_size, self.overlap_ratio)
        templated = [
            format_templated_leaf_section(sec, i, len(sections), self.module_identity, prior_rcg_summary)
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
            [{"text": tmpl, "tag": f"{self.module_identity or 'pyr'}.L0[{i}]"} for i, tmpl in enumerate(templated)],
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

        if prior_latent_ids:
            live_map = getattr(backend, "local_handles", {}) or {}
            prior_handles = [live_map[lid] for lid in prior_latent_ids if lid in live_map]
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
                format_templated_leaf_section(sec, j, len(ev_secs), f"{self.module_identity}.evidence", prior_rcg_summary)
                for j, sec in enumerate(ev_secs)
            ]
            ev_handles = self._chunked_encode_batch(
                backend,
                [{"text": tmpl, "tag": f"{self.module_identity or 'pyr'}.EV[{j}]"} for j, tmpl in enumerate(ev_tmpl)],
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
        self.state = LosslessMultiBasisPyramid(
            section_size=max(320, section_size),
            local_depth=0,
            overlap_ratio=overlap_ratio,
            pyramid_basis="2d",
            module_identity=f"{self.module_name}.state",
            recurrent_steps=recurrent_steps,
        )
        self.context = LosslessMultiBasisPyramid(
            section_size=max(320, section_size),
            local_depth=0,
            overlap_ratio=overlap_ratio,
            pyramid_basis="2d",
            module_identity=f"{self.module_name}.context",
            recurrent_steps=recurrent_steps,
        )
        self.service = LosslessMultiBasisPyramid(
            section_size=section_size,
            local_depth=local_depth,
            overlap_ratio=overlap_ratio,
            pyramid_basis=pyramid_basis,
            module_identity=f"{self.module_name}.service",
            recurrent_steps=recurrent_steps,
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
    ) -> Dict[str, Any]:
        """Run State, Context, and Service Cores and return 48-layer apex + leaf handles."""
        st_res = self.state.forward(state_text, backend, prior_rcg_summary=prior_rcg_summary)
        ctx_res = self.context.forward(context_text, backend, prior_rcg_summary=prior_rcg_summary)
        svc_res = self.service.forward(
            service_text,
            backend,
            prior_rcg_summary=prior_rcg_summary,
            prior_latent_ids=prior_latent_ids,
            evidence_sections=evidence_sections,
        )
        return {
            "module_name": self.module_name,
            "apex_handle": svc_res.apex_handle,
            "leaf_handles": svc_res.leaf_handles,
            "core_results": {"state": st_res, "context": ctx_res, "service": svc_res},
        }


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

    def analyze(
        self,
        task_spec: str,
        backend: Any,
        bridge: TwoRCGBridge,
        prior_rcg_summary: str = "",
        force_recompute: bool = False,
    ) -> Dict[str, Any]:
        """Analyze task_spec once and replay in 0 backend calls on unchanged spec + session."""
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

        scan = bridge.scan_input_glossary_and_rcg_matches(task_spec, backend=backend)
        glossary_note = "; ".join(f"{m['term']}: {m['definition']}" for m in scan["glossary_matches"])
        combined_prior = "\n".join(x for x in (prior_rcg_summary, glossary_note) if x)
        trinity_out = self.trinity.step(
            task_spec,
            backend,
            state_text=f"M1 state: matched_nodes={len(scan['matched_node_ids'])}",
            context_text=f"M1 glossary_hits={len(scan['glossary_matches'])} rcg_refs={len(scan['rcg_refs'])}",
            prior_rcg_summary=combined_prior,
            prior_latent_ids=scan["latent_ids"],
        )

        # Register @rcg/input_analysis/apex and sections in RCG 2.
        apex_spec = PlanPlanNodeSpec(
            node_id="@rcg/input_analysis/apex",
            name="input_analysis_apex",
            level=0,
            designation="grouping",
            definition="Input analysis apex latent anchor.",
            certainty_u=0.72,
        )
        bridge.translate_node_to_rcg2(apex_spec, backend)
        svc_res: LosslessPyramidResult = trinity_out["core_results"]["service"]
        for i, sec in enumerate(svc_res.sections):
            sec_spec = PlanPlanNodeSpec(
                node_id=f"@rcg/input_analysis/section_{i}",
                name=f"section_{i}",
                level=1,
                designation="code (module)",
                in_file=True,
                super_node_id="@rcg/input_analysis/apex",
                definition=sec[:140],
                certainty_u=0.65,
            )
            bridge.translate_node_to_rcg2(sec_spec, backend)

        result = {
            "cache_hit": False,
            "scan": scan,
            "apex_handle": trinity_out["apex_handle"],
            "leaf_handles": trinity_out["leaf_handles"],
            "core_results": trinity_out["core_results"],
        }
        self._replay_cache[key] = result
        return dict(result)


class M2OperationsCoordinatingModule:
    """M2 Operations Coordinator: ChronologyInertGate + hidden ETA + Global-Up/Down liaisons."""

    LIAISON_NAMES = ("coder_liaison", "lab_liaison", "output_liaison")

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
        self._hidden_budget_ledger: Dict[str, Any] = {
            "eta_build": 0.0,
            "eta_debug": 0.0,
            "buffer": 0.0,
            "gate_g": 0.0,
        }
        self.liaisons: Dict[str, LosslessMultiBasisPyramid] = {
            name: LosslessMultiBasisPyramid(
                section_size=480,
                local_depth=int(liaison_local_depth),
                pyramid_basis="2d",
                module_identity=f"operations_coordinating.{name}",
                recurrent_steps=2,
            )
            for name in self.LIAISON_NAMES
        }

    def update_hidden_eta(self, base_build: float, base_debug: float, learned_delta: float = 1.5) -> None:
        """Compute hidden (eta_build, eta_debug, buffer) via ChronologyInertGate (g == 0.0 until verified)."""
        g = float(self.chronology_gate.gate)
        eta_build = self.chronology_gate.apply(base_build, learned_delta)
        eta_debug = self.chronology_gate.apply(base_debug, learned_delta * 0.5)
        self._hidden_budget_ledger = {
            "eta_build": round(eta_build, 4),
            "eta_debug": round(eta_debug, 4),
            "buffer": round(0.15 * (eta_build + eta_debug), 4),
            "gate_g": round(g, 6),
        }

    def plan_and_dispatch(
        self,
        m1_result: Dict[str, Any],
        active_liaisons: Sequence[str],
        backend: Any,
        *,
        base_build_eta: float = 4.0,
        base_debug_eta: float = 2.0,
    ) -> Dict[str, Any]:
        """Selectively wake requested Global-Up/Down liaisons without leaking hidden ETA."""
        self.update_hidden_eta(base_build_eta, base_debug_eta)
        dispatched: Dict[str, Dict[str, Any]] = {}
        svc_res: LosslessPyramidResult = m1_result["core_results"]["service"]
        brief = f"Coordinate {len(svc_res.sections)} input sections; apex={svc_res.apex_handle.latent_id}"

        for name in active_liaisons:
            if name not in self.liaisons:
                raise ValueError(f"Unknown M2 liaison {name!r}; expected one of {self.LIAISON_NAMES}")
            pyr = self.liaisons[name]
            l_res = pyr.forward(brief, backend)
            dispatched[name] = {
                "liaison": name,
                "woken": True,
                "local_depth_used": l_res.local_depth_used,
                "apex_latent_id": l_res.apex_handle.latent_id,
                "leaf_latent_ids": [h.latent_id for h in l_res.leaf_handles],
            }

        return {
            "active_liaisons": list(active_liaisons),
            "dormant_liaisons": [n for n in self.LIAISON_NAMES if n not in active_liaisons],
            "dispatched": dispatched,
            "chronology_gate_g": self.chronology_gate.gate,
        }
