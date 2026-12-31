"""Multi-basis 48-layer lossless KV Pyramid engine and canonical prompt templates.

Implements Pillar 2 (`module_arch.pyramid`, `[0_5_2_0]`):
- Deterministic line-boundary slicing (`slice_half_lapped_sections`)
- Canonical plain-English identities (`CANONICAL_MODULE_IDENTITIES`, `resolve_module_identity`)
- Verbatim `V6` (`unified_up_instruction`), `B3` (`unified_down_instruction`), and `E4b`
  (`format_templated_leaf_section`, `_merge_front_door_prior`) prompt templates
- `LosslessPyramidResult` and `LosslessMultiBasisPyramid` (`2d`, `block_3d`, `directed_3d`, `anchor_3d`)

Works both inside the full GraphModel repository and when mounted standalone with
only `module_arch/` + `protocol/`.
"""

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

# ---------------------------------------------------------------------------
# Optional Full-Repo Imports with Standalone Fallbacks
# ---------------------------------------------------------------------------

try:
    import rcg_epistemic_engine as _rcg_ee  # type: ignore[import-not-found]
except ImportError:
    _DEFAULT_DEPS = Path(
        os.environ.get("GRAPHMODEL_DEPS_DIR", "").strip()
        or str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs")
    )
    if _DEFAULT_DEPS.is_dir() and str(_DEFAULT_DEPS) not in sys.path:
        sys.path.insert(0, str(_DEFAULT_DEPS))
    try:
        import rcg_epistemic_engine as _rcg_ee  # type: ignore[import-not-found]
    except ImportError:
        _rcg_ee = None  # type: ignore[assignment]

_FORBIDDEN_LEXICAL_RE = re.compile(
    r"\b(parent|parents|child|children|sibling|siblings|ancestor|ancestors|"
    r"descendant|descendants|cousin|cousins|family|families|orphan|orphans|"
    r"dead|die|dies|died|kill|kills|killed)\b",
    re.IGNORECASE,
)


def assert_lexical_purity(text: str, context_label: str = "pyramid") -> None:
    """Raise ValueError if any forbidden socio-familial or mortal-lifecycle term appears."""
    if _rcg_ee is not None and hasattr(_rcg_ee, "assert_lexical_purity"):
        _rcg_ee.assert_lexical_purity(text, context_label=context_label)
        return
    css_pat = r"\bfont-fam" + r"ily\b"
    cleaned = re.sub(css_pat, "font_prop", str(text or ""), flags=re.IGNORECASE)
    match = _FORBIDDEN_LEXICAL_RE.search(cleaned)
    if match:
        raise ValueError(
            f"Lexical purity violation in {context_label}: forbidden term {match.group(0)!r}"
        )


def _import_active_circuit_sig_helpers():
    try:
        from ..rcg.active_circuit import compute_key_sig64 as _ck, cosine_sim as _cs  # type: ignore[import-not-found]
        return _ck, _cs
    except ImportError:
        pass
    try:
        from Research.pyramid_graph_model.rcg.active_circuit import compute_key_sig64 as _ck, cosine_sim as _cs  # type: ignore[import-not-found]
        return _ck, _cs
    except ImportError:
        pass
    try:
        from rcg.active_circuit import compute_key_sig64 as _ck, cosine_sim as _cs  # type: ignore[import-not-found]
        return _ck, _cs
    except ImportError:
        pass
    from Research.proto_graph_model.active_rcg_circuit import compute_key_sig64 as _ck, cosine_sim as _cs  # type: ignore[import-not-found]
    return _ck, _cs


try:
    compute_key_sig64, cosine_sim = _import_active_circuit_sig_helpers()
except ImportError:

    def _l2_normalize_64(vec: Sequence[float]) -> List[float]:
        raw = [float(vec[i]) if i < len(vec) else 0.0 for i in range(64)]
        norm_sq = sum(v * v for v in raw)
        if norm_sq <= 1e-12:
            return [0.0] * 64
        inv = 1.0 / math.sqrt(norm_sq)
        return [round(v * inv, 6) for v in raw]

    def compute_key_sig64(
        text: str,
        projection_matrix: Optional[Sequence[Sequence[float]]] = None,
    ) -> List[float]:
        """Deterministic 64-dim SHA-256 signature fallback for standalone execution."""
        acc = [0.0] * 64
        cleaned = str(text or "").strip().lower()
        if not cleaned:
            return acc
        tokens = [tok for tok in cleaned.replace("\n", " ").split(" ") if tok]
        features: List[str] = list(tokens[:128])
        compact = " ".join(tokens[:64])
        for i in range(max(0, len(compact) - 2)):
            features.append(compact[i : i + 3])
        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = digest[0] & 63
            sign = 1.0 if (digest[1] & 1) == 0 else -1.0
            acc[idx] += sign
        base = _l2_normalize_64(acc)
        if projection_matrix is None:
            return base
        out: List[float] = []
        for row in projection_matrix[:64]:
            val = sum(float(row[j]) * base[j] for j in range(min(64, len(row))))
            out.append(val)
        return _l2_normalize_64(out)

    def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
        """Cosine similarity over equal-length vectors."""
        n = min(len(a), len(b))
        if n == 0:
            return 0.0
        dot = sum(float(a[i]) * float(b[i]) for i in range(n))
        na = math.sqrt(sum(float(a[i]) * float(a[i]) for i in range(n)))
        nb = math.sqrt(sum(float(b[i]) * float(b[i]) for i in range(n)))
        return float(dot / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0


# ---------------------------------------------------------------------------
# Deterministic Half-Lapped Line-Boundary Slicing
# ---------------------------------------------------------------------------

_TECH_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_STOP_TOKENS: Set[str] = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "into",
    "when",
    "then",
    "else",
    "none",
    "true",
    "false",
    "return",
    "def",
    "class",
    "str",
    "int",
    "float",
    "bool",
    "list",
    "dict",
    "tuple",
    "set",
    "any",
    "optional",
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


def slice_half_lapped_sections(
    text: str,
    section_size: int = 480,
    overlap_ratio: float = 0.5,
) -> List[str]:
    """Slice text on line boundaries with half-lapped overlap."""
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


# ---------------------------------------------------------------------------
# Canonical Module Identities & Verbatim V6 / B3 / E4b Prompt Templates
# ---------------------------------------------------------------------------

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
    assert_lexical_purity(instr, context_label="unified_up_instruction")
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
    assert_lexical_purity(instr, context_label="unified_down_instruction")
    return instr


def format_templated_leaf_section(
    section_text: str,
    section_idx: int,
    total_sections: int,
    module_identity: str,
    prior_rcg_summary: str = "",
) -> str:
    """Wrap a split section in plain-English section framing with canonical E4b prior-notes header."""
    assert_lexical_purity(section_text, context_label=f"leaf_section[{section_idx}]")
    assert_lexical_purity(module_identity, context_label="module_identity")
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
        block_lines = [
            ln.strip()
            for ln in block.splitlines()
            if ln.strip() and ln.strip() not in skip_headers
        ]
        existing_lines = {ln.strip() for ln in prior_s.splitlines() if ln.strip()}
        new_lines = [ln for ln in block_lines if ln not in existing_lines]
        if not new_lines:
            merged_prior = prior_s
        elif prior_s.startswith(header) or prior_s.startswith(legacy_hdr):
            merged_prior = prior_s + "\n" + "\n".join(new_lines)
        else:
            merged_prior = f"{header}\n" + "\n".join(new_lines) + f"\n{prior_s}"
    elif block:
        merged_prior = block
    else:
        merged_prior = prior_s

    merged_lids: List[str] = []
    seen_lids: Set[str] = set()
    for lid in (*prior_latent_ids, *(front_door_scan.get("latent_ids") or ())):
        lid_s = str(lid)
        if lid_s and lid_s not in seen_lids:
            seen_lids.add(lid_s)
            merged_lids.append(lid_s)
    return merged_prior, merged_lids


def _extract_tech_tokens(text: str) -> Set[str]:
    return {t for t in _TECH_TOKEN_RE.findall(text or "") if t.lower() not in _STOP_TOKENS}


def _compute_pair_relevance(
    sec_i: str,
    sec_j: str,
    h_i: Any,
    h_j: Any,
) -> float:
    del h_i, h_j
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


# ---------------------------------------------------------------------------
# Pyramid Result & Multi-Basis Engine
# ---------------------------------------------------------------------------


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

    VALID_BASES: Tuple[str, ...] = ("2d", "block_3d", "directed_3d", "anchor_3d")
    _TRANSIENT_HTTP_CODES = frozenset({429, 502, 503, 504, 520, 522, 524})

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
            raise ValueError(
                f"Unsupported pyramid_basis {pyramid_basis!r}; expected {self.VALID_BASES}"
            )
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

    def build_mix_op(
        self,
        role: str,
        instruction: str,
        inputs: Sequence[Any],
        anchor: Any,
        recurrent_steps: Optional[int] = None,
        *,
        attention_gains: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Construct one standardized 48-layer mix_batch operation payload dictionary."""
        if not inputs:
            raise ValueError("build_mix_op requires a non-empty sequence of input KV handles")
        input_list = list(inputs)
        if attention_gains is not None and len(attention_gains) != len(input_list):
            raise ValueError(
                f"attention_gains length ({len(attention_gains)}) must match inputs ({len(input_list)})"
            )
        op: Dict[str, Any] = {
            "role": role,
            "instruction": instruction,
            "inputs": [h.latent_id for h in input_list],
            "anchor_id": anchor.latent_id,
            "max_vecs": 0,
            "recurrent_steps": int(recurrent_steps or self.recurrent_steps),
        }
        if attention_gains is not None:
            op["attention_gains"] = [float(g) for g in attention_gains]
        return op

    _mix_op = build_mix_op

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
    def _is_splittable_gateway_error(cls, exc: BaseException) -> bool:
        if isinstance(exc, urllib.error.HTTPError):
            return getattr(exc, "code", None) in cls._TRANSIENT_HTTP_CODES
        if isinstance(exc, (urllib.error.URLError, TimeoutError)):
            return True
        msg = str(exc or "").lower()
        return any(tok in msg for tok in (" 524", "524:", "504", "502", "timed out", "timeout"))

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
                return list(
                    cls._retry_transient_backend_call(
                        lambda: backend.encode_batch(sub_items, max_vecs=0)
                    )
                )
            except TypeError:
                return list(
                    cls._retry_transient_backend_call(lambda: backend.encode_batch(sub_items))
                )

        if len(items) <= chunk:
            return _encode_one(items)
        out: List[Any] = []
        for idx in range(0, len(items), chunk):
            out.extend(_encode_one(items[idx : idx + chunk]))
        return out

    @classmethod
    def chunked_encode_batch(
        cls,
        backend: Any,
        items: List[Dict[str, Any]],
        max_chunk_items: int = 12,
    ) -> List[Any]:
        """Public alias for chunked L0 encoding with transient retry resilience."""
        return cls._chunked_encode_batch(backend, items, max_chunk_items=max_chunk_items)

    @classmethod
    def _chunked_mix_batch(
        cls,
        backend: Any,
        ops: List[Dict[str, Any]],
        max_chunk_ops: int = 2,
    ) -> List[Any]:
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

    @classmethod
    def chunked_mix_batch(
        cls,
        backend: Any,
        ops: List[Dict[str, Any]],
        max_chunk_ops: int = 2,
    ) -> List[Any]:
        """Public alias for adaptive binary-split mix_batch execution."""
        return cls._chunked_mix_batch(backend, ops, max_chunk_ops=max_chunk_ops)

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
                    ops.append(self.build_mix_op(role, instr, [cur[i], cur[i + 1]], anchor_handle))
                else:
                    nxt_passthrough.append(cur[i])
            mixed = self._chunked_mix_batch(backend, ops) if ops else []
            counts[role] = counts.get(role, 0) + len(mixed)
            cur = list(mixed) + nxt_passthrough
        res = self._chunked_mix_batch(
            backend,
            [self.build_mix_op(role, instr, [cur[0], anchor_handle], anchor_handle)],
        )[0]
        counts[role] = counts.get(role, 0) + 1
        return res

    def run_2d_stages(
        self,
        l0_handles: List[Any],
        backend: Any,
        counts: Dict[str, int],
    ) -> Tuple[List[List[Any]], List[List[Any]], List[List[Any]], List[List[Any]], Any]:
        """Execute full 4-phase 2D transport: Local Up -> Global Up -> Global Down -> Local Down."""
        n_sec = len(l0_handles)
        d = min(self.local_depth, max(0, n_sec - 1))
        up_instr = unified_up_instruction(self.module_identity, "UP")
        down_instr = unified_down_instruction(self.module_identity, "DOWN")

        local_up_layers: List[List[Any]] = [list(l0_handles)]
        cur = list(l0_handles)
        for _lvl in range(1, d + 1):
            ops = [
                self.build_mix_op("local_up", up_instr, [cur[i], cur[i + 1]], cur[i])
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
                    ops.append(self.build_mix_op("global_up", up_instr, [cur[i], cur[i + 1]], cur[i]))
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
                ops.append(self.build_mix_op("global_down", down_instr, inputs, uh))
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
                ops.append(
                    self.build_mix_op(
                        "local_down",
                        down_instr,
                        inputs,
                        l0_handles[idx] if lvl == 1 else uh,
                    )
                )
            cur_down = self._chunked_mix_batch(backend, ops)
            counts["local_down"] += len(cur_down)
            local_down_layers.append(cur_down)

        return local_up_layers, global_up_layers, global_down_layers, local_down_layers, apex_handle

    _run_2d_stages = run_2d_stages

    def run_3d_pairwise_stages(
        self,
        sections: List[str],
        l0_handles: List[Any],
        backend: Any,
        counts: Dict[str, int],
        eff_prior_summary: str = "",
        evidence_sections: Optional[Sequence[str]] = None,
        relevance_scorer: Optional[Callable[[str, str, Any, Any], float]] = None,
    ) -> Tuple[
        List[List[Any]],
        List[List[Any]],
        List[List[Any]],
        List[List[Any]],
        Any,
        List[Any],
        Dict[Tuple[int, int], Any],
        Dict[str, float],
    ]:
        """Execute 3D z=0 pairwise interaction grid, row collapse, 2D pass, and ResNet anchor skip."""
        up_instr = unified_up_instruction(self.module_identity, f"{self.pyramid_basis}_z0")
        ev_secs = list(evidence_sections) if evidence_sections is not None else sections
        if evidence_sections is not None:
            ev_tmpl = [
                format_templated_leaf_section(
                    sec,
                    j,
                    len(ev_secs),
                    f"{self.module_identity}.evidence",
                    eff_prior_summary,
                )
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
                gain = (
                    0.02
                    if score < self.distractor_sim_threshold
                    else min(2.0, round(1.0 + score, 6))
                )
                relevance_gains[f"{i}<-{j}"] = gain
                if self.pyramid_basis == "anchor_3d":
                    relevance_gains[f"sec_{j}"] = gain
                pair_keys.append((i, j))
                pair_ops.append(
                    self.build_mix_op(
                        "pairwise_3d",
                        up_instr,
                        [l0_handles[i], ev_handles[j]],
                        l0_handles[i],
                        attention_gains=[1.0, gain],
                    )
                )

        mixed_pairs = self._chunked_mix_batch(backend, pair_ops) if pair_ops else []
        counts["pairwise_3d"] += len(mixed_pairs)
        for pk, mh in zip(pair_keys, mixed_pairs):
            grid_handles[pk] = mh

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
                    self._reduce_pairwise_list(
                        active_j,
                        l0_handles[i],
                        backend,
                        counts,
                        "pairwise_3d",
                        up_instr,
                    )
                )
            else:
                row_handles.append(l0_handles[i])

        local_up, global_up, global_down, local_down, apex = self.run_2d_stages(
            row_handles, backend, counts
        )
        down_instr = unified_down_instruction(self.module_identity, "resnet_z0_anchor_skip")
        anchored_leaves = self._chunked_mix_batch(
            backend,
            [
                self.build_mix_op("local_down", down_instr, [lh, l0_handles[idx]], l0_handles[idx])
                for idx, lh in enumerate(local_down[-1])
            ],
        )
        counts["local_down"] += len(anchored_leaves)
        local_down.append(anchored_leaves)

        return (
            local_up,
            global_up,
            global_down,
            local_down,
            apex,
            anchored_leaves,
            grid_handles,
            relevance_gains,
        )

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
            format_templated_leaf_section(
                sec, i, len(sections), self.module_identity, eff_prior_summary
            )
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
                self.build_mix_op(
                    "local_up",
                    up_instr,
                    [h],
                    h,
                    recurrent_steps=self.project_recurrent_steps,
                )
                for h in l0_handles
            ]
            l0_handles = self._chunked_mix_batch(backend, proj_ops)
            counts["local_up"] += len(l0_handles)

        if eff_prior_latent_ids:
            live_map = getattr(backend, "local_handles", {}) or {}
            prior_handles = [live_map[lid] for lid in eff_prior_latent_ids if lid in live_map]
            if prior_handles:
                down_instr = unified_down_instruction(self.module_identity, "prior_rcg_attach")
                l0_handles = self._chunked_mix_batch(
                    backend,
                    [
                        self.build_mix_op("local_up", down_instr, [h, *prior_handles[:2]], h)
                        for h in l0_handles
                    ],
                )
                counts["local_up"] += len(l0_handles)

        if self.pyramid_basis == "2d":
            local_up, global_up, global_down, local_down, apex = self.run_2d_stages(
                l0_handles, backend, counts
            )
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

        (
            local_up,
            global_up,
            global_down,
            local_down,
            apex,
            anchored_leaves,
            grid_handles,
            relevance_gains,
        ) = self.run_3d_pairwise_stages(
            sections,
            l0_handles,
            backend,
            counts,
            eff_prior_summary=eff_prior_summary,
            evidence_sections=evidence_sections,
            relevance_scorer=relevance_scorer,
        )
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


__all__ = [
    "CANONICAL_MODULE_IDENTITIES",
    "LosslessMultiBasisPyramid",
    "LosslessPyramidResult",
    "_PRIOR_NOTES_CANON_HDR",
    "_PRIOR_NOTES_E4B_CAVEAT",
    "_compute_pair_relevance",
    "_extract_tech_tokens",
    "_merge_front_door_prior",
    "_pack_line_blocks",
    "_split_atomic_lines",
    "assert_lexical_purity",
    "compute_key_sig64",
    "cosine_sim",
    "format_templated_leaf_section",
    "resolve_module_identity",
    "slice_half_lapped_sections",
    "unified_down_instruction",
    "unified_up_instruction",
]
