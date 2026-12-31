"""M3A Two-Pass Reflective Call Graph Ontology Planner & Advisory Failure Diagnoser.

Implements Phase B Pillar 4 (`m3_code_implementation.m3a_architecture_planning`):
- Canonical V6 `UP` (`_m3a_up_instruction`) and B3 `DOWN` (`_m3a_down_instruction`)
  mix instructions with zero forbidden condensation verbs or internal PlanPlan jargon.
- Plain-English + legacy YAML normalization (`_normalize_subnode_entries`) enforcing
  complete, non-empty parameter headers on every planned function/method and
  rejecting leaked prompt placeholders.
- `M3ATwoPassOntologyPyramid` (`run_two_pass_planning`, `_expand_branch_pass1`,
  `_pass2_way_down`, `diagnose_node_failure_pyramid`) wired to `protocol`
  (`assert_reference_only_envelope`, `dereference_envelope_bundle`,
  `build_reference_envelope`) and `ActiveRCGCircuit` / `TwoRCGBridge`:
  - Turn-10 Bug #1 Fix: When a proposed `sub_node` matches an existing top-level
    component/co-node or enclosing `super_node`, drop the redundant `sub_node` and
    record a typed `depends_on` connector edge in the Active Reflective Call Graph
    instead of composite-renaming it.
  - Pass-2 merge pruning deterministically removes superseded `sub_nodes` from both
    the final plan and `ActiveRCGCircuit`, re-pointing surviving `depends_on` edges.
  - Consumes propagated `received_context` and `4D` `attention_gain_v1` weights from
    dereferenced `RCGReferenceEnvelope`s.
  - Emits folder-backed `CORE`/`CHECK`/`PROGRESS.md` nodes (zero unbacked leaf flags).
"""

from __future__ import annotations

import ast
import json
import math
import re
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_MIND_DIR = _THIS_DIR.parent
_PKG_DIR = _MIND_DIR.parent
_RESEARCH_DIR = _PKG_DIR.parent
_REPO_ROOT = _RESEARCH_DIR.parent
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_PKG_DIR)):
    if _p not in sys.path:
        sys.path.append(_p)

if (__package__ or "").startswith("Research."):
    from ...protocol import (  # noqa: E402
        RCGReferenceEnvelope,
        ReferenceOnlyViolationError,
        assert_reference_only_envelope,
        build_reference_envelope,
        dereference_envelope_bundle,
        normalize_rcg_uri,
    )
else:
    try:
        from protocol import (  # type: ignore[no-redef]
            RCGReferenceEnvelope,
            ReferenceOnlyViolationError,
            assert_reference_only_envelope,
            build_reference_envelope,
            dereference_envelope_bundle,
            normalize_rcg_uri,
        )
    except ImportError:
        from ...protocol import (
            RCGReferenceEnvelope,
            ReferenceOnlyViolationError,
            assert_reference_only_envelope,
            build_reference_envelope,
            dereference_envelope_bundle,
            normalize_rcg_uri,
        )

def _import_module_arch_instructions():
    for loader in (
        lambda: __import__(f"{__package__.rsplit('.', 2)[0]}.module_arch", fromlist=["unified_up_instruction"])
        if __package__ and __package__.count(".") >= 2
        else None,
        lambda: __import__("Research.pyramid_graph_model.module_arch", fromlist=["unified_up_instruction"]),
        lambda: __import__("module_arch", fromlist=["unified_up_instruction"]),
        lambda: __import__(f"{__package__.rsplit('.', 2)[0]}.lossless_trinity_pyramid", fromlist=["unified_up_instruction"])
        if __package__ and __package__.count(".") >= 2
        else None,
        lambda: __import__("Research.pyramid_graph_model.lossless_trinity_pyramid", fromlist=["unified_up_instruction"]),
    ):
        try:
            mod = loader()
            if mod is not None:
                return mod.unified_down_instruction, mod.unified_up_instruction
        except Exception:
            continue
    raise ImportError("No module_arch instruction module available")


try:
    unified_down_instruction, unified_up_instruction = _import_module_arch_instructions()
except ImportError:

    def unified_up_instruction(
        module_identity: str = "",
        stage_label: str = "",
        *,
        focus_note: str = "",
    ) -> str:
        del stage_label
        id_pfx = f"Module Identity: {module_identity}\n" if module_identity else ""
        foc_pfx = f"{focus_note.strip()} " if focus_note and focus_note.strip() else ""
        return (
            f"{id_pfx}{foc_pfx}"
            "Your core responsibility is to abstract the provided sections into one dense higher-level technical brief. "
            "State exact rules, cross-section couplings, constants, operators, and signatures directly—never waste "
            "characters on meta-openers or historical filler, and do not write solution code. "
            "If PRIOR NOTES & DEFINITIONS are provided, treat them as prior working knowledge rather than "
            "infallible truth: never silently overwrite explicit facts in the sections, and end with "
            "`Relation to Prior Notes: agrees | conditional special case | contradiction` and "
            "`Needs Verification: none | <note_id> — <short reason>` when prior notes are present."
        )

    def unified_down_instruction(
        module_identity: str = "",
        stage_label: str = "",
        *,
        focus_note: str = "",
    ) -> str:
        del stage_label
        id_pfx = f"Module Identity: {module_identity}\n" if module_identity else ""
        foc_pfx = f"{focus_note.strip()} " if focus_note and focus_note.strip() else ""
        return (
            f"{id_pfx}{foc_pfx}"
            "Your core responsibility is to update the technical brief for SECTION TO UPDATE using BROADER CONTEXT. "
            "Preserve all verified rules, constants, operators, exceptions, signatures, and backward-compatibility "
            "constraints in SECTION TO UPDATE, and pull in details from BROADER CONTEXT that apply to, clarify, "
            "connect to, reprioritize, or conflict with SECTION TO UPDATE (leaving out details about unrelated components). "
            "When space is tight, let concrete technical requirements crowd out purely narrative background stories. "
            "Explicitly note `Conflict:` on any value discrepancy, avoid meta-openers, and do not write solution code. "
            "If PRIOR NOTES & DEFINITIONS are provided, treat them as prior working knowledge rather than "
            "infallible truth: never silently overwrite explicit facts in SECTION TO UPDATE, and end with "
            "`Relation to Prior Notes: agrees | conditional special case | contradiction` and "
            "`Needs Verification: none | <note_id> — <short reason>` when prior notes are present."
        )


def _import_active_circuit_exports():
    for loader in (
        lambda: __import__(f"{__package__.rsplit('.', 2)[0]}.rcg.active_circuit", fromlist=["ActiveRCGCircuit"])
        if __package__ and __package__.count(".") >= 2
        else None,
        lambda: __import__("Research.pyramid_graph_model.rcg.active_circuit", fromlist=["ActiveRCGCircuit"]),
        lambda: __import__("rcg.active_circuit", fromlist=["ActiveRCGCircuit"]),
        lambda: __import__("Research.proto_graph_model.active_rcg_circuit", fromlist=["ActiveRCGCircuit"]),
        lambda: __import__("active_rcg_circuit", fromlist=["ActiveRCGCircuit"]),
    ):
        try:
            mod = loader()
            if mod is not None:
                return (
                    mod.ActiveRCGCircuit,
                    mod.WarmHeader,
                    mod.compute_key_sig64,
                    mod.compute_kv_attention_gains,
                    mod.cosine_sim,
                )
        except Exception:
            continue
    raise ImportError("No active_circuit module available")


try:
    (
        ActiveRCGCircuit,
        WarmHeader,
        compute_key_sig64,
        compute_kv_attention_gains,
        cosine_sim,
    ) = _import_active_circuit_exports()
except ImportError:
    import hashlib as _hashlib

    def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
        n = min(len(a), len(b))
        if n == 0:
            return 0.0
        dot = sum(float(a[i]) * float(b[i]) for i in range(n))
        na = math.sqrt(sum(float(a[i]) * float(a[i]) for i in range(n)))
        nb = math.sqrt(sum(float(b[i]) * float(b[i]) for i in range(n)))
        return float(dot / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0

    def compute_key_sig64(text: str, projection_matrix: Optional[Any] = None) -> List[float]:
        del projection_matrix
        digest = _hashlib.sha256(str(text or "").encode("utf-8")).digest()
        vec = [((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(64)]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [round(v / norm, 6) for v in vec]

    @dataclass
    class WarmHeader:  # type: ignore[no-redef]
        node_id: str
        designation: str = "node"
        key_sig64: List[float] = field(default_factory=lambda: [0.0] * 64)
        certainty: float = 0.5
        mismatch_tension: float = 0.0
        archetype_ptr: str = "shared_code_archetype"
        status: str = "pending"
        metadata: Dict[str, Any] = field(default_factory=dict)

        @property
        def is_sacred_rung0(self) -> bool:
            return bool(self.metadata.get("verified_rung0")) or self.certainty >= 0.95

    @dataclass
    class _FallbackEdge:
        src_id: str
        dst_id: str
        edge_type: str
        weight: float = 1.0
        metadata: Dict[str, Any] = field(default_factory=dict)

    def compute_kv_attention_gains(
        headers: Sequence[WarmHeader],
        alpha: float = 0.65,
        num_rungs: int = 4,
    ) -> Dict[str, Dict[str, float]]:
        del alpha, num_rungs
        out: Dict[str, Dict[str, float]] = {}
        for hdr in headers:
            u = max(0.0, min(1.0, float(getattr(hdr, "certainty", 0.5))))
            gain = 0.25 + 1.75 * u
            out[hdr.node_id] = {"certainty_u": u, "gain": gain, "log_gain": math.log(gain)}
        return out

    class ActiveRCGCircuit:  # type: ignore[no-redef]
        def __init__(self) -> None:
            self.headers: Dict[str, WarmHeader] = {}
            self.edges: List[_FallbackEdge] = []
            self.received_context: Dict[str, Dict[str, Any]] = {}

        def register_node(
            self,
            node_id: str,
            designation: str = "node",
            text_for_sig: str = "",
            key_sig64: Optional[Sequence[float]] = None,
            certainty: float = 0.5,
            mismatch_tension: float = 0.0,
            archetype_ptr: str = "shared_code_archetype",
            status: str = "pending",
            metadata: Optional[Dict[str, Any]] = None,
            deep_payload: Optional[Dict[str, Any]] = None,
        ) -> WarmHeader:
            del deep_payload
            sig = list(key_sig64) if key_sig64 is not None else compute_key_sig64(text_for_sig or node_id)
            hdr = WarmHeader(
                node_id=node_id,
                designation=designation,
                key_sig64=sig,
                certainty=certainty,
                mismatch_tension=mismatch_tension,
                archetype_ptr=archetype_ptr,
                status=status,
                metadata=dict(metadata or {}),
            )
            self.headers[node_id] = hdr
            return hdr

        def add_edge(
            self,
            src_id: str,
            dst_id: str,
            edge_type: str,
            weight: float = 1.0,
            metadata: Optional[Dict[str, Any]] = None,
        ) -> _FallbackEdge:
            rec = _FallbackEdge(src_id, dst_id, edge_type, weight, dict(metadata or {}))
            self.edges.append(rec)
            return rec

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None


# ---------------------------------------------------------------------------
# Lexical Hygiene & Canonical V6/B3 Prompt Factories
# ---------------------------------------------------------------------------

_FORBIDDEN_WORDS = (
    "par" + "ent",
    "par" + "ents",
    "chi" + "ld",
    "chi" + "ldren",
    "sib" + "ling",
    "sib" + "lings",
    "cou" + "sin",
    "cou" + "sins",
    "anc" + "estor",
    "anc" + "estors",
    "desc" + "endant",
    "desc" + "endants",
    "orp" + "han",
    "orp" + "hans",
)
FORBIDDEN_LEXICON_RE = re.compile(r"\b(" + "|".join(_FORBIDDEN_WORDS) + r")\b", re.I)

_LEXICON_REPLACEMENTS = {
    _FORBIDDEN_WORDS[0]: "super_node",
    _FORBIDDEN_WORDS[1]: "super_nodes",
    _FORBIDDEN_WORDS[2]: "sub_node",
    _FORBIDDEN_WORDS[3]: "sub_nodes",
    _FORBIDDEN_WORDS[4]: "co-node",
    _FORBIDDEN_WORDS[5]: "co-nodes",
    _FORBIDDEN_WORDS[6]: "co-node",
    _FORBIDDEN_WORDS[7]: "co-nodes",
    _FORBIDDEN_WORDS[8]: "upstream_premise",
    _FORBIDDEN_WORDS[9]: "upstream_premises",
    _FORBIDDEN_WORDS[10]: "downstream_dependent",
    _FORBIDDEN_WORDS[11]: "downstream_dependents",
    _FORBIDDEN_WORDS[12]: "unlinked_node",
    _FORBIDDEN_WORDS[13]: "unlinked_nodes",
}

_LEAF_DEFAULT_KINDS = {
    "exception",
    "constant",
    "variable",
    "attribute",
    "field",
    "helper",
    "leaf",
    "check",
    "branch",
}

_NON_LEAF_KINDS = {
    "package",
    "module",
    "subsystem",
    "component",
    "architecture",
    "engine",
    "pipeline",
    "class",
    "group",
    "stage",
}

_PRIMARY_ENTRYPOINT_PREFIXES = ("evaluate_", "parse_", "compile_", "execute_", "run_", "solve_")

_M3A_ENGINEER_IDENTITY = "You are the lead implementation engineer in a modular engineering organization."
_M3A_ANALYST_IDENTITY = "You are the lead input analyst in a modular engineering organization."

_PLACEHOLDER_STEMS = frozenset(
    {
        "<item_name>",
        "<helper_name>",
        "<fn_name>",
        "<component_name>",
        "<step_name>",
        "example_fn",
        "helper_validate",
        "helper_step",
    }
)


def _m3a_up_instruction(
    focus: str = "",
    *,
    module_identity: str = _M3A_ENGINEER_IDENTITY,
) -> str:
    """Return canonical V6 UP technical-brief instruction with optional plain-English focus."""
    base = unified_up_instruction(module_identity=module_identity)
    focus_s = str(focus or "").strip()
    return f"{base} Focus: {focus_s}" if focus_s else base


def _m3a_down_instruction(
    focus: str = "",
    *,
    module_identity: str = _M3A_ENGINEER_IDENTITY,
) -> str:
    """Return canonical B3 DOWN technical-brief instruction with optional plain-English focus."""
    base = unified_down_instruction(module_identity=module_identity)
    focus_s = str(focus or "").strip()
    return f"{base} Focus: {focus_s}" if focus_s else base


_PASS1_BOUNDARY_SYS = (
    "You are the lead implementation engineer designing a clean Python module from a technical specification. "
    "Break the work into clear Python classes, exceptions, dataclasses, functions, and focused helper functions. "
    "Emit ONLY compact YAML (no prose outside YAML, no <think>). "
    "Preserve every required top-level symbol name exactly: each required top-level function or class gets "
    "exactly ONE top-level entry; never invent a duplicate wrapper or *_helper top-level mirror alongside an "
    "existing required function (put internal helper steps inside that component instead). "
    "If a step delegates to an existing top-level function or enclosing function, list it under dependencies "
    "rather than duplicating it inside parts. "
    "Pick globally unique helper names across different enclosing components so a flat module has zero name collisions. "
    "Use kind: dataclass (or kind: class) at module level for shared data structures, and group cohesive helpers "
    "under the component that uses them. "
    "Field meanings: needs_subparts: true means a complex multi-step component that should be broken into smaller "
    "helpers; needs_subparts: false means a small standalone unit (about 20-40 lines) that needs no further breakdown; "
    "shared_interfaces lists explicit input/output format agreements with related functions (such as exact tuple/dict "
    "fields, tag names, and error rules). "
    "EVERY item under parts MUST include: name, kind, needs_subparts, estimated_lines, "
    "description (substantive >= 6 words stating inputs, behavior, and return value; NEVER a 2-word "
    "placeholder), signature (exact Python `def ...(...) -> ...:` or `class ...:` with concrete typed parameters; "
    "NEVER `(...)`), inputs (list of {name, type, description}; [] ONLY if signature takes 0 args or kind is exception), "
    "outputs (non-empty list of {name, type, description}; [] ONLY for kind: exception), "
    "dependencies (list of helper or related function names called or relied on), "
    "and shared_interfaces (dict or list of explicit shared input/output format agreements with related functions)."
)

_PASS2_SETTLE_SYS = (
    "You are the lead implementation engineer reviewing the planned module architecture to clean up redundant "
    "components and align shared interfaces across functions and helper functions. "
    "Emit ONLY compact YAML (no prose outside YAML, no <think>). "
    "Review all planned top-level components and helpers: merge or fold any duplicate top-level wrapper/helper "
    "mirrors of required functions and any overlapping helper names, merge only redundant tiny helpers that belong "
    "to the exact same stage and data format into clean 20-40 line units, and lock matching input/output formats "
    "between related functions. "
    "NEVER merge across distinct stages (such as input parsing vs. data transformation vs. validation vs. "
    "aggregation), and NEVER merge helpers with blank contracts or distinct responsibilities."
)

_DIAG_SYS = (
    "You are the lead implementation engineer diagnosing why a target Python function failed, given its "
    "error report, failing trace, and related helper interfaces. "
    "Emit ONLY compact YAML with: root_cause, interface_alignment, implicated_functions, and needs_redesign."
)


def sanitize_planplan_text(text: str) -> str:
    """Replace any socio-familial terms with canonical PlanPlan lexicon."""

    def _sub(match: re.Match[str]) -> str:
        word = match.group(0)
        return _LEXICON_REPLACEMENTS.get(word.lower(), "node")

    return FORBIDDEN_LEXICON_RE.sub(_sub, text or "")


def validate_planplan_lexicon(text: str) -> List[str]:
    """Return any forbidden socio-familial lexicon matches found in text."""
    return [m.group(0) for m in FORBIDDEN_LEXICON_RE.finditer(text or "")]


def _slugify(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", str(name or "node").strip()).strip("_").lower()
    return cleaned or "node"


def _safe_uri_slug(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(raw or "node").strip()).strip("_.")
    return cleaned or "node"


def _infer_structural_density(
    raw_name: str,
    kind: str,
    description_text: str,
    signature: str,
    spec_text: str,
) -> Tuple[bool, int]:
    """Infer whether a Level-1 node warrants a dense sub-pyramid from spec complexity cues."""
    kind_l = str(kind or "").strip().lower()
    name_s = str(raw_name or "").strip()
    if kind_l in _LEAF_DEFAULT_KINDS or name_s.endswith(("Error", "Exception")):
        return False, 4
    if kind_l in ("exception", "constant", "variable", "dataclass"):
        return False, 12 if kind_l == "dataclass" else 4
    spec_str = str(spec_text or "")
    spec_l = spec_str.lower()
    numbered_rules = len(re.findall(r"(?m)^\s*\d+\.\s+", spec_str))
    has_tier_cues = (
        any(
            kw in spec_l
            for kw in (
                "precedence",
                "short-circuit",
                "short circuit",
                "parenthes",
                "recursive",
                "state-machine",
                "state machine",
                "scheduler",
                "ast",
                "parser",
                "evaluator",
                "compiler",
            )
        )
        or all(tok in spec_str for tok in ("OR", "AND", "NOT"))
    )
    is_primary_entrypoint = name_s.lower().startswith(_PRIMARY_ENTRYPOINT_PREFIXES)
    is_mentioned = (
        (name_s.lower() in spec_l)
        or is_primary_entrypoint
        or any(
            tok in f"{description_text} {signature}".lower()
            for tok in ("evaluat", "pars", "compil", "schedul")
        )
    )
    if is_mentioned and (
        (numbered_rules >= 2 and (is_primary_entrypoint or has_tier_cues))
        or (has_tier_cues and is_primary_entrypoint)
    ):
        return True, 48
    return False, 24


# ---------------------------------------------------------------------------
# YAML Parsing & Handle Utilities
# ---------------------------------------------------------------------------


def _strip_yaml_fences(raw: str) -> str:
    txt = str(raw or "").strip()
    fenced = re.findall(r"```(?:yaml|yml)?\s*\n(.*?)```", txt, flags=re.S | re.I)
    if fenced:
        return max(fenced, key=len).strip()
    return txt


def _parse_scalar(val: str) -> Any:
    s = val.strip()
    if not s:
        return ""
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if s in ("null", "Null", "NULL", "~"):
        return None
    if s == "[]":
        return []
    if s == "{}":
        return {}
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(p) for p in inner.split(",")]
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+\.\d+", s):
        return float(s)
    return s


def _fallback_parse_yaml(text: str) -> Any:
    """Minimal indentation-aware YAML subset parser when PyYAML is absent."""
    lines = [
        ln
        for ln in text.splitlines()
        if ln.strip() and not ln.lstrip().startswith("#") and ln.strip() != "---"
    ]
    if not lines:
        return {}

    def _indent(ln: str) -> int:
        return len(ln) - len(ln.lstrip(" "))

    def _parse_block(idx: int, min_indent: int) -> Tuple[Any, int]:
        if idx >= len(lines):
            return {}, idx
        cur_ind = _indent(lines[idx])
        is_list = lines[idx].lstrip(" ").startswith("- ")
        if is_list:
            out_list: List[Any] = []
            while idx < len(lines):
                ln = lines[idx]
                ind = _indent(ln)
                if ind < min_indent or not ln.lstrip(" ").startswith("- "):
                    break
                rest = ln.lstrip(" ")[2:].strip()
                if ":" in rest and not rest.startswith(('"', "'", "{")):
                    k, _, v = rest.partition(":")
                    item: Dict[str, Any] = {k.strip(): _parse_scalar(v) if v.strip() else None}
                    idx += 1
                    if idx < len(lines) and _indent(lines[idx]) > ind:
                        sub, idx = _parse_block(idx, ind + 1)
                        if item[k.strip()] is None:
                            item[k.strip()] = sub
                        elif isinstance(sub, dict):
                            item.update(sub)
                    else:
                        if item[k.strip()] is None:
                            item[k.strip()] = ""
                    out_list.append(item)
                else:
                    out_list.append(_parse_scalar(rest))
                    idx += 1
            return out_list, idx

        out_dict: Dict[str, Any] = {}
        while idx < len(lines):
            ln = lines[idx]
            ind = _indent(ln)
            if ind < min_indent or ind < cur_ind:
                break
            stripped = ln.lstrip(" ")
            if stripped.startswith("- "):
                break
            if ":" not in stripped:
                idx += 1
                continue
            k, _, v = stripped.partition(":")
            key = k.strip()
            val_str = v.strip()
            idx += 1
            if val_str:
                out_dict[key] = _parse_scalar(val_str)
            else:
                if idx < len(lines) and _indent(lines[idx]) > ind:
                    sub, idx = _parse_block(idx, ind + 1)
                    out_dict[key] = sub
                else:
                    out_dict[key] = ""
        return out_dict, idx

    parsed, _ = _parse_block(0, 0)
    return parsed


def _parse_yaml_doc(raw: str) -> Dict[str, Any]:
    cleaned = _strip_yaml_fences(raw)
    if not cleaned:
        return {}
    if yaml is not None:
        try:
            loaded = yaml.safe_load(cleaned)
            if isinstance(loaded, dict):
                return loaded
        except Exception:
            pass
    fb = _fallback_parse_yaml(cleaned)
    return fb if isinstance(fb, dict) else {}


def _extract_handle_id(item: Any, fallback_prefix: str = "lat") -> str:
    if isinstance(item, dict):
        return str(item.get("latent_id") or item.get("handle_id") or item.get("id") or fallback_prefix)
    if hasattr(item, "latent_id"):
        return str(getattr(item, "latent_id") or fallback_prefix)
    if isinstance(item, str) and item.strip():
        return item.strip()
    return fallback_prefix


def _extract_sig64(item: Any, fallback_text: str = "") -> List[float]:
    if isinstance(item, dict) and isinstance(item.get("sig64"), list) and len(item["sig64"]) == 64:
        return [float(x) for x in item["sig64"]]
    if hasattr(item, "sig64") and isinstance(getattr(item, "sig64"), list) and len(getattr(item, "sig64")) == 64:
        return [float(x) for x in getattr(item, "sig64")]
    return compute_key_sig64(fallback_text or _extract_handle_id(item))


# ---------------------------------------------------------------------------
# Dataclasses & Data Shapes
# ---------------------------------------------------------------------------


@dataclass
class OntologyNodeSpec:
    """Settled or draft ontology node in the two-pass Reflective Call Graph pyramid."""

    node_id: str
    addr: str
    name: str
    kind: str
    level: int
    super_node_id: Optional[str] = None
    in_file: bool = False
    is_dense: bool = False
    estimated_lines: int = 24
    latent_id: str = ""
    sig64: List[float] = field(default_factory=lambda: [0.0] * 64)
    recurrent_steps: int = 4
    summary: str = ""
    signature: str = ""
    inputs: List[Dict[str, Any]] = field(default_factory=list)
    outputs: List[Dict[str, Any]] = field(default_factory=list)
    sub_node_ids: List[str] = field(default_factory=list)
    co_node_ids: List[str] = field(default_factory=list)
    co_node_contracts: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    aligned_section_ids: List[str] = field(default_factory=list)
    pass1_origin_ids: List[str] = field(default_factory=list)
    status: str = "pending"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TwoPassExpansionStats:
    """Telemetry tracking Pass 1, Pass 2, latent calls, and PlanPlan safety bounds."""

    levels_reached: int = 0
    pass1_draft_nodes: int = 0
    pass1_dense_subpyramids_spawned: int = 0
    pass2_collapsed_merges: int = 0
    pass2_conode_links_aligned: int = 0
    depends_on_deduplicated: int = 0
    final_total_nodes: int = 0
    final_leaf_nodes: int = 0
    final_non_leaf_nodes: int = 0
    latent_mix_calls: int = 0
    external_boundary_decodes: int = 0
    internal_prose_handoffs: int = 0
    debug_cycles_consumed: int = 0
    cycle_guard_hits: int = 0
    stopped_reason: str = "converged"


@dataclass
class NodeFailureDiagnosis:
    """Advisory structural failure diagnosis bound to one 20-40 line node and 1-hop co-nodes."""

    round_idx: int
    target_node_id: str
    target_symbol: str
    root_cause: str
    co_node_contract_alignment: str
    implicated_nodes: List[str]
    requires_structural_resplit: bool
    diagnosis_latent_id: str
    negative_constraint_id: str
    advisory_certainty: float = 0.30
    diag_ref: str = ""


@dataclass
class TwoPassOntologyResult:
    """Complete output of M3ATwoPassOntologyPyramid."""

    root_id: str
    pass1_draft_nodes: Dict[str, OntologyNodeSpec]
    nodes: Dict[str, OntologyNodeSpec]
    stats: TwoPassExpansionStats
    planplan_dir: Optional[str]
    core_files: List[str]
    check_files: List[str]
    waves_bottom_up: List[List[str]]
    conode_alignments: Dict[str, Dict[str, Any]]


@dataclass
class M1FallbackPyramid:
    """Multi-level 48-layer KV pyramid hierarchy used when M1 input is raw spec."""

    apex_handle: str
    overview_handle: str
    global_up_tiers: List[List[str]]
    global_down_tiers: List[List[str]]
    section_handles: List[str]
    sections: List[Dict[str, Any]]
    handle_sigs: Dict[str, List[float]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Duck-Typed Backend & Hub Helpers
# ---------------------------------------------------------------------------


def _call_mix_batch(latent_backend: Any, ops: List[Dict[str, Any]], max_chunk_ops: int = 2) -> List[Any]:
    """Invoke `latent_backend.mix_batch` with resilient chunking, asserting Coconut Latent-ese (`text == ''`)."""
    import urllib.error as _urlerr

    norm_ops: List[Dict[str, Any]] = []
    for op in ops:
        cp = dict(op)
        if "inputs" not in cp:
            ordered: List[str] = []
            anc = str(cp.get("anchor_id") or "").strip()
            if anc:
                ordered.append(anc)
            for cid in (cp.get("context_ids") or []):
                cs = str(cid or "").strip()
                if cs and cs not in ordered:
                    ordered.append(cs)
            cp["inputs"] = ordered
        cp.setdefault("max_vecs", 0)
        norm_ops.append(cp)
    if not norm_ops:
        return []
    if latent_backend is None or not callable(getattr(latent_backend, "mix_batch", None)):
        return [
            {
                "latent_id": f"lat_mix_fb_{i}",
                "sig64": compute_key_sig64(str(op.get("role") or op.get("anchor_id") or i)),
                "text": "",
            }
            for i, op in enumerate(norm_ops)
        ]

    _transient_codes = frozenset({429, 502, 503, 504, 520, 522, 524})

    def _is_splittable(exc: BaseException) -> bool:
        if isinstance(exc, _urlerr.HTTPError):
            return getattr(exc, "code", None) in _transient_codes
        if isinstance(exc, (_urlerr.URLError, TimeoutError)):
            return True
        msg = str(exc or "").lower()
        return any(tok in msg for tok in (" 524", "524:", "504", "502", "timed out", "timeout"))

    def _run_chunk(sub_ops: List[Dict[str, Any]]) -> List[Any]:
        if len(sub_ops) <= 1:
            for attempt in range(4):
                try:
                    return list(latent_backend.mix_batch(sub_ops))
                except Exception as exc:
                    if not _is_splittable(exc) or attempt >= 3:
                        raise
                    time.sleep(2.0 * (2 ** attempt))
        try:
            return list(latent_backend.mix_batch(sub_ops))
        except Exception as exc:
            if not _is_splittable(exc):
                raise
            mid = len(sub_ops) // 2
            return _run_chunk(sub_ops[:mid]) + _run_chunk(sub_ops[mid:])

    chunk = max(1, int(max_chunk_ops))
    res: List[Any] = []
    if len(norm_ops) <= chunk:
        res = _run_chunk(norm_ops)
    else:
        for idx in range(0, len(norm_ops), chunk):
            res.extend(_run_chunk(norm_ops[idx : idx + chunk]))
    for item in res:
        text_val = item.get("text", "") if isinstance(item, dict) else getattr(item, "text", "")
        if str(text_val or "") != "":
            raise RuntimeError(
                f"Coconut Latent-ese violation: internal mix_batch produced non-empty text {text_val!r}"
            )
    return res


def _call_encode_batch(latent_backend: Any, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Invoke `encode_batch` when available, falling back cleanly."""
    if not items:
        return []
    if latent_backend is None:
        return [
            {"latent_id": f"lat_enc_fb_{i}", "sig64": compute_key_sig64(str(it.get("text", i)))}
            for i, it in enumerate(items)
        ]
    if hasattr(latent_backend, "encode_batch") and callable(latent_backend.encode_batch):
        return list(latent_backend.encode_batch(items))
    ops = [
        {
            "role": "m1_fallback_encode",
            "instruction": str(it.get("id", f"sec_{idx}")),
            "prompt": str(it.get("text", "")),
            "recurrent_steps": 2,
        }
        for idx, it in enumerate(items)
    ]
    return list(_call_mix_batch(latent_backend, ops))


def _call_generate(
    latent_backend: Any,
    *,
    system: str,
    latent_ids: List[str],
    prompt: str,
    max_tokens: int = 512,
    latent_gains: Optional[Dict[str, Any]] = None,
    ast_grammar_mode: bool = False,
) -> Dict[str, Any]:
    """Duck-typed call to `latent_backend.generate` supporting optional kwargs."""
    if latent_backend is None or not callable(getattr(latent_backend, "generate", None)):
        return {"text": ""}
    import inspect as _inspect

    fn = latent_backend.generate
    kwargs: Dict[str, Any] = {
        "system": system,
        "latent_ids": list(latent_ids),
        "prompt": prompt,
        "max_tokens": max_tokens,
    }
    try:
        sig = _inspect.signature(fn)
        params = sig.parameters
        accepts_var_kw = any(p.kind == _inspect.Parameter.VAR_KEYWORD for p in params.values())
        if (accepts_var_kw or "latent_gains" in params) and latent_gains is not None:
            kwargs["latent_gains"] = latent_gains
        if accepts_var_kw or "ast_grammar_mode" in params:
            kwargs["ast_grammar_mode"] = ast_grammar_mode
    except (TypeError, ValueError):
        pass
    raw = fn(**kwargs)
    return raw if isinstance(raw, dict) else {"text": str(raw or "")}


def _register_hub_record(bridge: Any, uri: str, record: Dict[str, Any]) -> None:
    """Register a Hub URI record on any duck-typed bridge (`StubRCGBridge` or `TwoRCGBridge`)."""
    if bridge is None:
        return
    reg = getattr(bridge, "register_node", None)
    if callable(reg):
        try:
            reg(uri, record)
            return
        except TypeError:
            pass
    nodes_map = getattr(bridge, "nodes", None)
    if isinstance(nodes_map, dict):
        nodes_map[uri] = dict(record)
        return
    vault = getattr(bridge, "vault", None)
    if vault is not None and hasattr(vault, "register_node"):
        try:
            vault.register_node(
                uri,
                designation=str(record.get("designation") or "node"),
                anchor_summary=str(record.get("anchor_summary") or record.get("description") or uri)[:160],
                certainty_u=float(record.get("certainty_u", 0.7)),
            )
        except Exception:
            pass


def _emit_circuit_connector_edge(
    circuit: Any,
    bridge: Any,
    src_id: str,
    dst_id: str,
    edge_type: str,
    *,
    weight: float = 1.0,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Record a typed connector edge on both `ActiveRCGCircuit` and `bridge.connector_registry`."""
    meta = dict(metadata or {})
    if circuit is not None:
        headers = getattr(circuit, "headers", None)
        reg_node = getattr(circuit, "register_node", None)
        if isinstance(headers, dict) and callable(reg_node):
            for endpoint in (src_id, dst_id):
                if endpoint not in headers:
                    reg_node(endpoint, designation="node", text_for_sig=endpoint, certainty=0.65, status="pending")
        add_edge_fn = getattr(circuit, "add_edge", None)
        if callable(add_edge_fn):
            try:
                add_edge_fn(src_id, dst_id, edge_type, weight=weight, metadata=meta)
            except TypeError:
                try:
                    add_edge_fn(src_id, dst_id, edge_type)
                except ValueError:
                    fallback_type = {
                        "depends_on": "calls",
                        "shared_interface": "co_node_of",
                        "blames_sub_node": "falsifies",
                        "m3b_vs_m3c_conflict": "falsifies",
                    }.get(edge_type, "calls")
                    add_edge_fn(src_id, dst_id, fallback_type, weight=weight, metadata={**meta, "connector_relation": edge_type})
            except ValueError:
                fallback_type = {
                    "depends_on": "calls",
                    "shared_interface": "co_node_of",
                    "blames_sub_node": "falsifies",
                    "m3b_vs_m3c_conflict": "falsifies",
                }.get(edge_type, "calls")
                try:
                    add_edge_fn(src_id, dst_id, fallback_type, weight=weight, metadata={**meta, "connector_relation": edge_type})
                except Exception:
                    pass

    if bridge is not None:
        edge_dict = {
            "relation": edge_type,
            "source": src_id,
            "target": dst_id,
            "weight": float(weight),
            **meta,
        }
        add_conn = getattr(bridge, "add_connector", None)
        if callable(add_conn):
            try:
                add_conn(src_id, edge_dict)
                return
            except Exception:
                pass
        reg = getattr(bridge, "connector_registry", None)
        if isinstance(reg, dict):
            reg.setdefault(src_id, []).append(edge_dict)
        elif isinstance(reg, list):
            reg.append(edge_dict)


class _BridgeAdapter:
    """Adapter allowing legacy `TwoRCGBridge` or `None` to satisfy `protocol` O(1) dereference."""

    def __init__(self, inner: Any = None, circuit: Any = None) -> None:
        self._inner = inner
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.connector_registry: Dict[str, List[Dict[str, Any]]] = {}
        self.circuit = circuit if circuit is not None else getattr(inner, "circuit", None)
        if self.circuit is None:
            self.circuit = ActiveRCGCircuit()

    def register_node(self, uri: str, record: Dict[str, Any]) -> None:
        self.nodes[uri] = dict(record)
        if self._inner is not None:
            _register_hub_record(self._inner, uri, record)

    def add_connector(self, target_ref: str, edge: Dict[str, Any]) -> None:
        self.connector_registry.setdefault(target_ref, []).append(dict(edge))
        if self._inner is not None and callable(getattr(self._inner, "add_connector", None)):
            self._inner.add_connector(target_ref, edge)

    def has_rcg_ref(self, uri: str) -> bool:
        if uri in self.nodes:
            return True
        if self._inner is not None:
            if callable(getattr(self._inner, "has_rcg_ref", None)):
                return bool(self._inner.has_rcg_ref(uri))
            vault = getattr(self._inner, "vault", None)
            if vault is not None and isinstance(getattr(vault, "headers", None), dict) and uri in vault.headers:
                return True
        return False

    def dereference_rcg_refs(self, uris: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        if self._inner is not None and callable(getattr(self._inner, "dereference_rcg_refs", None)):
            out.update(self._inner.dereference_rcg_refs(uris))
        for uri in uris:
            if uri in out:
                continue
            if uri in self.nodes:
                out[uri] = dict(self.nodes[uri])
                continue
            if self._inner is not None:
                vault = getattr(self._inner, "vault", None)
                if vault is not None and isinstance(getattr(vault, "headers", None), dict) and uri in vault.headers:
                    hdr = vault.headers[uri]
                    out[uri] = {
                        "node_id": uri,
                        "anchor_summary": getattr(hdr, "anchor_summary", ""),
                        "certainty_u": getattr(hdr, "certainty_u", 0.7),
                    }
        return out


def _adapt_bridge(bridge: Any, circuit: Any) -> Any:
    if bridge is not None and callable(getattr(bridge, "dereference_rcg_refs", None)):
        return bridge
    return _BridgeAdapter(inner=bridge, circuit=circuit)


# ---------------------------------------------------------------------------
# M1 Fallback & Normalization
# ---------------------------------------------------------------------------


def _build_half_lapped_sections(spec_text: str, window_lines: int = 10) -> List[Dict[str, Any]]:
    """Split specification text into line-aligned 50% half-lapped sections."""
    lines = [ln for ln in (spec_text or "").splitlines() if ln.strip()]
    if not lines:
        return [{"section_id": "sec_0", "start_line": 1, "end_line": 1, "text": ""}]
    win = max(4, min(window_lines, len(lines)))
    stride = max(2, win // 2)
    sections: List[Dict[str, Any]] = []
    idx = 0
    pos = 0
    while pos < len(lines):
        chunk = lines[pos : pos + win]
        sections.append(
            {
                "section_id": f"sec_{idx}",
                "start_line": pos + 1,
                "end_line": pos + len(chunk),
                "text": "\n".join(chunk),
            }
        )
        idx += 1
        if pos + win >= len(lines):
            break
        pos += stride
    return sections


def build_m1_fallback_pyramid(
    latent_backend: Any,
    spec_text: str,
    sections: Optional[Sequence[Dict[str, Any]]] = None,
    recurrent_steps: int = 4,
) -> M1FallbackPyramid:
    """Build a multi-level 48-layer KV Pyramid over half-lapped spec sections."""
    sec_list = [dict(s) for s in sections] if sections else _build_half_lapped_sections(spec_text)
    encode_items = []
    for idx, sec in enumerate(sec_list):
        sid = str(sec.get("section_id") or f"sec_{idx}")
        sec["section_id"] = sid
        txt = str(sec.get("text", ""))
        encode_items.append(
            {
                "id": sid,
                "text": f"Section {sid} (lines {sec.get('start_line', 1)}-{sec.get('end_line', 1)}):\n{txt}",
            }
        )
    encoded = _call_encode_batch(latent_backend, encode_items)
    handle_sigs: Dict[str, List[float]] = {}
    section_handles: List[str] = []
    for idx, rec in enumerate(encoded):
        hid = _extract_handle_id(rec, f"m1_sec_{idx}")
        section_handles.append(hid)
        handle_sigs[hid] = _extract_sig64(rec, sec_list[idx].get("text", hid))
        sec_list[idx]["latent_id"] = hid

    local_up_ops = [
        {
            "role": "m1_local_up",
            "instruction": _m3a_up_instruction(
                f"Combine section {sec_list[idx]['section_id']} with its neighboring sections, keeping every "
                "exact rule, name, constant, operator, error condition, and signature intact.",
                module_identity=_M3A_ANALYST_IDENTITY,
            ),
            "prompt": "",
            "anchor_id": hid,
            "context_ids": [
                section_handles[j]
                for j in (idx - 1, idx + 1)
                if 0 <= j < len(section_handles)
            ],
            "recurrent_steps": recurrent_steps,
        }
        for idx, hid in enumerate(section_handles)
    ]
    local_up_res = _call_mix_batch(latent_backend, local_up_ops)
    tier_handles = []
    for idx, rec in enumerate(local_up_res):
        hid = _extract_handle_id(rec, f"m1_lup_{idx}")
        tier_handles.append(hid)
        handle_sigs[hid] = _extract_sig64(rec, f"lup:{sec_list[idx].get('text', '')}")

    global_up_tiers: List[List[str]] = [list(tier_handles)]
    cur = list(tier_handles)
    tier_idx = 0
    while len(cur) > 1:
        tier_idx += 1
        next_ops = []
        for pos in range(0, len(cur), 2):
            pair = cur[pos : pos + 2]
            next_ops.append(
                {
                    "role": "m1_global_up",
                    "instruction": _m3a_up_instruction(
                        "Abstract the paired sections into a higher-level technical brief of the whole "
                        "specification, keeping every exact rule, name, constant, operator, error condition, "
                        "and signature intact.",
                        module_identity=_M3A_ANALYST_IDENTITY,
                    ),
                    "prompt": "",
                    "anchor_id": pair[0],
                    "context_ids": pair[1:],
                    "recurrent_steps": recurrent_steps,
                }
            )
        res = _call_mix_batch(latent_backend, next_ops)
        nxt = []
        for k, rec in enumerate(res):
            hid = _extract_handle_id(rec, f"m1_gup_{tier_idx}_{k}")
            nxt.append(hid)
            handle_sigs[hid] = _extract_sig64(rec, f"gup_{tier_idx}_{k}")
        global_up_tiers.append(nxt)
        cur = nxt

    apex_handle = cur[0] if cur else "m1_apex"
    global_down_tiers: List[List[str]] = [[apex_handle]]
    prev_down = [apex_handle]
    for rev_tier in reversed(global_up_tiers[:-1]):
        down_ops = []
        for idx, target_up in enumerate(rev_tier):
            anchor_down = prev_down[min(idx // 2, len(prev_down) - 1)]
            down_ops.append(
                {
                    "role": "m1_global_down",
                    "instruction": _m3a_down_instruction(
                        "Update this specific section using the broader specification context and neighboring "
                        "sections, preserving every verified rule, constant, operator, error condition, and signature.",
                        module_identity=_M3A_ANALYST_IDENTITY,
                    ),
                    "prompt": "",
                    "anchor_id": anchor_down,
                    "context_ids": [target_up],
                    "recurrent_steps": recurrent_steps,
                }
            )
        dres = _call_mix_batch(latent_backend, down_ops)
        dlvl = []
        for idx, rec in enumerate(dres):
            hid = _extract_handle_id(rec, f"m1_gdown_{len(global_down_tiers)}_{idx}")
            dlvl.append(hid)
            handle_sigs[hid] = _extract_sig64(rec, f"gdown_{idx}")
        global_down_tiers.append(dlvl)
        prev_down = dlvl

    return M1FallbackPyramid(
        apex_handle=apex_handle,
        overview_handle=apex_handle,
        global_up_tiers=global_up_tiers,
        global_down_tiers=global_down_tiers,
        section_handles=section_handles,
        sections=sec_list,
        handle_sigs=handle_sigs,
    )


def _normalize_m1_view(
    m1_pyramid_input: Any,
    latent_backend: Any,
    spec_text: str,
    sections: Optional[Sequence[Dict[str, Any]]],
    recurrent_steps: int,
) -> M1FallbackPyramid:
    """Adapt Phase-1 M1PyramidHierarchy / dict / fallback into unified `M1FallbackPyramid`."""
    if m1_pyramid_input is None:
        return build_m1_fallback_pyramid(
            latent_backend, spec_text, sections=sections, recurrent_steps=recurrent_steps
        )
    if isinstance(m1_pyramid_input, M1FallbackPyramid):
        return m1_pyramid_input

    def _get(obj: Any, *names: str, default: Any = None) -> Any:
        for nm in names:
            if isinstance(obj, dict) and nm in obj and obj[nm] is not None:
                return obj[nm]
            if hasattr(obj, nm) and getattr(obj, nm) is not None:
                return getattr(obj, nm)
        return default

    raw_apex = _get(m1_pyramid_input, "apex_handle", "overview_handle")
    apex_handle = _extract_handle_id(raw_apex, "m1_apex") if raw_apex is not None else "m1_apex"
    raw_secs = list(_get(m1_pyramid_input, "sections", default=[]) or [])
    raw_sec_handles = list(_get(m1_pyramid_input, "section_handles", "leaf_handles", default=[]) or [])
    raw_up = list(_get(m1_pyramid_input, "global_up_tiers", "global_up_layers", default=[]) or [])
    raw_down = list(_get(m1_pyramid_input, "global_down_tiers", "global_down_layers", default=[]) or [])

    handle_sigs: Dict[str, List[float]] = {}
    if isinstance(m1_pyramid_input, dict) and isinstance(m1_pyramid_input.get("handle_sigs"), dict):
        handle_sigs.update(m1_pyramid_input["handle_sigs"])
    elif hasattr(m1_pyramid_input, "handle_sigs") and getattr(m1_pyramid_input, "handle_sigs"):
        handle_sigs.update(getattr(m1_pyramid_input, "handle_sigs"))

    sec_handles: List[str] = []
    norm_secs: List[Dict[str, Any]] = []
    for idx, sh in enumerate(raw_sec_handles):
        hid = _extract_handle_id(sh, f"m1_sec_{idx}")
        sec_handles.append(hid)
        sec_rec = dict(raw_secs[idx]) if idx < len(raw_secs) and isinstance(raw_secs[idx], dict) else {}
        sec_rec.setdefault("section_id", f"sec_{idx}")
        sec_rec["latent_id"] = hid
        norm_secs.append(sec_rec)
        if hid not in handle_sigs:
            handle_sigs[hid] = _extract_sig64(sh, str(sec_rec.get("text", hid)))

    if not sec_handles and raw_secs:
        for idx, s in enumerate(raw_secs):
            sec_rec = dict(s) if isinstance(s, dict) else {"text": str(s)}
            hid = str(sec_rec.get("latent_id") or f"m1_sec_{idx}")
            sec_handles.append(hid)
            norm_secs.append(sec_rec)
            handle_sigs.setdefault(hid, compute_key_sig64(str(sec_rec.get("text", hid))))

    up_tiers = [[_extract_handle_id(h, "up") for h in tier] for tier in raw_up]
    down_tiers = [[_extract_handle_id(h, "down") for h in tier] for tier in raw_down]
    if not down_tiers:
        down_tiers = [[apex_handle]]

    return M1FallbackPyramid(
        apex_handle=apex_handle,
        overview_handle=apex_handle,
        global_up_tiers=up_tiers,
        global_down_tiers=down_tiers,
        section_handles=sec_handles,
        sections=norm_secs,
        handle_sigs=handle_sigs,
    )


# ---------------------------------------------------------------------------
# Entry Normalization, Signature & Placeholder Gate
# ---------------------------------------------------------------------------


_INLINE_IO_FIELD_RE = re.compile(r",\s*(type|description)\s*:\s*", re.IGNORECASE)


def _parse_inline_io_spec(raw_text: str) -> Dict[str, Any]:
    """Parse `'name, type: T, description: D'` or `'name: T'` into a normalized I/O dict."""
    text = str(raw_text or "").strip()
    matches = list(_INLINE_IO_FIELD_RE.finditer(text))
    if not matches:
        if ":" in text:
            nm, _, tp = text.partition(":")
            return {"name": nm.strip(), "type": tp.strip() or "Any"}
        return {"name": text, "type": "Any"}

    name_part = text[: matches[0].start()].strip()
    typ = "Any"
    desc = ""
    if ":" in name_part:
        nm_only, _, tp_only = name_part.partition(":")
        name_part = nm_only.strip()
        if tp_only.strip():
            typ = tp_only.strip()
    for idx, m in enumerate(matches):
        key = m.group(1).lower()
        val_start = m.end()
        val_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        val = text[val_start:val_end].strip()
        if key == "type" and val:
            typ = val
        elif key == "description" and val:
            desc = val
    rec: Dict[str, Any] = {"name": name_part or "arg", "type": typ or "Any"}
    if desc:
        rec["description"] = desc
    return rec


def _norm_io_list(raw: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if isinstance(item, dict):
            raw_name = str(item.get("name") or f"arg_{idx}")
            parsed = _parse_inline_io_spec(raw_name) if _INLINE_IO_FIELD_RE.search(raw_name) else None
            name = parsed["name"] if parsed is not None else raw_name
            raw_typ = str(item.get("type") or "").strip()
            if parsed is not None and (not raw_typ or raw_typ == "Any"):
                typ = str(parsed.get("type") or "Any")
            else:
                typ = raw_typ or (str(parsed.get("type")) if parsed is not None else "Any")
            rec: Dict[str, Any] = {"name": name, "type": typ}
            desc = str(item.get("description") or (parsed.get("description") if parsed is not None else "") or "").strip()
            if desc:
                rec["description"] = desc
            out.append(rec)
        elif isinstance(item, str):
            parsed = _parse_inline_io_spec(item)
            if not parsed["name"]:
                parsed["name"] = f"arg_{idx}"
            out.append(parsed)
    return out


def _is_leaked_placeholder_token(token: str, spec_text: str = "") -> bool:
    t = str(token or "").strip()
    if not t:
        return False
    if t.startswith("<") and t.endswith(">"):
        return True
    if t in _PLACEHOLDER_STEMS and (not spec_text or t not in spec_text):
        return True
    return False


def _norm_conode_contracts(raw: Any, spec_text: str = "") -> Dict[str, Dict[str, Any]]:
    """Normalize dict, list-of-dicts, or list-of-strings co_node_contracts, filtering placeholder leaks."""
    out: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            ks = str(k or "").strip()
            if not ks or _is_leaked_placeholder_token(ks, spec_text):
                continue
            out[ks] = dict(v) if isinstance(v, dict) else {"agreement": str(v)}
    elif isinstance(raw, list):
        for idx, item in enumerate(raw):
            if isinstance(item, dict):
                key = str(
                    item.get("co_node")
                    or item.get("peer")
                    or item.get("target")
                    or item.get("partner")
                    or item.get("name")
                    or item.get("producer")
                    or item.get("consumer")
                    or f"contract_{idx}"
                ).strip()
                if not _is_leaked_placeholder_token(key, spec_text):
                    out[key] = dict(item)
            elif isinstance(item, str) and item.strip():
                txt = item.strip()
                if ":" in txt:
                    k_part, _, v_part = txt.partition(":")
                    key = k_part.strip() or f"contract_{idx}"
                    if not _is_leaked_placeholder_token(key, spec_text):
                        out[key] = {"agreement": v_part.strip() or txt}
                else:
                    out[f"contract_{idx}"] = {"agreement": txt}
    return out


def _is_placeholder_brief(brief_text: str, name: str = "") -> bool:
    """Return True if brief is empty, < 5 words, boilerplate placeholder, or merely repeats name."""
    s = str(brief_text or "").strip()
    if not s:
        return True
    if s.startswith("Component ") or s.startswith("Required specification symbol "):
        return True
    words = [w for w in re.split(r"\s+", s) if w]
    if len(words) < 5:
        return True
    name_s = str(name or "").strip().lower()
    if name_s:
        if s.lower() == name_s:
            return True
        sum_tokens = set(re.findall(r"[a-z0-9_]+", s.lower()))
        name_tokens = {name_s} | set(re.findall(r"[a-z0-9]+", name_s))
        if sum_tokens and sum_tokens <= name_tokens:
            return True
    return False


def _canonical_type(raw_type: str) -> str:
    t = str(raw_type or "Any").strip()
    t = re.sub(r"\blist\[", "List[", t)
    t = re.sub(r"\bdict\[", "Dict[", t)
    t = re.sub(r"\btuple\[", "Tuple[", t)
    t = re.sub(r"\bobject\b", "Any", t)
    return t


def _types_compatible(t_prod: str, t_cons: str) -> bool:
    a = _canonical_type(t_prod).lower()
    b = _canonical_type(t_cons).lower()
    if a == b or a == "any" or b == "any":
        return True
    if a.split("[")[0] == b.split("[")[0]:
        return True
    return False


def _extract_signature_io_fallback(
    signature: str,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """AST-parse a Python `def ...:` signature string to extract parameter and return I/O specs."""
    sig_s = str(signature or "").strip()
    if not sig_s or "def " not in sig_s:
        return [], []
    if not sig_s.endswith(":"):
        sig_s = f"{sig_s}:"
    try:
        mod = ast.parse(f"{sig_s}\n    pass")
    except SyntaxError:
        return [], []
    if not mod.body or not isinstance(mod.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return [], []
    fn = mod.body[0]
    inputs: List[Dict[str, str]] = []
    pos_args = list(getattr(fn.args, "posonlyargs", [])) + list(fn.args.args)
    for arg in pos_args:
        if arg.arg in ("self", "cls") and arg.annotation is None:
            continue
        typ = _canonical_type(ast.unparse(arg.annotation)) if arg.annotation is not None else "Any"
        inputs.append({"name": arg.arg, "type": typ})
    if fn.args.vararg is not None:
        va = fn.args.vararg
        typ = _canonical_type(ast.unparse(va.annotation)) if va.annotation is not None else "Any"
        inputs.append({"name": f"*{va.arg}", "type": typ})
    for arg in fn.args.kwonlyargs:
        typ = _canonical_type(ast.unparse(arg.annotation)) if arg.annotation is not None else "Any"
        inputs.append({"name": arg.arg, "type": typ})
    if fn.args.kwarg is not None:
        ka = fn.args.kwarg
        typ = _canonical_type(ast.unparse(ka.annotation)) if ka.annotation is not None else "Any"
        inputs.append({"name": f"**{ka.arg}", "type": typ})
    outputs: List[Dict[str, str]] = []
    if fn.returns is not None:
        outputs.append({"name": "result", "type": _canonical_type(ast.unparse(fn.returns))})
    return inputs, outputs


def _has_complete_callable_signature(signature: str, kind: str, inputs: Sequence[Dict[str, Any]]) -> bool:
    """Verify non-exception callables carry a concrete AST-valid signature with non-empty parameters when inputs exist."""
    kind_l = str(kind or "function").strip().lower()
    sig_s = str(signature or "").strip()
    if kind_l == "exception":
        return bool(sig_s)
    if kind_l in ("class", "dataclass"):
        return sig_s.startswith("class ")
    if not sig_s or "(...)" in sig_s or "..." in sig_s:
        return False
    if "def " not in sig_s:
        return False
    probe = sig_s if sig_s.endswith(":") else f"{sig_s}:"
    try:
        mod = ast.parse(f"{probe}\n    pass\n")
    except SyntaxError:
        return False
    if not mod.body or not isinstance(mod.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    fn = mod.body[0]
    param_count = (
        len(fn.args.posonlyargs)
        + len(fn.args.args)
        + len(fn.args.kwonlyargs)
        + (1 if fn.args.vararg else 0)
        + (1 if fn.args.kwarg else 0)
    )
    if param_count == 0:
        return not bool(inputs)
    return True


def _validate_entry_contract(entry: Dict[str, Any]) -> List[str]:
    """Return list of missing or defective contract fields on a Pass-1 sub_node entry."""
    name = str(entry.get("name") or "").strip()
    kind = str(entry.get("kind") or "function").strip().lower()
    brief = str(entry.get("description") or entry.get("summary") or "").strip()
    signature = str(entry.get("signature") or "").strip()
    in_file = bool(entry.get("in_file", False))
    is_dense = bool(entry.get("is_dense", False))

    defects: List[str] = []
    if _is_placeholder_brief(brief, name):
        defects.append("placeholder_description")

    is_grouping_only = (not in_file) and is_dense and (not signature) and kind in _NON_LEAF_KINDS
    if kind == "exception" or is_grouping_only:
        return defects

    norm_in = _norm_io_list(entry.get("inputs"))
    if not _has_complete_callable_signature(signature, kind, norm_in):
        defects.append("missing_or_incomplete_signature")
    zero_arg = bool(re.search(r"\(\s*\)", signature)) and kind not in ("function", "method", "helper", "leaf")
    if not norm_in and not zero_arg and kind not in ("class", "dataclass"):
        if not re.search(r"\(\s*\)", signature):
            defects.append("missing_inputs")
    norm_out = _norm_io_list(entry.get("outputs"))
    if not norm_out and kind not in ("class", "dataclass"):
        defects.append("missing_outputs")
    return defects


def _has_substantive_contract(node: OntologyNodeSpec) -> bool:
    """Return True iff node has a non-placeholder description and substantive I/O or exception contract."""
    if _is_placeholder_brief(node.summary, node.name):
        return False
    if str(node.kind or "").strip().lower() == "exception":
        return True
    sig_s = str(node.signature or "")
    has_zero_arg = ("()" in sig_s) or bool(re.search(r"\(\s*\)", sig_s))
    return bool(node.outputs) and (bool(node.inputs) or has_zero_arg)


def _normalize_subnode_entries(doc_or_list: Any, *, spec_text: str = "") -> List[Dict[str, Any]]:
    """Normalize plain-English (`parts`/`needs_subparts`/`description`/`shared_interfaces`) and legacy YAML entries."""
    raw_list: Any = None
    if isinstance(doc_or_list, list):
        raw_list = doc_or_list
    elif isinstance(doc_or_list, dict):
        for key in ("parts", "sub_nodes", "sub_node", "subnodes", "nodes", "components", "helpers"):
            val = doc_or_list.get(key)
            if isinstance(val, list):
                raw_list = val
                break
    if not isinstance(raw_list, list):
        return []
    normalized: List[Dict[str, Any]] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        nm = str(
            item.get("name")
            or item.get("node_name")
            or item.get("symbol")
            or item.get("id")
            or ""
        ).strip()
        if not nm or _is_leaked_placeholder_token(nm, spec_text):
            continue
        cp = dict(item)
        cp["name"] = nm
        cp["kind"] = str(
            item.get("kind")
            or item.get("node_kind")
            or item.get("type")
            or "function"
        ).strip().lower()
        sig_val = str(
            item.get("signature")
            or item.get("def_signature")
            or item.get("contract_signature")
            or ""
        ).strip()
        cp["signature"] = sig_val
        desc_val = str(
            item.get("description")
            or item.get("summary")
            or item.get("definition")
            or ""
        ).strip()
        cp["description"] = desc_val
        cp["summary"] = desc_val
        cp["co_node_contracts"] = _norm_conode_contracts(
            item.get("shared_interfaces")
            or item.get("co_node_contracts")
            or item.get("conode_contracts"),
            spec_text=spec_text,
        )
        cp["inputs"] = _norm_io_list(item.get("inputs"))
        cp["outputs"] = _norm_io_list(item.get("outputs"))
        deps_raw = item.get("dependencies") or []
        cp["dependencies"] = [
            str(d).strip()
            for d in (deps_raw if isinstance(deps_raw, list) else [deps_raw])
            if str(d).strip() and not _is_leaked_placeholder_token(str(d), spec_text)
        ]
        if "is_dense" in item:
            cp["is_dense"] = bool(item.get("is_dense"))
        elif "needs_subparts" in item:
            cp["is_dense"] = bool(item.get("needs_subparts"))
        if "in_file" in item:
            cp["in_file"] = bool(item.get("in_file"))
        elif "is_small_helper" in item:
            cp["in_file"] = bool(item.get("is_small_helper"))
        elif "needs_subparts" in item:
            cp["in_file"] = not bool(item.get("needs_subparts"))
        cp["folder_backed"] = True
        cp["signature_valid"] = _has_complete_callable_signature(sig_val, cp["kind"], cp["inputs"])
        normalized.append(cp)
    return normalized


def _extract_verbatim_spec_signatures(spec_text: str, req_syms: Sequence[str]) -> Dict[str, str]:
    """Extract exact `def sym(...) -> ...` or `class sym(ValueError)` signatures from `spec_text`."""
    text = str(spec_text or "")
    out: Dict[str, str] = {}
    if not text:
        return out
    for raw_sym in req_syms:
        sym = str(raw_sym or "").strip()
        if not sym:
            continue
        esc = re.escape(sym)
        if sym.endswith(("Error", "Exception")):
            m_exc = re.search(rf"DEFINE\s+{esc}\s*:[^\n]*ValueError", text)
            if m_exc:
                out[sym] = f"class {sym}(ValueError)"
            continue
        m_def = re.search(
            rf"DEFINE\s+{esc}\s*:[^\n]*?({esc}\([^)\n]*\)(?:\s*->\s*[^.\n`]+)?)",
            text,
        )
        cand = m_def.group(1).strip() if m_def else ""
        if not cand:
            m_any = re.search(
                rf"(?<![A-Za-z0-9_])({esc}\([^)\n]*\)\s*->\s*[^:\n`]+)",
                text,
            )
            if m_any:
                cand = m_any.group(1).strip()
            else:
                m_plain = re.search(rf"(?<![A-Za-z0-9_])({esc}\([^)\n]*\))", text)
                if m_plain:
                    cand = m_plain.group(1).strip()
        if cand:
            cand = cand.rstrip(" .:`")
            if not cand.startswith("def "):
                cand = f"def {cand}"
            if not cand.endswith(":"):
                cand = f"{cand}:"
            out[sym] = cand
    return out


def _synthesize_signature_from_io(
    name: str,
    kind: str,
    inputs: Sequence[Dict[str, Any]],
    outputs: Sequence[Dict[str, Any]],
) -> str:
    """Synthesize a non-empty typed signature when inputs/outputs are present."""
    clean_name = str(name or "step").strip() or "step"
    kind_l = str(kind or "function").strip().lower()
    if kind_l == "exception" or clean_name.endswith(("Error", "Exception")):
        return f"class {clean_name}(ValueError)"
    if kind_l in ("class", "dataclass"):
        return f"class {clean_name}:"
    params: List[str] = []
    if kind_l == "method":
        params.append("self")
    for idx, inp in enumerate(inputs):
        p_nm = re.sub(r"[^A-Za-z0-9_*]", "_", str(inp.get("name") or f"arg_{idx}")).strip("_") or f"arg_{idx}"
        if p_nm in ("self", "cls") and kind_l == "method":
            continue
        p_tp = _canonical_type(str(inp.get("type") or "Any"))
        params.append(f"{p_nm}: {p_tp}")
    if not params or (kind_l == "method" and params == ["self"]):
        params.append("value: Any")
    ret_tp = _canonical_type(str(outputs[0].get("type") or "Any")) if outputs else "Any"
    return f"def {clean_name}({', '.join(params)}) -> {ret_tp}:"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _deserialize_ontology_node(raw: Dict[str, Any]) -> OntologyNodeSpec:
    return OntologyNodeSpec(
        node_id=str(raw["node_id"]),
        addr=str(raw.get("addr", "0")),
        name=str(raw.get("name", "node")),
        kind=str(raw.get("kind", "function")),
        level=int(raw.get("level", 1)),
        super_node_id=raw.get("super_node_id"),
        in_file=bool(raw.get("in_file", False)),
        is_dense=bool(raw.get("is_dense", False)),
        estimated_lines=int(raw.get("estimated_lines", 24)),
        latent_id=str(raw.get("latent_id", "")),
        sig64=[float(x) for x in (raw.get("sig64") or [0.0] * 64)],
        recurrent_steps=int(raw.get("recurrent_steps", 4)),
        summary=str(raw.get("summary", "")),
        signature=str(raw.get("signature", "")),
        inputs=list(raw.get("inputs") or []),
        outputs=list(raw.get("outputs") or []),
        sub_node_ids=list(raw.get("sub_node_ids") or []),
        co_node_ids=list(raw.get("co_node_ids") or []),
        co_node_contracts=dict(raw.get("co_node_contracts") or {}),
        dependencies=list(raw.get("dependencies") or []),
        aligned_section_ids=list(raw.get("aligned_section_ids") or []),
        pass1_origin_ids=list(raw.get("pass1_origin_ids") or []),
        status=str(raw.get("status", "pending")),
        metadata=dict(raw.get("metadata") or {}),
    )


def _deserialize_m1_view(raw: Dict[str, Any]) -> M1FallbackPyramid:
    return M1FallbackPyramid(
        apex_handle=str(raw.get("apex_handle") or "m1_apex"),
        overview_handle=str(raw.get("overview_handle") or raw.get("apex_handle") or "m1_apex"),
        global_up_tiers=[[str(x) for x in tier] for tier in (raw.get("global_up_tiers") or [])],
        global_down_tiers=[[str(x) for x in tier] for tier in (raw.get("global_down_tiers") or [])],
        section_handles=[str(x) for x in (raw.get("section_handles") or [])],
        sections=[dict(s) for s in (raw.get("sections") or [])],
        handle_sigs={str(k): [float(v) for v in vec] for k, vec in (raw.get("handle_sigs") or {}).items()},
    )


# ---------------------------------------------------------------------------
# Tree Relinking, Pipeline Stages & OOP Encapsulation
# ---------------------------------------------------------------------------


def _relink_tree_nodes(
    root_id: str,
    nodes: Dict[str, OntologyNodeSpec],
    *,
    preserve_existing_conodes: bool = False,
) -> None:
    """Rebuild `sub_node_ids`, `addr`, `level`, and `co_node_ids` cleanly from `super_node_id`."""
    for n in nodes.values():
        n.sub_node_ids = []
    for nid, n in nodes.items():
        if n.super_node_id and n.super_node_id in nodes:
            nodes[n.super_node_id].sub_node_ids.append(nid)

    def _walk(nid: str, addr: str, level: int) -> None:
        node = nodes[nid]
        node.addr = addr
        node.level = level
        for idx, cid in enumerate(node.sub_node_ids):
            _walk(cid, f"{addr}_{idx}", level + 1)

    if root_id in nodes:
        _walk(root_id, "0", 0)
    for n in nodes.values():
        if n.super_node_id and n.super_node_id in nodes:
            co_peers = [s for s in nodes[n.super_node_id].sub_node_ids if s != n.node_id]
            if preserve_existing_conodes:
                merged = list(dict.fromkeys(co_peers + [c for c in n.co_node_ids if c in nodes and c != n.node_id]))
                n.co_node_ids = merged
            else:
                n.co_node_ids = co_peers


def _classify_pipeline_stage(
    node: OntologyNodeSpec,
    super_node: Optional[OntologyNodeSpec] = None,
) -> str:
    """Classify a helper `sub_node` into its general pipeline stage."""
    name_l = str(node.name or "").lower()
    text = f"{node.name} {node.summary} {node.signature}".lower()

    if any(k in name_l for k in ("parse", "token", "lex", "scan", "decode")) or any(
        k in text for k in ("tokenize", "lexer", "parser", "syntax_tree", "decode")
    ):
        return "parse"
    if any(k in name_l for k in ("resolv", "lookup", "get_", "fetch", "find_")) or any(
        k in text for k in ("lookup", "resolve", "fetch")
    ):
        return "lookup"
    if any(k in name_l for k in ("compar", "relop", "match", "diff")) or any(
        k in text for k in ("comparison", "predicate", "matcher")
    ):
        return "compare"
    if any(k in name_l for k in ("transform", "normaliz", "format", "convert", "encode", "map_")) or any(
        k in text for k in ("transform", "normalize", "format", "convert", "encode")
    ):
        return "transform"
    if any(k in name_l for k in ("evaluat", "eval_", "aggregat", "comput", "reduc")) or any(
        k in text for k in ("evaluate", "aggregate", "compute", "reducer")
    ):
        return "eval"
    if super_node is not None:
        sup_text = f"{super_node.name} {super_node.summary}".lower()
        if any(k in sup_text for k in ("parse", "token", "lex")):
            return "parse"
    return "other"


def _stages_compatible_for_merge(
    n1: OntologyNodeSpec,
    n2: OntologyNodeSpec,
    super_node: Optional[OntologyNodeSpec] = None,
    *,
    allow_micro_fold: bool = False,
) -> bool:
    """Return True only when two `sub_nodes` share stage, compatible I/O, and non-disjoint dependencies."""
    if _is_placeholder_brief(n1.summary, n1.name) or _is_placeholder_brief(n2.summary, n2.name):
        return False
    sub1 = _has_substantive_contract(n1)
    sub2 = _has_substantive_contract(n2)
    if not (sub1 and sub2):
        if not allow_micro_fold:
            return False
        micro1 = int(n1.estimated_lines or 25) < 12 and n1.kind != "exception"
        micro2 = int(n2.estimated_lines or 25) < 12 and n2.kind != "exception"
        c1_any = bool(n1.outputs or n1.inputs or n1.signature)
        c2_any = bool(n2.outputs or n2.inputs or n2.signature)
        if not ((c1_any and micro2) or (c2_any and micro1)):
            return False
    s1 = _classify_pipeline_stage(n1, super_node=super_node)
    s2 = _classify_pipeline_stage(n2, super_node=super_node)
    if s1 != s2:
        return False
    if int(n1.estimated_lines or 25) + int(n2.estimated_lines or 25) > 70:
        return False
    deps1 = {str(d).strip() for d in (n1.dependencies or []) if str(d).strip()}
    deps2 = {str(d).strip() for d in (n2.dependencies or []) if str(d).strip()}
    if deps1 and deps2 and deps1.isdisjoint(deps2):
        return False
    in1 = [_canonical_type(str(i.get("type", "Any"))) for i in (n1.inputs or [])]
    in2 = [_canonical_type(str(i.get("type", "Any"))) for i in (n2.inputs or [])]
    out1 = [_canonical_type(str(o.get("type", "Any"))) for o in (n1.outputs or [])]
    out2 = [_canonical_type(str(o.get("type", "Any"))) for o in (n2.outputs or [])]
    if in1 and in2 and len(in1) != len(in2):
        return False
    if any(not _types_compatible(a, b) for a, b in zip(in1, in2) if a != "Any" and b != "Any"):
        return False
    if out1 and out2 and any(not _types_compatible(a, b) for a, b in zip(out1, out2) if a != "Any" and b != "Any"):
        return False
    has_concrete_1 = any(t != "Any" for t in (in1 + out1))
    has_concrete_2 = any(t != "Any" for t in (in2 + out2))
    if not has_concrete_1 and not has_concrete_2:
        return False
    return True


def collapse_single_subnode_wrappers(
    root_id: str,
    nodes: Dict[str, OntologyNodeSpec],
    stats: Optional[TwoPassExpansionStats] = None,
    protected_subnode_names: Optional[Set[str]] = None,
) -> int:
    """Collapse non-root 1-sub_node wrapper nodes `P -> [C]` where `C` is a leaf into `P`."""
    protected = set(protected_subnode_names or ())
    collapsed_count = 0
    changed = True
    while changed:
        changed = False
        for pid in list(nodes.keys()):
            if pid not in nodes or pid == root_id:
                continue
            p_node = nodes[pid]
            p_role = (
                str((p_node.metadata or {}).get("oop_role") or "").strip()
                if isinstance(p_node.metadata, dict)
                else ""
            )
            if p_node.level < 1 or p_node.kind.lower() == "package" or p_role == "component_class":
                continue
            live_subs = [cid for cid in p_node.sub_node_ids if cid in nodes]
            if len(live_subs) != 1:
                continue
            cid = live_subs[0]
            c_node = nodes[cid]
            if c_node.name in protected:
                continue
            c_live_subs = [gc for gc in c_node.sub_node_ids if gc in nodes]
            if c_live_subs or not (c_node.in_file or len(c_node.sub_node_ids) == 0):
                continue

            nodes.pop(cid)
            p_node.in_file = True
            p_node.is_dense = False
            p_node.sub_node_ids = []
            if c_node.summary and c_node.summary.strip() and c_node.summary.strip() not in (p_node.summary or ""):
                joined = f"{p_node.summary.strip()}; {c_node.summary.strip()}".strip("; ")
                p_node.summary = sanitize_planplan_text(joined[:320])
            p_node.estimated_lines = max(20, min(40, max(int(p_node.estimated_lines or 24), int(c_node.estimated_lines or 24))))
            for orig_id in c_node.pass1_origin_ids:
                if orig_id not in p_node.pass1_origin_ids:
                    p_node.pass1_origin_ids.append(orig_id)
            for sid in c_node.aligned_section_ids:
                if sid not in p_node.aligned_section_ids:
                    p_node.aligned_section_ids.append(sid)
            if not p_node.inputs and c_node.inputs:
                p_node.inputs = list(c_node.inputs)
            if not p_node.outputs and c_node.outputs:
                p_node.outputs = list(c_node.outputs)
            for dep in c_node.dependencies:
                if dep not in (pid, p_node.name, cid, c_node.name) and dep not in p_node.dependencies:
                    p_node.dependencies.append(dep)
            for other_id, rec in (c_node.co_node_contracts or {}).items():
                if other_id != pid and other_id in nodes and other_id not in p_node.co_node_contracts:
                    upd = dict(rec)
                    if upd.get("producer_id") == cid:
                        upd["producer_id"] = pid
                        upd["producer_name"] = p_node.name
                    if upd.get("consumer_id") == cid:
                        upd["consumer_id"] = pid
                        upd["consumer_name"] = p_node.name
                    p_node.co_node_contracts[other_id] = upd
            for other in nodes.values():
                new_deps: List[str] = []
                for d in other.dependencies:
                    mapped = p_node.name if d in (cid, c_node.name) else d
                    if mapped not in (other.node_id, other.name) and mapped not in new_deps:
                        new_deps.append(mapped)
                other.dependencies = new_deps
                new_co: List[str] = []
                for co_id in other.co_node_ids:
                    mapped_co = pid if co_id == cid else co_id
                    if mapped_co != other.node_id and mapped_co not in new_co:
                        new_co.append(mapped_co)
                other.co_node_ids = new_co
                if cid in other.co_node_contracts:
                    rec = dict(other.co_node_contracts.pop(cid))
                    if rec.get("producer_id") == cid:
                        rec["producer_id"] = pid
                        rec["producer_name"] = p_node.name
                    if rec.get("consumer_id") == cid:
                        rec["consumer_id"] = pid
                        rec["consumer_name"] = p_node.name
                    if pid != other.node_id and pid not in other.co_node_contracts:
                        other.co_node_contracts[pid] = rec
            if stats is not None:
                stats.pass2_collapsed_merges += 1
            collapsed_count += 1
            changed = True
    if collapsed_count > 0:
        _relink_tree_nodes(root_id, nodes, preserve_existing_conodes=True)
    return collapsed_count


def compute_bottom_up_waves(nodes: Dict[str, OntologyNodeSpec]) -> List[List[str]]:
    """Compute topological bottom-up waves placing atomic producers ahead of downstream consumers."""
    if not nodes:
        return []
    by_name: Dict[str, str] = {n.name: nid for nid, n in nodes.items() if n.name}
    preds: Dict[str, Set[str]] = {nid: set() for nid in nodes}
    for nid, n in nodes.items():
        for cid in n.sub_node_ids:
            if cid in nodes and cid != nid:
                preds[nid].add(cid)
        for dep in n.dependencies:
            pid = dep if dep in nodes else by_name.get(dep)
            if pid and pid != nid:
                preds[nid].add(pid)
        for other_id, rec in (n.co_node_contracts or {}).items():
            if isinstance(rec, dict) and rec.get("consumer_id") == nid:
                pid = str(rec.get("producer_id") or other_id)
                if pid in nodes and pid != nid:
                    preds[nid].add(pid)

    exc_ids = [
        nid for nid, n in nodes.items()
        if n.in_file and (n.kind == "exception" or n.name.endswith(("Error", "Exception")))
    ]
    non_exc_leaves = [nid for nid, n in nodes.items() if n.in_file and nid not in exc_ids]
    stage_of: Dict[str, str] = {
        nid: _classify_pipeline_stage(nodes[nid], super_node=nodes.get(nodes[nid].super_node_id or ""))
        for nid in nodes
    }
    oop_role_of: Dict[str, str] = {
        nid: (
            str((n.metadata or {}).get("oop_role") or "").strip()
            if isinstance(n.metadata, dict)
            else ""
        )
        for nid, n in nodes.items()
    }
    owner_of: Dict[str, str] = {}
    init_by_owner: Dict[str, List[str]] = {}
    init_nids: Set[str] = set()
    for nid, n in nodes.items():
        meta = n.metadata if isinstance(n.metadata, dict) else {}
        owner_cls = str(meta.get("oop_owner_class") or "").strip()
        if not owner_cls and n.super_node_id and n.super_node_id in nodes:
            sup = nodes[n.super_node_id]
            sup_meta = sup.metadata if isinstance(sup.metadata, dict) else {}
            if sup.kind == "class" or str(sup_meta.get("oop_role") or "").strip() == "component_class":
                owner_cls = str(sup.name or "").strip()
        if owner_cls:
            owner_of[nid] = owner_cls
        is_init = (
            n.name == "__init__"
            or n.name.endswith(".__init__")
            or str(meta.get("oop_method_name") or "").strip() == "__init__"
        )
        if is_init and owner_cls:
            init_nids.add(nid)
            init_by_owner.setdefault(owner_cls, []).append(nid)

    def _has_pred_path(start_nid: str, target_nid: str) -> bool:
        visited: Set[str] = set()
        stack = [start_nid]
        while stack:
            cur = stack.pop()
            if cur == target_nid:
                return True
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(p for p in preds.get(cur, ()) if p not in visited)
        return False

    for owner_cls, owner_inits in init_by_owner.items():
        for mid, mnode in nodes.items():
            if mid in init_nids or oop_role_of.get(mid) == "component_class":
                continue
            if owner_of.get(mid) != owner_cls:
                continue
            for init_nid in owner_inits:
                if init_nid != mid and not _has_pred_path(init_nid, mid):
                    preds[mid].add(init_nid)

    for nid, n in nodes.items():
        if oop_role_of.get(nid) == "component_class":
            cls_nm = str(n.name or "").strip()
            meta = n.metadata if isinstance(n.metadata, dict) else {}
            wrapper_id = str(meta.get("oop_wrapper_node_id") or "").strip()
            for mid, mnode in nodes.items():
                if mid == nid:
                    continue
                m_meta = mnode.metadata if isinstance(mnode.metadata, dict) else {}
                if cls_nm and str(m_meta.get("oop_owner_class") or "").strip() == cls_nm:
                    preds[nid].add(mid)
            if wrapper_id and wrapper_id in nodes and wrapper_id != nid:
                preds[wrapper_id].add(nid)
    producer_leaf_ids = [
        nid for nid in non_exc_leaves if stage_of[nid] in ("parse", "lookup", "compare", "transform")
    ]
    for nid in non_exc_leaves:
        for eid in exc_ids:
            preds[nid].add(eid)
        if stage_of[nid] == "eval" and producer_leaf_ids:
            for pid in producer_leaf_ids:
                if pid != nid:
                    if oop_role_of.get(nid) == "method" and oop_role_of.get(pid) == "thin_wrapper":
                        continue
                    preds[nid].add(pid)

    layer: Dict[str, int] = {nid: 0 for nid in nodes}
    for _ in range(len(nodes) + 1):
        updated = False
        for nid, pset in preds.items():
            if not pset:
                continue
            cand = 1 + max(layer[p] for p in pset)
            if cand > layer[nid] and cand <= len(nodes):
                layer[nid] = cand
                updated = True
        if not updated:
            break

    max_layer = max(layer.values(), default=0)
    waves: List[List[str]] = []
    for lyr in range(max_layer + 1):
        w_ids = [nid for nid, lv in layer.items() if lv == lyr]
        if w_ids:
            waves.append(
                sorted(
                    w_ids,
                    key=lambda i: (
                        0 if nodes[i].in_file else 1,
                        0 if stage_of.get(i) == "parse" else 1,
                        nodes[i].addr,
                    ),
                )
            )
    return waves


def rehydrate_ontology_result(data: Dict[str, Any]) -> TwoPassOntologyResult:
    """Rehydrate a `TwoPassOntologyResult` from `stage_03b_m3a_pass2.json` in zero M3A calls."""
    root_id = str(data["root_id"])
    nodes = {
        str(k): _deserialize_ontology_node(v)
        for k, v in (data.get("nodes") or {}).items()
    }
    stats = TwoPassExpansionStats(**dict(data.get("stats") or {}))
    collapse_single_subnode_wrappers(root_id, nodes, stats=stats)
    waves = compute_bottom_up_waves(nodes) if nodes else [list(w) for w in (data.get("waves_bottom_up") or [])]
    stats.final_total_nodes = len(nodes)
    stats.final_leaf_nodes = sum(1 for n in nodes.values() if n.in_file)
    stats.final_non_leaf_nodes = stats.final_total_nodes - stats.final_leaf_nodes
    stats.levels_reached = max((n.level for n in nodes.values()), default=0)
    return TwoPassOntologyResult(
        root_id=root_id,
        pass1_draft_nodes={
            str(k): _deserialize_ontology_node(v)
            for k, v in (data.get("pass1_draft_nodes") or {}).items()
        },
        nodes=nodes,
        stats=stats,
        planplan_dir=data.get("planplan_dir"),
        core_files=list(data.get("core_files") or []),
        check_files=list(data.get("check_files") or []),
        waves_bottom_up=waves,
        conode_alignments=dict(data.get("conode_alignments") or {}),
    )


def _to_pascal_case(name: str) -> str:
    """Convert a snake_case or mixed identifier into PascalCase."""
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", str(name or "").strip()) if p]
    out: List[str] = []
    for part in parts:
        sub_parts = re.findall(r"[A-Z]+(?=[A-Z][a-z]|$)|[A-Z]?[a-z]+|[0-9]+", part)
        if sub_parts:
            out.extend(sp[:1].upper() + sp[1:] for sp in sub_parts)
        else:
            out.append(part[:1].upper() + part[1:])
    return "".join(out) or "Component"


def _rewrite_signature_as_method(signature: str, method_name: str) -> str:
    """Rewrite a Python `def` signature to `def <method_name>(self, ...):` preserving annotations/defaults."""
    clean_name = str(method_name or "step").strip() or "step"
    sig_s = str(signature or "").strip()
    if not sig_s or "def " not in sig_s:
        return f"def {clean_name}(self):"
    prefix_async = "async " if re.match(r"^\s*async\s+def\b", sig_s) else ""
    probe = sig_s if sig_s.endswith(":") else f"{sig_s}:"
    try:
        mod = ast.parse(f"{probe}\n    pass\n")
        if mod.body and isinstance(mod.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_ast = mod.body[0]
            fn_ast.name = clean_name
            pos_args = fn_ast.args.posonlyargs
            reg_args = fn_ast.args.args
            has_self = (bool(pos_args) and pos_args[0].arg == "self") or (
                not pos_args and bool(reg_args) and reg_args[0].arg == "self"
            )
            if not has_self:
                self_arg = ast.arg(arg="self", annotation=None)
                if pos_args:
                    pos_args.insert(0, self_arg)
                else:
                    reg_args.insert(0, self_arg)
            fn_ast.body = [ast.Pass()]
            ast.fix_missing_locations(mod)
            return ast.unparse(mod).splitlines()[0]
    except SyntaxError:
        pass
    rewritten = re.sub(
        r"^(\s*(?:async\s+)?def\s+)[A-Za-z_][A-Za-z0-9_]*",
        rf"\g<1>{clean_name}",
        probe,
    )
    if "(" in rewritten and not re.search(r"\(\s*self\b", rewritten):
        open_idx = rewritten.find("(")
        after = rewritten[open_idx + 1 :].lstrip()
        if after.startswith(")"):
            rewritten = f"{rewritten[: open_idx + 1]}self{rewritten[open_idx + 1 :]}"
        else:
            rewritten = f"{rewritten[: open_idx + 1]}self, {rewritten[open_idx + 1 :]}"
    if prefix_async and not rewritten.lstrip().startswith("async "):
        rewritten = f"async {rewritten.lstrip()}"
    return rewritten


def _fmt_fn_sig(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(fn_node, ast.AsyncFunctionDef) else "def"
    ret = f" -> {ast.unparse(fn_node.returns)}" if fn_node.returns is not None else ""
    return f"{prefix} {fn_node.name}({ast.unparse(fn_node.args)}){ret}"


def _infer_expr_shape(expr: Optional[ast.AST]) -> str:
    if expr is None:
        return ""
    if isinstance(expr, ast.Tuple):
        if not expr.elts:
            return "tuple"
        inner = ", ".join(_infer_expr_shape(e) or "Any" for e in expr.elts)
        return f"tuple[{inner}]"
    if isinstance(expr, (ast.List, ast.ListComp)):
        if isinstance(expr, ast.List) and expr.elts:
            elem_types = {_infer_expr_shape(e) or "Any" for e in expr.elts}
            elem = next(iter(elem_types)) if len(elem_types) == 1 else "Any"
            return f"list[{elem}]"
        return "list[Any]"
    if isinstance(expr, (ast.Dict, ast.DictComp)):
        return "dict[Any, Any]"
    if isinstance(expr, (ast.Set, ast.SetComp)):
        return "set[Any]"
    if isinstance(expr, ast.Constant):
        return "None" if expr.value is None else type(expr.value).__name__
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Name):
            return expr.func.id
        if isinstance(expr.func, ast.Attribute):
            return expr.func.attr
    return ""


def _infer_return_shape(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    if fn_node.returns is not None:
        ann = ast.unparse(fn_node.returns).strip()
        if ann:
            return ann
    shapes: List[str] = []
    stack: List[ast.AST] = list(fn_node.body)
    while stack:
        cur = stack.pop(0)
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(cur, ast.Return):
            shp = _infer_expr_shape(cur.value)
            if shp and shp not in shapes:
                shapes.append(shp)
        else:
            stack[:0] = list(ast.iter_child_nodes(cur))
    non_none = [s for s in shapes if s != "None"]
    return non_none[0] if non_none else (shapes[0] if shapes else "")


def _collect_self_fields(node: ast.AST) -> List[str]:
    call_func_ids = {
        id(n.func)
        for n in ast.walk(node)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    }
    fields: Set[str] = set()
    for n in ast.walk(node):
        if (
            isinstance(n, ast.Attribute)
            and id(n) not in call_func_ids
            and isinstance(n.value, ast.Name)
            and n.value.id == "self"
        ):
            fields.add(n.attr)
    return sorted(fields)


def extract_ast_object_form(
    code_str: str,
    fallback_name: str = "",
    default_owner_class: str = "",
) -> Dict[str, Any]:
    """Deterministically extract calling form, signatures, self fields, and return shape via AST."""
    src = str(code_str or "").strip()
    if not src:
        return {"parsed": False}
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return {"parsed": False}

    top_classes = [s for s in tree.body if isinstance(s, ast.ClassDef)]
    top_funcs = [s for s in tree.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))]
    fb_leaf = fallback_name.split(".")[-1].strip() if fallback_name else ""

    def _is_exc_cls(cls: ast.ClassDef) -> bool:
        if cls.name.endswith(("Error", "Exception")):
            return True
        return any(
            (isinstance(b, ast.Name) and b.id.endswith(("Error", "Exception")))
            for b in cls.bases
        )

    chosen_cls: Optional[ast.ClassDef] = None
    if default_owner_class:
        chosen_cls = next((c for c in top_classes if c.name == default_owner_class), None)
    if chosen_cls is None and fb_leaf:
        chosen_cls = next((c for c in top_classes if c.name == fb_leaf), None)
    if chosen_cls is None and not (fb_leaf and any(f.name == fb_leaf for f in top_funcs)):
        chosen_cls = next((c for c in top_classes if not _is_exc_cls(c)), None)

    out: Dict[str, Any] = {
        "parsed": True,
        "calling_form": "",
        "ratified_symbol": "",
        "signature": "",
        "oop_owner_class": "",
        "oop_method_name": "",
        "init_signature": "",
        "init_params": [],
        "self_fields": [],
        "method_signatures": {},
        "return_shape": "",
        "param_names": [],
    }

    if chosen_cls is not None:
        methods = [m for m in chosen_cls.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
        init_fn = next((m for m in methods if m.name == "__init__"), None)
        init_sig = _fmt_fn_sig(init_fn) if init_fn is not None else ""
        init_params = (
            [a.arg for a in (init_fn.args.posonlyargs + init_fn.args.args) if a.arg != "self"]
            if init_fn is not None
            else []
        )
        out["oop_owner_class"] = chosen_cls.name
        out["init_signature"] = init_sig
        out["init_params"] = init_params
        out["method_signatures"] = {m.name: _fmt_fn_sig(m) for m in methods}
        out["self_fields"] = _collect_self_fields(chosen_cls)

        target_m: Optional[ast.FunctionDef | ast.AsyncFunctionDef] = None
        if fb_leaf and fb_leaf != chosen_cls.name:
            target_m = next((m for m in methods if m.name == fb_leaf), None)
        if target_m is not None:
            out["calling_form"] = "class_method"
            out["oop_method_name"] = target_m.name
            out["ratified_symbol"] = target_m.name
            out["signature"] = _fmt_fn_sig(target_m)
            out["return_shape"] = _infer_return_shape(target_m)
            out["param_names"] = [
                a.arg for a in (target_m.args.posonlyargs + target_m.args.args) if a.arg != "self"
            ]
        elif init_sig:
            out["calling_form"] = "class_definition"
            out["ratified_symbol"] = chosen_cls.name
            out["signature"] = f"class {chosen_cls.name}:"
            out["param_names"] = list(init_params)
        else:
            out["calling_form"] = "class_definition"
            out["ratified_symbol"] = chosen_cls.name
            out["signature"] = f"class {chosen_cls.name}:"
        return out

    if top_funcs:
        fn = next((f for f in top_funcs if fb_leaf and f.name == fb_leaf), top_funcs[-1])
        all_pos = fn.args.posonlyargs + fn.args.args
        out["ratified_symbol"] = fn.name
        out["signature"] = _fmt_fn_sig(fn)
        out["return_shape"] = _infer_return_shape(fn)
        if all_pos and all_pos[0].arg == "self":
            out["calling_form"] = "class_method"
            out["oop_owner_class"] = default_owner_class
            out["oop_method_name"] = fn.name
            out["self_fields"] = _collect_self_fields(fn)
            out["param_names"] = [a.arg for a in all_pos[1:]]
            if fn.name == "__init__":
                out["init_signature"] = out["signature"]
                out["init_params"] = list(out["param_names"])
        else:
            out["calling_form"] = "standalone_function"
            out["param_names"] = [a.arg for a in all_pos]
    return out


# ---------------------------------------------------------------------------
# Primary M3A Two-Pass Ontology Pyramid Engine
# ---------------------------------------------------------------------------


class M3ATwoPassOntologyPyramid:
    """Two-Pass Reflective Call Graph Ontology Planner & Advisory Failure Diagnoser."""

    def __init__(
        self,
        latent_backend: Any,
        rcg_circuit: Optional[ActiveRCGCircuit] = None,
        rcg_bridge: Optional[Any] = None,
        safety_max_depth: int = 16,
        safety_max_nodes: int = 128,
        recurrent_steps: int = 4,
        max_resplit_children: int = 3,
        max_resplit_depth: int = 1,
        max_total_resplit_nodes: int = 6,
    ) -> None:
        self.latent_backend = latent_backend
        self.rcg_circuit: ActiveRCGCircuit = rcg_circuit if rcg_circuit is not None else ActiveRCGCircuit()
        self.rcg_bridge = rcg_bridge
        self.safety_max_depth = max(3, int(safety_max_depth))
        self.safety_max_nodes = max(16, int(safety_max_nodes))
        self.recurrent_steps = max(1, int(recurrent_steps))
        self.max_resplit_children = max(1, int(max_resplit_children))
        self.max_resplit_depth = max(0, int(max_resplit_depth))
        self.max_total_resplit_nodes = max(0, int(max_total_resplit_nodes))
        self._resplit_nodes_added = 0
        self._nodes: Dict[str, OntologyNodeSpec] = {}
        self._last_root_id: Optional[str] = None
        self.last_result: Optional[TwoPassOntologyResult] = None
        self._active_spec_text: str = ""
        self._active_received_context: Dict[str, Any] = {}
        self._prompt_locked_signatures: Dict[str, str] = {}

    def _apply_front_door_context(
        self,
        prompt_text: str,
        latent_ids: List[str],
        exclude_node_ids: Sequence[str] = (),
    ) -> Tuple[str, List[str]]:
        """Optionally prepend <1 ms front-door prior notes and merge live latent IDs."""
        attach_fn = getattr(self.rcg_bridge, "attach_core_front_door_context", None) if self.rcg_bridge is not None else None
        merged_ids = list(latent_ids)
        if not callable(attach_fn):
            return prompt_text, merged_ids
        try:
            res = attach_fn(
                prompt_text,
                backend=self.latent_backend,
                exclude_node_ids=list(exclude_node_ids),
                source_node_id="@rcg/m3a",
            )
        except TypeError:
            try:
                res = attach_fn(prompt_text, backend=self.latent_backend)
            except Exception:
                return prompt_text, merged_ids
        except Exception:
            return prompt_text, merged_ids

        def _hdr_prefix(blk: str) -> str:
            s = blk.lstrip()
            if s.startswith("--- PRIOR NOTES & DEFINITIONS ---") or s.startswith("Prior Notes & Definitions:"):
                return ""
            return "--- PRIOR NOTES & DEFINITIONS ---\n"

        enriched_text = prompt_text
        extra_ids: List[str] = []
        if isinstance(res, dict):
            notes_val = res.get("prior_notes") or res.get("notes_block")
            enriched_val = res.get("enriched_text") or res.get("prompt") or res.get("text")
            if isinstance(enriched_val, str) and enriched_val.strip():
                if prompt_text and prompt_text not in enriched_val:
                    header = _hdr_prefix(enriched_val)
                    enriched_text = f"{header}{enriched_val.rstrip()}\n\n{prompt_text}"
                else:
                    enriched_text = enriched_val
            elif isinstance(notes_val, str) and notes_val.strip():
                header = _hdr_prefix(notes_val)
                enriched_text = f"{header}{notes_val.rstrip()}\n\n{prompt_text}"
            raw_ids = res.get("latent_ids") or []
            if isinstance(raw_ids, (list, tuple)):
                extra_ids = [str(x).strip() for x in raw_ids if str(x).strip()]
        for lid in extra_ids:
            if lid not in merged_ids:
                merged_ids.append(lid)
        return enriched_text, merged_ids

    def _collect_received_context_notes(self, target_keys: Sequence[str] = ()) -> List[str]:
        """Extract propagated `received_context` notes from `ActiveRCGCircuit`."""
        notes: List[str] = []
        rc_map = getattr(self.rcg_circuit, "received_context", None)
        if not isinstance(rc_map, dict):
            rc_map = {}
        combined_map: Dict[str, Any] = dict(rc_map)
        for k, v in (self._active_received_context or {}).items():
            if k not in combined_map:
                combined_map[k] = v

        keys_to_scan = list(dict.fromkeys([k for k in target_keys if k] + list(combined_map.keys())))
        seen: Set[str] = set()
        for k in keys_to_scan:
            ctx = combined_map.get(k)
            if not isinstance(ctx, dict):
                continue
            for field_name in (
                "inherited_contracts",
                "inherited_negatives",
                "inherited_callable_profiles",
                "inherited_partials",
                "upstream_refs",
            ):
                vals = ctx.get(field_name)
                if isinstance(vals, (list, tuple)):
                    for item in vals:
                        txt = item if isinstance(item, str) else json.dumps(item, sort_keys=True, default=str)
                        clean = sanitize_planplan_text(str(txt or "").strip())
                        if clean and clean not in seen:
                            seen.add(clean)
                            notes.append(clean)
            if ctx.get("summary") or ctx.get("description") or ctx.get("contract"):
                clean = sanitize_planplan_text(
                    str(ctx.get("description") or ctx.get("contract") or ctx.get("summary") or "").strip()
                )
                if clean and clean not in seen:
                    seen.add(clean)
                    notes.append(clean)
        return notes

    # ------------------------------------------------------------------
    # Reference-Only Entrypoint (Pillar 1 + Pillar 4)
    # ------------------------------------------------------------------

    def run_two_pass_planning(
        self,
        envelope: RCGReferenceEnvelope,
        *,
        planplan_dir: Optional[str | Path] = None,
        stage_checkpoint_dir: Optional[str | Path] = None,
        resume_from_pass1: bool = False,
        tick: Optional[int] = None,
    ) -> RCGReferenceEnvelope:
        """Reference-only M3A entry method: dereferences M1 refs, runs Pass 1+2, writes to Hub, and emits RCGReferenceEnvelope."""
        eff_bridge = _adapt_bridge(self.rcg_bridge, self.rcg_circuit)
        verify_reg = self.rcg_bridge is not None and callable(
            getattr(self.rcg_bridge, "dereference_rcg_refs", None)
        )
        assert_reference_only_envelope(envelope, bridge=eff_bridge, verify_registered=verify_reg)
        bundle = dereference_envelope_bundle(envelope, eff_bridge, verify_registered=verify_reg)

        self._active_received_context = dict(bundle.propagated_context or {})
        circuit_rc = getattr(self.rcg_circuit, "received_context", None)
        if isinstance(circuit_rc, dict):
            for uri, ctx in bundle.propagated_context.items():
                if uri not in circuit_rc and isinstance(ctx, dict):
                    circuit_rc[uri] = dict(ctx)

        target_rec = dict(bundle.target_record or {})
        all_records = dict(bundle.referenced_records or {})
        task_name = str(
            target_rec.get("task_name")
            or target_rec.get("module_name")
            or target_rec.get("name")
            or envelope.target_ref.rsplit("/", 1)[-1]
        ).strip() or "module"

        spec_parts: List[str] = []
        for field_name in ("rcg1_spec", "spec_text", "description", "definition", "summary", "text"):
            val = target_rec.get(field_name)
            if isinstance(val, str) and val.strip():
                spec_parts.append(val.strip())
                break
        sections: List[Dict[str, Any]] = []
        req_syms: List[str] = list(target_rec.get("required_symbols") or [])
        m1_input: Any = target_rec.get("m1_pyramid_input")
        for uri, rec in all_records.items():
            if uri == envelope.target_ref or not isinstance(rec, dict):
                continue
            if not req_syms and isinstance(rec.get("required_symbols"), list):
                req_syms.extend(str(s) for s in rec["required_symbols"] if str(s).strip())
            sec_txt = str(
                rec.get("rcg1_spec") or rec.get("spec_text") or rec.get("text") or rec.get("description") or ""
            ).strip()
            if sec_txt:
                sections.append(
                    {
                        "section_id": uri.rsplit("/", 1)[-1],
                        "uri": uri,
                        "text": sec_txt,
                        "latent_id": str(rec.get("kv_handle_id") or rec.get("latent_id") or ""),
                    }
                )
                if not spec_parts:
                    spec_parts.append(sec_txt)

        for ctx_note in self._collect_received_context_notes(envelope.all_refs(include_control=False)):
            if ctx_note and ctx_note not in spec_parts:
                spec_parts.append(ctx_note)

        spec_text = "\n\n".join(spec_parts).strip()
        if not sections and target_rec.get("kv_handle_id"):
            sections = [
                {
                    "section_id": "sec_0",
                    "text": spec_text or task_name,
                    "latent_id": str(target_rec["kv_handle_id"]),
                }
            ]

        result = self.run(
            task_name=task_name,
            spec_text=spec_text,
            required_symbols=req_syms or None,
            m1_pyramid_input=m1_input,
            sections=sections or None,
            planplan_dir=planplan_dir,
            stage_checkpoint_dir=stage_checkpoint_dir,
            resume_from_pass1=resume_from_pass1,
        )

        # Write-Before-Send: register plan apex & settled node records into bridge before envelope construction
        root_slug = _safe_uri_slug(result.root_id)
        plan_uri = normalize_rcg_uri(f"@rcg/m3a/plan/{root_slug}", field_name="target_ref")
        node_uris: List[str] = []
        for nid, nspec in result.nodes.items():
            nslug = _safe_uri_slug(nid.replace(".", "/"))
            nuri = normalize_rcg_uri(f"@rcg/node/{nslug}", field_name="ref_ids")
            node_uris.append(nuri)
            _register_hub_record(
                eff_bridge,
                nuri,
                {
                    "kind": "ontology_node",
                    "node_id": nid,
                    "name": nspec.name,
                    "node_kind": nspec.kind,
                    "level": nspec.level,
                    "signature": nspec.signature,
                    "inputs": list(nspec.inputs),
                    "outputs": list(nspec.outputs),
                    "dependencies": list(nspec.dependencies),
                    "co_node_ids": list(nspec.co_node_ids),
                    "co_node_contracts": dict(nspec.co_node_contracts),
                    "kv_handle_id": nspec.latent_id,
                    "certainty_u": 0.8 if nspec.in_file else 0.65,
                },
            )

        _register_hub_record(
            eff_bridge,
            plan_uri,
            {
                "kind": "m3a_plan",
                "root_id": result.root_id,
                "waves_bottom_up": [list(w) for w in result.waves_bottom_up],
                "node_refs": list(node_uris),
                "conode_alignments": dict(result.conode_alignments),
                "stats": asdict(result.stats),
                "certainty_u": 0.85,
            },
        )
        for edge in getattr(self.rcg_circuit, "edges", []) or []:
            _emit_circuit_connector_edge(
                None,
                eff_bridge,
                plan_uri if edge.src_id == result.root_id else edge.src_id,
                edge.dst_id,
                str(edge.edge_type),
                weight=float(getattr(edge, "weight", 1.0)),
                metadata=dict(getattr(edge, "metadata", {}) or {}),
            )

        out_tick = int(tick if tick is not None else max(envelope.tick + 1, 1))
        return build_reference_envelope(
            sender_module="code_builder",
            receiver_module="operations_coordinating",
            target_ref=plan_uri,
            ref_ids=node_uris,
            relation="supplies_context",
            intent="plan_architecture",
            tick=out_tick,
            bridge=eff_bridge,
            verify_registered=True,
        )

    def expand(self, *args: Any, **kwargs: Any) -> TwoPassOntologyResult:
        return self.run(*args, **kwargs)

    def run(
        self,
        task_name: str,
        spec_text: str,
        required_symbols: Optional[Sequence[str]] = None,
        m1_pyramid_input: Optional[Any] = None,
        sections: Optional[Sequence[Dict[str, Any]]] = None,
        planplan_dir: Optional[str | Path] = None,
        m4_toolset: Optional[Any] = None,
        stage_checkpoint_dir: Optional[str | Path] = None,
        resume_from_pass1: bool = False,
    ) -> TwoPassOntologyResult:
        """Execute Pass 1 (seeding + dense sub-pyramids) and Pass 2 (cleanup + RCG/PlanPlan)."""
        del m4_toolset  # M3A runs purely in M3 without executing M4 solvers
        self._resplit_nodes_added = 0
        req_syms = [str(s) for s in (required_symbols or []) if str(s).strip()]
        self._active_spec_text = str(spec_text or "")
        ckpt_dir = Path(stage_checkpoint_dir) if stage_checkpoint_dir is not None else None
        p1_ckpt_path = (ckpt_dir / "stage_03a_m3a_pass1.json") if ckpt_dir is not None else None
        p2_ckpt_path = (ckpt_dir / "stage_03b_m3a_pass2.json") if ckpt_dir is not None else None

        if resume_from_pass1 and p1_ckpt_path is not None and p1_ckpt_path.is_file():
            p1_data = json.loads(p1_ckpt_path.read_text(encoding="utf-8"))
            root_id = str(p1_data["root_id"])
            draft_nodes = {
                str(k): _deserialize_ontology_node(v)
                for k, v in (p1_data.get("draft_nodes") or {}).items()
            }
            m1 = _deserialize_m1_view(p1_data.get("m1_view") or {})
            stats = TwoPassExpansionStats(**dict(p1_data.get("stats") or {}))
            pass1_snapshot = {
                k: OntologyNodeSpec(**{**asdict(v), "sig64": list(v.sig64)})
                for k, v in draft_nodes.items()
            }
        else:
            stats = TwoPassExpansionStats(debug_cycles_consumed=0, internal_prose_handoffs=0)
            m1 = _normalize_m1_view(
                m1_pyramid_input,
                self.latent_backend,
                spec_text,
                sections=sections,
                recurrent_steps=self.recurrent_steps,
            )

            # ---- PASS 1: Apex Downward Step (Level 0 -> Level 1) ----
            root_name = _slugify(task_name)
            root_id = root_name
            apex_mix = _call_mix_batch(
                self.latent_backend,
                [
                    {
                        "role": "m3a_pass1_apex_down",
                        "instruction": _m3a_down_instruction(
                            f"Update the top-level module architecture brief for {root_name} using the broader "
                            "specification so its main classes, functions, exceptions, and shared interfaces are clear."
                        ),
                        "prompt": "",
                        "anchor_id": m1.apex_handle,
                        "context_ids": list(m1.global_down_tiers[0][:4]),
                        "recurrent_steps": self.recurrent_steps,
                    }
                ],
            )[0]
            stats.latent_mix_calls += 1
            root_latent_id = _extract_handle_id(apex_mix, "lat_p1_apex")
            root_sig = _extract_sig64(apex_mix, f"{root_name}:{spec_text[:120]}")

            rc_notes = self._collect_received_context_notes([root_id])
            rc_block = (
                "propagated_notes:\n" + "\n".join(f"  - {n[:240]}" for n in rc_notes[:6]) + "\n"
                if rc_notes
                else ""
            )

            stats.external_boundary_decodes += 1
            root_raw_prompt = (
                f"module: {root_name}\nlevel: 0\n"
                f"required_symbols: {req_syms}\n"
                f"{rc_block}"
                "Break this specification into top-level Python classes, exceptions, dataclasses, and functions. "
                "Each required top-level function or class from required_symbols MUST appear as exactly ONE "
                "top-level entry: do NOT invent duplicate wrapper or *_helper top-level mirrors alongside a "
                "required function (internal helpers belong inside that component instead). "
                "Emit ONLY YAML with description and parts (where each item has: name, kind, "
                "needs_subparts [true if complex and multi-step, false if small and standalone], "
                "estimated_lines, description, signature, inputs, outputs, dependencies, "
                "shared_interfaces [explicit input/output format agreements with related functions]). "
                "Follow this YAML schema:\n"
                "description: <One-sentence technical brief of what this module implements.>\n"
                "parts:\n"
                "  - name: <fn_name>\n"
                "    kind: function\n"
                "    needs_subparts: false\n"
                "    estimated_lines: 24\n"
                "    description: <Clear >= 6 words stating inputs, behavior, and return value.>\n"
                "    signature: \"def <fn_name>(<arg>: <Type>) -> <RetType>:\"\n"
                "    inputs: [{name: <arg>, type: <Type>, description: <Input meaning>}]\n"
                "    outputs: [{name: <result>, type: <RetType>, description: <Return value meaning>}]\n"
                "    dependencies: [<related_fn>]\n"
                "    shared_interfaces: {<related_fn>: \"<input -> output contract>\"}"
            )
            root_prompt, root_latents = self._apply_front_door_context(
                root_raw_prompt,
                [m1.apex_handle, root_latent_id],
                exclude_node_ids=(root_id,),
            )
            root_gen = _call_generate(
                self.latent_backend,
                system=_PASS1_BOUNDARY_SYS,
                latent_ids=root_latents,
                prompt=root_prompt,
                max_tokens=768,
                ast_grammar_mode=False,
            )
            root_yaml = _parse_yaml_doc(str(root_gen.get("text", "")))
            root_node = OntologyNodeSpec(
                node_id=root_id,
                addr="0",
                name=root_name,
                kind=str(root_yaml.get("kind") or "package"),
                level=0,
                super_node_id=None,
                in_file=False,
                is_dense=False,
                estimated_lines=0,
                latent_id=root_latent_id,
                sig64=root_sig,
                recurrent_steps=self.recurrent_steps,
                summary=sanitize_planplan_text(
                    str(root_yaml.get("description") or root_yaml.get("summary") or f"Root package for {root_name}")
                ),
            )

            draft_nodes = {root_id: root_node}
            seed_entries = self._extract_seed_entries(
                _normalize_subnode_entries(root_yaml, spec_text=spec_text),
                req_syms,
                spec_text,
                parent_name=root_name,
                parent_latent_id=root_latent_id,
            )
            seed_entries = self._repair_incomplete_entries(
                seed_entries,
                parent_name=root_name,
                parent_latent_id=root_latent_id,
                spec_text=spec_text,
            )
            self._attach_draft_children(
                parent_node=root_node,
                entries=seed_entries,
                draft_nodes=draft_nodes,
                m1=m1,
                stats=stats,
                ancestor_keys={(root_node.name.lower(), root_node.kind.lower())},
                allow_dense_zoom=False,
            )

            # ---- PASS 1: Multi-Level Global-Down Seeding ----
            queue: List[Tuple[str, Set[Tuple[str, str]]]] = [
                (cid, {(root_node.name.lower(), root_node.kind.lower())})
                for cid in root_node.sub_node_ids
            ]
            while queue and len(draft_nodes) < self.safety_max_nodes:
                nid, anc_keys = queue.pop(0)
                node = draft_nodes[nid]
                stats.levels_reached = max(stats.levels_reached, node.level)
                if node.in_file or node.level >= self.safety_max_depth:
                    continue
                if node.level >= 1 and (node.is_dense or node.estimated_lines > 40):
                    continue
                key = (node.name.lower(), node.kind.lower())
                if key in anc_keys:
                    stats.cycle_guard_hits += 1
                    node.in_file = True
                    node.is_dense = False
                    continue

                sub_entries = self._expand_branch_pass1(node, draft_nodes, m1, stats, is_subpyramid=False)
                if sub_entries:
                    new_anc = set(anc_keys) | {key}
                    added = self._attach_draft_children(
                        parent_node=node,
                        entries=sub_entries,
                        draft_nodes=draft_nodes,
                        m1=m1,
                        stats=stats,
                        ancestor_keys=new_anc,
                        allow_dense_zoom=False,
                    )
                    for cid in added:
                        queue.append((cid, new_anc))

            if len(draft_nodes) >= self.safety_max_nodes:
                stats.stopped_reason = "safety_max_nodes"

            # ---- PASS 1: Selective Dense-Branch Sub-Pyramid Zoom ----
            dense_candidates = [
                n
                for n in list(draft_nodes.values())
                if n.level >= 1
                and not n.sub_node_ids
                and not n.in_file
                and (n.is_dense or n.estimated_lines > 40 or n.kind.lower() in _NON_LEAF_KINDS)
                and n.level < self.safety_max_depth
            ]
            for dense_node in dense_candidates:
                if len(draft_nodes) >= self.safety_max_nodes:
                    stats.stopped_reason = "safety_max_nodes"
                    break
                self._run_dense_subpyramid(dense_node, draft_nodes, m1, stats)

            for n in draft_nodes.values():
                n.in_file = len(n.sub_node_ids) == 0
                stats.levels_reached = max(stats.levels_reached, n.level)
            stats.pass1_draft_nodes = len(draft_nodes)

            pass1_snapshot = {
                k: OntologyNodeSpec(**{**asdict(v), "sig64": list(v.sig64)})
                for k, v in draft_nodes.items()
            }
            if p1_ckpt_path is not None:
                _atomic_write_json(
                    p1_ckpt_path,
                    {
                        "root_id": root_id,
                        "stats": asdict(stats),
                        "m1_view": asdict(m1),
                        "draft_nodes": {k: asdict(v) for k, v in pass1_snapshot.items()},
                    },
                )

        # ---- PASS 2: Way UP (Side-by-Side Co-Level Re-Clustering) ----
        cleanup_apex = self._pass2_way_up(draft_nodes, m1, stats)

        # ---- PASS 2: Way DOWN (Collapse Micro-Nodes, Prune Active RCG & Align Contracts) ----
        settled_nodes, conode_alignments = self._pass2_way_down(
            root_id=root_id,
            draft_nodes=draft_nodes,
            cleanup_apex=cleanup_apex,
            req_syms=req_syms,
            stats=stats,
        )

        # Lock verbatim spec signatures and enforce non-empty parameter headers
        spec_sigs = _extract_verbatim_spec_signatures(spec_text, req_syms)
        for n in settled_nodes.values():
            n.in_file = len(n.sub_node_ids) == 0
            n.is_dense = False
            n.summary = sanitize_planplan_text(n.summary)
            if n.name in spec_sigs:
                n.signature = spec_sigs[n.name]
                if not isinstance(n.metadata, dict):
                    n.metadata = {}
                n.metadata["prompt_locked_signature"] = spec_sigs[n.name]
                self._prompt_locked_signatures[n.name] = spec_sigs[n.name]
            elif n.level >= 1 and not _has_complete_callable_signature(n.signature, n.kind, n.inputs):
                n.signature = _synthesize_signature_from_io(n.name, n.kind, n.inputs, n.outputs)

        # Register in RCG 2 (ActiveRCGCircuit) & optional bridge
        self._register_rcg2(settled_nodes)

        waves = self._compute_bottom_up_waves(settled_nodes)
        stats.final_total_nodes = len(settled_nodes)
        stats.final_leaf_nodes = sum(1 for n in settled_nodes.values() if n.in_file)
        stats.final_non_leaf_nodes = stats.final_total_nodes - stats.final_leaf_nodes

        core_files: List[str] = []
        check_files: List[str] = []
        plan_dir_str: Optional[str] = None
        if planplan_dir is not None:
            core_files, check_files = self._emit_planplan_tree(
                Path(planplan_dir), root_id, settled_nodes
            )
            plan_dir_str = str(Path(planplan_dir))

        self._nodes = settled_nodes
        self._last_root_id = root_id
        if p2_ckpt_path is not None:
            _atomic_write_json(
                p2_ckpt_path,
                {
                    "root_id": root_id,
                    "stats": asdict(stats),
                    "pass1_draft_nodes": {k: asdict(v) for k, v in pass1_snapshot.items()},
                    "nodes": {k: asdict(v) for k, v in settled_nodes.items()},
                    "waves_bottom_up": waves,
                    "conode_alignments": conode_alignments,
                    "planplan_dir": plan_dir_str,
                    "core_files": core_files,
                    "check_files": check_files,
                },
            )
        result = TwoPassOntologyResult(
            root_id=root_id,
            pass1_draft_nodes=pass1_snapshot,
            nodes=settled_nodes,
            stats=stats,
            planplan_dir=plan_dir_str,
            core_files=core_files,
            check_files=check_files,
            waves_bottom_up=waves,
            conode_alignments=conode_alignments,
        )
        self.last_result = result
        return result

    def _repair_incomplete_entries(
        self,
        entries: List[Dict[str, Any]],
        parent_name: str,
        parent_latent_id: str,
        spec_text: str,
    ) -> List[Dict[str, Any]]:
        """Bounded 1-retry contract repair for Pass-1 sub_node entries with missing/defective fields."""
        if not entries:
            return entries
        repaired = [dict(e) for e in entries]
        defective: List[Tuple[int, str, List[str]]] = []
        for idx, entry in enumerate(repaired):
            defects = _validate_entry_contract(entry)
            if defects:
                defective.append((idx, str(entry.get("name") or f"sub_{idx}"), defects))
        if not defective:
            return repaired

        if self.latent_backend is not None and callable(getattr(self.latent_backend, "generate", None)):
            defect_lines = "\n".join(
                f"  - name: {nm}, missing_or_defective: {defs}, current_signature: {repaired[idx].get('signature', '')!r}"
                for idx, nm, defs in defective
            )
            repair_prompt = (
                f"enclosing_component: {parent_name}\n"
                "Fill in ONLY the missing or incomplete fields for these planned items:\n"
                f"{defect_lines}\n"
                f"specification_excerpt:\n{str(spec_text or '')[:800]}\n"
                "Emit YAML under parts with a clear description (>= 6 words explaining inputs, behavior, "
                "and return value), exact Python signature with concrete typed parameters (NEVER `(...)`), "
                "inputs ([{name, type, description}]), outputs ([{name, type, description}]), dependencies, and shared_interfaces:\n"
                "parts:\n"
                "  - name: <item_name>\n"
                "    description: <clear >= 6 words describing inputs, behavior, and return value>\n"
                "    signature: \"def <item_name>(<arg>: <Type>) -> <RetType>:\"\n"
                "    inputs: [{name: <arg>, type: <Type>, description: <Input meaning>}]\n"
                "    outputs: [{name: <result>, type: <RetType>, description: <Return value meaning>}]\n"
                "    dependencies: []\n"
                "    shared_interfaces: {}"
            )
            repair_prompt, repair_latents = self._apply_front_door_context(
                repair_prompt,
                [parent_latent_id] if parent_latent_id else [],
                exclude_node_ids=(),
            )
            try:
                rep_gen = _call_generate(
                    self.latent_backend,
                    system=_PASS1_BOUNDARY_SYS,
                    latent_ids=repair_latents,
                    prompt=repair_prompt,
                    max_tokens=512,
                    ast_grammar_mode=False,
                )
                rep_doc = _parse_yaml_doc(str((rep_gen or {}).get("text", "")))
                by_name = {
                    str(it.get("name") or "").strip().lower(): it
                    for it in _normalize_subnode_entries(rep_doc, spec_text=spec_text)
                    if str(it.get("name") or "").strip()
                }
                for idx, nm, _ in defective:
                    patch = by_name.get(nm.strip().lower())
                    if not patch:
                        continue
                    target_entry = repaired[idx]
                    p_sum = str(patch.get("description") or patch.get("summary") or "").strip()
                    if p_sum and not _is_placeholder_brief(p_sum, nm):
                        target_entry["description"] = p_sum
                        target_entry["summary"] = p_sum
                    p_sig = str(patch.get("signature") or "").strip()
                    if p_sig and "(...)" not in p_sig and "..." not in p_sig:
                        target_entry["signature"] = p_sig
                    if _norm_io_list(patch.get("inputs")):
                        target_entry["inputs"] = patch["inputs"]
                    if _norm_io_list(patch.get("outputs")):
                        target_entry["outputs"] = patch["outputs"]
                    if patch.get("dependencies"):
                        target_entry["dependencies"] = patch["dependencies"]
                    p_cc = _norm_conode_contracts(patch.get("co_node_contracts"), spec_text=spec_text)
                    if p_cc:
                        merged_cc = dict(_norm_conode_contracts(target_entry.get("co_node_contracts"), spec_text=spec_text))
                        merged_cc.update(p_cc)
                        target_entry["co_node_contracts"] = merged_cc
            except Exception:
                pass

        for idx, nm, _ in defective:
            entry = repaired[idx]
            kind = str(entry.get("kind") or "function").strip().lower()
            sig = str(entry.get("signature") or "").strip()
            ins = _norm_io_list(entry.get("inputs"))
            outs = _norm_io_list(entry.get("outputs"))
            if not _has_complete_callable_signature(sig, kind, ins):
                entry["signature"] = _synthesize_signature_from_io(nm, kind, ins, outs)
                sig = entry["signature"]
            if sig and (not ins or not outs):
                fb_in, fb_out = _extract_signature_io_fallback(sig)
                if not ins and fb_in:
                    entry["inputs"] = fb_in
                if not outs and fb_out and kind != "exception":
                    entry["outputs"] = fb_out
        return repaired

    def _extract_seed_entries(
        self,
        raw_subs: Any,
        req_syms: Sequence[str],
        spec_text: str,
        parent_name: str = "root",
        parent_latent_id: str = "",
    ) -> List[Dict[str, Any]]:
        entries: List[Dict[str, Any]] = []
        seen_names: Set[str] = set()
        spec_sigs = _extract_verbatim_spec_signatures(spec_text, req_syms)
        for item in _normalize_subnode_entries(raw_subs, spec_text=spec_text):
            nm = str(item["name"]).strip()
            seen_names.add(nm)
            cp = dict(item)
            if nm in spec_sigs:
                cp["signature"] = spec_sigs[nm]
            entries.append(cp)
        injected_entries: List[Dict[str, Any]] = []
        for sym in req_syms:
            if sym in seen_names:
                continue
            is_exc = sym.endswith("Error") or sym.endswith("Exception")
            extracted_sig = spec_sigs.get(sym, "")
            if not extracted_sig and not is_exc and spec_text:
                m_sig = re.search(
                    rf"def\s+{re.escape(sym)}\([^)]*\)(?:\s*->\s*[^:\n]+)?",
                    spec_text,
                )
                if m_sig:
                    extracted_sig = m_sig.group(0).strip()
                    if not extracted_sig.endswith(":"):
                        extracted_sig = f"{extracted_sig}:"
            default_sig = f"class {sym}(ValueError)" if is_exc else f"def {sym}(value: Any) -> Any:"
            inj = {
                "name": sym,
                "kind": "exception" if is_exc else "subsystem",
                "in_file": is_exc,
                "is_dense": (not is_exc) and ("eval" in sym.lower() or len(spec_text) > 120),
                "estimated_lines": 6 if is_exc else 36,
                "description": f"Required specification symbol {sym}",
                "summary": f"Required specification symbol {sym}",
                "signature": extracted_sig or default_sig,
            }
            entries.append(inj)
            injected_entries.append(inj)
            seen_names.add(sym)
        if injected_entries and self.latent_backend is not None and callable(getattr(self.latent_backend, "generate", None)):
            repaired_inj = self._repair_incomplete_entries(
                injected_entries,
                parent_name=parent_name,
                parent_latent_id=parent_latent_id,
                spec_text=spec_text,
            )
            by_inj_name = {str(it.get("name") or "").strip(): it for it in repaired_inj}
            for idx, e in enumerate(entries):
                nm = str(e.get("name") or "").strip()
                if nm in by_inj_name and str(e.get("summary") or "").startswith("Required specification symbol "):
                    entries[idx] = by_inj_name[nm]
        return entries

    def _align_m1_sections(
        self,
        node: OntologyNodeSpec,
        m1: M1FallbackPyramid,
        top_k: int = 3,
    ) -> Tuple[List[str], List[str]]:
        if not m1.section_handles:
            return [m1.apex_handle], ["apex"]
        scored: List[Tuple[float, str, str]] = []
        for idx, sh in enumerate(m1.section_handles):
            sec_sig = m1.handle_sigs.get(sh, compute_key_sig64(sh))
            sim = cosine_sim(node.sig64, sec_sig)
            sec_id = str(m1.sections[idx].get("section_id", f"sec_{idx}")) if idx < len(m1.sections) else f"sec_{idx}"
            scored.append((sim, sh, sec_id))
        scored.sort(key=lambda t: (-t[0], t[2]))
        chosen = scored[:top_k]
        return [t[1] for t in chosen], [t[2] for t in chosen]

    def _attach_draft_children(
        self,
        *,
        parent_node: OntologyNodeSpec,
        entries: Sequence[Dict[str, Any]],
        draft_nodes: Dict[str, OntologyNodeSpec],
        m1: M1FallbackPyramid,
        stats: TwoPassExpansionStats,
        ancestor_keys: Set[Tuple[str, str]],
        allow_dense_zoom: bool,
    ) -> List[str]:
        del allow_dense_zoom
        added_ids: List[str] = []
        for idx, entry in enumerate(entries):
            if len(draft_nodes) >= self.safety_max_nodes:
                stats.stopped_reason = "safety_max_nodes"
                break
            raw_name = str(entry.get("name") or f"sub_{idx}").strip()
            kind = str(entry.get("kind") or "function").strip().lower()
            if (raw_name.lower(), kind) in ancestor_keys:
                stats.cycle_guard_hits += 1
                continue
            addr = f"{parent_node.addr}_{len(parent_node.sub_node_ids)}"
            nid = f"{parent_node.node_id}.{_slugify(raw_name)}"
            if nid in draft_nodes:
                nid = f"{nid}_{addr}"
            in_file_flag = bool(entry.get("in_file", False))
            est_lines = int(entry.get("estimated_lines") or (8 if in_file_flag else 28))
            is_dense = bool(entry.get("is_dense", False))
            brief_txt = str(entry.get("description") or entry.get("summary") or f"Component {raw_name}")
            sig_txt = str(entry.get("signature") or "")
            ins = _norm_io_list(entry.get("inputs"))
            outs = _norm_io_list(entry.get("outputs"))
            if not _has_complete_callable_signature(sig_txt, kind, ins):
                sig_txt = _synthesize_signature_from_io(raw_name, kind, ins, outs)

            inferred_dense, inferred_lines = _infer_structural_density(
                raw_name,
                kind,
                brief_txt,
                sig_txt,
                getattr(self, "_active_spec_text", ""),
            )
            if parent_node.level == 0 and inferred_dense and kind not in ("exception", "constant", "variable"):
                is_dense = True
                in_file_flag = False
                est_lines = max(est_lines, inferred_lines, 48)
            if kind in _LEAF_DEFAULT_KINDS and not is_dense:
                in_file_flag = True
            sig = compute_key_sig64(f"{raw_name}:{kind}:{brief_txt}")
            child = OntologyNodeSpec(
                node_id=nid,
                addr=addr,
                name=raw_name,
                kind=kind,
                level=parent_node.level + 1,
                super_node_id=parent_node.node_id,
                in_file=in_file_flag,
                is_dense=is_dense,
                estimated_lines=est_lines,
                latent_id=str(entry.get("latent_id") or f"lat_seed_{addr}"),
                sig64=sig,
                recurrent_steps=self.recurrent_steps,
                summary=sanitize_planplan_text(brief_txt),
                signature=sig_txt,
                inputs=ins,
                outputs=outs,
                co_node_contracts=_norm_conode_contracts(entry.get("co_node_contracts"), spec_text=self._active_spec_text),
                dependencies=[str(d) for d in (entry.get("dependencies") or []) if str(d).strip()],
                pass1_origin_ids=[nid],
            )
            child_m1_handles, child_sec_ids = self._align_m1_sections(child, m1, top_k=2)
            child.aligned_section_ids = child_sec_ids
            if child.latent_id.startswith("lat_seed_"):
                mix_res = _call_mix_batch(
                    self.latent_backend,
                    [
                        {
                            "role": "m3a_pass1_seed_bind",
                            "instruction": _m3a_down_instruction(
                                f"Ground the technical brief for {kind} {raw_name} using its enclosing module "
                                "context and matching specification sections, keeping all exact rules, types, "
                                "and signatures intact."
                            ),
                            "prompt": "",
                            "anchor_id": parent_node.latent_id,
                            "context_ids": child_m1_handles,
                            "recurrent_steps": self.recurrent_steps,
                        }
                    ],
                )[0]
                stats.latent_mix_calls += 1
                child.latent_id = _extract_handle_id(mix_res, child.latent_id)
                child.sig64 = _extract_sig64(mix_res, f"{raw_name}:{kind}")

            draft_nodes[nid] = child
            parent_node.sub_node_ids.append(nid)
            added_ids.append(nid)
        for cid in parent_node.sub_node_ids:
            draft_nodes[cid].co_node_ids = [o for o in parent_node.sub_node_ids if o != cid]
        return added_ids

    def _expand_branch_pass1(
        self,
        node: OntologyNodeSpec,
        draft_nodes: Dict[str, OntologyNodeSpec],
        m1: M1FallbackPyramid,
        stats: TwoPassExpansionStats,
        *,
        is_subpyramid: bool,
    ) -> List[Dict[str, Any]]:
        """Expand a single branch and enforce Turn-10 Bug #1 `depends_on` connector deduplication."""
        aligned_handles, aligned_sec_ids = self._align_m1_sections(node, m1, top_k=3)
        node.aligned_section_ids = aligned_sec_ids
        co_handles = [draft_nodes[cid].latent_id for cid in node.co_node_ids if cid in draft_nodes]

        gain_headers: List[WarmHeader] = [
            WarmHeader(
                node_id=node.node_id,
                designation="node",
                key_sig64=node.sig64,
                certainty=0.75,
            )
        ]
        for cid in node.co_node_ids:
            if cid in draft_nodes:
                cn = draft_nodes[cid]
                gain_headers.append(
                    WarmHeader(node_id=cn.node_id, designation="node", key_sig64=cn.sig64, certainty=0.6)
                )
        for sh in aligned_handles:
            gain_headers.append(
                WarmHeader(
                    node_id=sh,
                    designation="node",
                    key_sig64=m1.handle_sigs.get(sh, compute_key_sig64(sh)),
                    certainty=0.85,
                )
            )
        raw_gains = compute_kv_attention_gains(gain_headers)
        gains: Dict[str, float] = {
            node.latent_id: float(raw_gains.get(node.node_id, {}).get("gain", 1.0))
        }
        for cid in node.co_node_ids:
            if cid in draft_nodes:
                cn = draft_nodes[cid]
                gains[cn.latent_id] = float(raw_gains.get(cn.node_id, {}).get("gain", 1.0))
        for sh in aligned_handles:
            gains[sh] = float(raw_gains.get(sh, {}).get("gain", 1.0))

        mix_res = _call_mix_batch(
            self.latent_backend,
            [
                {
                    "role": "m3a_pass1_subpyramid_down" if is_subpyramid else "m3a_pass1_global_down",
                    "instruction": _m3a_down_instruction(
                        f"Update the technical brief for {node.kind} {node.name} using related component notes and "
                        "matching specification sections, keeping every verified rule, constant, operator, "
                        "error condition, and signature intact."
                    ),
                    "prompt": "",
                    "anchor_id": node.latent_id,
                    "context_ids": co_handles + aligned_handles,
                    "latent_gains": gains,
                    "recurrent_steps": self.recurrent_steps,
                }
            ],
        )[0]
        stats.latent_mix_calls += 1
        branch_lid = _extract_handle_id(mix_res, node.latent_id)
        node.latent_id = branch_lid

        rc_notes = self._collect_received_context_notes([node.node_id, *node.co_node_ids])
        rc_block = (
            "propagated_context:\n" + "\n".join(f"  - {n[:200]}" for n in rc_notes[:4]) + "\n"
            if rc_notes
            else ""
        )

        # Collect existing top-level/co-node names and enclosing super_node names for scoping & Turn-10 dedup
        enclosing_by_name: Dict[str, str] = {}
        cur_sup_id = node.super_node_id
        seen_sup: Set[str] = set()
        while cur_sup_id and cur_sup_id in draft_nodes and cur_sup_id not in seen_sup:
            seen_sup.add(cur_sup_id)
            sup_node = draft_nodes[cur_sup_id]
            if sup_node.level >= 1 and sup_node.name.strip():
                enclosing_by_name.setdefault(sup_node.name.strip().lower(), sup_node.node_id)
            cur_sup_id = sup_node.super_node_id

        conode_by_name: Dict[str, str] = {}
        for nid_other, n_other in draft_nodes.items():
            if nid_other == node.node_id:
                continue
            if n_other.level == 1 or nid_other in node.co_node_ids or n_other.super_node_id == node.super_node_id:
                nm_l = n_other.name.strip().lower()
                if nm_l:
                    conode_by_name.setdefault(nm_l, nid_other)

        existing_external_names = sorted(set(enclosing_by_name.keys()) | set(conode_by_name.keys()))

        stats.external_boundary_decodes += 1
        contract_req_note = (
            "EVERY entry under parts MUST include: name, kind, needs_subparts, estimated_lines, "
            "description (>= 6 words stating inputs, behavior, and return value), signature (exact Python def/class "
            "with concrete typed parameters, NEVER `(...)`), inputs ([{name, type, description}]), "
            "outputs (non-empty [{name, type, description}]), dependencies, and shared_interfaces."
        )
        sub_prompt_instruction = (
            f"Break {node.name} into 2-4 focused helper functions (20-35 lines each, each handling one clear "
            f"standalone job with needs_subparts: false) and exact Python def signatures; keep {node.name} itself "
            "as the enclosing coordinator.\n"
            f"{contract_req_note}"
            if is_subpyramid
            else f"Emit YAML with needs_subparts, description, and parts (if {node.name} needs helper functions).\n{contract_req_note}"
        )
        existing_block = (
            f"existing_top_level_components (reference in dependencies, do NOT duplicate in parts): {existing_external_names}\n"
            if existing_external_names
            else ""
        )
        branch_raw_prompt = (
            f"component: {node.name}\nkind: {node.kind}\n"
            f"level: {node.level}\n"
            f"{existing_block}"
            f"{rc_block}"
            f"{sub_prompt_instruction}\n"
        )
        branch_prompt, branch_latents = self._apply_front_door_context(
            branch_raw_prompt,
            [branch_lid] + aligned_handles[:2],
            exclude_node_ids=(node.node_id,),
        )
        gen = _call_generate(
            self.latent_backend,
            system=_PASS1_BOUNDARY_SYS,
            latent_ids=branch_latents,
            prompt=branch_prompt,
            max_tokens=512,
            latent_gains=gains,
        )
        doc = _parse_yaml_doc(str(gen.get("text", "")))
        raw_subs = _normalize_subnode_entries(doc, spec_text=self._active_spec_text)
        is_leaf_reply = (
            doc.get("in_file") is True
            or doc.get("is_small_helper") is True
            or doc.get("needs_subparts") is False
        )
        if is_leaf_reply and not raw_subs and not (is_subpyramid and node.level == 1):
            node.in_file = True
            node.is_dense = False
            return []
        if not raw_subs:
            return []

        # Turn-10 Bug #1 Fix: Drop redundant proposals matching self, enclosing super_node, or existing co-node/top-level
        # and emit a typed `depends_on` RCGConnector edge into ActiveRCGCircuit instead of composite renaming.
        node_name_l = node.name.strip().lower()
        filtered_subs: List[Dict[str, Any]] = []
        for entry in raw_subs:
            cand_name = str(entry.get("name") or "").strip()
            cand_l = cand_name.lower()
            if not cand_l or cand_l == node_name_l:
                stats.cycle_guard_hits += 1
                continue
            existing_target_id = conode_by_name.get(cand_l) or enclosing_by_name.get(cand_l)
            if existing_target_id:
                existing_target = draft_nodes.get(existing_target_id)
                dep_label = existing_target.name if existing_target is not None else cand_name
                if dep_label not in node.dependencies and existing_target_id not in node.dependencies:
                    node.dependencies.append(dep_label)
                if existing_target_id != node.node_id and existing_target_id not in node.co_node_ids:
                    node.co_node_ids.append(existing_target_id)
                _emit_circuit_connector_edge(
                    self.rcg_circuit,
                    self.rcg_bridge,
                    node.node_id,
                    existing_target_id,
                    "depends_on",
                    weight=1.0,
                    metadata={
                        "deduplicated_from": cand_name,
                        "source_symbol": node.name,
                        "target_symbol": dep_label,
                    },
                )
                stats.depends_on_deduplicated += 1
                continue
            filtered_subs.append(dict(entry))

        if not filtered_subs:
            return []
        if any(_validate_entry_contract(e) for e in filtered_subs):
            filtered_subs = self._repair_incomplete_entries(
                filtered_subs,
                parent_name=node.name,
                parent_latent_id=branch_lid,
                spec_text=getattr(self, "_active_spec_text", ""),
            )
        return filtered_subs

    def _run_dense_subpyramid(
        self,
        dense_node: OntologyNodeSpec,
        draft_nodes: Dict[str, OntologyNodeSpec],
        m1: M1FallbackPyramid,
        stats: TwoPassExpansionStats,
    ) -> None:
        """Spawn an isolated local sub-pyramid (`local_up -> sub_apex -> sub_down`) for a dense branch."""
        stats.pass1_dense_subpyramids_spawned += 1
        aligned_handles, sec_ids = self._align_m1_sections(dense_node, m1, top_k=3)
        dense_node.aligned_section_ids = sec_ids

        local_up_ops = [
            {
                "role": "m3a_dense_subpyramid_local_up",
                "instruction": _m3a_up_instruction(
                    f"Abstract this specification section together with the technical brief for {dense_node.name}, "
                    "preserving every exact rule, type, signature, and error condition."
                ),
                "prompt": "",
                "anchor_id": sh,
                "context_ids": [dense_node.latent_id],
                "recurrent_steps": self.recurrent_steps,
            }
            for sh in aligned_handles
        ]
        lup_res = _call_mix_batch(self.latent_backend, local_up_ops)
        stats.latent_mix_calls += len(local_up_ops)
        lup_ids = [_extract_handle_id(r, f"subpyr_lup_{i}") for i, r in enumerate(lup_res)]

        sub_apex = _call_mix_batch(
            self.latent_backend,
            [
                {
                    "role": "m3a_dense_subpyramid_apex",
                    "instruction": _m3a_up_instruction(
                        f"Abstract the gathered section briefs for {dense_node.name} into one unified "
                        "design brief keeping all exact rules, types, contracts, and signatures intact."
                    ),
                    "prompt": "",
                    "anchor_id": dense_node.latent_id,
                    "context_ids": lup_ids,
                    "recurrent_steps": self.recurrent_steps,
                }
            ],
        )[0]
        stats.latent_mix_calls += 1
        dense_node.latent_id = _extract_handle_id(sub_apex, dense_node.latent_id)

        sub_queue: List[Tuple[str, Set[Tuple[str, str]]]] = [
            (dense_node.node_id, {(dense_node.name.lower(), dense_node.kind.lower())})
        ]
        while sub_queue and len(draft_nodes) < self.safety_max_nodes:
            nid, anc_keys = sub_queue.pop(0)
            cur = draft_nodes[nid]
            if cur.level >= self.safety_max_depth or cur.in_file:
                continue
            entries = self._expand_branch_pass1(cur, draft_nodes, m1, stats, is_subpyramid=True)
            if not entries:
                continue
            added = self._attach_draft_children(
                parent_node=cur,
                entries=entries,
                draft_nodes=draft_nodes,
                m1=m1,
                stats=stats,
                ancestor_keys=anc_keys,
                allow_dense_zoom=True,
            )
            for cid in added:
                cnode = draft_nodes[cid]
                ckey = (cnode.name.lower(), cnode.kind.lower())
                if not cnode.in_file and ckey not in anc_keys:
                    sub_queue.append((cid, set(anc_keys) | {ckey}))

    def _pass2_way_up(
        self,
        draft_nodes: Dict[str, OntologyNodeSpec],
        m1: M1FallbackPyramid,
        stats: TwoPassExpansionStats,
    ) -> str:
        """Group co-level draft nodes in pairs/windows and mix bottom-up to cleanup_apex."""
        max_lvl = max((n.level for n in draft_nodes.values()), default=0)
        carry_handles: List[str] = []
        for lvl in range(max_lvl, -1, -1):
            by_super: Dict[str, List[OntologyNodeSpec]] = {}
            for n in draft_nodes.values():
                if n.level == lvl:
                    by_super.setdefault(n.super_node_id or "__root__", []).append(n)
            ops: List[Dict[str, Any]] = []
            for _skey, group in sorted(by_super.items()):
                for pos in range(0, len(group), 2):
                    win = group[pos : pos + 2]
                    ops.append(
                        {
                            "role": "m3a_pass2_recluster_up",
                            "instruction": _m3a_up_instruction(
                                "Abstract these related planned functions and helpers side by side into one "
                                "cohesive brief so duplicate wrappers, overlapping helpers, and shared data formats are clear."
                            ),
                            "prompt": "",
                            "anchor_id": win[0].latent_id,
                            "context_ids": [w.latent_id for w in win[1:]] + carry_handles[:2],
                            "recurrent_steps": self.recurrent_steps,
                        }
                    )
            if ops:
                res = _call_mix_batch(self.latent_backend, ops)
                stats.latent_mix_calls += len(ops)
                carry_handles = [_extract_handle_id(r, f"p2up_{lvl}_{i}") for i, r in enumerate(res)]

        apex_mix = _call_mix_batch(
            self.latent_backend,
            [
                {
                    "role": "m3a_pass2_cleanup_apex",
                    "instruction": _m3a_up_instruction(
                        "Abstract all grouped component briefs together with the full task brief into one "
                        "unified architecture review, keeping every exact signature, shared interface, and rule intact."
                    ),
                    "prompt": "",
                    "anchor_id": carry_handles[0] if carry_handles else m1.apex_handle,
                    "context_ids": carry_handles[1:] + [m1.apex_handle],
                    "recurrent_steps": self.recurrent_steps,
                }
            ],
        )[0]
        stats.latent_mix_calls += 1
        return _extract_handle_id(apex_mix, "lat_p2_cleanup_apex")

    def _prune_dropped_node_from_circuit(self, drop_id: str, drop_name: str, keeper_id: str, keeper_name: str) -> None:
        """Remove superseded merged `drop_id` from `ActiveRCGCircuit` and re-point surviving edges to `keeper_id`."""
        circuit = self.rcg_circuit
        if circuit is None:
            return
        headers = getattr(circuit, "headers", None)
        if isinstance(headers, dict):
            headers.pop(drop_id, None)
        edges = getattr(circuit, "edges", None)
        if isinstance(edges, list):
            kept_edges: List[Any] = []
            seen_keys: Set[Tuple[str, str, str]] = set()
            for edge in edges:
                src = getattr(edge, "src_id", None)
                dst = getattr(edge, "dst_id", None)
                etype = getattr(edge, "edge_type", "")
                if src == drop_id:
                    if etype == "sub_node_of":
                        continue
                    src = keeper_id
                if dst == drop_id:
                    if etype == "sub_node_of":
                        continue
                    dst = keeper_id
                if src == dst:
                    continue
                key = (str(src), str(dst), str(etype))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                edge.src_id = src
                edge.dst_id = dst
                meta = getattr(edge, "metadata", None)
                if isinstance(meta, dict):
                    if meta.get("target_symbol") == drop_name:
                        meta["target_symbol"] = keeper_name
                    if meta.get("source_symbol") == drop_name:
                        meta["source_symbol"] = keeper_name
                kept_edges.append(edge)
            circuit.edges = kept_edges

    def _pass2_way_down(
        self,
        *,
        root_id: str,
        draft_nodes: Dict[str, OntologyNodeSpec],
        cleanup_apex: str,
        req_syms: Sequence[str],
        stats: TwoPassExpansionStats,
    ) -> Tuple[Dict[str, OntologyNodeSpec], Dict[str, Dict[str, Any]]]:
        """Sweep downward to collapse redundant micro-nodes, prune ActiveRCGCircuit, and align co-node contracts."""
        settle_mix = _call_mix_batch(
            self.latent_backend,
            [
                {
                    "role": "m3a_pass2_settle_down",
                    "instruction": _m3a_down_instruction(
                        "Update the planned functions and shared interfaces using the overall module review so "
                        "duplicate top-level wrappers or redundant tiny helpers can be merged cleanly and shared "
                        "input/output formats align."
                    ),
                    "prompt": "",
                    "anchor_id": cleanup_apex,
                    "context_ids": [n.latent_id for n in list(draft_nodes.values())[:6]],
                    "recurrent_steps": self.recurrent_steps,
                }
            ],
        )[0]
        stats.latent_mix_calls += 1
        settle_lid = _extract_handle_id(settle_mix, cleanup_apex)

        stats.external_boundary_decodes += 1
        contract_briefs: List[str] = []
        for n in draft_nodes.values():
            ins_s = ", ".join(f"{i.get('name', '?')}:{i.get('type', 'Any')}" for i in (n.inputs or []))
            outs_s = ", ".join(f"{o.get('name', '?')}:{o.get('type', 'Any')}" for o in (n.outputs or []))
            contract_briefs.append(
                f"  - {n.name} | {n.signature or n.kind} | ({ins_s}) -> ({outs_s}) | {str(n.summary or '')[:100]}"
            )
        settle_raw_prompt = (
            f"module: {root_id}\nrequired_symbols: {list(req_syms)}\n"
            "planned_functions:\n"
            + "\n".join(contract_briefs)
            + "\nMerge or fold any duplicate top-level wrapper/helper mirrors of required functions and any "
            "overlapping helper names into one clean component per responsibility. "
            "NEVER merge functions with blank signatures/contracts or distinct pipeline stages. "
            "Emit ONLY YAML with merge_groups (list of {target_name, sources, estimated_lines}) "
            "and shared_interfaces (list of {producer, consumer, shared_type})."
        )
        settle_prompt, settle_latents = self._apply_front_door_context(
            settle_raw_prompt,
            [cleanup_apex, settle_lid],
            exclude_node_ids=(),
        )
        gen = _call_generate(
            self.latent_backend,
            system=_PASS2_SETTLE_SYS,
            latent_ids=settle_latents,
            prompt=settle_prompt,
            max_tokens=768,
        )
        settle_doc = _parse_yaml_doc(str(gen.get("text", "")))

        nodes: Dict[str, OntologyNodeSpec] = {
            k: OntologyNodeSpec(**{**asdict(v), "sig64": list(v.sig64)})
            for k, v in draft_nodes.items()
        }
        req_set = set(req_syms)

        merge_groups = settle_doc.get("merge_groups")
        if isinstance(merge_groups, list):
            for mg in merge_groups:
                if not isinstance(mg, dict):
                    continue
                target_name = str(mg.get("target_name") or "").strip()
                sources = [
                    str(s).strip()
                    for s in (mg.get("sources") or mg.get("nodes") or [])
                    if str(s).strip()
                ]
                merged_lines = int(mg.get("estimated_lines") or 28)
                self._apply_merge_group(nodes, sources, target_name, merged_lines, req_set, stats)

        self._deterministic_micro_collapse(nodes, req_set, stats)
        self._relink_tree(root_id, nodes)

        settle_interfaces = settle_doc.get("shared_interfaces")
        if not isinstance(settle_interfaces, list):
            settle_interfaces = settle_doc.get("conode_contracts")
        explicit_contract_names: Set[str] = set()
        if isinstance(settle_interfaces, list):
            for item in settle_interfaces:
                if isinstance(item, dict):
                    for key in ("producer", "consumer"):
                        val = str(item.get(key) or "").strip()
                        if val:
                            explicit_contract_names.add(val)
        merge_target_names: Set[str] = {
            str(mg.get("target_name") or "").strip()
            for mg in (merge_groups if isinstance(merge_groups, list) else [])
            if isinstance(mg, dict) and str(mg.get("target_name") or "").strip()
        }
        collapse_single_subnode_wrappers(
            root_id,
            nodes,
            stats=stats,
            protected_subnode_names=(explicit_contract_names & merge_target_names),
        )

        self._disambiguate_colliding_helper_names(nodes, required_symbols=req_syms)
        self._apply_oop_class_encapsulation(root_id, nodes, required_symbols=req_syms)
        conode_alignments = self._align_conode_contracts(nodes, settle_interfaces, stats)

        # Ensure ActiveRCGCircuit has zero ghost nodes for anything pruned in Pass 2
        headers = getattr(self.rcg_circuit, "headers", None)
        if isinstance(headers, dict):
            live_ids = set(nodes.keys())
            for stale_id in [hid for hid in list(headers.keys()) if hid in draft_nodes and hid not in live_ids]:
                headers.pop(stale_id, None)

        return nodes, conode_alignments

    def _resolve_node_id(self, nodes: Dict[str, OntologyNodeSpec], ref: str) -> Optional[str]:
        if ref in nodes:
            return ref
        for nid, n in nodes.items():
            if n.name == ref:
                return nid
        return None

    def _apply_merge_group(
        self,
        nodes: Dict[str, OntologyNodeSpec],
        sources: Sequence[str],
        target_name: str,
        merged_lines: int,
        req_set: Set[str],
        stats: TwoPassExpansionStats,
    ) -> None:
        resolved = [self._resolve_node_id(nodes, s) for s in sources]
        cand_ids = [
            nid
            for nid in dict.fromkeys(r for r in resolved if r)
            if nid in nodes and not nodes[nid].sub_node_ids
        ]
        if len(cand_ids) < 2:
            return

        buckets: Dict[Tuple[str, str], List[str]] = {}
        for nid in cand_ids:
            sup_key = str(nodes[nid].super_node_id or "")
            sup_obj = nodes.get(sup_key) if sup_key else None
            stage_key = _classify_pipeline_stage(nodes[nid], super_node=sup_obj)
            buckets.setdefault((sup_key, stage_key), []).append(nid)

        for (sup_key, _stage_key), bucket in buckets.items():
            if len(bucket) < 2:
                continue
            sup_obj = nodes.get(sup_key) if sup_key else None
            target_resolved = self._resolve_node_id(nodes, target_name) if target_name else None
            if target_resolved in bucket:
                anchor_id = target_resolved
            else:
                anchor_id = max(
                    bucket,
                    key=lambda nid: (
                        int(bool(nodes[nid].outputs or nodes[nid].inputs)),
                        int(bool(nodes[nid].signature)),
                        int(nodes[nid].estimated_lines or 0),
                    ),
                )
            anchor = nodes[anchor_id]
            compat_ids = [
                nid for nid in bucket
                if nid == anchor_id
                or _stages_compatible_for_merge(anchor, nodes[nid], super_node=sup_obj, allow_micro_fold=True)
            ]
            if len(compat_ids) < 2:
                continue
            if sup_obj is not None:
                sup_subs = [cid for cid in sup_obj.sub_node_ids if cid in nodes]
                distinct_stages = {_classify_pipeline_stage(nodes[cid], super_node=sup_obj) for cid in sup_subs}
                if len(distinct_stages) >= 2 and (len(sup_subs) - (len(compat_ids) - 1)) < 2:
                    continue
            protected = [nid for nid in compat_ids if nodes[nid].name in req_set]
            if len(protected) >= 2:
                continue
            keeper_id = protected[0] if protected else (
                self._resolve_node_id(nodes, target_name) if target_name else None
            )
            if keeper_id not in compat_ids:
                keeper_id = max(compat_ids, key=lambda nid: nodes[nid].estimated_lines)
            keeper = nodes[keeper_id]
            if target_name and keeper.name not in req_set and len(buckets) == 1:
                keeper.name = target_name
            total_lines = sum(nodes[nid].estimated_lines for nid in compat_ids)
            keeper.estimated_lines = max(20, min(40, max(merged_lines, total_lines)))
            keeper.in_file = True

            for drop_id in compat_ids:
                if drop_id == keeper_id:
                    continue
                drop = nodes.pop(drop_id)
                keeper.pass1_origin_ids.extend(drop.pass1_origin_ids)
                for inp in drop.inputs:
                    if inp not in keeper.inputs:
                        keeper.inputs.append(inp)
                for outp in drop.outputs:
                    if outp not in keeper.outputs:
                        keeper.outputs.append(outp)
                for dep in drop.dependencies:
                    if dep != keeper_id and dep != keeper.name and dep not in keeper.dependencies:
                        keeper.dependencies.append(dep)
                if drop.super_node_id and drop.super_node_id in nodes:
                    sup = nodes[drop.super_node_id]
                    sup.sub_node_ids = [s for s in sup.sub_node_ids if s != drop_id]
                for other in nodes.values():
                    other.dependencies = [
                        keeper.name if d in (drop_id, drop.name) else d
                        for d in other.dependencies
                    ]
                    other.co_node_ids = [
                        keeper_id if c == drop_id else c
                        for c in other.co_node_ids
                        if c != other.node_id
                    ]
                    if drop_id in other.co_node_contracts:
                        rec = dict(other.co_node_contracts.pop(drop_id))
                        if rec.get("producer_id") == drop_id:
                            rec["producer_id"] = keeper_id
                            rec["producer_name"] = keeper.name
                        if rec.get("consumer_id") == drop_id:
                            rec["consumer_id"] = keeper_id
                            rec["consumer_name"] = keeper.name
                        other.co_node_contracts.setdefault(keeper_id, rec)
                self._prune_dropped_node_from_circuit(drop_id, drop.name, keeper_id, keeper.name)
                stats.pass2_collapsed_merges += 1

    def _deterministic_micro_collapse(
        self,
        nodes: Dict[str, OntologyNodeSpec],
        req_set: Set[str],
        stats: TwoPassExpansionStats,
    ) -> None:
        """Collapse tiny (<12 line) non-required overlapping micro-helpers within the same stage under same super_node."""
        by_super: Dict[str, List[str]] = {}
        for nid, n in list(nodes.items()):
            if n.super_node_id and not n.sub_node_ids and n.kind != "exception":
                by_super.setdefault(n.super_node_id, []).append(nid)

        for sup_id, sub_ids in by_super.items():
            if sup_id not in nodes:
                continue
            sup_obj = nodes[sup_id]
            by_stage: Dict[str, List[str]] = {}
            for cid in sub_ids:
                if cid in nodes:
                    by_stage.setdefault(_classify_pipeline_stage(nodes[cid], super_node=sup_obj), []).append(cid)

            for _stage_key, stage_ids in by_stage.items():
                tiny = [
                    cid
                    for cid in stage_ids
                    if cid in nodes
                    and nodes[cid].estimated_lines < 12
                    and nodes[cid].name not in req_set
                ]
                if len(tiny) < 2:
                    continue
                non_tiny = [
                    cid
                    for cid in stage_ids
                    if cid in nodes
                    and cid not in tiny
                    and not nodes[cid].sub_node_ids
                    and nodes[cid].kind != "exception"
                ]
                anchor_id = non_tiny[0] if non_tiny else tiny[0]
                anchor = nodes[anchor_id]
                group = [anchor_id] + [
                    cid for cid in tiny
                    if cid != anchor_id and _stages_compatible_for_merge(anchor, nodes[cid], super_node=sup_obj)
                ]
                if len(group) >= 2:
                    self._apply_merge_group(
                        nodes,
                        group,
                        nodes[anchor_id].name,
                        min(40, max(24, sum(nodes[g].estimated_lines for g in group))),
                        req_set,
                        stats,
                    )

    def _relink_tree(self, root_id: str, nodes: Dict[str, OntologyNodeSpec]) -> None:
        _relink_tree_nodes(root_id, nodes, preserve_existing_conodes=False)

    def _disambiguate_colliding_helper_names(
        self,
        nodes: Dict[str, OntologyNodeSpec],
        required_symbols: Sequence[str] = (),
    ) -> Dict[str, str]:
        """Rename colliding non-root Python identifiers deterministically using super_node prefixes."""
        req_set = {str(s).strip() for s in required_symbols if str(s).strip()}
        groups: Dict[str, List[OntologyNodeSpec]] = {}
        used_names: Set[str] = set()
        for node in nodes.values():
            if node.name:
                used_names.add(node.name)
            kind_l = str(node.kind or "").strip().lower()
            if kind_l in ("package", "module", "root") or node.super_node_id is None:
                continue
            if node.name and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", node.name):
                groups.setdefault(node.name, []).append(node)

        renamed: Dict[str, str] = {}
        for old_name in sorted(groups):
            group = groups[old_name]
            if len(group) < 2:
                continue
            ordered = sorted(group, key=lambda n: (n.level, n.addr, n.node_id))
            is_req_collision = old_name in req_set
            primary_node = ordered[0]
            nodes_to_rename = ordered[1:] if is_req_collision else ordered
            for node in nodes_to_rename:
                super_node = nodes.get(node.super_node_id) if node.super_node_id else None
                raw_nid = str(node.node_id or "").strip()
                tail_slug = raw_nid.rsplit(".", 1)[-1] if "." in raw_nid else ""
                if (
                    tail_slug
                    and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tail_slug)
                    and tail_slug != old_name
                    and tail_slug not in used_names
                ):
                    candidate = tail_slug
                else:
                    raw_prefix = str(getattr(super_node, "name", "") or "").strip()
                    prefix = re.sub(r"[^A-Za-z0-9_]+", "_", raw_prefix).strip("_")
                    if prefix and not old_name.startswith(f"{prefix}_"):
                        base_name = f"{prefix}_{old_name}"
                    else:
                        base_name = old_name
                    candidate = base_name
                    if candidate == old_name or candidate in used_names:
                        suffix = 2
                        while f"{base_name}_{suffix}" in used_names or f"{base_name}_{suffix}" == old_name:
                            suffix += 1
                        candidate = f"{base_name}_{suffix}"
                used_names.add(candidate)
                if candidate == old_name:
                    continue

                node.name = candidate
                if node.signature:
                    node.signature = re.sub(
                        r"^(\s*(?:async\s+def|def|class)\s+)[A-Za-z_][A-Za-z0-9_]*",
                        rf"\g<1>{candidate}",
                        node.signature,
                    )

                holders: List[OntologyNodeSpec] = []
                if super_node is not None:
                    holders.append(super_node)
                for other in nodes.values():
                    if other.node_id == node.node_id or other is super_node:
                        continue
                    if is_req_collision and other.node_id == primary_node.node_id:
                        continue
                    explicit_link = (
                        node.node_id in other.co_node_ids
                        or node.node_id in other.sub_node_ids
                    )
                    same_branch = (
                        other.super_node_id == node.super_node_id
                        and (not is_req_collision or primary_node.super_node_id != node.super_node_id)
                    )
                    if explicit_link or same_branch:
                        holders.append(other)
                for holder in holders:
                    if holder.dependencies:
                        holder.dependencies = [
                            candidate if dep == old_name else dep
                            for dep in holder.dependencies
                        ]

                for other in nodes.values():
                    for rec in other.co_node_contracts.values():
                        if not isinstance(rec, dict):
                            continue
                        if rec.get("producer_id") == node.node_id:
                            rec["producer_name"] = candidate
                            if rec.get("exception_class") == old_name:
                                rec["exception_class"] = candidate
                        if rec.get("consumer_id") == node.node_id:
                            rec["consumer_name"] = candidate

                renamed[node.node_id] = candidate
        return renamed

    def _apply_oop_class_encapsulation(
        self,
        root_id: str,
        nodes: Dict[str, OntologyNodeSpec],
        required_symbols: Sequence[str] = (),
    ) -> Dict[str, Dict[str, Any]]:
        """Group multi-helper top-level functions into internal OOP component classes + thin wrappers."""
        req_set = {str(s).strip() for s in required_symbols if str(s).strip()}
        used_class_names: Set[str] = {
            str(n.name).strip() for n in nodes.values() if getattr(n, "name", None)
        }
        for n in nodes.values():
            meta = n.metadata if isinstance(n.metadata, dict) else {}
            for k in ("oop_component_class", "oop_owner_class"):
                val = str(meta.get(k) or "").strip()
                if val:
                    used_class_names.add(val)

        for n in nodes.values():
            kind_l = str(n.kind or "").strip().lower()
            if kind_l in ("class", "dataclass"):
                if not isinstance(n.metadata, dict):
                    n.metadata = {}
                if n.metadata.get("oop_role") == "component_class":
                    continue
                sig_l = str(n.signature or "").lower()
                sum_l = str(n.summary or "").lower()
                if kind_l == "dataclass" or "dataclass" in sig_l or "dataclass" in sum_l or bool(n.inputs) or "field" in sum_l:
                    n.metadata["oop_role"] = "shared_dataclass"
                else:
                    n.metadata.setdefault("oop_role", "shared_class")

        encapsulated: Dict[str, Dict[str, Any]] = {}
        created_or_updated = False
        top_fns = [
            n
            for n in nodes.values()
            if n.super_node_id == root_id and str(n.kind or "").strip().lower() == "function"
        ]
        top_fns.sort(key=lambda n: (n.level, n.addr, n.node_id))

        for fn in top_fns:
            if not isinstance(fn.metadata, dict):
                fn.metadata = {}
            cls_node_id = f"{fn.node_id}__component_class"
            direct_helpers: List[OntologyNodeSpec] = []
            for cid in fn.sub_node_ids:
                h = nodes.get(cid)
                if h is None:
                    continue
                h_kind = str(h.kind or "").strip().lower()
                if h_kind not in ("exception", "class", "dataclass") and h.name not in req_set:
                    direct_helpers.append(h)

            preset_cls = str(fn.metadata.get("oop_component_class") or "").strip()
            existing_cls_node = nodes.get(cls_node_id)
            if not direct_helpers and preset_cls and existing_cls_node is not None:
                for cid in existing_cls_node.sub_node_ids:
                    h = nodes.get(cid)
                    if h is None:
                        continue
                    h_kind = str(h.kind or "").strip().lower()
                    if h_kind not in ("exception", "class", "dataclass") and h.name not in req_set:
                        direct_helpers.append(h)

            if len(direct_helpers) < 2 and not (preset_cls and direct_helpers):
                continue

            if preset_cls:
                cls_name = preset_cls
            else:
                base_cls = f"_{_to_pascal_case(fn.name)}Component"
                cls_name = base_cls
                if cls_name in used_class_names:
                    suffix = 2
                    while f"{base_cls}_{suffix}" in used_class_names:
                        suffix += 1
                    cls_name = f"{base_cls}_{suffix}"
            used_class_names.add(cls_name)

            ordered_helpers: List[OntologyNodeSpec] = []
            seen_hids: Set[str] = set()
            stack: List[OntologyNodeSpec] = list(direct_helpers)
            while stack:
                cur_h = stack.pop(0)
                if cur_h.node_id in seen_hids:
                    continue
                seen_hids.add(cur_h.node_id)
                ordered_helpers.append(cur_h)
                for sub_cid in cur_h.sub_node_ids:
                    sub_n = nodes.get(sub_cid)
                    if sub_n is None or sub_n.node_id in seen_hids:
                        continue
                    sub_kind = str(sub_n.kind or "").strip().lower()
                    if sub_kind not in ("exception", "class", "dataclass") and sub_n.name not in req_set:
                        stack.append(sub_n)

            used_methods_in_cls: Set[str] = set()
            method_map: Dict[str, str] = {}
            fn_prefix = f"{fn.name}_"
            for h in ordered_helpers:
                if not isinstance(h.metadata, dict):
                    h.metadata = {}
                existing_m = str(h.metadata.get("oop_method_name") or "").strip()
                if existing_m:
                    base_m = existing_m
                else:
                    raw_h = str(h.name or "").strip()
                    if raw_h.startswith(fn_prefix) and len(raw_h) > len(fn_prefix):
                        cand_strip = raw_h[len(fn_prefix) :]
                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", cand_strip):
                            raw_h = cand_strip
                    base_m = raw_h or "step"

                m_name = base_m
                if m_name in used_methods_in_cls:
                    m_idx = 2
                    while f"{base_m}_{m_idx}" in used_methods_in_cls:
                        m_idx += 1
                    m_name = f"{base_m}_{m_idx}"
                used_methods_in_cls.add(m_name)

                h.metadata.setdefault("oop_flat_name", h.name)
                h.kind = "method"
                h.metadata["oop_role"] = "method"
                h.metadata["oop_owner_class"] = cls_name
                h.metadata["oop_method_name"] = m_name
                h.signature = _rewrite_signature_as_method(h.signature, m_name)
                method_map[h.node_id] = m_name

            own_method_refs: Set[str] = {fn.node_id, fn.name, cls_node_id, cls_name, "self", ""}
            for h in ordered_helpers:
                h_meta = h.metadata if isinstance(h.metadata, dict) else {}
                own_method_refs.update(
                    {
                        h.node_id,
                        h.name,
                        str(h_meta.get("oop_flat_name") or ""),
                        str(h_meta.get("oop_method_name") or ""),
                    }
                )
            own_method_refs.discard("")

            cls_deps: List[str] = []
            for h in ordered_helpers:
                for dep in h.dependencies:
                    dep_s = str(dep or "").strip()
                    if dep_s and dep_s not in own_method_refs and dep_s not in cls_deps:
                        cls_deps.append(dep_s)

            direct_helper_ids = [h.node_id for h in direct_helpers]
            cls_summary = f"Internal OOP component class encapsulating helper methods for {fn.name}."
            cls_meta_update = {
                "oop_role": "component_class",
                "oop_wrapper_node_id": fn.node_id,
                "oop_wrapper_name": fn.name,
                "oop_entry_method": "run",
            }
            if existing_cls_node is None:
                nodes[cls_node_id] = OntologyNodeSpec(
                    node_id=cls_node_id,
                    addr=f"{fn.addr}_cls",
                    name=cls_name,
                    kind="class",
                    level=1,
                    super_node_id=root_id,
                    in_file=False,
                    is_dense=False,
                    estimated_lines=max(8, min(40, len(direct_helpers) * 6)),
                    sig64=compute_key_sig64(f"{cls_name}:class:{fn.name}"),
                    recurrent_steps=self.recurrent_steps,
                    summary=cls_summary,
                    signature=f"class {cls_name}:",
                    inputs=list(fn.inputs),
                    outputs=list(fn.outputs),
                    sub_node_ids=list(direct_helper_ids),
                    dependencies=cls_deps,
                    status="pending",
                    metadata=dict(cls_meta_update),
                )
            else:
                existing_cls_node.name = cls_name
                existing_cls_node.kind = "class"
                existing_cls_node.in_file = False
                existing_cls_node.is_dense = False
                existing_cls_node.super_node_id = root_id
                existing_cls_node.sub_node_ids = list(direct_helper_ids)
                existing_cls_node.signature = f"class {cls_name}:"
                existing_cls_node.summary = cls_summary
                existing_cls_node.inputs = list(fn.inputs)
                existing_cls_node.outputs = list(fn.outputs)
                existing_cls_node.dependencies = cls_deps
                if not isinstance(existing_cls_node.metadata, dict):
                    existing_cls_node.metadata = {}
                existing_cls_node.metadata.update(cls_meta_update)

            direct_id_set = set(direct_helper_ids)
            direct_ref_set: Set[str] = set(direct_id_set)
            for h in direct_helpers:
                h.super_node_id = cls_node_id
                h_meta = h.metadata if isinstance(h.metadata, dict) else {}
                direct_ref_set.add(h.name)
                flat_nm = str(h_meta.get("oop_flat_name") or "").strip()
                if flat_nm:
                    direct_ref_set.add(flat_nm)

            fn.sub_node_ids = [cid for cid in fn.sub_node_ids if cid not in direct_id_set]
            fn.in_file = len(fn.sub_node_ids) == 0
            new_fn_deps: List[str] = []
            for dep in fn.dependencies:
                dep_s = str(dep or "").strip()
                if not dep_s:
                    continue
                mapped_dep = cls_name if dep_s in direct_ref_set else dep_s
                if mapped_dep not in new_fn_deps:
                    new_fn_deps.append(mapped_dep)
            if cls_name not in new_fn_deps and cls_node_id not in new_fn_deps:
                new_fn_deps.append(cls_name)
            fn.dependencies = new_fn_deps

            fn.metadata["oop_role"] = "thin_wrapper"
            fn.metadata["oop_component_class"] = cls_name
            fn.metadata["oop_component_class_node_id"] = cls_node_id
            fn.metadata["oop_entry_method"] = "run"

            encapsulated[cls_name] = {
                "class_node_id": cls_node_id,
                "wrapper_id": fn.node_id,
                "wrapper_name": fn.name,
                "entry_method": "run",
                "method_ids": [h.node_id for h in ordered_helpers],
                "methods": method_map,
            }
            created_or_updated = True

        if created_or_updated:
            self._relink_tree(root_id, nodes)
            for n in nodes.values():
                n.in_file = len(n.sub_node_ids) == 0

        return encapsulated

    def _align_conode_contracts(
        self,
        nodes: Dict[str, OntologyNodeSpec],
        explicit_contracts: Any,
        stats: TwoPassExpansionStats,
    ) -> Dict[str, Dict[str, Any]]:
        alignments: Dict[str, Dict[str, Any]] = {}
        explicit_notes: Dict[Tuple[str, str], str] = {}

        for node in nodes.values():
            if str(node.kind or "").strip().lower() == "exception":
                node.outputs = []

        def _declared_sig_input_types(node: OntologyNodeSpec) -> Dict[str, str]:
            sig_ins, _ = _extract_signature_io_fallback(node.signature)
            return {
                str(inp.get("name") or ""): _canonical_type(str(inp.get("type") or "Any"))
                for inp in sig_ins
                if str(inp.get("name") or "")
            }

        if isinstance(explicit_contracts, list):
            for item in explicit_contracts:
                if not isinstance(item, dict):
                    continue
                p_ref = str(item.get("producer") or "")
                c_ref = str(item.get("consumer") or "")
                pid = self._resolve_node_id(nodes, p_ref)
                cid = self._resolve_node_id(nodes, c_ref)
                if not pid or not cid or pid == cid:
                    continue
                p_node, c_node = nodes[pid], nodes[cid]
                if pid not in c_node.dependencies and p_node.name not in c_node.dependencies:
                    c_node.dependencies.append(pid)
                note = str(
                    item.get("shared_format_rule")
                    or item.get("description")
                    or item.get("schema")
                    or ""
                ).strip()
                if note:
                    explicit_notes[(pid, cid)] = note
                if str(p_node.kind or "").strip().lower() == "exception":
                    p_node.outputs = []
                    continue
                ctype = _canonical_type(str(item.get("shared_type") or "Any"))
                if p_node.outputs:
                    p_node.outputs[0]["type"] = ctype
                else:
                    p_node.outputs.append({"name": "result", "type": ctype})
                if c_node.inputs:
                    c_sig_types = _declared_sig_input_types(c_node)
                    first_sig_type = c_sig_types.get(str(c_node.inputs[0].get("name") or ""), "Any")
                    if first_sig_type == "Any" or _types_compatible(ctype, first_sig_type):
                        c_node.inputs[0]["type"] = ctype
                else:
                    c_node.inputs.append({"name": "value", "type": ctype})

        for cid, c_node in nodes.items():
            c_sig_types = _declared_sig_input_types(c_node)
            for dep_ref in list(c_node.dependencies):
                pid = self._resolve_node_id(nodes, dep_ref)
                if not pid or pid == cid:
                    continue
                p_node = nodes[pid]
                if cid not in p_node.co_node_ids:
                    p_node.co_node_ids.append(cid)
                if pid not in c_node.co_node_ids:
                    c_node.co_node_ids.append(pid)

                if str(p_node.kind or "").strip().lower() == "exception":
                    p_node.outputs = []
                    contract_key = f"{p_node.name}->{c_node.name}"
                    contract_rec = {
                        "contract_type": "raises_exception",
                        "exception_class": p_node.name,
                        "producer_id": pid,
                        "consumer_id": cid,
                        "producer_name": p_node.name,
                        "consumer_name": c_node.name,
                        "description": str(p_node.summary or "").strip(),
                    }
                    p_node.co_node_contracts[cid] = dict(contract_rec)
                    c_node.co_node_contracts[pid] = dict(contract_rec)
                    alignments[contract_key] = contract_rec
                    stats.pass2_conode_links_aligned += 1
                    continue

                p_out = p_node.outputs[0] if p_node.outputs else {"name": "result", "type": "Any"}
                if not p_node.outputs:
                    p_node.outputs.append(p_out)
                matched_in = None
                for inp in c_node.inputs:
                    if inp["name"] == p_out["name"] or p_out["name"] in inp["name"] or inp["name"] in p_out["name"]:
                        matched_in = inp
                        break
                if matched_in is None and c_node.inputs:
                    matched_in = c_node.inputs[0]
                if matched_in is None:
                    matched_in = {"name": p_out["name"], "type": p_out["type"]}
                    c_node.inputs.append(matched_in)

                p_type = _canonical_type(p_out["type"])
                c_type = _canonical_type(matched_in["type"])
                sig_t = c_sig_types.get(str(matched_in.get("name") or ""), "Any")
                if sig_t != "Any" and not _types_compatible(p_type, sig_t):
                    matched_in["type"] = sig_t
                    canonical_type = p_type if p_type != "Any" else sig_t
                    p_out["type"] = canonical_type
                else:
                    canonical_type = p_type if p_type != "Any" else c_type
                    if not _types_compatible(p_type, c_type):
                        canonical_type = p_type if (p_type != "Any" and ("Tuple" in p_type or len(p_type) >= len(c_type))) else c_type
                    p_out["type"] = canonical_type
                    matched_in["type"] = canonical_type

                p_out_desc = str(p_out.get("description") or p_node.summary or "").strip()
                c_in_desc = str(matched_in.get("description") or c_node.summary or "").strip()
                exp_note = explicit_notes.get((pid, cid), "")
                rule_parts = [f"{p_out['name']}: {canonical_type}"]
                if exp_note:
                    rule_parts.append(exp_note)
                if p_out_desc:
                    rule_parts.append(f"producer={p_out_desc}")
                if c_in_desc:
                    rule_parts.append(f"consumer={c_in_desc}")
                shared_format_rule = "; ".join(rule_parts)

                contract_key = f"{p_node.name}->{c_node.name}"
                contract_rec = {
                    "contract_type": "data_flow",
                    "producer_id": pid,
                    "consumer_id": cid,
                    "producer_name": p_node.name,
                    "consumer_name": c_node.name,
                    "port": p_out["name"],
                    "aligned_type": canonical_type,
                    "producer_signature": str(p_node.signature or "").strip(),
                    "consumer_signature": str(c_node.signature or "").strip(),
                    "producer_output_desc": p_out_desc,
                    "consumer_input_desc": c_in_desc,
                    "shared_format_rule": shared_format_rule,
                }
                p_node.co_node_contracts[cid] = dict(contract_rec)
                c_node.co_node_contracts[pid] = dict(contract_rec)
                alignments[contract_key] = contract_rec
                stats.pass2_conode_links_aligned += 1

        return alignments

    def _register_rcg2(
        self,
        nodes: Dict[str, OntologyNodeSpec],
        *,
        skip_bridge_if_live: bool = False,
    ) -> None:
        bridge_spec_cls: Any = None
        if self.rcg_bridge is not None and hasattr(self.rcg_bridge, "translate_node_to_rcg2"):
            for loader in (
                lambda: __import__(f"{__package__.rsplit('.', 2)[0]}.rcg.node", fromlist=["PlanPlanNodeSpec"])
                if __package__ and __package__.count(".") >= 2
                else None,
                lambda: __import__("Research.pyramid_graph_model.rcg.node", fromlist=["PlanPlanNodeSpec"]),
                lambda: __import__("rcg.node", fromlist=["PlanPlanNodeSpec"]),
                lambda: __import__("Research.pyramid_graph_model.two_rcg_bridge", fromlist=["PlanPlanNodeSpec"]),
                lambda: __import__("two_rcg_bridge", fromlist=["PlanPlanNodeSpec"]),
            ):
                try:
                    mod = loader()
                    if mod is not None:
                        bridge_spec_cls = mod.PlanPlanNodeSpec
                        break
                except Exception:
                    continue

        _KIND_TO_PLANPLAN_DESIG = {
            "package": "code (package)",
            "module": "code (module)",
            "class": "code (class)",
            "exception": "code (class)",
            "function": "code (function)",
            "method": "code (method)",
            "instance": "code (instance)",
            "co-node": "co-node",
            "co_node": "co-node",
            "grouping": "grouping",
        }
        for nid, n in nodes.items():
            if hasattr(self.rcg_circuit, "register_node"):
                self.rcg_circuit.register_node(
                    node_id=nid,
                    designation="node",
                    text_for_sig=f"{n.name}:{n.kind}:{n.summary}",
                    key_sig64=n.sig64,
                    certainty=0.8 if n.in_file else 0.65,
                    status="pending",
                    metadata={
                        **dict(n.metadata or {}),
                        "addr": n.addr,
                        "name": n.name,
                        "kind": n.kind,
                        "level": n.level,
                        "in_file": n.in_file,
                        "latent_id": n.latent_id,
                        "signature": n.signature,
                        "co_node_contracts": n.co_node_contracts,
                    },
                    deep_payload={
                        "description": n.summary,
                        "signature": n.signature,
                        "inputs": n.inputs,
                        "outputs": n.outputs,
                        "latent_id": n.latent_id,
                    },
                )
            if skip_bridge_if_live and n.latent_id:
                is_live_fn = getattr(self.rcg_bridge, "_is_handle_live", None)
                if callable(is_live_fn) and is_live_fn(n.latent_id, self.latent_backend):
                    continue
            if self.rcg_bridge is not None:
                if hasattr(self.rcg_bridge, "translate_node_to_rcg2") and bridge_spec_cls is not None:
                    try:
                        pp_desig = _KIND_TO_PLANPLAN_DESIG.get(str(n.kind or "").strip().lower(), "grouping")
                        spec = bridge_spec_cls(
                            node_id=nid,
                            name=n.name,
                            level=n.level,
                            designation=pp_desig,
                            in_file=False,
                            super_node_id=n.super_node_id,
                            sub_node_ids=list(n.sub_node_ids),
                            co_node_ids=list(n.co_node_ids),
                            definition=n.summary,
                            contract_signature=n.signature,
                            certainty_u=0.65,
                        )
                        res = self.rcg_bridge.translate_node_to_rcg2(spec, self.latent_backend)
                        if isinstance(res, dict) and res.get("latent_id") and not n.latent_id:
                            n.latent_id = str(res["latent_id"])
                    except Exception:
                        pass

        edge_nodes: Dict[str, OntologyNodeSpec] = {**self._nodes, **nodes}
        seen_edges: Set[Tuple[str, str, str]] = set()
        headers = getattr(self.rcg_circuit, "headers", None)
        if not isinstance(headers, dict):
            return
        for nid, n in nodes.items():
            if nid not in headers:
                continue
            if n.super_node_id and n.super_node_id in edge_nodes and n.super_node_id in headers:
                ek = (nid, n.super_node_id, "sub_node_of")
                if ek not in seen_edges:
                    _emit_circuit_connector_edge(self.rcg_circuit, self.rcg_bridge, *ek)
                    seen_edges.add(ek)
            for dep_ref in n.dependencies:
                pid = self._resolve_node_id(edge_nodes, dep_ref)
                if pid and pid != nid and pid in headers:
                    ek = (nid, pid, "depends_on")
                    if ek not in seen_edges:
                        _emit_circuit_connector_edge(self.rcg_circuit, self.rcg_bridge, *ek)
                        seen_edges.add(ek)
            for co_id in n.co_node_ids:
                if co_id in edge_nodes and co_id != nid and co_id in headers:
                    for a, b in ((nid, co_id), (co_id, nid)):
                        ek = (a, b, "co_node_of")
                        if ek not in seen_edges:
                            _emit_circuit_connector_edge(self.rcg_circuit, self.rcg_bridge, *ek)
                            seen_edges.add(ek)
            for co_id in (n.co_node_contracts or {}):
                if co_id in edge_nodes and co_id != nid and co_id in headers:
                    ek = (nid, co_id, "shared_interface")
                    if ek not in seen_edges:
                        _emit_circuit_connector_edge(self.rcg_circuit, self.rcg_bridge, *ek)
                        seen_edges.add(ek)

    def _compute_bottom_up_waves(self, nodes: Dict[str, OntologyNodeSpec]) -> List[List[str]]:
        return compute_bottom_up_waves(nodes)

    def _emit_planplan_tree(
        self,
        plan_dir: Path,
        root_id: str,
        nodes: Dict[str, OntologyNodeSpec],
    ) -> Tuple[List[str], List[str]]:
        """Emit a strict folder-backed PlanPlan tree (`CORE_*.md`, `CHECK_*.md`, `PROGRESS.md`, `DASHBOARD.md`)."""
        plan_dir.mkdir(parents=True, exist_ok=True)
        for stale_sub in list(plan_dir.iterdir()):
            if stale_sub.is_dir() and stale_sub.name.startswith("node_"):
                shutil.rmtree(stale_sub)
        resolved_plan = plan_dir.resolve()
        git_root: Optional[Path] = None
        for cand in [resolved_plan, *resolved_plan.parents]:
            if (cand / ".git").exists():
                git_root = cand
                break
        core_files: List[str] = []
        check_files: List[str] = []

        def _folder_for(node: OntologyNodeSpec) -> Path:
            if node.level == 0:
                return plan_dir
            assert node.super_node_id is not None
            sup_folder = _folder_for(nodes[node.super_node_id])
            return sup_folder / f"node_{node.addr}_{_slugify(node.name)}"

        def _core_filename(node: OntologyNodeSpec) -> str:
            if node.level == 0:
                return "CORE_0.md"
            return f"CORE_{node.addr}_{_slugify(node.name)}.md"

        def _check_filename(node: OntologyNodeSpec) -> str:
            if node.level == 0:
                return "CHECK_0.md"
            return f"CHECK_{node.addr}_{_slugify(node.name)}.md"

        def _plan_id(node: OntologyNodeSpec) -> str:
            slug = _slugify(node.name)
            raw_id = str(node.node_id or "").strip()
            if (
                re.fullmatch(r"[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*", raw_id)
                and raw_id.split(".")[-1] == slug
            ):
                return raw_id
            if node.level == 0 or not node.super_node_id or node.super_node_id not in nodes:
                return slug
            return f"{_plan_id(nodes[node.super_node_id])}.{slug}"

        def _designation_for(node: OntologyNodeSpec) -> str:
            if node.level == 0:
                return "code (package)"
            k = str(node.kind or "").strip().lower()
            if k in ("class", "dataclass", "exception"):
                return "code (class)"
            if k == "method":
                return "code (method)"
            if k == "function":
                return "code (function)"
            return "code (module)"

        def _write_node(node: OntologyNodeSpec) -> None:
            # Folder-backed CORE emission for every node (no unbacked inline-leaf flags)
            folder = _folder_for(node)
            folder.mkdir(parents=True, exist_ok=True)
            core_name = _core_filename(node)
            check_name = _check_filename(node)
            core_path = folder / core_name
            check_path = folder / check_name
            plan_id = _plan_id(node)
            designation = _designation_for(node)
            rel_within_repo = (
                core_path.resolve().relative_to(git_root).as_posix()
                if git_root is not None
                else core_name
            )

            fm_lines = [
                "---",
                f"id: {plan_id}",
                f"level: {node.level}",
                "status: draft",
                "settled_by: m3a-two-pass-ontology",
                "supersedes: null",
                f"designation: {designation}",
                "node:",
                f"    name: {_slugify(node.name)}",
                f"    path: {rel_within_repo}",
            ]
            if node.level == 0:
                fm_lines.extend(
                    [
                        f"    repo: {_slugify(node.name)}",
                        f"    remote: https://example.invalid/{_slugify(node.name)}.git",
                    ]
                )
            if node.super_node_id is None:
                fm_lines.append("super_node: null")
            else:
                sup = nodes[node.super_node_id]
                fm_lines.extend(
                    [
                        "super_node:",
                        f"    name: {_slugify(sup.name)}",
                        f"    path: ../{_core_filename(sup)}",
                    ]
                )

            sub_md_lines: List[str] = []
            if node.sub_node_ids:
                fm_lines.append("sub_nodes:")
                for cid in node.sub_node_ids:
                    cnode = nodes[cid]
                    cslug = _slugify(cnode.name)
                    sub_rel = f"node_{cnode.addr}_{cslug}/CORE_{cnode.addr}_{cslug}.md"
                    fm_lines.extend(
                        [
                            f"    - name: {cslug}",
                            f"      path: {sub_rel}",
                        ]
                    )
                    sub_md_lines.append(
                        f"- [{cslug}]({sub_rel}) — {sanitize_planplan_text(cnode.summary)} (`{_plan_id(cnode)}`)"
                    )
            else:
                fm_lines.append("sub_nodes: []")
            fm_lines.append("---")

            if node.super_node_id is None:
                super_md = "*(none — tree root)*"
            else:
                sup = nodes[node.super_node_id]
                super_md = f"- [{_slugify(sup.name)}](../{_core_filename(sup)})"

            sub_section_body = "\n".join(sub_md_lines) if sub_md_lines else "*(none)*"
            title_tag = "0" if node.level == 0 else node.addr
            defn_txt = sanitize_planplan_text(node.summary).strip() or f"{_slugify(node.name)} ({node.kind})."
            design_lines: List[str] = ["## design", "", "```yaml"]
            if node.sub_node_ids:
                design_lines.append("sub_nodes:")
                for cid in node.sub_node_ids:
                    design_lines.append(f"  - {_slugify(nodes[cid].name)}")
            else:
                design_lines.append("outputs:")
                design_lines.append(f"  name: {_slugify(node.name)}")
                design_lines.append(f"  type: {json.dumps(designation)}")
                design_lines.append(f"  description: {json.dumps(defn_txt.splitlines()[0])}")
            design_lines.extend(["```", ""])
            core_body = "\n".join(
                fm_lines
                + [
                    "",
                    f"# CORE {title_tag} — {_slugify(node.name)}",
                    "",
                    "## metadata",
                    "",
                    f"- **id:** {plan_id}",
                    f"- **level:** {node.level}",
                    "- **status:** draft",
                    f"- **designation:** {designation}",
                    "- **settled_by:** m3a-two-pass-ontology",
                    "- **supersedes:** null",
                    "",
                    "## super_node",
                    "",
                    super_md,
                    "",
                    "## sub_nodes",
                    "",
                    sub_section_body,
                    "",
                    "## definition",
                    "",
                    defn_txt,
                    "",
                    *design_lines,
                    "## scope",
                    "",
                    f"Node `{plan_id}` ({node.kind}): {sanitize_planplan_text(node.summary)}.",
                    "",
                ]
            )
            core_body = sanitize_planplan_text(core_body)
            core_path.write_text(core_body, encoding="utf-8")
            core_files.append(str(core_path))

            check_body = sanitize_planplan_text(
                "\n".join(
                    [
                        "---",
                        f"id: {plan_id}.check",
                        "---",
                        "",
                        f"# CHECK — {plan_id}",
                        "",
                        f"1. Confirm `{plan_id}` settled structure, `sub_nodes`, and `co-node` contracts match specification.",
                        "",
                    ]
                )
            )
            check_path.write_text(check_body, encoding="utf-8")
            check_files.append(str(check_path))

            prog_path = folder / "PROGRESS.md"
            prog_path.write_text(
                sanitize_planplan_text(
                    f"# PROGRESS — {plan_id}\n\n- Settled in M3A Two-Pass Ontology Pyramid (`draft`).\n"
                ),
                encoding="utf-8",
            )

            dash_path = folder / "DASHBOARD.md"
            dash_path.write_text(
                sanitize_planplan_text(
                    f"# DASHBOARD — {plan_id}\n\n- Status: `draft`\n- Sub-nodes: {len(node.sub_node_ids)}\n"
                ),
                encoding="utf-8",
            )

            for cid in node.sub_node_ids:
                _write_node(nodes[cid])

        if root_id in nodes:
            _write_node(nodes[root_id])
        return core_files, check_files

    def diagnose_node_failure_pyramid(
        self,
        failing_node_id: str,
        failure_report: str,
        counterexample_trace: str = "",
        round_idx: int = 1,
        raw_source_dump: Optional[str] = None,
    ) -> NodeFailureDiagnosis:
        """Advisory structural failure diagnosis (`DIRECT=0.30`) scoped strictly to one node + 1-hop co-nodes."""
        if not failing_node_id or failing_node_id not in self._nodes:
            raise ValueError(
                f"diagnose_node_failure_pyramid requires a known failing_node_id; got {failing_node_id!r}"
            )
        if raw_source_dump is not None and len(raw_source_dump.splitlines()) > 60:
            raise ValueError(
                "Refusing monolithic whole-file dump in diagnose_node_failure_pyramid; "
                "pass only a scoped 20-40 line failing_node_id and bounded trace."
            )
        if len((failure_report or "").splitlines()) > 80:
            raise ValueError(
                "Refusing oversized failure_report (>80 lines); scope evidence to the failing node."
            )

        target = self._nodes[failing_node_id]
        one_hop_ids = list(
            dict.fromkeys(list(target.co_node_ids) + list(target.co_node_contracts.keys()))
        )
        one_hop_handles = [
            self._nodes[cid].latent_id for cid in one_hop_ids if cid in self._nodes and self._nodes[cid].latent_id
        ]

        enc = _call_encode_batch(
            self.latent_backend,
            [
                {
                    "id": f"diag_ev_{failing_node_id}_r{round_idx}",
                    "text": f"function={target.name}\nfailure={failure_report}\ntrace={counterexample_trace}",
                }
            ],
        )[0]
        ev_lid = _extract_handle_id(enc, f"lat_diag_ev_{round_idx}")

        hdrs: List[WarmHeader] = []
        headers_map = getattr(self.rcg_circuit, "headers", None)
        if isinstance(headers_map, dict):
            if failing_node_id in headers_map:
                hdrs.append(headers_map[failing_node_id])
            for cid in one_hop_ids:
                if cid in headers_map:
                    hdrs.append(headers_map[cid])
        raw_diag_gains = compute_kv_attention_gains(hdrs) if hdrs else {}
        gains: Dict[str, float] = {}
        if failing_node_id in raw_diag_gains and target.latent_id:
            gains[target.latent_id] = float(raw_diag_gains[failing_node_id].get("gain", 1.0))
        for cid in one_hop_ids:
            if cid in raw_diag_gains and cid in self._nodes and self._nodes[cid].latent_id:
                gains[self._nodes[cid].latent_id] = float(raw_diag_gains[cid].get("gain", 1.0))

        mix_res = _call_mix_batch(
            self.latent_backend,
            [
                {
                    "role": "m3a_phase4_surgical_diagnosis",
                    "instruction": _m3a_up_instruction(
                        f"Abstract the failing function brief for {target.name}, error details, and related "
                        "helper interfaces to pinpoint the exact root cause and any interface mismatch."
                    ),
                    "prompt": "",
                    "anchor_id": target.latent_id,
                    "context_ids": [ev_lid] + one_hop_handles,
                    "latent_gains": gains,
                    "recurrent_steps": self.recurrent_steps,
                }
            ],
        )[0]
        diag_lid = _extract_handle_id(mix_res, f"lat_diag_{round_idx}")

        diag_raw_prompt = (
            f"target_function: {target.name}\n"
            f"attempt: {round_idx}\n"
            f"related_functions: {[self._nodes[c].name for c in one_hop_ids if c in self._nodes]}\n"
            f"failure_report: {failure_report}\n"
            f"counterexample_trace: {counterexample_trace}\n"
            "Diagnose the exact root cause and emit ONLY YAML with: root_cause, "
            "interface_alignment, implicated_functions, and needs_redesign."
        )
        diag_prompt, diag_latents = self._apply_front_door_context(
            diag_raw_prompt,
            [l for l in ([diag_lid, target.latent_id] + one_hop_handles[:2]) if l],
            exclude_node_ids=(failing_node_id,),
        )
        gen = _call_generate(
            self.latent_backend,
            system=_DIAG_SYS,
            latent_ids=diag_latents,
            prompt=diag_prompt,
            max_tokens=384,
            latent_gains=gains,
        )
        doc = _parse_yaml_doc(str(gen.get("text", "")))
        root_cause = sanitize_planplan_text(
            str(doc.get("root_cause") or f"Contract or logic defect inside {target.name}")
        )
        conode_align = sanitize_planplan_text(
            str(
                doc.get("interface_alignment")
                or doc.get("co_node_contract_alignment")
                or f"Verify {target.name} matches 1-hop co-node contracts: {list(target.co_node_contracts.keys())}"
            )
        )
        raw_imp = doc.get("implicated_functions")
        if not isinstance(raw_imp, list) or not raw_imp:
            raw_imp = doc.get("implicated_nodes")
        implicated = (
            [str(x) for x in raw_imp]
            if isinstance(raw_imp, list) and raw_imp
            else [failing_node_id] + one_hop_ids[:1]
        )
        if "needs_redesign" in doc:
            resplit = bool(doc.get("needs_redesign", False))
        else:
            resplit = bool(doc.get("requires_structural_resplit", False))

        neg_id = f"neg::diag::{failing_node_id}::r{round_idx}"
        diag_uri = f"@rcg/diag/{_safe_uri_slug(failing_node_id.replace('.', '/'))}/r{round_idx}"
        # Advisory diagnosis stays strictly at DIRECT=0.30 (never overriding Rung 0 M4 empirical witnesses)
        if hasattr(self.rcg_circuit, "register_node"):
            self.rcg_circuit.register_node(
                node_id=neg_id,
                designation="node",
                text_for_sig=f"{neg_id}:{root_cause}",
                certainty=0.30,
                mismatch_tension=0.85,
                status="falsified",
                metadata={
                    "round_idx": round_idx,
                    "tier": "advisory_m3a",
                    "advisory_certainty": 0.30,
                    "verified_rung0": False,
                    "target_node_id": failing_node_id,
                    "target_symbol": target.name,
                    "root_cause": root_cause,
                    "co_node_contract_alignment": conode_align,
                    "diag_ref": diag_uri,
                },
            )
            _emit_circuit_connector_edge(self.rcg_circuit, self.rcg_bridge, neg_id, failing_node_id, "falsifies")
        if isinstance(headers_map, dict) and failing_node_id in headers_map:
            hdr = headers_map[failing_node_id]
            hdr.mismatch_tension = min(1.0, max(hdr.mismatch_tension, 0.85))
            hdr.status = "falsified"

        if self.rcg_bridge is not None:
            _register_hub_record(
                self.rcg_bridge,
                diag_uri,
                {
                    "kind": "m3a_advisory_diagnosis",
                    "target_node_id": failing_node_id,
                    "target_symbol": target.name,
                    "root_cause": root_cause,
                    "co_node_contract_alignment": conode_align,
                    "implicated_nodes": implicated,
                    "requires_structural_resplit": resplit,
                    "negative_constraint_id": neg_id,
                    "certainty_u": 0.30,
                    "tier": "advisory_m3a",
                },
            )

        return NodeFailureDiagnosis(
            round_idx=round_idx,
            target_node_id=failing_node_id,
            target_symbol=target.name,
            root_cause=root_cause,
            co_node_contract_alignment=conode_align,
            implicated_nodes=implicated,
            requires_structural_resplit=resplit,
            diagnosis_latent_id=diag_lid,
            negative_constraint_id=neg_id,
            advisory_certainty=0.30,
            diag_ref=diag_uri,
        )

    def expand_node_subpyramid_in_place(
        self,
        ontology_result: TwoPassOntologyResult,
        target_node_id: str,
        diagnosis: Optional[NodeFailureDiagnosis] = None,
        m1_pyramid_input: Optional[Any] = None,
        spec_text: str = "",
        required_symbols: Sequence[str] = (),
    ) -> List[str]:
        """Decompose an overloaded leaf `node` in-place via a focused local sub-pyramid."""
        nodes = ontology_result.nodes
        target = nodes.get(target_node_id)
        if target is None or target.kind == "exception" or target.name.endswith(("Error", "Exception")):
            return []

        cur_depth = int((target.metadata or {}).get("resplit_depth", 0) or 0)
        if cur_depth >= self.max_resplit_depth or self._resplit_nodes_added >= self.max_total_resplit_nodes:
            return []
        remaining_budget = max(0, self.max_total_resplit_nodes - self._resplit_nodes_added)
        cap_children = min(self.max_resplit_children, remaining_budget)
        if cap_children < 1:
            return []

        target.in_file = False
        target.is_dense = True
        m1 = _normalize_m1_view(
            m1_pyramid_input,
            self.latent_backend,
            spec_text or target.summary,
            sections=None,
            recurrent_steps=self.recurrent_steps,
        )
        aligned_handles, sec_ids = self._align_m1_sections(target, m1, top_k=3)
        target.aligned_section_ids = sec_ids

        diag_lid = str(getattr(diagnosis, "diagnosis_latent_id", "") or "").strip()
        extra_ctx = [target.latent_id] + ([diag_lid] if diag_lid else [])
        local_up_ops = [
            {
                "role": "m3a_resplit_subpyramid_local_up",
                "instruction": _m3a_up_instruction(
                    f"Abstract this specification section with the technical brief for {target.name} "
                    "so it can be broken into smaller, focused helper functions."
                ),
                "prompt": "",
                "anchor_id": sh,
                "context_ids": extra_ctx,
                "recurrent_steps": self.recurrent_steps,
            }
            for sh in aligned_handles
        ]
        lup_res = _call_mix_batch(self.latent_backend, local_up_ops)
        ontology_result.stats.latent_mix_calls += len(local_up_ops)
        lup_ids = [_extract_handle_id(r, f"resplit_lup_{i}") for i, r in enumerate(lup_res)]

        sub_apex = _call_mix_batch(
            self.latent_backend,
            [
                {
                    "role": "m3a_resplit_subpyramid_apex",
                    "instruction": _m3a_up_instruction(
                        f"Abstract the gathered section briefs and failure notes for {target.name} into one "
                        "unified plan for breaking it into focused helper functions."
                    ),
                    "prompt": "",
                    "anchor_id": target.latent_id,
                    "context_ids": lup_ids + ([diag_lid] if diag_lid else []),
                    "recurrent_steps": self.recurrent_steps,
                }
            ],
        )[0]
        ontology_result.stats.latent_mix_calls += 1
        target.latent_id = _extract_handle_id(sub_apex, target.latent_id)

        forbidden_names = {target.name.strip().lower()} | {
            str(s).strip().lower() for s in required_symbols if str(s).strip()
        }
        base_existing_names = {n.name.strip().lower() for n in nodes.values()}
        diag_rc = str(getattr(diagnosis, "root_cause", "") or "").strip()
        diag_align = str(getattr(diagnosis, "co_node_contract_alignment", "") or "").strip()
        diag_section = (
            f"diagnosis_root_cause: {diag_rc}\n"
            + (f"diagnosis_interface_alignment: {diag_align}\n" if diag_align else "")
            if diag_rc or diag_align
            else ""
        )

        filtered_entries: List[Dict[str, Any]] = []
        last_failure_reason = ""
        for attempt in range(2):
            ontology_result.stats.external_boundary_decodes += 1
            count_hint = (
                f"at most {cap_children} (1-{cap_children})"
                if cap_children < 2
                else f"at most {cap_children} (2-{cap_children})"
            )
            retry_note = (
                f"\nPREVIOUS ATTEMPT FAILED ({last_failure_reason}). "
                f"You MUST emit {count_hint} fresh, distinct helper functions NOT in forbidden_names or existing_names!\n"
                if attempt > 0
                else ""
            )
            resplit_prompt = (
                f"component: {target.name}\nkind: {target.kind}\n"
                f"level: {target.level}\n"
                f"{diag_section}"
                f"forbidden_names (DO NOT reuse): {sorted(forbidden_names)}\n"
                f"existing_names (avoid repeating): {sorted(base_existing_names)}\n"
                f"{retry_note}"
                f"Break {target.name} into {count_hint} distinct, focused helper functions (20-35 lines each, "
                "each handling one clear standalone job with needs_subparts: false); keep "
                f"{target.name} itself as the enclosing coordinator.\n"
                "EVERY entry under parts MUST provide: name, kind, needs_subparts, description (>= 6 words), signature, "
                "inputs, outputs, dependencies, shared_interfaces.\n"
                "parts:\n"
                "  - name: <helper_name>\n"
                "    kind: function\n"
                "    needs_subparts: false\n"
                "    description: <Validate and normalize intermediate inputs before downstream evaluation.>\n"
                "    signature: \"def <helper_name>(<items>: <Type>) -> <RetType>:\"\n"
                "    inputs: [{name: <items>, type: <Type>, description: <Input meaning>}]\n"
                "    outputs: [{name: <result>, type: <RetType>, description: <Structured result>}]\n"
                "    dependencies: []\n"
                "    shared_interfaces: {}"
            )
            resplit_prompt, resplit_latents = self._apply_front_door_context(
                resplit_prompt,
                [target.latent_id] + ([diag_lid] if diag_lid else []) + aligned_handles[:2],
                exclude_node_ids=(target_node_id,),
            )
            gen = _call_generate(
                self.latent_backend,
                system=_PASS1_BOUNDARY_SYS,
                latent_ids=resplit_latents,
                prompt=resplit_prompt,
                max_tokens=512,
                ast_grammar_mode=False,
            )
            doc = _parse_yaml_doc(str(gen.get("text", "")))
            raw_subs = _normalize_subnode_entries(doc, spec_text=spec_text or target.summary)
            if not raw_subs:
                last_failure_reason = "YAML parsed 0 parts entries"
                continue

            existing_names = set(base_existing_names)
            cand_entries: List[Dict[str, Any]] = []
            for item in raw_subs:
                raw_name = str(item["name"]).strip()
                cname = raw_name
                cname_l = cname.lower()
                if cname_l in forbidden_names:
                    continue
                if cname_l in existing_names:
                    # Emit depends_on connector instead of composite-renaming existing co-nodes
                    existing_nid = self._resolve_node_id(nodes, raw_name)
                    if existing_nid and existing_nid != target.node_id:
                        _emit_circuit_connector_edge(
                            self.rcg_circuit,
                            self.rcg_bridge,
                            target.node_id,
                            existing_nid,
                            "depends_on",
                        )
                    continue
                existing_names.add(cname_l)
                cp = dict(item)
                cp["name"] = cname
                cp["in_file"] = True
                cp["is_dense"] = False
                cp["kind"] = str(cp.get("kind") or "function").strip().lower()
                if cp["kind"] in _NON_LEAF_KINDS:
                    cp["kind"] = "function"
                cand_entries.append(cp)
                if len(cand_entries) >= cap_children:
                    break

            if cand_entries:
                filtered_entries = cand_entries[:cap_children]
                break
            last_failure_reason = "all candidate helpers collided with forbidden_names or existing_names"

        if not filtered_entries:
            target.in_file = len(target.sub_node_ids) == 0
            target.is_dense = False
            return []

        filtered_entries = filtered_entries[:cap_children]
        if any(_validate_entry_contract(e) for e in filtered_entries):
            filtered_entries = self._repair_incomplete_entries(
                filtered_entries,
                parent_name=target.name,
                parent_latent_id=target.latent_id,
                spec_text=spec_text or target.summary,
            )[:cap_children]

        prev_spec = getattr(self, "_active_spec_text", "")
        prev_max_nodes = self.safety_max_nodes
        self._active_spec_text = ""
        self.safety_max_nodes = max(self.safety_max_nodes, len(nodes) + cap_children)
        try:
            added_ids = self._attach_draft_children(
                parent_node=target,
                entries=filtered_entries,
                draft_nodes=nodes,
                m1=m1,
                stats=ontology_result.stats,
                ancestor_keys={(target.name.lower(), target.kind.lower())},
                allow_dense_zoom=False,
            )
        finally:
            self._active_spec_text = prev_spec
            self.safety_max_nodes = prev_max_nodes

        for cid in added_ids:
            cnode = nodes[cid]
            cnode.in_file = True
            cnode.is_dense = False
            if cnode.name not in target.dependencies and cid not in target.dependencies:
                target.dependencies.append(cnode.name)

        self._relink_tree(ontology_result.root_id, nodes)
        for n in nodes.values():
            n.in_file = len(n.sub_node_ids) == 0
            n.is_dense = False
            n.summary = sanitize_planplan_text(n.summary)

        renamed_nodes = self._disambiguate_colliding_helper_names(
            nodes, required_symbols=required_symbols
        )
        for cid in added_ids:
            cnode = nodes[cid]
            if not isinstance(cnode.metadata, dict):
                cnode.metadata = {}
            cnode.metadata["resplit_depth"] = cur_depth + 1

        self._resplit_nodes_added += len(added_ids)
        new_aligns = self._align_conode_contracts(nodes, [], ontology_result.stats)
        ontology_result.conode_alignments.update(new_aligns)
        self._nodes = nodes
        if target.node_id not in getattr(self.rcg_circuit, "headers", {}):
            self.register_or_sync_node(target)
        sync_ids = set(added_ids) | set(renamed_nodes.keys())
        self._register_rcg2({cid: nodes[cid] for cid in sync_ids if cid in nodes})
        ontology_result.waves_bottom_up = self._compute_bottom_up_waves(nodes)
        ontology_result.stats.pass1_dense_subpyramids_spawned += 1
        ontology_result.stats.final_total_nodes = len(nodes)
        ontology_result.stats.final_leaf_nodes = sum(1 for n in nodes.values() if n.in_file)
        ontology_result.stats.final_non_leaf_nodes = (
            ontology_result.stats.final_total_nodes - ontology_result.stats.final_leaf_nodes
        )
        ontology_result.stats.levels_reached = max((n.level for n in nodes.values()), default=0)

        if ontology_result.planplan_dir:
            core_files, check_files = self._emit_planplan_tree(
                Path(ontology_result.planplan_dir), ontology_result.root_id, nodes
            )
            ontology_result.core_files = core_files
            ontology_result.check_files = check_files

        return sorted(added_ids, key=lambda cid: (-nodes[cid].level, nodes[cid].addr))

    # ---- Public State-Update API ----

    def get_node(self, node_id: str) -> Optional[OntologyNodeSpec]:
        return self._nodes.get(node_id)

    def list_nodes(self) -> Dict[str, OntologyNodeSpec]:
        return dict(self._nodes)

    def register_or_sync_node(
        self,
        node: OntologyNodeSpec,
        register_in_circuit: bool = True,
    ) -> OntologyNodeSpec:
        self._nodes[node.node_id] = node
        if register_in_circuit:
            headers = getattr(self.rcg_circuit, "headers", {})
            hdr = headers.get(node.node_id) if isinstance(headers, dict) else None
            if hdr is not None and (getattr(hdr, "is_sacred_rung0", False) or bool(hdr.metadata.get("verified_rung0"))):
                return node
            cert = float(node.metadata.get("certainty", 0.8 if node.in_file else 0.65))
            status = node.status if node.status in ("pending", "solved", "partial", "falsified") else "pending"
            merged_meta = {
                "addr": node.addr,
                "name": node.name,
                "kind": node.kind,
                "level": node.level,
                "in_file": node.in_file,
                "latent_id": node.latent_id,
                "signature": node.signature,
                "co_node_contracts": node.co_node_contracts,
                **dict(node.metadata or {}),
            }
            if hasattr(self.rcg_circuit, "register_node"):
                self.rcg_circuit.register_node(
                    node_id=node.node_id,
                    designation="node",
                    text_for_sig=f"{node.name}:{node.kind}:{node.summary}",
                    key_sig64=node.sig64,
                    certainty=cert,
                    status=status,
                    metadata=merged_meta,
                    deep_payload={
                        "description": node.summary,
                        "signature": node.signature,
                        "inputs": node.inputs,
                        "outputs": node.outputs,
                        "latent_id": node.latent_id,
                    },
                )
            self._register_rcg2({node.node_id: node})
            if isinstance(headers, dict) and node.node_id in headers:
                synced_hdr = headers[node.node_id]
                synced_hdr.status = status
                synced_hdr.certainty = max(0.0, min(1.0, cert))
                synced_hdr.metadata.update(merged_meta)
        return node

    def restore_ontology_state(
        self,
        ontology_result: TwoPassOntologyResult,
        register_rcg2: bool = True,
    ) -> None:
        self._nodes = dict(ontology_result.nodes)
        self._last_root_id = ontology_result.root_id
        self.last_result = ontology_result
        if register_rcg2 and self._nodes:
            self._register_rcg2(self._nodes, skip_bridge_if_live=True)

    def apply_verdict_proposal(self, proposal: Dict[str, Any]) -> Dict[str, Any]:
        node_id = str(proposal.get("node_id") or "").strip()
        if not node_id or node_id not in self._nodes:
            return {"applied": False, "node_id": node_id, "reason": "unknown_node_id"}

        node = self._nodes[node_id]
        headers = getattr(self.rcg_circuit, "headers", {})
        hdr = headers.get(node_id) if isinstance(headers, dict) else None

        cur_vr0 = bool(node.metadata.get("verified_rung0")) or (
            hdr is not None and (bool(hdr.metadata.get("verified_rung0")) or getattr(hdr, "is_sacred_rung0", False))
        )
        cur_cert = float(
            node.metadata.get("certainty", hdr.certainty if hdr is not None else 0.5)
        )
        force_override = bool(proposal.get("force_override", False))
        approved_by = str(proposal.get("approved_by") or "").strip().lower()

        is_downgrade = False
        if proposal.get("verified_rung0") is False:
            is_downgrade = True
        if "status" in proposal and proposal["status"] is not None:
            if str(proposal["status"]).strip() != "solved":
                is_downgrade = True
        if "certainty" in proposal and proposal["certainty"] is not None:
            if float(proposal["certainty"]) < max(0.95, cur_cert):
                is_downgrade = True

        if cur_vr0 and is_downgrade and not (force_override and approved_by == "mindseye"):
            return {
                "applied": False,
                "rejected": True,
                "node_id": node_id,
                "reason": "sacred_verified_rung0_protected",
            }

        if hdr is None and hasattr(self.rcg_circuit, "register_node"):
            hdr = self.rcg_circuit.register_node(
                node_id=node_id,
                designation="node",
                text_for_sig=f"{node.name}:{node.kind}:{node.summary}",
                key_sig64=node.sig64,
                certainty=cur_cert,
                status=node.status if node.status in ("pending", "solved", "partial", "falsified") else "pending",
                metadata=dict(node.metadata or {}),
            )

        if "status" in proposal and proposal["status"] is not None:
            new_status = str(proposal["status"]).strip()
            node.status = new_status
            if hdr is not None and new_status in ("pending", "solved", "partial", "falsified"):
                hdr.status = new_status
                if new_status == "solved":
                    hdr.mismatch_tension = 0.0
                elif new_status == "falsified":
                    hdr.mismatch_tension = max(hdr.mismatch_tension, 0.85)

        if "latent_id" in proposal and proposal["latent_id"]:
            lid = str(proposal["latent_id"]).strip()
            node.latent_id = lid
            node.metadata["latent_id"] = lid
            if hdr is not None:
                hdr.metadata["latent_id"] = lid

        if "certainty" in proposal and proposal["certainty"] is not None:
            new_cert = max(0.0, min(1.0, float(proposal["certainty"])))
            node.metadata["certainty"] = new_cert
            if hdr is not None:
                hdr.certainty = new_cert

        if "verified_rung0" in proposal and proposal["verified_rung0"] is not None:
            vr0 = bool(proposal["verified_rung0"])
            node.metadata["verified_rung0"] = vr0
            if hdr is not None:
                hdr.metadata["verified_rung0"] = vr0

        for list_key in ("callable_profiles", "negative_constraints", "diagnoses", "failure_witnesses"):
            if list_key in proposal and proposal[list_key] is not None:
                val = proposal[list_key]
                items = list(val) if isinstance(val, list) else [val]
                node.metadata[list_key] = list(items)
                if hdr is not None:
                    hdr.metadata[list_key] = list(items)

        for scalar_key in ("solver_proven_solution", "winning_solver", "pool_passed", "pool_total", "approved_by"):
            if scalar_key in proposal and proposal[scalar_key] is not None:
                node.metadata[scalar_key] = proposal[scalar_key]
                if hdr is not None:
                    hdr.metadata[scalar_key] = proposal[scalar_key]

        return {
            "applied": True,
            "node_id": node_id,
            "status": node.status,
            "certainty": float(node.metadata.get("certainty", hdr.certainty if hdr is not None else cur_cert)),
            "verified_rung0": bool(node.metadata.get("verified_rung0", False)),
        }

    def ratify_plan_node_from_code_ref(
        self,
        envelope: Any,
        *,
        bridge: Any,
        prompt_locked_signatures: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Dereference M3B code ref and ratify open PlanPlan node shape/signature in place."""
        assert_reference_only_envelope(envelope)

        eff_bridge = bridge if (bridge is not None and callable(getattr(bridge, "dereference_rcg_refs", None))) else _adapt_bridge(bridge, self.rcg_circuit)
        all_refs = [envelope.target_ref, *list(getattr(envelope, "ref_ids", ()) or ())]
        deref_map = eff_bridge.dereference_rcg_refs(all_refs) if eff_bridge is not None else {}

        code_ref = ""
        code_entry: Dict[str, Any] = {}
        plan_ref = ""
        plan_entry: Dict[str, Any] = {}
        for uri in all_refs:
            entry = deref_map.get(uri) or {}
            if not isinstance(entry, dict):
                continue
            ekind = str(entry.get("kind") or "").lower()
            if not code_ref and (uri.startswith("@rcg/code/node/") or ekind in ("code", "candidate")):
                code_ref = uri
                code_entry = entry
            elif not plan_ref and (uri.startswith("@rcg/plan/") or ekind == "plan"):
                plan_ref = uri
                plan_entry = entry

        if not plan_ref and code_entry.get("node_id"):
            raw_nid = str(code_entry["node_id"]).strip()
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_nid).strip("_.") or "node"
            cand_plan_ref = f"@rcg/plan/{slug}"
            extra = eff_bridge.dereference_rcg_refs([cand_plan_ref]) if eff_bridge is not None else {}
            if isinstance(extra.get(cand_plan_ref), dict):
                plan_ref = cand_plan_ref
                plan_entry = extra[cand_plan_ref]

        nid = str(plan_entry.get("node_id") or code_entry.get("node_id") or "").strip()
        node_spec = plan_entry.get("node_spec") if isinstance(plan_entry.get("node_spec"), OntologyNodeSpec) else self._nodes.get(nid)
        if node_spec is None:
            return {
                "plan_ref": plan_ref,
                "node_id": nid,
                "ratified": False,
                "locked_violation": False,
                "violation_reason": "missing_plan_node_spec",
                "calling_form": "",
                "ratified_symbol": "",
                "oop_owner_class": "",
                "oop_method_name": "",
                "init_signature": "",
                "init_params": [],
                "self_fields": [],
                "return_shape": "",
            }

        if not isinstance(node_spec.metadata, dict):
            node_spec.metadata = {}
        meta = node_spec.metadata
        nid = nid or node_spec.node_id

        default_owner = str(meta.get("oop_owner_class") or "").strip()
        if not default_owner and node_spec.super_node_id and node_spec.super_node_id in self._nodes:
            sup = self._nodes[node_spec.super_node_id]
            sup_meta = sup.metadata if isinstance(sup.metadata, dict) else {}
            if sup.kind == "class" or str(sup_meta.get("oop_role") or "").strip() == "component_class":
                default_owner = str(sup.name or "").strip()

        fallback_nm = str(meta.get("oop_method_name") or node_spec.name or "").strip()
        ast_info = extract_ast_object_form(
            str(code_entry.get("code") or ""),
            fallback_name=fallback_nm,
            default_owner_class=default_owner,
        )
        if not ast_info.get("parsed"):
            return {
                "plan_ref": plan_ref,
                "node_id": nid,
                "ratified": False,
                "locked_violation": False,
                "violation_reason": "ast_parse_failed",
                "calling_form": "",
                "ratified_symbol": "",
                "oop_owner_class": default_owner,
                "oop_method_name": str(meta.get("oop_method_name") or ""),
                "init_signature": str(meta.get("init_signature") or ""),
                "init_params": list(meta.get("init_params") or []),
                "self_fields": list(meta.get("self_fields") or []),
                "return_shape": str(meta.get("return_shape") or ""),
            }

        locked_sig = (
            (prompt_locked_signatures or {}).get(node_spec.name)
            or meta.get("prompt_locked_signature")
            or self._prompt_locked_signatures.get(node_spec.name)
            or ""
        )
        locked_violation = False
        violation_reason = ""
        if locked_sig:
            ls_clean = str(locked_sig).strip().rstrip(":")
            if ls_clean.startswith("class "):
                m_cls = re.match(r"^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)", ls_clean)
                exp_cls = m_cls.group(1) if m_cls else node_spec.name
                if ast_info.get("ratified_symbol") != exp_cls:
                    locked_violation = True
                    violation_reason = f"symbol mismatch: expected {exp_cls}, got {ast_info.get('ratified_symbol')}"
            else:
                probe = ls_clean if ls_clean.startswith(("def ", "async def ")) else f"def {ls_clean}"
                try:
                    exp_mod = ast.parse(f"{probe}: pass")
                    exp_fn = exp_mod.body[0] if exp_mod.body and isinstance(exp_mod.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)) else None
                except SyntaxError:
                    exp_fn = None
                if exp_fn is not None:
                    exp_name = exp_fn.name
                    if ast_info.get("ratified_symbol") != exp_name:
                        locked_violation = True
                        violation_reason = f"symbol mismatch: expected {exp_name}, got {ast_info.get('ratified_symbol')}"
                    else:
                        act_sig = str(ast_info.get("signature") or "").strip().rstrip(":")
                        try:
                            act_mod = ast.parse(f"{act_sig}: pass") if act_sig.startswith(("def ", "async def ")) else None
                            act_fn = act_mod.body[0] if act_mod and act_mod.body and isinstance(act_mod.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)) else None
                        except SyntaxError:
                            act_fn = None
                        if act_fn is None:
                            locked_violation = True
                            violation_reason = f"missing callable signature for locked {exp_name}"
                        else:
                            exp_pos = [a.arg for a in (exp_fn.args.posonlyargs + exp_fn.args.args)]
                            act_pos = [a.arg for a in (act_fn.args.posonlyargs + act_fn.args.args)]
                            exp_req = len(exp_pos) - len(exp_fn.args.defaults)
                            act_req = len(act_pos) - len(act_fn.args.defaults)
                            if len(act_pos) < exp_req or act_pos[:exp_req] != exp_pos[:exp_req]:
                                locked_violation = True
                                violation_reason = f"incompatible required parameters: expected {exp_pos[:exp_req]}, got {act_pos}"
                            elif act_req > len(exp_pos) and exp_fn.args.vararg is None:
                                locked_violation = True
                                violation_reason = f"unexpected extra required parameters: expected <= {len(exp_pos)}, got {act_req}"
                            elif len(act_pos) < len(exp_pos) or act_pos[:len(exp_pos)] != exp_pos:
                                locked_violation = True
                                violation_reason = f"parameter list mismatch: expected {exp_pos}, got {act_pos}"

        if locked_violation:
            return {
                "plan_ref": plan_ref,
                "node_id": nid,
                "ratified": False,
                "locked_violation": True,
                "violation_reason": violation_reason,
                "calling_form": str(ast_info.get("calling_form") or ""),
                "ratified_symbol": str(ast_info.get("ratified_symbol") or ""),
                "oop_owner_class": str(ast_info.get("oop_owner_class") or ""),
                "oop_method_name": str(ast_info.get("oop_method_name") or ""),
                "init_signature": str(ast_info.get("init_signature") or ""),
                "init_params": list(ast_info.get("init_params") or []),
                "self_fields": list(ast_info.get("self_fields") or []),
                "return_shape": str(ast_info.get("return_shape") or ""),
            }

        if ast_info.get("signature"):
            node_spec.signature = str(ast_info["signature"])
        meta["ratified_from_m3b"] = True
        for scalar_k in ("calling_form", "ratified_symbol", "oop_owner_class", "oop_method_name", "init_signature", "return_shape"):
            val = str(ast_info.get(scalar_k) or "").strip()
            if val:
                meta[scalar_k] = val
        if ast_info.get("init_params"):
            meta["init_params"] = list(ast_info["init_params"])
        if ast_info.get("self_fields"):
            merged_fields = sorted(set(str(x) for x in (meta.get("self_fields") or [])) | set(str(x) for x in ast_info["self_fields"]))
            meta["self_fields"] = merged_fields
        if isinstance(ast_info.get("method_signatures"), dict) and ast_info["method_signatures"]:
            merged_msigs = dict(meta.get("method_signatures") or {})
            merged_msigs.update(ast_info["method_signatures"])
            meta["method_signatures"] = merged_msigs

        owner_cls = str(meta.get("oop_owner_class") or "").strip()
        synced_nodes: List[OntologyNodeSpec] = []
        if owner_cls and self._nodes:
            owner_nodes = [
                n for n in self._nodes.values()
                if n.name == owner_cls and (n.kind == "class" or str((n.metadata or {}).get("oop_role") or "") == "component_class")
            ]
            member_nodes = [
                n for n in self._nodes.values()
                if str((n.metadata or {}).get("oop_owner_class") or "").strip() == owner_cls
            ]
            shared_init_sig = str(meta.get("init_signature") or "").strip()
            shared_init_params = list(meta.get("init_params") or [])
            shared_fields: Set[str] = set(str(x) for x in (meta.get("self_fields") or []))
            shared_msigs: Dict[str, str] = dict(meta.get("method_signatures") or {})
            if meta.get("oop_method_name") and node_spec.signature:
                shared_msigs.setdefault(str(meta["oop_method_name"]), node_spec.signature)
            for peer in [*owner_nodes, *member_nodes]:
                pmeta = peer.metadata if isinstance(peer.metadata, dict) else {}
                if not shared_init_sig and pmeta.get("init_signature"):
                    shared_init_sig = str(pmeta["init_signature"]).strip()
                if not shared_init_params and pmeta.get("init_params"):
                    shared_init_params = list(pmeta["init_params"])
                shared_fields.update(str(x) for x in (pmeta.get("self_fields") or []))
                if isinstance(pmeta.get("method_signatures"), dict):
                    for mk, mv in pmeta["method_signatures"].items():
                        shared_msigs.setdefault(mk, mv)
            sorted_fields = sorted(shared_fields)
            for peer in [node_spec, *owner_nodes, *member_nodes]:
                if not isinstance(peer.metadata, dict):
                    peer.metadata = {}
                pmeta = peer.metadata
                if shared_init_sig:
                    pmeta["init_signature"] = shared_init_sig
                if shared_init_params:
                    pmeta["init_params"] = list(shared_init_params)
                if sorted_fields:
                    pmeta["self_fields"] = list(sorted_fields)
                if shared_msigs:
                    cur_ms = dict(pmeta.get("method_signatures") or {})
                    cur_ms.update(shared_msigs)
                    pmeta["method_signatures"] = cur_ms
                if peer.node_id != nid:
                    synced_nodes.append(peer)

        def _sync_hub_and_circuit(target_node: OntologyNodeSpec, target_uri: str, cert: float) -> None:
            if eff_bridge is not None and callable(getattr(eff_bridge, "register_node", None)) and target_uri:
                node_meta_copy = dict(target_node.metadata or {})
                hub_payload: Dict[str, Any] = {
                    **node_meta_copy,
                    "kind": "plan",
                    "node_id": target_node.node_id,
                    "node_spec": target_node,
                    "name": target_node.name,
                    "kind_name": target_node.kind,
                    "signature": target_node.signature,
                    "inputs": list(target_node.inputs),
                    "outputs": list(target_node.outputs),
                    "summary": target_node.summary,
                    "dependencies": list(target_node.dependencies),
                    "node_metadata": node_meta_copy,
                    "certainty_u": cert,
                }
                eff_bridge.register_node(target_uri, hub_payload)
            headers = getattr(self.rcg_circuit, "headers", None)
            if isinstance(headers, dict) and target_node.node_id in headers:
                hdr = headers[target_node.node_id]
                if isinstance(getattr(hdr, "metadata", None), dict):
                    hdr.metadata.update(dict(target_node.metadata))
                    hdr.metadata["signature"] = target_node.signature

        _sync_hub_and_circuit(node_spec, plan_ref, float(plan_entry.get("certainty_u", 0.8)))
        for peer in synced_nodes:
            p_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(peer.node_id)).strip("_.") or "node"
            p_uri = f"@rcg/plan/{p_slug}"
            has_fn = getattr(eff_bridge, "has_rcg_ref", None)
            if callable(has_fn) and has_fn(p_uri):
                _sync_hub_and_circuit(peer, p_uri, 0.8)
            else:
                _sync_hub_and_circuit(peer, "", 0.8)

        return {
            "plan_ref": plan_ref,
            "node_id": nid,
            "ratified": True,
            "locked_violation": False,
            "violation_reason": "",
            "calling_form": str(meta.get("calling_form") or ""),
            "ratified_symbol": str(meta.get("ratified_symbol") or ""),
            "oop_owner_class": str(meta.get("oop_owner_class") or ""),
            "oop_method_name": str(meta.get("oop_method_name") or ""),
            "init_signature": str(meta.get("init_signature") or ""),
            "init_params": list(meta.get("init_params") or []),
            "self_fields": list(meta.get("self_fields") or []),
            "return_shape": str(meta.get("return_shape") or ""),
        }


__all__ = [
    "FORBIDDEN_LEXICON_RE",
    "M1FallbackPyramid",
    "M3ATwoPassOntologyPyramid",
    "NodeFailureDiagnosis",
    "OntologyNodeSpec",
    "TwoPassExpansionStats",
    "TwoPassOntologyResult",
    "_m3a_down_instruction",
    "_m3a_up_instruction",
    "_normalize_subnode_entries",
    "build_m1_fallback_pyramid",
    "collapse_single_subnode_wrappers",
    "compute_bottom_up_waves",
    "extract_ast_object_form",
    "rehydrate_ontology_result",
    "sanitize_planplan_text",
    "validate_planplan_lexicon",
]
