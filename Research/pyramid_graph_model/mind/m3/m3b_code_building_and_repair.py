"""M3B Symmetry-Matched Code Builder, On-Escalation Compound Simplifier & AST-Block 3D Repair Engine.

Implements Phase B Pillar 4 (`m3_code_implementation.m3b_code_building_and_repair`):
- Clean Round-0 idiomatic Python synthesis (zero unconditional `_step_k` / `_cond_k`
  / `_wcond_k` normalizer artifacts; positive stdlib import guidance).
- `sanitize_generated_code`: strips fences, instruction echoes, `__future__` annotation
  pragmas, and redefined dependency shadows; unwraps accidentally nested OOP methods;
  syncs ToDo placeholders; restores locked signatures; validates AST syntax.
- Turn-10 Bug #2 Fixes:
  1. `detect_missing_symbol_short_circuit`: resolves simple `NameError` / `ImportError` /
     missing-symbol or unambiguous symbol-rename mismatches deterministically before 3D escalation.
  2. `simplify_compound_lines_on_escalation`: stays completely dormant on passing Round-0 code
     and activates ONLY on failure escalation (or dense chained/golfed AST expressions) to unpack
     compound lines into semantically named variables.
  3. `group_target_body_ast_blocks`: scopes 2D row headers strictly to the target callable's
     own AST body (excluding verified preamble classes) with 100% body line coverage.
  4. `run_repair_report_3d_pyramid` & `rewrite_from_repair_report`: routes all 3D mix ops
     via canonical V6 `UP` and B3 `DOWN` templates, separates local defects from called
     `sub_node` helper defects, commits code, failure lessons, and `blames_sub_node` records
     into Active RCG, and returns strictly an `RCGReferenceEnvelope`.
"""

from __future__ import annotations

import ast
import builtins
import difflib
import inspect
import json
import re
import sys
import textwrap
import time
import urllib.error
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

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

def _import_module_arch_m3b():
    for loader in (
        lambda: __import__(f"{__package__.rsplit('.', 2)[0]}.module_arch", fromlist=["LosslessMultiBasisPyramid"])
        if __package__ and __package__.count(".") >= 2
        else None,
        lambda: __import__("Research.pyramid_graph_model.module_arch", fromlist=["LosslessMultiBasisPyramid"]),
        lambda: __import__("module_arch", fromlist=["LosslessMultiBasisPyramid"]),
        lambda: __import__(f"{__package__.rsplit('.', 2)[0]}.lossless_trinity_pyramid", fromlist=["LosslessMultiBasisPyramid"])
        if __package__ and __package__.count(".") >= 2
        else None,
        lambda: __import__("Research.pyramid_graph_model.lossless_trinity_pyramid", fromlist=["LosslessMultiBasisPyramid"]),
    ):
        try:
            mod = loader()
            if mod is not None:
                return (
                    mod.LosslessMultiBasisPyramid,
                    mod.unified_down_instruction,
                    mod.unified_up_instruction,
                )
        except Exception:
            continue
    raise ImportError("No module_arch available")


try:
    (
        LosslessMultiBasisPyramid,
        unified_down_instruction,
        unified_up_instruction,
    ) = _import_module_arch_m3b()
except ImportError:
    LosslessMultiBasisPyramid = None  # type: ignore[assignment,misc]
    from .m3a_architecture_planning import (
        unified_down_instruction,
        unified_up_instruction,
    )


def _import_rcg_certainty_m3b():
    for loader in (
        lambda: __import__(f"{__package__.rsplit('.', 2)[0]}.rcg.certainty", fromlist=["MultiAxisInputCertainty"])
        if __package__ and __package__.count(".") >= 2
        else None,
        lambda: __import__("Research.pyramid_graph_model.rcg.certainty", fromlist=["MultiAxisInputCertainty"]),
        lambda: __import__("rcg.certainty", fromlist=["MultiAxisInputCertainty"]),
        lambda: __import__(f"{__package__.rsplit('.', 2)[0]}.rcg_input_certainty", fromlist=["MultiAxisInputCertainty"])
        if __package__ and __package__.count(".") >= 2
        else None,
        lambda: __import__("Research.pyramid_graph_model.rcg_input_certainty", fromlist=["MultiAxisInputCertainty"]),
    ):
        try:
            mod = loader()
            if mod is not None:
                return (
                    mod.MultiAxisInputCertainty,
                    mod.infer_and_annotate_context_item,
                    mod.strip_certainty_header,
                )
        except Exception:
            continue
    raise ImportError("No rcg certainty module available")


try:
    (
        MultiAxisInputCertainty,
        infer_and_annotate_context_item,
        strip_certainty_header,
    ) = _import_rcg_certainty_m3b()
except ImportError:

        @dataclass
        class MultiAxisInputCertainty:  # type: ignore[no-redef]
            source_kind: str = "unverified_context"
            source_node_id: str = ""
            direct_u: float = 0.5
            direct_tier: str = "TESTED_PARTIAL"
            assoc_u: float = 0.5
            assoc_tier: str = "ISOLATED_UNANCHORED"
            axiom_u: float = 0.5
            axiom_tier: str = "NONE"
            composite_u: float = 0.5
            certainty_f: float = 0.5
            attention_gain: float = 1.0
            rung_band: int = 2
            action_directive: str = "verify"

        def strip_certainty_header(text: str) -> str:  # type: ignore[no-redef]
            return re.sub(r"^\[(?:CERTAINTY|DIRECT)=[^\]]*\]\s*", "", str(text or "")).strip()

        def infer_and_annotate_context_item(  # type: ignore[no-redef]
            raw_item: str,
            *,
            focal_node_id: str = "",
            circuit: Any = None,
            default_source_kind: Optional[str] = None,
            active_contract_text: str = "",
            current_commit_sha: str = "",
        ) -> Tuple[str, MultiAxisInputCertainty]:
            del circuit, active_contract_text, current_commit_sha
            kind = str(default_source_kind or "unverified_context")
            direct_map = {
                "lab_counterexample": 1.00,
                "failure_witness": 1.00,
                "spec_axiom": 0.95,
                "negative_constraint": 0.92,
                "rcg_circuit_negative": 0.90,
                "rcg_circuit_contract": 0.78,
                "rcg_circuit_profile": 0.75,
                "conode_contract": 0.75,
                "m3a_diagnosis": 0.30,
            }
            u = direct_map.get(kind, 0.55)
            gain = round(0.25 + 1.75 * u, 6)
            cert = MultiAxisInputCertainty(
                source_kind=kind,
                source_node_id=focal_node_id,
                direct_u=u,
                composite_u=u,
                certainty_f=u,
                attention_gain=gain,
            )
            return f"[DIRECT={u:.2f} | GAIN={gain:.2f}] {raw_item}", cert

from .m3a_architecture_planning import (
    OntologyNodeSpec,
    _adapt_bridge,
    _emit_circuit_connector_edge,
    _register_hub_record,
    _safe_uri_slug,
    sanitize_planplan_text,
)

try:
    from planplan_todo_submodules import (  # type: ignore[import-not-found]
        rank_todo_slots_easy_first,
        splice_isolated_todo_slot,
        sync_todo_return_placeholders,
    )
except ImportError:

    def sync_todo_return_placeholders(code_str: str) -> str:
        return code_str

    def rank_todo_slots_easy_first(
        code_str: str,
        slots: Sequence[Any],
        manifest: Optional[Dict[str, Any]] = None,
    ) -> List[Any]:
        del code_str, manifest
        return sorted(slots, key=lambda s: (int(getattr(s, "depth", 1)), int(getattr(s, "lineno", 0))))

    def splice_isolated_todo_slot(
        code_str: str,
        slot: Any,
        llm_snippet: str,
    ) -> Tuple[Optional[str], str]:
        raw = str(llm_snippet or "").strip()
        if not raw:
            return None, "Empty slot snippet"
        fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw, flags=re.S | re.I)
        body = textwrap.dedent(max(fenced, key=len) if fenced else raw).strip("\n")
        rep_lines = [ln.rstrip() for ln in body.splitlines() if ln.strip()]
        if not rep_lines:
            return None, "Empty body"
        code_lines = code_str.splitlines()
        s0 = max(0, int(getattr(slot, "lineno", 1)) - 1)
        e0 = max(s0 + 1, int(getattr(slot, "end_lineno", s0 + 1)))
        pad = " " * max(0, int(getattr(slot, "col_offset", 0)))
        indented = [(pad + ln) if ln.strip() else "" for ln in rep_lines]
        cand = "\n".join(code_lines[:s0] + indented + code_lines[e0:]).strip() + "\n"
        try:
            ast.parse(cand)
            return cand, ""
        except SyntaxError as exc:
            return None, str(exc)


MAX_ISOLATED_NODE_LINES = 185
_TODO_PREFIX_RE = re.compile(r"^\s*todo\s*:", re.IGNORECASE)
_BRANCH_NODES: Tuple[type, ...] = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.With,
    ast.AsyncWith,
)
if hasattr(ast, "TryStar"):
    _BRANCH_NODES = _BRANCH_NODES + (ast.TryStar,)
if hasattr(ast, "Match"):
    _BRANCH_NODES = _BRANCH_NODES + (ast.Match,)

_BUILTIN_NAMES: Set[str] = set(dir(builtins))
_TRANSIENT_HTTP_CODES = frozenset({429, 502, 503, 504, 520, 522, 524})

_DEFAULT_STDLIB_IMPORT_MAP: Dict[str, str] = {
    "re": "import re",
    "math": "import math",
    "json": "import json",
    "os": "import os",
    "sys": "import sys",
    "ast": "import ast",
    "copy": "import copy",
    "time": "import time",
    "hashlib": "import hashlib",
    "itertools": "import itertools",
    "functools": "import functools",
    "operator": "import operator",
    "collections": "import collections",
    "deque": "from collections import deque",
    "defaultdict": "from collections import defaultdict",
    "Counter": "from collections import Counter",
    "OrderedDict": "from collections import OrderedDict",
    "dataclass": "from dataclasses import dataclass",
    "field": "from dataclasses import field",
    "Enum": "from enum import Enum",
    "Path": "from pathlib import Path",
    "Any": "from typing import Any",
    "Callable": "from typing import Callable",
    "Dict": "from typing import Dict",
    "Iterable": "from typing import Iterable",
    "List": "from typing import List",
    "Optional": "from typing import Optional",
    "Sequence": "from typing import Sequence",
    "Set": "from typing import Set",
    "Tuple": "from typing import Tuple",
    "Union": "from typing import Union",
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TodoSlotSpec:
    """AST specification for an isolated open `ToDo:` slot inside Python code."""

    slot_id: str
    lineno: int
    end_lineno: int
    col_offset: int
    depth: int
    contract: str
    enclosing_fn: str
    worked_examples: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class FocalLineDebugResult:
    """Output of the AST-Block Repair Report 3D Pyramid & rewrite pass."""

    repaired_code: str
    changed_line_numbers: List[int]
    noop_line_numbers: List[int]
    base_latent_id: str
    focal_clone_count: int
    grid_pair_count: int
    ast_valid: bool
    repair_report: str = ""
    upward_levels: int = 0
    downward_used: bool = True
    short_circuited: bool = False
    implicated_sub_nodes: List[str] = field(default_factory=list)


@dataclass
class M3BSynthesisResult:
    """Result of `M3BTodoDepthPyramid.unfold_todo_depth_way_down` / `synthesize_node`."""

    node_id: str
    symbol_name: str
    code: str
    ast_valid: bool
    open_slots_remaining: int
    todo_rounds_used: int
    amplified_sections: List[str] = field(default_factory=list)
    damped_sections: List[str] = field(default_factory=list)
    relevance_gains: Dict[str, float] = field(default_factory=dict)
    latent_gains: Dict[str, float] = field(default_factory=dict)
    downward_slot_latent_ids: List[str] = field(default_factory=list)
    mechanical_solved_slots: List[str] = field(default_factory=list)
    delegated_sub_nodes: List[str] = field(default_factory=list)
    bypassed_sub_nodes: List[str] = field(default_factory=list)
    apex_latent_id: str = ""
    line_count: int = 0


# ---------------------------------------------------------------------------
# AST & Sanitization Helpers (`sanitize_generated_code` + Guards)
# ---------------------------------------------------------------------------


def _handle_id(handle: Any, fallback: str = "lat_0") -> str:
    if isinstance(handle, dict):
        return str(handle.get("latent_id") or handle.get("handle_id") or handle.get("id") or fallback)
    return str(getattr(handle, "latent_id", None) or getattr(handle, "id", None) or fallback)


def _strip_code_fences(raw_text: str) -> str:
    txt = str(raw_text or "").strip()
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", txt, flags=re.S | re.I)
    if fenced:
        return max(fenced, key=len).strip()
    return txt


def _strip_instruction_echo_lines(text: str) -> str:
    """Drop echoed `# INSTRUCTION: ...` comment lines emitted during generation."""
    return "\n".join(
        ln for ln in str(text or "").splitlines()
        if not ln.lstrip().startswith("# INSTRUCTION:")
    )


def _extract_defined_names(code_str: str) -> Set[str]:
    names: Set[str] = set()
    try:
        tree = ast.parse(code_str)
    except SyntaxError:
        return names
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(stmt.name)
    return names


def _unwrap_method_from_owner_class(code_str: str, owner_class: str, method_name: str) -> str:
    """If code_str wrapped `method_name` inside `class owner_class:`, dedent the method plus top-level imports."""
    if not str(code_str or "").strip():
        return code_str
    try:
        tree = ast.parse(code_str)
    except SyntaxError:
        return code_str
    lines = code_str.splitlines()
    kept_imports: List[str] = []
    extracted_fn: Optional[str] = None
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
                continue
            s_ln = int(stmt.lineno) - 1
            e_ln = int(getattr(stmt, "end_lineno", stmt.lineno))
            kept_imports.append("\n".join(lines[s_ln:e_ln]))
        elif isinstance(stmt, ast.ClassDef) and stmt.name == owner_class:
            for c_stmt in stmt.body:
                if isinstance(c_stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and c_stmt.name == method_name:
                    s_ln = int(c_stmt.lineno)
                    decs = getattr(c_stmt, "decorator_list", None) or []
                    if decs:
                        s_ln = min(s_ln, *(int(d.lineno) for d in decs))
                    e_ln = int(getattr(c_stmt, "end_lineno", c_stmt.lineno))
                    extracted_fn = textwrap.dedent("\n".join(lines[s_ln - 1 : e_ln])).strip()
                    break
    if not extracted_fn:
        return code_str
    parts = [p for p in kept_imports + [extracted_fn] if p.strip()]
    return "\n\n".join(parts) + "\n"


def _prune_redefined_dependencies(code_str: str, target_name: str, forbidden_defs: Set[str]) -> str:
    """Strip `__future__` imports and duplicate top-level def/class blocks for verified dependencies."""
    if not str(code_str or "").strip():
        return code_str
    try:
        tree = ast.parse(code_str)
    except SyntaxError:
        # Fallback regex strip for __future__ annotations even if syntax is otherwise broken
        cleaned_lines = [
            ln for ln in code_str.splitlines()
            if not re.match(r"^\s*from\s+__future__\s+import\b", ln)
        ]
        return "\n".join(cleaned_lines)

    drop_ranges: List[Tuple[int, int]] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
            drop_ranges.append((int(stmt.lineno), int(getattr(stmt, "end_lineno", stmt.lineno))))
            continue
        if (
            forbidden_defs
            and isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and stmt.name in forbidden_defs
            and stmt.name != target_name
        ):
            start_ln = int(stmt.lineno)
            decs = getattr(stmt, "decorator_list", None) or []
            if decs:
                start_ln = min(start_ln, *(int(d.lineno) for d in decs))
            end_ln = int(getattr(stmt, "end_lineno", stmt.lineno))
            drop_ranges.append((start_ln, end_ln))

    if not drop_ranges:
        return code_str

    lines = code_str.splitlines()
    kept: List[str] = []
    for idx, ln in enumerate(lines, start=1):
        if any(s <= idx <= e for s, e in drop_ranges):
            continue
        kept.append(ln)
    pruned = "\n".join(kept).strip()
    if not pruned:
        return code_str
    try:
        ast.parse(pruned)
        return pruned + ("\n" if code_str.endswith("\n") else "")
    except SyntaxError:
        return code_str


def _parse_locked_def_header(locked_sig: str, fn_name: str) -> Optional[ast.FunctionDef]:
    """Parse a concrete `def <fn_name>(...)` signature into an AST FunctionDef."""
    sig_s = str(locked_sig or "").strip()
    if not sig_s or "..." in sig_s:
        return None
    if not sig_s.startswith(("def ", "async def ")):
        return None
    if not sig_s.endswith(":"):
        sig_s = f"{sig_s}:"
    try:
        tree = ast.parse(f"{sig_s}\n    pass\n")
    except SyntaxError:
        return None
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == fn_name:
            return n  # type: ignore[return-value]
    return None


def _signature_matches_locked(
    code_str: str,
    fn_name: str,
    locked_sig: str,
    *,
    allow_optional_extra_params: bool = False,
) -> Tuple[bool, str]:
    """Verify synthesized `fn_name` preserves parameter names/defaults from `locked_sig`."""
    locked_fn = _parse_locked_def_header(locked_sig, fn_name)
    if locked_fn is None:
        return True, ""
    norm_header = str(locked_sig or "").strip()
    if not norm_header.endswith(":"):
        norm_header = f"{norm_header}:"
    try:
        tree = ast.parse(code_str)
    except SyntaxError:
        return False, norm_header
    impl_fn: Optional[ast.FunctionDef | ast.AsyncFunctionDef] = None
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == fn_name:
            impl_fn = n
            break
    if impl_fn is None:
        return False, norm_header
    l_args = [a.arg for a in locked_fn.args.posonlyargs + locked_fn.args.args]
    i_args = [a.arg for a in impl_fn.args.posonlyargs + impl_fn.args.args]
    l_kw = [a.arg for a in locked_fn.args.kwonlyargs]
    i_kw = [a.arg for a in impl_fn.args.kwonlyargs]
    if allow_optional_extra_params:
        if len(i_args) >= len(l_args) and i_args[: len(l_args)] == l_args:
            extra_pos_count = len(i_args) - len(l_args)
            extra_kw_ok = len(i_kw) >= len(l_kw) and i_kw[: len(l_kw)] == l_kw
            all_extra_kw_defaulted = all(d is not None for d in impl_fn.args.kw_defaults[len(l_kw) :])
            if (
                len(impl_fn.args.defaults) >= len(locked_fn.args.defaults) + extra_pos_count
                and extra_kw_ok
                and all_extra_kw_defaulted
            ):
                return True, norm_header
    if l_args != i_args or l_kw != i_kw:
        return False, norm_header
    l_defs = [ast.unparse(d) for d in locked_fn.args.defaults]
    i_defs = [ast.unparse(d) for d in impl_fn.args.defaults]
    if l_defs != i_defs:
        return False, norm_header
    l_kwdefs = [ast.unparse(d) if d is not None else "" for d in locked_fn.args.kw_defaults]
    i_kwdefs = [ast.unparse(d) if d is not None else "" for d in impl_fn.args.kw_defaults]
    if l_kwdefs != i_kwdefs:
        return False, norm_header
    return True, norm_header


def _restore_locked_def_header(
    code_str: str,
    fn_name: str,
    locked_header: str,
    *,
    allow_referenced_optional_extras: bool = False,
) -> str:
    """Replace the `def <fn_name>(...):` header line with `locked_header` when parameter layout diverged."""
    try:
        tree = ast.parse(code_str)
    except SyntaxError:
        return code_str
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == fn_name and n.body:
            eff_header = locked_header
            if allow_referenced_optional_extras:
                locked_fn = _parse_locked_def_header(locked_header, fn_name)
                if locked_fn is not None:
                    locked_param_set = {
                        a.arg for a in (locked_fn.args.posonlyargs + locked_fn.args.args + locked_fn.args.kwonlyargs)
                    }
                    body_loads = {
                        sub.id
                        for st in n.body
                        for sub in ast.walk(st)
                        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
                    }
                    extra_needed: List[str] = []
                    pos_all = list(n.args.posonlyargs) + list(n.args.args)
                    n_pos_defs = len(n.args.defaults)
                    pos_def_offset = len(pos_all) - n_pos_defs
                    for idx_p, a_obj in enumerate(pos_all):
                        if a_obj.arg not in locked_param_set and a_obj.arg in body_loads:
                            def_expr = (
                                n.args.defaults[idx_p - pos_def_offset]
                                if idx_p >= pos_def_offset
                                else ast.Constant(value=True)
                            )
                            ann_txt = f": {ast.unparse(a_obj.annotation)}" if a_obj.annotation is not None else ""
                            extra_needed.append(f"{a_obj.arg}{ann_txt} = {ast.unparse(def_expr)}")
                    for a_obj, kw_d in zip(n.args.kwonlyargs, n.args.kw_defaults):
                        if a_obj.arg not in locked_param_set and a_obj.arg in body_loads:
                            def_txt = ast.unparse(kw_d) if kw_d is not None else "True"
                            ann_txt = f": {ast.unparse(a_obj.annotation)}" if a_obj.annotation is not None else ""
                            extra_needed.append(f"{a_obj.arg}{ann_txt} = {def_txt}")
                    if extra_needed and ")" in eff_header:
                        rpar = eff_header.rfind(")")
                        inside = eff_header[eff_header.find("(") + 1 : rpar].strip()
                        sep = ", " if inside and not inside.endswith(",") else ""
                        eff_header = eff_header[:rpar] + sep + ", ".join(extra_needed) + eff_header[rpar:]
            lines = code_str.splitlines()
            body_start = int(n.body[0].lineno) - 1
            def_start = int(n.lineno) - 1
            prefix = lines[:def_start]
            suffix = lines[body_start:]
            return "\n".join(prefix + [eff_header] + suffix) + ("\n" if code_str.endswith("\n") else "")
    return code_str


def sanitize_generated_code(
    raw_code: str,
    target_name: str,
    *,
    locked_signature: str = "",
    forbidden_defs: Optional[Set[str]] = None,
    oop_role: str = "",
    oop_owner_class: str = "",
    allow_optional_extra_params: bool = False,
) -> Tuple[str, bool]:
    """Deterministically clean generated Python, strip `__future__` annotations, lock signature, and validate AST."""
    cleaned = _strip_instruction_echo_lines(_strip_code_fences(raw_code))
    if oop_role == "method" and oop_owner_class and target_name not in _extract_defined_names(cleaned):
        cleaned = _unwrap_method_from_owner_class(cleaned, oop_owner_class, target_name)
    cleaned = _prune_redefined_dependencies(cleaned, target_name, set(forbidden_defs or ()))
    if cleaned.strip():
        cleaned = sync_todo_return_placeholders(cleaned)

    if locked_signature.strip():
        sig_ok, locked_hdr = _signature_matches_locked(
            cleaned,
            target_name,
            locked_signature,
            allow_optional_extra_params=allow_optional_extra_params,
        )
        if not sig_ok and locked_hdr:
            cleaned = _restore_locked_def_header(
                cleaned,
                target_name,
                locked_hdr,
                allow_referenced_optional_extras=allow_optional_extra_params,
            )

    if cleaned.strip() and not cleaned.endswith("\n"):
        cleaned += "\n"
    try:
        ast.parse(cleaned)
        return cleaned, bool(cleaned.strip())
    except SyntaxError:
        return cleaned, False


def is_unimplemented_stub_function(code_str: str, fn_name: str) -> bool:
    """Return True if `fn_name` is missing or its body contains only docstrings/ToDo/pass/.../NotImplementedError."""
    if not str(code_str or "").strip():
        return True
    try:
        tree = ast.parse(code_str)
    except SyntaxError:
        return True
    target_fn: Optional[ast.FunctionDef | ast.AsyncFunctionDef] = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == fn_name:
            target_fn = node
            break
    if target_fn is None:
        return True

    def _is_stub_stmt(stmt: ast.stmt) -> bool:
        if isinstance(stmt, ast.Pass):
            return True
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            val = stmt.value.value
            if isinstance(val, str) or val is Ellipsis:
                return True
        if isinstance(stmt, ast.Raise):
            exc = stmt.exc
            if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
                return True
            if isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name) and exc.func.id == "NotImplementedError":
                return True
        if isinstance(stmt, ast.Return) and stmt.value is not None:
            if isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Name):
                if stmt.value.func.id.startswith("placeholder_"):
                    return True
        return False

    return all(_is_stub_stmt(s) for s in target_fn.body)


def _collect_unbound_names(code_str: str, extra_known_globals: Optional[Set[str]] = None) -> Set[str]:
    """Collect identifier loads not bound in enclosing Python scopes, builtins, or `extra_known_globals`."""
    tree = ast.parse(code_str)
    known_extra = set(extra_known_globals or ())
    unbound: Set[str] = set()

    def _bind_target(target: ast.AST, bound: Set[str]) -> None:
        if isinstance(target, ast.Name):
            bound.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                _bind_target(elt, bound)
        elif isinstance(target, ast.Starred):
            _bind_target(target.value, bound)

    def _scan_stmt_bindings(stmts: Sequence[ast.stmt], bound: Set[str]) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(st.name)
            elif isinstance(st, ast.Import):
                for alias in st.names:
                    bound.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(st, ast.ImportFrom):
                for alias in st.names:
                    if alias.name != "*":
                        bound.add(alias.asname or alias.name)
            elif isinstance(st, ast.Assign):
                for tgt in st.targets:
                    _bind_target(tgt, bound)
            elif isinstance(st, ast.AnnAssign):
                _bind_target(st.target, bound)
            elif isinstance(st, ast.AugAssign):
                _bind_target(st.target, bound)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                _bind_target(st.target, bound)
                _scan_stmt_bindings(st.body, bound)
                _scan_stmt_bindings(st.orelse, bound)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    if item.optional_vars is not None:
                        _bind_target(item.optional_vars, bound)
                _scan_stmt_bindings(st.body, bound)
            elif isinstance(st, ast.If):
                _scan_stmt_bindings(st.body, bound)
                _scan_stmt_bindings(st.orelse, bound)
            elif isinstance(st, ast.Try) or (hasattr(ast, "TryStar") and isinstance(st, ast.TryStar)):
                _scan_stmt_bindings(st.body, bound)
                for h in st.handlers:
                    if h.name:
                        bound.add(h.name)
                    _scan_stmt_bindings(h.body, bound)
                _scan_stmt_bindings(st.orelse, bound)
                _scan_stmt_bindings(st.finalbody, bound)
            elif isinstance(st, ast.While):
                _scan_stmt_bindings(st.body, bound)
                _scan_stmt_bindings(st.orelse, bound)
            elif hasattr(ast, "Match") and isinstance(st, ast.Match):
                for case in st.cases:
                    _scan_stmt_bindings(case.body, bound)

    def _visit_expr(expr: ast.AST, env: Set[str]) -> None:
        if isinstance(expr, ast.Name):
            if isinstance(expr.ctx, ast.Load) and expr.id not in env:
                unbound.add(expr.id)
            return
        if isinstance(expr, ast.NamedExpr):
            _visit_expr(expr.value, env)
            env.add(expr.target.id)
            return
        if isinstance(expr, ast.Lambda):
            lam_env = set(env)
            for a in list(expr.args.posonlyargs) + list(expr.args.args) + list(expr.args.kwonlyargs):
                lam_env.add(a.arg)
            if expr.args.vararg:
                lam_env.add(expr.args.vararg.arg)
            if expr.args.kwarg:
                lam_env.add(expr.args.kwarg.arg)
            for d in list(expr.args.defaults) + [d for d in expr.args.kw_defaults if d is not None]:
                _visit_expr(d, env)
            _visit_expr(expr.body, lam_env)
            return
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            comp_env = set(env)
            for idx, gen in enumerate(expr.generators):
                _visit_expr(gen.iter, env if idx == 0 else comp_env)
                _bind_target(gen.target, comp_env)
                for if_e in gen.ifs:
                    _visit_expr(if_e, comp_env)
            if isinstance(expr, ast.DictComp):
                _visit_expr(expr.key, comp_env)
                _visit_expr(expr.value, comp_env)
            else:
                _visit_expr(expr.elt, comp_env)
            return
        for ch in ast.iter_child_nodes(expr):
            _visit_expr(ch, env)

    def _visit_stmts(stmts: Sequence[ast.stmt], env: Set[str]) -> None:
        local_env = set(env)
        _scan_stmt_bindings(stmts, local_env)
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in st.decorator_list:
                    _visit_expr(dec, local_env)
                for d in list(st.args.defaults) + [d for d in st.args.kw_defaults if d is not None]:
                    _visit_expr(d, local_env)
                fn_env = set(local_env)
                for a in list(st.args.posonlyargs) + list(st.args.args) + list(st.args.kwonlyargs):
                    fn_env.add(a.arg)
                if st.args.vararg:
                    fn_env.add(st.args.vararg.arg)
                if st.args.kwarg:
                    fn_env.add(st.args.kwarg.arg)
                _visit_stmts(st.body, fn_env)
            elif isinstance(st, ast.ClassDef):
                for dec in st.decorator_list:
                    _visit_expr(dec, local_env)
                for b in st.bases:
                    _visit_expr(b, local_env)
                _visit_stmts(st.body, set(local_env))
            else:
                for ch in ast.iter_child_nodes(st):
                    if isinstance(ch, ast.expr):
                        _visit_expr(ch, local_env)
                    elif isinstance(ch, ast.stmt):
                        _visit_stmts([ch], local_env)
                    elif isinstance(ch, ast.excepthandler):
                        if ch.type is not None:
                            _visit_expr(ch.type, local_env)
                        h_env = set(local_env)
                        if ch.name:
                            h_env.add(ch.name)
                        _visit_stmts(ch.body, h_env)
                    elif isinstance(ch, ast.withitem):
                        _visit_expr(ch.context_expr, local_env)
                    elif hasattr(ast, "match_case") and isinstance(ch, ast.match_case):
                        if ch.guard is not None:
                            _visit_expr(ch.guard, local_env)
                        _visit_stmts(ch.body, local_env)

    top_env = _BUILTIN_NAMES | known_extra
    _visit_stmts(tree.body, top_env)
    return unbound


def _find_newly_introduced_unbound_names(
    before_code: str,
    after_code: str,
    extra_known_globals: Optional[Set[str]] = None,
) -> Set[str]:
    try:
        after_unbound = _collect_unbound_names(after_code, extra_known_globals)
    except SyntaxError:
        return set()
    try:
        before_unbound = _collect_unbound_names(before_code, extra_known_globals)
    except SyntaxError:
        before_unbound = set()
    return after_unbound - before_unbound


def _violates_scalar_return_shape(signature: str, code_str: str, fn_name: str = "") -> bool:
    """Reject multi-element tuple returns when `signature` specifies a non-tuple scalar/container return type."""
    sig_s = str(signature or "")
    if "->" not in sig_s:
        return False
    ret_part = sig_s.split("->", 1)[1].split(":", 1)[0].strip()
    ret_l = ret_part.lower()
    if not ret_l or "tuple" in ret_l or "any" in ret_l:
        return False
    enforces_non_tuple = ret_l.startswith(("bool", "list", "dict", "set", "int", "float", "str", "none"))
    if not enforces_non_tuple:
        return False
    try:
        tree = ast.parse(code_str)
    except SyntaxError:
        return False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (not fn_name or node.name == fn_name):
            def _walk_returns(stmts: Sequence[ast.stmt]) -> bool:
                for st in stmts:
                    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        continue
                    if isinstance(st, ast.Return) and isinstance(st.value, ast.Tuple) and len(st.value.elts) >= 2:
                        return True
                    for attr in ("body", "orelse", "finalbody"):
                        sub = getattr(st, attr, None)
                        if isinstance(sub, list) and _walk_returns(sub):
                            return True
                    for h in getattr(st, "handlers", []) or []:
                        if getattr(h, "body", None) and _walk_returns(h.body):
                            return True
                return False
            if _walk_returns(node.body):
                return True
    return False


def _find_forbidden_ancestor_calls(
    code_str: str,
    forbidden_ancestors: Sequence[str],
    own_name: str = "",
) -> Set[str]:
    """Return forbidden later-wave symbols directly called via `ast.Name`."""
    forbidden_set = {str(x).strip() for x in (forbidden_ancestors or ()) if str(x).strip()}
    if own_name:
        forbidden_set.discard(str(own_name).strip())
    if not forbidden_set or not str(code_str or "").strip():
        return set()
    try:
        tree = ast.parse(code_str)
    except SyntaxError:
        return set()
    nested_fn_names: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                if sub is not node and isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    nested_fn_names.add(sub.name)
    check_set = forbidden_set - (forbidden_set & nested_fn_names)
    if not check_set:
        return set()
    hits: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in check_set:
                hits.add(node.func.id)
    return hits


def _extract_defined_scope_vars(code_str: str) -> List[str]:
    try:
        tree = ast.parse(code_str)
    except SyntaxError:
        return []
    names: List[str] = []
    seen: Set[str] = set()

    def _add(nm: str) -> None:
        if nm and nm not in seen:
            seen.add(nm)
            names.append(nm)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _add(node.name)
            for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                _add(a.arg)
            if node.args.vararg:
                _add(node.args.vararg.arg)
            if node.args.kwarg:
                _add(node.args.kwarg.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            _add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            _add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                _add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    _add(alias.asname or alias.name)
    return names


def _extract_ast_def_line(code_str: str, fn_name: str) -> str:
    try:
        tree = ast.parse(code_str)
    except SyntaxError:
        return ""
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == fn_name:
            hdr_mod = ast.Module(
                body=[ast.FunctionDef(name=n.name, args=n.args, body=[ast.Pass()], decorator_list=[], returns=n.returns)],
                type_ignores=[],
            )
            ast.fix_missing_locations(hdr_mod)
            return ast.unparse(hdr_mod).splitlines()[0]
    return ""


def _ensure_method_signature(signature: str, method_name: str) -> str:
    """Ensure a method signature has `def <method_name>(self, ...):` with `self` first."""
    clean_name = str(method_name or "step").strip() or "step"
    sig_s = str(signature or "").strip()
    if not sig_s or "def " not in sig_s:
        return f"def {clean_name}(self):"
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
    return rewritten


def _extract_callable_body_for_slot(fn_code: str, fn_name: str) -> Optional[str]:
    clean = _strip_code_fences(fn_code)
    if not clean:
        return None
    try:
        tree = ast.parse(clean)
    except SyntaxError:
        return None
    target_fn: Optional[ast.AST] = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == fn_name or target_fn is None:
                target_fn = node
    if target_fn is None or not getattr(target_fn, "body", None):
        return None
    lines = clean.splitlines()
    body = list(target_fn.body)  # type: ignore[attr-defined]
    if (
        len(body) > 1
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    s1 = int(body[0].lineno)
    e1 = int(getattr(body[-1], "end_lineno", body[-1].lineno))
    return textwrap.dedent("\n".join(lines[s1 - 1 : e1])).strip()


def _collect_called_or_referenced_names(code_str: str) -> Set[str]:
    names: Set[str] = set()
    try:
        tree = ast.parse(code_str)
    except SyntaxError:
        return names
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.add(node.func.attr)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            names.add(node.id)
    return names


def _extract_subnode_name_and_sig(item: Any) -> Tuple[str, str]:
    if isinstance(item, dict):
        meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        if meta.get("oop_role") == "method" and meta.get("oop_method_name"):
            m_nm = str(meta["oop_method_name"]).strip()
            sig = str(item.get("signature") or item.get("contract_signature") or f"def {m_nm}(self, ...):")
            return m_nm, sig
        nm = str(item.get("name", ""))
        sig = str(item.get("signature") or item.get("contract_signature") or f"def {nm}(...):")
        return nm, sig
    if hasattr(item, "name"):
        meta = getattr(item, "metadata", None) or {}
        if isinstance(meta, dict) and meta.get("oop_role") == "method" and meta.get("oop_method_name"):
            m_nm = str(meta["oop_method_name"]).strip()
            sig = getattr(item, "signature", "") or getattr(item, "contract_signature", "") or f"def {m_nm}(self, ...):"
            return m_nm, sig
        sig = getattr(item, "signature", "") or getattr(item, "contract_signature", "") or f"def {item.name}(...):"
        return str(item.name), str(sig)
    txt = str(item).strip()
    if txt.startswith("# method of ") and ": def " in txt:
        txt = txt.split(": ", 1)[1].strip()
    m = re.match(r"(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", txt)
    if m:
        return m.group(1), txt
    return txt, f"def {txt}(...):"


def find_open_todo_slots(code_str: str) -> List[TodoSlotSpec]:
    """Parse `code_str` with `ast.parse` and return all open `ToDo:` slots with nesting depth."""
    if not str(code_str or "").strip():
        return []
    tree = ast.parse(code_str)
    slots: List[TodoSlotSpec] = []
    counter = 0

    def _visit_suite(stmts: Sequence[ast.stmt], depth: int, enclosing_fn: str) -> None:
        nonlocal counter
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qn = f"{enclosing_fn}.{stmt.name}" if enclosing_fn else stmt.name
                _visit_suite(stmt.body, 1, qn)
                continue
            if isinstance(stmt, ast.ClassDef):
                qn = f"{enclosing_fn}.{stmt.name}" if enclosing_fn else stmt.name
                _visit_suite(stmt.body, depth, qn)
                continue
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
                and _TODO_PREFIX_RE.match(stmt.value.value)
            ):
                counter += 1
                raw = stmt.value.value.strip()
                contract = re.sub(r"^\s*todo\s*:\s*", "", raw, flags=re.IGNORECASE).strip()
                slots.append(
                    TodoSlotSpec(
                        slot_id=f"todo_d{max(1, depth)}_{counter}",
                        lineno=int(stmt.lineno),
                        end_lineno=int(getattr(stmt, "end_lineno", stmt.lineno)),
                        col_offset=int(getattr(stmt, "col_offset", 0)),
                        depth=max(1, depth),
                        contract=contract,
                        enclosing_fn=enclosing_fn or "<module>",
                    )
                )
                continue
            if isinstance(stmt, _BRANCH_NODES):
                next_depth = max(1, depth) + 1
                for attr in ("body", "orelse", "finalbody"):
                    sub = getattr(stmt, attr, None)
                    if isinstance(sub, list) and sub:
                        _visit_suite(sub, next_depth, enclosing_fn)
                for h in getattr(stmt, "handlers", []) or []:
                    if getattr(h, "body", None):
                        _visit_suite(h.body, next_depth, enclosing_fn)
                for c in getattr(stmt, "cases", []) or []:
                    if getattr(c, "body", None):
                        _visit_suite(c.body, next_depth, enclosing_fn)

    _visit_suite(tree.body, 0, "")
    return slots


# ---------------------------------------------------------------------------
# Turn-10 Bug #2 Fix #3: AST-Body Block Splitter
# ---------------------------------------------------------------------------


def _locate_target_callable_ast(
    tree: ast.Module,
    effective_fn_name: str,
    fallback_fn_name: str = "",
    owner_class: str = "",
) -> Optional[ast.FunctionDef | ast.AsyncFunctionDef]:
    target_names: List[str] = []
    for cand in (str(effective_fn_name or "").strip(), str(fallback_fn_name or "").strip()):
        if cand and cand not in target_names:
            target_names.append(cand)
    if not target_names:
        return None
    fn_types = (ast.FunctionDef, ast.AsyncFunctionDef)
    cls_name = str(owner_class or "").strip()

    if cls_name:
        for tname in target_names:
            for stmt in tree.body:
                if isinstance(stmt, ast.ClassDef) and stmt.name == cls_name:
                    for c_stmt in stmt.body:
                        if isinstance(c_stmt, fn_types) and c_stmt.name == tname:
                            return c_stmt

    for tname in target_names:
        for stmt in tree.body:
            if isinstance(stmt, fn_types) and stmt.name == tname:
                return stmt

    for tname in target_names:
        for node in ast.walk(tree):
            if isinstance(node, fn_types) and node.name == tname:
                return node
    return None


def group_target_body_ast_blocks(
    code_str: str,
    effective_fn_name: str,
    *,
    fallback_fn_name: str = "",
    owner_class: str = "",
    max_simple_group_lines: int = 5,
) -> List[Dict[str, Any]]:
    """Scope 2D Repair Report rows strictly to target callable's AST body (100% line coverage, zero preamble)."""
    src = str(code_str or "")
    src_lines = src.splitlines()
    if not src_lines:
        return []
    cap = max(1, int(max_simple_group_lines))

    try:
        tree = ast.parse(src)
    except SyntaxError:
        # Chunk non-blank lines inside inferred function range
        inferred_start = 1
        fn_pat = re.compile(rf"^\s*(?:async\s+)?def\s+{re.escape(effective_fn_name or fallback_fn_name)}\b")
        for idx, ln in enumerate(src_lines, start=1):
            if fn_pat.match(ln):
                inferred_start = idx
                break
        exec_lns = [
            idx for idx in range(inferred_start, len(src_lines) + 1)
            if src_lines[idx - 1].strip() and not src_lines[idx - 1].lstrip().startswith("#")
        ]
        blocks: List[Dict[str, Any]] = []
        for b_idx, pos in enumerate(range(0, len(exec_lns), cap)):
            chunk = exec_lns[pos : pos + cap]
            s_ln, e_ln = chunk[0], chunk[-1]
            blocks.append(
                {
                    "block_id": f"B{b_idx}",
                    "start_line": s_ln,
                    "end_line": e_ln,
                    "line_numbers": list(range(s_ln, e_ln + 1)),
                    "ast_kind": "syntax_fallback_chunk",
                    "summary_tag": f"lines_{s_ln}_{e_ln}",
                    "source_lines": src_lines[s_ln - 1 : e_ln],
                }
            )
        return blocks

    target_fn = _locate_target_callable_ast(
        tree,
        effective_fn_name,
        fallback_fn_name=fallback_fn_name,
        owner_class=owner_class,
    )
    if target_fn is None or not target_fn.body:
        return []

    body_stmts = list(target_fn.body)
    # Exclude leading docstring expression from executable body statements
    if (
        isinstance(body_stmts[0], ast.Expr)
        and isinstance(body_stmts[0].value, ast.Constant)
        and isinstance(body_stmts[0].value.value, str)
    ):
        body_stmts = body_stmts[1:]

    if not body_stmts:
        return []

    compound_types = _BRANCH_NODES + (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    blocks_out: List[Dict[str, Any]] = []
    simple_acc: List[ast.stmt] = []

    def _stmt_span(st: ast.stmt) -> Tuple[int, int]:
        s = int(st.lineno)
        decs = getattr(st, "decorator_list", None) or []
        if decs:
            s = min(s, *(int(d.lineno) for d in decs))
        e = int(getattr(st, "end_lineno", None) or s)
        return s, max(s, e)

    def _emit_block(start_ln: int, end_ln: int, ast_kind: str, tag: str) -> None:
        b_id = f"B{len(blocks_out)}"
        blocks_out.append(
            {
                "block_id": b_id,
                "start_line": start_ln,
                "end_line": end_ln,
                "line_numbers": list(range(start_ln, end_ln + 1)),
                "ast_kind": ast_kind,
                "summary_tag": tag,
                "source_lines": src_lines[start_ln - 1 : end_ln],
            }
        )

    def _flush_simple() -> None:
        nonlocal simple_acc
        if not simple_acc:
            return
        s_ln, _ = _stmt_span(simple_acc[0])
        _, e_ln = _stmt_span(simple_acc[-1])
        kind = type(simple_acc[0]).__name__ if len(simple_acc) == 1 else "SimpleBlock"
        tag = f"simple_L{s_ln}_{e_ln}"
        _emit_block(s_ln, e_ln, kind, tag)
        simple_acc = []

    def _partition_compound(st: ast.stmt) -> None:
        s_ln, e_ln = _stmt_span(st)
        span_len = e_ln - s_ln + 1
        if span_len <= 2 * cap:
            _emit_block(s_ln, e_ln, type(st).__name__, f"{type(st).__name__.lower()}_L{s_ln}_{e_ln}")
            return
        # Split oversized compound statement into header + body sub-blocks covering 100% of its span
        sub_stmts: List[ast.stmt] = []
        for attr in ("body", "orelse", "finalbody"):
            sub = getattr(st, attr, None)
            if isinstance(sub, list):
                sub_stmts.extend(sub)
        for h in getattr(st, "handlers", []) or []:
            if getattr(h, "body", None):
                sub_stmts.extend(h.body)
        for c in getattr(st, "cases", []) or []:
            if getattr(c, "body", None):
                sub_stmts.extend(c.body)
        if not sub_stmts:
            _emit_block(s_ln, e_ln, type(st).__name__, f"{type(st).__name__.lower()}_L{s_ln}_{e_ln}")
            return
        sub_stmts.sort(key=lambda x: int(x.lineno))
        first_sub_s, _ = _stmt_span(sub_stmts[0])
        if first_sub_s > s_ln:
            _emit_block(s_ln, first_sub_s - 1, f"{type(st).__name__}Header", f"{type(st).__name__.lower()}_hdr_L{s_ln}")
        cur_start, cur_end = _stmt_span(sub_stmts[0])
        for nxt in sub_stmts[1:]:
            ns, ne = _stmt_span(nxt)
            if (ne - cur_start + 1) <= 2 * cap:
                cur_end = max(cur_end, ne)
            else:
                _emit_block(cur_start, cur_end, f"{type(st).__name__}Branch", f"branch_L{cur_start}_{cur_end}")
                cur_start, cur_end = ns, ne
        if cur_end < e_ln:
            cur_end = e_ln
        _emit_block(cur_start, cur_end, f"{type(st).__name__}Branch", f"branch_L{cur_start}_{cur_end}")

    for stmt in body_stmts:
        if isinstance(stmt, compound_types):
            _flush_simple()
            _partition_compound(stmt)
        else:
            st_s, st_e = _stmt_span(stmt)
            if simple_acc:
                acc_s, _ = _stmt_span(simple_acc[0])
                if (st_e - acc_s + 1) > cap:
                    _flush_simple()
            simple_acc.append(stmt)
    _flush_simple()

    # Guarantee 100% line coverage of every non-blank non-comment executable body line
    covered: Set[int] = set()
    for blk in blocks_out:
        covered.update(blk["line_numbers"])
    body_start_ln, _ = _stmt_span(body_stmts[0])
    _, body_end_ln = _stmt_span(body_stmts[-1])
    uncovered = [
        ln
        for ln in range(body_start_ln, body_end_ln + 1)
        if ln not in covered
        and 1 <= ln <= len(src_lines)
        and src_lines[ln - 1].strip()
        and not src_lines[ln - 1].lstrip().startswith("#")
    ]
    if uncovered:
        for ln in uncovered:
            _emit_block(ln, ln, "ResidualLine", f"line_L{ln}")
        blocks_out.sort(key=lambda b: (b["start_line"], b["end_line"]))
        for idx, blk in enumerate(blocks_out):
            blk["block_id"] = f"B{idx}"

    return blocks_out


# ---------------------------------------------------------------------------
# Turn-10 Bug #2 Fix #1: Missing-Symbol Short-Circuit Detector
# ---------------------------------------------------------------------------


_NAME_ERROR_RE = re.compile(r"NameError:\s*name\s+['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]\s+is not defined")
_IMPORT_ERR_RE = re.compile(r"ImportError:\s*cannot import name\s+['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]")
_MOD_NOT_FOUND_RE = re.compile(r"ModuleNotFoundError:\s*No module named\s+['\"]([A-Za-z_][A-Za-z0-9_.]*)['\"]")


def detect_missing_symbol_short_circuit(
    code_str: str,
    *,
    failure_report: str = "",
    target_fn_name: str = "",
    known_symbols: Optional[Set[str]] = None,
    stdlib_import_map: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, Any]]:
    """Fast-path Turn-10 detector resolving simple missing-symbol or missing-import errors in 0 GPU calls."""
    src = str(code_str or "")
    report = str(failure_report or "")
    if not src.strip() or not report.strip():
        return None
    # Never mask logic or assertion mismatches
    if "AssertionError" in report and not _NAME_ERROR_RE.search(report) and not _IMPORT_ERR_RE.search(report):
        return None

    try:
        ast.parse(src)
    except SyntaxError:
        return None

    import_map = dict(_DEFAULT_STDLIB_IMPORT_MAP)
    if stdlib_import_map:
        import_map.update(stdlib_import_map)
    known = set(known_symbols or ())

    tb_symbols: List[str] = []
    for pat in (_NAME_ERROR_RE, _IMPORT_ERR_RE, _MOD_NOT_FOUND_RE):
        for m in pat.finditer(report):
            sym = m.group(1).split(".")[0].strip()
            if sym and sym not in tb_symbols:
                tb_symbols.append(sym)
    if not tb_symbols:
        return None

    unbound = _collect_unbound_names(src, extra_known_globals=known)
    # Candidate missing symbols are those reported in traceback and unbound (or missing stdlib import)
    candidates = [s for s in tb_symbols if s in unbound or s in import_map]
    if not candidates:
        return None

    # If AssertionError is also present alongside something non-trivial, bail out unless all missing are stdlib imports
    if "AssertionError" in report and not all(s in import_map for s in candidates):
        return None

    imports_to_add: List[str] = []
    renames: Dict[str, str] = {}
    resolved_syms: List[str] = []

    for sym in candidates:
        if sym in import_map:
            imp_line = import_map[sym]
            if imp_line not in src and imp_line not in imports_to_add:
                imports_to_add.append(imp_line)
            resolved_syms.append(sym)
            continue
        if known:
            scored: List[Tuple[float, str]] = []
            for ks in sorted(known):
                if ks == sym:
                    continue
                if ks.lower() == sym.lower():
                    ratio = 0.99
                else:
                    ratio = difflib.SequenceMatcher(None, sym.lower(), ks.lower()).ratio()
                if ratio >= 0.80:
                    scored.append((ratio, ks))
            scored.sort(key=lambda t: (-t[0], t[1]))
            if len(scored) == 1 or (len(scored) >= 2 and scored[0][0] - scored[1][0] >= 0.08):
                renames[sym] = scored[0][1]
                resolved_syms.append(sym)
                continue
        return None  # Ambiguous or non-trivial missing symbol -> escalate to 3D Repair Report

    if not imports_to_add and not renames:
        return None

    patched = src
    if renames:
        try:
            tree = ast.parse(patched)

            class _Renamer(ast.NodeTransformer):
                def visit_Name(self, node: ast.Name) -> ast.AST:
                    if node.id in renames:
                        return ast.copy_location(ast.Name(id=renames[node.id], ctx=node.ctx), node)
                    return node

            patched = ast.unparse(_Renamer().visit(tree)) + ("\n" if src.endswith("\n") else "")
        except Exception:
            return None

    if imports_to_add:
        lines = patched.splitlines()
        insert_at = 0
        try:
            t_cur = ast.parse(patched)
            if (
                t_cur.body
                and isinstance(t_cur.body[0], ast.Expr)
                and isinstance(t_cur.body[0].value, ast.Constant)
                and isinstance(t_cur.body[0].value.value, str)
            ):
                insert_at = int(getattr(t_cur.body[0], "end_lineno", t_cur.body[0].lineno))
        except SyntaxError:
            pass
        new_lines = lines[:insert_at] + imports_to_add + lines[insert_at:]
        patched = "\n".join(new_lines) + ("\n" if src.endswith("\n") or not patched.endswith("\n") else "")

    try:
        ast.parse(patched)
    except SyntaxError:
        return None

    post_unbound = _collect_unbound_names(patched, extra_known_globals=known)
    for sym in candidates:
        if sym in post_unbound:
            return None
    if target_fn_name and target_fn_name not in _extract_defined_names(patched):
        # Allow method inside class if already defined
        pass

    return {
        "reason": "missing_stdlib_import" if imports_to_add and not renames else "missing_or_misnamed_symbol",
        "missing_symbols": resolved_syms,
        "renames": renames,
        "added_imports": imports_to_add,
        "patched_code": patched,
        "repair_note": (
            f"Short-circuit resolved missing symbols {resolved_syms}"
            + (f" via imports {imports_to_add}" if imports_to_add else "")
            + (f" via renames {renames}" if renames else "")
        ),
    }


# ---------------------------------------------------------------------------
# Backend Resilience Helpers
# ---------------------------------------------------------------------------


def _retry_transient_backend_call(fn: Callable[[], Any], max_retries: int = 3) -> Any:
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except urllib.error.HTTPError as exc:
            if getattr(exc, "code", None) not in _TRANSIENT_HTTP_CODES or attempt >= max_retries:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt >= max_retries:
                raise
        time.sleep(2.0 * (2 ** attempt))


def _call_encode_batch(
    backend: Any,
    items: List[Dict[str, Any]],
    max_chunk_items: int = 12,
) -> List[Any]:
    if not items:
        return []
    if backend is None or not callable(getattr(backend, "encode_batch", None)):
        return [{"latent_id": f"lat_enc_{i}", "text": ""} for i in range(len(items))]
    chunk = max(1, int(max_chunk_items))

    def _encode_one(sub_items: List[Dict[str, Any]]) -> List[Any]:
        try:
            return list(_retry_transient_backend_call(lambda: backend.encode_batch(sub_items, max_vecs=0)))
        except TypeError:
            return list(_retry_transient_backend_call(lambda: backend.encode_batch(sub_items)))

    if len(items) <= chunk:
        return _encode_one(items)
    out: List[Any] = []
    for idx in range(0, len(items), chunk):
        out.extend(_encode_one(items[idx : idx + chunk]))
    return out


def _is_splittable_gateway_error(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return getattr(exc, "code", None) in _TRANSIENT_HTTP_CODES
    if isinstance(exc, (urllib.error.URLError, TimeoutError)):
        return True
    msg = str(exc or "").lower()
    return any(tok in msg for tok in (" 524", "524:", "504", "502", "timed out", "timeout"))


def _call_mix_batch(backend: Any, ops: List[Dict[str, Any]], max_chunk_ops: int = 2) -> List[Any]:
    if not ops:
        return []
    if backend is None or not callable(getattr(backend, "mix_batch", None)):
        return [{"latent_id": f"lat_mix_{i}", "text": ""} for i in range(len(ops))]
    chunk = max(1, int(max_chunk_ops))

    def _run_chunk(sub_ops: List[Dict[str, Any]]) -> List[Any]:
        if len(sub_ops) <= 1:
            return list(_retry_transient_backend_call(lambda: backend.mix_batch(sub_ops)))
        try:
            return list(backend.mix_batch(sub_ops))
        except Exception as exc:
            if not _is_splittable_gateway_error(exc):
                raise
            mid = len(sub_ops) // 2
            return _run_chunk(sub_ops[:mid]) + _run_chunk(sub_ops[mid:])

    if len(ops) <= chunk:
        return _run_chunk(ops)
    out: List[Any] = []
    for idx in range(0, len(ops), chunk):
        out.extend(_run_chunk(ops[idx : idx + chunk]))
    return out


def _call_generate(
    backend: Any,
    *,
    system: str,
    latent_ids: List[str],
    prompt: str,
    max_tokens: int = 1024,
    latent_gains: Optional[Dict[str, float]] = None,
    ast_grammar_mode: bool = True,
    required_symbols: Optional[Sequence[str]] = None,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    if backend is None or not callable(getattr(backend, "generate", None)):
        return {"text": ""}
    sig = inspect.signature(backend.generate)
    kwargs: Dict[str, Any] = {
        "system": system,
        "latent_ids": list(latent_ids),
        "prompt": prompt,
        "max_tokens": int(max_tokens),
    }
    params = sig.parameters
    accepts_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if "latent_gains" in params or accepts_kw:
        kwargs["latent_gains"] = dict(latent_gains or {})
    if "ast_grammar_mode" in params or accepts_kw:
        kwargs["ast_grammar_mode"] = bool(ast_grammar_mode)
    if ("required_symbols" in params or accepts_kw) and required_symbols is not None:
        kwargs["required_symbols"] = list(required_symbols)
    if "temperature" in params or accepts_kw:
        kwargs["temperature"] = float(temperature)
    raw = _retry_transient_backend_call(lambda: backend.generate(**kwargs))
    return dict(raw) if isinstance(raw, dict) else {"text": str(raw or "")}


# ---------------------------------------------------------------------------
# AST Compound-Density & Deterministic Unpacking Helpers
# ---------------------------------------------------------------------------


_MECHANICAL_ARTIFACT_RE = re.compile(r"\b(?:_step_\d+|_cond_\d+|_wcond_\d+)\b")


def _statement_compound_density(stmt: ast.stmt) -> int:
    """Measure expression complexity inside one statement (nested calls, comprehensions, ternaries, booleans)."""
    call_count = 0
    comp_count = 0
    ternary_count = 0
    for node in ast.walk(stmt):
        if isinstance(node, ast.Call):
            call_count += 1
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            comp_count += 1 + max(0, len(node.generators) - 1) + sum(len(g.ifs) for g in node.generators)
        elif isinstance(node, ast.IfExp):
            ternary_count += 1
    return call_count + 2 * comp_count + 2 * ternary_count


def _semantic_var_for_expr(expr: ast.AST, used_names: Set[str]) -> str:
    """Derive a readable semantic variable name from an AST call/comprehension expression."""
    base = "computed_value"
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Name):
            base = f"{expr.func.id}_result"
        elif isinstance(expr.func, ast.Attribute):
            base = f"{expr.func.attr}_result"
    elif isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        base = "filtered_items"
    elif isinstance(expr, ast.DictComp):
        base = "mapped_items"
    elif isinstance(expr, ast.IfExp):
        base = "selected_value"
    base = re.sub(r"[^A-Za-z0-9_]+", "_", base).strip("_") or "computed_value"
    if base.startswith(("_step_", "_cond_", "_wcond_")):
        base = f"item{base}"
    cand = base
    idx = 2
    while cand in used_names or cand in _BUILTIN_NAMES:
        cand = f"{base}_{idx}"
        idx += 1
    used_names.add(cand)
    return cand


def _unpack_dense_statements_deterministically(
    code_str: str,
    target_fn_name: str,
    dense_linenos: Set[int],
) -> Tuple[str, List[int]]:
    """Deterministically unpack dense nested call/ternary expressions into semantically named local lines."""
    if not dense_linenos:
        return code_str, []
    try:
        tree = ast.parse(code_str)
    except SyntaxError:
        return code_str, []

    used_names = set(_extract_defined_scope_vars(code_str))
    target_fn = _locate_target_callable_ast(tree, target_fn_name)
    if target_fn is None:
        return code_str, []

    modified_lines: List[int] = []

    def _rewrite_stmt_list(stmts: List[ast.stmt]) -> List[ast.stmt]:
        out: List[ast.stmt] = []
        for st in stmts:
            for attr in ("body", "orelse", "finalbody"):
                sub = getattr(st, attr, None)
                if isinstance(sub, list) and sub:
                    setattr(st, attr, _rewrite_stmt_list(sub))
            for h in getattr(st, "handlers", []) or []:
                if getattr(h, "body", None):
                    h.body = _rewrite_stmt_list(h.body)

            ln = int(getattr(st, "lineno", 0))
            if ln in dense_linenos and isinstance(st, (ast.Return, ast.Assign, ast.AnnAssign)):
                val_expr = st.value
                if isinstance(val_expr, ast.Call) and val_expr.args:
                    new_args: List[ast.expr] = []
                    extracted_any = False
                    for arg in val_expr.args:
                        if isinstance(arg, (ast.Call, ast.IfExp, ast.ListComp, ast.SetComp, ast.DictComp)):
                            var_nm = _semantic_var_for_expr(arg, used_names)
                            out.append(
                                ast.Assign(
                                    targets=[ast.Name(id=var_nm, ctx=ast.Store())],
                                    value=arg,
                                )
                            )
                            new_args.append(ast.Name(id=var_nm, ctx=ast.Load()))
                            extracted_any = True
                        else:
                            new_args.append(arg)
                    if extracted_any:
                        val_expr.args = new_args
                        modified_lines.append(ln)
                elif isinstance(val_expr, ast.IfExp):
                    var_nm = _semantic_var_for_expr(val_expr, used_names)
                    out.append(
                        ast.If(
                            test=val_expr.test,
                            body=[ast.Assign(targets=[ast.Name(id=var_nm, ctx=ast.Store())], value=val_expr.body)],
                            orelse=[ast.Assign(targets=[ast.Name(id=var_nm, ctx=ast.Store())], value=val_expr.orelse)],
                        )
                    )
                    st.value = ast.Name(id=var_nm, ctx=ast.Load())
                    modified_lines.append(ln)
            out.append(st)
        return out

    target_fn.body = _rewrite_stmt_list(list(target_fn.body))
    if not modified_lines:
        return code_str, []
    ast.fix_missing_locations(tree)
    rewritten = ast.unparse(tree) + ("\n" if code_str.endswith("\n") else "")
    return rewritten, sorted(set(modified_lines))


# ---------------------------------------------------------------------------
# Primary M3B Engine Class
# ---------------------------------------------------------------------------


class M3BTodoDepthPyramid:
    """Symmetry-matched M3B Code Builder, On-Escalation Simplifier & AST-Block 3D Repair Engine."""

    def __init__(
        self,
        *,
        code_generator_hook: Optional[Callable[..., str]] = None,
        line_delta_hook: Optional[Callable[..., str]] = None,
        section_size: int = 480,
        recurrent_steps: int = 3,
        distractor_sim_threshold: float = 0.12,
        compound_density_threshold: int = 3,
        certainty_scorer: Optional[Callable[..., Tuple[str, MultiAxisInputCertainty]]] = None,
    ) -> None:
        self.code_generator_hook = code_generator_hook
        self.line_delta_hook = line_delta_hook
        self.section_size = max(160, int(section_size))
        self.recurrent_steps = max(1, int(recurrent_steps))
        self.distractor_sim_threshold = float(distractor_sim_threshold)
        self.compound_density_threshold = max(2, int(compound_density_threshold))
        self.certainty_scorer = certainty_scorer or infer_and_annotate_context_item
        self._last_section_certainties: List[MultiAxisInputCertainty] = []

    @staticmethod
    def _is_exception_node_spec(node: Any) -> Tuple[bool, str]:
        node_name = str(getattr(node, "name", "") or "")
        node_kind = str(getattr(node, "kind", "") or getattr(node, "designation", "function")).strip().lower()
        node_sig = str(getattr(node, "signature", "") or getattr(node, "contract_signature", "")).strip()
        node_sum = str(getattr(node, "summary", "") or getattr(node, "definition", "")).strip()

        exc_base = "ValueError"
        m_base = (
            re.search(rf"^\s*class\s+{re.escape(node_name)}\s*\(\s*([A-Za-z_][A-Za-z0-9_.]*)", node_sig)
            if node_name
            else None
        )
        if m_base is None:
            m_base = re.search(r"^\s*class\s+[A-Za-z_][A-Za-z0-9_]*\s*\(\s*([A-Za-z_][A-Za-z0-9_.]*)", node_sig)
        if m_base is not None:
            exc_base = m_base.group(1)

        sig_declares_exc = bool(
            m_base is not None
            and (
                exc_base.endswith(("Error", "Exception"))
                or exc_base in ("Exception", "BaseException")
                or "valueerror" in node_sig.lower()
            )
        )
        is_exc = (
            node_kind == "exception"
            or sig_declares_exc
            or "valueerror" in node_sig.lower()
            or "exception subclass" in node_sum.lower()
            or "issubclass" in node_sum.lower()
        )
        return is_exc, exc_base

    @staticmethod
    def _format_co_node_contract_entry(cid: str, contract: Any, default_consumer: str = "") -> str:
        if not isinstance(contract, dict):
            return f"- {cid}: {contract}"
        relation = str(contract.get("relation") or contract.get("contract_type") or contract.get("kind") or "").strip()
        raises_exc = contract.get("raises_exception")
        producer = str(contract.get("producer_name") or contract.get("producer_id") or cid).strip()
        consumer = str(contract.get("consumer_name") or contract.get("consumer_id") or default_consumer).strip()
        port = str(contract.get("port") or "").strip()
        aligned_type = str(contract.get("aligned_type") or "").strip()
        shared_rule = str(
            contract.get("shared_format_rule") or contract.get("format_rule") or contract.get("rule") or ""
        ).strip()
        exc_type = str(
            contract.get("exception_type")
            or contract.get("exception")
            or (raises_exc if isinstance(raises_exc, str) else "")
        ).strip()
        condition = str(
            contract.get("condition") or contract.get("when") or contract.get("description") or contract.get("summary") or ""
        ).strip()
        is_raises = bool(
            raises_exc
            or relation.lower() == "raises_exception"
            or "raises_exception" in contract
            or ("exception" in relation.lower())
        )

        parts: List[str] = []
        if is_raises:
            label = "[raises_exception]"
            if exc_type:
                parts.append(f"exception={exc_type}")
            if port:
                parts.append(f"port={port}")
            if aligned_type:
                parts.append(f"aligned_type={aligned_type}")
            if condition:
                parts.append(f"condition={condition}")
            if shared_rule:
                parts.append(f"rule={shared_rule}")
        else:
            label = "[producer->consumer]"
            if port:
                parts.append(f"port={port}")
            if aligned_type:
                parts.append(f"aligned_type={aligned_type}")
            if shared_rule:
                parts.append(f"shared_format_rule={shared_rule}")
            if condition:
                parts.append(f"description={condition}")
            if relation:
                parts.append(f"relation={relation}")

        known_keys = {
            "relation", "contract_type", "kind", "raises_exception",
            "producer_name", "producer_id", "consumer_name", "consumer_id",
            "port", "aligned_type", "shared_format_rule", "format_rule", "rule",
            "exception_type", "exception", "condition", "when", "description", "summary",
        }
        for k in sorted(contract.keys()):
            if k not in known_keys and contract[k] not in (None, "", [], {}):
                parts.append(f"{k}={contract[k]}")
        target = f"{producer} -> {consumer}" if consumer else producer
        detail = "; ".join(parts) if parts else json.dumps(contract, sort_keys=True, default=str)
        return f"- {label} {cid} ({target}): {detail}"

    @staticmethod
    def _format_io_specs(items: Any) -> List[str]:
        if not isinstance(items, (list, tuple)):
            return []
        out: List[str] = []
        for item in items:
            if isinstance(item, dict):
                nm = str(item.get("name") or item.get("arg") or item.get("param") or item.get("field") or "value").strip()
                tp = str(item.get("type") or item.get("annotation") or item.get("kind") or "Any").strip()
                desc = str(item.get("description") or item.get("desc") or item.get("summary") or "").strip()
                out.append(f"- {nm} ({tp})" + (f": {desc}" if desc else ""))
            elif str(item).strip():
                out.append(f"- {str(item).strip()}")
        return out

    @staticmethod
    def _extract_ast_sig_and_doc(code_str: str, target_leaf: str) -> Tuple[str, str]:
        if not str(code_str or "").strip():
            return "", ""
        try:
            tree = ast.parse(code_str)
        except SyntaxError:
            return "", ""
        lines = code_str.splitlines()
        chosen: Optional[ast.AST] = None
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if stmt.name == target_leaf:
                    chosen = stmt
                    break
                if chosen is None:
                    chosen = stmt
        if chosen is None:
            return "", ""
        sig_line = ""
        if isinstance(chosen, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start_ln = int(chosen.lineno)
            end_ln = int(chosen.body[0].lineno) - 1 if chosen.body else start_ln
            hdr_lines = [ln.strip() for ln in lines[start_ln - 1 : max(start_ln, end_ln)] if ln.strip()]
            sig_line = " ".join(hdr_lines)
        elif isinstance(chosen, ast.ClassDef):
            sig_line = lines[int(chosen.lineno) - 1].strip() if 1 <= int(chosen.lineno) <= len(lines) else f"class {chosen.name}:"
        doc = ast.get_docstring(chosen) or ""
        one_line_doc = doc.strip().splitlines()[0].strip() if doc.strip() else ""
        return sig_line, one_line_doc

    @staticmethod
    def _format_ratified_plan_meta(meta: Any) -> str:
        if not isinstance(meta, dict):
            return ""
        has_ratified = bool(
            meta.get("ratified_from_m3b")
            or meta.get("init_signature")
            or meta.get("self_fields")
            or meta.get("return_shape")
        )
        if not has_ratified:
            return ""
        parts: List[str] = []
        if meta.get("oop_owner_class"):
            parts.append(f"class={meta['oop_owner_class']}")
        elif meta.get("calling_form"):
            parts.append(f"form={meta['calling_form']}")
        if meta.get("init_signature"):
            parts.append(f"init={meta['init_signature']}")
        if meta.get("self_fields"):
            parts.append(f"self_fields=({', '.join(str(x) for x in meta['self_fields'])})")
        if meta.get("return_shape"):
            parts.append(f"returns={meta['return_shape']}")
        return f"[ratified: {', '.join(parts)}]" if parts else ""

    @classmethod
    def _harvest_dependency_line(
        cls,
        dep_ref: str,
        *,
        ontology_nodes: Any = None,
        synthesized_code: Optional[Dict[str, str]] = None,
        bridge: Any = None,
        stub_map: Optional[Dict[str, str]] = None,
    ) -> str:
        dep_s = str(dep_ref or "").strip()
        dep_leaf = dep_s.split(".")[-1].strip()
        sig_found = ""
        doc_found = ""
        ratified_meta: Dict[str, Any] = {}

        if isinstance(synthesized_code, dict):
            code_hit = synthesized_code.get(dep_s) or synthesized_code.get(dep_leaf)
            if not code_hit:
                for k, v in synthesized_code.items():
                    if str(k).split(".")[-1] == dep_leaf and str(v or "").strip():
                        code_hit = v
                        break
            if code_hit:
                sig_found, doc_found = cls._extract_ast_sig_and_doc(str(code_hit), dep_leaf)

        ont_node: Any = None
        if isinstance(ontology_nodes, dict):
            ont_node = ontology_nodes.get(dep_s) or ontology_nodes.get(dep_leaf)
            if ont_node is None:
                for k, v in ontology_nodes.items():
                    if str(k).split(".")[-1] == dep_leaf or getattr(v, "name", None) == dep_leaf:
                        ont_node = v
                        break
        elif isinstance(ontology_nodes, (list, tuple)):
            for v in ontology_nodes:
                vid = v.get("node_id") if isinstance(v, dict) else getattr(v, "node_id", None)
                vnm = v.get("name") if isinstance(v, dict) else getattr(v, "name", None)
                if vid == dep_s or vnm == dep_s or vnm == dep_leaf:
                    ont_node = v
                    break
        if ont_node is not None:
            o_sig = (
                ont_node.get("signature") or ont_node.get("contract_signature")
                if isinstance(ont_node, dict)
                else (getattr(ont_node, "signature", "") or getattr(ont_node, "contract_signature", ""))
            )
            o_sum = (
                ont_node.get("description") or ont_node.get("summary") or ont_node.get("definition")
                if isinstance(ont_node, dict)
                else (getattr(ont_node, "summary", "") or getattr(ont_node, "definition", ""))
            )
            if not sig_found and o_sig:
                sig_found = str(o_sig).strip()
            if not doc_found and o_sum:
                doc_found = str(o_sum).strip().splitlines()[0].strip()
            o_meta = ont_node.get("metadata") if isinstance(ont_node, dict) else getattr(ont_node, "metadata", None)
            if isinstance(o_meta, dict):
                ratified_meta = dict(o_meta)
            elif isinstance(ont_node, dict):
                ratified_meta = dict(ont_node)

        if not cls._format_ratified_plan_meta(ratified_meta) and bridge is not None and callable(getattr(bridge, "dereference_rcg_refs", None)):
            cand_ids = [dep_s, dep_leaf]
            if ont_node is not None:
                onid = ont_node.get("node_id") if isinstance(ont_node, dict) else getattr(ont_node, "node_id", None)
                if onid:
                    cand_ids.insert(0, str(onid))
            plan_uris = [
                f"@rcg/plan/{re.sub(r'[^A-Za-z0-9_.-]+', '_', str(cid).strip()).strip('_.') or 'node'}"
                for cid in dict.fromkeys(cand_ids)
                if str(cid).strip()
            ]
            if plan_uris:
                try:
                    deref_plans = bridge.dereference_rcg_refs(plan_uris) or {}
                    for p_uri in plan_uris:
                        p_entry = deref_plans.get(p_uri)
                        if isinstance(p_entry, dict):
                            p_meta = p_entry.get("metadata") if isinstance(p_entry.get("metadata"), dict) else p_entry
                            if cls._format_ratified_plan_meta(p_meta):
                                ratified_meta = dict(p_meta)
                                if not sig_found and p_entry.get("signature"):
                                    sig_found = str(p_entry["signature"]).strip()
                                break
                except Exception:
                    pass

        circuit = getattr(bridge, "circuit", None) if bridge is not None else None
        if circuit is not None and (not sig_found or not doc_found or not cls._format_ratified_plan_meta(ratified_meta)):
            headers = getattr(circuit, "headers", None)
            if isinstance(headers, dict):
                for cid in dict.fromkeys([dep_s, f"node::{dep_s}", dep_leaf, f"node::{dep_leaf}"]):
                    hdr = headers.get(cid)
                    if hdr is None:
                        continue
                    meta = dict(getattr(hdr, "metadata", {}) or {})
                    if not cls._format_ratified_plan_meta(ratified_meta) and cls._format_ratified_plan_meta(meta):
                        ratified_meta = meta
                    c_sig = str(meta.get("signature") or meta.get("contract_signature") or "").strip()
                    c_sum = str(meta.get("description") or meta.get("summary") or meta.get("definition") or getattr(hdr, "anchor_summary", "") or "").strip()
                    if not c_sig and isinstance(meta.get("callable_profiles"), list) and meta["callable_profiles"]:
                        prof0 = meta["callable_profiles"][0]
                        if isinstance(prof0, dict):
                            c_sig = str(prof0.get("signature") or prof0.get("contract_signature") or "").strip()
                            c_sum = c_sum or str(prof0.get("description") or prof0.get("summary") or "").strip()
                    if not sig_found and c_sig:
                        sig_found = c_sig
                    if not doc_found and c_sum:
                        doc_found = c_sum.splitlines()[0].strip()
            if not sig_found:
                rc_map = getattr(circuit, "received_context", None) or {}
                if isinstance(rc_map, dict):
                    for rc in rc_map.values():
                        if not isinstance(rc, dict):
                            continue
                        for prof in rc.get("inherited_callable_profiles", []) or []:
                            if isinstance(prof, dict) and str(prof.get("name") or prof.get("symbol") or "") == dep_leaf:
                                sig_found = str(prof.get("signature") or prof.get("contract_signature") or "").strip()
                                if not doc_found and (prof.get("description") or prof.get("summary")):
                                    doc_found = str(prof.get("description") or prof.get("summary")).strip().splitlines()[0].strip()
                                break
                        if sig_found:
                            break

        if not sig_found and stub_map:
            sig_found = str(stub_map.get(dep_leaf) or stub_map.get(dep_s) or "").strip()

        ratified_suffix = cls._format_ratified_plan_meta(ratified_meta)
        if sig_found and doc_found:
            base = f"- {dep_s}: {sig_found} — {doc_found}"
        elif sig_found:
            base = f"- {dep_s}: {sig_found}"
        elif doc_found:
            base = f"- {dep_s}: {doc_found}"
        else:
            base = f"- {dep_s}"
        return f"{base} {ratified_suffix}" if ratified_suffix else base

    @classmethod
    def _build_node_contract_alignment_block(
        cls,
        node: Any,
        *,
        node_sig: str,
        node_kind: str,
        bridge: Any = None,
        ontology_nodes: Any = None,
        synthesized_code: Optional[Dict[str, str]] = None,
        direct_sub_nodes: Sequence[Any] = (),
        one_hop_stubs: Sequence[str] = (),
    ) -> str:
        """Build plain-English function interface & related contracts block (zero banned jargon)."""
        node_name = str(getattr(node, "name", "") or "")
        node_ratified = cls._format_ratified_plan_meta(getattr(node, "metadata", None))
        sig_suffix = f" {node_ratified}" if node_ratified else ""
        lines: List[str] = [
            "FUNCTION INTERFACE & RELATED CONTRACTS:",
            f"signature: {node_sig} (kind={node_kind}){sig_suffix}",
        ]
        in_lines = cls._format_io_specs(getattr(node, "inputs", []))
        out_lines = cls._format_io_specs(getattr(node, "outputs", []))
        lines.append("inputs:")
        lines.extend([f"  {ln}" for ln in in_lines] if in_lines else ["  (none)"])
        lines.append("outputs:")
        lines.extend([f"  {ln}" for ln in out_lines] if out_lines else ["  (none)"])

        stub_map: Dict[str, str] = {}
        for sub in list(direct_sub_nodes) + list(one_hop_stubs):
            snm, ssig = _extract_subnode_name_and_sig(sub)
            if snm and ssig:
                stub_map[snm] = ssig

        deps = list(getattr(node, "dependencies", []) or [])
        lines.append("dependencies:")
        if deps:
            for dep in deps:
                lines.append(
                    "  "
                    + cls._harvest_dependency_line(
                        str(dep),
                        ontology_nodes=ontology_nodes,
                        synthesized_code=synthesized_code,
                        bridge=bridge,
                        stub_map=stub_map,
                    )
                )
        else:
            lines.append("  (none)")

        conode_contracts = getattr(node, "co_node_contracts", {}) or {}
        lines.append("related_contracts:")
        if isinstance(conode_contracts, dict) and conode_contracts:
            for cid, contract in sorted(conode_contracts.items()):
                lines.append("  " + cls._format_co_node_contract_entry(str(cid), contract, default_consumer=node_name))
        else:
            lines.append("  (none)")

        lines.append(
            "contract_fidelity: Match the exact parameter list, return shape "
            "(flat scalar, tuple, list, dict, or object — never double-wrap values), "
            "and error types stated above."
        )
        return sanitize_planplan_text("\n".join(lines)) + "\n"

    @staticmethod
    def _apply_front_door_context(
        bridge: Any,
        prompt_text: str,
        latent_ids: List[str],
        backend: Any,
        exclude_node_ids: Sequence[str] = (),
    ) -> Tuple[str, List[str]]:
        attach_fn = getattr(bridge, "attach_core_front_door_context", None) if bridge is not None else None
        merged_ids = list(latent_ids)
        if not callable(attach_fn):
            return prompt_text, merged_ids
        try:
            res = attach_fn(
                prompt_text,
                backend=backend,
                exclude_node_ids=list(exclude_node_ids),
                source_node_id="@rcg/m3b",
            )
        except TypeError:
            try:
                res = attach_fn(prompt_text, backend=backend, exclude_node_ids=list(exclude_node_ids))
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
                    enriched_text = f"{_hdr_prefix(enriched_val)}{enriched_val.rstrip()}\n\n{prompt_text}"
                else:
                    enriched_text = enriched_val
            elif isinstance(notes_val, str) and notes_val.strip():
                enriched_text = f"{_hdr_prefix(notes_val)}{notes_val.rstrip()}\n\n{prompt_text}"
            raw_ids = res.get("latent_ids") or []
            if isinstance(raw_ids, (list, tuple)):
                extra_ids = [str(x).strip() for x in raw_ids if str(x).strip()]
        for lid in extra_ids:
            if lid not in merged_ids:
                merged_ids.append(lid)
        return enriched_text, merged_ids

    # ------------------------------------------------------------------
    # Way UP Context Slots (Reference-Only + 7-Axis Certainty + received_context)
    # ------------------------------------------------------------------

    def build_way_up_context_slots(
        self,
        envelope: RCGReferenceEnvelope,
        bridge: Any,
        *,
        extra_context_sections: Sequence[str] = (),
        direct_sub_nodes: Sequence[Any] = (),
        one_hop_conode_stubs: Sequence[str] = (),
        failure_witnesses: Sequence[str] = (),
    ) -> Tuple[str, List[str], Dict[str, float]]:
        """Validate/dereference `envelope`, assemble `Section 0`, and score 7-axis certainty context slots."""
        eff_bridge = _adapt_bridge(bridge, getattr(bridge, "circuit", None))
        verify_reg = bridge is not None and callable(getattr(bridge, "dereference_rcg_refs", None))
        assert_reference_only_envelope(envelope, bridge=eff_bridge, verify_registered=verify_reg)
        bundle = dereference_envelope_bundle(envelope, eff_bridge, verify_registered=verify_reg)

        target_rec = dict(bundle.target_record or {})
        node_id = str(target_rec.get("node_id") or envelope.target_ref)
        node_name = str(target_rec.get("name") or envelope.target_ref.rsplit("/", 1)[-1]).strip() or "node"
        node_kind = str(target_rec.get("node_kind") or target_rec.get("kind") or "function")
        node_stub = OntologyNodeSpec(
            node_id=node_id,
            addr=str(target_rec.get("addr") or "0"),
            name=node_name,
            kind=node_kind,
            level=int(target_rec.get("level") or 1),
            in_file=bool(target_rec.get("in_file", True)),
            latent_id=str(target_rec.get("kv_handle_id") or target_rec.get("latent_id") or ""),
            summary=str(target_rec.get("description") or target_rec.get("summary") or target_rec.get("rcg1_spec") or ""),
            signature=str(target_rec.get("signature") or target_rec.get("contract_signature") or ""),
            inputs=list(target_rec.get("inputs") or []),
            outputs=list(target_rec.get("outputs") or []),
            co_node_ids=list(target_rec.get("co_node_ids") or []),
            co_node_contracts=dict(target_rec.get("co_node_contracts") or {}),
            dependencies=list(target_rec.get("dependencies") or []),
            metadata=dict(target_rec.get("metadata") or {}),
        )

        # Incorporate dereferenced M1 data artifacts, spec refs, and neighborhood edges
        merged_extra = list(extra_context_sections)
        merged_witnesses = list(failure_witnesses)
        for uri, rec in (bundle.referenced_records or {}).items():
            if uri == envelope.target_ref or not isinstance(rec, dict):
                continue
            rk = str(rec.get("kind") or "").lower()
            txt = str(rec.get("rcg1_spec") or rec.get("description") or rec.get("summary") or "").strip()
            if uri.startswith("@rcg/input_analysis/data/") or rk == "data":
                wx = rec.get("worked_examples_by_symbol") or rec.get("worked_examples")
                if wx:
                    txt = f"M1Data ({uri}): {json.dumps(wx, sort_keys=True, default=str)}"
                elif txt:
                    txt = f"M1Data ({uri}): {txt}"
                if txt and txt not in merged_extra:
                    merged_extra.append(txt)
            elif rk in ("failure", "verdict", "witness"):
                if txt and txt not in merged_witnesses:
                    merged_witnesses.append(txt)
            elif txt and txt not in merged_extra:
                merged_extra.append(txt)

        for edge in bundle.neighborhood_edges or ():
            if isinstance(edge, dict):
                rel = str(edge.get("relation") or "related")
                src = str(edge.get("source") or "")
                dst = str(edge.get("target") or "")
                rule = str(edge.get("shared_format_rule") or edge.get("description") or "")
                if rule and src and dst:
                    note = f"{src} -> {dst} ({rel}): {rule}"
                    if note not in merged_extra:
                        merged_extra.append(note)

        # Ensure bundle.propagated_context is reflected in circuit.received_context
        circuit = getattr(eff_bridge, "circuit", None)
        if circuit is not None and isinstance(getattr(circuit, "received_context", None), dict):
            for uri, ctx in (bundle.propagated_context or {}).items():
                if uri not in circuit.received_context and isinstance(ctx, dict):
                    circuit.received_context[uri] = dict(ctx)

        section_0, annotated_sections = self.build_candidate_context_sections(
            node_stub,
            eff_bridge,
            extra_context_sections=merged_extra,
            direct_sub_nodes=direct_sub_nodes,
            one_hop_conode_stubs=one_hop_conode_stubs,
            failure_witnesses=merged_witnesses,
        )

        slot_gains: Dict[str, float] = dict(bundle.attention_gains or {})
        for idx, cert in enumerate(self._last_section_certainties):
            key = f"slot_{idx}"
            slot_gains[key] = float(cert.attention_gain)
            if cert.source_kind == "conode_contract" and slot_gains[key] < 1.0:
                slot_gains[key] = 1.0
        return section_0, annotated_sections, slot_gains

    def build_candidate_context_sections(
        self,
        node: Any,
        bridge: Any,
        extra_context_sections: Sequence[str] = (),
        direct_sub_nodes: Sequence[Any] = (),
        one_hop_conode_stubs: Sequence[str] = (),
        failure_witnesses: Sequence[str] = (),
    ) -> Tuple[str, List[str]]:
        """Build `Section 0` target anchor and `Sections 1..K` candidate RCG/solver slots."""
        node_name = str(getattr(node, "name", "node") or "node")
        node_id = str(getattr(node, "node_id", node_name) or node_name)
        node_kind = str(getattr(node, "kind", None) or getattr(node, "designation", "function"))
        is_exc, exc_base = self._is_exception_node_spec(node)
        default_sig = f"class {node_name}({exc_base}):" if is_exc else f"def {node_name}(...):"
        node_sig = str(getattr(node, "signature", "") or getattr(node, "contract_signature", "") or default_sig)
        node_sum = str(getattr(node, "summary", "") or getattr(node, "definition", ""))
        conode_contracts = getattr(node, "co_node_contracts", {}) or {}
        conode_ids = list(dict.fromkeys(list(getattr(node, "co_node_ids", []) or []) + list(conode_contracts.keys())))

        sec0_parts = [
            f"TARGET {node_name} ({node_kind})",
            f"signature: {node_sig}",
            f"purpose: {sanitize_planplan_text(node_sum)}",
        ]
        if conode_contracts:
            formatted_contracts = " | ".join(
                self._format_co_node_contract_entry(str(cid), c, default_consumer=node_name)
                for cid, c in sorted(conode_contracts.items())
            )
            sec0_parts.append(f"related_contracts: {formatted_contracts}")
        if not getattr(node, "in_file", True) and direct_sub_nodes:
            sub_sigs = [_extract_subnode_name_and_sig(s)[1] for s in direct_sub_nodes]
            sec0_parts.append("required_helper_calls: " + " | ".join(sub_sigs))
        section_0 = sanitize_planplan_text("\n".join(sec0_parts))

        raw_sections: List[Tuple[str, Optional[str]]] = []
        if isinstance(conode_contracts, dict):
            for cid, contract in sorted(conode_contracts.items()):
                c_line = self._format_co_node_contract_entry(str(cid), contract, default_consumer=node_name)
                raw_sections.append((sanitize_planplan_text(f"related_contract ({node_name}): {c_line}"), "conode_contract"))
        for stub in one_hop_conode_stubs:
            if str(stub).strip():
                raw_sections.append((sanitize_planplan_text(f"related_signature ({node_name}): {stub}"), "conode_contract"))
        for extra in extra_context_sections:
            if str(extra).strip():
                raw_sections.append((sanitize_planplan_text(str(extra)), "spec_axiom"))

        candidate_ids = [node_id, f"node::{node_name}", f"super::{node_name}", f"@rcg/node/{_safe_uri_slug(node_id)}"] + conode_ids
        seen_telemetry: Set[str] = set()
        circuit = getattr(bridge, "circuit", None) if bridge is not None else None
        if circuit is not None:
            headers = getattr(circuit, "headers", None)
            if isinstance(headers, dict):
                for cid in candidate_ids:
                    hdr = headers.get(cid)
                    if hdr is None:
                        continue
                    meta = dict(getattr(hdr, "metadata", {}) or {})
                    for key_lbl, tag in (
                        ("callable_profiles", "CallableProfile"),
                        ("partial_sub_nodes", "PartialSubNode"),
                        ("negative_constraints", "NegativeConstraint"),
                        ("diagnoses", "M3ADiagnosis"),
                        ("failure_witnesses", "FailureWitness"),
                    ):
                        vals = meta.get(key_lbl)
                        if isinstance(vals, list):
                            for item in vals:
                                txt = sanitize_planplan_text(f"{tag} ({node_name}): {json.dumps(item, sort_keys=True)}")
                                if txt not in seen_telemetry:
                                    seen_telemetry.add(txt)
                                    raw_sections.append((txt, "m3a_diagnosis" if tag == "M3ADiagnosis" else None))
                    if hasattr(circuit, "_load_deep_for_node"):
                        for payload in circuit._load_deep_for_node(cid):
                            p_txt = sanitize_planplan_text(f"RCGDeep ({node_name}): {json.dumps(payload, sort_keys=True)}")
                            if p_txt not in seen_telemetry:
                                seen_telemetry.add(p_txt)
                                raw_sections.append((p_txt, None))

                for hid, hdr in headers.items():
                    if not str(hid).startswith("neg::"):
                        continue
                    meta = dict(getattr(hdr, "metadata", {}) or {})
                    t_nid = str(meta.get("target_node_id") or "")
                    t_sym = str(meta.get("target_symbol") or "")
                    if t_nid in candidate_ids or t_sym == node_name or node_id in str(hid) or node_name in str(hid):
                        is_diag = str(hid).startswith("neg::diag::")
                        tag = "M3ADiagnosis" if is_diag else "NegativeConstraint"
                        txt = sanitize_planplan_text(f"{tag} ({node_name}) {hid}: {json.dumps(meta, sort_keys=True)}")
                        if txt not in seen_telemetry:
                            seen_telemetry.add(txt)
                            raw_sections.append((txt, "m3a_diagnosis" if is_diag else "negative_constraint"))

            # Harvest propagated relational context from ActiveRCGCircuit.received_context
            rc_map = getattr(circuit, "received_context", None) or {}
            if isinstance(rc_map, dict):
                seen_rc_texts: Set[str] = {t for t, _ in raw_sections}
                all_rc_keys = list(dict.fromkeys(candidate_ids + list(rc_map.keys())))
                for cid in all_rc_keys:
                    rc = rc_map.get(cid)
                    if not isinstance(rc, dict):
                        continue
                    for rc_key, tag, src_kind in (
                        ("inherited_callable_profiles", "InheritedCallableProfile", "rcg_circuit_profile"),
                        ("inherited_negatives", "InheritedNegative", "rcg_circuit_negative"),
                        ("inherited_contracts", "InheritedContract", "rcg_circuit_contract"),
                        ("inherited_partials", "InheritedPartial", "rcg_circuit_partial"),
                    ):
                        vals = rc.get(rc_key, [])
                        if isinstance(vals, (list, tuple)):
                            for item in vals:
                                payload = item if isinstance(item, str) else json.dumps(item, sort_keys=True, default=str)
                                if str(payload).strip():
                                    txt = sanitize_planplan_text(f"{tag} ({node_name}): {payload}")
                                    if txt not in seen_rc_texts:
                                        seen_rc_texts.add(txt)
                                        raw_sections.append((txt, src_kind))
                    delta = float(rc.get("tension_delta", 0.0) or 0.0)
                    if delta > 0.0:
                        src_nodes = rc.get("source_nodes", [])
                        txt = sanitize_planplan_text(
                            f"RCGCircuitTension ({node_name}): mismatch_tension_delta={delta} source_nodes={src_nodes}"
                        )
                        if txt not in seen_rc_texts:
                            seen_rc_texts.add(txt)
                            raw_sections.append((txt, "rcg_circuit_tension"))

        for fw in failure_witnesses:
            if str(fw).strip():
                txt = sanitize_planplan_text(f"FailureWitness ({node_name}): {fw}")
                if txt not in seen_telemetry:
                    seen_telemetry.add(txt)
                    raw_sections.append((txt, "lab_counterexample"))

        sections: List[str] = []
        section_certs: List[MultiAxisInputCertainty] = []
        for raw_txt, def_kind in raw_sections:
            ann_txt, cert = self.certainty_scorer(
                raw_txt,
                focal_node_id=node_id,
                circuit=circuit,
                default_source_kind=def_kind,
                active_contract_text=section_0,
            )
            sections.append(ann_txt)
            section_certs.append(cert)
        self._last_section_certainties = section_certs

        return section_0, sections

    # ------------------------------------------------------------------
    # Round-0 Way DOWN ToDo-Depth Unfolding (Clean Python, Zero _step_k)
    # ------------------------------------------------------------------

    def unfold_todo_depth_way_down(
        self,
        node: Any,
        backend: Any,
        bridge: Any,
        *,
        section_0: str,
        apex_id: str,
        section0_id: str,
        surviving_ev_ids: Sequence[str],
        latent_gains: Dict[str, float],
        direct_sub_nodes: Sequence[Any] = (),
        one_hop_stubs: Sequence[str] = (),
        extra_context_sections: Sequence[str] = (),
        amplified_sections: Sequence[str] = (),
        damped_sections: Sequence[str] = (),
        relevance_gains: Optional[Dict[str, float]] = None,
        failure_witnesses: Sequence[str] = (),
        grounding_latent_ids: Sequence[str] = (),
        extra_forbidden_symbols: Sequence[str] = (),
        ontology_nodes: Optional[Any] = None,
        synthesized_code: Optional[Dict[str, str]] = None,
        worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
        m4_lab_toolset: Optional[Any] = None,
        max_todo_depth: int = 3,
        temperature: float = 0.0,
        forbidden_unbuilt_ancestors: Sequence[str] = (),
    ) -> M3BSynthesisResult:
        """Round-0 `Way DOWN` ToDo-depth unfolding emitting clean idiomatic Python (zero `_step_k` artifacts)."""
        est_lines = int(getattr(node, "estimated_lines", 24) or 24)
        if est_lines > MAX_ISOLATED_NODE_LINES:
            raise ValueError(
                f"Refusing monolithic synthesis for {node.name} ({est_lines} > {MAX_ISOLATED_NODE_LINES} lines)"
            )

        is_exc_node, exc_base = self._is_exception_node_spec(node)
        node_sum = str(getattr(node, "summary", "") or getattr(node, "definition", ""))
        exc_doc = " ".join(sanitize_planplan_text(node_sum).split()).strip().replace('"""', '\\"\\"\\"')
        clean_exc_code = (
            f'class {node.name}({exc_base}):\n    """{exc_doc}"""\n    pass\n'
            if exc_doc
            else f"class {node.name}({exc_base}):\n    pass\n"
        )

        node_meta = getattr(node, "metadata", None) or {}
        node_meta_dict = node_meta if isinstance(node_meta, dict) else {}
        oop_role = str(node_meta_dict.get("oop_role") or "").strip()
        oop_owner_class = str(node_meta_dict.get("oop_owner_class") or "").strip()
        oop_method_name = str(node_meta_dict.get("oop_method_name") or "").strip()
        oop_component_class = str(node_meta_dict.get("oop_component_class") or "").strip()
        effective_fn_name = (oop_method_name or node.name) if (oop_role == "method" and oop_owner_class) else node.name

        node_lid = str(getattr(node, "latent_id", "") or "").strip()
        extra_grounding: List[str] = []
        if node_lid:
            extra_grounding.append(node_lid)
        for glid in list(grounding_latent_ids)[:3]:
            g_str = str(glid or "").strip()
            if g_str and g_str not in extra_grounding:
                extra_grounding.append(g_str)

        cond_ids: List[str] = []
        for cid in [apex_id] + extra_grounding + list(surviving_ev_ids):
            if cid and cid not in cond_ids:
                cond_ids.append(cid)

        forbidden_defs: Set[str] = set()
        for sub in direct_sub_nodes:
            snm, _ = _extract_subnode_name_and_sig(sub)
            if snm:
                forbidden_defs.add(snm)
        for stub in one_hop_stubs:
            snm, _ = _extract_subnode_name_and_sig(stub)
            if snm:
                forbidden_defs.add(snm)
            forbidden_defs.update(_extract_defined_names(str(stub)))
        for sym in list(extra_forbidden_symbols) + list(forbidden_unbuilt_ancestors):
            s_clean = str(sym or "").strip()
            if s_clean:
                forbidden_defs.add(s_clean)
        forbidden_defs.discard(node.name)
        forbidden_defs.discard(effective_fn_name)

        node_kind = str(getattr(node, "kind", "") or getattr(node, "designation", "function")).lower()
        node_sig = str(
            getattr(node, "signature", "")
            or getattr(node, "contract_signature", "")
            or (f"class {node.name}({exc_base}):" if is_exc_node else f"def {effective_fn_name}(...):")
        )
        if not is_exc_node and oop_role == "method" and oop_owner_class:
            node_sig = _ensure_method_signature(node_sig, effective_fn_name)

        eff_ontology_nodes = ontology_nodes if ontology_nodes is not None else node_meta_dict.get("ontology_nodes")
        eff_synthesized_code = synthesized_code if synthesized_code is not None else node_meta_dict.get("synthesized_code")
        contract_alignment_block = self._build_node_contract_alignment_block(
            node,
            node_sig=node_sig,
            node_kind=node_kind,
            bridge=bridge,
            ontology_nodes=eff_ontology_nodes,
            synthesized_code=eff_synthesized_code,
            direct_sub_nodes=direct_sub_nodes,
            one_hop_stubs=one_hop_stubs,
        )
        is_scoped_leaf_helper = (
            bool(getattr(node, "in_file", False))
            and not is_exc_node
            and oop_role != "thin_wrapper"
            and (oop_role == "method" or node_kind in ("helper", "leaf", "sub_node", "method"))
            and not direct_sub_nodes
        )

        # Positive stdlib import guidance (never priming optional typing pragma imports)
        stdlib_guidance = (
            "use concise standard Python library code and place any needed standard-library imports cleanly at the top"
        )
        if is_exc_node:
            role_guidance = (
                f"Target is an exception class. Output ONLY `class {node.name}({exc_base}):` "
                "(at most 4 lines, optional 1-line docstring plus `pass`, no `def`, and no placeholder docstrings)."
            )
        elif oop_role == "method" and oop_owner_class and is_scoped_leaf_helper:
            role_guidance = (
                f"Target `{node.name}` is a focused leaf helper method on `class {oop_owner_class}` (`def {effective_fn_name}(self, ...):`). "
                f"Implement ONLY this single helper's narrow responsibility matching `{node_sig}` and its exact return shape ({stdlib_guidance}). "
                "Do NOT re-implement related helpers or the full enclosing loop inside this helper. "
                f"Call other methods of `{oop_owner_class}` via `self.<method>(...)` only if listed in dependencies, "
                "never define extra top-level functions or classes, and never leave bare `pass` or `...` stub bodies."
            )
        elif oop_role == "method" and oop_owner_class:
            role_guidance = (
                f"Target `{node.name}` is a method of `class {oop_owner_class}` (`def {effective_fn_name}(self, ...):`). "
                f"Output ONLY `def {effective_fn_name}(self, ...):` matching `{node_sig}` ({stdlib_guidance}). "
                f"Call already-implemented methods of `{oop_owner_class}` via `self.<method>(...)` instead of re-implementing them, "
                "never define extra top-level functions or classes, and never leave bare `pass` or `...` stub bodies."
            )
        elif oop_role == "thin_wrapper" and oop_component_class:
            role_guidance = (
                f"Target `{node.name}` is a thin public wrapper over `class {oop_component_class}` (already defined above with its verified methods). "
                f"Output ONLY `def {node.name}(...):` matching `{node_sig}`: create `comp = {oop_component_class}()` and delegate cleanly "
                f"to `comp.<method>(...)` ({stdlib_guidance}; never redefine `{oop_component_class}` or its methods, and never leave bare `pass` or `...`)."
            )
        elif is_scoped_leaf_helper:
            role_guidance = (
                f"Target `{node.name}` is a focused leaf helper function. "
                f"Output ONLY `def {node.name}(...):` implementing this single helper's narrow responsibility matching `{node_sig}` and its exact return shape ({stdlib_guidance}). "
                "Do NOT re-implement related helpers or the full enclosing loop inside this helper. "
                "Implement full working logic directly (or use triple-quoted `\"\"\"ToDo: ...\"\"\"` placeholder docstrings for unfinished branches — "
                "never leave bare `pass` or `...` stub bodies, and never redefine already-verified functions)."
            )
        else:
            role_guidance = (
                f"Output ONLY the single target function `{node.name}` ({stdlib_guidance}; you may use "
                f"small private helper functions inside `{node.name}` when helpful for structuring complex logic; "
                "implement full working logic directly or use triple-quoted `\"\"\"ToDo: ...\"\"\"` placeholder docstrings for unfinished branches — "
                "never leave bare `pass` or `...` stub bodies, and never redefine already-verified helper functions or related functions)."
            )

        sorted_forbidden_anc = sorted(
            {str(a).strip() for a in (forbidden_unbuilt_ancestors or ()) if str(a).strip()}
            - {node.name, effective_fn_name}
        )
        forbidden_anc_block = (
            "Do not call or reference these functions yet because they are built in later steps: "
            + ", ".join(sorted_forbidden_anc)
            + "\n"
            if sorted_forbidden_anc
            else ""
        )
        stubs_block = (
            "Available verified helper signatures:\n" + "\n".join(str(s).strip() for s in one_hop_stubs if str(s).strip()) + "\n"
            if one_hop_stubs
            else ""
        )
        spec_ctx_items = [
            s for s in amplified_sections
            if not strip_certainty_header(s).startswith(
                ("co_node_stub", "co_node_contract", "related_signature", "related_contract", "CallableProfile", "NegativeConstraint", "M3ADiagnosis", "FailureWitness", "RCGDeep")
            )
        ]
        for ex_s in extra_context_sections:
            ex_clean = str(ex_s).strip()
            if ex_clean and not any(ex_clean[:120] in cur_s for cur_s in spec_ctx_items):
                spec_ctx_items.append(ex_clean)
        spec_ctx_block = ""
        if spec_ctx_items:
            spec_hdr = (
                "Relevant specification notes (implement ONLY the narrow part belonging to this helper; "
                "do NOT absorb rules handled by related helpers or the caller):\n"
                if is_scoped_leaf_helper
                else "Relevant specification notes:\n"
            )
            spec_ctx_block = spec_hdr + "\n".join(s[:2400] for s in spec_ctx_items[:3]) + "\n"
        witness_block = (
            "Known failing test cases to fix:\n" + "\n".join(f"- {fw}" for fw in list(failure_witnesses)[:4]) + "\n"
            if failure_witnesses
            else ""
        )

        eff_temp = float(temperature)
        if failure_witnesses and eff_temp == 0.0:
            eff_temp = 0.2

        prompt_closing = (
            f"Output ONLY the clean `class {node.name}({exc_base}):` exception definition."
            if is_exc_node
            else "Output valid, complete Python code for the target function (or use `\"\"\"ToDo: ...\"\"\"` placeholder docstrings for unfinished branches; never bare `pass`)."
        )
        step0_prompt = (
            f"Target name: {node.name}\n"
            + (f"Method name: {effective_fn_name}\nOwner class: {oop_owner_class}\n" if (oop_role == "method" and oop_owner_class) else "")
            + f"Signature: {node_sig}\n"
            f"Purpose: {node_sum}\n"
            f"{contract_alignment_block}"
            f"{forbidden_anc_block}"
            f"{stubs_block}"
            f"{spec_ctx_block}"
            f"{witness_block}"
            f"Target specification:\n{section_0}\n"
            f"{role_guidance}\n"
            f"{prompt_closing}"
        )

        if is_exc_node and self.code_generator_hook is None:
            current_code = clean_exc_code
        else:
            if self.code_generator_hook is not None:
                raw_skel = self.code_generator_hook(
                    stage="depth_1_frame",
                    node=node,
                    latent_ids=cond_ids,
                    latent_gains=latent_gains,
                    prompt=step0_prompt,
                    temperature=eff_temp,
                    amplified_sections=list(amplified_sections),
                )
            else:
                step0_gen_prompt, step0_gen_lids = self._apply_front_door_context(
                    bridge,
                    step0_prompt,
                    cond_ids,
                    backend,
                    exclude_node_ids=[node.node_id],
                )
                sys_gen0 = (
                    "You are writing clean, self-contained Python code for a single function or method. "
                    "Output ONLY valid executable Python code for the target symbol using standard Python library imports "
                    "placed cleanly at the top, without prose, explanations, or bare `pass` stubs."
                )
                gen0 = _call_generate(
                    backend,
                    system=sys_gen0,
                    latent_ids=step0_gen_lids,
                    prompt=step0_gen_prompt,
                    max_tokens=1536,
                    latent_gains=latent_gains,
                    ast_grammar_mode=True,
                    required_symbols=[effective_fn_name],
                    temperature=eff_temp,
                )
                raw_skel = str(gen0.get("text", ""))
                if not raw_skel.strip():
                    gen0_fb = _call_generate(
                        backend,
                        system=sys_gen0,
                        latent_ids=step0_gen_lids,
                        prompt=step0_gen_prompt,
                        max_tokens=1536,
                        latent_gains=latent_gains,
                        ast_grammar_mode=False,
                        required_symbols=[effective_fn_name],
                        temperature=max(0.2, eff_temp),
                    )
                    raw_skel = str(gen0_fb.get("text", ""))

            current_code, _ = sanitize_generated_code(
                raw_skel,
                effective_fn_name,
                forbidden_defs=forbidden_defs,
                oop_role=oop_role,
                oop_owner_class=oop_owner_class,
            )
            if is_exc_node:
                exc_valid = False
                try:
                    _exc_tree = ast.parse(current_code)
                    for _cls in _exc_tree.body:
                        if isinstance(_cls, ast.ClassDef) and _cls.name == node.name:
                            exc_valid = True
                            break
                except SyntaxError:
                    exc_valid = False
                if not exc_valid:
                    current_code = clean_exc_code

        if not is_exc_node and self.code_generator_hook is None and effective_fn_name not in _extract_defined_names(current_code):
            sig_header = node_sig.strip() if node_sig.strip().startswith("def ") else f"def {effective_fn_name}():"
            if not sig_header.endswith(":"):
                sig_header += ":"
            current_code = sync_todo_return_placeholders(
                f'{sig_header}\n    """ToDo: implement {effective_fn_name} completely per specification"""\n'
            )

        downward_slot_lids: List[str] = []
        mechanical_solved_slots: List[str] = []
        rounds_used = 0
        examples_list = list(worked_examples or [])

        for depth_round in range(1, max(1, int(max_todo_depth)) + 1):
            try:
                open_slots = find_open_todo_slots(current_code)
            except SyntaxError:
                open_slots = []
            if not open_slots:
                break
            rounds_used += 1
            ranked_slots = rank_todo_slots_easy_first(current_code, open_slots)
            mix_ops = [
                {
                    "role": f"m3b_down_d{depth_round}_slot{k}",
                    "instruction": unified_down_instruction("code_implementation.m3b_down", f"d{depth_round}_slot{k}"),
                    "inputs": [apex_id, section0_id] + list(surviving_ev_ids)[:2],
                    "anchor_id": apex_id,
                    "max_vecs": 0,
                    "recurrent_steps": self.recurrent_steps,
                }
                for k, _ in enumerate(ranked_slots)
            ]
            slot_handles = _call_mix_batch(backend, mix_ops)

            for slot, slot_h in zip(ranked_slots, slot_handles):
                slot_lid = _handle_id(slot_h)
                downward_slot_lids.append(slot_lid)
                slot_gains = {**latent_gains, slot_lid: 1.25}

                live_slots = find_open_todo_slots(current_code)
                live_slot = next(
                    (s for s in live_slots if s.enclosing_fn == slot.enclosing_fn and s.contract == slot.contract),
                    live_slots[0] if live_slots else None,
                )
                if live_slot is None:
                    break

                slot_snippet: Optional[str] = None
                slot_examples = list(live_slot.worked_examples or []) or (
                    examples_list if getattr(node, "in_file", False) and len(live_slots) == 1 else []
                )
                if m4_lab_toolset is not None and len(slot_examples) >= 2:
                    sig_str = getattr(node, "signature", "") or getattr(node, "contract_signature", "") or f"def {node.name}():"
                    mech_out = m4_lab_toolset.run_mechanical_solver_tool(
                        fn_name=node.name,
                        signature=sig_str,
                        worked_examples=slot_examples,
                        one_hop_context=section_0,
                    )
                    if mech_out.get("solved_full_pool") and mech_out.get("final_code"):
                        extracted = _extract_callable_body_for_slot(str(mech_out["final_code"]), node.name)
                        if extracted:
                            slot_snippet = extracted
                            mechanical_solved_slots.append(live_slot.slot_id)

                if slot_snippet is None:
                    slot_prompt = (
                        f"Target name: {node.name}\nPlaceholder slot: {live_slot.slot_id}\nNesting depth: {live_slot.depth}\n"
                        f"Signature: {node_sig}\nPurpose: {node_sum}\n"
                        f"{contract_alignment_block}{forbidden_anc_block}{stubs_block}{spec_ctx_block}{witness_block}"
                        f"Enclosing function: {live_slot.enclosing_fn}\nBranch requirement: {live_slot.contract}\n"
                        f"Current function code:\n{current_code}\n"
                    )
                    if self.code_generator_hook is not None:
                        slot_snippet = self.code_generator_hook(
                            stage="todo_slot",
                            node=node,
                            slot=live_slot,
                            latent_ids=[slot_lid] + list(surviving_ev_ids) + extra_grounding,
                            latent_gains=slot_gains,
                            prompt=slot_prompt,
                            temperature=eff_temp,
                            amplified_sections=list(amplified_sections),
                        )
                    else:
                        eff_slot_prompt, eff_slot_lids = self._apply_front_door_context(
                            bridge,
                            slot_prompt,
                            [slot_lid] + list(surviving_ev_ids) + extra_grounding,
                            backend,
                            exclude_node_ids=[node.node_id],
                        )
                        gen_slot = _call_generate(
                            backend,
                            system=(
                                "You are filling in a missing branch inside a Python function. "
                                "Output ONLY the replacement executable Python statements for that branch, without prose or explanations."
                            ),
                            latent_ids=eff_slot_lids,
                            prompt=eff_slot_prompt,
                            max_tokens=1024,
                            latent_gains=slot_gains,
                            ast_grammar_mode=True,
                            temperature=eff_temp,
                        )
                        slot_snippet = str(gen_slot.get("text", ""))

                cleaned_slot = _strip_instruction_echo_lines(_strip_code_fences(slot_snippet or ""))
                fn_leaf = live_slot.enclosing_fn.split(".")[-1]
                full_cand_accepted = False
                if fn_leaf and fn_leaf != "<module>":
                    try:
                        _st = ast.parse(cleaned_slot)
                        if any(
                            isinstance(_n, (ast.FunctionDef, ast.AsyncFunctionDef)) and _n.name == fn_leaf
                            for _n in _st.body
                        ):
                            _pruned_full, _ok = sanitize_generated_code(
                                cleaned_slot,
                                effective_fn_name,
                                forbidden_defs=forbidden_defs,
                                oop_role=oop_role,
                                oop_owner_class=oop_owner_class,
                            )
                            if (
                                _ok
                                and fn_leaf == effective_fn_name
                                and effective_fn_name in _extract_defined_names(_pruned_full)
                                and not find_open_todo_slots(_pruned_full)
                                and "placeholder_" not in _pruned_full
                                and not is_unimplemented_stub_function(_pruned_full, effective_fn_name)
                            ):
                                current_code = _pruned_full
                                full_cand_accepted = True
                            else:
                                _ext_body = _extract_callable_body_for_slot(cleaned_slot, fn_leaf)
                                if _ext_body:
                                    cleaned_slot = _ext_body
                    except SyntaxError:
                        pass
                if not full_cand_accepted:
                    spliced, _ = splice_isolated_todo_slot(current_code, live_slot, cleaned_slot)
                    if spliced is not None:
                        current_code = sync_todo_return_placeholders(spliced)

        # ---- Anti-Placeholder Crystallization Guard ----
        if (
            not is_exc_node
            and self.code_generator_hook is None
            and (
                find_open_todo_slots(current_code)
                or "placeholder_" in current_code
                or "Pending ToDo skeleton" in current_code
                or is_unimplemented_stub_function(current_code, effective_fn_name)
            )
        ):
            for cryst_temp in (max(0.2, eff_temp), 0.35):
                cryst_prompt = (
                    f"{step0_prompt}\n"
                    f"CRITICAL: Provide a complete, self-contained Python implementation of `{effective_fn_name}` "
                    "with real working logic. NEVER leave `pass`, `...`, `Pending ToDo skeleton`, `placeholder_*` names, "
                    "or unfinished `\"\"\"ToDo: ...\"\"\"` placeholder docstrings."
                )
                eff_cryst_prompt, eff_cryst_lids = self._apply_front_door_context(
                    bridge,
                    cryst_prompt,
                    cond_ids,
                    backend,
                    exclude_node_ids=[node.node_id],
                )
                gen_cryst = _call_generate(
                    backend,
                    system=(
                        f"You are writing clean, self-contained Python code for `{effective_fn_name}`. "
                        "Output ONLY valid executable Python using standard Python library imports placed at the top, "
                        "never leaving incomplete stub bodies or prose explanations."
                    ),
                    latent_ids=eff_cryst_lids,
                    prompt=eff_cryst_prompt,
                    max_tokens=1024,
                    latent_gains=latent_gains,
                    ast_grammar_mode=False,
                    required_symbols=[effective_fn_name],
                    temperature=cryst_temp,
                )
                cand_cryst, cryst_ok = sanitize_generated_code(
                    str(gen_cryst.get("text", "")),
                    effective_fn_name,
                    forbidden_defs=forbidden_defs,
                    oop_role=oop_role,
                    oop_owner_class=oop_owner_class,
                )
                if (
                    cryst_ok
                    and effective_fn_name in _extract_defined_names(cand_cryst)
                    and not find_open_todo_slots(cand_cryst)
                    and "placeholder_" not in cand_cryst
                    and not is_unimplemented_stub_function(cand_cryst, effective_fn_name)
                ):
                    current_code = cand_cryst
                    break

        # ---- Composer `sub_node` Delegation Check ----
        delegated: List[str] = []
        bypassed: List[str] = []
        if not getattr(node, "in_file", True) and direct_sub_nodes:
            req_pairs = [_extract_subnode_name_and_sig(s) for s in direct_sub_nodes]
            stage_words = {
                "eval", "evaluate", "evaluator", "parse", "parser",
                "process", "processor", "run", "runner", "compute",
                "execute", "executor", "solve", "dispatch",
            }
            stage_req_pairs = [
                (nm, sg)
                for nm, sg in req_pairs
                if nm and bool(set(re.findall(r"[a-z0-9]+", nm.lower())) & stage_words)
            ]
            eff_req_pairs = stage_req_pairs if stage_req_pairs else req_pairs[:1]
            req_names = [nm for nm, _ in eff_req_pairs if nm]
            ref_names = _collect_called_or_referenced_names(current_code)
            delegated = [nm for nm in req_names if nm in ref_names]
            bypassed = [nm for nm in req_names if nm not in ref_names]
            if bypassed:
                repair_prompt = (
                    f"Target function: {node.name}\nMissing helper function calls: {bypassed}\n"
                    f"Required helper signatures: {[sg for nm, sg in eff_req_pairs if nm in bypassed]}\n"
                    f"Current code:\n{current_code}\n"
                )
                if self.code_generator_hook is not None:
                    repaired = self.code_generator_hook(
                        stage="delegation_repair",
                        node=node,
                        latent_ids=cond_ids,
                        latent_gains=latent_gains,
                        prompt=repair_prompt,
                        bypassed_sub_nodes=bypassed,
                        temperature=eff_temp,
                    )
                else:
                    eff_rep_prompt, eff_rep_lids = self._apply_front_door_context(
                        bridge,
                        repair_prompt,
                        cond_ids,
                        backend,
                        exclude_node_ids=[node.node_id],
                    )
                    gen_rep = _call_generate(
                        backend,
                        system=(
                            "You are updating a Python function so it calls its already-implemented helper functions directly "
                            "instead of duplicating or redefining them. Output ONLY valid executable Python code without prose or explanations."
                        ),
                        latent_ids=eff_rep_lids,
                        prompt=eff_rep_prompt,
                        max_tokens=1024,
                        latent_gains=latent_gains,
                        ast_grammar_mode=True,
                        required_symbols=[effective_fn_name] + bypassed,
                        temperature=eff_temp,
                    )
                    repaired = str(gen_rep.get("text", ""))
                cand_rep, rep_ok = sanitize_generated_code(
                    repaired,
                    effective_fn_name,
                    forbidden_defs=forbidden_defs,
                    oop_role=oop_role,
                    oop_owner_class=oop_owner_class,
                )
                if rep_ok and cand_rep.strip() and effective_fn_name in _extract_defined_names(cand_rep):
                    current_code = cand_rep
                    ref_names = _collect_called_or_referenced_names(current_code)
                    delegated = [nm for nm in req_names if nm in ref_names]
                    bypassed = [nm for nm in req_names if nm not in ref_names]

        # ---- Final Round-0 Sanitization & Locked Signature Guard (ZERO _step_k normalizer!) ----
        is_internal_helper = bool(getattr(node, "in_file", False)) and node_kind in ("helper", "leaf", "sub_node", "method")
        current_code, ast_valid = sanitize_generated_code(
            current_code,
            effective_fn_name,
            locked_signature=node_sig if not is_exc_node else "",
            forbidden_defs=forbidden_defs,
            oop_role=oop_role,
            oop_owner_class=oop_owner_class,
            allow_optional_extra_params=is_internal_helper,
        )

        # Write-Before-Send: persist Round-0 code in Active RCG Hub
        if bridge is not None:
            slug = _safe_uri_slug(str(getattr(node, "node_id", node.name)).replace(".", "/"))
            _register_hub_record(
                bridge,
                f"@rcg/code/{slug}",
                {
                    "kind": "code",
                    "node_id": getattr(node, "node_id", node.name),
                    "symbol_name": node.name,
                    "code": current_code,
                    "ast_valid": ast_valid,
                    "round_idx": 0,
                    "certainty_u": 0.75 if ast_valid else 0.35,
                },
            )

        remaining_slots = len(find_open_todo_slots(current_code)) if ast_valid else 0
        return M3BSynthesisResult(
            node_id=str(getattr(node, "node_id", node.name)),
            symbol_name=node.name,
            code=current_code,
            ast_valid=ast_valid,
            open_slots_remaining=remaining_slots,
            todo_rounds_used=rounds_used,
            amplified_sections=list(amplified_sections),
            damped_sections=list(damped_sections),
            relevance_gains=dict(relevance_gains or {}),
            latent_gains=latent_gains,
            downward_slot_latent_ids=downward_slot_lids,
            mechanical_solved_slots=mechanical_solved_slots,
            delegated_sub_nodes=delegated,
            bypassed_sub_nodes=bypassed,
            apex_latent_id=apex_id,
            line_count=len(current_code.splitlines()),
        )

    def synthesize_node(
        self,
        node: Any,
        backend: Any,
        bridge: Any,
        *,
        m4_lab_toolset: Optional[Any] = None,
        worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
        direct_sub_nodes: Sequence[Any] = (),
        one_hop_stubs: Sequence[str] = (),
        extra_context_sections: Sequence[str] = (),
        failure_witnesses: Sequence[str] = (),
        grounding_latent_ids: Sequence[str] = (),
        extra_forbidden_symbols: Sequence[str] = (),
        ontology_nodes: Optional[Any] = None,
        synthesized_code: Optional[Dict[str, str]] = None,
        max_todo_depth: int = 3,
        temperature: float = 0.0,
        forbidden_unbuilt_ancestors: Sequence[str] = (),
    ) -> M3BSynthesisResult:
        """Symmetry-matched `Way UP -> Way DOWN` synthesis producing clean idiomatic Round-0 Python."""
        est_lines = int(getattr(node, "estimated_lines", 24) or 24)
        if est_lines > MAX_ISOLATED_NODE_LINES:
            raise ValueError(
                f"Refusing monolithic synthesis for {node.name} ({est_lines} > {MAX_ISOLATED_NODE_LINES} lines)"
            )

        is_exc_node, exc_base = self._is_exception_node_spec(node)
        node_sum = str(getattr(node, "summary", "") or getattr(node, "definition", ""))
        exc_doc = " ".join(sanitize_planplan_text(node_sum).split()).strip().replace('"""', '\\"\\"\\"')
        clean_exc_code = (
            f'class {node.name}({exc_base}):\n    """{exc_doc}"""\n    pass\n'
            if exc_doc
            else f"class {node.name}({exc_base}):\n    pass\n"
        )
        if is_exc_node and self.code_generator_hook is None:
            ast.parse(clean_exc_code)
            return M3BSynthesisResult(
                node_id=str(getattr(node, "node_id", node.name)),
                symbol_name=node.name,
                code=clean_exc_code,
                ast_valid=True,
                open_slots_remaining=0,
                todo_rounds_used=0,
                apex_latent_id=str(getattr(node, "latent_id", "") or f"exc_{node.name}"),
                line_count=len(clean_exc_code.splitlines()),
            )

        node_meta = getattr(node, "metadata", None) or {}
        oop_role = str(node_meta.get("oop_role") or "").strip() if isinstance(node_meta, dict) else ""
        if oop_role == "component_class" and self.code_generator_hook is None:
            clean_cls_code = (
                f'class {node.name}:\n    """{exc_doc}"""\n    pass\n'
                if exc_doc
                else f"class {node.name}:\n    pass\n"
            )
            ast.parse(clean_cls_code)
            return M3BSynthesisResult(
                node_id=str(getattr(node, "node_id", node.name)),
                symbol_name=node.name,
                code=clean_cls_code,
                ast_valid=True,
                open_slots_remaining=0,
                todo_rounds_used=0,
                apex_latent_id=str(getattr(node, "latent_id", "") or f"cls_{node.name}"),
                line_count=len(clean_cls_code.splitlines()),
            )

        section_0, cand_sections = self.build_candidate_context_sections(
            node,
            bridge,
            extra_context_sections=extra_context_sections,
            direct_sub_nodes=direct_sub_nodes,
            one_hop_conode_stubs=one_hop_stubs,
            failure_witnesses=failure_witnesses,
        )

        if LosslessMultiBasisPyramid is not None:
            up_pyr = LosslessMultiBasisPyramid(
                section_size=max(len(section_0) + 128, self.section_size),
                local_depth=0,
                overlap_ratio=0.0,
                pyramid_basis="anchor_3d",
                module_identity="code_implementation.m3b_up",
                recurrent_steps=self.recurrent_steps,
                distractor_sim_threshold=self.distractor_sim_threshold,
            )
            up_res = up_pyr.forward(
                section_0,
                backend,
                evidence_sections=cand_sections if cand_sections else None,
            )
            apex_id = _handle_id(up_res.apex_handle, "lat_m3b_apex")
            section0_id = _handle_id(up_res.section_handles[0], apex_id)
            rel_gains = dict(up_res.relevance_gains)
            pair_handles = dict(up_res.pairwise_grid_handles)
        else:
            apex_id = "lat_m3b_apex"
            section0_id = "lat_m3b_sec0"
            rel_gains = {f"0<-{j}": 1.0 for j in range(len(cand_sections))}
            pair_handles = {}

        amplified_sections: List[str] = []
        damped_sections: List[str] = []
        surviving_ev_ids: List[str] = []
        latent_gains: Dict[str, float] = {apex_id: 1.5}
        section_certs = list(self._last_section_certainties or [])

        for j, sec_txt in enumerate(cand_sections):
            raw_gain = float(rel_gains.get(f"0<-{j}", 0.0))
            cert_j = section_certs[j] if j < len(section_certs) else None
            if cert_j is not None and raw_gain > 0.05:
                gain = round(raw_gain * cert_j.attention_gain, 6)
                if cert_j.composite_u >= 0.90:
                    gain = max(gain, round(cert_j.attention_gain, 6))
            else:
                gain = raw_gain
            is_conode = (cert_j is not None and cert_j.source_kind == "conode_contract") or strip_certainty_header(sec_txt).startswith("related_contract")
            if is_conode and gain < 1.0:
                gain = 1.0
            rel_gains[f"0<-{j}"] = gain
            pair_h = pair_handles.get((0, j))
            if pair_h is not None:
                latent_gains[_handle_id(pair_h)] = gain
            if gain >= 1.0:
                amplified_sections.append(sec_txt)
                if pair_h is not None:
                    surviving_ev_ids.append(_handle_id(pair_h))
            elif gain <= 0.05:
                damped_sections.append(sec_txt)

        node_lid = str(getattr(node, "latent_id", "") or "").strip()
        if node_lid:
            latent_gains.setdefault(node_lid, 1.2)
        for glid in list(grounding_latent_ids)[:3]:
            g_str = str(glid or "").strip()
            if g_str:
                latent_gains.setdefault(g_str, 1.0)

        return self.unfold_todo_depth_way_down(
            node,
            backend,
            bridge,
            section_0=section_0,
            apex_id=apex_id,
            section0_id=section0_id,
            surviving_ev_ids=surviving_ev_ids,
            latent_gains=latent_gains,
            direct_sub_nodes=direct_sub_nodes,
            one_hop_stubs=one_hop_stubs,
            extra_context_sections=extra_context_sections,
            amplified_sections=amplified_sections,
            damped_sections=damped_sections,
            relevance_gains=rel_gains,
            failure_witnesses=failure_witnesses,
            grounding_latent_ids=grounding_latent_ids,
            extra_forbidden_symbols=extra_forbidden_symbols,
            ontology_nodes=ontology_nodes,
            synthesized_code=synthesized_code,
            worked_examples=worked_examples,
            m4_lab_toolset=m4_lab_toolset,
            max_todo_depth=max_todo_depth,
            temperature=temperature,
            forbidden_unbuilt_ancestors=forbidden_unbuilt_ancestors,
        )

    # ------------------------------------------------------------------
    # Turn-10 Bug #2 Fix #2: On-Escalation Compound-Line Simplifier
    # ------------------------------------------------------------------

    def simplify_compound_lines_on_escalation(
        self,
        code_str: str,
        backend: Any,
        *,
        target_fn_name: str,
        round_idx: int = 0,
        prior_failure_present: bool = False,
        target_latent_id: str = "",
        bridge: Any = None,
    ) -> Tuple[str, bool, List[int]]:
        """Dormant on passing Round-0 code; activates on escalation or dense/golfed AST expressions."""
        src = str(code_str or "")
        if not src.strip():
            return src, False, []
        try:
            tree = ast.parse(src)
        except SyntaxError:
            return src, False, []

        target_fn = _locate_target_callable_ast(tree, target_fn_name)
        if target_fn is None:
            return src, False, []

        dense_linenos: Set[int] = set()
        for node in ast.walk(target_fn):
            if isinstance(node, ast.stmt) and not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if _statement_compound_density(node) >= self.compound_density_threshold:
                    dense_linenos.add(int(node.lineno))

        # Dormancy Gate: stay completely dormant on Round-0 unless dense/golfed expressions exceed threshold
        if round_idx == 0 and not prior_failure_present and not dense_linenos:
            return src, False, []
        if not dense_linenos:
            return src, False, []

        simplified_code, modified_linenos = _unpack_dense_statements_deterministically(
            src, target_fn_name, dense_linenos
        )
        # Optionally refine via backend.generate when available and deterministic pass didn't unpack enough
        if not modified_linenos and backend is not None and callable(getattr(backend, "generate", None)):
            src_lines = src.splitlines()
            flagged = "\n".join(f"L{ln}: {src_lines[ln - 1]}" for ln in sorted(dense_linenos) if 1 <= ln <= len(src_lines))
            simp_prompt = (
                f"Target function: {target_fn_name}\n"
                f"Dense lines to unpack:\n{flagged}\n\n"
                f"Full function:\n{src}\n\n"
                "Unpack ONLY the flagged dense expressions into concise, semantically named local variables "
                "preserving exact behavior and signature. Never use synthetic names like _step_1 or _cond_1."
            )
            lids = [target_latent_id] if target_latent_id else ["m3b_simplify"]
            gen = _call_generate(
                backend,
                system=(
                    f"You are simplifying dense expressions inside `{target_fn_name}` into clean Python lines "
                    "using descriptive variable names. Output ONLY valid Python code without prose."
                ),
                latent_ids=lids,
                prompt=simp_prompt,
                max_tokens=1024,
                ast_grammar_mode=True,
                required_symbols=[target_fn_name],
                temperature=0.0,
            )
            cand_raw = str(gen.get("text", ""))
            if cand_raw.strip():
                cand_clean, cand_ok = sanitize_generated_code(cand_raw, target_fn_name)
                if (
                    cand_ok
                    and not _MECHANICAL_ARTIFACT_RE.search(cand_clean)
                    and not _find_newly_introduced_unbound_names(src, cand_clean)
                    and cand_clean != src
                ):
                    sm = difflib.SequenceMatcher(None, src.splitlines(), cand_clean.splitlines())
                    mod_lns = sorted(
                        {
                            i + 1
                            for tag, i1, i2, _j1, _j2 in sm.get_opcodes()
                            if tag != "equal"
                            for i in range(i1, i2)
                        }
                    )
                    simplified_code, modified_linenos = cand_clean, mod_lns

        if not modified_linenos or _MECHANICAL_ARTIFACT_RE.search(simplified_code):
            return src, False, []
        simplified_code, ok = sanitize_generated_code(simplified_code, target_fn_name)
        if not ok or _find_newly_introduced_unbound_names(src, simplified_code):
            return src, False, []

        if bridge is not None:
            _register_hub_record(
                bridge,
                f"@rcg/simplify/{_safe_uri_slug(target_fn_name)}/r{round_idx}",
                {
                    "kind": "escalation_simplified",
                    "target_fn_name": target_fn_name,
                    "round_idx": round_idx,
                    "modified_linenos": list(modified_linenos),
                    "code": simplified_code,
                    "certainty_u": 0.65,
                },
            )
        return simplified_code, True, modified_linenos

    # ------------------------------------------------------------------
    # Turn-10 Bug #2 Fix #4: AST-Block 3D Repair Report Pyramid
    # ------------------------------------------------------------------

    def run_repair_report_3d_pyramid(
        self,
        node: Any,
        buggy_code: str,
        evidence_items: Sequence[str],
        backend: Any,
        bridge: Any,
        *,
        failure_report: str = "",
        known_symbols: Optional[Set[str]] = None,
        required_sub_nodes: Sequence[str] = (),
        grounding_latent_ids: Sequence[str] = (),
        forbidden_unbuilt_ancestors: Sequence[str] = (),
        repair_report_hook: Optional[Callable[..., str]] = None,
        max_blocks: Optional[int] = None,
        max_evidence_items: Optional[int] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Run short-circuit check + AST-block 3D Repair Report Pyramid with local-vs-helper blame separation."""
        circuit = getattr(bridge, "circuit", None) if bridge is not None else None
        node_name = str(getattr(node, "name", "node") or "node")
        node_id = str(getattr(node, "node_id", node_name) or node_name)
        node_meta = getattr(node, "metadata", None) or {}
        node_meta_dict = node_meta if isinstance(node_meta, dict) else {}
        oop_role = str(node_meta_dict.get("oop_role") or "").strip()
        oop_owner_class = str(node_meta_dict.get("oop_owner_class") or "").strip()
        oop_method_name = str(node_meta_dict.get("oop_method_name") or "").strip()
        effective_fn_name = (oop_method_name or node_name) if (oop_role == "method" and oop_owner_class) else node_name

        combined_failure_report = "\n".join(
            part
            for part in [str(failure_report or "").strip()] + [str(x).strip() for x in evidence_items if str(x).strip()]
            if part
        )

        # Gather known symbols from explicit arg + node co_node_contracts + required_sub_nodes
        eff_known: Set[str] = set(known_symbols or ())
        eff_known.update(str(s).strip() for s in required_sub_nodes if str(s).strip())
        for cid in (getattr(node, "co_node_contracts", {}) or {}):
            eff_known.add(str(cid).split(".")[-1])
        for dep in (getattr(node, "dependencies", ()) or ()):
            eff_known.add(str(dep).split(".")[-1])

        # 1. Turn-10 Missing-Symbol Short-Circuit BEFORE any 3D KV matrix
        sc = detect_missing_symbol_short_circuit(
            buggy_code,
            failure_report=combined_failure_report,
            target_fn_name=effective_fn_name,
            known_symbols=eff_known,
        )
        if sc is not None:
            return sc["repair_note"], {
                "short_circuited": True,
                "short_circuit_fix": sc["patched_code"],
                "missing_symbols": list(sc["missing_symbols"]),
                "ast_blocks": [],
                "base_latent_id": "",
                "global_apex_id": "",
                "down_latent_ids": [],
                "pyramid_gains": {},
                "upward_levels": 0,
                "grid_pair_count": 0,
                "implicated_sub_nodes": [],
            }

        # 2. Monolith Guard + On-Escalation Compound-Line Simplifier
        src_lines = buggy_code.splitlines()
        if len(src_lines) > MAX_ISOLATED_NODE_LINES:
            raise ValueError(
                f"Refusing monolithic 3D Repair Report ({len(src_lines)} > {MAX_ISOLATED_NODE_LINES} lines)"
            )
        simplified_code, simplified_flag, _ = self.simplify_compound_lines_on_escalation(
            buggy_code,
            backend,
            target_fn_name=effective_fn_name,
            round_idx=1,
            prior_failure_present=True,
            target_latent_id=str(getattr(node, "latent_id", "") or ""),
            bridge=bridge,
        )
        working_code = simplified_code if simplified_flag else buggy_code
        working_lines = working_code.splitlines()

        # 3. Turn-10 AST-Body Block Grouping (zero preamble class lines)
        ast_blocks = group_target_body_ast_blocks(
            working_code,
            effective_fn_name,
            fallback_fn_name=node_name,
            owner_class=oop_owner_class,
        )
        if max_blocks is not None and len(ast_blocks) > max(1, int(max_blocks)):
            ast_blocks = ast_blocks[: max(1, int(max_blocks))]

        numbered_buggy = "\n".join(f"L{idx}: {ln}" for idx, ln in enumerate(working_lines, start=1))
        base_h = _call_encode_batch(
            backend,
            [{"text": numbered_buggy or working_code, "tag": f"repair3d.base.{node_name}"}],
        )[0]
        base_id = _handle_id(base_h, "lat_repair3d_base")

        if not ast_blocks:
            return f"No executable body statements found in {effective_fn_name} to repair.", {
                "short_circuited": False,
                "short_circuit_fix": "",
                "ast_blocks": [],
                "base_latent_id": base_id,
                "global_apex_id": base_id,
                "down_latent_ids": [],
                "pyramid_gains": {base_id: 1.0},
                "upward_levels": 0,
                "grid_pair_count": 0,
                "implicated_sub_nodes": [],
                "working_code": working_code,
            }

        # 4. Shared-Prefix Block Row Headers (canonical B3 update instruction)
        block_enc = _call_encode_batch(
            backend,
            [
                {
                    "text": (
                        f"Review block {blk['block_id']} (lines {blk['start_line']}-{blk['end_line']}, {blk['ast_kind']}):\n"
                        + "\n".join(f"L{ln}: {working_lines[ln - 1]}" for ln in blk["line_numbers"] if 1 <= ln <= len(working_lines))
                    ),
                    "tag": f"repair3d.{blk['block_id']}",
                }
                for blk in ast_blocks
            ],
        )
        clone_ops = [
            {
                "role": f"repair3d_block_{blk['block_id']}",
                "instruction": unified_down_instruction(
                    "code_implementation",
                    focus_note=f"Focus on lines {blk['start_line']}-{blk['end_line']} ({blk['ast_kind']}).",
                ),
                "inputs": [base_id, _handle_id(bh)],
                "anchor_id": base_id,
                "max_vecs": 0,
                "recurrent_steps": 2,
            }
            for blk, bh in zip(ast_blocks, block_enc)
        ]
        clone_handles = _call_mix_batch(backend, clone_ops)

        # 5. Evidence Collection & 7-Axis Certainty Ranking
        seen_ev: Set[str] = set()
        raw_ev_items: List[Tuple[str, str]] = []
        for raw_item in list(evidence_items) + ([failure_report] if str(failure_report or "").strip() else []):
            san_s = sanitize_planplan_text(str(raw_item or "").strip())
            if san_s and san_s not in seen_ev:
                seen_ev.add(san_s)
                raw_ev_items.append((san_s, "lab_counterexample"))

        conode_contracts = getattr(node, "co_node_contracts", {}) or {}
        if isinstance(conode_contracts, dict):
            for cid, contract in sorted(conode_contracts.items()):
                c_txt = sanitize_planplan_text(
                    f"related_contract ({node_name}): {self._format_co_node_contract_entry(str(cid), contract, default_consumer=node_name)}"
                )
                if c_txt not in seen_ev:
                    seen_ev.add(c_txt)
                    raw_ev_items.append((c_txt, "conode_contract"))

        if circuit is not None:
            rc_map = getattr(circuit, "received_context", None) or {}
            if isinstance(rc_map, dict):
                for cid in dict.fromkeys([node_id, f"node::{node_name}"] + list(rc_map.keys())):
                    rc = rc_map.get(cid)
                    if not isinstance(rc, dict):
                        continue
                    for rc_key, tag, src_kind in (
                        ("inherited_negatives", "InheritedNegative", "rcg_circuit_negative"),
                        ("inherited_contracts", "InheritedContract", "rcg_circuit_contract"),
                    ):
                        vals = rc.get(rc_key, [])
                        if isinstance(vals, (list, tuple)):
                            for item in vals:
                                payload = item if isinstance(item, str) else json.dumps(item, sort_keys=True, default=str)
                                txt = sanitize_planplan_text(f"{tag} ({node_name}): {payload}")
                                if txt.strip() and txt not in seen_ev:
                                    seen_ev.add(txt)
                                    raw_ev_items.append((txt, src_kind))

        if not raw_ev_items:
            raw_ev_items = [(f"Verify contract for {node_name}", "spec_axiom")]

        annotated_ev = [
            self.certainty_scorer(
                et,
                focal_node_id=node_id,
                circuit=circuit,
                default_source_kind=src_kind,
            )
            for et, src_kind in raw_ev_items
        ]
        annotated_ev.sort(key=lambda pair: (-pair[1].composite_u, -pair[1].attention_gain))
        if max_evidence_items is not None:
            annotated_ev = annotated_ev[: max(1, int(max_evidence_items))]
        ev_texts = [p[0] for p in annotated_ev]
        ev_certs = [p[1] for p in annotated_ev]

        ev_encode_texts: List[str] = []
        front_door_ev_lids: List[str] = []
        for et in ev_texts:
            enr_et, extra_lids = self._apply_front_door_context(
                bridge, et, [], backend, exclude_node_ids=[node_id]
            )
            ev_encode_texts.append(enr_et)
            for lid in extra_lids:
                if lid not in front_door_ev_lids:
                    front_door_ev_lids.append(lid)

        ev_handles = _call_encode_batch(
            backend,
            [{"text": et, "tag": f"repair3d.ev{j}"} for j, et in enumerate(ev_encode_texts)],
        )

        # 6. Level-0 2D (AST Block_i, Evidence_j) Mix Matrix (canonical B3 DOWN)
        pair_ops: List[Dict[str, Any]] = []
        pair_keys: List[Tuple[int, int]] = []
        for i, (blk, ch) in enumerate(zip(ast_blocks, clone_handles)):
            ch_id = _handle_id(ch)
            for j, eh in enumerate(ev_handles):
                pair_keys.append((i, j))
                pair_ops.append(
                    {
                        "role": f"repair3d_pair_{blk['block_id']}_E{j}",
                        "instruction": unified_down_instruction(
                            "code_implementation",
                            focus_note=f"Diagnose lines {blk['start_line']}-{blk['end_line']} against failure evidence.",
                        ),
                        "inputs": [ch_id, _handle_id(eh)],
                        "anchor_id": ch_id,
                        "gain": round(ev_certs[j].attention_gain, 4),
                        "max_vecs": 0,
                        "recurrent_steps": 2,
                    }
                )
        pair_handles = _call_mix_batch(backend, pair_ops)
        grid_map = dict(zip(pair_keys, pair_handles))

        # 7. Row Collapse + O(log N) Cross-Row Upward Folding (canonical V6 UP)
        collapse_ops = []
        for i, (blk, ch) in enumerate(zip(ast_blocks, clone_handles)):
            ch_id = _handle_id(ch)
            row_ids = [_handle_id(grid_map[(i, j)]) for j in range(len(ev_handles))]
            collapse_ops.append(
                {
                    "role": f"repair3d_row_{blk['block_id']}",
                    "instruction": unified_up_instruction(
                        "code_implementation",
                        focus_note=f"Combine diagnostic evidence for block {blk['block_id']} (lines {blk['start_line']}-{blk['end_line']}).",
                    ),
                    "inputs": [ch_id] + row_ids,
                    "anchor_id": ch_id,
                    "max_vecs": 0,
                    "recurrent_steps": self.recurrent_steps,
                }
            )
        row_handles = _call_mix_batch(backend, collapse_ops)

        current_level = list(row_handles)
        upward_levels = 0
        if len(current_level) == 1:
            upward_levels = 1
        else:
            while len(current_level) > 1:
                upward_levels += 1
                next_ops: List[Dict[str, Any]] = []
                idx_g = 0
                group_num = 0
                while idx_g < len(current_level):
                    remaining = len(current_level) - idx_g
                    grp = current_level[idx_g : idx_g + (3 if remaining == 3 else 2)]
                    idx_g += len(grp)
                    grp_ids = [_handle_id(h) for h in grp]
                    group_num += 1
                    next_ops.append(
                        {
                            "role": f"repair3d_up_lvl{upward_levels}_g{group_num}",
                            "instruction": unified_up_instruction(
                                "code_implementation",
                                focus_note="Combine block-level diagnosis briefs into one unified whole-function repair plan.",
                            ),
                            "inputs": grp_ids,
                            "anchor_id": grp_ids[0],
                            "max_vecs": 0,
                            "recurrent_steps": self.recurrent_steps,
                        }
                    )
                current_level = _call_mix_batch(backend, next_ops)
        global_apex_id = _handle_id(current_level[0])

        # 8. Downward Block Brief Refinement (canonical B3 DOWN)
        down_ops = [
            {
                "role": f"repair3d_down_{blk['block_id']}",
                "instruction": unified_down_instruction(
                    "code_implementation",
                    focus_note=f"Update repair brief for block {blk['block_id']} (lines {blk['start_line']}-{blk['end_line']}) using whole-function repair plan.",
                ),
                "inputs": [global_apex_id, _handle_id(row_h)],
                "anchor_id": global_apex_id,
                "max_vecs": 0,
                "recurrent_steps": 2,
            }
            for blk, row_h in zip(ast_blocks, row_handles)
        ]
        down_handles = _call_mix_batch(backend, down_ops)
        down_ids = [_handle_id(dh) for dh in down_handles]

        # 9. Plain-English Repair Report Generation & Blame Separation
        extra_grounding = [
            str(nid).strip()
            for nid in ([getattr(node, "latent_id", "")] + list(grounding_latent_ids)[:2] + front_door_ev_lids[:2])
            if str(nid or "").strip()
        ]
        report_lids = list(
            dict.fromkeys(
                [base_id, global_apex_id] + down_ids[:4] + extra_grounding + [_handle_id(eh) for eh in ev_handles[:4]]
            )
        )
        pyramid_gains: Dict[str, float] = {base_id: 0.9, global_apex_id: 1.45}
        for did in down_ids[:6]:
            pyramid_gains.setdefault(did, 1.25)
        for gid in extra_grounding:
            pyramid_gains.setdefault(gid, 1.0)
        for eh, ecert in zip(ev_handles[:4], ev_certs[:4]):
            pyramid_gains.setdefault(_handle_id(eh), round(ecert.attention_gain, 6))

        sorted_forbidden_anc = sorted(
            {str(a).strip() for a in (forbidden_unbuilt_ancestors or ()) if str(a).strip()}
            - {node_name, effective_fn_name}
        )
        forbidden_anc_block = (
            "Do not call or reference these functions yet because they are built in later steps: "
            + ", ".join(sorted_forbidden_anc)
            + "\n"
            if sorted_forbidden_anc
            else ""
        )
        scope_vars = _extract_defined_scope_vars(working_code)
        node_sig = str(getattr(node, "signature", "") or getattr(node, "contract_signature", "") or node_name)
        evidence_block = "\n".join(f"- {et}" for et in ev_texts)
        called_helpers = sorted(eff_known - {node_name, effective_fn_name})
        helpers_line = f"Called helper functions in scope: {called_helpers}\n" if called_helpers else ""

        report_prompt = (
            f"Target function: {effective_fn_name}\n"
            f"Signature: {node_sig}\n"
            f"{forbidden_anc_block}"
            f"{helpers_line}"
            f"Defined variables in scope: {scope_vars}\n"
            f"Current function code (with line numbers):\n{numbered_buggy}\n\n"
            f"Failure and requirement notes:\n{evidence_block}\n\n"
            "Using the unified repair plan for the whole function, write a short, clear Repair Report stating:\n"
            "(1) Root cause — what is wrong and why, explicitly distinguishing whether the defect sits in this function's own logic "
            "or in a called helper function/method (name the blamed helper and exact return-shape or contract mismatch if so; note `Conflict:` on any discrepancy), and\n"
            "(2) Coordinated code changes — the exact multi-line or single-line changes needed across the function "
            "so all parts work together cleanly."
        )
        if repair_report_hook is not None:
            repair_report_text = str(
                repair_report_hook(
                    node=node,
                    buggy_code=working_code,
                    numbered_code=numbered_buggy,
                    evidence_items=ev_texts,
                    latent_ids=report_lids,
                    latent_gains=pyramid_gains,
                    prompt=report_prompt,
                    global_apex_id=global_apex_id,
                    down_latent_ids=down_ids,
                    upward_levels=upward_levels,
                )
            ).strip()
        else:
            eff_report_prompt, eff_report_lids = self._apply_front_door_context(
                bridge, report_prompt, report_lids, backend, exclude_node_ids=[node_id]
            )
            gen_report = _call_generate(
                backend,
                system=(
                    "You are diagnosing a failing Python function. Write a concise, plain-English Repair Report "
                    "stating (1) the root cause (including whether the defect is in this function or in a called helper method/function, "
                    "with `Conflict:` on any discrepancy) and (2) the exact coordinated code changes needed across the function. "
                    "Do not output rewritten Python code yet."
                ),
                latent_ids=eff_report_lids,
                prompt=eff_report_prompt,
                max_tokens=400,
                latent_gains=pyramid_gains,
                ast_grammar_mode=False,
                temperature=0.0,
            )
            repair_report_text = str(gen_report.get("text", "")).strip()

        # Extract implicated called helper sub_nodes from Repair Report for typed blame attribution
        implicated_sub_nodes: List[str] = []
        report_lower = repair_report_text.lower()
        for helper_sym in called_helpers:
            if (
                re.search(rf"\b{re.escape(helper_sym)}\b", repair_report_text)
                and any(cue in report_lower for cue in ("helper", "called", "blame", "defect in", "wrong return", "conflict:"))
            ):
                implicated_sub_nodes.append(helper_sym)

        # Persist Repair Report & blame cues into RCG before returning
        if bridge is not None:
            _register_hub_record(
                bridge,
                f"@rcg/repair_report/{_safe_uri_slug(node_id.replace('.', '/'))}",
                {
                    "kind": "repair_report",
                    "node_id": node_id,
                    "repair_report": repair_report_text,
                    "ast_blocks": ast_blocks,
                    "implicated_sub_nodes": implicated_sub_nodes,
                    "certainty_u": 0.65,
                },
            )

        return repair_report_text, {
            "short_circuited": False,
            "short_circuit_fix": "",
            "ast_blocks": ast_blocks,
            "base_latent_id": base_id,
            "global_apex_id": global_apex_id,
            "down_latent_ids": down_ids,
            "report_latent_ids": report_lids,
            "pyramid_gains": pyramid_gains,
            "upward_levels": upward_levels,
            "grid_pair_count": len(pair_handles),
            "clone_count": len(clone_handles),
            "implicated_sub_nodes": implicated_sub_nodes,
            "evidence_texts": ev_texts,
            "working_code": working_code,
        }

    def rewrite_from_repair_report(
        self,
        node: Any,
        buggy_code: str,
        repair_report_text: str,
        report_context: Dict[str, Any],
        backend: Any,
        bridge: Any,
        *,
        evidence_items: Sequence[str] = (),
        extra_known_globals: Optional[Set[str]] = None,
        forbidden_unbuilt_ancestors: Sequence[str] = (),
        rewrite_hook: Optional[Callable[..., str]] = None,
        tick: int = 0,
    ) -> RCGReferenceEnvelope:
        """Synthesize one coherent whole-node rewrite, commit code/lesson/blame to RCG, and return RCGReferenceEnvelope."""
        eff_bridge = _adapt_bridge(bridge, getattr(bridge, "circuit", None))
        circuit = getattr(eff_bridge, "circuit", None)
        node_name = str(getattr(node, "name", "node") or "node")
        node_id = str(getattr(node, "node_id", node_name) or node_name)
        node_meta = getattr(node, "metadata", None) or {}
        node_meta_dict = node_meta if isinstance(node_meta, dict) else {}
        oop_role = str(node_meta_dict.get("oop_role") or "").strip()
        oop_owner_class = str(node_meta_dict.get("oop_owner_class") or "").strip()
        oop_method_name = str(node_meta_dict.get("oop_method_name") or "").strip()
        effective_fn_name = (oop_method_name or node_name) if (oop_role == "method" and oop_owner_class) else node_name
        node_sig = str(getattr(node, "signature", "") or getattr(node, "contract_signature", "") or node_name)

        working_code = str(report_context.get("working_code") or buggy_code)
        src_lines = working_code.splitlines()
        known_globals = set(extra_known_globals or ())
        sorted_forbidden_anc = sorted(
            {str(a).strip() for a in (forbidden_unbuilt_ancestors or ()) if str(a).strip()}
            - {node_name, effective_fn_name}
        )

        if report_context.get("short_circuited"):
            raw_rewrite = str(report_context.get("short_circuit_fix") or working_code)
        else:
            ev_texts = list(report_context.get("evidence_texts") or evidence_items or ())
            evidence_block = "\n".join(f"- {et}" for et in ev_texts)
            forbidden_anc_block = (
                "Do not call or reference these functions yet because they are built in later steps: "
                + ", ".join(sorted_forbidden_anc)
                + "\n"
                if sorted_forbidden_anc
                else ""
            )
            rewrite_prompt = (
                f"Target function: {effective_fn_name}\n"
                f"Required exact signature: {node_sig}\n"
                f"{forbidden_anc_block}"
                f"Original function code:\n{working_code}\n\n"
                f"Repair Report:\n{repair_report_text or '(no additional notes)'}\n\n"
                f"Failure and requirement notes:\n{evidence_block}\n\n"
                f"Rewrite the function `{effective_fn_name}` cleanly to apply every fix in the Repair Report "
                f"while keeping all requirements, exact signature `{node_sig}`, exact return shape, and valid helper calls intact. "
                "If the Repair Report identifies a defect in a called helper, handle or align the call cleanly without redefining that helper here. "
                f"Output ONLY valid executable Python code for `{effective_fn_name}`."
            )
            report_lids = list(report_context.get("report_latent_ids") or [report_context.get("global_apex_id") or "lat_apex"])
            pyramid_gains = dict(report_context.get("pyramid_gains") or {})
            if rewrite_hook is not None:
                raw_rewrite = str(
                    rewrite_hook(
                        node=node,
                        buggy_code=working_code,
                        repair_report=repair_report_text,
                        evidence_items=ev_texts,
                        latent_ids=report_lids,
                        latent_gains=pyramid_gains,
                        prompt=rewrite_prompt,
                        global_apex_id=report_context.get("global_apex_id", ""),
                        down_latent_ids=report_context.get("down_latent_ids", []),
                        upward_levels=report_context.get("upward_levels", 0),
                    )
                )
            else:
                eff_rewrite_prompt, eff_rewrite_lids = self._apply_front_door_context(
                    eff_bridge, rewrite_prompt, report_lids, backend, exclude_node_ids=[node_id]
                )
                sys_rw = (
                    f"You are rewriting the Python function `{effective_fn_name}` to fix all issues identified in the Repair Report. "
                    f"Output ONLY valid executable Python code for `{effective_fn_name}` using standard Python library imports "
                    "placed cleanly at the top, without prose or incomplete stub bodies."
                )
                gen_rewrite = _call_generate(
                    backend,
                    system=sys_rw,
                    latent_ids=eff_rewrite_lids,
                    prompt=eff_rewrite_prompt,
                    max_tokens=1200,
                    latent_gains=pyramid_gains,
                    ast_grammar_mode=True,
                    required_symbols=[effective_fn_name],
                    temperature=0.0,
                )
                raw_rewrite = str(gen_rewrite.get("text", ""))
                if not raw_rewrite.strip():
                    gen_rewrite_fb = _call_generate(
                        backend,
                        system=sys_rw,
                        latent_ids=eff_rewrite_lids,
                        prompt=eff_rewrite_prompt,
                        max_tokens=1200,
                        latent_gains=pyramid_gains,
                        ast_grammar_mode=False,
                        required_symbols=[effective_fn_name],
                        temperature=0.2,
                    )
                    raw_rewrite = str(gen_rewrite_fb.get("text", ""))

        cleaned_rewrite, ast_ok = sanitize_generated_code(
            raw_rewrite,
            effective_fn_name,
            locked_signature=node_sig,
            oop_role=oop_role,
            oop_owner_class=oop_owner_class,
        )

        rewrite_valid = False
        if ast_ok and cleaned_rewrite.strip() and cleaned_rewrite.strip().upper() != "NO_OP":
            has_target = effective_fn_name in _extract_defined_names(cleaned_rewrite) or bool(oop_owner_class)
            not_stub = (
                is_unimplemented_stub_function(working_code, effective_fn_name)
                or not is_unimplemented_stub_function(cleaned_rewrite, effective_fn_name)
            )
            no_new_forbidden = not (
                sorted_forbidden_anc
                and (
                    _find_forbidden_ancestor_calls(cleaned_rewrite, sorted_forbidden_anc, own_name=effective_fn_name)
                    - _find_forbidden_ancestor_calls(working_code, sorted_forbidden_anc, own_name=effective_fn_name)
                )
            )
            no_scalar_violation = not _violates_scalar_return_shape(node_sig, cleaned_rewrite, effective_fn_name)
            no_new_unbound = not _find_newly_introduced_unbound_names(working_code, cleaned_rewrite, known_globals)
            rewrite_valid = bool(has_target and not_stub and no_new_forbidden and no_scalar_violation and no_new_unbound)

        if rewrite_valid:
            repaired_code = cleaned_rewrite
            repaired_lines = repaired_code.splitlines()
            sm = difflib.SequenceMatcher(None, src_lines, repaired_lines)
            changed_set: Set[int] = set()
            for tag, i1, i2, _j1, _j2 in sm.get_opcodes():
                if tag == "equal":
                    continue
                if tag in ("replace", "delete"):
                    for idx_0 in range(i1, i2):
                        changed_set.add(idx_0 + 1)
                elif tag == "insert":
                    anchor_ln = min(max(1, i1), len(src_lines)) if src_lines else 1
                    changed_set.add(anchor_ln)
            changed_linenos = sorted(changed_set)
            final_ast_valid = True
        else:
            repaired_code = buggy_code
            changed_linenos = []
            final_ast_valid = False

        # Write-Before-Send: commit updated code, failure lesson, and typed blames_sub_node edges into Active RCG
        node_slug = _safe_uri_slug(node_id.replace(".", "/"))
        target_uri = normalize_rcg_uri(f"@rcg/node/{node_slug}", field_name="target_ref")
        lesson_uri = normalize_rcg_uri(f"@rcg/lesson/{node_slug}", field_name="ref_ids")
        ref_ids: List[str] = [lesson_uri]

        _register_hub_record(
            eff_bridge,
            target_uri,
            {
                "kind": "code",
                "node_id": node_id,
                "symbol_name": node_name,
                "code": repaired_code,
                "ast_valid": final_ast_valid,
                "rewrite_valid": rewrite_valid,
                "changed_line_numbers": changed_linenos,
                "short_circuited": bool(report_context.get("short_circuited")),
                "certainty_u": 0.80 if rewrite_valid else 0.30,
            },
        )
        _register_hub_record(
            eff_bridge,
            lesson_uri,
            {
                "kind": "repair_lesson",
                "node_id": node_id,
                "repair_report": repair_report_text,
                "changed_line_numbers": changed_linenos,
                "rewrite_valid": rewrite_valid,
                "certainty_u": 0.70,
            },
        )

        implicated = list(report_context.get("implicated_sub_nodes") or [])
        for blamed_sym in implicated:
            b_slug = _safe_uri_slug(blamed_sym)
            blame_uri = normalize_rcg_uri(f"@rcg/blame/{node_slug}/{b_slug}", field_name="ref_ids")
            _register_hub_record(
                eff_bridge,
                blame_uri,
                {
                    "kind": "blames_sub_node",
                    "caller_node_id": node_id,
                    "blamed_sub_node": blamed_sym,
                    "repair_report": repair_report_text,
                    "certainty_u": 0.65,
                },
            )
            _emit_circuit_connector_edge(
                circuit,
                eff_bridge,
                target_uri,
                blame_uri,
                "blames_sub_node",
                metadata={"blamed_sub_node": blamed_sym, "caller": node_name},
            )
            if circuit is not None and callable(getattr(circuit, "register_node", None)):
                neg_id = f"neg::blame::{node_id}::{blamed_sym}"
                circuit.register_node(
                    node_id=neg_id,
                    designation="node",
                    text_for_sig=f"{neg_id}:{repair_report_text[:120]}",
                    certainty=0.65,
                    mismatch_tension=0.80,
                    status="falsified",
                    metadata={"target_symbol": blamed_sym, "caller_node_id": node_id},
                )
            ref_ids.append(blame_uri)

        relation = "routes_blame" if implicated else "supplies_context"
        return build_reference_envelope(
            sender_module="code_builder",
            receiver_module="operations_coordinating",
            target_ref=target_uri,
            ref_ids=ref_ids,
            relation=relation,
            intent="repair_node",
            tick=max(0, int(tick)),
            bridge=eff_bridge,
            verify_registered=True,
        )

    def run_focal_line_3d_debug_pyramid(
        self,
        node: Any,
        buggy_code: str,
        evidence_items: Sequence[str],
        backend: Any,
        bridge: Any,
        *,
        executed_lines: Optional[Sequence[int]] = None,
        line_delta_hook: Optional[Callable[..., str]] = None,
        repair_report_hook: Optional[Callable[..., str]] = None,
        rewrite_hook: Optional[Callable[..., str]] = None,
        grounding_latent_ids: Sequence[str] = (),
        extra_known_globals: Optional[Set[str]] = None,
        required_sub_nodes: Sequence[str] = (),
        failure_report: str = "",
        forbidden_unbuilt_ancestors: Sequence[str] = (),
        max_focal_lines: Optional[int] = None,
        max_evidence_items: Optional[int] = None,
    ) -> FocalLineDebugResult:
        """Compatibility wrapper executing `run_repair_report_3d_pyramid` + `rewrite_from_repair_report`."""
        del executed_lines, line_delta_hook
        eff_bridge = _adapt_bridge(bridge, getattr(bridge, "circuit", None))
        report_text, ctx = self.run_repair_report_3d_pyramid(
            node,
            buggy_code,
            evidence_items,
            backend,
            eff_bridge,
            failure_report=failure_report,
            known_symbols=extra_known_globals,
            required_sub_nodes=required_sub_nodes,
            grounding_latent_ids=grounding_latent_ids,
            forbidden_unbuilt_ancestors=forbidden_unbuilt_ancestors,
            repair_report_hook=repair_report_hook,
            max_blocks=max_focal_lines,
            max_evidence_items=max_evidence_items,
        )
        env = self.rewrite_from_repair_report(
            node,
            buggy_code,
            report_text,
            ctx,
            backend,
            eff_bridge,
            evidence_items=evidence_items,
            extra_known_globals=extra_known_globals,
            forbidden_unbuilt_ancestors=forbidden_unbuilt_ancestors,
            rewrite_hook=rewrite_hook,
        )
        rec = eff_bridge.dereference_rcg_refs((env.target_ref,)).get(env.target_ref, {})
        return FocalLineDebugResult(
            repaired_code=str(rec.get("code") or buggy_code),
            changed_line_numbers=list(rec.get("changed_line_numbers") or []),
            noop_line_numbers=[],
            base_latent_id=str(ctx.get("base_latent_id") or ""),
            focal_clone_count=int(ctx.get("clone_count") or 0),
            grid_pair_count=int(ctx.get("grid_pair_count") or 0),
            ast_valid=bool(rec.get("ast_valid", True)),
            repair_report=report_text,
            upward_levels=int(ctx.get("upward_levels") or 0),
            downward_used=bool(ctx.get("down_latent_ids")),
            short_circuited=bool(ctx.get("short_circuited", False)),
            implicated_sub_nodes=list(ctx.get("implicated_sub_nodes") or []),
        )


__all__ = [
    "FocalLineDebugResult",
    "M3BSynthesisResult",
    "M3BTodoDepthPyramid",
    "MAX_ISOLATED_NODE_LINES",
    "TodoSlotSpec",
    "detect_missing_symbol_short_circuit",
    "find_open_todo_slots",
    "group_target_body_ast_blocks",
    "is_unimplemented_stub_function",
    "sanitize_generated_code",
]
