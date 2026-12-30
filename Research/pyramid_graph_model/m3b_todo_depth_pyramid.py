"""Phase 3 M3B ToDo-Depth Implementation Pyramid & Focal-Line 3D Debug Pyramid.

Implements:
  - AST `ToDo` slot discovery (`find_open_todo_slots`, `TodoSlotSpec`)
  - `M3BTodoDepthPyramid`:
      * `build_candidate_context_sections` harvesting 1-hop `co-node` contracts,
        RCG `CallableProfile`, `PartialSubNode`, `NegativeConstraint`, `M3A`
        diagnoses, and distinguishing failure witnesses into `Sections 1..K`
      * `synthesize_node` (`Way UP` `anchor_3d` relevance gating + `Way DOWN`
        level-by-level `ToDo` unfolding via `splice_isolated_todo_slot` and
        `M4` mechanical solver leaf dispatch + composer `sub_node` delegation check)
      * `run_focal_line_3d_debug_pyramid` (`O(1)` shared-prefix 48-layer KV base +
        `N` focal-line clones + `(L_i, E_j)` `N x M` 3D grid with `NO_OP` byte-identical
        preservation and upward/downward coupled-line reconciliation).

Strict PlanPlan lexical purity: uses ONLY `super_node`, `node`, `sub_node`, `co-node`.
"""

from __future__ import annotations

import ast
import builtins
import difflib
import inspect
import json
import os
import re
import sys
import textwrap
import time
import urllib.error
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
_RESEARCH_DIR = Path(os.path.dirname(str(_THIS_DIR)))
_REPO_ROOT = Path(os.path.dirname(str(_RESEARCH_DIR)))
_DEPS_DIR = Path(
    os.environ.get(
        "GRAPHMODEL_DEPS_DIR",
        str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs"),
    )
)
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_DEPS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from planplan_todo_submodules import (  # type: ignore[import-not-found]
    rank_todo_slots_easy_first,
    splice_isolated_todo_slot,
    sync_todo_return_placeholders,
)
from Research.pyramid_graph_model.lossless_trinity_pyramid import (
    LosslessMultiBasisPyramid,
    unified_down_instruction,
    unified_up_instruction,
)
from Research.pyramid_graph_model.rcg_input_certainty import (
    MultiAxisInputCertainty,
    infer_and_annotate_context_item,
    strip_certainty_header,
)
from Research.pyramid_graph_model.m3a_two_pass_ontology_pyramid import (
    OntologyNodeSpec,
    sanitize_planplan_text,
)
from Research.pyramid_graph_model.atomic_line_normalizer import normalize_to_atomic_lines
from Research.pyramid_graph_model.rcg_line_relational_graph import build_rcg_line_relational_graph
from Research.pyramid_graph_model.two_rcg_bridge import PlanPlanNodeSpec, TwoRCGBridge

MAX_ISOLATED_NODE_LINES = 185
_TODO_PREFIX_RE = re.compile(r"^\s*todo\s*:", re.IGNORECASE)
_BRANCH_NODES = (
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


def _strip_instruction_echo_lines(text: str) -> str:
    """Drop echoed `# INSTRUCTION: ...` comment spam emitted by latent generation."""
    return "\n".join(
        ln for ln in str(text or "").splitlines()
        if not ln.lstrip().startswith("# INSTRUCTION:")
    )


def is_unimplemented_stub_function(code_str: str, fn_name: str) -> bool:
    """Return True if `fn_name` is missing or its body has only docstrings/ToDo/pass/.../NotImplementedError/placeholders."""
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
    """Return unbound identifiers introduced by `after_code` that were not already unbound in `before_code`."""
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
    """Reject multi-element tuple returns when `signature` specifies a non-tuple return type (e.g. bool, list)."""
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


def _extract_defined_scope_vars(code_str: str) -> List[str]:
    """List parameter, import, and local variable identifiers defined in `code_str`."""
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
            hdr_mod = ast.Module(body=[ast.FunctionDef(name=n.name, args=n.args, body=[ast.Pass()], decorator_list=[], returns=n.returns)], type_ignores=[])
            ast.fix_missing_locations(hdr_mod)
            return ast.unparse(hdr_mod).splitlines()[0]
    return ""


def _parse_locked_def_header(locked_sig: str, fn_name: str) -> Optional[ast.FunctionDef]:
    """Parse a concrete `def <fn_name>(...)` signature into an AST FunctionDef, skipping `(...)` placeholders."""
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
    """Verify synthesized `fn_name` preserves parameter names/defaults from `locked_sig` without invented Token types."""
    locked_fn = _parse_locked_def_header(locked_sig, fn_name)
    if locked_fn is None:
        return True, ""
    norm_header = str(locked_sig or "").strip()
    if not norm_header.endswith(":"):
        norm_header = f"{norm_header}:"
    if "tuple" in norm_header.lower() and "Token" not in norm_header and re.search(r"\bToken\b", code_str):
        return False, norm_header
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
        # Internal non-public helpers may append trailing parameters with default values (e.g., `strict: bool = True`).
        if len(i_args) >= len(l_args) and i_args[: len(l_args)] == l_args:
            extra_pos_count = len(i_args) - len(l_args)
            extra_kw_ok = (len(i_kw) >= len(l_kw) and i_kw[: len(l_kw)] == l_kw)
            all_extra_kw_defaulted = all(
                d is not None for d in impl_fn.args.kw_defaults[len(l_kw) :]
            )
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
                            def_expr = n.args.defaults[idx_p - pos_def_offset] if idx_p >= pos_def_offset else ast.Constant(value=True)
                            ann_txt = f": {ast.unparse(a_obj.annotation)}" if a_obj.annotation is not None else ""
                            extra_needed.append(f"{a_obj.arg}{ann_txt} = {ast.unparse(def_expr)}")
                    for a_obj, kw_d in zip(n.args.kwonlyargs, n.args.kw_defaults):
                        if a_obj.arg not in locked_param_set and a_obj.arg in body_loads:
                            def_txt = ast.unparse(kw_d) if kw_d is not None else "True"
                            ann_txt = f": {ast.unparse(a_obj.annotation)}" if a_obj.annotation is not None else ""
                            extra_needed.append(f"{a_obj.arg}{ann_txt} = {def_txt}")
                    if "strict" in body_loads and "strict" not in locked_param_set and not any(
                        x.startswith("strict") for x in extra_needed
                    ):
                        extra_needed.append("strict: bool = True")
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
    """Output of the Local-to-Global + Downward Repair Report 3D Debug Pyramid."""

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


@dataclass
class M3BSynthesisResult:
    """Result of `M3BTodoDepthPyramid.synthesize_node`."""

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


def _handle_id(handle: Any, fallback: str = "lat_0") -> str:
    if isinstance(handle, dict):
        return str(handle.get("latent_id") or handle.get("id") or fallback)
    return str(getattr(handle, "latent_id", None) or getattr(handle, "id", None) or fallback)


def _strip_code_fences(raw_text: str) -> str:
    txt = str(raw_text or "").strip()
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", txt, flags=re.S | re.I)
    if fenced:
        return max(fenced, key=len).strip()
    return txt


def _is_valid_single_line_python(stmt: str) -> bool:
    """Return True if `stmt` parses cleanly as a single Python line or compound header."""
    st = str(stmt or "").strip()
    if not st:
        return False
    if st.startswith("@"):
        try:
            ast.parse(f"{st}\ndef _dummy():\n    pass\n")
            return True
        except SyntaxError:
            return False
    try:
        ast.parse(st)
        return True
    except SyntaxError:
        pass
    if st.endswith(":"):
        for prefix in ("", "if True:\n    pass\n"):
            try:
                ast.parse(f"{prefix}{st}\n    pass\n")
                return True
            except SyntaxError:
                continue
    return False


def _sanitize_focal_replace_line(raw_verdict: str, orig_line: str) -> Optional[str]:
    """Extract a single clean replacement Python line from a Focal-3D verdict, or None."""
    txt = str(raw_verdict or "").strip()
    if not txt:
        return None
    upper_txt = txt.upper()
    if upper_txt.startswith("NO_OP") or upper_txt.startswith("DELETE_LINE"):
        return None

    with_matches = list(re.finditer(r"(?im)^\s*(?:replace\s+)?with\s*:", txt))
    if with_matches:
        txt = txt[with_matches[-1].end() :].strip()
        if not txt:
            return None

    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", txt, flags=re.S | re.I)
    if fenced:
        txt = fenced[-1].strip()
    else:
        m_open = re.search(r"(?im)^[ \t]*```(?:python|py)?[ \t]*\r?\n", txt)
        if m_open is not None:
            txt = txt[m_open.end() :]
            txt = re.sub(r"(?:^|\r?\n)[ \t]*`{1,3}[ \t]*$", "", txt).strip()

    orig_stripped = str(orig_line or "").strip()
    orig_indent = orig_line[: len(orig_line) - len(orig_line.lstrip(" \t"))] if orig_line else ""
    orig_single_ok = _is_valid_single_line_python(orig_stripped)

    for raw_ln in txt.splitlines():
        cand = raw_ln.strip()
        if not cand or cand.startswith("```"):
            continue
        for pat in (
            r"(?i)^\s*REPLACE_LINE\s*:\s*",
            r"(?i)^\s*(?:Line\s+\d+|L\d+)\s*:\s*",
            r"(?i)^\s*(?:replace\s+)?with\s*:\s*",
        ):
            cand = re.sub(pat, "", cand).strip()
        if len(cand) >= 2 and cand.startswith("`") and cand.endswith("`"):
            cand = cand[1:-1].strip()
        if not cand or cand.startswith("```"):
            continue
        if cand.upper().startswith(("NO_OP", "DELETE_LINE")):
            return None
        if re.match(
            r"(?i)^(?:here\s+is|the\s+fixed|fixed\s+line|corrected\s+line|replacement|note|reason|explanation)\b",
            cand,
        ) and cand.endswith(":"):
            continue
        if not _is_valid_single_line_python(cand):
            if orig_single_ok or not cand.endswith((",", "(", "[", "{", ")", "]", "}")):
                continue
        if cand == orig_stripped:
            return None
        return f"{orig_indent}{cand}" if orig_indent else cand
    return None


_TRANSIENT_HTTP_CODES = frozenset({429, 502, 503, 504, 520, 522, 524})


def _retry_transient_backend_call(fn: Callable[[], Any], max_retries: int = 3) -> Any:
    """Retry transient HTTP gateway/timeout errors with exponential backoff."""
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
    return dict(_retry_transient_backend_call(lambda: backend.generate(**kwargs)))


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


def _extract_callable_body_for_slot(fn_code: str, fn_name: str) -> Optional[str]:
    """Extract dedented body statements from a generated/mechanically-solved function."""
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
    if isinstance(item, (OntologyNodeSpec, PlanPlanNodeSpec)):
        meta = getattr(item, "metadata", None) or {}
        if isinstance(meta, dict) and meta.get("oop_role") == "method" and meta.get("oop_method_name"):
            m_nm = str(meta["oop_method_name"]).strip()
            sig = getattr(item, "signature", "") or getattr(item, "contract_signature", "") or f"def {m_nm}(self, ...):"
            return m_nm, sig
        sig = getattr(item, "signature", "") or getattr(item, "contract_signature", "") or f"def {item.name}(...):"
        return item.name, sig
    if isinstance(item, dict):
        meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        if meta.get("oop_role") == "method" and meta.get("oop_method_name"):
            m_nm = str(meta["oop_method_name"]).strip()
            sig = str(item.get("signature") or item.get("contract_signature") or f"def {m_nm}(self, ...):")
            return m_nm, sig
        nm = str(item.get("name", ""))
        sig = str(item.get("signature") or item.get("contract_signature") or f"def {nm}(...):")
        return nm, sig
    txt = str(item).strip()
    if txt.startswith("# method of ") and ": def " in txt:
        txt = txt.split(": ", 1)[1].strip()
    m = re.match(r"(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", txt)
    if m:
        return m.group(1), txt
    return txt, f"def {txt}(...):"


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


def _prune_redefined_dependencies(code_str: str, target_name: str, forbidden_defs: Set[str]) -> str:
    """Strip `from __future__` imports and duplicate top-level def/class blocks for verified dependencies."""
    if not code_str.strip():
        return code_str
    try:
        tree = ast.parse(code_str)
    except SyntaxError:
        return code_str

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


def _find_forbidden_ancestor_calls(
    code_str: str,
    forbidden_ancestors: Sequence[str],
    own_name: str = "",
) -> Set[str]:
    """Return forbidden unbuilt super_node or later-wave symbols directly called via ast.Name."""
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


def _find_target_function_line_range(
    code_str: str,
    effective_fn_name: str,
    fallback_fn_name: str = "",
    owner_class: str = "",
) -> Optional[Tuple[int, int]]:
    """Return 1-indexed `(start_ln, end_ln)` for the target function/method AST body."""
    src = str(code_str or "")
    if not src.strip():
        return None
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None

    target_names: List[str] = []
    for cand in (str(effective_fn_name or "").strip(), str(fallback_fn_name or "").strip()):
        if cand and cand not in target_names:
            target_names.append(cand)
    if not target_names:
        return None

    fn_types = (ast.FunctionDef, ast.AsyncFunctionDef)
    matched: Optional[ast.FunctionDef | ast.AsyncFunctionDef] = None
    cls_name = str(owner_class or "").strip()

    if cls_name:
        for tname in target_names:
            for stmt in tree.body:
                if isinstance(stmt, ast.ClassDef) and stmt.name == cls_name:
                    for c_stmt in stmt.body:
                        if isinstance(c_stmt, fn_types) and c_stmt.name == tname:
                            matched = c_stmt
                            break
                    if matched is not None:
                        break
            if matched is not None:
                break

    if matched is None:
        for tname in target_names:
            for stmt in tree.body:
                if isinstance(stmt, fn_types) and stmt.name == tname:
                    matched = stmt
                    break
            if matched is not None:
                break

    if matched is None:
        for tname in target_names:
            for node in ast.walk(tree):
                if isinstance(node, fn_types) and node.name == tname:
                    matched = node
                    break
            if matched is not None:
                break

    if matched is None:
        return None
    start_ln = int(matched.lineno)
    end_ln = int(getattr(matched, "end_lineno", None) or start_ln)
    if end_ln > start_ln:
        return (start_ln + 1, end_ln)
    return (start_ln, end_ln)


def _collect_docstring_linenos(code_str: str) -> Set[int]:
    """Return 1-indexed line numbers belonging to module/class/function docstrings."""
    doc_lines: Set[int] = set()
    try:
        tree = ast.parse(str(code_str or ""))
    except SyntaxError:
        return doc_lines
    containers: List[Any] = [tree]
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            containers.append(node)
    for owner in containers:
        body = getattr(owner, "body", None) or []
        if body:
            first = body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                s_ln = int(first.lineno)
                e_ln = int(getattr(first, "end_lineno", None) or s_ln)
                doc_lines.update(range(s_ln, e_ln + 1))
    return doc_lines


class M3BTodoDepthPyramid:
    """Symmetry-matched Pyramid code implementation & Focal-Line 3D debug engine."""

    def __init__(
        self,
        *,
        code_generator_hook: Optional[Callable[..., str]] = None,
        line_delta_hook: Optional[Callable[..., str]] = None,
        section_size: int = 480,
        recurrent_steps: int = 3,
        distractor_sim_threshold: float = 0.12,
        enable_atomic_normalizer: bool = True,
        atomic_normalizer_mode: str = "targeted",
    ) -> None:
        self.code_generator_hook = code_generator_hook
        self.line_delta_hook = line_delta_hook
        self.section_size = max(160, int(section_size))
        self.recurrent_steps = max(1, int(recurrent_steps))
        self.distractor_sim_threshold = float(distractor_sim_threshold)
        self.enable_atomic_normalizer = bool(enable_atomic_normalizer)
        self.atomic_normalizer_mode = str(atomic_normalizer_mode or "targeted")

    @staticmethod
    def _is_class_only_exception_ast(tree: ast.Module) -> bool:
        """Return True if *tree* defines only exception classes without function/method bodies."""
        has_exc_class = False
        for stmt in tree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            if not isinstance(stmt, ast.ClassDef):
                return False
            if any(isinstance(cstmt, (ast.FunctionDef, ast.AsyncFunctionDef)) for cstmt in stmt.body):
                return False
            base_names: List[str] = []
            for b in stmt.bases:
                if isinstance(b, ast.Name):
                    base_names.append(b.id)
                elif isinstance(b, ast.Attribute):
                    base_names.append(b.attr)
            is_exc_cls = stmt.name.endswith(("Error", "Exception")) or any(
                bn.endswith(("Error", "Exception")) or bn in ("Exception", "BaseException") for bn in base_names
            )
            if not is_exc_cls:
                return False
            has_exc_class = True
        return has_exc_class

    @classmethod
    def _safe_normalize_to_atomic_lines(cls, code_str: str, *, mode: str = "strict") -> str:
        """Normalize *code_str*, skipping class-only exceptions in targeted mode and falling back on errors."""
        raw = str(code_str or "")
        if not raw.strip():
            return raw
        try:
            tree = ast.parse(raw)
        except SyntaxError:
            return raw
        mode_norm = str(mode or "strict").strip().lower()
        if mode_norm == "targeted" and cls._is_class_only_exception_ast(tree):
            return raw
        try:
            norm = normalize_to_atomic_lines(raw, mode=mode)
            ast.parse(norm)
            return norm
        except Exception:
            return raw

    @staticmethod
    def _is_exception_node_spec(node: Any) -> Tuple[bool, str]:
        """Detect whether *node* declares a simple custom exception class and return (is_exc, base_name)."""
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
        """Format a co_node_contracts entry, distinguishing raises_exception vs producer->consumer rules."""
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
        """Format node inputs/outputs list into concise `name (type): description` lines."""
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
        """Extract signature header and 1-line docstring for *target_leaf* from Python source."""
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
        """Harvest dependency signature & 1-line summary from synthesized_code, ontology_nodes, or RCG circuit."""
        dep_s = str(dep_ref or "").strip()
        dep_leaf = dep_s.split(".")[-1].strip()
        sig_found = ""
        doc_found = ""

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
                ont_node.get("summary") or ont_node.get("definition")
                if isinstance(ont_node, dict)
                else (getattr(ont_node, "summary", "") or getattr(ont_node, "definition", ""))
            )
            if not sig_found and o_sig:
                sig_found = str(o_sig).strip()
            if not doc_found and o_sum:
                doc_found = str(o_sum).strip().splitlines()[0].strip()

        circuit = getattr(bridge, "circuit", None) if bridge is not None else None
        if circuit is not None and (not sig_found or not doc_found):
            for cid in dict.fromkeys([dep_s, f"node::{dep_s}", dep_leaf, f"node::{dep_leaf}"]):
                hdr = circuit.headers.get(cid)
                if hdr is None:
                    continue
                meta = dict(getattr(hdr, "metadata", {}) or {})
                c_sig = str(meta.get("signature") or meta.get("contract_signature") or "").strip()
                c_sum = str(meta.get("summary") or meta.get("definition") or getattr(hdr, "anchor_summary", "") or "").strip()
                if not c_sig and isinstance(meta.get("callable_profiles"), list) and meta["callable_profiles"]:
                    prof0 = meta["callable_profiles"][0]
                    if isinstance(prof0, dict):
                        c_sig = str(prof0.get("signature") or prof0.get("contract_signature") or "").strip()
                        c_sum = c_sum or str(prof0.get("summary") or prof0.get("description") or "").strip()
                if not sig_found and c_sig:
                    sig_found = c_sig
                if not doc_found and c_sum:
                    doc_found = c_sum.splitlines()[0].strip()
            if not sig_found:
                rc_map = getattr(circuit, "received_context", None) or {}
                for rc in rc_map.values():
                    if not isinstance(rc, dict):
                        continue
                    for prof in rc.get("inherited_callable_profiles", []) or []:
                        if isinstance(prof, dict) and str(prof.get("name") or prof.get("symbol") or "") == dep_leaf:
                            sig_found = str(prof.get("signature") or prof.get("contract_signature") or "").strip()
                            if not doc_found and prof.get("summary"):
                                doc_found = str(prof["summary"]).strip().splitlines()[0].strip()
                            break
                    if sig_found:
                        break

        if not sig_found and stub_map:
            sig_found = str(stub_map.get(dep_leaf) or stub_map.get(dep_s) or "").strip()

        if sig_found and doc_found:
            return f"- {dep_s}: {sig_found} — {doc_found}"
        if sig_found:
            return f"- {dep_s}: {sig_found}"
        if doc_found:
            return f"- {dep_s}: {doc_found}"
        return f"- {dep_s}"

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
        """Build explicit NODE CONTRACT & CO-NODE ALIGNMENT prompt block from M3A contracts & dependencies."""
        node_name = str(getattr(node, "name", "") or "")
        lines: List[str] = [
            "FUNCTION INTERFACE & RELATED CONTRACTS:",
            f"signature: {node_sig} (kind={node_kind})",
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
                lines.append("  " + cls._harvest_dependency_line(
                    str(dep),
                    ontology_nodes=ontology_nodes,
                    synthesized_code=synthesized_code,
                    bridge=bridge,
                    stub_map=stub_map,
                ))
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
        """Optionally prepend bridge front-door notes/definitions and merge live latent IDs."""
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
                res = attach_fn(
                    prompt_text,
                    backend=backend,
                    exclude_node_ids=list(exclude_node_ids),
                )
            except TypeError:
                try:
                    res = attach_fn(prompt_text, backend)
                except Exception:
                    return prompt_text, merged_ids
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
        elif isinstance(res, tuple) and len(res) >= 1:
            if isinstance(res[0], str) and res[0].strip():
                if prompt_text and prompt_text not in res[0]:
                    header = _hdr_prefix(res[0])
                    enriched_text = f"{header}{res[0].rstrip()}\n\n{prompt_text}"
                else:
                    enriched_text = res[0]
            if len(res) >= 2 and isinstance(res[1], (list, tuple)):
                extra_ids = [str(x).strip() for x in res[1] if str(x).strip()]
        elif isinstance(res, str) and res.strip():
            if prompt_text and prompt_text not in res:
                header = _hdr_prefix(res)
                enriched_text = f"{header}{res.rstrip()}\n\n{prompt_text}"
            else:
                enriched_text = res

        for lid in extra_ids:
            if lid not in merged_ids:
                merged_ids.append(lid)
        return enriched_text, merged_ids

    def build_candidate_context_sections(
        self,
        node: OntologyNodeSpec | PlanPlanNodeSpec,
        bridge: TwoRCGBridge,
        extra_context_sections: Sequence[str] = (),
        direct_sub_nodes: Sequence[Any] = (),
        one_hop_conode_stubs: Sequence[str] = (),
        failure_witnesses: Sequence[str] = (),
    ) -> Tuple[str, List[str]]:
        """Build `Section 0` target anchor and `Sections 1..K` candidate RCG/solver slots."""
        node_name = node.name
        node_kind = getattr(node, "kind", None) or getattr(node, "designation", "function")
        is_exc, exc_base = self._is_exception_node_spec(node)
        default_sig = f"class {node_name}({exc_base}):" if is_exc else f"def {node_name}(...):"
        node_sig = getattr(node, "signature", "") or getattr(node, "contract_signature", "") or default_sig
        node_sum = getattr(node, "summary", "") or getattr(node, "definition", "")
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

        # Harvest RCG debugging & 5-solver telemetry from bridge & circuit headers.
        candidate_ids = [node.node_id, f"node::{node_name}", f"super::{node_name}"] + conode_ids
        seen_telemetry: Set[str] = set()
        circuit = getattr(bridge, "circuit", None)
        if circuit is not None:
            for cid in candidate_ids:
                hdr = circuit.headers.get(cid)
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
                                raw_sections.append((txt, None))
                if hasattr(circuit, "_load_deep_for_node"):
                    for payload in circuit._load_deep_for_node(cid):
                        p_txt = sanitize_planplan_text(f"RCGDeep ({node_name}): {json.dumps(payload, sort_keys=True)}")
                        if p_txt not in seen_telemetry:
                            seen_telemetry.add(p_txt)
                            raw_sections.append((p_txt, None))

            # Collect neg::* falsifiers & neg::diag::* headers linked to node_id / node_name
            for hid, hdr in circuit.headers.items():
                if not hid.startswith("neg::"):
                    continue
                meta = dict(getattr(hdr, "metadata", {}) or {})
                t_nid = str(meta.get("target_node_id") or "")
                t_sym = str(meta.get("target_symbol") or "")
                if t_nid in candidate_ids or t_sym == node_name or node.node_id in hid or node_name in hid:
                    tag = "M3ADiagnosis" if hid.startswith("neg::diag::") else "NegativeConstraint"
                    txt = sanitize_planplan_text(f"{tag} ({node_name}) {hid}: {json.dumps(meta, sort_keys=True)}")
                    if txt not in seen_telemetry:
                        seen_telemetry.add(txt)
                        raw_sections.append((txt, None))

            # Harvest propagated relational context from ActiveRCGCircuit.received_context
            rc_map = getattr(circuit, "received_context", None) or {}
            seen_rc_texts: Set[str] = {t for t, _ in raw_sections}
            for cid in dict.fromkeys(candidate_ids):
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
            ann_txt, cert = infer_and_annotate_context_item(
                raw_txt,
                focal_node_id=node.node_id,
                circuit=circuit,
                default_source_kind=def_kind,
                active_contract_text=section_0,
            )
            sections.append(ann_txt)
            section_certs.append(cert)
        self._last_section_certainties = section_certs

        return section_0, sections

    def synthesize_node(
        self,
        node: OntologyNodeSpec | PlanPlanNodeSpec,
        backend: Any,
        bridge: TwoRCGBridge,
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
        """Synthesize an isolated `20-40`-line node via Way UP `anchor_3d` + Way DOWN `ToDo` slots."""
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
                node_id=node.node_id,
                symbol_name=node.name,
                code=clean_exc_code,
                ast_valid=True,
                open_slots_remaining=0,
                todo_rounds_used=0,
                amplified_sections=[],
                damped_sections=[],
                relevance_gains={},
                latent_gains={},
                downward_slot_latent_ids=[],
                mechanical_solved_slots=[],
                delegated_sub_nodes=[],
                bypassed_sub_nodes=[],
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
                node_id=node.node_id,
                symbol_name=node.name,
                code=clean_cls_code,
                ast_valid=True,
                open_slots_remaining=0,
                todo_rounds_used=0,
                amplified_sections=[],
                damped_sections=[],
                relevance_gains={},
                latent_gains={},
                downward_slot_latent_ids=[],
                mechanical_solved_slots=[],
                delegated_sub_nodes=[],
                bypassed_sub_nodes=[],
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

        # ---- Way UP (`anchor_3d` Relevance-Filtering Pyramid) ----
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

        amplified_sections: List[str] = []
        damped_sections: List[str] = []
        surviving_ev_ids: List[str] = []
        latent_gains: Dict[str, float] = {apex_id: 1.5}

        section_certs = list(getattr(self, "_last_section_certainties", []) or [])
        for j, sec_txt in enumerate(cand_sections):
            raw_gain = float(up_res.relevance_gains.get(f"0<-{j}", 0.0))
            cert_j = section_certs[j] if j < len(section_certs) else None
            if cert_j is not None and raw_gain > 0.05:
                gain = round(raw_gain * cert_j.attention_gain, 6)
                if cert_j.composite_u >= 0.90:
                    gain = max(gain, round(cert_j.attention_gain, 6))
            else:
                gain = raw_gain
            up_res.relevance_gains[f"0<-{j}"] = gain
            pair_h = up_res.pairwise_grid_handles.get((0, j))
            is_node_conode_contract = (
                (cert_j is not None and cert_j.source_kind == "conode_contract" and strip_certainty_header(sec_txt).startswith("co_node_contract"))
                or strip_certainty_header(sec_txt).startswith("co_node_contract")
            )
            if is_node_conode_contract and gain < 1.0:
                gain = 1.0
                up_res.relevance_gains[f"0<-{j}"] = gain
            if pair_h is not None:
                latent_gains[_handle_id(pair_h)] = gain
            if gain >= 1.0:
                amplified_sections.append(sec_txt)
                if pair_h is not None:
                    surviving_ev_ids.append(_handle_id(pair_h))
            elif gain <= 0.05:
                damped_sections.append(sec_txt)

        # ---- Way DOWN (`1 -> 2 -> 4` ToDo Logical Indentation Depth) ----
        node_lid = str(getattr(node, "latent_id", "") or "").strip()
        extra_grounding: List[str] = []
        if node_lid:
            latent_gains.setdefault(node_lid, 1.2)
            extra_grounding.append(node_lid)
        for glid in list(grounding_latent_ids)[:3]:
            g_str = str(glid or "").strip()
            if g_str:
                latent_gains.setdefault(g_str, 1.0)
                if g_str not in extra_grounding:
                    extra_grounding.append(g_str)

        cond_ids: List[str] = []
        for cid in [apex_id] + extra_grounding + surviving_ev_ids:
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
        node_kind = str(getattr(node, "kind", "") or getattr(node, "designation", "function")).lower()
        node_meta = getattr(node, "metadata", None) or {}
        node_meta_dict = node_meta if isinstance(node_meta, dict) else {}
        oop_role = str(node_meta_dict.get("oop_role") or "").strip()
        oop_owner_class = str(node_meta_dict.get("oop_owner_class") or "").strip()
        oop_method_name = str(node_meta_dict.get("oop_method_name") or "").strip()
        oop_component_class = str(node_meta_dict.get("oop_component_class") or "").strip()
        effective_fn_name = (oop_method_name or node.name) if (oop_role == "method" and oop_owner_class) else node.name

        for sym in extra_forbidden_symbols:
            s_clean = str(sym or "").strip()
            if s_clean:
                forbidden_defs.add(s_clean)
        for sym in forbidden_unbuilt_ancestors:
            s_clean = str(sym or "").strip()
            if s_clean:
                forbidden_defs.add(s_clean)
        forbidden_defs.discard(node.name)
        forbidden_defs.discard(effective_fn_name)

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
            and (
                oop_role == "method"
                or node_kind in ("helper", "leaf", "sub_node", "method")
            )
            and not direct_sub_nodes
        )
        if is_exc_node:
            role_guidance = (
                f"Target is an exception class. Output ONLY `class {node.name}({exc_base}):` "
                "(at most 4 lines, optional 1-line docstring plus `pass`, no `def`, and no placeholder docstrings)."
            )
        elif oop_role == "method" and oop_owner_class and is_scoped_leaf_helper:
            role_guidance = (
                f"Target `{node.name}` is a focused leaf helper method on `class {oop_owner_class}` (`def {effective_fn_name}(self, ...):`). "
                f"Implement ONLY this single helper's narrow responsibility matching `{node_sig}` and its exact return shape "
                "(concise standard-library Python; use only standard Python library imports placed at the top and omit optional typing pragma imports). "
                "Do NOT re-implement sibling helpers or the full enclosing pipeline/loop inside this helper. "
                f"Call other methods of `{oop_owner_class}` via `self.<method>(...)` only if listed in dependencies, "
                "never define extra top-level functions or classes, and never leave bare `pass` or `...` stub bodies."
            )
        elif oop_role == "method" and oop_owner_class:
            role_guidance = (
                f"Target `{node.name}` is a method of `class {oop_owner_class}` (`def {effective_fn_name}(self, ...):`). "
                f"Output ONLY `def {effective_fn_name}(self, ...):` matching `{node_sig}` "
                "(concise standard-library Python; use only standard Python library imports placed at the top and omit optional typing pragma imports). "
                f"Call already-implemented methods of `{oop_owner_class}` via `self.<method>(...)` instead of re-implementing them, "
                "never define extra top-level functions or classes, and never leave bare `pass` or `...` stub bodies."
            )
        elif oop_role == "thin_wrapper" and oop_component_class:
            role_guidance = (
                f"Target `{node.name}` is a thin public wrapper over `class {oop_component_class}` (already defined above with its verified methods). "
                f"Output ONLY `def {node.name}(...):` matching `{node_sig}`: create `comp = {oop_component_class}()` and delegate cleanly "
                f"to `comp.<method>(...)` (use only standard Python library imports placed at the top and omit optional typing pragma imports; "
                f"never redefine `{oop_component_class}` or its methods, and never leave bare `pass` or `...`)."
            )
        elif is_scoped_leaf_helper:
            role_guidance = (
                f"Target `{node.name}` is a focused leaf helper function. "
                f"Output ONLY `def {node.name}(...):` implementing this single helper's narrow responsibility matching `{node_sig}` and its exact return shape "
                "(concise standard-library Python; use only standard Python library imports placed at the top and omit optional typing pragma imports). "
                "Do NOT re-implement sibling helpers or the full enclosing pipeline/loop inside this helper. "
                "Implement full working logic directly (or use triple-quoted `\"\"\"ToDo: ...\"\"\"` placeholder docstrings for unfinished branches — "
                "never leave bare `pass` or `...` stub bodies, and never redefine already-verified functions)."
            )
        else:
            role_guidance = (
                f"Output ONLY the single target function `{node.name}` (concise standard-library Python; you may use "
                f"small private helper functions inside `{node.name}` when helpful for structuring complex logic; "
                "use only standard Python library imports placed at the top and omit optional typing pragma imports; "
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
        stubs_block = ""
        if one_hop_stubs:
            stubs_block = "Available verified helper signatures:\n" + "\n".join(str(s).strip() for s in one_hop_stubs if str(s).strip()) + "\n"
        spec_ctx_items = [
            s for s in amplified_sections
            if not strip_certainty_header(s).startswith(
                ("co_node_stub", "co_node_contract", "related_signature", "related_contract", "CallableProfile", "NegativeConstraint", "M3ADiagnosis", "FailureWitness", "RCGDeep")
            )
        ]
        if not spec_ctx_items and extra_context_sections:
            spec_ctx_items = [str(s).strip() for s in extra_context_sections if str(s).strip()]
        else:
            for ex_s in extra_context_sections:
                ex_clean = str(ex_s).strip()
                if ex_clean and not any(ex_clean[:120] in cur_s for cur_s in spec_ctx_items):
                    spec_ctx_items.append(ex_clean)
        spec_ctx_block = ""
        if spec_ctx_items:
            spec_hdr = (
                "Relevant specification notes (implement ONLY the narrow part belonging to this helper; "
                "do NOT absorb rules handled by sibling helpers or the caller):\n"
                if is_scoped_leaf_helper
                else "Relevant specification notes:\n"
            )
            spec_ctx_block = spec_hdr + "\n".join(s[:2400] for s in spec_ctx_items[:3]) + "\n"
        witness_block = ""
        if failure_witnesses:
            witness_block = "Known failing test cases to fix:\n" + "\n".join(f"- {fw}" for fw in list(failure_witnesses)[:4]) + "\n"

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
                    amplified_sections=amplified_sections,
                )
            else:
                step0_gen_prompt, step0_gen_lids = self._apply_front_door_context(
                    bridge,
                    step0_prompt,
                    cond_ids,
                    backend,
                    exclude_node_ids=[node.node_id],
                )
                gen0 = _call_generate(
                    backend,
                    system=(
                        "You are writing clean, self-contained Python code for a single function or method. "
                        "Output ONLY valid executable Python code for the target symbol (use only standard Python library imports "
                        "placed at the top; omit optional typing pragma imports and never leave bare `pass` stubs for functions), "
                        "without prose or explanations."
                    ),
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
                        system=(
                            "You are writing clean, self-contained Python code for a single function or method. "
                            "Output ONLY valid executable Python code for the target symbol (use only standard Python library imports "
                            "placed at the top; omit optional typing pragma imports and never leave bare `pass` stubs for functions), "
                            "without prose or explanations."
                        ),
                        latent_ids=step0_gen_lids,
                        prompt=step0_gen_prompt,
                        max_tokens=1536,
                        latent_gains=latent_gains,
                        ast_grammar_mode=False,
                        required_symbols=[effective_fn_name],
                        temperature=max(0.2, eff_temp),
                    )
                    raw_skel = str(gen0_fb.get("text", ""))

            stripped_skel = _prune_redefined_dependencies(_strip_code_fences(raw_skel), effective_fn_name, forbidden_defs)
            if oop_role == "method" and oop_owner_class and effective_fn_name not in _extract_defined_names(stripped_skel):
                stripped_skel = _unwrap_method_from_owner_class(stripped_skel, oop_owner_class, effective_fn_name)
            current_code = stripped_skel if is_exc_node else sync_todo_return_placeholders(stripped_skel)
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
        if not is_exc_node and self.code_generator_hook is None and not find_open_todo_slots(current_code):
            try:
                _t = ast.parse(current_code)
                for _fn in _t.body:
                    if isinstance(_fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and _fn.name == effective_fn_name:
                        _non_doc = [
                            s for s in _fn.body
                            if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
                        ]
                        _is_not_impl = (
                            len(_non_doc) == 1
                            and isinstance(_non_doc[0], ast.Raise)
                            and (
                                (isinstance(_non_doc[0].exc, ast.Name) and _non_doc[0].exc.id == "NotImplementedError")
                                or (
                                    isinstance(_non_doc[0].exc, ast.Call)
                                    and isinstance(_non_doc[0].exc.func, ast.Name)
                                    and _non_doc[0].exc.func.id == "NotImplementedError"
                                )
                            )
                        )
                        if len(_non_doc) == 1 and (
                            isinstance(_non_doc[0], ast.Pass)
                            or (isinstance(_non_doc[0], ast.Expr) and isinstance(_non_doc[0].value, ast.Constant) and _non_doc[0].value.value is Ellipsis)
                            or _is_not_impl
                        ):
                            _lines = current_code.splitlines()
                            _ln = int(_non_doc[0].lineno)
                            _indent = " " * int(getattr(_non_doc[0], "col_offset", 4))
                            _lines[_ln - 1] = f'{_indent}"""ToDo: implement {effective_fn_name} completely per specification"""'
                            current_code = sync_todo_return_placeholders(
                                "\n".join(_lines) + ("\n" if current_code.endswith("\n") else "")
                            )
                        break
            except SyntaxError:
                pass
        downward_slot_lids: List[str] = []
        mechanical_solved_slots: List[str] = []
        rounds_used = 0
        examples_list = list(worked_examples or [])

        for depth_round in range(1, max(1, int(max_todo_depth)) + 1):
            open_slots = find_open_todo_slots(current_code)
            if not open_slots:
                break
            rounds_used += 1
            ranked_slots = rank_todo_slots_easy_first(current_code, open_slots)
            mix_ops = [
                {
                    "role": f"m3b_down_d{depth_round}_slot{k}",
                    "instruction": unified_down_instruction("code_implementation.m3b_down", f"d{depth_round}_slot{k}"),
                    "inputs": [apex_id, section0_id] + surviving_ev_ids[:2],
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

                # Re-locate live span in `current_code` after prior splices in this round.
                live_slots = find_open_todo_slots(current_code)
                live_slot = next(
                    (
                        s
                        for s in live_slots
                        if s.enclosing_fn == slot.enclosing_fn and s.contract == slot.contract
                    ),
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
                            latent_ids=[slot_lid] + surviving_ev_ids + extra_grounding,
                            latent_gains=slot_gains,
                            prompt=slot_prompt,
                            temperature=eff_temp,
                            amplified_sections=amplified_sections,
                        )
                    else:
                        eff_slot_prompt, eff_slot_lids = self._apply_front_door_context(
                            bridge,
                            slot_prompt,
                            [slot_lid] + surviving_ev_ids + extra_grounding,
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

                def _slot_needs_retry(cand_txt: str, p_name: str) -> bool:
                    if not cand_txt.strip():
                        return True
                    if any(mk in cand_txt for mk in ("placeholder_", "Pending ToDo skeleton", "return_placeholder")):
                        return True
                    wrapped_probe = (
                        cand_txt
                        if f"def {p_name}" in cand_txt
                        else f"def {p_name}():\n" + textwrap.indent(textwrap.dedent(cand_txt), "    ")
                    )
                    try:
                        ast.parse(wrapped_probe)
                    except SyntaxError:
                        return True
                    if find_open_todo_slots(wrapped_probe):
                        return True
                    return is_unimplemented_stub_function(wrapped_probe, p_name)

                cleaned_slot = _strip_instruction_echo_lines(_strip_code_fences(slot_snippet or ""))
                fn_leaf = live_slot.enclosing_fn.split(".")[-1]
                probe_name = fn_leaf if (fn_leaf and fn_leaf != "<module>") else effective_fn_name
                if _slot_needs_retry(cleaned_slot, probe_name) and self.code_generator_hook is None:
                    retry_prompt = (
                        f"Target name: {node.name}\nPlaceholder slot: {live_slot.slot_id}\n"
                        f"Signature: {node_sig}\nPurpose: {node_sum}\n"
                        f"{contract_alignment_block}{forbidden_anc_block}{stubs_block}{spec_ctx_block}{witness_block}"
                        f"Enclosing function: {live_slot.enclosing_fn}\nBranch requirement: {live_slot.contract}\n"
                        f"Write complete executable Python implementing {effective_fn_name} "
                        f"(either the full `def {effective_fn_name}(...): ...` function or replacement body statements; "
                        "NEVER bare `pass`, placeholder `\"\"\"ToDo: ...\"\"\"` docstrings, or `placeholder_*` variables).\n"
                        f"Current function code:\n{current_code}\n"
                    )
                    eff_retry_prompt, eff_retry_lids = self._apply_front_door_context(
                        bridge,
                        retry_prompt,
                        [slot_lid] + surviving_ev_ids + extra_grounding,
                        backend,
                        exclude_node_ids=[node.node_id],
                    )
                    gen_slot_fb = _call_generate(
                        backend,
                        system=(
                            f"You are writing clean, self-contained Python code for `{effective_fn_name}`. "
                            "Output ONLY valid executable Python statements without prose, explanations, "
                            "placeholder `\"\"\"ToDo: ...\"\"\"` docstrings, `placeholder_*` names, or `# INSTRUCTION:` comments."
                        ),
                        latent_ids=eff_retry_lids,
                        prompt=eff_retry_prompt,
                        max_tokens=1024,
                        latent_gains=slot_gains,
                        ast_grammar_mode=False,
                        temperature=max(0.25, eff_temp),
                    )
                    cleaned_slot = _strip_instruction_echo_lines(_strip_code_fences(str(gen_slot_fb.get("text", ""))))
                full_cand_accepted = False
                if fn_leaf and fn_leaf != "<module>":
                    try:
                        _st = ast.parse(cleaned_slot)
                        if any(
                            isinstance(_n, (ast.FunctionDef, ast.AsyncFunctionDef)) and _n.name == fn_leaf
                            for _n in _st.body
                        ):
                            _pruned_full = _prune_redefined_dependencies(cleaned_slot, effective_fn_name, forbidden_defs)
                            if (
                                fn_leaf == effective_fn_name
                                and effective_fn_name in _extract_defined_names(_pruned_full)
                                and not find_open_todo_slots(_pruned_full)
                                and "placeholder_" not in _pruned_full
                                and not is_unimplemented_stub_function(_pruned_full, effective_fn_name)
                            ):
                                current_code = sync_todo_return_placeholders(_pruned_full)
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
                        "Output ONLY valid executable Python (use only standard Python library imports placed at the top; "
                        "omit optional typing pragma imports and never leave incomplete stub bodies), without prose or explanations."
                    ),
                    latent_ids=eff_cryst_lids,
                    prompt=eff_cryst_prompt,
                    max_tokens=1024,
                    latent_gains=latent_gains,
                    ast_grammar_mode=False,
                    required_symbols=[effective_fn_name],
                    temperature=cryst_temp,
                )
                cand_cryst = sync_todo_return_placeholders(
                    _prune_redefined_dependencies(
                        _strip_instruction_echo_lines(_strip_code_fences(str(gen_cryst.get("text", "")))),
                        effective_fn_name,
                        forbidden_defs,
                    )
                )
                if oop_role == "method" and oop_owner_class and effective_fn_name not in _extract_defined_names(cand_cryst):
                    cand_cryst = _unwrap_method_from_owner_class(cand_cryst, oop_owner_class, effective_fn_name)
                try:
                    ast.parse(cand_cryst)
                except SyntaxError:
                    continue
                if (
                    effective_fn_name in _extract_defined_names(cand_cryst)
                    and not find_open_todo_slots(cand_cryst)
                    and "placeholder_" not in cand_cryst
                    and "Pending ToDo skeleton" not in cand_cryst
                    and not is_unimplemented_stub_function(cand_cryst, effective_fn_name)
                ):
                    current_code = cand_cryst
                    break

        # ---- Composer `sub_node` Delegation Check ----
        delegated: List[str] = []
        bypassed: List[str] = []
        if not getattr(node, "in_file", True) and direct_sub_nodes:
            req_pairs = [_extract_subnode_name_and_sig(s) for s in direct_sub_nodes]
            _STAGE_WORD_SET = {
                "eval", "evaluate", "evaluator", "parse", "parser",
                "process", "processor", "run", "runner", "compute",
                "execute", "executor", "solve", "dispatch",
            }
            stage_req_pairs = [
                (nm, sg)
                for nm, sg in req_pairs
                if nm and bool(set(re.findall(r"[a-z0-9]+", nm.lower())) & _STAGE_WORD_SET)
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
                cand_rep = sync_todo_return_placeholders(
                    _prune_redefined_dependencies(_strip_code_fences(repaired), effective_fn_name, forbidden_defs)
                )
                try:
                    ast.parse(cand_rep)
                    if cand_rep.strip() and effective_fn_name in _extract_defined_names(cand_rep):
                        current_code = cand_rep
                    ref_names = _collect_called_or_referenced_names(current_code)
                    delegated = [nm for nm in req_names if nm in ref_names]
                    bypassed = [nm for nm in req_names if nm not in ref_names]
                except SyntaxError:
                    pass

        ast_valid = True
        try:
            ast.parse(current_code)
        except SyntaxError:
            ast_valid = False

        if ast_valid and not is_exc_node and sorted_forbidden_anc and self.code_generator_hook is None:
            bad_ancestors = _find_forbidden_ancestor_calls(
                current_code, sorted_forbidden_anc, own_name=effective_fn_name
            )
            if bad_ancestors:
                anc_retry_prompt = (
                    f"{step0_prompt}\n"
                    f"CRITICAL VALIDATION FAILURE: Your code called function(s) that are built in later steps: "
                    f"{sorted(bad_ancestors)}. Implement `{effective_fn_name}` directly without calling any of those later functions!\n"
                    f"Code to fix:\n{current_code}\n"
                )
                eff_anc_prompt, eff_anc_lids = self._apply_front_door_context(
                    bridge,
                    anc_retry_prompt,
                    cond_ids,
                    backend,
                    exclude_node_ids=[node.node_id],
                )
                gen_anc = _call_generate(
                    backend,
                    system=(
                        f"You are writing clean, self-contained Python code for `{effective_fn_name}`. "
                        "Output ONLY valid executable Python implementing this helper directly without calling any functions built in later steps, "
                        "without prose or explanations."
                    ),
                    latent_ids=eff_anc_lids,
                    prompt=eff_anc_prompt,
                    max_tokens=1024,
                    latent_gains=latent_gains,
                    ast_grammar_mode=False,
                    required_symbols=[effective_fn_name],
                    temperature=max(0.2, eff_temp),
                )
                cand_anc_code = sync_todo_return_placeholders(
                    _prune_redefined_dependencies(
                        _strip_instruction_echo_lines(_strip_code_fences(str(gen_anc.get("text", "")))),
                        effective_fn_name,
                        forbidden_defs,
                    )
                )
                if oop_role == "method" and oop_owner_class and effective_fn_name not in _extract_defined_names(cand_anc_code):
                    cand_anc_code = _unwrap_method_from_owner_class(cand_anc_code, oop_owner_class, effective_fn_name)
                try:
                    ast.parse(cand_anc_code)
                    if (
                        effective_fn_name in _extract_defined_names(cand_anc_code)
                        and not is_unimplemented_stub_function(cand_anc_code, effective_fn_name)
                        and not _find_forbidden_ancestor_calls(cand_anc_code, sorted_forbidden_anc, own_name=effective_fn_name)
                    ):
                        current_code = cand_anc_code
                except SyntaxError:
                    pass

        if ast_valid and not is_exc_node:
            is_internal_helper = (
                bool(getattr(node, "in_file", False))
                and node_kind in ("helper", "leaf", "sub_node", "method")
            )
            sig_ok, locked_hdr = _signature_matches_locked(
                current_code,
                effective_fn_name,
                node_sig,
                allow_optional_extra_params=is_internal_helper,
            )
            if not sig_ok and locked_hdr:
                if self.code_generator_hook is None:
                    sig_retry_prompt = (
                        f"Target function: {node.name}\nRequired exact signature: {locked_hdr}\n"
                        f"CRITICAL: Use the EXACT signature `{locked_hdr}` (preserve all parameters and defaults; "
                        f"do NOT invent new wrapper classes or replace the exact return structure specified in the signature and description).\n"
                        f"Current code:\n{current_code}\n"
                    )
                    eff_sig_prompt, eff_sig_lids = self._apply_front_door_context(
                        bridge,
                        sig_retry_prompt,
                        cond_ids,
                        backend,
                        exclude_node_ids=[node.node_id],
                    )
                    gen_sig = _call_generate(
                        backend,
                        system=(
                            "You are writing clean, self-contained Python code for a single function or method. "
                            "Output ONLY valid executable Python matching the exact required signature without inventing undefined helper classes, "
                            "prose, or explanations."
                        ),
                        latent_ids=eff_sig_lids,
                        prompt=eff_sig_prompt,
                        max_tokens=1024,
                        latent_gains=latent_gains,
                        ast_grammar_mode=False,
                        required_symbols=[effective_fn_name],
                        temperature=max(0.2, eff_temp),
                    )
                    cand_sig_code = sync_todo_return_placeholders(
                        _prune_redefined_dependencies(
                            _strip_instruction_echo_lines(_strip_code_fences(str(gen_sig.get("text", "")))),
                            effective_fn_name,
                            forbidden_defs,
                        )
                    )
                    if oop_role == "method" and oop_owner_class and effective_fn_name not in _extract_defined_names(cand_sig_code):
                        cand_sig_code = _unwrap_method_from_owner_class(cand_sig_code, oop_owner_class, effective_fn_name)
                    if cand_sig_code.strip():
                        try:
                            ast.parse(cand_sig_code)
                            if effective_fn_name in _extract_defined_names(cand_sig_code) and not is_unimplemented_stub_function(cand_sig_code, effective_fn_name):
                                current_code = cand_sig_code
                        except SyntaxError:
                            pass
                still_ok, locked_hdr = _signature_matches_locked(
                    current_code,
                    effective_fn_name,
                    node_sig,
                    allow_optional_extra_params=is_internal_helper,
                )
                if not still_ok and locked_hdr:
                    current_code = _restore_locked_def_header(
                        current_code,
                        effective_fn_name,
                        locked_hdr,
                        allow_referenced_optional_extras=is_internal_helper,
                    )
            elif is_internal_helper and locked_hdr:
                # If body references `strict` without binding it in the header, append `strict: bool = True`.
                current_code = _restore_locked_def_header(
                    current_code,
                    effective_fn_name,
                    _extract_ast_def_line(current_code, effective_fn_name) or locked_hdr,
                    allow_referenced_optional_extras=True,
                )

        if ast_valid and not is_exc_node:
            current_code = _prune_redefined_dependencies(current_code, effective_fn_name, forbidden_defs)
            if self.enable_atomic_normalizer:
                current_code = self._safe_normalize_to_atomic_lines(current_code, mode=self.atomic_normalizer_mode)

        remaining_slots = len(find_open_todo_slots(current_code)) if ast_valid else 0
        return M3BSynthesisResult(
            node_id=node.node_id,
            symbol_name=node.name,
            code=current_code,
            ast_valid=ast_valid,
            open_slots_remaining=remaining_slots,
            todo_rounds_used=rounds_used,
            amplified_sections=amplified_sections,
            damped_sections=damped_sections,
            relevance_gains=dict(up_res.relevance_gains),
            latent_gains=latent_gains,
            downward_slot_latent_ids=downward_slot_lids,
            mechanical_solved_slots=mechanical_solved_slots,
            delegated_sub_nodes=delegated,
            bypassed_sub_nodes=bypassed,
            apex_latent_id=apex_id,
            line_count=len(current_code.splitlines()),
        )

    def run_focal_line_3d_debug_pyramid(
        self,
        node: OntologyNodeSpec | PlanPlanNodeSpec,
        buggy_code: str,
        evidence_items: Sequence[str],
        backend: Any,
        bridge: TwoRCGBridge,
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
        """Run O(1) shared-prefix Local-to-Global + Downward Repair Report 3D Debug Pyramid."""
        circuit = getattr(bridge, "circuit", None) if bridge is not None else None
        is_exc_node, _ = self._is_exception_node_spec(node)
        node_meta = getattr(node, "metadata", None) or {}
        node_meta_dict = node_meta if isinstance(node_meta, dict) else {}
        oop_role = str(node_meta_dict.get("oop_role") or "").strip()
        oop_owner_class = str(node_meta_dict.get("oop_owner_class") or "").strip()
        oop_method_name = str(node_meta_dict.get("oop_method_name") or "").strip()
        effective_fn_name = (oop_method_name or node.name) if (oop_role == "method" and oop_owner_class) else node.name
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
        active_delta_hook = line_delta_hook if line_delta_hook is not None else self.line_delta_hook
        orig_buggy_code = buggy_code
        try:
            ast.parse(str(buggy_code or ""))
            if active_delta_hook is not None and self.enable_atomic_normalizer and not is_exc_node:
                buggy_code = self._safe_normalize_to_atomic_lines(buggy_code, mode=self.atomic_normalizer_mode)
        except SyntaxError:
            pass
        src_lines = buggy_code.splitlines()
        if len(src_lines) > MAX_ISOLATED_NODE_LINES:
            raise ValueError(
                f"Refusing monolithic Focal-Line 3D debug ({len(src_lines)} > {MAX_ISOLATED_NODE_LINES} lines)"
            )

        combined_failure_report = "\n".join(
            part for part in [str(failure_report or "").strip()] + [str(x).strip() for x in evidence_items if str(x).strip()] if part
        )
        rel_graph = build_rcg_line_relational_graph(
            node_id=node.node_id,
            fn_name=effective_fn_name,
            atomic_code=buggy_code,
            bridge=bridge,
            required_sub_nodes=required_sub_nodes,
            failure_report=combined_failure_report,
        )

        # 1. Encode shared-prefix full numbered failing function ONCE.
        numbered_buggy = "\n".join(f"L{idx}: {ln}" for idx, ln in enumerate(src_lines, start=1))
        base_h = _call_encode_batch(
            backend,
            [{"text": numbered_buggy or buggy_code, "tag": f"focal3d.base.{node.name}"}],
        )[0]
        base_id = _handle_id(base_h, "lat_focal_base")

        # 2. Identify target inspectable lines (all executable lines by default, or caller-bounded).
        eff_max_lines: Optional[int] = max(1, int(max_focal_lines)) if max_focal_lines is not None else None
        eff_max_ev: Optional[int] = max(1, int(max_evidence_items)) if max_evidence_items is not None else None
        explicit_err_lines: List[int] = []
        seen_err_ln: Set[int] = set()
        for m_ln in re.finditer(r"(?i)\bline\s+(\d+)\b|\bL(\d+)\b", combined_failure_report):
            raw_num = m_ln.group(1) or m_ln.group(2)
            if not raw_num:
                continue
            ln_num = int(raw_num)
            if 1 <= ln_num <= len(src_lines) and ln_num not in seen_err_ln:
                seen_err_ln.add(ln_num)
                explicit_err_lines.append(ln_num)

        if executed_lines is not None:
            candidate_linenos = list(
                dict.fromkeys(int(ln) for ln in executed_lines if 1 <= int(ln) <= len(src_lines))
            )
        else:
            fn_range = _find_target_function_line_range(
                buggy_code,
                effective_fn_name,
                fallback_fn_name=node.name,
                owner_class=oop_owner_class,
            )
            doc_linenos = _collect_docstring_linenos(buggy_code)
            if fn_range is not None:
                start_ln, end_ln = fn_range
                range_start = max(1, start_ln)
                range_end = min(len(src_lines), end_ln)
            else:
                range_start = 1
                range_end = len(src_lines)
            single_line_fn = fn_range is not None and fn_range[0] == fn_range[1]
            candidate_linenos = []
            for idx in range(range_start, range_end + 1):
                st = src_lines[idx - 1].strip()
                if not st or st.startswith("#") or idx in doc_linenos:
                    continue
                if not single_line_fn and st.startswith(("def ", "async def ", "class ", "@", '"""', "'''")):
                    continue
                candidate_linenos.append(idx)

        if eff_max_lines is not None and len(candidate_linenos) > eff_max_lines:
            def _line_priority(ln_num: int) -> Tuple[int, int]:
                st = src_lines[ln_num - 1].strip()
                score = 0
                if any(k in st for k in ("return", "raise", "if ", "elif ", "while ", "for ", "assert ")):
                    score += 4
                if any(op in st for op in ("==", "!=", "<=", ">=", "+", "-", "*", "/", "%", "<", ">", "[", "(")):
                    score += 3
                if "." in st or " and " in st or " or " in st or " not " in st:
                    score += 1
                return (score, -ln_num)

            cand_set = set(candidate_linenos)
            selected_ordered: List[int] = []
            selected_set: Set[int] = set()

            def _push_line(ln_num: int) -> None:
                if ln_num in cand_set and ln_num not in selected_set and len(selected_ordered) < eff_max_lines:
                    selected_ordered.append(ln_num)
                    selected_set.add(ln_num)

            high_pri_seeds: List[int] = []
            for ln_num in explicit_err_lines:
                _push_line(ln_num)
                if ln_num in cand_set:
                    high_pri_seeds.append(ln_num)
            for ln_num in rel_graph.convergent_culprit_lines:
                _push_line(ln_num)
            for seed_ln in high_pri_seeds:
                _push_line(seed_ln - 1)
                _push_line(seed_ln + 1)
            for ln_num in sorted((ln for ln in candidate_linenos if ln not in selected_set), key=_line_priority, reverse=True):
                _push_line(ln_num)
            target_linenos = sorted(selected_ordered)
        else:
            target_linenos = sorted(candidate_linenos)

        if not target_linenos:
            return FocalLineDebugResult(
                repaired_code=orig_buggy_code,
                changed_line_numbers=[],
                noop_line_numbers=[],
                base_latent_id=base_id,
                focal_clone_count=0,
                grid_pair_count=0,
                ast_valid=True,
                repair_report="",
                upward_levels=0,
                downward_used=False,
            )

        # Row headers with FULL function context + explicit line focus.
        delta_enc = _call_encode_batch(
            backend,
            [
                {
                    "text": (
                        f"Review the full function with special attention to line {ln} ({src_lines[ln - 1].strip()}), "
                        "checking how it interacts with the rest of the function."
                        + (
                            f" Related code notes: {rel_graph.line_context_summary(ln)}"
                            if rel_graph.line_context_summary(ln)
                            else ""
                        )
                    ),
                    "tag": f"focal3d.L{ln}",
                }
                for ln in target_linenos
            ],
        )
        clone_ops = [
            {
                "role": f"focal_line_clone_L{ln}",
                "instruction": (
                    f"Update the technical brief for line {ln} using the full function context. "
                    f"Preserve exact variable names, operators, return shapes, and control flow around line {ln}, "
                    f"and pull in details from the surrounding function that apply to, clarify, connect to, or conflict with line {ln}. "
                    "Explicitly note `Conflict:` on any mismatch, avoid meta-openers, and do not write solution code."
                ),
                "inputs": [base_id, _handle_id(dh)],
                "anchor_id": base_id,
                "max_vecs": 0,
                "recurrent_steps": 2,
            }
            for ln, dh in zip(target_linenos, delta_enc)
        ]
        clone_handles = _call_mix_batch(backend, clone_ops)

        # 3. Level 0 2D Grid (lines x evidence) in pure latent space (zero per-cell text generation).
        seen_ev: Set[str] = set()
        raw_m4_texts: List[str] = []
        for raw_item in list(evidence_items) + ([failure_report] if str(failure_report or "").strip() else []):
            raw_s = str(raw_item or "").strip()
            if not raw_s:
                continue
            san_s = sanitize_planplan_text(raw_s)
            if san_s and san_s not in seen_ev:
                seen_ev.add(san_s)
                raw_m4_texts.append(san_s)

        node_conode_contracts = getattr(node, "co_node_contracts", {}) or {}
        conode_ev_texts: List[str] = []
        if isinstance(node_conode_contracts, dict):
            for cid, contract in sorted(node_conode_contracts.items()):
                c_txt = sanitize_planplan_text(
                    f"related_contract ({node.name}): {self._format_co_node_contract_entry(str(cid), contract, default_consumer=node.name)}"
                )
                if c_txt not in seen_ev:
                    seen_ev.add(c_txt)
                    conode_ev_texts.append(c_txt)

        rel_ev_texts: List[str] = []
        for f in rel_graph.relational_findings:
            r_txt = f"[DIRECT=1.00] {sanitize_planplan_text(str(f))}"
            if r_txt not in seen_ev:
                seen_ev.add(r_txt)
                rel_ev_texts.append(r_txt)

        rc_ev_items: List[Tuple[str, Optional[str]]] = []
        if circuit is not None:
            rc_map = getattr(circuit, "received_context", None) or {}
            for cid in dict.fromkeys([node.node_id, f"node::{node.name}"]):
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
                            if str(payload).strip():
                                txt = sanitize_planplan_text(f"{tag} ({node.name}): {payload}")
                                if txt not in seen_ev:
                                    seen_ev.add(txt)
                                    rc_ev_items.append((txt, src_kind))
        if not raw_m4_texts and not conode_ev_texts and not rel_ev_texts and not rc_ev_items:
            raw_m4_texts = [f"Verify contract for {node.name}"]

        # Keep raw lab failure evidence and related contracts prioritized at tier 0.
        annotated_ev_with_tier: List[Tuple[int, Tuple[str, MultiAxisInputCertainty]]] = [
            (
                0,
                infer_and_annotate_context_item(
                    et,
                    focal_node_id=node.node_id,
                    circuit=circuit,
                    default_source_kind="lab_counterexample",
                ),
            )
            for et in raw_m4_texts
        ] + [
            (
                0,
                infer_and_annotate_context_item(
                    et,
                    focal_node_id=node.node_id,
                    circuit=circuit,
                    default_source_kind="conode_contract",
                ),
            )
            for et in conode_ev_texts
        ] + [
            (1, infer_and_annotate_context_item(et, focal_node_id=node.node_id, circuit=circuit))
            for et in rel_ev_texts
        ] + [
            (
                1,
                infer_and_annotate_context_item(
                    et,
                    focal_node_id=node.node_id,
                    circuit=circuit,
                    default_source_kind=src_kind,
                ),
            )
            for et, src_kind in rc_ev_items
        ]
        indexed_ev = sorted(
            enumerate(annotated_ev_with_tier),
            key=lambda item: (item[1][0], -item[1][1][1].composite_u, -item[1][1][1].attention_gain, item[0]),
        )
        if eff_max_ev is not None:
            indexed_ev = indexed_ev[:eff_max_ev]
        ev_texts = [pair[0] for _, (_tier, pair) in indexed_ev]
        ev_certs = [pair[1] for _, (_tier, pair) in indexed_ev]

        ev_encode_texts: List[str] = []
        front_door_ev_lids: List[str] = []
        for et in ev_texts:
            enr_et, extra_lids = self._apply_front_door_context(
                bridge,
                et,
                [],
                backend,
                exclude_node_ids=[node.node_id],
            )
            ev_encode_texts.append(enr_et)
            for lid in extra_lids:
                if lid not in front_door_ev_lids:
                    front_door_ev_lids.append(lid)

        ev_handles = _call_encode_batch(
            backend,
            [{"text": et, "tag": f"focal3d.ev{j}"} for j, et in enumerate(ev_encode_texts)],
        )
        pair_ops: List[Dict[str, Any]] = []
        pair_keys: List[Tuple[int, int]] = []
        for i, (ln, ch) in enumerate(zip(target_linenos, clone_handles)):
            ch_id = _handle_id(ch)
            for j, eh in enumerate(ev_handles):
                pair_keys.append((i, j))
                pair_ops.append(
                    {
                        "role": f"focal3d_pair_L{ln}_E{j}",
                        "instruction": (
                            f"Update the diagnostic brief for line {ln} using this failure or interface contract note. "
                            f"Preserve all verified behavior on line {ln} and pull in details from the evidence that apply to, "
                            f"clarify, connect to, reprioritize, or conflict with line {ln} (leaving out unrelated details). "
                            "Explicitly note `Conflict:` on any value, type, or return-shape discrepancy, avoid meta-openers, "
                            "and do not write solution code. If PRIOR NOTES & DEFINITIONS are provided, treat them as prior working "
                            "knowledge rather than infallible truth: never silently overwrite explicit failure facts."
                        ),
                        "inputs": [ch_id, _handle_id(eh)],
                        "anchor_id": ch_id,
                        "gain": round(ev_certs[j].attention_gain, 4),
                        "max_vecs": 0,
                        "recurrent_steps": 2,
                    }
                )
        pair_handles = _call_mix_batch(backend, pair_ops)
        grid_map: Dict[Tuple[int, int], Any] = dict(zip(pair_keys, pair_handles))

        # 4. Local-to-Global Upward Pass in pure latent space:
        #    4a. Row collapse per focal line.
        collapse_ops = []
        for i, (ln, ch) in enumerate(zip(target_linenos, clone_handles)):
            ch_id = _handle_id(ch)
            row_ids = [_handle_id(grid_map[(i, j)]) for j in range(len(ev_handles))]
            collapse_ops.append(
                {
                    "role": f"focal3d_row_L{ln}",
                    "instruction": (
                        f"Abstract all diagnostic evidence for line {ln} into one dense higher-level diagnosis brief. "
                        "State exact broken assumptions, constants, operators, return shapes, and cross-line couplings directly—"
                        "never waste space on meta-openers or filler, and do not write solution code. Explicitly note `Conflict:` "
                        "on any discrepancy, and if PRIOR NOTES & DEFINITIONS are provided, treat them as prior working knowledge "
                        "rather than infallible truth: never silently overwrite explicit failure facts."
                    ),
                    "inputs": [ch_id] + row_ids,
                    "anchor_id": ch_id,
                    "max_vecs": 0,
                    "recurrent_steps": self.recurrent_steps,
                }
            )
        row_handles = _call_mix_batch(backend, collapse_ops)

        #    4b. Hierarchical Cross-Row Upward Folding (O(log N) levels -> global_apex).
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
                    if remaining == 3:
                        grp = current_level[idx_g : idx_g + 3]
                        idx_g += 3
                    else:
                        grp = current_level[idx_g : idx_g + 2]
                        idx_g += 2
                    grp_ids = [_handle_id(h) for h in grp]
                    group_num += 1
                    next_ops.append(
                        {
                            "role": f"focal3d_up_lvl{upward_levels}_g{group_num}",
                            "instruction": (
                                "Abstract the provided line-level diagnosis briefs into one dense higher-level repair plan for the whole function. "
                                "State exact root causes, cross-line couplings, helper interactions, constants, operators, and return-shape constraints directly—"
                                "never waste space on meta-openers or filler, and do not write solution code. Explicitly note `Conflict:` on any discrepancy, "
                                "and if PRIOR NOTES & DEFINITIONS are provided, treat them as prior working knowledge rather than infallible truth: "
                                "never silently overwrite explicit failure facts."
                            ),
                            "inputs": grp_ids,
                            "anchor_id": grp_ids[0],
                            "max_vecs": 0,
                            "recurrent_steps": self.recurrent_steps,
                        }
                    )
                current_level = _call_mix_batch(backend, next_ops)
        global_apex_id = _handle_id(current_level[0])

        # 5. Downward Pass: refine per-line / cluster views using global_apex_id (ACTUALLY USED below).
        if len(row_handles) <= 12:
            down_ops = [
                {
                    "role": f"focal3d_down_L{ln}",
                    "instruction": (
                        f"Update the repair brief for line {ln} using the broader whole-function repair plan. "
                        f"Preserve all verified local constraints, variable bindings, operators, and signatures around line {ln}, "
                        f"and pull in details from the broader repair plan that apply to, clarify, connect to, reprioritize, or conflict with line {ln} "
                        "(leaving out unrelated lines). Explicitly note `Conflict:` on any discrepancy, avoid meta-openers, and do not write solution code. "
                        "If PRIOR NOTES & DEFINITIONS are provided, never silently overwrite explicit failure facts."
                    ),
                    "inputs": [global_apex_id, _handle_id(row_h)],
                    "anchor_id": global_apex_id,
                    "max_vecs": 0,
                    "recurrent_steps": 2,
                }
                for ln, row_h in zip(target_linenos, row_handles)
            ]
        else:
            cluster_size = (len(row_handles) + 11) // 12
            down_ops = []
            for c_idx in range(0, len(row_handles), cluster_size):
                c_rows = row_handles[c_idx : c_idx + cluster_size]
                c_lns = target_linenos[c_idx : c_idx + cluster_size]
                ln_span = f"{c_lns[0]}" if len(c_lns) == 1 else f"{c_lns[0]}-{c_lns[-1]}"
                down_ops.append(
                    {
                        "role": f"focal3d_down_L{ln_span}",
                        "instruction": (
                            f"Update the repair brief for lines {ln_span} using the broader whole-function repair plan. "
                            f"Preserve all verified local constraints, variable bindings, operators, and signatures around lines {ln_span}, "
                            f"and pull in details from the broader repair plan that apply to, clarify, connect to, reprioritize, or conflict with lines {ln_span} "
                            "(leaving out unrelated lines). Explicitly note `Conflict:` on any discrepancy, avoid meta-openers, and do not write solution code. "
                            "If PRIOR NOTES & DEFINITIONS are provided, never silently overwrite explicit failure facts."
                        ),
                        "inputs": [global_apex_id] + [_handle_id(rh) for rh in c_rows],
                        "anchor_id": global_apex_id,
                        "max_vecs": 0,
                        "recurrent_steps": 2,
                    }
                )
        down_handles = _call_mix_batch(backend, down_ops)
        down_ids = [_handle_id(dh) for dh in down_handles]

        # 6. Prepare conditioning latents and verify/repair via hook or Repair Report + Rewrite.
        extra_grounding: List[str] = []
        for nid in ([getattr(node, "latent_id", "")] + list(grounding_latent_ids)[:2] + front_door_ev_lids[:2]):
            nid_s = str(nid or "").strip()
            if nid_s and nid_s not in extra_grounding:
                extra_grounding.append(nid_s)
        scope_vars = _extract_defined_scope_vars(buggy_code)
        known_globals = set(extra_known_globals or ())
        node_sig = str(getattr(node, "signature", "") or getattr(node, "contract_signature", "") or node.name)
        try:
            ast.parse(buggy_code)
            buggy_ast_ok = True
        except SyntaxError:
            buggy_ast_ok = False

        if active_delta_hook is not None:
            candidate_edits: Dict[int, Tuple[str, Any]] = {}
            noop_linenos: List[int] = []
            for idx_ln, (ln, row_h) in enumerate(zip(target_linenos, row_handles)):
                row_lid = _handle_id(row_h)
                down_lid = down_ids[min(idx_ln, len(down_ids) - 1)] if down_ids else global_apex_id
                line_src = src_lines[ln - 1]
                verdict = str(
                    active_delta_hook(
                        node=node,
                        lineno=ln,
                        line_src=line_src,
                        buggy_code=buggy_code,
                        evidence_items=ev_texts,
                        latent_ids=[down_lid, row_lid, global_apex_id, base_id],
                    )
                ).strip()
                if not verdict or verdict.upper().startswith("NO_OP"):
                    noop_linenos.append(ln)
                else:
                    cleaned_v = _strip_code_fences(verdict).strip()
                    is_delete = cleaned_v.upper().startswith("DELETE_LINE")
                    if is_delete:
                        rep_first = "__DELETE_LINE__"
                        trial_lines = [line_val for idx_l, line_val in enumerate(src_lines, start=1) if idx_l != ln]
                    else:
                        sanitized_rep = _sanitize_focal_replace_line(verdict, line_src)
                        if sanitized_rep is None:
                            noop_linenos.append(ln)
                            continue
                        rep_first = sanitized_rep
                        trial_lines = list(src_lines)
                        trial_lines[ln - 1] = sanitized_rep
                    trial_code = "\n".join(trial_lines) + ("\n" if buggy_code.endswith("\n") else "")
                    reject_edit = False
                    if buggy_ast_ok:
                        try:
                            ast.parse(trial_code)
                        except SyntaxError:
                            reject_edit = True
                    if not reject_edit and _find_newly_introduced_unbound_names(buggy_code, trial_code, known_globals):
                        reject_edit = True
                    elif not reject_edit and sorted_forbidden_anc and (
                        _find_forbidden_ancestor_calls(trial_code, sorted_forbidden_anc, own_name=effective_fn_name)
                        - _find_forbidden_ancestor_calls(buggy_code, sorted_forbidden_anc, own_name=effective_fn_name)
                    ):
                        reject_edit = True
                    elif not reject_edit and _violates_scalar_return_shape(node_sig, trial_code, effective_fn_name):
                        reject_edit = True
                    elif not reject_edit and not is_unimplemented_stub_function(buggy_code, effective_fn_name) and is_unimplemented_stub_function(trial_code, effective_fn_name):
                        reject_edit = True
                    if reject_edit:
                        noop_linenos.append(ln)
                    else:
                        candidate_edits[ln] = (rep_first, row_h)

            changed_linenos = sorted(candidate_edits.keys())
            out_lines = list(src_lines)
            if changed_linenos:
                guilty_ids = [_handle_id(candidate_edits[ln][1]) for ln in changed_linenos]
                reconcile_up = _call_mix_batch(
                    backend,
                    [
                        {
                            "role": "focal3d_coupled_up",
                            "instruction": (
                                "Abstract the edited line briefs into one dense higher-level consistency brief for the whole function. "
                                "State exact cross-line couplings, shared variables, return shapes, and any `Conflict:` directly—"
                                "avoid meta-openers and do not write solution code."
                            ),
                            "inputs": [global_apex_id] + guilty_ids,
                            "anchor_id": global_apex_id,
                            "max_vecs": 0,
                            "recurrent_steps": self.recurrent_steps,
                        }
                    ],
                )[0]
                reconcile_up_id = _handle_id(reconcile_up)
                reconcile_down_handles = _call_mix_batch(
                    backend,
                    [
                        {
                            "role": f"focal3d_coupled_down_L{ln}",
                            "instruction": (
                                f"Update the edit brief for line {ln} using the broader whole-function consistency brief. "
                                f"Preserve verified local rules around line {ln} and pull in details that apply to, clarify, connect to, "
                                f"reprioritize, or conflict with line {ln} (leaving out unrelated lines). "
                                "Explicitly note `Conflict:` on any discrepancy, avoid meta-openers, and do not write solution code."
                            ),
                            "inputs": [reconcile_up_id, _handle_id(candidate_edits[ln][1])],
                            "anchor_id": reconcile_up_id,
                            "max_vecs": 0,
                            "recurrent_steps": 2,
                        }
                        for ln in changed_linenos
                    ],
                )
                if reconcile_down_handles:
                    down_ids = [_handle_id(dh) for dh in reconcile_down_handles]
                for ln in changed_linenos:
                    orig_line = src_lines[ln - 1]
                    orig_indent = orig_line[: len(orig_line) - len(orig_line.lstrip(" "))]
                    rep_text = candidate_edits[ln][0]
                    if rep_text == "__DELETE_LINE__":
                        out_lines[ln - 1] = None  # type: ignore[call-overload]
                    else:
                        if rep_text and not rep_text.startswith(" "):
                            rep_text = orig_indent + rep_text
                        out_lines[ln - 1] = rep_text

            repaired_code = "\n".join(x for x in out_lines if x is not None) + ("\n" if buggy_code.endswith("\n") else "")
            ast_valid = True
            try:
                ast.parse(repaired_code)
            except SyntaxError:
                ast_valid = False
                if changed_linenos and buggy_ast_ok:
                    fixed = False
                    for drop_ln in changed_linenos:
                        trial_lines = list(out_lines)
                        trial_lines[drop_ln - 1] = src_lines[drop_ln - 1]
                        trial_code = "\n".join(x for x in trial_lines if x is not None) + ("\n" if buggy_code.endswith("\n") else "")
                        try:
                            ast.parse(trial_code)
                            out_lines = trial_lines
                            repaired_code = trial_code
                            changed_linenos = [x for x in changed_linenos if x != drop_ln]
                            noop_linenos = sorted(noop_linenos + [drop_ln])
                            ast_valid = True
                            fixed = True
                            break
                        except SyntaxError:
                            continue
                    if not fixed:
                        safe_lines = list(src_lines)
                        kept_changes: List[int] = []
                        reverted_changes: List[int] = []
                        for ln in changed_linenos:
                            cand_lines = list(safe_lines)
                            cand_lines[ln - 1] = out_lines[ln - 1]
                            try:
                                ast.parse("\n".join(x for x in cand_lines if x is not None) + ("\n" if buggy_code.endswith("\n") else ""))
                                safe_lines = cand_lines
                                kept_changes.append(ln)
                            except SyntaxError:
                                reverted_changes.append(ln)
                        out_lines = safe_lines
                        changed_linenos = kept_changes
                        noop_linenos = sorted(noop_linenos + reverted_changes)
                        repaired_code = "\n".join(x for x in out_lines if x is not None) + ("\n" if buggy_code.endswith("\n") else "")
                        try:
                            ast.parse(repaired_code)
                            ast_valid = True
                        except SyntaxError:
                            ast_valid = False

            if ast_valid and changed_linenos:
                while changed_linenos and (
                    _find_newly_introduced_unbound_names(buggy_code, repaired_code, known_globals)
                    or (
                        sorted_forbidden_anc
                        and bool(
                            _find_forbidden_ancestor_calls(repaired_code, sorted_forbidden_anc, own_name=effective_fn_name)
                            - _find_forbidden_ancestor_calls(buggy_code, sorted_forbidden_anc, own_name=effective_fn_name)
                        )
                    )
                    or _violates_scalar_return_shape(node_sig, repaired_code, effective_fn_name)
                    or (not is_unimplemented_stub_function(buggy_code, effective_fn_name) and is_unimplemented_stub_function(repaired_code, effective_fn_name))
                ):
                    drop_ln = changed_linenos.pop()
                    out_lines[drop_ln - 1] = src_lines[drop_ln - 1]
                    noop_linenos = sorted(noop_linenos + [drop_ln])
                    repaired_code = "\n".join(x for x in out_lines if x is not None) + ("\n" if buggy_code.endswith("\n") else "")

            if ast_valid and changed_linenos:
                if self.enable_atomic_normalizer and not is_exc_node:
                    repaired_code = self._safe_normalize_to_atomic_lines(repaired_code, mode=self.atomic_normalizer_mode)
            elif not changed_linenos:
                repaired_code = orig_buggy_code

            return FocalLineDebugResult(
                repaired_code=repaired_code,
                changed_line_numbers=changed_linenos,
                noop_line_numbers=noop_linenos,
                base_latent_id=base_id,
                focal_clone_count=len(clone_handles),
                grid_pair_count=len(pair_handles),
                ast_valid=ast_valid,
                repair_report="Applied explicit line_delta_hook edits after upward/downward pyramid.",
                upward_levels=upward_levels,
                downward_used=bool(down_ids),
            )

        # DEFAULT PATH: 6a. Structured Plain-English Repair Report -> 6b. Coherent Whole-Function Rewrite.
        pyramid_lids: List[str] = []
        for lid in [base_id, global_apex_id] + down_ids[:6] + extra_grounding + [_handle_id(eh) for eh in ev_handles[:4]]:
            if lid and lid not in pyramid_lids:
                pyramid_lids.append(lid)
        report_lids: List[str] = []
        for lid in [base_id, global_apex_id] + down_ids[:4] + extra_grounding + [_handle_id(eh) for eh in ev_handles[:4]]:
            if lid and lid not in report_lids:
                report_lids.append(lid)

        pyramid_gains: Dict[str, float] = {base_id: 0.9, global_apex_id: 1.45}
        for did in down_ids[:6]:
            pyramid_gains.setdefault(did, 1.25)
        for gid in extra_grounding:
            pyramid_gains.setdefault(gid, 1.0)
        for eh, ecert in zip(ev_handles[:4], ev_certs[:4]):
            pyramid_gains.setdefault(_handle_id(eh), round(ecert.attention_gain, 6))

        evidence_block = "\n".join(f"- {et}" for et in ev_texts)
        report_prompt = (
            f"Target function: {effective_fn_name}\n"
            f"Signature: {node_sig}\n"
            f"{forbidden_anc_block}"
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
                    buggy_code=buggy_code,
                    numbered_code=numbered_buggy,
                    evidence_items=ev_texts,
                    latent_ids=pyramid_lids,
                    latent_gains=pyramid_gains,
                    prompt=report_prompt,
                    global_apex_id=global_apex_id,
                    down_latent_ids=down_ids,
                    upward_levels=upward_levels,
                )
            ).strip()
        else:
            eff_report_prompt, eff_report_lids = self._apply_front_door_context(
                bridge,
                report_prompt,
                report_lids,
                backend,
                exclude_node_ids=[node.node_id],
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

        rewrite_prompt = (
            f"Target function: {effective_fn_name}\n"
            f"Required exact signature: {node_sig}\n"
            f"{forbidden_anc_block}"
            f"Original function code:\n{buggy_code}\n\n"
            f"Repair Report:\n{repair_report_text or '(no additional notes)'}\n\n"
            f"Failure and requirement notes:\n{evidence_block}\n\n"
            f"Rewrite the function `{effective_fn_name}` cleanly to apply every fix in the Repair Report "
            f"while keeping all requirements, exact signature `{node_sig}`, exact return shape, and valid helper calls intact. "
            "If the Repair Report identifies a defect in a called helper, handle or align the call cleanly without redefining that helper here. "
            f"Output ONLY valid executable Python code for `{effective_fn_name}`."
        )
        if rewrite_hook is not None:
            raw_rewrite = str(
                rewrite_hook(
                    node=node,
                    buggy_code=buggy_code,
                    repair_report=repair_report_text,
                    evidence_items=ev_texts,
                    latent_ids=pyramid_lids,
                    latent_gains=pyramid_gains,
                    prompt=rewrite_prompt,
                    global_apex_id=global_apex_id,
                    down_latent_ids=down_ids,
                    upward_levels=upward_levels,
                )
            )
        else:
            eff_rewrite_prompt, eff_rewrite_lids = self._apply_front_door_context(
                bridge,
                rewrite_prompt,
                report_lids,
                backend,
                exclude_node_ids=[node.node_id],
            )
            gen_rewrite = _call_generate(
                backend,
                system=(
                    f"You are rewriting the Python function `{effective_fn_name}` to fix all issues identified in the Repair Report. "
                    f"Output ONLY valid executable Python code for `{effective_fn_name}` (use only standard Python library imports placed at the top; "
                    "omit optional typing pragma imports and never leave incomplete stub bodies), without prose or explanations."
                ),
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
                    system=(
                        f"You are rewriting the Python function `{effective_fn_name}` to fix all issues identified in the Repair Report. "
                        f"Output ONLY valid executable Python code for `{effective_fn_name}`, without prose or explanations."
                    ),
                    latent_ids=eff_rewrite_lids,
                    prompt=eff_rewrite_prompt,
                    max_tokens=1200,
                    latent_gains=pyramid_gains,
                    ast_grammar_mode=False,
                    required_symbols=[effective_fn_name],
                    temperature=0.2,
                )
                raw_rewrite = str(gen_rewrite_fb.get("text", ""))

        cleaned_rewrite = _strip_instruction_echo_lines(_strip_code_fences(raw_rewrite))
        if oop_role == "method" and oop_owner_class and effective_fn_name not in _extract_defined_names(cleaned_rewrite):
            cleaned_rewrite = _unwrap_method_from_owner_class(cleaned_rewrite, oop_owner_class, effective_fn_name)
        cleaned_rewrite = _prune_redefined_dependencies(cleaned_rewrite, effective_fn_name, set())
        if cleaned_rewrite.strip() and not cleaned_rewrite.endswith("\n") and orig_buggy_code.endswith("\n"):
            cleaned_rewrite += "\n"

        rewrite_attempted = bool(cleaned_rewrite.strip()) and cleaned_rewrite.strip().upper() != "NO_OP"
        rewrite_valid = False
        if rewrite_attempted:
            try:
                ast.parse(cleaned_rewrite)
                has_target = effective_fn_name in _extract_defined_names(cleaned_rewrite)
                not_stub = (
                    is_unimplemented_stub_function(buggy_code, effective_fn_name)
                    or not is_unimplemented_stub_function(cleaned_rewrite, effective_fn_name)
                )
                no_new_forbidden = not (
                    sorted_forbidden_anc
                    and (
                        _find_forbidden_ancestor_calls(cleaned_rewrite, sorted_forbidden_anc, own_name=effective_fn_name)
                        - _find_forbidden_ancestor_calls(buggy_code, sorted_forbidden_anc, own_name=effective_fn_name)
                    )
                )
                no_scalar_violation = not _violates_scalar_return_shape(node_sig, cleaned_rewrite, effective_fn_name)
                no_new_unbound = not _find_newly_introduced_unbound_names(buggy_code, cleaned_rewrite, known_globals)
                rewrite_valid = bool(
                    has_target and not_stub and no_new_forbidden and no_scalar_violation and no_new_unbound
                )
            except SyntaxError:
                rewrite_valid = False

        if rewrite_valid:
            repaired_code = cleaned_rewrite
            if active_delta_hook is not None and self.enable_atomic_normalizer and not is_exc_node:
                repaired_code = self._safe_normalize_to_atomic_lines(repaired_code, mode=self.atomic_normalizer_mode)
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
            noop_linenos = [ln for ln in target_linenos if ln not in changed_set]
            ast_valid = True
            if not changed_linenos:
                repaired_code = orig_buggy_code
        else:
            repaired_code = orig_buggy_code
            changed_linenos = []
            noop_linenos = list(target_linenos)
            ast_valid = False if rewrite_attempted else buggy_ast_ok

        return FocalLineDebugResult(
            repaired_code=repaired_code,
            changed_line_numbers=changed_linenos,
            noop_line_numbers=noop_linenos,
            base_latent_id=base_id,
            focal_clone_count=len(clone_handles),
            grid_pair_count=len(pair_handles),
            ast_valid=ast_valid,
            repair_report=repair_report_text,
            upward_levels=upward_levels,
            downward_used=bool(down_ids),
        )
