"""Zero-LLM deterministic code runner and structural checker for M4 Laboratory.

Implements `graph_model.pyramid_unified_five_module_mind.laboratory.code_runner` (`[0_5_3_0]`):
- `TestCaseFailure` (`[0_5_3_0_0]`): structured per-case failure record.
- `BehavioralVerificationResult` (`[0_5_3_0_1]`): full isolated execution and structural outcome
  with explicit anti-rubber-stamp `structural_only` flag and `llm_calls == 0`.
- `run_structural_gates` (`[0_5_3_0_2]`): Stage 1 AST parse, lexical unbound-name scan,
  structural contract gate, OOP safety gate, and composer AST delegation gate.
- `run_oop_safety_gate` (`[0_5_3_0_3]`): duplicate top-level def, class lineage `self.<method>()`
  resolution, and circular `forbidden_super_nodes` check.
- `check_composer_ast_delegation` (`[0_5_3_0_4]`): ensures non-leaf composers invoke verified
  direct `sub_node` callables rather than inlining or returning constants.
- `build_isolated_runner_script` (`[0_5_3_0_5]`): deterministic `python -I -B` script builder
  emitting lossless typed `GENERAL_LAB_JSON:` and `WITNESS_TABLE_JSON:` markers.
- `capture_execution_traceback` (`[0_5_3_0_6]`): parses exit codes, `GENERAL_LAB_JSON:`,
  timeouts, crashes, and Python stack frames into ordered unique non-test offending symbols.
- `IsolatedCodeRunner` (`[0_5_3_0_7]`): zero-LLM execution engine with
  `build_worked_example_tests` (`[0_5_3_0_7_0]`), `execute_behavioral_cases` (`[0_5_3_0_7_1]`),
  and `verify_exception_and_component_fast` (`[0_5_3_0_7_2]`).

Strict PlanPlan lexical purity: uses ONLY `super_node`, `node`, `sub_node`, `co-node`,
and canonical `Reflective Call Graph` terminology. Strictly zero LLM calls (`m4_llm_calls == 0`).
"""

from __future__ import annotations

import ast
import builtins
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_PKG_ROOT = _THIS_DIR.parent
_RESEARCH_DIR = _PKG_ROOT.parent
_REPO_ROOT = _RESEARCH_DIR.parent
_DEPS_DIR = Path(
    os.environ.get(
        "GRAPHMODEL_DEPS_DIR",
        str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs"),
    )
)
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_PKG_ROOT), str(_DEPS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from .mechanical_solvers import (
    LeafWitness,
    decode_exception_sentinel,
    format_structured_witness_report,
)


# ---------------------------------------------------------------------------
# Dataclasses: TestCaseFailure & BehavioralVerificationResult
# ---------------------------------------------------------------------------


@dataclass
class TestCaseFailure:
    """Structured failing test case record captured with zero LLM calls."""

    test_name: str
    target_symbol: str
    error_type: str
    message: str
    traceback: str = ""
    args: List[Any] = field(default_factory=list)
    kwargs: Dict[str, Any] = field(default_factory=dict)
    expected: Any = None
    expected_exc: Optional[str] = None
    observed: Any = None
    observed_exc: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize failure record into a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class ModuleConflictReport:
    """Structured conflict record when candidate code disagrees with an M3C test expectation."""

    node_id: str
    node_name: str
    spec_summary: str
    m3b_actual: Any
    m3c_expected: Any
    m3c_test_excerpt: str
    m4_raw_trace: str
    error_type: str = "AssertionError"
    test_name: str = ""
    status: str = "CONFLICT_FLAGGED_M3B_VS_M3C"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize conflict report into a JSON-friendly dictionary."""
        return asdict(self)


@dataclass
class BehavioralVerificationResult:
    """Complete zero-LLM isolated execution and structural verification outcome."""

    passed: bool
    stage_reached: str
    passed_tests: int = 0
    total_tests: int = 0
    structural_ok: bool = True
    structural_errors: List[str] = field(default_factory=list)
    failures: List[TestCaseFailure] = field(default_factory=list)
    extracted_witnesses: List[LeafWitness] = field(default_factory=list)
    witness_report_block: str = ""
    synthesized_test_code: str = ""
    raw_stdout: str = ""
    raw_stderr: str = ""
    report: str = ""
    llm_calls: int = 0
    is_non_crashing_value_mismatch: bool = False
    conflict_reports: List[Dict[str, Any]] = field(default_factory=list)
    structural_only: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Serialize verification result into a JSON-compatible dictionary."""
        out = asdict(self)
        out["extracted_witnesses"] = [w.to_witness_dict() for w in self.extracted_witnesses]
        out["conflict_reports"] = [
            c.to_dict() if hasattr(c, "to_dict") else dict(c) for c in self.conflict_reports
        ]
        return out


# ---------------------------------------------------------------------------
# Node Spec & Conflict Helpers
# ---------------------------------------------------------------------------


def _spec_attr(spec: Any, key: str, default: Any = None) -> Any:
    if isinstance(spec, dict):
        return spec.get(key, default)
    return getattr(spec, key, default)


def is_exception_node(node: Any) -> bool:
    """Return True when `node` represents an exception class declaration."""
    kind = str(_spec_attr(node, "kind", "") or "").strip().lower()
    name = str(_spec_attr(node, "name", "") or "").strip()
    return kind == "exception" or name.endswith(("Error", "Exception"))


def is_component_class_node(node: Any) -> bool:
    """Return True when `node` represents an internal OOP component class container."""
    meta = _spec_attr(node, "metadata", None)
    oop_role = str(meta.get("oop_role") or "").strip() if isinstance(meta, dict) else ""
    return oop_role == "component_class"


def is_internal_helper_node(node: Any) -> bool:
    """Return True for OOP methods or level>=2 internal helpers without public entrypoint flags."""
    kind = str(_spec_attr(node, "kind", "") or "").strip().lower()
    meta = _spec_attr(node, "metadata", None)
    meta_owner = str(meta.get("oop_owner_class") or "").strip() if isinstance(meta, dict) else ""
    owner_class = str(_spec_attr(node, "owner_class", "") or meta_owner).strip()
    level = int(_spec_attr(node, "level", 1) or 0)
    is_public = bool(_spec_attr(node, "is_public_entrypoint", False)) or bool(
        _spec_attr(node, "is_entrypoint", False)
    )
    return kind == "method" or bool(owner_class) or (level >= 2 and not is_public)


def is_non_crashing_value_mismatch(failures: Sequence[TestCaseFailure]) -> bool:
    """Return True iff `failures` is non-empty and every failure is an assertion/exception mismatch."""
    return bool(failures) and all(
        str(getattr(f, "error_type", "") or "") in ("AssertionError", "ExpectedExceptionMissing")
        for f in failures
    )


def _find_io_cases_assign(tree: ast.Module) -> Optional[Tuple[ast.Assign, ast.List | ast.Tuple]]:
    """Return the last top-level `IO_CASES = [...]` assignment and its sequence node, if present."""
    found: Optional[Tuple[ast.Assign, ast.List | ast.Tuple]] = None
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "IO_CASES" for t in stmt.targets):
                if isinstance(stmt.value, (ast.List, ast.Tuple)):
                    found = (stmt, stmt.value)
    return found


def _extract_m3c_test_excerpt(test_code: str, failure: TestCaseFailure) -> str:
    src = str(test_code or "").strip()
    if not src:
        return ""
    tname = str(getattr(failure, "test_name", "") or "")
    sym = str(getattr(failure, "target_symbol", "") or "")
    lines = src.splitlines()
    if tname.startswith("def ") or tname.startswith("test_"):
        fn_hdr = f"def {tname}"
        for idx, ln in enumerate(lines):
            if fn_hdr in ln:
                return "\n".join(lines[idx : idx + 12])[:400]
    m_idx = re.match(r"^IO_CASES\[(\d+)\]:", tname)
    if m_idx is not None:
        case_idx = int(m_idx.group(1))
        try:
            tree = ast.parse(src)
            found = _find_io_cases_assign(tree)
            if found is not None and case_idx < len(found[1].elts):
                seg = ast.get_source_segment(src, found[1].elts[case_idx])
                if seg:
                    return seg.strip()[:400]
        except SyntaxError:
            pass
    if sym:
        for idx, ln in enumerate(lines):
            if sym in ln:
                return "\n".join(lines[max(0, idx - 1) : idx + 8])[:400]
    return "\n".join(lines[:10])[:400]


def build_conflict_reports(
    node: Any,
    failures: Sequence[TestCaseFailure],
    *,
    test_code: str = "",
    raw_trace: str = "",
) -> List[ModuleConflictReport]:
    """Build deterministic `ModuleConflictReport` records from non-crashing value mismatches."""
    if not is_non_crashing_value_mismatch(failures):
        return []
    node_id = str(_spec_attr(node, "node_id", "") or "")
    fallback_name = str(_spec_attr(node, "name", "") or "")
    spec_summary = str(
        _spec_attr(node, "summary", "")
        or _spec_attr(node, "definition", "")
        or _spec_attr(node, "signature", "")
        or ""
    ).strip()[:400]
    reports: List[ModuleConflictReport] = []
    for f in failures:
        tname = str(getattr(f, "test_name", "") or "")
        is_io_case = tname.startswith("IO_CASES[")
        if is_io_case:
            m3b_actual = f.observed_exc if f.observed_exc is not None else f.observed
            m3c_expected = f.expected_exc if f.expected_exc is not None else f.expected
        else:
            m3b_actual = (
                f.observed_exc
                if f.observed_exc is not None
                else (f.observed if f.observed is not None else f.message)
            )
            m3c_expected = (
                f.expected_exc
                if f.expected_exc is not None
                else (f.expected if f.expected is not None else f.message)
            )
        reports.append(
            ModuleConflictReport(
                node_id=node_id,
                node_name=fallback_name or str(f.target_symbol or ""),
                spec_summary=spec_summary,
                m3b_actual=m3b_actual,
                m3c_expected=m3c_expected,
                m3c_test_excerpt=_extract_m3c_test_excerpt(test_code, f),
                m4_raw_trace=str(f.traceback or raw_trace or f.message or "")[:800],
                error_type=str(f.error_type or "AssertionError"),
                test_name=tname,
                status="CONFLICT_FLAGGED_M3B_VS_M3C",
            )
        )
    return reports


# ---------------------------------------------------------------------------
# Stage 1 Structural, OOP, Lexical Scope, and Composer Delegation Gates
# ---------------------------------------------------------------------------


_KNOWN_SAFE_BASES = frozenset(
    {
        "object",
        "Exception",
        "BaseException",
        "ValueError",
        "TypeError",
        "KeyError",
        "RuntimeError",
        "IndexError",
        "AttributeError",
        "LookupError",
        "ArithmeticError",
    }
)

_STAGE_WORD_TOKENS = frozenset(
    {
        "eval",
        "evaluate",
        "evaluator",
        "parse",
        "parser",
        "process",
        "processor",
        "run",
        "runner",
        "compute",
        "execute",
        "executor",
        "solve",
        "dispatch",
    }
)


def _hoist_future_imports(raw_src: str) -> str:
    """Hoist `from __future__ import ...` lines to line 1 without duplicates."""
    future_lines: List[str] = []
    body_lines: List[str] = []
    for ln in str(raw_src or "").splitlines():
        stripped = ln.strip()
        if stripped.startswith("from __future__ import "):
            if stripped not in future_lines:
                future_lines.append(stripped)
        else:
            body_lines.append(ln)
    return ("\n".join(future_lines + body_lines).strip() + "\n") if (future_lines or body_lines) else ""


def _extract_top_defined_names(code_str: str) -> Set[str]:
    names: Set[str] = set()
    try:
        tree = ast.parse(str(code_str or ""))
    except SyntaxError:
        return names
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(stmt.name)
    return names


def _collect_unbound_names(
    code_str: str,
    extra_known_globals: Sequence[str] | Set[str] = (),
) -> List[str]:
    """Return sorted unbound identifier names referenced inside function bodies of `code_str`."""
    try:
        tree = ast.parse(str(code_str or ""))
    except SyntaxError:
        return []

    known_top: Set[str] = (
        set(dir(builtins))
        | {"True", "False", "None"}
        | {str(x).strip() for x in (extra_known_globals or ()) if str(x).strip()}
    )
    known_top |= _extract_top_defined_names(code_str)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                known_top.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    known_top.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                for sub in ast.walk(tgt):
                    if isinstance(sub, ast.Name):
                        known_top.add(sub.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            known_top.add(node.target.id)

    unbound: Set[str] = set()

    def _visit_fn(fn_node: ast.FunctionDef | ast.AsyncFunctionDef, outer_bound: Set[str]) -> None:
        local_bound = set(outer_bound)
        for arg_list in (fn_node.args.posonlyargs, fn_node.args.args, fn_node.args.kwonlyargs):
            for a in arg_list:
                local_bound.add(a.arg)
        if fn_node.args.vararg:
            local_bound.add(fn_node.args.vararg.arg)
        if fn_node.args.kwarg:
            local_bound.add(fn_node.args.kwarg.arg)
        nested_fns: List[ast.FunctionDef | ast.AsyncFunctionDef] = []

        def _collect_scope_bindings(node_obj: ast.AST) -> None:
            if isinstance(node_obj, (ast.FunctionDef, ast.AsyncFunctionDef)):
                local_bound.add(node_obj.name)
                nested_fns.append(node_obj)
                return
            if isinstance(node_obj, ast.Lambda):
                return
            if isinstance(node_obj, ast.ClassDef):
                local_bound.add(node_obj.name)
            elif isinstance(node_obj, ast.Name) and isinstance(node_obj.ctx, (ast.Store, ast.Del)):
                local_bound.add(node_obj.id)
            elif isinstance(node_obj, ast.Import):
                for alias in node_obj.names:
                    local_bound.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node_obj, ast.ImportFrom):
                for alias in node_obj.names:
                    if alias.name != "*":
                        local_bound.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node_obj, ast.ExceptHandler) and node_obj.name:
                local_bound.add(node_obj.name)
            elif isinstance(node_obj, (ast.Global, ast.Nonlocal)):
                local_bound.update(node_obj.names)
            elif hasattr(ast, "MatchAs") and isinstance(node_obj, ast.MatchAs) and node_obj.name:
                local_bound.add(node_obj.name)
            elif hasattr(ast, "MatchStar") and isinstance(node_obj, ast.MatchStar) and node_obj.name:
                local_bound.add(node_obj.name)
            elif hasattr(ast, "MatchMapping") and isinstance(node_obj, ast.MatchMapping) and node_obj.rest:
                local_bound.add(node_obj.rest)
            for sub_ast in ast.iter_child_nodes(node_obj):
                _collect_scope_bindings(sub_ast)

        for st in fn_node.body:
            _collect_scope_bindings(st)

        def _scan_loads(node_obj: ast.AST, scope_bound: Set[str]) -> None:
            if isinstance(node_obj, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return
            if isinstance(node_obj, ast.Lambda):
                lam_bound = set(scope_bound)
                for arg_list in (node_obj.args.posonlyargs, node_obj.args.args, node_obj.args.kwonlyargs):
                    for a in arg_list:
                        lam_bound.add(a.arg)
                if node_obj.args.vararg:
                    lam_bound.add(node_obj.args.vararg.arg)
                if node_obj.args.kwarg:
                    lam_bound.add(node_obj.args.kwarg.arg)
                for d in node_obj.args.defaults + [x for x in node_obj.args.kw_defaults if x is not None]:
                    _scan_loads(d, scope_bound)
                _scan_loads(node_obj.body, lam_bound)
                return
            if isinstance(node_obj, ast.AnnAssign):
                # Skip annotation-only expressions to avoid false positives on forward refs.
                if node_obj.value is not None:
                    _scan_loads(node_obj.value, scope_bound)
                return
            if isinstance(node_obj, ast.Name) and isinstance(node_obj.ctx, ast.Load):
                if node_obj.id not in scope_bound:
                    unbound.add(node_obj.id)
                return
            for sub_ast in ast.iter_child_nodes(node_obj):
                _scan_loads(sub_ast, scope_bound)

        for st in fn_node.body:
            _scan_loads(st, local_bound)
        for nf in nested_fns:
            _visit_fn(nf, local_bound)

    for top_stmt in tree.body:
        if isinstance(top_stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _visit_fn(top_stmt, known_top)
        elif isinstance(top_stmt, ast.ClassDef):
            for cls_member in top_stmt.body:
                if isinstance(cls_member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _visit_fn(cls_member, known_top)
    return sorted(unbound)


def _collect_target_names(target: ast.AST, out: Set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _collect_target_names(elt, out)


def _collect_self_attr_targets(target: ast.AST, out: Set[str]) -> None:
    if (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "self"
    ):
        out.add(target.attr)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _collect_self_attr_targets(elt, out)


def run_oop_safety_gate(
    candidate_code: str,
    *,
    forbidden_super_nodes: Sequence[str] = (),
    forbidden_ancestors: Sequence[str] = (),
    check_duplicate_top_level: bool = True,
    allowed_self_methods: Optional[Sequence[str]] = None,
    target_method_name: Optional[str] = None,
    skip_class_names: Sequence[str] = (),
) -> Tuple[bool, List[str]]:
    """Zero-LLM AST safety gate catching duplicate defs, unresolved self.<method>(), and circular calls."""
    if forbidden_ancestors:
        forbidden_super_nodes = tuple(dict.fromkeys([*forbidden_super_nodes, *forbidden_ancestors]))
    src = str(candidate_code or "")
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return False, [f"SyntaxError: {exc}"]

    errors: List[str] = []
    allowed_set: Set[str] = {
        str(x).strip() for x in (allowed_self_methods or ()) if str(x).strip()
    }
    skip_cls_set: Set[str] = {
        str(x).strip() for x in (skip_class_names or ()) if str(x).strip()
    }
    eff_target: Optional[str] = (
        str(target_method_name).strip()
        if target_method_name is not None and str(target_method_name).strip()
        else None
    )

    if check_duplicate_top_level:
        seen: Dict[str, int] = {}
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if stmt.name in seen:
                    errors.append(
                        f"Duplicate top-level definition `{stmt.name}` (lines {seen[stmt.name]} and {stmt.lineno})"
                    )
                else:
                    seen[stmt.name] = stmt.lineno

    module_classes: Dict[str, ast.ClassDef] = {
        s.name: s for s in tree.body if isinstance(s, ast.ClassDef)
    }
    all_class_methods: Set[str] = {
        st.name
        for cls in module_classes.values()
        for st in cls.body
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    for stmt in tree.body:
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        pos_args = list(stmt.args.posonlyargs) + list(stmt.args.args)
        if not (pos_args and pos_args[0].arg == "self"):
            continue
        if eff_target is not None and stmt.name != eff_target:
            continue
        standalone_valid_attrs: Set[str] = set(allowed_set) | {stmt.name} | all_class_methods
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Assign):
                for tgt in sub.targets:
                    _collect_self_attr_targets(tgt, standalone_valid_attrs)
            elif isinstance(sub, (ast.AnnAssign, ast.AugAssign)):
                _collect_self_attr_targets(sub.target, standalone_valid_attrs)
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "self"
            ):
                if node.func.attr not in standalone_valid_attrs:
                    errors.append(
                        f"Unresolved self.{node.func.attr}() call inside method `{stmt.name}` (line {node.lineno})"
                    )

    def _lineage(cls_node: ast.ClassDef) -> Tuple[List[ast.ClassDef], bool]:
        lineage: List[ast.ClassDef] = []
        visited: Set[str] = set()
        stack: List[ast.ClassDef] = [cls_node]
        has_unknown_base = False
        while stack:
            cur = stack.pop()
            if cur.name in visited:
                continue
            visited.add(cur.name)
            lineage.append(cur)
            for base in cur.bases:
                if isinstance(base, ast.Name):
                    if base.id in module_classes:
                        stack.append(module_classes[base.id])
                    elif base.id not in _KNOWN_SAFE_BASES:
                        has_unknown_base = True
                else:
                    has_unknown_base = True
        return lineage, has_unknown_base

    for cls in module_classes.values():
        if cls.name in skip_cls_set:
            continue
        lineage, has_unknown_base = _lineage(cls)
        if has_unknown_base:
            continue
        has_dynamic_getattr = any(
            isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef))
            and st.name in ("__getattr__", "__getattribute__")
            for c in lineage
            for st in c.body
        )
        if has_dynamic_getattr:
            continue

        valid_attrs: Set[str] = set(allowed_set)
        for c in lineage:
            for st in c.body:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    valid_attrs.add(st.name)
                    for sub in ast.walk(st):
                        if isinstance(sub, ast.Assign):
                            for tgt in sub.targets:
                                _collect_self_attr_targets(tgt, valid_attrs)
                        elif isinstance(sub, (ast.AnnAssign, ast.AugAssign)):
                            _collect_self_attr_targets(sub.target, valid_attrs)
                elif isinstance(st, ast.Assign):
                    for tgt in st.targets:
                        _collect_target_names(tgt, valid_attrs)
                elif isinstance(st, ast.AnnAssign):
                    _collect_target_names(st.target, valid_attrs)

        for st in cls.body:
            if not isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if eff_target is not None and st.name != eff_target:
                continue
            for node in ast.walk(st):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "self"
                ):
                    if node.func.attr not in valid_attrs:
                        errors.append(
                            f"Unresolved self.{node.func.attr}() call inside class `{cls.name}` method `{st.name}` (line {node.lineno})"
                        )

    forb = {str(x).strip() for x in (forbidden_super_nodes or ()) if str(x).strip()}
    if forb:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in forb:
                errors.append(
                    f"Circular call to unbuilt super_node `{node.func.id}()` (line {node.lineno})"
                )

    return len(errors) == 0, errors


def _is_stub_stmt(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Pass):
        return True
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
        val = stmt.value.value
        if isinstance(val, str) or val is Ellipsis:
            return True
    if isinstance(stmt, ast.Return):
        if stmt.value is None:
            return True
        if isinstance(stmt.value, ast.Constant) and stmt.value.value is None:
            return True
        if isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Name):
            if stmt.value.func.id.startswith("placeholder_"):
                return True
    if isinstance(stmt, ast.Raise):
        exc = stmt.exc
        if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
            return True
        if isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name) and exc.func.id == "NotImplementedError":
            return True
    return False


def _parse_declared_arity(
    node_name: str,
    sig_str: str,
    inputs: Any,
    *,
    strip_self_cls: bool = False,
) -> Tuple[Optional[int], Optional[int], bool]:
    d_min: Optional[int] = None
    d_max: Optional[int] = None
    has_varargs = False
    sig_txt = str(sig_str or "").strip()
    if sig_txt:
        cand = sig_txt
        if not cand.startswith(("def ", "async def ")):
            cand = f"def {node_name}{cand if cand.startswith('(') else f'({cand})'}:"
        if not cand.rstrip().endswith(":"):
            cand = cand.rstrip() + ":"
        try:
            sig_ast = ast.parse(f"{cand}\n    pass")
            fn_def = next(
                (n for n in sig_ast.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))),
                None,
            )
            if fn_def is not None:
                if fn_def.args.vararg is not None or fn_def.args.kwarg is not None:
                    has_varargs = True
                else:
                    pos_args = list(fn_def.args.posonlyargs) + list(fn_def.args.args)
                    if strip_self_cls and pos_args and pos_args[0].arg in ("self", "cls"):
                        pos_args = pos_args[1:]
                    pos_count = len(pos_args)
                    d_max = pos_count
                    d_min = max(0, pos_count - len(fn_def.args.defaults))
        except SyntaxError:
            pass
    if d_max is None and not has_varargs and isinstance(inputs, (list, tuple)) and len(inputs) > 0:
        eff_inputs = list(inputs)
        if strip_self_cls and eff_inputs:
            first_nm = str(
                eff_inputs[0].get("name", "") if isinstance(eff_inputs[0], dict) else eff_inputs[0]
            ).strip()
            if first_nm in ("self", "cls"):
                eff_inputs = eff_inputs[1:]
        has_var = any(
            (isinstance(x, dict) and str(x.get("name", "")).startswith("*"))
            or (isinstance(x, str) and x.strip().startswith("*"))
            for x in eff_inputs
        )
        if not has_var and len(eff_inputs) > 0:
            d_min = len(eff_inputs)
            d_max = len(eff_inputs)
    return d_min, d_max, has_varargs


def run_structural_contract_gate(candidate_code: str, node_specs: Sequence[Any]) -> Tuple[bool, List[str]]:
    """Stage 1 AST gate checking symbol existence, non-stub bodies, exception classes, and arity."""
    src = str(candidate_code or "")
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return False, [f"SyntaxError: {exc}"]

    if not src.strip() and not node_specs:
        return False, ["Missing top-level symbol: empty candidate_code"]

    top_defs: Dict[str, ast.AST] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top_defs[stmt.name] = stmt
        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    top_defs[tgt.id] = stmt
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            top_defs[stmt.target.id] = stmt

    errors: List[str] = []
    for spec in node_specs:
        raw_sym = str(_spec_attr(spec, "name", "") or "").strip()
        if not raw_sym:
            continue
        kind = str(_spec_attr(spec, "kind", "") or "").strip().lower()
        meta = _spec_attr(spec, "metadata", None)
        meta_owner = str(meta.get("oop_owner_class") or "").strip() if isinstance(meta, dict) else ""
        meta_method = str(meta.get("oop_method_name") or "").strip() if isinstance(meta, dict) else ""
        owner_cls = str(_spec_attr(spec, "owner_class", "") or meta_owner).strip()
        is_method = kind == "method" or bool(owner_cls)
        sym = (meta_method or raw_sym) if is_method else raw_sym
        is_exc = kind == "exception" or sym.endswith(("Error", "Exception"))
        defn: Optional[ast.AST] = None
        if is_method:
            if owner_cls and isinstance(top_defs.get(owner_cls), ast.ClassDef):
                cls_def = top_defs[owner_cls]
                assert isinstance(cls_def, ast.ClassDef)
                defn = next(
                    (
                        s
                        for s in cls_def.body
                        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) and s.name == sym
                    ),
                    None,
                )
            if defn is None:
                defn = top_defs.get(sym)
            if defn is None and not owner_cls:
                for cls_stmt in tree.body:
                    if isinstance(cls_stmt, ast.ClassDef):
                        defn = next(
                            (
                                s
                                for s in cls_stmt.body
                                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) and s.name == sym
                            ),
                            None,
                        )
                        if defn is not None:
                            break
        else:
            defn = top_defs.get(sym)

        if defn is None:
            found_defs: List[str] = []
            for s in tree.body:
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if s.name not in found_defs:
                        found_defs.append(s.name)
            if owner_cls and isinstance(top_defs.get(owner_cls), ast.ClassDef):
                cls_def_found = top_defs[owner_cls]
                assert isinstance(cls_def_found, ast.ClassDef)
                for s in cls_def_found.body:
                    if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        qual = f"{owner_cls}.{s.name}"
                        if qual not in found_defs:
                            found_defs.append(qual)
            found_names = ", ".join(f"`{nm}`" for nm in found_defs)
            if owner_cls:
                errors.append(
                    f"Missing symbol `{owner_cls}.{sym}` (found defined: {found_names}; must define exact planned symbol `{sym}`)"
                    if found_names
                    else f"Missing symbol `{owner_cls}.{sym}`"
                )
            else:
                errors.append(
                    f"Missing top-level symbol `{sym}` (found defined: {found_names}; must define exact planned symbol `{sym}`)"
                    if found_names
                    else f"Missing top-level symbol `{sym}`"
                )
            continue

        if is_exc:
            if not isinstance(defn, ast.ClassDef):
                errors.append(f"Exception symbol `{sym}` must be defined as a class")
            continue

        if isinstance(defn, (ast.Assign, ast.AnnAssign)):
            val = defn.value
            if not isinstance(val, ast.Lambda):
                errors.append(f"Symbol `{sym}` must be a function definition, not a plain assignment")
            continue
        if isinstance(defn, ast.ClassDef):
            continue
        if isinstance(defn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not defn.body or all(_is_stub_stmt(st) for st in defn.body):
                errors.append(f"Function `{sym}` is an unimplemented stub")
                continue
            if is_method:
                has_staticmethod = any(
                    (isinstance(d, ast.Name) and d.id == "staticmethod")
                    or (isinstance(d, ast.Attribute) and d.attr == "staticmethod")
                    for d in defn.decorator_list
                )
                if not has_staticmethod:
                    raw_pos = list(defn.args.posonlyargs) + list(defn.args.args)
                    if not (raw_pos and raw_pos[0].arg in ("self", "cls")):
                        errors.append(
                            f"Method `{sym}` must accept `self` or `cls` as its first parameter"
                        )
            sig_str = _spec_attr(spec, "signature", "") or _spec_attr(spec, "contract_signature", "") or ""
            inputs = _spec_attr(spec, "inputs", None)
            d_min, d_max, sig_var = _parse_declared_arity(
                sym, str(sig_str), inputs, strip_self_cls=is_method
            )
            if not sig_var and d_max is not None and d_min is not None:
                c_var = defn.args.vararg is not None or defn.args.kwarg is not None
                if not c_var:
                    pos_args = list(defn.args.posonlyargs) + list(defn.args.args)
                    if is_method and pos_args and pos_args[0].arg in ("self", "cls"):
                        pos_args = pos_args[1:]
                    pos_count = len(pos_args)
                    c_max = pos_count
                    c_min = max(0, pos_count - len(defn.args.defaults))
                    if not (c_min <= d_min and d_max <= c_max):
                        errors.append(
                            f"Function `{sym}` arity mismatch: expected {d_min}..{d_max} positional args, got {c_min}..{c_max}"
                        )

    return len(errors) == 0, errors


def check_composer_ast_delegation(
    isolated_code: str,
    node: Any,
    direct_sub_nodes: Sequence[Any],
    assembled_deps_code: str = "",
) -> Optional[str]:
    """Ensure non-leaf composer super_nodes invoke verified direct sub_node callables."""
    if _spec_attr(node, "in_file", True) or not direct_sub_nodes:
        return None
    fn_name = str(_spec_attr(node, "name", "") or "").strip()
    if not fn_name or fn_name.endswith(("Error", "Exception")):
        return None
    try:
        tree = ast.parse(str(isolated_code or ""))
    except SyntaxError:
        return None

    fn_node = next(
        (n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == fn_name),
        None,
    )
    if fn_node is None:
        meta = _spec_attr(node, "metadata", None)
        owner_cls = str(
            _spec_attr(node, "owner_class", "")
            or (meta.get("oop_owner_class") if isinstance(meta, dict) else "")
            or ""
        ).strip()
        if owner_cls:
            cls_def = next(
                (c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == owner_cls),
                None,
            )
            if cls_def is not None:
                fn_node = next(
                    (
                        m
                        for m in cls_def.body
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == fn_name
                    ),
                    None,
                )
    if fn_node is None:
        return None

    called_names: List[str] = []
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                called_names.append(sub.func.id)
            elif isinstance(sub.func, ast.Attribute):
                called_names.append(sub.func.attr)

    sub_infos: List[Tuple[str, str]] = []
    for sn in direct_sub_nodes:
        sn_name = str(_spec_attr(sn, "name", sn if isinstance(sn, str) else "") or "").strip()
        sn_sig = str(_spec_attr(sn, "signature", "") or "").strip()
        if sn_name:
            sub_infos.append((sn_name, sn_sig))
    if not sub_infos:
        return None

    # Allow composers to call a worker sub_node that transitively calls helper sub_nodes.
    transitively_called: Set[str] = set()
    sub_name_set = {nm for nm, _ in sub_infos}
    if str(assembled_deps_code or "").strip():
        try:
            deps_tree = ast.parse(assembled_deps_code)
            dep_fns: List[ast.FunctionDef | ast.AsyncFunctionDef] = []
            for st in deps_tree.body:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    dep_fns.append(st)
                elif isinstance(st, ast.ClassDef):
                    dep_fns.extend(
                        m for m in st.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                    )
            for dep_fn in dep_fns:
                if dep_fn.name in sub_name_set:
                    for sub_call in ast.walk(dep_fn):
                        if isinstance(sub_call, ast.Call):
                            callee = (
                                sub_call.func.id
                                if isinstance(sub_call.func, ast.Name)
                                else (sub_call.func.attr if isinstance(sub_call.func, ast.Attribute) else "")
                            )
                            if callee and callee != dep_fn.name and callee in sub_name_set:
                                transitively_called.add(callee)
        except SyntaxError:
            pass

    stage_workers = [
        (nm, sig)
        for nm, sig in sub_infos
        if nm not in transitively_called
        and bool(set(re.findall(r"[a-z0-9]+", nm.lower())) & _STAGE_WORD_TOKENS)
    ]
    non_transitive_subs = [(nm, sig) for nm, sig in sub_infos if nm not in transitively_called]
    required_workers = stage_workers if stage_workers else (non_transitive_subs[:1] or sub_infos[:1])
    called_set = set(called_names)

    body_stmts = [
        st
        for st in fn_node.body
        if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str))
    ]
    returns_only_const = (
        len(body_stmts) == 1
        and isinstance(body_stmts[0], ast.Return)
        and isinstance(body_stmts[0].value, ast.Constant)
    )

    missing_workers = [nm for nm, _ in required_workers if nm not in called_set]
    if returns_only_const or missing_workers:
        primary_nm = missing_workers[0] if missing_workers else required_workers[0][0]
        return (
            f"ConcreteLabAssertionFailure ({fn_name}): Composer {fn_name} MUST call verified sub_node "
            f"{primary_nm}(...) instead of inlining or returning a constant!"
        )
    return None


def run_structural_gates(
    candidate_code: str,
    node_specs: Sequence[Any],
    *,
    extra_known_globals: Sequence[str] | Set[str] = (),
    forbidden_super_nodes: Sequence[str] = (),
    allowed_self_methods: Optional[Sequence[str]] = None,
    target_method_name: Optional[str] = None,
    skip_class_names: Sequence[str] = (),
    node: Optional[Any] = None,
    direct_sub_nodes: Sequence[Any] = (),
    assembled_deps_code: str = "",
) -> Tuple[bool, str, List[str]]:
    """Zero-LLM Stage 1 gate orchestrator validating syntax, scope, contract, OOP safety, and delegation.

    Never awards behavioral certainty; callers must keep `structural_only=True`.
    """
    src = str(candidate_code or "")
    try:
        ast.parse(src)
    except SyntaxError as exc:
        return False, "syntax_error", [f"SyntaxError: {exc}"]

    if not src.strip():
        _, struct_errs = run_structural_contract_gate(src, node_specs)
        return False, "structural_gate", struct_errs or ["Missing top-level symbol: empty candidate_code"]

    unbound_names = _collect_unbound_names(src, extra_known_globals=extra_known_globals)
    if unbound_names:
        return (
            False,
            "unbound_name_gate",
            [f"NameError: unbound identifier(s) {', '.join(unbound_names)}"],
        )

    struct_ok, struct_errs = run_structural_contract_gate(src, node_specs)
    if not struct_ok:
        return False, "structural_gate", struct_errs

    oop_ok, oop_errs = run_oop_safety_gate(
        src,
        forbidden_super_nodes=forbidden_super_nodes,
        check_duplicate_top_level=True,
        allowed_self_methods=allowed_self_methods,
        target_method_name=target_method_name,
        skip_class_names=skip_class_names,
    )
    if not oop_ok:
        return False, "oop_safety_gate", oop_errs

    if node is not None and direct_sub_nodes:
        deleg_err = check_composer_ast_delegation(src, node, direct_sub_nodes, assembled_deps_code)
        if deleg_err:
            return False, "composer_delegation_gate", [deleg_err]

    return True, "STRUCTURAL_OOP_PASS", []


# ---------------------------------------------------------------------------
# Isolated Runner Script Builder & Traceback Parser
# ---------------------------------------------------------------------------


def _extract_param_names_from_code(
    candidate_code: str,
    fn_name: str,
    *,
    owner_class: str = "",
    method_name: str = "",
) -> Tuple[str, ...]:
    try:
        tree = ast.parse(str(candidate_code or ""))
    except SyntaxError:
        return ()
    target_names = [n for n in (fn_name, method_name) if n]
    if owner_class:
        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef) and stmt.name == owner_class:
                for sub in stmt.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name in target_names:
                        return tuple(a.arg for a in sub.args.posonlyargs + sub.args.args)
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name in target_names:
            return tuple(a.arg for a in stmt.args.posonlyargs + stmt.args.args)
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef):
            for sub in stmt.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name in target_names:
                    return tuple(a.arg for a in sub.args.posonlyargs + sub.args.args)
    return ()


def _decode_runner_val(raw: Any) -> Any:
    if raw is None or isinstance(raw, (bool, int, float, str)):
        return raw
    if isinstance(raw, list):
        return [_decode_runner_val(x) for x in raw]
    if isinstance(raw, dict):
        tag = raw.get("__t__")
        if tag == "bool":
            return bool(raw["v"])
        if tag == "int":
            return int(raw["v"])
        if tag == "float":
            return float(raw["v"])
        if tag == "float_str":
            return float(raw["v"])
        if tag == "tuple":
            return tuple(_decode_runner_val(x) for x in raw["items"])
        if tag == "set":
            return {_decode_runner_val(x) for x in raw["items"]}
        if tag == "dict":
            return {_decode_runner_val(k): _decode_runner_val(v) for k, v in raw["entries"]}
        if tag == "repr":
            return str(raw["v"])
        return {k: _decode_runner_val(v) for k, v in raw.items()}
    return raw


def build_isolated_runner_script(
    candidate_code: str,
    test_code: str,
    target_symbols: Sequence[str],
    *,
    oop_owner_class: str = "",
    oop_method_name: str = "",
) -> str:
    """Synthesize a self-contained host-isolated runner script emitting GENERAL_LAB_JSON: and WITNESS_TABLE_JSON:."""
    payload = {
        "candidate_code": _hoist_future_imports(str(candidate_code or "")),
        "test_code": _hoist_future_imports(str(test_code or "")),
        "target_symbols": [str(s) for s in target_symbols if str(s)],
        "oop_owner_class": str(oop_owner_class or "").strip(),
        "oop_method_name": str(oop_method_name or "").strip(),
    }
    return f"""import ast, inspect, json, math, traceback, unittest
from types import SimpleNamespace

PAYLOAD = json.loads({json.dumps(json.dumps(payload))})
CAND_CODE = PAYLOAD["candidate_code"]
TEST_CODE = PAYLOAD["test_code"]
TARGET_SYMS = PAYLOAD["target_symbols"]
PRIMARY_SYM = TARGET_SYMS[0] if TARGET_SYMS else ""
OOP_OWNER_CLASS = PAYLOAD.get("oop_owner_class") or ""
OOP_METHOD_NAME = PAYLOAD.get("oop_method_name") or ""

def _strict_eq(a, b, tol=1e-6):
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, float) or isinstance(b, float):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
            return False
        if math.isnan(float(a)) and math.isnan(float(b)):
            return True
        if math.isinf(float(a)) or math.isinf(float(b)):
            return float(a) == float(b)
        return abs(float(a) - float(b)) <= tol
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_strict_eq(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, set):
        if len(a) != len(b):
            return False
        remaining = list(b)
        for x in a:
            matched = False
            for idx, y in enumerate(remaining):
                if _strict_eq(x, y, tol):
                    remaining.pop(idx)
                    matched = True
                    break
            if not matched:
                return False
        return True
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_strict_eq(a[k], b[k], tol) for k in a)
    return bool(a == b)

def _enc(val):
    if val is None or isinstance(val, str):
        return val
    if type(val) is bool:
        return {{"__t__": "bool", "v": val}}
    if type(val) is int:
        return {{"__t__": "int", "v": val}}
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return {{"__t__": "float_str", "v": repr(val)}}
        return {{"__t__": "float", "v": val}}
    if isinstance(val, tuple):
        return {{"__t__": "tuple", "items": [_enc(x) for x in val]}}
    if isinstance(val, set):
        return {{"__t__": "set", "items": [_enc(x) for x in sorted(val, key=lambda v: (type(v).__name__, repr(v)))]}}
    if isinstance(val, list):
        return [_enc(x) for x in val]
    if isinstance(val, dict):
        return {{"__t__": "dict", "entries": [[_enc(k), _enc(v)] for k, v in val.items()]}}
    return {{"__t__": "repr", "v": repr(val)}}

def _norm_exc_name(raw_exc):
    if raw_exc is None or raw_exc == "":
        return None
    if isinstance(raw_exc, type) and issubclass(raw_exc, BaseException):
        return raw_exc.__name__
    if isinstance(raw_exc, BaseException):
        return type(raw_exc).__name__
    txt = str(raw_exc).strip()
    if txt.startswith("__RCG_RAISE__:"):
        rest = txt[len("__RCG_RAISE__:"):]
        txt = rest.split(":", 1)[0].strip()
    return txt or None

def _emit(out):
    if out.get("io_witness_rows"):
        print("WITNESS_TABLE_JSON:" + json.dumps(out["io_witness_rows"], sort_keys=True, default=str))
    print("GENERAL_LAB_JSON:" + json.dumps(out, default=str))

ns = {{"__name__": "candidate_module"}}
try:
    exec(compile(CAND_CODE, "<candidate>", "exec"), ns)
except Exception as exc:
    _emit({{
        "passed": False, "stage_reached": "candidate_exec", "passed_tests": 0, "total_tests": 1,
        "failures": [{{"test_name": "candidate_import", "target_symbol": PRIMARY_SYM, "error_type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}}],
        "io_witness_rows": [],
    }})
    raise SystemExit(0)

def _resolve_callable_in_ns(ns_map, sym_name, owner_class="", init_args=None, init_kwargs=None):
    if "." in sym_name:
        dot_cls, dot_meth = sym_name.split(".", 1)
        eff_owner = owner_class or dot_cls
        eff_sym = dot_meth
    else:
        eff_owner = owner_class
        eff_sym = sym_name

    if eff_owner and isinstance(ns_map.get(eff_owner), type):
        cls_obj = ns_map[eff_owner]
        meth_cands = [eff_sym] + ([OOP_METHOD_NAME] if OOP_METHOD_NAME and OOP_METHOD_NAME != eff_sym else [])
        matched_name = None
        for _m_cand in meth_cands:
            if _m_cand and callable(getattr(cls_obj, _m_cand, None)):
                matched_name = _m_cand
                break
        if matched_name is not None:
            if init_args is not None or init_kwargs is not None:
                inst = cls_obj(*(list(init_args or ())), **dict(init_kwargs or {{}}))
                return getattr(inst, matched_name)
            try:
                return getattr(cls_obj(), matched_name)
            except Exception:
                return getattr(cls_obj, matched_name)

    if eff_sym in ns_map:
        return ns_map[eff_sym]
    if OOP_METHOD_NAME and OOP_METHOD_NAME in ns_map and eff_sym == PRIMARY_SYM:
        return ns_map[OOP_METHOD_NAME]

    if not eff_owner:
        for _k, _v in ns_map.items():
            if isinstance(_v, type) and not issubclass(_v, BaseException):
                _attr = getattr(_v, eff_sym, None)
                if callable(_attr):
                    try:
                        return getattr(_v(), eff_sym)
                    except Exception:
                        return _attr
    return None

class _SelfProxy:
    def __init__(self, ns_map, owner_class=""):
        self._ns_map = ns_map
        self._owner_class = owner_class
    def __getattr__(self, name):
        if self._owner_class and isinstance(self._ns_map.get(self._owner_class), type):
            _own_m = getattr(self._ns_map[self._owner_class], name, None)
            if callable(_own_m):
                import types as _types
                return _types.MethodType(_own_m, self)
        _cand = self._ns_map.get(name)
        if callable(_cand) and not isinstance(_cand, type):
            try:
                _params = list(inspect.signature(_cand).parameters.values())
                if _params and _params[0].name == "self":
                    import types as _types
                    return _types.MethodType(_cand, self)
            except Exception:
                pass
            return _cand
        for _k, _v in self._ns_map.items():
            if isinstance(_v, type) and not issubclass(_v, BaseException):
                _m = getattr(_v, name, None)
                if callable(_m):
                    import types as _types
                    return _types.MethodType(_m, self)
        raise AttributeError(f"_SelfProxy has no attribute {{name!r}}")

def _invoke_case_fn(fn_obj, call_args, call_kwargs, ns_map, owner_class=""):
    use_self_proxy = False
    if not inspect.ismethod(fn_obj) and "self" not in call_kwargs:
        try:
            _sig = inspect.signature(fn_obj)
            _pos = [
                p for p in _sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            if _pos and _pos[0].name == "self":
                _req_pos = [p for p in _pos if p.default is inspect.Parameter.empty and p.name not in call_kwargs]
                _non_self_max = len(_pos) - 1
                _has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in _sig.parameters.values())
                _first_looks_like_self = bool(
                    call_args
                    and hasattr(call_args[0], "__dict__")
                    and not isinstance(call_args[0], (type, str, bytes, int, float, bool, list, dict, tuple, set))
                )
                if len(call_args) < len(_req_pos) or (
                    (not _first_looks_like_self) and (_has_varargs or len(call_args) <= _non_self_max)
                ):
                    use_self_proxy = True
        except Exception:
            use_self_proxy = False
    if use_self_proxy:
        return fn_obj(_SelfProxy(ns_map, owner_class=owner_class), *call_args, **call_kwargs)
    return fn_obj(*call_args, **call_kwargs)

sym_failures = []
for sym in TARGET_SYMS:
    obj = _resolve_callable_in_ns(ns, sym, owner_class=OOP_OWNER_CLASS)
    if obj is None and OOP_OWNER_CLASS and OOP_METHOD_NAME and sym == PRIMARY_SYM:
        obj = _resolve_callable_in_ns(ns, OOP_METHOD_NAME, owner_class=OOP_OWNER_CLASS)
    if obj is None:
        sym_failures.append({{"test_name": f"symbol_{{sym}}", "target_symbol": sym, "error_type": "MissingSymbolError", "message": f"Missing symbol {{sym}}", "traceback": ""}})
        continue
    if sym.endswith(("Error", "Exception")):
        if not (isinstance(obj, type) and issubclass(obj, BaseException)):
            sym_failures.append({{"test_name": f"symbol_{{sym}}", "target_symbol": sym, "error_type": "TypeError", "message": f"{{sym}} must subclass BaseException", "traceback": ""}})
    elif not callable(obj):
        sym_failures.append({{"test_name": f"symbol_{{sym}}", "target_symbol": sym, "error_type": "TypeError", "message": f"{{sym}} is not callable", "traceback": ""}})

if sym_failures:
    _emit({{
        "passed": False, "stage_reached": "symbol_check", "passed_tests": 0, "total_tests": len(sym_failures),
        "failures": sym_failures, "io_witness_rows": [],
    }})
    raise SystemExit(0)

test_ns = dict(ns)
test_ns["__name__"] = "test_suite"
test_ns.setdefault("unittest", unittest)
try:
    test_tree = ast.parse(TEST_CODE)
except Exception as exc:
    _emit({{
        "passed": False, "stage_reached": "test_exec", "passed_tests": 0, "total_tests": 1,
        "failures": [{{"test_name": "test_suite_exec", "target_symbol": PRIMARY_SYM, "error_type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}}],
        "io_witness_rows": [],
    }})
    raise SystemExit(0)

has_io_assign = any(
    isinstance(st, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == "IO_CASES" for t in st.targets)
    for st in test_tree.body
)
has_fn_defs = any(
    isinstance(st, ast.FunctionDef) and st.name.startswith("test_")
    for st in test_tree.body
)
has_cls_defs = any(
    isinstance(st, ast.ClassDef)
    and any(isinstance(m, ast.FunctionDef) and m.name.startswith("test_") for m in st.body)
    for st in test_tree.body
)
has_top_asserts = any(isinstance(st, ast.Assert) for st in test_tree.body)
wrap_top_asserts = has_top_asserts and not (has_io_assign or has_fn_defs or has_cls_defs)

passed_tests = 0
total_tests = 0
failures = []
io_witness_rows = []
seen_w = set()

if wrap_top_asserts:
    total_tests += 1
    try:
        exec(compile(TEST_CODE, "<lab_tests>", "exec"), test_ns)
        passed_tests += 1
    except Exception as exc:
        failures.append({{
            "test_name": "test_top_level_asserts",
            "target_symbol": PRIMARY_SYM,
            "error_type": type(exc).__name__,
            "message": str(exc) or f"{{type(exc).__name__}} in test_top_level_asserts",
            "traceback": traceback.format_exc(),
        }})
else:
    try:
        exec(compile(TEST_CODE, "<lab_tests>", "exec"), test_ns)
    except Exception as exc:
        _emit({{
            "passed": False, "stage_reached": "test_exec", "passed_tests": 0, "total_tests": 1,
            "failures": [{{"test_name": "test_suite_exec", "target_symbol": PRIMARY_SYM, "error_type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}}],
            "io_witness_rows": [],
        }})
        raise SystemExit(0)

    seen_io_cases = set()
    for idx, case in enumerate(test_ns.get("IO_CASES") or []):
        if not isinstance(case, dict):
            continue
        case_owner = str(case.get("owner_class") or OOP_OWNER_CLASS or "").strip()
        init_args = case.get("init_args")
        init_kwargs = case.get("init_kwargs")
        has_init = (init_args is not None) or (init_kwargs is not None)
        raw_fn = case.get("fn")
        if callable(raw_fn):
            fn_name = str(getattr(raw_fn, "__name__", None) or PRIMARY_SYM)
        else:
            fn_name = str(raw_fn or PRIMARY_SYM)
        args = list(case.get("args") or ())
        kwargs = dict(case.get("kwargs") or {{}})
        exp_exc = _norm_exc_name(case.get("expected_exc"))
        exp_val = case.get("expected")
        if not exp_exc and isinstance(exp_val, str) and exp_val.startswith("__RCG_RAISE__:"):
            exp_exc = _norm_exc_name(exp_val)
            exp_val = None
        dedup_key = (case_owner, repr(init_args), repr(init_kwargs), fn_name, repr(args), repr(kwargs))
        if dedup_key in seen_io_cases:
            continue
        seen_io_cases.add(dedup_key)
        total_tests += 1
        tname = f"IO_CASES[{{idx}}]:{{fn_name}}"
        fn = None
        if not has_init:
            _resolved = _resolve_callable_in_ns(ns, fn_name, owner_class=case_owner)
            fn = _resolved if callable(_resolved) else (raw_fn if callable(raw_fn) else None)
            if not callable(fn):
                failures.append({{"test_name": tname, "target_symbol": fn_name, "error_type": "MissingSymbolError", "message": f"{{fn_name}} is not callable", "traceback": "", "args": _enc(args), "kwargs": _enc(kwargs), "expected": _enc(exp_val), "expected_exc": exp_exc}})
                continue
        obs_val = None
        obs_exc = None
        tb_txt = ""
        case_ok = False
        try:
            if has_init:
                _resolved = _resolve_callable_in_ns(ns, fn_name, owner_class=case_owner, init_args=init_args, init_kwargs=init_kwargs)
                fn = _resolved if callable(_resolved) else (raw_fn if callable(raw_fn) else None)
                if not callable(fn):
                    failures.append({{"test_name": tname, "target_symbol": fn_name, "error_type": "MissingSymbolError", "message": f"{{fn_name}} is not callable", "traceback": "", "args": _enc(args), "kwargs": _enc(kwargs), "expected": _enc(exp_val), "expected_exc": exp_exc}})
                    continue
            obs_val = _invoke_case_fn(fn, args, kwargs, ns, owner_class=case_owner)
            if exp_exc:
                msg = f"Expected exception {{exp_exc}}, got {{obs_val!r}}"
                failures.append({{"test_name": tname, "target_symbol": fn_name, "error_type": "ExpectedExceptionMissing", "message": msg, "traceback": "", "args": _enc(args), "kwargs": _enc(kwargs), "expected_exc": exp_exc, "observed": _enc(obs_val)}})
            elif _strict_eq(obs_val, exp_val):
                case_ok = True
                passed_tests += 1
            else:
                msg = f"Expected {{exp_val!r}}, observed {{obs_val!r}}"
                failures.append({{"test_name": tname, "target_symbol": fn_name, "error_type": "AssertionError", "message": msg, "traceback": "", "args": _enc(args), "kwargs": _enc(kwargs), "expected": _enc(exp_val), "observed": _enc(obs_val)}})
        except Exception as exc:
            obs_exc = type(exc).__name__
            tb_txt = traceback.format_exc()
            if exp_exc and (obs_exc == exp_exc or any(b.__name__ == exp_exc for b in type(exc).__mro__)):
                case_ok = True
                passed_tests += 1
            else:
                msg = f"Expected {{('exception ' + str(exp_exc)) if exp_exc else repr(exp_val)}}, got {{obs_exc}}: {{exc}}"
                failures.append({{"test_name": tname, "target_symbol": fn_name, "error_type": obs_exc, "message": msg, "traceback": tb_txt, "args": _enc(args), "kwargs": _enc(kwargs), "expected": _enc(exp_val), "expected_exc": exp_exc, "observed_exc": obs_exc}})
        w_key = (case_owner, repr(init_args), repr(init_kwargs), fn_name, repr(args), repr(kwargs))
        if w_key not in seen_w:
            seen_w.add(w_key)
            io_witness_rows.append({{"fn_name": fn_name, "args": _enc(args), "kwargs": _enc(kwargs), "expected": _enc(exp_val), "expected_exc": exp_exc, "observed": _enc(obs_val), "observed_exc": obs_exc, "passed": case_ok, "origin": "general_lab_io"}})

    defined_test_fns = [
        st.name for st in test_tree.body
        if isinstance(st, ast.FunctionDef) and st.name.startswith("test_")
    ]
    for tname in defined_test_fns:
        tfn = test_ns.get(tname)
        if not callable(tfn):
            continue
        total_tests += 1
        try:
            sig = inspect.signature(tfn)
            req_pos = [p for p in sig.parameters.values() if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
            if len(req_pos) == 1:
                tfn(SimpleNamespace(**ns))
            else:
                tfn()
            passed_tests += 1
        except Exception as exc:
            failures.append({{"test_name": tname, "target_symbol": PRIMARY_SYM, "error_type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}})

    defined_tc_classes = [
        st.name for st in test_tree.body
        if isinstance(st, ast.ClassDef)
    ]
    for cname in defined_tc_classes:
        cls_obj = test_ns.get(cname)
        if not (isinstance(cls_obj, type) and issubclass(cls_obj, unittest.TestCase)):
            continue
        cls_suite = unittest.TestLoader().loadTestsFromTestCase(cls_obj)
        suite_res = unittest.TestResult()
        cls_suite.run(suite_res)
        raw_errs = list(suite_res.failures) + list(suite_res.errors)
        failed_case_ids = set()
        for failed_case, tb_str in raw_errs:
            failed_case_ids.add(id(failed_case))
            mname = getattr(failed_case, "_testMethodName", "") or str(failed_case)
            tname = f"{{cname}}.{{mname}}"
            lines = [ln for ln in str(tb_str or "").strip().splitlines() if ln.strip()]
            last_ln = lines[-1] if lines else "unittest failure"
            err_type = last_ln.split(":", 1)[0].strip() if ":" in last_ln else "AssertionError"
            msg = last_ln.split(":", 1)[1].strip() if ":" in last_ln else last_ln
            failures.append({{
                "test_name": tname,
                "target_symbol": PRIMARY_SYM,
                "error_type": err_type,
                "message": msg,
                "traceback": str(tb_str or ""),
            }})
        run_count = int(suite_res.testsRun)
        if run_count == 0 and raw_errs:
            run_count = len(failed_case_ids)
        total_tests += run_count
        passed_tests += max(0, run_count - len(failed_case_ids))

_assert_nodes = []
for st in test_tree.body:
    if isinstance(st, ast.Assert):
        _assert_nodes.append(st)
    elif isinstance(st, ast.FunctionDef) and st.name.startswith("test_"):
        _assert_nodes.extend(sub for sub in ast.walk(st) if isinstance(sub, ast.Assert))
    elif isinstance(st, ast.ClassDef):
        for m in st.body:
            if isinstance(m, ast.FunctionDef) and m.name.startswith("test_"):
                _assert_nodes.extend(sub for sub in ast.walk(m) if isinstance(sub, ast.Assert))

for sub in _assert_nodes:
    if isinstance(sub.test, ast.Compare) and len(sub.test.ops) == 1 and len(sub.test.comparators) == 1:
        op = sub.test.ops[0]
        if not isinstance(op, (ast.Eq, ast.Is)):
            continue
        call = sub.test.left
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in ns and not call.keywords):
            continue
        try:
            lit_args = [ast.literal_eval(a) for a in call.args]
            lit_exp = ast.literal_eval(sub.test.comparators[0])
        except Exception:
            continue
        w_key = (call.func.id, repr(lit_args), repr({{}}))
        if w_key in seen_w:
            continue
        seen_w.add(w_key)
        obs_v = None
        obs_e = None
        ok_w = False
        try:
            obs_v = ns[call.func.id](*lit_args)
            ok_w = _strict_eq(obs_v, lit_exp)
        except Exception as exc:
            obs_e = type(exc).__name__
        io_witness_rows.append({{"fn_name": call.func.id, "args": _enc(lit_args), "kwargs": {{}}, "expected": _enc(lit_exp), "expected_exc": None, "observed": _enc(obs_v), "observed_exc": obs_e, "passed": ok_w, "origin": "general_lab_assert"}})

_emit({{
    "passed": total_tests > 0 and len(failures) == 0,
    "stage_reached": "behavioral_suite",
    "passed_tests": passed_tests,
    "total_tests": total_tests,
    "failures": failures,
    "io_witness_rows": io_witness_rows,
}})
"""


_FILE_FRAME_RE = re.compile(r'File\s+"[^"]+",\s*line\s+\d+,\s*in\s+([^\s\n]+)')
_ARROW_FRAME_RE = re.compile(r"->\s*in\s+([A-Za-z_][A-Za-z0-9_]*)\s+line\s+\d+")
_WRAPPER_FRAME_NAMES = frozenset(
    {
        "<module>",
        "<lab_tests>",
        "<candidate>",
        "<string>",
        "<listcomp>",
        "<dictcomp>",
        "<setcomp>",
        "<genexpr>",
        "<lambda>",
        "exec",
        "runTest",
    }
)


def _is_non_test_callable_frame(name: str) -> bool:
    sym = str(name or "").strip()
    if not sym or sym in _WRAPPER_FRAME_NAMES:
        return False
    if sym.startswith("<") or sym.startswith("test_") or re.match(r"^t\d+_", sym):
        return False
    return sym.isidentifier()


def _extract_frame_symbols(text: str) -> List[str]:
    """Extract ordered unique non-test callable symbols (deepest `File ...` frames first)."""
    txt = str(text or "")
    if not txt:
        return []
    out: List[str] = []
    seen: Set[str] = set()

    for m in _ARROW_FRAME_RE.finditer(txt):
        fn = m.group(1).strip()
        if _is_non_test_callable_frame(fn) and fn not in seen:
            seen.add(fn)
            out.append(fn)

    file_frames = [m.group(1).strip() for m in _FILE_FRAME_RE.finditer(txt)]
    for fn in reversed(file_frames):
        if _is_non_test_callable_frame(fn) and fn not in seen:
            seen.add(fn)
            out.append(fn)
    return out


def _parse_general_lab_json(raw_stdout: str, raw_stderr: str) -> Optional[Dict[str, Any]]:
    for ln in reversed(f"{raw_stdout or ''}\n{raw_stderr or ''}".splitlines()):
        if "GENERAL_LAB_JSON:" in ln:
            try:
                parsed = json.loads(ln.split("GENERAL_LAB_JSON:", 1)[1].strip())
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
    return None


def capture_execution_traceback(
    rc: int,
    raw_stdout: str,
    raw_stderr: str,
    *,
    primary_symbol: str = "module",
    timed_out: bool = False,
    timeout_s: float = 15.0,
) -> Tuple[List[TestCaseFailure], List[str], str]:
    """Parse subprocess output, timeouts, crashes, and stack frames into failures, offending symbols, and bounded trace."""
    prim = str(primary_symbol or "module")
    combined_raw = f"{raw_stdout or ''}\n{raw_stderr or ''}".strip()

    if timed_out:
        tail_trace = combined_raw[-1200:]
        failure = TestCaseFailure(
            test_name="suite_timeout",
            target_symbol=prim,
            error_type="TimeoutExpired",
            message=f"Behavioral test suite timed out after {float(timeout_s):.1f}s",
            traceback=tail_trace,
        )
        syms = _extract_frame_symbols(tail_trace)
        if prim and prim not in syms and _is_non_test_callable_frame(prim):
            syms.append(prim)
        elif not syms and prim:
            syms = [prim]
        return [failure], syms or ([prim] if prim else []), tail_trace

    payload = _parse_general_lab_json(raw_stdout, raw_stderr)
    if payload is None:
        err_tail = combined_raw[-800:]
        failure = TestCaseFailure(
            test_name="runner_crash",
            target_symbol=prim,
            error_type="RunnerError",
            message=f"Runner exited rc={rc} without GENERAL_LAB_JSON",
            traceback=err_tail,
        )
        offending = _extract_frame_symbols(err_tail)
        if prim and prim not in offending and _is_non_test_callable_frame(prim):
            offending.append(prim)
        elif not offending and prim:
            offending = [prim]
        return [failure], offending, err_tail

    failures: List[TestCaseFailure] = []
    for raw_f in payload.get("failures") or []:
        if not isinstance(raw_f, dict):
            continue
        dec_args = _decode_runner_val(raw_f.get("args") or [])
        dec_kwargs = _decode_runner_val(raw_f.get("kwargs") or {})
        failures.append(
            TestCaseFailure(
                test_name=str(raw_f.get("test_name") or ""),
                target_symbol=str(raw_f.get("target_symbol") or prim),
                error_type=str(raw_f.get("error_type") or "AssertionError"),
                message=str(raw_f.get("message") or ""),
                traceback=str(raw_f.get("traceback") or ""),
                args=list(dec_args) if isinstance(dec_args, (list, tuple)) else [],
                kwargs=dict(dec_kwargs) if isinstance(dec_kwargs, dict) else {},
                expected=_decode_runner_val(raw_f.get("expected")),
                expected_exc=raw_f.get("expected_exc"),
                observed=_decode_runner_val(raw_f.get("observed")),
                observed_exc=raw_f.get("observed_exc"),
            )
        )

    offending_symbols: List[str] = []
    seen_syms: Set[str] = set()

    def _add_sym(sym: str) -> None:
        if sym and sym not in seen_syms and _is_non_test_callable_frame(sym):
            seen_syms.add(sym)
            offending_symbols.append(sym)

    trace_parts: List[str] = []
    for f in failures:
        for fn in _extract_frame_symbols(f.traceback):
            _add_sym(fn)
        if f.traceback.strip():
            trace_parts.append(f.traceback.strip())
        elif f.message.strip():
            trace_parts.append(f"FAIL {f.test_name} [{f.error_type}]: {f.message}")

    for fn in _extract_frame_symbols(raw_stderr or ""):
        _add_sym(fn)

    for f in failures:
        _add_sym(f.target_symbol)

    if str(raw_stderr or "").strip() and not trace_parts and failures:
        trace_parts.append(str(raw_stderr).strip())

    bounded_trace = "\n".join(trace_parts).strip()
    if len(bounded_trace) > 1200:
        bounded_trace = bounded_trace[-1200:]

    return failures, offending_symbols, bounded_trace


# ---------------------------------------------------------------------------
# IsolatedCodeRunner
# ---------------------------------------------------------------------------


class IsolatedCodeRunner:
    """Zero-LLM isolated execution engine implementing deterministic M4 verification."""

    def __init__(
        self,
        *,
        timeout_s: float = 15.0,
        bridge: Optional[Any] = None,
    ) -> None:
        self.timeout_s: float = float(timeout_s)
        self.bridge: Optional[Any] = bridge
        self.llm_calls: int = 0
        self._test_cache: Dict[str, str] = {}

    def _deref_rcg_record(self, ref_uri: str) -> Optional[Any]:
        if self.bridge is None or not hasattr(self.bridge, "dereference_rcg_refs"):
            return None
        resolved = self.bridge.dereference_rcg_refs([ref_uri])
        if not isinstance(resolved, dict):
            return None
        if "resolved_refs" in resolved and isinstance(resolved["resolved_refs"], dict):
            return resolved["resolved_refs"].get(ref_uri)
        return resolved.get(ref_uri)

    def _deref_text_if_ref(self, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        txt = str(value)
        if not txt.strip().startswith("@rcg/") or self.bridge is None:
            return txt
        rec = self._deref_rcg_record(txt.strip())
        if isinstance(rec, str):
            return rec
        if isinstance(rec, dict):
            for key in ("code", "source", "test_code", "text", "content", "rcg1_spec"):
                val = rec.get(key)
                if isinstance(val, str) and val.strip():
                    return val
        return txt

    def _persist_trace_to_bridge(self, primary_sym: str, trace_payload: Dict[str, Any]) -> None:
        if self.bridge is None:
            return
        trace_ref = f"@rcg/lab/trace/{primary_sym or 'module'}"
        if hasattr(self.bridge, "register_node") and callable(self.bridge.register_node):
            try:
                self.bridge.register_node(trace_ref, dict(trace_payload))
            except Exception:
                pass
        circuit = getattr(self.bridge, "circuit", None)
        if circuit is not None:
            if hasattr(circuit, "register_node") and callable(circuit.register_node):
                try:
                    circuit.register_node(
                        trace_ref,
                        designation="lab_trace",
                        text_for_sig=trace_ref,
                        certainty=1.0 if trace_payload.get("passed") else 0.2,
                        status="verified" if trace_payload.get("passed") else "failed",
                        metadata=dict(trace_payload),
                        deep_payload={
                            "entry_kind": "lab_trace",
                            "canonical_text": str(
                                trace_payload.get("bounded_trace")
                                or trace_payload.get("report")
                                or trace_ref
                            ),
                            **trace_payload,
                        },
                    )
                except Exception:
                    pass
            if hasattr(circuit, "received_context") and isinstance(circuit.received_context, dict):
                circuit.received_context[trace_ref] = dict(trace_payload)

    def build_worked_example_tests(
        self,
        target_node: Any,
        worked_examples: Optional[Sequence[Dict[str, Any] | str]],
    ) -> str:
        """Deterministically convert `worked_examples` (or `@rcg/input_analysis/data/*` refs) into `IO_CASES`."""
        if not worked_examples or is_exception_node(target_node):
            return ""
        target_name = str(_spec_attr(target_node, "name", "") or "").strip()

        raw_items: Sequence[Any] = [worked_examples] if isinstance(worked_examples, str) else worked_examples
        normalized_examples: List[Dict[str, Any]] = []
        for item in raw_items:
            if isinstance(item, dict):
                normalized_examples.append(item)
                continue
            if isinstance(item, str) and item.strip().startswith("@rcg/") and self.bridge is not None:
                rec = self._deref_rcg_record(item.strip())
                if not isinstance(rec, dict):
                    continue
                if isinstance(rec.get("worked_examples"), list):
                    normalized_examples.extend(x for x in rec["worked_examples"] if isinstance(x, dict))
                elif isinstance(rec.get("examples"), list):
                    normalized_examples.extend(x for x in rec["examples"] if isinstance(x, dict))
                elif isinstance(rec.get("worked_examples_by_symbol"), dict):
                    sym_map = rec["worked_examples_by_symbol"]
                    if target_name and isinstance(sym_map.get(target_name), list):
                        normalized_examples.extend(x for x in sym_map[target_name] if isinstance(x, dict))
                    else:
                        for ex_list in sym_map.values():
                            if isinstance(ex_list, list):
                                normalized_examples.extend(x for x in ex_list if isinstance(x, dict))
                elif rec.get("artifact_path"):
                    try:
                        disk_obj = json.loads(Path(str(rec["artifact_path"])).read_text(encoding="utf-8"))
                        sym_map = disk_obj.get("worked_examples_by_symbol") if isinstance(disk_obj, dict) else None
                        if isinstance(sym_map, dict):
                            if target_name and isinstance(sym_map.get(target_name), list):
                                normalized_examples.extend(x for x in sym_map[target_name] if isinstance(x, dict))
                            else:
                                for ex_list in sym_map.values():
                                    if isinstance(ex_list, list):
                                        normalized_examples.extend(x for x in ex_list if isinstance(x, dict))
                    except Exception:
                        pass
                elif "args" in rec or "inputs" in rec:
                    normalized_examples.append(rec)

        cases: List[Dict[str, Any]] = []
        for ex in normalized_examples:
            if not isinstance(ex, dict):
                continue
            fn_name = str(ex.get("fn") or ex.get("fn_name") or target_name)
            if "args" in ex:
                args = list(ex.get("args") or ())
                kwargs = dict(ex.get("kwargs") or {})
            elif isinstance(ex.get("inputs"), dict):
                args = list(ex["inputs"].values())
                kwargs = {}
            elif isinstance(ex.get("inputs"), (list, tuple)):
                args = list(ex["inputs"])
                kwargs = {}
            else:
                continue

            entry: Dict[str, Any] = {"fn": fn_name, "args": args, "kwargs": kwargs}
            if ex.get("expected_exc"):
                entry["expected_exc"] = str(ex["expected_exc"])
            elif isinstance(ex.get("output"), dict) and ex["output"].get("__type__") == "exception":
                entry["expected_exc"] = str(ex["output"].get("exc_type") or "Exception")
            else:
                out_val = ex["expected"] if "expected" in ex else ex.get("output")
                sent = decode_exception_sentinel(out_val)
                if sent is not None:
                    entry["expected_exc"] = sent[0]
                else:
                    entry["expected"] = out_val
            cases.append(entry)

        if not cases:
            return ""
        code = f"IO_CASES = {repr(cases)}\n"
        try:
            ast.parse(code)
            return code
        except SyntaxError:
            return ""

    def execute_behavioral_cases(
        self,
        candidate_code: str,
        test_code: str,
        target_symbols: Sequence[str],
        *,
        run_probe_fn: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
        timeout_s: Optional[float] = None,
        oop_owner_class: str = "",
        oop_method_name: str = "",
    ) -> BehavioralVerificationResult:
        """Execute `test_code` against `candidate_code` in `python -I -B` or `run_probe_fn`."""
        eff_cand = self._deref_text_if_ref(candidate_code) or ""
        eff_tests = self._deref_text_if_ref(test_code) or ""
        eff_timeout = float(self.timeout_s if timeout_s is None else timeout_s)
        syms = [str(s) for s in target_symbols if str(s)]
        primary_sym = syms[0] if syms else "module"
        runner_script = build_isolated_runner_script(
            eff_cand,
            eff_tests,
            syms,
            oop_owner_class=oop_owner_class,
            oop_method_name=oop_method_name,
        )
        job_name = f"general-lab-{primary_sym}"

        if run_probe_fn is not None:
            rc, raw_out, raw_err = run_probe_fn(runner_script, job_name)
        else:
            with tempfile.TemporaryDirectory() as tmpdir:
                script_path = Path(tmpdir) / "run_lab_suite.py"
                script_path.write_text(runner_script, encoding="utf-8")
                try:
                    proc = subprocess.run(
                        [sys.executable, "-I", "-B", str(script_path)],
                        capture_output=True,
                        text=True,
                        timeout=eff_timeout,
                        cwd=tmpdir,
                    )
                    rc, raw_out, raw_err = proc.returncode, proc.stdout, proc.stderr
                except subprocess.TimeoutExpired as exc:
                    t_out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else str(exc.stdout or "")
                    t_err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else str(exc.stderr or "")
                    failures, offending_syms, bounded_trace = capture_execution_traceback(
                        -1,
                        t_out,
                        t_err,
                        primary_symbol=primary_sym,
                        timed_out=True,
                        timeout_s=eff_timeout,
                    )
                    rep = f"0/1 PASS: TimeoutExpired after {eff_timeout:.1f}s"
                    self._persist_trace_to_bridge(
                        primary_sym,
                        {
                            "passed": False,
                            "stage_reached": "timeout",
                            "passed_tests": 0,
                            "total_tests": 1,
                            "offending_symbols": offending_syms,
                            "bounded_trace": bounded_trace,
                            "report": rep,
                        },
                    )
                    return BehavioralVerificationResult(
                        passed=False,
                        stage_reached="timeout",
                        passed_tests=0,
                        total_tests=1,
                        structural_ok=True,
                        failures=failures,
                        synthesized_test_code=eff_tests,
                        raw_stdout=t_out,
                        raw_stderr=t_err,
                        report=rep,
                        llm_calls=0,
                        structural_only=False,
                    )

        payload = _parse_general_lab_json(raw_out, raw_err)
        failures, offending_syms, bounded_trace = capture_execution_traceback(
            rc,
            raw_out,
            raw_err,
            primary_symbol=primary_sym,
        )

        if payload is None:
            rep = f"0/1 PASS: Runner exited rc={rc}: {bounded_trace}"
            self._persist_trace_to_bridge(
                primary_sym,
                {
                    "passed": False,
                    "stage_reached": "runner_crash",
                    "passed_tests": 0,
                    "total_tests": 1,
                    "offending_symbols": offending_syms,
                    "bounded_trace": bounded_trace,
                    "report": rep,
                },
            )
            return BehavioralVerificationResult(
                passed=False,
                stage_reached="runner_crash",
                passed_tests=0,
                total_tests=1,
                structural_ok=True,
                failures=failures,
                synthesized_test_code=eff_tests,
                raw_stdout=raw_out,
                raw_stderr=raw_err,
                report=rep,
                llm_calls=0,
                structural_only=False,
            )

        param_cache: Dict[Tuple[str, str, str], Tuple[str, ...]] = {}
        witnesses: List[LeafWitness] = []
        eff_owner_cls = str(oop_owner_class or "").strip()
        eff_method_nm = str(oop_method_name or "").strip()
        for row in payload.get("io_witness_rows") or []:
            if not isinstance(row, dict):
                continue
            fn_nm = str(row.get("fn_name") or primary_sym)
            pcache_key = (fn_nm, eff_owner_cls, eff_method_nm)
            if pcache_key not in param_cache:
                param_cache[pcache_key] = _extract_param_names_from_code(
                    eff_cand,
                    fn_nm,
                    owner_class=eff_owner_cls,
                    method_name=eff_method_nm,
                )
            dec_w_args = _decode_runner_val(row.get("args") or [])
            w_args = tuple(dec_w_args) if isinstance(dec_w_args, (list, tuple)) else ()
            dec_w_kwargs = _decode_runner_val(row.get("kwargs") or {})
            w_kwargs = dict(dec_w_kwargs) if isinstance(dec_w_kwargs, dict) else {}
            raw_pnames = param_cache[pcache_key]
            if (
                raw_pnames
                and raw_pnames[0] in ("self", "cls")
                and raw_pnames[0] not in w_kwargs
                and len(w_args) <= len(raw_pnames) - 1
            ):
                raw_pnames = raw_pnames[1:]
            pnames = raw_pnames or tuple(f"arg_{i}" for i in range(len(w_args)))
            witnesses.append(
                LeafWitness(
                    fn_name=fn_nm,
                    param_names=pnames,
                    args=w_args,
                    kwargs=w_kwargs,
                    expected=_decode_runner_val(row.get("expected")),
                    expected_exc=row.get("expected_exc"),
                    observed=_decode_runner_val(row.get("observed")),
                    observed_exc=row.get("observed_exc"),
                    passed=row.get("passed"),
                    origin=str(row.get("origin") or "general_lab_io"),
                )
            )

        witness_block = (
            format_structured_witness_report(primary_sym, witnesses) if len(witnesses) >= 2 else ""
        )
        passed_n = int(payload.get("passed_tests", 0))
        total_n = int(payload.get("total_tests", 0))
        structural_only = total_n == 0
        passed_flag = bool(payload.get("passed", False)) and (total_n > 0) and (len(failures) == 0)
        is_ncvm = is_non_crashing_value_mismatch(failures)

        rep_lines = [f"{passed_n}/{total_n} PASS"]
        for fail in failures[:6]:
            rep_lines.append(f"FAIL {fail.test_name} [{fail.error_type}]: {fail.message}")
            if fail.traceback.strip():
                rep_lines.append(fail.traceback.strip()[-500:])
        if witness_block:
            rep_lines.append(witness_block)
        report_txt = "\n".join(rep_lines)

        self._persist_trace_to_bridge(
            primary_sym,
            {
                "passed": passed_flag,
                "stage_reached": str(payload.get("stage_reached") or "behavioral_suite"),
                "passed_tests": passed_n,
                "total_tests": total_n,
                "offending_symbols": offending_syms,
                "bounded_trace": bounded_trace,
                "witness_report_block": witness_block,
                "report": report_txt,
            },
        )

        return BehavioralVerificationResult(
            passed=passed_flag,
            stage_reached=str(payload.get("stage_reached") or "behavioral_suite"),
            passed_tests=passed_n,
            total_tests=total_n,
            structural_ok=True,
            structural_errors=[],
            failures=failures,
            extracted_witnesses=witnesses,
            witness_report_block=witness_block,
            synthesized_test_code=eff_tests,
            raw_stdout=raw_out,
            raw_stderr=raw_err,
            report=report_txt,
            llm_calls=0,
            is_non_crashing_value_mismatch=is_ncvm,
            structural_only=structural_only,
        )

    def verify_exception_and_component_fast(
        self,
        node_name: str,
        candidate_code: str,
        *,
        node_kind: str = "exception",
        deps_code: str = "",
        forbidden_super_nodes: Sequence[str] = (),
        allowed_self_methods: Sequence[str] = (),
        target_method_name: Optional[str] = None,
        skip_class_names: Sequence[str] = (),
    ) -> BehavioralVerificationResult:
        """Zero-LLM fast structural gate for exception classes and `component_class` containers.

        Always marks `structural_only=True` because zero behavioral `IO_CASES` execute.
        """
        mode = str(node_kind or "exception").strip().lower()
        if mode == "component_class":
            cand_src = str(candidate_code or "").strip()
            try:
                cand_tree = ast.parse(cand_src)
            except SyntaxError as exc:
                msg = f"SyntaxError in `{node_name}`: {exc}"
                return BehavioralVerificationResult(
                    passed=False,
                    stage_reached="component_class_fast_gate",
                    passed_tests=0,
                    total_tests=1,
                    structural_ok=False,
                    structural_errors=[msg],
                    llm_calls=0,
                    structural_only=True,
                    report=f"0/1 PASS: {msg}",
                )

            cls_defs = [
                stmt
                for stmt in cand_tree.body
                if isinstance(stmt, ast.ClassDef) and stmt.name == node_name
            ]
            if not cls_defs:
                msg = f"Missing class definition `{node_name}`"
                return BehavioralVerificationResult(
                    passed=False,
                    stage_reached="component_class_fast_gate",
                    passed_tests=0,
                    total_tests=1,
                    structural_ok=False,
                    structural_errors=[msg],
                    llm_calls=0,
                    structural_only=True,
                    report=f"0/1 PASS: {msg}",
                )

            deps_src = str(deps_code or "").strip()
            check_src = cand_src
            if deps_src:
                try:
                    deps_tree = ast.parse(deps_src)
                    deps_has_cls = any(
                        isinstance(stmt, ast.ClassDef) and stmt.name == node_name
                        for stmt in deps_tree.body
                    )
                except SyntaxError:
                    deps_has_cls = False
                cand_is_stub_container = (
                    len(cand_tree.body) == 1
                    and isinstance(cand_tree.body[0], ast.ClassDef)
                    and cand_tree.body[0].name == node_name
                    and all(_is_stub_stmt(st) for st in cand_tree.body[0].body)
                )
                if deps_has_cls and cand_is_stub_container:
                    check_src = deps_src
                else:
                    check_src = f"{deps_src}\n\n{cand_src}"

            oop_ok, oop_errs = run_oop_safety_gate(
                check_src,
                forbidden_super_nodes=forbidden_super_nodes,
                check_duplicate_top_level=True,
                allowed_self_methods=allowed_self_methods,
                target_method_name=target_method_name,
                skip_class_names=skip_class_names,
            )
            if not oop_ok:
                return BehavioralVerificationResult(
                    passed=False,
                    stage_reached="component_class_fast_gate",
                    passed_tests=0,
                    total_tests=max(1, len(oop_errs)),
                    structural_ok=False,
                    structural_errors=list(oop_errs),
                    llm_calls=0,
                    structural_only=True,
                    report=(
                        f"0/{max(1, len(oop_errs))} PASS: component class `{node_name}` "
                        f"failed OOP safety gate: {'; '.join(oop_errs)}"
                    ),
                )

            return BehavioralVerificationResult(
                passed=True,
                stage_reached="component_class_fast_gate",
                passed_tests=1,
                total_tests=1,
                structural_ok=True,
                llm_calls=0,
                structural_only=True,
                report=f"COMPONENT_CLASS_FAST_PASS (1/1): `{node_name}` passed AST and OOP safety gates (0 LLM calls)",
            )

        # Exception fast gate
        src = str(candidate_code or "")
        try:
            ast.parse(src)
            ns: Dict[str, Any] = {}
            exec(compile(src, "<exception_fast_gate>", "exec"), ns)
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            return BehavioralVerificationResult(
                passed=False,
                stage_reached="exception_fast_gate",
                passed_tests=0,
                total_tests=1,
                structural_ok=False,
                structural_errors=[msg],
                llm_calls=0,
                structural_only=True,
                report=f"0/1 PASS: Exception fast gate failed for `{node_name}`: {msg}",
            )

        if node_name not in ns:
            msg = f"Missing exception symbol `{node_name}`"
            return BehavioralVerificationResult(
                passed=False,
                stage_reached="exception_fast_gate",
                passed_tests=0,
                total_tests=1,
                structural_ok=False,
                structural_errors=[msg],
                llm_calls=0,
                structural_only=True,
                report=f"0/1 PASS: {msg}",
            )

        obj = ns[node_name]
        if not (isinstance(obj, type) and issubclass(obj, BaseException)):
            msg = f"`{node_name}` must subclass Exception/BaseException"
            return BehavioralVerificationResult(
                passed=False,
                stage_reached="exception_fast_gate",
                passed_tests=0,
                total_tests=1,
                structural_ok=False,
                structural_errors=[msg],
                llm_calls=0,
                structural_only=True,
                report=f"0/1 PASS: {msg}",
            )

        try:
            inst = obj("probe")
            if not isinstance(inst, BaseException):
                raise TypeError(f"{node_name}('probe') did not yield a BaseException instance")
        except Exception as exc:
            msg = f"Failed to instantiate {node_name}('probe'): {type(exc).__name__}: {exc}"
            return BehavioralVerificationResult(
                passed=False,
                stage_reached="exception_fast_gate",
                passed_tests=0,
                total_tests=1,
                structural_ok=False,
                structural_errors=[msg],
                llm_calls=0,
                structural_only=True,
                report=f"0/1 PASS: {msg}",
            )

        base_nm = obj.__bases__[0].__name__ if obj.__bases__ else "BaseException"
        return BehavioralVerificationResult(
            passed=True,
            stage_reached="exception_fast_gate",
            passed_tests=1,
            total_tests=1,
            structural_ok=True,
            llm_calls=0,
            structural_only=True,
            report=f"EXCEPTION_FAST_PASS (1/1): `{node_name}` subclasses {base_nm} and instantiates cleanly (0 LLM calls)",
        )

    def verify_node(
        self,
        node: Any,
        candidate_code: str,
        *,
        deps_code: str = "",
        worked_examples: Optional[Sequence[Dict[str, Any] | str]] = None,
        run_probe_fn: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
        test_code: Optional[str] = None,
        test_code_override: Optional[str] = None,
        test_source: str = "",
        extra_known_globals: Sequence[str] | Set[str] = (),
        forbidden_super_nodes: Sequence[str] = (),
        allowed_self_methods: Sequence[str] = (),
        target_method_name: Optional[str] = None,
        skip_class_names: Sequence[str] = (),
        direct_sub_nodes: Sequence[Any] = (),
        assembled_deps_code: str = "",
        **legacy_kwargs: Any,
    ) -> BehavioralVerificationResult:
        """Run Stage 1 structural+OOP gate and zero-LLM behavioral test execution for a single node."""
        extra_forbidden = legacy_kwargs.pop("forbidden_ancestors", ()) or ()
        if extra_forbidden:
            forbidden_super_nodes = tuple(dict.fromkeys([*forbidden_super_nodes, *extra_forbidden]))
        del legacy_kwargs
        eff_cand = self._deref_text_if_ref(candidate_code) or ""
        raw_test = test_code if test_code is not None else test_code_override
        eff_test_code = self._deref_text_if_ref(raw_test) if raw_test is not None else None
        node_name = str(_spec_attr(node, "name", "") or "").strip() or "node"
        eff_deps = assembled_deps_code or deps_code

        if is_component_class_node(node) and eff_test_code is None:
            return self.verify_exception_and_component_fast(
                node_name,
                eff_cand,
                node_kind="component_class",
                deps_code=eff_deps,
                forbidden_super_nodes=forbidden_super_nodes,
                allowed_self_methods=allowed_self_methods,
                target_method_name=target_method_name,
                skip_class_names=skip_class_names,
            )

        eff_skip_classes: Set[str] = {
            str(x).strip() for x in (skip_class_names or ()) if str(x).strip()
        }
        node_kind_l = str(_spec_attr(node, "kind", "") or "").strip().lower()
        if not is_component_class_node(node) and node_kind_l != "class":
            meta = _spec_attr(node, "metadata", None)
            if isinstance(meta, dict) and str(meta.get("oop_role") or "").strip() == "thin_wrapper":
                comp_cls = str(meta.get("oop_component_class") or "").strip()
                if comp_cls:
                    eff_skip_classes.add(comp_cls)

        eff_known_globals: Set[str] = {
            str(x).strip() for x in (extra_known_globals or ()) if str(x).strip()
        }
        if eff_deps.strip():
            eff_known_globals |= _extract_top_defined_names(eff_deps)

        gate_ok, gate_stage, gate_errs = run_structural_gates(
            eff_cand,
            [node],
            extra_known_globals=eff_known_globals,
            forbidden_super_nodes=forbidden_super_nodes,
            allowed_self_methods=allowed_self_methods,
            target_method_name=target_method_name,
            skip_class_names=sorted(eff_skip_classes),
            node=node,
            direct_sub_nodes=direct_sub_nodes,
            assembled_deps_code=eff_deps,
        )
        if not gate_ok:
            return BehavioralVerificationResult(
                passed=False,
                stage_reached=gate_stage,
                passed_tests=0,
                total_tests=max(1, len(gate_errs)),
                structural_ok=False,
                structural_errors=gate_errs,
                llm_calls=0,
                structural_only=True,
                report=f"0/{max(1, len(gate_errs))} PASS: Stage 1 gate ({gate_stage}) failed for {node_name}: {'; '.join(gate_errs)}",
            )

        if is_exception_node(node) and eff_test_code is None:
            return self.verify_exception_and_component_fast(
                node_name,
                eff_cand,
                node_kind="exception",
            )

        if is_internal_helper_node(node) and eff_test_code is None and not worked_examples:
            return BehavioralVerificationResult(
                passed=True,
                stage_reached="helper_structural_oop_gate",
                passed_tests=1,
                total_tests=1,
                structural_ok=True,
                llm_calls=0,
                structural_only=True,
                report=f"STRUCTURAL_OOP_PASS (1/1): internal helper `{node_name}` passed AST, OOP, arity, and anti-circularity gates (0 LLM calls)",
            )

        eff_source = str(test_source or "").strip()
        if eff_test_code is not None and str(eff_test_code).strip():
            suite_code = str(eff_test_code)
            eff_source = eff_source or "override"
        elif worked_examples:
            suite_code = self.build_worked_example_tests(node, worked_examples)
            eff_source = eff_source or "worked_examples"
        else:
            suite_code = ""

        if not str(suite_code or "").strip():
            return BehavioralVerificationResult(
                passed=True,
                stage_reached="STRUCTURAL_ONLY_PASS",
                passed_tests=1,
                total_tests=1,
                structural_ok=True,
                llm_calls=0,
                structural_only=True,
                report="STRUCTURAL_ONLY_PASS (1/1): callable non-stub matches arity (no behavioral test suite provided)",
            )

        raw_meta = _spec_attr(node, "metadata", None)
        meta_dict = raw_meta if isinstance(raw_meta, dict) else {}
        ratified_sym = str(meta_dict.get("ratified_symbol") or "").strip()
        owner_cls = str(meta_dict.get("oop_owner_class") or _spec_attr(node, "owner_class", "") or "").strip()
        eff_meth = str(target_method_name or meta_dict.get("oop_method_name") or "").strip()
        if "." in ratified_sym:
            r_cls, r_meth = (p.strip() for p in ratified_sym.split(".", 1))
            owner_cls = owner_cls or r_cls
            eff_meth = eff_meth or r_meth

        res = self.execute_behavioral_cases(
            eff_cand,
            suite_code,
            [node_name],
            run_probe_fn=run_probe_fn,
            oop_owner_class=owner_cls,
            oop_method_name=eff_meth,
        )
        res.llm_calls = 0
        if not res.passed and res.structural_ok and res.is_non_crashing_value_mismatch:
            if eff_source == "m3c":
                res.conflict_reports = [
                    c.to_dict()
                    for c in build_conflict_reports(
                        node,
                        res.failures,
                        test_code=suite_code,
                        raw_trace=res.report,
                    )
                ]
        return res

    def build_node_check_fn(
        self,
        node: Any,
        *,
        task_spec: str = "",
        backend: Any = None,
        co_node_specs: Sequence[Any] = (),
        worked_examples: Optional[Sequence[Dict[str, Any] | str]] = None,
        grounding_latent_ids: Sequence[str] = (),
        run_probe_fn: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
        test_code: Optional[str] = None,
        test_code_override: Optional[str] = None,
        test_source: str = "",
        forbidden_super_nodes: Sequence[str] = (),
        forbidden_ancestors: Sequence[str] = (),
        allow_helper_llm_synthesis: bool = False,
        allowed_self_methods: Sequence[str] = (),
        target_method_name: Optional[str] = None,
        skip_class_names: Sequence[str] = (),
    ) -> Callable[[str, Optional[str]], Tuple[bool, str]]:
        """Build a `(eval_code, isolated_code=None) -> (ok, report)` check callable wrapping `verify_node`."""
        del task_spec, backend, co_node_specs, grounding_latent_ids, allow_helper_llm_synthesis
        eff_forbidden = tuple(dict.fromkeys([*forbidden_super_nodes, *forbidden_ancestors]))

        def _check(eval_code: str, isolated_code: Optional[str] = None) -> Tuple[bool, str]:
            _check.last_result = None  # type: ignore[attr-defined]
            if isolated_code is not None and str(isolated_code).strip():
                iso_ok, iso_errs = run_structural_contract_gate(isolated_code, [node])
                iso_oop_ok, iso_oop_errs = run_oop_safety_gate(
                    isolated_code,
                    forbidden_super_nodes=eff_forbidden,
                    allowed_self_methods=allowed_self_methods,
                    target_method_name=target_method_name,
                )
                if not iso_ok or not iso_oop_ok:
                    node_name = str(_spec_attr(node, "name", "") or "node")
                    all_iso_errs = list(iso_errs) + list(iso_oop_errs)
                    return False, f"0/1 PASS: Structural/OOP gate failed for {node_name}: {'; '.join(all_iso_errs)}"
            eff_skip: Set[str] = {
                str(x).strip() for x in (skip_class_names or ()) if str(x).strip()
            }
            node_kind_l = str(_spec_attr(node, "kind", "") or "").strip().lower()
            if (
                isolated_code is not None
                and str(isolated_code).strip()
                and not is_component_class_node(node)
                and node_kind_l != "class"
            ):
                node_meta = _spec_attr(node, "metadata", None)
                node_owner_cls = str(
                    _spec_attr(node, "owner_class", "")
                    or (node_meta.get("oop_owner_class") if isinstance(node_meta, dict) else "")
                    or ""
                ).strip()
                try:
                    eval_tree = ast.parse(str(eval_code or ""))
                    iso_tree = ast.parse(str(isolated_code or ""))
                    iso_cls_names = {
                        st.name for st in iso_tree.body if isinstance(st, ast.ClassDef)
                    }
                    for st in eval_tree.body:
                        if isinstance(st, ast.ClassDef):
                            if st.name not in iso_cls_names and st.name != node_owner_cls:
                                eff_skip.add(st.name)
                except SyntaxError:
                    pass
            res = self.verify_node(
                node,
                eval_code,
                worked_examples=worked_examples,
                run_probe_fn=run_probe_fn,
                test_code=test_code,
                test_code_override=test_code_override,
                test_source=test_source,
                forbidden_super_nodes=eff_forbidden,
                allowed_self_methods=allowed_self_methods,
                target_method_name=target_method_name,
                skip_class_names=sorted(eff_skip),
            )
            _check.last_result = res  # type: ignore[attr-defined]
            return res.passed, res.report

        _check.last_result = None  # type: ignore[attr-defined]
        return _check

    def verify_module(
        self,
        nodes: Sequence[Any],
        assembled_code: str,
        *,
        worked_examples: Optional[Sequence[Dict[str, Any] | str]] = None,
        run_probe_fn: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
        test_code: Optional[str] = None,
        test_code_override: Optional[str] = None,
        test_source: str = "",
        **legacy_kwargs: Any,
    ) -> BehavioralVerificationResult:
        """Verify all non-root nodes structurally and execute module-level behavioral tests (0 LLM calls)."""
        del legacy_kwargs
        eff_code = self._deref_text_if_ref(assembled_code) or ""
        non_root = [
            n
            for n in nodes
            if str(_spec_attr(n, "kind", "") or "").lower() != "package"
            and int(_spec_attr(n, "level", 1) or 0) > 0
        ]
        target_nodes = (
            non_root
            or [n for n in nodes if str(_spec_attr(n, "kind", "") or "").lower() != "package"]
            or list(nodes)
        )
        gate_ok, gate_stage, gate_errs = run_structural_gates(eff_code, target_nodes)
        if not gate_ok:
            return BehavioralVerificationResult(
                passed=False,
                stage_reached=gate_stage,
                passed_tests=0,
                total_tests=max(1, len(gate_errs)),
                structural_ok=False,
                structural_errors=gate_errs,
                llm_calls=0,
                structural_only=True,
                report=f"0/{max(1, len(gate_errs))} PASS: Module structural/OOP gate ({gate_stage}) failed: {'; '.join(gate_errs)}",
            )

        target_syms = [
            str(_spec_attr(n, "name", "") or "").strip()
            for n in target_nodes
            if str(_spec_attr(n, "name", "") or "").strip()
        ]
        primary_node = next(
            (n for n in target_nodes if not is_exception_node(n)),
            target_nodes[0] if target_nodes else {"name": "module"},
        )
        raw_test = test_code if test_code is not None else test_code_override
        eff_test_code = self._deref_text_if_ref(raw_test) if raw_test is not None else None
        eff_source = str(test_source or "").strip()
        if eff_test_code is not None and str(eff_test_code).strip():
            suite_code = str(eff_test_code)
            eff_source = eff_source or "override"
        elif worked_examples:
            suite_code = self.build_worked_example_tests(primary_node, worked_examples)
            eff_source = eff_source or "worked_examples"
        else:
            suite_code = ""

        if not str(suite_code or "").strip():
            return BehavioralVerificationResult(
                passed=True,
                stage_reached="STRUCTURAL_ONLY_PASS",
                passed_tests=1,
                total_tests=1,
                structural_ok=True,
                llm_calls=0,
                structural_only=True,
                report="STRUCTURAL_ONLY_PASS (1/1): all module symbols pass structural contract gate (no behavioral test suite provided)",
            )

        res = self.execute_behavioral_cases(
            eff_code,
            suite_code,
            target_syms,
            run_probe_fn=run_probe_fn,
        )
        res.llm_calls = 0
        if not res.passed and res.structural_ok and res.is_non_crashing_value_mismatch:
            if eff_source == "m3c":
                res.conflict_reports = [
                    c.to_dict()
                    for c in build_conflict_reports(
                        primary_node,
                        res.failures,
                        test_code=suite_code,
                        raw_trace=res.report,
                    )
                ]
        return res


__all__ = [
    "BehavioralVerificationResult",
    "IsolatedCodeRunner",
    "ModuleConflictReport",
    "TestCaseFailure",
    "build_conflict_reports",
    "build_isolated_runner_script",
    "capture_execution_traceback",
    "check_composer_ast_delegation",
    "is_component_class_node",
    "is_exception_node",
    "is_internal_helper_node",
    "is_non_crashing_value_mismatch",
    "run_oop_safety_gate",
    "run_structural_contract_gate",
    "run_structural_gates",
]
