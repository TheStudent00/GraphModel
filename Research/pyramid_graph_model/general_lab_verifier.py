"""Task-agnostic three-stage behavioral verifier for M4 Laboratory.

Stage 1 (`run_structural_contract_gate`): AST gate verifying symbol definitions,
exception class declarations, non-stub function bodies, and positional arity.
Stage 2 (`GeneralLabVerifier.synthesize_behavioral_tests`): Spec- and contract-driven
synthesis of `IO_CASES` and `test_*` suites (or deterministic `worked_examples` lowering).
Stage 3 (`GeneralLabVerifier.execute_behavioral_suite`): Isolated subprocess execution
capturing per-case failures, tracebacks, and structured `LeafWitness` tables for M4.

Strict PlanPlan lexical purity: uses ONLY `super_node`, `node`, `sub_node`, `co-node`.
"""

from __future__ import annotations

import ast
import hashlib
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

from Research.pyramid_graph_model.leaf_solver_witness_bridge import (  # noqa: E402
    LeafWitness,
    decode_exception_sentinel,
    format_structured_witness_report,
)


@dataclass
class TestCaseFailure:
    """Detailed failure record for a single `IO_CASES` entry or `test_*` function."""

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
        """Serialize failure record into a JSON-friendly dictionary."""
        return asdict(self)


@dataclass
class BehavioralVerificationResult:
    """Structured outcome across structural gate, test synthesis, and suite execution."""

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

    def to_dict(self) -> Dict[str, Any]:
        """Serialize verification result into a JSON-friendly dictionary."""
        out = asdict(self)
        out["extracted_witnesses"] = [w.to_witness_dict() for w in self.extracted_witnesses]
        return out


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
    forbidden_ancestors: Sequence[str] = (),
    check_duplicate_top_level: bool = True,
    allowed_self_methods: Optional[Sequence[str]] = None,
    target_method_name: Optional[str] = None,
    skip_class_names: Sequence[str] = (),
) -> Tuple[bool, List[str]]:
    """Zero-LLM AST gate catching duplicate top-level defs, unresolved self.<attr>() calls, and circular calls."""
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

    forb = {str(x).strip() for x in (forbidden_ancestors or ()) if str(x).strip()}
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
    """Stage 1: AST gate checking symbol existence, non-stub bodies, exception classes, and arity."""
    src = str(candidate_code or "")
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return False, [f"SyntaxError: {exc}"]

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


def _extract_fenced_python(raw_text: str) -> str:
    txt = str(raw_text or "").strip()
    if not txt:
        return ""
    blocks = re.findall(r"```python\s*\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return "\n\n".join(b.strip() for b in blocks if b.strip()).strip()
    any_blocks = re.findall(r"```([a-zA-Z0-9_-]*)\s*\n(.*?)```", txt, flags=re.DOTALL)
    if any_blocks:
        py_blocks = [body.strip() for lang, body in any_blocks if lang.strip().lower() in ("", "py", "python")]
        if not py_blocks:
            return ""
        return "\n\n".join(py_blocks).strip()
    m_unclosed = re.search(r"(?im)^[ \t]*```(?:python|py)?[ \t]*\r?\n", txt)
    if m_unclosed:
        body = txt[m_unclosed.end() :]
        body = re.sub(r"(?:^|\r?\n)[ \t]*`{1,3}[ \t]*$", "", body)
        return body.strip()
    return txt


def _clean_synthesized_test_code(raw_code: str) -> str:
    kept: List[str] = []
    for ln in str(raw_code or "").splitlines():
        s = ln.strip()
        if re.match(r"^(from\s+(candidate|solution|target|module)\s+import\s+|import\s+(candidate|solution|target)\b)", s):
            continue
        kept.append(ln)
    return "\n".join(kept).strip()


def _is_testcase_base(base: ast.expr) -> bool:
    if isinstance(base, ast.Name):
        return base.id == "TestCase"
    if isinstance(base, ast.Attribute):
        return base.attr == "TestCase"
    return False


def _has_non_io_tests(tree: ast.Module) -> bool:
    """Return True when `tree` defines `test_*` functions, `TestCase` classes, or top-level `assert`."""
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name.startswith("test_"):
            return True
        if isinstance(stmt, ast.ClassDef) and any(_is_testcase_base(b) for b in stmt.bases):
            if any(
                isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name.startswith("test_")
                for m in stmt.body
            ):
                return True
        if isinstance(stmt, ast.Assert):
            return True
    return False


def _is_valid_test_suite_ast(test_code: str) -> bool:
    if not str(test_code or "").strip():
        return False
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return False
    if _has_non_io_tests(tree):
        return True
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "IO_CASES":
                    if isinstance(stmt.value, (ast.List, ast.Tuple)) and len(stmt.value.elts) > 0:
                        return True
    return False


def _salvage_truncated_test_suite(raw_code: str) -> str:
    """Deterministically recover valid leading IO_CASES or test_* blocks from truncated test output."""
    code = str(raw_code or "").strip()
    if not code:
        return ""
    if _is_valid_test_suite_ast(code):
        return code

    m_io = re.search(r"(?m)^[ \t]*IO_CASES\s*=\s*\[", code)
    if m_io is not None:
        prefix_raw = code[: m_io.start()].strip()
        prefix = ""
        if prefix_raw:
            try:
                ast.parse(prefix_raw)
                prefix = prefix_raw + "\n\n"
            except SyntaxError:
                prefix = ""
        n = len(code)
        i = m_io.end()
        depth_list = 1
        brace_depth = 0
        paren_depth = 0
        in_str: Optional[str] = None
        in_comment = False
        dict_start: Optional[int] = None
        valid_items: List[str] = []
        while i < n:
            ch = code[i]
            if in_comment:
                if ch == "\n":
                    in_comment = False
                i += 1
                continue
            if in_str is not None:
                if ch == "\\":
                    i += 2
                    continue
                if len(in_str) == 3:
                    if code.startswith(in_str, i):
                        in_str = None
                        i += 3
                        continue
                    i += 1
                    continue
                if ch == in_str:
                    in_str = None
                i += 1
                continue
            if ch == "#":
                in_comment = True
                i += 1
                continue
            if code.startswith("'''", i) or code.startswith('"""', i):
                in_str = code[i : i + 3]
                i += 3
                continue
            if ch in ("'", '"'):
                in_str = ch
                i += 1
                continue
            if ch == "[":
                depth_list += 1
            elif ch == "]":
                depth_list -= 1
                if depth_list <= 0:
                    break
            elif ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth = max(0, paren_depth - 1)
            elif ch == "{":
                if depth_list == 1 and brace_depth == 0 and paren_depth == 0 and dict_start is None:
                    dict_start = i
                brace_depth += 1
            elif ch == "}":
                brace_depth = max(0, brace_depth - 1)
                if depth_list == 1 and brace_depth == 0 and paren_depth == 0 and dict_start is not None:
                    span = code[dict_start : i + 1].strip()
                    dict_start = None
                    try:
                        ast.parse(f"_X = [{span}]")
                        valid_items.append(span)
                    except SyntaxError:
                        pass
            i += 1

        if depth_list <= 0:
            lines = code.splitlines()
            for end_idx in range(len(lines) - 1, 0, -1):
                trimmed = "\n".join(lines[:end_idx]).strip()
                if trimmed and _is_valid_test_suite_ast(trimmed):
                    return trimmed
        if valid_items:
            assembled = f"{prefix}IO_CASES = [\n" + ",\n".join(valid_items) + "\n]\n"
            if _is_valid_test_suite_ast(assembled):
                return assembled

    lines = code.splitlines()
    for end_idx in range(len(lines) - 1, 0, -1):
        trimmed = "\n".join(lines[:end_idx]).strip()
        if trimmed and _is_valid_test_suite_ast(trimmed):
            return trimmed
    return ""


def _find_io_cases_assign(tree: ast.Module) -> Optional[Tuple[ast.Assign, ast.List | ast.Tuple]]:
    """Return the last top-level `IO_CASES = [...]` assignment and its sequence node, if present."""
    found: Optional[Tuple[ast.Assign, ast.List | ast.Tuple]] = None
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "IO_CASES" for t in stmt.targets):
                if isinstance(stmt.value, (ast.List, ast.Tuple)):
                    found = (stmt, stmt.value)
    return found


def _io_case_ast_input_key(elt: ast.expr) -> str:
    """Return canonical AST key over `(fn, args, kwargs)` for input-level deduplication."""
    if not isinstance(elt, ast.Dict) or any(k is None for k in elt.keys):
        return ast.dump(elt)
    fn_key = ""
    args_key = "args:[]"
    kwargs_key = "kwargs:{}"
    for k_node, v_node in zip(elt.keys, elt.values):
        if not (isinstance(k_node, ast.Constant) and isinstance(k_node.value, str)):
            continue
        k_str = k_node.value
        if k_str == "fn":
            if isinstance(v_node, ast.Constant) and isinstance(v_node.value, str):
                fn_key = f"fn:{v_node.value}"
            elif isinstance(v_node, ast.Name):
                fn_key = f"fn:{v_node.id}"
            else:
                fn_key = f"fn_ast:{ast.dump(v_node)}"
        elif k_str == "args":
            if isinstance(v_node, (ast.List, ast.Tuple)):
                args_key = "args:[" + ",".join(ast.dump(x) for x in v_node.elts) + "]"
            else:
                args_key = f"args_ast:{ast.dump(v_node)}"
        elif k_str == "kwargs":
            if isinstance(v_node, ast.Dict) and all(
                isinstance(kk, ast.Constant) and isinstance(kk.value, str) for kk in v_node.keys
            ):
                pairs = sorted(
                    (kk.value, ast.dump(vv))  # type: ignore[union-attr]
                    for kk, vv in zip(v_node.keys, v_node.values)
                )
                kwargs_key = "kwargs:{" + ",".join(f"{k!r}:{v}" for k, v in pairs) + "}"
            else:
                kwargs_key = f"kwargs_ast:{ast.dump(v_node)}"
    return f"{fn_key}|{args_key}|{kwargs_key}"


def _io_cases_diversity_stats(test_code: str) -> Tuple[int, int, bool]:
    """Return `(raw_count, unique_input_count, has_other_tests)` for a synthesized suite."""
    src = str(test_code or "").strip()
    if not src:
        return (0, 0, False)
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return (0, 0, False)
    has_other = _has_non_io_tests(tree)
    found = _find_io_cases_assign(tree)
    if found is None:
        return (0, 0, has_other)
    _, seq_node = found
    raw_count = len(seq_node.elts)
    uniq_keys = {_io_case_ast_input_key(elt) for elt in seq_node.elts}
    return (raw_count, len(uniq_keys), has_other)


def _replace_ast_node_span(source: str, node: ast.AST, replacement: str) -> Optional[str]:
    """Replace `node`'s line/column byte span inside `source` with `replacement`."""
    lineno = getattr(node, "lineno", None)
    col_offset = getattr(node, "col_offset", None)
    end_lineno = getattr(node, "end_lineno", None)
    end_col_offset = getattr(node, "end_col_offset", None)
    if None in (lineno, col_offset, end_lineno, end_col_offset):
        return None
    lines = source.splitlines(keepends=True)
    if not (1 <= lineno <= end_lineno <= len(lines)):
        return None
    start_line_bytes = lines[lineno - 1].encode("utf-8")
    end_line_bytes = lines[end_lineno - 1].encode("utf-8")
    prefix = "".join(lines[: lineno - 1]) + start_line_bytes[:col_offset].decode("utf-8", errors="replace")
    suffix = end_line_bytes[end_col_offset:].decode("utf-8", errors="replace") + "".join(lines[end_lineno:])
    return prefix + replacement + suffix


def _drop_io_cases_indices(test_code: str, drop_indices: Sequence[int]) -> str:
    """Deterministically drop 0-based `drop_indices` from `IO_CASES = [...]` in `test_code`."""
    src = str(test_code or "")
    if not src.strip():
        return ""
    drop_set = {int(i) for i in drop_indices if int(i) >= 0}
    if not drop_set:
        return src
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src
    found = _find_io_cases_assign(tree)
    if found is None:
        return src
    assign_stmt, seq_node = found
    kept_elts = [elt for idx, elt in enumerate(seq_node.elts) if idx not in drop_set]
    if len(kept_elts) == len(seq_node.elts):
        return src

    if not kept_elts:
        if len(assign_stmt.targets) == 1:
            updated = _replace_ast_node_span(src, assign_stmt, "")
        else:
            empty_lit = "()" if isinstance(seq_node, ast.Tuple) else "[]"
            updated = _replace_ast_node_span(src, seq_node, empty_lit)
        if updated is None:
            return ""
        updated = re.sub(r"\n{3,}", "\n\n", updated).strip()
        return updated if _is_valid_test_suite_ast(updated) else ""

    elt_segs: List[str] = []
    for elt in kept_elts:
        seg = ast.get_source_segment(src, elt)
        if seg is None or not seg.strip():
            seg = ast.unparse(elt)
        elt_segs.append(seg.strip())

    if isinstance(seq_node, ast.Tuple):
        if len(elt_segs) == 1:
            seq_src = f"(\n    {elt_segs[0]},\n)"
        else:
            seq_src = "(\n    " + ",\n    ".join(elt_segs) + ",\n)"
    else:
        seq_src = "[\n    " + ",\n    ".join(elt_segs) + ",\n]"

    updated = _replace_ast_node_span(src, seq_node, seq_src)
    if updated is not None and _is_valid_test_suite_ast(updated):
        return updated

    unparsed_segs = [ast.unparse(elt) for elt in kept_elts]
    if isinstance(seq_node, ast.Tuple):
        seq_fallback = f"({unparsed_segs[0]},)" if len(unparsed_segs) == 1 else "(" + ", ".join(unparsed_segs) + ")"
    else:
        seq_fallback = "[\n    " + ",\n    ".join(unparsed_segs) + ",\n]"
    updated_fb = _replace_ast_node_span(src, seq_node, seq_fallback)
    if updated_fb is not None and _is_valid_test_suite_ast(updated_fb):
        return updated_fb
    return src


def _deduplicate_io_cases_code(test_code: str) -> str:
    """Remove duplicate-input `IO_CASES` entries while preserving surrounding statements."""
    src = str(test_code or "")
    if not src.strip():
        return src
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src
    found = _find_io_cases_assign(tree)
    if found is None:
        return src
    _, seq_node = found
    seen_keys: Set[str] = set()
    dup_indices: List[int] = []
    for idx, elt in enumerate(seq_node.elts):
        k = _io_case_ast_input_key(elt)
        if k in seen_keys:
            dup_indices.append(idx)
        else:
            seen_keys.add(k)
    if not dup_indices:
        return src
    deduped = _drop_io_cases_indices(src, dup_indices)
    return deduped if (deduped and _is_valid_test_suite_ast(deduped)) else src


def _worked_examples_to_io_cases(target_name: str, worked_examples: Sequence[Dict[str, Any]]) -> str:
    cases: List[Dict[str, Any]] = []
    for ex in worked_examples:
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


def _extract_param_names_from_code(candidate_code: str, fn_name: str) -> Tuple[str, ...]:
    try:
        tree = ast.parse(str(candidate_code or ""))
    except SyntaxError:
        return ()
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == fn_name:
            return tuple(a.arg for a in stmt.args.posonlyargs + stmt.args.args)
    return ()


def _make_runner_script(candidate_code: str, test_code: str, target_symbols: Sequence[str]) -> str:
    payload = {
        "candidate_code": str(candidate_code or ""),
        "test_code": str(test_code or ""),
        "target_symbols": [str(s) for s in target_symbols if str(s)],
    }
    return f"""import ast, inspect, json, math, traceback, unittest
from types import SimpleNamespace

PAYLOAD = json.loads({json.dumps(json.dumps(payload))})
CAND_CODE = PAYLOAD["candidate_code"]
TEST_CODE = PAYLOAD["test_code"]
TARGET_SYMS = PAYLOAD["target_symbols"]
PRIMARY_SYM = TARGET_SYMS[0] if TARGET_SYMS else ""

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
    if isinstance(val, list):
        return [_enc(x) for x in val]
    if isinstance(val, dict):
        return {{"__t__": "dict", "entries": [[_enc(k), _enc(v)] for k, v in val.items()]}}
    return {{"__t__": "repr", "v": repr(val)}}

def _emit(out):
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

sym_failures = []
for sym in TARGET_SYMS:
    if sym not in ns:
        sym_failures.append({{"test_name": f"symbol_{{sym}}", "target_symbol": sym, "error_type": "MissingSymbolError", "message": f"Missing symbol {{sym}}", "traceback": ""}})
        continue
    obj = ns[sym]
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

    def _norm_exc_name(raw_exc):
        if raw_exc is None or raw_exc == "":
            return None
        if isinstance(raw_exc, type) and issubclass(raw_exc, BaseException):
            return raw_exc.__name__
        if isinstance(raw_exc, BaseException):
            return type(raw_exc).__name__
        txt = str(raw_exc).strip()
        return txt or None

    seen_io_cases = set()
    for idx, case in enumerate(test_ns.get("IO_CASES") or []):
        if not isinstance(case, dict):
            continue
        raw_fn = case.get("fn")
        if callable(raw_fn):
            fn_name = str(getattr(raw_fn, "__name__", None) or PRIMARY_SYM)
            fn = ns.get(fn_name) if callable(ns.get(fn_name)) else raw_fn
        else:
            fn_name = str(raw_fn or PRIMARY_SYM)
            fn = ns.get(fn_name)
        args = list(case.get("args") or ())
        kwargs = dict(case.get("kwargs") or {{}})
        exp_exc = _norm_exc_name(case.get("expected_exc"))
        exp_val = case.get("expected")
        dedup_key = (fn_name, repr(args), repr(kwargs))
        if dedup_key in seen_io_cases:
            continue
        seen_io_cases.add(dedup_key)
        total_tests += 1
        tname = f"IO_CASES[{{idx}}]:{{fn_name}}"
        if not callable(fn):
            failures.append({{"test_name": tname, "target_symbol": fn_name, "error_type": "MissingSymbolError", "message": f"{{fn_name}} is not callable", "traceback": "", "args": _enc(args), "kwargs": _enc(kwargs), "expected": _enc(exp_val), "expected_exc": exp_exc}})
            continue
        obs_val = None
        obs_exc = None
        tb_txt = ""
        case_ok = False
        try:
            obs_val = fn(*args, **kwargs)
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
        w_key = (fn_name, repr(args), repr(kwargs))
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
        if tag == "dict":
            return {_decode_runner_val(k): _decode_runner_val(v) for k, v in raw["entries"]}
        if tag == "repr":
            return str(raw["v"])
        return {k: _decode_runner_val(v) for k, v in raw.items()}
    return raw


class GeneralLabVerifier:
    """Task-agnostic three-stage behavioral test synthesizer and isolated executor."""

    def __init__(
        self,
        *,
        timeout_s: float = 15.0,
        max_synthesis_retries: int = 1,
        enable_oracle_audit: bool = True,
    ) -> None:
        self.timeout_s = float(timeout_s)
        self.max_synthesis_retries = max(0, int(max_synthesis_retries))
        self.enable_oracle_audit = bool(enable_oracle_audit)
        self._test_cache: Dict[str, str] = {}
        self._audited_cache_keys: Set[str] = set()
        self._audit_counts: Dict[str, int] = {}

    def _build_cache_key(
        self,
        task_spec: str,
        target_node: Any,
        co_node_specs: Sequence[Any],
        worked_examples: Optional[Sequence[Dict[str, Any]]],
        *,
        forbidden_ancestors: Sequence[str] = (),
        allow_helper_llm_synthesis: bool = False,
    ) -> str:
        spec_hash = hashlib.sha256(str(task_spec or "").encode("utf-8")).hexdigest()[:16]
        t_name = str(_spec_attr(target_node, "name", "") or "")
        t_sig = str(_spec_attr(target_node, "signature", "") or _spec_attr(target_node, "contract_signature", "") or "")
        co_names = tuple(str(_spec_attr(c, "name", "") or "") for c in co_node_specs if str(_spec_attr(c, "name", "") or ""))
        forb_names = tuple(sorted({str(x).strip() for x in (forbidden_ancestors or ()) if str(x).strip()}))
        wx_hash = hashlib.sha256(json.dumps(list(worked_examples or ()), sort_keys=True, default=repr).encode("utf-8")).hexdigest()[:12]
        scope_tag = "h1" if (is_internal_helper_node(target_node) and allow_helper_llm_synthesis) else "h0"
        return f"{spec_hash}::{t_name}::{t_sig}::{','.join(co_names)}::{','.join(forb_names)}::{scope_tag}::{wx_hash}"

    def _build_synthesis_prompt(
        self,
        task_spec: str,
        target_node: Any,
        co_node_specs: Sequence[Any],
        *,
        forbidden_ancestors: Sequence[str] = (),
    ) -> Tuple[str, str]:
        system = (
            "You are the M4 Laboratory behavioral test synthesizer. "
            "Write concise, self-contained Python tests in a ```python ... ``` block (<= 80 lines total). "
            "Define `IO_CASES` with 5 to 8 concise, unique, high-signal entries (list of dicts with string `fn`, "
            "`args`, `kwargs`, and `expected` or string `expected_exc` such as `'ValueError'` — NEVER pass function "
            "objects or exception instances, NEVER duplicate identical entries, and assert ONLY exact symbol names, "
            "return formats, and constants explicitly stated in the contract/specification without inventing unstated "
            "enum or tag names) AND 1 to 2 compact zero-argument `test_*()` functions covering multi-step and "
            "producer->consumer co-node integration assertions. Candidate symbols are already preloaded in globals; "
            "do NOT import `candidate` or `solution`."
        )
        t_info = {
            "name": _spec_attr(target_node, "name", ""),
            "kind": _spec_attr(target_node, "kind", ""),
            "signature": _spec_attr(target_node, "signature", "") or _spec_attr(target_node, "contract_signature", ""),
            "inputs": _spec_attr(target_node, "inputs", []),
            "outputs": _spec_attr(target_node, "outputs", []),
            "dependencies": _spec_attr(target_node, "dependencies", []),
            "co_node_contracts": _spec_attr(target_node, "co_node_contracts", {}),
            "summary": _spec_attr(target_node, "summary", "") or _spec_attr(target_node, "definition", ""),
        }
        co_info = [
            {
                "name": _spec_attr(c, "name", ""),
                "kind": _spec_attr(c, "kind", ""),
                "signature": _spec_attr(c, "signature", "") or _spec_attr(c, "contract_signature", ""),
                "summary": _spec_attr(c, "summary", "") or _spec_attr(c, "definition", ""),
            }
            for c in co_node_specs
            if str(_spec_attr(c, "name", "") or "")
        ]
        forb_list = [str(x).strip() for x in (forbidden_ancestors or ()) if str(x).strip()]
        forb_block = (
            f"FORBIDDEN_UNBUILT_SYMBOLS (do NOT reference or call these in tests): {json.dumps(forb_list)}\n\n"
            if forb_list
            else ""
        )
        if is_internal_helper_node(target_node):
            prompt = (
                f"HELPER NODE CONTRACT:\n{json.dumps(t_info, indent=2, default=str)}\n\n"
                f"CO-NODE CONTRACTS:\n{json.dumps(co_info, indent=2, default=str)}\n\n"
                f"{forb_block}"
                "Test ONLY the target helper node and listed co-nodes; do NOT reference unbuilt higher-level symbols.\n"
                "Emit ONLY a concise ```python ... ``` block (<= 80 lines) containing 5 to 8 short `IO_CASES` dicts and 1 to 2 compact `def test_*():` functions."
            )
        else:
            prompt = (
                f"TASK SPECIFICATION:\n{str(task_spec or '').strip()}\n\n"
                f"TARGET NODE CONTRACT:\n{json.dumps(t_info, indent=2, default=str)}\n\n"
                f"CO-NODE CONTRACTS:\n{json.dumps(co_info, indent=2, default=str)}\n\n"
                f"{forb_block}"
                "Emit ONLY a concise ```python ... ``` block (<= 80 lines) containing 5 to 8 short `IO_CASES` dicts and 1 to 2 compact `def test_*():` functions."
            )
        return system, prompt

    def _resolve_latent_ids(self, backend: Any, grounding_latent_ids: Sequence[str], seed_text: str) -> List[str]:
        lids = [str(x) for x in grounding_latent_ids if str(x)]
        if lids:
            return lids
        handles = getattr(backend, "local_handles", None)
        if isinstance(handles, dict) and handles:
            return list(handles.keys())[:4]
        enc_fn = getattr(backend, "encode_batch", None)
        if callable(enc_fn):
            try:
                encoded = enc_fn([{"text": seed_text[:400] or "behavioral_test_spec", "role": "m4_test_synthesis"}])
                out_ids = [str(getattr(h, "latent_id", h)) for h in encoded]
                if out_ids:
                    return out_ids
            except Exception:
                pass
        return ["m4_lab_test_spec"]

    def synthesize_behavioral_tests(
        self,
        task_spec: str,
        target_node: Any,
        *,
        backend: Any = None,
        co_node_specs: Sequence[Any] = (),
        worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
        grounding_latent_ids: Sequence[str] = (),
        force_regenerate: bool = False,
        forbidden_ancestors: Sequence[str] = (),
        allow_helper_llm_synthesis: bool = False,
        audit_hint: str = "",
    ) -> str:
        """Synthesize behavioral `IO_CASES` + `test_*` code via backend or `worked_examples`."""
        cache_key = self._build_cache_key(
            task_spec,
            target_node,
            co_node_specs,
            worked_examples,
            forbidden_ancestors=forbidden_ancestors,
            allow_helper_llm_synthesis=allow_helper_llm_synthesis,
        )
        if not force_regenerate and cache_key in self._test_cache:
            return self._test_cache[cache_key]

        target_name = str(_spec_attr(target_node, "name", "") or "").strip()
        if is_exception_node(target_node):
            return ""
        if is_internal_helper_node(target_node) and not worked_examples and not allow_helper_llm_synthesis:
            return ""

        synthesized = ""
        if backend is not None and callable(getattr(backend, "generate", None)):
            system, base_prompt = self._build_synthesis_prompt(
                task_spec,
                target_node,
                co_node_specs,
                forbidden_ancestors=forbidden_ancestors,
            )
            prompt = (
                f"{base_prompt}\n\nSPEC AUDIT CAUTION:\n{str(audit_hint).strip()}"
                if str(audit_hint or "").strip()
                else base_prompt
            )
            lids = self._resolve_latent_ids(backend, grounding_latent_ids, f"{target_name}: {task_spec}")
            retry_note = ""
            for attempt in range(self.max_synthesis_retries + 1):
                cur_prompt = prompt if attempt == 0 else f"{prompt}\n\n{retry_note}"
                try:
                    raw = backend.generate(system=system, latent_ids=lids, prompt=cur_prompt, max_tokens=1600, temperature=0.0)
                except TypeError:
                    raw = backend.generate(system, lids, cur_prompt)
                txt = raw.get("text", "") if isinstance(raw, dict) else str(raw or "")
                cand = _clean_synthesized_test_code(_extract_fenced_python(txt))
                valid_cand = ""
                if _is_valid_test_suite_ast(cand):
                    valid_cand = cand
                else:
                    salvaged = _salvage_truncated_test_suite(cand)
                    if salvaged and _is_valid_test_suite_ast(salvaged):
                        valid_cand = salvaged
                if valid_cand:
                    raw_n, uniq_n, has_other = _io_cases_diversity_stats(valid_cand)
                    if (
                        raw_n >= 4
                        and not has_other
                        and (uniq_n < 3 or (uniq_n / raw_n) < 0.6)
                        and attempt < self.max_synthesis_retries
                    ):
                        retry_note = (
                            "Previous output repeated identical IO_CASES entries. "
                            "Emit 5 to 8 DISTINCT test inputs (zero duplicates) strictly matching every rule in the specification."
                        )
                        continue
                    synthesized = _deduplicate_io_cases_code(valid_cand) if raw_n > uniq_n else valid_cand
                    break
                retry_note = (
                    "Retry: previous output had invalid syntax or was truncated. "
                    "Emit ONLY 5 short, concise IO_CASES dicts (under 50 lines total) in a ```python ... ``` block."
                )

        if not synthesized and worked_examples:
            synthesized = _worked_examples_to_io_cases(target_name, worked_examples)

        if synthesized:
            self._test_cache[cache_key] = synthesized
        return synthesized

    def audit_contradictory_io_cases(
        self,
        task_spec: str,
        target_node: Any,
        co_node_specs: Sequence[Any],
        test_code: str,
        failures: Sequence[TestCaseFailure],
        backend: Any,
        grounding_latent_ids: Sequence[str] = (),
    ) -> Tuple[List[int], Dict[int, str]]:
        """Audit non-crashing `IO_CASES` mismatches against the exact contract/spec."""
        del co_node_specs, test_code
        if backend is None or not callable(getattr(backend, "generate", None)) or not failures:
            return ([], {})

        allowed_err_types = ("AssertionError", "ExpectedExceptionMissing")
        if any(getattr(f, "error_type", "") not in allowed_err_types for f in failures):
            return ([], {})

        qualifying: List[Tuple[int, TestCaseFailure]] = []
        for f in failures:
            tname = str(getattr(f, "test_name", "") or "")
            m_idx = re.match(r"^IO_CASES\[(\d+)\]:", tname)
            if m_idx is not None:
                qualifying.append((int(m_idx.group(1)), f))
        if not qualifying:
            return ([], {})

        t_info = {
            "name": _spec_attr(target_node, "name", ""),
            "kind": _spec_attr(target_node, "kind", ""),
            "signature": _spec_attr(target_node, "signature", "") or _spec_attr(target_node, "contract_signature", ""),
            "inputs": _spec_attr(target_node, "inputs", []),
            "outputs": _spec_attr(target_node, "outputs", []),
            "summary": _spec_attr(target_node, "summary", "") or _spec_attr(target_node, "definition", ""),
        }
        failing_payload: List[Dict[str, Any]] = []
        valid_indices: Set[int] = set()
        for idx, fail in qualifying:
            valid_indices.add(idx)
            failing_payload.append(
                {
                    "index": idx,
                    "fn": fail.target_symbol,
                    "args": fail.args,
                    "kwargs": fail.kwargs,
                    "test_expected": fail.expected,
                    "test_expected_exc": fail.expected_exc,
                    "candidate_observed": fail.observed,
                    "candidate_observed_exc": fail.observed_exc,
                }
            )

        system = (
            "You are the M4 Laboratory Test Oracle Auditor. Compare each failing synthesized IO_CASES "
            "expectation against the exact specification and contract. Determine whether the TEST expectation "
            "itself contradicts the specification (TEST_CONTRADICTS_SPEC) or the CANDIDATE implementation is "
            "wrong (CANDIDATE_BUG). Reply ONLY with valid JSON: "
            '{"contradictory_indices": [int, ...], "reasons": {"<idx>": "<short reason>"}}.'
        )
        spec_header = "HELPER NODE CONTRACT" if is_internal_helper_node(target_node) else "TASK SPECIFICATION"
        spec_body = (
            json.dumps(t_info, indent=2, default=str)
            if is_internal_helper_node(target_node) and not str(task_spec or "").strip()
            else str(task_spec or "").strip()
        )
        prompt = (
            f"{spec_header}:\n{spec_body}\n\n"
            f"TARGET NODE CONTRACT:\n{json.dumps(t_info, indent=2, default=str)}\n\n"
            f"FAILING IO_CASES:\n{json.dumps(failing_payload, indent=2, default=str)}"
        )
        lids = self._resolve_latent_ids(
            backend, grounding_latent_ids, f"oracle_audit:{t_info['name']}:{task_spec}"
        )
        try:
            raw = backend.generate(system=system, latent_ids=lids, prompt=prompt, max_tokens=600, temperature=0.0)
        except TypeError:
            raw = backend.generate(system, lids, prompt)
        raw_txt = raw.get("text", "") if isinstance(raw, dict) else str(raw or "")
        clean_txt = raw_txt.strip()
        fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", clean_txt, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            clean_txt = fenced[-1].strip()
        parsed: Optional[Dict[str, Any]] = None
        try:
            obj = json.loads(clean_txt)
            if isinstance(obj, dict):
                parsed = obj
        except Exception:
            lbrace = clean_txt.find("{")
            rbrace = clean_txt.rfind("}")
            if lbrace != -1 and rbrace > lbrace:
                try:
                    obj = json.loads(clean_txt[lbrace : rbrace + 1])
                    if isinstance(obj, dict):
                        parsed = obj
                except Exception:
                    parsed = None
        if not parsed:
            return ([], {})

        raw_indices = parsed.get("contradictory_indices")
        if not isinstance(raw_indices, list) or not raw_indices:
            return ([], {})
        out_indices: List[int] = []
        seen_idx: Set[int] = set()
        for item in raw_indices:
            if isinstance(item, bool):
                continue
            try:
                idx_val = int(item)
            except (TypeError, ValueError):
                continue
            if idx_val in valid_indices and idx_val not in seen_idx:
                seen_idx.add(idx_val)
                out_indices.append(idx_val)
        if not out_indices:
            return ([], {})
        raw_reasons = parsed.get("reasons")
        out_reasons: Dict[int, str] = {}
        if isinstance(raw_reasons, dict):
            for idx_val in out_indices:
                r_val = raw_reasons.get(str(idx_val), raw_reasons.get(idx_val))
                if r_val is not None and str(r_val).strip():
                    out_reasons[idx_val] = str(r_val).strip()
        return (out_indices, out_reasons)

    def execute_behavioral_suite(
        self,
        candidate_code: str,
        test_code: str,
        target_symbols: Sequence[str],
        *,
        run_probe_fn: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
        timeout_s: Optional[float] = None,
    ) -> BehavioralVerificationResult:
        """Execute `test_code` against `candidate_code` in isolation and extract structured witnesses."""
        eff_timeout = float(self.timeout_s if timeout_s is None else timeout_s)
        syms = [str(s) for s in target_symbols if str(s)]
        primary_sym = syms[0] if syms else "module"
        runner_script = _make_runner_script(candidate_code, test_code, syms)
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
                    )
                    rc, raw_out, raw_err = proc.returncode, proc.stdout, proc.stderr
                except subprocess.TimeoutExpired as exc:
                    return BehavioralVerificationResult(
                        passed=False,
                        stage_reached="timeout",
                        total_tests=1,
                        failures=[
                            TestCaseFailure(
                                test_name="suite_timeout",
                                target_symbol=primary_sym,
                                error_type="TimeoutExpired",
                                message=f"Behavioral test suite timed out after {eff_timeout:.1f}s",
                            )
                        ],
                        synthesized_test_code=test_code,
                        raw_stdout=str(exc.stdout or ""),
                        raw_stderr=str(exc.stderr or ""),
                        report=f"0/1 PASS: TimeoutExpired after {eff_timeout:.1f}s",
                    )

        payload: Optional[Dict[str, Any]] = None
        for ln in reversed(f"{raw_out}\n{raw_err}".splitlines()):
            if "GENERAL_LAB_JSON:" in ln:
                try:
                    payload = json.loads(ln.split("GENERAL_LAB_JSON:", 1)[1].strip())
                    break
                except Exception:
                    pass

        if payload is None:
            err_tail = f"{raw_out}\n{raw_err}".strip()[-400:]
            return BehavioralVerificationResult(
                passed=False,
                stage_reached="runner_crash",
                total_tests=1,
                failures=[
                    TestCaseFailure(
                        test_name="runner_crash",
                        target_symbol=primary_sym,
                        error_type="RunnerError",
                        message=f"Runner exited rc={rc} without GENERAL_LAB_JSON",
                        traceback=err_tail,
                    )
                ],
                synthesized_test_code=test_code,
                raw_stdout=raw_out,
                raw_stderr=raw_err,
                report=f"0/1 PASS: Runner exited rc={rc}: {err_tail}",
            )

        failures = [
            TestCaseFailure(
                test_name=str(f.get("test_name") or ""),
                target_symbol=str(f.get("target_symbol") or primary_sym),
                error_type=str(f.get("error_type") or "AssertionError"),
                message=str(f.get("message") or ""),
                traceback=str(f.get("traceback") or ""),
                args=list(_decode_runner_val(f.get("args") or [])),
                kwargs=dict(_decode_runner_val(f.get("kwargs") or {})),
                expected=_decode_runner_val(f.get("expected")),
                expected_exc=f.get("expected_exc"),
                observed=_decode_runner_val(f.get("observed")),
                observed_exc=f.get("observed_exc"),
            )
            for f in (payload.get("failures") or [])
        ]

        param_cache: Dict[str, Tuple[str, ...]] = {}
        witnesses: List[LeafWitness] = []
        for row in payload.get("io_witness_rows") or []:
            fn_nm = str(row.get("fn_name") or primary_sym)
            if fn_nm not in param_cache:
                param_cache[fn_nm] = _extract_param_names_from_code(candidate_code, fn_nm)
            w_args = tuple(_decode_runner_val(row.get("args") or []))
            pnames = param_cache[fn_nm] or tuple(f"arg_{i}" for i in range(len(w_args)))
            witnesses.append(
                LeafWitness(
                    fn_name=fn_nm,
                    param_names=pnames,
                    args=w_args,
                    kwargs=dict(_decode_runner_val(row.get("kwargs") or {})),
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
        passed_flag = bool(payload.get("passed", False))
        rep_lines = [f"{passed_n}/{total_n} PASS"]
        for fail in failures[:6]:
            rep_lines.append(f"FAIL {fail.test_name} [{fail.error_type}]: {fail.message}")
            if fail.traceback.strip():
                rep_lines.append(fail.traceback.strip()[-500:])
        if witness_block:
            rep_lines.append(witness_block)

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
            synthesized_test_code=test_code,
            raw_stdout=raw_out,
            raw_stderr=raw_err,
            report="\n".join(rep_lines),
        )

    def _verify_exception_fast(
        self,
        node_name: str,
        candidate_code: str,
    ) -> BehavioralVerificationResult:
        """Deterministic zero-LLM fast check verifying exception inheritance and instantiation."""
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
                report=f"0/1 PASS: {msg}",
            )
        base_nm = obj.__bases__[0].__name__ if obj.__bases__ else "BaseException"
        return BehavioralVerificationResult(
            passed=True,
            stage_reached="exception_fast_gate",
            passed_tests=1,
            total_tests=1,
            structural_ok=True,
            report=f"EXCEPTION_FAST_PASS (1/1): `{node_name}` subclasses {base_nm} and instantiates cleanly (0 LLM calls)",
        )

    def _verify_component_class_fast(
        self,
        node_name: str,
        candidate_code: str,
        *,
        deps_code: str = "",
        forbidden_ancestors: Sequence[str] = (),
        allowed_self_methods: Sequence[str] = (),
        target_method_name: Optional[str] = None,
        skip_class_names: Sequence[str] = (),
    ) -> BehavioralVerificationResult:
        """Zero-LLM AST + OOP safety gate for internal `oop_role == 'component_class'` nodes."""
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
            forbidden_ancestors=forbidden_ancestors,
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
            report=f"COMPONENT_CLASS_FAST_PASS (1/1): `{node_name}` passed AST and OOP safety gates (0 LLM calls)",
        )

    def verify_node(
        self,
        node: Any,
        candidate_code: str,
        *,
        deps_code: str = "",
        task_spec: str = "",
        backend: Any = None,
        co_node_specs: Sequence[Any] = (),
        worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
        grounding_latent_ids: Sequence[str] = (),
        run_probe_fn: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
        test_code_override: Optional[str] = None,
        force_regenerate: bool = False,
        forbidden_ancestors: Sequence[str] = (),
        allow_helper_llm_synthesis: bool = False,
        allowed_self_methods: Sequence[str] = (),
        target_method_name: Optional[str] = None,
        skip_class_names: Sequence[str] = (),
    ) -> BehavioralVerificationResult:
        """Run Stage 1 structural+OOP gate + optional Stage 2/3 behavioral verification for a single node."""
        node_name = str(_spec_attr(node, "name", "") or "").strip() or "node"
        if is_component_class_node(node) and test_code_override is None:
            return self._verify_component_class_fast(
                node_name,
                candidate_code,
                deps_code=deps_code,
                forbidden_ancestors=forbidden_ancestors,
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

        struct_ok, struct_errs = run_structural_contract_gate(candidate_code, [node])
        oop_ok, oop_errs = run_oop_safety_gate(
            candidate_code,
            forbidden_ancestors=forbidden_ancestors,
            allowed_self_methods=allowed_self_methods,
            target_method_name=target_method_name,
            skip_class_names=sorted(eff_skip_classes),
        )
        if not struct_ok or not oop_ok:
            combined_errs = list(struct_errs) + list(oop_errs)
            stage = "structural_gate" if not struct_ok else "oop_safety_gate"
            return BehavioralVerificationResult(
                passed=False,
                stage_reached=stage,
                passed_tests=0,
                total_tests=max(1, len(combined_errs)),
                structural_ok=False,
                structural_errors=combined_errs,
                report=f"0/{max(1, len(combined_errs))} PASS: Stage 1 gate ({stage}) failed for {node_name}: {'; '.join(combined_errs)}",
            )

        if is_exception_node(node) and test_code_override is None:
            return self._verify_exception_fast(node_name, candidate_code)

        if (
            is_internal_helper_node(node)
            and test_code_override is None
            and not worked_examples
            and not allow_helper_llm_synthesis
        ):
            return BehavioralVerificationResult(
                passed=True,
                stage_reached="helper_structural_oop_gate",
                passed_tests=1,
                total_tests=1,
                structural_ok=True,
                report=f"STRUCTURAL_OOP_PASS (1/1): internal helper `{node_name}` passed AST, OOP, arity, and anti-circularity gates (0 LLM calls)",
            )

        test_code = (
            str(test_code_override)
            if test_code_override is not None
            else self.synthesize_behavioral_tests(
                task_spec,
                node,
                backend=backend,
                co_node_specs=co_node_specs,
                worked_examples=worked_examples,
                grounding_latent_ids=grounding_latent_ids,
                force_regenerate=force_regenerate,
                forbidden_ancestors=forbidden_ancestors,
                allow_helper_llm_synthesis=allow_helper_llm_synthesis,
            )
        )
        if not str(test_code or "").strip():
            return BehavioralVerificationResult(
                passed=True,
                stage_reached="structural_only",
                passed_tests=1,
                total_tests=1,
                structural_ok=True,
                report="STRUCTURAL_ONLY_PASS (1/1): callable non-stub matches arity (no behavioral test suite generated)",
            )
        cache_key = self._build_cache_key(
            task_spec,
            node,
            co_node_specs,
            worked_examples,
            forbidden_ancestors=forbidden_ancestors,
            allow_helper_llm_synthesis=allow_helper_llm_synthesis,
        )
        res = self.execute_behavioral_suite(
            candidate_code,
            test_code,
            [node_name],
            run_probe_fn=run_probe_fn,
        )
        audit_fail_sig = hashlib.sha256(
            json.dumps(
                [(f.test_name, f.error_type, f.expected, f.observed) for f in res.failures],
                sort_keys=True,
                default=repr,
            ).encode("utf-8")
        ).hexdigest()[:12] if res.failures else ""
        audit_slot_key = f"{cache_key}::{audit_fail_sig}"
        if (
            self.enable_oracle_audit
            and not res.passed
            and res.structural_ok
            and test_code_override is None
            and backend is not None
            and callable(getattr(backend, "generate", None))
            and audit_slot_key not in self._audited_cache_keys
            and self._audit_counts.get(cache_key, 0) < 2
            and res.failures
            and all(f.error_type in ("AssertionError", "ExpectedExceptionMissing") for f in res.failures)
            and any(f.test_name.startswith("IO_CASES[") for f in res.failures)
        ):
            self._audited_cache_keys.add(audit_slot_key)
            self._audit_counts[cache_key] = self._audit_counts.get(cache_key, 0) + 1
            contra_indices, reasons = self.audit_contradictory_io_cases(
                task_spec=task_spec,
                target_node=node,
                co_node_specs=co_node_specs,
                test_code=test_code,
                failures=res.failures,
                backend=backend,
                grounding_latent_ids=grounding_latent_ids,
            )
            if contra_indices:
                # Lock this cache_key permanently once its suite has been quarantined/regenerated.
                self._audit_counts[cache_key] = 2
                sorted_contra = sorted(set(contra_indices))
                pruned = _drop_io_cases_indices(test_code, sorted_contra)
                if pruned and _is_valid_test_suite_ast(pruned):
                    self._test_cache[cache_key] = pruned
                    res = self.execute_behavioral_suite(
                        candidate_code,
                        pruned,
                        [node_name],
                        run_probe_fn=run_probe_fn,
                    )
                    note = f"[oracle_audit: quarantined {len(sorted_contra)} contradictory IO_CASES index(es): {sorted_contra}]"
                    res.report = f"{note}\n{res.report}" if res.report else note
                else:
                    reason_summary = "; ".join(
                        f"idx {i}: {reasons[i]}" if i in reasons else f"idx {i}"
                        for i in sorted_contra
                    )
                    audit_hint = (
                        "Previous synthesized IO_CASES contradicted the specification "
                        f"({reason_summary}). Re-read the exact contract rules and emit non-contradictory IO_CASES."
                    )
                    regen_code = self.synthesize_behavioral_tests(
                        task_spec,
                        node,
                        backend=backend,
                        co_node_specs=co_node_specs,
                        worked_examples=worked_examples,
                        grounding_latent_ids=grounding_latent_ids,
                        force_regenerate=True,
                        forbidden_ancestors=forbidden_ancestors,
                        allow_helper_llm_synthesis=allow_helper_llm_synthesis,
                        audit_hint=audit_hint,
                    )
                    if regen_code and _is_valid_test_suite_ast(regen_code):
                        res = self.execute_behavioral_suite(
                            candidate_code,
                            regen_code,
                            [node_name],
                            run_probe_fn=run_probe_fn,
                        )
                        note = (
                            f"[oracle_audit: regenerated suite after quarantining all "
                            f"{len(sorted_contra)} contradictory case(s)]"
                        )
                        res.report = f"{note}\n{res.report}" if res.report else note
        return res

    def verify_module(
        self,
        nodes: Sequence[Any],
        assembled_code: str,
        *,
        task_spec: str = "",
        backend: Any = None,
        worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
        grounding_latent_ids: Sequence[str] = (),
        run_probe_fn: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
        test_code_override: Optional[str] = None,
    ) -> BehavioralVerificationResult:
        """Verify all non-root nodes structurally and execute module-level integration tests."""
        non_root = [
            n
            for n in nodes
            if str(_spec_attr(n, "kind", "") or "").lower() != "package"
            and int(_spec_attr(n, "level", 1) or 0) > 0
        ]
        target_nodes = non_root or [n for n in nodes if str(_spec_attr(n, "kind", "") or "").lower() != "package"] or list(nodes)
        struct_ok, struct_errs = run_structural_contract_gate(assembled_code, target_nodes)
        oop_ok, oop_errs = run_oop_safety_gate(assembled_code, check_duplicate_top_level=True)
        if not struct_ok or not oop_ok:
            all_errs = list(struct_errs) + list(oop_errs)
            stage = "structural_gate" if not struct_ok else "oop_safety_gate"
            return BehavioralVerificationResult(
                passed=False,
                stage_reached=stage,
                passed_tests=0,
                total_tests=max(1, len(all_errs)),
                structural_ok=False,
                structural_errors=all_errs,
                report=f"0/{max(1, len(all_errs))} PASS: Module structural/OOP gate failed: {'; '.join(all_errs)}",
            )

        target_syms = [str(_spec_attr(n, "name", "") or "").strip() for n in target_nodes if str(_spec_attr(n, "name", "") or "").strip()]
        primary_node = next(
            (n for n in target_nodes if str(_spec_attr(n, "kind", "") or "").lower() != "exception" and not str(_spec_attr(n, "name", "")).endswith(("Error", "Exception"))),
            target_nodes[0] if target_nodes else {"name": "module"},
        )
        if test_code_override is not None:
            test_code = str(test_code_override)
        else:
            test_code = self.synthesize_behavioral_tests(
                task_spec,
                primary_node,
                backend=backend,
                co_node_specs=target_nodes,
                worked_examples=worked_examples,
                grounding_latent_ids=grounding_latent_ids,
                allow_helper_llm_synthesis=True,
            )
        if not str(test_code or "").strip():
            return BehavioralVerificationResult(
                passed=True,
                stage_reached="structural_only",
                passed_tests=1,
                total_tests=1,
                structural_ok=True,
                report="STRUCTURAL_ONLY_PASS (1/1): all module symbols pass structural contract gate (no behavioral test suite generated)",
            )
        return self.execute_behavioral_suite(
            assembled_code,
            test_code,
            target_syms,
            run_probe_fn=run_probe_fn,
        )

    def build_node_check_fn(
        self,
        node: Any,
        *,
        task_spec: str = "",
        backend: Any = None,
        co_node_specs: Sequence[Any] = (),
        worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
        grounding_latent_ids: Sequence[str] = (),
        run_probe_fn: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
        test_code_override: Optional[str] = None,
        forbidden_ancestors: Sequence[str] = (),
        allow_helper_llm_synthesis: bool = False,
        allowed_self_methods: Sequence[str] = (),
        target_method_name: Optional[str] = None,
        skip_class_names: Sequence[str] = (),
    ) -> Callable[[str, Optional[str]], Tuple[bool, str]]:
        """Build a `(eval_code, isolated_code=None) -> (ok, report)` check callable wrapping `verify_node`."""

        def _check(eval_code: str, isolated_code: Optional[str] = None) -> Tuple[bool, str]:
            if isolated_code is not None and str(isolated_code).strip():
                iso_ok, iso_errs = run_structural_contract_gate(isolated_code, [node])
                iso_oop_ok, iso_oop_errs = run_oop_safety_gate(
                    isolated_code,
                    forbidden_ancestors=forbidden_ancestors,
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
                task_spec=task_spec,
                backend=backend,
                co_node_specs=co_node_specs,
                worked_examples=worked_examples,
                grounding_latent_ids=grounding_latent_ids,
                run_probe_fn=run_probe_fn,
                test_code_override=test_code_override,
                forbidden_ancestors=forbidden_ancestors,
                allow_helper_llm_synthesis=allow_helper_llm_synthesis,
                allowed_self_methods=allowed_self_methods,
                target_method_name=target_method_name,
                skip_class_names=sorted(eff_skip),
            )
            return res.passed, res.report

        return _check
