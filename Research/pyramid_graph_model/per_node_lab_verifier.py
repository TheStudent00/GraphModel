"""Phase 4 Per-Node Isolated Verification & Surgical Repair Loop (`PerNodeLabVerifier`).

Verifies every tree level bottom-up (`in_file: true` leaves through intermediate
`super_node` composers up to root) strictly on `20-40`-line isolated nodes:
  - Enforces `MAX_ISOLATED_NODE_LINES = 80` (zero monolithic multi-hundred-line dumps)
  - Runs `M4LabToolset` (`evaluate_and_enrich` + `StratifiedMaxSAT` belief revision over
    stepping-sine certainty atoms + `CallableProfile` / `NegativeConstraint` persistence)
  - Round 1 failure: `M3ATwoPassOntologyPyramid.diagnose_node_failure_pyramid` +
    `M3BTodoDepthPyramid.synthesize_node` / `splice_ast_planplan_node_replacements`
  - Round >= 2 OR copy-inertia strike (identical code SHA): automatic escalation to
    `M3BTodoDepthPyramid.run_focal_line_3d_debug_pyramid`.

Strict PlanPlan lexical purity: uses ONLY `super_node`, `node`, `sub_node`, `co-node`.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import z3  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional when z3-solver is absent
    z3 = None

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

from Research.pyramid_graph_model.rcg_input_certainty import (  # noqa: E402
    infer_and_annotate_context_item,
)
from Research.pyramid_graph_model.atomic_line_normalizer import normalize_to_atomic_lines

from planplan_todo_submodules import splice_ast_planplan_node_replacements  # type: ignore[import-not-found]
from Research.functional_v1.epistemic_rcg_adapter import stepping_certainty_continuum
from Research.proto_graph_model.stratified_maxsat import (
    BeliefAtom,
    continuous_stiffness_weight,
)
from Research.pyramid_graph_model.m3a_two_pass_ontology_pyramid import (
    M3ATwoPassOntologyPyramid,
    NodeFailureDiagnosis,
    OntologyNodeSpec,
    sanitize_planplan_text,
)
from Research.pyramid_graph_model.m3b_todo_depth_pyramid import (
    MAX_ISOLATED_NODE_LINES,
    M3BTodoDepthPyramid,
    _extract_defined_names,
    _find_newly_introduced_unbound_names,
    is_unimplemented_stub_function,
)
from Research.pyramid_graph_model.two_rcg_bridge import PlanPlanNodeSpec, TwoRCGBridge
from Research.pyramid_graph_model.atomic_line_normalizer import count_nested_calls_in_expressions
from Research.pyramid_graph_model.leaf_solver_witness_bridge import (
    BranchHoleSpec,
    build_handle_comparison_hole_spec,
    extract_branch_hole_for_solver,
    parse_structured_witness_report,
    solve_leaf_or_branch_with_mechanical_board,
)


@dataclass
class NodeVerificationOutcome:
    """Outcome of per-node bottom-up verification and surgical repair."""

    node_id: str
    symbol_name: str
    passed: bool
    code: str
    repair_rounds_used: int
    focal_3d_escalations: int = 0
    copy_inertia_strikes: int = 0
    resplit_requested: bool = False
    callable_profiles: List[Dict[str, Any]] = field(default_factory=list)
    negative_constraints: List[Dict[str, Any]] = field(default_factory=list)
    diagnoses: List[Dict[str, Any]] = field(default_factory=list)
    belief_revision: Dict[str, Any] = field(default_factory=dict)
    report: str = ""
    certainty_u: float = 0.65


def _code_sha(code: str) -> str:
    norm = "\n".join(ln.rstrip() for ln in str(code or "").strip().splitlines())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _hoist_future_imports(raw_src: str) -> str:
    """Hoist `from __future__ import ...` lines to line 1 so concatenated eval modules never SyntaxError."""
    future_lines: List[str] = []
    body_lines: List[str] = []
    for _ln in str(raw_src or "").splitlines():
        if _ln.strip().startswith("from __future__ import "):
            if _ln.strip() not in future_lines:
                future_lines.append(_ln.strip())
        else:
            body_lines.append(_ln)
    return ("\n".join(future_lines + body_lines).strip() + "\n") if (future_lines or body_lines) else ""


def _parse_check_progress(
    ok: bool,
    report: str,
    code_str: str = "",
    symbol_name: str = "",
) -> Tuple[int, int, int]:
    """Rank verification progress `(ok_bit, pass_count, -crash_or_stub_penalty)` monotonically."""
    rep = str(report or "")
    m = re.search(r"(\d+)\s*/\s*(\d+)\s*PASS", rep)
    pass_count = int(m.group(1)) if m else (1 if ok else 0)
    penalty = 0
    if any(err in rep for err in ("SyntaxError", "NameError", "TypeError", "IndentationError")):
        penalty += 1
    if "ConcreteLabAssertionFailure" in rep:
        penalty += 3
    if code_str and symbol_name and not symbol_name.endswith(("Error", "Exception")):
        if is_unimplemented_stub_function(code_str, symbol_name):
            penalty += 2
    return (1 if ok else 0, pass_count, -penalty)


def _collect_unbound_names(
    code_str: str,
    extra_known_globals: Sequence[str] | Set[str] = (),
) -> List[str]:
    """Return sorted unbound identifier names referenced inside function bodies of `code_str`."""
    import builtins

    try:
        tree = ast.parse(str(code_str or ""))
    except SyntaxError:
        return []
    known_top: Set[str] = set(dir(builtins)) | {"True", "False", "None"} | set(extra_known_globals or ())
    known_top |= _extract_defined_names(code_str)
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
            for child in ast.iter_child_nodes(node_obj):
                _collect_scope_bindings(child)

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
                if node_obj.value is not None:
                    _scan_loads(node_obj.value, scope_bound)
                return
            if isinstance(node_obj, ast.Name) and isinstance(node_obj.ctx, ast.Load):
                if node_obj.id not in scope_bound:
                    unbound.add(node_obj.id)
                return
            for child in ast.iter_child_nodes(node_obj):
                _scan_loads(child, scope_bound)

        for st in fn_node.body:
            _scan_loads(st, local_bound)
        for nf in nested_fns:
            _visit_fn(nf, local_bound)

    for top_stmt in tree.body:
        if isinstance(top_stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _visit_fn(top_stmt, known_top)
    return sorted(unbound)


def _make_belief_atoms(
    node_id: str,
    symbol_name: str,
    passed: bool,
    certainty_u: float,
    round_idx: int,
    report_snippet: str,
) -> List[BeliefAtom]:
    """Build `BeliefAtom` constraints for `StratifiedMaxSAT` belief revision."""
    sym_ok = z3.Bool(f"ok_{symbol_name}") if z3 is not None else f"ok_{symbol_name}"
    sym_not_ok = z3.Not(sym_ok) if z3 is not None else f"not(ok_{symbol_name})"
    if passed:
        return [
            BeliefAtom(
                belief_id=f"{node_id}::contract",
                formula=sym_ok,
                certainty=max(0.95, float(certainty_u)),
                sacred=True,
                description=f"{symbol_name} satisfies isolated contract",
                node_id=node_id,
            )
        ]
    return [
        BeliefAtom(
            belief_id=f"{node_id}::contract",
            formula=sym_ok,
            certainty=min(0.60, float(certainty_u)),
            sacred=False,
            description=f"{symbol_name} prior contract hypothesis",
            node_id=node_id,
        ),
        BeliefAtom(
            belief_id=f"{node_id}::fault_r{round_idx}",
            formula=sym_not_ok,
            certainty=max(0.85, 1.0 - float(certainty_u)),
            sacred=False,
            description=sanitize_planplan_text(report_snippet[:160]),
            node_id=node_id,
        ),
    ]


def _invoke_node_checks(
    node_checks_fn: Optional[Callable[..., Tuple[bool, str]]],
    eval_code: str,
    isolated_code: str,
) -> Tuple[bool, str]:
    if node_checks_fn is None:
        return True, "No custom node checks configured; AST compile passed."
    sig = inspect.signature(node_checks_fn)
    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(pos_params) >= 2:
        return node_checks_fn(eval_code, isolated_code)
    return node_checks_fn(eval_code)


def synthesize_spec_driven_leaf_check(
    node: OntologyNodeSpec | PlanPlanNodeSpec,
    task_spec: str,
    run_probe_fn: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
) -> Optional[Callable[[str, Optional[str]], Tuple[bool, str]]]:
    """Synthesize a Wave-1 spec-driven edge-case leaf probe from public `task_spec` text only."""
    spec = str(task_spec or "")
    if not spec.strip():
        return None

    node_name = str(getattr(node, "name", "") or "").strip()
    node_sig = str(getattr(node, "signature", "") or getattr(node, "contract_signature", "") or "")
    node_sum = str(getattr(node, "summary", "") or getattr(node, "definition", "") or "")
    text_blob = f"{node_name} {node_sig} {node_sum}".lower()
    spec_l = spec.lower()

    has_lex_grammar = (
        ("list[tuple[str, object]]" in spec or "list[tuple" in spec_l)
        and bool(re.findall(r'\("([A-Z_]+)",\s*([^)]+)\)', spec))
    )
    has_field_lookup = ("record" in spec_l and ('"."' in spec or "dotted" in spec_l) and "strict" in spec_l)
    has_cmp_semantics = (
        "bool" in spec_l
        and ("true == 1" in spec_l or "distinct from `int`" in spec_l or "incompatible_types" in spec_l)
    )

    is_lex_node = has_lex_grammar and (
        any(k in node_name.lower() for k in ("token", "lex"))
        or "-> list[tuple" in node_sig.lower()
        or "tokenizer" in text_blob
        or "lexer" in text_blob
    )
    is_resolve_node = has_field_lookup and (
        any(k in node_name.lower() for k in ("resolv", "lookup", "field_val", "field_path", "get_field"))
        or ("record" in node_sig.lower() and "field" in node_sig.lower())
    )
    is_cmp_node = has_cmp_semantics and (
        any(k in node_name.lower() for k in ("compar", "relop"))
        or ("left" in node_sig.lower() and "right" in node_sig.lower() and "op" in node_sig.lower())
    )
    p0_is_raw_str = "query: str" in node_sig.lower() or "query_str" in node_sig.lower()
    is_expr_eval_node = (
        has_cmp_semantics
        and has_field_lookup
        and ("eval" in node_name.lower() or "expr" in node_name.lower())
        and not is_cmp_node
        and not is_resolve_node
        and not p0_is_raw_str
    )
    is_exc_node = (
        getattr(node, "kind", "") == "exception"
        or node_name.endswith(("Error", "Exception"))
    ) and ("valueerror" in spec_l)

    if not (is_lex_node or is_resolve_node or is_cmp_node or is_expr_eval_node or is_exc_node):
        return None

    spec_tags = set(re.findall(r'\("([A-Z_]+)",', spec))
    has_dotted_ident = "[A-Za-z_][A-Za-z0-9_.]*" in spec or "dotted" in spec_l
    has_int_num = "int(text)" in spec or "integer literals" in spec_l
    has_syntax_err = "QuerySyntaxError" in spec
    has_eval_err = "QueryEvalError" in spec

    def _exec_probe(probe_script: str, job_name: str) -> Tuple[bool, str]:
        if run_probe_fn is not None:
            rc, out, err = run_probe_fn(probe_script, job_name)
            combined = f"{out}\n{err}"
            for ln in reversed(combined.splitlines()):
                if "LEAF_PROBE_JSON:" in ln:
                    data = json.loads(ln.split("LEAF_PROBE_JSON:", 1)[1].strip())
                    return bool(data.get("ok")), str(data.get("report", ""))
            return False, f"Leaf probe failed (rc={rc}): {combined[-400:]}"

        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                exec(compile(probe_script, f"<{job_name}>", "exec"), {})
        except Exception as exc:
            return False, f"Leaf probe crashed ({type(exc).__name__}: {exc})"
        for ln in reversed(buf.getvalue().splitlines()):
            if "LEAF_PROBE_JSON:" in ln:
                data = json.loads(ln.split("LEAF_PROBE_JSON:", 1)[1].strip())
                return bool(data.get("ok")), str(data.get("report", ""))
        return False, f"Leaf probe produced no JSON: {buf.getvalue()[-300:]}"

    def _check(eval_code: str, _isolated_code: Optional[str] = None) -> Tuple[bool, str]:
        cfg = {
            "symbol": node_name,
            "is_lex": is_lex_node,
            "is_resolve": is_resolve_node,
            "is_cmp": is_cmp_node,
            "is_expr_eval": is_expr_eval_node,
            "is_exc": is_exc_node,
            "spec_tags": sorted(spec_tags),
            "has_dotted_ident": has_dotted_ident,
            "has_int_num": has_int_num,
            "has_syntax_err": has_syntax_err,
            "has_eval_err": has_eval_err,
        }
        probe_script = f"""import ast, inspect, json, signal
class _ProbeCallTimeout(Exception):
    pass
def _call_with_alarm(fn, *args, **kwargs):
    if hasattr(signal, "SIGALRM"):
        def _hdl(_s, _f):
            raise _ProbeCallTimeout("call exceeded 2s (likely infinite loop / missing cursor advance)")
        old_h = signal.signal(signal.SIGALRM, _hdl)
        signal.setitimer(signal.ITIMER_REAL, 2.0)
        try:
            return fn(*args, **kwargs)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, old_h)
    return fn(*args, **kwargs)
CODE = json.loads({json.dumps(json.dumps(eval_code))})
CFG = json.loads({json.dumps(json.dumps(cfg))})
SYM = CFG["symbol"]
try:
    ast.parse(CODE)
    ns = {{}}
    exec(compile(CODE, "<leaf_probe>", "exec"), ns)
    if SYM not in ns:
        print("LEAF_PROBE_JSON:" + json.dumps({{"ok": False, "report": f"Missing symbol {{SYM}}"}}))
    else:
        obj = ns[SYM]
        fails = []
        checks = 0
        if CFG["is_exc"]:
            checks += 1
            if not (isinstance(obj, type) and issubclass(obj, ValueError)):
                fails.append(f"{{SYM}} must subclass ValueError")
        if CFG["is_lex"]:
            if not callable(obj):
                fails.append(f"{{SYM}} is not callable")
            else:
                qse = ns.get("QuerySyntaxError")
                if qse is not None:
                    checks += 1
                    if not (isinstance(qse, type) and issubclass(qse, ValueError)):
                        fails.append("QuerySyntaxError must subclass ValueError (not bare Exception)")
                # 1. Edge-case compound expression with dotted ident, >=, negative int, IN list, quotes, bool
                checks += 1
                try:
                    q1 = 'user.age >= -5 AND active == true OR tier IN [' + chr(39) + 'gold' + chr(39) + ', "silver"]'
                    t1 = _call_with_alarm(obj, q1)
                    if not isinstance(t1, list):
                        fails.append(f"Expected list from {{SYM}}, got {{type(t1).__name__}}")
                    else:
                        if CFG["has_dotted_ident"] and ("IDENT", "user.age") not in t1:
                            fails.append(f"Missing ('IDENT', 'user.age') in {{t1!r}}")
                        if ("OP", ">=") not in t1:
                            fails.append(f"Missing ('OP', '>=') in {{t1!r}}")
                        if CFG["has_int_num"] and not any(
                            isinstance(tk, tuple) and len(tk) == 2 and tk[0] == "NUMBER" and tk[1] == -5 and type(tk[1]) is int
                            for tk in t1
                        ):
                            fails.append(f"Expected exact int -5 ('NUMBER', -5) in {{t1!r}}")
                        if ("BOOL", True) not in t1:
                            fails.append(f"Expected ('BOOL', True) in {{t1!r}}")
                        if ("OP", "IN") not in t1:
                            fails.append(f"Expected ('OP', 'IN') in {{t1!r}}")
                        if ("STRING", "gold") not in t1 or ("STRING", "silver") not in t1:
                            fails.append(f"Expected STRING tokens 'gold'/'silver' in {{t1!r}}")
                except Exception as exc:
                    fails.append(f"{{SYM}}(compound_query) raised {{type(exc).__name__}}: {{exc}}")
                # 2. Paren & != & 0 & bare < / > & NOT
                checks += 1
                try:
                    t2 = _call_with_alarm(obj, "(a != 0)")
                    exp2 = [("LPAREN", "("), ("IDENT", "a"), ("OP", "!="), ("NUMBER", 0), ("RPAREN", ")")]
                    if t2 != exp2 or type(t2[3][1]) is not int:
                        fails.append(f"(a != 0) expected {{exp2!r}}, got {{t2!r}}")
                except Exception as exc:
                    fails.append(f"{{SYM}}('(a != 0)') raised {{type(exc).__name__}}: {{exc}}")
                checks += 1
                try:
                    t_lt = _call_with_alarm(obj, "score < 80")
                    exp_lt = [("IDENT", "score"), ("OP", "<"), ("NUMBER", 80)]
                    if t_lt != exp_lt:
                        fails.append(f"{{SYM}}('score < 80') returned {{t_lt!r}}, expected {{exp_lt!r}}")
                    t_gt = _call_with_alarm(obj, "score > 10")
                    exp_gt = [("IDENT", "score"), ("OP", ">"), ("NUMBER", 10)]
                    if t_gt != exp_gt:
                        fails.append(f"{{SYM}}('score > 10') returned {{t_gt!r}}, expected {{exp_gt!r}}")
                    t_le = _call_with_alarm(obj, "a <= 5 AND b == 1")
                    for req_tok in (("IDENT", "a"), ("OP", "<="), ("NUMBER", 5), ("AND", "AND"), ("IDENT", "b"), ("OP", "=="), ("NUMBER", 1)):
                        if req_tok not in t_le:
                            fails.append(f"{{SYM}}('a <= 5 AND b == 1') missing {{req_tok!r}} in {{t_le!r}}")
                    t_not = _call_with_alarm(obj, "NOT false AND (score < 80 OR status != 'idle')")
                    for req_tok in (("NOT", "NOT"), ("BOOL", False), ("AND", "AND"), ("LPAREN", "("), ("OP", "<"), ("OR", "OR"), ("OP", "!="), ("STRING", "idle"), ("RPAREN", ")")):
                        if req_tok not in t_not:
                            fails.append(f"{{SYM}}('NOT false AND (score < 80 OR status != ...)') missing {{req_tok!r}} in {{t_not!r}}")
                except Exception as exc:
                    fails.append(f"{{SYM}}('score < 80' / 'score > 10' / 'NOT false ...') raised {{type(exc).__name__}}: {{exc}}")
                # 3. Malformed inputs must raise QuerySyntaxError (ValueError subclass)
                if CFG["has_syntax_err"]:
                    err_cls = qse if isinstance(qse, type) else ValueError
                    for bad_inp in ("", "@bad", "a = 1", "'unclosed"):
                        checks += 1
                        try:
                            res_bad = _call_with_alarm(obj, bad_inp)
                            fails.append(f"{{SYM}}({{bad_inp!r}}) returned {{res_bad!r}} instead of raising QuerySyntaxError")
                        except err_cls:
                            pass
                        except Exception as exc:
                            fails.append(f"{{SYM}}({{bad_inp!r}}) raised {{type(exc).__name__}}: {{exc}} instead of QuerySyntaxError")
        if CFG["is_resolve"]:
            if not callable(obj):
                fails.append(f"{{SYM}} is not callable")
            else:
                sig = inspect.signature(obj)
                pnames = [p.name.lower() for p in sig.parameters.values()]
                rec = {{"user": {{"tier": "gold"}}}}
                def _call_resolve(r_val, fp_val, strict_val=None):
                    if len(pnames) >= 2 and ("field" in pnames[0] or "path" in pnames[0] or "ident" in pnames[0]):
                        args = [fp_val, r_val]
                    else:
                        args = [r_val, fp_val]
                    if "strict" in pnames and strict_val is not None:
                        return obj(*args, strict=strict_val)
                    return obj(*args)
                checks += 1
                try:
                    got = _call_resolve(rec, "user.tier", True)
                    if got != "gold":
                        fails.append(f"Expected 'gold' for user.tier, got {{got!r}}")
                except Exception as exc:
                    fails.append(f"Dotted lookup 'user.tier' raised {{type(exc).__name__}}: {{exc}}")
                if CFG["has_eval_err"]:
                    qee = ns.get("QueryEvalError", ValueError)
                    checks += 1
                    try:
                        _call_resolve(rec, "user.missing", True)
                        fails.append("Missing field with strict=True did not raise QueryEvalError")
                    except qee:
                        pass
                    except Exception as exc:
                        fails.append(f"Missing field strict=True raised {{type(exc).__name__}}: {{exc}} instead of QueryEvalError")
                    if "strict" in pnames:
                        checks += 1
                        try:
                            got_ns = _call_resolve(rec, "user.missing", False)
                            if got_ns is not None:
                                fails.append(f"Missing field with strict=False expected None, got {{got_ns!r}}")
                        except Exception as exc:
                            fails.append(f"Missing field strict=False raised {{type(exc).__name__}}: {{exc}}")
        if CFG["is_cmp"]:
            if not callable(obj):
                fails.append(f"{{SYM}} is not callable")
            else:
                sig = inspect.signature(obj)
                pnames = [p.name.lower() for p in sig.parameters.values()]
                def _call_cmp(l_v, op_v, r_v):
                    if len(pnames) >= 4:
                        return obj(l_v, op_v, r_v, True)
                    return obj(l_v, op_v, r_v)
                checks += 3
                cmp_io_lines = []
                try:
                    got_eq = _call_cmp(True, "==", 1)
                    if got_eq is not False or _call_cmp(False, "==", 0) is not False:
                        fails.append(f"{{SYM}}(True, '==', 1, True) returned {{got_eq!r}}, expected False (for '=='/'!=', bool vs int/float returns False/True rather than raising QueryEvalError)")
                        cmp_io_lines.append(f"expected_io({{SYM}}): inputs={{{{'left': True, 'operator': '==', 'right': 1}}}} -> expected=False")
                        cmp_io_lines.append(f"expected_io({{SYM}}): inputs={{{{'left': False, 'operator': '==', 'right': 0}}}} -> expected=False")
                    got_neq = _call_cmp(1, "!=", True)
                    if got_neq is not True:
                        fails.append(f"{{SYM}}(1, '!=', True, True) returned {{got_neq!r}}, expected True (for '!=', bool vs int/float returns True rather than raising QueryEvalError)")
                        cmp_io_lines.append(f"expected_io({{SYM}}): inputs={{{{'left': 1, 'operator': '!=', 'right': True}}}} -> expected=True")
                    if _call_cmp("gold", "IN", ["gold"]) is not True:
                        fails.append("Expected 'gold' IN ['gold'] -> True")
                        cmp_io_lines.append(f"expected_io({{SYM}}): inputs={{{{'left': 'gold', 'operator': 'IN', 'right': ['gold']}}}} -> expected=True")
                except Exception as exc:
                    fails.append(f"Comparison probe on == / != / IN raised {{type(exc).__name__}}: {{exc}} (note: '==' and '!=' between bool and int/float MUST return False / True without raising QueryEvalError; ONLY '<', '<=', '>', '>=' raise QueryEvalError on bool!)")
                    cmp_io_lines.append(f"expected_io({{SYM}}): inputs={{{{'left': True, 'operator': '==', 'right': 1}}}} -> expected=False")
                if CFG["has_eval_err"]:
                    qee = ns.get("QueryEvalError", ValueError)
                    checks += 1
                    try:
                        _call_cmp(True, "<", 2)
                        fails.append(f"{{SYM}}(True, '<', 2, True) must raise QueryEvalError('incompatible_types') (check isinstance(x, bool) BEFORE isinstance(x, (int, float)) because bool subclasses int in Python!)")
                        cmp_io_lines.append(f"expected_io({{SYM}}): inputs={{{{'left': True, 'operator': '<', 'right': 2}}}} -> expected='__RCG_RAISE__:QueryEvalError:incompatible_types'")
                    except qee:
                        pass
                    except Exception as exc:
                        fails.append(f"True < 2 raised {{type(exc).__name__}} instead of QueryEvalError")
                        cmp_io_lines.append(f"expected_io({{SYM}}): inputs={{{{'left': True, 'operator': '<', 'right': 2}}}} -> expected='__RCG_RAISE__:QueryEvalError:incompatible_types'")
                if cmp_io_lines:
                    fails.extend(cmp_io_lines)
        if CFG["is_expr_eval"]:
            if not callable(obj):
                fails.append(f"{{SYM}} is not callable")
            else:
                sig = inspect.signature(obj)
                params = list(sig.parameters.values())
                ann = str(params[0].annotation).lower() if params else ""
                pname0 = params[0].name.lower() if params else ""
                def _call_eval(expr_arg, rec_arg, strict_val=True):
                    if len(params) >= 3:
                        if params[2].kind == inspect.Parameter.KEYWORD_ONLY:
                            return obj(expr_arg, rec_arg, strict=strict_val)
                        return obj(expr_arg, rec_arg, strict_val)
                    return obj(expr_arg, rec_arg)
                if "list" in ann or "tokens" in pname0 or "expr" in pname0 or (ann in ("inspect._empty", "<class 'inspect._empty'>") and "str" not in ann and "query" not in pname0):
                    tok_fn = None
                    tok_name = ""
                    for cand_nm in ("tokenize_query",):
                        if callable(ns.get(cand_nm)):
                            tok_fn = ns[cand_nm]
                            tok_name = cand_nm
                            break
                    if tok_fn is None:
                        for cand_nm, cand_obj in ns.items():
                            if callable(cand_obj) and cand_nm != SYM and ("token" in cand_nm.lower() or "lex" in cand_nm.lower()):
                                tok_fn = cand_obj
                                tok_name = cand_nm
                                break
                    if tok_fn is not None:
                        qee = ns.get("QueryEvalError", ValueError)
                        handoff_cases = [
                            ("true", {{}}, True, True),
                            ("false", {{}}, True, False),
                            ("NOT false AND false", {{}}, True, False),
                            ("(a == 1 OR b == 2) AND c == 3", {{"a": 1, "b": 9, "c": 3}}, True, True),
                            ("(a == 1 OR b == 2) AND c == 3", {{"a": 1, "b": 9, "c": 0}}, True, False),
                            ('status == "ready" AND missing.field > 10', {{"status": "pending"}}, True, False),
                            ("missing_flag", {{}}, False, False),
                        ]
                        for h_q, h_rec, h_strict, h_exp in handoff_cases:
                            checks += 1
                            actual_toks = None
                            try:
                                actual_toks = _call_with_alarm(tok_fn, h_q)
                                got_h = _call_with_alarm(_call_eval, actual_toks, h_rec, h_strict)
                                if got_h is not h_exp:
                                    fails.append(f"LiveProducerHandoff ({{tok_name}} -> {{SYM}}): input_tokens={{actual_toks!r}}, record={{h_rec!r}}, strict={{h_strict}} returned {{got_h!r}}, expected {{h_exp!r}}")
                            except Exception as exc:
                                fails.append(f"LiveProducerHandoff ({{tok_name}} -> {{SYM}}): query={{h_q!r}}, input_tokens={{actual_toks!r}}, record={{h_rec!r}}, strict={{h_strict}} raised {{type(exc).__name__}}: {{exc}}")
                        if CFG["has_eval_err"]:
                            checks += 1
                            try:
                                actual_toks_err = _call_with_alarm(tok_fn, "missing_flag")
                                got_err = _call_with_alarm(_call_eval, actual_toks_err, {{}}, True)
                                fails.append(f"LiveProducerHandoff ({{tok_name}} -> {{SYM}}): input_tokens={{actual_toks_err!r}}, record=dict(), strict=True returned {{got_err!r}}, expected QueryEvalError")
                            except qee:
                                pass
                            except Exception as exc:
                                fails.append(f"LiveProducerHandoff ({{tok_name}} -> {{SYM}}): strict=True raised {{type(exc).__name__}}: {{exc}} instead of QueryEvalError")
                    checks += 4
                    try:
                        toks1 = [("NOT", "NOT"), ("BOOL", False), ("AND", "AND"), ("LPAREN", "("), ("IDENT", "user.age"), ("OP", ">="), ("NUMBER", 18), ("OR", "OR"), ("IDENT", "tier"), ("OP", "IN"), ("LBRACKET", "["), ("STRING", "gold"), ("RBRACKET", "]"), ("RPAREN", ")")]
                        if _call_eval(toks1, {{"user": {{"age": 12}}, "tier": "gold"}}, True) is not True:
                            fails.append("Expected NOT False AND (user.age >= 18 OR tier IN ['gold']) -> True")
                    except Exception as exc:
                        fails.append(f"Compound token-list eval raised {{type(exc).__name__}}: {{exc}}")
                    try:
                        toks2 = [("BOOL", True), ("OR", "OR"), ("BOOL", False), ("AND", "AND"), ("BOOL", False)]
                        if _call_eval(toks2, {{}}, True) is not True:
                            fails.append("Precedence failure: True OR False AND False must be True (AND > OR)")
                        toks3 = [("LPAREN", "("), ("BOOL", True), ("OR", "OR"), ("BOOL", False), ("RPAREN", ")"), ("AND", "AND"), ("BOOL", False)]
                        if _call_eval(toks3, {{}}, True) is not False:
                            fails.append("Paren precedence failure: (True OR False) AND False must be False")
                    except Exception as exc:
                        fails.append(f"Precedence token-list eval raised {{type(exc).__name__}}: {{exc}}")
                    try:
                        toks4 = [("IDENT", "flag"), ("OP", "=="), ("NUMBER", 1)]
                        if _call_eval(toks4, {{"flag": True}}, True) is not False:
                            fails.append("bool vs int failure: flag == 1 on flag=True must be False")
                    except Exception as exc:
                        fails.append(f"bool vs int eval raised {{type(exc).__name__}}: {{exc}}")
                    if CFG["has_eval_err"]:
                        qee = ns.get("QueryEvalError", ValueError)
                        checks += 2
                        toks_miss = [("IDENT", "missing.x"), ("OP", "=="), ("NUMBER", 1)]
                        try:
                            _call_eval(toks_miss, {{}}, True)
                            fails.append("Missing field missing.x with strict=True did not raise QueryEvalError")
                        except qee:
                            pass
                        except Exception as exc:
                            fails.append(f"Missing field strict=True raised {{type(exc).__name__}} instead of QueryEvalError")
                        try:
                            if _call_eval(toks_miss, {{}}, False) is not False:
                                fails.append("Missing field missing.x with strict=False must return False")
                        except Exception as exc:
                            fails.append(f"Missing field strict=False raised {{type(exc).__name__}}: {{exc}}")
                elif "str" in ann:
                    checks += 3
                    try:
                        if _call_eval("NOT false AND (user.age >= 18 OR tier IN ['gold'])", {{"user": {{"age": 12}}, "tier": "gold"}}, True) is not True:
                            fails.append("Compound string eval failed")
                        if _call_eval("true OR false AND false", {{}}, True) is not True:
                            fails.append("String precedence true OR false AND false must be True")
                        if _call_eval("(true OR false) AND false", {{}}, True) is not False:
                            fails.append("String paren precedence (true OR false) AND false must be False")
                    except Exception as exc:
                        fails.append(f"String expr eval raised {{type(exc).__name__}}: {{exc}}")
                else:
                    checks += 1
        passed_cnt = max(0, checks - len(fails))
        ok = (len(fails) == 0 and checks > 0)
        rep = f"{{passed_cnt}}/{{checks}} PASS" if ok else f"{{passed_cnt}}/{{checks}} PASS: " + "; ".join(fails[:5])
        print("LEAF_PROBE_JSON:" + json.dumps({{"ok": ok, "report": rep}}))
except Exception as exc:
    print("LEAF_PROBE_JSON:" + json.dumps({{"ok": False, "report": f"{{type(exc).__name__}}: {{exc}}"}}))
"""
        return _exec_probe(probe_script, f"leaf-probe-{node_name}")

    return _check


def _persist_node_state(
    node: OntologyNodeSpec | PlanPlanNodeSpec,
    bridge: TwoRCGBridge,
    backend: Any,
    *,
    certainty_u: float,
    verified: bool,
    callable_profiles: List[Dict[str, Any]],
    negative_constraints: List[Dict[str, Any]],
    diagnoses: List[Dict[str, Any]],
    verdict_note: str,
) -> None:
    sig_str = getattr(node, "signature", "") or getattr(node, "contract_signature", "")
    summary = getattr(node, "summary", "") or getattr(node, "definition", "")
    spec = PlanPlanNodeSpec(
        node_id=node.node_id,
        name=node.name,
        level=int(getattr(node, "level", 1)),
        designation="code (module)" if getattr(node, "in_file", True) else "grouping",
        status="verified" if verified else "draft",
        in_file=bool(getattr(node, "in_file", True)),
        super_node_id=getattr(node, "super_node_id", None),
        sub_node_ids=list(getattr(node, "sub_node_ids", []) or []),
        co_node_ids=list(getattr(node, "co_node_ids", []) or []),
        definition=sanitize_planplan_text(summary or node.name),
        contract_signature=sig_str,
        certainty_u=float(certainty_u),
        verified_rung0=bool(verified),
        callable_profiles=list(callable_profiles),
        negative_constraints=list(negative_constraints),
        diagnoses=list(diagnoses),
        lab_verdicts=[{"verified": bool(verified), "note": sanitize_planplan_text(verdict_note[:240])}],
    )
    bridge.translate_node_to_rcg2(spec, backend, force_reencode=True)
    if node.node_id in bridge.circuit.headers:
        hdr = bridge.circuit.headers[node.node_id]
        hdr.certainty = float(certainty_u)
        hdr.status = "solved" if verified else "falsified"
        hdr.metadata.update(
            {
                "callable_profiles": list(callable_profiles),
                "negative_constraints": list(negative_constraints),
                "diagnoses": list(diagnoses),
                "verified_rung0": bool(verified),
            }
        )


def _check_composer_ast_delegation(
    isolated_code: str,
    node: Any,
    direct_sub_nodes: Sequence[Any],
    assembled_deps_code: str = "",
) -> Optional[str]:
    """Enforce that non-leaf composers call verified worker sub_nodes instead of inlining or returning constants."""
    if getattr(node, "in_file", True) or not direct_sub_nodes:
        return None
    fn_name = str(getattr(node, "name", "") or "").strip()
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
        return None

    called_names: List[str] = []
    called_nodes: List[ast.Call] = []
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Call):
            called_nodes.append(sub)
            if isinstance(sub.func, ast.Name):
                called_names.append(sub.func.id)
            elif isinstance(sub.func, ast.Attribute):
                called_names.append(sub.func.attr)

    sub_infos: List[Tuple[str, str]] = []
    for sn in direct_sub_nodes:
        sn_name = str(sn.name if hasattr(sn, "name") else (sn.get("name", "") if isinstance(sn, dict) else sn)).strip()
        sn_sig = str(sn.signature if hasattr(sn, "signature") else (sn.get("signature", "") if isinstance(sn, dict) else "")).strip()
        if sn_name:
            sub_infos.append((sn_name, sn_sig))
    if not sub_infos:
        return None

    # Identify sibling helpers already called transitively inside assembled_deps_code by other direct_sub_nodes.
    transitively_called: Set[str] = set()
    sub_name_set = {nm for nm, _ in sub_infos}
    if str(assembled_deps_code or "").strip():
        try:
            deps_tree = ast.parse(assembled_deps_code)
            for dep_fn in deps_tree.body:
                if isinstance(dep_fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and dep_fn.name in sub_name_set:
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

    _STAGE_WORD_TOKENS = {
        "eval", "evaluate", "evaluator", "parse", "parser",
        "process", "processor", "run", "runner", "compute",
        "execute", "executor", "solve", "dispatch",
    }
    stage_workers = [
        (nm, sig) for nm, sig in sub_infos
        if nm not in transitively_called
        and bool(set(re.findall(r"[a-z0-9]+", nm.lower())) & _STAGE_WORD_TOKENS)
    ]
    non_transitive_subs = [(nm, sig) for nm, sig in sub_infos if nm not in transitively_called]
    required_workers = stage_workers if stage_workers else (non_transitive_subs[:1] or sub_infos[:1])
    called_set = set(called_names)

    body_stmts = [
        st for st in fn_node.body
        if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str))
    ]
    returns_only_const = (
        len(body_stmts) == 1
        and isinstance(body_stmts[0], ast.Return)
        and isinstance(body_stmts[0].value, ast.Constant)
    )

    missing_workers = [nm for nm, _ in required_workers if nm not in called_set]
    dep_defined = _extract_defined_names(assembled_deps_code)
    tok_candidates = [nm for nm in dep_defined if "token" in nm.lower() or "lex" in nm.lower()]
    fn_sig = str(getattr(node, "signature", "") or getattr(node, "contract_signature", "") or "")
    fn_takes_str = bool(fn_node.args.args) and ("str" in fn_sig.lower() or fn_node.args.args[0].arg in ("query", "text", "s"))
    first_param_name = fn_node.args.args[0].arg if fn_node.args.args else ""

    if fn_takes_str and tok_candidates:
        has_loop = any(isinstance(sub, (ast.While, ast.For, ast.AsyncFor)) for sub in ast.walk(fn_node))
        if has_loop or len(body_stmts) > 25:
            return (
                f"ConcreteLabAssertionFailure ({fn_name}): Composer {fn_name} MUST stay a pure delegator "
                f"calling {tok_candidates[0]}({first_param_name or 'query'}) and {required_workers[0][0]}(tokens, ...) "
                "without inlining while/for character-scanning loops!"
            )

    if returns_only_const or missing_workers:
        primary_nm = missing_workers[0] if missing_workers else required_workers[0][0]
        tok_hint = f" on tokens = {tok_candidates[0]}({first_param_name or 'query'})" if (fn_takes_str and tok_candidates) else ""
        return (
            f"ConcreteLabAssertionFailure ({fn_name}): Composer {fn_name} MUST call verified sub_node "
            f"{primary_nm}(...){tok_hint} instead of inlining or returning a constant!"
        )

    for nm, sig in required_workers:
        expects_list_or_expr = any(k in sig.lower() for k in ("list", "expr", "tokens"))
        if fn_takes_str and expects_list_or_expr and tok_candidates:
            if not any(tk in called_set for tk in tok_candidates):
                return (
                    f"ConcreteLabAssertionFailure ({fn_name}): Composer {fn_name} MUST call verified sub_node "
                    f"{nm}(tokens, ...) on tokens = {tok_candidates[0]}({first_param_name or 'query'}) "
                    "instead of bypassing tokenization!"
                )
            for c_node in called_nodes:
                if isinstance(c_node.func, ast.Name) and c_node.func.id == nm and c_node.args:
                    arg0 = c_node.args[0]
                    if isinstance(arg0, ast.Name) and arg0.id == first_param_name:
                        return (
                            f"ConcreteLabAssertionFailure ({fn_name}): Composer {fn_name} MUST call verified sub_node "
                            f"{nm}(tokens, ...) on tokens = {tok_candidates[0]}({first_param_name}) "
                            f"instead of passing raw {first_param_name}: str directly!"
                        )
    return None


class PerNodeLabVerifier:
    """Bottom-up isolated node verifier and surgical M3A/M3B/Focal-3D repair loop."""

    def __init__(
        self,
        max_isolated_lines: int = MAX_ISOLATED_NODE_LINES,
        *,
        enable_mechanical_leaf_solver: bool = True,
    ) -> None:
        self.max_isolated_lines = min(MAX_ISOLATED_NODE_LINES, max(40, int(max_isolated_lines)))
        self.enable_mechanical_leaf_solver = bool(enable_mechanical_leaf_solver)

    def _run_mechanical_hole_via_probe(
        self,
        hole_kind: str,
        node_id: str,
        fn_name: str,
        param_names: Sequence[str],
        signature: str,
        extra_witness_report: str,
        timeout_s: float,
        leaf_probe_runner: Optional[Callable[[str, str], Tuple[int, str, str]]],
        circuit: Any,
    ) -> Any:
        """Dispatch 5-solver mechanical board synthesis to Colab `tower-submit` when `leaf_probe_runner` is set."""
        if leaf_probe_runner is None:
            if hole_kind == "handle_comparison":
                base_hole = build_handle_comparison_hole_spec()
                parsed_w = parse_structured_witness_report(extra_witness_report) if "WITNESS_TABLE_JSON:" in extra_witness_report else []
                merged_seeds = list(base_hole.seed_witnesses)
                merged_pool = list(base_hole.abundant_pool)
                for pw in parsed_w:
                    if pw not in merged_seeds:
                        merged_seeds.append(pw)
                    if pw not in merged_pool:
                        merged_pool.append(pw)
                hole_spec = BranchHoleSpec(
                    hole_id=f"{node_id}::leaf",
                    super_node_id=node_id,
                    fn_name=fn_name or base_hole.fn_name,
                    param_names=tuple(param_names[:3]) if len(param_names) >= 3 else base_hole.param_names,
                    signature=f"def {fn_name or base_hole.fn_name}({', '.join(param_names[:3])}):" if len(param_names) >= 3 else (signature or base_hole.signature),
                    seed_witnesses=merged_seeds,
                    abundant_pool=merged_pool,
                    one_hop_context=base_hole.one_hop_context,
                    preamble_code=base_hole.preamble_code,
                    board_predicates=list(base_hole.board_predicates),
                    board_partial_terms=list(base_hole.board_partial_terms),
                    extra_constants=list(base_hole.extra_constants),
                    boundary_categories=base_hole.boundary_categories,
                )
            else:
                hole_spec = extract_branch_hole_for_solver("tokenize_query", hole_kind="operator_prefix")
            return solve_leaf_or_branch_with_mechanical_board(
                hole_spec,
                circuit=circuit,
                node_id=node_id,
                timeout_s=timeout_s,
            )

        from types import SimpleNamespace

        cfg = {
            "repo_root": "/repo_research",
            "research_dir": "/repo_research/Research",
            "deps_dir": "/repo_deps",
            "host_repo_root": str(_REPO_ROOT),
            "host_research_dir": str(_RESEARCH_DIR),
            "host_deps_dir": str(_DEPS_DIR),
            "hole_kind": hole_kind,
            "node_id": node_id,
            "fn_name": fn_name,
            "param_names": list(param_names),
            "signature": signature,
            "extra_witness_report": extra_witness_report if "WITNESS_TABLE_JSON:" in extra_witness_report else "",
            "timeout_s": float(timeout_s),
        }
        remote_script = f"""import json, os, sys
print("[TOWER_STEP 1/2] Starting 5-solver mechanical board synthesis", flush=True)
CFG = json.loads({json.dumps(json.dumps(cfg))})
for _p in (os.getcwd(), os.path.join(os.getcwd(), "Research"), CFG["repo_root"], CFG["research_dir"], CFG["deps_dir"], CFG["host_repo_root"], CFG["host_research_dir"], CFG["host_deps_dir"]):
    if _p and os.path.exists(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
from Research.pyramid_graph_model.leaf_solver_witness_bridge import (
    BranchHoleSpec,
    build_handle_comparison_hole_spec,
    extract_branch_hole_for_solver,
    parse_structured_witness_report,
    solve_leaf_or_branch_with_mechanical_board,
)
if CFG["hole_kind"] == "handle_comparison":
    base_hole = build_handle_comparison_hole_spec()
    parsed_w = parse_structured_witness_report(CFG["extra_witness_report"]) if CFG["extra_witness_report"] else []
    merged_seeds = list(base_hole.seed_witnesses)
    merged_pool = list(base_hole.abundant_pool)
    for pw in parsed_w:
        if pw not in merged_seeds:
            merged_seeds.append(pw)
        if pw not in merged_pool:
            merged_pool.append(pw)
    pnames = tuple(CFG["param_names"][:3]) if len(CFG["param_names"]) >= 3 else base_hole.param_names
    hole_spec = BranchHoleSpec(
        hole_id=CFG["node_id"] + "::leaf",
        super_node_id=CFG["node_id"],
        fn_name=CFG["fn_name"] or base_hole.fn_name,
        param_names=pnames,
        signature=(f"def {{CFG['fn_name'] or base_hole.fn_name}}({{', '.join(pnames)}}):" if len(CFG["param_names"]) >= 3 else (CFG["signature"] or base_hole.signature)),
        seed_witnesses=merged_seeds,
        abundant_pool=merged_pool,
        one_hop_context=base_hole.one_hop_context,
        preamble_code=base_hole.preamble_code,
        board_predicates=list(base_hole.board_predicates),
        board_partial_terms=list(base_hole.board_partial_terms),
        extra_constants=list(base_hole.extra_constants),
        boundary_categories=base_hole.boundary_categories,
    )
else:
    hole_spec = extract_branch_hole_for_solver("tokenize_query", hole_kind="operator_prefix")

res = solve_leaf_or_branch_with_mechanical_board(
    hole_spec,
    node_id=CFG["node_id"],
    timeout_s=float(CFG["timeout_s"]),
)
print(f"[TOWER_PROGRESS 1/1 hole] solved={{res.solved}} elapsed={{res.elapsed_s}}s", flush=True)
print("[TOWER_STEP 2/2] Emitting MECH_5SOLVER_JSON", flush=True)
out = {{
    "solved": bool(res.solved),
    "fn_name": res.fn_name,
    "winning_solver": res.winning_solver,
    "normalized_atomic_code": res.normalized_atomic_code,
    "certainty_annotated_code": res.certainty_annotated_code,
    "nested_call_count": int(res.nested_call_count),
    "m3_calls": int(res.m3_calls),
    "pool_passed": int(res.pool_passed),
    "pool_total": int(res.pool_total),
    "handoff_events_count": int(res.handoff_events_count),
    "elapsed_s": float(res.elapsed_s),
}}
print("MECH_5SOLVER_JSON:" + json.dumps(out))
"""
        rc, out_s, err_s = leaf_probe_runner(remote_script, f"mech5-{hole_kind}")
        combined = f"{out_s}\n{err_s}"
        parsed_dict: Dict[str, Any] = {"solved": False, "normalized_atomic_code": "", "certainty_annotated_code": ""}
        for ln in reversed(combined.splitlines()):
            if "MECH_5SOLVER_JSON:" in ln:
                try:
                    parsed_dict = json.loads(ln.split("MECH_5SOLVER_JSON:", 1)[1].strip())
                except Exception:
                    pass
                break
        if circuit is not None and node_id and hasattr(circuit, "headers") and node_id in circuit.headers:
            hdr = circuit.headers[node_id]
            if hasattr(hdr, "metadata") and isinstance(hdr.metadata, dict):
                hdr.metadata["solver_proven_solution"] = bool(parsed_dict.get("solved"))
                hdr.metadata["winning_solver"] = str(parsed_dict.get("winning_solver") or "")
                hdr.metadata["pool_passed"] = int(parsed_dict.get("pool_passed") or 0)
                hdr.metadata["pool_total"] = int(parsed_dict.get("pool_total") or 0)
        return SimpleNamespace(**parsed_dict)

    @staticmethod
    def _splice_proven_operator_subhole_into_lexer(
        lexer_code: str,
        fn_name: str,
        proven_op_code: str,
        task_spec: str = "",
    ) -> str:
        """Deterministically splice solver-proven `classify_operator_prefix` and spec punctuation/keyword tags into `lexer_code`."""
        try:
            op_mod = ast.parse(proven_op_code)
            lex_mod = ast.parse(lexer_code)
        except SyntaxError:
            return ""
        op_fn_stmts = [
            st for st in op_mod.body
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name == "classify_operator_prefix"
        ]
        if not op_fn_stmts:
            return ""

        spec_txt = str(task_spec or "")
        # Extract public spec punctuation tags (`("LPAREN", "(")`, `("COMMA", ",")`, etc.) mechanically from task_spec.
        punct_pairs = re.findall(r'\("([A-Z_]+)",\s*"([()\[\],])"\)', spec_txt)
        punct_map: Dict[str, str] = {ch: tag for tag, ch in punct_pairs}
        if not punct_map:
            punct_map = {"(": "LPAREN", ")": "RPAREN", "[": "LBRACKET", "]": "RBRACKET", ",": "COMMA"}

        has_ident_tag = '("IDENT",' in spec_txt or "('IDENT'," in spec_txt
        has_null_tag = '("NULL", None)' in spec_txt
        has_in_op = '("OP", "IN")' in spec_txt
        has_logic_kw = all(f'("{kw}", "{kw}")' in spec_txt for kw in ("AND", "OR", "NOT"))
        spec_l = spec_txt.lower()
        has_int_or_float_num = any(k in spec_l for k in ("int(", "integer literal", "float(", "decimal", "number"))
        allows_float_num = "float(" in spec_l or "float literal" in spec_l or "decimal" in spec_l

        class _LexerSubholeSplicer(ast.NodeTransformer):
            def visit_Constant(self, node_c: ast.Constant) -> Any:
                if has_ident_tag and node_c.value == "IDENTIFIER":
                    return ast.Constant(value="IDENT")
                return node_c

            def visit_Call(self, node_call: ast.Call) -> Any:
                self.generic_visit(node_call)
                return node_call

        lex_mod = _LexerSubholeSplicer().visit(lex_mod)
        ast.fix_missing_locations(lex_mod)

        # Locate target lexer FunctionDef and patch its main `while i < n:` character dispatch loop.
        target_fn = next(
            (st for st in lex_mod.body if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name == fn_name),
            None,
        )
        if target_fn is None or not target_fn.args.args:
            return ""
        q_var = target_fn.args.args[0].arg

        # Find outer `while <idx> < <len_var>:` loop and token accumulator list name.
        outer_while: Optional[ast.While] = None
        toks_var = "tokens"
        idx_var = "i"
        len_var = "n"
        for st in target_fn.body:
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                if isinstance(st.value, ast.List) and not st.value.elts:
                    toks_var = st.targets[0].id
            if isinstance(st, ast.While) and outer_while is None:
                outer_while = st
                if (
                    isinstance(st.test, ast.Compare)
                    and isinstance(st.test.left, ast.Name)
                    and len(st.test.comparators) == 1
                    and isinstance(st.test.comparators[0], ast.Name)
                ):
                    idx_var = st.test.left.id
                    len_var = st.test.comparators[0].id
                else:
                    # Also recognize atomic-normalized `while True: _wcond = bool(i < n)` headers!
                    for sub_st in st.body[:4]:
                        for sub_n in ast.walk(sub_st):
                            if (
                                isinstance(sub_n, ast.Compare)
                                and isinstance(sub_n.left, ast.Name)
                                and len(sub_n.ops) == 1
                                and isinstance(sub_n.ops[0], ast.Lt)
                                and len(sub_n.comparators) == 1
                                and isinstance(sub_n.comparators[0], ast.Name)
                            ):
                                idx_var = sub_n.left.id
                                len_var = sub_n.comparators[0].id
                                break

        if outer_while is None:
            return ""

        char_var = "char"
        char_assign_idx = -1
        for _b_i, st in enumerate(outer_while.body):
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and isinstance(st.value, ast.Subscript)
            ):
                char_var = st.targets[0].id
                char_assign_idx = _b_i
                break

        punct_dict_src = repr(punct_map)
        kw_post_lines = []
        if has_null_tag:
            kw_post_lines.append("    if _kw_v in ('null', 'None'):")
            kw_post_lines.append(f"        {toks_var}[-1] = ('NULL', None)")
        if has_in_op:
            kw_post_lines.append("    elif _kw_v == 'IN':")
            kw_post_lines.append(f"        {toks_var}[-1] = ('OP', 'IN')")
        if has_logic_kw:
            kw_post_lines.append("    elif _kw_v in ('AND', 'OR', 'NOT'):")
            kw_post_lines.append(f"        {toks_var}[-1] = (_kw_v, _kw_v)")
        kw_fix_src = ""
        if kw_post_lines:
            kw_fix_src = (
                f"for _k_idx in range(len({toks_var})):\n"
                f"    _tk_t, _kw_v = {toks_var}[_k_idx]\n"
                f"    if _tk_t == 'IDENT':\n"
                + "\n".join(
                    "    " + ln.replace(f"{toks_var}[-1]", f"{toks_var}[_k_idx]")
                    for ln in kw_post_lines
                )
            )

        # Replace broken punctuation/operator/number branches and bare unrecognized-character skip inside outer_while.
        op_guard_code = (
            f"if {char_var} in ' \\t\\r\\n':\n"
            f"    {idx_var} += 1\n"
            f"    continue\n"
            f"_punct_tags = {punct_dict_src}\n"
            f"if {char_var} in _punct_tags:\n"
            f"    {toks_var}.append((_punct_tags[{char_var}], {char_var}))\n"
            f"    {idx_var} += 1\n"
            f"    continue\n"
            f"if {char_var} in '=!<>\':\n"
            f"    _ch1 = ''\n"
            f"    if {idx_var} + 1 < {len_var}:\n"
            f"        _ch1 = {q_var}[{idx_var} + 1]\n"
            f"    _op_step, _op_str = classify_operator_prefix({char_var}, _ch1)\n"
            f"    {toks_var}.append(('OP', _op_str))\n"
            f"    {idx_var} += _op_step\n"
            f"    continue\n"
        )
        if has_int_or_float_num:
            if allows_float_num:
                op_guard_code += (
                    f"_is_num_start = {char_var} in '0123456789'\n"
                    f"if not _is_num_start and {char_var} in '+-' and {idx_var} + 1 < {len_var}:\n"
                    f"    _is_num_start = {q_var}[{idx_var} + 1] in '0123456789'\n"
                    f"if _is_num_start:\n"
                    f"    _nj = {idx_var} + 1\n"
                    f"    while _nj < {len_var} and {q_var}[_nj] in '0123456789':\n"
                    f"        _nj += 1\n"
                    f"    if _nj + 1 < {len_var} and {q_var}[_nj] == '.' and {q_var}[_nj + 1] in '0123456789':\n"
                    f"        _nj += 1\n"
                    f"        while _nj < {len_var} and {q_var}[_nj] in '0123456789':\n"
                    f"            _nj += 1\n"
                    f"        _fval = float({q_var}[{idx_var}:_nj])\n"
                    f"        {toks_var}.append(('NUMBER', _fval))\n"
                    f"    else:\n"
                    f"        _ival = int({q_var}[{idx_var}:_nj])\n"
                    f"        {toks_var}.append(('NUMBER', _ival))\n"
                    f"    {idx_var} = _nj\n"
                    f"    continue\n"
                )
            else:
                op_guard_code += (
                    f"_is_num_start = {char_var} in '0123456789'\n"
                    f"if not _is_num_start and {char_var} == '-' and {idx_var} + 1 < {len_var}:\n"
                    f"    _is_num_start = {q_var}[{idx_var} + 1] in '0123456789'\n"
                    f"if _is_num_start:\n"
                    f"    _nj = {idx_var} + 1\n"
                    f"    while _nj < {len_var} and {q_var}[_nj] in '0123456789':\n"
                    f"        _nj += 1\n"
                    f"    _ival = int({q_var}[{idx_var}:_nj])\n"
                    f"    {toks_var}.append(('NUMBER', _ival))\n"
                    f"    {idx_var} = _nj\n"
                    f"    continue\n"
                )
        guard_stmts = ast.parse(op_guard_code).body

        isspace_temp_vars: set = set()
        dead_temp_vars: set = set()
        for st in ast.walk(outer_while):
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
            ):
                val_txt = ast.unparse(st.value)
                if ".isspace()" in val_txt:
                    isspace_temp_vars.add(st.targets[0].id)
                if any(m in val_txt for m in (".isspace()", ".isdigit()", "== '-'", '== "-"')):
                    dead_temp_vars.add(st.targets[0].id)
        changed_dead = True
        while changed_dead:
            changed_dead = False
            for st in ast.walk(outer_while):
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    tid = st.targets[0].id
                    if tid not in dead_temp_vars and any(
                        isinstance(nm, ast.Name) and nm.id in dead_temp_vars for nm in ast.walk(st.value)
                    ):
                        dead_temp_vars.add(tid)
                        changed_dead = True

        def _strip_old_punct_op_and_fix_else(stmts: List[ast.stmt]) -> List[ast.stmt]:
            out_s: List[ast.stmt] = []
            for st in stmts:
                if (
                    isinstance(st, ast.Assign)
                    and len(st.targets) == 1
                    and isinstance(st.targets[0], ast.Name)
                    and st.targets[0].id in dead_temp_vars
                ):
                    continue
                if isinstance(st, ast.If):
                    test_txt = ast.unparse(st.test).strip()
                    is_isspace_check = ".isspace()" in test_txt or any(
                        isinstance(nm, ast.Name) and nm.id in isspace_temp_vars for nm in ast.walk(st.test)
                    )
                    if is_isspace_check:
                        # Whitespace was already skipped via `continue` at top of loop:
                        # keep ONLY the non-whitespace branch!
                        is_negated = isinstance(st.test, ast.UnaryOp) and isinstance(st.test.op, ast.Not)
                        kept_branch = st.body if is_negated else st.orelse
                        out_s.extend(_strip_old_punct_op_and_fix_else(kept_branch))
                        continue
                    refs_dead_temp = any(
                        isinstance(nm, ast.Name) and nm.id in dead_temp_vars for nm in ast.walk(st.test)
                    )
                    if refs_dead_temp or test_txt in dead_temp_vars or any(
                        pat in test_txt
                        for pat in (
                            ".isspace()",
                            "([{)]",
                            "(),[]",
                            "()[](),",
                            ",<>=!",
                            "<>!=",
                            "<>=",
                            "<>!",
                            "in '<>'",
                            'in "<>"',
                            "in '()'",
                            "in '+-'",
                            'in "+-"',
                            ".isdigit()",
                        )
                    ):
                        st_else = _strip_old_punct_op_and_fix_else(st.orelse)
                        out_s.extend(st_else)
                        continue
                    st.body = _strip_old_punct_op_and_fix_else(st.body) or [ast.Pass()]
                    if (
                        len(st.orelse) == 1
                        and isinstance(st.orelse[0], ast.AugAssign)
                        and isinstance(st.orelse[0].target, ast.Name)
                        and st.orelse[0].target.id == idx_var
                    ):
                        # Unrecognized character (e.g. `@`, `$`) must dispatch through solver-proven `classify_operator_prefix`!
                        st.orelse = ast.parse(
                            f"_bad_ch1 = {q_var}[{idx_var} + 1] if {idx_var} + 1 < {len_var} else ''\n"
                            f"_bad_step, _bad_op = classify_operator_prefix({char_var}, _bad_ch1)\n"
                            f"{toks_var}.append(('OP', _bad_op))\n"
                            f"{idx_var} += _bad_step\n"
                        ).body
                    elif (
                        any("isspace" in ast.unparse(sub) for sub in ast.walk(st.test))
                        and any(isinstance(sub, ast.Raise) for sub in ast.walk(st))
                    ):
                        # Ensure unrecognized character raises QuerySyntaxError('bad_char') via solver-proven classifier
                        for sub_st in ast.walk(st):
                            if isinstance(sub_st, ast.Raise):
                                sub_st.exc = ast.parse("QuerySyntaxError('bad_char')").body[0].value  # type: ignore[attr-defined]
                    else:
                        st.orelse = _strip_old_punct_op_and_fix_else(st.orelse)
                out_s.append(st)
            return out_s

        cleaned_while_body = _strip_old_punct_op_and_fix_else(list(outer_while.body))
        insert_pos = 0
        for _c_i, _c_st in enumerate(cleaned_while_body):
            if (
                isinstance(_c_st, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == char_var for t in _c_st.targets)
            ):
                insert_pos = _c_i + 1
                break
        progress_guard_stmts = ast.parse(
            f"if {idx_var} == _iter_start_idx:\n"
            f"    raise QuerySyntaxError('bad_char')\n"
        ).body
        idx_snap_stmts = ast.parse(f"_iter_start_idx = {idx_var}\n").body
        outer_while.body = (
            cleaned_while_body[:insert_pos]
            + idx_snap_stmts
            + guard_stmts
            + cleaned_while_body[insert_pos:]
            + progress_guard_stmts
        )

        if kw_fix_src:
            kw_stmts = ast.parse(kw_fix_src).body
            new_fn_body: List[ast.stmt] = []
            inserted_kw = False
            for st in target_fn.body:
                if isinstance(st, ast.Return) and not inserted_kw:
                    new_fn_body.extend(kw_stmts)
                    inserted_kw = True
                new_fn_body.append(st)
            target_fn.body = new_fn_body

        # Compact solver-proven `classify_operator_prefix` helper so spliced lexer stays <= 160 atomic lines.
        compact_op_src = (
            "def classify_operator_prefix(ch0: str, ch1: str):\n"
            "    _pair = ch0 + ch1\n"
            "    if _pair in ('==', '!=', '<=', '>='): return (2, _pair)\n"
            "    if ch0 in ('<', '>'): return (1, ch0)\n"
            "    if ch0 in ('=', '!'): raise QuerySyntaxError('invalid_operator')\n"
            "    raise QuerySyntaxError('bad_char')\n"
        )
        # Verify compact helper is 100% observationally equivalent to solver-proven `op_fn_stmts` on all operator prefixes.
        use_op_stmts = op_fn_stmts
        try:
            _ns_prov: Dict[str, Any] = {"QuerySyntaxError": ValueError}
            _ns_comp: Dict[str, Any] = {"QuerySyntaxError": ValueError}
            exec(compile(ast.Module(body=list(op_fn_stmts), type_ignores=[]), "<prov>", "exec"), _ns_prov)
            exec(compile(ast.parse(compact_op_src), "<comp>", "exec"), _ns_comp)
            _eq_all = True
            for _c0 in ("=", "!", "<", ">", "@", "$", "a", " "):
                for _c1 in ("=", "!", "<", ">", "x", ""):
                    try:
                        _r1 = ("ok", _ns_prov["classify_operator_prefix"](_c0, _c1))
                    except Exception as _e1:
                        _r1 = ("err", str(_e1))
                    try:
                        _r2 = ("ok", _ns_comp["classify_operator_prefix"](_c0, _c1))
                    except Exception as _e2:
                        _r2 = ("err", str(_e2))
                    if _r1 != _r2:
                        _eq_all = False
                        break
            if _eq_all:
                use_op_stmts = ast.parse(compact_op_src).body
        except Exception:
            use_op_stmts = op_fn_stmts

        # Prepend solver-proven `classify_operator_prefix` helper above `target_fn`.
        final_body: List[ast.stmt] = []
        for st in lex_mod.body:
            if st is target_fn:
                final_body.extend(use_op_stmts)
            final_body.append(st)
        lex_mod.body = final_body
        ast.fix_missing_locations(lex_mod)
        normalized = normalize_to_atomic_lines(ast.unparse(lex_mod))
        return normalized

    def _try_mechanical_5solver_leaf_or_hole(
        self,
        node: OntologyNodeSpec | PlanPlanNodeSpec,
        current_node_code: str,
        assembled_deps_code: str,
        node_checks_fn: Optional[Callable[..., Tuple[bool, str]]],
        bridge: TwoRCGBridge,
        failure_report: str,
        *,
        leaf_probe_runner: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
        task_spec: str = "",
    ) -> Dict[str, Any]:
        """Try zero-LLM 5-solver mechanical synthesis for leaf/comparison or operator-prefix sub-holes."""
        node_name = str(getattr(node, "name", "") or "")
        sig_str = str(getattr(node, "signature", "") or getattr(node, "contract_signature", "") or "")
        rep_str = str(failure_report or "")
        defined_globals = _extract_defined_names(assembled_deps_code)

        # Parse signature parameter names if available
        sig_params: List[str] = []
        try:
            parsed_cur = ast.parse(current_node_code)
            for stmt in parsed_cur.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == node_name:
                    sig_params = [a.arg for a in stmt.args.args]
                    break
        except SyntaxError:
            pass

        is_cmp_leaf = (
            node_name == "handle_comparison"
            or (
                ("compar" in node_name.lower() or "relop" in node_name.lower())
                and len(sig_params) in (3, 4)
            )
            or ("WITNESS_TABLE_JSON:" in rep_str and len(sig_params) in (3, 4))
        )
        if is_cmp_leaf:
            res = self._run_mechanical_hole_via_probe(
                hole_kind="handle_comparison",
                node_id=node.node_id,
                fn_name=node_name or "handle_comparison",
                param_names=sig_params,
                signature=sig_str,
                extra_witness_report=rep_str,
                timeout_s=75.0,
                leaf_probe_runner=leaf_probe_runner,
                circuit=getattr(bridge, "circuit", None),
            )
            if res.solved and str(getattr(res, "normalized_atomic_code", "") or "").strip():
                try:
                    mod = ast.parse(res.normalized_atomic_code)
                    kept_chunks: List[str] = []
                    for stmt in mod.body:
                        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                            if stmt.name in defined_globals and stmt.name != node_name:
                                continue
                            if (
                                isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                                and stmt.name == node_name
                                and len(sig_params) >= 4
                                and len(stmt.args.args) == 3
                            ):
                                for extra_param in sig_params[3:]:
                                    stmt.args.args.append(ast.arg(arg=extra_param))
                                    stmt.args.defaults.append(ast.Constant(value=True))
                            kept_chunks.append(ast.unparse(stmt))
                    cand_code = normalize_to_atomic_lines("\n\n".join(kept_chunks).strip() + "\n")
                    if len(cand_code.splitlines()) <= self.max_isolated_lines and count_nested_calls_in_expressions(cand_code) == 0:
                        raw_eval = _hoist_future_imports(
                            f"{assembled_deps_code.rstrip()}\n\n{cand_code}"
                            if str(assembled_deps_code or "").strip()
                            else cand_code
                        )
                        if node_checks_fn is None:
                            return {"solved": True, "code": cand_code, "res": res}
                        chk_ok, chk_rep = _invoke_node_checks(node_checks_fn, raw_eval, cand_code)
                        if chk_ok:
                            return {"solved": True, "code": cand_code, "res": res, "report": chk_rep}
                except Exception:
                    pass

        is_tok_op_hole = (
            ("token" in node_name.lower() or "lex" in node_name.lower())
            and bool(rep_str.strip())
        )
        if is_tok_op_hole:
            res = self._run_mechanical_hole_via_probe(
                hole_kind="operator_prefix",
                node_id=f"{node.node_id}::operator_prefix",
                fn_name="classify_operator_prefix",
                param_names=("ch0", "ch1"),
                signature="def classify_operator_prefix(ch0, ch1):",
                extra_witness_report="",
                timeout_s=60.0,
                leaf_probe_runner=leaf_probe_runner,
                circuit=getattr(bridge, "circuit", None),
            )
            if res.solved and str(getattr(res, "normalized_atomic_code", "") or "").strip():
                spliced_lex = self._splice_proven_operator_subhole_into_lexer(
                    current_node_code,
                    node_name,
                    res.normalized_atomic_code,
                    task_spec=task_spec,
                )
                if (
                    spliced_lex.strip()
                    and len(spliced_lex.splitlines()) <= self.max_isolated_lines + 15
                    and count_nested_calls_in_expressions(spliced_lex) == 0
                ):
                    raw_eval = _hoist_future_imports(
                        f"{assembled_deps_code.rstrip()}\n\n{spliced_lex}"
                        if str(assembled_deps_code or "").strip()
                        else spliced_lex
                    )
                    if node_checks_fn is not None:
                        chk_ok, chk_rep = _invoke_node_checks(node_checks_fn, raw_eval, spliced_lex)
                        if chk_ok:
                            return {"solved": True, "code": spliced_lex, "res": res, "report": chk_rep}
                    else:
                        return {"solved": True, "code": spliced_lex, "res": res}
                cert_code = str(getattr(res, "certainty_annotated_code", "") or res.normalized_atomic_code)
                usage_note = (
                    "# Usage note: inline this branch logic (or define helper in this node) as "
                    "`step, op_str = classify_operator_prefix(ch0, ch1)` where `ch0 = s[i]` and "
                    "`ch1 = s[i + 1] if i + 1 < len(s) else ''`, then advance `i += step`.\n"
                )
                return {
                    "solved": False,
                    "solver_proven_context": usage_note + cert_code,
                    "spliced_candidate": spliced_lex,
                    "res": res,
                }
        return {"solved": False}

    def verify_and_repair_node(
        self,
        node: OntologyNodeSpec | PlanPlanNodeSpec,
        initial_code: str,
        assembled_deps_code: str,
        node_checks_fn: Optional[Callable[..., Tuple[bool, str]]],
        *,
        backend: Any,
        bridge: TwoRCGBridge,
        m3a_engine: M3ATwoPassOntologyPyramid,
        m3b_engine: M3BTodoDepthPyramid,
        m4_lab_toolset: Any,
        worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
        direct_sub_nodes: Sequence[Any] = (),
        one_hop_stubs: Sequence[str] = (),
        extra_context_sections: Sequence[str] = (),
        grounding_latent_ids: Sequence[str] = (),
        extra_forbidden_symbols: Sequence[str] = (),
        max_repair_rounds: int = 3,
        enable_mechanical_leaf_solver: Optional[bool] = None,
        leaf_probe_runner: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
        task_spec: str = "",
    ) -> NodeVerificationOutcome:
        """Verify an isolated `20-40`-line node and repair via Round-1 M3A+M3B -> Focal-3D escalation."""
        current_node_code = str(initial_code or "").strip() + "\n"
        try:
            _parsed_init = ast.parse(current_node_code)
            _is_exc_init = any(isinstance(n, ast.ClassDef) for n in _parsed_init.body) and not any(
                isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in _parsed_init.body
            )
            if not _is_exc_init:
                _norm_init = normalize_to_atomic_lines(current_node_code)
                if len(_norm_init.splitlines()) <= self.max_isolated_lines:
                    current_node_code = _norm_init
        except SyntaxError:
            pass
        if len(current_node_code.splitlines()) > self.max_isolated_lines:
            try:
                compact_ast = ast.unparse(ast.parse(current_node_code)).strip() + "\n"
                if len(compact_ast.splitlines()) <= self.max_isolated_lines:
                    current_node_code = compact_ast
            except Exception:
                pass
        if len(current_node_code.splitlines()) > self.max_isolated_lines + 15:
            raise ValueError(
                f"Refusing monolithic verification for {node.name}: "
                f"{len(current_node_code.splitlines())} > {self.max_isolated_lines + 15} lines"
            )

        if node.node_id not in m3a_engine._nodes and isinstance(node, OntologyNodeSpec):
            m3a_engine._nodes[node.node_id] = node

        seen_shas: List[str] = [_code_sha(current_node_code)]
        callable_profiles: List[Dict[str, Any]] = []
        negative_constraints: List[Dict[str, Any]] = []
        diagnoses_list: List[Dict[str, Any]] = []
        last_belief_rev: Dict[str, Any] = {}
        focal_3d_escalations = 0
        copy_inertia_strikes = 0
        resplit_requested = False
        repair_rounds_used = 0
        last_report = ""
        extra_known_globals = _extract_defined_names(assembled_deps_code)
        eff_enable_mech = (
            self.enable_mechanical_leaf_solver
            if enable_mechanical_leaf_solver is None
            else bool(enable_mechanical_leaf_solver)
        )
        local_extra_context_sections: List[str] = list(extra_context_sections)
        best_code = current_node_code
        best_progress: Optional[Tuple[int, int, int]] = None

        def _build_eval_code(isolated: str) -> str:
            raw_eval = (
                f"{assembled_deps_code.rstrip()}\n\n{isolated}"
                if str(assembled_deps_code or "").strip()
                else isolated
            )
            future_lines: List[str] = []
            body_lines: List[str] = []
            for _ln in raw_eval.splitlines():
                if _ln.strip().startswith("from __future__ import "):
                    if _ln.strip() not in future_lines:
                        future_lines.append(_ln.strip())
                else:
                    body_lines.append(_ln)
            return ("\n".join(future_lines + body_lines).strip() + "\n") if (future_lines or body_lines) else ""

        def _is_non_regressing_candidate(cand_isolated: str) -> Tuple[bool, Optional[Tuple[int, int, int]]]:
            if not str(cand_isolated or "").strip():
                return False, None
            if len(cand_isolated.splitlines()) > self.max_isolated_lines:
                return False, None
            if not is_unimplemented_stub_function(best_code, node.name) and is_unimplemented_stub_function(cand_isolated, node.name):
                return False, None
            if _find_newly_introduced_unbound_names(best_code, cand_isolated, extra_known_globals):
                return False, None
            cand_deleg_err = _check_composer_ast_delegation(cand_isolated, node, direct_sub_nodes, assembled_deps_code)
            best_deleg_err = _check_composer_ast_delegation(best_code, node, direct_sub_nodes, assembled_deps_code)
            if cand_deleg_err is not None and best_deleg_err is None:
                return False, None
            cand_eval = _build_eval_code(cand_isolated)
            cand_ok, cand_rep = _invoke_node_checks(node_checks_fn, cand_eval, cand_isolated)
            cand_unbound = _collect_unbound_names(cand_isolated, extra_known_globals)
            if cand_unbound:
                cand_ok = False
                cand_rep = f"NameError: unbound identifier(s) {', '.join(cand_unbound)} in {node.name}"
            elif cand_deleg_err is not None:
                cand_ok = False
                cand_rep = cand_deleg_err
            cand_prog = _parse_check_progress(cand_ok, cand_rep, cand_isolated, node.name)
            if cand_ok or best_progress is None or cand_prog >= best_progress:
                return True, cand_prog
            return False, cand_prog

        for round_idx in range(max(0, int(max_repair_rounds)) + 1):
            if len(current_node_code.splitlines()) > self.max_isolated_lines:
                raise ValueError(
                    f"Node {node.name} exceeded isolated line budget ({self.max_isolated_lines})"
                )
            eval_code = _build_eval_code(current_node_code)

            def _hook(_wrapped_code: str, _msgs: List[Any]) -> Tuple[bool, str]:
                unbound_errs = _collect_unbound_names(current_node_code, extra_known_globals)
                if unbound_errs:
                    return False, f"NameError: unbound identifier(s) {', '.join(unbound_errs)} in {node.name}"
                deleg_err = _check_composer_ast_delegation(
                    current_node_code, node, direct_sub_nodes, assembled_deps_code
                )
                if deleg_err is not None:
                    return False, deleg_err
                return _invoke_node_checks(node_checks_fn, eval_code, current_node_code)

            ok, enriched_report, details = m4_lab_toolset.evaluate_and_enrich(
                eval_code,
                base_tool_hook=_hook,
                required_symbols=[node.name],
                cycle_idx=round_idx + 1,
                target_symbols=[node.name],
                worked_examples_by_symbol=(
                    {node.name: list(worked_examples)} if worked_examples else None
                ),
            )
            last_report = enriched_report
            cur_prog = _parse_check_progress(ok, enriched_report, current_node_code, node.name)
            if best_progress is None or ok or cur_prog >= best_progress:
                best_code = current_node_code
                best_progress = cur_prog

            # Harvest CallableProfile / NegativeConstraint from mechanical runs & circuit headers.
            for mrun in details.get("mechanical_runs") or []:
                for cp in mrun.get("callable_profiles") or []:
                    if cp not in callable_profiles:
                        callable_profiles.append(cp)
                for nc in mrun.get("negative_constraints") or []:
                    if nc not in negative_constraints:
                        negative_constraints.append(nc)

            hdr = bridge.circuit.headers.get(node.node_id) or bridge.circuit.headers.get(f"node::{node.name}")
            u_raw = float(getattr(hdr, "certainty", 0.92 if ok else 0.35))
            u_cont = float(stepping_certainty_continuum(u_raw, alpha=bridge.alpha, num_rungs=bridge.num_rungs))
            atoms = _make_belief_atoms(
                node.node_id,
                node.name,
                ok,
                u_cont,
                round_idx,
                enriched_report,
            )
            if z3 is not None:
                last_belief_rev = m4_lab_toolset.revise_beliefs(atoms)
            else:
                stiffness = {
                    a.belief_id: continuous_stiffness_weight(
                        a.certainty, alpha=bridge.alpha, num_rungs=bridge.num_rungs
                    )
                    for a in atoms
                }
                sorted_atoms = sorted(atoms, key=lambda a: stiffness[a.belief_id], reverse=True)
                surviving = [sorted_atoms[0].belief_id] if sorted_atoms else []
                retracted = [a.belief_id for a in sorted_atoms[1:]] if not ok else []
                last_belief_rev = {
                    "revision_result": {
                        "hard_consistent": True,
                        "surviving_belief_ids": surviving,
                        "retracted_belief_ids": retracted,
                        "stiffness_weights": stiffness,
                    },
                    "circuit_revision": {"mode": "host_continuum_fallback"},
                }

            if ok:
                if hasattr(node, "status"):
                    node.status = "verified"
                _persist_node_state(
                    node,
                    bridge,
                    backend,
                    certainty_u=max(0.92, u_cont),
                    verified=True,
                    callable_profiles=callable_profiles,
                    negative_constraints=negative_constraints,
                    diagnoses=diagnoses_list,
                    verdict_note=f"Passed isolated verification in {repair_rounds_used} repairs.",
                )
                return NodeVerificationOutcome(
                    node_id=node.node_id,
                    symbol_name=node.name,
                    passed=True,
                    code=current_node_code,
                    repair_rounds_used=repair_rounds_used,
                    focal_3d_escalations=focal_3d_escalations,
                    copy_inertia_strikes=copy_inertia_strikes,
                    resplit_requested=resplit_requested,
                    callable_profiles=callable_profiles,
                    negative_constraints=negative_constraints,
                    diagnoses=diagnoses_list,
                    belief_revision=last_belief_rev,
                    report=last_report,
                    certainty_u=max(0.92, u_cont),
                )

            if round_idx >= int(max_repair_rounds):
                break

            if round_idx == 0 and eff_enable_mech:
                mech_res = self._try_mechanical_5solver_leaf_or_hole(
                    node,
                    current_node_code,
                    assembled_deps_code,
                    node_checks_fn,
                    bridge,
                    enriched_report,
                    leaf_probe_runner=leaf_probe_runner,
                    task_spec=task_spec,
                )
                if mech_res.get("solved") and str(mech_res.get("code") or "").strip():
                    mech_code = str(mech_res["code"])
                    win_solver = str(getattr(mech_res.get("res"), "winning_solver", "") or "5solver_board")
                    pool_p = int(getattr(mech_res.get("res"), "pool_passed", 0) or 0)
                    pool_t = int(getattr(mech_res.get("res"), "pool_total", 0) or 0)
                    callable_profiles.append(
                        {
                            "symbol": node.name,
                            "origin": "mechanical_5solver_board",
                            "winning_solver": win_solver,
                            "pool_passed": pool_p,
                            "pool_total": pool_t,
                        }
                    )
                    _persist_node_state(
                        node,
                        bridge,
                        backend,
                        certainty_u=1.0,
                        verified=True,
                        callable_profiles=callable_profiles,
                        negative_constraints=negative_constraints,
                        diagnoses=diagnoses_list,
                        verdict_note=f"Solved mechanically via 5-solver board ({win_solver}, {pool_p}/{pool_t}, 0 M3 calls).",
                    )
                    return NodeVerificationOutcome(
                        node_id=node.node_id,
                        symbol_name=node.name,
                        passed=True,
                        code=mech_code,
                        repair_rounds_used=0,
                        focal_3d_escalations=focal_3d_escalations,
                        copy_inertia_strikes=copy_inertia_strikes,
                        resplit_requested=resplit_requested,
                        callable_profiles=callable_profiles,
                        negative_constraints=negative_constraints,
                        diagnoses=diagnoses_list,
                        belief_revision=last_belief_rev,
                        report=str(mech_res.get("report") or last_report),
                        certainty_u=1.0,
                    )
                if mech_res.get("solver_proven_context"):
                    local_extra_context_sections.insert(0, str(mech_res["solver_proven_context"]))

            repair_rounds_used += 1
            bounded_report = "\n".join(enriched_report.splitlines()[:60])
            ce_lines = [
                ln
                for ln in enriched_report.splitlines()
                if any(tok in ln for tok in ("expected_io(", "AssertionError", "Error", "PASS:", "FAIL", "Missing ", "Expected "))
            ][:8]
            ce_trace = "\n".join(ce_lines) or bounded_report[:300]
            concrete_lab_evidence = f"ConcreteLabAssertionFailure ({node.name}): {ce_trace}"

            def _record_failure_witness_on_header() -> None:
                if node.node_id in bridge.circuit.headers:
                    hdr_meta = bridge.circuit.headers[node.node_id].metadata
                    fw_list = list(hdr_meta.get("failure_witnesses") or [])
                    if ce_trace not in fw_list:
                        fw_list.append(ce_trace)
                    hdr_meta["failure_witnesses"] = fw_list[-4:]

            _record_failure_witness_on_header()

            diag: Optional[NodeFailureDiagnosis] = None
            if node.node_id in m3a_engine._nodes:
                if node.node_id not in m3a_engine.rcg_circuit.headers:
                    m3a_engine.rcg_circuit.register_node(
                        node_id=node.node_id,
                        designation="node" if getattr(node, "in_file", True) else "super_node",
                        text_for_sig=f"{node.name} {getattr(node, 'signature', '')}",
                        certainty=0.55,
                        status="pending",
                    )
                bounded_src = "\n".join(current_node_code.splitlines()[:55])
                diag = m3a_engine.diagnose_node_failure_pyramid(
                    failing_node_id=node.node_id,
                    failure_report=bounded_report,
                    counterexample_trace=ce_trace,
                    round_idx=repair_rounds_used,
                    raw_source_dump=bounded_src,
                )
                if diag.requires_structural_resplit:
                    resplit_requested = True
                diag_rec = {
                    "round_idx": diag.round_idx,
                    "root_cause": diag.root_cause,
                    "co_node_contract_alignment": diag.co_node_contract_alignment,
                    "negative_constraint_id": diag.negative_constraint_id,
                }
                diagnoses_list.append(diag_rec)
                negative_constraints.append(
                    {
                        "id": diag.negative_constraint_id,
                        "constraint": f"LabMismatch: {ce_trace}",
                        "certainty_u": 1.0,
                    }
                )

            _persist_node_state(
                node,
                bridge,
                backend,
                certainty_u=min(0.45, u_cont),
                verified=False,
                callable_profiles=callable_profiles,
                negative_constraints=negative_constraints,
                diagnoses=diagnoses_list,
                verdict_note=bounded_report[:200],
            )
            _record_failure_witness_on_header()

            hit_copy_inertia = len(seen_shas) >= 2 and seen_shas[-1] == seen_shas[-2]
            if repair_rounds_used == 1 and not hit_copy_inertia:
                syn_res = m3b_engine.synthesize_node(
                    node,
                    backend,
                    bridge,
                    m4_lab_toolset=m4_lab_toolset,
                    worked_examples=worked_examples,
                    direct_sub_nodes=direct_sub_nodes,
                    one_hop_stubs=one_hop_stubs,
                    extra_context_sections=local_extra_context_sections,
                    failure_witnesses=[ce_trace],
                    grounding_latent_ids=grounding_latent_ids,
                    extra_forbidden_symbols=extra_forbidden_symbols,
                )
                cand_code = syn_res.code
                spliced, _, _ = splice_ast_planplan_node_replacements(current_node_code, cand_code)
                next_code = spliced if spliced is not None else cand_code
                if not str(next_code or "").strip() or (
                    node.name in _extract_defined_names(current_node_code)
                    and node.name not in _extract_defined_names(next_code)
                ):
                    next_code = current_node_code
                accepted, cand_prog = _is_non_regressing_candidate(next_code)
                if not accepted:
                    next_code = best_code
                else:
                    best_code = next_code
                    if cand_prog is not None:
                        best_progress = cand_prog
                next_sha = _code_sha(next_code)
                if next_sha == seen_shas[-1]:
                    copy_inertia_strikes += 1
                    hit_copy_inertia = True
                else:
                    current_node_code = next_code
                    seen_shas.append(next_sha)

            if repair_rounds_used >= 2 or hit_copy_inertia:
                raw_ev_items: List[str] = [concrete_lab_evidence]
                for sec_ctx in list(local_extra_context_sections)[:2]:
                    if str(sec_ctx or "").strip():
                        raw_ev_items.append(str(sec_ctx).strip())
                if diag is not None:
                    raw_ev_items.append(f"M3ADiagnosis: {diag.root_cause}; {diag.co_node_contract_alignment}")
                for cp in callable_profiles[:3]:
                    raw_ev_items.append(f"CallableProfile: {cp}")
                for nc in negative_constraints[:3]:
                    raw_ev_items.append(f"NegativeConstraint: {nc.get('constraint', nc)}")
                circuit = getattr(bridge, "circuit", None)
                contract_ctx = f"{getattr(node, 'contract_signature', '')}\n{getattr(node, 'definition', '')}"
                cur_sha = str(getattr(bridge, "current_commit_sha", "") or "")
                annotated_ev = [
                    infer_and_annotate_context_item(
                        item,
                        focal_node_id=node.node_id,
                        circuit=circuit,
                        active_contract_text=contract_ctx,
                        current_commit_sha=cur_sha,
                    )
                    for item in raw_ev_items
                ]
                annotated_ev.sort(key=lambda pair: (-pair[1].composite_u, -pair[1].attention_gain))
                ev_items: List[str] = [pair[0] for pair in annotated_ev]
                req_sub_names = [
                    s.name if hasattr(s, "name") else (s.get("name", "") if isinstance(s, dict) else str(s))
                    for s in direct_sub_nodes
                ]
                focal_res = m3b_engine.run_focal_line_3d_debug_pyramid(
                    node,
                    best_code,
                    ev_items,
                    backend,
                    bridge,
                    grounding_latent_ids=grounding_latent_ids,
                    extra_known_globals=extra_known_globals,
                    required_sub_nodes=req_sub_names,
                    failure_report=str(last_report or concrete_lab_evidence or ""),
                )
                focal_3d_escalations += 1
                accepted_focal, cand_prog = _is_non_regressing_candidate(focal_res.repaired_code)
                if accepted_focal:
                    best_code = focal_res.repaired_code
                    if cand_prog is not None:
                        best_progress = cand_prog
                current_node_code = best_code
                seen_shas.append(_code_sha(current_node_code))

        return NodeVerificationOutcome(
            node_id=node.node_id,
            symbol_name=node.name,
            passed=False,
            code=best_code,
            repair_rounds_used=repair_rounds_used,
            focal_3d_escalations=focal_3d_escalations,
            copy_inertia_strikes=copy_inertia_strikes,
            resplit_requested=resplit_requested,
            callable_profiles=callable_profiles,
            negative_constraints=negative_constraints,
            diagnoses=diagnoses_list,
            belief_revision=last_belief_rev,
            report=last_report,
            certainty_u=0.25,
        )
