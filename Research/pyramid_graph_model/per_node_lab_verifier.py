"""Phase 4 Per-Node Isolated Verification & Surgical Repair Loop (`PerNodeLabVerifier`).

Verifies every tree level bottom-up (`in_file: true` leaves through intermediate
`super_node` composers up to root) strictly on `20-40`-line isolated nodes:
  - Enforces imported `MAX_ISOLATED_NODE_LINES` (zero monolithic multi-hundred-line dumps)
  - Strict M4 boundary: zero mutations of M3A/M3B internals; cross-AOR updates emitted as `PROPOSE_GLOBAL` proposals for `MindsEye`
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
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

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
    build_hole_spec_from_witnesses,
    format_structured_witness_report,
    parse_structured_witness_report,
    solve_leaf_or_branch_with_mechanical_board,
)
from Research.pyramid_graph_model.general_lab_verifier import (
    BehavioralVerificationResult,
    GeneralLabVerifier,
    ModuleConflictReport,
    build_conflict_reports,
    is_component_class_node,
    is_exception_node,
    is_internal_helper_node,
    is_non_crashing_value_mismatch,
    run_oop_safety_gate,
    run_structural_contract_gate,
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
    is_non_crashing_value_mismatch: bool = False
    conflict_reports: List[Dict[str, Any]] = field(default_factory=list)
    m4_llm_calls: int = 0
    propose_global_updates: List[Dict[str, Any]] = field(default_factory=list)
    outbound_messages: List[Dict[str, Any]] = field(default_factory=list)
    implicated_child_repairs: Dict[str, Dict[str, Any]] = field(default_factory=dict)


@dataclass
class ProposeGlobalUpdate:
    """Pure M4 proposal packet emitted for MindsEye adjudication (`rcg_global`)."""

    source_module: str = "laboratory"
    target_aor: str = "rcg_global"
    node_id: str = ""
    symbol_name: str = ""
    verified: bool = False
    certainty_u: float = 0.5
    callable_profiles: List[Dict[str, Any]] = field(default_factory=list)
    negative_constraints: List[Dict[str, Any]] = field(default_factory=list)
    diagnoses: List[Dict[str, Any]] = field(default_factory=list)
    failure_witnesses: List[str] = field(default_factory=list)
    verdict_note: str = ""
    solver_proven: bool = False
    winning_solver: str = ""
    pool_passed: int = 0
    pool_total: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize proposal payload into a JSON-friendly dictionary."""
        return asdict(self)


@dataclass
class LabVerdict:
    """Pure M4 verification verdict with zero mutations to M3A/M3B or RCG globals."""

    node_id: str
    symbol_name: str
    passed: bool
    report: str
    counterexample_trace: str = ""
    concrete_evidence: str = ""
    certainty_u: float = 0.5
    callable_profiles: List[Dict[str, Any]] = field(default_factory=list)
    negative_constraints: List[Dict[str, Any]] = field(default_factory=list)
    belief_revision: Dict[str, Any] = field(default_factory=dict)
    mechanical_solution_code: str = ""
    mechanical_solver_name: str = ""
    is_non_crashing_value_mismatch: bool = False
    conflict_reports: List[Dict[str, Any]] = field(default_factory=list)
    m4_llm_calls: int = 0
    propose_global_updates: List[Dict[str, Any]] = field(default_factory=list)
    outbound_message: Optional[Dict[str, Any]] = None


def select_repair_target_respecting_shield(
    ordered_ids: Sequence[str],
    nodes_by_id: Dict[str, Any],
    node_outcomes: Dict[str, NodeVerificationOutcome],
    implicated_symbols: Sequence[str],
    failure_report: str,
    repaired_nids_seen: Sequence[str] = (),
    clean_composer_ids: Sequence[str] = (),
) -> Optional[str]:
    """Select the next repair target while strictly shielding already-passing nodes."""
    rep_text = str(failure_report or "")
    implicated_set = {str(s) for s in (implicated_symbols or ()) if str(s)}
    seen_set = {str(nid) for nid in (repaired_nids_seen or ())}
    clean_set = {str(nid) for nid in (clean_composer_ids or ())}

    def _node_sym(nid: str) -> str:
        node = nodes_by_id.get(nid)
        if node is not None:
            return str(getattr(node, "name", "") or "")
        out = node_outcomes.get(nid)
        return str(getattr(out, "symbol_name", "") or "")

    def _is_verified_shielded(nid: str, sym: str) -> bool:
        prior = node_outcomes.get(nid)
        if prior is not None and prior.passed is True:
            if float(getattr(prior, "certainty_u", 0.0)) >= 0.99:
                return True
            if f"in {sym}" not in rep_text and f"{sym}(" not in rep_text:
                return True
        return False

    def _is_non_exc(nid: str) -> bool:
        node = nodes_by_id.get(nid)
        if node is None:
            return True
        kind = str(getattr(node, "kind", "") or "")
        name = str(getattr(node, "name", "") or "")
        return kind != "exception" and not name.endswith(("Error", "Exception"))

    # Step 1: First untried, non-shielded, non-clean-composer node matching implicated_symbols.
    for nid in ordered_ids:
        sym = _node_sym(nid)
        if nid in seen_set or nid in clean_set:
            continue
        if _is_verified_shielded(nid, sym):
            continue
        if sym in implicated_set or nid in implicated_set:
            return nid

    # Step 2: First untried, non-shielded, non-exception, non-clean-composer failing/untested node.
    for nid in ordered_ids:
        sym = _node_sym(nid)
        if nid in seen_set or nid in clean_set or not _is_non_exc(nid):
            continue
        if _is_verified_shielded(nid, sym):
            continue
        out = node_outcomes.get(nid)
        if out is None or out.passed is False:
            return nid

    # Step 3: First non-shielded implicated node (even if previously tried, preferring non-clean-composer).
    for prefer_non_clean in (True, False):
        for nid in ordered_ids:
            if prefer_non_clean and nid in clean_set:
                continue
            sym = _node_sym(nid)
            if _is_verified_shielded(nid, sym):
                continue
            if sym in implicated_set or nid in implicated_set:
                return nid

    # Step 4: First non-shielded failing node (passed is False) in reverse order.
    for nid in reversed(list(ordered_ids)):
        sym = _node_sym(nid)
        if _is_verified_shielded(nid, sym):
            continue
        out = node_outcomes.get(nid)
        if out is not None and out.passed is False:
            return nid

    # Step 5: Every candidate is verified-shielded; never overwrite a passing node.
    return None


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


def _resolve_oop_self_scope(
    node: Any,
    *,
    m3a_engine: Any = None,
    co_node_specs: Sequence[Any] = (),
    allowed_self_methods: Sequence[str] = (),
    target_method_name: Optional[str] = None,
) -> Tuple[List[str], Optional[str]]:
    """Derive allowed `self.<method>` names and scoped target method name without mutating M3A."""
    meta = getattr(node, "metadata", None)
    if not isinstance(meta, dict):
        meta = {}
    owner_cls = str(meta.get("oop_owner_class") or getattr(node, "owner_class", "") or "").strip()
    eff_target: Optional[str] = (
        str(target_method_name).strip()
        if target_method_name is not None and str(target_method_name).strip()
        else None
    )
    if eff_target is None and (owner_cls or str(getattr(node, "kind", "") or "").strip().lower() == "method"):
        eff_target = str(meta.get("oop_method_name") or getattr(node, "name", "") or "").strip() or None

    allowed: List[str] = []
    seen: Set[str] = set()

    def _add(nm: str) -> None:
        s = str(nm or "").strip()
        if s and s not in seen:
            seen.add(s)
            allowed.append(s)

    for m in allowed_self_methods or ():
        _add(m)
    if owner_cls:
        if eff_target:
            _add(eff_target)
        candidate_specs: List[Any] = list(co_node_specs or ())
        if m3a_engine is not None and callable(getattr(m3a_engine, "list_nodes", None)):
            try:
                live = m3a_engine.list_nodes() or {}
                if isinstance(live, dict):
                    candidate_specs.extend(live.values())
            except Exception:
                pass
        for spec in candidate_specs:
            s_meta = getattr(spec, "metadata", None)
            if not isinstance(s_meta, dict):
                s_meta = {}
            s_owner = str(s_meta.get("oop_owner_class") or getattr(spec, "owner_class", "") or "").strip()
            if s_owner == owner_cls:
                _add(str(s_meta.get("oop_method_name") or getattr(spec, "name", "") or ""))
    return allowed, eff_target


def _extract_callable_ast_source(
    code_str: str,
    method_name: str,
    *,
    owner_class: str = "",
) -> Optional[str]:
    """Extract dedented source of `def <method_name>` from module or owner class AST."""
    import textwrap

    src = str(code_str or "")
    target_nm = str(method_name or "").strip()
    if not src.strip() or not target_nm:
        return None
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    lines = src.splitlines()
    fn_types = (ast.FunctionDef, ast.AsyncFunctionDef)
    matched: Optional[ast.FunctionDef | ast.AsyncFunctionDef] = None

    cls_name = str(owner_class or "").strip()
    if cls_name:
        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef) and stmt.name == cls_name:
                for c_stmt in stmt.body:
                    if isinstance(c_stmt, fn_types) and c_stmt.name == target_nm:
                        matched = c_stmt
                        break
                if matched is not None:
                    break

    if matched is None:
        for stmt in tree.body:
            if isinstance(stmt, fn_types) and stmt.name == target_nm:
                matched = stmt
                break

    if matched is None:
        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef):
                for c_stmt in stmt.body:
                    if isinstance(c_stmt, fn_types) and c_stmt.name == target_nm:
                        matched = c_stmt
                        break
                if matched is not None:
                    break

    if matched is None:
        return None
    s_ln = int(matched.lineno)
    decs = getattr(matched, "decorator_list", None) or []
    if decs:
        s_ln = min(s_ln, *(int(d.lineno) for d in decs))
    e_ln = int(getattr(matched, "end_lineno", None) or matched.lineno)
    extracted = textwrap.dedent("\n".join(lines[s_ln - 1 : e_ln])).strip()
    return (extracted + "\n") if extracted else None


def _asts_differ(code_a: str, code_b: str) -> bool:
    """Return True if two Python snippets parse to different ASTs."""
    try:
        dump_a = ast.dump(ast.parse(str(code_a or "")), annotate_fields=True)
        dump_b = ast.dump(ast.parse(str(code_b or "")), annotate_fields=True)
        return dump_a != dump_b
    except SyntaxError:
        return str(code_a or "").strip() != str(code_b or "").strip()


def _extract_implicated_child_methods(
    failure_report: str,
    repair_report: str,
    rewritten_code: str,
    child_nodes: Sequence[Any],
    current_node_name: str,
) -> Dict[str, Optional[str]]:
    """Identify previously-built child methods updated in rewritten code or blamed in failure/repair reports."""
    results: Dict[str, Optional[str]] = {}
    cur_name = str(current_node_name or "").strip()
    fail_txt = str(failure_report or "")
    rep_txt = str(repair_report or "")
    combined_diag_txt = f"{fail_txt}\n{rep_txt}"

    for child in child_nodes or ():
        if isinstance(child, dict):
            c_name = str(child.get("name") or "").strip()
            c_meta = child.get("metadata") if isinstance(child.get("metadata"), dict) else {}
            c_stored = str(child.get("code") or child.get("stored_code") or "").strip()
            c_owner = str(c_meta.get("oop_owner_class") or child.get("owner_class") or "").strip()
        else:
            c_name = str(getattr(child, "name", "") or "").strip()
            c_meta = getattr(child, "metadata", None)
            if not isinstance(c_meta, dict):
                c_meta = {}
            c_stored = str(getattr(child, "code", "") or getattr(child, "stored_code", "") or "").strip()
            c_owner = str(c_meta.get("oop_owner_class") or getattr(child, "owner_class", "") or "").strip()

        eff_child_name = str(c_meta.get("oop_method_name") or c_name or "").strip()
        if not eff_child_name or eff_child_name == cur_name or eff_child_name in results:
            continue

        extracted = _extract_callable_ast_source(
            rewritten_code,
            eff_child_name,
            owner_class=c_owner,
        )
        if extracted is not None:
            stored_extracted = (
                _extract_callable_ast_source(c_stored, eff_child_name, owner_class=c_owner) or c_stored
                if c_stored
                else ""
            )
            if not stored_extracted or _asts_differ(extracted, stored_extracted):
                results[eff_child_name] = extracted
                continue

        esc = re.escape(eff_child_name)
        if re.search(rf"\bself\.{esc}\b|\bin\s+{esc}\b", combined_diag_txt):
            results[eff_child_name] = None

    return results


def synthesize_spec_driven_leaf_check(
    node: OntologyNodeSpec | PlanPlanNodeSpec,
    task_spec: str,
    run_probe_fn: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
    *,
    backend: Any = None,
    general_verifier: Optional[GeneralLabVerifier] = None,
    co_node_specs: Sequence[Any] = (),
    worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
    grounding_latent_ids: Sequence[str] = (),
    test_code_override: Optional[str] = None,
    test_source: str = "",
    m3c_author: Optional[Any] = None,
    section_latent_ids: Sequence[str] = (),
    spec_sections: Sequence[str] = (),
    forbidden_ancestors: Sequence[str] = (),
    allowed_self_methods: Sequence[str] = (),
    target_method_name: Optional[str] = None,
) -> Optional[Callable[[str, Optional[str]], Tuple[bool, str]]]:
    """Synthesize a zero-LLM structural or behavioral check callable for an isolated node."""
    del m3c_author, section_latent_ids, spec_sections
    eff_allowed_self, eff_target_method = _resolve_oop_self_scope(
        node,
        co_node_specs=co_node_specs,
        allowed_self_methods=allowed_self_methods,
        target_method_name=target_method_name,
    )
    if backend is not None or general_verifier is not None or test_code_override is not None or worked_examples:
        gv = general_verifier or GeneralLabVerifier()
        return gv.build_node_check_fn(
            node,
            task_spec=task_spec,
            backend=backend,
            co_node_specs=co_node_specs,
            worked_examples=worked_examples,
            grounding_latent_ids=grounding_latent_ids,
            run_probe_fn=run_probe_fn,
            test_code_override=test_code_override,
            test_source=test_source,
            forbidden_ancestors=forbidden_ancestors,
            allowed_self_methods=eff_allowed_self,
            target_method_name=eff_target_method,
        )
    del task_spec
    node_name = str(getattr(node, "name", "") or "").strip()
    if not node_name:
        return None
    is_exc_node = getattr(node, "kind", "") == "exception" or node_name.endswith(("Error", "Exception"))
    sig_str = str(getattr(node, "signature", "") or getattr(node, "contract_signature", "") or "").strip()
    inputs_list = getattr(node, "inputs", None)
    declared_min_pos: Optional[int] = None
    declared_max_pos: Optional[int] = None
    sig_has_varargs = False
    if sig_str and not is_exc_node:
        cand_sig = sig_str
        if not cand_sig.startswith(("def ", "async def ")):
            cand_sig = f"def {node_name}{cand_sig if cand_sig.startswith('(') else f'({cand_sig})'}:"
        if not cand_sig.rstrip().endswith(":"):
            cand_sig = cand_sig.rstrip() + ":"
        try:
            sig_ast = ast.parse(f"{cand_sig}\n    pass")
            fn_def = next(
                (n for n in sig_ast.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))),
                None,
            )
            if fn_def is not None:
                if fn_def.args.vararg is not None or fn_def.args.kwarg is not None:
                    sig_has_varargs = True
                else:
                    pos_count = len(fn_def.args.posonlyargs) + len(fn_def.args.args)
                    declared_max_pos = pos_count
                    declared_min_pos = max(0, pos_count - len(fn_def.args.defaults))
        except SyntaxError:
            pass
    if (
        declared_max_pos is None
        and not sig_has_varargs
        and not is_exc_node
        and isinstance(inputs_list, (list, tuple))
        and len(inputs_list) > 0
    ):
        has_var = any(
            (isinstance(x, dict) and str(x.get("name", "")).startswith("*"))
            or (isinstance(x, str) and x.strip().startswith("*"))
            for x in inputs_list
        )
        if not has_var:
            declared_min_pos = len(inputs_list)
            declared_max_pos = len(inputs_list)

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
        oop_ok, oop_errs = run_oop_safety_gate(
            _isolated_code if (_isolated_code is not None and str(_isolated_code).strip()) else eval_code,
            forbidden_ancestors=forbidden_ancestors,
            check_duplicate_top_level=True,
            allowed_self_methods=eff_allowed_self,
            target_method_name=eff_target_method,
        )
        if not oop_ok:
            return False, f"0/1 PASS: OOP safety gate failed for {node_name}: {'; '.join(oop_errs)}"
        cfg = {
            "symbol": node_name,
            "is_exc": is_exc_node,
            "declared_min_pos": declared_min_pos,
            "declared_max_pos": declared_max_pos,
            "sig_has_varargs": sig_has_varargs,
        }
        probe_script = f"""import ast, inspect, json
CODE = json.loads({json.dumps(json.dumps(eval_code))})
CFG = json.loads({json.dumps(json.dumps(cfg))})
SYM = CFG["symbol"]

def _is_stub_stmt(stmt):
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

try:
    tree = ast.parse(CODE)
    ns = {{}}
    exec(compile(CODE, "<leaf_probe>", "exec"), ns)
    if SYM not in ns:
        print("LEAF_PROBE_JSON:" + json.dumps({{"ok": False, "report": f"Missing symbol {{SYM}}"}}))
    else:
        obj = ns[SYM]
        if CFG["is_exc"]:
            ok = isinstance(obj, type) and issubclass(obj, BaseException)
            rep = "STRUCTURAL_ONLY_PASS (1/1): exception subclasses BaseException" if ok else f"0/1 PASS: {{SYM}} must subclass BaseException"
        elif not callable(obj):
            ok = False
            rep = f"0/1 PASS: {{SYM}} is not callable"
        else:
            fn_defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == SYM]
            if not fn_defs:
                fn_defs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == SYM]
            if fn_defs and all(_is_stub_stmt(s) for s in fn_defs[-1].body):
                ok = False
                rep = f"0/1 PASS: {{SYM}} is an unimplemented stub"
            else:
                d_min = CFG.get("declared_min_pos")
                d_max = CFG.get("declared_max_pos")
                arity_err = ""
                if not CFG.get("sig_has_varargs") and d_max is not None and not isinstance(obj, type):
                    try:
                        sig = inspect.signature(obj)
                        params = list(sig.parameters.values())
                        has_vp = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
                        has_vk = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
                        if not (has_vp or has_vk):
                            pos_params = [
                                p for p in params
                                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                            ]
                            c_min = sum(1 for p in pos_params if p.default is inspect.Parameter.empty)
                            c_max = len(pos_params)
                            if not (c_min <= d_min and d_max <= c_max):
                                arity_err = f"arity mismatch: expected {{d_min}}..{{d_max}} positional args, got {{c_min}}..{{c_max}}"
                    except (TypeError, ValueError):
                        pass
                if arity_err:
                    ok = False
                    rep = f"0/1 PASS: {{SYM}} {{arity_err}}"
                else:
                    ok = True
                    rep = "STRUCTURAL_ONLY_PASS (1/1): callable non-stub matches arity"
        print("LEAF_PROBE_JSON:" + json.dumps({{"ok": ok, "report": rep}}))
except Exception as exc:
    print("LEAF_PROBE_JSON:" + json.dumps({{"ok": False, "report": f"{{type(exc).__name__}}: {{exc}}"}}))
"""
        return _exec_probe(probe_script, f"leaf-probe-{node_name}")

    return _check


def _build_propose_global_update(
    node: OntologyNodeSpec | PlanPlanNodeSpec,
    *,
    certainty_u: float,
    verified: bool,
    callable_profiles: Sequence[Dict[str, Any]] = (),
    negative_constraints: Sequence[Dict[str, Any]] = (),
    diagnoses: Sequence[Dict[str, Any]] = (),
    failure_witnesses: Sequence[str] = (),
    verdict_note: str = "",
    solver_proven: bool = False,
    winning_solver: str = "",
    pool_passed: int = 0,
    pool_total: int = 0,
    logistics_bus: Any = None,
) -> Dict[str, Any]:
    """Build a pure-M4 `PROPOSE_GLOBAL` update packet and optionally emit it via `logistics_bus`."""
    proposal = ProposeGlobalUpdate(
        source_module="laboratory",
        target_aor="rcg_global",
        node_id=str(getattr(node, "node_id", "") or ""),
        symbol_name=str(getattr(node, "name", "") or ""),
        verified=bool(verified),
        certainty_u=float(certainty_u),
        callable_profiles=[dict(x) for x in callable_profiles],
        negative_constraints=[dict(x) for x in negative_constraints],
        diagnoses=[dict(x) for x in diagnoses],
        failure_witnesses=[str(w) for w in failure_witnesses if str(w)],
        verdict_note=sanitize_planplan_text(str(verdict_note or "")[:240]),
        solver_proven=bool(solver_proven),
        winning_solver=str(winning_solver or ""),
        pool_passed=int(pool_passed),
        pool_total=int(pool_total),
    ).to_dict()
    if logistics_bus is not None:
        propose_fn = getattr(logistics_bus, "propose_global", None)
        if callable(propose_fn):
            try:
                propose_fn(proposal)
            except TypeError:
                try:
                    propose_fn(**proposal)
                except Exception:
                    pass
    return proposal


def _build_and_emit_lab_message(
    *,
    sender: str = "laboratory",
    receiver: str,
    msg_type: str,
    node_id: str,
    symbol_name: str,
    passed: bool,
    certainty_u: float,
    evidence: str,
    propose_global_updates: Sequence[Dict[str, Any]] = (),
    logistics_bus: Any = None,
) -> Dict[str, Any]:
    """Build an outbound M4 logistics message and optionally emit via `logistics_bus`."""
    msg = {
        "sender": sender,
        "receiver": receiver,
        "msg_type": msg_type,
        "node_id": str(node_id or ""),
        "symbol_name": str(symbol_name or ""),
        "passed": bool(passed),
        "certainty_u": float(certainty_u),
        "evidence": sanitize_planplan_text(str(evidence or "")[:1200]),
        "propose_global_updates": [dict(u) for u in propose_global_updates],
    }
    if logistics_bus is not None:
        send_fn = getattr(logistics_bus, "send", None) or getattr(logistics_bus, "route_message", None)
        if callable(send_fn):
            rcg_links = [f"@rcg/node/{node_id}"] if node_id else []
            section_text = str(msg["evidence"])[:300]
            try:
                send_fn(msg, rcg_links=rcg_links, urgency_llm=0.90, section_text=section_text)
            except TypeError:
                try:
                    send_fn(msg)
                except TypeError:
                    try:
                        send_fn(sender=sender, receiver=receiver, msg_type=msg_type, payload=msg)
                    except Exception:
                        pass
    return msg


def _compute_forbidden_ancestors(
    node: Any,
    extra_known_globals: Set[str],
    forbidden_ancestors: Sequence[str] = (),
    extra_forbidden_symbols: Sequence[str] = (),
) -> Tuple[str, ...]:
    """Collect valid unbuilt identifier symbols that `node` must not call circularly."""
    node_name = str(getattr(node, "name", "") or "").strip()
    seen: Set[str] = set()
    out: List[str] = []
    candidates: List[str] = list(forbidden_ancestors or ()) + list(extra_forbidden_symbols or ())
    raw_sup = str(getattr(node, "super_node", "") or "").strip()
    if raw_sup:
        if raw_sup.startswith("@rcg/"):
            raw_sup = raw_sup.rsplit("/", 1)[-1].strip()
        candidates.append(raw_sup)
    for raw in candidates:
        sym = str(raw or "").strip()
        if not sym or sym == "root" or sym == node_name or sym in extra_known_globals:
            continue
        if not sym.isidentifier():
            continue
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    return tuple(out)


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

    # Identify co-node helpers already called transitively inside assembled_deps_code by other direct_sub_nodes.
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
    if returns_only_const or missing_workers:
        primary_nm = missing_workers[0] if missing_workers else required_workers[0][0]
        return (
            f"ConcreteLabAssertionFailure ({fn_name}): Composer {fn_name} MUST call verified sub_node "
            f"{primary_nm}(...) instead of inlining or returning a constant!"
        )
    return None


class PerNodeLabVerifier:
    """Bottom-up isolated node verifier and surgical M3A/M3B/Focal-3D repair loop."""

    def __init__(
        self,
        max_isolated_lines: int = MAX_ISOLATED_NODE_LINES,
        *,
        enable_mechanical_leaf_solver: bool = True,
        general_verifier: Optional[GeneralLabVerifier] = None,
        m3c_author: Optional[Any] = None,
    ) -> None:
        self.max_isolated_lines = min(MAX_ISOLATED_NODE_LINES, max(40, int(max_isolated_lines)))
        self.enable_mechanical_leaf_solver = bool(enable_mechanical_leaf_solver)
        self.general_verifier = general_verifier or GeneralLabVerifier()
        self.m3c_author = m3c_author

    def _run_mechanical_hole_via_probe(
        self,
        hole_spec: BranchHoleSpec,
        *,
        node_id: str,
        timeout_s: float,
        leaf_probe_runner: Optional[Callable[[str, str], Tuple[int, str, str]]],
        circuit: Any = None,
    ) -> Any:
        """Dispatch general 5-solver mechanical board synthesis locally or via `leaf_probe_runner`."""
        del circuit
        if leaf_probe_runner is None:
            return solve_leaf_or_branch_with_mechanical_board(
                hole_spec,
                circuit=None,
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
            "hole_id": hole_spec.hole_id,
            "super_node_id": hole_spec.super_node_id,
            "node_id": node_id,
            "fn_name": hole_spec.fn_name,
            "param_names": list(hole_spec.param_names),
            "signature": hole_spec.signature,
            "seed_report": format_structured_witness_report(hole_spec.fn_name, hole_spec.seed_witnesses),
            "pool_report": format_structured_witness_report(hole_spec.fn_name, hole_spec.abundant_pool),
            "one_hop_context": hole_spec.one_hop_context,
            "preamble_code": hole_spec.preamble_code,
            "board_predicates": list(hole_spec.board_predicates),
            "board_partial_terms": list(hole_spec.board_partial_terms),
            "extra_constants": list(hole_spec.extra_constants),
            "boundary_categories": int(hole_spec.boundary_categories),
            "timeout_s": float(timeout_s),
        }
        remote_script = f"""import json, os, sys
print("[TOWER_STEP 1/2] Starting 5-solver mechanical board synthesis", flush=True)
CFG = json.loads({json.dumps(json.dumps(cfg))})
for _p in (os.getcwd(), os.path.join(os.getcwd(), "Research"), CFG["repo_root"], CFG["research_dir"], CFG["deps_dir"], CFG["host_repo_root"], CFG["host_research_dir"], CFG["host_deps_dir"]):
    if _p and os.path.exists(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
from Research.pyramid_graph_model.leaf_solver_witness_bridge import (
    build_hole_spec_from_witnesses,
    parse_structured_witness_report,
    solve_leaf_or_branch_with_mechanical_board,
)
seeds = parse_structured_witness_report(CFG["seed_report"])
pool = parse_structured_witness_report(CFG["pool_report"])
hole_spec = build_hole_spec_from_witnesses(
    hole_id=CFG["hole_id"],
    super_node_id=CFG["super_node_id"],
    fn_name=CFG["fn_name"],
    param_names=CFG["param_names"],
    signature=CFG["signature"],
    witnesses=seeds,
    abundant_pool=pool,
    one_hop_context=CFG["one_hop_context"],
    preamble_code=CFG["preamble_code"],
    board_predicates=CFG["board_predicates"],
    board_partial_terms=CFG["board_partial_terms"],
    extra_constants=CFG["extra_constants"],
    boundary_categories=CFG["boundary_categories"],
)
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
        rc, out_s, err_s = leaf_probe_runner(remote_script, f"mech5-{hole_spec.fn_name}")
        combined = f"{out_s}\n{err_s}"
        parsed_dict: Dict[str, Any] = {"solved": False, "normalized_atomic_code": "", "certainty_annotated_code": ""}
        for ln in reversed(combined.splitlines()):
            if "MECH_5SOLVER_JSON:" in ln:
                try:
                    parsed_dict = json.loads(ln.split("MECH_5SOLVER_JSON:", 1)[1].strip())
                except Exception:
                    pass
                break
        parsed_dict.setdefault("solver_proven_solution", bool(parsed_dict.get("solved")))
        return SimpleNamespace(**parsed_dict)

    def _try_mechanical_5solver_leaf_or_hole(
        self,
        node: OntologyNodeSpec | PlanPlanNodeSpec,
        current_node_code: str,
        assembled_deps_code: str,
        node_checks_fn: Optional[Callable[..., Tuple[bool, str]]],
        bridge: Optional[TwoRCGBridge],
        failure_report: str,
        *,
        leaf_probe_runner: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
        task_spec: str = "",
    ) -> Dict[str, Any]:
        """Try zero-LLM 5-solver mechanical synthesis strictly from structured I/O witnesses."""
        del bridge, task_spec
        rep_str = str(failure_report or "")
        if "WITNESS_TABLE_JSON:" not in rep_str:
            return {"solved": False}
        parsed_w = parse_structured_witness_report(rep_str)
        if len(parsed_w) < 2:
            return {"solved": False}

        node_name = str(getattr(node, "name", "") or "") or str(parsed_w[0].fn_name or "")
        sig_str = str(getattr(node, "signature", "") or getattr(node, "contract_signature", "") or "")
        defined_globals = _extract_defined_names(assembled_deps_code)

        sig_params: List[str] = []
        try:
            parsed_cur = ast.parse(current_node_code)
            for stmt in parsed_cur.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == node_name:
                    sig_params = [a.arg for a in stmt.args.args]
                    break
        except SyntaxError:
            pass
        if not sig_params:
            sig_params = list(parsed_w[0].param_names)

        hole_spec = build_hole_spec_from_witnesses(
            hole_id=f"{node.node_id}::leaf",
            super_node_id=node.node_id,
            fn_name=node_name,
            param_names=sig_params,
            signature=sig_str or f"def {node_name}({', '.join(sig_params)}):",
            witnesses=parsed_w,
        )
        res = self._run_mechanical_hole_via_probe(
            hole_spec,
            node_id=node.node_id,
            timeout_s=75.0,
            leaf_probe_runner=leaf_probe_runner,
            circuit=None,
        )
        if res.solved and str(getattr(res, "normalized_atomic_code", "") or "").strip():
            try:
                mod = ast.parse(res.normalized_atomic_code)
                kept_chunks: List[str] = []
                for stmt in mod.body:
                    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        if stmt.name in defined_globals and stmt.name != node_name:
                            continue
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
        return {"solved": False}

    def _verify_single_round(
        self,
        node: OntologyNodeSpec | PlanPlanNodeSpec,
        node_code: str,
        assembled_deps_code: str,
        node_checks_fn: Optional[Callable[..., Tuple[bool, str]]],
        *,
        m4_lab_toolset: Any,
        bridge: Optional[TwoRCGBridge] = None,
        worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
        direct_sub_nodes: Sequence[Any] = (),
        round_idx: int = 0,
        enable_mechanical_leaf_solver: Optional[bool] = None,
        leaf_probe_runner: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
        logistics_bus: Any = None,
        emit_bus: bool = True,
        verified_shield: bool = False,
        alpha: float = 1.0,
        num_rungs: int = 7,
        task_spec: str = "",
        backend: Any = None,
        co_node_specs: Sequence[Any] = (),
        grounding_latent_ids: Sequence[str] = (),
        test_code_override: Optional[str] = None,
        test_source: str = "",
        m3c_author: Optional[Any] = None,
        section_latent_ids: Sequence[str] = (),
        spec_sections: Sequence[str] = (),
        tried_witness_shas: Optional[Set[str]] = None,
        forbidden_ancestors: Sequence[str] = (),
        allowed_self_methods: Sequence[str] = (),
        target_method_name: Optional[str] = None,
    ) -> LabVerdict:
        """Execute one pure-M4 verification pass with zero LLM calls and zero M3/RCG mutations."""
        del m3c_author, section_latent_ids, spec_sections
        node_id = str(getattr(node, "node_id", "") or "")
        node_name = str(getattr(node, "name", "") or "")
        if verified_shield:
            msg_note = f"Verified-node shield active; preserved prior passing code for {node_name}."
            proposal = _build_propose_global_update(
                node,
                certainty_u=1.0,
                verified=True,
                verdict_note=msg_note,
                logistics_bus=logistics_bus if emit_bus else None,
            )
            outbound = _build_and_emit_lab_message(
                receiver="delivery",
                msg_type="LAB_PASS",
                node_id=node_id,
                symbol_name=node_name,
                passed=True,
                certainty_u=1.0,
                evidence=msg_note,
                propose_global_updates=[proposal],
                logistics_bus=logistics_bus if emit_bus else None,
            )
            return LabVerdict(
                node_id=node_id,
                symbol_name=node_name,
                passed=True,
                report=msg_note,
                certainty_u=1.0,
                propose_global_updates=[proposal],
                outbound_message=outbound,
            )

        isolated_code = str(node_code or "").strip() + "\n"
        deps_src = str(assembled_deps_code or "").strip()
        if is_component_class_node(node) and deps_src and node_name in _extract_defined_names(deps_src):
            eval_code = _hoist_future_imports(deps_src + "\n")
        else:
            eval_code = _hoist_future_imports(
                f"{deps_src}\n\n{isolated_code}"
                if deps_src
                else isolated_code
            )
        extra_known_globals = _extract_defined_names(assembled_deps_code)
        eff_forbidden_ancestors = _compute_forbidden_ancestors(
            node,
            extra_known_globals,
            forbidden_ancestors=forbidden_ancestors,
        )
        eff_allowed_self, eff_target_method = _resolve_oop_self_scope(
            node,
            co_node_specs=co_node_specs or direct_sub_nodes,
            allowed_self_methods=allowed_self_methods,
            target_method_name=target_method_name,
        )
        effective_checks_fn = node_checks_fn
        if effective_checks_fn is None and (
            test_code_override is not None
            or worked_examples
            or is_exception_node(node)
            or is_component_class_node(node)
            or (backend is not None and str(task_spec or "").strip())
        ):
            effective_checks_fn = self.general_verifier.build_node_check_fn(
                node,
                task_spec=task_spec,
                backend=backend,
                co_node_specs=co_node_specs or direct_sub_nodes,
                worked_examples=worked_examples,
                grounding_latent_ids=grounding_latent_ids,
                run_probe_fn=leaf_probe_runner,
                test_code_override=test_code_override,
                test_source=test_source,
                forbidden_ancestors=eff_forbidden_ancestors,
                allowed_self_methods=eff_allowed_self,
                target_method_name=eff_target_method,
            )

        def _hook(_wrapped_code: str, _msgs: List[Any]) -> Tuple[bool, str]:
            try:
                ast.parse(isolated_code)
            except SyntaxError as exc:
                return False, f"SyntaxError: {exc} in {node_name}"
            unbound_errs = _collect_unbound_names(isolated_code, extra_known_globals)
            if unbound_errs:
                return False, f"NameError: unbound identifier(s) {', '.join(unbound_errs)} in {node_name}"
            oop_ok, oop_errs = run_oop_safety_gate(
                isolated_code,
                forbidden_ancestors=eff_forbidden_ancestors,
                check_duplicate_top_level=True,
                allowed_self_methods=eff_allowed_self,
                target_method_name=eff_target_method,
            )
            if not oop_ok:
                return False, f"OOPSafetyGateError in {node_name}: {'; '.join(oop_errs)}"
            deleg_err = _check_composer_ast_delegation(
                isolated_code, node, direct_sub_nodes, assembled_deps_code
            )
            if deleg_err is not None:
                return False, deleg_err
            return _invoke_node_checks(effective_checks_fn, eval_code, isolated_code)

        ok, enriched_report, details = m4_lab_toolset.evaluate_and_enrich(
            eval_code,
            base_tool_hook=_hook,
            required_symbols=[node_name],
            cycle_idx=round_idx + 1,
            target_symbols=[node_name],
            worked_examples_by_symbol=(
                {node_name: list(worked_examples)} if worked_examples else None
            ),
        )
        last_res = getattr(effective_checks_fn, "last_result", None) if effective_checks_fn is not None else None
        is_ncvm = (not ok) and bool(getattr(last_res, "is_non_crashing_value_mismatch", False))
        raw_conflicts = list(getattr(last_res, "conflict_reports", ()) or ()) if not ok else []
        conflict_dicts: List[Dict[str, Any]] = [
            c.to_dict() if hasattr(c, "to_dict") else dict(c) for c in raw_conflicts
        ]
        if (
            is_ncvm
            and str(test_source or "").strip() == "m3c"
            and not conflict_dicts
            and last_res is not None
        ):
            conflict_dicts = [
                c.to_dict()
                for c in build_conflict_reports(
                    node,
                    getattr(last_res, "failures", ()),
                    test_code=str(test_code_override or ""),
                    raw_trace=enriched_report,
                )
            ]

        callable_profiles: List[Dict[str, Any]] = []
        negative_constraints: List[Dict[str, Any]] = []
        for mrun in details.get("mechanical_runs") or []:
            for cp in mrun.get("callable_profiles") or []:
                if cp not in callable_profiles:
                    callable_profiles.append(cp)
            for nc in mrun.get("negative_constraints") or []:
                if nc not in negative_constraints:
                    negative_constraints.append(nc)

        parsed_report_witnesses: List[Any] = []
        if "WITNESS_TABLE_JSON:" in str(enriched_report or "") and not worked_examples:
            try:
                parsed_report_witnesses = parse_structured_witness_report(enriched_report)
            except Exception:
                parsed_report_witnesses = []
            if parsed_report_witnesses:
                w_profile = {
                    "symbol": node_name,
                    "origin": "witness_table",
                    "witness_count": len(parsed_report_witnesses),
                    "passed_count": sum(1 for w in parsed_report_witnesses if w.passed is True),
                    "witnesses": [w.to_witness_dict() for w in parsed_report_witnesses[:8]],
                }
                if w_profile not in callable_profiles:
                    callable_profiles.append(w_profile)
                rec_fn = getattr(m4_lab_toolset, "_record_board_artifacts_on_circuit", None)
                if callable(rec_fn):
                    try:
                        rec_fn(
                            node_name,
                            str(getattr(node, "signature", "") or getattr(node, "contract_signature", "") or ""),
                            {"callable_profiles": [w_profile]},
                        )
                    except Exception:
                        pass

        hdr = None
        if bridge is not None and getattr(bridge, "circuit", None) is not None:
            hdrs = getattr(bridge.circuit, "headers", None)
            if isinstance(hdrs, dict):
                hdr = hdrs.get(node_id) or hdrs.get(f"node::{node_name}")
        eff_alpha = float(getattr(bridge, "alpha", alpha)) if bridge is not None else float(alpha)
        eff_rungs = int(getattr(bridge, "num_rungs", num_rungs)) if bridge is not None else int(num_rungs)
        u_raw = float(getattr(hdr, "certainty", 0.92 if ok else 0.35))
        u_cont = float(stepping_certainty_continuum(u_raw, alpha=eff_alpha, num_rungs=eff_rungs))
        atoms = _make_belief_atoms(
            node_id,
            node_name,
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
                    a.certainty, alpha=eff_alpha, num_rungs=eff_rungs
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

        eff_enable_mech = (
            self.enable_mechanical_leaf_solver
            if enable_mechanical_leaf_solver is None
            else bool(enable_mechanical_leaf_solver)
        )
        should_try_mech = False
        if not ok and eff_enable_mech:
            if "WITNESS_TABLE_JSON:" in str(enriched_report or ""):
                w_lines = [ln for ln in str(enriched_report).splitlines() if "WITNESS_TABLE_JSON:" in ln]
                w_sha = hashlib.sha256("\n".join(w_lines).encode("utf-8")).hexdigest()
                if tried_witness_shas is None or w_sha not in tried_witness_shas:
                    if tried_witness_shas is not None:
                        tried_witness_shas.add(w_sha)
                    should_try_mech = True
            elif round_idx == 0:
                should_try_mech = True
        if should_try_mech:
            mech_res = self._try_mechanical_5solver_leaf_or_hole(
                node,
                isolated_code,
                assembled_deps_code,
                effective_checks_fn,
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
                        "symbol": node_name,
                        "origin": "mechanical_5solver_board",
                        "winning_solver": win_solver,
                        "pool_passed": pool_p,
                        "pool_total": pool_t,
                    }
                )
                mech_rep = str(mech_res.get("report") or enriched_report)
                proposal = _build_propose_global_update(
                    node,
                    certainty_u=1.0,
                    verified=True,
                    callable_profiles=callable_profiles,
                    negative_constraints=negative_constraints,
                    verdict_note=f"Solved mechanically via 5-solver board ({win_solver}, {pool_p}/{pool_t}, 0 M3 calls).",
                    solver_proven=True,
                    winning_solver=win_solver,
                    pool_passed=pool_p,
                    pool_total=pool_t,
                    logistics_bus=logistics_bus if emit_bus else None,
                )
                outbound = _build_and_emit_lab_message(
                    receiver="delivery",
                    msg_type="LAB_PASS",
                    node_id=node_id,
                    symbol_name=node_name,
                    passed=True,
                    certainty_u=1.0,
                    evidence=mech_rep,
                    propose_global_updates=[proposal],
                    logistics_bus=logistics_bus if emit_bus else None,
                )
                return LabVerdict(
                    node_id=node_id,
                    symbol_name=node_name,
                    passed=True,
                    report=mech_rep,
                    certainty_u=1.0,
                    callable_profiles=callable_profiles,
                    negative_constraints=negative_constraints,
                    belief_revision=last_belief_rev,
                    mechanical_solution_code=mech_code,
                    mechanical_solver_name=win_solver,
                    propose_global_updates=[proposal],
                    outbound_message=outbound,
                )

        if ok:
            cert = max(0.92, u_cont)
            proposal = _build_propose_global_update(
                node,
                certainty_u=cert,
                verified=True,
                callable_profiles=callable_profiles,
                negative_constraints=negative_constraints,
                verdict_note=f"Passed isolated verification at round {round_idx}.",
                logistics_bus=logistics_bus if emit_bus else None,
            )
            outbound = _build_and_emit_lab_message(
                receiver="delivery",
                msg_type="LAB_PASS",
                node_id=node_id,
                symbol_name=node_name,
                passed=True,
                certainty_u=cert,
                evidence=enriched_report,
                propose_global_updates=[proposal],
                logistics_bus=logistics_bus if emit_bus else None,
            )
            return LabVerdict(
                node_id=node_id,
                symbol_name=node_name,
                passed=True,
                report=enriched_report,
                certainty_u=cert,
                callable_profiles=callable_profiles,
                negative_constraints=negative_constraints,
                belief_revision=last_belief_rev,
                propose_global_updates=[proposal],
                outbound_message=outbound,
            )

        bounded_report = "\n".join(str(enriched_report or "").splitlines()[:60])
        ce_lines = [
            ln
            for ln in str(enriched_report or "").splitlines()
            if any(tok in ln for tok in ("expected_io(", "AssertionError", "Error", "PASS:", "FAIL", "Missing ", "Expected "))
        ][:8]
        ce_trace = "\n".join(ce_lines) or bounded_report[:300]
        concrete_lab_evidence = f"ConcreteLabAssertionFailure ({node_name}): {ce_trace}"
        cert = min(0.45, u_cont)
        fail_witnesses = [ce_trace]
        for pw in parsed_report_witnesses[:4]:
            if pw.passed is False:
                fail_witnesses.append(
                    f"expected_io({pw.fn_name}): inputs={pw.bound_inputs()} -> expected={pw.expected_exc or pw.expected!r}"
                )
        proposal = _build_propose_global_update(
            node,
            certainty_u=cert,
            verified=False,
            callable_profiles=callable_profiles,
            negative_constraints=negative_constraints,
            failure_witnesses=fail_witnesses,
            verdict_note=bounded_report[:200],
            logistics_bus=logistics_bus if emit_bus else None,
        )
        outbound = _build_and_emit_lab_message(
            receiver="builder",
            msg_type="LAB_FAIL",
            node_id=node_id,
            symbol_name=node_name,
            passed=False,
            certainty_u=cert,
            evidence=concrete_lab_evidence,
            propose_global_updates=[proposal],
            logistics_bus=logistics_bus if emit_bus else None,
        )
        return LabVerdict(
            node_id=node_id,
            symbol_name=node_name,
            passed=False,
            report=enriched_report,
            counterexample_trace=ce_trace,
            concrete_evidence=concrete_lab_evidence,
            certainty_u=cert,
            callable_profiles=callable_profiles,
            negative_constraints=negative_constraints,
            belief_revision=last_belief_rev,
            is_non_crashing_value_mismatch=is_ncvm,
            conflict_reports=conflict_dicts,
            m4_llm_calls=0,
            propose_global_updates=[proposal],
            outbound_message=outbound,
        )

    def verify_node(
        self,
        node: OntologyNodeSpec | PlanPlanNodeSpec,
        node_code: str,
        assembled_deps_code: str,
        node_checks_fn: Optional[Callable[..., Tuple[bool, str]]],
        *,
        m4_lab_toolset: Any,
        bridge: Optional[TwoRCGBridge] = None,
        worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
        direct_sub_nodes: Sequence[Any] = (),
        round_idx: int = 0,
        enable_mechanical_leaf_solver: Optional[bool] = None,
        leaf_probe_runner: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
        logistics_bus: Any = None,
        verified_shield: bool = False,
        alpha: float = 1.0,
        num_rungs: int = 7,
        task_spec: str = "",
        backend: Any = None,
        co_node_specs: Sequence[Any] = (),
        grounding_latent_ids: Sequence[str] = (),
        test_code_override: Optional[str] = None,
        test_source: str = "",
        m3c_author: Optional[Any] = None,
        section_latent_ids: Sequence[str] = (),
        spec_sections: Sequence[str] = (),
        forbidden_ancestors: Sequence[str] = (),
        allowed_self_methods: Sequence[str] = (),
        target_method_name: Optional[str] = None,
    ) -> LabVerdict:
        """Pure-M4 verification: runs AST/toolset/MaxSAT/5-solver checks with zero LLM calls."""
        return self._verify_single_round(
            node,
            node_code,
            assembled_deps_code,
            node_checks_fn,
            m4_lab_toolset=m4_lab_toolset,
            bridge=bridge,
            worked_examples=worked_examples,
            direct_sub_nodes=direct_sub_nodes,
            round_idx=round_idx,
            enable_mechanical_leaf_solver=enable_mechanical_leaf_solver,
            leaf_probe_runner=leaf_probe_runner,
            logistics_bus=logistics_bus,
            emit_bus=True,
            verified_shield=verified_shield,
            alpha=alpha,
            num_rungs=num_rungs,
            task_spec=task_spec,
            backend=backend,
            co_node_specs=co_node_specs,
            grounding_latent_ids=grounding_latent_ids,
            test_code_override=test_code_override,
            test_source=test_source,
            m3c_author=m3c_author,
            section_latent_ids=section_latent_ids,
            spec_sections=spec_sections,
            forbidden_ancestors=forbidden_ancestors,
            allowed_self_methods=allowed_self_methods,
            target_method_name=target_method_name,
        )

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
        logistics_bus: Any = None,
        prior_passed: bool = False,
        prior_certainty_u: float = 0.0,
        incoming_failure_report: str = "",
        co_node_specs: Sequence[Any] = (),
        test_code_override: Optional[str] = None,
        test_source: str = "",
        m3c_author: Optional[Any] = None,
        section_latent_ids: Sequence[str] = (),
        spec_sections: Sequence[str] = (),
        forbidden_ancestors: Sequence[str] = (),
        allowed_self_methods: Sequence[str] = (),
        target_method_name: Optional[str] = None,
    ) -> NodeVerificationOutcome:
        """Verify an isolated `20-40`-line node and repair via Round-1 M3A+M3B -> Focal-3D escalation."""
        if prior_passed and (
            float(prior_certainty_u) >= 0.99
            or (
                f"in {node.name}" not in str(incoming_failure_report or "")
                and f"{node.name}(" not in str(incoming_failure_report or "")
            )
        ):
            shielded_code = str(initial_code or "").strip() + "\n"
            shield_cert = max(0.92, float(prior_certainty_u))
            shield_note = "Verified-node shield active; preserved prior passing code."
            shield_proposal = _build_propose_global_update(
                node,
                certainty_u=shield_cert,
                verified=True,
                verdict_note=shield_note,
                logistics_bus=logistics_bus,
            )
            shield_msg = _build_and_emit_lab_message(
                receiver="delivery",
                msg_type="LAB_PASS",
                node_id=node.node_id,
                symbol_name=node.name,
                passed=True,
                certainty_u=shield_cert,
                evidence=shield_note,
                propose_global_updates=[shield_proposal],
                logistics_bus=logistics_bus,
            )
            return NodeVerificationOutcome(
                node_id=node.node_id,
                symbol_name=node.name,
                passed=True,
                code=shielded_code,
                repair_rounds_used=0,
                report=shield_note,
                certainty_u=shield_cert,
                propose_global_updates=[shield_proposal],
                outbound_messages=[shield_msg],
            )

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

        seen_shas: List[str] = [_code_sha(current_node_code)]
        callable_profiles: List[Dict[str, Any]] = []
        negative_constraints: List[Dict[str, Any]] = []
        diagnoses_list: List[Dict[str, Any]] = []
        propose_global_updates: List[Dict[str, Any]] = []
        outbound_messages: List[Dict[str, Any]] = []
        last_belief_rev: Dict[str, Any] = {}
        focal_3d_escalations = 0
        copy_inertia_strikes = 0
        resplit_requested = False
        repair_rounds_used = 0
        last_report = ""
        extra_known_globals = _extract_defined_names(assembled_deps_code)
        eff_forbidden_ancestors = _compute_forbidden_ancestors(
            node,
            extra_known_globals,
            forbidden_ancestors=forbidden_ancestors,
            extra_forbidden_symbols=extra_forbidden_symbols,
        )
        eff_enable_mech = (
            self.enable_mechanical_leaf_solver
            if enable_mechanical_leaf_solver is None
            else bool(enable_mechanical_leaf_solver)
        )
        local_extra_context_sections: List[str] = list(extra_context_sections)
        best_code = current_node_code
        best_progress: Optional[Tuple[int, int, int]] = None
        tried_witness_shas: Set[str] = set()
        eff_allowed_self, eff_target_method = _resolve_oop_self_scope(
            node,
            m3a_engine=m3a_engine,
            co_node_specs=co_node_specs or direct_sub_nodes,
            allowed_self_methods=allowed_self_methods,
            target_method_name=target_method_name,
        )
        eff_m3c = m3c_author if m3c_author is not None else self.m3c_author
        eff_test_code = test_code_override
        eff_test_source = str(test_source or "").strip()
        eff_node_checks_fn = node_checks_fn
        _node_meta = getattr(node, "metadata", None)
        _oop_role = str(_node_meta.get("oop_role") or "").strip().lower() if isinstance(_node_meta, dict) else ""
        _has_sig_or_spec = bool(
            str(
                getattr(node, "signature", "")
                or getattr(node, "contract_signature", "")
                or getattr(node, "summary", "")
                or getattr(node, "definition", "")
                or ""
            ).strip()
        )
        is_component_helper_method = (_oop_role == "method") and _has_sig_or_spec
        if (
            eff_node_checks_fn is None
            and eff_test_code is None
            and not worked_examples
            and not is_exception_node(node)
            and not is_component_class_node(node)
            and (not is_internal_helper_node(node) or is_component_helper_method)
            and eff_m3c is not None
            and backend is not None
            and str(task_spec or "").strip()
        ):
            m3c_kwargs: Dict[str, Any] = {
                "backend": backend,
                "bridge": bridge,
                "co_node_specs": co_node_specs or direct_sub_nodes,
                "worked_examples": worked_examples,
                "section_latent_ids": section_latent_ids,
                "spec_sections": spec_sections,
                "grounding_latent_ids": grounding_latent_ids,
                "forbidden_symbols": eff_forbidden_ancestors,
            }
            if is_component_helper_method:
                try:
                    _m3c_params = inspect.signature(eff_m3c.author_tests_for_node).parameters
                    if "allow_helper_synthesis" in _m3c_params or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in _m3c_params.values()
                    ):
                        m3c_kwargs["allow_helper_synthesis"] = True
                except (TypeError, ValueError):
                    pass
            m3c_art = eff_m3c.author_tests_for_node(
                task_spec,
                node,
                **m3c_kwargs,
            )
            if getattr(m3c_art, "test_code", ""):
                eff_test_code = m3c_art.test_code
                eff_test_source = "m3c"

        if eff_node_checks_fn is None and (
            eff_test_code is not None
            or worked_examples
            or is_exception_node(node)
            or is_component_class_node(node)
            or (backend is not None and str(task_spec or "").strip())
        ):
            eff_node_checks_fn = self.general_verifier.build_node_check_fn(
                node,
                task_spec=task_spec,
                backend=backend,
                co_node_specs=co_node_specs or direct_sub_nodes,
                worked_examples=worked_examples,
                grounding_latent_ids=grounding_latent_ids,
                run_probe_fn=leaf_probe_runner,
                test_code_override=eff_test_code,
                test_source=eff_test_source,
                forbidden_ancestors=eff_forbidden_ancestors,
                allowed_self_methods=eff_allowed_self,
                target_method_name=eff_target_method,
            )

        def _build_eval_code(isolated: str) -> str:
            raw_eval = (
                f"{assembled_deps_code.rstrip()}\n\n{isolated}"
                if str(assembled_deps_code or "").strip()
                else isolated
            )
            return _hoist_future_imports(raw_eval)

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
            cand_ok, cand_rep = _invoke_node_checks(eff_node_checks_fn, cand_eval, cand_isolated)
            cand_unbound = _collect_unbound_names(cand_isolated, extra_known_globals)
            cand_oop_ok, cand_oop_errs = run_oop_safety_gate(
                cand_isolated,
                forbidden_ancestors=eff_forbidden_ancestors,
                check_duplicate_top_level=True,
                allowed_self_methods=eff_allowed_self,
                target_method_name=eff_target_method,
            )
            if cand_unbound:
                cand_ok = False
                cand_rep = f"NameError: unbound identifier(s) {', '.join(cand_unbound)} in {node.name}"
            elif not cand_oop_ok:
                cand_ok = False
                cand_rep = f"OOPSafetyGateError in {node.name}: {'; '.join(cand_oop_errs)}"
            elif cand_deleg_err is not None:
                cand_ok = False
                cand_rep = cand_deleg_err
            cand_prog = _parse_check_progress(cand_ok, cand_rep, cand_isolated, node.name)
            if cand_ok or best_progress is None or cand_prog >= best_progress:
                return True, cand_prog
            return False, cand_prog

        eff_max_repair_rounds = 0 if is_component_class_node(node) else max(0, int(max_repair_rounds))
        last_is_ncvm = False
        last_conflicts: List[Dict[str, Any]] = []
        rewritten_candidates: List[str] = []
        repair_report_notes: List[str] = []

        def _collect_implicated_child_repairs() -> Dict[str, Dict[str, Any]]:
            cand_children: List[Any] = []
            seen_cids: Set[str] = {str(getattr(node, "node_id", "") or "")}
            for raw_c in list(direct_sub_nodes) + list(co_node_specs):
                cid = str(
                    raw_c.get("node_id") if isinstance(raw_c, dict) else getattr(raw_c, "node_id", "") or ""
                ).strip()
                if not cid or cid in seen_cids:
                    continue
                seen_cids.add(cid)
                cand_children.append(raw_c)
            if not cand_children:
                return {}
            own_eff_name = eff_target_method or str(getattr(node, "name", "") or "").strip()
            rep_joined = "\n".join(x for x in repair_report_notes if x)
            rew_joined = "\n\n".join(x for x in reversed(rewritten_candidates) if str(x or "").strip())
            raw_hits = _extract_implicated_child_methods(
                last_report,
                rep_joined,
                rew_joined,
                cand_children,
                own_eff_name,
            )
            if not raw_hits:
                return {}
            out_map: Dict[str, Dict[str, Any]] = {}
            for raw_c in cand_children:
                if isinstance(raw_c, dict):
                    cid = str(raw_c.get("node_id") or "").strip()
                    cname = str(raw_c.get("name") or "").strip()
                    cmeta = raw_c.get("metadata") if isinstance(raw_c.get("metadata"), dict) else {}
                    cowner = str(cmeta.get("oop_owner_class") or raw_c.get("owner_class") or "").strip()
                else:
                    cid = str(getattr(raw_c, "node_id", "") or "").strip()
                    cname = str(getattr(raw_c, "name", "") or "").strip()
                    cmeta = getattr(raw_c, "metadata", None)
                    if not isinstance(cmeta, dict):
                        cmeta = {}
                    cowner = str(cmeta.get("oop_owner_class") or getattr(raw_c, "owner_class", "") or "").strip()
                eff_m = str(cmeta.get("oop_method_name") or cname or "").strip()
                if not eff_m or eff_m not in raw_hits or not cid:
                    continue
                upd_code = raw_hits[eff_m]
                stored_in_deps = _extract_callable_ast_source(
                    assembled_deps_code,
                    eff_m,
                    owner_class=cowner,
                )
                if stored_in_deps is None and cid not in {
                    str(
                        d.get("node_id") if isinstance(d, dict) else getattr(d, "node_id", "") or ""
                    ).strip()
                    for d in direct_sub_nodes
                }:
                    continue
                if upd_code is not None and stored_in_deps is not None and not _asts_differ(upd_code, stored_in_deps):
                    upd_code = None
                    esc_m = re.escape(eff_m)
                    if not re.search(rf"\bself\.{esc_m}\b|\bin\s+{esc_m}\b", f"{last_report}\n{rep_joined}"):
                        continue
                reason = (
                    "rewritten_code_updated_child_method"
                    if upd_code is not None
                    else "traceback_or_repair_report_implicated_child_method"
                )
                out_map[cid] = {
                    "method_name": eff_m,
                    "updated_code": upd_code,
                    "reason": reason,
                }
            return out_map

        for round_idx in range(eff_max_repair_rounds + 1):
            if len(current_node_code.splitlines()) > self.max_isolated_lines:
                raise ValueError(
                    f"Node {node.name} exceeded isolated line budget ({self.max_isolated_lines})"
                )

            verdict = self._verify_single_round(
                node,
                current_node_code,
                assembled_deps_code,
                eff_node_checks_fn,
                m4_lab_toolset=m4_lab_toolset,
                bridge=bridge,
                worked_examples=worked_examples,
                direct_sub_nodes=direct_sub_nodes,
                round_idx=round_idx,
                enable_mechanical_leaf_solver=eff_enable_mech,
                leaf_probe_runner=leaf_probe_runner,
                logistics_bus=None,
                emit_bus=False,
                task_spec=task_spec,
                backend=backend,
                co_node_specs=co_node_specs,
                grounding_latent_ids=grounding_latent_ids,
                test_code_override=eff_test_code,
                test_source=eff_test_source,
                tried_witness_shas=tried_witness_shas,
                forbidden_ancestors=eff_forbidden_ancestors,
                allowed_self_methods=eff_allowed_self,
                target_method_name=eff_target_method,
            )
            last_report = verdict.report
            last_belief_rev = verdict.belief_revision
            last_is_ncvm = bool(getattr(verdict, "is_non_crashing_value_mismatch", False))
            last_conflicts = list(getattr(verdict, "conflict_reports", ()) or ())
            for cp in verdict.callable_profiles:
                if cp not in callable_profiles:
                    callable_profiles.append(cp)
            for nc in verdict.negative_constraints:
                if nc not in negative_constraints:
                    negative_constraints.append(nc)

            cur_prog = _parse_check_progress(
                verdict.passed, verdict.report, verdict.mechanical_solution_code or current_node_code, node.name
            )
            if best_progress is None or verdict.passed or cur_prog >= best_progress:
                best_code = verdict.mechanical_solution_code or current_node_code
                best_progress = cur_prog

            if verdict.passed:
                is_mech = bool(verdict.mechanical_solution_code)
                final_code = verdict.mechanical_solution_code or current_node_code
                final_repairs = 0 if is_mech else repair_rounds_used
                note = (
                    f"Solved mechanically via 5-solver board ({verdict.mechanical_solver_name}, 0 M3 calls)."
                    if is_mech
                    else f"Passed isolated verification in {repair_rounds_used} repairs."
                )
                proposal = _build_propose_global_update(
                    node,
                    certainty_u=verdict.certainty_u,
                    verified=True,
                    callable_profiles=callable_profiles,
                    negative_constraints=negative_constraints,
                    diagnoses=diagnoses_list,
                    verdict_note=note,
                    solver_proven=is_mech,
                    winning_solver=verdict.mechanical_solver_name,
                    logistics_bus=logistics_bus,
                )
                propose_global_updates.append(proposal)
                outbound_messages.append(
                    _build_and_emit_lab_message(
                        receiver="delivery",
                        msg_type="LAB_PASS",
                        node_id=node.node_id,
                        symbol_name=node.name,
                        passed=True,
                        certainty_u=verdict.certainty_u,
                        evidence=verdict.report,
                        propose_global_updates=[proposal],
                        logistics_bus=logistics_bus,
                    )
                )
                return NodeVerificationOutcome(
                    node_id=node.node_id,
                    symbol_name=node.name,
                    passed=True,
                    code=final_code,
                    repair_rounds_used=final_repairs,
                    focal_3d_escalations=focal_3d_escalations,
                    copy_inertia_strikes=copy_inertia_strikes,
                    resplit_requested=resplit_requested,
                    callable_profiles=callable_profiles,
                    negative_constraints=negative_constraints,
                    diagnoses=diagnoses_list,
                    belief_revision=last_belief_rev,
                    report=verdict.report,
                    certainty_u=verdict.certainty_u,
                    propose_global_updates=propose_global_updates,
                    outbound_messages=outbound_messages,
                    implicated_child_repairs=_collect_implicated_child_repairs(),
                )

            bounded_report = "\n".join(verdict.report.splitlines()[:60])
            ce_trace = verdict.counterexample_trace
            concrete_lab_evidence = verdict.concrete_evidence

            if round_idx >= eff_max_repair_rounds:
                final_note = bounded_report[:200]
                if last_is_ncvm and eff_test_source == "m3c":
                    final_note = f"CONFLICT_FLAGGED_M3B_VS_M3C: {final_note}"[:240]
                proposal = _build_propose_global_update(
                    node,
                    certainty_u=verdict.certainty_u,
                    verified=False,
                    callable_profiles=callable_profiles,
                    negative_constraints=negative_constraints,
                    diagnoses=diagnoses_list,
                    failure_witnesses=[ce_trace],
                    verdict_note=final_note,
                    logistics_bus=logistics_bus,
                )
                propose_global_updates.append(proposal)
                outbound_messages.append(
                    _build_and_emit_lab_message(
                        receiver="builder",
                        msg_type="LAB_FAIL",
                        node_id=node.node_id,
                        symbol_name=node.name,
                        passed=False,
                        certainty_u=verdict.certainty_u,
                        evidence=concrete_lab_evidence,
                        propose_global_updates=[proposal],
                        logistics_bus=logistics_bus,
                    )
                )
                break

            repair_rounds_used += 1
            diag: Optional[NodeFailureDiagnosis] = None
            if m3a_engine is not None:
                has_fn = getattr(m3a_engine, "has_node", None)
                if has_fn is None or has_fn(node.node_id):
                    bounded_src = "\n".join(current_node_code.splitlines()[:55])
                    try:
                        diag = m3a_engine.diagnose_node_failure_pyramid(
                            failing_node_id=node.node_id,
                            failure_report=bounded_report,
                            counterexample_trace=ce_trace,
                            round_idx=repair_rounds_used,
                            raw_source_dump=bounded_src,
                        )
                    except (KeyError, ValueError):
                        diag = None
                if diag is not None:
                    if diag.requires_structural_resplit:
                        resplit_requested = True
                    diagnoses_list.append(
                        {
                            "round_idx": diag.round_idx,
                            "root_cause": diag.root_cause,
                            "co_node_contract_alignment": diag.co_node_contract_alignment,
                            "negative_constraint_id": diag.negative_constraint_id,
                        }
                    )
                    negative_constraints.append(
                        {
                            "id": diag.negative_constraint_id,
                            "constraint": f"LabMismatch: {ce_trace}",
                            "certainty_u": 1.0,
                        }
                    )

            proposal = _build_propose_global_update(
                node,
                certainty_u=verdict.certainty_u,
                verified=False,
                callable_profiles=callable_profiles,
                negative_constraints=negative_constraints,
                diagnoses=diagnoses_list,
                failure_witnesses=[ce_trace],
                verdict_note=bounded_report[:200],
                logistics_bus=logistics_bus,
            )
            propose_global_updates.append(proposal)
            outbound_messages.append(
                _build_and_emit_lab_message(
                    receiver="builder",
                    msg_type="LAB_FAIL",
                    node_id=node.node_id,
                    symbol_name=node.name,
                    passed=False,
                    certainty_u=verdict.certainty_u,
                    evidence=concrete_lab_evidence,
                    propose_global_updates=[proposal],
                    logistics_bus=logistics_bus,
                )
            )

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
                if str(cand_code or "").strip():
                    rewritten_candidates.append(str(cand_code))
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
                if str(getattr(focal_res, "repaired_code", "") or "").strip():
                    rewritten_candidates.append(str(focal_res.repaired_code))
                if str(getattr(focal_res, "repair_report", "") or "").strip():
                    repair_report_notes.append(str(focal_res.repair_report))
                accepted_focal, cand_prog = _is_non_regressing_candidate(focal_res.repaired_code)
                if accepted_focal:
                    best_code = focal_res.repaired_code
                    if cand_prog is not None:
                        best_progress = cand_prog
                current_node_code = best_code
                seen_shas.append(_code_sha(current_node_code))

        conflict_reports = list(last_conflicts)
        if last_is_ncvm and eff_test_source == "m3c":
            if not conflict_reports:
                last_res = getattr(eff_node_checks_fn, "last_result", None) if eff_node_checks_fn is not None else None
                if last_res is not None and getattr(last_res, "failures", None):
                    conflict_reports = [
                        c.to_dict()
                        for c in build_conflict_reports(
                            node,
                            last_res.failures,
                            test_code=str(eff_test_code or ""),
                            raw_trace=last_report,
                        )
                    ]
                if not conflict_reports:
                    conflict_reports = [
                        ModuleConflictReport(
                            node_id=node.node_id,
                            node_name=node.name,
                            spec_summary=str(getattr(node, "summary", "") or getattr(node, "definition", "") or "")[:400],
                            m3b_actual=None,
                            m3c_expected=None,
                            m3c_test_excerpt=str(eff_test_code or "")[:400],
                            m4_raw_trace=str(last_report or "")[:800],
                        ).to_dict()
                    ]
            conflict_line = (
                f"CONFLICT_FLAGGED_M3B_VS_M3C: {len(conflict_reports)} non-crashing "
                f"M3B-vs-M3C mismatch(es) flagged for `{node.name}`."
            )
            last_report = f"{last_report}\n{conflict_line}" if last_report else conflict_line
            if propose_global_updates:
                prev_note = str(propose_global_updates[-1].get("verdict_note") or "")
                if "CONFLICT_FLAGGED_M3B_VS_M3C" not in prev_note:
                    propose_global_updates[-1]["verdict_note"] = f"CONFLICT_FLAGGED_M3B_VS_M3C: {prev_note}"[:240]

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
            is_non_crashing_value_mismatch=last_is_ncvm,
            conflict_reports=conflict_reports,
            m4_llm_calls=0,
            propose_global_updates=propose_global_updates,
            outbound_messages=outbound_messages,
            implicated_child_repairs=_collect_implicated_child_repairs(),
        )

    def verify_assembled_module(
        self,
        nodes: Sequence[Any],
        assembled_code: str,
        *,
        task_spec: str = "",
        backend: Any = None,
        bridge: Any = None,
        m4_lab_toolset: Any = None,
        worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
        grounding_latent_ids: Sequence[str] = (),
        leaf_probe_runner: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
        logistics_bus: Any = None,
        test_code_override: Optional[str] = None,
        test_source: str = "",
        m3c_author: Optional[Any] = None,
        section_latent_ids: Sequence[str] = (),
        spec_sections: Sequence[str] = (),
    ) -> LabVerdict:
        """Pure-M4 module-level verification (with optional M3C test authoring) and conflict flagging."""
        from types import SimpleNamespace

        eff_m3c = m3c_author if m3c_author is not None else self.m3c_author
        eff_test_code = test_code_override
        eff_test_source = str(test_source or "").strip()
        if (
            eff_test_code is None
            and not worked_examples
            and eff_m3c is not None
            and backend is not None
            and str(task_spec or "").strip()
        ):
            m3c_art = eff_m3c.author_tests_for_module(
                task_spec,
                nodes,
                backend=backend,
                bridge=bridge,
                worked_examples=worked_examples,
                section_latent_ids=section_latent_ids,
                spec_sections=spec_sections,
                grounding_latent_ids=grounding_latent_ids,
            )
            if getattr(m3c_art, "test_code", ""):
                eff_test_code = m3c_art.test_code
                eff_test_source = "m3c"

        beh: BehavioralVerificationResult = self.general_verifier.verify_module(
            nodes,
            assembled_code,
            task_spec=task_spec,
            backend=backend,
            worked_examples=worked_examples,
            grounding_latent_ids=grounding_latent_ids,
            run_probe_fn=leaf_probe_runner,
            test_code_override=eff_test_code,
            test_source=eff_test_source,
        )
        root_node = next(
            (
                n
                for n in nodes
                if str(getattr(n, "kind", "") or "").lower() == "package"
                or int(getattr(n, "level", 1) or 0) == 0
            ),
            None,
        )
        if root_node is None:
            root_node = SimpleNamespace(node_id="module::root", name="assembled_module")
        root_id = str(getattr(root_node, "node_id", "") or "module::root")
        root_name = str(getattr(root_node, "name", "") or "assembled_module")
        target_syms = [
            str(getattr(n, "name", "") or "").strip()
            for n in nodes
            if str(getattr(n, "name", "") or "").strip()
            and str(getattr(n, "kind", "") or "").lower() != "package"
        ]

        callable_profiles: List[Dict[str, Any]] = []
        negative_constraints: List[Dict[str, Any]] = []
        belief_rev: Dict[str, Any] = {}
        enriched_report = beh.report

        if beh.extracted_witnesses:
            callable_profiles.append(
                {
                    "symbol": root_name,
                    "origin": "general_lab_module",
                    "witness_count": len(beh.extracted_witnesses),
                    "passed_count": sum(1 for w in beh.extracted_witnesses if w.passed is True),
                }
            )

        if m4_lab_toolset is not None:
            ok_tool, enriched_report, details = m4_lab_toolset.evaluate_and_enrich(
                assembled_code,
                base_tool_hook=lambda _c, _m: (beh.passed, beh.report),
                required_symbols=target_syms or [root_name],
                cycle_idx=1,
                target_symbols=target_syms or [root_name],
            )
            del ok_tool
            for mrun in details.get("mechanical_runs") or []:
                for cp in mrun.get("callable_profiles") or []:
                    if cp not in callable_profiles:
                        callable_profiles.append(cp)
                for nc in mrun.get("negative_constraints") or []:
                    if nc not in negative_constraints:
                        negative_constraints.append(nc)

        cert = 0.96 if beh.passed else 0.30
        failure_witnesses = [
            f"FAIL {f.test_name} ({f.target_symbol}): {f.error_type}: {f.message}"
            for f in beh.failures[:6]
        ]
        ce_trace = "\n".join(failure_witnesses) or ("" if beh.passed else beh.report[:300])
        concrete_ev = (
            enriched_report
            if beh.passed
            else f"ConcreteLabAssertionFailure ({root_name}): {ce_trace}"
        )
        verdict_note = (
            f"Assembled module passed behavioral suite ({beh.passed_tests}/{beh.total_tests})."
            if beh.passed
            else f"Assembled module failed at {beh.stage_reached} ({beh.passed_tests}/{beh.total_tests})."
        )
        conflict_dicts: List[Dict[str, Any]] = [
            c.to_dict() if hasattr(c, "to_dict") else dict(c)
            for c in (getattr(beh, "conflict_reports", ()) or ())
        ]
        is_ncvm = bool(getattr(beh, "is_non_crashing_value_mismatch", False))
        if not beh.passed and is_ncvm and eff_test_source == "m3c":
            conflict_line = (
                f"CONFLICT_FLAGGED_M3B_VS_M3C: {len(conflict_dicts)} non-crashing "
                f"M3B-vs-M3C mismatch(es) flagged for `{root_name}`."
            )
            enriched_report = f"{enriched_report}\n{conflict_line}" if enriched_report else conflict_line
            verdict_note = f"CONFLICT_FLAGGED_M3B_VS_M3C: {verdict_note}"[:240]
        proposal = _build_propose_global_update(
            root_node,
            certainty_u=cert,
            verified=beh.passed,
            callable_profiles=callable_profiles,
            negative_constraints=negative_constraints,
            failure_witnesses=failure_witnesses,
            verdict_note=verdict_note,
            pool_passed=beh.passed_tests,
            pool_total=beh.total_tests,
            logistics_bus=logistics_bus,
        )
        outbound = _build_and_emit_lab_message(
            receiver="final_delivery" if beh.passed else "code_builder",
            msg_type="LAB_PASS" if beh.passed else "LAB_FAIL",
            node_id=root_id,
            symbol_name=root_name,
            passed=beh.passed,
            certainty_u=cert,
            evidence=concrete_ev,
            propose_global_updates=[proposal],
            logistics_bus=logistics_bus,
        )
        return LabVerdict(
            node_id=root_id,
            symbol_name=root_name,
            passed=beh.passed,
            report=enriched_report,
            counterexample_trace=ce_trace,
            concrete_evidence="" if beh.passed else concrete_ev,
            certainty_u=cert,
            callable_profiles=callable_profiles,
            negative_constraints=negative_constraints,
            belief_revision=belief_rev,
            is_non_crashing_value_mismatch=is_ncvm,
            conflict_reports=conflict_dicts,
            m4_llm_calls=0,
            propose_global_updates=[proposal],
            outbound_message=outbound,
        )
