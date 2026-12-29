"""RCG Line-Node & Debug-Fact Relational Graph for Focal-Line 3D Debugging.

Builds a fine-grained line-level relational graph over atomic-line Python code,
registering line nodes in ``ActiveRCGCircuit`` (when available) and detecting
structural data-flow, guard reachability, dead-code branch shadowing, and
uncalled required ``sub_node`` delegations deterministically.
"""

from __future__ import annotations

import ast
import builtins
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_LINE_TB_RE = re.compile(r"\bline\s+(\d+)\b", re.IGNORECASE)
_EXC_NAME_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))\b")


@dataclass
class LineNodeInfo:
    """Metadata for a single executable atomic line inside a PlanPlan node."""

    lineno: int
    node_id: str
    source: str
    stmt_kind: str
    defined_vars: List[str] = field(default_factory=list)
    used_vars: List[str] = field(default_factory=list)
    called_funcs: List[str] = field(default_factory=list)
    enclosing_guard_lineno: Optional[int] = None
    is_terminal_exit: bool = False


@dataclass
class LineRelationEdge:
    """Directed relational edge between line nodes or co-nodes."""

    src_id: str
    dst_id: str
    src_lineno: Optional[int]
    dst_lineno: Optional[int]
    relation: str
    certainty: float = 1.0
    reason: str = ""


@dataclass
class RCGLineRelationalGraph:
    """Complete line-level RCG relational graph and deterministic fault convergence."""

    node_id: str
    fn_name: str
    atomic_code: str
    line_nodes: Dict[int, LineNodeInfo] = field(default_factory=dict)
    edges: List[LineRelationEdge] = field(default_factory=list)
    shadow_conflicts: List[Dict[str, Any]] = field(default_factory=list)
    missing_sub_nodes: List[Dict[str, Any]] = field(default_factory=list)
    trace_hits: Dict[int, int] = field(default_factory=dict)
    convergent_culprit_lines: List[int] = field(default_factory=list)
    relational_findings: List[str] = field(default_factory=list)

    def line_context_summary(self, lineno: int) -> str:
        """Summarize local incoming/outgoing RCG relations incident on *lineno*."""
        parts: List[str] = []
        info = self.line_nodes.get(int(lineno))
        if info is not None and info.enclosing_guard_lineno is not None:
            g_ln = info.enclosing_guard_lineno
            g_src = self.line_nodes.get(g_ln).source.strip() if g_ln in self.line_nodes else ""
            parts.append(f"guarded_by=L{g_ln} (`{g_src}`)")
        for edge in self.edges:
            if edge.dst_lineno == lineno and edge.relation in (
                "data_flow_to",
                "guards_reachability_of",
                "shadows_reachability_of",
                "fault_converges_on",
            ):
                src_lbl = f"L{edge.src_lineno}" if edge.src_lineno is not None else edge.src_id
                parts.append(f"in:{edge.relation}<-{src_lbl} ({edge.reason})" if edge.reason else f"in:{edge.relation}<-{src_lbl}")
            elif edge.src_lineno == lineno and edge.relation in (
                "shadows_reachability_of",
                "missing_delegation_to",
                "guards_reachability_of",
                "fault_converges_on",
            ):
                dst_lbl = f"L{edge.dst_lineno}" if edge.dst_lineno is not None else edge.dst_id
                parts.append(f"out:{edge.relation}->{dst_lbl} ({edge.reason})" if edge.reason else f"out:{edge.relation}->{dst_lbl}")
        return "; ".join(parts[:6])

    def to_connector_registry(self, commit_epoch: str = "") -> Any:
        """Build a default RCGConnectorRegistry and ingest this line relational graph."""
        try:
            from Research.pyramid_graph_model.rcg_connectors import RCGConnectorRegistry
        except ImportError:  # pragma: no cover - local fallback
            from rcg_connectors import RCGConnectorRegistry  # type: ignore[import-not-found]
        registry = RCGConnectorRegistry.with_default_archetypes()
        registry.ingest_line_relational_graph(self, commit_epoch=commit_epoch)
        return registry


def _line_node_id(node_id: str, lineno: int) -> str:
    return f"@rcg/line/{node_id}/L{lineno}"


def _extract_names_in_expr(expr: ast.AST) -> Tuple[List[str], List[str]]:
    """Return ``(used_vars, called_funcs)`` found in *expr*."""
    used: List[str] = []
    called: List[str] = []
    builtin_names = set(dir(builtins))
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                if sub.func.id not in called:
                    called.append(sub.func.id)
            elif isinstance(sub.func, ast.Attribute):
                if sub.func.attr not in called:
                    called.append(sub.func.attr)
        elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            if sub.id not in builtin_names and sub.id not in used:
                used.append(sub.id)
    return used, called


def _extract_assigned_names(target: ast.AST) -> List[str]:
    names: List[str] = []
    for sub in ast.walk(target):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            if sub.id not in names:
                names.append(sub.id)
    return names


def _classify_stmt(stmt: ast.stmt) -> str:
    if isinstance(stmt, ast.If):
        return "if_guard"
    if isinstance(stmt, ast.While):
        return "while_loop"
    if isinstance(stmt, (ast.For, ast.AsyncFor)):
        return "for_loop"
    if isinstance(stmt, ast.Raise):
        return "raise"
    if isinstance(stmt, ast.Return):
        return "return"
    if isinstance(stmt, ast.Break):
        return "break"
    if isinstance(stmt, ast.Continue):
        return "continue"
    if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        return "assign"
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        return "expr_call"
    return "other"


def _suite_always_exits(stmts: Sequence[ast.stmt]) -> bool:
    """Return True if every control-flow path through *stmts* terminates via return/raise/continue/break."""
    for st in stmts:
        if isinstance(st, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
            return True
        if isinstance(st, ast.If) and st.orelse:
            if _suite_always_exits(st.body) and _suite_always_exits(st.orelse):
                return True
    return False


def _extract_char_guard_domain(test: ast.expr) -> Optional[Tuple[str, Set[str]]]:
    """Extract ``(var_name, char_set)`` from ``var in '<chars>'`` or ``var == '<ch>'``."""
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        left, op, right = test.left, test.ops[0], test.comparators[0]
        if isinstance(left, ast.Name) and isinstance(right, ast.Constant) and isinstance(right.value, str):
            if isinstance(op, ast.In) and right.value:
                return left.id, set(right.value)
            if isinstance(op, ast.Eq) and len(right.value) == 1:
                return left.id, {right.value}
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
        merged_var: Optional[str] = None
        merged_chars: Set[str] = set()
        for v in test.values:
            sub = _extract_char_guard_domain(v)
            if sub is None:
                return None
            if merged_var is None:
                merged_var = sub[0]
            elif merged_var != sub[0]:
                return None
            merged_chars.update(sub[1])
        if merged_var is not None and merged_chars:
            return merged_var, merged_chars
    return None


def _collect_suite_exits_and_clauses(
    stmts: Sequence[ast.stmt],
    cond_chain_defs: Dict[str, List[int]],
) -> Tuple[List[int], List[int]]:
    """Collect terminal exit line numbers and feeding ``_cond_k`` clause line numbers inside *stmts*."""
    exit_lines: List[int] = []
    clause_lines: List[int] = []
    for sub in stmts:
        for inner in ast.walk(sub):
            if isinstance(inner, (ast.Raise, ast.Return, ast.Continue, ast.Break)):
                if inner.lineno not in exit_lines:
                    exit_lines.append(inner.lineno)
            elif isinstance(inner, ast.If) and isinstance(inner.test, ast.Name):
                for cln in cond_chain_defs.get(inner.test.id, []):
                    if cln not in clause_lines:
                        clause_lines.append(cln)
    return sorted(exit_lines), sorted(clause_lines)


def _find_target_function_node(tree: ast.Module, fn_name: str) -> Optional[ast.AST]:
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == fn_name:
            return node
    return tree


def _circuit_connect_safe(
    circuit: Any,
    src_id: str,
    dst_id: str,
    edge_type: str,
    weight: float,
    metadata: Dict[str, Any],
) -> None:
    if circuit is None:
        return
    if src_id not in circuit.headers or dst_id not in circuit.headers:
        return
    circuit.add_edge(src_id, dst_id, edge_type=edge_type, weight=weight, metadata=metadata)


def _trace_counterexample_in_process(
    code_to_run: str,
    call_expr: str,
    target_linenos: Set[int],
    line_offset: int,
) -> Dict[int, int]:
    """Safely execute *call_expr* with ``sys.settrace`` to count line hits inside *target_linenos*."""
    hits: Dict[int, int] = {}
    ns: Dict[str, Any] = {}
    compiled_mod = compile(code_to_run, "<rcg_line_probe>", "exec")
    exec(compiled_mod, ns, ns)

    def _tracer(frame: Any, event: str, _arg: Any) -> Any:
        if event == "line" and frame.f_code.co_filename == "<rcg_line_probe>":
            rel_ln = frame.f_lineno - line_offset
            if rel_ln in target_linenos:
                hits[rel_ln] = hits.get(rel_ln, 0) + 1
        return _tracer

    prev = sys.gettrace()
    sys.settrace(_tracer)
    try:
        eval(call_expr, ns, ns)
    except Exception:
        pass
    finally:
        sys.settrace(prev)
    return hits


def build_rcg_line_relational_graph(
    node_id: str,
    fn_name: str,
    atomic_code: str,
    bridge: Optional[Any],
    required_sub_nodes: Sequence[str] = (),
    failure_report: str = "",
    counterexample_call: Optional[str] = None,
    deps_code: str = "",
    run_probe_fn: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
    *,
    connector_registry: Optional[Any] = None,
    commit_epoch: str = "",
) -> RCGLineRelationalGraph:
    """Build line-level RCG graph, detect structural conflicts, and converge on culprit lines."""
    graph = RCGLineRelationalGraph(node_id=node_id, fn_name=fn_name, atomic_code=atomic_code)
    text = str(atomic_code or "")
    if not text.strip():
        return graph
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return graph

    lines = text.splitlines()
    circuit = getattr(bridge, "circuit", None) if bridge is not None else None
    fn_ast = _find_target_function_node(tree, fn_name)
    root_stmts = list(getattr(fn_ast, "body", tree.body))

    # 1. Register line nodes and track variable defs/uses + guard dominance.
    last_def: Dict[str, List[int]] = {}
    cond_chain_defs: Dict[str, List[int]] = {}
    all_called_funcs: Set[str] = set()
    guard_to_clauses: Dict[int, List[int]] = {}

    if isinstance(fn_ast, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for a in list(fn_ast.args.posonlyargs) + list(fn_ast.args.args) + list(fn_ast.args.kwonlyargs):
            last_def[a.arg] = [fn_ast.lineno]
        if fn_ast.args.vararg is not None:
            last_def[fn_ast.args.vararg.arg] = [fn_ast.lineno]
        if fn_ast.args.kwarg is not None:
            last_def[fn_ast.args.kwarg.arg] = [fn_ast.lineno]

    def _add_edge(
        src_ln: Optional[int],
        dst_ln: Optional[int],
        src_id: str,
        dst_id: str,
        relation: str,
        circuit_edge_type: str,
        certainty: float = 1.0,
        reason: str = "",
    ) -> None:
        graph.edges.append(
            LineRelationEdge(
                src_id=src_id,
                dst_id=dst_id,
                src_lineno=src_ln,
                dst_lineno=dst_ln,
                relation=relation,
                certainty=certainty,
                reason=reason,
            )
        )
        _circuit_connect_safe(
            circuit,
            src_id,
            dst_id,
            circuit_edge_type,
            weight=certainty,
            metadata={"relation": relation, "certainty": certainty, "reason": reason},
        )

    def _walk_suite(stmts: Sequence[ast.stmt], enclosing_guard: Optional[int]) -> None:
        for idx, stmt in enumerate(stmts):
            if idx == 0 and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            ln = int(stmt.lineno)
            src_line = lines[ln - 1] if 1 <= ln <= len(lines) else ""
            kind = _classify_stmt(stmt)
            def_vars: List[str] = []
            used_vars: List[str] = []
            called_funcs: List[str] = []

            if isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    def_vars.extend(_extract_assigned_names(tgt))
                used_vars, called_funcs = _extract_names_in_expr(stmt.value)
            elif isinstance(stmt, ast.AnnAssign):
                def_vars.extend(_extract_assigned_names(stmt.target))
                if stmt.value is not None:
                    used_vars, called_funcs = _extract_names_in_expr(stmt.value)
            elif isinstance(stmt, ast.AugAssign):
                def_vars.extend(_extract_assigned_names(stmt.target))
                u, c = _extract_names_in_expr(stmt.value)
                used_vars = list(dict.fromkeys(def_vars + u))
                called_funcs = c
            elif isinstance(stmt, ast.If):
                used_vars, called_funcs = _extract_names_in_expr(stmt.test)
            elif isinstance(stmt, ast.While):
                used_vars, called_funcs = _extract_names_in_expr(stmt.test)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                def_vars.extend(_extract_assigned_names(stmt.target))
                used_vars, called_funcs = _extract_names_in_expr(stmt.iter)
            elif isinstance(stmt, (ast.Return, ast.Raise, ast.Expr)):
                expr_val = stmt.value if hasattr(stmt, "value") else getattr(stmt, "exc", None)
                if expr_val is not None:
                    used_vars, called_funcs = _extract_names_in_expr(expr_val)

            all_called_funcs.update(called_funcs)
            ln_nid = _line_node_id(node_id, ln)
            info = LineNodeInfo(
                lineno=ln,
                node_id=ln_nid,
                source=src_line,
                stmt_kind=kind,
                defined_vars=def_vars,
                used_vars=used_vars,
                called_funcs=called_funcs,
                enclosing_guard_lineno=enclosing_guard,
                is_terminal_exit=isinstance(stmt, (ast.Raise, ast.Return, ast.Continue, ast.Break)),
            )
            graph.line_nodes[ln] = info

            if circuit is not None:
                circuit.register_node(
                    node_id=ln_nid,
                    designation="sub_node",
                    text_for_sig=f"{fn_name}:L{ln} {src_line.strip()}",
                    certainty=0.85,
                    metadata={"lineno": ln, "stmt_kind": kind, "enclosing_guard": enclosing_guard},
                )
                if node_id in circuit.headers:
                    _circuit_connect_safe(
                        circuit,
                        ln_nid,
                        node_id,
                        "sub_node_of",
                        weight=1.0,
                        metadata={"lineno": ln},
                    )

            # 2. Data-flow edges + _cond_k provenance.
            for uvar in used_vars:
                if uvar.startswith(("_cond_", "_wcond_")) and uvar in cond_chain_defs:
                    for cln in cond_chain_defs[uvar]:
                        if cln != ln:
                            _add_edge(
                                cln,
                                ln,
                                _line_node_id(node_id, cln),
                                ln_nid,
                                "data_flow_to",
                                "calls",
                                reason=f"clause {uvar}",
                            )
                else:
                    for dln in last_def.get(uvar, []):
                        if dln != ln and dln in graph.line_nodes:
                            _add_edge(
                                dln,
                                ln,
                                _line_node_id(node_id, dln),
                                ln_nid,
                                "data_flow_to",
                                "calls",
                                reason=f"var {uvar}",
                            )

            if enclosing_guard is not None and enclosing_guard in graph.line_nodes:
                _add_edge(
                    enclosing_guard,
                    ln,
                    _line_node_id(node_id, enclosing_guard),
                    ln_nid,
                    "guards_reachability_of",
                    "calls",
                    reason=f"enclosing guard L{enclosing_guard}",
                )
                for cln in guard_to_clauses.get(enclosing_guard, []):
                    if cln != ln:
                        _add_edge(
                            cln,
                            ln,
                            _line_node_id(node_id, cln),
                            ln_nid,
                            "guards_reachability_of",
                            "calls",
                            reason=f"cond clause L{cln} feeds guard L{enclosing_guard}",
                        )

            for dvar in def_vars:
                if dvar.startswith(("_cond_", "_wcond_")):
                    chain = cond_chain_defs.setdefault(dvar, [])
                    if ln not in chain:
                        chain.append(ln)
                last_def[dvar] = [ln]

            if isinstance(stmt, ast.If):
                if isinstance(stmt.test, ast.Name) and stmt.test.id in cond_chain_defs:
                    guard_to_clauses[ln] = list(cond_chain_defs[stmt.test.id])
                _walk_suite(stmt.body, ln)
                _walk_suite(stmt.orelse, ln)
            elif isinstance(stmt, (ast.While, ast.For, ast.AsyncFor)):
                _walk_suite(stmt.body, ln)
                _walk_suite(stmt.orelse, enclosing_guard)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                _walk_suite(stmt.body, enclosing_guard)
            elif isinstance(stmt, ast.Try):
                _walk_suite(stmt.body, enclosing_guard)
                for h in stmt.handlers:
                    _walk_suite(h.body, enclosing_guard)
                _walk_suite(stmt.orelse, enclosing_guard)
                _walk_suite(stmt.finalbody, enclosing_guard)

    _walk_suite(root_stmts, None)

    # 3. Branch-shadowing / dead-reachability detection across sequential if-statements.
    def _scan_shadow_conflicts(stmts: Sequence[ast.stmt]) -> None:
        prior_exiting_guards: List[Tuple[ast.If, str, Set[str], List[int], List[int]]] = []
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                dom = _extract_char_guard_domain(stmt.test)
                if dom is not None:
                    var_name, char_set = dom
                    for b1_stmt, b1_var, b1_chars, b1_exits, b1_clauses in prior_exiting_guards:
                        overlap = sorted(char_set & b1_chars)
                        if var_name == b1_var and overlap:
                            b1_ln = int(b1_stmt.lineno)
                            b2_ln = int(stmt.lineno)
                            b1_src = lines[b1_ln - 1].strip() if 1 <= b1_ln <= len(lines) else ""
                            b2_src = lines[b2_ln - 1].strip() if 1 <= b2_ln <= len(lines) else ""
                            raise_ln = b1_exits[-1] if b1_exits else b1_ln
                            overlap_str = "".join(overlap)
                            _add_edge(
                                b1_ln,
                                b2_ln,
                                _line_node_id(node_id, b1_ln),
                                _line_node_id(node_id, b2_ln),
                                "shadows_reachability_of",
                                "falsifies",
                                certainty=1.0,
                                reason=f"unconditional exit on {overlap_str!r} shadows L{b2_ln}",
                            )
                            finding = (
                                f"DEAD_CODE_SHADOW_CONFLICT (certainty=1.00): Branch at L{b1_ln} (`{b1_src}`) "
                                f"unconditionally exits/raises (via L{raise_ln}) for `{overlap_str}`, making "
                                f"downstream branch L{b2_ln} (`{b2_src}`) unreachable dead code; check condition "
                                f"clauses {b1_clauses} blocking valid 2-char/1-char operators."
                            )
                            graph.shadow_conflicts.append(
                                {
                                    "shadowing_lineno": b1_ln,
                                    "shadowed_lineno": b2_ln,
                                    "exit_lines": b1_exits,
                                    "clause_lines": b1_clauses,
                                    "overlap_chars": overlap,
                                    "certainty": 1.0,
                                }
                            )
                            graph.relational_findings.append(finding)
                    if _suite_always_exits(stmt.body):
                        b1_exits, b1_clauses = _collect_suite_exits_and_clauses(stmt.body, cond_chain_defs)
                        prior_exiting_guards.append((stmt, var_name, char_set, b1_exits, b1_clauses))
                _scan_shadow_conflicts(stmt.body)
                _scan_shadow_conflicts(stmt.orelse)
            elif isinstance(stmt, (ast.While, ast.For, ast.AsyncFor, ast.With, ast.AsyncWith)):
                _scan_shadow_conflicts(stmt.body)
                if hasattr(stmt, "orelse"):
                    _scan_shadow_conflicts(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                _scan_shadow_conflicts(stmt.body)
                for h in stmt.handlers:
                    _scan_shadow_conflicts(h.body)
                _scan_shadow_conflicts(stmt.orelse)
                _scan_shadow_conflicts(stmt.finalbody)

    _scan_shadow_conflicts(root_stmts)

    # 4. Missing required sub_node delegation detection.
    return_linenos = sorted(ln for ln, info in graph.line_nodes.items() if info.stmt_kind == "return")
    if not return_linenos and graph.line_nodes:
        return_linenos = [max(graph.line_nodes.keys())]

    for raw_sub in required_sub_nodes:
        sub_name = str(raw_sub or "").strip()
        if not sub_name or sub_name == fn_name:
            continue
        if sub_name not in all_called_funcs:
            co_nid = f"@rcg/co_node/{sub_name}"
            if circuit is not None:
                circuit.register_node(
                    node_id=co_nid,
                    designation="co_node",
                    text_for_sig=f"required sub_node {sub_name}",
                    certainty=0.95,
                    metadata={"required_by": node_id},
                )
            for rln in return_linenos:
                _add_edge(
                    rln,
                    None,
                    _line_node_id(node_id, rln),
                    co_nid,
                    "missing_delegation_to",
                    "falsifies",
                    certainty=1.0,
                    reason=f"never calls required sub_node {sub_name}",
                )
            finding = (
                f"UNCALLED_REQUIRED_SUBNODE (certainty=1.00): Function `{fn_name}` never calls required "
                f"sub_node `{sub_name}` — return line(s) {return_linenos} bypass `{sub_name}`."
            )
            graph.missing_sub_nodes.append(
                {"sub_node": sub_name, "return_linenos": return_linenos, "certainty": 1.0}
            )
            graph.relational_findings.append(finding)

    # 5. Execution trace / failure_report fault convergence.
    if counterexample_call:
        prefix = (str(deps_code or "").rstrip() + "\n\n") if str(deps_code or "").strip() else ""
        line_offset = len(prefix.splitlines()) if prefix else 0
        full_src = prefix + text
        if run_probe_fn is not None:
            rc, out_s, _ = run_probe_fn(full_src, counterexample_call)
            if rc == 0 and out_s:
                for tok in out_s.split(","):
                    if tok.strip().isdigit():
                        ln = int(tok.strip())
                        graph.trace_hits[ln] = graph.trace_hits.get(ln, 0) + 1
        else:
            graph.trace_hits = _trace_counterexample_in_process(
                full_src,
                counterexample_call,
                set(graph.line_nodes.keys()),
                line_offset,
            )

    culprit_set: Set[int] = set()
    high_conf_culprits: Set[int] = set()
    for sc in graph.shadow_conflicts:
        high_conf_culprits.add(int(sc["shadowing_lineno"]))
        high_conf_culprits.add(int(sc["shadowed_lineno"]))
        high_conf_culprits.update(int(x) for x in sc["exit_lines"])
        high_conf_culprits.update(int(x) for x in sc["clause_lines"])

    for ms in graph.missing_sub_nodes:
        high_conf_culprits.update(int(x) for x in ms["return_linenos"])

    report_text = str(failure_report or "")
    report_excs = set(_EXC_NAME_RE.findall(report_text))
    # Extract concrete quoted exception messages like `invalid_operator` so we don't seed unrelated raise lines (e.g. `empty_query`)
    report_exc_msgs = {
        m.group(1).strip()
        for m in re.finditer(r"(?:Error|Exception)\s*:\s*([A-Za-z0-9_:-]{3,64})", report_text)
        if m.group(1).strip()
    }
    for m in _LINE_TB_RE.finditer(report_text):
        ln = int(m.group(1))
        if ln in graph.line_nodes:
            high_conf_culprits.add(ln)

    culprit_set.update(high_conf_culprits)

    terminal_seeds: Set[int] = set()
    for ln, info in graph.line_nodes.items():
        if info.stmt_kind == "raise":
            if report_exc_msgs:
                if any(msg in info.source for msg in report_exc_msgs):
                    terminal_seeds.add(ln)
            elif not report_excs or any(ex in info.source for ex in report_excs):
                terminal_seeds.add(ln)
        if ln in graph.trace_hits and info.is_terminal_exit and info.stmt_kind in ("raise", "return"):
            terminal_seeds.add(ln)

    # Walk 1-2 hops backward from terminal seeds along guards/data_flow edges.
    frontier = set(terminal_seeds)
    for _ in range(2):
        next_frontier: Set[int] = set()
        for dst_ln in frontier:
            culprit_set.add(dst_ln)
            for edge in graph.edges:
                if edge.dst_lineno == dst_ln and edge.src_lineno is not None and edge.relation in (
                    "guards_reachability_of",
                    "data_flow_to",
                    "shadows_reachability_of",
                ):
                    culprit_set.add(edge.src_lineno)
                    next_frontier.add(edge.src_lineno)
                    _add_edge(
                        edge.src_lineno,
                        dst_ln,
                        edge.src_id,
                        edge.dst_id,
                        "fault_converges_on",
                        "calls",
                        certainty=1.0,
                        reason=f"backward hop from terminal fault L{dst_ln}",
                    )
        frontier = next_frontier

    # Rank high-confidence structural conflicts (`DEAD_CODE_SHADOW_CONFLICT` / `UNCALLED_REQUIRED_SUBNODE` / traceback lines)
    # and matched terminal raises ahead of generic backward-hop lines so top-K focal slicing never starves the real conflict.
    valid_culprits = [ln for ln in culprit_set if ln in graph.line_nodes]
    graph.convergent_culprit_lines = sorted(
        valid_culprits,
        key=lambda ln: (
            0 if ln in high_conf_culprits else (1 if ln in terminal_seeds else 2),
            ln,
        ),
    )

    if circuit is not None and node_id in circuit.headers:
        circuit.headers[node_id].metadata["line_relations"] = {
            "line_count": len(graph.line_nodes),
            "shadow_conflicts": len(graph.shadow_conflicts),
            "missing_sub_nodes": [m["sub_node"] for m in graph.missing_sub_nodes],
            "convergent_culprit_lines": graph.convergent_culprit_lines,
        }

    if connector_registry is not None:
        connector_registry.ingest_line_relational_graph(graph, commit_epoch=commit_epoch)

    return graph


__all__ = [
    "LineNodeInfo",
    "LineRelationEdge",
    "RCGLineRelationalGraph",
    "build_rcg_line_relational_graph",
]
