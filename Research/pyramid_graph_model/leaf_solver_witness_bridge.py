"""Leaf-level Mechanical Solver & Structured Witness Bridge (v1.4).

Connects structured positive/exception witnesses (`LeafWitness`), AST lowering of
exception sentinels (`__RCG_RAISE__:ExcName:tag`) + atomic line normalization,
abundant disjoint boundary pools, and real 5-solver dispatch over
`SharedSolverBoard` + `CyclicCoordinator` (`m3_calls == 0`, zero LLM calls),
stamping verified sub-holes/leaves with 7-axis RCG 2 `1.00` certainty.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from Research.ported_solvers.shared_board.board import SharedSolverBoard
from Research.ported_solvers.shared_board.cyclic_coordinator import (
    DEFAULT_SOLVER_ORDER,
    CyclicCoordinator,
)
from Research.proto_graph_model.m4_lab_toolset import extract_worked_examples_from_tests
from Research.pyramid_graph_model.atomic_line_normalizer import (
    count_nested_calls_in_expressions,
    normalize_to_atomic_lines,
)
from Research.pyramid_graph_model.rcg_input_certainty import (
    MultiAxisInputCertainty,
    evaluate_multi_axis_input_certainty,
    format_certainty_annotated_statement,
)

try:
    from Research.proto_graph_model.active_rcg_circuit import ActiveRCGCircuit
except Exception:  # pragma: no cover
    ActiveRCGCircuit = Any  # type: ignore[assignment,misc]

EXCEPTION_SENTINEL_PREFIX = "__RCG_RAISE__:"
_WITNESS_JSON_MARKER = "WITNESS_TABLE_JSON:"


def encode_exception_sentinel(exc_type: str, exc_tag: str = "") -> str:
    """Encode an exception expectation as a deterministic board sentinel string."""
    et = str(exc_type or "").strip()
    tag = str(exc_tag or "").strip()
    if tag:
        return f"{EXCEPTION_SENTINEL_PREFIX}{et}:{tag}"
    return f"{EXCEPTION_SENTINEL_PREFIX}{et}"


def decode_exception_sentinel(val: Any) -> Optional[Tuple[str, str]]:
    """Decode `__RCG_RAISE__:ExcName[:tag]` into `(exc_type, exc_tag)`, else None."""
    if not isinstance(val, str) or not val.startswith(EXCEPTION_SENTINEL_PREFIX):
        return None
    rest = val[len(EXCEPTION_SENTINEL_PREFIX) :]
    if ":" in rest:
        exc_type, exc_tag = rest.split(":", 1)
        return exc_type.strip(), exc_tag.strip()
    return rest.strip(), ""


def _strict_values_equal(a: Any, b: Any, float_tol: float = 1e-6) -> bool:
    """Strict Python equality separating `bool` from `int` and handling floats."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, float) or isinstance(b, float):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
            return False
        if math.isnan(float(a)) and math.isnan(float(b)):
            return True
        if math.isinf(float(a)) or math.isinf(float(b)):
            return float(a) == float(b)
        return abs(float(a) - float(b)) <= float_tol
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_strict_values_equal(x, y, float_tol) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_strict_values_equal(a[k], b[k], float_tol) for k in a)
    return bool(a == b)


def _encode_typed_json(val: Any) -> Any:
    """Encode Python values into JSON while preserving strict `bool` vs `int` and `tuple` types."""
    if val is None or isinstance(val, str):
        return val
    if type(val) is bool:
        return {"__rcg_t__": "bool", "v": val}
    if type(val) is int:
        return {"__rcg_t__": "int", "v": val}
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return {"__rcg_t__": "float_str", "v": repr(val)}
        return {"__rcg_t__": "float", "v": val}
    if isinstance(val, tuple):
        return {"__rcg_t__": "tuple", "items": [_encode_typed_json(x) for x in val]}
    if isinstance(val, list):
        return [_encode_typed_json(x) for x in val]
    if isinstance(val, dict):
        return {
            "__rcg_t__": "dict",
            "entries": [[_encode_typed_json(k), _encode_typed_json(v)] for k, v in val.items()],
        }
    return {"__rcg_t__": "repr", "v": repr(val)}


def _decode_typed_json(raw: Any) -> Any:
    """Decode values produced by `_encode_typed_json` losslessly."""
    if raw is None or isinstance(raw, (bool, int, float, str)):
        return raw
    if isinstance(raw, list):
        return [_decode_typed_json(x) for x in raw]
    if isinstance(raw, dict):
        tag = raw.get("__rcg_t__")
        if tag == "bool":
            return bool(raw["v"])
        if tag == "int":
            return int(raw["v"])
        if tag == "float":
            return float(raw["v"])
        if tag == "float_str":
            return float(raw["v"])
        if tag == "tuple":
            return tuple(_decode_typed_json(x) for x in raw["items"])
        if tag == "dict":
            return {_decode_typed_json(k): _decode_typed_json(v) for k, v in raw["entries"]}
        if tag == "repr":
            return str(raw["v"])
        return {k: _decode_typed_json(v) for k, v in raw.items()}
    return raw


@dataclass
class LeafWitness:
    """Structured positive or exception I/O witness for a leaf/sub-hole callable."""

    fn_name: str
    param_names: Tuple[str, ...]
    args: Tuple[Any, ...]
    kwargs: Dict[str, Any] = field(default_factory=dict)
    expected: Any = None
    expected_exc: Optional[str] = None
    exc_tag: str = ""
    observed: Any = None
    observed_exc: Optional[str] = None
    passed: Optional[bool] = None
    origin: str = "spec_seed"

    def is_exception_witness(self) -> bool:
        return bool(self.expected_exc)

    def bound_inputs(self) -> Dict[str, Any]:
        bound: Dict[str, Any] = {}
        for name, val in zip(self.param_names, self.args):
            bound[str(name)] = val
        for k, v in self.kwargs.items():
            bound[str(k)] = v
        return bound

    def to_witness_dict(self) -> Dict[str, Any]:
        if self.expected_exc:
            return {
                "fn_name": self.fn_name,
                "args": list(self.args),
                "kwargs": dict(self.kwargs),
                "inputs": self.bound_inputs(),
                "expected_exc": self.expected_exc,
                "exc_tag": self.exc_tag,
                "observed_exc": self.observed_exc,
                "passed": self.passed,
                "origin": self.origin,
            }
        return {
            "fn_name": self.fn_name,
            "args": list(self.args),
            "kwargs": dict(self.kwargs),
            "inputs": self.bound_inputs(),
            "expected": self.expected,
            "observed": self.observed,
            "passed": self.passed,
            "origin": self.origin,
        }

    def to_shared_board_row(self) -> Dict[str, Any]:
        out_val = (
            encode_exception_sentinel(self.expected_exc, self.exc_tag)
            if self.expected_exc
            else self.expected
        )
        return {
            "inputs": self.bound_inputs(),
            "output": out_val,
            "origin": self.origin,
        }

    def to_abundant_verifier_row(self) -> Dict[str, Any]:
        out_val = (
            {"__type__": "exception", "exc_type": self.expected_exc, "exc_tag": self.exc_tag}
            if self.expected_exc
            else self.expected
        )
        return {
            "inputs": self.bound_inputs(),
            "output": out_val,
            "origin": self.origin,
        }


def probe_callable_against_witnesses(
    fn: Optional[Callable[..., Any]],
    witnesses: Sequence[LeafWitness],
) -> List[LeafWitness]:
    """Execute `fn` on each witness, populating observed values and pass flags."""
    out: List[LeafWitness] = []
    for w in witnesses:
        wc = copy.copy(w)
        if fn is None:
            wc.observed = None
            wc.observed_exc = None
            wc.passed = None
            out.append(wc)
            continue
        try:
            got = fn(*wc.args, **wc.kwargs)
            wc.observed = got
            wc.observed_exc = None
            if wc.expected_exc:
                wc.passed = False
            else:
                wc.passed = _strict_values_equal(got, wc.expected)
        except Exception as exc:
            wc.observed = None
            wc.observed_exc = type(exc).__name__
            if wc.expected_exc:
                cls_ok = type(exc).__name__ == wc.expected_exc
                if cls_ok and wc.exc_tag and str(exc):
                    wc.passed = wc.exc_tag in str(exc)
                else:
                    wc.passed = cls_ok
            else:
                wc.passed = False
        out.append(wc)
    return out


def _canon_witness_for_json(w: LeafWitness) -> Dict[str, Any]:
    return {
        "fn_name": w.fn_name,
        "param_names": list(w.param_names),
        "args": [_encode_typed_json(a) for a in w.args],
        "kwargs": {str(k): _encode_typed_json(v) for k, v in w.kwargs.items()},
        "expected": _encode_typed_json(w.expected),
        "expected_exc": w.expected_exc,
        "exc_tag": w.exc_tag,
        "observed": _encode_typed_json(w.observed),
        "observed_exc": w.observed_exc,
        "passed": w.passed,
        "origin": w.origin,
    }


def _witness_from_canon_json(d: Dict[str, Any]) -> LeafWitness:
    return LeafWitness(
        fn_name=str(d["fn_name"]),
        param_names=tuple(str(p) for p in d.get("param_names") or ()),
        args=tuple(_decode_typed_json(a) for a in d.get("args") or ()),
        kwargs={str(k): _decode_typed_json(v) for k, v in (d.get("kwargs") or {}).items()},
        expected=_decode_typed_json(d.get("expected")),
        expected_exc=d.get("expected_exc"),
        exc_tag=str(d.get("exc_tag") or ""),
        observed=_decode_typed_json(d.get("observed")),
        observed_exc=d.get("observed_exc"),
        passed=d.get("passed"),
        origin=str(d.get("origin") or "parsed"),
    )


def _is_literal_expr_text(txt: str) -> bool:
    try:
        ast.literal_eval(txt)
        return True
    except Exception:
        return False


def format_structured_witness_report(fn_name: str, witnesses: Sequence[LeafWitness]) -> str:
    """Emit structured `expected_io(...)`, Python `assert` witnesses, and lossless JSON table."""
    lines: List[str] = [f"# Structured Witness Report for {fn_name}"]
    canon_rows: List[Dict[str, Any]] = []
    for w in witnesses:
        row = w.to_shared_board_row()
        exp_val = row["output"]
        lines.append(f"# expected_io({fn_name}): inputs={repr(row['inputs'])} -> expected={repr(exp_val)}")
        arg_parts = [repr(a) for a in w.args] + [f"{k}={repr(v)}" for k, v in w.kwargs.items()]
        call_txt = f"{fn_name}({', '.join(arg_parts)})"
        if not w.expected_exc and _is_literal_expr_text(repr(w.expected)) and all(
            _is_literal_expr_text(repr(a)) for a in w.args
        ):
            if type(w.expected) is bool:
                lines.append(f"assert {call_txt} is {repr(w.expected)}")
            else:
                lines.append(f"assert {call_txt} == {repr(w.expected)}")
        else:
            lines.append(f"# exception_witness: {call_txt} == {repr(exp_val)}")
        canon_rows.append(_canon_witness_for_json(w))
    lines.append(f"# {_WITNESS_JSON_MARKER}{json.dumps(canon_rows, sort_keys=True)}")
    return "\n".join(lines)


_EXPECTED_IO_RE = re.compile(
    r"expected_io\(([A-Za-z_][A-Za-z0-9_]*)\):\s*inputs=(\{.*?\})\s*->\s*expected=(.+)"
)


def parse_structured_witness_report(report_text: str) -> List[LeafWitness]:
    """Losslessly parse `WITNESS_TABLE_JSON:` (or fallback `expected_io(...)` lines)."""
    text = str(report_text or "")
    for line in text.splitlines():
        if _WITNESS_JSON_MARKER in line:
            _, payload = line.split(_WITNESS_JSON_MARKER, 1)
            rows = json.loads(payload.strip())
            return [_witness_from_canon_json(r) for r in rows]

    parsed: List[LeafWitness] = []
    for line in text.splitlines():
        m = _EXPECTED_IO_RE.search(line)
        if not m:
            continue
        fn_nm = m.group(1)
        inputs_dict = ast.literal_eval(m.group(2))
        exp_val = ast.literal_eval(m.group(3).strip())
        sentinel = decode_exception_sentinel(exp_val)
        pnames = tuple(inputs_dict.keys())
        args = tuple(inputs_dict[k] for k in pnames)
        if sentinel is not None:
            parsed.append(
                LeafWitness(
                    fn_name=fn_nm,
                    param_names=pnames,
                    args=args,
                    expected_exc=sentinel[0],
                    exc_tag=sentinel[1],
                    origin="parsed_expected_io",
                )
            )
        else:
            parsed.append(
                LeafWitness(
                    fn_name=fn_nm,
                    param_names=pnames,
                    args=args,
                    expected=exp_val,
                    origin="parsed_expected_io",
                )
            )
    return parsed


def _expand_return_expr_to_stmts(expr: ast.expr, allowed_set: Set[str]) -> List[ast.stmt]:
    if isinstance(expr, ast.IfExp):
        body_stmts = _expand_return_expr_to_stmts(expr.body, allowed_set)
        else_stmts = _expand_return_expr_to_stmts(expr.orelse, allowed_set)
        return [ast.If(test=expr.test, body=body_stmts, orelse=else_stmts)]
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        decoded = decode_exception_sentinel(expr.value)
        if decoded is not None:
            exc_type, exc_tag = decoded
            if not exc_type.isidentifier():
                raise ValueError(f"Invalid exception sentinel type: {exc_type}")
            if allowed_set and exc_type not in allowed_set:
                raise ValueError(f"Disallowed exception sentinel type: {exc_type}")
            args: List[ast.expr] = [ast.Constant(value=exc_tag)] if exc_tag else []
            return [
                ast.Raise(
                    exc=ast.Call(func=ast.Name(id=exc_type, ctx=ast.Load()), args=args, keywords=[]),
                    cause=None,
                )
            ]
    return [ast.Return(value=expr)]


def _rewrite_stmt_list(stmts: List[ast.stmt], allowed_set: Set[str]) -> List[ast.stmt]:
    out: List[ast.stmt] = []
    for stmt in stmts:
        if isinstance(stmt, ast.Return) and stmt.value is not None:
            out.extend(_expand_return_expr_to_stmts(stmt.value, allowed_set))
        elif isinstance(stmt, ast.If):
            stmt.body = _rewrite_stmt_list(stmt.body, allowed_set)
            stmt.orelse = _rewrite_stmt_list(stmt.orelse, allowed_set)
            out.append(stmt)
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            stmt.body = _rewrite_stmt_list(stmt.body, allowed_set)
            stmt.orelse = _rewrite_stmt_list(stmt.orelse, allowed_set)
            out.append(stmt)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            stmt.body = _rewrite_stmt_list(stmt.body, allowed_set)
            out.append(stmt)
        elif isinstance(stmt, ast.Try):
            stmt.body = _rewrite_stmt_list(stmt.body, allowed_set)
            stmt.orelse = _rewrite_stmt_list(stmt.orelse, allowed_set)
            stmt.finalbody = _rewrite_stmt_list(stmt.finalbody, allowed_set)
            for h in stmt.handlers:
                h.body = _rewrite_stmt_list(h.body, allowed_set)
            out.append(stmt)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stmt.body = _rewrite_stmt_list(stmt.body, allowed_set)
            out.append(stmt)
        else:
            out.append(stmt)
    return out


def lower_exception_sentinels_to_raises(
    code_str: str,
    allowed_exceptions: Sequence[str] = (),
) -> str:
    """Lower sentinel `return '__RCG_RAISE__:Exc:tag'` (including `IfExp` branches) into `raise`."""
    tree = ast.parse(code_str)
    allowed_set = {str(x) for x in allowed_exceptions if x}
    tree.body = _rewrite_stmt_list(tree.body, allowed_set)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def verify_code_on_witness_pool(
    code_str: str,
    fn_name: str,
    pool: Sequence[LeafWitness],
    extra_namespace: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compile and verify `code_str` against every positive and exception `LeafWitness`."""
    ns: Dict[str, Any] = dict(extra_namespace or {})
    exec(compile(ast.parse(code_str), "<witness_pool_verify>", "exec"), ns)
    fn = ns.get(fn_name)
    if not callable(fn):
        raise ValueError(f"Synthesized code did not define callable {fn_name!r}")

    passed = 0
    total = len(pool)
    counterexamples: List[LeafWitness] = []

    for w in pool:
        inputs = w.bound_inputs()
        ok = False
        obs: Any = None
        obs_exc: Optional[str] = None
        try:
            got = fn(**inputs)
            obs = got
            if not w.expected_exc:
                ok = _strict_values_equal(got, w.expected)
        except Exception as exc:
            obs_exc = type(exc).__name__
            if w.expected_exc:
                cls_ok = obs_exc == w.expected_exc
                if cls_ok and w.exc_tag and str(exc):
                    ok = w.exc_tag in str(exc)
                else:
                    ok = cls_ok
        if ok:
            passed += 1
        else:
            cex = copy.copy(w)
            cex.observed = obs
            cex.observed_exc = obs_exc
            cex.passed = False
            counterexamples.append(cex)

    return {
        "passed": passed,
        "total": total,
        "all_passed": passed == total and total > 0,
        "counterexamples": counterexamples,
    }


@dataclass
class BranchHoleSpec:
    """Self-contained mechanical solver specification for a leaf or sliced sub-hole."""

    hole_id: str
    super_node_id: str
    fn_name: str
    param_names: Tuple[str, ...]
    signature: str
    seed_witnesses: List[LeafWitness]
    abundant_pool: List[LeafWitness]
    one_hop_context: str = ""
    preamble_code: str = ""
    board_predicates: List[str] = field(default_factory=list)
    board_partial_terms: List[str] = field(default_factory=list)
    extra_constants: List[Any] = field(default_factory=list)
    boundary_categories: int = 5


def build_hole_spec_from_witnesses(
    hole_id: str,
    super_node_id: str,
    fn_name: str,
    param_names: Sequence[str],
    signature: str,
    witnesses: Sequence[LeafWitness],
    *,
    abundant_pool: Optional[Sequence[LeafWitness]] = None,
    one_hop_context: str = "",
    preamble_code: str = "",
    board_predicates: Sequence[str] = (),
    board_partial_terms: Sequence[str] = (),
    extra_constants: Sequence[Any] = (),
    boundary_categories: int = 3,
) -> BranchHoleSpec:
    """Construct a general `BranchHoleSpec` strictly from caller-supplied `LeafWitness` rows."""
    pnames = tuple(str(p) for p in param_names)
    seeds = list(witnesses)
    pool = list(abundant_pool) if abundant_pool is not None else list(witnesses)
    sig = str(signature or "").strip() or f"def {fn_name}({', '.join(pnames)}):"
    return BranchHoleSpec(
        hole_id=str(hole_id),
        super_node_id=str(super_node_id),
        fn_name=str(fn_name),
        param_names=pnames,
        signature=sig,
        seed_witnesses=seeds,
        abundant_pool=pool,
        one_hop_context=str(one_hop_context or ""),
        preamble_code=str(preamble_code or ""),
        board_predicates=list(board_predicates),
        board_partial_terms=list(board_partial_terms),
        extra_constants=list(extra_constants),
        boundary_categories=int(boundary_categories),
    )


@dataclass
class MechanicalLeafSolveResult:
    """Complete verification, solver provenance, and 7-axis certainty record."""

    solved: bool
    fn_name: str
    winning_solver: str
    raw_solver_code: str
    normalized_atomic_code: str
    nested_call_count: int
    m3_calls: int
    seed_passed: int
    seed_total: int
    pool_passed: int
    pool_total: int
    cegis_rounds: int
    elapsed_s: float
    certainty: MultiAxisInputCertainty
    certainty_annotated_code: str
    structured_witness_report: str
    handoff_events_count: int
    tree_trimming_history: List[Dict[str, Any]]


def _build_preamble_namespace(preamble_code: str) -> Dict[str, Any]:
    ns: Dict[str, Any] = {}
    if preamble_code and preamble_code.strip():
        exec(compile(ast.parse(preamble_code), "<hole_preamble>", "exec"), ns)
    return ns


def solve_leaf_or_branch_with_mechanical_board(
    hole_spec: BranchHoleSpec,
    *,
    circuit: Optional[ActiveRCGCircuit] = None,
    node_id: str = "",
    solver_order: Optional[Sequence[str]] = None,
    max_cegis_rounds: int = 4,
    timeout_s: float = 30.0,
) -> MechanicalLeafSolveResult:
    """Synthesize a leaf or sliced sub-hole solely via `SharedSolverBoard` + `CyclicCoordinator` (`m3_calls == 0`)."""
    t0 = time.monotonic()
    extra_ns = _build_preamble_namespace(hole_spec.preamble_code)

    board = SharedSolverBoard(
        fn_name=hole_spec.fn_name,
        param_names=list(hole_spec.param_names),
        signature=hole_spec.signature,
        one_hop_context=hole_spec.one_hop_context,
        extra_namespace=extra_ns,
    )
    board.add_examples(
        [w.to_shared_board_row() for w in hole_spec.seed_witnesses],
        origin="spec_seed",
        cycle=0,
        solver="witness_bridge",
    )
    for pred_expr in hole_spec.board_predicates:
        board.export_predicate(pred_expr, "leaf_witness_bridge", 0)
    for term_expr in hole_spec.board_partial_terms:
        board.export_partial_term(term_expr, "leaf_witness_bridge", 0, require_nonempty_cover=False)

    order = tuple(solver_order) if solver_order else DEFAULT_SOLVER_ORDER
    board_pool_rows = [w.to_shared_board_row() for w in hole_spec.abundant_pool]

    raw_solver_code = ""
    normalized_code = ""
    nested_calls = -1
    winning_solver = ""
    seed_passed = 0
    seed_total = len(hole_spec.seed_witnesses)
    pool_passed = 0
    pool_total = len(hole_spec.abundant_pool)
    solved = False
    cegis_rounds = 0
    tree_history: List[Dict[str, Any]] = []

    for cegis_round in range(1, max(1, int(max_cegis_rounds)) + 1):
        rem = timeout_s - (time.monotonic() - t0)
        if rem <= 0.5:
            break
        cegis_rounds = cegis_round
        coord = CyclicCoordinator(
            solver_order=order,
            max_cycles=2,
            total_timeout_s=max(2.0, rem),
            per_step_timeout_s=min(24.0, max(1.5, rem * 0.55)),
        )
        coord_res = coord.run(board, abundant_pool=board_pool_rows)
        tree_history.extend(list(coord_res.get("tree_trimming_history") or []))
        candidate_raw = str(coord_res.get("final_code") or "").strip()
        if not candidate_raw:
            continue

        raw_solver_code = candidate_raw
        winning_solver = str(coord_res.get("winning_solver") or "")

        combined_src = (
            f"{hole_spec.preamble_code.strip()}\n\n{candidate_raw}"
            if hole_spec.preamble_code.strip()
            else candidate_raw
        )
        lowered_src = lower_exception_sentinels_to_raises(combined_src)
        normalized_code = normalize_to_atomic_lines(lowered_src)
        nested_calls = count_nested_calls_in_expressions(normalized_code)

        seed_chk = verify_code_on_witness_pool(normalized_code, hole_spec.fn_name, hole_spec.seed_witnesses)
        pool_chk = verify_code_on_witness_pool(normalized_code, hole_spec.fn_name, hole_spec.abundant_pool)
        seed_passed = int(seed_chk["passed"])
        pool_passed = int(pool_chk["passed"])

        if seed_chk["all_passed"] and pool_chk["all_passed"] and nested_calls == 0:
            solved = True
            break

        cex_rows = [c.to_shared_board_row() for c in (pool_chk["counterexamples"][:4] or seed_chk["counterexamples"][:4])]
        if not cex_rows:
            break
        board.add_examples(cex_rows, origin="cegis_cex", cycle=cegis_round, solver="witness_bridge")
        board.refresh_partial_masks()

    target_node_id = node_id or hole_spec.hole_id
    certainty = evaluate_multi_axis_input_certainty(
        "solver_proven_solution" if solved else "lab_counterexample",
        source_node_id=target_node_id,
        focal_node_id=node_id or hole_spec.super_node_id,
        circuit=circuit,
        passed_checks=pool_passed,
        total_checks=pool_total,
        verified_rung0=solved,
        solver_refuted=not solved,
        is_solver_proven=solved,
        statement_text=normalized_code or raw_solver_code,
        pool_size=pool_total,
        boundary_categories_covered=hole_spec.boundary_categories if solved else 1,
        is_exhaustive_proof=solved,
    )
    certainty_annotated = format_certainty_annotated_statement(
        normalized_code or raw_solver_code,
        certainty,
    )
    report_str = format_structured_witness_report(hole_spec.fn_name, hole_spec.seed_witnesses)

    if circuit is not None and node_id and hasattr(circuit, "headers") and node_id in circuit.headers:
        hdr = circuit.headers[node_id]
        if hasattr(hdr, "metadata") and isinstance(hdr.metadata, dict):
            hdr.metadata["solver_proven_solution"] = solved
            hdr.metadata["winning_solver"] = winning_solver
            hdr.metadata["pool_passed"] = pool_passed
            hdr.metadata["pool_total"] = pool_total
            if solved and hasattr(hdr, "verified_body"):
                hdr.verified_body = normalized_code

    return MechanicalLeafSolveResult(
        solved=solved,
        fn_name=hole_spec.fn_name,
        winning_solver=winning_solver,
        raw_solver_code=raw_solver_code,
        normalized_atomic_code=normalized_code,
        nested_call_count=nested_calls,
        m3_calls=0,
        seed_passed=seed_passed,
        seed_total=seed_total,
        pool_passed=pool_passed,
        pool_total=pool_total,
        cegis_rounds=cegis_rounds,
        elapsed_s=round(time.monotonic() - t0, 4),
        certainty=certainty,
        certainty_annotated_code=certainty_annotated,
        structured_witness_report=report_str,
        handoff_events_count=len(board.handoff_ledger),
        tree_trimming_history=tree_history,
    )


__all__ = [
    "BranchHoleSpec",
    "EXCEPTION_SENTINEL_PREFIX",
    "LeafWitness",
    "MechanicalLeafSolveResult",
    "build_hole_spec_from_witnesses",
    "decode_exception_sentinel",
    "encode_exception_sentinel",
    "format_structured_witness_report",
    "lower_exception_sentinels_to_raises",
    "parse_structured_witness_report",
    "probe_callable_against_witnesses",
    "solve_leaf_or_branch_with_mechanical_board",
    "verify_code_on_witness_pool",
]
