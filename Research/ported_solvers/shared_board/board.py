"""Solver-neutral Shared Blackboard (`SharedSolverBoard`) for Mechanical Solver Coordination.

Stores the five common, solver-neutral artifacts exchanged across sequential solver cycles:
  1. `verified_examples` (Rung 0): deduplicated concrete I/O examples, pool counterexamples,
     and distinguishing witnesses read natively by every solver.
  2. `partial_terms` (Work in Progress): valid expressions / API chains / linear formulas
     discovered by any solver, tagged with their exact solved example bitmask and output vector.
  3. `negative_constraints` (Rung 1 KnowablyIsnt): semantic ruled-out rules (`callable_type_error`,
     `dead_end_collapse`, `unsat_no_straight_line`, `blocked_api_sequence`, `type_refinement_split`).
  4. `predicates` (Work in Progress): separating boolean conditions exported by EUSolver or
     regime detectors so straight-line solvers can solve individual branches in later cycles.
  5. `callable_profiles` (Shared Live Behavior Map): live input->output profiles of candidate
     callables computed once and reused by subsequent solvers without redundant probing.

Every export and import is appended to `handoff_ledger` for 100% auditable coordination proofs.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import hashlib
import io
import json
import math
import sys
import time
import warnings
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple


_BLOCKED_INTERACTIVE_CALLABLES: Set[str] = {
    "input",
    "breakpoint",
    "getchar",
    "pause",
    "prompt",
    "confirm",
    "launch",
    "echo_via_pager",
    "progressbar",
    "edit",
    "edit_file",
    "system",
    "popen",
    "Popen",
    "call",
    "check_call",
    "check_output",
    "open_new",
    "open_new_tab",
    "startfile",
    "getpass",
    "interact",
    "exit",
    "quit",
}


def _expr_uses_blocked_interactive(expr_python: str) -> bool:
    """Return True if an expression calls known interactive TTY/editor/subprocess functions."""
    try:
        tree = ast.parse(expr_python, mode="eval")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in _BLOCKED_INTERACTIVE_CALLABLES:
                return True
            if isinstance(fn, ast.Attribute) and fn.attr in _BLOCKED_INTERACTIVE_CALLABLES:
                return True
    return False


def _callable_is_blocked_interactive(callable_name: str, fn: Any) -> bool:
    leaf = str(callable_name or "").rsplit(".", 1)[-1]
    fn_name = getattr(fn, "__name__", "")
    return leaf in _BLOCKED_INTERACTIVE_CALLABLES or fn_name in _BLOCKED_INTERACTIVE_CALLABLES


@contextlib.contextmanager
def _quiet_nonblocking_stdio():
    """Prevent evaluated expressions or profiled callables from blocking on TTY stdin or spamming stdout/stderr."""
    old_in = sys.stdin
    sink_out = io.StringIO()
    sink_err = io.StringIO()
    try:
        sys.stdin = io.StringIO("")
        with warnings.catch_warnings(), contextlib.redirect_stdout(sink_out), contextlib.redirect_stderr(sink_err):
            warnings.simplefilter("ignore")
            yield
    finally:
        sys.stdin = old_in


def canon_json_val(v: Any) -> Any:
    """Deterministic JSON-serializable canonical representation of arbitrary Python values."""
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        if math.isnan(v):
            return {"__type__": "float_special", "val": "nan"}
        if math.isinf(v):
            return {"__type__": "float_special", "val": "inf" if v > 0 else "-inf"}
        return round(v, 9)
    if isinstance(v, bytes):
        return {"__type__": "bytes", "latin1": v.decode("latin1")}
    if isinstance(v, bytearray):
        return {"__type__": "bytearray", "latin1": bytes(v).decode("latin1")}
    if isinstance(v, tuple):
        return {"__type__": "tuple", "items": [canon_json_val(x) for x in v]}
    if isinstance(v, list):
        return [canon_json_val(x) for x in v]
    if isinstance(v, set):
        return {"__type__": "set", "items": sorted([canon_json_val(x) for x in v], key=lambda x: json.dumps(x, sort_keys=True))}
    if isinstance(v, frozenset):
        return {"__type__": "frozenset", "items": sorted([canon_json_val(x) for x in v], key=lambda x: json.dumps(x, sort_keys=True))}
    if isinstance(v, dict):
        if "__type__" in v:
            return v
        return {
            "__type__": "dict",
            "entries": sorted(
                [[canon_json_val(k), canon_json_val(val)] for k, val in v.items()],
                key=lambda kv: json.dumps(kv[0], sort_keys=True),
            ),
        }
    return {"__type__": "object_repr", "cls": type(v).__qualname__, "repr": repr(v)}


def _json_safe(v: Any) -> Any:
    """Convert arbitrary metadata values into plain JSON-safe primitives."""
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "Inf" if v > 0 else "-Inf"
        return v
    if isinstance(v, dict):
        return {str(k): _json_safe(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, (set, frozenset)):
        return [_json_safe(x) for x in sorted(v, key=lambda x: repr(x))]
    return repr(v)


def values_match(a: Any, b: Any, float_tol: float = 1e-6) -> bool:
    """Strict type-aware Python equality with float tolerance and NaN/Inf handling."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, float) or isinstance(b, float):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
            return False
        if type(a) is bool or type(b) is bool:
            return False
        if math.isnan(float(a)) and math.isnan(float(b)):
            return True
        if math.isinf(float(a)) or math.isinf(float(b)):
            return float(a) == float(b)
        return abs(float(a) - float(b)) <= float_tol
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(values_match(x, y, float_tol) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(values_match(a[k], b[k], float_tol) for k in a)
    return bool(a == b)


def runtime_type_name(v: Any) -> str:
    if v is None:
        return "NoneType"
    if type(v) is bool:
        return "bool"
    if type(v) is int:
        return "int"
    if type(v) is float:
        return "float"
    if type(v) is str:
        return "str"
    if type(v) is bytes:
        return "bytes"
    if type(v) is bytearray:
        return "bytearray"
    if type(v) is tuple:
        return "tuple"
    if type(v) is list:
        return "list"
    if type(v) is dict:
        return "dict"
    if type(v) is set:
        return "set"
    if type(v) is frozenset:
        return "frozenset"
    return f"obj:{type(v).__qualname__}"


def example_key(inputs: Dict[str, Any]) -> str:
    raw = json.dumps(canon_json_val(inputs), sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def extract_inline_expr_from_code(code: str, param_names: Sequence[str]) -> Optional[str]:
    """Deterministically inline straight-line SSA statements into a single Python expression.

    Converts e.g.:
        def foo(s):
            v1 = s.encode('utf-8')
            v2 = base64.b64encode(v1)
            return v2.decode('ascii')
    into:
        base64.b64encode(s.encode('utf-8')).decode('ascii')

    Returns None if the body contains loops, branches, or side-effecting statements.
    """
    if not code or not code.strip():
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    fn_def = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_def = node
    if fn_def is None or not fn_def.body:
        return None

    env_map: Dict[str, ast.AST] = {}

    class _Sub(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if isinstance(node.ctx, ast.Load) and node.id in env_map:
                return ast.copy_location(ast.parse(ast.unparse(env_map[node.id]), mode="eval").body, node)
            return node

    ret_expr: Optional[ast.AST] = None
    for stmt in fn_def.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue  # docstring
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            var_name = stmt.targets[0].id
            rhs = _Sub().visit(ast.parse(ast.unparse(stmt.value), mode="eval").body)
            env_map[var_name] = rhs
        elif isinstance(stmt, ast.Return) and stmt.value is not None:
            ret_expr = _Sub().visit(ast.parse(ast.unparse(stmt.value), mode="eval").body)
            break
        else:
            return None
    if ret_expr is None:
        return None
    expr_str = ast.unparse(ret_expr).strip()
    try:
        ast.parse(expr_str, mode="eval")
    except SyntaxError:
        return None
    return expr_str


@dataclasses.dataclass
class PartialTermRecord:
    term_id: str
    expr_python: str
    full_code: str
    source_solver: str
    cycle: int
    solved_mask: int
    solved_count: int
    total_examples: int
    output_vector: List[Any]
    ret_type: str
    pool_score: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class NegativeConstraintRecord:
    constraint_id: str
    kind: str  # callable_type_error | dead_end_collapse | unsat_no_straight_line | blocked_api_sequence | type_refinement_split
    source_solver: str
    cycle: int
    detail: str
    payload: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class PredicateRecord:
    pred_id: str
    expr_python: str
    source_solver: str
    cycle: int
    true_mask: int
    false_mask: int

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class CallableProfileRecord:
    callable_name: str
    arg_types: List[str]
    ret_type: str
    observed_outputs: List[Any]
    error_types: List[str]
    constant: bool
    profiled_by: str
    cycle: int

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class HandoffEvent:
    seq: int
    cycle: int
    solver: str
    direction: str  # export | import | solve
    kind: str
    summary: str
    artifact_ids: List[str] = dataclasses.field(default_factory=list)
    ts_offset_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class TreeTrimmingRecord:
    solver: str
    cycle: int
    initial_candidates: int
    pruned_by_board: int
    pruned_during_search: int
    surviving_frontier: int
    trim_rate_pct: float
    monotone_shrunk: Optional[bool]
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TreeTrimmingRecord":
        return cls(
            solver=str(data.get("solver") or ""),
            cycle=int(data.get("cycle") or 0),
            initial_candidates=int(data.get("initial_candidates") or 0),
            pruned_by_board=int(data.get("pruned_by_board") or 0),
            pruned_during_search=int(data.get("pruned_during_search") or 0),
            surviving_frontier=int(data.get("surviving_frontier") or 0),
            trim_rate_pct=float(data.get("trim_rate_pct") or 0.0),
            monotone_shrunk=(
                None if data.get("monotone_shrunk") is None else bool(data.get("monotone_shrunk"))
            ),
            notes=str(data.get("notes") or ""),
        )


class SharedSolverBoard:
    """Shared blackboard exchanged across all literal mechanical solvers across cycles."""

    def __init__(
        self,
        fn_name: str,
        param_names: Sequence[str],
        *,
        signature: str = "",
        one_hop_context: str = "",
        package: str = "",
        rel_file: str = "",
        tight_one_hop_symbols: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        extra_namespace: Optional[Dict[str, Any]] = None,
        extra_modules: Sequence[Any] = (),
        extra_classes: Sequence[type] = (),
    ) -> None:
        self.fn_name = fn_name
        self.param_names = list(param_names)
        self.signature = signature or f"def {fn_name}({', '.join(self.param_names)}):"
        self.one_hop_context = one_hop_context or ""
        self.package = package or ""
        self.rel_file = rel_file or ""
        self.tight_one_hop_symbols = dict(tight_one_hop_symbols or {})
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self.live_namespace: Dict[str, Any] = dict(extra_namespace or {})
        self.extra_modules = list(extra_modules)
        self.extra_classes = list(extra_classes)

        self.verified_examples: List[Dict[str, Any]] = []
        self._example_keys: Set[str] = set()

        self.partial_terms: Dict[str, PartialTermRecord] = {}
        self._expr_to_term_id: Dict[str, str] = {}

        self.negative_constraints: Dict[str, NegativeConstraintRecord] = {}
        self._neg_sig_to_id: Dict[str, str] = {}

        self.predicates: Dict[str, PredicateRecord] = {}
        self._pred_expr_to_id: Dict[str, str] = {}

        self.callable_profiles: Dict[str, CallableProfileRecord] = {}
        self.handoff_ledger: List[HandoffEvent] = []
        self.tree_trimming_history: List[TreeTrimmingRecord] = []

        self.best_candidate: Optional[Dict[str, Any]] = None
        self._t0 = time.monotonic()

    def record_tree_trimming(
        self,
        solver: str,
        cycle: int,
        *,
        initial_candidates: int,
        pruned_by_board: int,
        pruned_during_search: int,
        surviving_frontier: int,
        notes: str = "",
    ) -> TreeTrimmingRecord:
        pruned_by_board = max(0, int(pruned_by_board))
        pruned_during_search = max(0, int(pruned_during_search))
        surviving_frontier = max(0, int(surviving_frontier))
        initial_candidates = max(
            int(initial_candidates),
            pruned_by_board + pruned_during_search + surviving_frontier,
        )
        trim_rate_pct = round(
            100.0 * (pruned_by_board + pruned_during_search) / max(1, initial_candidates),
            2,
        )
        prev: Optional[TreeTrimmingRecord] = None
        for r in reversed(self.tree_trimming_history):
            if r.solver == solver:
                prev = r
                break
        if prev is not None:
            monotone_shrunk: Optional[bool] = bool(surviving_frontier < prev.surviving_frontier)
        else:
            monotone_shrunk = None
        rec = TreeTrimmingRecord(
            solver=solver,
            cycle=int(cycle),
            initial_candidates=initial_candidates,
            pruned_by_board=pruned_by_board,
            pruned_during_search=pruned_during_search,
            surviving_frontier=surviving_frontier,
            trim_rate_pct=trim_rate_pct,
            monotone_shrunk=monotone_shrunk,
            notes=str(notes or ""),
        )
        self.tree_trimming_history.append(rec)
        return rec

    # -- Ledger logging ----------------------------------------------------

    def log_handoff(
        self,
        cycle: int,
        solver: str,
        direction: str,
        kind: str,
        summary: str,
        artifact_ids: Optional[Sequence[str]] = None,
    ) -> HandoffEvent:
        ev = HandoffEvent(
            seq=len(self.handoff_ledger) + 1,
            cycle=cycle,
            solver=solver,
            direction=direction,
            kind=kind,
            summary=summary,
            artifact_ids=list(artifact_ids or []),
            ts_offset_s=round(time.monotonic() - self._t0, 4),
        )
        self.handoff_ledger.append(ev)
        return ev

    # -- Rung 0 verified examples -----------------------------------------

    def add_example(
        self,
        inputs: Dict[str, Any],
        output: Any,
        *,
        origin: str = "seed",
        cycle: int = 0,
        solver: str = "board",
    ) -> bool:
        k = example_key(inputs)
        if k in self._example_keys:
            return False
        self._example_keys.add(k)
        self.verified_examples.append({"inputs": dict(inputs), "output": output, "origin": origin})
        if origin != "seed":
            self.log_handoff(
                cycle,
                solver,
                "export",
                "verified_example",
                f"added {origin} example #{len(self.verified_examples)}",
                [f"ex_{len(self.verified_examples) - 1}"],
            )
            self.refresh_partial_masks()
        return True

    def add_examples(
        self,
        rows: Sequence[Dict[str, Any]],
        *,
        origin: str = "seed",
        cycle: int = 0,
        solver: str = "board",
    ) -> int:
        added = 0
        for r in rows:
            ins = dict(r.get("inputs") or {})
            out = r["output"] if "output" in r else r.get("expected")
            if self.add_example(ins, out, origin=origin, cycle=cycle, solver=solver):
                added += 1
        return added

    # -- Expression evaluation & PartialTerm export ------------------------

    def evaluate_expr(self, expr_python: str) -> Tuple[int, int, List[Any], str]:
        """Evaluate `expr_python` on all `verified_examples` using `live_namespace`."""
        n = len(self.verified_examples)
        if n == 0:
            return 0, 0, [], "any"
        if _expr_uses_blocked_interactive(expr_python):
            return 0, 0, [{"__exc__": "BlockedInteractiveCallable"}] * n, "error"
        try:
            code_obj = compile(expr_python, "<board_expr>", "eval")
        except SyntaxError:
            return 0, 0, [], "error"

        mask = 0
        solved = 0
        outs: List[Any] = []
        ret_types: Set[str] = set()
        with _quiet_nonblocking_stdio():
            for idx, ex in enumerate(self.verified_examples):
                env = dict(self.live_namespace)
                env.update(ex["inputs"])
                try:
                    val = eval(code_obj, env)
                    ret_types.add(runtime_type_name(val))
                    outs.append(canon_json_val(val))
                    if values_match(val, ex["output"]):
                        mask |= 1 << idx
                        solved += 1
                except Exception as exc:
                    outs.append({"__exc__": type(exc).__name__})
        rt = next(iter(ret_types)) if len(ret_types) == 1 else "any"
        return mask, solved, outs, rt

    def refresh_partial_masks(self) -> None:
        n = len(self.verified_examples)
        for rec in self.partial_terms.values():
            mask, solved, outs, rt = self.evaluate_expr(rec.expr_python)
            rec.solved_mask = mask
            rec.solved_count = solved
            rec.total_examples = n
            rec.output_vector = outs
            if rt != "error":
                rec.ret_type = rt
        for pred in self.predicates.values():
            tm, fm = self.evaluate_predicate(pred.expr_python)
            pred.true_mask = tm
            pred.false_mask = fm

    def export_partial_term(
        self,
        expr_python: str,
        source_solver: str,
        cycle: int,
        *,
        full_code: str = "",
        pool_score: Optional[float] = None,
        require_nonempty_cover: bool = True,
    ) -> Optional[PartialTermRecord]:
        expr_clean = expr_python.strip()
        if not expr_clean:
            return None
        try:
            ast.parse(expr_clean, mode="eval")
        except SyntaxError:
            return None

        mask, solved, outs, rt = self.evaluate_expr(expr_clean)
        if require_nonempty_cover and solved == 0:
            return None

        if expr_clean in self._expr_to_term_id:
            tid = self._expr_to_term_id[expr_clean]
            rec = self.partial_terms[tid]
            rec.solved_mask = mask
            rec.solved_count = solved
            rec.total_examples = len(self.verified_examples)
            rec.output_vector = outs
            if pool_score is not None:
                rec.pool_score = pool_score
            return rec

        tid = f"term_{len(self.partial_terms) + 1}_{source_solver}"
        rec = PartialTermRecord(
            term_id=tid,
            expr_python=expr_clean,
            full_code=full_code or f"{self.signature}\n    return {expr_clean}",
            source_solver=source_solver,
            cycle=cycle,
            solved_mask=mask,
            solved_count=solved,
            total_examples=len(self.verified_examples),
            output_vector=outs,
            ret_type=rt,
            pool_score=pool_score,
        )
        self.partial_terms[tid] = rec
        self._expr_to_term_id[expr_clean] = tid
        self.log_handoff(
            cycle,
            source_solver,
            "export",
            "partial_term",
            f"{expr_clean[:90]} (solves {solved}/{len(self.verified_examples)})",
            [tid],
        )
        return rec

    # -- Negative Constraints (Rung 1 KnowablyIsnt) ------------------------

    def export_negative_constraint(
        self,
        kind: str,
        source_solver: str,
        cycle: int,
        detail: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> NegativeConstraintRecord:
        pl = dict(payload or {})
        sig = f"{kind}::{json.dumps(pl, sort_keys=True, default=str)}"
        if sig in self._neg_sig_to_id:
            return self.negative_constraints[self._neg_sig_to_id[sig]]
        cid = f"neg_{len(self.negative_constraints) + 1}_{source_solver}"
        rec = NegativeConstraintRecord(
            constraint_id=cid,
            kind=kind,
            source_solver=source_solver,
            cycle=cycle,
            detail=detail,
            payload=pl,
        )
        self.negative_constraints[cid] = rec
        self._neg_sig_to_id[sig] = cid
        self.log_handoff(cycle, source_solver, "export", f"negative_constraint:{kind}", detail[:110], [cid])
        return rec

    def get_negative_constraints(
        self,
        kinds: Optional[Sequence[str]] = None,
        *,
        exclude_solver: Optional[str] = None,
    ) -> List[NegativeConstraintRecord]:
        out: List[NegativeConstraintRecord] = []
        kind_set = set(kinds) if kinds else None
        for rec in self.negative_constraints.values():
            if kind_set and rec.kind not in kind_set:
                continue
            if exclude_solver and rec.source_solver == exclude_solver:
                continue
            out.append(rec)
        return out

    # -- Separating Predicates ---------------------------------------------

    def evaluate_predicate(self, pred_expr: str) -> Tuple[int, int]:
        if _expr_uses_blocked_interactive(pred_expr):
            return 0, 0
        try:
            code_obj = compile(pred_expr, "<board_pred>", "eval")
        except SyntaxError:
            return 0, 0
        t_mask = 0
        f_mask = 0
        with _quiet_nonblocking_stdio():
            for idx, ex in enumerate(self.verified_examples):
                env = dict(self.live_namespace)
                env.update(ex["inputs"])
                try:
                    res = bool(eval(code_obj, env))
                    if res:
                        t_mask |= 1 << idx
                    else:
                        f_mask |= 1 << idx
                except Exception:
                    return 0, 0
        return t_mask, f_mask

    def export_predicate(self, expr_python: str, source_solver: str, cycle: int) -> Optional[PredicateRecord]:
        expr_clean = expr_python.strip()
        if not expr_clean:
            return None
        tm, fm = self.evaluate_predicate(expr_clean)
        if tm == 0 or fm == 0:
            return None  # non-splitting predicate
        if expr_clean in self._pred_expr_to_id:
            pid = self._pred_expr_to_id[expr_clean]
            rec = self.predicates[pid]
            rec.true_mask = tm
            rec.false_mask = fm
            return rec
        pid = f"pred_{len(self.predicates) + 1}_{source_solver}"
        rec = PredicateRecord(
            pred_id=pid,
            expr_python=expr_clean,
            source_solver=source_solver,
            cycle=cycle,
            true_mask=tm,
            false_mask=fm,
        )
        self.predicates[pid] = rec
        self._pred_expr_to_id[expr_clean] = pid
        self.log_handoff(
            cycle,
            source_solver,
            "export",
            "predicate",
            f"{expr_clean} (split {bin(tm).count('1')}/{bin(fm).count('1')})",
            [pid],
        )
        return rec

    # -- Shared Callable Behavior Profiles ---------------------------------

    def get_or_profile_callable(
        self,
        callable_name: str,
        fn: Callable[..., Any],
        arg_positions: Sequence[int],
        *,
        solver: str,
        cycle: int,
    ) -> Tuple[CallableProfileRecord, bool]:
        """Return `(profile, reused_from_board)`. Computes once and caches on the board."""
        key = f"{callable_name}@{tuple(arg_positions)}"
        if key in self.callable_profiles:
            return self.callable_profiles[key], True

        obs_outs: List[Any] = []
        err_types: Set[str] = set()
        ret_types: Set[str] = set()
        arg_types: List[str] = []
        if self.verified_examples:
            ex0 = self.verified_examples[0]["inputs"]
            arg_types = [runtime_type_name(ex0.get(self.param_names[p])) for p in arg_positions if p < len(self.param_names)]

        val_to_expected: Dict[str, Set[str]] = {}
        ok_keys: List[str] = []
        if _callable_is_blocked_interactive(callable_name, fn):
            err_types.add("BlockedInteractiveCallable")
            obs_outs = [{"__exc__": "BlockedInteractiveCallable"} for _ in self.verified_examples]
        else:
            with _quiet_nonblocking_stdio():
                for ex in self.verified_examples:
                    args = [ex["inputs"].get(self.param_names[p]) for p in arg_positions if p < len(self.param_names)]
                    try:
                        out = fn(*args)
                        ret_types.add(runtime_type_name(out))
                        c_out = canon_json_val(out)
                        obs_outs.append(c_out)
                        ok_k = json.dumps(c_out, sort_keys=True)
                        exp_k = json.dumps(canon_json_val(ex["output"]), sort_keys=True)
                        ok_keys.append(ok_k)
                        val_to_expected.setdefault(ok_k, set()).add(exp_k)
                    except Exception as exc:
                        err_types.add(type(exc).__name__)
                        obs_outs.append({"__exc__": type(exc).__name__})

        constant = len(set(ok_keys)) <= 1 and len(ok_keys) >= 2
        rt = next(iter(ret_types)) if len(ret_types) == 1 else ("error" if not ret_types else "any")
        prof = CallableProfileRecord(
            callable_name=callable_name,
            arg_types=arg_types,
            ret_type=rt,
            observed_outputs=obs_outs,
            error_types=sorted(err_types),
            constant=constant,
            profiled_by=solver,
            cycle=cycle,
        )
        self.callable_profiles[key] = prof
        self.log_handoff(
            cycle,
            solver,
            "export",
            "callable_profile",
            f"{callable_name}({','.join(arg_types)}) -> {rt} errs={sorted(err_types)}",
            [key],
        )

        # Auto-export semantic negative constraints discovered during profiling
        if err_types and not ret_types:
            self.export_negative_constraint(
                "callable_type_error",
                solver,
                cycle,
                f"callable {callable_name} raised {sorted(err_types)} on {arg_types}",
                {"callable": callable_name, "arg_types": arg_types, "errors": sorted(err_types)},
            )
        if len(self.param_names) == 1 and len(arg_positions) == 1 and any(len(s) > 1 for s in val_to_expected.values()):
            self.export_negative_constraint(
                "dead_end_collapse",
                solver,
                cycle,
                f"unary {callable_name} collapses distinct target outputs onto identical values",
                {"callable": callable_name, "arg_types": arg_types},
            )
        return prof, False

    def import_callable_profile(self, rec: Dict[str, Any]) -> Optional[CallableProfileRecord]:
        """Losslessly import/merge a serialized CallableProfileRecord across process/JSON boundaries."""
        if not isinstance(rec, dict):
            return None
        cname = str(rec.get("callable_name") or "").strip()
        if not cname:
            return None
        arg_types = [str(x) for x in (rec.get("arg_types") or [])]
        key = str(rec.get("profile_key") or "").strip()
        if not key:
            key = f"{cname}@{tuple(range(len(arg_types)))}" if arg_types else f"{cname}@(0,)"
        if key in self.callable_profiles:
            existing = self.callable_profiles[key]
            # Monotonically merge any newly observed outputs or error types without clobbering history
            if len(rec.get("observed_outputs") or []) > len(existing.observed_outputs):
                existing.observed_outputs = list(rec.get("observed_outputs") or [])[:16]
            merged_errs = sorted(set(existing.error_types) | {str(e) for e in (rec.get("error_types") or [])})
            existing.error_types = merged_errs
            return existing
        prof = CallableProfileRecord(
            callable_name=cname,
            arg_types=arg_types,
            ret_type=str(rec.get("ret_type") or "any"),
            observed_outputs=list(rec.get("observed_outputs") or [])[:16],
            error_types=sorted({str(e) for e in (rec.get("error_types") or [])}),
            constant=bool(rec.get("constant", False)),
            profiled_by=str(rec.get("profiled_by") or "imported"),
            cycle=int(rec.get("cycle") or 0),
        )
        self.callable_profiles[key] = prof
        return prof

    # -- Example Partitioning for Branch Sub-Solves ------------------------

    def compute_branch_partitions(self, max_partitions: int = 6) -> List[Tuple[str, List[Dict[str, Any]]]]:
        """Derive coherent sub-example subsets from exported predicates & observable input regimes.

        Allows straight-line solvers (SyPet, Hoogle+, MFS Linear-Real) to solve individual
        branches and export those branch formulas as PartialTermRecords for EUSolver!
        """
        n = len(self.verified_examples)
        if n < 2:
            return []
        partitions: List[Tuple[str, List[Dict[str, Any]]]] = []
        seen_masks: Set[int] = set()
        full_mask = (1 << n) - 1

        def _add_mask(label: str, mask: int) -> None:
            if len(partitions) >= max_partitions:
                return
            if mask == 0 or mask == full_mask or mask in seen_masks:
                return
            cnt = bin(mask).count("1")
            if cnt < 1:
                return
            seen_masks.add(mask)
            rows = [self.verified_examples[i] for i in range(n) if (mask >> i) & 1]
            partitions.append((label, rows))

        # 1. Highest priority: predicates already exported onto the board by EUSolver!
        for pred in self.predicates.values():
            _add_mask(f"pred:{pred.expr_python}=True", pred.true_mask)
            _add_mask(f"pred:{pred.expr_python}=False", pred.false_mask)

        # 2. Structural parameter-regime splits (bool flags, negative vs non-negative, input types, string prefixes)
        for p in self.param_names:
            vals = [ex["inputs"].get(p) for ex in self.verified_examples]
            # 2a. Bool parameter split
            if all(type(v) is bool for v in vals):
                t_m = sum(1 << i for i, v in enumerate(vals) if v is True)
                f_m = full_mask ^ t_m
                _add_mask(f"{p}==True", t_m)
                _add_mask(f"{p}==False", f_m)
            # 2b. Runtime input type split (polymorphic functions like makelist)
            types_seen: Dict[str, int] = {}
            for i, v in enumerate(vals):
                tn = runtime_type_name(v)
                types_seen[tn] = types_seen.get(tn, 0) | (1 << i)
            if len(types_seen) > 1:
                for tn, m in types_seen.items():
                    _add_mask(f"type({p})=={tn}", m)
            # 2c. Numeric sign split (< 0 vs >= 0)
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in vals):
                neg_m = sum(1 << i for i, v in enumerate(vals) if float(v) < 0)
                nonneg_m = full_mask ^ neg_m
                if neg_m and nonneg_m:
                    _add_mask(f"{p}<0", neg_m)
                    _add_mask(f"{p}>=0", nonneg_m)
            # 2d. String prefix split (common delimiter prefixes like "b64:", "http", "/")
            if all(isinstance(v, str) for v in vals):
                pref_counts: Dict[str, int] = {}
                for i, v in enumerate(vals):
                    for sep in (":", "/", "_", "-"):
                        if sep in v:
                            pref = v.split(sep, 1)[0] + sep
                            if 1 <= len(pref) <= 10:
                                pref_counts[pref] = pref_counts.get(pref, 0) | (1 << i)
                for pref, m in sorted(pref_counts.items(), key=lambda kv: -bin(kv[1]).count("1")):
                    if 0 < m < full_mask:
                        _add_mask(f"{p}.startswith({pref!r})", m)
                        _add_mask(f"not {p}.startswith({pref!r})", full_mask ^ m)
                        break

        return partitions[:max_partitions]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fn_name": self.fn_name,
            "param_names": self.param_names,
            "signature": self.signature,
            "one_hop_context": self.one_hop_context,
            "package": self.package,
            "rel_file": self.rel_file,
            "metadata": _json_safe(self.metadata),
            "num_verified_examples": len(self.verified_examples),
            "partial_terms": [t.to_dict() for t in self.partial_terms.values()],
            "negative_constraints": [c.to_dict() for c in self.negative_constraints.values()],
            "predicates": [p.to_dict() for p in self.predicates.values()],
            "callable_profiles": [
                {**p.to_dict(), "profile_key": k} for k, p in self.callable_profiles.items()
            ],
            "handoff_ledger": [e.to_dict() for e in self.handoff_ledger],
            "tree_trimming_history": [r.to_dict() for r in self.tree_trimming_history],
            "best_candidate": self.best_candidate,
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        *,
        extra_namespace: Optional[Dict[str, Any]] = None,
        extra_modules: Sequence[Any] = (),
        extra_classes: Sequence[type] = (),
    ) -> "SharedSolverBoard":
        board = cls(
            fn_name=str(data.get("fn_name") or ""),
            param_names=list(data.get("param_names") or []),
            signature=str(data.get("signature") or ""),
            one_hop_context=str(data.get("one_hop_context") or ""),
            package=str(data.get("package") or ""),
            rel_file=str(data.get("rel_file") or ""),
            metadata=dict(data.get("metadata") or {}),
            extra_namespace=extra_namespace,
            extra_modules=extra_modules,
            extra_classes=extra_classes,
        )
        for td in data.get("partial_terms") or []:
            if not isinstance(td, dict):
                continue
            rec = PartialTermRecord(
                term_id=str(td.get("term_id") or ""),
                expr_python=str(td.get("expr_python") or ""),
                full_code=str(td.get("full_code") or ""),
                source_solver=str(td.get("source_solver") or ""),
                cycle=int(td.get("cycle") or 0),
                solved_mask=int(td.get("solved_mask") or 0),
                solved_count=int(td.get("solved_count") or 0),
                total_examples=int(td.get("total_examples") or 0),
                output_vector=list(td.get("output_vector") or []),
                ret_type=str(td.get("ret_type") or "any"),
                pool_score=td.get("pool_score"),
            )
            if rec.term_id:
                board.partial_terms[rec.term_id] = rec
                if rec.expr_python:
                    board._expr_to_term_id[rec.expr_python] = rec.term_id

        for nd in data.get("negative_constraints") or []:
            if not isinstance(nd, dict):
                continue
            pl = dict(nd.get("payload") or {})
            rec_n = NegativeConstraintRecord(
                constraint_id=str(nd.get("constraint_id") or ""),
                kind=str(nd.get("kind") or ""),
                source_solver=str(nd.get("source_solver") or ""),
                cycle=int(nd.get("cycle") or 0),
                detail=str(nd.get("detail") or ""),
                payload=pl,
            )
            if rec_n.constraint_id:
                board.negative_constraints[rec_n.constraint_id] = rec_n
                sig = f"{rec_n.kind}::{json.dumps(pl, sort_keys=True, default=str)}"
                board._neg_sig_to_id[sig] = rec_n.constraint_id

        for pd in data.get("predicates") or []:
            if not isinstance(pd, dict):
                continue
            rec_p = PredicateRecord(
                pred_id=str(pd.get("pred_id") or ""),
                expr_python=str(pd.get("expr_python") or ""),
                source_solver=str(pd.get("source_solver") or ""),
                cycle=int(pd.get("cycle") or 0),
                true_mask=int(pd.get("true_mask") or 0),
                false_mask=int(pd.get("false_mask") or 0),
            )
            if rec_p.pred_id:
                board.predicates[rec_p.pred_id] = rec_p
                if rec_p.expr_python:
                    board._pred_expr_to_id[rec_p.expr_python] = rec_p.pred_id

        for cp in data.get("callable_profiles") or []:
            board.import_callable_profile(cp)

        for ev in data.get("handoff_ledger") or []:
            if not isinstance(ev, dict):
                continue
            board.handoff_ledger.append(
                HandoffEvent(
                    seq=int(ev.get("seq") or 0),
                    cycle=int(ev.get("cycle") or 0),
                    solver=str(ev.get("solver") or ""),
                    direction=str(ev.get("direction") or ""),
                    kind=str(ev.get("kind") or ""),
                    summary=str(ev.get("summary") or ""),
                    artifact_ids=list(ev.get("artifact_ids") or []),
                    ts_offset_s=float(ev.get("ts_offset_s") or 0.0),
                )
            )

        for tr in data.get("tree_trimming_history") or []:
            if isinstance(tr, dict):
                board.tree_trimming_history.append(TreeTrimmingRecord.from_dict(tr))

        bc = data.get("best_candidate")
        board.best_candidate = dict(bc) if isinstance(bc, dict) else None
        return board
