"""Zero-LLM Stratified MaxSAT belief revision, falsification archiving, and conflict preservation.

Implements the belief revision subsystem for the Reflective Call Graph (RCG):
  - ``BeliefAtom`` & ``MaxSATRevisionResult`` data contracts
  - ``continuous_stiffness_weight`` over the smooth stepping-sine continuum
  - ``revise_stratified_beliefs`` (plus ``solve_with_stratified_assumptions``,
    ``relax_rung2_structural_box``, ``escalate_rung1_premise_reevaluation``) using
    ``z3.Optimize`` when ``z3`` is available and an exact deterministic symbolic
    branch-and-bound fallback when ``z3`` is absent in minimal environments
  - ``archive_falsified_node`` persisting retracted candidates under
    ``@rcg/archive/falsified/*`` and ``falsified_rcg_nodes.jsonl.gz`` with sacred
    Rung 0 protection and non-positive ``attention_gain_v1`` clamping
  - ``record_m3b_vs_m3c_conflict`` preserving non-crashing M3B-vs-M3C value
    mismatches as ``CONFLICT_FLAGGED_M3B_VS_M3C`` nodes and typed
    ``m3b_vs_m3c_conflict`` connector bindings without silent test deletion
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import gzip
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

try:
    from .certainty import (  # type: ignore[import-not-found]
        certainty_to_attention_gain as _certainty_to_attention_gain,
        compute_stepping_sine_continuum,
        rung_band_from_u as _rung_band_from_u,
    )
except ImportError:
    def compute_stepping_sine_continuum(
        u: float,
        alpha: float = 0.65,
        num_rungs: int = 4,
    ) -> float:
        """Project raw certainty u in [0, 1] through smooth stepping-sine continuum f(u)."""
        uc = max(0.0, min(1.0, float(u)))
        n = max(1, int(num_rungs))
        a = max(0.0, min(0.99, float(alpha)))
        val = uc - (a / (2.0 * math.pi * n)) * math.sin(2.0 * math.pi * n * uc)
        return max(0.0, min(1.0, val))

    def _rung_band_from_u(u: float) -> int:
        """Map raw certainty u in [0, 1] to priority shorthand Rung 0..3."""
        uc = max(0.0, min(1.0, float(u)))
        if uc >= 0.875:
            return 0
        if uc >= 0.625:
            return 1
        if uc >= 0.375:
            return 2
        return 3

    def _certainty_to_attention_gain(
        certainty_f: float,
        *,
        direct_u: float = 0.5,
        direct_tier: str = "TESTED_PARTIAL",
        axiom_u: float = 0.0,
        scope_tier: str = "VERIFIED_LOCAL_SCOPE",
        coverage_tier: str = "EXACT_WITNESS_BOUNDARY",
        polarity_tier: str = "CONSTRUCTIVE_PRESCRIPTION",
        freshness_tier: str = "FRESH_CURRENT_EPOCH",
        source_kind: str = "unverified_context",
        falsified: bool = False,
        refuted_prior: bool = False,
        verified_rung0: bool = False,
        pool_size: int = 0,
        total_checks: int = 0,
    ) -> Dict[str, float]:
        """Project continuum certainty and falsification state to attention_gain_v1 weights."""
        f_clamped = max(0.0, min(1.0, float(certainty_f)))
        gain = 0.25 + 1.75 * f_clamped
        if direct_u >= 0.98 or axiom_u >= 0.98:
            gain = max(1.95, gain)
        elif direct_tier == "UNVERIFIED_HYPOTHESIS" and axiom_u == 0.0:
            gain = min(0.48, gain)

        if scope_tier == "LOCAL_CONTRACT_OVERRIDDEN":
            gain = min(gain, 0.32)
        elif freshness_tier == "STALE_UPSTREAM_CONTRACT_CHANGED":
            gain = min(gain, 0.55)
        elif coverage_tier == "VERSION_SPACE_COLLAPSED" and source_kind in (
            "callable_profile",
            "partial_sub_node",
        ):
            gain = max(1.95, min(2.25, gain + 0.25))
        elif (
            coverage_tier == "CONSISTENT_SPARSE"
            and 0 < int(total_checks) <= 6
            and int(pool_size) == 0
            and not verified_rung0
        ):
            gain = min(gain, 1.45)

        if (
            polarity_tier == "CONSTRUCTIVE_PRESCRIPTION"
            and axiom_u >= 0.98
            and scope_tier == "VERIFIED_LOCAL_SCOPE"
            and coverage_tier in ("EXHAUSTIVE_PROVEN", "VERSION_SPACE_COLLAPSED")
        ):
            gain = max(2.45, gain)

        gain = max(1e-4, min(1e4, float(gain)))
        log_gain = math.log(gain)
        if falsified or refuted_prior:
            gain = min(gain, 1.0)
            log_gain = min(0.0, log_gain)
        return {
            "gain": round(float(gain), 6),
            "log_gain": round(float(log_gain), 6),
        }


__all__ = [
    "BeliefAtom",
    "MaxSATRevisionResult",
    "ModuleConflictReport",
    "continuous_stiffness_weight",
    "solve_with_stratified_assumptions",
    "relax_rung2_structural_box",
    "escalate_rung1_premise_reevaluation",
    "revise_stratified_beliefs",
    "archive_falsified_node",
    "read_falsified_archive",
    "is_non_crashing_value_mismatch",
    "build_conflict_reports",
    "record_m3b_vs_m3c_conflict",
]


@dataclass
class BeliefAtom:
    """A belief constraint tagged with continuous certainty u in [0, 1]."""

    belief_id: str
    formula: Any  # Z3 BoolRef or symbolic fallback expression
    certainty: float
    sacred: bool = False
    description: str = ""
    node_id: Optional[str] = None

    def __post_init__(self) -> None:
        self.certainty = max(0.0, min(1.0, float(self.certainty)))

    @property
    def is_hard(self) -> bool:
        """Return True when this atom is an inviolable Rung 0 hard constraint."""
        return bool(self.sacred) or self.certainty >= 0.95

    @property
    def rung_band(self) -> int:
        """Return priority band shorthand Rung 0..3 for telemetry and escalation."""
        return 0 if self.is_hard else _rung_band_from_u(self.certainty)


@dataclass
class MaxSATRevisionResult:
    """Outcome of Stratified MaxSAT belief revision with minimal unsat-core explanations."""

    hard_consistent: bool
    surviving_belief_ids: List[str] = field(default_factory=list)
    retracted_belief_ids: List[str] = field(default_factory=list)
    retracted_node_ids: List[str] = field(default_factory=list)
    stiffness_weights: Dict[str, int] = field(default_factory=dict)
    total_penalty: int = 0
    unsat_cores: Dict[str, List[str]] = field(default_factory=dict)
    hard_unsat_core: List[str] = field(default_factory=list)
    model_assignments: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize revision result into a JSON-compatible dictionary."""
        return asdict(self)


def continuous_stiffness_weight(
    u: float,
    alpha: float = 0.65,
    num_rungs: int = 4,
    base_scale: float = 10.0,
) -> int:
    """Map smooth stepping certainty f(u) to a strictly monotonic positive integer stiffness weight."""
    f_u = compute_stepping_sine_continuum(u, alpha=alpha, num_rungs=num_rungs)
    return max(1, int(round(100.0 * (float(base_scale) ** (4.0 * f_u)))))


# ---------------------------------------------------------------------------
# Z3 Solver Path + Exact Deterministic Fallback Solver
# ---------------------------------------------------------------------------

def _try_import_z3() -> Optional[Any]:
    """Lazily import z3 so minimal environments without z3 can still import and run."""
    try:
        import z3  # type: ignore[import-not-found]

        return z3
    except ImportError:
        return None


def _is_z3_expr(obj: Any, z3_mod: Any) -> bool:
    """Return True if obj is a Z3 expression reference."""
    expr_cls = getattr(z3_mod, "ExprRef", None)
    if expr_cls is not None and isinstance(obj, expr_cls):
        return True
    return hasattr(obj, "ctx") and hasattr(obj, "decl")


def _can_use_z3_solver(
    beliefs: Sequence[BeliefAtom],
    background_constraints: Sequence[Any],
    z3_mod: Optional[Any],
) -> bool:
    """Determine whether all constraints are compatible with Z3 solver execution."""
    if z3_mod is None:
        return False
    all_formulas = [b.formula for b in beliefs] + list(background_constraints)
    if not all_formulas:
        return True
    has_z3 = any(_is_z3_expr(f, z3_mod) for f in all_formulas)
    all_z3_or_bool = all(_is_z3_expr(f, z3_mod) or isinstance(f, bool) for f in all_formulas)
    return has_z3 and all_z3_or_bool


def _to_z3_bool(z3_mod: Any, formula: Any) -> Any:
    if isinstance(formula, bool):
        return z3_mod.BoolVal(formula)
    return formula


def _extract_minimal_unsat_core(
    z3_mod: Any,
    tracked_pairs: Sequence[Tuple[str, Any]],
    background_constraints: Sequence[Any] = (),
) -> List[str]:
    """Extract exact minimal unsat_core belief IDs via z3.Solver.assert_and_track."""
    solver = z3_mod.Solver()
    solver.set(unsat_core=True)
    for bg in background_constraints:
        solver.add(_to_z3_bool(z3_mod, bg))
    tag_to_id: Dict[str, str] = {}
    for bid, formula in tracked_pairs:
        tag = z3_mod.Bool(f"__track__{bid}")
        tag_to_id[str(tag)] = bid
        solver.assert_and_track(_to_z3_bool(z3_mod, formula), tag)
    if solver.check() == z3_mod.unsat:
        core = solver.unsat_core()
        return sorted(tag_to_id[str(c)] for c in core if str(c) in tag_to_id)
    return []


# -- Exact Pure-Python Fallback Symbolic AST & Branch-and-Bound MaxSAT --

_FALLBACK_UNSET = object()


def _ast_to_fallback(node: ast.AST) -> Tuple[Any, ...]:
    """Convert a Python AST expression into a normalized fallback constraint tuple."""
    if isinstance(node, ast.Constant):
        return ("const", node.value)
    if isinstance(node, ast.Name):
        low = node.id
        if low in ("True", "true"):
            return ("const", True)
        if low in ("False", "false"):
            return ("const", False)
        return ("var", node.id)
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.Not):
            return ("not", _ast_to_fallback(node.operand))
        if isinstance(node.op, ast.Invert):
            return ("not", _ast_to_fallback(node.operand))
        if isinstance(node.op, ast.USub):
            inner = _ast_to_fallback(node.operand)
            if inner[0] == "const" and isinstance(inner[1], (int, float)):
                return ("const", -inner[1])
            return ("binop", "-", ("const", 0), inner)
        if isinstance(node.op, ast.UAdd):
            return _ast_to_fallback(node.operand)
    if isinstance(node, ast.BoolOp):
        op_name = "and" if isinstance(node.op, ast.And) else "or"
        return (op_name, tuple(_ast_to_fallback(v) for v in node.values))
    if isinstance(node, ast.BinOp):
        op_map = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}
        op_sym = op_map.get(type(node.op))
        if op_sym is not None:
            return ("binop", op_sym, _ast_to_fallback(node.left), _ast_to_fallback(node.right))
    if isinstance(node, ast.Compare):
        op_map = {
            ast.Eq: "==",
            ast.NotEq: "!=",
            ast.Lt: "<",
            ast.LtE: "<=",
            ast.Gt: ">",
            ast.GtE: ">=",
        }
        parts: List[Tuple[Any, ...]] = []
        left = _ast_to_fallback(node.left)
        for op_node, comp in zip(node.ops, node.comparators):
            op_sym = op_map.get(type(op_node))
            if op_sym is None:
                raise ValueError(f"Unsupported comparison operator: {type(op_node).__name__}")
            right = _ast_to_fallback(comp)
            parts.append(("cmp", op_sym, left, right))
            left = right
        return parts[0] if len(parts) == 1 else ("and", tuple(parts))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn_name = node.func.id
        if fn_name in ("Not", "not") and len(node.args) == 1:
            return ("not", _ast_to_fallback(node.args[0]))
        if fn_name in ("And", "and"):
            return ("and", tuple(_ast_to_fallback(a) for a in node.args))
        if fn_name in ("Or", "or"):
            return ("or", tuple(_ast_to_fallback(a) for a in node.args))
        if fn_name in ("Implies", "implies") and len(node.args) == 2:
            return ("implies", _ast_to_fallback(node.args[0]), _ast_to_fallback(node.args[1]))
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def _parse_fallback_expr(formula: Any) -> Tuple[Any, ...]:
    """Normalize a bool, string, tuple, dict, or callable formula into a fallback AST."""
    if isinstance(formula, bool):
        return ("const", formula)
    if callable(formula):
        return ("call", formula)
    if isinstance(formula, (tuple, list)) and formula:
        tag = str(formula[0]).lower()
        if tag in ("const", "var") and len(formula) >= 2:
            return (tag, formula[1])
        if tag == "not" and len(formula) == 2:
            return ("not", _parse_fallback_expr(formula[1]))
        if tag in ("and", "or"):
            items = formula[1] if (len(formula) == 2 and isinstance(formula[1], (tuple, list))) else formula[1:]
            return (tag, tuple(_parse_fallback_expr(x) for x in items))
        if tag == "implies" and len(formula) == 3:
            return ("implies", _parse_fallback_expr(formula[1]), _parse_fallback_expr(formula[2]))
        if tag in ("eq", "==", "ne", "!=", "lt", "<", "le", "<=", "gt", ">", "ge", ">=") and len(formula) == 3:
            norm = {
                "eq": "==", "==": "==", "ne": "!=", "!=": "!=",
                "lt": "<", "<": "<", "le": "<=", "<=": "<=",
                "gt": ">", ">": ">", "ge": ">=", ">=": ">=",
            }[tag]
            return ("cmp", norm, _parse_fallback_value(formula[1]), _parse_fallback_value(formula[2]))
    if isinstance(formula, dict):
        if "not" in formula:
            return ("not", _parse_fallback_expr(formula["not"]))
        if "var" in formula and "value" in formula:
            return ("cmp", "==", ("var", str(formula["var"])), ("const", formula["value"]))
    if isinstance(formula, str):
        text = formula.strip()
        if not text:
            return ("const", True)
        if text.startswith("!") or text.startswith("~"):
            return ("not", _parse_fallback_expr(text[1:].strip()))
        try:
            tree = ast.parse(text, mode="eval")
            return _ast_to_fallback(tree.body)
        except (SyntaxError, ValueError):
            low = text.lower()
            if (low.startswith("not(") or low.startswith("not (")) and text.endswith(")"):
                open_idx = text.find("(")
                return ("not", _parse_fallback_expr(text[open_idx + 1 : -1]))
            return ("var", text)
    return ("var", repr(formula))


def _parse_fallback_value(val: Any) -> Tuple[Any, ...]:
    if isinstance(val, tuple) and val and val[0] in ("const", "var", "binop"):
        return val
    if isinstance(val, str):
        return _parse_fallback_expr(val)
    return ("const", val)


def _eval_fallback(expr: Tuple[Any, ...], env: Dict[str, Any]) -> Any:
    """Evaluate a fallback AST under partial assignment env; return _FALLBACK_UNSET if undetermined."""
    kind = expr[0]
    if kind == "const":
        return expr[1]
    if kind == "var":
        return env.get(expr[1], _FALLBACK_UNSET)
    if kind == "call":
        try:
            return bool(expr[1](env))
        except Exception:
            return _FALLBACK_UNSET
    if kind == "not":
        inner = _eval_fallback(expr[1], env)
        return _FALLBACK_UNSET if inner is _FALLBACK_UNSET else (not bool(inner))
    if kind == "and":
        all_known = True
        for item in expr[1]:
            val = _eval_fallback(item, env)
            if val is False:
                return False
            if val is _FALLBACK_UNSET:
                all_known = False
        return True if all_known else _FALLBACK_UNSET
    if kind == "or":
        all_known = True
        for item in expr[1]:
            val = _eval_fallback(item, env)
            if val is True:
                return True
            if val is _FALLBACK_UNSET:
                all_known = False
        return False if all_known else _FALLBACK_UNSET
    if kind == "implies":
        ant = _eval_fallback(expr[1], env)
        con = _eval_fallback(expr[2], env)
        if ant is False or con is True:
            return True
        if ant is True and con is False:
            return False
        return _FALLBACK_UNSET
    if kind == "binop":
        lv = _eval_fallback(expr[2], env)
        rv = _eval_fallback(expr[3], env)
        if lv is _FALLBACK_UNSET or rv is _FALLBACK_UNSET:
            return _FALLBACK_UNSET
        if expr[1] == "+":
            return lv + rv
        if expr[1] == "-":
            return lv - rv
        if expr[1] == "*":
            return lv * rv
        return _FALLBACK_UNSET
    if kind == "cmp":
        lv = _eval_fallback(expr[2], env)
        rv = _eval_fallback(expr[3], env)
        if lv is _FALLBACK_UNSET or rv is _FALLBACK_UNSET:
            return _FALLBACK_UNSET
        op = expr[1]
        try:
            if op == "==":
                return lv == rv
            if op == "!=":
                return lv != rv
            if op == "<":
                return lv < rv
            if op == "<=":
                return lv <= rv
            if op == ">":
                return lv > rv
            if op == ">=":
                return lv >= rv
        except TypeError:
            return False
    return _FALLBACK_UNSET


def _collect_fallback_domains(
    exprs: Sequence[Tuple[Any, ...]],
) -> Tuple[Set[str], Dict[str, List[Any]]]:
    """Collect boolean variables and candidate finite domains for value variables."""
    bool_vars: Set[str] = set()
    value_vars: Set[str] = set()
    constants: List[Any] = []
    has_order_cmp = False

    def _walk(node: Tuple[Any, ...], in_value_ctx: bool = False) -> None:
        nonlocal has_order_cmp
        kind = node[0]
        if kind == "const":
            if in_value_ctx and not isinstance(node[1], bool):
                constants.append(node[1])
        elif kind == "var":
            if in_value_ctx:
                value_vars.add(str(node[1]))
            else:
                bool_vars.add(str(node[1]))
        elif kind == "not":
            _walk(node[1], False)
        elif kind in ("and", "or"):
            for item in node[1]:
                _walk(item, False)
        elif kind == "implies":
            _walk(node[1], False)
            _walk(node[2], False)
        elif kind == "binop":
            _walk(node[2], True)
            _walk(node[3], True)
        elif kind == "cmp":
            if node[1] in ("<", "<=", ">", ">="):
                has_order_cmp = True
            _walk(node[2], True)
            _walk(node[3], True)

    for e in exprs:
        _walk(e, False)

    bool_vars -= value_vars
    base_vals: List[Any] = []
    for c in constants:
        if c not in base_vals:
            base_vals.append(c)
        if has_order_cmp and isinstance(c, int) and not isinstance(c, bool):
            for offset in (c - 1, c + 1):
                if offset not in base_vals:
                    base_vals.append(offset)
    for default_c in (0, 1):
        if default_c not in base_vals:
            base_vals.append(default_c)

    val_domains = {v: list(base_vals) for v in sorted(value_vars)}
    return bool_vars, val_domains


def _propagate_fallback(
    active: Sequence[Tuple[Any, ...]],
    env: Dict[str, Any],
) -> Tuple[bool, List[Tuple[Any, ...]]]:
    """Run unit & equality propagation; return (is_possibly_sat, remaining_unresolved)."""
    work = list(active)
    changed = True
    while changed:
        changed = False
        next_work: List[Tuple[Any, ...]] = []
        for expr in work:
            val = _eval_fallback(expr, env)
            if val is False:
                return False, []
            if val is True:
                continue
            kind = expr[0]
            if kind == "var":
                name = str(expr[1])
                if name in env and env[name] is not True:
                    return False, []
                if name not in env:
                    env[name] = True
                    changed = True
                continue
            if kind == "not" and expr[1][0] == "var":
                name = str(expr[1][1])
                if name in env and env[name] is not False:
                    return False, []
                if name not in env:
                    env[name] = False
                    changed = True
                continue
            if kind == "and":
                for sub in expr[1]:
                    next_work.append(sub)
                changed = True
                continue
            if kind == "cmp" and expr[1] == "==":
                lhs, rhs = expr[2], expr[3]
                if lhs[0] == "var":
                    rval = _eval_fallback(rhs, env)
                    if rval is not _FALLBACK_UNSET:
                        vname = str(lhs[1])
                        if vname in env and env[vname] != rval:
                            return False, []
                        if vname not in env:
                            env[vname] = rval
                            changed = True
                        continue
                if rhs[0] == "var":
                    lval = _eval_fallback(lhs, env)
                    if lval is not _FALLBACK_UNSET:
                        vname = str(rhs[1])
                        if vname in env and env[vname] != lval:
                            return False, []
                        if vname not in env:
                            env[vname] = lval
                            changed = True
                        continue
                for target_val_expr, bin_expr in ((lhs, rhs), (rhs, lhs)):
                    if bin_expr[0] == "binop":
                        tval = _eval_fallback(target_val_expr, env)
                        if tval is not _FALLBACK_UNSET and isinstance(tval, (int, float)) and not isinstance(tval, bool):
                            bop, ba, bb = bin_expr[1], bin_expr[2], bin_expr[3]
                            solved_pair: Optional[Tuple[str, Any]] = None
                            if bop == "+":
                                if ba[0] == "var":
                                    bv = _eval_fallback(bb, env)
                                    if bv is not _FALLBACK_UNSET and isinstance(bv, (int, float)):
                                        solved_pair = (str(ba[1]), tval - bv)
                                elif bb[0] == "var":
                                    av = _eval_fallback(ba, env)
                                    if av is not _FALLBACK_UNSET and isinstance(av, (int, float)):
                                        solved_pair = (str(bb[1]), tval - av)
                            elif bop == "-":
                                if ba[0] == "var":
                                    bv = _eval_fallback(bb, env)
                                    if bv is not _FALLBACK_UNSET and isinstance(bv, (int, float)):
                                        solved_pair = (str(ba[1]), tval + bv)
                                elif bb[0] == "var":
                                    av = _eval_fallback(ba, env)
                                    if av is not _FALLBACK_UNSET and isinstance(av, (int, float)):
                                        solved_pair = (str(bb[1]), av - tval)
                            if solved_pair is not None:
                                vname, sval = solved_pair
                                if vname in env and env[vname] != sval:
                                    return False, []
                                if vname not in env:
                                    env[vname] = sval
                                    changed = True
                                break
                if changed:
                    continue
            if kind == "or":
                unresolved_disj: List[Tuple[Any, ...]] = []
                satisfied = False
                for sub in expr[1]:
                    sv = _eval_fallback(sub, env)
                    if sv is True:
                        satisfied = True
                        break
                    if sv is _FALLBACK_UNSET:
                        unresolved_disj.append(sub)
                if satisfied:
                    continue
                if not unresolved_disj:
                    return False, []
                if len(unresolved_disj) == 1:
                    next_work.append(unresolved_disj[0])
                    changed = True
                    continue
                next_work.append(("or", tuple(unresolved_disj)))
                continue
            if kind == "implies":
                ant = _eval_fallback(expr[1], env)
                con = _eval_fallback(expr[2], env)
                if ant is False or con is True:
                    continue
                if ant is True:
                    next_work.append(expr[2])
                    changed = True
                    continue
                if con is False:
                    next_work.append(("not", expr[1]))
                    changed = True
                    continue
            next_work.append(expr)
        work = next_work
    return True, work


def _check_consistent_fallback(
    exprs: Sequence[Tuple[Any, ...]],
) -> Tuple[bool, Dict[str, Any]]:
    """Exact deterministic consistency check + model synthesis for fallback constraints."""
    env: Dict[str, Any] = {}
    ok, remaining = _propagate_fallback(exprs, env)
    if not ok:
        return False, {}
    if not remaining:
        return True, env

    bool_vars, val_domains = _collect_fallback_domains(remaining)
    search_vars: List[Tuple[str, List[Any]]] = []
    for bv in sorted(bool_vars):
        if bv not in env:
            search_vars.append((bv, [True, False]))
    for vv, dom in sorted(val_domains.items()):
        if vv not in env:
            search_vars.append((vv, dom))

    def _search(idx: int, cur_env: Dict[str, Any], cur_rem: List[Tuple[Any, ...]]) -> Optional[Dict[str, Any]]:
        if not cur_rem:
            return cur_env
        if idx >= len(search_vars):
            for e in cur_rem:
                if _eval_fallback(e, cur_env) is not True:
                    return None
            return cur_env
        vname, dom = search_vars[idx]
        if vname in cur_env:
            return _search(idx + 1, cur_env, cur_rem)
        for cand in dom:
            nxt_env = dict(cur_env)
            nxt_env[vname] = cand
            prop_ok, nxt_rem = _propagate_fallback(cur_rem, nxt_env)
            if not prop_ok:
                continue
            sol = _search(idx + 1, nxt_env, nxt_rem)
            if sol is not None:
                return sol
        return None

    solved = _search(0, env, remaining)
    if solved is None:
        return False, {}
    return True, solved


def _extract_minimal_unsat_core_fallback(
    tracked_pairs: Sequence[Tuple[str, Any]],
    background_constraints: Sequence[Any] = (),
) -> List[str]:
    """Extract an irreducible minimal unsat_core via deterministic deletion."""
    bg_parsed = [_parse_fallback_expr(bg) for bg in background_constraints]
    items = [(bid, _parse_fallback_expr(f)) for bid, f in tracked_pairs]
    sat, _ = _check_consistent_fallback(bg_parsed + [f for _, f in items])
    if sat:
        return []
    kept = list(items)
    idx = 0
    while idx < len(kept):
        trial = [f for j, (_, f) in enumerate(kept) if j != idx]
        trial_sat, _ = _check_consistent_fallback(bg_parsed + trial)
        if not trial_sat:
            kept.pop(idx)
        else:
            idx += 1
    return sorted(bid for bid, _ in kept)


def _solve_fallback_maxsat(
    beliefs: Sequence[BeliefAtom],
    background_constraints: Sequence[Any],
    alpha: float,
    num_rungs: int,
) -> MaxSATRevisionResult:
    """Exact branch-and-bound Weighted MaxSAT solver fallback when Z3 is unavailable."""
    hard_beliefs = [b for b in beliefs if b.is_hard]
    soft_beliefs = [b for b in beliefs if not b.is_hard]
    bg_parsed = [_parse_fallback_expr(bg) for bg in background_constraints]
    hard_parsed = [_parse_fallback_expr(hb.formula) for hb in hard_beliefs]

    hard_sat, hard_env = _check_consistent_fallback(bg_parsed + hard_parsed)
    if not hard_sat:
        hard_core = _extract_minimal_unsat_core_fallback(
            [(hb.belief_id, hb.formula) for hb in hard_beliefs],
            background_constraints=background_constraints,
        )
        return MaxSATRevisionResult(
            hard_consistent=False,
            hard_unsat_core=hard_core,
        )

    weights: Dict[str, int] = {}
    soft_items: List[Tuple[int, BeliefAtom, Tuple[Any, ...], int]] = []
    for idx, sb in enumerate(soft_beliefs):
        w = continuous_stiffness_weight(sb.certainty, alpha=alpha, num_rungs=num_rungs)
        weights[sb.belief_id] = w
        soft_items.append((idx, sb, _parse_fallback_expr(sb.formula), w))

    # Fast path: check if all soft beliefs are simultaneously consistent with hard beliefs.
    all_sat, all_env = _check_consistent_fallback(
        bg_parsed + hard_parsed + [item[2] for item in soft_items]
    )
    if all_sat:
        return MaxSATRevisionResult(
            hard_consistent=True,
            surviving_belief_ids=[b.belief_id for b in beliefs],
            retracted_belief_ids=[],
            retracted_node_ids=[],
            stiffness_weights=weights,
            total_penalty=0,
            unsat_cores={},
            hard_unsat_core=[],
            model_assignments={k: str(v) for k, v in sorted(all_env.items())},
        )

    ordered = sorted(soft_items, key=lambda t: (-t[3], t[0]))
    best_penalty = sum(t[3] for t in ordered) + 1
    best_kept_set: Set[int] = set()
    best_env: Dict[str, Any] = dict(hard_env)
    states_visited = 0
    max_states = 50_000

    def _bnb(
        pos: int,
        kept_indices: Set[int],
        kept_exprs: List[Tuple[Any, ...]],
        dropped_penalty: int,
        last_env: Dict[str, Any],
    ) -> None:
        nonlocal best_penalty, best_kept_set, best_env, states_visited
        if dropped_penalty >= best_penalty:
            return
        if pos >= len(ordered):
            best_penalty = dropped_penalty
            best_kept_set = set(kept_indices)
            best_env = dict(last_env)
            return
        states_visited += 1
        if states_visited > max_states:
            return

        orig_idx, _, expr, w = ordered[pos]
        next_exprs = kept_exprs + [expr]
        sat, cand_env = _check_consistent_fallback(bg_parsed + hard_parsed + next_exprs)
        if sat:
            kept_indices.add(orig_idx)
            _bnb(pos + 1, kept_indices, next_exprs, dropped_penalty, cand_env)
            kept_indices.remove(orig_idx)
        _bnb(pos + 1, kept_indices, kept_exprs, dropped_penalty + w, last_env)

    _bnb(0, set(), [], 0, hard_env)

    surviving_ids: List[str] = [hb.belief_id for hb in hard_beliefs]
    retracted_ids: List[str] = []
    retracted_node_ids: List[str] = []
    total_penalty = 0

    for idx, sb in enumerate(soft_beliefs):
        w = weights[sb.belief_id]
        if idx in best_kept_set:
            surviving_ids.append(sb.belief_id)
        else:
            retracted_ids.append(sb.belief_id)
            total_penalty += w
            if sb.node_id and sb.node_id not in retracted_node_ids:
                retracted_node_ids.append(sb.node_id)

    belief_by_id = {b.belief_id: b for b in beliefs}
    surviving_pairs = [(bid, belief_by_id[bid].formula) for bid in surviving_ids]
    unsat_cores: Dict[str, List[str]] = {}
    for rbid in retracted_ids:
        rb = belief_by_id[rbid]
        unsat_cores[rbid] = _extract_minimal_unsat_core_fallback(
            surviving_pairs + [(rb.belief_id, rb.formula)],
            background_constraints=background_constraints,
        )

    return MaxSATRevisionResult(
        hard_consistent=True,
        surviving_belief_ids=surviving_ids,
        retracted_belief_ids=retracted_ids,
        retracted_node_ids=retracted_node_ids,
        stiffness_weights=weights,
        total_penalty=total_penalty,
        unsat_cores=unsat_cores,
        hard_unsat_core=[],
        model_assignments={k: str(v) for k, v in sorted(best_env.items())},
    )


def solve_with_stratified_assumptions(
    beliefs: Sequence[BeliefAtom],
    background_constraints: Sequence[Any] = (),
    alpha: float = 0.65,
    num_rungs: int = 4,
) -> MaxSATRevisionResult:
    """Hard-pin Rung 0 observations and optimize smooth-continuum weighted soft beliefs."""
    z3_mod = _try_import_z3()
    if not _can_use_z3_solver(beliefs, background_constraints, z3_mod):
        return _solve_fallback_maxsat(
            beliefs,
            background_constraints=background_constraints,
            alpha=alpha,
            num_rungs=num_rungs,
        )

    z3 = z3_mod
    hard_beliefs = [b for b in beliefs if b.is_hard]
    soft_beliefs = [b for b in beliefs if not b.is_hard]

    # 1. Verify hard Rung-0 consistency first; extract hard unsat_core if inconsistent.
    hard_check = z3.Solver()
    for bg in background_constraints:
        hard_check.add(_to_z3_bool(z3, bg))
    for hb in hard_beliefs:
        hard_check.add(_to_z3_bool(z3, hb.formula))
    if hard_check.check() != z3.sat:
        hard_core = _extract_minimal_unsat_core(
            z3,
            [(hb.belief_id, hb.formula) for hb in hard_beliefs],
            background_constraints=background_constraints,
        )
        return MaxSATRevisionResult(
            hard_consistent=False,
            hard_unsat_core=hard_core,
        )

    # 2. Solve weighted MaxSAT via Z3 Optimize using continuous stiffness weights.
    opt = z3.Optimize()
    for bg in background_constraints:
        opt.add(_to_z3_bool(z3, bg))
    for hb in hard_beliefs:
        opt.add(_to_z3_bool(z3, hb.formula))

    weights: Dict[str, int] = {}
    soft_indicators: List[Tuple[BeliefAtom, Any, int]] = []
    for sb in soft_beliefs:
        w = continuous_stiffness_weight(sb.certainty, alpha=alpha, num_rungs=num_rungs)
        weights[sb.belief_id] = w
        ind = z3.Bool(f"__keep__{sb.belief_id}")
        opt.add(z3.Implies(ind, _to_z3_bool(z3, sb.formula)))
        opt.add_soft(ind, weight=w, id="certainty_continuum")
        soft_indicators.append((sb, ind, w))

    status = opt.check()
    if status != z3.sat:
        return MaxSATRevisionResult(hard_consistent=False, stiffness_weights=weights)

    model = opt.model()
    surviving_ids: List[str] = [hb.belief_id for hb in hard_beliefs]
    retracted_ids: List[str] = []
    retracted_node_ids: List[str] = []
    total_penalty = 0

    for sb, ind, w in soft_indicators:
        kept_val = z3.is_true(model.evaluate(ind, model_completion=True))
        if kept_val:
            surviving_ids.append(sb.belief_id)
        else:
            retracted_ids.append(sb.belief_id)
            total_penalty += w
            if sb.node_id and sb.node_id not in retracted_node_ids:
                retracted_node_ids.append(sb.node_id)

    # 3. Extract minimal unsat_core conflict explanation for each retracted belief against survivors.
    belief_by_id = {b.belief_id: b for b in beliefs}
    surviving_pairs = [(bid, belief_by_id[bid].formula) for bid in surviving_ids]
    unsat_cores: Dict[str, List[str]] = {}
    for rbid in retracted_ids:
        rb = belief_by_id[rbid]
        unsat_cores[rbid] = _extract_minimal_unsat_core(
            z3,
            surviving_pairs + [(rb.belief_id, rb.formula)],
            background_constraints=background_constraints,
        )

    model_assignments = {
        str(d.name()): str(model[d])
        for d in model.decls()
        if not str(d.name()).startswith("__keep__")
    }

    return MaxSATRevisionResult(
        hard_consistent=True,
        surviving_belief_ids=surviving_ids,
        retracted_belief_ids=retracted_ids,
        retracted_node_ids=retracted_node_ids,
        stiffness_weights=weights,
        total_penalty=total_penalty,
        unsat_cores=unsat_cores,
        model_assignments=model_assignments,
    )


def relax_rung2_structural_box(
    beliefs: Sequence[BeliefAtom],
    background_constraints: Sequence[Any] = (),
    relax_factor: float = 0.75,
) -> MaxSATRevisionResult:
    """Gently dampen Rung-2/3 structural assumptions along the smooth ramp and re-solve."""
    adjusted: List[BeliefAtom] = []
    for b in beliefs:
        if b.is_hard or b.rung_band <= 1:
            adjusted.append(b)
        else:
            adjusted.append(
                BeliefAtom(
                    belief_id=b.belief_id,
                    formula=b.formula,
                    certainty=max(0.05, round(b.certainty * float(relax_factor), 6)),
                    sacred=False,
                    description=b.description,
                    node_id=b.node_id,
                )
            )
    return solve_with_stratified_assumptions(
        adjusted,
        background_constraints=background_constraints,
    )


def escalate_rung1_premise_reevaluation(
    beliefs: Sequence[BeliefAtom],
    background_constraints: Sequence[Any] = (),
) -> Dict[str, Any]:
    """Identify Rung-1 premises implicated in retracted cores when lower-rung relaxation fails."""
    res = solve_with_stratified_assumptions(
        beliefs,
        background_constraints=background_constraints,
    )
    by_id = {b.belief_id: b for b in beliefs}
    implicated_rung1: List[str] = []
    for core in res.unsat_cores.values():
        for bid in core:
            b = by_id.get(bid)
            if (
                b is not None
                and (not b.is_hard)
                and b.rung_band == 1
                and bid not in implicated_rung1
            ):
                implicated_rung1.append(bid)
    return {
        "revision_result": res.to_dict(),
        "implicated_rung1_belief_ids": implicated_rung1,
        "needs_rung1_reevaluation": bool(implicated_rung1),
    }


def _apply_revision_to_circuit(
    circuit: Any,
    revision_result: MaxSATRevisionResult,
) -> Dict[str, Any]:
    """Write StratifiedMaxSAT retractions onto ActiveRCGCircuit headers."""
    if hasattr(circuit, "apply_maxsat_revision"):
        return dict(circuit.apply_maxsat_revision(revision_result))
    retracted_nodes: List[str] = []
    differentiated_nodes: List[str] = []
    headers = getattr(circuit, "headers", None)
    if not isinstance(headers, dict):
        return {"retracted_nodes": [], "differentiated_nodes": []}
    for nid in revision_result.retracted_node_ids:
        hdr = headers.get(nid)
        if hdr is None or bool(getattr(hdr, "is_sacred_rung0", False)):
            continue
        hdr.status = "falsified"
        if hasattr(hdr, "mismatch_tension"):
            hdr.mismatch_tension = min(1.0, round(float(hdr.mismatch_tension) + 0.50, 6))
        retracted_nodes.append(nid)
        if hasattr(circuit, "maybe_differentiate") and circuit.maybe_differentiate(nid):
            differentiated_nodes.append(nid)
    return {
        "retracted_nodes": retracted_nodes,
        "differentiated_nodes": differentiated_nodes,
    }


def revise_stratified_beliefs(
    beliefs: Sequence[BeliefAtom],
    background_constraints: Sequence[Any] = (),
    circuit: Optional[Any] = None,
    alpha: float = 0.65,
    num_rungs: int = 4,
) -> Tuple[MaxSATRevisionResult, Dict[str, Any]]:
    """Run zero-LLM StratifiedMaxSAT revision and apply retractions back onto ActiveRCGCircuit."""
    rev = solve_with_stratified_assumptions(
        beliefs,
        background_constraints=background_constraints,
        alpha=alpha,
        num_rungs=num_rungs,
    )
    if circuit is not None:
        circuit_rev = _apply_revision_to_circuit(circuit, rev)
    else:
        circuit_rev = {"retracted_nodes": [], "differentiated_nodes": []}
    return rev, circuit_rev


# ---------------------------------------------------------------------------
# Falsified-Node Archiving (@rcg/archive/falsified/* & falsified_rcg_nodes.jsonl.gz)
# ---------------------------------------------------------------------------

def _sanitize_rcg_text(text: str, epistemic_engine: Optional[Any] = None) -> str:
    """Sanitize free text for RCG storage using engine sanitizer when available."""
    raw = str(text or "")
    if epistemic_engine is not None:
        sanitizer = getattr(epistemic_engine, "_sanitize_for_rcg", None)
        if callable(sanitizer):
            return str(sanitizer(raw))
    try:
        import rcg_epistemic_engine as rcg_ee  # type: ignore[import-not-found]

        return str(rcg_ee._sanitize_for_rcg(raw))
    except Exception:
        return raw.strip()


def _slugify_rcg_id(raw_id: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(raw_id or "").strip()).strip("_")
    return slug or "node"


def _ensure_circuit_node(
    circuit: Any,
    node_id: str,
    *,
    designation: str = "node",
    certainty: float = 0.5,
    mismatch_tension: float = 0.0,
    status: str = "pending",
    metadata: Optional[Dict[str, Any]] = None,
) -> Any:
    """Ensure node_id is registered on ActiveRCGCircuit and return its WarmHeader."""
    headers = getattr(circuit, "headers", None)
    if isinstance(headers, dict) and node_id in headers:
        hdr = headers[node_id]
        if metadata and hasattr(hdr, "metadata") and isinstance(hdr.metadata, dict):
            hdr.metadata.update(metadata)
        return hdr
    if hasattr(circuit, "register_node"):
        return circuit.register_node(
            node_id,
            designation=designation,
            text_for_sig=node_id,
            certainty=certainty,
            mismatch_tension=mismatch_tension,
            status=status,
            metadata=dict(metadata or {}),
        )
    return None


def _bind_connector_archetype(
    connector_registry: Any,
    archetype_slug: str,
    src_node_id: str,
    dst_node_id: str,
    *,
    circuit_edge_type: str = "falsifies",
    semantic_rule: str = "",
    transformation_contract: str = "",
    default_source_kind: str = "negative_constraint",
    pyramid_weight: float = 1.0,
    instance_payload_ref: str = "",
) -> bool:
    """Bind a typed RCGConnector edge on connector_registry, registering archetype if needed."""
    if connector_registry is None or not hasattr(connector_registry, "bind"):
        return False

    connectors = getattr(connector_registry, "connectors", None)
    resolve_fn = getattr(connector_registry, "resolve_connector_id", None)
    cid = resolve_fn(archetype_slug) if callable(resolve_fn) else f"@rcg/connector/{archetype_slug}"

    if isinstance(connectors, dict) and cid not in connectors:
        reg_fn = getattr(connector_registry, "register_connector", None)
        if callable(reg_fn) and connectors:
            sample_conn = next(iter(connectors.values()))
            conn_cls = type(sample_conn)
            hook_cls = type(getattr(sample_conn, "operator_slot", None))
            try:
                hook = hook_cls(mode="scalar_gain", default_gain=1.0) if hook_cls is not type(None) else None
                new_conn = conn_cls(
                    connector_id=cid,
                    archetype_slug=archetype_slug,
                    circuit_edge_type=circuit_edge_type,
                    semantic_rule=semantic_rule or f"Typed {archetype_slug} relational connector.",
                    transformation_contract=transformation_contract or f"{archetype_slug}_binding",
                    default_source_kind=default_source_kind,
                    base_certainty_profile={"direct_u": 0.98, "polarity_tier": "HARD_VETO_ONLY"},
                    operator_slot=hook,
                )
                reg_fn(new_conn)
            except Exception:
                pass

    target_slug = archetype_slug
    if isinstance(connectors, dict) and cid not in connectors:
        fallback_cid = "@rcg/connector/falsifies_candidate"
        if fallback_cid in connectors:
            target_slug = "falsifies_candidate"
        else:
            return False

    connector_registry.bind(
        target_slug,
        src_node_id,
        dst_node_id,
        pyramid_weight=pyramid_weight,
        instance_payload_ref=instance_payload_ref,
    )
    return True


def read_falsified_archive(
    archive_dir: Union[str, Path],
    branch: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Read archived falsified RCG records from `falsified_rcg_nodes.jsonl.gz`."""
    archive_path = Path(archive_dir) / "falsified_rcg_nodes.jsonl.gz"
    if not archive_path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with gzip.open(archive_path, "rt", encoding="utf-8") as gz:
        for ln in gz:
            s = ln.strip()
            if not s:
                continue
            rec = json.loads(s)
            if branch is not None and rec.get("branch") != branch:
                continue
            rows.append(rec)
    return rows


def archive_falsified_node(
    node_id: str,
    falsifying_witness: str,
    *,
    falsifier_node_id: str = "",
    circuit: Optional[Any] = None,
    vault: Optional[Any] = None,
    epistemic_engine: Optional[Any] = None,
    connector_registry: Optional[Any] = None,
    wrong_code_or_hypothesis: str = "",
    knowably_isnt_violated: str = "",
    archive_dir: Optional[Union[str, Path]] = None,
    branch: str = "",
    code_sha: str = "",
    diff_vs_verified_winner: str = "",
) -> Dict[str, Any]:
    """Archive a falsified node under @rcg/archive/falsified/* and clamp positive KV gain."""
    slug = _slugify_rcg_id(node_id)
    archive_node_id = (
        node_id
        if str(node_id).startswith("@rcg/archive/falsified/")
        else f"@rcg/archive/falsified/{slug}"
    )
    rung0_protected = False
    vault_falsified = False
    circuit_falsified = False
    excluded_latent_ids: List[str] = []

    # 1. Inspect vault & protect sacred Rung 0 entries
    if vault is not None:
        v_headers = getattr(vault, "headers", None)
        if not isinstance(v_headers, dict) or node_id not in v_headers:
            raise KeyError(f"Unknown node_id in vault: {node_id}")
        vhdr = v_headers[node_id]
        content_cache = getattr(vault, "content_cache", {}) or {}
        entry_hashes = list(getattr(vhdr, "stack_entry_hashes", ()) or ())
        has_sacred_rung0 = any(
            (
                content_cache.get(h) is not None
                and bool(getattr(content_cache[h], "verified_rung0", False))
                and not bool(getattr(content_cache[h], "falsified", False))
            )
            for h in entry_hashes
        )
        if not has_sacred_rung0 and bool(getattr(vhdr, "is_sacred_rung0", False)):
            has_sacred_rung0 = True

        for h_hash in entry_hashes:
            ent = content_cache.get(h_hash)
            if ent is not None and not bool(getattr(ent, "verified_rung0", False)):
                ent.falsified = True
                lid = str(getattr(ent, "latent_id", "") or "")
                if lid and lid not in excluded_latent_ids:
                    excluded_latent_ids.append(lid)

        if has_sacred_rung0:
            rung0_protected = True
        else:
            vhdr.falsified = True
            vault_falsified = True

        if hasattr(vault, "recompute_key_sig64"):
            vault.recompute_key_sig64(node_id, rollup_super_node=True)
        if hasattr(vault, "persist"):
            vault.persist()

    # 2. Check circuit sacred Rung 0 protection
    if circuit is not None:
        c_headers = getattr(circuit, "headers", None)
        if isinstance(c_headers, dict) and node_id in c_headers:
            chdr = c_headers[node_id]
            if bool(getattr(chdr, "is_sacred_rung0", False)):
                rung0_protected = True

    if rung0_protected:
        gain_pkt = _certainty_to_attention_gain(
            1.0,
            direct_u=1.0,
            direct_tier="PROVEN_OBSERVATION",
            verified_rung0=True,
            falsified=False,
        )
        return {
            "archive_node_id": archive_node_id,
            "node_id": node_id,
            "falsifier_node_id": falsifier_node_id,
            "archived": False,
            "rung0_protected": True,
            "archive_path": "",
            "edge_bound": False,
            "connector_bound": False,
            "vault_falsified": False,
            "circuit_falsified": False,
            "attention_gain": gain_pkt["gain"],
            "log_gain": gain_pkt["log_gain"],
            "excluded_latent_ids": excluded_latent_ids,
            "record": {},
        }

    # 3. Lexical sanitization & RCG 1 gzipped JSONL archive write
    clean_witness = _sanitize_rcg_text(falsifying_witness, epistemic_engine)
    clean_wrong = _sanitize_rcg_text(wrong_code_or_hypothesis, epistemic_engine)
    clean_invar = _sanitize_rcg_text(knowably_isnt_violated, epistemic_engine)
    clean_diff = _sanitize_rcg_text(diff_vs_verified_winner, epistemic_engine)

    record: Dict[str, Any] = {
        "archive_node_id": archive_node_id,
        "node_id": str(node_id),
        "falsifier_node_id": str(falsifier_node_id or archive_node_id),
        "branch": str(branch),
        "code_sha": str(code_sha),
        "wrong_code_or_hypothesis": clean_wrong,
        "falsifying_witness": clean_witness,
        "knowably_isnt_violated": clean_invar,
        "diff_vs_verified_winner": clean_diff,
        "status": "archived_falsified",
        "archived_at_ts": time.time(),
    }

    archive_path_str = ""
    if epistemic_engine is not None and hasattr(epistemic_engine, "archive_falsified_rcg_record"):
        arch_path = epistemic_engine.archive_falsified_rcg_record(record)
        archive_path_str = str(arch_path)
    else:
        target_dir: Optional[Path] = None
        if archive_dir is not None:
            target_dir = Path(archive_dir)
        elif epistemic_engine is not None and hasattr(epistemic_engine, "falsified_archive_dir"):
            target_dir = Path(epistemic_engine.falsified_archive_dir)
        elif vault is not None and hasattr(vault, "vault_dir"):
            target_dir = Path(vault.vault_dir)
        if target_dir is not None:
            os.makedirs(str(target_dir), exist_ok=True)
            arch_file = target_dir / "falsified_rcg_nodes.jsonl.gz"
            line = (json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
            with gzip.open(arch_file, "ab") as gz:
                gz.write(line)
            archive_path_str = str(arch_file)

    if epistemic_engine is not None and isinstance(
        getattr(epistemic_engine, "falsified_candidates", None), dict
    ):
        epistemic_engine.falsified_candidates[archive_node_id] = dict(record)

    # 4. Bind falsified_by / falsifies edge in ActiveRCGCircuit & RCGConnectorRegistry
    src_id = str(falsifier_node_id or "").strip() or archive_node_id
    edge_bound = False
    if circuit is not None:
        target_hdr = _ensure_circuit_node(
            circuit,
            node_id,
            designation="node",
            certainty=0.0,
            mismatch_tension=0.50,
            status="falsified",
            metadata={"archive_node_id": archive_node_id, "falsified": True},
        )
        if target_hdr is not None and not bool(getattr(target_hdr, "is_sacred_rung0", False)):
            target_hdr.status = "falsified"
            if hasattr(target_hdr, "mismatch_tension"):
                target_hdr.mismatch_tension = min(
                    1.0, round(float(target_hdr.mismatch_tension) + 0.50, 6)
                )
            if hasattr(target_hdr, "metadata") and isinstance(target_hdr.metadata, dict):
                target_hdr.metadata["falsified"] = True
                target_hdr.metadata["archive_node_id"] = archive_node_id
            circuit_falsified = True
            if hasattr(circuit, "maybe_differentiate"):
                circuit.maybe_differentiate(node_id)

        _ensure_circuit_node(
            circuit,
            archive_node_id,
            designation="co_node",
            certainty=0.0,
            mismatch_tension=0.0,
            status="falsified",
            metadata={
                "archive_node_id": archive_node_id,
                "target_node_id": node_id,
                "falsifying_witness": clean_witness[:200],
            },
        )
        if src_id != archive_node_id:
            _ensure_circuit_node(
                circuit,
                src_id,
                designation="co_node",
                certainty=0.95,
                status="solved",
                metadata={"verified_rung0": True},
            )
        if hasattr(circuit, "add_edge"):
            circuit.add_edge(
                src_id,
                node_id,
                edge_type="falsifies",
                weight=1.0,
                metadata={
                    "relation": "falsified_by",
                    "archetype": "falsifies_candidate",
                    "archive_node_id": archive_node_id,
                    "falsifying_witness": clean_witness[:200],
                },
            )
            edge_bound = True

    connector_bound = False
    if connector_registry is not None:
        connector_bound = _bind_connector_archetype(
            connector_registry,
            "falsified_by",
            src_id,
            node_id,
            circuit_edge_type="falsifies",
            semantic_rule="Falsifying witness or archive record invalidates target candidate node.",
            transformation_contract="falsifying_witness -> candidate_falsification_veto",
            default_source_kind="negative_constraint",
            pyramid_weight=1.0,
            instance_payload_ref=archive_node_id,
        )

    # 5. Clamp attention_gain_v1 log_gain <= 0.0 so falsified priors never receive positive gain
    gain_pkt = _certainty_to_attention_gain(
        0.0,
        direct_u=0.0,
        direct_tier="SOLVER_REFUTED",
        falsified=True,
        refuted_prior=True,
    )

    return {
        "archive_node_id": archive_node_id,
        "node_id": node_id,
        "falsifier_node_id": src_id,
        "archived": True,
        "rung0_protected": False,
        "archive_path": archive_path_str,
        "edge_bound": edge_bound,
        "connector_bound": connector_bound,
        "vault_falsified": vault_falsified,
        "circuit_falsified": circuit_falsified,
        "attention_gain": gain_pkt["gain"],
        "log_gain": gain_pkt["log_gain"],
        "excluded_latent_ids": excluded_latent_ids,
        "record": record,
    }


# ---------------------------------------------------------------------------
# M3B-vs-M3C Conflict Preservation (CONFLICT_FLAGGED_M3B_VS_M3C)
# ---------------------------------------------------------------------------

@dataclass
class ModuleConflictReport:
    """Structured conflict record when M3B implementation disagrees with an M3C test expectation."""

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


def _spec_attr(spec: Any, key: str, default: Any = None) -> Any:
    if isinstance(spec, dict):
        return spec.get(key, default)
    return getattr(spec, key, default)


def _find_io_cases_assign(tree: ast.AST) -> Optional[Tuple[ast.AST, ast.List]]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "IO_CASES":
                    if isinstance(node.value, ast.List):
                        return node, node.value
    return None


def _extract_m3c_test_excerpt(test_code: str, failure: Any) -> str:
    src = str(test_code or "").strip()
    if not src:
        return ""
    tname = str(_spec_attr(failure, "test_name", "") or "")
    sym = str(_spec_attr(failure, "target_symbol", "") or "")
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


def is_non_crashing_value_mismatch(failures: Sequence[Any]) -> bool:
    """Return True iff `failures` is non-empty and every failure is an assertion/exception mismatch."""
    return bool(failures) and all(
        str(_spec_attr(f, "error_type", "") or "")
        in ("AssertionError", "ExpectedExceptionMissing")
        for f in failures
    )


def build_conflict_reports(
    node: Any,
    failures: Sequence[Any],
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
        tname = str(_spec_attr(f, "test_name", "") or "")
        observed_exc = _spec_attr(f, "observed_exc", None)
        observed = _spec_attr(f, "observed", None)
        expected_exc = _spec_attr(f, "expected_exc", None)
        expected = _spec_attr(f, "expected", None)
        message = _spec_attr(f, "message", "")
        tb = _spec_attr(f, "traceback", "")
        target_symbol = str(_spec_attr(f, "target_symbol", "") or "")
        error_type = str(_spec_attr(f, "error_type", "") or "AssertionError")

        is_io_case = tname.startswith("IO_CASES[")
        if is_io_case:
            m3b_actual = observed_exc if observed_exc is not None else observed
            m3c_expected = expected_exc if expected_exc is not None else expected
        else:
            m3b_actual = (
                observed_exc
                if observed_exc is not None
                else (observed if observed is not None else message)
            )
            m3c_expected = (
                expected_exc
                if expected_exc is not None
                else (expected if expected is not None else message)
            )

        excerpt = _extract_m3c_test_excerpt(test_code, f)
        if not excerpt:
            fallback_src = str(test_code or raw_trace or message or m3c_expected or "").strip()
            excerpt = fallback_src[:400]

        reports.append(
            ModuleConflictReport(
                node_id=node_id,
                node_name=fallback_name or target_symbol,
                spec_summary=spec_summary,
                m3b_actual=m3b_actual,
                m3c_expected=m3c_expected,
                m3c_test_excerpt=excerpt,
                m4_raw_trace=str(tb or raw_trace or message or "")[:800],
                error_type=error_type,
                test_name=tname,
                status="CONFLICT_FLAGGED_M3B_VS_M3C",
            )
        )
    return reports


def record_m3b_vs_m3c_conflict(
    node: Any,
    failures: Sequence[Any],
    *,
    circuit: Optional[Any] = None,
    connector_registry: Optional[Any] = None,
    test_code: str = "",
    raw_trace: str = "",
    test_source: str = "m3c",
) -> List[Dict[str, Any]]:
    """Preserve non-crashing M3B-vs-M3C value mismatches as first-class RCG conflict nodes/edges."""
    if str(test_source or "").strip() != "m3c":
        return []
    if not is_non_crashing_value_mismatch(failures):
        return []

    reports = build_conflict_reports(
        node,
        failures,
        test_code=test_code,
        raw_trace=raw_trace,
    )
    report_dicts = [r.to_dict() for r in reports]
    if not report_dicts:
        return []

    node_id = str(
        _spec_attr(node, "node_id", "")
        or _spec_attr(node, "name", "")
        or "unknown_node"
    )
    node_slug = _slugify_rcg_id(node_id)
    conflict_node_id = f"@rcg/conflict/{node_slug}"
    m3c_node_id = f"@rcg/m3c_test/{node_slug}"

    if circuit is not None:
        m3b_hdr = _ensure_circuit_node(
            circuit,
            node_id,
            designation="node",
            certainty=0.50,
            mismatch_tension=0.75,
            status="partial",
            metadata={"conflict_status": "CONFLICT_FLAGGED_M3B_VS_M3C"},
        )
        if m3b_hdr is not None and not bool(getattr(m3b_hdr, "is_sacred_rung0", False)):
            if hasattr(m3b_hdr, "mismatch_tension"):
                m3b_hdr.mismatch_tension = max(float(m3b_hdr.mismatch_tension), 0.75)
            if hasattr(circuit, "maybe_differentiate"):
                circuit.maybe_differentiate(node_id)

        _ensure_circuit_node(
            circuit,
            m3c_node_id,
            designation="co_node",
            certainty=0.50,
            mismatch_tension=0.75,
            status="partial",
            metadata={
                "test_source": "m3c",
                "conflict_status": "CONFLICT_FLAGGED_M3B_VS_M3C",
                "m3c_test_excerpt": report_dicts[0]["m3c_test_excerpt"],
            },
        )

        conflict_hdr = _ensure_circuit_node(
            circuit,
            conflict_node_id,
            designation="co_node",
            certainty=0.50,
            mismatch_tension=0.75,
            status="partial",
            metadata={
                "status": "CONFLICT_FLAGGED_M3B_VS_M3C",
                "conflict_status": "CONFLICT_FLAGGED_M3B_VS_M3C",
                "reports": report_dicts,
                "needs_reevaluation": True,
                "disputed": True,
                "verdict_note": "CONFLICT_FLAGGED_M3B_VS_M3C",
            },
        )
        if conflict_hdr is not None and hasattr(circuit, "maybe_differentiate"):
            circuit.maybe_differentiate(conflict_node_id)

        if hasattr(circuit, "add_edge"):
            edge_meta = {
                "connector_id": "@rcg/connector/m3b_vs_m3c_conflict",
                "archetype_slug": "m3b_vs_m3c_conflict",
                "relation": "m3b_vs_m3c_conflict",
                "conflict_status": "CONFLICT_FLAGGED_M3B_VS_M3C",
            }
            circuit.add_edge(node_id, conflict_node_id, edge_type="falsifies", weight=1.0, metadata=edge_meta)
            circuit.add_edge(m3c_node_id, conflict_node_id, edge_type="falsifies", weight=1.0, metadata=edge_meta)
            circuit.add_edge(m3c_node_id, node_id, edge_type="falsifies", weight=1.0, metadata=edge_meta)

    if connector_registry is not None:
        for src_ep, dst_ep in (
            (node_id, conflict_node_id),
            (m3c_node_id, conflict_node_id),
            (m3c_node_id, node_id),
        ):
            _bind_connector_archetype(
                connector_registry,
                "m3b_vs_m3c_conflict",
                src_ep,
                dst_ep,
                circuit_edge_type="falsifies",
                semantic_rule="Preserves first-class epistemic disagreement between M3B code and M3C test.",
                transformation_contract="m3b_vs_m3c_value_mismatch -> conflict_flagged_m3b_vs_m3c",
                default_source_kind="negative_constraint",
                pyramid_weight=1.0,
                instance_payload_ref=conflict_node_id,
            )

    return report_dicts
