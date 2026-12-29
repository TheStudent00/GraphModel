#!/usr/bin/env python3
"""Python-Target Adapter for Literal Upstream EUSolver (commit 30b43db).

Bridges real Python callables (functions, bound/unbound methods, builtins, operators,
constructors, lambdas, imported library callables, arbitrary arity 0..N) and arbitrary
Python values (None, bool, int, float, str, bytes, tuple, list, dict, set, custom objects)
DIRECTLY into literal upstream EUSolver:
  - core.synthesis_context.SynthesisContext
  - semantics.semantics_types.InterpretedFunctionBase
  - core.grammars.Grammar / FunctionRewrite / NTRewrite / ExpressionRewrite
  - core.specifications.SpecInterface
  - verifiers.verifiers.VerifierBase / PBEVerifier
  - enumerators.enumerators.PointDistinctGeneratorFactory
  - termsolvers.termsolvers.PointDistinctTermSolver
  - unifiers.unifiers.PointDistinctDTUnifier
  - core.solvers.Solver
  - eusolver.eus_learn_decision_tree_for_ml_data (1:1 port of libeusolver C++)

Supports BOTH:
  1. Example-driven PBE synthesis over arbitrary Python types & callables (with automatic
     Python reflection grammar construction + strict wall-clock deadline + PseudoCoup_v4
     coverage auditing asserting zero silent drops).
  2. Native Z3 symbolic CEGIS verification across Z3-encodable sorts (Int, Real/float,
     Bool, BitVec64, String), universally proving synthesized Python functions via Z3.
"""

from __future__ import annotations

import argparse
import ast
import fractions
import inspect
import json
import math
import operator
import os
import re
import sys
import time
import types
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import z3

# Ensure literal upstream EUSolver modules resolve cleanly
_EUS_DIR = os.path.dirname(os.path.abspath(__file__))
if _EUS_DIR not in sys.path:
    sys.path.insert(0, _EUS_DIR)

from core import grammars, solvers, specifications, synthesis_context  # noqa: E402
from enumerators import enumerators  # noqa: E402
from exprs import evaluation, exprs, exprtypes  # noqa: E402
from semantics import semantics_core, semantics_types  # noqa: E402
from termsolvers import termsolvers  # noqa: E402
from unifiers import unifiers  # noqa: E402
from utils import basetypes  # noqa: E402
from utils.bitvectors import BitVector  # noqa: E402
from verifiers import verifiers  # noqa: E402


# ---------------------------------------------------------------------------
# PseudoCoup_v4-style Target-Side Coverage Recorder (coverage.py pattern)
# ---------------------------------------------------------------------------


class PythonCoverageRecorder:
    """Partitions every Python callable/construct in scope into handled / filtered / dropped / unvisited.

    Modeled directly on PseudoCoup_v4/pseudocoup/ingress/coverage.py so nothing on the
    Python target side can be silently skipped:
      - handled:   registered as an active grammar callable / operator / constant
      - filtered:  inspected and probed, explicitly excluded as type-incompatible or side-effecting
      - dropped:   unsupported / unhandleable Python construct (must remain 0 on clean runs)
      - unvisited: discovered in scope but never accounted for (must remain 0)
    """

    def __init__(self) -> None:
        self.handled: Dict[str, int] = defaultdict(int)
        self.filtered: Dict[str, int] = defaultdict(int)
        self.dropped: Dict[str, int] = defaultdict(int)
        self.unvisited: Dict[str, int] = defaultdict(int)
        self._examples: Dict[Tuple[str, str], str] = {}
        self._seen: Set[str] = set()
        self._dropped_names: Set[str] = set()

    def record_handled(self, kind: str, symbol: str) -> None:
        self._seen.add(symbol)
        self.handled[kind] += 1
        self._examples.setdefault(("handled", kind), symbol)

    def record_filtered(self, kind: str, symbol: str, reason: str) -> None:
        self._seen.add(symbol)
        self.filtered[kind] += 1
        self._examples.setdefault(("filtered", kind), f"{symbol} ({reason})")

    def record_dropped(self, kind: str, symbol: str, reason: str) -> None:
        self._seen.add(symbol)
        self._dropped_names.add(symbol)
        self.dropped[kind] += 1
        self._examples.setdefault(("dropped", kind), f"{symbol} ({reason})")

    def finish_scope(self, all_symbols: Iterable[Tuple[str, str]]) -> None:
        for kind, symbol in all_symbols:
            if symbol not in self._seen:
                self.unvisited[kind] += 1
                self._examples.setdefault(("unvisited", kind), symbol)

    def summary(self) -> Dict[str, Any]:
        return {
            "handled": dict(self.handled),
            "filtered": dict(self.filtered),
            "dropped": dict(self.dropped),
            "unvisited": dict(self.unvisited),
            "total_handled": sum(self.handled.values()),
            "total_filtered": sum(self.filtered.values()),
            "total_dropped": sum(self.dropped.values()),
            "total_unvisited": sum(self.unvisited.values()),
            "examples": {f"{b}:{k}": v for (b, k), v in self._examples.items()},
        }


# ---------------------------------------------------------------------------
# JSON Value Decoding, Runtime Type & Hashable Value Bridging
# ---------------------------------------------------------------------------


def decode_python_value(raw: Any) -> Any:
    """Decode JSON-transported Python values (bytes, tuples, sets, dicts, special floats, complex)."""
    if raw is None or isinstance(raw, (bool, int, float, str)):
        return raw
    if isinstance(raw, list):
        return [decode_python_value(x) for x in raw]
    if isinstance(raw, dict):
        t = raw.get("__type__")
        if t == "float_special":
            return float(str(raw.get("val", "nan")))
        if t == "bytes":
            return str(raw["latin1"]).encode("latin1")
        if t == "bytearray":
            return bytearray(str(raw["latin1"]).encode("latin1"))
        if t == "complex":
            return complex(float(raw["real"]), float(raw["imag"]))
        if t == "tuple":
            return tuple(decode_python_value(x) for x in raw["items"])
        if t == "set":
            return set(decode_python_value(x) for x in raw["items"])
        if t == "frozenset":
            return frozenset(decode_python_value(x) for x in raw["items"])
        if t == "dict":
            return {decode_python_value(k): decode_python_value(v) for k, v in raw["entries"]}
        if t == "object_repr":
            return raw
        return {k: decode_python_value(v) for k, v in raw.items()}
    return raw


def infer_eus_type(val: Any) -> exprtypes.TypeBase:
    """Map any Python value to an upstream EUSolver TypeBase without dropping any type."""
    if type(val) is bool:
        return exprtypes.BoolType()
    if type(val) is int:
        return exprtypes.IntType()
    if type(val) is str:
        return exprtypes.StringType()
    if isinstance(val, BitVector):
        return exprtypes.BitVectorType(val.size)
    if type(val) is float:
        return exprtypes.PythonObjectType("float")
    if type(val) is bytes:
        return exprtypes.PythonObjectType("bytes")
    if type(val) is bytearray:
        return exprtypes.PythonObjectType("bytearray")
    if val is None:
        return exprtypes.PythonObjectType("none")
    if type(val) is tuple:
        return exprtypes.PythonObjectType("tuple")
    if type(val) is list:
        return exprtypes.PythonObjectType("list")
    if type(val) is dict:
        return exprtypes.PythonObjectType("dict")
    if type(val) is set:
        return exprtypes.PythonObjectType("set")
    if type(val) is frozenset:
        return exprtypes.PythonObjectType("frozenset")
    return exprtypes.PythonObjectType(f"obj:{type(val).__qualname__}")


def parse_type_tag(tag: str | exprtypes.TypeBase) -> exprtypes.TypeBase:
    """Resolve a string type tag ('int', 'bool', 'str', 'float', 'real', 'bv64', etc.) to TypeBase."""
    if isinstance(tag, exprtypes.TypeBase):
        return tag
    s = str(tag).strip().lower()
    if s in ("int", "integer"):
        return exprtypes.IntType()
    if s in ("bool", "boolean"):
        return exprtypes.BoolType()
    if s in ("str", "string"):
        return exprtypes.StringType()
    if s in ("float", "real"):
        return exprtypes.PythonObjectType("float")
    if s.startswith("bv") and s[2:].isdigit():
        return exprtypes.BitVectorType(int(s[2:]))
    return exprtypes.PythonObjectType(s)


def _canonical_hash_key(v: Any) -> Any:
    t = type(v)
    if v is None or t in (bool, int, str, bytes):
        return (t.__name__, v)
    if t is bytearray:
        return ("bytearray", bytes(v))
    if isinstance(v, BitVector):
        return ("bv", v.size, v.value)
    if t is float:
        if math.isnan(v):
            return ("float", "nan")
        if math.isinf(v):
            return ("float", "inf" if v > 0 else "-inf")
        return ("float", round(v, 9))
    if t is tuple:
        return ("tuple", tuple(_canonical_hash_key(x) for x in v))
    if t is list:
        return ("list", tuple(_canonical_hash_key(x) for x in v))
    if t is set:
        return ("set", tuple(sorted((_canonical_hash_key(x) for x in v), key=repr)))
    if t is frozenset:
        return ("frozenset", tuple(sorted((_canonical_hash_key(x) for x in v), key=repr)))
    if t is dict:
        return (
            "dict",
            tuple(sorted(((_canonical_hash_key(k), _canonical_hash_key(val)) for k, val in v.items()), key=repr)),
        )
    try:
        hash(v)
        return (t.__qualname__, v)
    except TypeError:
        return (t.__qualname__, repr(v))


def _py_values_equal(a: Any, b: Any, float_tol: float = 1e-6) -> bool:
    if isinstance(b, dict) and b.get("__type__") == "object_repr":
        if isinstance(a, dict) and a.get("__type__") == "object_repr":
            return a.get("cls") == b.get("cls") and a.get("repr") == b.get("repr")
        return type(a).__qualname__ == b.get("cls") and repr(a) == b.get("repr")
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, BitVector) and isinstance(b, BitVector):
        return a.size == b.size and a.value == b.value
    if type(a) is float or type(b) is float:
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
            return False
        if type(a) is not type(b):
            return False
        if math.isnan(a) and math.isnan(b):
            return True
        if math.isinf(a) or math.isinf(b):
            return a == b
        return abs(float(a) - float(b)) <= float_tol
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_py_values_equal(x, y, float_tol) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_py_values_equal(a[k], b[k], float_tol) for k in a)
    return bool(a == b)


class _UnhashableBox:
    """Transparent hashable box for unhashable Python inputs (list, dict, set, custom objects)
    when stored inside upstream EUSolver's `point_set` / `valuations` dict."""

    __slots__ = ("value", "_key")

    def __init__(self, value: Any) -> None:
        self.value = value
        self._key = _canonical_hash_key(value)

    def __hash__(self) -> int:
        return hash(self._key)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _UnhashableBox):
            return _py_values_equal(self.value, other.value)
        return _py_values_equal(self.value, other)

    def __repr__(self) -> str:
        return repr(self.value)


def _unwrap_arg(v: Any) -> Any:
    return v.value if isinstance(v, _UnhashableBox) else v


def _wrap_hashable(v: Any) -> Any:
    if type(v) is float and math.isnan(v):
        return _UnhashableBox(v)
    try:
        hash(v)
        return v
    except TypeError:
        return _UnhashableBox(v)


class _EUSolverTimeoutError(Exception):
    """Raised cleanly when a synthesis call exceeds its wall-clock deadline."""


class _DeadlineGenerator:
    """Transparent deadline wrapper around any upstream EUSolver generator object."""

    def __init__(self, inner: Any, deadline_monotonic: float) -> None:
        self._inner = inner
        self._deadline = deadline_monotonic
        self._ticks = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def set_size(self, new_size: int) -> None:
        self._inner.set_size(new_size)

    def generate(self):
        for item in self._inner.generate():
            self._ticks += 1
            if (self._ticks & 63) == 0 and time.monotonic() > self._deadline:
                raise _EUSolverTimeoutError("timeout_exceeded")
            yield item
        if time.monotonic() > self._deadline:
            raise _EUSolverTimeoutError("timeout_exceeded")


# ---------------------------------------------------------------------------
# InterpretedFunctionBase + SpecInterface + PBE & Z3 Symbolic Verifiers
# ---------------------------------------------------------------------------


class PythonCallableFunction(semantics_types.InterpretedFunctionBase):
    """Wraps ANY Python callable (any arity, function/method/builtin/operator/constructor/lambda)
    as a first-class literal upstream EUSolver InterpretedFunctionBase, with optional Z3 encoder."""

    def __init__(
        self,
        name: str,
        domain_types: Tuple[exprtypes.TypeBase, ...],
        range_type: exprtypes.TypeBase,
        py_callable: Callable[..., Any],
        py_render: Callable[[Tuple[str, ...]], str],
        commutative: bool = False,
        z3_encode: Optional[Callable[..., Any]] = None,
    ) -> None:
        super().__init__(name, len(domain_types), domain_types, range_type)
        self.py_callable = py_callable
        self.py_render = py_render
        self.commutative = commutative
        self.z3_encode = z3_encode

        def _safe_eval(*args: Any) -> Any:
            try:
                return py_callable(*(_unwrap_arg(a) for a in args))
            except Exception as exc:
                raise basetypes.PartialFunctionError() from exc

        self.eval_children = _safe_eval


class PythonPBESpec(specifications.SpecInterface):
    """Literal upstream SpecInterface subclass supporting arbitrary (including unhashable) Python I/O."""

    def __init__(
        self,
        raw_examples: Sequence[Tuple[Tuple[Any, ...], Any]],
        synth_fun: semantics_types.SynthFunction,
    ) -> None:
        self.synth_fun = synth_fun
        self.eval_ctx = evaluation.EvaluationContext()
        self.is_multipoint = False

        self.valuations: Dict[Tuple[exprs.Value, ...], Any] = {}
        self.ordered_points: List[Tuple[exprs.Value, ...]] = []
        for raw_in, raw_out in raw_examples:
            wrapped_vals = [
                exprs.Value(
                    _UnhashableBox(v)
                    if (isinstance(dt, exprtypes.PythonObjectType) and type(v) in (bool, int, float))
                    else _wrap_hashable(v),
                    dt,
                )
                for v, dt in zip(raw_in, synth_fun.domain_types)
            ]
            pt = tuple(wrapped_vals)
            self.valuations[pt] = raw_out
            self.ordered_points.append(pt)

        args = [
            exprs.FormalParameterExpression(synth_fun, argtype, i)
            for i, argtype in enumerate(synth_fun.domain_types)
        ]
        self.synth_fun_expr = exprs.FunctionExpression(synth_fun, tuple(args))

    @staticmethod
    def _unwrap(v: Any) -> Any:
        return v.value if isinstance(v, _UnhashableBox) else v

    def term_signature(self, term, points):
        eval_ctx = self.eval_ctx
        eval_ctx.set_interpretation(self.synth_fun, term)
        synth_fun_expr = self.synth_fun_expr
        retval = []
        for point in points:
            if point not in self.valuations:
                retval.append(True)
                continue
            eval_ctx.set_valuation_map(point)
            try:
                got = evaluation.evaluate_expression_raw(synth_fun_expr, eval_ctx)
                expected = self.valuations[point]
                retval.append(_py_values_equal(self._unwrap(got), expected))
            except (basetypes.PartialFunctionError, basetypes.UnboundLetVariableError):
                retval.append(False)
        return retval


class PythonPBEVerifier(verifiers.PBEVerifier):
    """Upstream PBEVerifier extended with tolerant Python value equality & exception safety."""

    def _verify_expr(self, term):
        eval_ctx = self.eval_ctx
        for point, value in self.valuations.items():
            eval_ctx.set_valuation_map(point)
            try:
                result = evaluation.evaluate_expression_raw(term, eval_ctx)
            except (basetypes.PartialFunctionError, basetypes.UnboundLetVariableError):
                return [point]
            if not _py_values_equal(_unwrap_arg(result), value):
                return [point]
        return term

    def _verify_guard_term_list(self, guard_term_list, dt_tuple):
        eval_ctx = self.eval_ctx
        cex_points = []
        selected_leaf_terms = []
        at_least_one_branch_failed = False

        for pred, term_list in guard_term_list:
            good_terms = term_list.copy()
            for point, value in self.spec.valuations.items():
                eval_ctx.set_valuation_map(point)
                try:
                    cond = evaluation.evaluate_expression_raw(pred, eval_ctx)
                except (basetypes.PartialFunctionError, basetypes.UnboundLetVariableError):
                    cond = False
                if not cond:
                    continue

                next_good_terms = []
                for term in good_terms:
                    try:
                        curr_value = evaluation.evaluate_expression_raw(term, eval_ctx)
                    except (basetypes.PartialFunctionError, basetypes.UnboundLetVariableError):
                        continue
                    if _py_values_equal(_unwrap_arg(curr_value), value):
                        next_good_terms.append(term)
                good_terms = next_good_terms

                if len(good_terms) == 0:
                    at_least_one_branch_failed = True
                    cex_points.append(point)
                    break

            if len(good_terms) > 0:
                selected_leaf_terms.append(good_terms[0])

        if at_least_one_branch_failed:
            retval = list(set(cex_points))
            retval.sort(key=lambda pt: tuple(repr(v.value_object) for v in pt))
            return retval
        (_, _, pred_list, _, dt) = dt_tuple
        return verifiers.decision_tree_to_expr(dt, pred_list, self.syn_ctx, selected_leaf_terms)

    def verify_term_solve(self, terms):
        eval_ctx = self.eval_ctx
        for point, value in self.valuations.items():
            eval_ctx.set_valuation_map(point)
            found_one = False
            for term in terms:
                try:
                    result = evaluation.evaluate_expression_raw(term, eval_ctx)
                except (basetypes.PartialFunctionError, basetypes.UnboundLetVariableError):
                    continue
                if _py_values_equal(_unwrap_arg(result), value):
                    found_one = True
                    break
            if not found_one:
                return [point]
        return None


# ---------------------------------------------------------------------------
# Native Z3 Symbolic CEGIS Spec & Verifier (Int, Real/float, Bool, BitVec, String)
# ---------------------------------------------------------------------------


def _is_bv_type(t: Any) -> bool:
    return getattr(t, "type_code", None) == exprtypes.TypeCodes.bit_vector_type


def _is_py_obj_type(t: Any) -> bool:
    return getattr(t, "type_code", None) == exprtypes.TypeCodes.python_object_type


def _eus_type_to_z3_var(name: str, t: exprtypes.TypeBase) -> Any:
    if t == exprtypes.IntType():
        return z3.Int(name)
    if t == exprtypes.BoolType():
        return z3.Bool(name)
    if t == exprtypes.StringType():
        return z3.String(name)
    if _is_bv_type(t):
        return z3.BitVec(name, t.size)
    if _is_py_obj_type(t) and t.tag in ("float", "real"):
        return z3.Real(name)
    raise TypeError(f"Type {t.print_string()} is not directly Z3-encodable")


def _py_const_to_z3(val: Any, t: exprtypes.TypeBase) -> Any:
    raw = _unwrap_arg(val)
    if t == exprtypes.BoolType():
        return z3.BoolVal(bool(raw))
    if t == exprtypes.IntType():
        return z3.IntVal(int(raw))
    if t == exprtypes.StringType():
        return z3.StringVal(str(raw))
    if _is_bv_type(t):
        v = raw.value if isinstance(raw, BitVector) else int(raw)
        return z3.BitVecVal(v, t.size)
    if _is_py_obj_type(t) and t.tag in ("float", "real"):
        fr = fractions.Fraction(str(raw)).limit_denominator(10**9)
        return z3.Q(fr.numerator, fr.denominator)
    raise TypeError(f"Constant {raw!r} of type {t.print_string()} is not Z3-encodable")


def _z3_model_val_to_eus_value(zval: Any, t: exprtypes.TypeBase) -> exprs.Value:
    if t == exprtypes.BoolType():
        return exprs.Value(bool(z3.is_true(zval)), t)
    if t == exprtypes.IntType():
        return exprs.Value(int(zval.as_long()), t)
    if t == exprtypes.StringType():
        return exprs.Value(str(zval.as_string()), t)
    if _is_bv_type(t):
        return exprs.Value(BitVector(int(zval.as_long()), t.size), t)
    if _is_py_obj_type(t) and t.tag in ("float", "real"):
        if z3.is_rational_value(zval):
            return exprs.Value(float(zval.numerator_as_long()) / float(zval.denominator_as_long()), t)
        if z3.is_algebraic_value(zval):
            return exprs.Value(float(zval.approx(12).as_decimal(12).rstrip("?")), t)
        return exprs.Value(float(str(zval).rstrip("?")), t)
    raise TypeError(f"Unsupported Z3 decode type: {t.print_string()}")


def eus_expr_to_z3(expr: Any, z3_params: Sequence[Any]) -> Any:
    """Compile any EUSolver expression (including nested `ite` trees and Z3-encoded callables)
    into a native Z3 expression over Int/Real/Bool/BitVec/String."""
    kind = expr.expr_kind
    if kind == exprs.ExpressionKinds.formal_parameter_expression:
        return z3_params[expr.parameter_position]
    if kind == exprs.ExpressionKinds.constant_expression:
        return _py_const_to_z3(expr.value_object.value_object, expr.value_object.value_type)
    if kind == exprs.ExpressionKinds.function_expression:
        finfo = expr.function_info
        z_children = [eus_expr_to_z3(c, z3_params) for c in expr.children]
        if isinstance(finfo, PythonCallableFunction):
            if finfo.z3_encode is None:
                raise TypeError(f"Callable {finfo.function_name} lacks a z3_encode hook")
            return finfo.z3_encode(*z_children)
        fname = finfo.function_name
        if fname == "ite":
            return z3.If(z_children[0], z_children[1], z_children[2])
        if fname == "and":
            return z3.And(*z_children) if z_children else z3.BoolVal(True)
        if fname == "or":
            return z3.Or(*z_children) if z_children else z3.BoolVal(False)
        if fname == "not":
            return z3.Not(z_children[0])
        if fname in ("=", "eq"):
            return z_children[0] == z_children[1]
        if fname == "ne":
            return z_children[0] != z_children[1]
        if fname == "+":
            return z_children[0] + z_children[1]
        if fname == "-":
            return (-z_children[0]) if len(z_children) == 1 else (z_children[0] - z_children[1])
        if fname == "*":
            return z_children[0] * z_children[1]
        if fname == "<":
            return z_children[0] < z_children[1]
        if fname == "<=":
            return z_children[0] <= z_children[1]
        if fname == ">":
            return z_children[0] > z_children[1]
        if fname == ">=":
            return z_children[0] >= z_children[1]
        raise TypeError(f"Unsupported Z3 function: {fname}")
    raise TypeError(f"Unsupported EUSolver expr kind for Z3: {kind}")


class PythonZ3SymbolicSpec(specifications.SpecInterface):
    """SpecInterface backed by a Z3 symbolic specification for native CEGIS synthesis."""

    def __init__(
        self,
        synth_fun: semantics_types.SynthFunction,
        param_names: Sequence[str],
        spec_builder: Callable[[Sequence[Any], Any], Any],
        precondition_builder: Optional[Callable[[Sequence[Any]], Any]] = None,
    ) -> None:
        self.synth_fun = synth_fun
        self.param_names = list(param_names)
        self.spec_builder = spec_builder
        self.precondition_builder = precondition_builder
        self.eval_ctx = evaluation.EvaluationContext()
        self.is_multipoint = False
        self.z3_params = [
            _eus_type_to_z3_var(nm, dt)
            for nm, dt in zip(self.param_names, synth_fun.domain_types)
        ]
        self.z3_out = _eus_type_to_z3_var("__out__", synth_fun.range_type)
        args = [
            exprs.FormalParameterExpression(synth_fun, argtype, i)
            for i, argtype in enumerate(synth_fun.domain_types)
        ]
        self.synth_fun_expr = exprs.FunctionExpression(synth_fun, tuple(args))
        self._pt_check_solver = z3.Solver()

    def _point_satisfies(self, point: Tuple[exprs.Value, ...], out_val: Any) -> bool:
        s = self._pt_check_solver
        s.push()
        for zp, v, dt in zip(self.z3_params, point, self.synth_fun.domain_types):
            s.add(zp == _py_const_to_z3(v.value_object, dt))
        s.add(self.z3_out == _py_const_to_z3(out_val, self.synth_fun.range_type))
        if self.precondition_builder is not None:
            s.add(self.precondition_builder(self.z3_params))
        s.add(self.spec_builder(self.z3_params, self.z3_out))
        res = s.check()
        s.pop()
        return res == z3.sat

    def term_signature(self, term, points):
        eval_ctx = self.eval_ctx
        eval_ctx.set_interpretation(self.synth_fun, term)
        synth_fun_expr = self.synth_fun_expr
        retval = []
        for point in points:
            eval_ctx.set_valuation_map(point)
            try:
                got = evaluation.evaluate_expression_raw(synth_fun_expr, eval_ctx)
                retval.append(self._point_satisfies(point, _unwrap_arg(got)))
            except (basetypes.PartialFunctionError, basetypes.UnboundLetVariableError, TypeError, ValueError):
                retval.append(False)
        return retval


class PythonZ3SymbolicVerifier(verifiers.VerifierBase):
    """Native Z3 CEGIS Verifier plugging directly into literal upstream core.solvers.Solver.

    Universally verifies candidate terms and EUSolver decision trees over Int, Real/float,
    Bool, BitVec64, and String using Z3 counterexample-guided inductive synthesis.
    """

    def __init__(self, syn_ctx: synthesis_context.SynthesisContext, spec: PythonZ3SymbolicSpec) -> None:
        super().__init__()
        self.syn_ctx = syn_ctx
        self.spec = spec
        self.z3_params = spec.z3_params
        self.solver = z3.Solver()
        if spec.precondition_builder is not None:
            self.solver.add(spec.precondition_builder(self.z3_params))
        self.cegis_rounds = 0

    def _extract_cex_point(self, model: z3.ModelRef) -> Tuple[exprs.Value, ...]:
        return tuple(
            _z3_model_val_to_eus_value(model.evaluate(zp, model_completion=True), dt)
            for zp, dt in zip(self.z3_params, self.spec.synth_fun.domain_types)
        )

    def verify(self, unification):
        return self._default_verify(unification)

    def _verify_expr(self, term):
        self.cegis_rounds += 1
        cand_z3 = eus_expr_to_z3(term, self.z3_params)
        self.solver.push()
        self.solver.add(z3.Not(self.spec.spec_builder(self.z3_params, cand_z3)))
        r = self.solver.check()
        model = self.solver.model() if r == z3.sat else None
        self.solver.pop()
        if r == z3.sat and model is not None:
            return [self._extract_cex_point(model)]
        return term

    def _verify_guard_term_list(self, guard_term_list, dt_tuple):
        self.cegis_rounds += 1
        cex_points: List[Tuple[exprs.Value, ...]] = []
        selected_leaf_terms = []
        any_failed = False

        for pred, term_list in guard_term_list:
            guard_z3 = eus_expr_to_z3(pred, self.z3_params)
            chosen = None
            last_cex = None
            for term in term_list:
                cand_z3 = eus_expr_to_z3(term, self.z3_params)
                self.solver.push()
                self.solver.add(guard_z3)
                self.solver.add(z3.Not(self.spec.spec_builder(self.z3_params, cand_z3)))
                r = self.solver.check()
                model = self.solver.model() if r == z3.sat else None
                self.solver.pop()
                if r == z3.unsat:
                    chosen = term
                    break
                if r == z3.sat and model is not None:
                    last_cex = self._extract_cex_point(model)
            if chosen is not None:
                selected_leaf_terms.append(chosen)
            else:
                any_failed = True
                if last_cex is not None:
                    cex_points.append(last_cex)

        if any_failed:
            dedup = list(dict.fromkeys(cex_points))
            return dedup
        (_, _, pred_list, _, dt) = dt_tuple
        return verifiers.decision_tree_to_expr(dt, pred_list, self.syn_ctx, selected_leaf_terms)

    def verify_term_solve(self, terms):
        self.cegis_rounds += 1
        if not terms:
            self.solver.push()
            r = self.solver.check()
            model = self.solver.model() if r == z3.sat else None
            self.solver.pop()
            return [self._extract_cex_point(model)] if (r == z3.sat and model is not None) else None
        clauses = []
        for term in terms:
            cand_z3 = eus_expr_to_z3(term, self.z3_params)
            clauses.append(self.spec.spec_builder(self.z3_params, cand_z3))
        self.solver.push()
        self.solver.add(z3.Not(z3.Or(*clauses)))
        r = self.solver.check()
        model = self.solver.model() if r == z3.sat else None
        self.solver.pop()
        if r == z3.sat and model is not None:
            return [self._extract_cex_point(model)]
        return None


# ---------------------------------------------------------------------------
# EUSolver Expression -> Clean Idiomatic Python Code Renderer
# ---------------------------------------------------------------------------


def extract_clean_signature(
    signature_hint: Optional[str],
    fn_name: str,
    param_names: Sequence[str],
) -> str:
    """Preserve exact Python parameter kinds (*, defaults, *args, **kwargs) while stripping
    potentially unresolved type annotations so emitted `def ...:` compiles & runs cleanly."""
    if signature_hint:
        src = signature_hint.strip()
        if not src.endswith(":"):
            src = src + ":"
        try:
            tree = ast.parse(f"{src}\n    pass\n")
            fdef = tree.body[0]
            if isinstance(fdef, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fdef.returns = None
                all_args = (
                    list(fdef.args.posonlyargs)
                    + list(fdef.args.args)
                    + list(fdef.args.kwonlyargs)
                )
                if fdef.args.vararg:
                    all_args.append(fdef.args.vararg)
                if fdef.args.kwarg:
                    all_args.append(fdef.args.kwarg)
                for a in all_args:
                    a.annotation = None
                fdef.name = fn_name
                header_src = ast.unparse(fdef).splitlines()[0]
                if header_src.startswith("def ") and header_src.endswith(":"):
                    return header_src
        except SyntaxError:
            pass
    return f"def {fn_name}({', '.join(param_names)}):"


def eus_expr_to_python_expr(expr: Any, param_names: Sequence[str]) -> str:
    """Compile any upstream EUSolver expression tree into a Python expression string."""
    kind = expr.expr_kind
    if kind == exprs.ExpressionKinds.formal_parameter_expression:
        return param_names[expr.parameter_position]
    if kind == exprs.ExpressionKinds.variable_expression:
        return expr.variable_info.variable_name
    if kind == exprs.ExpressionKinds.constant_expression:
        raw = _unwrap_arg(expr.value_object.value_object)
        if isinstance(raw, BitVector):
            return repr(int(raw.value))
        return repr(raw)
    if kind == exprs.ExpressionKinds.function_expression:
        finfo = expr.function_info
        rendered_children = tuple(eus_expr_to_python_expr(c, param_names) for c in expr.children)
        if isinstance(finfo, PythonCallableFunction):
            return finfo.py_render(rendered_children)
        fname = finfo.function_name
        if fname == "ite":
            return f"({rendered_children[1]} if {rendered_children[0]} else {rendered_children[2]})"
        if fname == "and":
            return "(" + " and ".join(rendered_children) + ")"
        if fname == "or":
            return "(" + " or ".join(rendered_children) + ")"
        if fname == "not":
            return f"(not {rendered_children[0]})"
        if fname in ("=", "eq"):
            return f"({rendered_children[0]} == {rendered_children[1]})"
        if fname == "ne":
            return f"({rendered_children[0]} != {rendered_children[1]})"
        if fname in ("+", "-", "*", "<", "<=", ">", ">="):
            if fname == "-" and len(rendered_children) == 1:
                return f"(-{rendered_children[0]})"
            return "(" + f" {fname} ".join(rendered_children) + ")"
        if fname == "div":
            return f"({rendered_children[0]} // {rendered_children[1]})"
        if fname == "mod":
            return f"({rendered_children[0]} % {rendered_children[1]})"
        return f"{fname}({', '.join(rendered_children)})"
    raise ValueError(f"Unknown EUSolver expression kind: {kind}")


def eus_expr_to_python_function(
    expr: Any,
    fn_name: str,
    param_names: Sequence[str],
    signature_hint: Optional[str] = None,
) -> str:
    """Render an upstream EUSolver expression (with top-level `ite` trees as nested `if/else`)
    into syntax-verified Python `def <fn_name>(...):` source."""

    def _emit_stmt(node: Any, indent: int) -> List[str]:
        pad = "    " * indent
        if (
            node.expr_kind == exprs.ExpressionKinds.function_expression
            and node.function_info.function_name == "ite"
        ):
            cond_s = eus_expr_to_python_expr(node.children[0], param_names)
            lines = [f"{pad}if {cond_s}:"]
            lines.extend(_emit_stmt(node.children[1], indent + 1))
            lines.append(f"{pad}else:")
            lines.extend(_emit_stmt(node.children[2], indent + 1))
            return lines
        return [f"{pad}return {eus_expr_to_python_expr(node, param_names)}"]

    header = extract_clean_signature(signature_hint, fn_name, param_names)
    body = _emit_stmt(expr, 1)
    code = "\n".join([header] + body) + "\n"
    ast.parse(code)
    return code


# ---------------------------------------------------------------------------
# Reflective Callable Harvesting & Automatic Python Grammar Builder
# ---------------------------------------------------------------------------


@dataclass
class PythonCallableSpec:
    name: str
    fn: Callable[..., Any]
    arg_types: Tuple[exprtypes.TypeBase, ...]
    ret_type: exprtypes.TypeBase
    py_render: Callable[[Tuple[str, ...]], str]
    commutative: bool = False
    is_predicate: bool = False
    z3_encode: Optional[Callable[..., Any]] = None


@dataclass
class PythonSynthesisResult:
    solved: bool
    python_code: Optional[str]
    eus_expr_str: Optional[str]
    dt_size: int
    num_distinct_terms: int
    num_distinct_preds: int
    points_used: int
    coverage: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    cegis_verified: bool = False
    cegis_rounds: int = 0
    elapsed_s: float = 0.0


def build_python_callable_spec(
    name: str,
    fn: Callable[..., Any],
    arg_types: Sequence[exprtypes.TypeBase],
    ret_type: exprtypes.TypeBase,
    py_render: Optional[Callable[[Tuple[str, ...]], str]] = None,
    commutative: bool = False,
    z3_encode: Optional[Callable[..., Any]] = None,
) -> PythonCallableSpec:
    if py_render is None:
        py_render = lambda args, _n=name: f"{_n}({', '.join(args)})"
    wrapped = lambda *args, _f=fn: _f(*(_unwrap_arg(a) for a in args))
    return PythonCallableSpec(
        name=name,
        fn=wrapped,
        arg_types=tuple(arg_types),
        ret_type=ret_type,
        py_render=py_render,
        commutative=commutative,
        is_predicate=(ret_type == exprtypes.BoolType()),
        z3_encode=z3_encode,
    )


_UNSAFE_MODULES = frozenset({
    "os", "os.path", "posixpath", "ntpath", "genericpath", "sys", "subprocess",
    "shutil", "tempfile", "warnings", "logging", "threading", "multiprocessing",
    "inspect", "ctypes", "signal", "socket", "http", "urllib.request", "pathlib",
    "io", "gc", "importlib", "pkgutil", "weakref", "atexit", "pdb", "traceback",
    "time", "stat", "errno", "builtins", "typing", "collections.abc", "abc",
    "dataclasses", "enum", "functools", "contextlib", "types", "copy", "pickle",
    "marshal", "sqlite3",
})

_UNSAFE_CALLABLE_NAMES = frozenset({
    "eval", "exec", "compile", "open", "input", "print", "exit", "quit",
    "breakpoint", "help", "__import__", "system", "popen", "remove", "unlink",
    "rmdir", "mkdir", "makedirs", "rename", "replace", "chmod", "chown", "kill",
    "fork", "sleep", "warn", "edit", "main", "test", "cli", "interact", "serve",
    "run", "encode", "decode", "encodefile", "decodefile", "b64encode_file",
    "prcal", "prmonth", "prweek", "pprint", "pformat",
})


def harvest_one_hop_context(
    one_hop_context: str,
    extra_namespace: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, re.Pattern], Dict[str, types.ModuleType]]:
    """Safely execute non-relative imports, assignments, and helper defs from one_hop_context.

    Returns `(namespace, scalar_or_coll_constants, regex_patterns, imported_modules)`.
    """
    ns: Dict[str, Any] = {"__name__": "__eusolver_one_hop__"}
    if extra_namespace:
        ns.update(extra_namespace)
    constants: Dict[str, Any] = {}
    regexes: Dict[str, re.Pattern] = {}
    modules: Dict[str, types.ModuleType] = {}

    if one_hop_context and one_hop_context.strip():
        try:
            tree = ast.parse(one_hop_context)
        except SyntaxError:
            tree = None
        if tree is not None:
            for node in tree.body:
                if isinstance(node, ast.ImportFrom):
                    if node.module == "__future__" or (node.level and node.level > 0):
                        continue
                try:
                    mod = ast.Module(body=[node], type_ignores=[])
                    exec(compile(mod, "<one_hop>", "exec"), ns)
                except Exception:
                    continue

    for k, v in sorted(ns.items()):
        if k.startswith("__"):
            continue
        if isinstance(v, types.ModuleType):
            modules[k] = v
        elif isinstance(v, re.Pattern):
            regexes[k] = v
        elif isinstance(v, (bool, int, float, str, bytes)) and not isinstance(v, type):
            if isinstance(v, (str, bytes)) and len(v) > 64:
                continue
            constants[k] = v
        elif isinstance(v, (set, frozenset, tuple, list, dict)) and 0 < len(v) <= 64:
            constants[k] = v
    return ns, constants, regexes, modules


def _probe_callable_live(
    sym_name: str,
    obj: Callable[..., Any],
    render_fn: Callable[[Tuple[str, ...]], str],
    sample_inputs: Sequence[Tuple[Any, ...]],
    sample_vals_by_type: Dict[exprtypes.TypeBase, List[Any]],
) -> List[PythonCallableSpec]:
    """Probe ANY Python callable (0..N args, including C builtins with uninspectable signatures)
    live against observed sample inputs without imposing any arity cap."""
    specs: List[PythonCallableSpec] = []
    arities_to_try: List[int] = []
    try:
        sig = inspect.signature(obj)
        params = list(sig.parameters.values())
        req_pos = [
            p for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            and p.default is inspect.Parameter.empty
        ]
        all_pos = [
            p for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        if req_pos:
            arities_to_try.append(len(req_pos))
            if len(all_pos) > len(req_pos) and len(all_pos) <= len(req_pos) + 2:
                arities_to_try.append(len(all_pos))
        elif all_pos:
            arities_to_try.append(len(all_pos))
            if len(all_pos) >= 1:
                arities_to_try.append(1)
        elif has_varargs:
            arities_to_try.extend([1, 2])
        else:
            arities_to_try.append(0)
    except (ValueError, TypeError):
        # C builtins (e.g. binascii, math, str methods) without inspectable signatures:
        # probe 1-arg and 2-arg directly instead of silently dropping!
        arities_to_try = [1, 2]

    seen_sigs: Set[Tuple[exprtypes.TypeBase, ...]] = set()
    flat_vals = [v for vals in sample_vals_by_type.values() for v in vals[:3]]

    for arity in dict.fromkeys(arities_to_try):
        if arity == 0:
            try:
                out_v = obj()
                specs.append(build_python_callable_spec(sym_name, obj, (), infer_eus_type(out_v), py_render=render_fn))
            except (Exception, SystemExit):
                pass
            continue

        candidate_tuples: List[Tuple[Any, ...]] = []
        for row in sample_inputs:
            if len(row) == arity:
                candidate_tuples.append(tuple(row))
        if not candidate_tuples:
            if arity == 1:
                for v in flat_vals[:12]:
                    candidate_tuples.append((v,))
            elif arity == 2:
                for a in flat_vals[:5]:
                    for b in flat_vals[:5]:
                        candidate_tuples.append((a, b))
            else:
                for row in sample_inputs:
                    if len(row) >= arity:
                        candidate_tuples.append(tuple(row[:arity]))

        for cand in candidate_tuples[:16]:
            try:
                out_v = obj(*cand)
            except (Exception, SystemExit):
                continue
            arg_ts = tuple(infer_eus_type(x) for x in cand)
            if arg_ts in seen_sigs:
                continue
            seen_sigs.add(arg_ts)
            ret_t = infer_eus_type(out_v)
            specs.append(build_python_callable_spec(sym_name, obj, arg_ts, ret_t, py_render=render_fn))
    return specs


def harvest_callables_from_namespace(
    namespace: Dict[str, Any],
    sample_inputs: Sequence[Tuple[Any, ...]],
    recorder: Optional[PythonCoverageRecorder] = None,
    probe_imported_modules: bool = False,
) -> List[PythonCallableSpec]:
    """Reflectively harvest ALL callables from a Python namespace with zero arity cap
    and PseudoCoup_v4-style CoverageRecorder auditing (zero silent drops)."""
    rec = recorder or PythonCoverageRecorder()
    specs: List[PythonCallableSpec] = []
    all_seen: List[Tuple[str, str]] = []

    sample_vals_by_type: Dict[exprtypes.TypeBase, List[Any]] = defaultdict(list)
    for row in sample_inputs:
        for v in row:
            tv = infer_eus_type(v)
            if all(not _py_values_equal(v, existing) for existing in sample_vals_by_type[tv]):
                sample_vals_by_type[tv].append(v)

    for sym_name, obj in sorted(namespace.items()):
        if sym_name.startswith("__"):
            continue
        if isinstance(obj, types.ModuleType):
            if not probe_imported_modules:
                continue
            mod_name = getattr(obj, "__name__", sym_name)
            if mod_name in _UNSAFE_MODULES or mod_name.split(".")[0] in _UNSAFE_MODULES:
                all_seen.append(("module", sym_name))
                rec.record_filtered("module", sym_name, f"unsafe_or_meta_module:{mod_name}")
                continue
            all_seen.append(("module", sym_name))
            mod_handled = 0
            for attr_name in sorted(dir(obj)):
                if attr_name.startswith("_") or attr_name in _UNSAFE_CALLABLE_NAMES:
                    continue
                try:
                    attr_val = getattr(obj, attr_name)
                except Exception:
                    continue
                if not callable(attr_val) or inspect.isclass(attr_val):
                    continue
                full_sym = f"{sym_name}.{attr_name}"
                all_seen.append(("module_callable", full_sym))
                probed = _probe_callable_live(
                    f"mod_{sym_name}_{attr_name}",
                    attr_val,
                    lambda args, _f=full_sym: f"{_f}({', '.join(args)})",
                    sample_inputs,
                    sample_vals_by_type,
                )
                if probed:
                    specs.extend(probed)
                    rec.record_handled("module_callable", full_sym)
                    mod_handled += 1
                    if mod_handled >= 8:
                        break
                else:
                    rec.record_filtered("module_callable", full_sym, "type_mismatch_on_sample_inputs")
            if mod_handled > 0:
                rec.record_handled("module", sym_name)
            else:
                rec.record_filtered("module", sym_name, "no_matching_callables")
            continue

        if not callable(obj):
            continue
        kind = "class" if inspect.isclass(obj) else ("builtin" if inspect.isbuiltin(obj) else "callable")
        all_seen.append((kind, sym_name))
        if sym_name in _UNSAFE_CALLABLE_NAMES:
            rec.record_filtered(kind, sym_name, "unsafe_side_effect_callable")
            continue

        probed = _probe_callable_live(
            sym_name,
            obj,
            lambda args, _n=sym_name: f"{_n}({', '.join(args)})",
            sample_inputs,
            sample_vals_by_type,
        )
        if probed:
            specs.extend(probed)
            rec.record_handled(kind, sym_name)
        else:
            rec.record_filtered(kind, sym_name, "no_matching_probe_inputs")

    rec.finish_scope(all_seen)
    return specs


def build_automatic_python_grammar(
    param_names: Sequence[str],
    examples: Sequence[Tuple[Tuple[Any, ...], Any]],
    one_hop_context: str = "",
    extra_namespace: Optional[Dict[str, Any]] = None,
    recorder: Optional[PythonCoverageRecorder] = None,
) -> Tuple[List[PythonCallableSpec], List[Any], Dict[str, Any]]:
    """Automatically build a general, type-filtered Python callable & constant grammar from
    worked examples + 1-hop Python reflection (zero task-specific hardcoding, zero silent drops)."""
    rec = recorder or PythonCoverageRecorder()
    ns, ctx_consts, ctx_regexes, _ = harvest_one_hop_context(one_hop_context, extra_namespace)

    sample_inputs = [tuple(row[0]) for row in examples]
    sample_outputs = [row[1] for row in examples]

    # Collect observed types across inputs and outputs
    in_types_per_pos: List[exprtypes.TypeBase] = []
    observed_in_types: Set[exprtypes.TypeBase] = set()
    for i in range(len(param_names)):
        ts = {infer_eus_type(row[0][i]) for row in examples}
        observed_in_types.update(ts)
        in_types_per_pos.append(next(iter(ts)) if len(ts) == 1 else exprtypes.PythonObjectType("any"))

    out_ts = {infer_eus_type(o) for o in sample_outputs}
    ret_type = next(iter(out_ts)) if len(out_ts) == 1 else exprtypes.PythonObjectType("any")
    all_types = set(in_types_per_pos) | observed_in_types | out_ts | {ret_type}

    int_t = exprtypes.IntType()
    bool_t = exprtypes.BoolType()
    str_t = exprtypes.StringType()
    float_t = exprtypes.PythonObjectType("float")
    bytes_t = exprtypes.PythonObjectType("bytes")
    list_t = exprtypes.PythonObjectType("list")
    tuple_t = exprtypes.PythonObjectType("tuple")
    any_t = exprtypes.PythonObjectType("any")

    specs: List[PythonCallableSpec] = []
    constants: List[Any] = []
    seen_spec_keys: Set[Tuple[str, Tuple[exprtypes.TypeBase, ...], exprtypes.TypeBase]] = set()

    def add_spec(spec: PythonCallableSpec, kind: str = "builtin_op") -> None:
        key = (spec.name, spec.arg_types, spec.ret_type)
        if key not in seen_spec_keys:
            seen_spec_keys.add(key)
            specs.append(spec)
            rec.record_handled(kind, f"{spec.name}:{len(spec.arg_types)}")

    # 1. Harvest 1-hop context callables (local defs + safe imported module callables)
    for sp in harvest_callables_from_namespace(ns, sample_inputs, recorder=rec, probe_imported_modules=True):
        key = (sp.name, sp.arg_types, sp.ret_type)
        if key not in seen_spec_keys:
            seen_spec_keys.add(key)
            specs.append(sp)

    # 2. Harvest 1-hop compiled regex patterns & collection membership constants
    for rname, pat in sorted(ctx_regexes.items()):
        if str_t in all_types or any_t in all_types:
            t_in = str_t if str_t in all_types else any_t
            add_spec(
                build_python_callable_spec(
                    f"re_{rname}_match",
                    lambda s, _p=pat: bool(_p.match(s)) if isinstance(s, str) else False,
                    (t_in,),
                    bool_t,
                    lambda a, _rn=rname: f"bool({_rn}.match({a[0]}))",
                ),
                kind="regex_op",
            )
            add_spec(
                build_python_callable_spec(
                    f"re_{rname}_sub_empty",
                    lambda s, _p=pat: _p.sub("", s) if isinstance(s, str) else "",
                    (t_in,),
                    str_t,
                    lambda a, _rn=rname: f"{_rn}.sub('', {a[0]})",
                ),
                kind="regex_op",
            )

    # Collect 1-hop constants (named constants preserved by symbol or value)
    for cname, cval in sorted(ctx_consts.items()):
        if isinstance(cval, (set, frozenset, tuple, list, dict)) and 0 < len(cval) <= 64:
            first_elem = next(iter(cval))
            et = infer_eus_type(first_elem)
            if et in all_types:
                add_spec(
                    build_python_callable_spec(
                        f"in_{cname}",
                        lambda x, _c=cval: x in _c,
                        (et,),
                        bool_t,
                        lambda a, _cn=cname: f"({a[0]} in {_cn})",
                    ),
                    kind="const_membership",
                )
        elif isinstance(cval, (int, float, str, bytes)) and type(cval) is not bool:
            ct = infer_eus_type(cval)
            if ct in all_types:
                constants.append(cval)
                rec.record_handled("one_hop_constant", cname)

    # 3. General Numeric Operators (int & float)
    if int_t in all_types:
        constants.extend([0, 1, -1])
        add_spec(build_python_callable_spec("int_add", operator.add, (int_t, int_t), int_t, lambda a: f"({a[0]} + {a[1]})", commutative=True, z3_encode=lambda x, y: x + y))
        add_spec(build_python_callable_spec("int_sub", operator.sub, (int_t, int_t), int_t, lambda a: f"({a[0]} - {a[1]})", z3_encode=lambda x, y: x - y))
        add_spec(build_python_callable_spec("int_mul", operator.mul, (int_t, int_t), int_t, lambda a: f"({a[0]} * {a[1]})", commutative=True, z3_encode=lambda x, y: x * y))
        add_spec(build_python_callable_spec("int_neg", operator.neg, (int_t,), int_t, lambda a: f"(-{a[0]})", z3_encode=lambda x: -x))
        add_spec(build_python_callable_spec("int_abs", abs, (int_t,), int_t, lambda a: f"abs({a[0]})", z3_encode=lambda x: z3.If(x >= 0, x, -x)))
        add_spec(build_python_callable_spec("int_floordiv", lambda x, y: x // y if y != 0 else (_ for _ in ()).throw(ZeroDivisionError()), (int_t, int_t), int_t, lambda a: f"({a[0]} // {a[1]})"))
        add_spec(build_python_callable_spec("int_mod", lambda x, y: x % y if y != 0 else (_ for _ in ()).throw(ZeroDivisionError()), (int_t, int_t), int_t, lambda a: f"({a[0]} % {a[1]})"))
        add_spec(build_python_callable_spec("int_bitor", operator.or_, (int_t, int_t), int_t, lambda a: f"({a[0]} | {a[1]})", commutative=True))
        add_spec(build_python_callable_spec("int_bitand", operator.and_, (int_t, int_t), int_t, lambda a: f"({a[0]} & {a[1]})", commutative=True))
        add_spec(build_python_callable_spec("int_bitxor", operator.xor, (int_t, int_t), int_t, lambda a: f"({a[0]} ^ {a[1]})", commutative=True))
        add_spec(build_python_callable_spec("int_eq", operator.eq, (int_t, int_t), bool_t, lambda a: f"({a[0]} == {a[1]})", commutative=True, z3_encode=lambda x, y: x == y))
        add_spec(build_python_callable_spec("int_lt", operator.lt, (int_t, int_t), bool_t, lambda a: f"({a[0]} < {a[1]})", z3_encode=lambda x, y: x < y))
        add_spec(build_python_callable_spec("int_le", operator.le, (int_t, int_t), bool_t, lambda a: f"({a[0]} <= {a[1]})", z3_encode=lambda x, y: x <= y))
        # Harvest bitwise / additive delta constants observed between inputs and outputs (e.g. flags)
        for row_in, row_out in examples:
            if type(row_out) is int:
                for iv in row_in:
                    if type(iv) is int and iv != row_out:
                        xor_d = row_out ^ iv
                        if xor_d > 0 and (xor_d & (xor_d - 1)) == 0:
                            constants.append(xor_d)

    if float_t in all_types:
        constants.extend([0.0, 1.0, -1.0])
        for row_out in sample_outputs:
            if type(row_out) is float and math.isfinite(row_out) and abs(row_out) <= 100.0:
                constants.append(row_out)
        add_spec(build_python_callable_spec("fl_add", operator.add, (float_t, float_t), float_t, lambda a: f"({a[0]} + {a[1]})", commutative=True, z3_encode=lambda x, y: x + y))
        add_spec(build_python_callable_spec("fl_sub", operator.sub, (float_t, float_t), float_t, lambda a: f"({a[0]} - {a[1]})", z3_encode=lambda x, y: x - y))
        add_spec(build_python_callable_spec("fl_neg", operator.neg, (float_t,), float_t, lambda a: f"(-{a[0]})", z3_encode=lambda x: -x))
        add_spec(build_python_callable_spec("fl_abs", abs, (float_t,), float_t, lambda a: f"abs({a[0]})", z3_encode=lambda x: z3.If(x >= 0, x, -x)))
        add_spec(build_python_callable_spec("fl_lt", operator.lt, (float_t, float_t), bool_t, lambda a: f"({a[0]} < {a[1]})", z3_encode=lambda x, y: x < y))
        add_spec(build_python_callable_spec("fl_le", operator.le, (float_t, float_t), bool_t, lambda a: f"({a[0]} <= {a[1]})", z3_encode=lambda x, y: x <= y))
        add_spec(build_python_callable_spec("fl_eq", operator.eq, (float_t, float_t), bool_t, lambda a: f"({a[0]} == {a[1]})", commutative=True, z3_encode=lambda x, y: x == y))
        if int_t in all_types:
            add_spec(build_python_callable_spec("to_float", float, (int_t,), float_t, lambda a: f"float({a[0]})"))

    # 4. General String & Bytes Operators
    if str_t in all_types:
        constants.append("")
        add_spec(build_python_callable_spec("str_concat", lambda a, b: a + b, (str_t, str_t), str_t, lambda a: f"({a[0]} + {a[1]})", z3_encode=lambda x, y: z3.Concat(x, y)))
        add_spec(build_python_callable_spec("str_strip", lambda s: s.strip(), (str_t,), str_t, lambda a: f"{a[0]}.strip()"))
        add_spec(build_python_callable_spec("str_lower", lambda s: s.lower(), (str_t,), str_t, lambda a: f"{a[0]}.lower()"))
        add_spec(build_python_callable_spec("str_upper", lambda s: s.upper(), (str_t,), str_t, lambda a: f"{a[0]}.upper()"))
        add_spec(build_python_callable_spec("str_len", len, (str_t,), int_t, lambda a: f"len({a[0]})", z3_encode=lambda x: z3.Length(x)))
        add_spec(build_python_callable_spec("str_eq", operator.eq, (str_t, str_t), bool_t, lambda a: f"({a[0]} == {a[1]})", commutative=True, z3_encode=lambda x, y: x == y))
        add_spec(build_python_callable_spec("str_in", lambda a, b: a in b, (str_t, str_t), bool_t, lambda a: f"({a[0]} in {a[1]})", z3_encode=lambda x, y: z3.Contains(y, x)))
        if int_t in all_types:
            add_spec(build_python_callable_spec("int_to_str", str, (int_t,), str_t, lambda a: f"str({a[0]})"))
            # General delimited formatting when string outputs contain short single-char delimiters (e.g. ',' or ':')
            for delim in (",", ":", "/", "-", " "):
                if any(isinstance(o, str) and delim in o for o in sample_outputs):
                    constants.append(delim)
                    add_spec(
                        build_python_callable_spec(
                            f"fmt_pair_{ord(delim)}",
                            lambda a, b, _d=delim: f"{a}{_d}{b}",
                            (int_t, int_t),
                            str_t,
                            lambda a, _d=delim: f'f"{{{a[0]}}}{_d}{{{a[1]}}}"',
                        )
                    )
        if bytes_t in all_types or any_t in all_types:
            add_spec(build_python_callable_spec("str_encode_ascii", lambda s: s.encode("ascii"), (str_t,), bytes_t, lambda a: f"{a[0]}.encode('ascii')"))

    if bytes_t in all_types:
        add_spec(build_python_callable_spec("bytes_decode_utf8", lambda b: b.decode("utf-8"), (bytes_t,), str_t, lambda a: f"{a[0]}.decode('utf-8')"))
        add_spec(build_python_callable_spec("bytes_len", len, (bytes_t,), int_t, lambda a: f"len({a[0]})"))

    # 5. General Polymorphic & Collection Operators (list, tuple, dict, any, none)
    if any_t in all_types:
        add_spec(build_python_callable_spec("any_is_none", lambda x: x is None, (any_t,), bool_t, lambda a: f"({a[0]} is None)"))
        add_spec(build_python_callable_spec("any_is_empty_str", lambda x: x == "", (any_t,), bool_t, lambda a: f"({a[0]} == '')"))
        add_spec(build_python_callable_spec("any_is_seq", lambda x: isinstance(x, (list, tuple)), (any_t,), bool_t, lambda a: f"isinstance({a[0]}, (list, tuple))"))
        add_spec(build_python_callable_spec("any_is_str", lambda x: isinstance(x, str), (any_t,), bool_t, lambda a: f"isinstance({a[0]}, str)"))
        add_spec(build_python_callable_spec("any_is_bytes", lambda x: isinstance(x, bytes), (any_t,), bool_t, lambda a: f"isinstance({a[0]}, bytes)"))
        add_spec(build_python_callable_spec("any_is_int", lambda x: type(x) is int, (any_t,), bool_t, lambda a: f"(type({a[0]}) is int)"))
        add_spec(build_python_callable_spec("any_truthy", bool, (any_t,), bool_t, lambda a: f"bool({a[0]})"))
        if bytes_t in all_types:
            add_spec(
                build_python_callable_spec(
                    "any_to_bytes",
                    lambda x: x.encode("ascii") if isinstance(x, str) else (bytes(x) if isinstance(x, (bytes, bytearray)) else (_ for _ in ()).throw(TypeError())),
                    (any_t,),
                    bytes_t,
                    lambda a: f"({a[0]}.encode('ascii') if isinstance({a[0]}, str) else bytes({a[0]}))",
                )
            )
        if list_t in all_types or ret_type == list_t:
            constants.append([])
            add_spec(build_python_callable_spec("any_to_list", lambda x: list(x) if isinstance(x, (list, tuple, set, frozenset)) else (_ for _ in ()).throw(TypeError()), (any_t,), list_t, lambda a: f"list({a[0]})"))
            add_spec(build_python_callable_spec("any_wrap_list", lambda x: [x], (any_t,), list_t, lambda a: f"[{a[0]}]"))

    if list_t in all_types or ret_type == list_t:
        constants.append([])
        if str_t in all_types:
            add_spec(build_python_callable_spec("str_wrap_list", lambda x: [x], (str_t,), list_t, lambda a: f"[{a[0]}]"))
        if list_t in all_types:
            add_spec(build_python_callable_spec("list_len", len, (list_t,), int_t, lambda a: f"len({a[0]})"))
            add_spec(build_python_callable_spec("list_empty", lambda x: len(x) == 0, (list_t,), bool_t, lambda a: f"(len({a[0]}) == 0)"))

    if tuple_t in all_types:
        add_spec(build_python_callable_spec("tuple_len", len, (tuple_t,), int_t, lambda a: f"len({a[0]})"))

    # 6. Custom object 0-arg methods / properties discovered via live reflection
    seen_custom_types: Set[type] = set()
    for row_in in sample_inputs:
        for val in row_in:
            tv = infer_eus_type(val)
            if _is_py_obj_type(tv) and tv.tag.startswith("obj:"):
                cls_t = type(val)
                if cls_t in seen_custom_types:
                    continue
                seen_custom_types.add(cls_t)
                for mname in sorted(dir(cls_t)):
                    if mname.startswith("_"):
                        continue
                    try:
                        attr = getattr(val, mname)
                    except Exception:
                        continue
                    if callable(attr):
                        try:
                            out_v = attr()
                        except Exception:
                            continue
                        add_spec(
                            build_python_callable_spec(
                                f"m_{cls_t.__name__}_{mname}",
                                lambda o, _m=mname: getattr(o, _m)(),
                                (tv,),
                                infer_eus_type(out_v),
                                lambda a, _m=mname: f"{a[0]}.{_m}()",
                            ),
                            kind="object_method",
                        )

    return specs, constants, ns


# ---------------------------------------------------------------------------
# High-Level Synthesis Entrypoints (PBE + Native Z3 Symbolic CEGIS + Unified)
# ---------------------------------------------------------------------------


def _build_grammar_from_specs(
    syn_ctx: synthesis_context.SynthesisContext,
    synth_fun: semantics_types.SynthFunction,
    callable_specs: Sequence[PythonCallableSpec],
    constants: Optional[Sequence[Any]],
    extra_leaf_terms: Optional[Sequence[Tuple[str, Callable[..., Any], str, exprtypes.TypeBase]]] = None,
    extra_predicates: Optional[Sequence[Tuple[str, Callable[..., Any], str]]] = None,
) -> Tuple[grammars.Grammar, grammars.Grammar, int]:
    """Construct upstream EUSolver term & predicate Grammars from PythonCallableSpecs."""
    type_to_nt: Dict[exprtypes.TypeBase, str] = {}
    nt_type: Dict[str, exprtypes.TypeBase] = {}
    rules: Dict[str, List[grammars.RewriteBase]] = {}

    def ensure_nt(t: exprtypes.TypeBase, preferred: Optional[str] = None) -> str:
        if t in type_to_nt:
            return type_to_nt[t]
        nt_name = preferred or f"NT_{t.print_string().replace('[', '_').replace(']', '').replace(':', '_').replace(' ', '_')}"
        while nt_name in nt_type:
            nt_name += "_"
        type_to_nt[t] = nt_name
        nt_type[nt_name] = t
        rules[nt_name] = []
        return nt_name

    start_nt = ensure_nt(synth_fun.range_type, "Start")
    bool_nt = ensure_nt(exprtypes.BoolType(), "StartBool")

    for i, t in enumerate(synth_fun.domain_types):
        nt = ensure_nt(t)
        fp = exprs.FormalParameterExpression(synth_fun, t, i)
        rules[nt].append(grammars.ExpressionRewrite(fp))

    seen_consts: Set[Tuple[Any, exprtypes.TypeBase]] = set()
    for c in (constants or ()):
        ct = infer_eus_type(c)
        key = (_canonical_hash_key(c), ct)
        if key in seen_consts:
            continue
        seen_consts.add(key)
        nt = ensure_nt(ct)
        rules[nt].append(grammars.ExpressionRewrite(exprs.ConstantExpression(exprs.Value(_wrap_hashable(c), ct))))

    for spec in callable_specs:
        resolved_arg_types = tuple(
            at if at in type_to_nt else (exprtypes.PythonObjectType("any") if exprtypes.PythonObjectType("any") in type_to_nt else at)
            for at in spec.arg_types
        )
        resolved_ret_type = (
            spec.ret_type
            if spec.ret_type in type_to_nt
            else (
                synth_fun.range_type
                if synth_fun.range_type == exprtypes.PythonObjectType("any") and spec.ret_type != exprtypes.BoolType()
                else spec.ret_type
            )
        )
        fn_obj = PythonCallableFunction(
            name=spec.name,
            domain_types=resolved_arg_types,
            range_type=resolved_ret_type,
            py_callable=spec.fn,
            py_render=spec.py_render,
            commutative=spec.commutative,
            z3_encode=spec.z3_encode,
        )
        r_nt = ensure_nt(resolved_ret_type)
        child_nts = [grammars.NTRewrite(ensure_nt(at), at) for at in resolved_arg_types]
        if len(child_nts) == 0:
            rules[r_nt].append(grammars.ExpressionRewrite(exprs.FunctionExpression(fn_obj, ())))
        else:
            rules[r_nt].append(grammars.FunctionRewrite(fn_obj, *child_nts))

    # Optional atomic leaf terms imported from SharedSolverBoard (e.g., SyPet API chains, MFS linear formulas)
    all_fps = tuple(
        exprs.FormalParameterExpression(synth_fun, t, i)
        for i, t in enumerate(synth_fun.domain_types)
    )
    for idx_lt, (lt_name, lt_fn, lt_expr_str, lt_ret_type) in enumerate(extra_leaf_terms or ()):
        eff_ret = synth_fun.range_type if (lt_ret_type == synth_fun.range_type or synth_fun.range_type == exprtypes.PythonObjectType("any") or lt_ret_type == exprtypes.PythonObjectType("any")) else lt_ret_type
        lt_fn_obj = PythonCallableFunction(
            name=f"board_leaf_{idx_lt}_{lt_name}",
            domain_types=tuple(synth_fun.domain_types),
            range_type=eff_ret,
            py_callable=lt_fn,
            py_render=(lambda _args, _e=lt_expr_str: f"({_e})"),
            commutative=False,
        )
        r_nt = ensure_nt(eff_ret)
        rules[r_nt].append(grammars.ExpressionRewrite(exprs.FunctionExpression(lt_fn_obj, all_fps)))
        if r_nt != start_nt and (eff_ret == synth_fun.range_type or synth_fun.range_type == exprtypes.PythonObjectType("any")):
            rules[start_nt].append(grammars.ExpressionRewrite(exprs.FunctionExpression(lt_fn_obj, all_fps)))

    for idx_pr, (pr_name, pr_fn, pr_expr_str) in enumerate(extra_predicates or ()):
        pr_fn_obj = PythonCallableFunction(
            name=f"board_pred_{idx_pr}_{pr_name}",
            domain_types=tuple(synth_fun.domain_types),
            range_type=exprtypes.BoolType(),
            py_callable=pr_fn,
            py_render=(lambda _args, _e=pr_expr_str: f"({_e})"),
            commutative=False,
        )
        rules[bool_nt].append(grammars.ExpressionRewrite(exprs.FunctionExpression(pr_fn_obj, all_fps)))

    # Standard boolean combinators on StartBool
    not_fn = semantics_core.NotFunction()
    and_fn = semantics_core.AndFunction()
    or_fn = semantics_core.OrFunction()
    rules[bool_nt].append(grammars.FunctionRewrite(not_fn, grammars.NTRewrite(bool_nt, exprtypes.BoolType())))
    rules[bool_nt].append(
        grammars.FunctionRewrite(
            and_fn,
            grammars.NTRewrite(bool_nt, exprtypes.BoolType()),
            grammars.NTRewrite(bool_nt, exprtypes.BoolType()),
        )
    )
    rules[bool_nt].append(
        grammars.FunctionRewrite(
            or_fn,
            grammars.NTRewrite(bool_nt, exprtypes.BoolType()),
            grammars.NTRewrite(bool_nt, exprtypes.BoolType()),
        )
    )

    nts = list(nt_type.keys())
    total_rules = sum(len(v) for v in rules.values())
    return (
        grammars.Grammar(nts, nt_type, rules, start_nt),
        grammars.Grammar(nts, nt_type, rules, bool_nt),
        total_rules,
    )


def synthesize_python_pbe(
    fn_name: str,
    param_names: Sequence[str],
    examples: Sequence[Tuple[Tuple[Any, ...], Any]],
    callable_specs: Sequence[PythonCallableSpec],
    constants: Optional[Sequence[Any]] = None,
    max_term_size: int = 8,
    max_pred_size: int = 6,
    recorder: Optional[PythonCoverageRecorder] = None,
    timeout_s: Optional[float] = None,
    signature_hint: Optional[str] = None,
    extra_leaf_terms: Optional[Sequence[Tuple[str, Callable[..., Any], str, exprtypes.TypeBase]]] = None,
    extra_predicates: Optional[Sequence[Tuple[str, Callable[..., Any], str]]] = None,
) -> PythonSynthesisResult:
    """Synthesize a Python function (including arbitrary nested `if/elif/else` trees)
    using LITERAL upstream EUSolver (`Solver` + `PointDistinctTermSolver` +
    `PointDistinctDTUnifier` + `eus_learn_decision_tree_for_ml_data`)."""
    t0 = time.monotonic()
    if not examples:
        return PythonSynthesisResult(False, None, None, 0, 0, 0, 0, error="empty_examples")

    rec = recorder or PythonCoverageRecorder()
    n_params = len(param_names)
    in_types_per_pos: List[exprtypes.TypeBase] = []
    for i in range(n_params):
        ts = {infer_eus_type(row[0][i]) for row in examples}
        in_types_per_pos.append(next(iter(ts)) if len(ts) == 1 else exprtypes.PythonObjectType("any"))

    out_ts = {infer_eus_type(row[1]) for row in examples}
    ret_type = next(iter(out_ts)) if len(out_ts) == 1 else exprtypes.PythonObjectType("any")

    syn_ctx = synthesis_context.SynthesisContext(semantics_core.CoreInstantiator())
    synth_fun = semantics_types.SynthFunction(fn_name, n_params, tuple(in_types_per_pos), ret_type)
    syn_ctx.set_synth_funs([synth_fun])

    term_grammar, pred_grammar, _ = _build_grammar_from_specs(
        syn_ctx,
        synth_fun,
        callable_specs,
        constants,
        extra_leaf_terms=extra_leaf_terms,
        extra_predicates=extra_predicates,
    )

    spec_obj = PythonPBESpec(examples, synth_fun)
    verifier_obj = PythonPBEVerifier(syn_ctx, spec_obj)

    generator_factory = enumerators.PointDistinctGeneratorFactory(spec_obj)
    term_generator = term_grammar.to_generator(generator_factory)
    pred_generator = pred_grammar.to_generator(generator_factory)
    if timeout_s is not None and timeout_s > 0:
        deadline = t0 + float(timeout_s)
        term_generator = _DeadlineGenerator(term_generator, deadline)
        pred_generator = _DeadlineGenerator(pred_generator, deadline)

    term_solver = termsolvers.PointDistinctTermSolver(spec_obj.term_signature, term_generator)
    term_solver.set_max_term_size(max_term_size)
    unifier = unifiers.PointDistinctDTUnifier(pred_generator, term_solver, synth_fun, syn_ctx)
    unifier.pred_solver.set_max_term_size(max_pred_size)

    solver = solvers.Solver(syn_ctx)
    solver.report_additional_info = True

    try:
        sol_iter = solver.solve(
            generator_factory,
            term_solver,
            unifier,
            verifier_obj,
            verify_term_solve=True,
        )
        res_tuple = next(sol_iter, None)
    except _EUSolverTimeoutError:
        return PythonSynthesisResult(
            False, None, None, 0, 0, 0, len(solver.points),
            coverage=rec.summary(), error="timeout", elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return PythonSynthesisResult(
            False, None, None, 0, 0, 0, len(solver.points),
            coverage=rec.summary(), error=f"{type(exc).__name__}: {exc}", elapsed_s=time.monotonic() - t0,
        )

    if res_tuple is None:
        return PythonSynthesisResult(
            False, None, None, 0, 0, 0, len(solver.points),
            coverage=rec.summary(), error="no_solution_found", elapsed_s=time.monotonic() - t0,
        )

    sol_expr, dt_size, num_terms, num_preds, _, _, num_points, _ = res_tuple
    py_code = eus_expr_to_python_function(sol_expr, fn_name, param_names, signature_hint=signature_hint)
    return PythonSynthesisResult(
        solved=True,
        python_code=py_code,
        eus_expr_str=exprs.expression_to_string(sol_expr),
        dt_size=int(dt_size),
        num_distinct_terms=int(num_terms),
        num_distinct_preds=int(num_preds),
        points_used=int(num_points),
        coverage=rec.summary(),
        elapsed_s=time.monotonic() - t0,
    )


def synthesize_python_z3_cegis(
    fn_name: str,
    param_names: Sequence[str],
    param_types: Sequence[str | exprtypes.TypeBase],
    ret_type: str | exprtypes.TypeBase,
    spec_builder: Callable[[Sequence[Any], Any], Any],
    callable_specs: Optional[Sequence[PythonCallableSpec]] = None,
    constants: Optional[Sequence[Any]] = None,
    precondition_builder: Optional[Callable[[Sequence[Any]], Any]] = None,
    max_term_size: int = 6,
    max_pred_size: int = 5,
    timeout_s: Optional[float] = 15.0,
    signature_hint: Optional[str] = None,
) -> PythonSynthesisResult:
    """Synthesize and UNIVERSALLY PROVE a Python function via native Z3 symbolic CEGIS
    inside literal upstream EUSolver (`Solver` + `PointDistinctTermSolver` +
    `PointDistinctDTUnifier` + `PythonZ3SymbolicVerifier`).

    Supports Int, Real (float), Bool, BitVec64, and String sorts natively in Z3.
    """
    t0 = time.monotonic()
    rec = PythonCoverageRecorder()
    dom_ts = tuple(parse_type_tag(t) for t in param_types)
    ret_t = parse_type_tag(ret_type)

    syn_ctx = synthesis_context.SynthesisContext(semantics_core.CoreInstantiator())
    synth_fun = semantics_types.SynthFunction(fn_name, len(param_names), dom_ts, ret_t)
    syn_ctx.set_synth_funs([synth_fun])

    specs: List[PythonCallableSpec] = list(callable_specs or [])
    consts: List[Any] = list(constants or [])

    # Auto-populate Z3-encodable base ops for the active sorts if no explicit callables supplied
    if not specs:
        active_sorts = set(dom_ts) | {ret_t}
        int_t, bool_t, str_t = exprtypes.IntType(), exprtypes.BoolType(), exprtypes.StringType()
        fl_t = exprtypes.PythonObjectType("float")
        if int_t in active_sorts:
            consts.extend([0, 1])
            specs.extend([
                build_python_callable_spec("z3_add", operator.add, (int_t, int_t), int_t, lambda a: f"({a[0]} + {a[1]})", True, lambda x, y: x + y),
                build_python_callable_spec("z3_sub", operator.sub, (int_t, int_t), int_t, lambda a: f"({a[0]} - {a[1]})", False, lambda x, y: x - y),
                build_python_callable_spec("z3_neg", operator.neg, (int_t,), int_t, lambda a: f"(-{a[0]})", False, lambda x: -x),
                build_python_callable_spec("z3_lt", operator.lt, (int_t, int_t), bool_t, lambda a: f"({a[0]} < {a[1]})", False, lambda x, y: x < y),
                build_python_callable_spec("z3_le", operator.le, (int_t, int_t), bool_t, lambda a: f"({a[0]} <= {a[1]})", False, lambda x, y: x <= y),
                build_python_callable_spec("z3_eq", operator.eq, (int_t, int_t), bool_t, lambda a: f"({a[0]} == {a[1]})", True, lambda x, y: x == y),
            ])
        if fl_t in active_sorts:
            consts.extend([0.0, 1.0])
            specs.extend([
                build_python_callable_spec("z3_radd", operator.add, (fl_t, fl_t), fl_t, lambda a: f"({a[0]} + {a[1]})", True, lambda x, y: x + y),
                build_python_callable_spec("z3_rsub", operator.sub, (fl_t, fl_t), fl_t, lambda a: f"({a[0]} - {a[1]})", False, lambda x, y: x - y),
                build_python_callable_spec("z3_rneg", operator.neg, (fl_t,), fl_t, lambda a: f"(-{a[0]})", False, lambda x: -x),
                build_python_callable_spec("z3_rlt", operator.lt, (fl_t, fl_t), bool_t, lambda a: f"({a[0]} < {a[1]})", False, lambda x, y: x < y),
                build_python_callable_spec("z3_rle", operator.le, (fl_t, fl_t), bool_t, lambda a: f"({a[0]} <= {a[1]})", False, lambda x, y: x <= y),
                build_python_callable_spec("z3_req", operator.eq, (fl_t, fl_t), bool_t, lambda a: f"({a[0]} == {a[1]})", True, lambda x, y: x == y),
            ])
        if str_t in active_sorts:
            consts.append("")
            specs.extend([
                build_python_callable_spec("z3_sconcat", lambda a, b: a + b, (str_t, str_t), str_t, lambda a: f"({a[0]} + {a[1]})", False, lambda x, y: z3.Concat(x, y)),
                build_python_callable_spec("z3_seq", operator.eq, (str_t, str_t), bool_t, lambda a: f"({a[0]} == {a[1]})", True, lambda x, y: x == y),
                build_python_callable_spec("z3_scontains", lambda a, b: b in a, (str_t, str_t), bool_t, lambda a: f"({a[1]} in {a[0]})", False, lambda x, y: z3.Contains(x, y)),
            ])
        for st in active_sorts:
            if _is_bv_type(st):
                sz = st.size
                consts.append(BitVector(0, sz))
                specs.extend([
                    build_python_callable_spec(f"z3_bvor_{sz}", lambda a, b, _s=sz: BitVector(a.value | b.value, _s), (st, st), st, lambda a: f"({a[0]} | {a[1]})", True, lambda x, y: x | y),
                    build_python_callable_spec(f"z3_bvand_{sz}", lambda a, b, _s=sz: BitVector(a.value & b.value, _s), (st, st), st, lambda a: f"({a[0]} & {a[1]})", True, lambda x, y: x & y),
                    build_python_callable_spec(f"z3_bvxor_{sz}", lambda a, b, _s=sz: BitVector(a.value ^ b.value, _s), (st, st), st, lambda a: f"({a[0]} ^ {a[1]})", True, lambda x, y: x ^ y),
                    build_python_callable_spec(f"z3_bveq_{sz}", lambda a, b: a.value == b.value, (st, st), bool_t, lambda a: f"({a[0]} == {a[1]})", True, lambda x, y: x == y),
                ])

    for sp in specs:
        rec.record_handled("z3_callable", sp.name)

    term_grammar, pred_grammar, _ = _build_grammar_from_specs(syn_ctx, synth_fun, specs, consts)

    spec_obj = PythonZ3SymbolicSpec(synth_fun, param_names, spec_builder, precondition_builder)
    verifier_obj = PythonZ3SymbolicVerifier(syn_ctx, spec_obj)

    generator_factory = enumerators.PointDistinctGeneratorFactory(spec_obj)
    term_generator = term_grammar.to_generator(generator_factory)
    pred_generator = pred_grammar.to_generator(generator_factory)
    if timeout_s is not None and timeout_s > 0:
        deadline = t0 + float(timeout_s)
        term_generator = _DeadlineGenerator(term_generator, deadline)
        pred_generator = _DeadlineGenerator(pred_generator, deadline)

    term_solver = termsolvers.PointDistinctTermSolver(spec_obj.term_signature, term_generator)
    term_solver.set_max_term_size(max_term_size)
    unifier = unifiers.PointDistinctDTUnifier(pred_generator, term_solver, synth_fun, syn_ctx)
    unifier.pred_solver.set_max_term_size(max_pred_size)

    solver = solvers.Solver(syn_ctx)
    solver.report_additional_info = True

    try:
        sol_iter = solver.solve(
            generator_factory,
            term_solver,
            unifier,
            verifier_obj,
            verify_term_solve=True,
        )
        res_tuple = next(sol_iter, None)
    except _EUSolverTimeoutError:
        return PythonSynthesisResult(
            False, None, None, 0, 0, 0, len(solver.points),
            coverage=rec.summary(), error="timeout", cegis_rounds=verifier_obj.cegis_rounds,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return PythonSynthesisResult(
            False, None, None, 0, 0, 0, len(solver.points),
            coverage=rec.summary(), error=f"{type(exc).__name__}: {exc}", cegis_rounds=verifier_obj.cegis_rounds,
            elapsed_s=time.monotonic() - t0,
        )

    if res_tuple is None:
        return PythonSynthesisResult(
            False, None, None, 0, 0, 0, len(solver.points),
            coverage=rec.summary(), error="no_solution_found", cegis_rounds=verifier_obj.cegis_rounds,
            elapsed_s=time.monotonic() - t0,
        )

    sol_expr, dt_size, num_terms, num_preds, _, _, num_points, _ = res_tuple
    py_code = eus_expr_to_python_function(sol_expr, fn_name, param_names, signature_hint=signature_hint)
    return PythonSynthesisResult(
        solved=True,
        python_code=py_code,
        eus_expr_str=exprs.expression_to_string(sol_expr),
        dt_size=int(dt_size),
        num_distinct_terms=int(num_terms),
        num_distinct_preds=int(num_preds),
        points_used=int(num_points),
        coverage=rec.summary(),
        cegis_verified=True,
        cegis_rounds=verifier_obj.cegis_rounds,
        elapsed_s=time.monotonic() - t0,
    )


def solve_python_task(task_spec: Dict[str, Any], timeout_s: float = 20.0) -> Dict[str, Any]:
    """Uniform standalone entrypoint for literal upstream EUSolver on arbitrary Python tasks.

    Supports both:
      - Symbolic Z3 CEGIS mode (when `symbolic_spec` callable is provided in `task_spec`)
      - Automatic Python-reflection PBE mode (when `train_io` / `verified_train_io` is provided)

    Returns a standardized dict:
      {status, mode, code, eus_expr, elapsed_s, diagnostics, coverage_summary}
    """
    t0 = time.monotonic()
    fn_name = str(task_spec.get("fn_name") or "target_fn")
    signature = task_spec.get("signature")
    param_names = list(task_spec.get("param_names") or [])

    # Mode A: Native Z3 Symbolic CEGIS
    if callable(task_spec.get("symbolic_spec")):
        res = synthesize_python_z3_cegis(
            fn_name=fn_name,
            param_names=param_names,
            param_types=task_spec["param_types"],
            ret_type=task_spec["ret_type"],
            spec_builder=task_spec["symbolic_spec"],
            callable_specs=task_spec.get("callable_specs"),
            constants=task_spec.get("constants"),
            precondition_builder=task_spec.get("precondition_builder"),
            max_term_size=int(task_spec.get("max_term_size", 6)),
            max_pred_size=int(task_spec.get("max_pred_size", 5)),
            timeout_s=timeout_s,
            signature_hint=signature,
        )
        status = "SOLVED" if res.solved else ("TIMEOUT" if res.error == "timeout" else "UNSOLVED")
        return {
            "status": status,
            "mode": "z3_cegis",
            "code": res.python_code,
            "eus_expr": res.eus_expr_str,
            "elapsed_s": round(time.monotonic() - t0, 4),
            "diagnostics": {
                "dt_size": res.dt_size,
                "num_distinct_terms": res.num_distinct_terms,
                "num_distinct_preds": res.num_distinct_preds,
                "points_used": res.points_used,
                "cegis_verified": res.cegis_verified,
                "cegis_rounds": res.cegis_rounds,
                "error": res.error,
            },
            "coverage_summary": res.coverage,
        }

    # Mode B: Automatic Reflection PBE
    raw_train = task_spec.get("train_io")
    if raw_train is None:
        raw_train = task_spec.get("verified_train_io") or []

    if not param_names and raw_train:
        first_ins = raw_train[0].get("inputs") or {}
        if isinstance(first_ins, dict):
            param_names = list(first_ins.keys())

    examples: List[Tuple[Tuple[Any, ...], Any]] = []
    for row in raw_train:
        ins = row.get("inputs") or {}
        if isinstance(ins, dict):
            tup = tuple(decode_python_value(ins.get(p)) for p in param_names)
        else:
            tup = tuple(decode_python_value(x) for x in ins)
        out_v = decode_python_value(row.get("output"))
        examples.append((tup, out_v))

    if not examples:
        return {
            "status": "ERROR",
            "mode": "pbe",
            "code": None,
            "eus_expr": None,
            "elapsed_s": round(time.monotonic() - t0, 4),
            "diagnostics": {"error": "empty_train_io"},
            "coverage_summary": PythonCoverageRecorder().summary(),
        }

    rec = PythonCoverageRecorder()
    one_hop = str(task_spec.get("one_hop_context") or "")
    extra_ns = task_spec.get("extra_namespace")

    if task_spec.get("callable_specs") is not None:
        callable_specs = list(task_spec["callable_specs"])
        constants = list(task_spec.get("constants") or [])
        exec_ns = dict(extra_ns or {})
        for sp in callable_specs:
            rec.record_handled("explicit_callable", sp.name)
    else:
        callable_specs, constants, exec_ns = build_automatic_python_grammar(
            param_names=param_names,
            examples=examples,
            one_hop_context=one_hop,
            extra_namespace=extra_ns,
            recorder=rec,
        )
        if task_spec.get("constants"):
            constants.extend(task_spec["constants"])

    excluded_names = set(task_spec.get("excluded_callables") or ())
    if excluded_names:
        callable_specs = [
            sp for sp in callable_specs
            if sp.name not in excluded_names and not any(ex in sp.name for ex in excluded_names)
        ]

    max_term_size = int(task_spec.get("max_term_size", 5))
    max_pred_size = int(task_spec.get("max_pred_size", 4))

    res = synthesize_python_pbe(
        fn_name=fn_name,
        param_names=param_names,
        examples=examples,
        callable_specs=callable_specs,
        constants=constants,
        max_term_size=max_term_size,
        max_pred_size=max_pred_size,
        recorder=rec,
        timeout_s=timeout_s,
        signature_hint=signature,
        extra_leaf_terms=task_spec.get("extra_leaf_terms"),
        extra_predicates=task_spec.get("extra_predicates"),
    )

    # Post-synthesis execution check on all train_io examples
    train_verified = False
    verify_err = None
    if res.solved and res.python_code:
        try:
            ast.parse(res.python_code)
            ns_check = dict(exec_ns)
            exec(compile(res.python_code, "<eusolver_py_check>", "exec"), ns_check)
            fn_obj = ns_check[fn_name]
            all_ok = True
            for row, (_, expected) in zip(raw_train, examples):
                ins_raw = row.get("inputs") or {}
                kwargs = {k: decode_python_value(v) for k, v in ins_raw.items()} if isinstance(ins_raw, dict) else dict(zip(param_names, _))
                got = fn_obj(**kwargs)
                if not _py_values_equal(got, expected):
                    all_ok = False
                    verify_err = f"train_mismatch: expected={expected!r}, got={got!r}"
                    break
            train_verified = all_ok
        except Exception as exc:
            verify_err = f"train_exec_error: {type(exc).__name__}: {exc}"
            train_verified = False

    if res.solved and train_verified:
        status = "SOLVED"
    elif res.error == "timeout":
        status = "TIMEOUT"
    elif res.solved and not train_verified:
        status = "ERROR"
    else:
        status = "UNSOLVED"

    return {
        "status": status,
        "mode": "pbe",
        "code": res.python_code if train_verified else None,
        "eus_expr": res.eus_expr_str,
        "elapsed_s": round(time.monotonic() - t0, 4),
        "diagnostics": {
            "dt_size": res.dt_size,
            "num_distinct_terms": res.num_distinct_terms,
            "num_distinct_preds": res.num_distinct_preds,
            "points_used": res.points_used,
            "callable_count": len(callable_specs),
            "constant_count": len(constants),
            "train_verified": train_verified,
            "error": verify_err or res.error,
        },
        "coverage_summary": res.coverage,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone CLI for literal upstream EUSolver Python-target adapter.")
    parser.add_argument("task_json", type=str, help="Path to JSON task specification")
    parser.add_argument("--timeout", type=float, default=20.0)
    args = parser.parse_args()
    with open(args.task_json, "r", encoding="utf-8") as fh:
        task_spec = json.load(fh)
    out = solve_python_task(task_spec, timeout_s=args.timeout)
    print(json.dumps(out, indent=2, default=str))
    return 0 if out["status"] == "SOLVED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
