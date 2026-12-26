"""Python target-side callable & dynamic type universe with PseudoCoup-style coverage gating.

Treats EVERY Python callable uniformly (functions, bound/unbound methods, builtins, operators,
constructors, compiled regex methods, lambdas, imported module callables, 1-hop helpers) with
zero arbitrary arity cap and zero silent drops.
"""

from __future__ import annotations

import ast
import builtins
import collections
import dataclasses
import datetime
import functools
import inspect
import itertools
import math
import operator
import re
import types
from collections import defaultdict
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, get_type_hints


# ---------------------------------------------------------------------------
# Canonical Equality & Hashing Across Arbitrary Nested Python Values
# ---------------------------------------------------------------------------


def canon_value(v: Any, float_round: int = 9) -> Any:
    """Deterministic hashable canonical key for arbitrary Python values."""
    t = type(v)
    if v is None:
        return ("none", None)
    if t is bool:
        return ("bool", v)
    if t is int:
        return ("int", v)
    if t is float:
        if math.isnan(v):
            return ("float", "nan")
        if math.isinf(v):
            return ("float", "inf" if v > 0 else "-inf")
        return ("float", round(v, float_round))
    if t is str:
        return ("str", v)
    if t is bytes:
        return ("bytes", v)
    if t is bytearray:
        return ("bytearray", bytes(v))
    if t is tuple:
        return ("tuple", tuple(canon_value(x, float_round) for x in v))
    if t is list:
        return ("list", tuple(canon_value(x, float_round) for x in v))
    if t is set:
        return ("set", tuple(sorted((canon_value(x, float_round) for x in v), key=repr)))
    if t is frozenset:
        return ("frozenset", tuple(sorted((canon_value(x, float_round) for x in v), key=repr)))
    if t is dict:
        items = sorted(
            ((canon_value(k, float_round), canon_value(val, float_round)) for k, val in v.items()),
            key=repr,
        )
        return ("dict", tuple(items))
    if isinstance(v, datetime.timedelta):
        return ("timedelta", (v.days, v.seconds, v.microseconds))
    try:
        hash(v)
        return (f"obj:{t.__module__}.{t.__qualname__}", v)
    except Exception:
        return (f"obj:{t.__module__}.{t.__qualname__}", repr(v))


def values_equal(a: Any, b: Any, float_tol: float = 1e-6) -> bool:
    """Exact equality across arbitrary Python values with float tolerance and bool!=int separation."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, float) and isinstance(b, (int, float)) and not isinstance(b, bool):
        if math.isnan(a) and math.isnan(float(b)):
            return True
        return abs(a - float(b)) <= float_tol * max(1.0, abs(a), abs(float(b)))
    if isinstance(b, float) and isinstance(a, (int, float)) and not isinstance(a, bool):
        if math.isnan(b) and math.isnan(float(a)):
            return True
        return abs(float(a) - b) <= float_tol * max(1.0, abs(float(a)), abs(b))
    if type(a) is tuple and type(b) is tuple:
        return len(a) == len(b) and all(values_equal(x, y, float_tol) for x, y in zip(a, b))
    if type(a) is list and type(b) is list:
        return len(a) == len(b) and all(values_equal(x, y, float_tol) for x, y in zip(a, b))
    if type(a) is dict and type(b) is dict:
        return a.keys() == b.keys() and all(values_equal(a[k], b[k], float_tol) for k in a)
    if type(a) is not type(b):
        return False
    try:
        return bool(a == b)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# PseudoCoup-Inspired Ingress Coverage Gate (Zero Silent Drops)
# ---------------------------------------------------------------------------


class CallableCoverageGate:
    """PseudoCoup `CoverageRecorder`-inspired audit gate for Python callable/construct harvesting.

    Every candidate symbol or AST construct encountered is partitioned into three disjoint buckets:
      - handled:   wrapped into an executable CallableSpec or constant usable by the solver.
      - dropped:   explicitly rejected with a recorded reason (e.g. uncallable side-effect/IO).
      - unvisited: present in scope/AST but never inspected (must be 0 for clean gate pass).
    """

    def __init__(self) -> None:
        self.handled: Dict[str, int] = defaultdict(int)
        self.dropped: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        self.unvisited: Dict[str, List[str]] = defaultdict(list)
        self._seen_keys: Set[str] = set()
        self._seen_symbols: Set[str] = set()
        self._handled_keys: Set[str] = set()
        self._dropped_keys: Set[str] = set()

    def record_handled(self, category: str, symbol: str) -> None:
        key = f"{category}:{symbol}"
        self._seen_keys.add(key)
        self._seen_symbols.add(symbol)
        self._handled_keys.add(key)
        self.handled[category] += 1

    def record_dropped(self, category: str, symbol: str, reason: str) -> None:
        key = f"{category}:{symbol}"
        self._seen_keys.add(key)
        self._seen_symbols.add(symbol)
        self._dropped_keys.add(key)
        self.dropped[category].append((symbol, reason))

    def finish_scope_audit(self, expected_symbols: Iterable[Tuple[str, str]]) -> None:
        for category, symbol in expected_symbols:
            key = f"{category}:{symbol}"
            if key not in self._seen_keys and symbol not in self._seen_symbols:
                self.unvisited[category].append(symbol)

    def summary(self) -> Dict[str, Any]:
        return {
            "handled_total": sum(self.handled.values()),
            "handled_by_category": dict(self.handled),
            "dropped_total": sum(len(v) for v in self.dropped.values()),
            "dropped_by_category": {k: len(v) for k, v in self.dropped.items()},
            "dropped_examples": {k: v[:5] for k, v in self.dropped.items() if v},
            "unvisited_total": sum(len(v) for v in self.unvisited.values()),
            "unvisited_examples": {k: v[:5] for k, v in self.unvisited.items() if v},
            "zero_silent_drops": sum(len(v) for v in self.unvisited.values()) == 0,
        }


# ---------------------------------------------------------------------------
# Dynamic Python Type Lattice (Supporting TyGar Abstraction-Refinement)
# ---------------------------------------------------------------------------


COARSE_PARENTS: Dict[str, str] = {
    "bool": "Number",
    "int": "Number",
    "float": "Number",
    "str": "Text",
    "bytes": "Text",
    "bytearray": "Text",
    "tuple": "Sequence",
    "list": "Sequence",
    "dict": "Mapping",
    "set": "SetLike",
    "frozenset": "SetLike",
    "NoneType": "Null",
}

ALL_COARSE_TYPES: Tuple[str, ...] = (
    "Any",
    "Number",
    "Text",
    "Sequence",
    "Mapping",
    "SetLike",
    "Null",
    "Object",
)


def infer_runtime_type(val: Any) -> str:
    """Infer concrete runtime type tag for ANY Python value (never collapses to 'any')."""
    if val is None:
        return "NoneType"
    t = type(val)
    if t is bool:
        return "bool"
    if t is int:
        return "int"
    if t is float:
        return "float"
    if t is str:
        return "str"
    if t is bytes:
        return "bytes"
    if t is bytearray:
        return "bytearray"
    if t is tuple:
        return "tuple"
    if t is list:
        return "list"
    if t is dict:
        return "dict"
    if t is set:
        return "set"
    if t is frozenset:
        return "frozenset"
    if isinstance(val, re.Pattern):
        return "obj:re.Pattern"
    return f"obj:{t.__module__}.{t.__qualname__}"


def annotation_to_type_tag(ann: Any) -> str:
    """Convert Python type annotation (runtime object or AST) into a TypeLattice tag."""
    if ann is None or ann is inspect.Parameter.empty or ann is Any:
        return "Any"
    if isinstance(ann, ast.AST):
        s = ast.unparse(ann).strip()
    elif isinstance(ann, type):
        if ann is bool:
            return "bool"
        if ann is int:
            return "int"
        if ann is float:
            return "float"
        if ann is str:
            return "str"
        if ann is bytes:
            return "bytes"
        if ann is bytearray:
            return "bytearray"
        if ann is tuple:
            return "tuple"
        if ann is list:
            return "list"
        if ann is dict:
            return "dict"
        if ann is set:
            return "set"
        if ann is frozenset:
            return "frozenset"
        if ann is type(None):
            return "NoneType"
        return f"obj:{ann.__module__}.{ann.__qualname__}"
    else:
        s = str(ann).strip()

    low = s.lower()
    if "|" in low or low.startswith("union[") or low.startswith("optional["):
        return "Any"
    if low in ("bool", "builtins.bool"):
        return "bool"
    if low in ("int", "builtins.int"):
        return "int"
    if low in ("float", "builtins.float"):
        return "float"
    if low in ("str", "builtins.str"):
        return "str"
    if low in ("bytes", "builtins.bytes"):
        return "bytes"
    if low in ("bytearray", "builtins.bytearray"):
        return "bytearray"
    if low in ("none", "nonetype"):
        return "NoneType"
    if low.startswith("tuple"):
        return "tuple"
    if low.startswith("list"):
        return "list"
    if low.startswith("dict") or "mapping" in low:
        return "Mapping" if "mapping" in low else "dict"
    if low.startswith("frozenset"):
        return "frozenset"
    if low.startswith("set"):
        return "set"
    if any(k in low for k in ("sequence", "iterable", "collection")):
        return "Sequence"
    if "number" in low:
        return "Number"
    return "Any"


class TypeLattice:
    """Dynamic coarse-to-concrete Python type lattice supporting TyGar place splitting."""

    def __init__(self, observed_concrete_types: Optional[Iterable[str]] = None) -> None:
        self.concrete_types: Set[str] = set(COARSE_PARENTS.keys())
        if observed_concrete_types:
            for t in observed_concrete_types:
                if t not in ALL_COARSE_TYPES:
                    self.concrete_types.add(t)

    def register_concrete(self, t: str) -> None:
        if t not in ALL_COARSE_TYPES:
            self.concrete_types.add(t)

    def coarse_of(self, t: str) -> str:
        if t in ALL_COARSE_TYPES:
            return t
        if t in COARSE_PARENTS:
            return COARSE_PARENTS[t]
        if t.startswith("obj:"):
            return "Object"
        return "Any"

    def is_subtype(self, sub: str, sup: str) -> bool:
        if sub == sup or sup == "Any":
            return True
        if sub == "bool" and sup in ("int", "float", "Number"):
            return True
        if sub == "int" and sup in ("float", "Number"):
            return True
        if self.coarse_of(sub) == sup:
            return True
        # Strings & bytes are also Python Sequences (iterable & indexable)
        if sub in ("str", "bytes", "bytearray", "Text") and sup == "Sequence":
            return True
        return False

    def direct_refinements(self, place: str) -> List[str]:
        """Return concrete subtypes belonging to a coarse place (used by TyGar splitting)."""
        if place == "Any":
            present_coarse = sorted({self.coarse_of(c) for c in self.concrete_types})
            return present_coarse or ["Number", "Text", "Sequence", "Mapping", "Null", "Object"]
        if place == "Sequence":
            return sorted(c for c in self.concrete_types if c in ("tuple", "list", "str", "bytes", "bytearray"))
        return sorted(c for c in self.concrete_types if self.coarse_of(c) == place and c != place)


# ---------------------------------------------------------------------------
# Uniform Python Callable Abstraction (Arbitrary Arity, Zero Method Split)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class CallableSpec:
    """Uniform descriptor for ANY Python callable (function, method, builtin, op, constructor)."""

    name: str
    callable_obj: Callable[..., Any]
    param_types: Tuple[str, ...]  # positional argument types (arbitrary length 0..N)
    ret_type: str
    expr_template: str  # Python expression template using {0}, {1}, ..., {n-1}
    category: str = "callable"  # builtin | operator | method | constructor | stdlib | helper | regex
    min_arity: int = 0
    max_arity: Optional[int] = None  # None means variadic (*args)
    kwonly_names: Tuple[str, ...] = ()
    kwonly_defaults: Dict[str, Any] = dataclasses.field(default_factory=dict)
    commutative: bool = False
    is_predicate: bool = False
    cost: int = 1
    # Empirical behavioral map discovered by live probing
    empirical_io: List[Tuple[Tuple[Any, ...], Any]] = dataclasses.field(default_factory=list)
    empirical_errors: Set[Tuple[str, ...]] = dataclasses.field(default_factory=set)

    @property
    def arity(self) -> int:
        return len(self.param_types)

    def render_expr(self, arg_exprs: Sequence[str], kw_exprs: Optional[Dict[str, str]] = None) -> str:
        if "{*args}" in self.expr_template:
            joined = ", ".join(arg_exprs)
            if kw_exprs:
                kw_part = ", ".join(f"{k}={v}" for k, v in kw_exprs.items())
                joined = f"{joined}, {kw_part}" if joined else kw_part
            return self.expr_template.replace("{*args}", joined)
        base = self.expr_template.format(*arg_exprs)
        if kw_exprs and base.endswith(")"):
            kw_part = ", ".join(f"{k}={v}" for k, v in kw_exprs.items())
            inner = base[:-1]
            sep = "" if inner.endswith("(") else ", "
            return f"{inner}{sep}{kw_part})"
        return base

    def safe_call(self, args: Sequence[Any], kwargs: Optional[Dict[str, Any]] = None) -> Tuple[bool, Any, Optional[str]]:
        try:
            res = self.callable_obj(*args, **(kwargs or {}))
            return True, res, None
        except SystemExit as exc:
            return False, None, f"SystemExit: {exc}"
        except Exception as exc:
            return False, None, f"{type(exc).__name__}: {exc}"


# Unsafe callables we explicitly record as dropped (never silently skipped!)
_UNSAFE_CALLABLE_NAMES: Set[str] = {
    "eval", "exec", "compile", "open", "input", "breakpoint", "exit", "quit",
    "help", "print", "__import__", "globals", "locals", "vars", "delattr", "setattr",
    "system", "popen", "remove", "unlink", "rmdir", "rmtree", "kill", "fork", "spawn",
    "run", "Popen", "call", "check_call", "check_output", "sleep",
    "main", "prcal", "prmonth", "prweek", "pprint", "pp", "interact", "test", "edit",
    "setlocale", "setfirstweekday", "resetwarnings", "simplefilter", "filterwarnings",
    "urlopen", "urlretrieve", "urlcleanup", "build_opener", "install_opener",
}

_SAFE_STDLIB_MODULES_FOR_REFLECTION: Set[str] = {
    "math", "operator", "itertools", "functools", "collections", "re", "string",
    "base64", "binascii", "urllib", "urllib.parse", "email", "email.utils",
    "datetime", "calendar", "colorsys", "difflib", "fnmatch", "fractions",
    "mimetypes", "pprint", "statistics", "ipaddress", "uuid", "json", "html",
    "posixpath", "ntpath", "os.path", "pathlib", "struct", "textwrap", "unicodedata",
}


def _safe_lshift(a: int, b: int) -> int:
    if isinstance(a, int) and isinstance(b, int) and 0 <= b <= 256:
        return a << b
    raise ValueError("shift_oob")


def _safe_rshift(a: int, b: int) -> int:
    if isinstance(a, int) and isinstance(b, int) and 0 <= b <= 256:
        return a >> b
    raise ValueError("shift_oob")


def _safe_pow(a: Any, b: Any) -> Any:
    if isinstance(b, (int, float)) and abs(b) <= 32:
        return a ** b
    raise ValueError("pow_oob")


class CallableUniverse:
    """Harvests, profiles, and indexes EVERY Python callable in scope with zero silent drops."""

    def __init__(self, lattice: Optional[TypeLattice] = None) -> None:
        self.lattice = lattice or TypeLattice()
        self.coverage = CallableCoverageGate()
        self.specs: Dict[str, CallableSpec] = {}
        self.namespace: Dict[str, Any] = {}
        self.constants: Dict[str, Any] = {}

    def register(self, spec: CallableSpec) -> None:
        if spec.name in self.specs:
            return
        self.specs[spec.name] = spec
        self.coverage.record_handled(spec.category, spec.name)

    def all_specs(self) -> List[CallableSpec]:
        return list(self.specs.values())

    def register_core_python_callables(self, sample_values: Sequence[Any] = ()) -> None:
        """Register general Python operators, builtins, constructors, and core type methods uniformly."""
        # 1. Core operators (multi-type, NOT restricted to int!)
        core_ops: List[CallableSpec] = [
            CallableSpec("op_add_num", operator.add, ("Number", "Number"), "Number", "({0} + {1})", "operator", 2, 2, commutative=True),
            CallableSpec("op_sub_num", operator.sub, ("Number", "Number"), "Number", "({0} - {1})", "operator", 2, 2),
            CallableSpec("op_mul_num", operator.mul, ("Number", "Number"), "Number", "({0} * {1})", "operator", 2, 2, commutative=True),
            CallableSpec("op_truediv", operator.truediv, ("Number", "Number"), "float", "({0} / {1})", "operator", 2, 2),
            CallableSpec("op_floordiv", operator.floordiv, ("Number", "Number"), "Number", "({0} // {1})", "operator", 2, 2),
            CallableSpec("op_mod", operator.mod, ("Number", "Number"), "Number", "({0} % {1})", "operator", 2, 2),
            CallableSpec("op_neg", operator.neg, ("Number",), "Number", "(-{0})", "operator", 1, 1),
            CallableSpec("op_abs", abs, ("Number",), "Number", "abs({0})", "builtin", 1, 1),
            CallableSpec("op_pow", _safe_pow, ("Number", "Number"), "Number", "({0} ** {1})", "operator", 2, 2),
            CallableSpec("op_bit_and", operator.and_, ("int", "int"), "int", "({0} & {1})", "operator", 2, 2, commutative=True),
            CallableSpec("op_bit_or", operator.or_, ("int", "int"), "int", "({0} | {1})", "operator", 2, 2, commutative=True),
            CallableSpec("op_bit_xor", operator.xor, ("int", "int"), "int", "({0} ^ {1})", "operator", 2, 2, commutative=True),
            CallableSpec("op_bit_not", lambda a: (~a) if type(a) is int else (_ for _ in ()).throw(TypeError("int")), ("int",), "int", "(~{0})", "operator", 1, 1),
            CallableSpec("op_lshift", _safe_lshift, ("int", "int"), "int", "({0} << {1})", "operator", 2, 2),
            CallableSpec("op_rshift", _safe_rshift, ("int", "int"), "int", "({0} >> {1})", "operator", 2, 2),
            CallableSpec("op_min2", min, ("Number", "Number"), "Number", "min({0}, {1})", "builtin", 2, 2, commutative=True),
            CallableSpec("op_max2", max, ("Number", "Number"), "Number", "max({0}, {1})", "builtin", 2, 2, commutative=True),
            # String / bytes / sequence operations
            CallableSpec("op_concat_str", lambda a, b: a + b if isinstance(a, str) and isinstance(b, str) else (_ for _ in ()).throw(TypeError("str")), ("str", "str"), "str", "({0} + {1})", "operator", 2, 2),
            CallableSpec("op_concat_seq", lambda a, b: a + b if type(a) is type(b) and isinstance(a, (list, tuple, bytes)) else (_ for _ in ()).throw(TypeError("seq")), ("Sequence", "Sequence"), "Sequence", "({0} + {1})", "operator", 2, 2),
            CallableSpec("op_len", len, ("Sequence",), "int", "len({0})", "builtin", 1, 1),
            CallableSpec("op_len_map", len, ("Mapping",), "int", "len({0})", "builtin", 1, 1),
            CallableSpec("op_getitem", operator.getitem, ("Sequence", "int"), "Any", "({0}[{1}])", "operator", 2, 2),
            CallableSpec("op_slice_from", lambda s, i: s[i:], ("Sequence", "int"), "Sequence", "({0}[{1}:])", "operator", 2, 2),
            CallableSpec("op_slice_to", lambda s, i: s[:i], ("Sequence", "int"), "Sequence", "({0}[:{1}])", "operator", 2, 2),
            CallableSpec("op_slice_range", lambda s, i, j: s[i:j], ("Sequence", "int", "int"), "Sequence", "({0}[{1}:{2}])", "operator", 3, 3),
            CallableSpec("op_dict_get", lambda d, k: d[k] if isinstance(d, dict) else (_ for _ in ()).throw(TypeError("dict")), ("dict", "Any"), "Any", "({0}[{1}])", "operator", 2, 2),
            # Universal constructors (treating constructors as ordinary callables!)
            CallableSpec("ctor_int", int, ("Any",), "int", "int({0})", "constructor", 1, 1),
            CallableSpec("ctor_float", float, ("Any",), "float", "float({0})", "constructor", 1, 1),
            CallableSpec("ctor_bool", bool, ("Any",), "bool", "bool({0})", "constructor", 1, 1, is_predicate=True),
            CallableSpec("ctor_str", str, ("Any",), "str", "str({0})", "constructor", 1, 1),
            CallableSpec("ctor_list", list, ("Sequence",), "list", "list({0})", "constructor", 1, 1),
            CallableSpec("ctor_list_1", lambda x: [x], ("Any",), "list", "[{0}]", "constructor", 1, 1),
            CallableSpec("ctor_list_empty", lambda: [], (), "list", "[]", "constructor", 0, 0),
            CallableSpec("ctor_tuple", tuple, ("Sequence",), "tuple", "tuple({0})", "constructor", 1, 1),
            CallableSpec("ctor_tuple_1", lambda x: (x,), ("Any",), "tuple", "({0},)", "constructor", 1, 1),
            CallableSpec("ctor_tuple_2", lambda a, b: (a, b), ("Any", "Any"), "tuple", "({0}, {1})", "constructor", 2, 2),
            CallableSpec("ctor_tuple_3", lambda a, b, c: (a, b, c), ("Any", "Any", "Any"), "tuple", "({0}, {1}, {2})", "constructor", 3, 3),
            CallableSpec("ctor_set", set, ("Sequence",), "set", "set({0})", "constructor", 1, 1),
            CallableSpec("ctor_sorted", sorted, ("Sequence",), "list", "sorted({0})", "builtin", 1, 1),
            CallableSpec("ctor_reversed_list", lambda s: list(reversed(s)), ("Sequence",), "list", "list(reversed({0}))", "builtin", 1, 1),
            # Core unbound methods (uniform callables taking receiver as arg 0!)
            CallableSpec("str_strip", str.strip, ("str",), "str", "{0}.strip()", "method", 1, 1),
            CallableSpec("str_lstrip", str.lstrip, ("str",), "str", "{0}.lstrip()", "method", 1, 1),
            CallableSpec("str_rstrip", str.rstrip, ("str",), "str", "{0}.rstrip()", "method", 1, 1),
            CallableSpec("str_strip_chars", str.strip, ("str", "str"), "str", "{0}.strip({1})", "method", 2, 2),
            CallableSpec("str_lower", str.lower, ("str",), "str", "{0}.lower()", "method", 1, 1),
            CallableSpec("str_upper", str.upper, ("str",), "str", "{0}.upper()", "method", 1, 1),
            CallableSpec("str_split_ws", str.split, ("str",), "list", "{0}.split()", "method", 1, 1),
            CallableSpec("str_split_sep", str.split, ("str", "str"), "list", "{0}.split({1})", "method", 2, 2),
            CallableSpec("str_rsplit_1", lambda s, sep: s.rsplit(sep, 1), ("str", "str"), "list", "{0}.rsplit({1}, 1)", "method", 2, 2),
            CallableSpec("str_split_1", lambda s, sep: s.split(sep, 1), ("str", "str"), "list", "{0}.split({1}, 1)", "method", 2, 2),
            CallableSpec("str_partition", str.partition, ("str", "str"), "tuple", "{0}.partition({1})", "method", 2, 2),
            CallableSpec("str_rpartition", str.rpartition, ("str", "str"), "tuple", "{0}.rpartition({1})", "method", 2, 2),
            CallableSpec("str_join", str.join, ("str", "Sequence"), "str", "{0}.join({1})", "method", 2, 2),
            CallableSpec("str_replace", str.replace, ("str", "str", "str"), "str", "{0}.replace({1}, {2})", "method", 3, 3),
            CallableSpec("str_find", str.find, ("str", "str"), "int", "{0}.find({1})", "method", 2, 2),
            CallableSpec("str_rfind", str.rfind, ("str", "str"), "int", "{0}.rfind({1})", "method", 2, 2),
            CallableSpec("str_encode_utf8", lambda s: s.encode("utf-8"), ("str",), "bytes", "{0}.encode('utf-8')", "method", 1, 1),
            CallableSpec("bytes_decode_utf8", lambda b: b.decode("utf-8"), ("bytes",), "str", "{0}.decode('utf-8')", "method", 1, 1),
            CallableSpec("dict_keys_list", lambda d: list(d.keys()), ("dict",), "list", "list({0}.keys())", "method", 1, 1),
            CallableSpec("dict_values_list", lambda d: list(d.values()), ("dict",), "list", "list({0}.values())", "method", 1, 1),
            CallableSpec("dict_items_list", lambda d: list(d.items()), ("dict",), "list", "list({0}.items())", "method", 1, 1),
            # Boolean predicates (also uniform callables!)
            CallableSpec("pred_eq", operator.eq, ("Any", "Any"), "bool", "({0} == {1})", "operator", 2, 2, commutative=True, is_predicate=True),
            CallableSpec("pred_ne", operator.ne, ("Any", "Any"), "bool", "({0} != {1})", "operator", 2, 2, commutative=True, is_predicate=True),
            CallableSpec("pred_lt", operator.lt, ("Any", "Any"), "bool", "({0} < {1})", "operator", 2, 2, is_predicate=True),
            CallableSpec("pred_le", operator.le, ("Any", "Any"), "bool", "({0} <= {1})", "operator", 2, 2, is_predicate=True),
            CallableSpec("pred_gt", operator.gt, ("Any", "Any"), "bool", "({0} > {1})", "operator", 2, 2, is_predicate=True),
            CallableSpec("pred_ge", operator.ge, ("Any", "Any"), "bool", "({0} >= {1})", "operator", 2, 2, is_predicate=True),
            CallableSpec("pred_in", lambda a, b: a in b, ("Any", "Any"), "bool", "({0} in {1})", "operator", 2, 2, is_predicate=True),
            CallableSpec("pred_not", operator.not_, ("Any",), "bool", "(not {0})", "operator", 1, 1, is_predicate=True),
            CallableSpec("pred_is_none", lambda x: x is None, ("Any",), "bool", "({0} is None)", "operator", 1, 1, is_predicate=True),
            CallableSpec("pred_startswith", str.startswith, ("str", "str"), "bool", "{0}.startswith({1})", "method", 2, 2, is_predicate=True),
            CallableSpec("pred_endswith", str.endswith, ("str", "str"), "bool", "{0}.endswith({1})", "method", 2, 2, is_predicate=True),
        ]
        for sp in core_ops:
            self.register(sp)

        # 2. Reflect methods directly from custom runtime objects present in sample_values!
        seen_obj_types: Set[type] = set()
        for v in sample_values:
            t = type(v)
            if t in (type(None), bool, int, float, str, bytes, bytearray, tuple, list, dict, set, frozenset):
                continue
            if t in seen_obj_types:
                continue
            seen_obj_types.add(t)
            t_tag = infer_runtime_type(v)
            self.lattice.register_concrete(t_tag)
            # Support unary negation/abs if custom numeric/timedelta object supports it
            if hasattr(t, "__neg__"):
                self.register(CallableSpec(f"obj_neg_{t.__name__}", operator.neg, (t_tag,), t_tag, "(-{0})", "operator", 1, 1))
            if hasattr(t, "__abs__"):
                self.register(CallableSpec(f"obj_abs_{t.__name__}", abs, (t_tag,), t_tag, "abs({0})", "builtin", 1, 1))
            for attr_name in sorted(dir(t)):
                if attr_name.startswith("_"):
                    continue
                try:
                    attr = getattr(t, attr_name)
                except Exception:
                    continue
                if callable(attr):
                    self._wrap_python_callable(
                        name=f"method_{t.__name__}_{attr_name}",
                        fn=attr,
                        expr_head=f"{{0}}.{attr_name}",
                        category="method",
                        receiver_type=t_tag,
                        sample_values=sample_values,
                    )

    def _wrap_python_callable(
        self,
        name: str,
        fn: Callable[..., Any],
        expr_head: str,
        category: str,
        receiver_type: Optional[str] = None,
        sample_values: Sequence[Any] = (),
        cost: int = 1,
    ) -> Optional[CallableSpec]:
        """Reflect ANY Python callable via inspect.signature — ZERO arity cap, handles *args/defaults/kwonly."""
        raw_name = getattr(fn, "__name__", name)
        if raw_name in _UNSAFE_CALLABLE_NAMES or name in _UNSAFE_CALLABLE_NAMES:
            self.coverage.record_dropped(category, name, "unsafe_side_effect_callable")
            return None

        def _resolve_ann(ann: Any) -> str:
            tag = annotation_to_type_tag(ann)
            if tag == "Any" and isinstance(ann, str):
                short = ann.strip().split(".")[-1]
                for ct in sorted(self.lattice.concrete_types):
                    if ct.startswith("obj:") and (ct.endswith(f".{short}") or ct.endswith(f".{ann.strip()}")):
                        return ct
                if short and short[0].isupper() and short not in ("Any", "Optional", "Union", "Callable", "Iterable", "Sequence", "Mapping", "List", "Dict", "Tuple", "Set"):
                    return f"obj:local.{short}"
            return tag

        try:
            sig = inspect.signature(fn)
        except (ValueError, TypeError):
            # Builtin C callable without inspectable signature: register as unary/binary Any -> Any
            if receiver_type is not None:
                spec = CallableSpec(
                    name=name,
                    callable_obj=fn,
                    param_types=(receiver_type,),
                    ret_type="Any",
                    expr_template=f"{expr_head}()",
                    category=category,
                    min_arity=1,
                    max_arity=1,
                    cost=cost,
                )
            else:
                spec = CallableSpec(
                    name=name,
                    callable_obj=fn,
                    param_types=("Any",),
                    ret_type="Any",
                    expr_template=f"{expr_head}({{0}})",
                    category=category,
                    min_arity=1,
                    max_arity=None,
                    cost=cost,
                )
            self.register(spec)
            return spec

        try:
            hints = get_type_hints(fn)
        except Exception:
            hints = dict(getattr(fn, "__annotations__", {}) or {})

        pos_params: List[inspect.Parameter] = []
        kwonly_names: List[str] = []
        kwonly_defaults: Dict[str, Any] = {}
        has_varargs = False
        min_pos = 0

        for idx, (pname, p) in enumerate(sig.parameters.items()):
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
                pos_params.append(p)
                if p.default is inspect.Parameter.empty:
                    min_pos += 1
            elif p.kind == inspect.Parameter.VAR_POSITIONAL:
                has_varargs = True
            elif p.kind == inspect.Parameter.KEYWORD_ONLY:
                kwonly_names.append(pname)
                if p.default is not inspect.Parameter.empty:
                    kwonly_defaults[pname] = p.default

        param_types: List[str] = []
        for idx, p in enumerate(pos_params):
            if idx == 0 and receiver_type is not None:
                param_types.append(receiver_type)
            else:
                ann = hints.get(p.name, p.annotation)
                param_types.append(_resolve_ann(ann))

        ret_ann = hints.get("return", sig.return_annotation)
        ret_type = _resolve_ann(ret_ann)

        # Register the full-arity callable (0..N args — ZERO 2-arg or 6-arg cap!)
        if has_varargs and not pos_params:
            # Pure *args callable: provide 1-arg, 2-arg, and variadic forms cleanly
            spec = CallableSpec(
                name=name,
                callable_obj=fn,
                param_types=("Any",),
                ret_type=ret_type,
                expr_template=f"{expr_head}({{*args}})",
                category=category,
                min_arity=0,
                max_arity=None,
                kwonly_names=tuple(kwonly_names),
                kwonly_defaults=kwonly_defaults,
                is_predicate=(ret_type == "bool"),
                cost=cost,
            )
            self.register(spec)
            return spec

        # Build both required-only arity and full positional arity when defaults exist!
        arities_to_register: List[int] = sorted({min_pos, len(pos_params)})
        first_spec: Optional[CallableSpec] = None
        for ar in arities_to_register:
            pt = tuple(param_types[:ar])
            if receiver_type is not None:
                rest_args = ", ".join(f"{{{i}}}" for i in range(1, ar))
                tmpl = f"{expr_head}({rest_args})"
            else:
                args_str = ", ".join(f"{{{i}}}" for i in range(ar))
                tmpl = f"{expr_head}({args_str})"
            sp_name = name if ar == arities_to_register[0] else f"{name}__arity{ar}"
            spec = CallableSpec(
                name=sp_name,
                callable_obj=fn,
                param_types=pt,
                ret_type=ret_type,
                expr_template=tmpl,
                category=category,
                min_arity=min_pos,
                max_arity=None if has_varargs else len(pos_params),
                kwonly_names=tuple(kwonly_names),
                kwonly_defaults=kwonly_defaults,
                is_predicate=(ret_type == "bool"),
                cost=cost,
            )
            self.register(spec)
            if first_spec is None:
                first_spec = spec
        return first_spec

    def harvest_from_context(
        self,
        one_hop_context: str = "",
        extra_namespace: Optional[Dict[str, Any]] = None,
        nominated_callables: Optional[Dict[str, Callable[..., Any]]] = None,
        tight_one_hop_symbols: Optional[Dict[str, Any]] = None,
        sample_values: Sequence[Any] = (),
        reflect_imported_modules: bool = True,
    ) -> Dict[str, Any]:
        """Harvest ALL callables from 1-hop context, imports, objects, and nominations via real Python reflection."""
        self.register_core_python_callables(sample_values=sample_values)

        ns: Dict[str, Any] = {"__name__": "__universal_scope__"}
        if extra_namespace:
            ns.update(extra_namespace)

        expected_symbols: List[Tuple[str, str]] = []
        tree: Optional[ast.Module] = None
        if one_hop_context and one_hop_context.strip():
            try:
                tree = ast.parse(one_hop_context)
            except SyntaxError as exc:
                self.coverage.record_dropped("context_parse", "one_hop_context", f"SyntaxError: {exc}")

        if tree is not None:
            for node in tree.body:
                if isinstance(node, ast.ImportFrom) and node.level and node.level > 0:
                    for alias in node.names:
                        self.coverage.record_dropped("relative_import", alias.asname or alias.name, "relative_import_outside_package")
                    continue
                try:
                    mod = ast.Module(body=[node], type_ignores=[])
                    exec(compile(mod, "<one_hop>", "exec"), ns)
                except Exception as exc:
                    nm = getattr(node, "name", type(node).__name__)
                    self.coverage.record_dropped("context_exec", str(nm), f"{type(exc).__name__}: {exc}")

        self.namespace.update(ns)

        # Reflect every non-dunder binding in namespace (functions, classes, imported callables, modules, regexes, constants)
        for sym_name, obj in sorted(ns.items()):
            if sym_name.startswith("__"):
                continue
            expected_symbols.append(("scope", sym_name))
            if isinstance(obj, types.ModuleType):
                self.coverage.record_handled("module", sym_name)
                mod_name = getattr(obj, "__name__", sym_name)
                if reflect_imported_modules:
                    mods_to_reflect: List[Tuple[str, types.ModuleType]] = []
                    if mod_name in _SAFE_STDLIB_MODULES_FOR_REFLECTION or any(mod_name.startswith(m + ".") for m in _SAFE_STDLIB_MODULES_FOR_REFLECTION):
                        mods_to_reflect.append((sym_name, obj))
                    # Also reflect 1-level imported submodules (e.g. `import urllib.parse` binds `urllib` with submodule `urllib.parse`!)
                    for sub_attr_name, sub_obj in inspect.getmembers(obj):
                        if sub_attr_name.startswith("_") or not isinstance(sub_obj, types.ModuleType):
                            continue
                        sub_mod_name = getattr(sub_obj, "__name__", "")
                        if sub_mod_name in _SAFE_STDLIB_MODULES_FOR_REFLECTION or any(sub_mod_name.startswith(m + ".") for m in _SAFE_STDLIB_MODULES_FOR_REFLECTION):
                            mods_to_reflect.append((f"{sym_name}.{sub_attr_name}", sub_obj))
                    for expr_mod_prefix, mod_obj in mods_to_reflect:
                        for attr_name, attr_obj in inspect.getmembers(mod_obj):
                            if attr_name.startswith("_") or not callable(attr_obj):
                                continue
                            if isinstance(attr_obj, type) and issubclass(attr_obj, BaseException):
                                self.coverage.record_dropped("exception_class", f"{expr_mod_prefix}.{attr_name}", "exception_type")
                                continue
                            safe_id = expr_mod_prefix.replace(".", "_")
                            self._wrap_python_callable(
                                name=f"mod_{safe_id}_{attr_name}",
                                fn=attr_obj,
                                expr_head=f"{expr_mod_prefix}.{attr_name}",
                                category="stdlib",
                                sample_values=sample_values,
                                cost=1,
                            )
            elif isinstance(obj, re.Pattern):
                self.constants[sym_name] = obj
                self.coverage.record_handled("regex", sym_name)
                self.register(CallableSpec(f"regex_{sym_name}_match", lambda s, _p=obj: bool(_p.match(s)) if isinstance(s, str) else False, ("str",), "bool", f"bool({sym_name}.match({{0}}))", "regex", 1, 1, is_predicate=True))
                self.register(CallableSpec(f"regex_{sym_name}_search", lambda s, _p=obj: bool(_p.search(s)) if isinstance(s, str) else False, ("str",), "bool", f"bool({sym_name}.search({{0}}))", "regex", 1, 1, is_predicate=True))
                self.register(CallableSpec(f"regex_{sym_name}_sub_empty", lambda s, _p=obj: _p.sub("", s) if isinstance(s, str) else "", ("str",), "str", f"{sym_name}.sub('', {{0}})", "regex", 1, 1))
                self.register(CallableSpec(f"regex_{sym_name}_sub", lambda repl, s, _p=obj: _p.sub(repl, s), ("str", "str"), "str", f"{sym_name}.sub({{0}}, {{1}})", "regex", 2, 2))
                self.register(CallableSpec(f"regex_{sym_name}_findall", lambda s, _p=obj: _p.findall(s), ("str",), "list", f"{sym_name}.findall({{0}})", "regex", 1, 1))
                self.register(CallableSpec(f"regex_{sym_name}_split", lambda s, _p=obj: _p.split(s), ("str",), "list", f"{sym_name}.split({{0}})", "regex", 1, 1))
            elif callable(obj):
                if isinstance(obj, type) and issubclass(obj, BaseException):
                    self.coverage.record_dropped("exception_class", sym_name, "exception_type")
                    continue
                # Still record symbol for scope audit under its actual name
                self.coverage.record_handled("helper", sym_name)
                self._wrap_python_callable(
                    name=f"fn_{sym_name}",
                    fn=obj,
                    expr_head=sym_name,
                    category="helper",
                    sample_values=sample_values,
                    cost=1,
                )
            else:
                # Constants (numbers, strings, collections, sentinels)
                self.constants[sym_name] = obj
                self.lattice.register_concrete(infer_runtime_type(obj))
                self.coverage.record_handled("constant", sym_name)
                if isinstance(obj, (set, frozenset, tuple, list, dict)) and 0 < len(obj) <= 128:
                    self.register(
                        CallableSpec(
                            name=f"in_const_{sym_name}",
                            callable_obj=lambda x, _c=obj: x in _c,
                            param_types=("Any",),
                            ret_type="bool",
                            expr_template=f"({{0}} in {sym_name})",
                            category="helper",
                            min_arity=1,
                            max_arity=1,
                            is_predicate=True,
                        )
                    )

        # Incorporate tight_one_hop_symbols metadata
        for sym_name, info in sorted((tight_one_hop_symbols or {}).items()):
            if not isinstance(info, dict):
                continue
            kind = info.get("kind")
            if kind == "regex_pattern" and isinstance(info.get("pattern"), str):
                try:
                    pat_obj = re.compile(info["pattern"], int(info.get("flags", 0)))
                    self.namespace.setdefault(sym_name, pat_obj)
                    self.constants.setdefault(sym_name, pat_obj)
                    self.register(CallableSpec(f"regex_{sym_name}_match", lambda s, _p=pat_obj: bool(_p.match(s)) if isinstance(s, str) else False, ("str",), "bool", f"bool({sym_name}.match({{0}}))", "regex", 1, 1, is_predicate=True))
                    self.register(CallableSpec(f"regex_{sym_name}_sub_empty", lambda s, _p=pat_obj: _p.sub("", s) if isinstance(s, str) else "", ("str",), "str", f"{sym_name}.sub('', {{0}})", "regex", 1, 1))
                except Exception as exc:
                    self.coverage.record_dropped("tight_symbol", sym_name, f"regex_compile: {exc}")
            elif kind in ("collection_constant", "scalar_constant") and isinstance(info.get("repr"), str):
                try:
                    val = ast.literal_eval(info["repr"])
                    self.namespace.setdefault(sym_name, val)
                    self.constants.setdefault(sym_name, val)
                    self.lattice.register_concrete(infer_runtime_type(val))
                    self.coverage.record_handled("tight_constant", sym_name)
                except Exception as exc:
                    self.coverage.record_dropped("tight_symbol", sym_name, f"literal_eval: {exc}")

        # Explicit nominated callables (always treated uniformly!)
        for nom_name, nom_fn in sorted((nominated_callables or {}).items()):
            if callable(nom_fn):
                self.namespace.setdefault(nom_name, nom_fn)
                self._wrap_python_callable(
                    name=f"nom_{nom_name}",
                    fn=nom_fn,
                    expr_head=nom_name,
                    category="nominated",
                    sample_values=sample_values,
                    cost=1,
                )
            else:
                self.coverage.record_dropped("nominated", nom_name, "not_callable")

        self.coverage.finish_scope_audit(expected_symbols)
        return self.coverage.summary()
