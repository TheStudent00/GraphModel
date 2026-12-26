"""Python target-side reflection & dynamic-type adapter into literal Hoogle+ / TYGAR.

Maps Python runtime values, type hints, functions, bound/unbound methods, builtins,
operators, constructors, stdlib/package callables, and 1-hop helpers into Hoogle+
`Environment`, `RSchema`, `Goal`, and executable Python namespaces — audited by
`PythonCoverageRecorder` (adapted from PseudoCoup_v4) so ZERO callables or
constructs are silently dropped.
"""

from __future__ import annotations

import ast
import inspect
import re
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

from ..hoogle_plus.checker import run_python_checks
from ..hoogle_plus.synthesize import synthesize_collect
from ..synquid.logic import FTRUE
from ..synquid.program import add_argument, add_poly_variable, add_type_var, add_variable
from ..synquid.type import type_vars_of
from ..types.environment import Environment, empty_env
from ..types.experiments import RefineStrategy, SearchParams, TimeStatistics
from ..types.filtering import FilterState, empty_filter_state
from ..types.program import Goal, PHole, Program, RProgram
from ..types.type import ANY_T, DatatypeT, ForallT, FunctionT, Monotype, RSchema, RType, ScalarT, TypeVarT
from .coverage_gate import PythonCoverageRecorder
from .python_emitter import compile_program_to_callable


def dt(name: str, *args: RType) -> RType:
    """Helper constructing a Hoogle+ DatatypeT RType."""
    return ScalarT(DatatypeT(name, tuple(args), ()), FTRUE)


def tv(name: str) -> RType:
    """Helper constructing a Hoogle+ TypeVarT RType."""
    return ScalarT(TypeVarT((), name), FTRUE)


def fn_type(arg_types: Sequence[RType], ret_type: RType, arg_names: Optional[Sequence[str]] = None) -> RType:
    cur = ret_type
    names = list(arg_names) if arg_names else [f"a{i}" for i in range(len(arg_types))]
    for nm, at in reversed(list(zip(names, arg_types))):
        cur = FunctionT(nm, at, cur)
    return cur


def quantify_free_vars(t: RType, bound: Set[str] = frozenset()) -> RSchema:  # type: ignore[assignment]
    """Wrap any free TypeVarTs in `ForallT` to form a valid polymorphic RSchema."""
    free = sorted(type_vars_of(t) - set(bound))
    sch: RSchema = Monotype(t)
    for v in reversed(free):
        sch = ForallT(v, sch)
    return sch


def python_value_to_rtype(val: Any) -> RType:
    """Infer a rich Hoogle+ parametric RType from a live Python runtime value."""
    if val is None:
        return dt("NoneType")
    if isinstance(val, bool):
        return dt("Bool")
    if isinstance(val, int):
        return dt("Int")
    if isinstance(val, float):
        return dt("Float")
    if isinstance(val, str):
        return dt("Str")
    if isinstance(val, bytes):
        return dt("Bytes")
    if isinstance(val, list):
        if not val:
            return dt("List", tv("a"))
        elem_tys = {python_value_to_rtype(x) for x in val[:8]}
        elem = next(iter(elem_tys)) if len(elem_tys) == 1 else tv("a")
        return dt("List", elem)
    if isinstance(val, tuple):
        if len(val) == 2:
            return dt("Pair", python_value_to_rtype(val[0]), python_value_to_rtype(val[1]))
        if not val:
            return dt("Tuple0")
        return dt(f"Tuple{len(val)}", *(python_value_to_rtype(x) for x in val))
    if isinstance(val, (set, frozenset)):
        if not val:
            return dt("Set", tv("a"))
        elem_tys = {python_value_to_rtype(x) for x in list(val)[:8]}
        elem = next(iter(elem_tys)) if len(elem_tys) == 1 else tv("a")
        return dt("Set", elem)
    if isinstance(val, dict):
        if not val:
            return dt("Dict", tv("k"), tv("v"))
        ks = {python_value_to_rtype(k) for k in list(val.keys())[:8]}
        vs = {python_value_to_rtype(v) for v in list(val.values())[:8]}
        kt = next(iter(ks)) if len(ks) == 1 else tv("k")
        vt = next(iter(vs)) if len(vs) == 1 else tv("v")
        return dt("Dict", kt, vt)
    if isinstance(val, re.Pattern):
        return dt("RegexPattern")
    if callable(val):
        return dt("Fun", tv("a"), tv("b"))
    return dt(f"Obj_{type(val).__name__}")


def python_annotation_to_rtype(ann: Any, var_prefix: str = "t") -> RType:
    """Translate a Python PEP-484 / runtime type annotation into Hoogle+ RType."""
    if ann is inspect.Parameter.empty or ann is Any or ann is object:
        return tv(f"{var_prefix}_any")
    if ann is type(None) or ann is None:
        return dt("NoneType")
    if ann is bool:
        return dt("Bool")
    if ann is int:
        return dt("Int")
    if ann is float:
        return dt("Float")
    if ann is str:
        return dt("Str")
    if ann is bytes:
        return dt("Bytes")
    if ann is list:
        return dt("List", tv(f"{var_prefix}_el"))
    if ann is set or ann is frozenset:
        return dt("Set", tv(f"{var_prefix}_el"))
    if ann is dict:
        return dt("Dict", tv(f"{var_prefix}_k"), tv(f"{var_prefix}_v"))
    if ann is tuple:
        return dt("Pair", tv(f"{var_prefix}_0"), tv(f"{var_prefix}_1"))
    if ann is re.Pattern:
        return dt("RegexPattern")

    origin = get_origin(ann)
    args = get_args(ann)
    if origin in (list, Sequence):
        elem = python_annotation_to_rtype(args[0], f"{var_prefix}0") if args else tv(f"{var_prefix}_el")
        return dt("List", elem)
    if origin in (set, frozenset):
        elem = python_annotation_to_rtype(args[0], f"{var_prefix}0") if args else tv(f"{var_prefix}_el")
        return dt("Set", elem)
    if origin is dict:
        kt = python_annotation_to_rtype(args[0], f"{var_prefix}k") if len(args) > 0 else tv(f"{var_prefix}_k")
        vt = python_annotation_to_rtype(args[1], f"{var_prefix}v") if len(args) > 1 else tv(f"{var_prefix}_v")
        return dt("Dict", kt, vt)
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return dt("List", python_annotation_to_rtype(args[0], f"{var_prefix}0"))
        if len(args) == 2:
            return dt(
                "Pair",
                python_annotation_to_rtype(args[0], f"{var_prefix}0"),
                python_annotation_to_rtype(args[1], f"{var_prefix}1"),
            )
        if args:
            return dt(
                f"Tuple{len(args)}",
                *(python_annotation_to_rtype(a, f"{var_prefix}{i}") for i, a in enumerate(args)),
            )
    if origin is Callable or (origin is not None and getattr(origin, "__name__", "") == "Callable"):
        if len(args) == 2 and isinstance(args[0], list) and len(args[0]) == 1:
            return FunctionT(
                "farg",
                python_annotation_to_rtype(args[0][0], f"{var_prefix}a"),
                python_annotation_to_rtype(args[1], f"{var_prefix}r"),
            )
        return dt("Fun", tv(f"{var_prefix}a"), tv(f"{var_prefix}r"))
    if isinstance(ann, type):
        return dt(f"Obj_{ann.__name__}")
    if isinstance(ann, str):
        low = ann.strip()
        base_map = {"int": "Int", "float": "Float", "bool": "Bool", "str": "Str", "bytes": "Bytes", "None": "NoneType"}
        if low in base_map:
            return dt(base_map[low])
        if low.startswith("list[") or low.startswith("List["):
            inner = low[5:-1].strip()
            return dt("List", python_annotation_to_rtype(inner, f"{var_prefix}0"))
        if low.startswith("tuple[") or low.startswith("Tuple["):
            parts = [p.strip() for p in low[6:-1].split(",")]
            if len(parts) == 2:
                return dt("Pair", python_annotation_to_rtype(parts[0], f"{var_prefix}0"), python_annotation_to_rtype(parts[1], f"{var_prefix}1"))
        return tv(f"{var_prefix}_str")
    return tv(f"{var_prefix}_u")


@dataclass
class PythonSynthesisProblem:
    """A Python API synthesis task bridged directly into literal Hoogle+ / TYGAR."""
    fn_name: str
    param_names: List[str]
    param_types: List[RType]
    return_type: RType
    env: Environment
    exec_namespace: Dict[str, Any] = field(default_factory=dict)
    symbol_templates: Dict[str, str] = field(default_factory=dict)
    worked_io: List[Tuple[Tuple[Any, ...], Any]] = field(default_factory=list)
    test_inputs: List[Tuple[Any, ...]] = field(default_factory=list)
    coverage: PythonCoverageRecorder = field(default_factory=PythonCoverageRecorder)


def register_python_callable(
    env: Environment,
    exec_ns: Dict[str, Any],
    symbol_templates: Dict[str, str],
    coverage: PythonCoverageRecorder,
    name: str,
    fn: Callable[..., Any],
    schema: Optional[RSchema] = None,
    template: Optional[str] = None,
    sample_values: Optional[Sequence[Any]] = None,
) -> Environment:
    """Register ANY Python callable (arbitrary arity, method, builtin, stdlib, lambda, ctor)."""
    safe_sym = re.sub(r"[^A-Za-z0-9_]", "_", name)
    exec_ns[safe_sym] = fn
    if template is not None:
        symbol_templates[safe_sym] = template

    if schema is None:
        try:
            sig = inspect.signature(fn)
            try:
                hints = get_type_hints(fn)
            except Exception:
                hints = {}
            arg_types: List[RType] = []
            arg_names: List[str] = []
            for idx, (pname, param) in enumerate(sig.parameters.items()):
                if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                    continue
                if param.default is not inspect.Parameter.empty and idx >= 1 and len(arg_types) >= 1:
                    # Include required positional args cleanly; optional defaults can also be registered separately
                    continue
                ann = hints.get(pname, param.annotation)
                arg_types.append(python_annotation_to_rtype(ann, var_prefix=f"p{idx}"))
                arg_names.append(pname)
            ret_ann = hints.get("return", sig.return_annotation)
            ret_rt = python_annotation_to_rtype(ret_ann, var_prefix="ret")

            # Live probing when annotations are missing/polymorphic and sample_values provided
            if sample_values and arg_types and all(isinstance(a, ScalarT) and isinstance(a.base_type, TypeVarT) for a in arg_types):
                if len(arg_types) == 1:
                    for sv in sample_values:
                        try:
                            out = fn(sv)
                            arg_types = [python_value_to_rtype(sv)]
                            ret_rt = python_value_to_rtype(out)
                            break
                        except Exception:
                            continue

            full_rt = fn_type(arg_types, ret_rt, arg_names) if arg_types else ret_rt
            schema = quantify_free_vars(full_rt)
        except Exception as exc:
            coverage.record_dropped(f"callable:{type(fn).__name__}", f"{name} ({exc})", obj_id=id(fn))
            return env

    coverage.record_handled(f"callable:{type(fn).__name__}", name, obj_id=id(fn))
    return add_poly_variable(safe_sym, schema, env)


def build_python_goal(problem: PythonSynthesisProblem) -> Goal:
    """Build a literal Hoogle+ Goal from a PythonSynthesisProblem."""
    env = problem.env.clone()
    spec_rt = fn_type(problem.param_types, problem.return_type, problem.param_names)
    for pname, pty in zip(problem.param_names, problem.param_types):
        env = add_argument(pname, pty, env)
        env = add_variable(pname, pty, env)
    free_tvs = sorted(type_vars_of(spec_rt))
    for v in free_tvs:
        env = add_type_var(v, env)
    return Goal(
        g_name=problem.fn_name,
        g_environment=env,
        g_spec=Monotype(spec_rt),
        g_impl=Program(PHole, ANY_T),
        g_depth=3,
    )


def synthesize_python_api(
    problem: PythonSynthesisProblem,
    params: Optional[SearchParams] = None,
) -> Dict[str, Any]:
    """Run literal Hoogle+ / TYGAR synthesis + Python FilterTest verification on a Python API problem."""
    sp = params if params is not None else SearchParams(
        max_application_depth=5,
        solution_cnt=8,
        refine_strategy=RefineStrategy.TYGARQ,
        disable_black=True,
        coalesce_types=True,
    )
    goal = build_python_goal(problem)
    progs, stats, solver_state = synthesize_collect(sp, goal)

    test_inputs = list(problem.test_inputs) or [inp for inp, _ in problem.worked_io]
    filter_state: FilterState = empty_filter_state()
    accepted_fns: List[Callable[..., Any]] = []
    verified_solutions: List[Dict[str, Any]] = []

    def _compile(p: RProgram) -> Tuple[str, Optional[Callable[..., Any]]]:
        return compile_program_to_callable(
            problem.fn_name,
            problem.param_names,
            p,
            problem.exec_namespace,
            symbol_templates=problem.symbol_templates,
        )

    for prog in progs:
        ok = run_python_checks(
            sp,
            goal.g_environment,
            problem.return_type,
            prog,
            filter_state,
            accepted_fns,
            _compile,
            test_inputs,
            worked_io=problem.worked_io if problem.worked_io else None,
        )
        if ok:
            src, fn = _compile(prog)
            verified_solutions.append({"program": prog, "python_code": src, "callable": fn})

    return {
        "raw_typechecked_count": len(progs),
        "verified_solutions": verified_solutions,
        "filter_state": filter_state,
        "stats": stats,
        "solver_state": solver_state,
        "coverage": problem.coverage.summary(),
    }
