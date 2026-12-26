"""1-to-1 port of src/HooglePlus/FilterTest.hs adapted for live Python evaluation (commit 225a1d0)."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..types.environment import Environment
from ..types.filtering import (
    ArgTypeApp,
    ArgTypeFunc,
    ArgTypeList,
    ArgTypeTuple,
    ArgumentType,
    Concrete,
    FilterState,
    FunctionCrashKind,
    FunctionSignature,
    NotSupportedException,
    Polymorphic,
    TypeConstraint,
)
from ..types.program import UProgram
from ..types.type import RType


def instantiate_signature(sig: FunctionSignature) -> FunctionSignature:
    """1-to-1 port of HooglePlus.FilterTest.instantiateSignature."""
    def _inst(at: ArgumentType) -> ArgumentType:
        if isinstance(at, Concrete):
            return at
        if isinstance(at, Polymorphic):
            return Concrete("Int")
        if isinstance(at, ArgTypeList):
            return ArgTypeList(_inst(at.sub))
        if isinstance(at, ArgTypeTuple):
            return ArgTypeTuple(tuple(_inst(t) for t in at.types))
        if isinstance(at, ArgTypeApp):
            return ArgTypeApp(_inst(at.left), _inst(at.right))
        if isinstance(at, ArgTypeFunc):
            return ArgTypeFunc(_inst(at.src), _inst(at.dst))
        return at

    return FunctionSignature((), tuple(_inst(a) for a in sig.args_type), _inst(sig.return_type))


def _safe_call(fn: Callable[..., Any], args: Tuple[Any, ...]) -> Tuple[bool, Any]:
    try:
        return True, fn(*args)
    except (Exception, SystemExit) as exc:
        return False, exc


def _values_equal(v1: Any, v2: Any, float_tol: float = 1e-6) -> bool:
    """Type-safe recursive Python value equality (bool != int, float tolerance)."""
    if type(v1) is bool or type(v2) is bool:
        return type(v1) is type(v2) and v1 == v2
    if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
        if isinstance(v1, float) or isinstance(v2, float):
            if math.isnan(v1) and math.isnan(v2):
                return True
            return math.isclose(float(v1), float(v2), rel_tol=float_tol, abs_tol=float_tol)
        return v1 == v2
    if type(v1) is tuple and type(v2) is tuple:
        return len(v1) == len(v2) and all(_values_equal(a, b, float_tol) for a, b in zip(v1, v2))
    if type(v1) is list and type(v2) is list:
        return len(v1) == len(v2) and all(_values_equal(a, b, float_tol) for a, b in zip(v1, v2))
    if type(v1) is dict and type(v2) is dict:
        if len(v1) != len(v2) or set(v1.keys()) != set(v2.keys()):
            return False
        return all(_values_equal(v1[k], v2[k], float_tol) for k in v1)
    try:
        return bool(v1 == v2)
    except Exception:
        return repr(v1) == repr(v2)


def _results_equal(r1: Tuple[bool, Any], r2: Tuple[bool, Any]) -> bool:
    ok1, v1 = r1
    ok2, v2 = r2
    if not ok1 and not ok2:
        return True
    if ok1 != ok2:
        return False
    return _values_equal(v1, v2)


def validate_solution(
    fn: Callable[..., Any],
    test_inputs: Sequence[Tuple[Any, ...]],
) -> FunctionCrashKind:
    """1-to-1 port of HooglePlus.FilterTest.validateSolution (live Python evaluation).

    Classifies a candidate callable over generated/worked test inputs as:
      - ALWAYS_FAIL     (every input raises an exception)
      - ALWAYS_SUCCEED  (every input returns without raising)
      - PARTIAL_FUNCTION (some succeed, some raise)
    """
    if not test_inputs:
        return FunctionCrashKind.ALWAYS_SUCCEED
    ok_count = 0
    for inp in test_inputs:
        ok, _ = _safe_call(fn, inp)
        if ok:
            ok_count += 1
    if ok_count == 0:
        return FunctionCrashKind.ALWAYS_FAIL
    if ok_count == len(test_inputs):
        return FunctionCrashKind.ALWAYS_SUCCEED
    return FunctionCrashKind.PARTIAL_FUNCTION


def compare_solution(
    fn: Callable[..., Any],
    other_fns: Sequence[Callable[..., Any]],
    test_inputs: Sequence[Tuple[Any, ...]],
) -> Optional[Tuple[Any, ...]]:
    """1-to-1 port of HooglePlus.FilterTest.compareSolution.

    Returns a distinguishing witness input tuple `w` where `fn(*w)` disagrees
    with EVERY previously accepted solution in `other_fns`, or `None` if `fn`
    is observationally duplicate of an existing solution on all test inputs.
    """
    if not other_fns:
        return test_inputs[0] if test_inputs else ()
    for inp in test_inputs:
        lhs = _safe_call(fn, inp)
        if not any(_results_equal(lhs, _safe_call(o, inp)) for o in other_fns):
            return inp
    return None


def check_solution_not_crash(
    fn: Callable[..., Any],
    test_inputs: Sequence[Tuple[Any, ...]],
) -> bool:
    """1-to-1 port of HooglePlus.FilterTest.checkSolutionNotCrash."""
    return validate_solution(fn, test_inputs) != FunctionCrashKind.ALWAYS_FAIL


def check_duplicates(
    filter_state: FilterState,
    sol_code: str,
    fn: Callable[..., Any],
    other_fns: List[Callable[..., Any]],
    test_inputs: Sequence[Tuple[Any, ...]],
) -> bool:
    """1-to-1 port of HooglePlus.FilterTest.checkDuplicates."""
    witness = compare_solution(fn, other_fns, test_inputs)
    if witness is None:
        return False
    filter_state.inputs.insert(0, [repr(x) for x in witness])
    filter_state.solutions.insert(0, sol_code)
    other_fns.insert(0, fn)
    return True


def run_checks(
    filter_state: FilterState,
    sol_code: str,
    fn: Callable[..., Any],
    other_fns: List[Callable[..., Any]],
    test_inputs: Sequence[Tuple[Any, ...]],
    worked_io: Optional[Sequence[Tuple[Tuple[Any, ...], Any]]] = None,
) -> bool:
    """1-to-1 port of HooglePlus.FilterTest.runChecks plus optional worked I/O oracle check."""
    if not check_solution_not_crash(fn, test_inputs):
        return False
    if worked_io is not None:
        for inp, expected in worked_io:
            ok, got = _safe_call(fn, inp)
            if not ok or not _results_equal((True, got), (True, expected)):
                return False
    return check_duplicates(filter_state, sol_code, fn, other_fns, test_inputs)
