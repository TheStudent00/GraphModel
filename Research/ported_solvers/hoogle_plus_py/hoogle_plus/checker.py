"""1-to-1 port of src/HooglePlus/GHCChecker.hs adapted for Python AST/demand/filter checks (commit 225a1d0)."""

from __future__ import annotations

import ast
from queue import Queue
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..database.util import TYCLASS_ARG_BASE
from ..synquid.program import symbols_of
from ..types.environment import Environment
from ..types.experiments import CloseStatus, CloseStatusKind, MesgClose, MesgLog, MesgP, SearchParams
from ..types.filtering import FilterState, empty_filter_state
from ..types.program import Goal, UProgram
from ..types.type import RType
from .filter_test import run_checks
from .utils import preprocess_env_from_goal


def check_argument_relevancy(arg_names: Sequence[str], prog: UProgram) -> bool:
    """Python equivalent of GHCChecker.checkStrictness: ensures every query arg is demanded/used."""
    used = symbols_of(prog)
    required = [a for a in arg_names if not a.startswith(TYCLASS_ARG_BASE)]
    return all(a in used for a in required)


def check_python_syntax_and_compile(py_code: str, fn_name: str, namespace: Dict[str, Any]) -> Optional[Callable[..., Any]]:
    """Python equivalent of GHCChecker.checkType: parse AST and compile callable cleanly."""
    try:
        tree = ast.parse(py_code)
        ns = dict(namespace)
        exec(compile(tree, "<hoogle_plus_py>", "exec"), ns)
        fn = ns.get(fn_name)
        return fn if callable(fn) else None
    except Exception:
        return None


def run_python_checks(
    params: SearchParams,
    env: Environment,
    goal_type: RType,
    prog: UProgram,
    filter_state: FilterState,
    accepted_fns: List[Callable[..., Any]],
    compile_prog: Callable[[UProgram], Tuple[str, Optional[Callable[..., Any]]]],
    test_inputs: Sequence[Tuple[Any, ...]],
    worked_io: Optional[Sequence[Tuple[Tuple[Any, ...], Any]]] = None,
) -> bool:
    """1-to-1 port of HooglePlus.GHCChecker.runGhcChecks for Python."""
    arg_names = list(env.arguments.keys())
    if not params.disable_demand:
        if not check_argument_relevancy(arg_names, prog):
            return False

    code_str, fn = compile_prog(prog)
    if fn is None:
        return False

    if params.disable_filter:
        if worked_io is not None:
            for inp, expected in worked_io:
                try:
                    got = fn(*inp)
                    if got != expected:
                        return False
                except Exception:
                    return False
        return True

    return run_checks(filter_state, code_str, fn, accepted_fns, test_inputs, worked_io=worked_io)


def check_stream(
    goal: Goal,
    params: SearchParams,
    solver_chan: Queue,
    checker_chan: Queue,
    compile_prog: Callable[[UProgram], Tuple[str, Optional[Callable[..., Any]]]],
    test_inputs: Sequence[Tuple[Any, ...]],
    worked_io: Optional[Sequence[Tuple[Tuple[Any, ...], Any]]] = None,
) -> None:
    """1-to-1 port of HooglePlus.GHCChecker.check streaming filter loop."""
    env, dest_type = preprocess_env_from_goal(goal)
    filter_state = empty_filter_state()
    accepted_fns: List[Callable[..., Any]] = []
    try:
        while True:
            msg = solver_chan.get()
            if isinstance(msg, MesgP):
                passed = run_python_checks(
                    params, env, dest_type, msg.program, filter_state, accepted_fns, compile_prog, test_inputs, worked_io
                )
                if passed:
                    checker_chan.put(MesgP(program=msg.program, stats=msg.stats, filter_state=filter_state))
            elif isinstance(msg, MesgClose):
                checker_chan.put(msg)
                break
            else:
                checker_chan.put(msg)
    except Exception as exc:
        checker_chan.put(MesgLog(level=0, tag="filterCheck", message=f"error: {exc}"))
        checker_chan.put(MesgClose(CloseStatus(CloseStatusKind.CS_ERROR, error=exc)))
