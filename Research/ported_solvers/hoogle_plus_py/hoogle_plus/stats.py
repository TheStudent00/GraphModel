"""1-to-1 port of src/HooglePlus/Stats.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

import time
from typing import Callable, TypeVar

from ..synquid.util import show_full_precision
from ..types.experiments import TimeStatUpdate
from ..types.solver import SolverState

T = TypeVar("T")


def with_time(st: SolverState, desc: TimeStatUpdate, fn: Callable[[], T]) -> T:
    """1-to-1 port of HooglePlus.Stats.withTime."""
    start = time.perf_counter()
    res = fn()
    diff = time.perf_counter() - start
    s = st.solver_stats
    if desc == TimeStatUpdate.CONSTRUCTION_TIME:
        s.construction_time += diff
    elif desc == TimeStatUpdate.ENCODING_TIME:
        s.encoding_time += diff
    elif desc == TimeStatUpdate.FORMER_TIME:
        s.code_former_time += diff
    elif desc == TimeStatUpdate.SOLVER_TIME:
        s.solver_time += diff
    elif desc == TimeStatUpdate.REFINEMENT_TIME:
        s.refine_time += diff
    elif desc == TimeStatUpdate.TYPE_CHECK_TIME:
        s.type_checker_time += diff
    elif desc == TimeStatUpdate.TOTAL_SEARCH:
        s.total_time += diff
    return res


def reset_timing(st: SolverState) -> None:
    s = st.solver_stats
    s.encoding_time = 0.0
    s.code_former_time = 0.0
    s.solver_time = 0.0
    s.refine_time = 0.0
    s.type_checker_time = 0.0
    s.total_time = 0.0


def format_stats(st: SolverState) -> str:
    s = st.solver_stats
    places = [v for _, v in sorted(s.num_of_places.items())]
    trans = [v for _, v in sorted(s.num_of_transitions.items())]
    return "\n".join(
        [
            "*******************STATISTICS*******************",
            f"Search time for solution: {show_full_precision(s.total_time)}",
            f"Petri net construction time: {show_full_precision(s.construction_time)}",
            f"Petri net encoding time: {show_full_precision(s.encoding_time)}",
            f"Z3 solving time: {show_full_precision(s.solver_time)}",
            f"Hoogle plus code former time: {show_full_precision(s.code_former_time)}",
            f"Hoogle plus refinement time: {show_full_precision(s.refine_time)}",
            f"Hoogle plus type checking time: {show_full_precision(s.type_checker_time)}",
            f"Total iterations of refinements: {s.iterations}",
            f"Number of places: {places}",
            f"Number of transitions: {trans}",
            f"Solution Depth: {st.current_loc}",
            "********************END STATISTICS****************************",
        ]
    )
