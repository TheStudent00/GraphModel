"""1-to-1 port of src/HooglePlus/Synthesize.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

from queue import Queue
from typing import List, Optional, Tuple

from ..database.util import HO_POSTFIX
from ..petrinet.pn_encoder import SearchTimeoutError
from ..petrinet.pn_solver import NoSolutionError, run_pn_solver
from ..synquid.program import all_symbols
from ..synquid.type import is_function_type, is_higher_order, last_type, to_fun_type, to_monotype
from ..types.experiments import (
    CloseStatus,
    CloseStatusKind,
    MesgClose,
    MesgLog,
    MesgP,
    RefineStrategy,
    SearchParams,
    TimeStatistics,
)
from ..types.program import Goal, RProgram
from ..types.solver import ROOT_NODE, SolverState, empty_solver_state
from ..types.type import Monotype
from .abstraction import first_lv_abs, specific_abstraction_from_types


def synthesize(search_params: SearchParams, goal: Goal, message_chan: Queue) -> SolverState:
    """1-to-1 port of HooglePlus.Synthesize.synthesize."""
    env_p = goal.g_environment.clone()
    destination_type = last_type(to_monotype(goal.g_spec))

    if search_params.use_ho:
        ho_args = {k: v for k, v in env_p.arguments.items() if is_function_type(to_monotype(v))}
        for k, v in ho_args.items():
            ho_name = f"{k}{HO_POSTFIX}"
            env_p.symbols[ho_name] = to_fun_type(v)
            if ho_name not in env_p.ho_candidates:
                env_p.ho_candidates.append(ho_name)
    else:
        ho_set = set(env_p.ho_candidates)
        env_p.symbols = {
            k: v
            for k, v in env_p.symbols.items()
            if (not is_higher_order(to_monotype(v))) and (k not in ho_set)
        }
        env_p.ho_candidates = []

    args = [Monotype(destination_type)] + list(env_p.arguments.values())
    rs = search_params.refine_strategy
    st = empty_solver_state(message_chan=message_chan)
    st.search_params = search_params

    if rs == RefineStrategy.SYPET_CLONE:
        st.abstraction_cover = first_lv_abs(env_p, all_symbols(env_p).values())
    elif rs in (RefineStrategy.TYGAR0, RefineStrategy.NOGAR0):
        st.abstraction_cover = {ROOT_NODE: set()}
    elif rs in (RefineStrategy.TYGARQ, RefineStrategy.NOGAR):
        st.abstraction_cover = specific_abstraction_from_types(env_p, args)

    try:
        run_pn_solver(st, env_p, destination_type)
    except NoSolutionError:
        message_chan.put(MesgClose(CloseStatus(CloseStatusKind.CS_NO_SOLUTION)))
    except SearchTimeoutError:
        message_chan.put(MesgClose(CloseStatus(CloseStatusKind.CS_TIMEOUT)))
    except Exception as exc:
        message_chan.put(MesgLog(level=0, tag="error", message=str(exc)))
        message_chan.put(MesgClose(CloseStatus(CloseStatusKind.CS_ERROR, error=exc)))
        raise
    return st


def synthesize_collect(
    search_params: SearchParams, goal: Goal
) -> Tuple[List[RProgram], TimeStatistics, SolverState]:
    """Convenience wrapper collecting all MesgP solutions produced by `synthesize`."""
    q: Queue = Queue()
    st = synthesize(search_params, goal, q)
    progs: List[RProgram] = []
    while not q.empty():
        msg = q.get()
        if isinstance(msg, MesgP):
            progs.append(msg.program)
    return progs, st.solver_stats, st
