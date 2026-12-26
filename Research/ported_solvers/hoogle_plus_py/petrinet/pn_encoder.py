"""1-to-1 port of src/PetriNet/PNEncoder.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ..types.abstract import AbstractSkeleton, SplitInfo
from ..types.common import Id
from ..types.encoder import EncodeState, FunctionCode, empty_encode_state, initial_z3_env


class SearchTimeoutError(TimeoutError):
    """Raised when SearchParams.timeout_s deadline expires during Z3 / Petri-net search."""


def _z3():
    import z3  # type: ignore

    return z3


def _z3_and(ctx: Any, items: Sequence[Any]) -> Any:
    z3 = _z3()
    if not items:
        return z3.BoolVal(True, ctx=ctx)
    if len(items) == 1:
        return items[0]
    return z3.And(*items)


def _z3_or(ctx: Any, items: Sequence[Any]) -> Any:
    z3 = _z3()
    if not items:
        return z3.BoolVal(False, ctx=ctx)
    if len(items) == 1:
        return items[0]
    return z3.Or(*items)


def find_variable(blame: str, key: Any, mapping: Dict[Any, Any]) -> Any:
    if key not in mapping:
        raise KeyError(f"cannot find in {blame} variable for {key!r}")
    return mapping[key]


def mk_z3_int_var(st: EncodeState, var_idx: int) -> Any:
    z3 = _z3()
    assert st.z3env is not None
    return z3.Int(f"v_{var_idx}", ctx=st.z3env.context)


def add_place_var(st: EncodeState, p: AbstractSkeleton, t: int) -> None:
    if (p, t) not in st.place2variable:
        v = mk_z3_int_var(st, st.variable_nb)
        st.place2variable[(p, t)] = v
        st.variable_nb += 1


def add_transition_var(st: EncodeState, trs: Sequence[Id]) -> None:
    z3 = _z3()
    assert st.z3env is not None
    ctx = st.z3env.context
    for tr in trs:
        if tr not in st.transition2id:
            tid = st.transition_nb
            st.transition2id[tr] = z3.IntVal(tid, ctx=ctx)
            st.id2transition[tid] = tr
            st.transition_nb += 1


def add_timestamp_var(st: EncodeState, t: int) -> None:
    if t not in st.time2variable:
        v = mk_z3_int_var(st, st.variable_nb)
        st.time2variable[t] = v
        st.variable_nb += 1


def create_variables(st: EncodeState, places: Sequence[AbstractSkeleton], transitions: Sequence[Id]) -> None:
    loc = st.loc
    for a in places:
        for i in range(loc + 1):
            add_place_var(st, a, i)
    add_transition_var(st, transitions)
    for t in range(loc):
        add_timestamp_var(st, t)


def nonnegative_tokens(st: EncodeState, places: Sequence[AbstractSkeleton]) -> None:
    assert st.z3env is not None
    loc = st.loc
    for p in places:
        for t in range(loc + 1):
            p_var = find_variable("placemap", (p, t), st.place2variable)
            ge_zero = p_var >= 0
            st.persist_constraints.append(ge_zero)
            if st.incremental_solving:
                st.z3env.solver.add(ge_zero)


def disable_transitions(st: EncodeState, trs: Sequence[Id], t: int) -> None:
    z3 = _z3()
    assert st.z3env is not None
    for tr in trs:
        if tr not in st.transition2id:
            continue
        tr_var = find_variable("transition2id", tr, st.transition2id)
        ts_var = find_variable("time2variable", t, st.time2variable)
        neq = z3.Not(ts_var == tr_var)
        st.persist_constraints.append(neq)
        if st.incremental_solving:
            st.z3env.solver.add(neq)


def transition_rng(st: EncodeState) -> None:
    loc = st.loc
    trans_max = st.transition_nb
    for t in range(loc):
        ts_var = find_variable("time2variable", t, st.time2variable)
        st.optional_constraints.append(ts_var >= 0)
        st.optional_constraints.append(ts_var < trans_max)


def no_transition_tokens(st: EncodeState, t: int, p: AbstractSkeleton) -> None:
    z3 = _z3()
    assert st.z3env is not None
    ctx = st.z3env.context
    trans_set = sorted(st.ty2tr.get(p, set()))
    ts_var = find_variable("time2variable", t, st.time2variable)
    no_fire_lvs = [ts_var == find_variable("transition2id", x, st.transition2id) for x in trans_set if x in st.transition2id]
    no_fire = z3.Not(_z3_or(ctx, no_fire_lvs))
    curr = find_variable("placemap", (p, t), st.place2variable)
    nxt = find_variable("placemap", (p, t + 1), st.place2variable)
    no_change = z3.Implies(no_fire, curr == nxt)
    st.optional_constraints.append(no_change)


def fire_transitions(st: EncodeState, t: int, fc: FunctionCode) -> None:
    """1-to-1 port of PetriNet.PNEncoder.fireTransitions."""
    z3 = _z3()
    assert st.z3env is not None
    ctx = st.z3env.context
    if fc.ho_params:
        raise ValueError(f"fire_transitions: unhandled ho_params in {fc!r}")

    pcnt = Counter(fc.fun_params)
    rmap: Dict[AbstractSkeleton, int] = dict(pcnt)
    for r in fc.fun_return:
        rmap[r] = rmap.get(r, 0) - 1

    changes: List[Any] = []
    for p, diff in rmap.items():
        d = -diff
        before = find_variable("placemap", (p, t), st.place2variable)
        after = find_variable("placemap", (p, t + 1), st.place2variable)
        changes.append(after == before + d)

    ts_var = find_variable("time2variable", t, st.time2variable)
    tr_var = find_variable("transition2id", fc.fun_name, st.transition2id)
    fire = ts_var == tr_var
    enough_tokens = [find_variable("placemap", (p, t), st.place2variable) >= cnt for p, cnt in pcnt.items()]
    post_cond = _z3_and(ctx, enough_tokens + changes)
    token_change = z3.Implies(fire, post_cond)
    st.persist_constraints.append(token_change)
    if st.incremental_solving:
        st.z3env.solver.add(token_change)


def must_fire_transitions(st: EncodeState) -> None:
    assert st.z3env is not None
    ctx = st.z3env.context
    loc = st.loc
    for _, tids in st.must_firers.items():
        must_trans = [tr_val for k, tr_val in st.transition2id.items() if any(m in k for m in tids)]
        fires: List[Any] = []
        for tid in must_trans:
            for t in range(loc):
                ts_var = find_variable("time2variable", t, st.time2variable)
                fires.append(ts_var == tid)
        to_fire = _z3_or(ctx, fires)
        st.optional_constraints.append(to_fire)


def set_initial_state(st: EncodeState, inputs: Sequence[AbstractSkeleton], places: Sequence[AbstractSkeleton]) -> None:
    """1-to-1 port of PetriNet.PNEncoder.setInitialState."""
    input_set = set(inputs)
    for p in places:
        if p not in input_set:
            t_var = find_variable("place2variable", (p, 0), st.place2variable)
            st.optional_constraints.append(t_var == 0)
    if st.use_arguments:
        for p, cnt in Counter(inputs).items():
            if (p, 0) in st.place2variable:
                t_var = find_variable("place2variable", (p, 0), st.place2variable)
                if st.disable_clones:
                    st.optional_constraints.append(t_var >= cnt)
                else:
                    st.optional_constraints.append(t_var == cnt)


def set_final_state(st: EncodeState, ret: AbstractSkeleton, places: Sequence[AbstractSkeleton]) -> None:
    """1-to-1 port of PetriNet.PNEncoder.setFinalState."""
    z3 = _z3()
    assert st.z3env is not None
    loc = st.loc
    if (ret, loc) in st.place2variable:
        ret_var = find_variable("place2variable", (ret, loc), st.place2variable)
        st.final_constraints.append(ret_var == 1)
    else:
        # Target place has zero connected transitions -> unreachable, force UNSAT so solver generalizes to next return_typ
        st.final_constraints.append(z3.BoolVal(False, ctx=st.z3env.context))
    for p in places:
        if p != ret:
            t_var = find_variable("place2variable", (p, loc), st.place2variable)
            st.final_constraints.append(t_var == 0)


def create_constraints(
    st: EncodeState, places: Sequence[AbstractSkeleton], transitions: Sequence[FunctionCode]
) -> None:
    loc = st.loc
    nonnegative_tokens(st, places)
    for t in range(loc):
        for tr in transitions:
            fire_transitions(st, t, tr)
    transition_rng(st)
    for t in range(loc):
        for p in places:
            no_transition_tokens(st, t, p)
    must_fire_transitions(st)


def create_encoder(
    st: EncodeState,
    inputs: Sequence[AbstractSkeleton],
    ret: AbstractSkeleton,
    sigs: Sequence[FunctionCode],
) -> None:
    places = list(st.ty2tr.keys())
    trans_ids = sorted({tid for s in st.ty2tr.values() for tid in s})
    create_variables(st, places, trans_ids)
    create_constraints(st, places, sigs)
    set_initial_state(st, inputs, places)
    set_final_state(st, ret, places)


def cancel_constraints(st: EncodeState, name: str) -> None:
    z3 = _z3()
    assert st.z3env is not None
    cancel_e = z3.Bool(f"{name}{st.counter}", ctx=st.z3env.context)
    st.z3env.solver.add(z3.Not(cancel_e))


def add_all_constraints(st: EncodeState) -> None:
    assert st.z3env is not None
    solver = st.z3env.solver
    for c in st.persist_constraints:
        solver.add(c)
    for c in st.optional_constraints:
        solver.add(c)
    for c in st.final_constraints:
        solver.add(c)
    for c in st.block_constraints:
        solver.add(c)


def nonincremental_solve(st: EncodeState) -> Any:
    assert st.z3env is not None
    if st.prev_checked and st.block is not None:
        st.block_constraints.append(st.block)
        st.prev_checked = False
    st.z3env.solver.reset()
    add_all_constraints(st)
    return st.z3env.solver.check()


def incremental_solve(st: EncodeState) -> Any:
    z3 = _z3()
    assert st.z3env is not None
    ctx = st.z3env.context
    solver = st.z3env.solver
    st.counter += 1
    cnt = st.counter
    block_e = z3.Bool(f"block{cnt}", ctx=ctx)
    if st.prev_checked and st.block is not None:
        blocked = z3.Implies(block_e, st.block)
    else:
        blocked = z3.Implies(block_e, z3.BoolVal(True, ctx=ctx))
    st.block_constraints.append(block_e)
    st.prev_checked = False

    exclude_e = z3.Bool(f"exclude{cnt}", ctx=ctx)
    excluded = z3.Implies(exclude_e, _z3_and(ctx, st.optional_constraints))
    final_e = z3.Bool(f"final{cnt}", ctx=ctx)
    finaled = z3.Implies(final_e, _z3_and(ctx, st.final_constraints))

    solver.add(excluded)
    solver.add(finaled)
    solver.add(blocked)
    return solver.check(exclude_e, final_e, *st.block_constraints)


def solve_and_get_model(st: EncodeState, deadline: Optional[float] = None) -> List[Id]:
    """1-to-1 port of PetriNet.PNEncoder.solveAndGetModel."""
    z3 = _z3()
    assert st.z3env is not None
    if deadline is not None:
        rem_ms = int((deadline - time.monotonic()) * 1000.0)
        if rem_ms <= 0:
            raise SearchTimeoutError("Hoogle+ Z3 search deadline exceeded")
        st.z3env.solver.set("timeout", max(1, rem_ms))
    ctx = st.z3env.context
    loc = st.loc
    incremental = st.incremental_solving
    res = incremental_solve(st) if incremental else nonincremental_solve(st)
    if res == z3.unknown and deadline is not None and time.monotonic() >= deadline:
        raise SearchTimeoutError("Hoogle+ Z3 check timed out")

    if res == z3.sat:
        model = st.z3env.solver.model()
        places = list(st.ty2tr.keys())
        selected: List[int] = []
        for t in range(loc):
            ts_var = find_variable("time2variable", t, st.time2variable)
            val = model.eval(ts_var, model_completion=True)
            selected.append(val.as_long())
        placed: List[Any] = []
        for p in places:
            for t in range(loc + 1):
                p_var = find_variable("placemap", (p, t), st.place2variable)
                val = model.eval(p_var, model_completion=True)
                placed.append(p_var == val.as_long())
        block_trs = [find_variable("time2variable", t, st.time2variable) == tr for t, tr in enumerate(selected)]
        st.block = z3.Not(_z3_and(ctx, placed + block_trs))
        if not incremental:
            st.z3env.solver.reset()
        selected_names = [find_variable("id2transition", tid, st.id2transition) for tid in selected]
        if incremental:
            cancel_constraints(st, "exclude")
            cancel_constraints(st, "final")
        return selected_names

    if res == z3.unsat:
        rets = st.return_typs
        if not incremental:
            st.z3env.solver.reset()
        if len(rets) <= 1:
            if incremental:
                cancel_constraints(st, "exclude")
                cancel_constraints(st, "final")
                for b in st.block_constraints:
                    st.z3env.solver.add(z3.Not(b))
            return []
        if incremental:
            cancel_constraints(st, "final")
        st.final_constraints = []
        st.return_typs = list(rets[1:])
        st.prev_checked = False
        set_final_state(st, st.return_typs[0], list(st.ty2tr.keys()))
        return solve_and_get_model(st, deadline=deadline)

    return []


def encoder_init(
    length: int,
    ho_args: Dict[Id, List[Id]],
    inputs: Sequence[AbstractSkeleton],
    rets: Sequence[AbstractSkeleton],
    sigs: Sequence[FunctionCode],
    t2tr: Dict[AbstractSkeleton, Set[Id]],
    incr: bool,
    rele: bool,
    no_clone: bool,
) -> EncodeState:
    """1-to-1 port of PetriNet.PNEncoder.encoderInit."""
    z3_env = initial_z3_env()
    st = empty_encode_state()
    st.z3env = z3_env
    st.loc = length
    st.must_firers = {k: list(v) for k, v in ho_args.items()}
    st.ty2tr = {k: set(v) for k, v in t2tr.items()}
    st.incremental_solving = incr
    st.return_typs = list(rets)
    st.use_arguments = not rele
    st.disable_clones = no_clone
    create_encoder(st, inputs, rets[0], sigs)
    return st


def encoder_solve(st: EncodeState, deadline: Optional[float] = None) -> Tuple[List[Id], EncodeState]:
    """1-to-1 port of PetriNet.PNEncoder.encoderSolve."""
    return solve_and_get_model(st, deadline=deadline), st


def encoder_inc(
    st: EncodeState,
    sigs: Sequence[FunctionCode],
    inputs: Sequence[AbstractSkeleton],
    rets: Sequence[AbstractSkeleton],
) -> EncodeState:
    """1-to-1 port of PetriNet.PNEncoder.encoderInc."""
    st.loc += 1
    st.return_typs = list(rets)
    st.optional_constraints = []
    st.block_constraints = []
    st.final_constraints = []
    st.prev_checked = False

    places = list(st.ty2tr.keys())
    loc = st.loc
    for a in places:
        add_place_var(st, a, loc)
    add_timestamp_var(st, loc - 1)

    nonnegative_tokens(st, places)
    disable_transitions(st, st.disabled_trans, loc - 1)
    for tr in sigs:
        fire_transitions(st, loc - 1, tr)
    transition_rng(st)
    for p in places:
        for t in range(loc):
            no_transition_tokens(st, t, p)
    must_fire_transitions(st)
    set_initial_state(st, inputs, places)
    set_final_state(st, rets[0], places)
    return st


def encoder_refine(
    st: EncodeState,
    info: SplitInfo,
    musters: Dict[Id, List[Id]],
    inputs: Sequence[AbstractSkeleton],
    rets: Sequence[AbstractSkeleton],
    new_sigs: Sequence[FunctionCode],
    t2tr: Dict[AbstractSkeleton, Set[Id]],
) -> EncodeState:
    """1-to-1 port of PetriNet.PNEncoder.encoderRefine."""
    st.ty2tr = {k: set(v) for k, v in t2tr.items()}
    st.must_firers = {k: list(v) for k, v in musters.items()}
    st.disabled_trans = list(st.disabled_trans) + list(info.removed_trans)
    st.return_typs = list(rets)
    st.optional_constraints = []
    st.final_constraints = []

    loc = st.loc
    new_place_ids = list(info.new_places)
    new_trans_ids = list(info.new_trans)
    curr_places = list(t2tr.keys())

    for a in new_place_ids:
        for i in range(loc + 1):
            add_place_var(st, a, i)
    add_transition_var(st, new_trans_ids)
    nonnegative_tokens(st, new_place_ids)
    for t in range(loc):
        for tr in new_sigs:
            fire_transitions(st, t, tr)
    for t in range(loc):
        disable_transitions(st, info.removed_trans, t)
    transition_rng(st)
    for p in curr_places:
        for t in range(loc):
            no_transition_tokens(st, t, p)
    must_fire_transitions(st)
    set_initial_state(st, inputs, curr_places)
    set_final_state(st, rets[0], curr_places)
    return st
