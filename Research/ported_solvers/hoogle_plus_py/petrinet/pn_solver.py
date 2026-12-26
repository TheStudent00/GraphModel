"""1-to-1 port of src/PetriNet/PNSolver.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

import functools
import itertools
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

from ..database.util import HO_POSTFIX
from ..hoogle_plus.code_former import FormerState, generate_program, parse_code_to_program
from ..hoogle_plus.refinement import bottom_up_check, find_symbol, generalize, propagate, solve_type_constraint
from ..hoogle_plus.stats import with_time
from ..synquid.program import all_symbols
from ..synquid.type import is_function_type, shape, stype_substitute, to_monotype
from ..synquid.util import lookup_with_error, remove_last
from ..types.abstract import ABottom, AFunctionT, AScalar, AbstractSkeleton, SplitInfo
from ..types.common import GroupId, Id
from ..types.encoder import EncodeState, FunctionCode
from ..types.environment import Environment
from ..types.experiments import (
    CloseStatus,
    CloseStatusKind,
    CoalesceStrategy,
    MesgClose,
    MesgP,
    RefineStrategy,
    TimeStatUpdate,
)
from ..types.program import PApp, PFun, PSymbol, Program, RProgram, UProgram
from ..types.solver import PAIR_PROJ, SolverState
from ..types.type import Monotype, RSchema, RType
from .abstract_type import (
    abs_fun_args,
    abstract_param_list,
    all_types_of,
    apply_semantic,
    compact_abstract_type,
    compare_abstract,
    cover_size,
    current_abst,
    decompose,
    equal_abstract,
    get_unifier,
    is_a_function_t,
    is_bot,
    is_subtype_of,
    last_abstract,
    super_type_of,
    to_abstract_type,
)
from .pn_encoder import SearchTimeoutError, encoder_inc, encoder_init, encoder_refine, encoder_solve
from .util import fresh_id, fresh_type, group_signatures, multi_permutation, nub_ord, replace_id, write_log


class NoSolutionError(RuntimeError):
    """Raised when maxApplicationDepth is exhausted without finding a path."""


def _check_deadline(st: SolverState) -> Optional[float]:
    if getattr(st.search_params, "_stop_flag", False):
        raise SearchTimeoutError("Hoogle+ search stopped early (verified solution found)")
    deadline = getattr(st, "_deadline", None)
    if deadline is not None and time.monotonic() >= deadline:
        raise SearchTimeoutError("Hoogle+ search deadline exceeded")
    return deadline


def encode_function(fid: Id, t: AbstractSkeleton) -> FunctionCode:
    """1-to-1 port of PetriNet.PNSolver.encodeFunction."""
    if fid.startswith(PAIR_PROJ):
        inner = encode_function("__f", t)
        if len(inner.fun_params) != 2:
            raise ValueError(f"pair_match expects 2 params in encoded form, got {inner}")
        p1, p2 = inner.fun_params
        return FunctionCode(fid, inner.ho_params, (p1,), (p2,) + inner.fun_return)
    if isinstance(t, AFunctionT):
        params = tuple(abstract_param_list(t))
        ho_params = tuple(encode_function(str(x), x) for x in params if is_a_function_t(x))
        return FunctionCode(fid, ho_params, params, (last_abstract(t),))
    if isinstance(t, AScalar):
        return FunctionCode(fid, (), (), (t,))
    raise ValueError(f"encode_function: unhandled {t!r}")


def fo_args_of(env: Environment) -> Dict[Id, RSchema]:
    return {k: v for k, v in env.arguments.items() if not is_function_type(to_monotype(v))}


def none_inst(
    inst_map: Dict[Tuple[Id, Tuple[AbstractSkeleton, ...]], Tuple[Id, AbstractSkeleton]],
    fid: Id,
    t: AbstractSkeleton,
) -> bool:
    return (fid, tuple(abs_fun_args(fid, t))) not in inst_map


def diff_inst(
    tvs: Sequence[Id],
    inst_map: Dict[Tuple[Id, Tuple[AbstractSkeleton, ...]], Tuple[Id, AbstractSkeleton]],
    fid: Id,
    t: AbstractSkeleton,
) -> bool:
    key = (fid, tuple(abs_fun_args(fid, t)))
    _, old_t = inst_map[key]
    return t != old_t and is_subtype_of(tvs, last_abstract(t), last_abstract(old_t))


def exclude_useless(st: SolverState, fid: Id, ty: AbstractSkeleton) -> None:
    key = (fid, tuple(abs_fun_args(fid, ty)))
    tid, ty_p = st.instance_mapping[key]
    write_log(st, 3, "excludeUseless", f"delete {tid} ==> {fid} :: {ty_p}")
    st.to_remove.insert(0, tid)


def get_group_rep(st: SolverState, name: Id) -> List[Id]:
    gid = st.name_to_group.get(name)
    if gid is None:
        return []
    rep = st.group_representative.get(gid)
    return [rep] if rep is not None else []


def assemble_pair(first: AbstractSkeleton, secod: AbstractSkeleton) -> AbstractSkeleton:
    if abs_fun_args("fst", first) == abs_fun_args("snd", secod):
        assert isinstance(first, AFunctionT) and isinstance(secod, AFunctionT)
        return AFunctionT(first.arg, AFunctionT(first.ret, secod.ret))
    raise ValueError("fst and snd have different arguments")


def mk_new_sig(st: SolverState, fid: Id, ty: AbstractSkeleton) -> Tuple[Id, AbstractSkeleton]:
    """1-to-1 port of PetriNet.PNSolver.mkNewSig."""
    new_id = fresh_id(st, f"{fid}_") if fid.startswith(PAIR_PROJ) else fresh_id(st, "f")
    if not none_inst(st.instance_mapping, fid, ty):
        exclude_useless(st, fid, ty)
    st.name_mapping[new_id] = fid
    st.instance_counts[fid] = st.instance_counts.get(fid, 0) + 1
    st.instance_mapping[(fid, tuple(abs_fun_args(fid, ty)))] = (new_id, ty)
    write_log(st, 3, "mkNewSig", f"{fid} ==> {new_id} :: {ty}")
    return new_id, ty


def _fold_function_t(args: Sequence[AbstractSkeleton], ret: AbstractSkeleton) -> AbstractSkeleton:
    cur = ret
    for a in reversed(args):
        cur = AFunctionT(a, cur)
    return cur


def instantiate_with(
    st: SolverState, env: Environment, typs: Sequence[AbstractSkeleton], fid: Id, t: RType
) -> List[Tuple[Id, AbstractSkeleton]]:
    """1-to-1 port of PetriNet.PNSolver.instantiateWith."""
    if fid == "snd":
        return []
    bound = env.bound_type_vars

    def _enum_sigs(typ: AbstractSkeleton) -> List[AbstractSkeleton]:
        arg_num = len(decompose(typ)) - 1
        all_arg_combs = multi_permutation(arg_num, typs)
        out: List[AbstractSkeleton] = []
        for comb in all_arg_combs:
            res = apply_semantic(st, bound, typ, comb)
            if not is_bot(res):
                out.append(_fold_function_t(comb, res))
        return out

    if fid == "fst" and "snd" in env.symbols:
        first = fresh_type(st, Monotype(t))
        secod = find_symbol(st, env, "snd")
        fst_sigs = _enum_sigs(to_abstract_type(shape(first)))
        snd_sigs = _enum_sigs(to_abstract_type(shape(secod)))
        if len(fst_sigs) != len(snd_sigs):
            raise ValueError("fst and snd have different number of instantiations")
        matches = [assemble_pair(f, s) for f, s in zip(fst_sigs, snd_sigs)]
        matches_p = [
            m for m in matches if none_inst(st.instance_mapping, PAIR_PROJ, m) or diff_inst(bound, st.instance_mapping, PAIR_PROJ, m)
        ]
        return [mk_new_sig(st, PAIR_PROJ, m) for m in matches_p]

    ft = fresh_type(st, Monotype(t))
    t_prime = to_abstract_type(shape(ft))
    raw_sigs = _enum_sigs(t_prime)
    sigs = [
        s for s in raw_sigs if none_inst(st.instance_mapping, fid, s) or diff_inst(bound, st.instance_mapping, fid, s)
    ]
    return [mk_new_sig(st, fid, s) for s in sigs]


def instantiate(st: SolverState, env: Environment, sigs: Dict[Id, RSchema]) -> Dict[Id, AbstractSkeleton]:
    """1-to-1 port of PetriNet.PNSolver.instantiate."""
    st.to_remove = []
    no_black = st.search_params.disable_black
    sigs_p = sigs if no_black else {k: v for k, v in sigs.items() if k not in st.blacklist}
    typs = all_types_of(st.abstraction_cover)
    write_log(st, 2, "instantiate", f"Current abstract types: {typs}")
    acc: List[Tuple[Id, AbstractSkeleton]] = []
    for k, sch in sigs_p.items():
        ft = fresh_type(st, sch)
        acc.extend(instantiate_with(st, env, typs, k, ft))
    return dict(acc)


def split_transition(
    st: SolverState, env: Environment, new_at: AbstractSkeleton, fid: Id
) -> List[Tuple[Id, AbstractSkeleton]]:
    """1-to-1 port of PetriNet.PNSolver.splitTransition."""
    reps = get_group_rep(st, fid)
    if not reps:
        return []
    rep = reps[0]
    ty = lookup_with_error("currentSigs", rep, st.current_sigs)
    write_log(st, 3, "splitTransition", f"split transition {fid} :: {ty}")

    ret = last_abstract(ty)
    args = abs_fun_args(fid, ty)
    cover = st.abstraction_cover
    tvs = env.bound_type_vars
    parents = [k for k, vs in cover.items() if new_at in vs]

    def _enum_args(rem: Sequence[AbstractSkeleton]) -> List[List[AbstractSkeleton]]:
        if not rem:
            return [[]]
        head, tail = rem[0], rem[1:]
        sub = _enum_args(tail)
        if head in parents:
            return [[a] + s for a in (head, new_at) for s in sub]
        return [[head] + s for s in sub]

    if fid.startswith(PAIR_PROJ):
        args_p = _enum_args(args[:1])
        fst_ret = args[1]
        snd_ret = ret
        first = to_abstract_type(shape(find_symbol(st, env, "fst")))
        secod = to_abstract_type(shape(find_symbol(st, env, "snd")))
        sigs: List[AbstractSkeleton] = []
        for a in args_p:
            fret = apply_semantic(st, tvs, first, a)
            sret = apply_semantic(st, tvs, secod, a)
            same = equal_abstract(tvs, fret, fst_ret) and equal_abstract(tvs, sret, snd_ret) and a[0] == args[0]
            if not same and not is_bot(fret) and not is_bot(sret):
                sigs.append(assemble_pair(AFunctionT(a[0], fret), AFunctionT(a[0], sret)))
        sigs_p = [
            s for s in sigs if none_inst(st.instance_mapping, PAIR_PROJ, s) or diff_inst(tvs, st.instance_mapping, PAIR_PROJ, s)
        ]
        return [mk_new_sig(st, PAIR_PROJ, s) for s in sigs_p]

    args_p = _enum_args(args)
    fun_type = find_symbol(st, env, fid)
    abs_fun_type = to_abstract_type(shape(fun_type))
    sigs_out: List[AbstractSkeleton] = []
    for a in args_p:
        r = apply_semantic(st, tvs, abs_fun_type, a)
        if not (equal_abstract(tvs, ret, r) and a == args) and not is_bot(r):
            sigs_out.append(_fold_function_t(a, r))
    fun_id = lookup_with_error("nameMapping", fid, st.name_mapping)
    sigs_p = [
        s for s in sigs_out if none_inst(st.instance_mapping, fun_id, s) or diff_inst(tvs, st.instance_mapping, fun_id, s)
    ]
    return [mk_new_sig(st, fun_id, s) for s in sigs_p]


def select_representative(st: SolverState, ho_args: Set[Id], gid: GroupId, s: Set[Id]) -> Id:
    """1-to-1 port of PetriNet.PNSolver.selectRepresentative."""
    ordered = sorted(s)
    strat = st.search_params.coalesce_strategy
    if strat == CoalesceStrategy.FIRST:
        return ordered[0]
    counts = [(x, st.instance_counts.get(st.name_mapping[x], 0)) for x in ordered]
    if strat == CoalesceStrategy.LEAST_INSTANTIATED:
        counts.sort(key=lambda kv: (kv[1], kv[0]))
    else:
        counts.sort(key=lambda kv: (-kv[1], kv[0]))
    return counts[0][0]


def mk_groups(st: SolverState, env: Environment, sigs: Dict[Id, AbstractSkeleton]) -> Dict[Id, AbstractSkeleton]:
    """1-to-1 port of PetriNet.PNSolver.mkGroups."""
    encoded_sigs = {k: encode_function(k, v) for k, v in sigs.items()}
    t2g, sig_groups = group_signatures(st, encoded_sigs)
    ho_args = {k for k, v in env.arguments.items() if is_function_type(to_monotype(v))}
    ho_alias = {k for k, v in st.name_mapping.items() if v in ho_args}
    representatives: Dict[GroupId, Id] = {}
    for gid, grp in sig_groups.items():
        representatives[gid] = select_representative(st, ho_alias, gid, grp)
    rep_set = set(representatives.values())
    sigs_p = {k: v for k, v in sigs.items() if k in rep_set}
    st.group_representative.update(representatives)
    st.type_to_group.update(t2g)
    for gid, fids in sig_groups.items():
        st.group_map.setdefault(gid, set()).update(fids)
        for fid in fids:
            st.name_to_group[fid] = gid
    return sigs_p


def update_ty2tr(st: SolverState, fid: Id, f: AbstractSkeleton) -> None:
    for t in nub_ord(decompose(f)):
        st.type2transition.setdefault(t, set()).add(fid)


def add_encoded_function(st: SolverState, fid: Id, f: AbstractSkeleton) -> None:
    ef = encode_function(fid, f)
    st.function_map[fid] = ef
    st.current_sigs[fid] = f
    update_ty2tr(st, fid, f)


def add_clone_function(st: SolverState, ty: AbstractSkeleton) -> Id:
    fname = f"{ty}|clone"
    fc = FunctionCode(fname, (), (ty,), (ty, ty))
    st.function_map[fname] = fc
    update_ty2tr(st, fname, ty)
    return fname


def add_musters(st: SolverState, arg: Id) -> None:
    arg_funcs = [k for k, v in st.name_mapping.items() if v == arg or v == f"{arg}{HO_POSTFIX}"]
    arg_rps: List[Id] = []
    for af in arg_funcs:
        arg_rps.extend(get_group_rep(st, af))
    st.must_firers[arg] = arg_rps


def add_signatures(st: SolverState, env: Environment) -> Dict[Id, AbstractSkeleton]:
    """1-to-1 port of PetriNet.PNSolver.addSignatures."""
    fo_args = set(fo_args_of(env).keys())
    useful_symbols = {k: v for k, v in all_symbols(env).items() if k not in fo_args}
    env_sigs = instantiate(st, env, useful_symbols)
    if st.search_params.coalesce_types:
        sigs_p = mk_groups(st, env, env_sigs)
    else:
        sigs_p = env_sigs
    st.active_sigs.update(sigs_p.keys())
    for fid, sk in sigs_p.items():
        add_encoded_function(st, fid, sk)
    return sigs_p


def init_net(st: SolverState, env: Environment) -> None:
    """1-to-1 port of PetriNet.PNSolver.initNet."""
    def _body() -> None:
        st.function_map = {}
        st.current_sigs = {}
        st.type2transition = {}
        st.instance_mapping = {}
        add_signatures(st, env)
        if not st.search_params.disable_copy:
            for ty in list(st.type2transition.keys()):
                add_clone_function(st, ty)
        ho_args = [k for k, v in env.arguments.items() if is_function_type(to_monotype(v))]
        for a in ho_args:
            add_musters(st, a)

    with_time(st, TimeStatUpdate.CONSTRUCTION_TIME, _body)


def update_src_tgt(st: SolverState, env: Environment, dst: RType) -> Tuple[List[AbstractSkeleton], AbstractSkeleton]:
    binds = env.bound_type_vars
    tgt = current_abst(st, binds, st.abstraction_cover, to_abstract_type(shape(dst)))
    st.target_type = tgt
    fo_args = fo_args_of(env)
    src_types = [
        current_abst(st, binds, st.abstraction_cover, to_abstract_type(shape(to_monotype(sch))))
        for sch in fo_args.values()
    ]
    st.source_types = src_types
    return src_types, tgt


def prep_encoder_args(
    st: SolverState, env: Environment, tgt: AbstractSkeleton
) -> Tuple[int, Dict[Id, List[Id]], List[AbstractSkeleton], List[FunctionCode], Dict[AbstractSkeleton, Set[Id]]]:
    bound = env.bound_type_vars
    accepts = super_type_of(bound, st.abstraction_cover, tgt)
    rets = sorted(accepts, key=functools.cmp_to_key(lambda a, b: compare_abstract(bound, a, b)))
    sigs = list(st.function_map.values())
    return st.current_loc, st.must_firers, rets, sigs, st.type2transition


def reset_encoder(st: SolverState, env: Environment, dst: RType) -> EncodeState:
    src_types, tgt = update_src_tgt(st, env, dst)
    write_log(st, 2, "resetEncoder", f"params={src_types} ret={tgt}")
    loc, musters, rets, funcs, tid2tr = prep_encoder_args(st, env, tgt)
    return encoder_init(
        loc,
        musters,
        src_types,
        rets,
        funcs,
        tid2tr,
        st.search_params.incremental_solving,
        st.search_params.disable_relevancy,
        st.search_params.disable_copy,
    )


def inc_encoder(st: SolverState, env: Environment, enc_st: EncodeState) -> EncodeState:
    _, _, rets, funcs, _ = prep_encoder_args(st, env, st.target_type)
    return encoder_inc(enc_st, funcs, st.source_types, rets)


def find_path(st: SolverState, env: Environment, dst: RType, enc_st: EncodeState) -> Tuple[List[Id], EncodeState]:
    """1-to-1 port of PetriNet.PNSolver.findPath (iterative deepening loop)."""
    while True:
        deadline = _check_deadline(st)
        res, enc_st = with_time(st, TimeStatUpdate.SOLVER_TIME, lambda: encoder_solve(enc_st, deadline=deadline))
        if res:
            return res, enc_st
        _check_deadline(st)
        if st.current_loc >= st.search_params.max_application_depth:
            if st.message_chan is not None:
                st.message_chan.put(MesgClose(CloseStatus(CloseStatusKind.CS_NO_SOLUTION)))
            raise NoSolutionError("cannot find a path")
        st.current_loc += 1
        enc_st = with_time(st, TimeStatUpdate.ENCODING_TIME, lambda: inc_encoder(st, env, enc_st))


def refine_semantic(st: SolverState, env: Environment, prog: RProgram, at: AbstractSkeleton) -> SplitInfo:
    """1-to-1 port of PetriNet.PNSolver.refineSemantic."""
    propagate(st, env, prog, compact_abstract_type(at))
    tvs = env.bound_type_vars
    sorted_splits = sorted(
        st.split_types,
        key=functools.cmp_to_key(lambda a, b: -compare_abstract(tvs, a, b)),
    )

    def _split_groups(removables: Sequence[Id]) -> Tuple[List[Tuple[Id, AbstractSkeleton]], List[Id]]:
        rem_set = set(removables)
        new_gm: Dict[GroupId, Set[Id]] = {}
        for gid, vs in st.group_map.items():
            shrunk = vs - rem_set
            if shrunk:
                new_gm[gid] = shrunk
        st.group_map = new_gm

        addables: List[Tuple[Id, AbstractSkeleton]] = []
        to_rem: List[Id] = []
        new_reps: Dict[GroupId, Id] = {}
        ho_args = {k for k, v in env.arguments.items() if is_function_type(to_monotype(v))}
        ho_alias = {k for k, v in st.name_mapping.items() if v in ho_args}

        for gid, rep in list(st.group_representative.items()):
            cur_grp = st.group_map.get(gid)
            if cur_grp is None:
                to_rem.append(rep)
            elif rep not in cur_grp:
                to_rem.append(rep)
                if cur_grp:
                    new_rep = select_representative(st, ho_alias, gid, cur_grp)
                    abs_ty = lookup_with_error("currentSigs", rep, st.current_sigs)
                    addables.append((new_rep, abs_ty))
                    new_reps[gid] = new_rep
            else:
                new_reps[gid] = rep

        st.group_representative = new_reps
        for r in removables:
            for s in st.type2transition.values():
                s.discard(r)
            st.name_mapping.pop(r, None)
            st.current_sigs.pop(r, None)
            st.name_to_group.pop(r, None)
        return addables, to_rem

    def _split_transitions(sp_at: AbstractSkeleton) -> Tuple[List[Tuple[Id, AbstractSkeleton]], List[Id]]:
        st.to_remove = []
        parents = [k for k, vs in st.abstraction_cover.items() if sp_at in vs]
        pids: Set[Id] = set()
        for p in parents:
            pids |= st.type2transition.get(p, set())
        gids = [gid for gid, rep in st.group_representative.items() if rep in pids]
        fids: List[Id] = []
        for gid in gids:
            fids.extend(sorted(st.group_map.get(gid, set())))
        all_sigs: List[Tuple[Id, AbstractSkeleton]] = []
        for fid in fids:
            all_sigs.extend(split_transition(st, env, sp_at, fid))
        sigs_p = mk_groups(st, env, dict(all_sigs)) if st.search_params.coalesce_types else dict(all_sigs)
        for fid, sk in sigs_p.items():
            add_encoded_function(st, fid, sk)

        if st.search_params.coalesce_types:
            to_add, removables = _split_groups(list(st.to_remove))
        else:
            to_add, removables = [], list(st.to_remove)
        for fid, sk in to_add:
            add_encoded_function(st, fid, sk)

        adds = list(sigs_p.items()) + to_add
        st.active_sigs.update(fid for fid, _ in adds)
        rem_set = set(removables)
        st.active_sigs -= rem_set
        st.must_firers = {k: [v for v in vs if v not in rem_set] for k, vs in st.must_firers.items()}
        for r in rem_set:
            st.name_mapping.pop(r, None)
        return adds, removables

    added_sigs: List[Id] = []
    removed_sigs: List[Id] = []
    for sp_at in sorted_splits:
        adds, rems = _split_transitions(sp_at)
        added_sigs.extend(fid for fid, _ in adds)
        removed_sigs.extend(rems)

    rem_set = set(removed_sigs)
    add_set = set(added_sigs)
    removables_final = [r for r in removed_sigs if r not in add_set]
    clone_names = [] if st.search_params.disable_copy else [add_clone_function(st, s) for s in sorted_splits]
    ho_args = [k for k, v in env.arguments.items() if is_function_type(to_monotype(v))]
    for a in ho_args:
        add_musters(st, a)

    return SplitInfo(
        new_places=tuple(sorted_splits),
        removed_trans=tuple(removables_final),
        new_trans=tuple(added_sigs + clone_names),
    )


def fix_encoder(st: SolverState, env: Environment, dst: RType, enc_st: EncodeState, info: SplitInfo) -> EncodeState:
    src_types, tgt = update_src_tgt(st, env, dst)
    st.type2transition = {k: v for k, v in st.type2transition.items() if v}
    _, musters, rets, _, tid2tr = prep_encoder_args(st, env, tgt)
    funcs = [st.function_map[t] for t in info.new_trans if t in st.function_map]
    return encoder_refine(enc_st, info, musters, src_types, rets, funcs, tid2tr)


def do_refine(rs: RefineStrategy) -> bool:
    return rs not in (RefineStrategy.NOGAR, RefineStrategy.NOGAR0, RefineStrategy.SYPET_CLONE)


def recover_names(mapping: Dict[Id, Id], prog: Program) -> Program:
    """1-to-1 port of PetriNet.PNSolver.recoverNames (preserving Python snake_case identifiers)."""
    import re

    def _clean(sym: Id) -> Id:
        if sym in mapping:
            raw = mapping[sym]
        else:
            raw = re.sub(r"_\d+$", "", sym)
        return replace_id(HO_POSTFIX, "", raw)

    c = prog.content
    if isinstance(c, PSymbol):
        return Program(PSymbol(_clean(c.name)), prog.type_of)
    if isinstance(c, PApp):
        return Program(PApp(_clean(c.fun), tuple(recover_names(mapping, a) for a in c.args)), prog.type_of)
    if isinstance(c, PFun):
        return Program(PFun(c.arg, recover_names(mapping, c.body)), prog.type_of)
    return prog


def find_program(
    st: SolverState,
    env: Environment,
    dst: RType,
    enc_st: EncodeState,
    ps: List[List[Id]],
) -> Tuple[RProgram, EncodeState, List[List[Id]]]:
    """1-to-1 port of PetriNet.PNSolver.findProgram (iterative to avoid Python stack limits)."""

    def _enumerate_path(path: Sequence[Id]) -> List[List[Id]]:
        if not st.search_params.coalesce_types:
            return [list(path)]
        ho_args = [k for k, v in env.arguments.items() if is_function_type(to_monotype(v))]
        disrel = st.search_params.disable_relevancy
        all_choices: List[List[Id]] = []
        for p in path:
            gid = st.name_to_group.get(p)
            if gid is None:
                all_choices.append([p])
                continue
            funcs = st.group_map.get(gid, {p})
            sorted_funcs = sorted(
                funcs,
                key=lambda x: (st.use_count.get(st.name_mapping.get(x, x), 0), x),
            )
            all_choices.append(sorted_funcs)
        out: List[List[Id]] = []
        cap = max(1, int(getattr(st.search_params, "max_pending_paths", 256) or 256))
        for comb in itertools.product(*all_choices):
            _check_deadline(st)
            comb_list = list(comb)
            if disrel:
                out.append(comb_list)
            else:
                real_names = {replace_id(HO_POSTFIX, "", st.name_mapping.get(x, x)) for x in comb_list}
                if all(h in real_names for h in ho_args):
                    out.append(comb_list)
            if len(out) >= cap:
                break
        return out

    def _subst_pair(fcs: Sequence[FunctionCode]) -> List[FunctionCode]:
        out: List[FunctionCode] = []
        for x in fcs:
            if x.fun_name.startswith(PAIR_PROJ):
                out.append(
                    FunctionCode(replace_id(PAIR_PROJ, "fst", x.fun_name), x.ho_params, x.fun_params, (x.fun_return[0],))
                )
                out.append(
                    FunctionCode(replace_id(PAIR_PROJ, "snd", x.fun_name), x.ho_params, x.fun_params, (x.fun_return[1],))
                )
            else:
                out.append(x)
        return out

    def _fill_sketch(fired_trans: Sequence[Id]) -> Set[str]:
        reps = [get_group_rep(st, f)[0] if get_group_rep(st, f) else f for f in fired_trans]
        args = list(fo_args_of(env).keys())
        for f in fired_trans:
            nm = st.name_mapping.get(f, f)
            st.use_count[nm] = st.use_count.get(nm, 0) + 1
        renamed = [
            FunctionCode(n, st.function_map[r].ho_params, st.function_map[r].fun_params, st.function_map[r].fun_return)
            for n, r in zip(fired_trans, reps)
        ]
        sigs = _subst_pair(renamed)
        bound = env.bound_type_vars
        # Matches PNSolver.hs L550: `filter (isSubtypeOf bound tgt) (allTypesOf cover)` => tgt <= t (t is supertype of tgt)
        rets = [t for t in all_types_of(st.abstraction_cover) if is_subtype_of(bound, st.target_type, t)]
        return with_time(
            st,
            TimeStatUpdate.FORMER_TIME,
            lambda: generate_program(FormerState(), sigs, st.source_types, args, rets, st.search_params.disable_relevancy),
        )

    def _pick_generalization(ty: AbstractSkeleton, target: AbstractSkeleton) -> AbstractSkeleton:
        if ty is ABottom:
            return ABottom
        bound = env.bound_type_vars
        for ty_p in generalize(st, bound, ty):
            if get_unifier(bound, [(ty_p, target)]) is None:
                return ty_p
        return ty

    def _parse_and_check(code: str) -> Tuple[bool, RProgram, Optional[AbstractSkeleton]]:
        st.type_assignment = {}
        prog = parse_code_to_program(code)
        st.is_checked = True
        btm = bottom_up_check(st, env, prog)
        ty_btm = btm.type_of
        if st.is_checked:
            solve_type_constraint(st, env, shape(ty_btm), shape(dst))
        if st.is_checked:
            return True, btm, None
        ty_btm_p = to_abstract_type(stype_substitute(st.type_assignment, shape(ty_btm)))
        abs_dst = to_abstract_type(shape(dst))
        abs_btm = _pick_generalization(ty_btm_p, abs_dst)
        return False, btm, abs_btm

    pending = list(ps)
    while True:
        _check_deadline(st)
        if not pending:
            st.split_types = set()
            st.type_assignment = {}
            path, enc_st = find_path(st, env, dst, enc_st)
            useful_trans = [t for t in path if "|clone" not in t]
            pending = _enumerate_path(useful_trans)
            if not pending:
                enc_st.prev_checked = True
                continue

        cur_path = pending.pop(0)
        code_result = _fill_sketch(cur_path)
        sorted_codes = sorted(code_result, key=lambda s: (-len(s), s))

        def _check_batch() -> Optional[Tuple[bool, RProgram, Optional[AbstractSkeleton]]]:
            last_err: Optional[Tuple[bool, RProgram, Optional[AbstractSkeleton]]] = None
            for c in sorted_codes:
                _check_deadline(st)
                ok, prog_res, abs_err = _parse_and_check(c)
                if ok:
                    return True, prog_res, None
                last_err = (False, prog_res, abs_err)
            return last_err

        check_res = with_time(st, TimeStatUpdate.TYPE_CHECK_TIME, _check_batch)
        if check_res is None:
            if not pending:
                enc_st.prev_checked = True
            continue

        ok, prog_res, abs_err = check_res
        if ok:
            recovered = recover_names(st.name_mapping, prog_res)
            if recovered not in st.current_solutions:
                enc_st.prev_checked = len(pending) == 0
                return recovered, enc_st, pending
            if not pending:
                enc_st.prev_checked = True
            continue

        rs = st.search_params.refine_strategy
        stop = st.search_params.stop_refine
        thresh = st.search_params.threshold
        if (not do_refine(rs)) or (stop and cover_size(st.abstraction_cover) >= thresh):
            it = st.solver_stats.iterations + 1
            st.solver_stats.num_of_places[it] = cover_size(st.abstraction_cover)
            st.solver_stats.num_of_transitions[it] = len(st.active_sigs)
            if not pending:
                enc_st.prev_checked = True
            continue

        assert abs_err is not None
        split_info = with_time(st, TimeStatUpdate.REFINEMENT_TIME, lambda: refine_semantic(st, env, prog_res, abs_err))
        if not split_info.new_places and not split_info.removed_trans and not split_info.new_trans:
            if not pending:
                enc_st.prev_checked = True
            continue
        it = st.solver_stats.iterations
        st.solver_stats.num_of_places[it] = cover_size(st.abstraction_cover)
        st.solver_stats.num_of_transitions[it] = enc_st.transition_nb
        st.solver_stats.iterations += 1
        enc_st = with_time(st, TimeStatUpdate.ENCODING_TIME, lambda: fix_encoder(st, env, dst, enc_st, split_info))
        pending = []


def write_solution(st: SolverState, code: UProgram) -> None:
    st.solver_stats.path_length = st.current_loc
    if st.message_chan is not None:
        st.message_chan.put(MesgP(program=code, stats=st.solver_stats, filter_state=None))


def find_first_n(
    st: SolverState, env: Environment, dst: RType, enc_st: EncodeState, ps: List[List[Id]], n: int
) -> None:
    """1-to-1 port of PetriNet.PNSolver.findFirstN."""
    cur_enc = enc_st
    cur_ps = ps
    for _ in range(n):
        soln, cur_enc, cur_ps = with_time(
            st, TimeStatUpdate.TOTAL_SEARCH, lambda: find_program(st, env, dst, cur_enc, cur_ps)
        )
        write_solution(st, soln)
        st.current_solutions.insert(0, soln)


def run_pn_solver(st: SolverState, env: Environment, dst: RType) -> None:
    """1-to-1 port of PetriNet.PNSolver.runPNSolver."""
    if st.search_params.timeout_s is not None and st.search_params.timeout_s > 0:
        setattr(st, "_deadline", time.monotonic() + float(st.search_params.timeout_s))
    else:
        setattr(st, "_deadline", None)
    with_time(st, TimeStatUpdate.TOTAL_SEARCH, lambda: init_net(st, env))
    _check_deadline(st)
    enc_st = with_time(
        st,
        TimeStatUpdate.TOTAL_SEARCH,
        lambda: with_time(st, TimeStatUpdate.ENCODING_TIME, lambda: reset_encoder(st, env, dst)),
    )
    find_first_n(st, env, dst, enc_st, [], st.search_params.solution_cnt)
    if st.message_chan is not None:
        st.message_chan.put(MesgClose(CloseStatus(CloseStatusKind.CS_NORMAL)))
