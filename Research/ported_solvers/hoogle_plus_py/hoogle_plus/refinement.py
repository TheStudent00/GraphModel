"""1-to-1 port of src/HooglePlus/Refinement.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple

from ..database.util import HO_POSTFIX
from ..petrinet.abstract_type import (
    abstract_intersect,
    all_types_of,
    apply_semantic,
    compact_abstract_type,
    equal_abstract,
    exist_abstract,
    is_bot,
    is_subtype_of,
    to_abstract_type,
)
from ..petrinet.util import fresh_abstract, fresh_id, fresh_type, replace_id, var2any, write_log
from ..synquid.program import add_variable, is_bound, lookup_symbol
from ..synquid.type import add_true, all_arg_types, last_type, shape, stype_substitute, type_vars_of
from ..synquid.util import remove_last
import re

_INST_SUFFIX_RE = re.compile(r"_\d+$")


def _strip_inst_suffix(env: Environment, name_mapping: Dict[Id, Id], sym: Id) -> Id:
    """Strip numeric instance suffixes like `fst_0` without corrupting snake_case Python names like `str_len`."""
    if sym in name_mapping or sym in env.symbols:
        return sym
    if _INST_SUFFIX_RE.search(sym):
        return _INST_SUFFIX_RE.sub("", sym)
    return sym
from ..types.abstract import ABottom, ADatatypeT, AFunctionT, AScalar, ATypeVarT, AbstractSkeleton
from ..types.common import Id
from ..types.environment import Environment
from ..types.program import PApp, PFun, PSymbol, Program, RProgram
from ..types.solver import AbstractCover, ROOT_NODE, SolverState
from ..types.type import ANY_T, BOT_T, AnyT, DatatypeT, FunctionT, RType, SType, ScalarT, TypeVarT


def distinguish(st: SolverState, env: Environment, t1: SType, t2: SType) -> Optional[Tuple[SType, SType]]:
    """1-to-1 port of HooglePlus.Refinement.distinguish."""
    if isinstance(t1, AnyT) or isinstance(t2, AnyT):
        return None
    t1_p = var2any(env, stype_substitute(st.type_assignment, t1))
    t2_p = var2any(env, stype_substitute(st.type_assignment, t2))
    return _distinguish_prime(st, env.bound_type_vars, t1_p, t2_p)


def _distinguish_prime(
    st: SolverState, tvs: Sequence[Id], t1: SType, t2: SType
) -> Optional[Tuple[SType, SType]]:
    if t1 == t2:
        return None
    if isinstance(t1, ScalarT) and isinstance(t2, ScalarT):
        b1, b2 = t1.base_type, t2.base_type
        if isinstance(b1, DatatypeT) and isinstance(b2, DatatypeT):
            if b1.name != b2.name:
                a1 = tuple(ScalarT(TypeVarT((), fresh_id(st, "A")), None) for _ in b1.type_args)
                a2 = tuple(ScalarT(TypeVarT((), fresh_id(st, "A")), None) for _ in b2.type_args)
                return ScalarT(DatatypeT(b1.name, a1, ()), None), ScalarT(DatatypeT(b2.name, a2, ()), None)
            diffs = _first_difference(st, tvs, list(b1.type_args), list(b2.type_args))
            if diffs == ([], []):
                return None
            return (
                ScalarT(DatatypeT(b1.name, tuple(diffs[0]), ()), None),
                ScalarT(DatatypeT(b2.name, tuple(diffs[1]), ()), None),
            )
        if isinstance(b1, TypeVarT) and isinstance(b2, DatatypeT):
            args_p = tuple(ScalarT(TypeVarT((), fresh_id(st, "A")), None) for _ in b2.type_args)
            return t1, ScalarT(DatatypeT(b2.name, args_p, ()), None)
        if isinstance(b1, DatatypeT) and isinstance(b2, TypeVarT):
            if b2.name in tvs:
                d = _distinguish_prime(st, tvs, t2, t1)
                return None if d is None else (d[1], d[0])
            raise ValueError("undecided actual type")
        if isinstance(b1, TypeVarT) and isinstance(b2, TypeVarT):
            if b1.name in tvs or b2.name in tvs:
                return t1, t2
            return None
    raise ValueError(f"unhandled case for distinguish {t1!r} and {t2!r}")


def _first_difference(
    st: SolverState, tvs: Sequence[Id], args1: List[SType], args2: List[SType]
) -> Tuple[List[SType], List[SType]]:
    if not args1 and not args2:
        return [], []
    curr = _distinguish_prime(st, tvs, args1[0], args2[0])
    if curr is None:
        d1, d2 = _first_difference(st, tvs, args1[1:], args2[1:])
        if not d1 and not d2:
            return [], []
        a1 = ScalarT(TypeVarT((), fresh_id(st, "A")), None)
        a2 = ScalarT(TypeVarT((), fresh_id(st, "A")), None)
        return [a1] + d1, [a2] + d2
    f1 = [ScalarT(TypeVarT((), fresh_id(st, "A")), None) for _ in args1[1:]]
    f2 = [ScalarT(TypeVarT((), fresh_id(st, "A")), None) for _ in args2[1:]]
    return [curr[0]] + f1, [curr[1]] + f2


def find_symbol(st: SolverState, env: Environment, sym: Id) -> RType:
    """1-to-1 port of HooglePlus.Refinement.findSymbol."""
    name = st.name_mapping.get(sym, sym)
    sch = lookup_symbol(name, 0, env)
    if sch is None:
        sch = lookup_symbol(f"({name})", 0, env)
    if sch is None:
        st.is_checked = False
        write_log(st, 2, "findSymbol", f"cannot find symbol {name} in current environment")
        return ANY_T
    return fresh_type(st, sch)


def update_cover(tvs: Sequence[Id], t: AbstractSkeleton, cover: AbstractCover) -> AbstractCover:
    """1-to-1 port of HooglePlus.Refinement.updateCover."""
    cloned: AbstractCover = {k: set(v) for k, v in cover.items()}
    _, cover_prime = _update_cover_prime(tvs, cloned, [], t, ROOT_NODE)
    return cover_prime


def _update_cover_prime(
    bound: Sequence[Id],
    cover: AbstractCover,
    intscts: List[AbstractSkeleton],
    t: AbstractSkeleton,
    paren: AbstractSkeleton,
) -> Tuple[List[AbstractSkeleton], AbstractCover]:
    if equal_abstract(bound, t, paren):
        return intscts, cover
    if is_subtype_of(bound, t, paren):
        children = sorted(cover.get(paren, set()))
        scts = list(intscts)
        updated_cover: AbstractCover = {k: set(v) for k, v in cover.items()}
        for c in children:
            scts, updated_cover = _update_cover_prime(bound, updated_cover, scts, t, c)
        in_subtree = any(is_subtype_of(bound, t, c) or is_subtype_of(bound, c, t) for c in children)
        if not in_subtree:
            updated_cover.setdefault(paren, set()).add(t)
        base_cover = updated_cover
        for s in scts:
            _, base_cover = _update_cover_prime(bound, base_cover, [], s, ROOT_NODE)
        return [], base_cover
    if is_subtype_of(bound, paren, t):
        parents = [k for k, vs in cover.items() if paren in vs]
        rm_paren: AbstractCover = {k: (set(vs) - {paren}) for k, vs in cover.items()}
        for p in parents:
            rm_paren.setdefault(p, set()).add(t)
        rm_paren.setdefault(t, set()).add(paren)
        return intscts, rm_paren
    intsct = abstract_intersect(bound, t, paren)
    if intsct is not None:
        return [intsct] + intscts, cover
    return intscts, cover


def propagate(st: SolverState, env: Environment, prog: RProgram, upstream: AbstractSkeleton) -> None:
    """1-to-1 port of HooglePlus.Refinement.propagate."""
    c = prog.content
    bound = env.bound_type_vars
    if isinstance(c, PSymbol):
        write_log(st, 3, "propagate", f"propagate {upstream} into {c.name}")
        cover = st.abstraction_cover
        if not exist_abstract(bound, cover, upstream):
            old_types = set(all_types_of(cover))
            new_cover = update_cover(bound, upstream, cover)
            st.abstraction_cover = new_cover
            new_typs = [x for x in all_types_of(new_cover) if x not in old_types]
            st.split_types.update(new_typs)
        return

    if isinstance(c, PApp):
        if not is_bot(upstream):
            propagate(st, env, Program(PSymbol("x"), ANY_T), upstream)
        write_log(st, 3, "propagate", f"propagate {upstream} into PApp {c.fun}")
        t = find_symbol(st, env, _strip_inst_suffix(env, st.name_mapping, c.fun))
        closed_args = [shape(a.type_of) for a in c.args]
        arg_concs = [to_abstract_type(ca) for ca in closed_args]
        abs_fun = to_abstract_type(shape(t))

        def _most_general(idx: int, chosen: List[AbstractSkeleton]) -> Optional[List[AbstractSkeleton]]:
            if idx == len(arg_concs):
                res = apply_semantic(st, bound, abs_fun, chosen)
                if is_subtype_of(bound, res, upstream):
                    return [compact_abstract_type(x) for x in chosen]
                return None
            for cand in generalize(st, bound, arg_concs[idx]):
                found = _most_general(idx + 1, chosen + [cand])
                if found is not None:
                    return found
            return None

        abstract_args = _most_general(0, [])
        if abstract_args is not None:
            for arg_prog, abs_arg in zip(c.args, abstract_args):
                propagate(st, env, arg_prog, abs_arg)
        return

    if isinstance(c, PFun) and isinstance(upstream, AFunctionT):
        if isinstance(prog.type_of, FunctionT):
            t_arg = prog.type_of.arg_type
        else:
            vid = fresh_id(st, "A")
            t_arg = add_true(ScalarT(TypeVarT((), vid), None))
        propagate(st, add_variable(c.arg, t_arg, env), c.body, upstream.ret)
        return


def bottom_up_check(st: SolverState, env: Environment, prog: RProgram) -> RProgram:
    """1-to-1 port of HooglePlus.Refinement.bottomUpCheck."""
    c = prog.content
    if isinstance(c, PSymbol):
        sym_p = _strip_inst_suffix(env, st.name_mapping, c.name)
        name = replace_id(HO_POSTFIX, "", st.name_mapping.get(sym_p, sym_p))
        t = find_symbol(st, env, name)
        return Program(PSymbol(c.name), t)

    if isinstance(c, PApp):
        checked_args: List[RProgram] = []
        for arg in c.args:
            checked_arg = bottom_up_check(st, env, arg)
            if not st.is_checked:
                return checked_arg
            checked_args.append(checked_arg)

        t = find_symbol(st, env, _strip_inst_suffix(env, st.name_mapping, c.fun))
        arg_vars = [shape(at) for at in all_arg_types(t)]
        checked_arg_tys = [shape(ca.type_of) for ca in checked_args]
        for actual_ty, expected_ty in zip(checked_arg_tys, arg_vars):
            solve_type_constraint(st, env, actual_ty, expected_ty)
        ret = add_true(stype_substitute(st.type_assignment, shape(last_type(t))))
        if st.is_checked:
            return Program(PApp(c.fun, tuple(checked_args)), ret)
        return Program(PApp(c.fun, tuple(checked_args)), BOT_T)

    if isinstance(c, PFun):
        if isinstance(prog.type_of, FunctionT):
            t_arg = prog.type_of.arg_type
        else:
            vid1 = fresh_id(st, "A")
            t_arg = add_true(ScalarT(TypeVarT((), vid1), None))
        body_p = bottom_up_check(st, add_variable(c.arg, t_arg, env), c.body)
        t_full = FunctionT(c.arg, t_arg, body_p.type_of)
        return Program(PFun(c.arg, body_p), t_full) if st.is_checked else body_p

    raise ValueError(f"bottom_up_check: unhandled case {prog!r}")


def solve_type_constraint(st: SolverState, env: Environment, t1: SType, t2: SType) -> None:
    """1-to-1 port of HooglePlus.Refinement.solveTypeConstraint."""
    if isinstance(t1, AnyT) or isinstance(t2, AnyT):
        return
    if isinstance(t1, ScalarT) and isinstance(t1.base_type, TypeVarT) and isinstance(t2, ScalarT) and isinstance(t2.base_type, TypeVarT):
        id1, id2 = t1.base_type.name, t2.base_type.name
        if id1 == id2:
            return
        b1, b2 = is_bound(env, id1), is_bound(env, id2)
        if b1 and b2:
            st.is_checked = False
            return
        if b1:
            if id2 in st.type_assignment:
                solve_type_constraint(st, env, t1, st.type_assignment[id2])
            else:
                unify(st, env, id2, t1)
            return
        if id1 in st.type_assignment:
            solve_type_constraint(st, env, st.type_assignment[id1], t2)
        elif id2 in st.type_assignment:
            solve_type_constraint(st, env, t1, st.type_assignment[id2])
        else:
            unify(st, env, id1, t2)
        return

    if isinstance(t1, ScalarT) and isinstance(t1.base_type, TypeVarT):
        id1 = t1.base_type.name
        if is_bound(env, id1):
            st.is_checked = False
            return
        if id1 in st.type_assignment:
            solve_type_constraint(st, env, st.type_assignment[id1], t2)
        else:
            unify(st, env, id1, t2)
        return

    if isinstance(t2, ScalarT) and isinstance(t2.base_type, TypeVarT):
        solve_type_constraint(st, env, t2, t1)
        return

    if isinstance(t1, FunctionT) and isinstance(t2, FunctionT):
        solve_type_constraint(st, env, t1.arg_type, t2.arg_type)
        solve_type_constraint(st, env, t1.res_type, t2.res_type)
        return

    # Handle Fun a b <-> (a -> b) interop cleanly in concrete unification
    if isinstance(t1, FunctionT) and isinstance(t2, ScalarT) and isinstance(t2.base_type, DatatypeT) and t2.base_type.name == "Fun" and len(t2.base_type.type_args) == 2:
        solve_type_constraint(st, env, t1.arg_type, t2.base_type.type_args[0])
        solve_type_constraint(st, env, t1.res_type, t2.base_type.type_args[1])
        return
    if isinstance(t2, FunctionT) and isinstance(t1, ScalarT) and isinstance(t1.base_type, DatatypeT) and t1.base_type.name == "Fun" and len(t1.base_type.type_args) == 2:
        solve_type_constraint(st, env, t1.base_type.type_args[0], t2.arg_type)
        solve_type_constraint(st, env, t1.base_type.type_args[1], t2.res_type)
        return

    if isinstance(t1, ScalarT) and isinstance(t2, ScalarT):
        if isinstance(t1.base_type, DatatypeT) and isinstance(t2.base_type, DatatypeT):
            if t1.base_type.name != t2.base_type.name or len(t1.base_type.type_args) != len(t2.base_type.type_args):
                st.is_checked = False
                return
            for a1, a2 in zip(t1.base_type.type_args, t2.base_type.type_args):
                solve_type_constraint(st, env, a1, a2)
                if not st.is_checked:
                    return
            return
        if type(t1.base_type) is type(t2.base_type):
            return

    st.is_checked = False


def unify(st: SolverState, env: Environment, v: Id, t: SType) -> None:
    """1-to-1 port of HooglePlus.Refinement.unify."""
    if v in type_vars_of(t):
        st.is_checked = False
        return
    st.type_assignment = {k: stype_substitute({v: t}, val) for k, val in st.type_assignment.items()}
    st.type_assignment[v] = stype_substitute(st.type_assignment, t)


def _pattern_of_len(n: int) -> Iterator[List[int]]:
    if n == 0:
        return
    if n == 1:
        yield [1]
        return
    for prev_pat in _pattern_of_len(n - 1):
        next_num = 1 + max(prev_pat)
        cands = [next_num] + list(dict.fromkeys(prev_pat))
        for c in cands:
            yield [c] + prev_pat


def generalize(st: SolverState, bound: Sequence[Id], t: AbstractSkeleton) -> Iterator[AbstractSkeleton]:
    """1-to-1 port of HooglePlus.Refinement.generalize (LogicT generator)."""
    bound_set = set(bound)
    if isinstance(t, AScalar) and isinstance(t.base, ATypeVarT):
        if t.base.name not in bound_set:
            yield t
            return
        v = fresh_id(st, "T")
        yield AScalar(ATypeVarT(v))
        yield t
        return

    if isinstance(t, AScalar) and isinstance(t.base, ADatatypeT):
        # (1) fresh type variable
        v = fresh_id(st, "T")
        yield AScalar(ATypeVarT(v))
        # (2) datatype with fresh variable patterns
        n = len(t.base.args)
        if n == 0:
            yield t
            return
        for pat in _pattern_of_len(n):
            args_p = tuple(AScalar(ATypeVarT(f"T{i}")) for i in pat)
            abs_ty = fresh_abstract(st, bound, AScalar(ADatatypeT(t.base.name, args_p)))
            if is_subtype_of(bound, t, abs_ty):
                yield abs_ty
        # (3) incrementally generalized inner types
        def _subsets(args: Tuple[AbstractSkeleton, ...]) -> Iterator[Tuple[AbstractSkeleton, ...]]:
            if not args:
                yield ()
                return
            for rest in _subsets(args[1:]):
                for head in generalize(st, bound, args[0]):
                    yield (head,) + rest

        for args_sub in _subsets(t.base.args):
            yield AScalar(ADatatypeT(t.base.name, args_sub))
        return

    if isinstance(t, AFunctionT):
        for a_g in generalize(st, bound, t.arg):
            for r_g in generalize(st, bound, t.ret):
                yield AFunctionT(a_g, r_g)
        return

    yield t
