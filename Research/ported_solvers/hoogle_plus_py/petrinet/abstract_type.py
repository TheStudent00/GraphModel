"""1-to-1 port of src/PetriNet/AbstractType.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

from ..types.abstract import (
    ABottom,
    ADatatypeT,
    AFunctionT,
    AScalar,
    ATypeVarT,
    AbstractSkeleton,
    SplitMsg,
    UnifConstraint,
)
from ..types.common import Id, VAR_NAME
from ..types.solver import AbstractCover, ROOT_NODE, SolverState
from ..types.type import AnyT, BoolT, BotT, DatatypeT, FunctionT, IntT, SType, ScalarT, TypeVarT
from .util import fresh_abstract, nub_ord


def all_types_of(cover: AbstractCover) -> List[AbstractSkeleton]:
    """1-to-1 port of PetriNet.AbstractType.allTypesOf."""
    items: List[AbstractSkeleton] = list(cover.keys())
    for children in cover.values():
        items.extend(sorted(children))
    return nub_ord(items)


def cover_size(cover: AbstractCover) -> int:
    return len(all_types_of(cover))


def super_type_of(tvs: Sequence[Id], cover: AbstractCover, at: AbstractSkeleton) -> List[AbstractSkeleton]:
    """1-to-1 port of PetriNet.AbstractType.superTypeOf."""
    def _go(paren: AbstractSkeleton) -> List[AbstractSkeleton]:
        children = sorted(cover.get(paren, set()))
        if is_subtype_of(tvs, at, paren):
            out = [paren]
            for c in children:
                out.extend(_go(c))
            return out
        return []

    return _go(ROOT_NODE)


def is_bot(sk: AbstractSkeleton) -> bool:
    return sk is ABottom


def is_a_function_t(sk: AbstractSkeleton) -> bool:
    return isinstance(sk, AFunctionT)


def is_a_higher_order(sk: AbstractSkeleton) -> bool:
    if isinstance(sk, AFunctionT):
        return is_a_function_t(sk.arg) or is_a_higher_order(sk.ret)
    return False


def last_abstract(sk: AbstractSkeleton) -> AbstractSkeleton:
    while isinstance(sk, AFunctionT):
        sk = sk.ret
    return sk


def abstract_param_list(sk: AbstractSkeleton) -> List[AbstractSkeleton]:
    """1-to-1 port of PetriNet.AbstractType.abstractParamList."""
    if isinstance(sk, AScalar):
        return [sk]
    if isinstance(sk, AFunctionT):
        if isinstance(sk.ret, AScalar):
            return [sk.arg]
        return [sk.arg] + abstract_param_list(sk.ret)
    return []


def abs_fun_args(fid: Id, sk: AbstractSkeleton) -> List[AbstractSkeleton]:
    """1-to-1 port of PetriNet.AbstractType.absFunArgs."""
    if isinstance(sk, AFunctionT):
        if fid == "pair_match":
            return [sk.arg]
        return [sk.arg] + abs_fun_args(fid, sk.ret)
    return []


def decompose(sk: AbstractSkeleton) -> List[AbstractSkeleton]:
    if isinstance(sk, AFunctionT):
        return decompose(sk.arg) + decompose(sk.ret)
    if isinstance(sk, AScalar):
        return [sk]
    return []


def decompose_ho(sk: AbstractSkeleton) -> List[AbstractSkeleton]:
    if isinstance(sk, AFunctionT):
        return [sk.arg] + decompose_ho(sk.ret)
    return [sk]


def to_abstract_type(t: SType) -> AbstractSkeleton:
    """1-to-1 port of PetriNet.AbstractType.toAbstractType."""
    if isinstance(t, ScalarT):
        b = t.base_type
        if isinstance(b, TypeVarT):
            return AScalar(ATypeVarT(b.name))
        if isinstance(b, DatatypeT):
            return AScalar(ADatatypeT(b.name, tuple(compact_abstract_type(to_abstract_type(a)) for a in b.type_args)))
        if isinstance(b, IntT):
            return AScalar(ADatatypeT("Int", ()))
        if isinstance(b, BoolT):
            return AScalar(ADatatypeT("Bool", ()))
    if isinstance(t, FunctionT):
        return AFunctionT(to_abstract_fun(t.arg_type), to_abstract_type(t.res_type))
    if isinstance(t, AnyT):
        return AScalar(ATypeVarT(VAR_NAME))
    if isinstance(t, BotT):
        return ABottom
    raise ValueError(f"to_abstract_type: unhandled case {t!r}")


def to_abstract_fun(t: SType) -> AbstractSkeleton:
    if isinstance(t, FunctionT):
        return AScalar(ADatatypeT("Fun", (to_abstract_fun(t.arg_type), to_abstract_fun(t.res_type))))
    return to_abstract_type(t)


def compact_abstract_type(sk: AbstractSkeleton) -> AbstractSkeleton:
    if isinstance(sk, AFunctionT):
        return AScalar(ADatatypeT("Fun", (compact_abstract_type(sk.arg), compact_abstract_type(sk.ret))))
    if isinstance(sk, AScalar) and isinstance(sk.base, ADatatypeT):
        return AScalar(ADatatypeT(sk.base.name, tuple(compact_abstract_type(a) for a in sk.base.args)))
    return sk


def abstract_type_vars(sk: AbstractSkeleton) -> List[Id]:
    if isinstance(sk, AScalar):
        if isinstance(sk.base, ATypeVarT):
            return [sk.base.name]
        if isinstance(sk.base, ADatatypeT):
            out: List[Id] = []
            for a in sk.base.args:
                out.extend(abstract_type_vars(a))
            return out
    if isinstance(sk, AFunctionT):
        return abstract_type_vars(sk.arg) + abstract_type_vars(sk.ret)
    return []


def abstract_substitute_one(var_id: Id, repl: AbstractSkeleton, sk: AbstractSkeleton) -> AbstractSkeleton:
    if isinstance(sk, AScalar):
        if isinstance(sk.base, ATypeVarT):
            return repl if sk.base.name == var_id else sk
        if isinstance(sk.base, ADatatypeT):
            return AScalar(ADatatypeT(sk.base.name, tuple(abstract_substitute_one(var_id, repl, a) for a in sk.base.args)))
    if isinstance(sk, AFunctionT):
        return AFunctionT(
            abstract_substitute_one(var_id, repl, sk.arg),
            abstract_substitute_one(var_id, repl, sk.ret),
        )
    return sk


def abstract_substitute(tass: Dict[Id, AbstractSkeleton], typ: AbstractSkeleton) -> AbstractSkeleton:
    """1-to-1 port of PetriNet.AbstractType.abstractSubstitute (fixed-point substitution)."""
    substed = typ
    for vid, repl in tass.items():
        substed = abstract_substitute_one(vid, repl, substed)
    if substed != typ:
        return abstract_substitute(tass, substed)
    return substed


def is_valid_subst(m: Dict[Id, AbstractSkeleton]) -> bool:
    return all(vid not in abstract_type_vars(t) for vid, t in m.items())


def check_unification(
    bound: Sequence[Id],
    tass: Dict[Id, AbstractSkeleton],
    t1: AbstractSkeleton,
    t2: AbstractSkeleton,
) -> Optional[Dict[Id, AbstractSkeleton]]:
    """1-to-1 port of PetriNet.AbstractType.checkUnification."""
    if t1 == t2:
        return dict(tass)
    bound_set = set(bound)

    if isinstance(t1, AScalar) and isinstance(t1.base, ATypeVarT):
        vid = t1.base.name
        if vid in tass:
            assigned = tass[vid]
            u = check_unification(bound, tass, assigned, t2)
            if u is None:
                return None
            substed_val = abstract_substitute(u, assigned)
            substed_tass = {k: abstract_substitute({vid: substed_val}, v) for k, v in u.items()}
            substed_tass[vid] = substed_val
            if is_valid_subst(u) and is_valid_subst(substed_tass):
                return substed_tass
            return None

        if isinstance(t2, AScalar) and isinstance(t2.base, ATypeVarT):
            vid2 = t2.base.name
            if vid in bound_set and vid2 in bound_set:
                return None
            if vid in bound_set and vid2 not in bound_set:
                return check_unification(bound, tass, t2, t1)
            if vid not in bound_set and vid in abstract_type_vars(t2):
                return None
            if vid not in bound_set:
                out = dict(tass)
                out[vid] = t2
                return out

        if vid in bound_set:
            return None
        if vid in abstract_type_vars(t2):
            return None
        tass_prime = {k: abstract_substitute({vid: t2}, v) for k, v in tass.items()}
        tass_prime[vid] = t2
        return tass_prime if is_valid_subst(tass_prime) else None

    if isinstance(t1, AScalar) and isinstance(t1.base, ADatatypeT):
        if isinstance(t2, AScalar) and isinstance(t2.base, ATypeVarT):
            return check_unification(bound, tass, t2, t1)
        if isinstance(t2, AScalar) and isinstance(t2.base, ADatatypeT):
            if t1.base.name != t2.base.name or len(t1.base.args) != len(t2.base.args):
                return None
            cur: Optional[Dict[Id, AbstractSkeleton]] = dict(tass)
            for a1, a2 in zip(t1.base.args, t2.base.args):
                assert cur is not None
                cur = check_unification(bound, cur, a1, a2)
                if cur is None:
                    return None
            return cur
    return None


def get_unifier(bound: Sequence[Id], constraints: Sequence[UnifConstraint]) -> Optional[Dict[Id, AbstractSkeleton]]:
    """1-to-1 port of PetriNet.AbstractType.getUnifier."""
    tass: Optional[Dict[Id, AbstractSkeleton]] = {}
    for c1, c2 in constraints:
        if tass is None:
            return None
        tass = check_unification(bound, tass, c1, c2)
    return tass


def is_subtype_of(bound: Sequence[Id], t1: AbstractSkeleton, t2: AbstractSkeleton) -> bool:
    """1-to-1 port of PetriNet.AbstractType.isSubtypeOf (instance / subsumption check)."""
    unifier = get_unifier(list(bound) + abstract_type_vars(t1), [(t2, t1)])
    return unifier is not None


def type_constraints(
    st: SolverState, bound: Sequence[Id], t1: AbstractSkeleton, t2: AbstractSkeleton
) -> List[UnifConstraint]:
    """1-to-1 port of PetriNet.AbstractType.typeConstraints."""
    if isinstance(t1, AFunctionT) and isinstance(t2, AFunctionT):
        arg_cons = type_constraints(st, bound, t1.arg, t2.arg)
        ret_cons = type_constraints(st, bound, t1.ret, t2.ret) if is_a_function_t(t1.ret) else []
        return arg_cons + ret_cons
    t2_prime = fresh_abstract(st, bound, t2)
    return [(t1, t2_prime)]


def equal_abstract(tvs: Sequence[Id], t1: AbstractSkeleton, t2: AbstractSkeleton) -> bool:
    return is_subtype_of(tvs, t1, t2) and is_subtype_of(tvs, t2, t1)


def equal_split(tvs: Sequence[Id], s1: SplitMsg, s2: SplitMsg) -> bool:
    return s1[0] == s2[0] and equal_abstract(tvs, s1[1], s2[1])


def exist_abstract(tvs: Sequence[Id], cover: AbstractCover, t: AbstractSkeleton) -> bool:
    """1-to-1 port of PetriNet.AbstractType.existAbstract."""
    def _go(paren: AbstractSkeleton) -> bool:
        if equal_abstract(tvs, paren, t):
            return True
        if is_subtype_of(tvs, t, paren):
            return any(_go(c) for c in cover.get(paren, set()))
        return False

    return _go(ROOT_NODE)


def abstract_intersect(bound: Sequence[Id], t1: AbstractSkeleton, t2: AbstractSkeleton) -> Optional[AbstractSkeleton]:
    """1-to-1 port of PetriNet.AbstractType.abstractIntersect."""
    u = get_unifier(bound, [(t1, t2)])
    if u is None:
        return None
    return abstract_substitute(u, t1)


def current_abst(
    st: SolverState, tvs: Sequence[Id], cover: AbstractCover, at: AbstractSkeleton
) -> AbstractSkeleton:
    """1-to-1 port of PetriNet.AbstractType.currentAbst: most restrictive abstraction in cover."""
    if isinstance(at, AFunctionT):
        return AFunctionT(current_abst(st, tvs, cover, at.arg), current_abst(st, tvs, cover, at.ret))
    fresh_at = fresh_abstract(st, tvs, at)

    def _go(cur_at: AbstractSkeleton, paren: AbstractSkeleton) -> Optional[AbstractSkeleton]:
        if is_subtype_of(tvs, cur_at, paren):
            children = sorted(cover.get(paren, set()))
            in_subtree = any(is_subtype_of(tvs, cur_at, c) for c in children)
            if in_subtree:
                for c in children:
                    res = _go(cur_at, c)
                    if res is not None:
                        return res
            return paren
        return None

    res = _go(fresh_at, ROOT_NODE)
    if res is None:
        raise ValueError(f"cannot find current abstraction for type {at!r}")
    return res


def apply_semantic(
    st: SolverState,
    tvs: Sequence[Id],
    fun: AbstractSkeleton,
    args: Sequence[AbstractSkeleton],
) -> AbstractSkeleton:
    """1-to-1 port of PetriNet.AbstractType.applySemantic."""
    parts = decompose(fun)
    cargs = parts[:-1]
    ret = parts[-1]
    args_compact = [compact_abstract_type(a) for a in args]
    constraints: List[UnifConstraint] = []
    for ca, aa in zip(cargs, args_compact):
        constraints.extend(type_constraints(st, tvs, ca, aa))
    unifier = get_unifier(tvs, constraints)
    if unifier is None:
        return ABottom
    subst_res = abstract_substitute(unifier, ret)
    return current_abst(st, tvs, st.abstraction_cover, subst_res)


def compare_abstract(tvs: Sequence[Id], t1: AbstractSkeleton, t2: AbstractSkeleton) -> int:
    """1-to-1 port of PetriNet.AbstractType.compareAbstract (-1 LT, 0 EQ, +1 GT)."""
    sub12 = is_subtype_of(tvs, t1, t2)
    sub21 = is_subtype_of(tvs, t2, t1)
    if sub12 and sub21:
        return 0
    if sub12:
        return -1
    return 1
