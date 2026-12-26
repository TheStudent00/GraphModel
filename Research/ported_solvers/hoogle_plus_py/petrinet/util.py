"""1-to-1 port of src/PetriNet/Util.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

import itertools
from typing import Dict, Iterable, List, Sequence, Set, Tuple, TypeVar

from ..synquid.logic import FTRUE
from ..synquid.program import is_bound
from ..synquid.type import type_substitute, vart
from ..synquid.util import group_by_map
from ..types.abstract import ABottom, ADatatypeT, AFunctionT, AScalar, ATypeVarT, AbstractSkeleton, UnifConstraint
from ..types.common import GroupId, Id
from ..types.encoder import FunctionCode
from ..types.environment import Environment
from ..types.experiments import MesgLog
from ..types.solver import SolverState
from ..types.type import ANY_T, DatatypeT, ForallP, ForallT, FunctionT, Monotype, RSchema, RType, SType, ScalarT, TypeVarT

T = TypeVar("T")


def write_log(st: SolverState, level: int, tag: str, msg: str) -> None:
    if st.message_chan is not None and level <= st.search_params.explorer_log_level:
        st.message_chan.put(MesgLog(level=level, tag=tag, message=msg))


def nub_ord(items: Iterable[T]) -> List[T]:
    seen: Set[T] = set()
    out: List[T] = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def multi_permutation(length: int, elmts: Sequence[T]) -> List[List[T]]:
    """1-to-1 port of PetriNet.Util.multiPermutation."""
    if length == 0:
        return [[]]
    if length == 1:
        return [[e] for e in elmts]
    return [list(prod) for prod in itertools.product(elmts, repeat=length)]


def list_diff(left: Sequence[T], right: Sequence[T]) -> List[T]:
    rset = set(right)
    return [x for x in nub_ord(left) if x not in rset]


def replace_id(a: str, b: str, s: str) -> str:
    return s.replace(a, b)


def var2any(env: Environment, t: SType) -> SType:
    """1-to-1 port of PetriNet.Util.var2any."""
    if isinstance(t, ScalarT):
        b = t.base_type
        if isinstance(b, TypeVarT):
            return t if is_bound(env, b.name) else ANY_T
        if isinstance(b, DatatypeT):
            return ScalarT(
                DatatypeT(b.name, tuple(var2any(env, a) for a in b.type_args), b.pred_args),
                t.refinement,
            )
        return t
    if isinstance(t, FunctionT):
        return FunctionT(t.arg_name, var2any(env, t.arg_type), var2any(env, t.res_type))
    return t


def fresh_id(st: SolverState, prefix: Id) -> Id:
    """1-to-1 port of PetriNet.Util.freshId."""
    idx = st.name_counter.get(prefix, 0)
    st.name_counter[prefix] = idx + 1
    return f"{prefix}{idx}"


def fresh_type(st: SolverState, sch: RSchema) -> RType:
    """1-to-1 port of PetriNet.Util.freshType: replace all forall-bound type vars with fresh free vars."""
    subst: Dict[Id, RType] = {}
    cur = sch
    while isinstance(cur, (ForallT, ForallP)):
        if isinstance(cur, ForallT):
            a_prime = fresh_id(st, "A")
            subst[cur.var] = vart(a_prime, FTRUE)
            cur = cur.body
        else:
            cur = cur.body
    assert isinstance(cur, Monotype)
    return type_substitute(subst, cur.type)


def fresh_abstract(st: SolverState, bound: Sequence[Id], t: AbstractSkeleton) -> AbstractSkeleton:
    """1-to-1 port of PetriNet.Util.freshAbstract."""
    bound_set = set(bound)
    mapping: Dict[Id, AbstractSkeleton] = {}

    def _go(sk: AbstractSkeleton) -> AbstractSkeleton:
        if isinstance(sk, AScalar):
            b = sk.base
            if isinstance(b, ATypeVarT):
                if b.name in bound_set:
                    return sk
                if b.name in mapping:
                    return mapping[b.name]
                v = fresh_id(st, "A")
                nt = AScalar(ATypeVarT(v))
                mapping[b.name] = nt
                return nt
            if isinstance(b, ADatatypeT):
                return AScalar(ADatatypeT(b.name, tuple(_go(a) for a in b.args)))
        if isinstance(sk, AFunctionT):
            return AFunctionT(_go(sk.arg), _go(sk.ret))
        return sk

    return _go(t)


def mk_constraint(st: SolverState, bound: Sequence[Id], v: Id, t: AbstractSkeleton) -> UnifConstraint:
    t_prime = fresh_abstract(st, bound, t)
    return (AScalar(ATypeVarT(v)), t_prime)


def group_signatures(
    st: SolverState, sigs: Dict[Id, FunctionCode]
) -> Tuple[Dict[FunctionCode, GroupId], Dict[GroupId, Set[Id]]]:
    """1-to-1 port of PetriNet.Util.groupSignatures."""
    sigs_by_type: Dict[FunctionCode, Set[Id]] = {k: set(v) for k, v in group_by_map(sigs).items()}
    sig_lists = list(sigs_by_type.items())
    signature_groups: List[Tuple[GroupId, Tuple[FunctionCode, Set[Id]]]] = [
        (fresh_id(st, "gm"), item) for item in sig_lists
    ]
    dupes = [len(ids) for _, (_, ids) in signature_groups if len(ids) > 1]
    write_log(
        st,
        3,
        "groupSignatures",
        f"{len(sig_lists)} class; {sum(dupes)} equiv; {len(sigs)} total",
    )
    group_map: Dict[GroupId, Set[Id]] = {gid: set(ids) for gid, (_, ids) in signature_groups}
    t2g: Dict[FunctionCode, GroupId] = {aty: gid for gid, (aty, _) in signature_groups}
    st.solver_stats.duplicate_symbols.append((len(sig_lists), sum(dupes), sum(len(ids) for _, ids in sig_lists)))
    return t2g, group_map
