"""1-to-1 port of src/HooglePlus/Abstraction.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

from typing import Iterable, Sequence, Set

from ..petrinet.abstract_type import compact_abstract_type, to_abstract_type
from ..synquid.type import shape, to_monotype
from ..types.abstract import ADatatypeT, AScalar, ATypeVarT, AbstractSkeleton
from ..types.common import Id, VAR_NAME
from ..types.environment import Environment
from ..types.solver import AbstractCover, ROOT_NODE
from ..types.type import DatatypeT, FunctionT, RSchema, SType, ScalarT, TypeVarT
from .refinement import update_cover


def all_abstract_dts(bound: Sequence[Id], t: SType) -> Set[AbstractSkeleton]:
    """1-to-1 port of HooglePlus.Abstraction.allAbstractDts."""
    if isinstance(t, ScalarT):
        b = t.base_type
        if isinstance(b, TypeVarT) and b.name in bound:
            return {AScalar(ATypeVarT(b.name))}
        if isinstance(b, DatatypeT):
            new_args = tuple(AScalar(ATypeVarT(f"{VAR_NAME}{i}")) for i in range(1, len(b.type_args) + 1))
            dt = AScalar(ADatatypeT(b.name, new_args))
            out: Set[AbstractSkeleton] = {dt}
            for a in b.type_args:
                out |= all_abstract_dts(bound, a)
            return out
        return set()
    if isinstance(t, FunctionT):
        return all_abstract_dts(bound, t.arg_type) | all_abstract_dts(bound, t.res_type)
    return set()


def first_lv_abs(env: Environment, schs: Iterable[RSchema]) -> AbstractCover:
    """1-to-1 port of HooglePlus.Abstraction.firstLvAbs (SyPet-style first-level cover)."""
    tvs = env.bound_type_vars
    cover: AbstractCover = {ROOT_NODE: set()}
    dts: Set[AbstractSkeleton] = set()
    for sch in schs:
        dts |= all_abstract_dts(tvs, shape(to_monotype(sch)))
    for dt in sorted(dts):
        cover = update_cover(tvs, dt, cover)
    return cover


def specific_abstraction_from_types(env: Environment, schemas: Iterable[RSchema]) -> AbstractCover:
    """1-to-1 port of HooglePlus.Abstraction.specificAbstractionFromTypes (TyGarQ / NoGar cover)."""
    tvs = env.bound_type_vars
    cover: AbstractCover = {ROOT_NODE: set()}
    for sch in schemas:
        sk = compact_abstract_type(to_abstract_type(shape(to_monotype(sch))))
        cover = update_cover(tvs, sk, cover)
    return cover
