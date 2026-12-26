"""1-to-1 port of src/Synquid/Type.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

from typing import Callable, Dict, List, Set

from ..types.common import Id
from ..types.type import (
    ANY_T,
    BOOL_T,
    BOT_T,
    INT_T,
    AnyT,
    BaseType,
    BoolT,
    BotT,
    DatatypeT,
    ForallP,
    ForallT,
    FunctionT,
    IntT,
    Monotype,
    RSchema,
    RType,
    SType,
    ScalarT,
    SchemaSkeleton,
    TypeSkeleton,
    TypeSubstitution,
    TypeVarT,
)
from .logic import (
    ANY_S,
    BOOL_S,
    DONT_CARE,
    FTRUE,
    INT_S,
    Binary,
    BinOp,
    BoolLit,
    DataS,
    Formula,
    Sort,
    SortSubstitution,
    Substitution,
    Var,
    VarS,
    and_clean,
    sort_substitute_fml,
    substitute_fml,
)


def is_scalar_type(t: TypeSkeleton) -> bool:
    return isinstance(t, ScalarT)


def base_type_of(t: TypeSkeleton) -> BaseType:
    if isinstance(t, ScalarT):
        return t.base_type
    raise TypeError(f"base_type_of: applied to a non-scalar type {t!r}")


def is_function_type(t: TypeSkeleton) -> bool:
    return isinstance(t, FunctionT)


def arg_type(t: FunctionT) -> TypeSkeleton:
    return t.arg_type


def res_type(t: FunctionT) -> TypeSkeleton:
    return t.res_type


def is_higher_order(t: TypeSkeleton) -> bool:
    if isinstance(t, FunctionT):
        return is_function_type(t.arg_type) or is_higher_order(t.res_type)
    return False


def has_any(t: TypeSkeleton) -> bool:
    if isinstance(t, AnyT):
        return True
    if isinstance(t, ScalarT):
        if isinstance(t.base_type, DatatypeT):
            return any(has_any(a) for a in t.base_type.type_args)
        return False
    if isinstance(t, FunctionT):
        return has_any(t.arg_type) or has_any(t.res_type)
    return False


def to_sort(base: BaseType) -> Sort:
    if isinstance(base, BoolT):
        return BOOL_S
    if isinstance(base, IntT):
        return INT_S
    if isinstance(base, DatatypeT):
        return DataS(base.name, tuple(to_sort(base_type_of(a)) for a in base.type_args))
    if isinstance(base, TypeVarT):
        return VarS(base.name)
    return ANY_S


def from_sort(s: Sort) -> RType:
    if isinstance(s, type(BOOL_S)):
        return ScalarT(BOOL_T, FTRUE)
    if isinstance(s, type(INT_S)):
        return ScalarT(INT_T, FTRUE)
    if isinstance(s, VarS):
        return ScalarT(TypeVarT((), s.name), FTRUE)
    if isinstance(s, DataS):
        return ScalarT(DatatypeT(s.name, tuple(from_sort(a) for a in s.args), ()), FTRUE)
    return ANY_T


def scalar_name(t: RType) -> str:
    if isinstance(t, ScalarT):
        b = t.base_type
        if isinstance(b, DatatypeT):
            return b.name
        if isinstance(b, IntT):
            return "Int"
        if isinstance(b, BoolT):
            return "Bool"
        if isinstance(b, TypeVarT):
            return b.name
    raise TypeError(f"scalar_name error: cannot be applied to nonscalar type {t!r}")


def all_datatypes(t: TypeSkeleton) -> Set[Id]:
    if isinstance(t, FunctionT):
        return all_datatypes(t.arg_type) | all_datatypes(t.res_type)
    if isinstance(t, ScalarT):
        b = t.base_type
        if isinstance(b, DatatypeT):
            out = {b.name}
            for a in b.type_args:
                out |= all_datatypes(a)
            return out
        if isinstance(b, IntT):
            return {"Int"}
        if isinstance(b, BoolT):
            return {"Bool"}
    return set()


def arity(t: TypeSkeleton) -> int:
    if isinstance(t, FunctionT):
        return 1 + arity(t.res_type)
    return 0


def last_type(t: TypeSkeleton) -> TypeSkeleton:
    while isinstance(t, FunctionT):
        t = t.res_type
    return t


def all_arg_types(t: TypeSkeleton) -> List[TypeSkeleton]:
    out: List[TypeSkeleton] = []
    while isinstance(t, FunctionT):
        out.append(t.arg_type)
        t = t.res_type
    return out


def all_base_types(t: TypeSkeleton) -> List[TypeSkeleton]:
    if isinstance(t, ScalarT):
        return [t]
    if isinstance(t, FunctionT):
        return all_base_types(t.arg_type) + all_base_types(t.res_type)
    raise TypeError(f"all_base_types: unsupported type {t!r}")


def to_monotype(sch: SchemaSkeleton) -> TypeSkeleton:
    while isinstance(sch, (ForallT, ForallP)):
        sch = sch.body
    assert isinstance(sch, Monotype)
    return sch.type


def bound_vars_of(sch: SchemaSkeleton) -> List[Id]:
    out: List[Id] = []
    while isinstance(sch, ForallT):
        out.append(sch.var)
        sch = sch.body
    return out


def vart(name: Id, ref: object = FTRUE) -> TypeSkeleton:
    return ScalarT(TypeVarT((), name), ref)


def vart_(name: Id) -> SType:
    return ScalarT(TypeVarT((), name), None)


def vart_all(name: Id) -> RType:
    return ScalarT(TypeVarT((), name), FTRUE)


def as_sort_subst(subst: TypeSubstitution) -> SortSubstitution:
    out: SortSubstitution = {}
    for k, v in subst.items():
        if isinstance(v, ScalarT):
            out[k] = to_sort(v.base_type)
    return out


def stype_substitute(subst: Dict[Id, SType], t: SType) -> SType:
    """1-to-1 port of Synquid.Type.stypeSubstitute."""
    if isinstance(t, ScalarT):
        b = t.base_type
        if isinstance(b, TypeVarT):
            return subst.get(b.name, t)
        if isinstance(b, DatatypeT):
            return ScalarT(
                DatatypeT(b.name, tuple(stype_substitute(subst, a) for a in b.type_args), b.pred_args),
                t.refinement,
            )
        return t
    if isinstance(t, FunctionT):
        return FunctionT(t.arg_name, stype_substitute(subst, t.arg_type), stype_substitute(subst, t.res_type))
    return t


def add_refinement(t: RType, fml: Formula) -> RType:
    if isinstance(t, ScalarT):
        return ScalarT(t.base_type, and_clean(t.refinement, fml))  # type: ignore[arg-type]
    if fml == FTRUE:
        return t
    if isinstance(t, AnyT):
        return ANY_T
    raise TypeError("add_refinement: applied to function type")


def substitute_in_type(is_bound: Callable[[Id], bool], subst: Substitution, t: RType) -> RType:
    if isinstance(t, ScalarT):
        b = t.base_type
        if isinstance(b, DatatypeT):
            nb = DatatypeT(
                b.name,
                tuple(substitute_in_type(is_bound, subst, a) for a in b.type_args),
                tuple(substitute_fml(subst, p) for p in b.pred_args),  # type: ignore[arg-type]
            )
        else:
            nb = b
        return ScalarT(nb, substitute_fml(subst, t.refinement))  # type: ignore[arg-type]
    if isinstance(t, FunctionT):
        if t.arg_name in subst:
            raise ValueError(f"Attempt to substitute variable {t.arg_name} bound in a function type")
        return FunctionT(
            t.arg_name,
            substitute_in_type(is_bound, subst, t.arg_type),
            substitute_in_type(is_bound, subst, t.res_type),
        )
    return ANY_T


def type_substitute(subst: TypeSubstitution, t: RType) -> RType:
    """1-to-1 port of Synquid.Type.typeSubstitute."""
    if isinstance(t, ScalarT):
        b = t.base_type
        sort_sub = as_sort_subst(subst)
        if isinstance(b, TypeVarT):
            if b.name in subst:
                sub_base = substitute_in_type(
                    lambda v: v not in subst,
                    dict(b.var_subst),  # type: ignore[arg-type]
                    type_substitute(subst, subst[b.name]),
                )
            else:
                sub_base = ScalarT(b, FTRUE)
        elif isinstance(b, DatatypeT):
            sub_base = ScalarT(
                DatatypeT(
                    b.name,
                    tuple(type_substitute(subst, a) for a in b.type_args),
                    tuple(sort_substitute_fml(sort_sub, p) for p in b.pred_args),  # type: ignore[arg-type]
                ),
                FTRUE,
            )
        else:
            sub_base = ScalarT(b, FTRUE)
        ref = sort_substitute_fml(sort_sub, t.refinement) if isinstance(t.refinement, Formula.__args__) else FTRUE  # type: ignore[attr-defined]
        return add_refinement(sub_base, ref)
    if isinstance(t, FunctionT):
        return FunctionT(t.arg_name, type_substitute(subst, t.arg_type), type_substitute(subst, t.res_type))
    return t


def schema_substitute(tass: TypeSubstitution, sch: RSchema) -> RSchema:
    if isinstance(sch, Monotype):
        return Monotype(type_substitute(tass, sch.type))
    if isinstance(sch, ForallT):
        tass2 = {k: v for k, v in tass.items() if k != sch.var}
        return ForallT(sch.var, schema_substitute(tass2, sch.body))
    if isinstance(sch, ForallP):
        return ForallP(sch.pred_sig, schema_substitute(tass, sch.body))
    return sch


def type_vars_of(t: TypeSkeleton) -> Set[Id]:
    """1-to-1 port of Synquid.Type.typeVarsOf."""
    if isinstance(t, ScalarT):
        b = t.base_type
        if isinstance(b, TypeVarT):
            return {b.name}
        if isinstance(b, DatatypeT):
            out: Set[Id] = set()
            for a in b.type_args:
                out |= type_vars_of(a)
            return out
        return set()
    if isinstance(t, FunctionT):
        return type_vars_of(t.arg_type) | type_vars_of(t.res_type)
    return set()


def shape(t: RType) -> SType:
    """1-to-1 port of Synquid.Type.shape: forget refinements of a type."""
    if isinstance(t, ScalarT):
        b = t.base_type
        if isinstance(b, DatatypeT):
            return ScalarT(
                DatatypeT(b.name, tuple(shape(a) for a in b.type_args), tuple(None for _ in b.pred_args)),
                None,
            )
        if isinstance(b, IntT):
            return ScalarT(INT_T, None)
        if isinstance(b, BoolT):
            return ScalarT(BOOL_T, None)
        if isinstance(b, TypeVarT):
            return ScalarT(TypeVarT((), b.name), None)
    if isinstance(t, FunctionT):
        return FunctionT(t.arg_name, shape(t.arg_type), shape(t.res_type))
    if isinstance(t, BotT):
        return BOT_T
    return ANY_T


def add_true(t: SType) -> RType:
    """1-to-1 port of Synquid.Program/Type addTrue: lift SType -> RType with ftrue."""
    if isinstance(t, ScalarT):
        b = t.base_type
        if isinstance(b, DatatypeT):
            return ScalarT(
                DatatypeT(b.name, tuple(add_true(a) for a in b.type_args), tuple(FTRUE for _ in b.pred_args)),
                FTRUE,
            )
        if isinstance(b, IntT):
            return ScalarT(INT_T, FTRUE)
        if isinstance(b, BoolT):
            return ScalarT(BOOL_T, FTRUE)
        if isinstance(b, TypeVarT):
            return ScalarT(TypeVarT((), b.name), FTRUE)
    if isinstance(t, FunctionT):
        return FunctionT(t.arg_name, add_true(t.arg_type), add_true(t.res_type))
    if isinstance(t, BotT):
        return BOT_T
    return ANY_T


def to_fun_type(sch: RSchema) -> RSchema:
    """1-to-1 port of higher-order Fun wrapper used in HooglePlus.Synthesize."""
    def _wrap(t: RType) -> RType:
        if isinstance(t, FunctionT):
            return ScalarT(DatatypeT("Fun", (_wrap(t.arg_type), _wrap(t.res_type)), ()), FTRUE)
        return t

    if isinstance(sch, Monotype):
        return Monotype(_wrap(sch.type))
    if isinstance(sch, ForallT):
        return ForallT(sch.var, to_fun_type(sch.body))
    if isinstance(sch, ForallP):
        return ForallP(sch.pred_sig, to_fun_type(sch.body))
    return sch


def type_depth(t: TypeSkeleton) -> int:
    if isinstance(t, ScalarT):
        b = t.base_type
        if isinstance(b, DatatypeT) and b.type_args:
            return 1 + max(type_depth(a) for a in b.type_args)
        return 0
    if isinstance(t, FunctionT):
        return max(type_depth(t.arg_type), type_depth(t.res_type))
    return 0


def long_scalar_name(t: RType) -> str:
    if isinstance(t, ScalarT):
        b = t.base_type
        if isinstance(b, DatatypeT):
            return b.name + "".join(long_scalar_name(a) for a in b.type_args)
        if isinstance(b, IntT):
            return "Int"
        if isinstance(b, BoolT):
            return "Bool"
        if isinstance(b, TypeVarT):
            return b.name
    raise TypeError(f"long_scalar_name error: nonscalar type {t!r}")
