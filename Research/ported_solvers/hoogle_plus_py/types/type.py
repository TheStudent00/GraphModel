"""1-to-1 port of src/Types/Type.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Generic, Tuple, TypeVar, Union

from .common import Id

R = TypeVar("R")


# --- BaseType r ---
@dataclass(frozen=True, order=True)
class BoolT:
    """Boolean base type."""


@dataclass(frozen=True, order=True)
class IntT:
    """Integer base type."""


@dataclass(frozen=True, order=True)
class DatatypeT(Generic[R]):
    """Parametric datatype DatatypeT id type_args pred_args."""
    name: Id
    type_args: Tuple["TypeSkeleton[R]", ...] = ()
    pred_args: Tuple[R, ...] = ()


@dataclass(frozen=True, order=True)
class TypeVarT(Generic[R]):
    """Type variable TypeVarT pending_subst name."""
    var_subst: Tuple[Tuple[Id, object], ...] = ()
    name: Id = ""

    def subst_dict(self) -> Dict[Id, object]:
        return dict(self.var_subst)


BaseType = Union[BoolT, IntT, DatatypeT[R], TypeVarT[R]]


# --- TypeSkeleton r ---
@dataclass(frozen=True, order=True)
class ScalarT(Generic[R]):
    base_type: BaseType[R]
    refinement: R


@dataclass(frozen=True, order=True)
class FunctionT(Generic[R]):
    arg_name: Id
    arg_type: "TypeSkeleton[R]"
    res_type: "TypeSkeleton[R]"


@dataclass(frozen=True, order=True)
class AnyT:
    """Wildcard / untyped skeleton."""


@dataclass(frozen=True, order=True)
class BotT:
    """Bottom type produced on concrete type-check failure."""


TypeSkeleton = Union[ScalarT[R], FunctionT[R], AnyT, BotT]

# Singleton instances matching Haskell nullary constructors
BOOL_T = BoolT()
INT_T = IntT()
ANY_T = AnyT()
BOT_T = BotT()


# --- SchemaSkeleton r ---
@dataclass(frozen=True, order=True)
class Monotype(Generic[R]):
    type: TypeSkeleton[R]


@dataclass(frozen=True, order=True)
class ForallT(Generic[R]):
    var: Id
    body: "SchemaSkeleton[R]"


@dataclass(frozen=True, order=True)
class ForallP(Generic[R]):
    pred_sig: object  # PredSig from synquid.logic
    body: "SchemaSkeleton[R]"


SchemaSkeleton = Union[Monotype[R], ForallT[R], ForallP[R]]

# Type aliases mirroring Types/Type.hs
SType = TypeSkeleton[None]
RType = TypeSkeleton[object]  # Formula
SSchema = SchemaSkeleton[None]
RSchema = SchemaSkeleton[object]
TypeSubstitution = Dict[Id, RType]
