"""1-to-1 port of src/Types/Abstract.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple, Union

from .common import Id


@dataclass(frozen=True)
class ATypeVarT:
    name: Id

    def _ord_key(self) -> tuple:
        return (0, self.name)

    def __lt__(self, other: object) -> bool:
        if isinstance(other, (ATypeVarT, ADatatypeT)):
            return self._ord_key() < other._ord_key()
        return NotImplemented


@dataclass(frozen=True)
class ADatatypeT:
    name: Id
    args: Tuple["AbstractSkeleton", ...] = ()

    def _ord_key(self) -> tuple:
        return (1, self.name, tuple(a._ord_key() for a in self.args))

    def __lt__(self, other: object) -> bool:
        if isinstance(other, (ATypeVarT, ADatatypeT)):
            return self._ord_key() < other._ord_key()
        return NotImplemented


AbstractBase = Union[ATypeVarT, ADatatypeT]


@dataclass(frozen=True)
class AScalar:
    base: AbstractBase

    def _ord_key(self) -> tuple:
        return (0, self.base._ord_key())

    def __lt__(self, other: object) -> bool:
        if isinstance(other, (AScalar, AFunctionT, _ABottom)):
            return self._ord_key() < other._ord_key()
        return NotImplemented

    def __str__(self) -> str:
        if isinstance(self.base, ATypeVarT):
            return self.base.name
        if not self.base.args:
            return self.base.name
        return f"({self.base.name} {' '.join(str(a) for a in self.base.args)})"


@dataclass(frozen=True)
class AFunctionT:
    arg: "AbstractSkeleton"
    ret: "AbstractSkeleton"

    def _ord_key(self) -> tuple:
        return (1, self.arg._ord_key(), self.ret._ord_key())

    def __lt__(self, other: object) -> bool:
        if isinstance(other, (AScalar, AFunctionT, _ABottom)):
            return self._ord_key() < other._ord_key()
        return NotImplemented

    def __str__(self) -> str:
        lhs = f"({self.arg})" if isinstance(self.arg, AFunctionT) else str(self.arg)
        return f"{lhs} -> {self.ret}"


@dataclass(frozen=True)
class _ABottom:
    def _ord_key(self) -> tuple:
        return (2,)

    def __lt__(self, other: object) -> bool:
        if isinstance(other, (AScalar, AFunctionT, _ABottom)):
            return self._ord_key() < other._ord_key()
        return NotImplemented

    def __str__(self) -> str:
        return "⊥"


ABottom = _ABottom()
AbstractSkeleton = Union[AScalar, AFunctionT, _ABottom]

SplitMsg = Tuple[AbstractSkeleton, AbstractSkeleton]
UnifConstraint = Tuple[AbstractSkeleton, AbstractSkeleton]


@dataclass(frozen=True, order=True)
class SplitInfo:
    new_places: Tuple[AbstractSkeleton, ...] = ()
    removed_trans: Tuple[Id, ...] = ()
    new_trans: Tuple[Id, ...] = ()
