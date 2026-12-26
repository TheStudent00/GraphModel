"""1-to-1 port of src/Types/Filtering.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Tuple, Union

DEFAULT_TIMEOUT_MICRO: int = 5 * 10**4
DEFAULT_INTERPRETER_TIMEOUT_MICRO: int = 60 * 10**6
DEFAULT_MAX_OUTPUT_LENGTH: int = 100

SUPPORTED_INNER_TYPE: Tuple[str, ...] = ("Int", "Float", "Double", "Char", "String", "int", "float", "str", "bool")


class FunctionCrashKind(Enum):
    ALWAYS_SUCCEED = "AlwaysSucceed"
    ALWAYS_FAIL = "AlwaysFail"
    PARTIAL_FUNCTION = "PartialFunction"


@dataclass(frozen=True)
class Concrete:
    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Polymorphic:
    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class ArgTypeList:
    sub: "ArgumentType"

    def __str__(self) -> str:
        return f"[{self.sub}]"


@dataclass(frozen=True)
class ArgTypeTuple:
    types: Tuple["ArgumentType", ...]

    def __str__(self) -> str:
        return f"({', '.join(str(t) for t in self.types)})"


@dataclass(frozen=True)
class ArgTypeApp:
    left: "ArgumentType"
    right: "ArgumentType"

    def __str__(self) -> str:
        return f"(({self.left}) ({self.right}))"


@dataclass(frozen=True)
class ArgTypeFunc:
    src: "ArgumentType"
    dst: "ArgumentType"

    def __str__(self) -> str:
        return f"(({self.src}) -> ({self.dst}))"


ArgumentType = Union[Concrete, Polymorphic, ArgTypeList, ArgTypeTuple, ArgTypeApp, ArgTypeFunc]


class NotSupportedException(Exception):
    """Mirrors Types.Filtering.NotSupportedException."""


@dataclass(frozen=True)
class TypeConstraint:
    name: str
    constraint: str

    def __str__(self) -> str:
        return f"{self.constraint} {self.name}"


@dataclass(frozen=True)
class FunctionSignature:
    constraints: Tuple[TypeConstraint, ...]
    args_type: Tuple[ArgumentType, ...]
    return_type: ArgumentType

    def __str__(self) -> str:
        c_expr = ", ".join(str(c) for c in self.constraints)
        a_expr = " -> ".join(str(a) for a in (*self.args_type, self.return_type))
        return f"({c_expr}) => {a_expr}"


@dataclass
class FilterState:
    """Tracks behavioral witness inputs and accepted distinct solutions."""
    inputs: List[List[str]] = field(default_factory=list)
    solutions: List[str] = field(default_factory=list)


def empty_filter_state() -> FilterState:
    return FilterState()
