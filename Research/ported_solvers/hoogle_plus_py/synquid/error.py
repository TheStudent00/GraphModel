"""1-to-1 port of src/Synquid/Error.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True, order=True)
class SourcePos:
    source_name: str = "<no file name>"
    source_line: int = 1
    source_column: int = 1


NO_POS = SourcePos()


@dataclass(frozen=True, order=True)
class Pos(Generic[T]):
    position: SourcePos
    node: T


class ErrorKind(Enum):
    PARSE_ERROR = "ParseError"
    RESOLUTION_ERROR = "ResolutionError"
    TYPE_ERROR = "TypeError"


@dataclass(frozen=True)
class ErrorMessage:
    em_kind: ErrorKind
    em_position: SourcePos
    em_description: str
