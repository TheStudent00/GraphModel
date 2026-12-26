"""1-to-1 port of src/Types/Program.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Generic, List, Optional, Tuple, TypeVar, Union

from .common import Id
from .environment import Environment
from .type import RSchema, RType, SType

T = TypeVar("T")
U = TypeVar("U")


@dataclass(frozen=True, order=True)
class Case(Generic[T]):
    constructor: Id
    arg_names: Tuple[Id, ...]
    expr: "Program[T]"


@dataclass(frozen=True, order=True)
class PSymbol:
    name: Id


@dataclass(frozen=True, order=True)
class PApp(Generic[T]):
    fun: Id
    args: Tuple["Program[T]", ...]


@dataclass(frozen=True, order=True)
class PFun(Generic[T]):
    arg: Id
    body: "Program[T]"


@dataclass(frozen=True, order=True)
class PIf(Generic[T]):
    cond: "Program[T]"
    then_branch: "Program[T]"
    else_branch: "Program[T]"


@dataclass(frozen=True, order=True)
class PMatch(Generic[T]):
    scrutinee: "Program[T]"
    cases: Tuple[Case[T], ...]


@dataclass(frozen=True, order=True)
class PFix(Generic[T]):
    args: Tuple[Id, ...]
    body: "Program[T]"


@dataclass(frozen=True, order=True)
class PLet(Generic[T]):
    var: Id
    defn: "Program[T]"
    body: "Program[T]"


@dataclass(frozen=True, order=True)
class _PHole:
    pass


@dataclass(frozen=True, order=True)
class _PErr:
    pass


PHole = _PHole()
PErr = _PErr()

BareProgram = Union[
    PSymbol,
    PApp[T],
    PFun[T],
    PIf[T],
    PMatch[T],
    PFix[T],
    PLet[T],
    _PHole,
    _PErr,
]


@dataclass(frozen=True)
class Program(Generic[T]):
    """Program annotated with type `type_of`.

    Mirrors Types/Program.hs lines 40-44: Eq and Ord compare ONLY `content`,
    ignoring `type_of`.
    """
    content: BareProgram[T]
    type_of: T

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Program):
            return NotImplemented
        return self.content == other.content

    def __hash__(self) -> int:
        return hash(self.content)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Program):
            return NotImplemented
        return str(self.content) < str(other.content)

    def fmap(self, fn: Callable[[T], U]) -> "Program[U]":
        c = self.content
        if isinstance(c, PSymbol) or c is PHole or c is PErr:
            nc: Any = c
        elif isinstance(c, PApp):
            nc = PApp(c.fun, tuple(a.fmap(fn) for a in c.args))
        elif isinstance(c, PFun):
            nc = PFun(c.arg, c.body.fmap(fn))
        elif isinstance(c, PIf):
            nc = PIf(c.cond.fmap(fn), c.then_branch.fmap(fn), c.else_branch.fmap(fn))
        elif isinstance(c, PMatch):
            nc = PMatch(
                c.scrutinee.fmap(fn),
                tuple(Case(cs.constructor, cs.arg_names, cs.expr.fmap(fn)) for cs in c.cases),
            )
        elif isinstance(c, PFix):
            nc = PFix(c.args, c.body.fmap(fn))
        elif isinstance(c, PLet):
            nc = PLet(c.var, c.defn.fmap(fn), c.body.fmap(fn))
        else:
            nc = c
        return Program(nc, fn(self.type_of))


UProgram = Program[RType]
RProgram = Program[RType]
TProgram = Program[SType]
SProgram = Program[Tuple[RType, RType]]


@dataclass(frozen=True, order=True)
class ConstructorSig:
    name: Id
    type: RType


@dataclass(frozen=True, order=True)
class FuncDecl:
    name: Id
    schema: RSchema


@dataclass(frozen=True, order=True)
class DataDecl:
    name: Id
    type_params: Tuple[Id, ...]
    pred_params: Tuple[Tuple[Any, bool], ...] = ()
    constructors: Tuple[ConstructorSig, ...] = ()


@dataclass(frozen=True, order=True)
class SynthesisGoal:
    name: Id
    impl: UProgram


@dataclass
class Goal:
    """Synthesis goal mirroring Types.Program.Goal."""
    g_name: Id
    g_environment: Environment
    g_spec: RSchema
    g_impl: UProgram
    g_depth: int = 3
    g_source_pos: str = "<no file name>"
