"""1-to-1 port of src/Types/Encoder.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from .abstract import AbstractSkeleton
from .common import Id


class EncoderType(Enum):
    NORMAL = "Normal"
    ARITY = "Arity"


class VarType(Enum):
    VAR_PLACE = "VarPlace"
    VAR_TRANSITION = "VarTransition"
    VAR_FLOW = "VarFlow"
    VAR_TIMESTAMP = "VarTimestamp"


@dataclass(frozen=True)
class FunctionCode:
    """Encoded transition in the Petri net.

    Mirrors Types/Encoder.hs lines 35-44: Eq, Hash, and Ord compare ONLY
    `(ho_params, fun_params, fun_return)`, ignoring `fun_name` so
    `groupSignatures` coalesces functions with identical abstract signatures.
    """
    fun_name: str
    ho_params: Tuple["FunctionCode", ...] = ()
    fun_params: Tuple[AbstractSkeleton, ...] = ()
    fun_return: Tuple[AbstractSkeleton, ...] = ()

    def _sig_key(self) -> tuple:
        return (self.ho_params, self.fun_params, self.fun_return)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FunctionCode):
            return NotImplemented
        return self._sig_key() == other._sig_key()

    def __hash__(self) -> int:
        return hash(self._sig_key())

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, FunctionCode):
            return NotImplemented
        return (
            tuple(h._sig_key() for h in self.ho_params),
            tuple(p._ord_key() for p in self.fun_params),
            tuple(r._ord_key() for r in self.fun_return),
        ) < (
            tuple(h._sig_key() for h in other.ho_params),
            tuple(p._ord_key() for p in other.fun_params),
            tuple(r._ord_key() for r in other.fun_return),
        )


@dataclass
class Z3Env:
    """Wrapper holding a z3.Solver and z3.Context."""
    solver: Any
    context: Any


@dataclass
class EncodeState:
    """Mutable Z3 Petri-net encoder state mirroring Types.Encoder.EncodeState."""
    z3env: Optional[Z3Env] = None
    counter: int = 0
    block: Any = None
    loc: int = 0
    transition_nb: int = 0
    variable_nb: int = 1
    place2variable: Dict[Tuple[AbstractSkeleton, int], Any] = field(default_factory=dict)
    time2variable: Dict[int, Any] = field(default_factory=dict)
    transition2id: Dict[Id, Any] = field(default_factory=dict)
    id2transition: Dict[int, Id] = field(default_factory=dict)
    must_firers: Dict[Id, List[Id]] = field(default_factory=dict)
    ty2tr: Dict[AbstractSkeleton, Set[Id]] = field(default_factory=dict)
    prev_checked: bool = False
    incremental_solving: bool = False
    disabled_trans: List[Id] = field(default_factory=list)
    return_typs: List[AbstractSkeleton] = field(default_factory=list)
    persist_constraints: List[Any] = field(default_factory=list)
    optional_constraints: List[Any] = field(default_factory=list)
    final_constraints: List[Any] = field(default_factory=list)
    block_constraints: List[Any] = field(default_factory=list)
    use_arguments: bool = True
    disable_clones: bool = True


def initial_z3_env() -> Z3Env:
    import z3  # type: ignore

    ctx = z3.Context()
    solver = z3.Solver(ctx=ctx)
    return Z3Env(solver=solver, context=ctx)


def empty_encode_state() -> EncodeState:
    return EncodeState()
