"""1-to-1 port of src/Synquid/SolverMonad.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

from typing import List, Protocol, Sequence

from ..types.environment import Environment
from .logic import Formula


class MonadSMT(Protocol):
    def init_solver(self, env: Environment) -> None: ...
    def is_sat(self, fml: Formula) -> bool: ...
    def all_unsat_cores(
        self, assumption: Formula, must_have: Formula, fmls: Sequence[Formula]
    ) -> List[List[Formula]]: ...
