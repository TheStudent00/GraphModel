"""1-to-1 Python translation of `edu/utexas/sypet/synthesis/sat4j/FunctionVar.java` (commit 82cbf47)."""

from __future__ import annotations

from typing import Optional

from ...apt_pn import Transition
from .variable import Variable


class FunctionVar(Variable):
    """Each FunctionVar denotes a Pair (f, t): f is the function (transition) and t is the timestamp."""

    def __init__(self, id_: int, time: int, t: Optional[Transition]) -> None:
        super().__init__(id_, time)
        self._transition: Optional[Transition] = t

    def getTransition(self) -> Optional[Transition]:
        return self._transition

    def setTransition(self, t: Optional[Transition]) -> None:
        self._transition = t

    def __str__(self) -> str:
        tid = self._transition.getId() if self._transition is not None else "aux"
        return f"{tid} time:{self.time} solverId:{self.solverId + 1}"

    __repr__ = __str__
