"""1-to-1 Python translation of `edu/utexas/sypet/synthesis/sat4j/Variable.java` (commit 82cbf47)."""

from __future__ import annotations


class Variable:
    """Exact port of `edu.utexas.sypet.synthesis.sat4j.Variable`."""

    def __init__(self, id_: int, t: int) -> None:
        self.solverId: int = int(id_)
        self.time: int = int(t)

    def getSolverId(self) -> int:
        return self.solverId

    def setSolverId(self, solver_id: int) -> None:
        self.solverId = int(solver_id)

    def getTime(self) -> int:
        return self.time

    def setTime(self, time: int) -> None:
        self.time = int(time)
