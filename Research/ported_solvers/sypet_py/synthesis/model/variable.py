"""1-to-1 Python translation of:
  - `edu/utexas/sypet/synthesis/model/Variable.java` (commit 82cbf47)
  - `edu/utexas/sypet/synthesis/model/VariableFactory.java` (commit 82cbf47)
"""

from __future__ import annotations

from typing import Dict, Optional

from .def_var import DefVar
from .hole import Hole


class Variable:
    """Exact port of `edu.utexas.sypet.synthesis.model.Variable`."""

    def __init__(self, sol_id: int, h: Hole, v: DefVar) -> None:
        self._id: int = sol_id
        self._solver_id: int = sol_id
        self._hole: Hole = h
        self._var: DefVar = v
        self._is_primitive: bool = False

    def getId(self) -> int:
        return self._id

    def setId(self, id_: int) -> None:
        self._id = id_

    def getSolverId(self) -> int:
        return self._solver_id

    def setSolverId(self, solver_id: int) -> None:
        self._solver_id = solver_id

    def getHole(self) -> Hole:
        return self._hole

    def setHole(self, h: Hole) -> None:
        self._hole = h

    def getVar(self) -> DefVar:
        return self._var

    def setVar(self, v: DefVar) -> None:
        self._var = v

    def isPrimitive(self) -> bool:
        return self._is_primitive

    def setPrimitive(self, is_primitive: bool) -> None:
        self._is_primitive = bool(is_primitive)

    def __str__(self) -> str:
        return f"{self._solver_id}|{self._hole}|{self._var}"

    __repr__ = __str__


class VariableFactory:
    """Exact port of `edu.utexas.sypet.synthesis.model.VariableFactory`."""

    _counter: int = 0

    def __init__(self) -> None:
        self._vars: Dict[int, Variable] = {}

    def getVar(self, hole: Hole, v: DefVar) -> Variable:
        VariableFactory._counter += 1
        id_ = VariableFactory._counter
        var = Variable(id_, hole, v)
        self._vars[id_] = var
        return var

    def getVarById(self, id_: int) -> Optional[Variable]:
        return self._vars.get(id_)

    def reset(self) -> None:
        VariableFactory._counter = 0
