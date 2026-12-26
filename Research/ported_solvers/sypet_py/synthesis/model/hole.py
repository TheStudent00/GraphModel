"""1-to-1 Python translation of:
  - `edu/utexas/sypet/synthesis/model/Hole.java` (commit 82cbf47)
  - `edu/utexas/sypet/synthesis/model/HoleFactory.java` (commit 82cbf47)
"""

from __future__ import annotations

from typing import Dict, Optional

from .def_var import DefVar


class Hole:
    """Exact port of `edu.utexas.sypet.synthesis.model.Hole`."""

    def __init__(self, id_: int, t: str) -> None:
        self._id: int = id_
        self._type: str = t
        self._var: Optional[DefVar] = None

    def getId(self) -> int:
        return self._id

    def setId(self, id_: int) -> None:
        self._id = id_

    def getType(self) -> str:
        return self._type

    def setType(self, type_: str) -> None:
        self._type = type_

    def getVar(self) -> Optional[DefVar]:
        return self._var

    def setVar(self, var: Optional[DefVar]) -> None:
        self._var = var

    def __str__(self) -> str:
        return f"Hole({self._id}:{self._type})"

    __repr__ = __str__


class HoleFactory:
    """Exact port of `edu.utexas.sypet.synthesis.model.HoleFactory`."""

    _counter: int = 0

    def __init__(self) -> None:
        self._holes: Dict[int, Hole] = {}

    def getHole(self, t: str) -> Hole:
        HoleFactory._counter += 1
        id_ = HoleFactory._counter
        hole = Hole(id_, t)
        self._holes[id_] = hole
        return hole

    def getHoleById(self, id_: int) -> Optional[Hole]:
        return self._holes.get(id_)

    @classmethod
    def reset(cls) -> None:
        cls._counter = 0
