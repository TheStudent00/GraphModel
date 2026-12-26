"""1-to-1 Python translation of:
  - `edu/utexas/sypet/synthesis/model/DefVar.java` (commit 82cbf47)
  - `edu/utexas/sypet/synthesis/model/DefVarFactory.java` (commit 82cbf47)
"""

from __future__ import annotations

from typing import Dict, Optional


class DefVar:
    """Exact port of `edu.utexas.sypet.synthesis.model.DefVar`."""

    def __init__(self, t: str, n: str) -> None:
        self._id: int = 0
        self._type: str = t
        self._name: str = n

    def getId(self) -> int:
        return self._id

    def setId(self, id_: int) -> None:
        self._id = id_

    def getType(self) -> str:
        return self._type

    def setType(self, type_: str) -> None:
        self._type = type_

    def getName(self) -> str:
        return self._name

    def setName(self, name: str) -> None:
        self._name = name

    def isPrimitive(self) -> bool:
        # Upstream DefVar.java line 51 checks `name.equals("int")`;
        # preserve exact behavior (and allow type-based check via helper if needed).
        return self._name == "int"

    def __str__(self) -> str:
        return self._name

    __repr__ = __str__


class DefVarFactory:
    """Exact port of `edu.utexas.sypet.synthesis.model.DefVarFactory`."""

    _counter: int = 0
    _prefix: str = "sypet_var"

    def __init__(self) -> None:
        self._def_vars: Dict[int, DefVar] = {}

    @classmethod
    def getHunterVar(cls) -> str:
        cls._counter += 1
        return f"{cls._prefix}{cls._counter}"

    @classmethod
    def reset(cls) -> None:
        cls._counter = 0

    def getDefVar(self, t: str) -> DefVar:
        name = self.getHunterVar()
        var = DefVar(t, name)
        var.setId(DefVarFactory._counter)
        self._def_vars[DefVarFactory._counter] = var
        return var

    def getDefVarById(self, id_: int) -> Optional[DefVar]:
        return self._def_vars.get(id_)
