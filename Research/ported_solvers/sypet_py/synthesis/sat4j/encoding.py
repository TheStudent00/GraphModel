"""1-to-1 Python translation of `edu/utexas/sypet/synthesis/sat4j/Encoding.java` (commit 82cbf47)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from ...apt_pn import PetriNet, Place
from .constraint import Constraint
from .variable import Variable


class Encoding(ABC):
    """Exact port of `edu.utexas.sypet.synthesis.sat4j.Encoding`."""

    def __init__(self, p: PetriNet, init_place: List[Place], tgt: Place) -> None:
        self.problem_constraints: List[Constraint] = []
        self.conflict_constraints: List[Constraint] = []
        self.list_variables: List[Variable] = []
        self.objective_function: Constraint = Constraint()
        self.petrinet: PetriNet = p
        self.inits: List[Place] = list(init_place)
        self.goal: Place = tgt
        self.index_var: int = 0

    def nVars(self) -> int:
        return len(self.list_variables)

    def nConstraints(self) -> int:
        return len(self.problem_constraints)

    def getConstraints(self) -> List[Constraint]:
        return self.problem_constraints

    def getObjectiveFunctions(self) -> Constraint:
        return self.objective_function

    def getPetrinet(self) -> PetriNet:
        return self.petrinet

    def getInits(self) -> List[Place]:
        return self.inits

    @abstractmethod
    def build(self) -> None: ...

    @abstractmethod
    def createVariables(self) -> None: ...

    @abstractmethod
    def createConstraints(self) -> None: ...

    @abstractmethod
    def createObjectiveFunctions(self) -> None: ...
