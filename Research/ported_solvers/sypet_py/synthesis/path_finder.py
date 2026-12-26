"""1-to-1 Python translation of `edu/utexas/sypet/synthesis/PathFinder.java` (commit 82cbf47)."""

from __future__ import annotations

from typing import List, Optional, Set

from ..apt_pn import PetriNet, Place
from .model.tuples import Pair
from .sat4j.pb_backend import ContradictionException
from .sat4j.petrinet_encoding import Option, PetrinetEncoding
from .sat4j.solver import Solver


class PathFinder:
    """Exact port of `edu.utexas.sypet.synthesis.PathFinder`."""

    isHyper: bool = False

    def __init__(
        self,
        p: PetriNet,
        inits: List[Place],
        goal: Place,
        timeline: int,
        tokens: int,
        clones: Optional[List[str]] = None,
        obj_option: Option = Option.AT_LEAST_ONE,
        solver_limit: int = 5,
        white: Optional[Set[str]] = None,
        allow_unused_inputs: bool = False,
    ) -> None:
        self.solver_limit: int = int(solver_limit)
        self.objectiveOption: Option = obj_option
        self.clones: List[str] = list(clones) if clones is not None else []
        self.vars: List[Pair[str, str]] = []
        self.tgt: str = ""
        self.OK: bool = False

        self.solver: Solver = Solver()
        self.solver.setMaxIterations(self.solver_limit)
        self.encoding: PetrinetEncoding = PetrinetEncoding(
            p, inits, goal, allow_unused_inputs=allow_unused_inputs
        )
        self.encoding.setBound(timeline, tokens)
        self.encoding.setClones(self.clones)
        self.encoding.setObjectiveOption(obj_option)
        self.encoding.build()

        try:
            self.solver.build(self.encoding)
            self.OK = True
        except ContradictionException:
            self.OK = False

    def getVars(self) -> List[Pair[str, str]]:
        return self.vars

    def getTgt(self) -> str:
        return self.tgt

    def setVars(self, vars_list: List[Pair[str, str]]) -> None:
        self.vars = list(vars_list)

    def setTgt(self, tgt: str) -> None:
        self.tgt = tgt

    def setClones(self, clones: List[str]) -> None:
        self.clones = list(clones)
        self.encoding.setClones(clones)

    def getEncoding(self) -> PetrinetEncoding:
        return self.encoding

    def setObjective(self, opt: Option) -> None:
        self.encoding.setObjectiveOption(opt)
        self.objectiveOption = opt

    def getObjective(self) -> Option:
        return self.objectiveOption

    def getSolver(self) -> Solver:
        return self.solver

    def get(self) -> List[str]:
        if not self.OK:
            return []

        res = self.solver.solve(self.encoding)
        if res:
            path_list = self.encoding.saveModel(self.solver)
            try:
                self.solver.addConstraint(self.encoding.blockPath())
            except ContradictionException:
                self.OK = False
            return path_list
        return []

    def getPetriNet(self) -> PetriNet:
        return self.encoding.getPetriNet()
