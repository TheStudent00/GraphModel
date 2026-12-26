"""1-to-1 Python translation of `edu/utexas/sypet/synthesis/sat4j/Solver.java` (371 lines, commit 82cbf47).

Uses `Z3PBSolver` as the drop-in `IPBSolver` backend while preserving the exact upstream
iterative PB optimization loop (`MAX_ITERATIONS`), `assumption_var` blocking, `voidBlocker`
unsat-core relaxation (`k = 0 -> 1 -> 2`), and `getOptimum`.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from .constraint import Constraint, ConstraintType
from .function_var import FunctionVar
from .pb_backend import ContradictionException, TimeoutException, Z3PBSolver
from .petrinet_encoding import PetrinetEncoding

LOG = logging.getLogger(__name__)


class Solver:
    """Exact port of `edu.utexas.sypet.synthesis.sat4j.Solver`."""

    MAX_ITERATIONS: int = 5

    def __init__(self) -> None:
        self.solver: Z3PBSolver = Z3PBSolver()
        self.model: List[bool] = []
        self.assumptions: List[int] = []
        self.objective_function: Optional[Constraint] = None
        self.objective_blocking: Optional[int] = None
        self.assumption_var: int = 0

    def getModel(self) -> List[bool]:
        return self.model

    def update(self, c: Constraint) -> None:
        self.addConstraint(c)

    def getMaxIterations(self) -> int:
        return self.MAX_ITERATIONS

    def setTimeout(self, time_s: int) -> None:
        self.solver.setTimeout(time_s)

    def setMaxIterations(self, itn: int) -> None:
        self.MAX_ITERATIONS = int(itn)

    def build(self, encoding: PetrinetEncoding) -> None:
        self.solver = Z3PBSolver()
        self.solver.setTimeout(3600)
        self.solver.newVar(encoding.nVars())

        for c in encoding.getConstraints():
            self.addConstraint(c)

        self.objective_function = encoding.getObjectiveFunctions()

    def solve(self, encoding: Optional[PetrinetEncoding] = None) -> bool:
        if encoding is None:
            try:
                if self.solver.isSatisfiable():
                    m_len = len(self.solver.model())
                    self.model = [self.solver.model_bool(i + 1) for i in range(m_len)]
                    return True
                return False
            except TimeoutException:
                return False

        itn = 0
        self.model.clear()

        if self.assumption_var != 0:
            try:
                self.solver.addClause([self.assumption_var])
            except ContradictionException:
                pass
            self.assumption_var = 0

        try:
            while itn < self.MAX_ITERATIONS:
                self.solver.setTimeout(3600)
                if self.assumption_var == 0:
                    if encoding.getVoidBlocker() != 0:
                        res = self.solver.isSatisfiable([-encoding.getVoidBlocker()])
                    else:
                        res = self.solver.isSatisfiable()
                else:
                    if encoding.getVoidBlocker() != 0:
                        res = self.solver.isSatisfiable(
                            [-self.assumption_var, -encoding.getVoidBlocker()]
                        )
                    else:
                        res = self.solver.isSatisfiable([-self.assumption_var])

                if res:
                    m_len = len(self.solver.model())
                    self.model = [self.solver.model_bool(i + 1) for i in range(m_len)]

                    if self.objective_function is not None and self.objective_function.getSize() > 0:
                        k = self.getOptimum(self.objective_function)
                        if self.assumption_var != 0:
                            try:
                                self.solver.addClause([self.assumption_var])
                            except ContradictionException:
                                pass

                        total_pos = sum(
                            l for l in self.objective_function.getCoefficients() if l > 0
                        )
                        obj = list(self.objective_function.getLiterals())
                        coeff = list(self.objective_function.getCoefficients())

                        c = Constraint(obj, coeff, ConstraintType.LEQ, k - 1)
                        self.assumption_var = self.solver.nVars() + 1
                        self.solver.newVar(self.solver.nVars() + 1)
                        c.addLiteral(FunctionVar(self.assumption_var - 1, -1, None), -total_pos + k - 1)
                        try:
                            self.objective_blocking = self.addConstraint(c)
                        except ContradictionException:
                            return True
                    else:
                        break
                else:
                    blocker_fault = False
                    expl = self.solver.unsatExplanation()
                    if expl is None:
                        return bool(self.model)
                    for lit in expl:
                        if lit == -encoding.getVoidBlocker():
                            blocker_fault = True
                            break

                    if blocker_fault:
                        try:
                            self.solver.addClause([encoding.getVoidBlocker()])
                        except ContradictionException:
                            pass

                        if encoding.getVoidLimit() < 2:
                            c = encoding.createVoidConstraint(encoding.getVoidLimit() + 1)
                            self.solver.newVar(max(self.solver.nVars() + 1, encoding.nVars()))
                            try:
                                self.addConstraint(c)
                            except ContradictionException:
                                pass
                        else:
                            encoding.setVoidBlocker(0)
                    else:
                        return bool(self.model)
                itn += 1
        except TimeoutException:
            LOG.warning("Timeout in the SAT solver.")
            return False

        return bool(self.model)

    def addConstraint(self, c: Constraint) -> Optional[int]:
        size = c.getSize()
        constraint: List[int] = []
        coefficients: List[int] = []
        for j in range(size):
            v = c.getLiterals()[j]
            assert v is not None
            vid = v.getSolverId() + 1
            if vid > self.solver.nVars():
                self.solver.newVar(vid)
            constraint.append(vid)
            coefficients.append(c.getCoefficients()[j])

        if c.getType() == ConstraintType.EQ:
            return self.solver.addExactly(constraint, coefficients, c.getRhs())
        if c.getType() == ConstraintType.GEQ:
            return self.solver.addAtLeast(constraint, coefficients, c.getRhs())
        if c.getType() == ConstraintType.LEQ:
            return self.solver.addAtMost(constraint, coefficients, c.getRhs())
        raise AssertionError(f"Unknown constraint type {c.getType()}")

    def getOptimum(self, c: Constraint) -> int:
        assert len(self.solver.model()) > 0
        value = 0
        for var, coeff in zip(c.getLiterals(), c.getCoefficients()):
            sat_var = var.getSolverId()
            if sat_var < len(self.model) and self.model[sat_var]:
                value += coeff
        return value
