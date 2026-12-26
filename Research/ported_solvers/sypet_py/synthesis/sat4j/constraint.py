"""1-to-1 Python translation of `edu/utexas/sypet/synthesis/sat4j/Constraint.java` (commit 82cbf47)."""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from .variable import Variable


class ConstraintType(Enum):
    LEQ = "LEQ"
    GEQ = "GEQ"
    EQ = "EQ"


class EncodingType(Enum):
    INIT = "INIT"
    GOAL = "GOAL"
    ONE_TRANSACTION = "ONE_TRANSACTION"
    FIRE_TRANSACTION = "FIRE_TRANSACTION"
    FRAME_AXIOMS = "FRAME_AXIOMS"


class Constraint:
    """Exact port of `edu.utexas.sypet.synthesis.sat4j.Constraint`."""

    ConstraintType = ConstraintType
    EncodingType = EncodingType

    def __init__(
        self,
        literals: Optional[List[Variable]] = None,
        coefficients: Optional[List[int]] = None,
        type_: ConstraintType = ConstraintType.GEQ,
        rhs: int = 0,
        enctype: Optional[EncodingType] = None,
    ) -> None:
        self.literals: List[Variable] = [] if literals is None else list(literals)
        for v in self.literals:
            assert v is not None
        if coefficients is None:
            self.coefficients: List[int] = [1] * len(self.literals)
        else:
            self.coefficients = [int(c) for c in coefficients]
        self.type: ConstraintType = type_
        self.rhs: int = int(rhs)
        self.enctype: Optional[EncodingType] = enctype

    def addLiteral(self, v: Variable, coeff: int) -> None:
        assert v is not None
        self.literals.append(v)
        self.coefficients.append(int(coeff))

    def getLiterals(self) -> List[Variable]:
        return self.literals

    def getCoefficients(self) -> List[int]:
        return self.coefficients

    def getType(self) -> ConstraintType:
        return self.type

    def getRhs(self) -> int:
        return self.rhs

    def setRhs(self, rhs: int) -> None:
        self.rhs = int(rhs)

    def setType(self, type_: ConstraintType) -> None:
        self.type = type_

    def getSize(self) -> int:
        return len(self.literals)

    def getEncodingType(self) -> Optional[EncodingType]:
        return self.enctype

    def print(self) -> None:
        assert len(self.literals) == len(self.coefficients)
        parts = [
            f"{c} x{v.getSolverId() + 1} [{v}]" for v, c in zip(self.literals, self.coefficients)
        ]
        sym = {ConstraintType.EQ: "=", ConstraintType.GEQ: ">=", ConstraintType.LEQ: "<="}[self.type]
        print(" ".join(parts), sym, self.rhs)
