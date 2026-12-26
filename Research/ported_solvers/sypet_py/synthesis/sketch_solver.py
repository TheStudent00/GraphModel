"""1-to-1 Python translation of `edu/utexas/sypet/synthesis/SketchSolver.java` (commit 82cbf47)."""

from __future__ import annotations

from typing import List, Optional

from .model.variable import Variable
from .sat4j.pb_backend import ContradictionException, TimeoutException, Z3PBSolver


class SketchSolver:
    """Exact port of `edu.utexas.sypet.synthesis.SketchSolver` backed by `Z3PBSolver`."""

    def __init__(
        self,
        matrix: List[List[Optional[Variable]]],
        v_list: List[Variable],
        var_num: int,
        row_num: int,
        col_num: int,
        allow_unused_params: bool = False,
        is_arg_col: Optional[List[bool]] = None,
    ) -> None:
        self.variable_matrix: List[List[Optional[Variable]]] = matrix
        self.n_vars: int = int(var_num)
        self.rows: int = int(row_num)
        self.columns: int = int(col_num)
        self.variable_list: List[Variable] = list(v_list)
        self.allow_unused_params: bool = bool(allow_unused_params)
        self.is_arg_col: List[bool] = (
            list(is_arg_col) if is_arg_col is not None else [False] * int(col_num)
        )
        self.solver: Optional[Z3PBSolver] = None

    def createSketch(self) -> bool:
        self.solver = Z3PBSolver()
        self.solver.newVar(self.n_vars)

        # Quick hack matching SketchSolver.java lines 68-77 to ensure all vars registered
        for i in range(1, self.n_vars + 1):
            try:
                self.solver.addAtMost([i], 1)
            except ContradictionException:
                return False

        # Row constraints: each hole receives exactly one variable assignment
        for i in range(self.rows):
            constraint: List[int] = []
            for j in range(self.columns):
                v = self.variable_matrix[i][j]
                if v is not None:
                    constraint.append(v.getSolverId())
            try:
                self.solver.addExactly(constraint, 1)
            except ContradictionException:
                return False

        # Column constraints: intermediate DefVars must be used; input params optional when allow_unused_params=True
        for j in range(self.columns):
            if self.allow_unused_params and j < len(self.is_arg_col) and self.is_arg_col[j]:
                continue
            constraint = []
            primitive = False
            for i in range(self.rows):
                v = self.variable_matrix[i][j]
                if v is not None:
                    if v.isPrimitive():
                        primitive = True
                    constraint.append(v.getSolverId())
            try:
                if primitive and not self.allow_unused_params:
                    self.solver.addExactly(constraint, 1)
                else:
                    self.solver.addAtLeast(constraint, 1)
            except ContradictionException:
                return False

        return True

    def fillSketch(self) -> bool:
        assert self.solver is not None
        try:
            return self.solver.isSatisfiable()
        except TimeoutException:
            return False

    def blockLastSketch(self) -> bool:
        assert self.solver is not None
        m = self.solver.model()
        assert len(m) > 0
        clause = [-lit for lit in m]
        try:
            self.solver.addClause(clause)
        except ContradictionException:
            return False
        return True

    def getModel(self) -> List[Variable]:
        assert self.solver is not None
        m = self.solver.model()
        assert len(m) > 0
        assert len(m) == self.n_vars
        variable_model: List[Variable] = []
        for i, lit in enumerate(m):
            if lit > 0:
                variable_model.append(self.variable_list[i])
        return variable_model
