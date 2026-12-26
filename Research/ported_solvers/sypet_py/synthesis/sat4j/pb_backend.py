"""Exact Python SAT4J `IPBSolver` backend adapter backed by Z3 5.1.0.

Implements the exact Pseudo-Boolean & SAT4J interface used by upstream SyPet's
`edu.utexas.sypet.synthesis.sat4j.Solver` and `edu.utexas.sypet.synthesis.SketchSolver`:
  - 1-indexed Boolean variables (`newVar(n)`, `nVars()`, `nConstraints()`)
  - Pseudo-Boolean linear constraints over 0/1 booleans:
      `addExactly(lits, coeffs, rhs)`  (sum(c_i * x_i) == rhs)
      `addAtLeast(lits, coeffs, rhs)`  (sum(c_i * x_i) >= rhs)
      `addAtMost(lits, coeffs, rhs)`   (sum(c_i * x_i) <= rhs)
  - Cardinality shortcuts: `addExactly(lits, k)`, `addAtLeast(lits, k)`, `addAtMost(lits, k)`
  - CNF clauses: `addClause(lits)` (where negative int `-v` means `Not(x_v)`)
  - Incremental solving with assumptions: `isSatisfiable(assumptions)`
  - Model extraction: `model()` (1-indexed signed ints like SAT4J) and `model_bool(var_1idx)`
  - Assumption unsat-core extraction: `unsatExplanation()` (signed assumption ints in core!)
  - `setTimeout(seconds)`
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import z3


class ContradictionException(Exception):
    """Mirror of `org.sat4j.specs.ContradictionException`."""


class TimeoutException(Exception):
    """Mirror of `org.sat4j.specs.TimeoutException`."""


class Z3PBSolver:
    """Drop-in Python mirror of SAT4J's `IPBSolver` (`OptToPBSATAdapter(PseudoOptDecorator(...))`)."""

    def __init__(self) -> None:
        self._solver = z3.Solver()
        self._n_vars: int = 0
        self._n_constraints: int = 0
        self._z3_vars: Dict[int, z3.BoolRef] = {}
        self._last_model: List[int] = []
        self._last_model_bools: Dict[int, bool] = {}
        self._last_unsat_explanation: Optional[List[int]] = None
        self._timeout_s: int = 3600

    def setTimeout(self, seconds: int) -> None:
        self._timeout_s = max(1, int(seconds))
        self._solver.set("timeout", self._timeout_s * 1000)

    def newVar(self, howmany: int) -> int:
        target = int(howmany)
        if target > self._n_vars:
            for vid in range(self._n_vars + 1, target + 1):
                self._z3_vars[vid] = z3.Bool(f"x_{vid}")
            self._n_vars = target
        return self._n_vars

    def nVars(self) -> int:
        return self._n_vars

    def nConstraints(self) -> int:
        return self._n_constraints

    def _var(self, vid: int) -> z3.BoolRef:
        v = abs(int(vid))
        if v > self._n_vars:
            self.newVar(v)
        return self._z3_vars[v]

    def _lit_to_z3(self, lit: int) -> z3.BoolRef:
        v = self._var(abs(lit))
        return v if lit > 0 else z3.Not(v)

    @staticmethod
    def _normalize_pb(
        lits: Sequence[int], coeffs: Sequence[int], rhs: int
    ) -> Tuple[List[Tuple[int, int]], int]:
        """Convert arbitrary signed integer coefficients over {0, 1} booleans into
        non-negative coefficients using `(-c) * x == (-c) * (1 - ~x) == -c + c * ~x`.
        Also merges duplicate literals so Z3 PbEq/PbGe/PbLe always receives clean positive weights."""
        combined: Dict[int, int] = {}
        for lit, coeff in zip(lits, coeffs):
            c = int(coeff)
            if c == 0:
                continue
            key = int(lit)
            combined[key] = combined.get(key, 0) + c

        norm_terms: List[Tuple[int, int]] = []
        adj_rhs = int(rhs)
        for lit, c in combined.items():
            if c == 0:
                continue
            if c > 0:
                norm_terms.append((lit, c))
            else:
                # c * x = -|c| * (1 - ~x) = -|c| + |c| * ~x
                # Moving -|c| to RHS adds |c| to RHS.
                pos_c = -c
                norm_terms.append((-lit, pos_c))
                adj_rhs += pos_c
        return norm_terms, adj_rhs

    def _add_pb_expr(self, op: str, lits: Sequence[int], coeffs: Sequence[int], rhs: int) -> int:
        norm_terms, adj_rhs = self._normalize_pb(lits, coeffs, rhs)
        max_sum = sum(w for _, w in norm_terms)

        # Fast-path trivial tautologies / contradictions (matching SAT4J ContradictionException)
        if op == "EQ":
            if adj_rhs < 0 or adj_rhs > max_sum:
                raise ContradictionException(f"Unsatisfiable EQ: rhs={adj_rhs}, max={max_sum}")
            if not norm_terms:
                return self._n_constraints
            if all(w == 1 for _, w in norm_terms) and adj_rhs == 0:
                for lit, _ in norm_terms:
                    self._solver.add(self._lit_to_z3(-lit))
                self._n_constraints += 1
                return self._n_constraints
            if all(w == 1 for _, w in norm_terms) and adj_rhs == len(norm_terms):
                for lit, _ in norm_terms:
                    self._solver.add(self._lit_to_z3(lit))
                self._n_constraints += 1
                return self._n_constraints
            z3_terms = [(self._lit_to_z3(lit), w) for lit, w in norm_terms]
            self._solver.add(z3.PbEq(z3_terms, adj_rhs))
        elif op == "GEQ":
            if adj_rhs <= 0:
                return self._n_constraints  # Tautology
            if adj_rhs > max_sum:
                raise ContradictionException(f"Unsatisfiable GEQ: rhs={adj_rhs}, max={max_sum}")
            if adj_rhs == 1 and all(w == 1 for _, w in norm_terms):
                # Pure SAT clause! Way faster in Z3's CDCL engine than PbGe.
                self._solver.add(z3.Or(*[self._lit_to_z3(lit) for lit, _ in norm_terms]))
            else:
                z3_terms = [(self._lit_to_z3(lit), w) for lit, w in norm_terms]
                self._solver.add(z3.PbGe(z3_terms, adj_rhs))
        elif op == "LEQ":
            if adj_rhs >= max_sum:
                return self._n_constraints  # Tautology
            if adj_rhs < 0:
                raise ContradictionException(f"Unsatisfiable LEQ: rhs={adj_rhs}, max={max_sum}")
            if adj_rhs == 0:
                for lit, _ in norm_terms:
                    self._solver.add(self._lit_to_z3(-lit))
            elif adj_rhs == 1 and all(w == 1 for _, w in norm_terms):
                z3_terms = [(self._lit_to_z3(lit), 1) for lit, _ in norm_terms]
                self._solver.add(z3.PbLe(z3_terms, 1))
            else:
                z3_terms = [(self._lit_to_z3(lit), w) for lit, w in norm_terms]
                self._solver.add(z3.PbLe(z3_terms, adj_rhs))
        else:
            raise ValueError(f"Unknown PB op: {op}")

        self._n_constraints += 1
        return self._n_constraints

    def addExactly(
        self, lits: Sequence[int], coeffs_or_k: Sequence[int] | int, rhs: Optional[int] = None
    ) -> int:
        if rhs is None:
            k = int(coeffs_or_k)  # type: ignore[arg-type]
            return self._add_pb_expr("EQ", lits, [1] * len(lits), k)
        return self._add_pb_expr("EQ", lits, coeffs_or_k, rhs)  # type: ignore[arg-type]

    def addAtLeast(
        self, lits: Sequence[int], coeffs_or_k: Sequence[int] | int, rhs: Optional[int] = None
    ) -> int:
        if rhs is None:
            k = int(coeffs_or_k)  # type: ignore[arg-type]
            return self._add_pb_expr("GEQ", lits, [1] * len(lits), k)
        return self._add_pb_expr("GEQ", lits, coeffs_or_k, rhs)  # type: ignore[arg-type]

    def addAtMost(
        self, lits: Sequence[int], coeffs_or_k: Sequence[int] | int, rhs: Optional[int] = None
    ) -> int:
        if rhs is None:
            k = int(coeffs_or_k)  # type: ignore[arg-type]
            return self._add_pb_expr("LEQ", lits, [1] * len(lits), k)
        return self._add_pb_expr("LEQ", lits, coeffs_or_k, rhs)  # type: ignore[arg-type]

    def addClause(self, lits: Sequence[int]) -> int:
        if not lits:
            raise ContradictionException("Empty clause")
        self._solver.add(z3.Or(*[self._lit_to_z3(int(l)) for l in lits]))
        self._n_constraints += 1
        return self._n_constraints

    def isSatisfiable(self, assumptions: Optional[Sequence[int]] = None) -> bool:
        self._last_unsat_explanation = None
        if assumptions:
            z3_assumps = [self._lit_to_z3(int(a)) for a in assumptions]
            lit_by_expr = {str(e): int(a) for e, a in zip(z3_assumps, assumptions)}
            res = self._solver.check(*z3_assumps)
        else:
            lit_by_expr = {}
            res = self._solver.check()

        if res == z3.unknown:
            reason = self._solver.reason_unknown()
            if "timeout" in str(reason).lower():
                raise TimeoutException(f"Z3 timeout: {reason}")
            return False

        if res == z3.sat:
            m = self._solver.model()
            model_list: List[int] = []
            model_bools: Dict[int, bool] = {}
            for vid in range(1, self._n_vars + 1):
                val = m.eval(self._z3_vars[vid], model_completion=True)
                is_true = bool(z3.is_true(val))
                model_bools[vid] = is_true
                model_list.append(vid if is_true else -vid)
            self._last_model = model_list
            self._last_model_bools = model_bools
            return True

        # UNSAT
        if assumptions:
            core = self._solver.unsat_core()
            self._last_unsat_explanation = [
                lit_by_expr[str(c)] for c in core if str(c) in lit_by_expr
            ]
        else:
            self._last_unsat_explanation = None
        return False

    def model(self) -> List[int]:
        return list(self._last_model)

    def model_bool(self, var_1idx: int) -> bool:
        return bool(self._last_model_bools.get(int(var_1idx), False))

    def unsatExplanation(self) -> Optional[List[int]]:
        return self._last_unsat_explanation
