"""Shared Blackboard & Cyclic Sequential Coordinator for Literal Ported Mechanical Solvers.

Connects all four operational zero-LLM mechanical solvers (SyPet, Hoogle+/TyGar,
Mechanical Frame Solver, EUSolver) over one solver-neutral SharedSolverBoard so
partial expressions, ruled-out negative constraints, predicates, and live callable
profiles persist across sequential solver steps and across cycles.
"""

from .board import (
    CallableProfileRecord,
    HandoffEvent,
    NegativeConstraintRecord,
    PartialTermRecord,
    PredicateRecord,
    SharedSolverBoard,
    TreeTrimmingRecord,
    extract_inline_expr_from_code,
)

__all__ = [
    "CallableProfileRecord",
    "HandoffEvent",
    "NegativeConstraintRecord",
    "PartialTermRecord",
    "PredicateRecord",
    "SharedSolverBoard",
    "TreeTrimmingRecord",
    "extract_inline_expr_from_code",
]
