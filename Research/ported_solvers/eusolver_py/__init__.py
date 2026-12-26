"""Literal upstream EUSolver (commit 30b43db) ported to Python 3.12+ & Z3 5.1.0 with Python-target adapter."""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from . import eusolver as libeusolver  # noqa: E402
from .python_target_adapter import (  # noqa: E402
    PythonCallableFunction,
    PythonCallableSpec,
    PythonCoverageRecorder,
    PythonPBESpec,
    PythonPBEVerifier,
    PythonSynthesisResult,
    PythonZ3SymbolicSpec,
    PythonZ3SymbolicVerifier,
    build_automatic_python_grammar,
    build_python_callable_spec,
    eus_expr_to_python_expr,
    eus_expr_to_python_function,
    harvest_callables_from_namespace,
    infer_eus_type,
    solve_python_task,
    synthesize_python_pbe,
    synthesize_python_z3_cegis,
)

__all__ = [
    "libeusolver",
    "PythonCallableFunction",
    "PythonCallableSpec",
    "PythonCoverageRecorder",
    "PythonPBESpec",
    "PythonPBEVerifier",
    "PythonSynthesisResult",
    "PythonZ3SymbolicSpec",
    "PythonZ3SymbolicVerifier",
    "build_automatic_python_grammar",
    "build_python_callable_spec",
    "eus_expr_to_python_expr",
    "eus_expr_to_python_function",
    "harvest_callables_from_namespace",
    "infer_eus_type",
    "solve_python_task",
    "synthesize_python_pbe",
    "synthesize_python_z3_cegis",
]
