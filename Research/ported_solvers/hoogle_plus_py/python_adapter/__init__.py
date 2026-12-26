"""Python target-side reflection, emitter, and PseudoCoup-audited coverage adapter for Hoogle+ / TYGAR."""

from .coverage_gate import PythonCoverageRecorder
from .python_emitter import compile_program_to_callable, emit_python_expr, emit_python_function
from .python_env import (
    PythonSynthesisProblem,
    build_python_goal,
    dt,
    fn_type,
    python_annotation_to_rtype,
    python_value_to_rtype,
    quantify_free_vars,
    register_python_callable,
    synthesize_python_api,
    tv,
)

__all__ = [
    "PythonCoverageRecorder",
    "PythonSynthesisProblem",
    "build_python_goal",
    "compile_program_to_callable",
    "dt",
    "emit_python_expr",
    "emit_python_function",
    "fn_type",
    "python_annotation_to_rtype",
    "python_value_to_rtype",
    "quantify_free_vars",
    "register_python_callable",
    "synthesize_python_api",
    "tv",
]
