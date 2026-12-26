"""Python target-side reflection, emitter, and PseudoCoup-audited coverage adapter for Hoogle+ / TYGAR."""

from .coverage_gate import PythonCoverageRecorder
from .python_emitter import compile_program_to_callable, emit_python_expr, emit_python_function
from .python_env import (
    CallableOverload,
    PythonSynthesisProblem,
    build_python_goal,
    dt,
    expand_callable_overloads,
    fn_type,
    python_annotation_to_rtype,
    python_annotation_to_rtypes,
    python_value_to_rtype,
    quantify_free_vars,
    register_python_callable,
    synthesize_python_api,
    tv,
)
from .standalone import decode_dataset_val, solve_python_task

__all__ = [
    "CallableOverload",
    "PythonCoverageRecorder",
    "PythonSynthesisProblem",
    "build_python_goal",
    "compile_program_to_callable",
    "decode_dataset_val",
    "dt",
    "emit_python_expr",
    "emit_python_function",
    "expand_callable_overloads",
    "fn_type",
    "python_annotation_to_rtype",
    "python_annotation_to_rtypes",
    "python_value_to_rtype",
    "quantify_free_vars",
    "register_python_callable",
    "solve_python_task",
    "synthesize_python_api",
    "tv",
]
