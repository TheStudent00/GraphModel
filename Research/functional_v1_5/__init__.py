"""Functional v1.5: RCG-backed LLM Hypothesis-Refutation + Coordinated 4-Solver Mechanical Cycle."""

from __future__ import annotations

from .hypothesis_engine import (
    LLMHypothesisEngine,
    build_docstring_preserving_reframe,
    restore_reframed_code,
    run_evidence_sensitivity_probe,
)
from .rcg_board_bridge import RCGBoardBridge, extract_one_hop_file_imports
from .v1_5_orchestrator import FunctionalV15Orchestrator

__all__ = [
    "FunctionalV15Orchestrator",
    "LLMHypothesisEngine",
    "RCGBoardBridge",
    "build_docstring_preserving_reframe",
    "extract_one_hop_file_imports",
    "restore_reframed_code",
    "run_evidence_sensitivity_probe",
]
