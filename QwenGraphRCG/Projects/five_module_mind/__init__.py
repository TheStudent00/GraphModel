"""Standardized 5-Module Mind + Paradigm 1B Section Pyramid package."""

from .five_module_mind import (
    Core,
    FiveModuleMind,
    Message,
    MockDeterministicBackend,
    Module,
    Pyramid,
    PyramidResult,
    QwenBackend,
    Trinity,
    run_chunker_verification_hook,
    slice_sections,
)

__all__ = [
    "Core",
    "FiveModuleMind",
    "Message",
    "MockDeterministicBackend",
    "Module",
    "Pyramid",
    "PyramidResult",
    "QwenBackend",
    "Trinity",
    "run_chunker_verification_hook",
    "slice_sections",
]
