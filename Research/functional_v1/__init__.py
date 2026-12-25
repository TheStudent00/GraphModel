"""Non-displacing Functional v1 RCG + Two-Tier Latent Vault + Z3 Solver package."""

from .epistemic_rcg_adapter import (
    EpistemicRCGAdapter,
    TriCoupledState,
    continuum_derivative,
    rung_band_from_u,
    stepping_certainty_continuum,
    tri_coupled_certainty,
)
from .latent_vault import DeepStackEntry, TwoTierLatentVault, WarmHeader
from .solver_bridge import SolverCoNodeBridge
from .v1_orchestrator import FunctionalV1Orchestrator, run_colab_smoke_probe

__all__ = [
    "DeepStackEntry",
    "EpistemicRCGAdapter",
    "FunctionalV1Orchestrator",
    "SolverCoNodeBridge",
    "TriCoupledState",
    "TwoTierLatentVault",
    "WarmHeader",
    "continuum_derivative",
    "run_colab_smoke_probe",
    "rung_band_from_u",
    "stepping_certainty_continuum",
    "tri_coupled_certainty",
]
