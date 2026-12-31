"""Deterministic 7-Axis Mechanical Input-Certainty Computation & Statement Framing.

Implements the Reflective Call Graph (`RCG`) zero-LLM 7-axis certainty engine:
  1. Direct empirical axis (`PROVEN_OBSERVATION`, `SOLVER_REFUTED`, `TESTED_PARTIAL`,
     `UNVERIFIED_HYPOTHESIS`)
  2. Directional circuit-association axis (`1-HOP_VERIFIED_PREMISE`, `2-HOP_ANCHORED`,
     `FALSIFIED_UPSTREAM`, `ISOLATED_UNANCHORED`)
  3. External axiom axis (`LOCKED_SPEC_AXIOM`, `PROVABLE_SOLVER_SOLUTION`,
     `VERIFIED_STDLIB_FACT`, `NONE`)
  4. Scope applicability axis (`LOCAL_CONTRACT_OVERRIDDEN`, `VERIFIED_LOCAL_SCOPE`,
     `COMPATIBLE_NEIGHBOR_SCOPE`, `GENERAL_UNSCOPED`)
  5. Coverage completeness axis (`EXHAUSTIVE_PROVEN`, `EXACT_WITNESS_BOUNDARY`,
     `VERSION_SPACE_COLLAPSED`, `MODERATE_BOUNDARY_PROBED`, `CONSISTENT_SPARSE`,
     `UNTESTED_ZERO_COVERAGE`)
  6. Polarity axis (`HARD_VETO_ONLY`, `FALSIFYING_COUNTEREXAMPLE_VETO`,
     `CONSTRUCTIVE_PRESCRIPTION`, `ADVISORY_HYPOTHESIS`)
  7. Temporal freshness axis (`FRESH_CURRENT_EPOCH`, `PRIOR_COMMIT_UNMUTATED`,
     `STALE_UPSTREAM_CONTRACT_CHANGED`)

Strict PlanPlan lexical purity: uses ONLY `super_node`, `node`, `sub_node`, `co-node`.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Set, Tuple

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
_PGM_DIR = Path(os.path.dirname(str(_THIS_DIR)))
_RESEARCH_DIR = Path(os.path.dirname(str(_PGM_DIR)))
_REPO_ROOT = Path(os.path.dirname(str(_RESEARCH_DIR)))
_DEFAULT_DEPS = Path(
    os.environ.get("GRAPHMODEL_DEPS_DIR", "").strip()
    or str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs")
)
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_PGM_DIR), str(_THIS_DIR), str(_DEFAULT_DEPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rcg_epistemic_engine as rcg_ee  # noqa: E402
from Research.functional_v1.epistemic_rcg_adapter import (  # noqa: E402
    TriCoupledState,
    continuum_derivative,
    rung_band_from_u,
    stepping_certainty_continuum,
    tri_coupled_certainty,
)

if TYPE_CHECKING:
    from .active_circuit import ActiveRCGCircuit  # noqa: F401

_CERTAINTY_HEADER_RE = re.compile(
    r"^\[CERTAINTY\s*\|\s*DIRECT=([0-9.]+)\s*\(([^)]+)\)\s*\|\s*"
    r"ASSOC=([0-9.]+)\s*\(([^)]+)\)\s*\|\s*AXIOM=([0-9.]+)\s*\(([^)]+)\)\s*\|\s*"
    r"SCOPE=([0-9.]+)\s*\(([^)]+)\)\s*\|\s*COV=([0-9.]+)\s*\(([^)]+)\)\s*\|\s*"
    r"POLARITY=([+-]?[0-9.]+)\s*\(([^)]+)\)\s*\|\s*FRESH=([0-9.]+)\s*\(([^)]+)\)\s*\|\s*"
    r"GAIN=([0-9.]+)\s*\|\s*ACTION:\s*([^\]]+)\]\s*(?:\n|$)"
)
_LEGACY_CERTAINTY_HEADER_RE = re.compile(
    r"^\[CERTAINTY\s*\|\s*DIRECT=([0-9.]+)\s*\(([^)]+)\)\s*\|\s*"
    r"ASSOC=([0-9.]+)\s*\(([^)]+)\)\s*\|\s*AXIOM=([0-9.]+)\s*\(([^)]+)\)\s*\|\s*"
    r"GAIN=([0-9.]+)\s*\|\s*ACTION:\s*([^\]]+)\]\s*(?:\n|$)"
)
_PLAIN_ENGLISH_RELIABILITY_LABELS: Tuple[str, ...] = (
    "Note (overridden by local rule — do not apply here)",
    "Stale note (upstream rule changed — verify before using)",
    "Verified failure (fix this bug — do not copy error output)",
    "Verified test result",
    "Verified constraint (avoid broken approach)",
    "Verified specification rule",
    "Partially verified result",
    "Contract from related helper",
    "Unverified note (rough hint only)",
)
_PLAIN_ENGLISH_HEADER_RE = re.compile(
    r"^\[(?:" + "|".join(re.escape(lbl) for lbl in _PLAIN_ENGLISH_RELIABILITY_LABELS) + r")\]\s*(?:\n|$)"
)
_STRUCTURAL_EDGES: Tuple[str, ...] = (
    "sub_node_of",
    "co_node_of",
    "verifies",
    "calls",
    "depends_on",
    "data_for",
)
_IDENT_RE = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]{2,}\b")
_STOP_IDENTS = {
    "def", "return", "none", "true", "false", "bool", "int", "str", "list", "dict",
    "float", "tuple", "node", "spec", "this", "that", "with", "from", "import", "must",
}


@dataclass
class MultiAxisInputCertainty:
    """Seven-axis mechanical certainty profile for a single Reflective Call Graph evidence item."""

    source_kind: str
    source_node_id: str
    direct_u: float
    direct_tier: str
    assoc_u: float
    assoc_tier: str
    axiom_u: float
    axiom_tier: str
    composite_u: float
    certainty_f: float
    attention_gain: float
    rung_band: int
    action_directive: str
    scope_u: float = 1.0
    scope_tier: str = "VERIFIED_LOCAL_SCOPE"
    coverage_u: float = 1.0
    coverage_tier: str = "EXACT_WITNESS_BOUNDARY"
    polarity_val: float = 1.0
    polarity_tier: str = "CONSTRUCTIVE_PRESCRIPTION"
    freshness_u: float = 1.0
    freshness_tier: str = "FRESH_CURRENT_EPOCH"


def compute_stepping_sine_continuum(u: float, alpha: float = 0.65, num_rungs: int = 4) -> float:
    """Project raw composite certainty u in [0, 1] through the strictly monotonic stepping-sine continuum."""
    uc = max(0.0, min(1.0, float(u)))
    n = max(1, int(num_rungs))
    a = max(0.0, min(0.99, float(alpha)))
    val = uc - (a / (2.0 * math.pi * n)) * math.sin(2.0 * math.pi * n * uc)
    return max(0.0, min(1.0, val))


def certainty_to_attention_gain(
    certainty_f: float,
    *,
    direct_u: float = 0.5,
    direct_tier: str = "TESTED_PARTIAL",
    axiom_u: float = 0.0,
    scope_tier: str = "VERIFIED_LOCAL_SCOPE",
    coverage_tier: str = "EXACT_WITNESS_BOUNDARY",
    polarity_tier: str = "CONSTRUCTIVE_PRESCRIPTION",
    freshness_tier: str = "FRESH_CURRENT_EPOCH",
    source_kind: str = "unverified_context",
    falsified: bool = False,
    refuted_prior: bool = False,
    verified_rung0: bool = False,
    pool_size: int = 0,
    total_checks: int = 0,
) -> Dict[str, float]:
    """Project continuum certainty and axis flags into calibrated 4D attention_gain_v1 weights."""
    f_u = max(0.0, min(1.0, float(certainty_f)))
    gain = 0.25 + 1.75 * f_u

    if float(direct_u) >= 0.98 or float(axiom_u) >= 0.98:
        gain = max(1.95, gain)
    elif direct_tier == "UNVERIFIED_HYPOTHESIS" and float(axiom_u) == 0.0:
        gain = min(0.48, gain)

    kind = str(source_kind or "unverified_context").strip()
    n_pool = max(0, int(pool_size or 0))
    n_checks = max(0, int(total_checks or 0))

    if scope_tier == "LOCAL_CONTRACT_OVERRIDDEN":
        gain = min(gain, 0.32)
    elif freshness_tier == "STALE_UPSTREAM_CONTRACT_CHANGED":
        gain = min(gain, 0.55)
    elif coverage_tier == "VERSION_SPACE_COLLAPSED" and kind in ("callable_profile", "partial_sub_node"):
        gain = max(1.95, min(2.25, gain + 0.25))
    elif (
        coverage_tier == "CONSISTENT_SPARSE"
        and not verified_rung0
        and n_pool == 0
        and 0 < n_checks <= 6
    ):
        gain = min(gain, 1.45)

    if (
        polarity_tier == "CONSTRUCTIVE_PRESCRIPTION"
        and float(axiom_u) >= 0.98
        and scope_tier == "VERIFIED_LOCAL_SCOPE"
        and coverage_tier in ("EXHAUSTIVE_PROVEN", "VERSION_SPACE_COLLAPSED")
    ):
        gain = max(2.45, gain)

    gain = max(1e-4, min(1e4, float(gain)))
    log_gain = math.log(gain)

    if falsified or refuted_prior:
        gain = min(gain, 1.0)
        log_gain = min(0.0, math.log(max(1e-4, gain)))

    return {"gain": round(gain, 4), "log_gain": round(log_gain, 6)}


def strip_certainty_header(text: str) -> str:
    """Remove any leading mechanical `[CERTAINTY | ...]` or plain-English reliability framing header cleanly."""
    cleaned = str(text or "")
    while True:
        match = (
            _CERTAINTY_HEADER_RE.match(cleaned)
            or _LEGACY_CERTAINTY_HEADER_RE.match(cleaned)
            or _PLAIN_ENGLISH_HEADER_RE.match(cleaned)
        )
        if not match:
            break
        cleaned = cleaned[match.end() :]
    return cleaned.strip()


def compute_direct_empirical_axis(
    source_kind: str,
    *,
    passed_checks: int = 0,
    total_checks: int = 0,
    verified_rung0: bool = False,
    solver_refuted: bool = False,
    stage_reached: str = "",
) -> Tuple[float, str]:
    """Score Axis 1 (Direct Empirical Certainty) from deterministic check outcomes."""
    kind = str(source_kind or "unverified_context").strip()
    passed = max(0, int(passed_checks))
    total = max(0, int(total_checks))
    stage = str(stage_reached or "").strip()

    if kind == "falsified_candidate":
        if solver_refuted:
            return (0.0, "SOLVER_REFUTED")
        return (0.28, "UNVERIFIED_HYPOTHESIS")

    if stage == "structural_only":
        if kind == "callable_profile" or total > 0:
            beta_u = (passed + 1.0) / (total + 2.0)
            return (round(max(0.0, min(0.60, beta_u)), 4), "TESTED_PARTIAL")
        if kind in ("partial_sub_node", "conode_contract"):
            val = 0.60 if kind == "partial_sub_node" else 0.55
            return (val, "TESTED_PARTIAL")
        if kind == "m3a_diagnosis":
            return (0.30, "UNVERIFIED_HYPOTHESIS")
        return (0.28, "UNVERIFIED_HYPOTHESIS")

    if kind in ("lab_counterexample", "failure_witness") or verified_rung0:
        return (1.00, "PROVEN_OBSERVATION")
    if kind in ("solver_refutation", "trimmed_tree_refutation") or solver_refuted:
        return (1.00, "SOLVER_REFUTED")
    if kind == "solver_proven_solution":
        return (1.00, "PROVEN_OBSERVATION")
    if kind == "callable_profile":
        if total > 0 and passed == total:
            return (0.96, "PROVEN_OBSERVATION")
        beta_u = (passed + 1.0) / (total + 2.0)
        return (round(max(0.45, min(0.92, beta_u)), 4), "TESTED_PARTIAL")
    if kind == "negative_constraint":
        return (0.92, "SOLVER_REFUTED")
    if total > 0:
        beta_u = (passed + 1.0) / (total + 2.0)
        return (round(max(0.0, min(1.0, beta_u)), 4), "TESTED_PARTIAL")
    if kind == "m3a_diagnosis":
        return (0.30, "UNVERIFIED_HYPOTHESIS")
    if kind in ("spec_axiom", "stdlib_fact"):
        return (0.95, "PROVEN_OBSERVATION")
    if kind == "partial_sub_node":
        return (0.60, "TESTED_PARTIAL")
    if kind == "conode_contract":
        return (0.55, "TESTED_PARTIAL")
    return (0.28, "UNVERIFIED_HYPOTHESIS")


def compute_directional_association_axis(
    circuit: Optional[ActiveRCGCircuit],
    focal_node_id: str,
    source_node_id: str = "",
    *,
    hop_decay: float = 0.82,
) -> Tuple[float, str]:
    """Score Axis 2 (Directional Circuit Association) across 1-hop and 2-hop neighbors."""
    anchor_id = str(source_node_id or focal_node_id or "").strip()
    if circuit is None or not anchor_id:
        return (0.20, "ISOLATED_UNANCHORED")

    hdr = circuit.headers.get(anchor_id)
    decay = max(0.1, min(0.99, float(hop_decay)))
    adj: Dict[str, Set[str]] = {}
    falsifiers_to_anchor = False

    for edge in circuit.edges:
        if isinstance(edge, dict):
            e_type = str(edge.get("edge_type", "") or "")
            e_src = str(edge.get("src_id", "") or "")
            e_dst = str(edge.get("dst_id", "") or "")
        else:
            e_type = str(getattr(edge, "edge_type", "") or "")
            e_src = str(getattr(edge, "src_id", "") or "")
            e_dst = str(getattr(edge, "dst_id", "") or "")
        if e_type == "falsifies" and e_dst == anchor_id:
            falsifiers_to_anchor = True
        if e_type in _STRUCTURAL_EDGES or e_type == "falsifies":
            adj.setdefault(e_src, set()).add(e_dst)
            adj.setdefault(e_dst, set()).add(e_src)

    one_hop = {nid for nid in adj.get(anchor_id, set()) if nid != anchor_id}
    if not anchor_id.startswith("neg::"):
        has_falsified_1hop = any(
            (
                circuit.headers.get(nid) is not None
                and (
                    circuit.headers[nid].get("status")
                    if isinstance(circuit.headers[nid], dict)
                    else getattr(circuit.headers[nid], "status", "")
                )
                == "falsified"
            )
            for nid in one_hop
        )
        if falsifiers_to_anchor or has_falsified_1hop:
            base = (
                float(hdr.get("certainty", 0.50))
                if isinstance(hdr, dict)
                else float(getattr(hdr, "certainty", 0.50))
            ) if hdr is not None else 0.50
            return (round(max(0.0, min(1.0, base * 0.35)), 4), "FALSIFIED_UPSTREAM")

    best_1hop = -1.0
    for nid in one_hop:
        if nid.startswith("neg::"):
            continue
        nh = circuit.headers.get(nid)
        if nh is None:
            continue
        if isinstance(nh, dict):
            nh_rung0 = bool(nh.get("is_sacred_rung0", False) or (nh.get("metadata") or {}).get("verified_rung0"))
            nh_status = str(nh.get("status", "") or "")
            nh_cert = float(nh.get("certainty", 0.0) or 0.0)
        else:
            nh_rung0 = bool(getattr(nh, "is_sacred_rung0", False))
            nh_status = str(getattr(nh, "status", "") or "")
            nh_cert = float(getattr(nh, "certainty", 0.0) or 0.0)
        if nh_rung0 or nh_status == "solved" or nh_cert >= 0.88:
            c_val = max(nh_cert, 0.95 if (nh_rung0 or nh_status == "solved") else 0.0)
            best_1hop = max(best_1hop, c_val)
    if best_1hop >= 0.0:
        score = best_1hop * decay
        if best_1hop >= 0.95:
            score = max(0.85, score)
        return (round(min(1.0, score), 4), "1-HOP_VERIFIED_PREMISE")

    two_hop: Set[str] = set()
    for nid in one_hop:
        for nid2 in adj.get(nid, set()):
            if nid2 != anchor_id and nid2 not in one_hop and not nid2.startswith("neg::"):
                two_hop.add(nid2)
    best_2hop = -1.0
    for nid2 in two_hop:
        nh2 = circuit.headers.get(nid2)
        if nh2 is None:
            continue
        if isinstance(nh2, dict):
            nh2_cert = float(nh2.get("certainty", 0.0) or 0.0)
            nh2_status = str(nh2.get("status", "") or "")
        else:
            nh2_cert = float(getattr(nh2, "certainty", 0.0) or 0.0)
            nh2_status = str(getattr(nh2, "status", "") or "")
        if nh2_cert >= 0.85 or nh2_status == "solved":
            c_val = max(nh2_cert, 0.90 if nh2_status == "solved" else 0.0)
            best_2hop = max(best_2hop, c_val)
    if best_2hop >= 0.0:
        return (round(min(1.0, best_2hop * (decay ** 2)), 4), "2-HOP_ANCHORED")

    if hdr is not None:
        hdr_cert = float(hdr.get("certainty", 0.50)) if isinstance(hdr, dict) else float(getattr(hdr, "certainty", 0.50))
        return (round(max(0.0, min(1.0, hdr_cert * 0.45)), 4), "ISOLATED_UNANCHORED")
    return (0.20, "ISOLATED_UNANCHORED")


def compute_external_axiom_axis(
    source_kind: str,
    *,
    is_spec_locked: bool = False,
    is_solver_proven: bool = False,
    is_stdlib_fact: bool = False,
) -> Tuple[float, str]:
    """Score Axis 3 (External Grounded Axioms) from spec, solver, or stdlib guarantees."""
    kind = str(source_kind or "").strip()
    if kind == "spec_axiom" or is_spec_locked:
        return (1.00, "LOCKED_SPEC_AXIOM")
    if kind == "solver_proven_solution" or is_solver_proven:
        return (1.00, "PROVABLE_SOLVER_SOLUTION")
    if kind == "stdlib_fact" or is_stdlib_fact:
        return (0.98, "VERIFIED_STDLIB_FACT")
    return (0.00, "NONE")


def compute_scope_applicability_axis(
    source_kind: str,
    statement_text: str = "",
    *,
    active_contract_text: str = "",
    scope_override_conflict: bool = False,
) -> Tuple[float, str]:
    """Score Axis 4 (Scope Applicability) against explicit local Rung 1 contract overrides."""
    kind = str(source_kind or "").strip()
    stmt_low = str(statement_text or "").lower()
    contract_low = str(active_contract_text or "").lower()

    has_marker_conflict = "[out_of_scope_override]" in stmt_low or "scope_conflict:" in stmt_low
    has_bool_override_conflict = False
    has_strict_override_conflict = False

    if contract_low:
        contract_excludes_bool = any(
            tok in contract_low
            for tok in (
                "distinct from int",
                "exclude_bool",
                "exclude bool",
                "true == 1 -> false",
                "reject bool",
                "bool != int",
                "not isinstance",
            )
        )
        stmt_promotes_bool_as_int = (
            any(
                tok in stmt_low
                for tok in (
                    "isinstance(true, int)",
                    "isinstance(",
                    "true == 1",
                    "allow_bool",
                    "bool is a subclass of int",
                    "bool is int",
                )
            )
            and not any(tok in stmt_low for tok in ("exclude_bool", "reject bool", "distinct from int", "bool != int"))
        )
        if contract_excludes_bool and stmt_promotes_bool_as_int:
            has_bool_override_conflict = True

        contract_requires_strict = any(
            tok in contract_low for tok in ("strict=true", "strict: bool = true", "raise", "strict = true")
        )
        stmt_assumes_lenient = any(
            tok in stmt_low for tok in ("strict=false", "strict: bool = false", "return none", "default none")
        )
        if contract_requires_strict and stmt_assumes_lenient:
            has_strict_override_conflict = True

    if scope_override_conflict or has_marker_conflict or has_bool_override_conflict or has_strict_override_conflict:
        return (0.12, "LOCAL_CONTRACT_OVERRIDDEN")

    if kind in (
        "spec_axiom",
        "lab_counterexample",
        "failure_witness",
        "solver_refutation",
        "trimmed_tree_refutation",
        "solver_proven_solution",
    ):
        return (1.00, "VERIFIED_LOCAL_SCOPE")

    if contract_low:
        c_idents = {tok for tok in _IDENT_RE.findall(contract_low) if tok not in _STOP_IDENTS}
        s_idents = {tok for tok in _IDENT_RE.findall(stmt_low) if tok not in _STOP_IDENTS}
        if c_idents & s_idents:
            return (1.00, "VERIFIED_LOCAL_SCOPE")

    if kind in ("conode_contract", "callable_profile"):
        return (0.88, "COMPATIBLE_NEIGHBOR_SCOPE")

    return (0.65, "GENERAL_UNSCOPED")


def compute_coverage_completeness_axis(
    source_kind: str,
    *,
    passed_checks: int = 0,
    total_checks: int = 0,
    pool_size: int = 0,
    boundary_categories_covered: int = 0,
    is_exhaustive_proof: bool = False,
) -> Tuple[float, str]:
    """Score Axis 5 (Coverage Completeness) to distinguish sparse checks from boundary collapse."""
    kind = str(source_kind or "").strip()
    if is_exhaustive_proof or kind in ("spec_axiom", "solver_proven_solution"):
        return (1.00, "EXHAUSTIVE_PROVEN")
    if kind in ("lab_counterexample", "failure_witness", "solver_refutation", "trimmed_tree_refutation"):
        return (1.00, "EXACT_WITNESS_BOUNDARY")

    passed = max(0, int(passed_checks or 0))
    total = max(0, int(total_checks or 0))
    eff_n = max(total, max(0, int(pool_size or 0)))
    bcov = max(0, int(boundary_categories_covered or 0))

    if (eff_n >= 100 or (eff_n >= 30 and bcov >= 4)) and (passed >= eff_n or total == 0):
        return (0.96, "VERSION_SPACE_COLLAPSED")
    if eff_n >= 15 or bcov >= 3:
        return (0.72, "MODERATE_BOUNDARY_PROBED")
    if eff_n > 0:
        return (0.35, "CONSISTENT_SPARSE")
    return (0.15, "UNTESTED_ZERO_COVERAGE")


def compute_polarity_axis(
    source_kind: str,
    statement_text: str = "",
) -> Tuple[float, str]:
    """Score Axis 6 (Polarity) to separate hard negative vetoes from constructive truths."""
    del statement_text
    kind = str(source_kind or "").strip()
    if kind in ("solver_refutation", "trimmed_tree_refutation", "negative_constraint"):
        return (-1.00, "HARD_VETO_ONLY")
    if kind in ("lab_counterexample", "failure_witness"):
        return (-0.85, "FALSIFYING_COUNTEREXAMPLE_VETO")
    if kind in ("spec_axiom", "solver_proven_solution", "stdlib_fact", "callable_profile", "conode_contract"):
        return (1.00, "CONSTRUCTIVE_PRESCRIPTION")
    return (0.00, "ADVISORY_HYPOTHESIS")


def compute_temporal_freshness_axis(
    *,
    evidence_commit_sha: str = "",
    current_commit_sha: str = "",
    upstream_contract_changed: bool = False,
    circuit: Optional[ActiveRCGCircuit] = None,
    source_node_id: str = "",
) -> Tuple[float, str]:
    """Score Axis 7 (Temporal Freshness) from commit SHA & co-node contract mutation flags."""
    meta_mutated = False
    meta_changed = False
    meta_sha = ""
    if circuit is not None and source_node_id and source_node_id in circuit.headers:
        meta = dict(getattr(circuit.headers[source_node_id], "metadata", {}) or {})
        meta_mutated = bool(meta.get("contract_mutated_since_verify"))
        meta_changed = bool(meta.get("upstream_contract_changed"))
        meta_sha = str(meta.get("verified_commit_sha") or "").strip()

    ev_sha = str(evidence_commit_sha or meta_sha).strip()
    cur_sha = str(current_commit_sha or "").strip()

    if upstream_contract_changed or meta_changed or (ev_sha and cur_sha and ev_sha != cur_sha and meta_mutated):
        return (0.32, "STALE_UPSTREAM_CONTRACT_CHANGED")
    if ev_sha and cur_sha and ev_sha != cur_sha:
        return (0.78, "PRIOR_COMMIT_UNMUTATED")
    return (1.00, "FRESH_CURRENT_EPOCH")


def evaluate_multi_axis_input_certainty(
    source_kind: str,
    *,
    source_node_id: str = "",
    focal_node_id: str = "",
    circuit: Optional[ActiveRCGCircuit] = None,
    passed_checks: int = 0,
    total_checks: int = 0,
    verified_rung0: bool = False,
    solver_refuted: bool = False,
    is_spec_locked: bool = False,
    is_solver_proven: bool = False,
    is_stdlib_fact: bool = False,
    statement_text: str = "",
    active_contract_text: str = "",
    scope_override_conflict: bool = False,
    pool_size: int = 0,
    boundary_categories_covered: int = 0,
    is_exhaustive_proof: bool = False,
    evidence_commit_sha: str = "",
    current_commit_sha: str = "",
    upstream_contract_changed: bool = False,
) -> MultiAxisInputCertainty:
    """Combine all 7 mechanical axes into a coupled `MultiAxisInputCertainty` record."""
    direct_u, direct_tier = compute_direct_empirical_axis(
        source_kind,
        passed_checks=passed_checks,
        total_checks=total_checks,
        verified_rung0=verified_rung0,
        solver_refuted=solver_refuted,
    )
    assoc_u, assoc_tier = compute_directional_association_axis(
        circuit,
        focal_node_id=focal_node_id,
        source_node_id=source_node_id,
    )
    axiom_u, axiom_tier = compute_external_axiom_axis(
        source_kind,
        is_spec_locked=is_spec_locked,
        is_solver_proven=is_solver_proven,
        is_stdlib_fact=is_stdlib_fact,
    )
    scope_u, scope_tier = compute_scope_applicability_axis(
        source_kind,
        statement_text,
        active_contract_text=active_contract_text,
        scope_override_conflict=scope_override_conflict,
    )
    coverage_u, coverage_tier = compute_coverage_completeness_axis(
        source_kind,
        passed_checks=passed_checks,
        total_checks=total_checks,
        pool_size=pool_size,
        boundary_categories_covered=boundary_categories_covered,
        is_exhaustive_proof=is_exhaustive_proof,
    )
    polarity_val, polarity_tier = compute_polarity_axis(source_kind, statement_text)
    freshness_u, freshness_tier = compute_temporal_freshness_axis(
        evidence_commit_sha=evidence_commit_sha,
        current_commit_sha=current_commit_sha,
        upstream_contract_changed=upstream_contract_changed,
        circuit=circuit,
        source_node_id=source_node_id,
    )

    if axiom_u >= 0.98 or direct_u >= 0.98:
        composite_u = max(direct_u, axiom_u)
        directive = "Mandatory ground truth -- must satisfy; overrides lower-certainty hypotheses"
    elif direct_tier == "SOLVER_REFUTED":
        composite_u = max(0.90, direct_u)
        directive = "Proven invalidated refutation -- do not repeat this pattern"
    elif assoc_tier == "1-HOP_VERIFIED_PREMISE" and direct_tier != "UNVERIFIED_HYPOTHESIS":
        composite_u = round(0.55 * direct_u + 0.45 * assoc_u, 4)
        directive = "Verified neighbor contract -- align types and behavior"
    elif direct_tier == "UNVERIFIED_HYPOTHESIS":
        composite_u = round(min(0.38, 0.70 * direct_u + 0.30 * assoc_u), 4)
        directive = "Advisory hypothesis -- override immediately if it conflicts with higher-certainty facts"
    else:
        composite_u = round(0.60 * direct_u + 0.30 * assoc_u + 0.10 * axiom_u, 4)
        directive = "Partial empirical evidence -- weigh proportionally"

    composite_u = max(0.0, min(1.0, float(composite_u)))
    base_f = compute_stepping_sine_continuum(composite_u)
    gain_packet = certainty_to_attention_gain(
        base_f,
        direct_u=direct_u,
        direct_tier=direct_tier,
        axiom_u=axiom_u,
        scope_tier=scope_tier,
        coverage_tier=coverage_tier,
        polarity_tier=polarity_tier,
        freshness_tier=freshness_tier,
        source_kind=source_kind,
        verified_rung0=verified_rung0,
        pool_size=pool_size,
        total_checks=total_checks if source_kind in ("callable_profile", "partial_sub_node") else 0,
    )
    gain = float(gain_packet["gain"])

    # Orthogonal 4-7 axis composite_u and directive modulations
    if scope_tier == "LOCAL_CONTRACT_OVERRIDDEN":
        composite_u = round(min(composite_u, 0.22), 4)
        directive = "Out-of-scope general rule overridden by local node contract -- do NOT apply"
    elif freshness_tier == "STALE_UPSTREAM_CONTRACT_CHANGED":
        composite_u = round(composite_u * 0.45, 4)
        directive = f"{directive} [needs_reevaluation: upstream co-node contract changed]"
    elif coverage_tier == "VERSION_SPACE_COLLAPSED" and source_kind in ("callable_profile", "partial_sub_node"):
        composite_u = round(max(composite_u, 0.96), 4)

    if polarity_tier == "HARD_VETO_ONLY" and scope_tier != "LOCAL_CONTRACT_OVERRIDDEN":
        if "do not copy error tokens" not in directive.lower():
            directive = "Mandatory falsification veto -- forbid broken behavior; do not copy error tokens as target structure"
    elif polarity_tier == "FALSIFYING_COUNTEREXAMPLE_VETO" and scope_tier != "LOCAL_CONTRACT_OVERRIDDEN":
        if "do not copy error tokens" not in directive.lower():
            directive = f"{directive}; do not copy error tokens as target structure"

    certainty_f = compute_stepping_sine_continuum(composite_u)

    return MultiAxisInputCertainty(
        source_kind=str(source_kind),
        source_node_id=str(source_node_id or focal_node_id),
        direct_u=round(direct_u, 4),
        direct_tier=direct_tier,
        assoc_u=round(assoc_u, 4),
        assoc_tier=assoc_tier,
        axiom_u=round(axiom_u, 4),
        axiom_tier=axiom_tier,
        composite_u=round(composite_u, 4),
        certainty_f=round(certainty_f, 6),
        attention_gain=round(gain, 4),
        rung_band=int(rung_band_from_u(composite_u)),
        action_directive=directive,
        scope_u=round(scope_u, 4),
        scope_tier=scope_tier,
        coverage_u=round(coverage_u, 4),
        coverage_tier=coverage_tier,
        polarity_val=round(polarity_val, 4),
        polarity_tier=polarity_tier,
        freshness_u=round(freshness_u, 4),
        freshness_tier=freshness_tier,
    )


def plain_english_reliability_label(cert: MultiAxisInputCertainty) -> str:
    """Map a 7-axis certainty profile to a concise, plain-English reliability label."""
    if cert.scope_tier == "LOCAL_CONTRACT_OVERRIDDEN":
        return "Note (overridden by local rule — do not apply here)"
    if cert.freshness_tier == "STALE_UPSTREAM_CONTRACT_CHANGED":
        return "Stale note (upstream rule changed — verify before using)"
    if cert.polarity_tier in ("HARD_VETO_ONLY", "FALSIFYING_COUNTEREXAMPLE_VETO"):
        return "Verified failure (fix this bug — do not copy error output)"
    if cert.direct_tier == "PROVEN_OBSERVATION":
        return "Verified test result"
    if cert.direct_tier == "SOLVER_REFUTED":
        return "Verified constraint (avoid broken approach)"
    if cert.axiom_tier in ("LOCKED_SPEC_AXIOM", "PROVABLE_SOLVER_SOLUTION", "VERIFIED_STDLIB_FACT"):
        return "Verified specification rule"
    if cert.direct_tier == "TESTED_PARTIAL":
        return "Partially verified result"
    if cert.assoc_tier in ("1-HOP_VERIFIED_PREMISE", "2-HOP_ANCHORED"):
        return "Contract from related helper"
    return "Unverified note (rough hint only)"


def format_certainty_structured_header(cert: MultiAxisInputCertainty) -> str:
    """Return the structured 7-axis certainty header string for Python-only telemetry."""
    return (
        f"[CERTAINTY | DIRECT={cert.direct_u:.2f} ({cert.direct_tier}) | "
        f"ASSOC={cert.assoc_u:.2f} ({cert.assoc_tier}) | "
        f"AXIOM={cert.axiom_u:.2f} ({cert.axiom_tier}) | "
        f"SCOPE={cert.scope_u:.2f} ({cert.scope_tier}) | "
        f"COV={cert.coverage_u:.2f} ({cert.coverage_tier}) | "
        f"POLARITY={cert.polarity_val:+.2f} ({cert.polarity_tier}) | "
        f"FRESH={cert.freshness_u:.2f} ({cert.freshness_tier}) | "
        f"GAIN={cert.attention_gain:.2f} | ACTION: {cert.action_directive}]"
    )


def format_certainty_annotated_statement(raw_statement: str, cert: MultiAxisInputCertainty) -> str:
    """Prepend a plain-English reliability label without double-wrapping."""
    body = strip_certainty_header(raw_statement)
    label = plain_english_reliability_label(cert)
    rcg_ee.assert_lexical_purity(label, context_label="format_certainty_annotated_statement")
    header = f"[{label}]"
    return f"{header}\n{body}" if body else header


def _parse_existing_header(raw_item: str, focal_node_id: str) -> Optional[MultiAxisInputCertainty]:
    match = _CERTAINTY_HEADER_RE.match(str(raw_item or ""))
    if not match:
        return None
    direct_u = float(match.group(1))
    direct_tier = match.group(2).strip()
    assoc_u = float(match.group(3))
    assoc_tier = match.group(4).strip()
    axiom_u = float(match.group(5))
    axiom_tier = match.group(6).strip()
    scope_u = float(match.group(7))
    scope_tier = match.group(8).strip()
    coverage_u = float(match.group(9))
    coverage_tier = match.group(10).strip()
    polarity_val = float(match.group(11))
    polarity_tier = match.group(12).strip()
    freshness_u = float(match.group(13))
    freshness_tier = match.group(14).strip()
    gain = float(match.group(15))
    directive = match.group(16).strip()

    if scope_tier == "LOCAL_CONTRACT_OVERRIDDEN":
        composite_u = round(min(0.22, 0.60 * direct_u + 0.30 * assoc_u + 0.10 * axiom_u), 4)
    elif axiom_u >= 0.98 or direct_u >= 0.98:
        composite_u = max(direct_u, axiom_u)
    else:
        composite_u = round(0.60 * direct_u + 0.30 * assoc_u + 0.10 * axiom_u, 4)
    if freshness_tier == "STALE_UPSTREAM_CONTRACT_CHANGED":
        composite_u = round(composite_u * 0.45, 4)

    return MultiAxisInputCertainty(
        source_kind="annotated_statement",
        source_node_id=str(focal_node_id),
        direct_u=direct_u,
        direct_tier=direct_tier,
        assoc_u=assoc_u,
        assoc_tier=assoc_tier,
        axiom_u=axiom_u,
        axiom_tier=axiom_tier,
        composite_u=round(max(0.0, min(1.0, composite_u)), 4),
        certainty_f=round(compute_stepping_sine_continuum(composite_u), 6),
        attention_gain=gain,
        rung_band=int(rung_band_from_u(composite_u)),
        action_directive=directive,
        scope_u=scope_u,
        scope_tier=scope_tier,
        coverage_u=coverage_u,
        coverage_tier=coverage_tier,
        polarity_val=polarity_val,
        polarity_tier=polarity_tier,
        freshness_u=freshness_u,
        freshness_tier=freshness_tier,
    )


def _extract_embedded_json_metrics(body: str) -> Dict[str, int | bool | str]:
    out: Dict[str, int | bool | str] = {}
    lbrace = body.find("{")
    rbrace = body.rfind("}")
    if lbrace != -1 and rbrace > lbrace:
        try:
            obj = json.loads(body[lbrace : rbrace + 1])
            if isinstance(obj, dict):
                if "pool_passed" in obj:
                    out["passed_checks"] = int(obj["pool_passed"])
                elif "passed" in obj:
                    out["passed_checks"] = int(obj["passed"])
                if "pool_total" in obj:
                    out["pool_size"] = int(obj["pool_total"])
                    out["total_checks"] = int(obj["pool_total"])
                elif "n_probes" in obj:
                    out["pool_size"] = int(obj["n_probes"])
                    out["total_checks"] = int(obj["n_probes"])
                elif "total" in obj:
                    out["total_checks"] = int(obj["total"])
                if "boundary_categories" in obj:
                    bc = obj["boundary_categories"]
                    out["boundary_categories_covered"] = len(bc) if isinstance(bc, (list, tuple)) else int(bc)
                if "verified_commit_sha" in obj:
                    out["evidence_commit_sha"] = str(obj["verified_commit_sha"])
                if "source_node_id" in obj:
                    out["source_node_id"] = str(obj["source_node_id"])
                if "upstream_contract_changed" in obj:
                    out["upstream_contract_changed"] = bool(obj["upstream_contract_changed"])
        except Exception:
            pass
    if "total_checks" not in out:
        m_ratio = re.search(r"\b(\d+)\s*/\s*(\d+)\b", body)
        if m_ratio:
            out["passed_checks"] = int(m_ratio.group(1))
            out["total_checks"] = int(m_ratio.group(2))
    return out


def infer_and_annotate_context_item(
    raw_item: str,
    *,
    focal_node_id: str,
    circuit: Optional[ActiveRCGCircuit] = None,
    default_source_kind: Optional[str] = None,
    active_contract_text: str = "",
    current_commit_sha: str = "",
) -> Tuple[str, MultiAxisInputCertainty]:
    """Deterministically infer 7-axis certainty for a Reflective Call Graph or solver item and frame it."""
    existing = _parse_existing_header(raw_item, focal_node_id)
    if existing is not None:
        return (str(raw_item), existing)

    body = strip_certainty_header(raw_item)
    lower = body.lower()
    verified_rung0 = False
    solver_refuted = False
    is_spec_locked = False
    is_stdlib_fact = False
    source_node_id = ""
    passed_checks = 0
    total_checks = 0
    pool_size = 0
    boundary_categories_covered = 0
    evidence_commit_sha = ""
    upstream_contract_changed = "[stale_upstream]" in lower

    metrics = _extract_embedded_json_metrics(body)
    passed_checks = int(metrics.get("passed_checks", 0))
    total_checks = int(metrics.get("total_checks", 0))
    pool_size = int(metrics.get("pool_size", 0))
    boundary_categories_covered = int(metrics.get("boundary_categories_covered", 0))
    evidence_commit_sha = str(metrics.get("evidence_commit_sha", ""))
    if metrics.get("source_node_id"):
        source_node_id = str(metrics["source_node_id"])
    if metrics.get("upstream_contract_changed"):
        upstream_contract_changed = True

    m_sha = re.search(r"commit(?:_sha)?=([a-zA-Z0-9_]+)", body)
    if m_sha and not evidence_commit_sha:
        evidence_commit_sha = m_sha.group(1)

    if body.startswith(("ConcreteLabAssertionFailure", "FailureWitness")):
        source_kind = "lab_counterexample"
    elif body.startswith(("SolverRefutation", "TrimmedTree")):
        source_kind = "solver_refutation"
        solver_refuted = True
    elif body.startswith("NegativeConstraint"):
        if "LabMismatch:" in body:
            source_kind = "lab_counterexample"
        elif "neg::diag::" in body or "M3ADiagnosis" in body:
            source_kind = "m3a_diagnosis"
        else:
            source_kind = "negative_constraint"
    elif body.startswith("M3ADiagnosis"):
        source_kind = "m3a_diagnosis"
    elif body.startswith("CallableProfile"):
        source_kind = "callable_profile"
        verified_rung0 = '"verified": true' in lower or "'verified': true" in lower
    elif body.startswith("PartialSubNode"):
        source_kind = "partial_sub_node"
    elif body.startswith(("co_node_stub", "related_signature", "co_node_contract", "related_contract")):
        source_kind = "conode_contract"
        if not source_node_id:
            source_node_id = str(focal_node_id)
    elif default_source_kind == "stdlib_fact" or body.startswith("stdlib_fact"):
        source_kind = "stdlib_fact"
        is_stdlib_fact = True
    elif (
        "SPEC_AXIOM" in body
        or "amplified_spec" in body
        or "signature:" in body
        or default_source_kind == "spec_axiom"
    ):
        source_kind = "spec_axiom"
        is_spec_locked = True
    else:
        source_kind = default_source_kind or "unverified_context"

    cert = evaluate_multi_axis_input_certainty(
        source_kind,
        source_node_id=source_node_id,
        focal_node_id=focal_node_id,
        circuit=circuit,
        passed_checks=passed_checks,
        total_checks=total_checks,
        verified_rung0=verified_rung0,
        solver_refuted=solver_refuted,
        is_spec_locked=is_spec_locked,
        is_stdlib_fact=is_stdlib_fact,
        statement_text=body,
        active_contract_text=active_contract_text,
        pool_size=pool_size,
        boundary_categories_covered=boundary_categories_covered,
        evidence_commit_sha=evidence_commit_sha,
        current_commit_sha=current_commit_sha,
        upstream_contract_changed=upstream_contract_changed,
    )
    return (format_certainty_annotated_statement(body, cert), cert)


def annotate_slot_certainty_directive(
    raw_item: str,
    *,
    focal_node_id: str,
    circuit: Optional[ActiveRCGCircuit] = None,
    default_source_kind: Optional[str] = None,
    active_contract_text: str = "",
    current_commit_sha: str = "",
) -> Tuple[str, MultiAxisInputCertainty]:
    """Canonical slot-certainty framing entry point delegating to `infer_and_annotate_context_item`."""
    return infer_and_annotate_context_item(
        raw_item,
        focal_node_id=focal_node_id,
        circuit=circuit,
        default_source_kind=default_source_kind,
        active_contract_text=active_contract_text,
        current_commit_sha=current_commit_sha,
    )


__all__ = [
    "MultiAxisInputCertainty",
    "TriCoupledState",
    "_CERTAINTY_HEADER_RE",
    "_IDENT_RE",
    "_LEGACY_CERTAINTY_HEADER_RE",
    "_PLAIN_ENGLISH_HEADER_RE",
    "_PLAIN_ENGLISH_RELIABILITY_LABELS",
    "_STOP_IDENTS",
    "_STRUCTURAL_EDGES",
    "_extract_embedded_json_metrics",
    "_parse_existing_header",
    "annotate_slot_certainty_directive",
    "certainty_to_attention_gain",
    "compute_coverage_completeness_axis",
    "compute_direct_empirical_axis",
    "compute_directional_association_axis",
    "compute_external_axiom_axis",
    "compute_polarity_axis",
    "compute_scope_applicability_axis",
    "compute_stepping_sine_continuum",
    "compute_temporal_freshness_axis",
    "continuum_derivative",
    "evaluate_multi_axis_input_certainty",
    "format_certainty_annotated_statement",
    "format_certainty_structured_header",
    "infer_and_annotate_context_item",
    "plain_english_reliability_label",
    "rung_band_from_u",
    "stepping_certainty_continuum",
    "strip_certainty_header",
    "tri_coupled_certainty",
]
