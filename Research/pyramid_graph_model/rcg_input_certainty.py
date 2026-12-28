"""Deterministic 3-Axis Mechanical Input-Certainty Computation & Statement Framing.

Computes epistemic input certainty across three orthogonal mechanical axes without
ever asking an LLM to self-report confidence:
  1. Direct empirical axis (`PROVEN_OBSERVATION`, `SOLVER_REFUTED`, `TESTED_PARTIAL`,
     `UNVERIFIED_HYPOTHESIS`)
  2. Directional circuit-association axis (`1-HOP_VERIFIED_PREMISE`, `2-HOP_ANCHORED`,
     `FALSIFIED_UPSTREAM`, `ISOLATED_UNANCHORED`)
  3. External axiom axis (`LOCKED_SPEC_AXIOM`, `PROVABLE_SOLVER_SOLUTION`,
     `VERIFIED_STDLIB_FACT`, `NONE`)

Strict PlanPlan lexical purity: uses ONLY `super_node`, `node`, `sub_node`, `co-node`.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
_RESEARCH_DIR = Path(os.path.dirname(str(_THIS_DIR)))
_REPO_ROOT = Path(os.path.dirname(str(_RESEARCH_DIR)))
_DEFAULT_DEPS = Path(
    os.environ.get("GRAPHMODEL_DEPS_DIR", "").strip()
    or str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs")
)
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_THIS_DIR), str(_DEFAULT_DEPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rcg_epistemic_engine as rcg_ee  # noqa: E402
from Research.functional_v1.epistemic_rcg_adapter import (  # noqa: E402
    rung_band_from_u,
    stepping_certainty_continuum,
    tri_coupled_certainty,
)
from Research.proto_graph_model.active_rcg_circuit import ActiveRCGCircuit  # noqa: E402

_CERTAINTY_HEADER_RE = re.compile(
    r"^\[CERTAINTY\s*\|\s*DIRECT=([0-9.]+)\s*\(([^)]+)\)\s*\|\s*"
    r"ASSOC=([0-9.]+)\s*\(([^)]+)\)\s*\|\s*AXIOM=([0-9.]+)\s*\(([^)]+)\)\s*\|\s*"
    r"GAIN=([0-9.]+)\s*\|\s*ACTION:\s*([^\]]+)\]\s*(?:\n|$)"
)
_STRUCTURAL_EDGES = ("sub_node_of", "co_node_of", "verifies", "calls")


@dataclass
class MultiAxisInputCertainty:
    """Three-axis mechanical certainty profile for a single input evidence item."""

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


def strip_certainty_header(text: str) -> str:
    """Remove any leading mechanical `[CERTAINTY | ...]` framing header cleanly."""
    cleaned = str(text or "")
    while True:
        match = _CERTAINTY_HEADER_RE.match(cleaned)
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
) -> Tuple[float, str]:
    """Score Axis 1 (Direct Empirical Certainty) from deterministic check outcomes."""
    kind = str(source_kind or "unverified_context").strip()
    passed = max(0, int(passed_checks))
    total = max(0, int(total_checks))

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
        if edge.edge_type == "falsifies" and edge.dst_id == anchor_id:
            falsifiers_to_anchor = True
        if edge.edge_type in _STRUCTURAL_EDGES or edge.edge_type == "falsifies":
            adj.setdefault(edge.src_id, set()).add(edge.dst_id)
            adj.setdefault(edge.dst_id, set()).add(edge.src_id)

    one_hop = {nid for nid in adj.get(anchor_id, set()) if nid != anchor_id}
    if not anchor_id.startswith("neg::"):
        has_falsified_1hop = any(
            (circuit.headers.get(nid) is not None and circuit.headers[nid].status == "falsified")
            for nid in one_hop
        )
        if falsifiers_to_anchor or has_falsified_1hop:
            base = float(hdr.certainty) if hdr is not None else 0.50
            return (round(max(0.0, min(1.0, base * 0.35)), 4), "FALSIFIED_UPSTREAM")

    best_1hop = -1.0
    for nid in one_hop:
        if nid.startswith("neg::"):
            continue
        nh = circuit.headers.get(nid)
        if nh is None:
            continue
        if nh.is_sacred_rung0 or nh.status == "solved" or nh.certainty >= 0.88:
            c_val = max(float(nh.certainty), 0.95 if (nh.is_sacred_rung0 or nh.status == "solved") else 0.0)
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
        if nh2.certainty >= 0.85 or nh2.status == "solved":
            c_val = max(float(nh2.certainty), 0.90 if nh2.status == "solved" else 0.0)
            best_2hop = max(best_2hop, c_val)
    if best_2hop >= 0.0:
        return (round(min(1.0, best_2hop * (decay ** 2)), 4), "2-HOP_ANCHORED")

    if hdr is not None:
        return (round(max(0.0, min(1.0, float(hdr.certainty) * 0.45)), 4), "ISOLATED_UNANCHORED")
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
) -> MultiAxisInputCertainty:
    """Combine all 3 mechanical axes into a coupled `MultiAxisInputCertainty` record."""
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
    certainty_f = stepping_certainty_continuum(composite_u)
    tri = tri_coupled_certainty(composite_u)
    gain = float(tri.attention_gain)
    if direct_u >= 0.98 or axiom_u >= 0.98:
        gain = max(1.95, gain)
    elif direct_tier == "UNVERIFIED_HYPOTHESIS" and axiom_u == 0.0:
        gain = min(0.48, gain)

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
    )


def format_certainty_annotated_statement(raw_statement: str, cert: MultiAxisInputCertainty) -> str:
    """Prepend deterministic 3-axis certainty framing without double-wrapping."""
    body = strip_certainty_header(raw_statement)
    rcg_ee.assert_lexical_purity(cert.action_directive, context_label="format_certainty_annotated_statement")
    header = (
        f"[CERTAINTY | DIRECT={cert.direct_u:.2f} ({cert.direct_tier}) | "
        f"ASSOC={cert.assoc_u:.2f} ({cert.assoc_tier}) | "
        f"AXIOM={cert.axiom_u:.2f} ({cert.axiom_tier}) | "
        f"GAIN={cert.attention_gain:.2f} | ACTION: {cert.action_directive}]"
    )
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
    gain = float(match.group(7))
    directive = match.group(8).strip()
    composite_u = max(direct_u, axiom_u) if (axiom_u >= 0.98 or direct_u >= 0.98) else round(
        0.60 * direct_u + 0.30 * assoc_u + 0.10 * axiom_u, 4
    )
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
        certainty_f=round(stepping_certainty_continuum(composite_u), 6),
        attention_gain=gain,
        rung_band=int(rung_band_from_u(composite_u)),
        action_directive=directive,
    )


def infer_and_annotate_context_item(
    raw_item: str,
    *,
    focal_node_id: str,
    circuit: Optional[ActiveRCGCircuit] = None,
    default_source_kind: Optional[str] = None,
) -> Tuple[str, MultiAxisInputCertainty]:
    """Deterministically infer 3-axis certainty for a raw RCG/solver item and frame it."""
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
    elif body.startswith("co_node_stub"):
        source_kind = "conode_contract"
        source_node_id = str(focal_node_id)
    elif (
        "SPEC_AXIOM" in body
        or "amplified_spec" in body
        or "signature:" in body
        or default_source_kind == "spec_axiom"
    ):
        source_kind = "spec_axiom"
        is_spec_locked = True
    elif default_source_kind == "stdlib_fact":
        source_kind = "stdlib_fact"
        is_stdlib_fact = True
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
    )
    return (format_certainty_annotated_statement(body, cert), cert)
