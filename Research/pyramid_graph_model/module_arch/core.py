"""Standardized single-Core base class and front-door certainty bundle.

Implements Pillar 2 (`module_arch.core`, `[0_5_2_1]`):
- 7-axis mechanical certainty adapter (`_evaluate_certainty`,
  `certainty_to_attention_gain`, `annotate_slot_certainty_directive`)
- `CoreFrontDoorBundle`: dereferenced `@rcg/...` records, deduplicated `E4b` prior
  notes, live `RCG 2` `latent_ids`, 7-axis certainty reports, and `4D` KV
  `attention_gain_v1` multipliers
- `LosslessCore`: single-Core base binding `LosslessMultiBasisPyramid`,
  `TwoRCGBridge`, `ActiveRCGCircuit`, strict `RCGReferenceEnvelope` validation,
  `<1 ms` front-door certainty gain attachment, and Write-Before-Send persistence
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    from ..protocol import (
        ALLOWED_ENVELOPE_INTENTS,
        ALLOWED_ENVELOPE_RELATIONS,
        ALLOWED_M2_LIAISONS,
        CANONICAL_MODULES,
        RCGReferenceEnvelope,
        ReferenceOnlyViolationError,
        assert_reference_only_envelope,
        build_reference_envelope,
        normalize_module_id,
        normalize_rcg_uri,
    )
except ImportError:
    from protocol import (  # type: ignore[import-not-found,no-redef]
        ALLOWED_ENVELOPE_INTENTS,
        ALLOWED_ENVELOPE_RELATIONS,
        ALLOWED_M2_LIAISONS,
        CANONICAL_MODULES,
        RCGReferenceEnvelope,
        ReferenceOnlyViolationError,
        assert_reference_only_envelope,
        build_reference_envelope,
        normalize_module_id,
        normalize_rcg_uri,
    )

from .pyramid import (
    LosslessMultiBasisPyramid,
    _PRIOR_NOTES_CANON_HDR,
    _PRIOR_NOTES_E4B_CAVEAT,
    _merge_front_door_prior,
    assert_lexical_purity,
    resolve_module_identity,
)

# ---------------------------------------------------------------------------
# 7-Axis Certainty Adapter (Full-Repo -> Legacy -> Standalone Fallback)
# ---------------------------------------------------------------------------

_CERTAINTY_EVAL_FN: Any = None
_FORMAT_ANNOTATED_FN: Any = None

try:
    from ..rcg.certainty import (  # type: ignore[import-not-found]
        evaluate_multi_axis_input_certainty as _CERTAINTY_EVAL_FN,
        format_certainty_annotated_statement as _FORMAT_ANNOTATED_FN,
    )
except ImportError:
    try:
        from Research.pyramid_graph_model.rcg.certainty import (  # type: ignore[import-not-found]
            evaluate_multi_axis_input_certainty as _CERTAINTY_EVAL_FN,
            format_certainty_annotated_statement as _FORMAT_ANNOTATED_FN,
        )
    except ImportError:
        try:
            from rcg.certainty import (  # type: ignore[import-not-found]
                evaluate_multi_axis_input_certainty as _CERTAINTY_EVAL_FN,
                format_certainty_annotated_statement as _FORMAT_ANNOTATED_FN,
            )
        except ImportError:
            try:
                from ..rcg_input_certainty import (  # type: ignore[import-not-found]
                    evaluate_multi_axis_input_certainty as _CERTAINTY_EVAL_FN,
                    format_certainty_annotated_statement as _FORMAT_ANNOTATED_FN,
                )
            except ImportError:
                _CERTAINTY_EVAL_FN = None
                _FORMAT_ANNOTATED_FN = None


_VALID_CORE_ROLES: Tuple[str, ...] = ("state", "context", "service")

_LIAISON_SENDER_MAP: Dict[str, Tuple[str, str]] = {
    "code_implementation_liaison": ("operations_coordinating", "implementation_liaison"),
    "coder_liaison": ("operations_coordinating", "implementation_liaison"),
    "implementation_liaison": ("operations_coordinating", "implementation_liaison"),
    "laboratory_liaison": ("operations_coordinating", "laboratory_liaison"),
    "lab_liaison": ("operations_coordinating", "laboratory_liaison"),
    "final_delivery_liaison": ("operations_coordinating", "delivery_liaison"),
    "output_liaison": ("operations_coordinating", "delivery_liaison"),
    "delivery_liaison": ("operations_coordinating", "delivery_liaison"),
}

_DEFAULT_RELATION_TO_INTENT: Dict[str, str] = {
    "dispatches": "ingest_complete",
    "supplies_context": "plan_architecture",
    "requests_build": "implement_node",
    "requests_repair": "repair_node",
    "requests_test_authoring": "author_tests",
    "submits_for_verification": "verify_node",
    "reports_verdict": "revise_beliefs",
    "routes_blame": "repair_node",
    "flags_conflict": "escalate_conflict",
    "delivers_settled": "assemble_delivery",
    "proposes_global": "adjudicate_global",
    "updates_ops_state": "checkpoint_ops",
}

_DISPUTE_DISCOUNT = 0.58


def _stepping_certainty_continuum(u: float, alpha: float = 0.65, num_rungs: int = 4) -> float:
    uc = max(0.0, min(1.0, float(u)))
    n = max(1, int(num_rungs))
    a = max(0.0, min(0.99, float(alpha)))
    val = uc - (a / (2.0 * math.pi * n)) * math.sin(2.0 * math.pi * n * uc)
    return max(0.0, min(1.0, val))


def _rung_band_from_u(u: float) -> int:
    uc = max(0.0, min(1.0, float(u)))
    if uc >= 0.875:
        return 0
    if uc >= 0.625:
        return 1
    if uc >= 0.375:
        return 2
    return 3


def certainty_to_attention_gain(certainty_or_u: Any) -> float:
    """Convert a 7-axis certainty report or scalar u in [0, 1] into finite positive attention_gain_v1."""
    if isinstance(certainty_or_u, dict):
        if "attention_gain" in certainty_or_u and certainty_or_u["attention_gain"] is not None:
            g = float(certainty_or_u["attention_gain"])
            if math.isfinite(g) and g > 0.0:
                return g
        u = float(certainty_or_u.get("composite_u", certainty_or_u.get("certainty_u", 0.5)))
    elif hasattr(certainty_or_u, "attention_gain") and getattr(certainty_or_u, "attention_gain") is not None:
        g = float(getattr(certainty_or_u, "attention_gain"))
        if math.isfinite(g) and g > 0.0:
            return g
    elif hasattr(certainty_or_u, "composite_u"):
        u = float(getattr(certainty_or_u, "composite_u"))
    else:
        u = float(certainty_or_u)

    if not math.isfinite(u):
        u = 0.5
    f_val = _stepping_certainty_continuum(u)
    gain = 0.25 + 1.75 * f_val
    return round(max(0.05, gain), 6)


def _standalone_seven_axis_certainty(
    source_kind: str,
    *,
    source_node_id: str = "",
    focal_node_id: str = "",
    circuit: Any = None,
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
    upstream_contract_changed: bool = False,
) -> Dict[str, Any]:
    """Deterministic standalone 7-axis certainty evaluator matching rcg_input_certainty."""
    del active_contract_text
    kind = str(source_kind or "unverified_context").strip()
    passed = max(0, int(passed_checks or 0))
    total = max(0, int(total_checks or 0))
    stmt_low = str(statement_text or "").lower()

    # Axis 1: Direct empirical
    if kind in ("lab_counterexample", "failure_witness", "solver_proven_solution") or verified_rung0:
        direct_u, direct_tier = 1.0, "PROVEN_OBSERVATION"
    elif kind in ("solver_refutation", "trimmed_tree_refutation") or solver_refuted:
        direct_u, direct_tier = 1.0, "SOLVER_REFUTED"
    elif kind == "negative_constraint":
        direct_u, direct_tier = 0.92, "SOLVER_REFUTED"
    elif kind in ("spec_axiom", "stdlib_fact"):
        direct_u, direct_tier = 0.95, "PROVEN_OBSERVATION"
    elif total > 0:
        direct_u = round(max(0.45 if kind == "callable_profile" else 0.0, min(0.96, (passed + 1.0) / (total + 2.0))), 4)
        direct_tier = "PROVEN_OBSERVATION" if (kind == "callable_profile" and passed == total) else "TESTED_PARTIAL"
    elif kind in ("partial_sub_node", "conode_contract", "callable_profile"):
        direct_u, direct_tier = 0.58, "TESTED_PARTIAL"
    else:
        direct_u, direct_tier = 0.28, "UNVERIFIED_HYPOTHESIS"

    # Axis 2: Circuit association
    assoc_u, assoc_tier = 0.20, "ISOLATED_UNANCHORED"
    anchor_id = str(source_node_id or focal_node_id or "").strip()
    if circuit is not None and anchor_id and hasattr(circuit, "headers") and hasattr(circuit, "edges"):
        headers = getattr(circuit, "headers", {}) or {}
        edges = getattr(circuit, "edges", ()) or ()
        neighbors: Set[str] = set()
        falsified_neighbor = False
        for edge in edges:
            src_id = getattr(edge, "src_id", None) or (edge.get("src_id") if isinstance(edge, dict) else None)
            dst_id = getattr(edge, "dst_id", None) or (edge.get("dst_id") if isinstance(edge, dict) else None)
            etype = getattr(edge, "edge_type", None) or (edge.get("edge_type") if isinstance(edge, dict) else None)
            if etype == "falsifies" and dst_id == anchor_id:
                falsified_neighbor = True
            if src_id == anchor_id and dst_id:
                neighbors.add(str(dst_id))
            elif dst_id == anchor_id and src_id:
                neighbors.add(str(src_id))
        if falsified_neighbor:
            assoc_u, assoc_tier = 0.18, "FALSIFIED_UPSTREAM"
        else:
            best_1hop = -1.0
            for nid in neighbors:
                nh = headers.get(nid)
                if nh is not None:
                    c_val = float(getattr(nh, "certainty", 0.5))
                    if getattr(nh, "is_sacred_rung0", False) or getattr(nh, "status", "") == "solved" or c_val >= 0.88:
                        best_1hop = max(best_1hop, max(c_val, 0.95 if getattr(nh, "is_sacred_rung0", False) else 0.0))
            if best_1hop >= 0.0:
                assoc_u = round(min(1.0, max(0.85, best_1hop * 0.82) if best_1hop >= 0.95 else best_1hop * 0.82), 4)
                assoc_tier = "1-HOP_VERIFIED_PREMISE"

    # Axis 3: External axiom
    if kind == "spec_axiom" or is_spec_locked:
        axiom_u, axiom_tier = 1.0, "LOCKED_SPEC_AXIOM"
    elif kind == "solver_proven_solution" or is_solver_proven:
        axiom_u, axiom_tier = 1.0, "PROVABLE_SOLVER_SOLUTION"
    elif kind == "stdlib_fact" or is_stdlib_fact:
        axiom_u, axiom_tier = 0.98, "VERIFIED_STDLIB_FACT"
    else:
        axiom_u, axiom_tier = 0.0, "NONE"

    # Axis 4: Scope applicability
    if scope_override_conflict or "[out_of_scope_override]" in stmt_low or "scope_conflict:" in stmt_low:
        scope_u, scope_tier = 0.12, "LOCAL_CONTRACT_OVERRIDDEN"
    elif kind in (
        "spec_axiom",
        "lab_counterexample",
        "failure_witness",
        "solver_refutation",
        "trimmed_tree_refutation",
        "solver_proven_solution",
    ) or verified_rung0:
        scope_u, scope_tier = 1.0, "VERIFIED_LOCAL_SCOPE"
    elif kind in ("conode_contract", "callable_profile"):
        scope_u, scope_tier = 0.88, "COMPATIBLE_NEIGHBOR_SCOPE"
    else:
        scope_u, scope_tier = 0.65, "GENERAL_UNSCOPED"

    # Axis 5: Coverage completeness
    if kind in ("spec_axiom", "solver_proven_solution"):
        coverage_u, coverage_tier = 1.0, "EXHAUSTIVE_PROVEN"
    elif kind in ("lab_counterexample", "failure_witness", "solver_refutation", "trimmed_tree_refutation") or verified_rung0:
        coverage_u, coverage_tier = 1.0, "EXACT_WITNESS_BOUNDARY"
    elif total >= 15:
        coverage_u, coverage_tier = 0.72, "MODERATE_BOUNDARY_PROBED"
    elif total > 0:
        coverage_u, coverage_tier = 0.35, "CONSISTENT_SPARSE"
    else:
        coverage_u, coverage_tier = 0.15, "UNTESTED_ZERO_COVERAGE"

    # Axis 6: Polarity
    if kind in ("solver_refutation", "trimmed_tree_refutation", "negative_constraint"):
        polarity_val, polarity_tier = -1.0, "HARD_VETO_ONLY"
    elif kind in ("lab_counterexample", "failure_witness"):
        polarity_val, polarity_tier = -0.85, "FALSIFYING_COUNTEREXAMPLE_VETO"
    elif kind in ("spec_axiom", "solver_proven_solution", "stdlib_fact", "callable_profile", "conode_contract"):
        polarity_val, polarity_tier = 1.0, "CONSTRUCTIVE_PRESCRIPTION"
    else:
        polarity_val, polarity_tier = 0.0, "ADVISORY_HYPOTHESIS"

    # Axis 7: Temporal freshness
    if upstream_contract_changed or "[stale_upstream]" in stmt_low:
        freshness_u, freshness_tier = 0.32, "STALE_UPSTREAM_CONTRACT_CHANGED"
    else:
        freshness_u, freshness_tier = 1.0, "FRESH_CURRENT_EPOCH"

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
    f_u = _stepping_certainty_continuum(composite_u)
    gain = 0.25 + 1.75 * f_u
    if direct_u >= 0.98 or axiom_u >= 0.98:
        gain = max(1.95, gain)
    elif direct_tier == "UNVERIFIED_HYPOTHESIS" and axiom_u == 0.0:
        gain = min(0.48, gain)

    if scope_tier == "LOCAL_CONTRACT_OVERRIDDEN":
        composite_u = round(min(composite_u, 0.22), 4)
        gain = min(gain, 0.32)
        directive = "Out-of-scope general rule overridden by local node contract -- do NOT apply"
    elif freshness_tier == "STALE_UPSTREAM_CONTRACT_CHANGED":
        composite_u = round(composite_u * 0.45, 4)
        gain = min(gain, 0.55)
        directive = f"{directive} [needs_reevaluation: upstream co-node contract changed]"

    if (
        polarity_tier == "CONSTRUCTIVE_PRESCRIPTION"
        and axiom_u >= 0.98
        and scope_tier == "VERIFIED_LOCAL_SCOPE"
        and coverage_tier in ("EXHAUSTIVE_PROVEN", "VERSION_SPACE_COLLAPSED")
        and freshness_tier != "STALE_UPSTREAM_CONTRACT_CHANGED"
    ):
        gain = max(2.45, gain)

    return {
        "source_kind": kind,
        "source_node_id": str(source_node_id or focal_node_id),
        "direct_u": round(direct_u, 4),
        "direct_tier": direct_tier,
        "assoc_u": round(assoc_u, 4),
        "assoc_tier": assoc_tier,
        "axiom_u": round(axiom_u, 4),
        "axiom_tier": axiom_tier,
        "composite_u": round(composite_u, 4),
        "certainty_f": round(_stepping_certainty_continuum(composite_u), 6),
        "attention_gain": round(gain, 4),
        "rung_band": int(_rung_band_from_u(composite_u)),
        "action_directive": directive,
        "scope_u": round(scope_u, 4),
        "scope_tier": scope_tier,
        "coverage_u": round(coverage_u, 4),
        "coverage_tier": coverage_tier,
        "polarity_val": round(polarity_val, 4),
        "polarity_tier": polarity_tier,
        "freshness_u": round(freshness_u, 4),
        "freshness_tier": freshness_tier,
    }


def _evaluate_certainty(
    ref_id: str,
    record: Optional[Dict[str, Any]] = None,
    *,
    circuit: Any = None,
    scope_node_id: str = "@rcg/global",
) -> Tuple[Dict[str, Any], float]:
    """Evaluate 7-axis certainty and compute finite positive attention_gain_v1 for a ref/node."""
    rec = dict(record or {})
    kind = str(rec.get("source_kind") or rec.get("kind") or "").strip().lower()
    verified_rung0 = bool(
        rec.get("verified_rung0", False)
        or rec.get("is_sacred_rung0", False)
        or rec.get("rung_band") == 0
    )
    disputed = bool(
        rec.get("disputed", False)
        or rec.get("needs_reevaluation", False)
        or rec.get("needs_verification", False)
    )
    stale = bool(
        rec.get("upstream_contract_changed", False)
        or rec.get("stale", False)
        or str(rec.get("status", "")).lower() == "falsified"
    )
    rec_scope = str(rec.get("scope", "") or "").strip()
    scope_override_conflict = bool(rec.get("scope_override_conflict", False))
    if (
        rec_scope
        and scope_node_id
        and rec_scope != "@rcg/global"
        and scope_node_id != "@rcg/global"
        and not (
            scope_node_id == rec_scope
            or scope_node_id.startswith(rec_scope.rstrip("/") + "/")
        )
    ):
        scope_override_conflict = True

    raw_u = rec.get("certainty_u", rec.get("effective_certainty", rec.get("certainty", None)))
    explicit_u = float(raw_u) if raw_u is not None else None

    is_spec_locked = bool(rec.get("is_spec_locked", False))
    is_solver_proven = bool(rec.get("is_solver_proven", False))
    is_stdlib_fact = bool(rec.get("is_stdlib_fact", False))
    solver_refuted = bool(rec.get("solver_refuted", False))

    if kind in ("glossary", "spec_axiom", "spec"):
        source_kind = "spec_axiom"
        is_spec_locked = True
    elif kind in ("verdict", "lab_verdict", "solver_proven_solution"):
        source_kind = "solver_proven_solution" if (verified_rung0 or is_solver_proven or (explicit_u is not None and explicit_u >= 0.90)) else "callable_profile"
        if source_kind == "solver_proven_solution":
            is_solver_proven = True
    elif kind in ("lab_counterexample", "failure_witness", "solver_refutation", "negative_constraint", "callable_profile", "partial_sub_node", "conode_contract", "m3a_diagnosis", "stdlib_fact"):
        source_kind = kind
    elif verified_rung0:
        source_kind = "callable_profile"
    elif explicit_u is not None and explicit_u >= 0.875:
        source_kind = "spec_axiom"
        is_spec_locked = True
    elif explicit_u is not None and explicit_u >= 0.50:
        source_kind = "partial_sub_node"
    else:
        source_kind = "unverified_context"

    stmt_text = str(rec.get("rcg1_spec") or rec.get("definition") or rec.get("anchor_summary") or rec.get("summary") or "")
    passed_checks = int(rec.get("passed_checks", 0) or 0)
    total_checks = int(rec.get("total_checks", 0) or 0)

    if _CERTAINTY_EVAL_FN is not None:
        cert_obj = _CERTAINTY_EVAL_FN(
            source_kind,
            source_node_id=ref_id,
            focal_node_id=ref_id,
            circuit=circuit,
            passed_checks=passed_checks,
            total_checks=total_checks,
            verified_rung0=verified_rung0,
            solver_refuted=solver_refuted,
            is_spec_locked=is_spec_locked,
            is_solver_proven=is_solver_proven,
            is_stdlib_fact=is_stdlib_fact,
            statement_text=stmt_text,
            scope_override_conflict=scope_override_conflict,
            upstream_contract_changed=stale,
        )
        cert_dict = asdict(cert_obj) if is_dataclass(cert_obj) else dict(cert_obj)
    else:
        cert_dict = _standalone_seven_axis_certainty(
            source_kind,
            source_node_id=ref_id,
            focal_node_id=ref_id,
            circuit=circuit,
            passed_checks=passed_checks,
            total_checks=total_checks,
            verified_rung0=verified_rung0,
            solver_refuted=solver_refuted,
            is_spec_locked=is_spec_locked,
            is_solver_proven=is_solver_proven,
            is_stdlib_fact=is_stdlib_fact,
            statement_text=stmt_text,
            scope_override_conflict=scope_override_conflict,
            upstream_contract_changed=stale,
        )

    # Respect explicit record certainty_u ordering when not overridden by Rung 0 / spec lock / stale / scope veto
    if explicit_u is not None and not verified_rung0 and not is_spec_locked and not stale and not scope_override_conflict:
        clamped_u = max(0.0, min(1.0, explicit_u))
        if abs(clamped_u - float(cert_dict.get("composite_u", 0.5))) > 0.05:
            cert_dict["composite_u"] = round(clamped_u, 4)
            cert_dict["certainty_f"] = round(_stepping_certainty_continuum(clamped_u), 6)
            cert_dict["rung_band"] = int(_rung_band_from_u(clamped_u))
            cert_dict["attention_gain"] = round(0.25 + 1.75 * cert_dict["certainty_f"], 4)

    # Enforce strict staleness / scope-override caps regardless of upstream backend quirks
    if scope_override_conflict:
        capped_u = round(min(float(cert_dict.get("composite_u", 0.22)), 0.22), 4)
        cert_dict["composite_u"] = capped_u
        cert_dict["certainty_f"] = round(_stepping_certainty_continuum(capped_u), 6)
        cert_dict["rung_band"] = int(_rung_band_from_u(capped_u))
        cert_dict["attention_gain"] = round(min(float(cert_dict.get("attention_gain", 0.32)), 0.32), 4)
    elif stale:
        capped_u = round(min(float(cert_dict.get("composite_u", 0.45)), 0.45), 4)
        cert_dict["composite_u"] = capped_u
        cert_dict["certainty_f"] = round(_stepping_certainty_continuum(capped_u), 6)
        cert_dict["rung_band"] = int(_rung_band_from_u(capped_u))
        cert_dict["attention_gain"] = round(min(float(cert_dict.get("attention_gain", 0.55)), 0.55), 4)

    # Ensure disputed priors always receive a deterministic discount below verified Rung-0 facts
    if disputed and not scope_override_conflict:
        discounted_u = round(max(0.0, min(1.0, float(cert_dict["composite_u"]) * _DISPUTE_DISCOUNT)), 4)
        cert_dict["composite_u"] = discounted_u
        cert_dict["certainty_f"] = round(_stepping_certainty_continuum(discounted_u), 6)
        cert_dict["rung_band"] = int(_rung_band_from_u(discounted_u))
        cert_dict["attention_gain"] = round(min(float(cert_dict["attention_gain"]), max(0.25, 0.25 + 1.75 * cert_dict["certainty_f"])), 4)
        cert_dict["disputed"] = True

    gain = certainty_to_attention_gain(cert_dict)
    return cert_dict, gain


def annotate_slot_certainty_directive(statement: str, certainty: Any) -> str:
    """Annotate a slot statement with a plain-English certainty reliability directive."""
    body = str(statement or "").strip()
    if _FORMAT_ANNOTATED_FN is not None and hasattr(certainty, "scope_tier"):
        return _FORMAT_ANNOTATED_FN(body, certainty)

    if isinstance(certainty, dict):
        scope_tier = str(certainty.get("scope_tier", ""))
        fresh_tier = str(certainty.get("freshness_tier", ""))
        pol_tier = str(certainty.get("polarity_tier", ""))
        direct_tier = str(certainty.get("direct_tier", ""))
        axiom_tier = str(certainty.get("axiom_tier", ""))
        assoc_tier = str(certainty.get("assoc_tier", ""))
    else:
        scope_tier = str(getattr(certainty, "scope_tier", ""))
        fresh_tier = str(getattr(certainty, "freshness_tier", ""))
        pol_tier = str(getattr(certainty, "polarity_tier", ""))
        direct_tier = str(getattr(certainty, "direct_tier", ""))
        axiom_tier = str(getattr(certainty, "axiom_tier", ""))
        assoc_tier = str(getattr(certainty, "assoc_tier", ""))

    if scope_tier == "LOCAL_CONTRACT_OVERRIDDEN":
        label = "Note (overridden by local rule — do not apply here)"
    elif fresh_tier == "STALE_UPSTREAM_CONTRACT_CHANGED":
        label = "Stale note (upstream rule changed — verify before using)"
    elif pol_tier in ("HARD_VETO_ONLY", "FALSIFYING_COUNTEREXAMPLE_VETO"):
        label = "Verified failure (fix this bug — do not copy error output)"
    elif direct_tier == "PROVEN_OBSERVATION":
        label = "Verified test result"
    elif direct_tier == "SOLVER_REFUTED":
        label = "Verified constraint (avoid broken approach)"
    elif axiom_tier in ("LOCKED_SPEC_AXIOM", "PROVABLE_SOLVER_SOLUTION", "VERIFIED_STDLIB_FACT"):
        label = "Verified specification rule"
    elif direct_tier == "TESTED_PARTIAL":
        label = "Partially verified result"
    elif assoc_tier in ("1-HOP_VERIFIED_PREMISE", "2-HOP_ANCHORED"):
        label = "Contract from related helper"
    else:
        label = "Unverified note (rough hint only)"

    assert_lexical_purity(label, context_label="annotate_slot_certainty_directive")
    header = f"[{label}]"
    return f"{header}\n{body}" if body else header


# ---------------------------------------------------------------------------
# CoreFrontDoorBundle & LosslessCore
# ---------------------------------------------------------------------------


@dataclass
class CoreFrontDoorBundle:
    """Structured front-door bundle returned by LosslessCore.attach_front_door_and_gains."""

    resolved_refs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    prior_notes_block: str = ""
    latent_ids: List[str] = field(default_factory=list)
    certainty_scores: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    attention_gains: Dict[str, float] = field(default_factory=dict)
    front_door_scan: Dict[str, Any] = field(default_factory=dict)


class LosslessCore:
    """Standardized single-Core base binding Pyramid, Bridge, Circuit, and Envelope protocol."""

    def __init__(
        self,
        module_name: str,
        core_role: str,
        section_size: int = 480,
        local_depth: int = 0,
        overlap_ratio: float = 0.5,
        pyramid_basis: str = "2d",
        recurrent_steps: int = 4,
        bridge: Any = None,
        circuit: Any = None,
        allow_llm: bool = True,
    ) -> None:
        if core_role not in _VALID_CORE_ROLES:
            raise ValueError(
                f"Invalid core_role {core_role!r}; expected one of {_VALID_CORE_ROLES}"
            )
        self.module_name = str(module_name)
        assert_lexical_purity(self.module_name, context_label="LosslessCore.module_name")
        self.core_role = core_role
        self.section_size = int(section_size)
        self.local_depth = int(local_depth)
        self.overlap_ratio = float(overlap_ratio)
        self.pyramid_basis = str(pyramid_basis)
        self.recurrent_steps = int(recurrent_steps)
        self.bridge = bridge
        self.circuit = circuit
        self.allow_llm = bool(allow_llm)

        canonical_id = resolve_module_identity(self.module_name)
        self.canonical_identity = canonical_id
        self.pyramid = LosslessMultiBasisPyramid(
            section_size=section_size,
            local_depth=local_depth,
            overlap_ratio=overlap_ratio,
            pyramid_basis=pyramid_basis,
            module_identity=canonical_id or f"{self.module_name}.{self.core_role}",
            recurrent_steps=recurrent_steps,
            tag_prefix=f"{self.module_name}.{self.core_role}",
        )

    def _lookup_bridge_node_record(self, node_id: str) -> Dict[str, Any]:
        if self.bridge is None:
            return {}
        nodes_map = getattr(self.bridge, "nodes", None)
        if isinstance(nodes_map, dict) and node_id in nodes_map and isinstance(nodes_map[node_id], dict):
            return dict(nodes_map[node_id])
        vault = getattr(self.bridge, "vault", None)
        epistemic = getattr(self.bridge, "epistemic", None)
        rec: Dict[str, Any] = {}
        if vault is not None:
            hdr = (getattr(vault, "headers", None) or {}).get(node_id)
            if hdr is not None:
                rec["anchor_summary"] = getattr(hdr, "anchor_summary", "")
                rec["certainty_u"] = getattr(hdr, "certainty_u", None)
                rec["rung_band"] = getattr(hdr, "rung_band", None)
                rec["verified_rung0"] = bool(getattr(hdr, "rung_band", None) == 0)
                rec["disputed"] = bool(
                    getattr(hdr, "disputed", False) or getattr(hdr, "needs_verification", False)
                )
        if epistemic is not None:
            ep_st = (getattr(epistemic, "nodes", None) or {}).get(node_id)
            if ep_st is not None:
                eff_c = getattr(ep_st, "effective_certainty", None)
                if eff_c is not None:
                    rec["certainty_u"] = float(eff_c)
                if getattr(ep_st, "needs_reevaluation", False):
                    rec["disputed"] = True
        return rec

    def attach_front_door_and_gains(
        self,
        focus_text: str,
        backend: Any,
        *,
        envelope: Optional[Any] = None,
        prior_rcg_summary: str = "",
        prior_latent_ids: Sequence[str] = (),
        exclude_node_ids: Sequence[str] = (),
        scope_node_id: str = "@rcg/global",
        source_node_id: str = "",
        strict_refs: bool = True,
    ) -> CoreFrontDoorBundle:
        """Validate envelope, dereference @rcg/... IDs in O(1), scan priors, and compute gains."""
        ref_ids: List[str] = []
        if envelope is not None:
            validated = assert_reference_only_envelope(
                envelope,
                bridge=None,
                verify_registered=False,
            )
            raw_candidates: List[str] = [validated.target_ref, *validated.ref_ids]
            if validated.control_ref is not None:
                raw_candidates.append(validated.control_ref)
            ref_ids = list(dict.fromkeys(raw_candidates))

        resolved_refs: Dict[str, Dict[str, Any]] = {}
        collected_latent_ids: List[str] = []
        seen_lids: Set[str] = set()

        def _add_lid(val: Any) -> None:
            if not val:
                return
            s = str(val).strip()
            if s and s not in seen_lids:
                seen_lids.add(s)
                collected_latent_ids.append(s)

        for lid in prior_latent_ids:
            _add_lid(lid)

        if self.bridge is not None and ref_ids:
            deref_fn = getattr(self.bridge, "dereference_rcg_refs", None)
            if callable(deref_fn):
                raw_resolved = deref_fn(ref_ids)
            else:
                nodes_map = getattr(self.bridge, "nodes", None) or {}
                raw_resolved = {
                    uri: nodes_map[uri] for uri in ref_ids if uri in nodes_map
                }

            for uri in ref_ids:
                rec = raw_resolved.get(uri) if isinstance(raw_resolved, dict) else None
                if rec is None:
                    if strict_refs:
                        raise KeyError(uri)
                    continue
                rec_dict = dict(rec) if isinstance(rec, dict) else {"value": rec}
                resolved_refs[uri] = rec_dict
                _add_lid(rec_dict.get("latent_id"))
                _add_lid(rec_dict.get("kv_handle_id"))
                for extra_lid in rec_dict.get("neg_latent_ids") or ():
                    _add_lid(extra_lid)

        eff_scope = (scope_node_id or "@rcg/global").strip() or "@rcg/global"
        front_door_scan: Dict[str, Any] = {}
        merged_prior = str(prior_rcg_summary or "").strip()

        if (
            self.bridge is not None
            and hasattr(self.bridge, "attach_core_front_door_context")
            and focus_text
            and focus_text.strip()
        ):
            eff_source = source_node_id.strip() or (
                f"@rcg/{self.module_name}"
                if re.match(r"^[A-Za-z0-9_.-]+$", self.module_name)
                else "@rcg/scanner"
            )
            try:
                front_door_scan = self.bridge.attach_core_front_door_context(
                    focus_text,
                    backend=backend,
                    exclude_node_ids=exclude_node_ids,
                    scope_node_id=eff_scope,
                    source_node_id=eff_source,
                )
            except TypeError:
                front_door_scan = self.bridge.attach_core_front_door_context(
                    focus_text,
                    backend=backend,
                    exclude_node_ids=exclude_node_ids,
                )
            merged_prior, collected_latent_ids = _merge_front_door_prior(
                merged_prior,
                collected_latent_ids,
                front_door_scan,
            )

        # Ensure canonical E4b header & caveat when non-empty plain prior text is present
        if merged_prior and not merged_prior.startswith(_PRIOR_NOTES_CANON_HDR):
            merged_prior = f"{_PRIOR_NOTES_CANON_HDR}\n{_PRIOR_NOTES_E4B_CAVEAT}\n{merged_prior}"
        elif merged_prior.startswith(_PRIOR_NOTES_CANON_HDR) and "never silently overwrite" not in merged_prior:
            rest = merged_prior[len(_PRIOR_NOTES_CANON_HDR) :].lstrip("\n")
            merged_prior = f"{_PRIOR_NOTES_CANON_HDR}\n{_PRIOR_NOTES_E4B_CAVEAT}\n{rest}"

        certainty_scores: Dict[str, Dict[str, Any]] = {}
        attention_gains: Dict[str, float] = {}

        for uri, rec_dict in resolved_refs.items():
            cert_dict, gain = _evaluate_certainty(
                uri,
                rec_dict,
                circuit=self.circuit,
                scope_node_id=eff_scope,
            )
            certainty_scores[uri] = cert_dict
            attention_gains[uri] = gain

        for nid in front_door_scan.get("matched_node_ids", ()) or ():
            nid_s = str(nid)
            if not nid_s or nid_s in attention_gains:
                continue
            rec_dict = resolved_refs.get(nid_s) or self._lookup_bridge_node_record(nid_s)
            cert_dict, gain = _evaluate_certainty(
                nid_s,
                rec_dict,
                circuit=self.circuit,
                scope_node_id=eff_scope,
            )
            certainty_scores[nid_s] = cert_dict
            attention_gains[nid_s] = gain

        return CoreFrontDoorBundle(
            resolved_refs=resolved_refs,
            prior_notes_block=merged_prior,
            latent_ids=collected_latent_ids,
            certainty_scores=certainty_scores,
            attention_gains=attention_gains,
            front_door_scan=front_door_scan,
        )

    def _persist_node_write(self, item: Any) -> str:
        node_id = ""
        payload_spec: Dict[str, Any] = {}
        kv_handle: Any = None
        certainty_meta: Optional[Dict[str, Any]] = None

        if isinstance(item, dict):
            node_id = str(item.get("node_id") or item.get("uri") or item.get("id") or "").strip()
            raw_spec = item.get("payload_spec")
            if isinstance(raw_spec, dict):
                payload_spec = dict(raw_spec)
            else:
                payload_spec = {
                    k: v
                    for k, v in item.items()
                    if k not in ("node_id", "uri", "id", "kv_handle", "certainty_meta")
                }
            kv_handle = item.get("kv_handle")
            if isinstance(item.get("certainty_meta"), dict):
                certainty_meta = dict(item["certainty_meta"])
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            node_id = str(item[0] or "").strip()
            raw_spec = item[1]
            payload_spec = dict(raw_spec) if isinstance(raw_spec, dict) else {"value": raw_spec}
            if len(item) >= 3:
                kv_handle = item[2]
            if len(item) >= 4 and isinstance(item[3], dict):
                certainty_meta = dict(item[3])
        else:
            raise ValueError(f"Unsupported node_write entry: {type(item).__name__}")

        uri = normalize_rcg_uri(node_id, field_name="node_writes.node_id")
        record = dict(payload_spec)
        if certainty_meta:
            record.update(certainty_meta)
        if kv_handle is not None:
            if hasattr(kv_handle, "latent_id"):
                record.setdefault("latent_id", str(kv_handle.latent_id))
                record.setdefault("kv_handle_id", str(kv_handle.latent_id))
            elif isinstance(kv_handle, dict) and "latent_id" in kv_handle:
                record.setdefault("latent_id", str(kv_handle["latent_id"]))
                record.setdefault("kv_handle_id", str(kv_handle["latent_id"]))
            else:
                record.setdefault("kv_handle_id", str(kv_handle))

        persisted = False
        for method_name in ("register_rcg_node", "register_node", "upsert_node", "put_node"):
            fn = getattr(self.bridge, method_name, None)
            if callable(fn):
                fn(uri, record)
                persisted = True
                break

        if not persisted:
            for attr_name in ("nodes", "rcg_nodes", "records"):
                container = getattr(self.bridge, attr_name, None)
                if isinstance(container, dict):
                    container[uri] = record
                    persisted = True
                    break

        if not persisted:
            vault = getattr(self.bridge, "vault", None)
            if vault is not None and callable(getattr(vault, "register_node", None)):
                vault.register_node(
                    uri,
                    designation=str(record.get("designation", "node")),
                    anchor_summary=str(record.get("rcg1_spec") or record.get("summary") or uri)[:160],
                    certainty_u=float(record.get("certainty_u", 0.65)),
                )
                persisted = True

        if not persisted:
            raise RuntimeError("Bound bridge does not expose a supported node registration interface")

        if kv_handle is not None:
            handles_map = getattr(self.bridge, "rcg2_handles", None)
            if isinstance(handles_map, dict):
                handles_map[uri] = kv_handle

        return uri

    def _bind_connector_edge(self, edge: Sequence[Any]) -> None:
        if len(edge) < 3:
            raise ValueError("Each connector_edge must have (src_ref, dst_ref, relation_type[, weight])")
        src_ref = str(edge[0])
        dst_ref = str(edge[1])
        relation_type = str(edge[2])
        weight = float(edge[3]) if len(edge) >= 4 else 1.0

        if self.circuit is None:
            return

        for method_name in ("register_edge", "register_node_and_edge", "bind_connector"):
            fn = getattr(self.circuit, method_name, None)
            if callable(fn):
                fn(src_ref, dst_ref, relation_type, weight)
                return

        add_edge_fn = getattr(self.circuit, "add_edge", None)
        if callable(add_edge_fn):
            headers = getattr(self.circuit, "headers", None)
            reg_node_fn = getattr(self.circuit, "register_node", None)
            if isinstance(headers, dict) and callable(reg_node_fn):
                for ep in (src_ref, dst_ref):
                    if ep not in headers:
                        reg_node_fn(ep)
            add_edge_fn(src_ref, dst_ref, relation_type, weight)
            return

        registry = getattr(self.circuit, "connector_registry", None)
        if registry is not None and callable(getattr(registry, "bind", None)):
            registry.bind(relation_type, src_ref, dst_ref, pyramid_weight=weight)
            return

        edges_list = getattr(self.circuit, "edges", None)
        if isinstance(edges_list, list):
            edges_list.append(
                {
                    "src_ref": src_ref,
                    "dst_ref": dst_ref,
                    "relation_type": relation_type,
                    "weight": weight,
                }
            )

    def _resolve_sender_and_liaison(
        self,
        liaison: Optional[str],
    ) -> Tuple[str, Optional[str]]:
        raw = self.module_name.strip().lower()
        if raw in _LIAISON_SENDER_MAP:
            sender_mod, default_liaison = _LIAISON_SENDER_MAP[raw]
            return sender_mod, liaison if liaison is not None else default_liaison
        return self.module_name, liaison

    def commit_and_emit_refs(
        self,
        receiver_module: str,
        target_ref: str,
        relation: str,
        *,
        node_writes: Sequence[Any] = (),
        connector_edges: Sequence[Tuple[str, str, str, float]] = (),
        extra_refs: Sequence[str] = (),
        control_ref: Optional[str] = None,
        propagate: bool = False,
        intent: Optional[str] = None,
        liaison: Optional[str] = None,
        tick: int = 0,
    ) -> RCGReferenceEnvelope:
        """Enforce Write-Before-Send: persist nodes + edges, then emit validated RCGReferenceEnvelope."""
        if self.bridge is None:
            raise RuntimeError("LosslessCore requires a bound TwoRCGBridge to commit_and_emit_refs")

        emitted_refs: List[str] = []
        for item in node_writes:
            emitted_refs.append(self._persist_node_write(item))

        for ref in extra_refs:
            emitted_refs.append(str(ref))

        if self.circuit is not None and connector_edges:
            for edge in connector_edges:
                self._bind_connector_edge(edge)
            if propagate and callable(getattr(self.circuit, "propagate_messages", None)):
                self.circuit.propagate_messages()

        sender_mod, eff_liaison = self._resolve_sender_and_liaison(liaison)
        eff_intent = intent if intent is not None else _DEFAULT_RELATION_TO_INTENT.get(
            relation, "plan_architecture"
        )
        dedup_refs = tuple(dict.fromkeys(emitted_refs))

        env = build_reference_envelope(
            sender_module=sender_mod,
            receiver_module=receiver_module,
            target_ref=target_ref,
            ref_ids=dedup_refs,
            relation=relation,
            intent=eff_intent,
            control_ref=control_ref,
            liaison=eff_liaison,
            tick=tick,
            bridge=self.bridge,
            verify_registered=True,
        )
        return assert_reference_only_envelope(
            env,
            bridge=self.bridge,
            verify_registered=True,
        )


__all__ = [
    "CoreFrontDoorBundle",
    "LosslessCore",
    "annotate_slot_certainty_directive",
    "certainty_to_attention_gain",
    "_evaluate_certainty",
]
