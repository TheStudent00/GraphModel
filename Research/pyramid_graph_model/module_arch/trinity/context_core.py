"""Dormant-until-needed context Trinity core (`ContextCore`) with certainty-weighted surfacing."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    from Research.pyramid_graph_model.protocol.dereference_and_validation import (
        assert_reference_only_envelope,
    )
    from Research.pyramid_graph_model.protocol.reference_envelope import normalize_rcg_uri
except ImportError:  # pragma: no cover - local package root fallback
    from protocol.dereference_and_validation import (  # type: ignore[import-not-found]
        assert_reference_only_envelope,
    )
    from protocol.reference_envelope import normalize_rcg_uri  # type: ignore[import-not-found]

try:
    from Research.pyramid_graph_model import rcg_input_certainty as _ric  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - standalone fallback
    _ric = None  # type: ignore[assignment]

from ..core import CoreFrontDoorBundle, LosslessCore
from .state_core import _append_unique_ordered, _assert_lexical_purity

_CONTEXT_EDGE_TYPES: FrozenSetLike = frozenset(
    {
        "depends_on",
        "specifies",
        "data_for",
        "conflicts_with",
        "blames_sub_node",
        "co_node_of",
    }
) if False else frozenset(
    {
        "depends_on",
        "specifies",
        "data_for",
        "conflicts_with",
        "blames_sub_node",
        "co_node_of",
    }
)
_IDLE_CONTEXT_SENTINEL = "Context: active."
_RUNG0_KINDS = frozenset(
    {
        "lab_counterexample",
        "failure_witness",
        "spec_axiom",
        "solver_proven_solution",
    }
)


def _has_non_empty_received_context(entry: Any) -> bool:
    """Return True when a `received_context[target_ref]` entry contains substantive signals."""
    if not entry:
        return False
    if isinstance(entry, dict):
        return any(bool(v) for v in entry.values())
    return True


def _edge_endpoints_and_type(edge: Any) -> Tuple[str, str, str]:
    """Normalize dict or object edge records into `(src, dst, rel_type)`."""
    if isinstance(edge, dict):
        src = str(edge.get("src_id") or edge.get("source") or edge.get("from_ref") or "")
        dst = str(edge.get("dst_id") or edge.get("target") or edge.get("to_ref") or "")
        rel = str(edge.get("edge_type") or edge.get("relation") or edge.get("relation_type") or "")
        return src, dst, rel
    src = str(getattr(edge, "src_id", "") or getattr(edge, "source", "") or "")
    dst = str(getattr(edge, "dst_id", "") or getattr(edge, "target", "") or "")
    rel = str(getattr(edge, "edge_type", "") or getattr(edge, "relation", "") or "")
    return src, dst, rel


def _extract_circuit_1hop_neighbors(circuit: Any, target_ref: str) -> List[str]:
    """Return deduplicated 1-hop context neighbor `@rcg/...` refs incident to `target_ref`."""
    if circuit is None or not target_ref:
        return []
    raw_edges: List[Any] = []
    for method_name in ("get_incident_edges", "get_edges", "edges_for"):
        getter = getattr(circuit, method_name, None)
        if callable(getter):
            raw_edges.extend(getter(target_ref) or ())
            break
    else:
        edges_attr = getattr(circuit, "edges", None)
        if isinstance(edges_attr, (list, tuple)):
            raw_edges.extend(edges_attr)

    neighbors: List[str] = []
    seen: Set[str] = set()
    for edge in raw_edges:
        src, dst, rel = _edge_endpoints_and_type(edge)
        if rel not in _CONTEXT_EDGE_TYPES:
            continue
        other = ""
        if src == target_ref and dst:
            other = dst
        elif dst == target_ref and src:
            other = src
        if other and other != target_ref and other not in seen:
            seen.add(other)
            neighbors.append(other)
    return neighbors


def _extract_refs_from_received_context(rcvd: Any) -> Tuple[List[str], List[str], int]:
    """Extract `@rcg/...` references, human-readable lines, and item count from `received_context`."""
    refs: List[str] = []
    lines: List[str] = []
    seen_refs: Set[str] = set()

    def _maybe_add_ref(val: Any) -> None:
        if isinstance(val, str) and val.startswith("@rcg/") and val not in seen_refs:
            seen_refs.add(val)
            refs.append(val)

    if not _has_non_empty_received_context(rcvd):
        return refs, lines, 0

    if isinstance(rcvd, (list, tuple)):
        for item in rcvd:
            if isinstance(item, str):
                _maybe_add_ref(item)
                lines.append(item)
            elif isinstance(item, dict):
                for key in ("ref_id", "node_id", "source_ref", "target_ref", "uri"):
                    _maybe_add_ref(item.get(key))
                for key in ("upstream_refs", "source_nodes", "refs", "ref_ids"):
                    seq = item.get(key)
                    if isinstance(seq, (list, tuple)):
                        for sub in seq:
                            _maybe_add_ref(sub)
                summary = str(item.get("summary") or item.get("note") or item.get("text") or "").strip()
                if summary:
                    lines.append(summary)
                elif item:
                    lines.append(", ".join(f"{k}={v}" for k, v in item.items()))
        return refs, lines, len(rcvd)

    if isinstance(rcvd, dict):
        count = 0
        for key, val in rcvd.items():
            if isinstance(val, (list, tuple)):
                count += len(val)
                for sub in val:
                    _maybe_add_ref(sub)
                if val:
                    lines.append(f"{key}: " + ", ".join(str(x) for x in val))
            elif val:
                count += 1
                _maybe_add_ref(val)
                lines.append(f"{key}: {val}")
        return refs, lines, max(1, count)

    _maybe_add_ref(rcvd)
    lines.append(str(rcvd))
    return refs, lines, 1


def _extract_record_text(ref_id: str, rec: Dict[str, Any]) -> str:
    """Render concise plain-English text for a dereferenced `@rcg/...` node record."""
    for key in ("rcg1_spec", "summary", "definition", "text", "content", "anchor_summary"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return f"{ref_id}: {val.strip()}"
    if rec.get("term") and rec.get("definition"):
        return f"{ref_id} ({rec['term']}): {rec['definition']}"
    return ref_id


def _extract_record_latent_ids(rec: Dict[str, Any]) -> List[str]:
    """Extract live KV handle IDs from a dereferenced node record."""
    out: List[str] = []
    for key in ("kv_handle_id", "latent_id"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip() and val not in out:
            out.append(val.strip())
    lids = rec.get("latent_ids")
    if isinstance(lids, (list, tuple)):
        for lid in lids:
            if isinstance(lid, str) and lid.strip() and lid not in out:
                out.append(lid.strip())
    return out


def _is_rung0_record(rec: Dict[str, Any]) -> bool:
    """Return True when a node record represents a verified Rung 0 empirical witness or axiom."""
    if bool(rec.get("verified_rung0")) or bool(rec.get("is_sacred_rung0")):
        return True
    if rec.get("rung_band") == 0:
        return True
    if str(rec.get("direct_tier") or "") == "PROVEN_OBSERVATION":
        return True
    if str(rec.get("source_kind") or "") in _RUNG0_KINDS:
        return True
    cert_u = rec.get("certainty_u", rec.get("certainty", 0.0))
    try:
        return float(cert_u) >= 0.90 and not bool(rec.get("disputed")) and not bool(rec.get("stale"))
    except (TypeError, ValueError):
        return False


def _is_conflict_record(ref_id: str, rec: Dict[str, Any]) -> bool:
    """Return True when a reference or record represents an active conflict."""
    if ref_id.startswith("@rcg/conflict/"):
        return True
    if str(rec.get("kind") or "").lower() == "conflict":
        return True
    return bool(rec.get("is_conflict"))


def _score_extra_record_certainty(
    ref_id: str,
    rec: Dict[str, Any],
    *,
    scope_node_id: str,
) -> Tuple[float, Dict[str, Any]]:
    """Compute finite positive `attention_gain_v1` and certainty report for an extra record."""
    if bool(rec.get("falsified")) or str(rec.get("status") or "").lower() == "falsified":
        return 0.10, {
            "source_kind": str(rec.get("source_kind") or "falsified_prior"),
            "direct_tier": "SOLVER_REFUTED",
            "scope_tier": "VERIFIED_LOCAL_SCOPE",
            "freshness_tier": "FRESH_CURRENT_EPOCH",
            "polarity_tier": "HARD_VETO_ONLY",
            "rung_band": 3,
            "attention_gain": 0.10,
        }

    is_stale = bool(rec.get("stale")) or bool(rec.get("upstream_contract_changed")) or (
        str(rec.get("freshness_tier") or "") == "STALE_UPSTREAM_CONTRACT_CHANGED"
    )
    is_disputed = bool(rec.get("disputed")) or bool(rec.get("needs_verification"))
    rec_scope = str(rec.get("scope_node_id") or "@rcg/global").strip() or "@rcg/global"
    scope_conflict = bool(rec.get("scope_override_conflict")) or (
        rec_scope != "@rcg/global" and scope_node_id != "@rcg/global" and rec_scope != scope_node_id
    )

    if rec.get("attention_gain") is not None and not (is_stale or is_disputed or scope_conflict):
        gain = max(0.05, float(rec["attention_gain"]))
    else:
        source_kind = str(rec.get("source_kind") or "")
        if not source_kind:
            kind = str(rec.get("kind") or "").lower()
            if _is_rung0_record(rec):
                source_kind = "spec_axiom"
            elif kind == "glossary":
                source_kind = "spec_axiom"
            elif kind in ("code", "test", "verdict"):
                source_kind = "callable_profile"
            else:
                source_kind = "unverified_context"
        certainty_u = float(rec.get("certainty_u", rec.get("certainty", 0.55 if source_kind != "spec_axiom" else 0.92)))
        if _ric is not None:
            report = _ric.evaluate_multi_axis_input_certainty(
                source_kind,
                source_node_id=ref_id,
                focal_node_id=ref_id,
                verified_rung0=_is_rung0_record(rec),
                is_spec_locked=(source_kind == "spec_axiom"),
                statement_text=str(rec.get("rcg1_spec") or rec.get("summary") or rec.get("definition") or ""),
                scope_override_conflict=scope_conflict,
                upstream_contract_changed=is_stale,
            )
            gain = float(report.attention_gain)
            if is_disputed:
                gain = min(gain, 0.42)
            if not is_stale and not is_disputed and not scope_conflict:
                gain = max(gain, 0.25 + 1.75 * max(0.0, min(1.0, certainty_u)))
            return round(max(0.05, gain), 4), {
                "source_kind": report.source_kind,
                "direct_tier": report.direct_tier,
                "scope_tier": report.scope_tier,
                "freshness_tier": report.freshness_tier,
                "polarity_tier": report.polarity_tier,
                "rung_band": 0 if _is_rung0_record(rec) else int(report.rung_band),
                "attention_gain": round(max(0.05, gain), 4),
            }
        gain = 0.25 + 1.75 * max(0.0, min(1.0, certainty_u))
        if _is_rung0_record(rec):
            gain = max(1.95, gain)
        if scope_conflict:
            gain = min(gain, 0.32)
        elif is_stale:
            gain = min(gain, 0.55)
        elif is_disputed:
            gain = min(gain, 0.42)

    gain = round(max(0.05, float(gain)), 4)
    if not math.isfinite(gain):
        gain = 0.5
    rung = 0 if _is_rung0_record(rec) else (3 if (is_stale or is_disputed or scope_conflict) else 1)
    return gain, {
        "source_kind": str(rec.get("source_kind") or rec.get("kind") or "unverified_context"),
        "direct_tier": "PROVEN_OBSERVATION" if rung == 0 else "TESTED_PARTIAL",
        "scope_tier": "LOCAL_CONTRACT_OVERRIDDEN" if scope_conflict else "VERIFIED_LOCAL_SCOPE",
        "freshness_tier": "STALE_UPSTREAM_CONTRACT_CHANGED" if is_stale else "FRESH_CURRENT_EPOCH",
        "polarity_tier": "CONSTRUCTIVE_PRESCRIPTION",
        "rung_band": rung,
        "attention_gain": gain,
    }


def annotate_slot_certainty_directive(
    raw_text: str,
    *,
    certainty_report: Optional[Dict[str, Any]] = None,
    focal_node_id: str = "",
) -> str:
    """Wrap a context slot with an idempotent plain-English reliability label."""
    text = str(raw_text or "").strip()
    if not text:
        return ""
    if text.startswith("[") and "\n" in text:
        first_line = text.splitlines()[0].strip()
        if first_line.endswith("]") and any(
            tok in first_line
            for tok in (
                "Verified",
                "Partially verified",
                "Stale note",
                "Note (overridden",
                "Contract from",
                "Unverified note",
            )
        ):
            return text

    rep = certainty_report or {}
    if rep.get("scope_tier") == "LOCAL_CONTRACT_OVERRIDDEN":
        label = "Note (overridden by local rule — do not apply here)"
    elif rep.get("freshness_tier") == "STALE_UPSTREAM_CONTRACT_CHANGED":
        label = "Stale note (upstream rule changed — verify before using)"
    elif rep.get("polarity_tier") in ("HARD_VETO_ONLY", "FALSIFYING_COUNTEREXAMPLE_VETO"):
        label = "Verified failure (fix this bug — do not copy error output)"
    elif rep.get("rung_band") == 0 or rep.get("direct_tier") == "PROVEN_OBSERVATION":
        label = "Verified specification rule"
    elif rep.get("direct_tier") == "TESTED_PARTIAL":
        label = "Partially verified result"
    else:
        label = "Unverified note (rough hint only)"

    _assert_lexical_purity(label, context_label="annotate_slot_certainty_directive")
    return f"[{label}]\n{text}"


class ContextCore(LosslessCore):
    """Dormant-until-needed context subclass of `LosslessCore` (`local_depth=0`, `pyramid_basis='2d'`)."""

    def __init__(
        self,
        module_name: str,
        section_size: int = 480,
        overlap_ratio: float = 0.5,
        recurrent_steps: int = 4,
        bridge: Any = None,
        circuit: Any = None,
        allow_llm: bool = True,
        max_active_neighbors: int = 16,
    ) -> None:
        super().__init__(
            module_name=module_name,
            core_role="context",
            section_size=max(320, int(section_size)),
            local_depth=0,
            overlap_ratio=overlap_ratio,
            pyramid_basis="2d",
            recurrent_steps=recurrent_steps,
            bridge=bridge,
            circuit=circuit,
            allow_llm=allow_llm,
        )
        self.is_dormant: bool = True
        self.last_activated_refs: List[str] = []
        self.awake_steps: int = 0
        self.dormant_steps: int = 0
        self.max_active_neighbors: int = max(1, int(max_active_neighbors))

    def should_activate(
        self,
        *,
        target_ref: str = "",
        context_text: str = "",
        prior_rcg_summary: str = "",
        prior_latent_ids: Sequence[str] = (),
        context_refs: Sequence[str] = (),
        force_activate: bool = False,
    ) -> bool:
        """Return True only when priors, `received_context`, `context_refs`, or 1-hop RCG signals exist."""
        if not self.allow_llm:
            return False
        if force_activate:
            return True
        if str(prior_rcg_summary or "").strip() or len(prior_latent_ids) > 0:
            return True
        if len(context_refs) > 0:
            return True
        ctx_stripped = str(context_text or "").strip()
        if ctx_stripped and ctx_stripped != _IDLE_CONTEXT_SENTINEL:
            return True
        if self.circuit is not None and target_ref:
            rcvd_map = getattr(self.circuit, "received_context", None)
            if isinstance(rcvd_map, dict) and _has_non_empty_received_context(rcvd_map.get(target_ref)):
                return True
            if _extract_circuit_1hop_neighbors(self.circuit, target_ref):
                return True
        return False

    def _safe_dereference_extra_refs(
        self,
        refs: Sequence[str],
        bundle: CoreFrontDoorBundle,
        *,
        scope_node_id: str,
    ) -> None:
        """Safely resolve extra neighborhood/context refs without failing on optional neighbors."""
        if self.bridge is None or not refs:
            return
        missing = [r for r in refs if r not in bundle.resolved_refs]
        if not missing:
            return
        deref_fn = getattr(self.bridge, "dereference_rcg_refs", None)
        if not callable(deref_fn):
            return
        try:
            raw = deref_fn(missing)
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        resolved_map = raw.get("resolved_refs") if isinstance(raw.get("resolved_refs"), dict) else raw
        for ref_id in missing:
            rec = resolved_map.get(ref_id)
            if not isinstance(rec, dict):
                continue
            bundle.resolved_refs[ref_id] = dict(rec)
            gain, cert_report = _score_extra_record_certainty(
                ref_id, rec, scope_node_id=scope_node_id
            )
            bundle.certainty_scores.setdefault(ref_id, cert_report)
            bundle.attention_gains.setdefault(ref_id, gain)
            if not bool(rec.get("falsified")) and str(rec.get("status") or "").lower() != "falsified":
                for lid in _extract_record_latent_ids(rec):
                    if lid not in bundle.latent_ids:
                        bundle.latent_ids.append(lid)

    def _select_capped_refs(
        self,
        candidate_refs: Sequence[str],
        bundle: CoreFrontDoorBundle,
    ) -> List[str]:
        """Cap high fan-in neighborhoods while preserving all `Rung 0` witnesses and conflicts."""
        unique_refs = _append_unique_ordered((), candidate_refs)
        if not unique_refs:
            return []

        def _gain_key(ref_id: str) -> Tuple[float, str]:
            return (-float(bundle.attention_gains.get(ref_id, 0.5)), ref_id)

        if len(unique_refs) <= self.max_active_neighbors:
            return sorted(unique_refs, key=_gain_key)

        mandatory: List[str] = []
        optional: List[str] = []
        for ref_id in unique_refs:
            rec = bundle.resolved_refs.get(ref_id, {})
            cert = bundle.certainty_scores.get(ref_id, {})
            is_rung0 = _is_rung0_record(rec) or cert.get("rung_band") == 0 or (
                cert.get("direct_tier") == "PROVEN_OBSERVATION"
            )
            is_conflict = _is_conflict_record(ref_id, rec)
            if is_rung0 or is_conflict:
                mandatory.append(ref_id)
            else:
                optional.append(ref_id)

        mandatory.sort(key=_gain_key)
        optional.sort(key=_gain_key)
        remaining = max(0, self.max_active_neighbors - len(mandatory))
        return mandatory + optional[:remaining]

    def activate_rcg_context(
        self,
        backend: Any,
        *,
        target_ref: str = "",
        context_text: str = "",
        envelope: Optional[Any] = None,
        prior_rcg_summary: str = "",
        prior_latent_ids: Sequence[str] = (),
        context_refs: Sequence[str] = (),
        scope_node_id: str = "@rcg/global",
        force_activate: bool = False,
        _skip_front_door_scan: bool = False,
    ) -> Dict[str, Any]:
        """Wake on demand, score certainty gains, cap fan-in safely, and digest context KV handles."""
        validated_env = None
        if envelope is not None:
            validated_env = assert_reference_only_envelope(
                envelope, bridge=None, verify_registered=False
            )
            if not target_ref:
                target_ref = validated_env.target_ref
            if not context_refs:
                context_refs = validated_env.ref_ids

        eff_target_ref = str(target_ref or "").strip()
        if eff_target_ref:
            eff_target_ref = normalize_rcg_uri(eff_target_ref, field_name="target_ref")
        eff_context_refs = [
            normalize_rcg_uri(r, field_name="context_refs") for r in context_refs
        ]

        if (
            not self.allow_llm
            or backend is None
            or not self.should_activate(
                target_ref=eff_target_ref,
                context_text=context_text,
                prior_rcg_summary=prior_rcg_summary,
                prior_latent_ids=prior_latent_ids,
                context_refs=eff_context_refs,
                force_activate=force_activate,
            )
        ):
            self.is_dormant = True
            self.dormant_steps += 1
            self.last_activated_refs = []
            return {
                "dormant": True,
                "pyramid_result": None,
                "latent_ids": [],
                "attention_gains": {},
                "prior_notes_block": "",
                "received_context_count": 0,
            }

        # Collect 1-hop circuit neighborhood and propagated circuit.received_context.
        neighbor_refs = _extract_circuit_1hop_neighbors(self.circuit, eff_target_ref)
        rcvd_raw = (
            getattr(self.circuit, "received_context", {}).get(eff_target_ref, [])
            if (self.circuit is not None and eff_target_ref)
            else []
        )
        rcvd_refs, rcvd_lines, rcvd_count = _extract_refs_from_received_context(rcvd_raw)

        scan_focus = "" if _skip_front_door_scan else str(context_text or "")
        bundle = self.attach_front_door_and_gains(
            scan_focus,
            backend,
            envelope=validated_env,
            prior_rcg_summary=prior_rcg_summary,
            prior_latent_ids=prior_latent_ids,
            scope_node_id=scope_node_id,
            strict_refs=True,
        )

        # Ensure every explicit/neighbor/received_context ref is safely dereferenced & scored.
        extra_candidates = _append_unique_ordered(
            (),
            (
                *(r for r in eff_context_refs),
                *neighbor_refs,
                *rcvd_refs,
                *(([eff_target_ref] if eff_target_ref else [])),
            ),
        )
        self._safe_dereference_extra_refs(extra_candidates, bundle, scope_node_id=scope_node_id)

        # Ensure every resolved ref has a positive finite attention_gain_v1 score.
        for ref_id, rec in list(bundle.resolved_refs.items()):
            if ref_id not in bundle.attention_gains or not math.isfinite(float(bundle.attention_gains[ref_id])):
                gain, cert_report = _score_extra_record_certainty(
                    ref_id, rec, scope_node_id=scope_node_id
                )
                bundle.certainty_scores.setdefault(ref_id, cert_report)
                bundle.attention_gains[ref_id] = gain

        all_candidate_refs = _append_unique_ordered(
            extra_candidates,
            list(bundle.resolved_refs.keys()),
        )
        selected_refs = self._select_capped_refs(all_candidate_refs, bundle)

        # Annotate certainty-ordered slots cleanly.
        slot_blocks: List[str] = []
        selected_lids: List[str] = list(bundle.latent_ids)
        for ref_id in selected_refs:
            rec = bundle.resolved_refs.get(ref_id)
            if rec is not None:
                raw_slot = _extract_record_text(ref_id, rec)
                annotated = annotate_slot_certainty_directive(
                    raw_slot,
                    certainty_report=bundle.certainty_scores.get(ref_id),
                    focal_node_id=eff_target_ref or ref_id,
                )
                if annotated:
                    slot_blocks.append(annotated)
                if not bool(rec.get("falsified")) and str(rec.get("status") or "").lower() != "falsified":
                    for lid in _extract_record_latent_ids(rec):
                        if lid not in selected_lids:
                            selected_lids.append(lid)

        if rcvd_lines:
            slot_blocks.append("Propagated Context:\n" + "\n".join(rcvd_lines))

        ctx_stripped = str(context_text or "").strip()
        if ctx_stripped and ctx_stripped != _IDLE_CONTEXT_SENTINEL:
            slot_blocks.append(ctx_stripped)

        assembled_text = "\n\n".join(slot_blocks) if slot_blocks else _IDLE_CONTEXT_SENTINEL
        ctx_res = self.pyramid.forward(
            assembled_text,
            backend,
            prior_rcg_summary=bundle.prior_notes_block,
            prior_latent_ids=selected_lids,
            bridge=None,
        )

        self.is_dormant = False
        self.awake_steps += 1
        self.last_activated_refs = list(selected_refs)

        return {
            "dormant": False,
            "pyramid_result": ctx_res,
            "latent_ids": list(selected_lids),
            "attention_gains": {k: float(v) for k, v in bundle.attention_gains.items()},
            "prior_notes_block": bundle.prior_notes_block,
            "received_context_count": rcvd_count,
        }


__all__ = ["ContextCore", "annotate_slot_certainty_directive"]
