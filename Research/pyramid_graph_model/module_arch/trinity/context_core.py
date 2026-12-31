"""Dormant-until-needed context Trinity core (`ContextCore`) with certainty-weighted surfacing."""

from __future__ import annotations

import math
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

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

from ..core import (
    CoreFrontDoorBundle,
    LosslessCore,
    _evaluate_certainty,
    annotate_slot_certainty_directive,
)
from .state_core import _append_unique_ordered

_CONTEXT_EDGE_TYPES: FrozenSet[str] = frozenset(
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
            rec_copy = dict(rec)
            bundle.resolved_refs[ref_id] = rec_copy
            cert_report, gain = _evaluate_certainty(
                ref_id,
                rec_copy,
                circuit=self.circuit,
                scope_node_id=scope_node_id,
            )
            bundle.certainty_scores.setdefault(ref_id, cert_report)
            bundle.attention_gains.setdefault(ref_id, gain)
            if not bool(rec_copy.get("falsified")) and str(rec_copy.get("status") or "").lower() != "falsified":
                for lid in _extract_record_latent_ids(rec_copy):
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

        # Safely dereference extra neighborhood / received_context refs without failing on optional neighbors.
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
                cert_report, gain = _evaluate_certainty(
                    ref_id,
                    rec,
                    circuit=self.circuit,
                    scope_node_id=scope_node_id,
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
                    bundle.certainty_scores.get(ref_id, {}),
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


__all__ = ["ContextCore"]
