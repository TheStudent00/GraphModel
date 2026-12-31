"""Zero-LLM envelope validator, O(1) Dereference-on-Read gateway, router, and auditor.

Implements Pillar 1 (`communication_protocol.dereference_and_validation`, `[0_5_1_1]`):
- `assert_reference_only_envelope`: strict zero-LLM boundary guard
- `DereferencedEnvelopeBundle` & `dereference_envelope_bundle`: O(1) Hub dereferencer
- `DEFAULT_CONTACTS`, `ChronologyInertGate`, `MindLogisticsBus`: atomic reference router
- `audit_envelope_transcript`: zero-LLM transcript & outer-door compliance auditor
"""

from __future__ import annotations

import inspect
import json
import math
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple, Union

from .reference_envelope import (
    ALLOWED_ENVELOPE_INTENTS,
    ALLOWED_ENVELOPE_RELATIONS,
    ALLOWED_M2_LIAISONS,
    CANONICAL_MODULES,
    ETA_FIREWALL_VIOLATION,
    FORBIDDEN_PAYLOAD_KEY,
    FORBIDDEN_PAYLOAD_KEYS,
    INVALID_INTENT,
    INVALID_LIAISON,
    INVALID_MODULE_ID,
    INVALID_RCG_URI,
    INVALID_RELATION,
    NON_ENVELOPE_OBJECT,
    OUTER_DOOR_MISUSE,
    TRANSCRIPT_LEAK,
    UNREGISTERED_RCG_REF,
    RCGReferenceEnvelope,
    ReferenceOnlyViolationError,
    _ETA_REF_SEGMENT_RE,
    _INTENT_RE,
    normalize_module_id,
    normalize_rcg_uri,
    strip_eta_from_payload,
)


# ---------------------------------------------------------------------------
# Strict Boundary Validator
# ---------------------------------------------------------------------------


def assert_reference_only_envelope(
    envelope: Any,
    *,
    bridge: Optional[Any] = None,
    verify_registered: bool = True,
    outer_door_context: Optional[str] = None,
) -> RCGReferenceEnvelope:
    """Validate that a handoff is a strict, registered, ETA-safe RCGReferenceEnvelope."""
    if outer_door_context is not None and outer_door_context not in ("m1_entry", "m5_exit"):
        raise ReferenceOnlyViolationError(
            f"Unauthorized outer door context: {outer_door_context!r}",
            violation_code=OUTER_DOOR_MISUSE,
            offending_field="outer_door_context",
            offending_value_preview=repr(outer_door_context),
        )

    if isinstance(envelope, dict):
        for key in envelope.keys():
            if key in FORBIDDEN_PAYLOAD_KEYS:
                raise ReferenceOnlyViolationError(
                    f"Raw dict contains forbidden payload key {key!r}",
                    violation_code=FORBIDDEN_PAYLOAD_KEY,
                    offending_field=str(key),
                    offending_value_preview=repr(envelope[key])[:80],
                    envelope_id=str(envelope.get("envelope_id", "")),
                )
        raise ReferenceOnlyViolationError(
            "Raw dict cannot cross internal module boundary; reconstruct via RCGReferenceEnvelope.from_audit_dict",
            violation_code=NON_ENVELOPE_OBJECT,
            offending_field="envelope",
            offending_value_preview="dict",
            envelope_id=str(envelope.get("envelope_id", "")),
        )

    if not isinstance(envelope, RCGReferenceEnvelope):
        raise ReferenceOnlyViolationError(
            f"Expected RCGReferenceEnvelope, got {type(envelope).__name__}",
            violation_code=NON_ENVELOPE_OBJECT,
            offending_field="envelope",
            offending_value_preview=type(envelope).__name__,
        )

    if not isinstance(envelope.envelope_id, str) or not envelope.envelope_id.strip():
        raise ReferenceOnlyViolationError(
            "envelope_id must be a non-empty string",
            violation_code=NON_ENVELOPE_OBJECT,
            offending_field="envelope_id",
            offending_value_preview=repr(envelope.envelope_id),
        )

    if envelope.sender_module not in CANONICAL_MODULES:
        raise ReferenceOnlyViolationError(
            f"Invalid canonical sender_module: {envelope.sender_module!r}",
            violation_code=INVALID_MODULE_ID,
            offending_field="sender_module",
            offending_value_preview=repr(envelope.sender_module),
            envelope_id=envelope.envelope_id,
        )

    if envelope.receiver_module not in CANONICAL_MODULES:
        raise ReferenceOnlyViolationError(
            f"Invalid canonical receiver_module: {envelope.receiver_module!r}",
            violation_code=INVALID_MODULE_ID,
            offending_field="receiver_module",
            offending_value_preview=repr(envelope.receiver_module),
            envelope_id=envelope.envelope_id,
            sender_module=envelope.sender_module,
        )

    if envelope.relation not in ALLOWED_ENVELOPE_RELATIONS:
        raise ReferenceOnlyViolationError(
            f"Invalid relation: {envelope.relation!r}",
            violation_code=INVALID_RELATION,
            offending_field="relation",
            offending_value_preview=repr(envelope.relation),
            envelope_id=envelope.envelope_id,
            sender_module=envelope.sender_module,
            receiver_module=envelope.receiver_module,
        )

    if (
        not isinstance(envelope.intent, str)
        or envelope.intent not in ALLOWED_ENVELOPE_INTENTS
        or not _INTENT_RE.fullmatch(envelope.intent)
    ):
        raise ReferenceOnlyViolationError(
            f"Invalid intent: {envelope.intent!r}",
            violation_code=INVALID_INTENT,
            offending_field="intent",
            offending_value_preview=repr(envelope.intent),
            envelope_id=envelope.envelope_id,
            sender_module=envelope.sender_module,
            receiver_module=envelope.receiver_module,
        )

    if envelope.liaison is not None:
        if (
            envelope.sender_module != "operations_coordinating"
            or envelope.liaison not in ALLOWED_M2_LIAISONS
        ):
            raise ReferenceOnlyViolationError(
                f"Invalid liaison {envelope.liaison!r} for sender {envelope.sender_module!r}",
                violation_code=INVALID_LIAISON,
                offending_field="liaison",
                offending_value_preview=repr(envelope.liaison),
                envelope_id=envelope.envelope_id,
                sender_module=envelope.sender_module,
                receiver_module=envelope.receiver_module,
            )

    norm_sender_ref = normalize_rcg_uri(envelope.sender_ref, field_name="sender_ref")
    if not (
        norm_sender_ref.startswith("@rcg/module/")
        or norm_sender_ref.startswith("@rcg/liaison/")
    ):
        raise ReferenceOnlyViolationError(
            "sender_ref must start with @rcg/module/ or @rcg/liaison/",
            violation_code=INVALID_RCG_URI,
            offending_field="sender_ref",
            offending_value_preview=norm_sender_ref,
            envelope_id=envelope.envelope_id,
            sender_module=envelope.sender_module,
            receiver_module=envelope.receiver_module,
        )

    norm_receiver_ref = normalize_rcg_uri(envelope.receiver_ref, field_name="receiver_ref")
    if not (
        norm_receiver_ref.startswith("@rcg/module/")
        or norm_receiver_ref.startswith("@rcg/liaison/")
    ):
        raise ReferenceOnlyViolationError(
            "receiver_ref must start with @rcg/module/ or @rcg/liaison/",
            violation_code=INVALID_RCG_URI,
            offending_field="receiver_ref",
            offending_value_preview=norm_receiver_ref,
            envelope_id=envelope.envelope_id,
            sender_module=envelope.sender_module,
            receiver_module=envelope.receiver_module,
        )

    normalize_rcg_uri(envelope.target_ref, field_name="target_ref")

    if not isinstance(envelope.ref_ids, tuple):
        raise ReferenceOnlyViolationError(
            "ref_ids must be a tuple",
            violation_code=INVALID_RCG_URI,
            offending_field="ref_ids",
            offending_value_preview=type(envelope.ref_ids).__name__,
            envelope_id=envelope.envelope_id,
            sender_module=envelope.sender_module,
            receiver_module=envelope.receiver_module,
        )
    for ref in envelope.ref_ids:
        normalize_rcg_uri(ref, field_name="ref_ids")

    if envelope.control_ref is not None:
        norm_control_ref = normalize_rcg_uri(envelope.control_ref, field_name="control_ref")
        if not norm_control_ref.startswith("@rcg/ops/"):
            raise ReferenceOnlyViolationError(
                "control_ref must start with @rcg/ops/",
                violation_code=INVALID_RCG_URI,
                offending_field="control_ref",
                offending_value_preview=norm_control_ref,
                envelope_id=envelope.envelope_id,
                sender_module=envelope.sender_module,
                receiver_module=envelope.receiver_module,
            )

    if envelope.receiver_module == "code_builder":
        if _ETA_REF_SEGMENT_RE.search(envelope.target_ref):
            raise ReferenceOnlyViolationError(
                "M3 ETA firewall violated by target_ref",
                violation_code=ETA_FIREWALL_VIOLATION,
                offending_field="target_ref",
                offending_value_preview=envelope.target_ref,
                envelope_id=envelope.envelope_id,
                sender_module=envelope.sender_module,
                receiver_module=envelope.receiver_module,
            )
        for ref in envelope.ref_ids:
            if _ETA_REF_SEGMENT_RE.search(ref):
                raise ReferenceOnlyViolationError(
                    "M3 ETA firewall violated by ref_ids",
                    violation_code=ETA_FIREWALL_VIOLATION,
                    offending_field="ref_ids",
                    offending_value_preview=ref,
                    envelope_id=envelope.envelope_id,
                    sender_module=envelope.sender_module,
                    receiver_module=envelope.receiver_module,
                )
        if envelope.control_ref is not None and _ETA_REF_SEGMENT_RE.search(envelope.control_ref):
            raise ReferenceOnlyViolationError(
                "M3 ETA firewall violated by control_ref",
                violation_code=ETA_FIREWALL_VIOLATION,
                offending_field="control_ref",
                offending_value_preview=envelope.control_ref,
                envelope_id=envelope.envelope_id,
                sender_module=envelope.sender_module,
                receiver_module=envelope.receiver_module,
            )

    if bridge is not None and verify_registered:
        refs_to_check = envelope.all_refs(include_control=True, include_endpoints=False)
        if hasattr(bridge, "has_rcg_ref") and callable(bridge.has_rcg_ref):
            for uri in refs_to_check:
                if not bridge.has_rcg_ref(uri):
                    field = (
                        "target_ref"
                        if uri == envelope.target_ref
                        else ("control_ref" if uri == envelope.control_ref else "ref_ids")
                    )
                    raise ReferenceOnlyViolationError(
                        f"Unregistered RCG URI in Hub: {uri}",
                        violation_code=UNREGISTERED_RCG_REF,
                        offending_field=field,
                        offending_value_preview=uri,
                        envelope_id=envelope.envelope_id,
                        sender_module=envelope.sender_module,
                        receiver_module=envelope.receiver_module,
                    )
        elif hasattr(bridge, "dereference_rcg_refs") and callable(bridge.dereference_rcg_refs):
            resolved = bridge.dereference_rcg_refs(refs_to_check)
            for uri in refs_to_check:
                if uri not in resolved or resolved[uri] is None:
                    field = (
                        "target_ref"
                        if uri == envelope.target_ref
                        else ("control_ref" if uri == envelope.control_ref else "ref_ids")
                    )
                    raise ReferenceOnlyViolationError(
                        f"Unregistered RCG URI in Hub: {uri}",
                        violation_code=UNREGISTERED_RCG_REF,
                        offending_field=field,
                        offending_value_preview=uri,
                        envelope_id=envelope.envelope_id,
                        sender_module=envelope.sender_module,
                        receiver_module=envelope.receiver_module,
                    )

    return envelope


# ---------------------------------------------------------------------------
# O(1) Dereference-on-Read Bundle & Gateway
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DereferencedEnvelopeBundle:
    """Immutable local read-view of Hub records, connectors, context, and gains."""

    envelope: RCGReferenceEnvelope
    target_record: Dict[str, Any]
    referenced_records: Dict[str, Dict[str, Any]]
    neighborhood_edges: Tuple[Dict[str, Any], ...]
    propagated_context: Dict[str, Any]
    attention_gains: Dict[str, float]
    control_state: Optional[Dict[str, Any]] = None
    dereference_latency_ms: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.neighborhood_edges, tuple):
            object.__setattr__(self, "neighborhood_edges", tuple(self.neighborhood_edges))


def _extract_neighborhood_edges(bridge: Any, target_ref: str) -> Tuple[Dict[str, Any], ...]:
    """Read 1-hop typed RCGConnector bindings, preferring lookup_bindings_for_uri first."""
    registry = getattr(bridge, "connector_registry", None)
    if registry is None:
        return ()

    raw_edges: Any = ()
    if hasattr(registry, "lookup_bindings_for_uri") and callable(
        registry.lookup_bindings_for_uri
    ):
        raw_edges = registry.lookup_bindings_for_uri(target_ref)
    elif hasattr(registry, "get_incident_edges") and callable(registry.get_incident_edges):
        raw_edges = registry.get_incident_edges(target_ref)
    elif hasattr(registry, "get_edges") and callable(registry.get_edges):
        raw_edges = registry.get_edges(target_ref)
    elif hasattr(registry, "edges_for") and callable(registry.edges_for):
        raw_edges = registry.edges_for(target_ref)
    elif isinstance(registry, dict):
        raw_edges = registry.get(target_ref, ())
    elif isinstance(registry, (list, tuple)):
        raw_edges = [
            edge
            for edge in registry
            if isinstance(edge, dict)
            and (
                edge.get("source") == target_ref
                or edge.get("target") == target_ref
                or edge.get("from_ref") == target_ref
                or edge.get("to_ref") == target_ref
            )
        ]

    return tuple(dict(edge) if isinstance(edge, dict) else edge for edge in raw_edges)


def _extract_propagated_context(bridge: Any, content_refs: Tuple[str, ...]) -> Dict[str, Any]:
    """Slice bridge.circuit.received_context (Dict[str, Any] keyed by canonical @rcg/... URI)."""
    circuit = getattr(bridge, "circuit", None)
    if circuit is None:
        return {}
    received = getattr(circuit, "received_context", None)
    if not isinstance(received, dict):
        return {}
    return {uri: received[uri] for uri in content_refs if uri in received}


def _compute_attention_gain(bridge: Any, record: Any) -> float:
    if isinstance(record, dict) and record.get("attention_gain") is not None:
        return float(record["attention_gain"])
    certainty_u = 1.0
    if isinstance(record, dict):
        certainty_u = float(record.get("certainty_u", record.get("certainty", 1.0)))
    if hasattr(bridge, "certainty_to_attention_gain") and callable(
        bridge.certainty_to_attention_gain
    ):
        return float(bridge.certainty_to_attention_gain(certainty_u))
    return math.log(max(0.05, min(1.0, certainty_u)))


def dereference_envelope_bundle(
    envelope: RCGReferenceEnvelope,
    bridge: Any,
    *,
    verify_registered: bool = True,
) -> DereferencedEnvelopeBundle:
    """Validate an envelope and dereference its @rcg/... URIs in O(1) memory."""
    t0 = time.perf_counter()
    validated = assert_reference_only_envelope(
        envelope,
        bridge=bridge,
        verify_registered=verify_registered,
    )
    content_refs = validated.all_refs(include_control=False, include_endpoints=False)
    deref_fn = bridge.dereference_rcg_refs
    try:
        accepts_falsified = "include_falsified" in inspect.signature(deref_fn).parameters
    except (TypeError, ValueError):
        accepts_falsified = False
    resolved_raw = (
        deref_fn(content_refs, include_falsified=True)
        if accepts_falsified
        else deref_fn(content_refs)
    )
    resolved_map: Dict[str, Dict[str, Any]] = {
        uri: dict(rec) if isinstance(rec, dict) else rec
        for uri, rec in resolved_raw.items()
        if rec is not None
    }

    if validated.target_ref not in resolved_map:
        raise ReferenceOnlyViolationError(
            f"target_ref not found in Hub: {validated.target_ref}",
            violation_code=UNREGISTERED_RCG_REF,
            offending_field="target_ref",
            offending_value_preview=validated.target_ref,
            envelope_id=validated.envelope_id,
            sender_module=validated.sender_module,
            receiver_module=validated.receiver_module,
        )

    if verify_registered:
        for uri in content_refs:
            if uri not in resolved_map:
                raise ReferenceOnlyViolationError(
                    f"Referenced URI not found in Hub: {uri}",
                    violation_code=UNREGISTERED_RCG_REF,
                    offending_field="ref_ids",
                    offending_value_preview=uri,
                    envelope_id=validated.envelope_id,
                    sender_module=validated.sender_module,
                    receiver_module=validated.receiver_module,
                )

    target_record = resolved_map[validated.target_ref]
    neighborhood_edges = _extract_neighborhood_edges(bridge, validated.target_ref)
    propagated_context = _extract_propagated_context(bridge, content_refs)
    attention_gains = {
        uri: _compute_attention_gain(bridge, rec) for uri, rec in resolved_map.items()
    }

    control_state: Optional[Dict[str, Any]] = None
    if validated.control_ref is not None:
        ctrl_resolved = bridge.dereference_rcg_refs((validated.control_ref,))
        raw_ctrl = ctrl_resolved.get(validated.control_ref)
        if raw_ctrl is None and verify_registered:
            raise ReferenceOnlyViolationError(
                f"control_ref not found in Hub: {validated.control_ref}",
                violation_code=UNREGISTERED_RCG_REF,
                offending_field="control_ref",
                offending_value_preview=validated.control_ref,
                envelope_id=validated.envelope_id,
                sender_module=validated.sender_module,
                receiver_module=validated.receiver_module,
            )
        if raw_ctrl is not None:
            if validated.receiver_module == "code_builder":
                control_state = strip_eta_from_payload(raw_ctrl)
            elif isinstance(raw_ctrl, dict):
                control_state = dict(raw_ctrl)
            else:
                control_state = raw_ctrl

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return DereferencedEnvelopeBundle(
        envelope=validated,
        target_record=target_record,
        referenced_records=resolved_map,
        neighborhood_edges=neighborhood_edges,
        propagated_context=propagated_context,
        attention_gains=attention_gains,
        control_state=control_state,
        dereference_latency_ms=latency_ms,
    )


# ---------------------------------------------------------------------------
# Logistics Bus, Contacts, and Chronology Gate
# ---------------------------------------------------------------------------

DEFAULT_CONTACTS: Dict[str, FrozenSet[str]] = {
    "input_analysis": frozenset({"operations_coordinating"}),
    "operations_coordinating": frozenset(
        {
            "input_analysis",
            "code_builder",
            "laboratory",
            "final_delivery",
            "mindseye",
        }
    ),
    "code_builder": frozenset({"operations_coordinating", "laboratory"}),
    "laboratory": frozenset({"operations_coordinating", "code_builder"}),
    "final_delivery": frozenset({"operations_coordinating", "mindseye"}),
    "mindseye": frozenset({"operations_coordinating"}),
}


class ChronologyInertGate:
    """Inert Horizon-3 urgency threshold gate (delta=0.0 until chronology activates)."""

    def __init__(self, *, tau: float = 0.5, delta: float = 0.0) -> None:
        self.tau = float(tau)
        self.delta = float(delta)

    def current_tau(self) -> float:
        return self.tau + self.delta


def _register_reroute_node(bridge: Any, reroute_uri: str, metadata: Dict[str, Any]) -> None:
    """Register a fallback @rcg/ops/reroute/* node, preferring register_ops_reroute_node first."""
    if hasattr(bridge, "register_ops_reroute_node") and callable(
        bridge.register_ops_reroute_node
    ):
        bridge.register_ops_reroute_node(reroute_uri, metadata)
    elif hasattr(bridge, "register_ops_node") and callable(bridge.register_ops_node):
        bridge.register_ops_node(reroute_uri, metadata)
    elif hasattr(bridge, "register_node") and callable(bridge.register_node):
        bridge.register_node(reroute_uri, metadata)
    elif hasattr(bridge, "write_node") and callable(bridge.write_node):
        bridge.write_node(reroute_uri, metadata)


class MindLogisticsBus:
    """Strict reference-only inter-module routing bus with atomic failure guarantees."""

    def __init__(
        self,
        *,
        contacts: Optional[Dict[str, FrozenSet[str]]] = None,
        gate: Optional[ChronologyInertGate] = None,
    ) -> None:
        self.envelopes: List[RCGReferenceEnvelope] = []
        self.envelope_inboxes: Dict[str, List[RCGReferenceEnvelope]] = {
            module_id: [] for module_id in CANONICAL_MODULES
        }
        self.routing_log: List[Dict[str, Any]] = []
        self.outer_door_events: List[Dict[str, Any]] = []
        self._tick: int = 0
        self.contacts: Dict[str, FrozenSet[str]] = (
            dict(contacts) if contacts is not None else dict(DEFAULT_CONTACTS)
        )
        self.gate: ChronologyInertGate = gate if gate is not None else ChronologyInertGate()

    def get_contacts(self, module_id: str) -> FrozenSet[str]:
        """Return authorized direct-contact receivers for the given module."""
        try:
            canon = normalize_module_id(module_id)
        except ValueError as exc:
            raise ReferenceOnlyViolationError(
                str(exc),
                violation_code=INVALID_MODULE_ID,
                offending_field="module_id",
                offending_value_preview=repr(module_id),
            ) from exc
        return self.contacts.get(canon, frozenset())

    def record_outer_door_event(
        self,
        door: str,
        target_ref: str,
        *,
        tick: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Record an audited m1_entry or m5_exit outer-door boundary marker."""
        if door not in ("m1_entry", "m5_exit"):
            raise ReferenceOnlyViolationError(
                f"Unauthorized outer door: {door!r}",
                violation_code=OUTER_DOOR_MISUSE,
                offending_field="door",
                offending_value_preview=repr(door),
            )
        norm_target = normalize_rcg_uri(target_ref, field_name="target_ref")
        event_tick = self._tick if tick is None else int(tick)
        event = {"door": door, "target_ref": norm_target, "tick": event_tick}
        self.outer_door_events.append(event)
        return dict(event)

    def route_logistics_envelope(
        self,
        envelope: RCGReferenceEnvelope,
        *,
        bridge: Optional[Any] = None,
        urgency_llm: float = 0.85,
        force_direct: bool = False,
    ) -> RCGReferenceEnvelope:
        """Validate, route, and atomically enqueue a reference-only envelope."""
        validated = assert_reference_only_envelope(
            envelope,
            bridge=bridge,
            verify_registered=(bridge is not None),
        )

        next_tick = self._tick + 1
        stamped_tick = (
            validated.tick if validated.tick > self._tick else next_tick
        )
        current_tau = float(self.gate.current_tau())
        fused_urgency = float(urgency_llm)

        if validated.sender_module == "operations_coordinating" and validated.liaison is not None:
            routed_via = f"m2_liaison:{validated.liaison}"
            effective_receiver = validated.receiver_module
            effective_receiver_ref = validated.receiver_ref
            effective_control_ref = validated.control_ref
            effective_liaison = validated.liaison
        elif validated.receiver_module in self.get_contacts(validated.sender_module) and (
            force_direct or fused_urgency >= current_tau
        ):
            routed_via = "direct_contact"
            effective_receiver = validated.receiver_module
            effective_receiver_ref = validated.receiver_ref
            effective_control_ref = validated.control_ref
            effective_liaison = validated.liaison
        else:
            routed_via = "fallback_m2"
            effective_receiver = "operations_coordinating"
            effective_receiver_ref = "@rcg/module/operations_coordinating"
            effective_liaison = None
            reroute_uri = f"@rcg/ops/reroute/tick_{stamped_tick:04d}"
            if bridge is not None:
                _register_reroute_node(
                    bridge,
                    reroute_uri,
                    {
                        "kind": "ops_reroute",
                        "intended_receiver": validated.receiver_module,
                        "sender_module": validated.sender_module,
                        "tick": stamped_tick,
                    },
                )
            effective_control_ref = reroute_uri

        if validated.tick == 0 or stamped_tick != validated.tick or routed_via == "fallback_m2":
            stamped_id = f"env_{stamped_tick:04d}_{validated.sender_module}_to_{effective_receiver}"
        else:
            stamped_id = validated.envelope_id

        routed_env = replace(
            validated,
            envelope_id=stamped_id,
            receiver_module=effective_receiver,
            receiver_ref=effective_receiver_ref,
            control_ref=effective_control_ref,
            liaison=effective_liaison,
            tick=stamped_tick,
        )

        routed_env = assert_reference_only_envelope(
            routed_env,
            bridge=bridge,
            verify_registered=(bridge is not None),
        )

        # Commit state only after both pre- and post-route validation succeed.
        self._tick = stamped_tick
        self.envelopes.append(routed_env)
        self.envelope_inboxes.setdefault(routed_env.receiver_module, []).append(routed_env)
        self.routing_log.append(
            {
                "envelope": routed_env.to_audit_dict(),
                "routed_via": routed_via,
            }
        )
        return routed_env

    def export_messages(self, json_path: Optional[Union[Path, str]] = None) -> Dict[str, Any]:
        """Return and optionally write the rcg_reference_only_v1 stage_messages.json payload."""
        payload: Dict[str, Any] = {
            "protocol_version": "rcg_reference_only_v1",
            "total_envelopes": len(self.envelopes),
            "envelopes": list(self.routing_log),
            "outer_door_events": list(self.outer_door_events),
        }
        if json_path is not None:
            out_path = Path(json_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True),
                encoding="utf-8",
            )
        return payload

    def export_transcript(self, md_path: Optional[Union[Path, str]] = None) -> str:
        """Render and optionally write the reference-only stage_messages_transcript.md."""
        lines: List[str] = ["# RCG Reference-Only Stage Transcript", ""]
        for entry in self.routing_log:
            env = entry["envelope"]
            routed_via = entry["routed_via"]
            refs = ", ".join([env["target_ref"], *env["ref_ids"]])
            ctrl = f" | control={env['control_ref']}" if env.get("control_ref") else ""
            lines.append(
                f"- tick={env['tick']} | {env['sender_module']} -> {env['receiver_module']} "
                f"| relation={env['relation']} | intent={env['intent']} "
                f"| routed_via={routed_via} | refs=[{refs}]{ctrl}"
            )
        if self.outer_door_events:
            lines.append("")
            lines.append("## Outer Door Events")
            for event in self.outer_door_events:
                lines.append(
                    f"- tick={event['tick']} | door={event['door']} "
                    f"| target_ref={event['target_ref']}"
                )
        rendered = "\n".join(lines) + "\n"
        if md_path is not None:
            out_path = Path(md_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered, encoding="utf-8")
        return rendered


# ---------------------------------------------------------------------------
# Stage Transcript Auditor
# ---------------------------------------------------------------------------

_RAW_CODE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("traceback", re.compile(r"Traceback \(most recent call last\):")),
    ("fenced_python", re.compile(r"```python")),
    ("python_def", re.compile(r"(?:^|[^A-Za-z0-9_])def ")),
    ("assertion_error", re.compile(r"AssertionError:")),
)


def audit_envelope_transcript(
    json_path: Union[Path, str],
    *,
    md_path: Optional[Union[Path, str]] = None,
    bridge: Optional[Any] = None,
    held_out_patterns: Sequence[str] = (),
    strict: bool = False,
) -> Dict[str, Any]:
    """Audit stage_messages.json and optional markdown transcript for reference-only compliance."""
    violations: List[Dict[str, str]] = []
    eta_leak_count = 0
    held_out_leak_count = 0
    total_envelopes = 0
    outer_door_count = 0

    def _record(err: ReferenceOnlyViolationError) -> None:
        nonlocal eta_leak_count
        violations.append(err.to_audit_dict())
        if err.violation_code == ETA_FIREWALL_VIOLATION:
            eta_leak_count += 1

    j_path = Path(json_path)
    raw_json_text = ""
    data: Optional[Dict[str, Any]] = None

    try:
        raw_json_text = j_path.read_text(encoding="utf-8")
        parsed = json.loads(raw_json_text)
        if not isinstance(parsed, dict):
            _record(
                ReferenceOnlyViolationError(
                    "stage_messages.json top-level value must be a JSON object",
                    violation_code=TRANSCRIPT_LEAK,
                    offending_field="json_path",
                    offending_value_preview=type(parsed).__name__,
                )
            )
        else:
            data = parsed
    except (OSError, json.JSONDecodeError) as exc:
        _record(
            ReferenceOnlyViolationError(
                f"Failed to read/parse stage_messages.json: {type(exc).__name__}",
                violation_code=TRANSCRIPT_LEAK,
                offending_field="json_path",
                offending_value_preview=j_path.name,
            )
        )

    if data is not None:
        if data.get("protocol_version") != "rcg_reference_only_v1":
            _record(
                ReferenceOnlyViolationError(
                    "Invalid or missing protocol_version (expected 'rcg_reference_only_v1')",
                    violation_code=TRANSCRIPT_LEAK,
                    offending_field="protocol_version",
                    offending_value_preview=repr(data.get("protocol_version")),
                )
            )

        if "messages" in data:
            _record(
                ReferenceOnlyViolationError(
                    "Legacy 'messages' array forbidden in rcg_reference_only_v1 transcript",
                    violation_code=FORBIDDEN_PAYLOAD_KEY,
                    offending_field="messages",
                    offending_value_preview="messages",
                )
            )

        envelopes_list = data.get("envelopes")
        if not isinstance(envelopes_list, list):
            _record(
                ReferenceOnlyViolationError(
                    "'envelopes' must be a list",
                    violation_code=TRANSCRIPT_LEAK,
                    offending_field="envelopes",
                    offending_value_preview=type(envelopes_list).__name__,
                )
            )
        else:
            total_envelopes = len(envelopes_list)
            if "total_envelopes" in data and data["total_envelopes"] != total_envelopes:
                _record(
                    ReferenceOnlyViolationError(
                        "total_envelopes mismatch in stage_messages.json",
                        violation_code=TRANSCRIPT_LEAK,
                        offending_field="total_envelopes",
                        offending_value_preview=repr(data["total_envelopes"]),
                    )
                )

            prev_tick = -1
            for entry in envelopes_list:
                env_dict = (
                    entry["envelope"]
                    if isinstance(entry, dict) and "envelope" in entry
                    else entry
                )
                try:
                    env = RCGReferenceEnvelope.from_audit_dict(env_dict)
                    assert_reference_only_envelope(
                        env,
                        bridge=bridge,
                        verify_registered=(bridge is not None),
                    )
                    if env.tick < prev_tick:
                        _record(
                            ReferenceOnlyViolationError(
                                f"Non-monotonic tick {env.tick} < {prev_tick}",
                                violation_code=TRANSCRIPT_LEAK,
                                offending_field="tick",
                                offending_value_preview=str(env.tick),
                                envelope_id=env.envelope_id,
                                sender_module=env.sender_module,
                                receiver_module=env.receiver_module,
                            )
                        )
                    prev_tick = env.tick
                except ReferenceOnlyViolationError as err:
                    _record(err)

        outer_events = data.get("outer_door_events", [])
        if not isinstance(outer_events, list):
            _record(
                ReferenceOnlyViolationError(
                    "'outer_door_events' must be a list",
                    violation_code=OUTER_DOOR_MISUSE,
                    offending_field="outer_door_events",
                    offending_value_preview=type(outer_events).__name__,
                )
            )
        else:
            for event in outer_events:
                outer_door_count += 1
                if not isinstance(event, dict):
                    _record(
                        ReferenceOnlyViolationError(
                            "Outer door event must be a dict",
                            violation_code=OUTER_DOOR_MISUSE,
                            offending_field="outer_door_events",
                            offending_value_preview=type(event).__name__,
                        )
                    )
                    continue
                door = event.get("door")
                if door not in ("m1_entry", "m5_exit"):
                    _record(
                        ReferenceOnlyViolationError(
                            f"Unauthorized outer door label: {door!r}",
                            violation_code=OUTER_DOOR_MISUSE,
                            offending_field="outer_door_events.door",
                            offending_value_preview=repr(door),
                        )
                    )
                try:
                    normalize_rcg_uri(
                        event.get("target_ref"),
                        field_name="outer_door_events.target_ref",
                    )
                except ReferenceOnlyViolationError as err:
                    _record(err)

    texts_to_scan: List[Tuple[str, str]] = []
    if raw_json_text:
        texts_to_scan.append((j_path.name, raw_json_text))

    if md_path is not None:
        m_path = Path(md_path)
        try:
            raw_md_text = m_path.read_text(encoding="utf-8")
            texts_to_scan.append((m_path.name, raw_md_text))
        except OSError as exc:
            _record(
                ReferenceOnlyViolationError(
                    f"Failed to read markdown transcript: {type(exc).__name__}",
                    violation_code=TRANSCRIPT_LEAK,
                    offending_field="md_path",
                    offending_value_preview=m_path.name,
                )
            )

    for source_name, text in texts_to_scan:
        for marker_label, pattern_re in _RAW_CODE_PATTERNS:
            if pattern_re.search(text):
                _record(
                    ReferenceOnlyViolationError(
                        f"Raw code or traceback marker ({marker_label}) detected in {source_name}",
                        violation_code=TRANSCRIPT_LEAK,
                        offending_field=source_name,
                        offending_value_preview=f"marker:{marker_label}",
                    )
                )
        lowered_text = text.lower()
        for idx, pat in enumerate(held_out_patterns):
            if isinstance(pat, str) and pat and pat.lower() in lowered_text:
                held_out_leak_count += 1
                _record(
                    ReferenceOnlyViolationError(
                        f"Held-out pattern #{idx} leaked in {source_name}",
                        violation_code=TRANSCRIPT_LEAK,
                        offending_field=source_name,
                        offending_value_preview=f"held_out_pattern[{idx}]",
                    )
                )

    report: Dict[str, Any] = {
        "passed": len(violations) == 0,
        "total_envelopes": total_envelopes,
        "violation_count": len(violations),
        "violations": violations,
        "eta_leak_count": eta_leak_count,
        "held_out_leak_count": held_out_leak_count,
        "outer_door_events": outer_door_count,
    }

    if strict and not report["passed"]:
        raise ReferenceOnlyViolationError(
            f"Transcript audit failed with {len(violations)} violation(s)",
            violation_code=TRANSCRIPT_LEAK,
            offending_field=j_path.name,
            offending_value_preview=f"{len(violations)} violations",
        )

    return report


__all__ = [
    "ChronologyInertGate",
    "DEFAULT_CONTACTS",
    "DereferencedEnvelopeBundle",
    "MindLogisticsBus",
    "assert_reference_only_envelope",
    "audit_envelope_transcript",
    "dereference_envelope_bundle",
]
