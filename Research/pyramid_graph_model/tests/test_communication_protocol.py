"""Standalone pytest suite for Pillar 1 (`communication_protocol`).

Verifies all 16 Pillar 1 PlanPlan CHECK specifications using an isolated
in-memory `StubRCGBridge` with zero imports from other `pyramid_graph_model`
modules.
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence

import pytest

_PKG_ROOT = str(Path(__file__).resolve().parents[1])
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from protocol import (
    ALLOWED_ENVELOPE_INTENTS,
    ALLOWED_ENVELOPE_RELATIONS,
    ALLOWED_M2_LIAISONS,
    CANONICAL_MODULES,
    ChronologyInertGate,
    DEFAULT_CONTACTS,
    DereferencedEnvelopeBundle,
    ENVELOPE_ALLOWED_KEYS,
    ENVELOPE_REQUIRED_KEYS,
    ETA_FIREWALL_VIOLATION,
    FORBIDDEN_PAYLOAD_KEY,
    FORBIDDEN_PAYLOAD_KEYS,
    INVALID_INTENT,
    INVALID_LIAISON,
    INVALID_MODULE_ID,
    INVALID_RCG_URI,
    INVALID_RELATION,
    MODULE_ALIASES,
    MindLogisticsBus,
    NON_ENVELOPE_OBJECT,
    OUTER_DOOR_MISUSE,
    RAW_PAYLOAD_IN_URI,
    RCGReferenceEnvelope,
    ReferenceOnlyViolationError,
    STRICT_RCG_URI_RE,
    TRANSCRIPT_LEAK,
    UNKNOWN_ENVELOPE_KEY,
    UNREGISTERED_RCG_REF,
    VIOLATION_CODES,
    assert_reference_only_envelope,
    audit_envelope_transcript,
    build_reference_envelope,
    dereference_envelope_bundle,
    normalize_module_id,
    normalize_rcg_uri,
    strip_eta_from_payload,
    strip_eta_from_text,
)


# ---------------------------------------------------------------------------
# Self-Contained Stub RCG Hub Bridge
# ---------------------------------------------------------------------------


class StubRCGBridge:
    """In-memory TwoRCGBridge test double with zero external dependencies."""

    def __init__(self) -> None:
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.connector_registry: Dict[str, List[Dict[str, Any]]] = {}
        self.circuit = SimpleNamespace(received_context={})

    def register_node(self, uri: str, record: Dict[str, Any]) -> None:
        self.nodes[uri] = dict(record)

    def register_ops_node(self, uri: str, record: Dict[str, Any]) -> None:
        self.nodes[uri] = dict(record)

    def add_connector(self, target_ref: str, edge: Dict[str, Any]) -> None:
        self.connector_registry.setdefault(target_ref, []).append(dict(edge))

    def set_received_context(self, uri: str, ctx: Dict[str, Any]) -> None:
        self.circuit.received_context[uri] = dict(ctx)

    def has_rcg_ref(self, uri: str) -> bool:
        return uri in self.nodes

    def dereference_rcg_refs(self, uris: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        return {uri: dict(self.nodes[uri]) for uri in uris if uri in self.nodes}

    @staticmethod
    def certainty_to_attention_gain(certainty_u: float) -> float:
        return math.log(max(0.05, min(1.0, float(certainty_u))))


def _populated_bridge() -> StubRCGBridge:
    bridge = StubRCGBridge()
    bridge.register_node(
        "@rcg/input_analysis/data/sample_0",
        {"kind": "data", "rcg1_spec": "spec_0", "kv_handle_id": "kv_0", "certainty_u": 0.9},
    )
    bridge.register_node(
        "@rcg/plan/node_alpha",
        {"kind": "plan", "rcg1_spec": "alpha_spec", "kv_handle_id": "kv_alpha", "certainty_u": 0.8},
    )
    bridge.register_node(
        "@rcg/glossary/term_graph",
        {"kind": "glossary", "rcg1_spec": "term", "kv_handle_id": "kv_term", "certainty_u": 0.95},
    )
    bridge.register_node(
        "@rcg/code/node_alpha_impl",
        {"kind": "code", "rcg1_spec": "impl", "kv_handle_id": "kv_impl", "certainty_u": 0.85},
    )
    bridge.register_node(
        "@rcg/test/node_alpha_tests",
        {"kind": "test", "rcg1_spec": "tests", "kv_handle_id": "kv_tests", "certainty_u": 0.9},
    )
    bridge.register_node(
        "@rcg/lab/verdict_alpha",
        {"kind": "verdict", "rcg1_spec": "pass", "kv_handle_id": "kv_verdict", "certainty_u": 1.0},
    )
    bridge.register_node(
        "@rcg/delivery/bundle_alpha",
        {"kind": "delivery", "rcg1_spec": "final", "kv_handle_id": "kv_final", "certainty_u": 1.0},
    )
    bridge.register_node(
        "@rcg/ops/wave_1",
        {"kind": "ops", "wave": 1, "active_node": "@rcg/plan/node_alpha"},
    )
    bridge.register_node(
        "@rcg/ops/shared_state",
        {
            "kind": "ops",
            "wave": 2,
            "eta_build": 4,
            "turns_remaining": 3,
            "note": "eta_ticks: 7 ready",
            "nested": {"hidden_budget": 12, "phase": "build"},
        },
    )
    bridge.register_node(
        "@rcg/ops/eta_build",
        {"kind": "ops", "eta_build": 5},
    )
    bridge.add_connector(
        "@rcg/plan/node_alpha",
        {"relation": "specifies", "source": "@rcg/plan/node_alpha", "target": "@rcg/code/node_alpha_impl"},
    )
    bridge.set_received_context(
        "@rcg/plan/node_alpha",
        {"upstream_refs": ["@rcg/input_analysis/data/sample_0"], "hop_depth": 1},
    )
    return bridge


# ---------------------------------------------------------------------------
# 1. ReferenceOnlyViolationError & to_audit_dict (0_5_1_0_0 & 0_5_1_0_0_0)
# ---------------------------------------------------------------------------


def test_violation_codes_and_error_contract() -> None:
    expected_codes = {
        NON_ENVELOPE_OBJECT,
        FORBIDDEN_PAYLOAD_KEY,
        UNKNOWN_ENVELOPE_KEY,
        INVALID_RCG_URI,
        RAW_PAYLOAD_IN_URI,
        INVALID_MODULE_ID,
        INVALID_RELATION,
        INVALID_INTENT,
        INVALID_LIAISON,
        ETA_FIREWALL_VIOLATION,
        UNREGISTERED_RCG_REF,
        OUTER_DOOR_MISUSE,
        TRANSCRIPT_LEAK,
    }
    assert len(VIOLATION_CODES) == 13
    assert VIOLATION_CODES == expected_codes
    assert issubclass(ReferenceOnlyViolationError, ValueError)

    for code in VIOLATION_CODES:
        err = ReferenceOnlyViolationError(
            "contract breach",
            violation_code=code,
            offending_field="target_ref",
            offending_value_preview="bad",
            envelope_id="env_0001_m1_to_m2",
            sender_module="input_analysis",
            receiver_module="operations_coordinating",
        )
        assert str(err).startswith(f"[{code}] ")
        assert err.violation_code == code
        assert err.offending_field == "target_ref"
        assert err.offending_value_preview == "bad"
        assert err.envelope_id == "env_0001_m1_to_m2"
        assert err.sender_module == "input_analysis"
        assert err.receiver_module == "operations_coordinating"
        with pytest.raises(AttributeError):
            err.violation_code = "MUTATED"  # type: ignore[misc]

    with pytest.raises(ValueError):
        ReferenceOnlyViolationError("bad code", violation_code="NOT_A_CODE")


def test_violation_to_audit_dict_sanitizes_and_bounds_size() -> None:
    snippet_500 = "def secret_impl():\n\treturn 'eta_build=9 hidden_budget=12 " + ("x" * 460) + "'"
    err = ReferenceOnlyViolationError(
        "leaked snippet eta_ticks=4 " + ("m" * 600),
        violation_code=RAW_PAYLOAD_IN_URI,
        offending_field="target_ref",
        offending_value_preview=snippet_500,
        envelope_id=None,  # type: ignore[arg-type]
        sender_module=None,  # type: ignore[arg-type]
        receiver_module=None,  # type: ignore[arg-type]
    )
    audit = err.to_audit_dict()
    assert set(audit.keys()) == {
        "envelope_id",
        "message",
        "offending_field",
        "offending_value_preview",
        "receiver_module",
        "sender_module",
        "violation_code",
    }
    assert "\n" not in audit["offending_value_preview"]
    assert "\t" not in audit["offending_value_preview"]
    assert "eta_build" not in audit["offending_value_preview"].lower()
    assert "hidden_budget" not in audit["offending_value_preview"].lower()
    assert "eta_ticks" not in audit["message"].lower()
    assert len(audit["offending_value_preview"]) <= 80
    serialized = json.dumps(audit, sort_keys=True)
    assert len(serialized.encode("utf-8")) <= 512
    assert audit["envelope_id"] == ""
    assert audit["sender_module"] == ""
    assert audit["receiver_module"] == ""


# ---------------------------------------------------------------------------
# 2. normalize_module_id, strip_eta_*, normalize_rcg_uri (0_5_1_0_2)
# ---------------------------------------------------------------------------


def test_normalize_module_id_and_eta_scrubbing() -> None:
    assert normalize_module_id(" M1 ") == "input_analysis"
    assert normalize_module_id("M2") == "operations_coordinating"
    assert normalize_module_id("coordinator") == "operations_coordinating"
    assert normalize_module_id("m3a") == "code_builder"
    assert normalize_module_id("m3b") == "code_builder"
    assert normalize_module_id("m3c") == "code_builder"
    assert normalize_module_id("code_implementation") == "code_builder"
    assert normalize_module_id("lab") == "laboratory"
    assert normalize_module_id("delivery") == "final_delivery"
    assert normalize_module_id("mindseye") == "mindseye"

    with pytest.raises(ValueError):
        normalize_module_id("unknown_mod")
    with pytest.raises(ValueError):
        normalize_module_id(123)  # type: ignore[arg-type]

    assert "eta_build" not in strip_eta_from_text("plan eta_build=5 now").lower()
    original = {"eta_build": 3, "turn_budget": 10, "phase": "coding", "nested": {"budget_buffer": 2, "ok": True}}
    scrubbed = strip_eta_from_payload(original)
    assert scrubbed == {"phase": "coding", "nested": {"ok": True}}
    assert "eta_build" in original  # non-mutating copy


def test_normalize_rcg_uri_accepts_and_rejects() -> None:
    valid_uris = [
        "@rcg/input_analysis/data/sample_0",
        "@rcg/ops/wave_1",
        "@rcg/self/mind/run_01",
        "@rcg/liaison/implementation_liaison",
        "  @rcg/plan/node_alpha  ",
    ]
    for uri in valid_uris:
        out = normalize_rcg_uri(uri)
        assert out == uri.strip(" ")
        assert STRICT_RCG_URI_RE.fullmatch(out)

    raw_code_cases = [
        "@rcg/code/def foo(): pass",
        "@rcg/code/class Bar: pass",
        "@rcg/code/import os",
        "@rcg/code/assert True",
        "@rcg/code/line1\nline2",
        "@rcg/code/tab\there",
        "@rcg/lab/Traceback (most recent call last):\n  File...",
    ]
    for bad in raw_code_cases:
        with pytest.raises(ReferenceOnlyViolationError) as exc_info:
            normalize_rcg_uri(bad)
        assert exc_info.value.violation_code == RAW_PAYLOAD_IN_URI

    invalid_uri_cases: List[Any] = [
        123,
        "@rcg",
        "@rcg/",
        "@rcg/a/../b",
        "@rcg/./b",
        "@rcg//a",
        "@rcg/has space/node",
        "rcg/no_at/node",
        "@rcg/" + ("a" * 260),
    ]
    for bad in invalid_uri_cases:
        with pytest.raises(ReferenceOnlyViolationError) as exc_info:
            normalize_rcg_uri(bad)
        assert exc_info.value.violation_code == INVALID_RCG_URI


# ---------------------------------------------------------------------------
# 3. RCGReferenceEnvelope, all_refs, to_audit_dict, from_audit_dict (0_5_1_0_1)
# ---------------------------------------------------------------------------


def test_envelope_immutability_and_post_init_guards() -> None:
    env = build_reference_envelope(
        "m1",
        "m2",
        "@rcg/input_analysis/data/sample_0",
        ["@rcg/glossary/term_graph", "@rcg/input_analysis/data/sample_0", "@rcg/glossary/term_graph"],
        relation="dispatches",
        intent="ingest_complete",
        tick=1,
        timestamp=100.0,
    )
    with pytest.raises(FrozenInstanceError):
        env.intent = "repair_node"  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        env.payload = {"raw": "secret"}  # type: ignore[attr-defined]

    with pytest.raises(ReferenceOnlyViolationError):
        RCGReferenceEnvelope(
            envelope_id="env_0001_input_analysis_to_operations_coordinating",
            sender_module="input_analysis",
            sender_ref="@rcg/module/input_analysis",
            receiver_module="operations_coordinating",
            receiver_ref="@rcg/module/operations_coordinating",
            target_ref="@rcg/plan/node_alpha",
            ref_ids=["@rcg/glossary/term_graph"],  # type: ignore[arg-type]
            relation="dispatches",
            intent="ingest_complete",
        )

    for bad_tick in (-1, True):
        with pytest.raises(ReferenceOnlyViolationError):
            RCGReferenceEnvelope(
                envelope_id="env_0001_input_analysis_to_operations_coordinating",
                sender_module="input_analysis",
                sender_ref="@rcg/module/input_analysis",
                receiver_module="operations_coordinating",
                receiver_ref="@rcg/module/operations_coordinating",
                target_ref="@rcg/plan/node_alpha",
                ref_ids=(),
                relation="dispatches",
                intent="ingest_complete",
                tick=bad_tick,  # type: ignore[arg-type]
            )


def test_envelope_all_refs_and_audit_roundtrip() -> None:
    env = RCGReferenceEnvelope(
        envelope_id="env_0002_operations_coordinating_to_code_builder",
        sender_module="operations_coordinating",
        sender_ref="@rcg/liaison/implementation_liaison",
        receiver_module="code_builder",
        receiver_ref="@rcg/module/code_builder",
        target_ref="@rcg/plan/node_alpha",
        ref_ids=("@rcg/glossary/term_graph", "@rcg/plan/node_alpha", "@rcg/code/node_alpha_impl"),
        relation="requests_build",
        intent="implement_node",
        control_ref="@rcg/ops/wave_1",
        liaison="implementation_liaison",
        tick=2,
        timestamp=200.5,
    )
    assert env.all_refs() == (
        "@rcg/plan/node_alpha",
        "@rcg/glossary/term_graph",
        "@rcg/code/node_alpha_impl",
        "@rcg/ops/wave_1",
    )
    assert env.all_refs(include_control=False) == (
        "@rcg/plan/node_alpha",
        "@rcg/glossary/term_graph",
        "@rcg/code/node_alpha_impl",
    )
    assert env.all_refs(include_control=False, include_endpoints=True) == (
        "@rcg/plan/node_alpha",
        "@rcg/glossary/term_graph",
        "@rcg/code/node_alpha_impl",
        "@rcg/liaison/implementation_liaison",
        "@rcg/module/code_builder",
    )

    audit = env.to_audit_dict()
    assert set(audit.keys()) == ENVELOPE_ALLOWED_KEYS
    assert isinstance(audit["ref_ids"], list)
    assert not any(k in audit for k in FORBIDDEN_PAYLOAD_KEYS)

    reconstructed = RCGReferenceEnvelope.from_audit_dict(json.loads(json.dumps(audit)))
    assert reconstructed == env
    assert isinstance(reconstructed.ref_ids, tuple)


def test_from_audit_dict_rejects_tampering() -> None:
    valid = build_reference_envelope(
        "m1",
        "m2",
        "@rcg/input_analysis/data/sample_0",
        relation="dispatches",
        intent="ingest_complete",
        tick=1,
    ).to_audit_dict()

    with pytest.raises(ReferenceOnlyViolationError) as exc_non_dict:
        RCGReferenceEnvelope.from_audit_dict(["not", "a", "dict"])  # type: ignore[arg-type]
    assert exc_non_dict.value.violation_code == NON_ENVELOPE_OBJECT

    for bad_key in ("payload", "code", "traceback", "plain_summary"):
        tampered = dict(valid)
        tampered[bad_key] = "leaked"
        with pytest.raises(ReferenceOnlyViolationError) as exc_info:
            RCGReferenceEnvelope.from_audit_dict(tampered)
        assert exc_info.value.violation_code == FORBIDDEN_PAYLOAD_KEY

    extra = dict(valid)
    extra["extra_side_channel"] = "oops"
    with pytest.raises(ReferenceOnlyViolationError) as exc_extra:
        RCGReferenceEnvelope.from_audit_dict(extra)
    assert exc_extra.value.violation_code == UNKNOWN_ENVELOPE_KEY

    missing = dict(valid)
    del missing["intent"]
    with pytest.raises(ReferenceOnlyViolationError) as exc_missing:
        RCGReferenceEnvelope.from_audit_dict(missing)
    assert exc_missing.value.violation_code == UNKNOWN_ENVELOPE_KEY

    bare_str_refs = dict(valid)
    bare_str_refs["ref_ids"] = "@rcg/glossary/term_graph"
    with pytest.raises(ReferenceOnlyViolationError) as exc_refs:
        RCGReferenceEnvelope.from_audit_dict(bare_str_refs)
    assert exc_refs.value.violation_code == INVALID_RCG_URI


# ---------------------------------------------------------------------------
# 4. build_reference_envelope & M3 ETA Firewall (0_5_1_0_3)
# ---------------------------------------------------------------------------


def test_build_reference_envelope_and_eta_firewall() -> None:
    bridge = _populated_bridge()
    env = build_reference_envelope(
        "m2",
        "m3b",
        "@rcg/plan/node_alpha",
        ["@rcg/glossary/term_graph"],
        relation="requests_build",
        intent="implement_node",
        liaison="implementation_liaison",
        control_ref="@rcg/ops/wave_1",
        bridge=bridge,
    )
    assert env.sender_module == "operations_coordinating"
    assert env.receiver_module == "code_builder"
    assert env.sender_ref == "@rcg/liaison/implementation_liaison"
    assert env.receiver_ref == "@rcg/module/code_builder"

    # Unregistered URI fails Write-Before-Send
    with pytest.raises(ReferenceOnlyViolationError) as exc_unreg:
        build_reference_envelope(
            "m2",
            "m3b",
            "@rcg/plan/missing_node",
            relation="requests_build",
            intent="implement_node",
            bridge=bridge,
        )
    assert exc_unreg.value.violation_code == UNREGISTERED_RCG_REF

    # ETA control_ref targeting M3 raises unless scrub_eta_control_for_m3=True
    with pytest.raises(ReferenceOnlyViolationError) as exc_eta:
        build_reference_envelope(
            "m2",
            "m3",
            "@rcg/plan/node_alpha",
            relation="requests_build",
            intent="implement_node",
            control_ref="@rcg/ops/eta_build",
            bridge=bridge,
        )
    assert exc_eta.value.violation_code == ETA_FIREWALL_VIOLATION

    scrubbed_env = build_reference_envelope(
        "m2",
        "m3",
        "@rcg/plan/node_alpha",
        relation="requests_build",
        intent="implement_node",
        control_ref="@rcg/ops/eta_build",
        bridge=bridge,
        scrub_eta_control_for_m3=True,
    )
    assert scrubbed_env.control_ref is None

    # scrub_eta_control_for_m3=True NEVER excuses ETA in target_ref or ref_ids
    with pytest.raises(ReferenceOnlyViolationError) as exc_eta_target:
        build_reference_envelope(
            "m2",
            "m3",
            "@rcg/ops/eta_build",
            relation="requests_build",
            intent="implement_node",
            bridge=bridge,
            scrub_eta_control_for_m3=True,
        )
    assert exc_eta_target.value.violation_code == ETA_FIREWALL_VIOLATION

    # Non-M2 liaison fails
    with pytest.raises(ReferenceOnlyViolationError) as exc_liaison:
        build_reference_envelope(
            "m1",
            "m2",
            "@rcg/input_analysis/data/sample_0",
            relation="dispatches",
            intent="ingest_complete",
            liaison="implementation_liaison",
        )
    assert exc_liaison.value.violation_code == INVALID_LIAISON

    # Bare str ref_ids rejected
    with pytest.raises(ReferenceOnlyViolationError) as exc_bare:
        build_reference_envelope(
            "m1",
            "m2",
            "@rcg/input_analysis/data/sample_0",
            "@rcg/glossary/term_graph",  # type: ignore[arg-type]
            relation="dispatches",
            intent="ingest_complete",
        )
    assert exc_bare.value.violation_code == INVALID_RCG_URI


# ---------------------------------------------------------------------------
# 5. assert_reference_only_envelope & Dereference Gateway (0_5_1_1_0..2)
# ---------------------------------------------------------------------------


def test_assert_reference_only_envelope_and_outer_doors() -> None:
    bridge = _populated_bridge()
    env = build_reference_envelope(
        "m1",
        "m2",
        "@rcg/input_analysis/data/sample_0",
        relation="dispatches",
        intent="ingest_complete",
        bridge=bridge,
    )
    t0 = time.perf_counter()
    assert assert_reference_only_envelope(env, bridge=bridge) is env
    assert (time.perf_counter() - t0) * 1000.0 < 5.0

    # Allowed outer-door labels do not waive validation on internal envelopes
    assert assert_reference_only_envelope(env, outer_door_context="m1_entry") is env
    assert assert_reference_only_envelope(env, outer_door_context="m5_exit") is env

    with pytest.raises(ReferenceOnlyViolationError) as exc_door:
        assert_reference_only_envelope(env, outer_door_context="m3_shortcut")
    assert exc_door.value.violation_code == OUTER_DOOR_MISUSE

    for bad_key in ("payload", "code", "traceback", "io_cases", "plain_summary"):
        with pytest.raises(ReferenceOnlyViolationError) as exc_dict:
            assert_reference_only_envelope({bad_key: "raw"})
        assert exc_dict.value.violation_code == FORBIDDEN_PAYLOAD_KEY

    legacy_msg = SimpleNamespace(
        sender="m1",
        receiver="m2",
        payload={"raw": "prose"},
        plain_summary="legacy",
    )
    with pytest.raises(ReferenceOnlyViolationError) as exc_legacy:
        assert_reference_only_envelope(legacy_msg)
    assert exc_legacy.value.violation_code == NON_ENVELOPE_OBJECT

    bad_ctrl_env = RCGReferenceEnvelope(
        envelope_id="env_0001_operations_coordinating_to_laboratory",
        sender_module="operations_coordinating",
        sender_ref="@rcg/module/operations_coordinating",
        receiver_module="laboratory",
        receiver_ref="@rcg/module/laboratory",
        target_ref="@rcg/plan/node_alpha",
        ref_ids=(),
        relation="submits_for_verification",
        intent="verify_node",
        control_ref="@rcg/plan/not_ops",
    )
    with pytest.raises(ReferenceOnlyViolationError) as exc_ctrl:
        assert_reference_only_envelope(bad_ctrl_env)
    assert exc_ctrl.value.violation_code == INVALID_RCG_URI


def test_dereference_envelope_bundle_and_m3_control_scrub() -> None:
    bridge = _populated_bridge()
    env = build_reference_envelope(
        "m2",
        "m3b",
        "@rcg/plan/node_alpha",
        ["@rcg/glossary/term_graph"],
        relation="requests_build",
        intent="implement_node",
        liaison="implementation_liaison",
        control_ref="@rcg/ops/shared_state",
        bridge=bridge,
    )
    bundle = dereference_envelope_bundle(env, bridge)
    assert isinstance(bundle, DereferencedEnvelopeBundle)
    assert bundle.envelope == env
    assert bundle.target_record["kv_handle_id"] == "kv_alpha"
    assert set(bundle.referenced_records.keys()) == {
        "@rcg/plan/node_alpha",
        "@rcg/glossary/term_graph",
    }
    assert isinstance(bundle.neighborhood_edges, tuple)
    assert len(bundle.neighborhood_edges) == 1
    assert "@rcg/plan/node_alpha" in bundle.propagated_context
    assert bundle.attention_gains["@rcg/plan/node_alpha"] == pytest.approx(math.log(0.8))
    assert bundle.dereference_latency_ms < 5.0

    # ETA keys/phrases stripped from control_state for code_builder without mutating Hub
    assert bundle.control_state is not None
    assert "eta_build" not in bundle.control_state
    assert "turns_remaining" not in bundle.control_state
    assert "hidden_budget" not in bundle.control_state["nested"]
    assert bundle.control_state["nested"]["phase"] == "build"
    assert "eta_build" in bridge.nodes["@rcg/ops/shared_state"]

    # DereferencedEnvelopeBundle cannot be re-sent across a module boundary
    with pytest.raises(ReferenceOnlyViolationError) as exc_resend:
        assert_reference_only_envelope(bundle)
    assert exc_resend.value.violation_code == NON_ENVELOPE_OBJECT

    # Missing URI in bridge raises UNREGISTERED_RCG_REF
    missing_env = build_reference_envelope(
        "m2",
        "m4",
        "@rcg/plan/missing_node",
        relation="submits_for_verification",
        intent="verify_node",
        verify_registered=False,
    )
    with pytest.raises(ReferenceOnlyViolationError) as exc_missing:
        dereference_envelope_bundle(missing_env, bridge)
    assert exc_missing.value.violation_code == UNREGISTERED_RCG_REF


# ---------------------------------------------------------------------------
# 6. MindLogisticsBus & audit_envelope_transcript (0_5_1_1_3 & 0_5_1_1_4)
# ---------------------------------------------------------------------------


def test_mind_logistics_bus_routing_rollback_and_transcript_audit(tmp_path: Path) -> None:
    bridge = _populated_bridge()
    bus = MindLogisticsBus()
    assert "code_builder" in bus.get_contacts("operations_coordinating")
    assert bus.gate.current_tau() == pytest.approx(0.5)

    bus.record_outer_door_event("m1_entry", "@rcg/input_analysis/data/sample_0")
    with pytest.raises(ReferenceOnlyViolationError) as exc_bad_door:
        bus.record_outer_door_event("m3_shortcut", "@rcg/plan/node_alpha")
    assert exc_bad_door.value.violation_code == OUTER_DOOR_MISUSE

    # Hop 1: M1 -> M2 direct contact
    env_m1_m2 = build_reference_envelope(
        "m1",
        "m2",
        "@rcg/input_analysis/data/sample_0",
        relation="dispatches",
        intent="ingest_complete",
        bridge=bridge,
    )
    routed_1 = bus.route_logistics_envelope(env_m1_m2, bridge=bridge)
    assert routed_1.tick == 1
    assert routed_1.receiver_module == "operations_coordinating"
    assert bus.routing_log[-1]["routed_via"] == "direct_contact"

    # Hop 2: M2 liaison -> M3B
    env_m2_m3 = build_reference_envelope(
        "m2",
        "m3b",
        "@rcg/plan/node_alpha",
        ["@rcg/glossary/term_graph"],
        relation="requests_build",
        intent="implement_node",
        liaison="implementation_liaison",
        control_ref="@rcg/ops/wave_1",
        bridge=bridge,
    )
    routed_2 = bus.route_logistics_envelope(env_m2_m3, bridge=bridge)
    assert routed_2.tick == 2
    assert bus.routing_log[-1]["routed_via"] == "m2_liaison:implementation_liaison"
    assert len(bus.envelope_inboxes["code_builder"]) == 1

    # Hop 3: Unauthorized direct M1 -> M3A hop reroutes to M2 via @rcg/ops/reroute/*
    env_m1_m3 = build_reference_envelope(
        "m1",
        "m3a",
        "@rcg/plan/node_alpha",
        relation="requests_build",
        intent="implement_node",
        bridge=bridge,
    )
    routed_3 = bus.route_logistics_envelope(env_m1_m3, bridge=bridge)
    assert routed_3.tick == 3
    assert routed_3.receiver_module == "operations_coordinating"
    assert routed_3.control_ref == "@rcg/ops/reroute/tick_0003"
    assert bus.routing_log[-1]["routed_via"] == "fallback_m2"
    assert bridge.has_rcg_ref("@rcg/ops/reroute/tick_0003")

    # Hop 4: M3 -> M4 direct contact
    env_m3_m4 = build_reference_envelope(
        "m3b",
        "m4",
        "@rcg/code/node_alpha_impl",
        ["@rcg/test/node_alpha_tests"],
        relation="submits_for_verification",
        intent="verify_node",
        bridge=bridge,
    )
    routed_4 = bus.route_logistics_envelope(env_m3_m4, bridge=bridge)
    assert routed_4.tick == 4
    assert bus.routing_log[-1]["routed_via"] == "direct_contact"

    # Hop 5: M2 delivery_liaison -> M5 -> outer door m5_exit
    env_m2_m5 = build_reference_envelope(
        "m2",
        "m5",
        "@rcg/delivery/bundle_alpha",
        ["@rcg/lab/verdict_alpha"],
        relation="delivers_settled",
        intent="assemble_delivery",
        liaison="delivery_liaison",
        bridge=bridge,
    )
    routed_5 = bus.route_logistics_envelope(env_m2_m5, bridge=bridge)
    assert routed_5.tick == 5
    bus.record_outer_door_event("m5_exit", "@rcg/delivery/bundle_alpha")

    # Atomic rollback: invalid envelope leaves bus completely unchanged
    before_len = len(bus.envelopes)
    before_tick = bus._tick
    before_log_len = len(bus.routing_log)
    with pytest.raises(ReferenceOnlyViolationError):
        bus.route_logistics_envelope({"payload": "raw leak"})  # type: ignore[arg-type]
    assert len(bus.envelopes) == before_len
    assert bus._tick == before_tick
    assert len(bus.routing_log) == before_log_len

    # Export and audit clean transcript
    json_path = tmp_path / "stage_messages.json"
    md_path = tmp_path / "stage_messages_transcript.md"
    exported = bus.export_messages(json_path)
    bus.export_transcript(md_path)
    assert exported["protocol_version"] == "rcg_reference_only_v1"

    report = audit_envelope_transcript(
        json_path,
        md_path=md_path,
        bridge=bridge,
        held_out_patterns=("SECRET_HOLD_OUT_TOKEN_99",),
        strict=True,
    )
    assert report["passed"] is True
    assert report["total_envelopes"] == 5
    assert report["violation_count"] == 0
    assert report["eta_leak_count"] == 0
    assert report["held_out_leak_count"] == 0
    assert report["outer_door_events"] == 2


def test_audit_envelope_transcript_detects_leaks_and_strict_mode(tmp_path: Path) -> None:
    bus = MindLogisticsBus()
    env = build_reference_envelope(
        "m1",
        "m2",
        "@rcg/input_analysis/data/sample_0",
        relation="dispatches",
        intent="ingest_complete",
    )
    bus.route_logistics_envelope(env)

    # 1. Held-out pattern + raw python snippet in markdown transcript
    json_path = tmp_path / "stage_messages.json"
    md_path = tmp_path / "stage_messages_transcript.md"
    bus.export_messages(json_path)
    md_path.write_text(
        bus.export_transcript() + "\ndef leaked_solution():\n    assert SECRET_HOLD_OUT == 42\n",
        encoding="utf-8",
    )

    report = audit_envelope_transcript(
        json_path,
        md_path=md_path,
        held_out_patterns=("SECRET_HOLD_OUT",),
        strict=False,
    )
    assert report["passed"] is False
    assert report["held_out_leak_count"] >= 1
    assert report["violation_count"] >= 2
    assert all("SECRET_HOLD_OUT" not in v["message"] for v in report["violations"])

    with pytest.raises(ReferenceOnlyViolationError) as exc_strict:
        audit_envelope_transcript(
            json_path,
            md_path=md_path,
            held_out_patterns=("SECRET_HOLD_OUT",),
            strict=True,
        )
    assert exc_strict.value.violation_code == TRANSCRIPT_LEAK

    # 2. Tampered JSON with raw payload dict & unauthorized outer door
    tampered = bus.export_messages()
    tampered["envelopes"][0]["envelope"]["payload"] = {"raw": "secret"}
    tampered["outer_door_events"] = [{"door": "m3_backdoor", "target_ref": "@rcg/plan/node_alpha", "tick": 1}]
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")

    tampered_report = audit_envelope_transcript(tampered_path, strict=False)
    assert tampered_report["passed"] is False
    codes = {v["violation_code"] for v in tampered_report["violations"]}
    assert FORBIDDEN_PAYLOAD_KEY in codes
    assert OUTER_DOOR_MISUSE in codes


# ---------------------------------------------------------------------------
# 7. Primary Bridge Hooks, >1000-Char Audit Cap, Helpers & Gate Coverage
# ---------------------------------------------------------------------------


def test_primary_bridge_hooks_lookup_bindings_and_register_ops_reroute_node() -> None:
    """Verify lookup_bindings_for_uri and register_ops_reroute_node are preferred FIRST."""
    calls: List[tuple[str, Any]] = []

    class PrimaryConnectorRegistry:
        def lookup_bindings_for_uri(self, uri: str) -> List[Dict[str, Any]]:
            calls.append(("lookup_bindings_for_uri", uri))
            return [{"relation": "specifies", "source": uri, "target": "@rcg/code/node_alpha_impl"}]

        def get_incident_edges(self, uri: str) -> List[Dict[str, Any]]:
            raise AssertionError("Fallback get_incident_edges should not run when lookup_bindings_for_uri exists")

    class PrimaryBridge(StubRCGBridge):
        def __init__(self) -> None:
            super().__init__()
            self.connector_registry = PrimaryConnectorRegistry()  # type: ignore[assignment]

        def register_ops_reroute_node(self, uri: str, metadata: Dict[str, Any]) -> None:
            calls.append(("register_ops_reroute_node", uri))
            self.nodes[uri] = dict(metadata)

        def register_ops_node(self, uri: str, record: Dict[str, Any]) -> None:
            raise AssertionError("Fallback register_ops_node should not run when register_ops_reroute_node exists")

    bridge = PrimaryBridge()
    bridge.register_node("@rcg/plan/node_alpha", {"kind": "plan", "certainty_u": 0.9})
    bridge.set_received_context("@rcg/plan/node_alpha", {"hop_depth": 2})

    env = build_reference_envelope(
        "m2",
        "m3b",
        "@rcg/plan/node_alpha",
        relation="requests_build",
        intent="implement_node",
        liaison="implementation_liaison",
        bridge=bridge,
    )
    bundle = dereference_envelope_bundle(env, bridge)
    assert len(bundle.neighborhood_edges) == 1
    assert bundle.neighborhood_edges[0]["target"] == "@rcg/code/node_alpha_impl"
    assert ("lookup_bindings_for_uri", "@rcg/plan/node_alpha") in calls

    bus = MindLogisticsBus()
    unauth_env = build_reference_envelope(
        "m1",
        "m3a",
        "@rcg/plan/node_alpha",
        relation="requests_build",
        intent="implement_node",
        bridge=bridge,
    )
    rerouted = bus.route_logistics_envelope(unauth_env, bridge=bridge)
    assert rerouted.receiver_module == "operations_coordinating"
    assert rerouted.control_ref == "@rcg/ops/reroute/tick_0001"
    assert ("register_ops_reroute_node", "@rcg/ops/reroute/tick_0001") in calls


def test_violation_to_audit_dict_over_1000_char_message_bounds_under_512_bytes() -> None:
    """Verify >1000-char messages still serialize <=512 UTF-8 bytes with intact violation_code."""
    long_msg = "oversized violation narrative eta_build=12 " + ("z" * 1100)
    err = ReferenceOnlyViolationError(
        long_msg,
        violation_code=ETA_FIREWALL_VIOLATION,
        offending_field="control_ref",
        offending_value_preview="@rcg/ops/eta_build_" + ("y" * 200),
        envelope_id="env_0099_operations_coordinating_to_code_builder",
        sender_module="operations_coordinating",
        receiver_module="code_builder",
    )
    audit = err.to_audit_dict()
    encoded = json.dumps(audit, sort_keys=True).encode("utf-8")
    assert len(encoded) <= 512
    assert audit["violation_code"] == ETA_FIREWALL_VIOLATION
    assert audit["message"].startswith(f"[{ETA_FIREWALL_VIOLATION}]")
    assert "eta_build" not in audit["message"].lower()


def test_helpers_chronology_gate_and_raw_vs_invalid_uri_boundary() -> None:
    """Verify helper functions, ChronologyInertGate.current_tau(), and exact URI violation boundaries."""
    # Helper functions
    assert normalize_module_id("m3") == "code_builder"
    assert normalize_module_id("M4") == "laboratory"
    assert strip_eta_from_text("hello  eta_ticks=3  world") == "hello world"
    assert strip_eta_from_text(None) == ""  # type: ignore[arg-type]
    payload = {"ok": "keep eta_debug=4", "budget": 5, "nested": [{"turn_budget": 1, "x": 2}]}
    assert strip_eta_from_payload(payload) == {"ok": "keep", "nested": [{"x": 2}]}
    assert "budget" in payload

    # ChronologyInertGate
    default_gate = ChronologyInertGate()
    assert default_gate.tau == pytest.approx(0.5)
    assert default_gate.delta == pytest.approx(0.0)
    assert default_gate.current_tau() == pytest.approx(0.5)
    custom_gate = ChronologyInertGate(tau=0.6, delta=0.15)
    assert custom_gate.current_tau() == pytest.approx(0.75)

    # Exact boundary: plain internal ASCII spaces -> INVALID_RCG_URI; control whitespace/code -> RAW_PAYLOAD_IN_URI
    for space_only_uri in ("@rcg/plan/has space", "@rcg/a b/c"):
        with pytest.raises(ReferenceOnlyViolationError) as exc_space:
            normalize_rcg_uri(space_only_uri)
        assert exc_space.value.violation_code == INVALID_RCG_URI

    for raw_marker_uri in (
        "@rcg/plan/line1\nline2",
        "@rcg/plan/col1\tcol2",
        "@rcg/code/def secret(): pass",
        "@rcg/lab/AssertionError: boom",
        "@rcg/code/```python\nx=1\n```",
    ):
        with pytest.raises(ReferenceOnlyViolationError) as exc_raw:
            normalize_rcg_uri(raw_marker_uri)
        assert exc_raw.value.violation_code == RAW_PAYLOAD_IN_URI
