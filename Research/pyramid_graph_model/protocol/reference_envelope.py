"""Strict reference-only inter-module envelope schema and Write-Before-Send builder.

Implements Pillar 1 (`communication_protocol.reference_envelope`, `[0_5_1_0]`):
- Closed `VIOLATION_CODES` and `ReferenceOnlyViolationError`
- Canonical module ID normalization, ETA firewall scrubbing, and `@rcg/...` URI grammar
- Immutable, slotted `RCGReferenceEnvelope` with deterministic audit serialization
- `build_reference_envelope` Write-Before-Send factory
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Optional, Tuple

if TYPE_CHECKING:
    from .dereference_and_validation import assert_reference_only_envelope as _assert_type


# ---------------------------------------------------------------------------
# Closed Violation Codes
# ---------------------------------------------------------------------------

NON_ENVELOPE_OBJECT = "NON_ENVELOPE_OBJECT"
FORBIDDEN_PAYLOAD_KEY = "FORBIDDEN_PAYLOAD_KEY"
UNKNOWN_ENVELOPE_KEY = "UNKNOWN_ENVELOPE_KEY"
INVALID_RCG_URI = "INVALID_RCG_URI"
RAW_PAYLOAD_IN_URI = "RAW_PAYLOAD_IN_URI"
INVALID_MODULE_ID = "INVALID_MODULE_ID"
INVALID_RELATION = "INVALID_RELATION"
INVALID_INTENT = "INVALID_INTENT"
INVALID_LIAISON = "INVALID_LIAISON"
ETA_FIREWALL_VIOLATION = "ETA_FIREWALL_VIOLATION"
UNREGISTERED_RCG_REF = "UNREGISTERED_RCG_REF"
OUTER_DOOR_MISUSE = "OUTER_DOOR_MISUSE"
TRANSCRIPT_LEAK = "TRANSCRIPT_LEAK"

VIOLATION_CODES: FrozenSet[str] = frozenset(
    {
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
)


# ---------------------------------------------------------------------------
# Closed Module, Liaison, Relation, Intent, and Schema Constants
# ---------------------------------------------------------------------------

CANONICAL_MODULES: FrozenSet[str] = frozenset(
    {
        "input_analysis",
        "operations_coordinating",
        "code_builder",
        "laboratory",
        "final_delivery",
        "mindseye",
    }
)

MODULE_ALIASES: Dict[str, str] = {
    "m1": "input_analysis",
    "input_analysis": "input_analysis",
    "m2": "operations_coordinating",
    "operations_coordinating": "operations_coordinating",
    "coordinator": "operations_coordinating",
    "m3": "code_builder",
    "m3a": "code_builder",
    "m3b": "code_builder",
    "m3c": "code_builder",
    "code_builder": "code_builder",
    "code_implementation": "code_builder",
    "m4": "laboratory",
    "lab": "laboratory",
    "laboratory": "laboratory",
    "m5": "final_delivery",
    "delivery": "final_delivery",
    "final_delivery": "final_delivery",
    "mindseye": "mindseye",
}

ALLOWED_M2_LIAISONS: FrozenSet[str] = frozenset(
    {
        "implementation_liaison",
        "laboratory_liaison",
        "delivery_liaison",
    }
)

ALLOWED_ENVELOPE_RELATIONS: FrozenSet[str] = frozenset(
    {
        "dispatches",
        "supplies_context",
        "requests_build",
        "requests_repair",
        "requests_test_authoring",
        "submits_for_verification",
        "reports_verdict",
        "routes_blame",
        "flags_conflict",
        "delivers_settled",
        "proposes_global",
        "updates_ops_state",
    }
)

ALLOWED_ENVELOPE_INTENTS: FrozenSet[str] = frozenset(
    {
        "ingest_complete",
        "plan_architecture",
        "implement_node",
        "repair_node",
        "author_tests",
        "verify_node",
        "revise_beliefs",
        "escalate_conflict",
        "assemble_delivery",
        "checkpoint_ops",
        "adjudicate_global",
    }
)

ENVELOPE_ALLOWED_KEYS: FrozenSet[str] = frozenset(
    {
        "envelope_id",
        "sender_module",
        "sender_ref",
        "receiver_module",
        "receiver_ref",
        "target_ref",
        "ref_ids",
        "relation",
        "intent",
        "control_ref",
        "liaison",
        "tick",
        "timestamp",
    }
)

ENVELOPE_REQUIRED_KEYS: FrozenSet[str] = frozenset(
    {
        "envelope_id",
        "sender_module",
        "sender_ref",
        "receiver_module",
        "receiver_ref",
        "target_ref",
        "ref_ids",
        "relation",
        "intent",
    }
)

FORBIDDEN_PAYLOAD_KEYS: FrozenSet[str] = frozenset(
    {
        "payload",
        "code",
        "source",
        "prompt",
        "prose",
        "spec_text",
        "traceback",
        "error_trace",
        "test_code",
        "io_cases",
        "plain_summary",
        "evidence",
        "raw_text",
        "context",
        "messages",
    }
)

STRICT_RCG_URI_RE = re.compile(r"^@rcg(?:/[A-Za-z0-9_.-]+)+$")
_INTENT_RE = re.compile(r"^[a-z][a-z0-9_]{1,47}$")
_ETA_REF_SEGMENT_RE = re.compile(
    r"(?:^|[/_-])(?:eta|eta_build|eta_debug|eta_ticks|buffer|buffer_ticks|budget|"
    r"budget_buffer|turn_budget|hidden_budget|turns_remaining|chronology_gate)(?:$|[/_-])",
    re.IGNORECASE,
)
_ETA_TEXT_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:eta_build|eta_debug|eta_ticks|eta|budget_buffer|"
    r"turn_budget|hidden_budget|turns_remaining|buffer_ticks|chronology_gate|budget)"
    r"(?:\s*[:=]\s*[^\s,;\]\}\)]+)?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_RAW_URI_MARKERS: Tuple[str, ...] = (
    "\n",
    "\r",
    "\t",
    "def ",
    "class ",
    "import ",
    "assert ",
    "Traceback",
    "AssertionError",
    "```",
    "return ",
    "raise ",
)


# ---------------------------------------------------------------------------
# Helpers & Exception
# ---------------------------------------------------------------------------


def normalize_module_id(module_name: str) -> str:
    """Normalize a module name or alias to its canonical module identifier."""
    if not isinstance(module_name, str):
        raise ValueError(f"Module name must be a string, got {type(module_name).__name__}")
    key = module_name.strip().lower()
    if key in MODULE_ALIASES:
        return MODULE_ALIASES[key]
    raise ValueError(f"Unknown module identifier: {module_name!r}")


def strip_eta_from_text(text: str) -> str:
    """Remove ETA and budget tokens or key=value phrases from text."""
    if not isinstance(text, str):
        return ""
    scrubbed = _ETA_TEXT_RE.sub("", text)
    return re.sub(r" {2,}", " ", scrubbed).strip()


def strip_eta_from_payload(obj: Any) -> Any:
    """Recursively return a non-mutating copy with ETA/budget keys and phrases stripped."""
    if isinstance(obj, dict):
        return {
            key: strip_eta_from_payload(val)
            for key, val in obj.items()
            if not (isinstance(key, str) and _ETA_REF_SEGMENT_RE.search(key))
        }
    if isinstance(obj, list):
        return [strip_eta_from_payload(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(strip_eta_from_payload(item) for item in obj)
    if isinstance(obj, str):
        return strip_eta_from_text(obj)
    return obj


def _coerce_optional_str(value: Optional[str]) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def _sanitize_audit_preview(raw: str, max_len: int = 80) -> str:
    collapsed = re.sub(r"[\r\n\t]+", " ", raw)
    collapsed = re.sub(r" {2,}", " ", collapsed).strip()
    scrubbed = strip_eta_from_text(collapsed)
    raw_len = len(raw)
    if len(scrubbed) <= max_len:
        return scrubbed
    suffix = f"... [len={raw_len}]"
    keep = max(0, max_len - len(suffix))
    return f"{scrubbed[:keep]}{suffix}"


class ReferenceOnlyViolationError(ValueError):
    """Deterministic exception raised on any reference-only communication violation."""

    def __init__(
        self,
        message: str,
        *,
        violation_code: str,
        offending_field: str = "",
        offending_value_preview: str = "",
        envelope_id: str = "",
        sender_module: str = "",
        receiver_module: str = "",
    ) -> None:
        if violation_code not in VIOLATION_CODES:
            raise ValueError(f"Unregistered violation_code: {violation_code!r}")
        self._violation_code = violation_code
        self._offending_field = _coerce_optional_str(offending_field)
        self._offending_value_preview = _coerce_optional_str(offending_value_preview)
        self._envelope_id = _coerce_optional_str(envelope_id)
        self._sender_module = _coerce_optional_str(sender_module)
        self._receiver_module = _coerce_optional_str(receiver_module)
        super().__init__(f"[{violation_code}] {message}")

    @property
    def violation_code(self) -> str:
        return self._violation_code

    @property
    def offending_field(self) -> str:
        return self._offending_field

    @property
    def offending_value_preview(self) -> str:
        return self._offending_value_preview

    @property
    def envelope_id(self) -> str:
        return self._envelope_id

    @property
    def sender_module(self) -> str:
        return self._sender_module

    @property
    def receiver_module(self) -> str:
        return self._receiver_module

    def to_audit_dict(self) -> Dict[str, str]:
        """Serialize into a bounded (<= 512 bytes), leak-sanitized JSON-safe dict."""
        prefix = f"[{self._violation_code}] "
        raw_str = re.sub(r"[\r\n\t]+", " ", str(self)).strip()
        if raw_str.startswith(prefix):
            body = strip_eta_from_text(raw_str[len(prefix) :])
            sanitized_message = f"{prefix}{body}".rstrip()
        else:
            sanitized_message = strip_eta_from_text(raw_str)
        sanitized_preview = _sanitize_audit_preview(self._offending_value_preview, max_len=80)
        result: Dict[str, str] = {
            "envelope_id": self._envelope_id,
            "message": sanitized_message,
            "offending_field": self._offending_field,
            "offending_value_preview": sanitized_preview,
            "receiver_module": self._receiver_module,
            "sender_module": self._sender_module,
            "violation_code": self._violation_code,
        }

        def _encoded_size(d: Dict[str, str]) -> int:
            return len(json.dumps(d, sort_keys=True).encode("utf-8"))

        if _encoded_size(result) > 512:
            # Trim message first while preserving [VIOLATION_CODE] prefix if possible.
            msg = result["message"]
            while len(msg) > 8 and _encoded_size(result) > 512:
                excess = _encoded_size(result) - 512
                step = max(1, min(len(msg) - 4, excess // 2 + 4))
                msg = msg[:-step].rstrip() + "..."
                result["message"] = msg
            for field in ("offending_value_preview", "offending_field", "envelope_id", "sender_module", "receiver_module"):
                while len(result[field]) > 0 and _encoded_size(result) > 512:
                    result[field] = result[field][:-1]
            while len(result["message"]) > 0 and _encoded_size(result) > 512:
                result["message"] = result["message"][:-1]

        return result


def normalize_rcg_uri(raw_uri: str, *, field_name: str = "uri") -> str:
    """Validate and canonicalize a single @rcg/... URI string."""
    if not isinstance(raw_uri, str):
        raise ReferenceOnlyViolationError(
            f"RCG URI in {field_name} must be a string, got {type(raw_uri).__name__}",
            violation_code=INVALID_RCG_URI,
            offending_field=field_name,
            offending_value_preview=type(raw_uri).__name__,
        )

    for marker in _RAW_URI_MARKERS:
        if marker in raw_uri:
            raise ReferenceOnlyViolationError(
                f"Raw code, control whitespace, or traceback marker detected in {field_name}",
                violation_code=RAW_PAYLOAD_IN_URI,
                offending_field=field_name,
                offending_value_preview=raw_uri[:80],
            )

    uri = raw_uri.strip(" ")
    if (
        " " in uri
        or len(uri) > 256
        or not uri.startswith("@rcg/")
        or "//" in uri
    ):
        raise ReferenceOnlyViolationError(
            f"Malformed @rcg/... URI in {field_name}",
            violation_code=INVALID_RCG_URI,
            offending_field=field_name,
            offending_value_preview=uri[:80],
        )

    parts = uri.split("/")[1:]
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ReferenceOnlyViolationError(
            f"Invalid or relative path segment in {field_name}",
            violation_code=INVALID_RCG_URI,
            offending_field=field_name,
            offending_value_preview=uri[:80],
        )

    if not STRICT_RCG_URI_RE.fullmatch(uri):
        raise ReferenceOnlyViolationError(
            f"URI in {field_name} fails strict @rcg/... grammar",
            violation_code=INVALID_RCG_URI,
            offending_field=field_name,
            offending_value_preview=uri[:80],
        )

    return uri


# ---------------------------------------------------------------------------
# Immutable Reference Envelope
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RCGReferenceEnvelope:
    """Immutable 13-field reference-only inter-module handoff envelope."""

    envelope_id: str
    sender_module: str
    sender_ref: str
    receiver_module: str
    receiver_ref: str
    target_ref: str
    ref_ids: Tuple[str, ...]
    relation: str
    intent: str
    control_ref: Optional[str] = None
    liaison: Optional[str] = None
    tick: int = 0
    timestamp: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.ref_ids, tuple):
            raise ReferenceOnlyViolationError(
                "ref_ids must be an immutable tuple of @rcg/... URIs",
                violation_code=INVALID_RCG_URI,
                offending_field="ref_ids",
                offending_value_preview=type(self.ref_ids).__name__,
                envelope_id=self.envelope_id if isinstance(self.envelope_id, str) else "",
            )
        if isinstance(self.tick, bool) or not isinstance(self.tick, int) or self.tick < 0:
            raise ReferenceOnlyViolationError(
                "tick must be a non-negative integer",
                violation_code=NON_ENVELOPE_OBJECT,
                offending_field="tick",
                offending_value_preview=repr(self.tick),
                envelope_id=self.envelope_id if isinstance(self.envelope_id, str) else "",
            )
        if (
            isinstance(self.timestamp, bool)
            or not isinstance(self.timestamp, (int, float))
            or self.timestamp < 0.0
        ):
            raise ReferenceOnlyViolationError(
                "timestamp must be a non-negative float",
                violation_code=NON_ENVELOPE_OBJECT,
                offending_field="timestamp",
                offending_value_preview=repr(self.timestamp),
                envelope_id=self.envelope_id if isinstance(self.envelope_id, str) else "",
            )

    def all_refs(
        self,
        *,
        include_control: bool = True,
        include_endpoints: bool = False,
    ) -> Tuple[str, ...]:
        """Return deduplicated, insertion-ordered @rcg/... URIs anchored by target_ref."""
        ordered: List[str] = [self.target_ref]
        ordered.extend(self.ref_ids)
        if include_control and self.control_ref is not None:
            ordered.append(self.control_ref)
        if include_endpoints:
            ordered.extend((self.sender_ref, self.receiver_ref))
        return tuple(dict.fromkeys(ordered))

    def to_audit_dict(self) -> Dict[str, Any]:
        """Serialize into an exact 13-key reference-only JSON-compatible dict."""
        return {
            "envelope_id": self.envelope_id,
            "sender_module": self.sender_module,
            "sender_ref": self.sender_ref,
            "receiver_module": self.receiver_module,
            "receiver_ref": self.receiver_ref,
            "target_ref": self.target_ref,
            "ref_ids": list(self.ref_ids),
            "relation": self.relation,
            "intent": self.intent,
            "control_ref": self.control_ref,
            "liaison": self.liaison,
            "tick": int(self.tick),
            "timestamp": float(self.timestamp),
        }

    @classmethod
    def from_audit_dict(cls, data: Dict[str, Any]) -> "RCGReferenceEnvelope":
        """Reconstruct and strictly validate an RCGReferenceEnvelope from a dict."""
        if not isinstance(data, dict):
            raise ReferenceOnlyViolationError(
                f"Expected envelope dict, got {type(data).__name__}",
                violation_code=NON_ENVELOPE_OBJECT,
                offending_field="data",
                offending_value_preview=type(data).__name__,
            )

        for key in data.keys():
            if key in FORBIDDEN_PAYLOAD_KEYS:
                raise ReferenceOnlyViolationError(
                    f"Forbidden raw payload key {key!r} in envelope dict",
                    violation_code=FORBIDDEN_PAYLOAD_KEY,
                    offending_field=str(key),
                    offending_value_preview=repr(data[key])[:80],
                    envelope_id=str(data.get("envelope_id", "")),
                )

        for key in data.keys():
            if key not in ENVELOPE_ALLOWED_KEYS:
                raise ReferenceOnlyViolationError(
                    f"Unknown envelope key {key!r}",
                    violation_code=UNKNOWN_ENVELOPE_KEY,
                    offending_field=str(key),
                    offending_value_preview=str(key),
                    envelope_id=str(data.get("envelope_id", "")),
                )

        for req_key in sorted(ENVELOPE_REQUIRED_KEYS):
            if req_key not in data:
                raise ReferenceOnlyViolationError(
                    f"Missing required envelope key {req_key!r}",
                    violation_code=UNKNOWN_ENVELOPE_KEY,
                    offending_field=req_key,
                    offending_value_preview=req_key,
                    envelope_id=str(data.get("envelope_id", "")),
                )

        raw_refs = data["ref_ids"]
        if isinstance(raw_refs, (str, bytes, dict)) or not isinstance(raw_refs, (list, tuple)):
            raise ReferenceOnlyViolationError(
                "ref_ids must be a list or tuple of @rcg/... URI strings",
                violation_code=INVALID_RCG_URI,
                offending_field="ref_ids",
                offending_value_preview=type(raw_refs).__name__,
                envelope_id=str(data.get("envelope_id", "")),
            )

        env = cls(
            envelope_id=data["envelope_id"],
            sender_module=data["sender_module"],
            sender_ref=data["sender_ref"],
            receiver_module=data["receiver_module"],
            receiver_ref=data["receiver_ref"],
            target_ref=data["target_ref"],
            ref_ids=tuple(raw_refs),
            relation=data["relation"],
            intent=data["intent"],
            control_ref=data.get("control_ref", None),
            liaison=data.get("liaison", None),
            tick=data.get("tick", 0),
            timestamp=data.get("timestamp", 0.0),
        )
        from .dereference_and_validation import assert_reference_only_envelope

        return assert_reference_only_envelope(env, bridge=None, verify_registered=False)


# ---------------------------------------------------------------------------
# Write-Before-Send Constructor
# ---------------------------------------------------------------------------


def build_reference_envelope(
    sender_module: str,
    receiver_module: str,
    target_ref: str,
    ref_ids: Sequence[str] = (),
    *,
    relation: str,
    intent: str,
    control_ref: Optional[str] = None,
    liaison: Optional[str] = None,
    sender_ref: Optional[str] = None,
    receiver_ref: Optional[str] = None,
    tick: int = 0,
    timestamp: Optional[float] = None,
    envelope_id: Optional[str] = None,
    bridge: Optional[Any] = None,
    verify_registered: bool = True,
    scrub_eta_control_for_m3: bool = False,
) -> RCGReferenceEnvelope:
    """Construct, validate, and optionally Hub-verify a frozen RCGReferenceEnvelope."""
    try:
        norm_sender = normalize_module_id(sender_module)
    except ValueError as exc:
        raise ReferenceOnlyViolationError(
            str(exc),
            violation_code=INVALID_MODULE_ID,
            offending_field="sender_module",
            offending_value_preview=repr(sender_module),
        ) from exc

    try:
        norm_receiver = normalize_module_id(receiver_module)
    except ValueError as exc:
        raise ReferenceOnlyViolationError(
            str(exc),
            violation_code=INVALID_MODULE_ID,
            offending_field="receiver_module",
            offending_value_preview=repr(receiver_module),
            sender_module=norm_sender,
        ) from exc

    if liaison is not None:
        if norm_sender != "operations_coordinating" or liaison not in ALLOWED_M2_LIAISONS:
            raise ReferenceOnlyViolationError(
                f"Invalid liaison {liaison!r} for sender {norm_sender!r}",
                violation_code=INVALID_LIAISON,
                offending_field="liaison",
                offending_value_preview=repr(liaison),
                sender_module=norm_sender,
                receiver_module=norm_receiver,
            )

    if isinstance(ref_ids, (str, bytes, dict)) or not isinstance(ref_ids, Sequence):
        raise ReferenceOnlyViolationError(
            "ref_ids must be a sequence of @rcg/... URI strings, not str/bytes/mapping",
            violation_code=INVALID_RCG_URI,
            offending_field="ref_ids",
            offending_value_preview=type(ref_ids).__name__,
            sender_module=norm_sender,
            receiver_module=norm_receiver,
        )

    raw_sender_ref = (
        sender_ref
        if sender_ref is not None
        else (f"@rcg/liaison/{liaison}" if liaison else f"@rcg/module/{norm_sender}")
    )
    raw_receiver_ref = (
        receiver_ref if receiver_ref is not None else f"@rcg/module/{norm_receiver}"
    )

    norm_sender_ref = normalize_rcg_uri(raw_sender_ref, field_name="sender_ref")
    norm_receiver_ref = normalize_rcg_uri(raw_receiver_ref, field_name="receiver_ref")
    norm_target_ref = normalize_rcg_uri(target_ref, field_name="target_ref")
    norm_control_ref = (
        normalize_rcg_uri(control_ref, field_name="control_ref")
        if control_ref is not None
        else None
    )
    norm_ref_list = [normalize_rcg_uri(ref, field_name="ref_ids") for ref in ref_ids]
    dedup_refs = tuple(ref for ref in dict.fromkeys(norm_ref_list) if ref != norm_target_ref)

    if relation not in ALLOWED_ENVELOPE_RELATIONS:
        raise ReferenceOnlyViolationError(
            f"Unsupported envelope relation: {relation!r}",
            violation_code=INVALID_RELATION,
            offending_field="relation",
            offending_value_preview=repr(relation),
            sender_module=norm_sender,
            receiver_module=norm_receiver,
        )

    if (
        not isinstance(intent, str)
        or intent not in ALLOWED_ENVELOPE_INTENTS
        or not _INTENT_RE.fullmatch(intent)
    ):
        raise ReferenceOnlyViolationError(
            f"Unsupported or malformed envelope intent: {intent!r}",
            violation_code=INVALID_INTENT,
            offending_field="intent",
            offending_value_preview=repr(intent),
            sender_module=norm_sender,
            receiver_module=norm_receiver,
        )

    if norm_receiver == "code_builder":
        if _ETA_REF_SEGMENT_RE.search(norm_target_ref):
            raise ReferenceOnlyViolationError(
                "ETA/budget reference forbidden in target_ref for code_builder",
                violation_code=ETA_FIREWALL_VIOLATION,
                offending_field="target_ref",
                offending_value_preview=norm_target_ref,
                sender_module=norm_sender,
                receiver_module=norm_receiver,
            )
        for ref in dedup_refs:
            if _ETA_REF_SEGMENT_RE.search(ref):
                raise ReferenceOnlyViolationError(
                    "ETA/budget reference forbidden in ref_ids for code_builder",
                    violation_code=ETA_FIREWALL_VIOLATION,
                    offending_field="ref_ids",
                    offending_value_preview=ref,
                    sender_module=norm_sender,
                    receiver_module=norm_receiver,
                )
        if norm_control_ref is not None and _ETA_REF_SEGMENT_RE.search(norm_control_ref):
            if scrub_eta_control_for_m3:
                norm_control_ref = None
            else:
                raise ReferenceOnlyViolationError(
                    "ETA/budget reference forbidden in control_ref for code_builder",
                    violation_code=ETA_FIREWALL_VIOLATION,
                    offending_field="control_ref",
                    offending_value_preview=norm_control_ref,
                    sender_module=norm_sender,
                    receiver_module=norm_receiver,
                )

    if isinstance(tick, bool) or not isinstance(tick, int) or tick < 0:
        raise ReferenceOnlyViolationError(
            "tick must be a non-negative integer",
            violation_code=NON_ENVELOPE_OBJECT,
            offending_field="tick",
            offending_value_preview=repr(tick),
            sender_module=norm_sender,
            receiver_module=norm_receiver,
        )

    resolved_envelope_id = envelope_id or f"env_{tick:04d}_{norm_sender}_to_{norm_receiver}"
    resolved_timestamp = float(timestamp if timestamp is not None else time.time())

    env = RCGReferenceEnvelope(
        envelope_id=resolved_envelope_id,
        sender_module=norm_sender,
        sender_ref=norm_sender_ref,
        receiver_module=norm_receiver,
        receiver_ref=norm_receiver_ref,
        target_ref=norm_target_ref,
        ref_ids=dedup_refs,
        relation=relation,
        intent=intent,
        control_ref=norm_control_ref,
        liaison=liaison,
        tick=tick,
        timestamp=resolved_timestamp,
    )
    from .dereference_and_validation import assert_reference_only_envelope

    return assert_reference_only_envelope(
        env,
        bridge=bridge,
        verify_registered=verify_registered,
    )


__all__ = [
    "ALLOWED_ENVELOPE_INTENTS",
    "ALLOWED_ENVELOPE_RELATIONS",
    "ALLOWED_M2_LIAISONS",
    "CANONICAL_MODULES",
    "ENVELOPE_ALLOWED_KEYS",
    "ENVELOPE_REQUIRED_KEYS",
    "ETA_FIREWALL_VIOLATION",
    "FORBIDDEN_PAYLOAD_KEY",
    "FORBIDDEN_PAYLOAD_KEYS",
    "INVALID_INTENT",
    "INVALID_LIAISON",
    "INVALID_MODULE_ID",
    "INVALID_RCG_URI",
    "INVALID_RELATION",
    "MODULE_ALIASES",
    "NON_ENVELOPE_OBJECT",
    "OUTER_DOOR_MISUSE",
    "RAW_PAYLOAD_IN_URI",
    "RCGReferenceEnvelope",
    "ReferenceOnlyViolationError",
    "STRICT_RCG_URI_RE",
    "TRANSCRIPT_LEAK",
    "UNKNOWN_ENVELOPE_KEY",
    "UNREGISTERED_RCG_REF",
    "VIOLATION_CODES",
    "build_reference_envelope",
    "normalize_module_id",
    "normalize_rcg_uri",
    "strip_eta_from_payload",
    "strip_eta_from_text",
]
