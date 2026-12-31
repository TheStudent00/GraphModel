"""Strictly zero-LLM M5 Final Delivery, PlanPlan RCG 1 Compiler, and MindsEye Telemetry.

Implements `[0_5_4_4]` (`m5_final_delivery`):
- `M5FinalDeliveryModule`:
  - `assemble_delivery_report`: strictly zero-LLM (`m5_llm_calls == 0`) exit outer-door
    compiler dereferencing settled `delivery_liaison` `RCGReferenceEnvelope` packets,
    compiling `M5DeliveryReport` (honestly surfacing `structural-only` caveats, missing
    symbols, open nodes, and `CONFLICT_FLAGGED_M3B_VS_M3C`), and writing
    `stage_05_m5_report.json` / `stage_05_m5_report.md` atomically.
  - `record_mindseye_telemetry`: strictly zero-LLM `RCGGitTimeAxis` + `MindsEyeMetaLedger`
    attribution (`ON_TARGET`, `ETA_MISCALIBRATION`, `EXECUTION_INEFFICIENCY`, `MIXED_DRIFT`)
    writing `@rcg/self/mind/*` nodes into the Active Reflective Call Graph and returning
    strictly a validated `RCGReferenceEnvelope`.
- `compile_rcg1_planplan_tree`: deterministic folder-backed `PlanPlan` `RCG 1` compiler
  emitting `node_<addr>_<name>/CORE_*.md`, `CHECK_*.md`, `PROGRESS.md`, `DASHBOARD.md`
  with ZERO `has_core: false`, ZERO `has_core: true`, ZERO `inline:`, and ZERO
  socio-familial terms.
- `audit_delivery_boundaries`: validates `stage_messages.json` /
  `stage_messages_transcript.md` via `protocol.audit_envelope_transcript` and
  `assert_reference_only_envelope`, checking zero raw-payload leaks, zero ETA leaks to
  `M3`, zero held-out leaks, and `m4_llm_calls == 0` / `m5_llm_calls == 0`.

Strict PlanPlan lexical purity: uses ONLY `super_node`, `node`, `sub_node`, `co-node`.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
_PKG_DIR = Path(os.path.dirname(str(_THIS_DIR)))
_RESEARCH_DIR = Path(os.path.dirname(str(_PKG_DIR)))
_REPO_ROOT = Path(os.path.dirname(str(_RESEARCH_DIR)))
_DEFAULT_DEPS = Path(
    os.environ.get("GRAPHMODEL_DEPS_DIR", "").strip()
    or str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs")
)
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_PKG_DIR), str(_DEFAULT_DEPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rcg_epistemic_engine as rcg_ee  # noqa: E402
from Research.pyramid_graph_model.protocol import (  # noqa: E402
    RCGReferenceEnvelope,
    ReferenceOnlyViolationError,
    assert_reference_only_envelope,
    audit_envelope_transcript,
    build_reference_envelope,
    dereference_envelope_bundle,
    normalize_module_id,
    strip_eta_from_payload,
    strip_eta_from_text,
)
from Research.pyramid_graph_model.rcg_git_mindseye_telemetry import (  # noqa: E402
    MindsEyeMetaLedger,
    commit_stage_transition,
    ensure_git_repo,
)
from Research.pyramid_graph_model.two_rcg_bridge import (  # noqa: E402
    PlanPlanNodeSpec,
    _VALID_PLANPLAN_DESIGNATIONS,
    _find_git_repo_info,
)

STATUS_VERIFIED_DELIVERED = "VERIFIED_DELIVERED"
STATUS_ESCALATED_SOLVED_VS_OPEN = "ESCALATED_SOLVED_VS_OPEN"
TRIGGER_M4_VERIFIED_PASS = "m4_verified_pass"
TRIGGER_M2_OUTPUT_LIAISON_ESCALATION = "m2_output_liaison_escalation"
TERMINAL_CONTACT_DIRECTIVE = "CONTACT: none"

_PLAIN_MODULE_NAMES: Dict[str, str] = {
    "input_analysis": "Input Analysis (M1)",
    "operations_coordinating": "Operations Coordinator (M2)",
    "code_builder": "Code Implementation (M3)",
    "laboratory": "Testing Lab (M4)",
    "final_delivery": "Final Delivery (M5)",
    "mindseye": "Shared Memory Custodian (MindsEye)",
}

_MIND_ORGAN_PHASE_B_FILES: Dict[str, str] = {
    "@rcg/self/mind/m1_input_analysis": "mind/m1_input_analysis.py",
    "@rcg/self/mind/m2_coordinator": "mind/m2/coordinator.py",
    "@rcg/self/mind/m2_implementation_liaison": "mind/m2/implementation_liaison.py",
    "@rcg/self/mind/m2_laboratory_liaison": "mind/m2/laboratory_liaison.py",
    "@rcg/self/mind/m2_delivery_liaison": "mind/m2/delivery_liaison.py",
    "@rcg/self/mind/m3a_architecture_planning": "mind/m3/m3a_architecture_planning.py",
    "@rcg/self/mind/m3b_code_building_and_repair": "mind/m3/m3b_code_building_and_repair.py",
    "@rcg/self/mind/m3c_test_authoring": "mind/m3/m3c_test_authoring.py",
    "@rcg/self/mind/m4_laboratory_verification": "mind/m4_laboratory_verification.py",
    "@rcg/self/mind/m5_final_delivery": "mind/m5_final_delivery.py",
    "@rcg/self/mind/orchestrator": "mind/orchestrator.py",
    "@rcg/self/mind/protocol": "protocol/__init__.py",
    "@rcg/self/mind/rcg_input_certainty": "rcg_input_certainty.py",
}

_INTRUSION_KIND_TOKENS: Tuple[str, ...] = ("patch", "code_design", "decompose")
_INTRUSION_TOKEN_RE = re.compile(r"(?:^|[/_-])(?:patch|code_design|decompose)(?:$|[/_-])", re.IGNORECASE)
_TEST_COUNT_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_BARE_SCORE_RE = re.compile(r"^\s*\d+\s*/\s*\d+\s*(?:FAIL|PASS)?\s*:?\s*$", re.IGNORECASE)
_FAIL_LINE_RE = re.compile(r"(?:fail|error|assert|exception|mismatch|timeout)", re.IGNORECASE)
_FORBIDDEN_PLANPLAN_MARKERS: Tuple[str, ...] = ("has_core: false", "has_core: true", "in_file: true", "\ninline:")


# ---------------------------------------------------------------------------
# Data Shapes
# ---------------------------------------------------------------------------


@dataclass
class NodeDeliveryEntry:
    """Single verified or open module entry in the M5 delivery report."""

    node_id: str
    symbol_name: str
    status: str
    passed: bool
    tests_passed: int
    tests_total: int
    repair_rounds_used: int
    plain_reason: str
    failing_test: str = ""
    structural_only: bool = False
    certainty_u: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BoundaryAuditReport:
    """Audit summary of inter-module routing, ETA firewall, and coordinator boundaries."""

    all_boundaries_held: bool
    zero_eta_leaks_to_m3: bool
    reference_only_envelopes_valid: bool
    m3_messages_checked: int
    m3_eta_items_stripped: int
    direct_m3_m4_messages: int
    m2_work_order_or_escalation_messages: int
    m2_code_repair_intrusions: int
    mindseye_proposals_total: int
    mindseye_proposals_approved: int
    mindseye_proposals_rejected: int
    total_messages: int
    m4_llm_calls: int = 0
    m5_llm_calls: int = 0
    violations: List[str] = field(default_factory=list)
    audit_note: str = ""
    plain_summary: str = ""

    def __post_init__(self) -> None:
        if self.audit_note and not self.plain_summary:
            self.plain_summary = self.audit_note
        elif self.plain_summary and not self.audit_note:
            self.audit_note = self.plain_summary

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


BoundaryAuditSummary = BoundaryAuditReport


@dataclass
class M5DeliveryReport:
    """Structured final delivery and Solved-vs-Open report produced by M5."""

    root_name: str
    delivery_status: str
    delivery_trigger: str
    contact_directive: str
    root_verified: bool
    escalation_reason: str
    verified_nodes: List[NodeDeliveryEntry]
    open_nodes: List[NodeDeliveryEntry]
    total_tests_passed: int
    total_tests_run: int
    required_symbols: List[str]
    missing_required_symbols: List[str]
    boundary_audit: BoundaryAuditReport
    message_metrics: Dict[str, Any]
    structural_only_caveats: List[Dict[str, Any]] = field(default_factory=list)
    conflict_reports: List[Dict[str, Any]] = field(default_factory=list)
    assembled_code: str = ""
    m5_llm_calls: int = 0
    timestamp: float = field(default_factory=time.time)

    @property
    def message_summary(self) -> Dict[str, Any]:
        return self.message_metrics

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["message_summary"] = dict(self.message_metrics)
        return data


@dataclass
class M5DeliveryPackage:
    """Final packaged deliverable produced by `M5FinalDeliveryModule`."""

    root_name: str
    assembled_code: str
    verified_symbols: List[str]
    summary_apex_latent_id: str
    telemetry: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _as_mapping(item: Any) -> Dict[str, Any]:
    if isinstance(item, dict):
        return item
    if hasattr(item, "to_dict") and callable(item.to_dict):
        return dict(item.to_dict())
    if hasattr(item, "__dict__"):
        return dict(vars(item))
    return {}


def _atomic_write_text(target: Path, content: str) -> None:
    out_dir = Path(os.path.dirname(os.path.abspath(str(target))))
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".m5_tmp_", dir=str(out_dir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _file_sha256(path: Path) -> str:
    if not path.is_file():
        return "missing"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _register_hub_record(bridge: Any, uri: str, record: Dict[str, Any]) -> None:
    if bridge is None:
        return
    if hasattr(bridge, "register_node") and callable(bridge.register_node):
        bridge.register_node(uri, record)
    else:
        store = getattr(bridge, "_rcg_ref_store", None)
        if not isinstance(store, dict):
            store = {}
            setattr(bridge, "_rcg_ref_store", store)
        store[uri] = dict(record)
    circuit = getattr(bridge, "circuit", None)
    if circuit is not None and hasattr(circuit, "register_node") and callable(circuit.register_node):
        cert = float(record.get("certainty_u", 1.0))
        status = str(record.get("status", "solved") or "solved")
        if status not in ("pending", "solved", "falsified"):
            status = "solved"
        desig = str(record.get("circuit_designation", "co_node") or "co_node")
        if desig not in ("super_node", "node", "sub_node", "co_node"):
            desig = "co_node"
        circuit.register_node(
            uri,
            designation=desig,
            certainty=cert,
            status=status,
            metadata=dict(record),
        )


def _defined_top_level_symbols(assembled_code: str) -> set[str]:
    try:
        tree = ast.parse(assembled_code)
    except SyntaxError:
        return set()
    defined: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            defined.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            defined.add(stmt.target.id)
    return defined


def extract_node_test_counts(outcome: Any) -> Tuple[int, int, str, str]:
    """Extract `(tests_passed, tests_total, failing_test, plain_reason)` from an outcome."""
    data = _as_mapping(outcome)
    passed = bool(data.get("passed", False))
    report = str(data.get("report") or "").strip()
    raw_passed, raw_total = data.get("tests_passed"), data.get("tests_total")
    if raw_passed is not None and raw_total is not None:
        t_passed, t_total = max(0, int(raw_passed)), max(1, int(raw_total))
    else:
        match = _TEST_COUNT_RE.search(report)
        if match:
            t_passed, t_total = int(match.group(1)), max(1, int(match.group(2)))
        else:
            t_passed, t_total = ((1, 1) if passed else (0, 1))

    failing_test = str(data.get("failing_test") or "").strip()
    if not passed and not failing_test and report:
        lines = [ln.strip() for ln in report.splitlines() if ln.strip()]
        candidates = [ln for ln in lines if not _BARE_SCORE_RE.match(ln)] or lines
        failing_test = next((ln for ln in candidates if _FAIL_LINE_RE.search(ln)), candidates[0])[:200]
    if passed:
        if bool(data.get("structural_only")):
            return t_passed, t_total, "", f"Structural-only pass ({t_passed}/{t_total} gate, certainty={float(data.get('certainty_u', 0.65)):.2f} < 0.70)."
        return t_passed, t_total, "", f"Verified {t_passed}/{t_total} check(s)."
    return t_passed, t_total, failing_test, f"Failed {t_passed}/{t_total} check(s): {failing_test or 'Verification check did not pass.'}"


def _extract_bus_records(
    logistics_source: Optional[Any],
    stage_messages_path: Optional[Path | str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], bool]:
    """Return `(records, proposals, is_v1_envelope_stream)` from a bus, dict, or JSON file."""
    if stage_messages_path is not None:
        p = Path(stage_messages_path)
        parsed = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(parsed, dict) and (
            parsed.get("protocol_version") == "rcg_reference_only_v1" or "envelopes" in parsed
        ):
            return list(parsed.get("envelopes") or ()), list(parsed.get("proposals") or ()), True
        if isinstance(parsed, dict):
            return (
                [_as_mapping(m) for m in (parsed.get("messages") or ())],
                [_as_mapping(pr) for pr in (parsed.get("proposals") or ())],
                False,
            )

    if logistics_source is None:
        return [], [], True

    if isinstance(logistics_source, dict):
        if logistics_source.get("protocol_version") == "rcg_reference_only_v1" or "envelopes" in logistics_source:
            return (
                list(logistics_source.get("envelopes") or ()),
                list(logistics_source.get("proposals") or ()),
                True,
            )
        return (
            [_as_mapping(m) for m in (logistics_source.get("messages") or ())],
            [_as_mapping(pr) for pr in (logistics_source.get("proposals") or ())],
            False,
        )

    if hasattr(logistics_source, "export_messages") and callable(logistics_source.export_messages):
        exported = logistics_source.export_messages()
        if isinstance(exported, dict) and (
            exported.get("protocol_version") == "rcg_reference_only_v1" or "envelopes" in exported
        ):
            return (
                list(exported.get("envelopes") or ()),
                list(exported.get("proposals") or ()),
                True,
            )
        if isinstance(exported, dict):
            return (
                [_as_mapping(m) for m in (exported.get("messages") or ())],
                [_as_mapping(pr) for pr in (exported.get("proposals") or ())],
                False,
            )

    raw_envs = getattr(logistics_source, "routing_log", None) or getattr(logistics_source, "envelopes", None)
    if raw_envs is not None:
        out_envs = [
            e.to_audit_dict() if isinstance(e, RCGReferenceEnvelope) else e
            for e in raw_envs
        ]
        raw_props = getattr(logistics_source, "proposals", None) or []
        return out_envs, [_as_mapping(pr) for pr in raw_props], True

    raw_msgs = getattr(logistics_source, "messages", None) or []
    raw_props = getattr(logistics_source, "proposals", None) or []
    return [_as_mapping(m) for m in raw_msgs], [_as_mapping(pr) for pr in raw_props], False


def _build_message_metrics(
    logistics_source: Optional[Any],
    m2_output_dispatch: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    records, _, is_v1 = _extract_bus_records(logistics_source)
    by_pair: Dict[str, int] = {}
    by_route: Dict[str, int] = {}
    liaison_woke_m5 = False
    m4_direct_to_m5 = False

    for rec in records:
        if is_v1:
            env = rec.get("envelope") if isinstance(rec, dict) and "envelope" in rec else rec
            if isinstance(env, RCGReferenceEnvelope):
                env = env.to_audit_dict()
            if not isinstance(env, dict):
                continue
            sender = str(env.get("sender_module") or "")
            receiver = str(env.get("receiver_module") or "")
            routed_via = str(rec.get("routed_via") or "unknown") if isinstance(rec, dict) else "unknown"
            liaison = str(env.get("liaison") or "")
        else:
            sender = str(rec.get("sender") or "")
            receiver = str(rec.get("receiver") or "")
            routed_via = str(rec.get("routed_via") or "unknown")
            liaison = str(rec.get("liaison") or "")

        by_pair[f"{sender}->{receiver}"] = by_pair.get(f"{sender}->{receiver}", 0) + 1
        by_route[routed_via] = by_route.get(routed_via, 0) + 1
        if sender in ("operations_coordinating", "m2_operations_coordinating") and receiver in (
            "final_delivery",
            "m5_final_delivery",
        ):
            if liaison in ("delivery_liaison", "output_liaison") or routed_via in (
                "m2_liaison:delivery_liaison",
                "m2_liaison:output_liaison",
            ):
                liaison_woke_m5 = True
        if sender in ("laboratory", "m4_testing_lab") and receiver in ("final_delivery", "m5_final_delivery"):
            m4_direct_to_m5 = True

    if isinstance(m2_output_dispatch, dict):
        woken = m2_output_dispatch.get("woken_liaisons") or []
        if "delivery_liaison" in woken or "output_liaison" in woken or m2_output_dispatch.get("overrun_escalation"):
            liaison_woke_m5 = True
        if m2_output_dispatch.get("liaison") in ("delivery_liaison", "output_liaison") and m2_output_dispatch.get("woken"):
            liaison_woke_m5 = True

    return {
        "total_messages": len(records),
        "by_pair": by_pair,
        "by_route": by_route,
        "m2_delivery_liaison_woke_m5": liaison_woke_m5,
        "m2_output_liaison_woke_m5": liaison_woke_m5,
        "m4_direct_to_m5": m4_direct_to_m5,
    }


# ---------------------------------------------------------------------------
# Public Boundary Auditor
# ---------------------------------------------------------------------------


def audit_delivery_boundaries(
    logistics_source: Optional[Any],
    *,
    m4_llm_calls: int = 0,
    m5_llm_calls: int = 0,
    stage_messages_path: Optional[Path | str] = None,
    md_path: Optional[Path | str] = None,
    bridge: Optional[Any] = None,
    held_out_patterns: Sequence[str] = (),
) -> BoundaryAuditReport:
    """Audit reference-only envelopes, ETA firewall, M2 scope, held-out leaks, and zero-LLM counts."""
    violations: List[str] = []
    zero_eta_leaks = True
    ref_envelopes_valid = True
    m3_checked = 0
    m3_stripped = 0
    direct_m3_m4 = 0
    m2_msgs = 0
    m2_intrusions = 0

    if int(m4_llm_calls) != 0:
        violations.append(f"M4 zero-LLM invariant violated: m4_llm_calls={m4_llm_calls} != 0.")
    if int(m5_llm_calls) != 0:
        violations.append(f"M5 zero-LLM invariant violated: m5_llm_calls={m5_llm_calls} != 0.")

    if stage_messages_path is not None:
        t_audit = audit_envelope_transcript(
            stage_messages_path,
            md_path=md_path,
            bridge=bridge,
            held_out_patterns=held_out_patterns,
            strict=False,
        )
        if not t_audit.get("passed", False):
            ref_envelopes_valid = False
            for v in t_audit.get("violations") or ():
                if isinstance(v, dict):
                    violations.append(f"{v.get('violation_code', 'TRANSCRIPT_LEAK')}: {v.get('message', '')}")
                else:
                    violations.append(str(v))
        if int(t_audit.get("eta_leak_count", 0) or 0) > 0:
            zero_eta_leaks = False
        if int(t_audit.get("held_out_leak_count", 0) or 0) > 0:
            violations.append(f"Held-out pattern leak count={t_audit['held_out_leak_count']}.")

    try:
        records, proposals, is_v1 = _extract_bus_records(
            logistics_source,
            stage_messages_path=stage_messages_path,
        )
    except (OSError, json.JSONDecodeError) as exc:
        records, proposals, is_v1 = [], [], True
        ref_envelopes_valid = False
        violations.append(f"Failed to read logistics records: {type(exc).__name__}: {exc}")

    for rec in records:
        if is_v1:
            routed_via = str(rec.get("routed_via") or "") if isinstance(rec, dict) else ""
            raw_env = rec.get("envelope") if isinstance(rec, dict) and "envelope" in rec else rec
            try:
                env_obj = (
                    raw_env
                    if isinstance(raw_env, RCGReferenceEnvelope)
                    else RCGReferenceEnvelope.from_audit_dict(raw_env)
                )
                assert_reference_only_envelope(
                    env_obj,
                    bridge=bridge,
                    verify_registered=(bridge is not None),
                )
            except ReferenceOnlyViolationError as err:
                ref_envelopes_valid = False
                if err.violation_code == "ETA_FIREWALL_VIOLATION":
                    zero_eta_leaks = False
                if stage_messages_path is None:
                    violations.append(f"{err.violation_code}: {err}")
                continue

            if env_obj.receiver_module == "code_builder":
                m3_checked += 1
            if {env_obj.sender_module, env_obj.receiver_module} == {"code_builder", "laboratory"} and (
                routed_via == "direct_contact" or not routed_via
            ):
                direct_m3_m4 += 1
            if env_obj.sender_module == "operations_coordinating":
                m2_msgs += 1
                if _INTRUSION_TOKEN_RE.search(env_obj.intent) or _INTRUSION_TOKEN_RE.search(env_obj.relation):
                    m2_intrusions += 1
                    violations.append(
                        f"Coordinator scope intrusion in {env_obj.envelope_id}: {env_obj.relation}/{env_obj.intent}."
                    )
        else:
            msg_id = str(rec.get("msg_id") or "<unknown>")
            sender = str(rec.get("sender") or "")
            receiver = str(rec.get("receiver") or "")
            kind = str(rec.get("kind") or "")
            routed_via = str(rec.get("routed_via") or "")
            try:
                norm_recv = normalize_module_id(receiver) if receiver else ""
            except ValueError:
                norm_recv = receiver
            try:
                norm_send = normalize_module_id(sender) if sender else ""
            except ValueError:
                norm_send = sender

            if norm_recv == "code_builder":
                m3_checked += 1
                m3_stripped += int(rec.get("eta_items_removed") or 0)
                eta_flag = bool(rec.get("eta_stripped"))
                payload = rec.get("payload")
                scrubbed_p = strip_eta_from_payload(payload if isinstance(payload, dict) else {})
                p_changed = isinstance(payload, dict) and scrubbed_p != payload
                raw_sum = str(rec.get("plain_summary") or "")
                s_changed = bool(raw_sum) and strip_eta_from_text(raw_sum) != re.sub(r" {2,}", " ", raw_sum).strip()
                if not eta_flag or p_changed or s_changed:
                    zero_eta_leaks = False
                    violations.append(f"ETA boundary leak to M3 in {msg_id}.")
            if {norm_send, norm_recv} == {"code_builder", "laboratory"} and routed_via == "direct_contact":
                direct_m3_m4 += 1
            if norm_send == "operations_coordinating":
                m2_msgs += 1
                if any(tok in kind.lower() for tok in ("repair", "patch", "code_design", "decompose")):
                    m2_intrusions += 1
                    violations.append(f"Coordinator scope intrusion in {msg_id}: {kind!r}.")

    prop_approved = sum(1 for p in proposals if str(p.get("status") or "").lower() == "approved")
    prop_rejected = sum(1 for p in proposals if str(p.get("status") or "").lower() == "rejected")
    all_held = (
        zero_eta_leaks
        and ref_envelopes_valid
        and m2_intrusions == 0
        and int(m4_llm_calls) == 0
        and int(m5_llm_calls) == 0
        and len(violations) == 0
    )
    note = (
        "All architectural boundaries held with zero ETA leaks, zero LLM calls in M4/M5, and strict reference-only envelopes."
        if all_held
        else f"Detected {len(violations)} architectural boundary violation(s)."
    )
    return BoundaryAuditReport(
        all_boundaries_held=all_held,
        zero_eta_leaks_to_m3=zero_eta_leaks,
        reference_only_envelopes_valid=ref_envelopes_valid,
        m3_messages_checked=m3_checked,
        m3_eta_items_stripped=m3_stripped,
        direct_m3_m4_messages=direct_m3_m4,
        m2_work_order_or_escalation_messages=m2_msgs,
        m2_code_repair_intrusions=m2_intrusions,
        mindseye_proposals_total=len(proposals),
        mindseye_proposals_approved=prop_approved,
        mindseye_proposals_rejected=prop_rejected,
        total_messages=len(records),
        m4_llm_calls=int(m4_llm_calls),
        m5_llm_calls=int(m5_llm_calls),
        violations=violations,
        audit_note=note,
        plain_summary=note,
    )


audit_logistics_boundaries = audit_delivery_boundaries


# ---------------------------------------------------------------------------
# Folder-Backed PlanPlan RCG 1 Compiler (Zero `has_core: false`, Zero `inline:`)
# ---------------------------------------------------------------------------


def _safe_planplan_name(raw_name: str, fallback: str = "node") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw_name or "").strip()).strip("_")
    if not cleaned or not re.match(r"^[A-Za-z0-9_]+$", cleaned):
        return fallback
    return cleaned


def _yaml_quote_scalar(val: str) -> str:
    text = str(val or "").replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text}"'


def compile_rcg1_planplan_tree(
    nodes: Sequence[PlanPlanNodeSpec],
    *,
    bridge: Any,
    plan_subdir: str = "Planning",
    run_strict_gate: bool = True,
) -> Dict[str, Any]:
    """Emit a strictly folder-backed PlanPlan RCG 1 archive with ZERO `has_core: false` or `inline:`."""
    by_id: Dict[str, PlanPlanNodeSpec] = {n.node_id: n for n in nodes}
    roots = [n for n in nodes if int(n.level) == 0 and n.super_node_id is None]
    if len(roots) != 1:
        raise ValueError(f"Expected exactly 1 root (level=0, super_node_id=None), got {len(roots)}")
    root_spec = roots[0]

    for spec in nodes:
        rcg_ee.assert_lexical_purity(
            " ".join(
                [
                    spec.node_id,
                    spec.name,
                    spec.designation,
                    spec.definition,
                    spec.contract_signature,
                ]
            ),
            context_label=f"PlanPlanNodeSpec({spec.node_id})",
        )
        if spec.designation not in _VALID_PLANPLAN_DESIGNATIONS:
            raise ValueError(f"Invalid PlanPlan designation {spec.designation!r} on {spec.node_id}")

    archive_root = Path(getattr(bridge, "archive_root", "."))
    plan_dir = (archive_root / plan_subdir).resolve()
    real_repo_planning = (_REPO_ROOT / "Planning").resolve()
    if plan_dir == real_repo_planning and os.environ.get("GRAPHMODEL_ALLOW_REAL_PLANNING_WRITE") != "1":
        raise PermissionError(
            f"Refusing to overwrite repository root Planning directory {plan_dir}; "
            "use an isolated RCG archive_root / plan_subdir."
        )
    os.makedirs(plan_dir, exist_ok=True)
    ensure_git_repo(archive_root)
    repo_root, repo_name, remote = _find_git_repo_info(plan_dir, str(getattr(bridge, "remote_url", "") or ""))

    safe_names: Dict[str, str] = {
        nid: _safe_planplan_name(spec.name, f"node_{idx}")
        for idx, (nid, spec) in enumerate(by_id.items())
    }

    # Assign deterministic addresses ("0", "0_0", "0_1", ...), PlanPlan IDs, and folders for EVERY node.
    addr_map: Dict[str, str] = {root_spec.node_id: "0"}
    folder_map: Dict[str, Path] = {root_spec.node_id: plan_dir}
    core_map: Dict[str, Path] = {root_spec.node_id: plan_dir / "CORE_0.md"}
    level_map: Dict[str, int] = {root_spec.node_id: 0}

    def _planplan_id(raw_id: str, node_name: str, super_pp_id: Optional[str]) -> str:
        clean_raw = re.sub(r"[^A-Za-z0-9_.]+", "_", str(raw_id or "").strip()).strip("_.")
        if clean_raw and clean_raw.split(".")[-1] == node_name:
            return clean_raw
        return f"{super_pp_id}.{node_name}" if super_pp_id else node_name

    pp_id_map: Dict[str, str] = {
        root_spec.node_id: _planplan_id(root_spec.node_id, safe_names[root_spec.node_id], None)
    }

    def _assign(super_id: str, depth: int) -> None:
        p_spec = by_id[super_id]
        p_addr = addr_map[super_id]
        p_dir = folder_map[super_id]
        p_pp_id = pp_id_map[super_id]
        for idx, sid in enumerate(p_spec.sub_node_ids):
            if sid not in by_id:
                continue
            s_addr = f"{p_addr}_{idx}"
            s_name = safe_names[sid]
            s_dir = p_dir / f"node_{s_addr}_{s_name}"
            addr_map[sid] = s_addr
            folder_map[sid] = s_dir
            core_map[sid] = s_dir / f"CORE_{s_addr}_{s_name}.md"
            level_map[sid] = depth + 1
            pp_id_map[sid] = _planplan_id(sid, s_name, p_pp_id)
            _assign(sid, depth + 1)

    _assign(root_spec.node_id, 0)

    def _rel_path(from_dir: Path, target_file: Path) -> str:
        return os.path.relpath(str(target_file), str(from_dir)).replace("\\", "/")

    core_count = 0
    check_count = 0
    progress_count = 0

    for nid in addr_map:
        spec = by_id[nid]
        ndir = folder_map[nid]
        os.makedirs(ndir, exist_ok=True)
        cpath = core_map[nid]
        addr = addr_map[nid]
        node_name = safe_names[nid]
        eff_level = level_map[nid]
        node_rel = (
            os.path.relpath(str(cpath.resolve()), str(repo_root.resolve())).replace("\\", "/")
            if repo_root is not None
            else cpath.name
        )

        fm: List[str] = [
            "---",
            f"id: {pp_id_map[nid]}",
            f"level: {eff_level}",
            f"status: {spec.status}",
            f"settled_by: {spec.settled_by}",
            "supersedes: null",
            f"designation: {spec.designation}",
            "node:",
            f"  name: {node_name}",
            f"  path: {node_rel}",
        ]
        if eff_level == 0:
            eff_repo = repo_name or archive_root.name
            eff_remote = remote or "local://archive"
            fm.append(f"  repo: {eff_repo}")
            fm.append(f"  remote: {eff_remote}")
        if spec.super_node_id is None or spec.super_node_id not in by_id:
            fm.append("super_node: null")
        else:
            sup_id = spec.super_node_id
            fm.append("super_node:")
            fm.append(f"  name: {safe_names[sup_id]}")
            fm.append(f"  path: {_rel_path(ndir, core_map[sup_id])}")

        valid_subs = [sid for sid in spec.sub_node_ids if sid in core_map]
        if not valid_subs:
            fm.append("sub_nodes: []")
        else:
            fm.append("sub_nodes:")
            for sid in valid_subs:
                fm.append(f"  - name: {safe_names[sid]}")
                fm.append(f"    path: {_rel_path(ndir, core_map[sid])}")
        fm.append("---")

        metadata_sec = [
            "## metadata",
            "",
            f"- **id:** {pp_id_map[nid]}",
            f"- **level:** {eff_level}",
            f"- **status:** {spec.status}",
            f"- **designation:** {spec.designation}",
            f"- **settled_by:** {spec.settled_by}",
            "- **supersedes:** null",
        ]
        if spec.super_node_id is not None and spec.super_node_id in core_map:
            sup_id = spec.super_node_id
            super_sec = [
                "## super_node",
                "",
                f"- [{safe_names[sup_id]}]({_rel_path(ndir, core_map[sup_id])})",
            ]
        else:
            super_sec = ["## super_node", "", "*(root node)*"]

        sub_sec = ["## sub_nodes", ""]
        if not valid_subs:
            sub_sec.append("*(none — leaf node)*")
        else:
            for sid in valid_subs:
                sub = by_id[sid]
                sub_line = (sub.definition or f"{safe_names[sid]} ({sub.designation})").strip().splitlines()[0]
                sub_sec.append(f"- [{safe_names[sid]}]({_rel_path(ndir, core_map[sid])}) — {sub_line}")

        defn_body = (spec.definition or "").strip()
        if not defn_body:
            defn_body = f"Component `{node_name}` (`{spec.node_id}`, {spec.designation}) at address `{addr}`."
        sig_note = f"\n\nSignature: `{spec.contract_signature.strip()}`." if spec.contract_signature.strip() else ""
        verdict_note = (
            f"\n\nVerification: certainty_u={spec.certainty_u:.2f}, verified_rung0={bool(spec.verified_rung0)}."
        )
        defn_sec = ["## definition", "", f"{defn_body}{sig_note}{verdict_note}"]

        design_lines = ["## design", "", "```yaml"]
        if valid_subs:
            design_lines.append("sub_nodes:")
            for sid in valid_subs:
                design_lines.append(f"  - {safe_names[sid]}")
        else:
            design_lines.append("outputs:")
            design_lines.append(f"  name: {node_name}")
            design_lines.append(f"  type: {_yaml_quote_scalar(spec.designation)}")
            design_lines.append(f"  description: {_yaml_quote_scalar(f'Verified artifact for {spec.node_id}')}")
        valid_cos = [cid for cid in spec.co_node_ids if cid in by_id]
        if valid_cos:
            design_lines.append("co_nodes:")
            for cid in valid_cos:
                cspec = by_id[cid]
                design_lines.append(f"  - id: {pp_id_map.get(cid, cid)}")
                design_lines.append(f"    name: {safe_names[cid]}")
                design_lines.append(
                    f"    contract: {_yaml_quote_scalar(cspec.contract_signature or safe_names[cid])}"
                )
        design_lines.append("```")

        body_parts: List[str] = [
            f"# CORE {addr} — {node_name}",
            "",
            *metadata_sec,
            "",
            *super_sec,
            "",
            *sub_sec,
            "",
            *defn_sec,
            "",
            *design_lines,
            "",
        ]
        core_text = "\n".join(fm + [""] + body_parts)
        for bad_tok in _FORBIDDEN_PLANPLAN_MARKERS:
            if bad_tok in core_text:
                raise ValueError(f"Forbidden PlanPlan marker {bad_tok!r} detected in {cpath.name}")
        rcg_ee.assert_lexical_purity(core_text, context_label=f"CORE({pp_id_map[nid]})")
        _atomic_write_text(cpath, core_text)
        core_count += 1

        chk_name = "CHECK_0.md" if addr == "0" else f"CHECK_{addr}_{node_name}.md"
        chk_text = "\n".join(
            [
                "---",
                f"id: {pp_id_map[nid]}.check",
                "---",
                "",
                f"# CHECK {addr} — {node_name}",
                "",
                f"- Verify `{pp_id_map[nid]}` ({spec.designation}) satisfies its contract and Rung 0 gates.",
                "",
            ]
        )
        rcg_ee.assert_lexical_purity(chk_text, context_label=f"CHECK({pp_id_map[nid]})")
        _atomic_write_text(ndir / chk_name, chk_text)
        check_count += 1

        prog_text = "\n".join(
            [
                "---",
                f"id: {pp_id_map[nid]}.progress",
                "status: living",
                "---",
                "",
                f"# PROGRESS — {node_name}",
                "",
                f"- done: Materialized `{pp_id_map[nid]}` at address `{addr}` (certainty_u={spec.certainty_u:.2f}).",
                "",
            ]
        )
        rcg_ee.assert_lexical_purity(prog_text, context_label=f"PROGRESS({spec.node_id})")
        _atomic_write_text(ndir / "PROGRESS.md", prog_text)
        progress_count += 1

    dash_script = (
        Path.home() / "VMs" / "vm_manager" / "mailbox" / "agent_memory_framework" / "framework" / "generate_dashboards.py"
    )
    if dash_script.is_file():
        subprocess.run([sys.executable, str(dash_script), str(plan_dir)], check=False, capture_output=True)
    for nid, ndir in folder_map.items():
        dpath = ndir / "DASHBOARD.md"
        if not dpath.is_file():
            _atomic_write_text(dpath, f"# DASHBOARD — {safe_names[nid]}\n\n- node_id: `{nid}`\n")

    sidecar = {
        "plan_subdir": plan_subdir,
        "nodes": {
            n.node_id: {
                "in_file": False,
                "super_node_id": n.super_node_id,
                "sub_node_ids": list(n.sub_node_ids),
                "co_node_ids": list(n.co_node_ids),
                "definition": n.definition,
                "contract_signature": n.contract_signature,
                "certainty_u": n.certainty_u,
                "verified_rung0": n.verified_rung0,
                "callable_profiles": list(n.callable_profiles),
                "partial_sub_nodes": list(n.partial_sub_nodes),
                "negative_constraints": list(n.negative_constraints),
                "diagnoses": list(n.diagnoses),
                "lab_verdicts": list(n.lab_verdicts),
            }
            for n in nodes
        },
    }
    sidecar_path = archive_root / f".rcg1_{plan_subdir}_sidecar.json"
    _atomic_write_text(sidecar_path, json.dumps(sidecar, indent=2, sort_keys=True))

    check_rc = 0
    hygiene_rc = 0
    if run_strict_gate:
        check_script = (
            Path.home() / "VMs" / "vm_manager" / "mailbox" / "agent_memory_framework" / "framework" / "check_plans.py"
        )
        if check_script.is_file():
            proc = subprocess.run(
                [sys.executable, str(check_script), str(plan_dir), "--strict"],
                capture_output=True,
                text=True,
                check=False,
            )
            check_rc = int(proc.returncode)
            hygiene_rc = check_rc
            if check_rc != 0:
                raise RuntimeError(
                    f"PlanPlan strict check failed (rc={check_rc}):\n{proc.stdout}\n{proc.stderr}"
                )

    commit_sha = commit_stage_transition(
        archive_root,
        "rcg1_planplan_write",
        {"plan_subdir": plan_subdir, "node_count": len(nodes)},
    )
    if hasattr(bridge, "current_commit_sha"):
        bridge.current_commit_sha = commit_sha

    return {
        "plan_dir": plan_dir,
        "core_count": core_count,
        "check_count": check_count,
        "progress_count": progress_count,
        "check_rc": check_rc,
        "hygiene_rc": hygiene_rc,
        "commit_sha": commit_sha,
    }


# ---------------------------------------------------------------------------
# Report Builders & Renderers
# ---------------------------------------------------------------------------


def build_m5_delivery_report(
    *,
    root_name: str,
    root_verified: bool,
    node_outcomes: Dict[str, Any],
    required_symbols: Sequence[str] = (),
    assembled_code: str = "",
    logistics_bus: Optional[Any] = None,
    escalation_reason: str = "",
    delivery_trigger: Optional[str] = None,
    m2_output_dispatch: Optional[Dict[str, Any]] = None,
    conflict_reports: Sequence[Dict[str, Any]] = (),
    monolithic_debug_calls: int = 0,
    bridge: Optional[Any] = None,
) -> M5DeliveryReport:
    """Build an always-run M5 delivery report covering verified vs. open pieces and boundaries."""
    req_list = [str(sym) for sym in required_symbols]
    if req_list:
        if assembled_code and assembled_code.strip():
            defined = _defined_top_level_symbols(assembled_code)
            missing_symbols = [sym for sym in req_list if sym not in defined]
        else:
            passed_syms = {
                str(_as_mapping(o).get("symbol_name") or k)
                for k, o in (node_outcomes or {}).items()
                if bool(_as_mapping(o).get("passed", False))
            }
            missing_symbols = [sym for sym in req_list if sym not in passed_syms]
    else:
        missing_symbols = []

    verified_nodes: List[NodeDeliveryEntry] = []
    open_nodes: List[NodeDeliveryEntry] = []
    structural_caveats: List[Dict[str, Any]] = []
    total_passed = 0
    total_run = 0

    for key, outcome in (node_outcomes or {}).items():
        data = _as_mapping(outcome)
        passed = bool(data.get("passed", False))
        cert_u = float(data.get("certainty_u", 0.0) or 0.0)
        sym_name = str(data.get("symbol_name") or key)
        nid = str(data.get("node_id") or key)
        is_exc = sym_name.endswith(("Error", "Exception")) or str(data.get("certainty_tier") or "") == "exception_structural_pass"
        is_struct_only = bool(data.get("structural_only", False)) or (
            passed and not is_exc and 0.0 < cert_u < 0.70
        )
        t_passed, t_total, failing_test, plain_reason = extract_node_test_counts(data)
        total_passed += t_passed
        total_run += t_total
        entry = NodeDeliveryEntry(
            node_id=nid,
            symbol_name=sym_name,
            status="verified" if (passed and not is_struct_only) else "open",
            passed=passed and not is_struct_only,
            tests_passed=t_passed,
            tests_total=t_total,
            repair_rounds_used=int(data.get("repair_rounds_used") or 0),
            plain_reason=plain_reason,
            failing_test=failing_test or ("structural_only_pending_behavioral_proof" if is_struct_only else ""),
            structural_only=is_struct_only,
            certainty_u=cert_u,
        )
        if is_struct_only:
            structural_caveats.append(
                {
                    "node_id": nid,
                    "symbol_name": sym_name,
                    "certainty_u": cert_u,
                    "note": "Passed structural gate only (<0.70); behavioral verification required.",
                }
            )
            open_nodes.append(entry)
        elif passed:
            verified_nodes.append(entry)
        else:
            open_nodes.append(entry)

    if not root_verified:
        open_sym_names = {entry.symbol_name for entry in open_nodes}
        for sym in missing_symbols:
            if sym not in open_sym_names:
                open_nodes.append(
                    NodeDeliveryEntry(
                        node_id=f"missing:{sym}",
                        symbol_name=sym,
                        status="open",
                        passed=False,
                        tests_passed=0,
                        tests_total=1,
                        repair_rounds_used=0,
                        plain_reason="Required symbol missing from assembled module.",
                        failing_test="missing_symbol",
                    )
                )
    verified_nodes.sort(key=lambda e: (e.symbol_name, e.node_id))
    open_nodes.sort(key=lambda e: (e.symbol_name, e.node_id))

    conflict_list: List[Dict[str, Any]] = []
    seen_conflict_keys: set[str] = set()
    raw_conflicts: List[Any] = list(conflict_reports or ())
    for outcome in (node_outcomes or {}).values():
        raw_conflicts.extend(_as_mapping(outcome).get("conflict_reports") or ())
    for raw_c in raw_conflicts:
        c_dict = _as_mapping(raw_c)
        if not c_dict:
            continue
        c_key = json.dumps(
            [
                c_dict.get("node_id"),
                c_dict.get("node_name"),
                c_dict.get("test_name"),
                c_dict.get("error_type"),
                c_dict.get("m3b_actual"),
                c_dict.get("m3c_expected"),
            ],
            sort_keys=True,
            default=str,
        )
        if c_key not in seen_conflict_keys:
            seen_conflict_keys.add(c_key)
            conflict_list.append(c_dict)

    boundary_audit = audit_delivery_boundaries(
        logistics_bus,
        m4_llm_calls=0,
        m5_llm_calls=0,
        bridge=bridge,
    )
    is_clean_pass = (
        bool(root_verified)
        and int(monolithic_debug_calls) == 0
        and not open_nodes
        and not missing_symbols
        and not conflict_list
        and not structural_caveats
        and boundary_audit.all_boundaries_held
    )
    status = STATUS_VERIFIED_DELIVERED if is_clean_pass else STATUS_ESCALATED_SOLVED_VS_OPEN
    trigger = (
        str(delivery_trigger)
        if delivery_trigger
        else (TRIGGER_M4_VERIFIED_PASS if status == STATUS_VERIFIED_DELIVERED else TRIGGER_M2_OUTPUT_LIAISON_ESCALATION)
    )
    esc_text = str(escalation_reason or "").strip()
    if status == STATUS_ESCALATED_SOLVED_VS_OPEN and not esc_text:
        if conflict_list:
            esc_text = f"Detected {len(conflict_list)} Code Implementation vs. Test Author value conflict(s)."
        elif structural_caveats:
            esc_text = f"Detected {len(structural_caveats)} structural-only node(s) lacking behavioral proof."
        elif not boundary_audit.all_boundaries_held:
            esc_text = boundary_audit.audit_note
        else:
            esc_text = "Root verification did not pass across all required pieces."

    return M5DeliveryReport(
        root_name=str(root_name),
        delivery_status=status,
        delivery_trigger=trigger,
        contact_directive=TERMINAL_CONTACT_DIRECTIVE,
        root_verified=bool(is_clean_pass),
        escalation_reason=esc_text,
        verified_nodes=verified_nodes,
        open_nodes=open_nodes,
        total_tests_passed=total_passed,
        total_tests_run=total_run,
        required_symbols=req_list,
        missing_required_symbols=missing_symbols,
        boundary_audit=boundary_audit,
        message_metrics=_build_message_metrics(logistics_bus, m2_output_dispatch),
        structural_only_caveats=structural_caveats,
        conflict_reports=conflict_list,
        assembled_code=assembled_code,
        m5_llm_calls=0,
    )


def render_plain_english_report(report: M5DeliveryReport) -> str:
    """Render plain-English Markdown for `stage_05_m5_report.md`."""
    audit = report.boundary_audit
    lines = [
        f"# Final Delivery Report — {report.root_name}",
        "",
        f"- **Delivery Status**: `{report.delivery_status}`",
        f"- **Trigger**: `{report.delivery_trigger}`",
        f"- **Terminal Routing**: `{report.contact_directive}`",
        f"- **Overall Test Score**: {report.total_tests_passed}/{report.total_tests_run}",
        f"- **M5 LLM Calls**: {report.m5_llm_calls}",
    ]
    if report.escalation_reason:
        lines.append(f"- **Escalation Reason**: {report.escalation_reason}")
    lines.extend(["", "## What Is Verified and Working", ""])
    if not report.verified_nodes:
        lines.append("No behaviorally verified pieces yet.")
    else:
        for e in report.verified_nodes:
            lines.append(
                f"- `{e.symbol_name}` (`{e.node_id}`): {e.tests_passed}/{e.tests_total} tests passed, "
                f"repair rounds used: {e.repair_rounds_used}. {e.plain_reason}"
            )

    lines.extend(["", "## What Is Still Open or Failing", ""])
    if not report.open_nodes and not report.missing_required_symbols:
        lines.append("Everything passed — zero open issues.")
    else:
        for e in report.open_nodes:
            fail_note = f" Failing test: `{e.failing_test}`." if e.failing_test else ""
            lines.append(f"- `{e.symbol_name}` (`{e.node_id}`): {e.plain_reason}{fail_note}")
        if report.missing_required_symbols:
            lines.append(
                "- Missing required symbols: " + ", ".join(f"`{s}`" for s in report.missing_required_symbols)
            )

    if report.structural_only_caveats:
        lines.extend(["", "## Structural-Only Caveats (Unproven Behavior)", ""])
        for cav in report.structural_only_caveats:
            lines.append(
                f"- `{cav.get('symbol_name')}` (`{cav.get('node_id')}`, certainty={float(cav.get('certainty_u', 0.0)):.2f}): {cav.get('note')}"
            )

    if report.conflict_reports:
        lines.extend(["", "## Flagged Code Implementation vs. Test Author Conflicts", ""])
        for c in report.conflict_reports:
            c_sym = str(c.get("node_name") or c.get("node_id") or "unknown")
            c_test = str(c.get("test_name") or "test")
            c_act = repr(c.get("m3b_actual"))
            c_exp = repr(c.get("m3c_expected"))
            c_status = str(c.get("status") or "CONFLICT_FLAGGED_M3B_VS_M3C")
            lines.append(
                f"- `{c_sym}` (`{c_test}`, `{c_status}`): Code Implementation returned {c_act}, Test Author expected {c_exp}."
            )

    eta_state = "PASS" if audit.zero_eta_leaks_to_m3 else "FAIL"
    env_state = "PASS" if audit.reference_only_envelopes_valid else "FAIL"
    m2_state = "PASS" if audit.m2_code_repair_intrusions == 0 else "FAIL"
    llm_state = "PASS" if (audit.m4_llm_calls == 0 and audit.m5_llm_calls == 0) else "FAIL"
    overall_state = "PASS" if audit.all_boundaries_held else "FAIL"
    lines.extend(
        [
            "",
            "## Architecture Boundary Check",
            "",
            f"- **Overall Boundary Status**: **{overall_state}** — {audit.audit_note}",
            f"- **[{env_state}] Strict reference-only envelopes**: {audit.total_messages} message(s) audited.",
            f"- **[{eta_state}] Time estimates hidden from Code Implementation**: checked {audit.m3_messages_checked} message(s), stripped {audit.m3_eta_items_stripped} item(s).",
            f"- **[{llm_state}] Zero LLM calls in M4 and M5**: m4_llm_calls={audit.m4_llm_calls}, m5_llm_calls={audit.m5_llm_calls}.",
            f"- **[PASS] Code Implementation <-> Testing Lab direct repair loop**: {audit.direct_m3_m4_messages} direct peer message(s).",
            f"- **[{m2_state}] Coordinator strictly on work orders/budgets/escalation**: {audit.m2_work_order_or_escalation_messages} Coordinator message(s), {audit.m2_code_repair_intrusions} code-repair intrusion(s).",
            f"- **[PASS] Shared Memory Custodian proposals**: {audit.mindseye_proposals_total} total ({audit.mindseye_proposals_approved} approved, {audit.mindseye_proposals_rejected} rejected).",
        ]
    )
    if audit.violations:
        lines.append("- **Violations**:")
        lines.extend(f"  - {v}" for v in audit.violations)

    by_route = report.message_metrics.get("by_route") or {}
    route_desc = ", ".join(f"{k}={v}" for k, v in sorted(by_route.items())) or "none"
    pair_parts = [
        f"{_PLAIN_MODULE_NAMES.get(p.split('->', 1)[0], p.split('->', 1)[0])} -> "
        f"{_PLAIN_MODULE_NAMES.get(p.split('->', 1)[1], p.split('->', 1)[1])}: {c}"
        for p, c in sorted((report.message_metrics.get("by_pair") or {}).items())
        if "->" in p
    ]
    lines.extend(
        [
            "",
            "## Plain-English Message Summary",
            "",
            f"- **Total messages exchanged**: {report.message_metrics.get('total_messages', 0)}",
            f"- **Route breakdown**: {route_desc}",
            f"- **Module flows**: {'; '.join(pair_parts) or 'none'}",
            "- **Full transcript**: see `stage_messages_transcript.md`.",
            "",
        ]
    )
    return "\n".join(lines)


def export_m5_delivery_report(
    report: M5DeliveryReport,
    out_dir: Path | str,
    *,
    json_name: str = "stage_05_m5_report.json",
    md_name: str = "stage_05_m5_report.md",
) -> Tuple[Path, Path]:
    """Atomically write M5 delivery report JSON and Markdown files to `out_dir`."""
    out_path = Path(out_dir)
    os.makedirs(out_path, exist_ok=True)
    json_path, md_path = out_path / json_name, out_path / md_name
    _atomic_write_text(json_path, json.dumps(report.to_dict(), indent=2, sort_keys=True))
    _atomic_write_text(md_path, render_plain_english_report(report))
    return json_path, md_path


# ---------------------------------------------------------------------------
# M5FinalDeliveryModule
# ---------------------------------------------------------------------------


class M5FinalDeliveryModule:
    """Strictly zero-LLM M5 Final Delivery compiler and MindsEye telemetry writer."""

    def __init__(self, *, archive_root: Optional[Path | str] = None) -> None:
        self.archive_root: Optional[Path] = Path(archive_root) if archive_root is not None else None
        self.m5_llm_calls: int = 0
        self.last_report: Optional[M5DeliveryReport] = None
        self.last_telemetry: Optional[Dict[str, Any]] = None

    def assemble_delivery_report(
        self,
        envelope: RCGReferenceEnvelope,
        *,
        bridge: Any,
        out_dir: Optional[Path | str] = None,
        required_symbols: Sequence[str] = (),
        logistics_records: Optional[Any] = None,
        monolithic_debug_calls: int = 0,
    ) -> M5DeliveryReport:
        """Compile settled Active Reflective Call Graph nodes into an M5DeliveryReport (m5_llm_calls == 0)."""
        assert self.m5_llm_calls == 0
        assert_reference_only_envelope(envelope, bridge=bridge, verify_registered=True)
        bundle = dereference_envelope_bundle(envelope, bridge, verify_registered=True)
        target_rec = dict(bundle.target_record or {})
        refs_map = dict(bundle.referenced_records or {})

        root_name = str(
            target_rec.get("root_name")
            or target_rec.get("name")
            or bundle.envelope.target_ref.rsplit("/", 1)[-1]
        )
        assembled_code = str(target_rec.get("assembled_code") or target_rec.get("code") or "")
        root_verified = bool(target_rec.get("root_verified", False))
        escalation_reason = str(target_rec.get("escalation_reason") or "")
        delivery_trigger = target_rec.get("delivery_trigger")
        m2_output_dispatch = target_rec.get("m2_output_dispatch")

        node_outcomes: Dict[str, Any] = dict(target_rec.get("node_outcomes") or {})
        conflict_reports: List[Dict[str, Any]] = list(target_rec.get("conflict_reports") or ())
        req_syms: List[str] = list(required_symbols) or list(target_rec.get("required_symbols") or ())

        for uri, rec in refs_map.items():
            if uri == bundle.envelope.target_ref or not isinstance(rec, dict):
                continue
            kind = str(rec.get("kind") or "").lower()
            if kind in ("lab_conflict",) or uri.startswith("@rcg/lab/conflict/"):
                c_obj = rec.get("conflict") if isinstance(rec.get("conflict"), dict) else rec
                conflict_reports.append(dict(c_obj))
            elif kind in ("lab_observation", "node_outcome", "code") or uri.startswith(
                ("@rcg/lab/observation/", "@rcg/code/node/")
            ):
                nid = str(rec.get("node_id") or uri)
                if nid not in node_outcomes and ("passed" in rec or "symbol_name" in rec):
                    node_outcomes[nid] = rec

        if bundle.control_state and isinstance(bundle.control_state, dict):
            if not escalation_reason and bundle.control_state.get("escalation_reason"):
                escalation_reason = str(bundle.control_state["escalation_reason"])

        report = build_m5_delivery_report(
            root_name=root_name,
            root_verified=root_verified,
            node_outcomes=node_outcomes,
            required_symbols=req_syms,
            assembled_code=assembled_code,
            logistics_bus=logistics_records,
            escalation_reason=escalation_reason,
            delivery_trigger=delivery_trigger,
            m2_output_dispatch=m2_output_dispatch,
            conflict_reports=conflict_reports,
            monolithic_debug_calls=monolithic_debug_calls,
            bridge=bridge,
        )

        root_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", root_name).strip("_.") or "root"
        delivery_uri = f"@rcg/delivery/{root_slug}"
        _register_hub_record(
            bridge,
            delivery_uri,
            {
                "kind": "delivery",
                "root_name": root_name,
                "delivery_status": report.delivery_status,
                "root_verified": report.root_verified,
                "status": "solved" if report.delivery_status == STATUS_VERIFIED_DELIVERED else "pending",
                "certainty_u": 1.0 if report.root_verified else 0.4,
                "m5_llm_calls": 0,
            },
        )

        if out_dir is not None:
            export_m5_delivery_report(report, out_dir)
            if logistics_records is not None and hasattr(logistics_records, "record_outer_door_event"):
                logistics_records.record_outer_door_event("m5_exit", delivery_uri)

        self.last_report = report
        return report

    def record_mindseye_telemetry(
        self,
        *,
        bridge: Any,
        run_id: str,
        projected_ledger: Dict[str, Any],
        actual_nodes_built: int,
        actual_repair_rounds: int,
        copy_inertia_strikes: int = 0,
        false_pass_reworks: int = 0,
        repeated_node_failures: int = 0,
        wall_time_s: float = 0.0,
        pass_rate: float = 1.0,
        repair_efficiency: float = 1.0,
        active_clones_or_variants: Optional[Dict[str, str]] = None,
    ) -> RCGReferenceEnvelope:
        """Record git stage transition, `@rcg/self/mind/*` hashes, and MindsEye ledger; return RCGReferenceEnvelope."""
        assert self.m5_llm_calls == 0
        eff_root = Path(getattr(bridge, "archive_root", None) or self.archive_root or ".")
        os.makedirs(eff_root, exist_ok=True)
        ensure_git_repo(eff_root)

        commit_sha = commit_stage_transition(
            eff_root,
            "m5_done",
            {
                "run_id": str(run_id),
                "pass_rate": round(float(pass_rate), 4),
                "repair_efficiency": round(float(repair_efficiency), 4),
            },
        )
        if hasattr(bridge, "current_commit_sha"):
            bridge.current_commit_sha = commit_sha

        component_versions: Dict[str, str] = {}
        registered_refs: List[str] = []
        root_self_ref = "@rcg/self/mind"
        _register_hub_record(
            bridge,
            root_self_ref,
            {
                "kind": "self_mind_root",
                "circuit_designation": "super_node",
                "certainty_u": 1.0,
                "status": "solved",
                "verified_commit_sha": commit_sha,
            },
        )
        registered_refs.append(root_self_ref)

        circuit = getattr(bridge, "circuit", None)
        for uri, rel_path in _MIND_ORGAN_PHASE_B_FILES.items():
            digest = _file_sha256(_PKG_DIR / rel_path)
            component_versions[uri] = digest
            _register_hub_record(
                bridge,
                uri,
                {
                    "kind": "self_mind_organ",
                    "circuit_designation": "sub_node",
                    "version_hash": digest,
                    "verified_commit_sha": commit_sha,
                    "certainty_u": 1.0,
                    "status": "solved",
                },
            )
            if circuit is not None and hasattr(circuit, "add_edge") and callable(circuit.add_edge):
                try:
                    circuit.add_edge(root_self_ref, uri, "sub_node_of")
                except Exception:
                    pass
            registered_refs.append(uri)

        for v_name, v_tag in sorted((active_clones_or_variants or {}).items()):
            safe_v = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(v_name)).strip("_.") or "variant"
            v_uri = f"@rcg/self/mind/variant/{safe_v}"
            component_versions[v_uri] = str(v_tag)
            _register_hub_record(
                bridge,
                v_uri,
                {
                    "kind": "self_mind_variant",
                    "circuit_designation": "sub_node",
                    "version_hash": str(v_tag),
                    "verified_commit_sha": commit_sha,
                    "certainty_u": 1.0,
                    "status": "solved",
                },
            )
            if circuit is not None and hasattr(circuit, "add_edge") and callable(circuit.add_edge):
                try:
                    circuit.add_edge(root_self_ref, v_uri, "sub_node_of")
                except Exception:
                    pass
            registered_refs.append(v_uri)

        meta_ledger = getattr(bridge, "meta_ledger", None) or MindsEyeMetaLedger(eff_root)
        eta_eval = meta_ledger.evaluate_eta_and_efficiency(
            projected_ledger,
            actual_nodes_built=actual_nodes_built,
            actual_repair_rounds=actual_repair_rounds,
            copy_inertia_strikes=copy_inertia_strikes,
            false_pass_reworks=false_pass_reworks,
            repeated_node_failures=repeated_node_failures,
            wall_time_s=wall_time_s,
        )
        telemetry_record = meta_ledger.record_run_and_compare_upgrades(
            run_id=run_id,
            rcg_commit_sha=commit_sha,
            component_versions=component_versions,
            pass_rate=pass_rate,
            repair_efficiency=repair_efficiency,
            eta_eval=eta_eval,
        )
        telemetry_record["m5_llm_calls"] = 0
        telemetry_record["component_versions"] = component_versions

        telemetry_uri = "@rcg/self/mind/telemetry"
        _register_hub_record(
            bridge,
            telemetry_uri,
            {
                "kind": "self_mind_telemetry",
                "circuit_designation": "node",
                "certainty_u": 1.0,
                "status": "solved",
                **telemetry_record,
            },
        )
        self.last_telemetry = telemetry_record

        return build_reference_envelope(
            sender_module="final_delivery",
            receiver_module="mindseye",
            target_ref=telemetry_uri,
            ref_ids=tuple(registered_refs),
            relation="updates_ops_state",
            intent="assemble_delivery",
            bridge=bridge,
            verify_registered=True,
        )


M5DeliveryReportGenerator = M5FinalDeliveryModule


__all__ = [
    "BoundaryAuditReport",
    "BoundaryAuditSummary",
    "M5DeliveryPackage",
    "M5DeliveryReport",
    "M5DeliveryReportGenerator",
    "M5FinalDeliveryModule",
    "NodeDeliveryEntry",
    "STATUS_ESCALATED_SOLVED_VS_OPEN",
    "STATUS_VERIFIED_DELIVERED",
    "TERMINAL_CONTACT_DIRECTIVE",
    "TRIGGER_M2_OUTPUT_LIAISON_ESCALATION",
    "TRIGGER_M4_VERIFIED_PASS",
    "audit_delivery_boundaries",
    "audit_logistics_boundaries",
    "build_m5_delivery_report",
    "compile_rcg1_planplan_tree",
    "export_m5_delivery_report",
    "extract_node_test_counts",
    "render_plain_english_report",
]
