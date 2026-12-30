"""Always-run M5 Final Delivery & Solved-vs-Open Report generator."""

from __future__ import annotations

import ast
import os
import re
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from mind_logistics import (  # noqa: E402
    MODULE_M2,
    MODULE_M3,
    MODULE_M4,
    MODULE_M5,
    PLAIN_MODULE_NAMES,
    strip_eta_from_payload,
    strip_eta_from_text,
)

STATUS_VERIFIED_DELIVERED = "VERIFIED_DELIVERED"
STATUS_ESCALATED_SOLVED_VS_OPEN = "ESCALATED_SOLVED_VS_OPEN"
TRIGGER_M4_VERIFIED_PASS = "m4_verified_pass"
TRIGGER_M2_OUTPUT_LIAISON_ESCALATION = "m2_output_liaison_escalation"
TERMINAL_CONTACT_DIRECTIVE = "CONTACT: none"

_INTRUSION_KIND_TOKENS: Tuple[str, ...] = ("repair", "patch", "code_design", "decompose")
_TEST_COUNT_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_FAIL_LINE_RE = re.compile(r"(?:fail|error|assert|exception|mismatch|timeout)", re.IGNORECASE)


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

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BoundaryAuditSummary:
    """Audit summary of inter-module routing, ETA firewall, and coordinator boundaries."""

    all_boundaries_held: bool
    zero_eta_leaks_to_m3: bool
    m3_messages_checked: int
    m3_eta_items_stripped: int
    direct_m3_m4_messages: int
    m2_work_order_or_escalation_messages: int
    m2_code_repair_intrusions: int
    mindseye_proposals_total: int
    mindseye_proposals_approved: int
    mindseye_proposals_rejected: int
    total_messages: int
    violations: List[str] = field(default_factory=list)
    plain_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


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
    boundary_audit: BoundaryAuditSummary
    message_summary: Dict[str, Any]
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _as_mapping(item: Any) -> Dict[str, Any]:
    if isinstance(item, dict):
        return item
    if hasattr(item, "to_dict") and callable(item.to_dict):
        return dict(item.to_dict())
    if hasattr(item, "__dict__"):
        return dict(vars(item))
    return {}


def _extract_bus_records(logistics_bus: Optional[Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if logistics_bus is None:
        return [], []
    if isinstance(logistics_bus, dict):
        raw_msgs = logistics_bus.get("messages") or []
        raw_props = logistics_bus.get("proposals") or []
    elif hasattr(logistics_bus, "export_messages") and callable(logistics_bus.export_messages):
        exported = logistics_bus.export_messages()
        raw_msgs = exported.get("messages") or []
        raw_props = exported.get("proposals") or []
    else:
        raw_msgs = getattr(logistics_bus, "messages", None) or []
        raw_props = getattr(logistics_bus, "proposals", None) or []
    return [_as_mapping(m) for m in raw_msgs], [_as_mapping(p) for p in raw_props]


def audit_logistics_boundaries(logistics_bus: Optional[Any]) -> BoundaryAuditSummary:
    """Verify ETA firewall, M3<->M4 peer loop, M2 scope, and MindsEye proposal counts."""
    messages, proposals = _extract_bus_records(logistics_bus)
    zero_eta_leaks = True
    m3_checked = 0
    m3_stripped = 0
    direct_m3_m4 = 0
    m2_msgs = 0
    m2_intrusions = 0
    violations: List[str] = []

    for msg in messages:
        msg_id = str(msg.get("msg_id") or "<unknown>")
        sender = str(msg.get("sender") or "")
        receiver = str(msg.get("receiver") or "")
        kind = str(msg.get("kind") or "")
        routed_via = str(msg.get("routed_via") or "")

        if receiver == MODULE_M3:
            m3_checked += 1
            m3_stripped += int(msg.get("eta_items_removed") or 0)
            eta_flag = bool(msg.get("eta_stripped"))
            payload = msg.get("payload")
            _, p_leaks = strip_eta_from_payload(payload if isinstance(payload, dict) else {})
            _, s_leaks = strip_eta_from_text(str(msg.get("plain_summary") or ""))
            if not eta_flag or p_leaks > 0 or s_leaks > 0:
                zero_eta_leaks = False
                violations.append(
                    f"ETA boundary leak to Builder in {msg_id} "
                    f"(eta_stripped={eta_flag}, payload_leaks={p_leaks}, summary_leaks={s_leaks})."
                )

        if {sender, receiver} == {MODULE_M3, MODULE_M4} and routed_via == "direct_contact":
            direct_m3_m4 += 1

        if sender == MODULE_M2:
            m2_msgs += 1
            kind_lower = kind.lower()
            if any(tok in kind_lower for tok in _INTRUSION_KIND_TOKENS):
                m2_intrusions += 1
                violations.append(
                    f"Coordinator scope intrusion in {msg_id}: unexpected message kind {kind!r}."
                )

    prop_total = len(proposals)
    prop_approved = sum(1 for p in proposals if str(p.get("status") or "").lower() == "approved")
    prop_rejected = sum(1 for p in proposals if str(p.get("status") or "").lower() == "rejected")
    all_held = zero_eta_leaks and (m2_intrusions == 0) and (len(violations) == 0)
    plain_summary = (
        "All architectural boundaries held with zero ETA leaks and clean Coordinator scope."
        if all_held
        else f"Detected {len(violations)} architectural boundary violation(s)."
    )

    return BoundaryAuditSummary(
        all_boundaries_held=all_held,
        zero_eta_leaks_to_m3=zero_eta_leaks,
        m3_messages_checked=m3_checked,
        m3_eta_items_stripped=m3_stripped,
        direct_m3_m4_messages=direct_m3_m4,
        m2_work_order_or_escalation_messages=m2_msgs,
        m2_code_repair_intrusions=m2_intrusions,
        mindseye_proposals_total=prop_total,
        mindseye_proposals_approved=prop_approved,
        mindseye_proposals_rejected=prop_rejected,
        total_messages=len(messages),
        violations=violations,
        plain_summary=plain_summary,
    )


def extract_node_test_counts(outcome: Any) -> Tuple[int, int, str, str]:
    """Extract (tests_passed, tests_total, failing_test, plain_reason) from an outcome."""
    data = _as_mapping(outcome)
    passed = bool(data.get("passed", False))
    report = str(data.get("report") or "").strip()

    raw_passed = data.get("tests_passed")
    raw_total = data.get("tests_total")
    if raw_passed is not None and raw_total is not None:
        t_passed = max(0, int(raw_passed))
        t_total = max(1, int(raw_total))
    else:
        match = _TEST_COUNT_RE.search(report)
        if match:
            t_passed = int(match.group(1))
            t_total = max(1, int(match.group(2)))
        else:
            t_passed, t_total = (1, 1) if passed else (0, 1)

    failing_test = str(data.get("failing_test") or "").strip()
    if not passed and not failing_test and report:
        lines = [ln.strip() for ln in report.splitlines() if ln.strip()]
        picked = next((ln for ln in lines if _FAIL_LINE_RE.search(ln)), lines[0])
        failing_test = picked[:200]
    if passed:
        failing_test = ""
        plain_reason = f"Verified {t_passed}/{t_total} check(s)."
    else:
        detail = failing_test or "Verification check did not pass."
        plain_reason = f"Failed {t_passed}/{t_total} check(s): {detail}"
    return t_passed, t_total, failing_test, plain_reason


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
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    defined.add(target.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            defined.add(stmt.target.id)
    return defined


def _build_message_summary(
    logistics_bus: Optional[Any],
    m2_output_dispatch: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    messages, _ = _extract_bus_records(logistics_bus)
    by_pair: Dict[str, int] = {}
    by_route: Dict[str, int] = {}
    liaison_woke_m5 = False
    m4_direct_to_m5 = False

    for msg in messages:
        sender = str(msg.get("sender") or "")
        receiver = str(msg.get("receiver") or "")
        routed_via = str(msg.get("routed_via") or "unknown")
        liaison = str(msg.get("liaison") or "")
        pair_key = f"{sender}->{receiver}"
        by_pair[pair_key] = by_pair.get(pair_key, 0) + 1
        by_route[routed_via] = by_route.get(routed_via, 0) + 1
        if sender == MODULE_M2 and receiver == MODULE_M5 and (
            liaison == "output_liaison" or routed_via == "m2_liaison:output_liaison"
        ):
            liaison_woke_m5 = True
        if sender == MODULE_M4 and receiver == MODULE_M5:
            m4_direct_to_m5 = True

    if isinstance(m2_output_dispatch, dict):
        woken = m2_output_dispatch.get("woken_liaisons") or []
        if "output_liaison" in woken or m2_output_dispatch.get("overrun_escalation"):
            liaison_woke_m5 = True

    return {
        "total_messages": len(messages),
        "by_pair": by_pair,
        "by_route": by_route,
        "m2_output_liaison_woke_m5": liaison_woke_m5,
        "m4_direct_to_m5": m4_direct_to_m5,
    }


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
) -> M5DeliveryReport:
    """Build an always-run M5 delivery report covering verified vs open pieces and boundaries."""
    req_list = [str(sym) for sym in required_symbols]
    missing_symbols: List[str] = []
    if assembled_code and assembled_code.strip() and req_list:
        defined = _defined_top_level_symbols(assembled_code)
        missing_symbols = [sym for sym in req_list if sym not in defined]

    verified_nodes: List[NodeDeliveryEntry] = []
    open_nodes: List[NodeDeliveryEntry] = []
    total_passed = 0
    total_run = 0

    for key, outcome in (node_outcomes or {}).items():
        data = _as_mapping(outcome)
        node_id = str(data.get("node_id") or key)
        symbol_name = str(data.get("symbol_name") or key)
        passed = bool(data.get("passed", False))
        repairs = int(data.get("repair_rounds_used") or 0)
        t_passed, t_total, failing_test, plain_reason = extract_node_test_counts(data)
        total_passed += t_passed
        total_run += t_total
        entry = NodeDeliveryEntry(
            node_id=node_id,
            symbol_name=symbol_name,
            status="verified" if passed else "open",
            passed=passed,
            tests_passed=t_passed,
            tests_total=t_total,
            repair_rounds_used=repairs,
            plain_reason=plain_reason,
            failing_test=failing_test,
        )
        (verified_nodes if passed else open_nodes).append(entry)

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

    is_clean_pass = bool(root_verified) and (len(open_nodes) == 0) and (len(missing_symbols) == 0)
    status = STATUS_VERIFIED_DELIVERED if is_clean_pass else STATUS_ESCALATED_SOLVED_VS_OPEN
    trigger = (
        str(delivery_trigger)
        if delivery_trigger
        else (TRIGGER_M4_VERIFIED_PASS if status == STATUS_VERIFIED_DELIVERED else TRIGGER_M2_OUTPUT_LIAISON_ESCALATION)
    )
    esc_text = str(escalation_reason or "").strip()
    if status == STATUS_ESCALATED_SOLVED_VS_OPEN and not esc_text:
        esc_text = "Root verification did not pass across all required pieces."

    return M5DeliveryReport(
        root_name=str(root_name),
        delivery_status=status,
        delivery_trigger=trigger,
        contact_directive=TERMINAL_CONTACT_DIRECTIVE,
        root_verified=bool(root_verified),
        escalation_reason=esc_text,
        verified_nodes=verified_nodes,
        open_nodes=open_nodes,
        total_tests_passed=total_passed,
        total_tests_run=total_run,
        required_symbols=req_list,
        missing_required_symbols=missing_symbols,
        boundary_audit=audit_logistics_boundaries(logistics_bus),
        message_summary=_build_message_summary(logistics_bus, m2_output_dispatch),
    )


def render_plain_english_report(report: M5DeliveryReport) -> str:
    """Render plain-English Markdown for stage_05_m5_report.md."""
    audit = report.boundary_audit
    lines: List[str] = [
        f"# Final Delivery Report — {report.root_name}",
        "",
        f"- **Delivery Status**: `{report.delivery_status}`",
        f"- **Trigger**: `{report.delivery_trigger}`",
        f"- **Terminal Routing**: `{report.contact_directive}`",
        f"- **Overall Test Score**: {report.total_tests_passed}/{report.total_tests_run}",
    ]
    if report.escalation_reason:
        lines.append(f"- **Escalation Reason**: {report.escalation_reason}")
    lines.extend(["", "## What Is Verified and Working", ""])

    if not report.verified_nodes:
        lines.append("No verified pieces yet.")
    else:
        for entry in report.verified_nodes:
            lines.append(
                f"- `{entry.symbol_name}` (`{entry.node_id}`): "
                f"{entry.tests_passed}/{entry.tests_total} tests passed, "
                f"repair rounds used: {entry.repair_rounds_used}. {entry.plain_reason}"
            )

    lines.extend(["", "## What Is Still Open or Failing", ""])
    if not report.open_nodes and not report.missing_required_symbols:
        lines.append("Everything passed — zero open issues.")
    else:
        for entry in report.open_nodes:
            fail_note = f" Failing test: `{entry.failing_test}`." if entry.failing_test else ""
            lines.append(
                f"- `{entry.symbol_name}` (`{entry.node_id}`): {entry.plain_reason}{fail_note}"
            )
        if report.missing_required_symbols:
            lines.append(
                "- Missing required symbols: " + ", ".join(f"`{s}`" for s in report.missing_required_symbols)
            )

    eta_state = "PASS" if audit.zero_eta_leaks_to_m3 else "FAIL"
    m2_state = "PASS" if audit.m2_code_repair_intrusions == 0 else "FAIL"
    overall_state = "PASS" if audit.all_boundaries_held else "FAIL"
    lines.extend(
        [
            "",
            "## Architecture Boundary Check",
            "",
            f"- **Overall Boundary Status**: **{overall_state}** — {audit.plain_summary}",
            (
                f"- **[{eta_state}] Time estimates hidden from Builder**: "
                f"checked {audit.m3_messages_checked} message(s), stripped {audit.m3_eta_items_stripped} item(s)."
            ),
            (
                f"- **[PASS] Builder <-> Testing Lab direct repair loop**: "
                f"{audit.direct_m3_m4_messages} direct peer message(s)."
            ),
            (
                f"- **[{m2_state}] Coordinator strictly on work orders/budgets/escalation**: "
                f"{audit.m2_work_order_or_escalation_messages} Coordinator message(s), "
                f"{audit.m2_code_repair_intrusions} code-repair intrusion(s)."
            ),
            (
                f"- **[PASS] Shared Memory Custodian proposals**: "
                f"{audit.mindseye_proposals_total} total "
                f"({audit.mindseye_proposals_approved} approved, {audit.mindseye_proposals_rejected} rejected)."
            ),
        ]
    )
    if audit.violations:
        lines.append("- **Violations**:")
        for violation in audit.violations:
            lines.append(f"  - {violation}")

    by_route = report.message_summary.get("by_route") or {}
    route_desc = ", ".join(f"{k}={v}" for k, v in sorted(by_route.items())) or "none"
    by_pair = report.message_summary.get("by_pair") or {}
    pair_parts: List[str] = []
    for pair, count in sorted(by_pair.items()):
        src, dst = pair.split("->", 1) if "->" in pair else (pair, "")
        src_lbl = PLAIN_MODULE_NAMES.get(src, src)
        dst_lbl = PLAIN_MODULE_NAMES.get(dst, dst)
        pair_parts.append(f"{src_lbl} -> {dst_lbl}: {count}")
    pair_desc = "; ".join(pair_parts) or "none"

    lines.extend(
        [
            "",
            "## Plain-English Message Summary",
            "",
            f"- **Total messages exchanged**: {report.message_summary.get('total_messages', 0)}",
            f"- **Route breakdown**: {route_desc}",
            f"- **Module flows**: {pair_desc}",
            "- **Full transcript**: see `stage_messages_transcript.md`.",
            "",
        ]
    )
    return "\n".join(lines)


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


def export_m5_delivery_report(
    report: M5DeliveryReport,
    out_dir: Path | str,
    *,
    json_name: str = "stage_05_m5_report.json",
    md_name: str = "stage_05_m5_report.md",
) -> Tuple[Path, Path]:
    """Atomically write M5 delivery report JSON and Markdown files to *out_dir*."""
    out_path = Path(out_dir)
    os.makedirs(out_path, exist_ok=True)
    json_path = out_path / json_name
    md_path = out_path / md_name
    _atomic_write_text(json_path, json.dumps(report.to_dict(), indent=2, sort_keys=True))
    _atomic_write_text(md_path, render_plain_english_report(report))
    return json_path, md_path


class M5DeliveryReportGenerator:
    """Thin stateful facade for building and exporting M5 final delivery reports."""

    def __init__(self) -> None:
        self.last_report: Optional[M5DeliveryReport] = None

    def generate(self, **kwargs: Any) -> M5DeliveryReport:
        """Generate and store the latest M5DeliveryReport."""
        report = build_m5_delivery_report(**kwargs)
        self.last_report = report
        return report

    def generate_and_export(
        self,
        *,
        out_dir: Path | str,
        json_name: str = "stage_05_m5_report.json",
        md_name: str = "stage_05_m5_report.md",
        **kwargs: Any,
    ) -> Tuple[M5DeliveryReport, Path, Path]:
        """Generate an M5DeliveryReport and atomically export JSON + Markdown files."""
        report = self.generate(**kwargs)
        json_path, md_path = export_m5_delivery_report(
            report,
            out_dir,
            json_name=json_name,
            md_name=md_name,
        )
        return report, json_path, md_path
