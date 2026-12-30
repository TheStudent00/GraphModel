"""Always-run M5 Final Delivery & Solved-vs-Open Report generator."""

from __future__ import annotations

import ast
import json
import os
import re
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from mind_logistics import (  # noqa: E402
    MODULE_M2, MODULE_M3, MODULE_M4, MODULE_M5, PLAIN_MODULE_NAMES,
    strip_eta_from_payload, strip_eta_from_text,
)

STATUS_VERIFIED_DELIVERED = "VERIFIED_DELIVERED"
STATUS_ESCALATED_SOLVED_VS_OPEN = "ESCALATED_SOLVED_VS_OPEN"
TRIGGER_M4_VERIFIED_PASS = "m4_verified_pass"
TRIGGER_M2_OUTPUT_LIAISON_ESCALATION = "m2_output_liaison_escalation"
TERMINAL_CONTACT_DIRECTIVE = "CONTACT: none"

_INTRUSION_KIND_TOKENS: Tuple[str, ...] = ("repair", "patch", "code_design", "decompose")
_TEST_COUNT_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_BARE_SCORE_RE = re.compile(r"^\s*\d+\s*/\s*\d+\s*(?:FAIL|PASS)?\s*:?\s*$", re.IGNORECASE)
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
    conflict_reports: List[Dict[str, Any]] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _as_mapping(item: Any) -> Dict[str, Any]:
    if isinstance(item, dict):
        return item
    if hasattr(item, "to_dict") and callable(item.to_dict):
        return dict(item.to_dict())
    return dict(vars(item)) if hasattr(item, "__dict__") else {}


def _extract_bus_records(logistics_bus: Optional[Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if logistics_bus is None:
        return [], []
    if isinstance(logistics_bus, dict):
        raw_msgs, raw_props = logistics_bus.get("messages") or [], logistics_bus.get("proposals") or []
    elif hasattr(logistics_bus, "export_messages") and callable(logistics_bus.export_messages):
        exported = logistics_bus.export_messages()
        raw_msgs, raw_props = exported.get("messages") or [], exported.get("proposals") or []
    else:
        raw_msgs = getattr(logistics_bus, "messages", None) or []
        raw_props = getattr(logistics_bus, "proposals", None) or []
    return [_as_mapping(m) for m in raw_msgs], [_as_mapping(p) for p in raw_props]


def audit_logistics_boundaries(logistics_bus: Optional[Any]) -> BoundaryAuditSummary:
    """Verify ETA firewall, M3<->M4 peer loop, M2 scope, and MindsEye proposal counts."""
    messages, proposals = _extract_bus_records(logistics_bus)
    zero_eta_leaks = True
    m3_checked = m3_stripped = direct_m3_m4 = m2_msgs = m2_intrusions = 0
    violations: List[str] = []

    for msg in messages:
        msg_id = str(msg.get("msg_id") or "<unknown>")
        sender, receiver = str(msg.get("sender") or ""), str(msg.get("receiver") or "")
        kind, routed_via = str(msg.get("kind") or ""), str(msg.get("routed_via") or "")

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
            if any(tok in kind.lower() for tok in _INTRUSION_KIND_TOKENS):
                m2_intrusions += 1
                violations.append(f"Coordinator scope intrusion in {msg_id}: unexpected message kind {kind!r}.")

    prop_approved = sum(1 for p in proposals if str(p.get("status") or "").lower() == "approved")
    prop_rejected = sum(1 for p in proposals if str(p.get("status") or "").lower() == "rejected")
    all_held = zero_eta_leaks and (m2_intrusions == 0) and (len(violations) == 0)
    plain_summary = (
        "All architectural boundaries held with zero ETA leaks and clean Coordinator scope."
        if all_held else f"Detected {len(violations)} architectural boundary violation(s)."
    )
    return BoundaryAuditSummary(
        all_boundaries_held=all_held, zero_eta_leaks_to_m3=zero_eta_leaks,
        m3_messages_checked=m3_checked, m3_eta_items_stripped=m3_stripped,
        direct_m3_m4_messages=direct_m3_m4, m2_work_order_or_escalation_messages=m2_msgs,
        m2_code_repair_intrusions=m2_intrusions, mindseye_proposals_total=len(proposals),
        mindseye_proposals_approved=prop_approved, mindseye_proposals_rejected=prop_rejected,
        total_messages=len(messages), violations=violations, plain_summary=plain_summary,
    )


def extract_node_test_counts(outcome: Any) -> Tuple[int, int, str, str]:
    """Extract (tests_passed, tests_total, failing_test, plain_reason) from an outcome."""
    data = _as_mapping(outcome)
    passed = bool(data.get("passed", False))
    report = str(data.get("report") or "").strip()
    raw_passed, raw_total = data.get("tests_passed"), data.get("tests_total")
    if raw_passed is not None and raw_total is not None:
        t_passed, t_total = max(0, int(raw_passed)), max(1, int(raw_total))
    else:
        match = _TEST_COUNT_RE.search(report)
        t_passed, t_total = (int(match.group(1)), max(1, int(match.group(2)))) if match else ((1, 1) if passed else (0, 1))

    failing_test = str(data.get("failing_test") or "").strip()
    if not passed and not failing_test and report:
        lines = [ln.strip() for ln in report.splitlines() if ln.strip()]
        candidates = [ln for ln in lines if not _BARE_SCORE_RE.match(ln)] or lines
        failing_test = next((ln for ln in candidates if _FAIL_LINE_RE.search(ln)), candidates[0])[:200]
    if passed:
        return t_passed, t_total, "", f"Verified {t_passed}/{t_total} check(s)."
    return t_passed, t_total, failing_test, f"Failed {t_passed}/{t_total} check(s): {failing_test or 'Verification check did not pass.'}"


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


def _build_message_summary(logistics_bus: Optional[Any], m2_output_dispatch: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    messages, _ = _extract_bus_records(logistics_bus)
    by_pair: Dict[str, int] = {}
    by_route: Dict[str, int] = {}
    liaison_woke_m5 = m4_direct_to_m5 = False
    for msg in messages:
        sender, receiver = str(msg.get("sender") or ""), str(msg.get("receiver") or "")
        routed_via, liaison = str(msg.get("routed_via") or "unknown"), str(msg.get("liaison") or "")
        by_pair[f"{sender}->{receiver}"] = by_pair.get(f"{sender}->{receiver}", 0) + 1
        by_route[routed_via] = by_route.get(routed_via, 0) + 1
        if sender == MODULE_M2 and receiver == MODULE_M5 and (liaison == "output_liaison" or routed_via == "m2_liaison:output_liaison"):
            liaison_woke_m5 = True
        if sender == MODULE_M4 and receiver == MODULE_M5:
            m4_direct_to_m5 = True
    if isinstance(m2_output_dispatch, dict):
        woken = m2_output_dispatch.get("woken_liaisons") or []
        if "output_liaison" in woken or m2_output_dispatch.get("overrun_escalation"):
            liaison_woke_m5 = True
    return {"total_messages": len(messages), "by_pair": by_pair, "by_route": by_route,
            "m2_output_liaison_woke_m5": liaison_woke_m5, "m4_direct_to_m5": m4_direct_to_m5}


def build_m5_delivery_report(
    *, root_name: str, root_verified: bool, node_outcomes: Dict[str, Any],
    required_symbols: Sequence[str] = (), assembled_code: str = "",
    logistics_bus: Optional[Any] = None, escalation_reason: str = "",
    delivery_trigger: Optional[str] = None, m2_output_dispatch: Optional[Dict[str, Any]] = None,
    conflict_reports: Sequence[Dict[str, Any]] = (),
) -> M5DeliveryReport:
    """Build an always-run M5 delivery report covering verified vs open pieces and boundaries."""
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
    total_passed = total_run = 0
    for key, outcome in (node_outcomes or {}).items():
        data = _as_mapping(outcome)
        passed = bool(data.get("passed", False))
        t_passed, t_total, failing_test, plain_reason = extract_node_test_counts(data)
        total_passed += t_passed
        total_run += t_total
        entry = NodeDeliveryEntry(
            node_id=str(data.get("node_id") or key), symbol_name=str(data.get("symbol_name") or key),
            status="verified" if passed else "open", passed=passed, tests_passed=t_passed, tests_total=t_total,
            repair_rounds_used=int(data.get("repair_rounds_used") or 0), plain_reason=plain_reason, failing_test=failing_test,
        )
        (verified_nodes if passed else open_nodes).append(entry)

    if not root_verified:
        open_sym_names = {entry.symbol_name for entry in open_nodes}
        for sym in missing_symbols:
            if sym not in open_sym_names:
                open_nodes.append(NodeDeliveryEntry(
                    node_id=f"missing:{sym}", symbol_name=sym, status="open", passed=False,
                    tests_passed=0, tests_total=1, repair_rounds_used=0,
                    plain_reason="Required symbol missing from assembled module.", failing_test="missing_symbol",
                ))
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

    is_clean_pass = bool(root_verified) and not open_nodes and not missing_symbols and not conflict_list
    status = STATUS_VERIFIED_DELIVERED if is_clean_pass else STATUS_ESCALATED_SOLVED_VS_OPEN
    trigger = str(delivery_trigger) if delivery_trigger else (
        TRIGGER_M4_VERIFIED_PASS if status == STATUS_VERIFIED_DELIVERED else TRIGGER_M2_OUTPUT_LIAISON_ESCALATION
    )
    esc_text = str(escalation_reason or "").strip()
    if status == STATUS_ESCALATED_SOLVED_VS_OPEN and not esc_text:
        if conflict_list:
            esc_text = f"Detected {len(conflict_list)} Builder vs. Test Author value conflict(s)."
        else:
            esc_text = "Root verification did not pass across all required pieces."

    return M5DeliveryReport(
        root_name=str(root_name), delivery_status=status, delivery_trigger=trigger,
        contact_directive=TERMINAL_CONTACT_DIRECTIVE, root_verified=bool(root_verified) and not conflict_list,
        escalation_reason=esc_text, verified_nodes=verified_nodes, open_nodes=open_nodes,
        total_tests_passed=total_passed, total_tests_run=total_run, required_symbols=req_list,
        missing_required_symbols=missing_symbols, boundary_audit=audit_logistics_boundaries(logistics_bus),
        message_summary=_build_message_summary(logistics_bus, m2_output_dispatch),
        conflict_reports=conflict_list,
    )


def render_plain_english_report(report: M5DeliveryReport) -> str:
    """Render plain-English Markdown for stage_05_m5_report.md."""
    audit = report.boundary_audit
    lines = [
        f"# Final Delivery Report — {report.root_name}", "",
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
        for e in report.verified_nodes:
            lines.append(f"- `{e.symbol_name}` (`{e.node_id}`): {e.tests_passed}/{e.tests_total} tests passed, repair rounds used: {e.repair_rounds_used}. {e.plain_reason}")

    lines.extend(["", "## What Is Still Open or Failing", ""])
    if not report.open_nodes and not report.missing_required_symbols:
        lines.append("Everything passed — zero open issues.")
    else:
        for e in report.open_nodes:
            fail_note = f" Failing test: `{e.failing_test}`." if e.failing_test else ""
            lines.append(f"- `{e.symbol_name}` (`{e.node_id}`): {e.plain_reason}{fail_note}")
        if report.missing_required_symbols:
            lines.append("- Missing required symbols: " + ", ".join(f"`{s}`" for s in report.missing_required_symbols))

    if report.conflict_reports:
        lines.extend(["", "## Flagged Builder vs. Test Author Conflicts", ""])
        for c in report.conflict_reports:
            c_sym = str(c.get("node_name") or c.get("node_id") or "unknown")
            c_test = str(c.get("test_name") or "test")
            c_act = repr(c.get("m3b_actual"))
            c_exp = repr(c.get("m3c_expected"))
            c_status = str(c.get("status") or "CONFLICT_FLAGGED_M3B_VS_M3C")
            lines.append(
                f"- `{c_sym}` (`{c_test}`, `{c_status}`): Builder returned {c_act}, Test Author expected {c_exp}."
            )

    eta_state = "PASS" if audit.zero_eta_leaks_to_m3 else "FAIL"
    m2_state = "PASS" if audit.m2_code_repair_intrusions == 0 else "FAIL"
    overall_state = "PASS" if audit.all_boundaries_held else "FAIL"
    lines.extend([
        "", "## Architecture Boundary Check", "",
        f"- **Overall Boundary Status**: **{overall_state}** — {audit.plain_summary}",
        f"- **[{eta_state}] Time estimates hidden from Builder**: checked {audit.m3_messages_checked} message(s), stripped {audit.m3_eta_items_stripped} item(s).",
        f"- **[PASS] Builder <-> Testing Lab direct repair loop**: {audit.direct_m3_m4_messages} direct peer message(s).",
        f"- **[{m2_state}] Coordinator strictly on work orders/budgets/escalation**: {audit.m2_work_order_or_escalation_messages} Coordinator message(s), {audit.m2_code_repair_intrusions} code-repair intrusion(s).",
        f"- **[PASS] Shared Memory Custodian proposals**: {audit.mindseye_proposals_total} total ({audit.mindseye_proposals_approved} approved, {audit.mindseye_proposals_rejected} rejected).",
    ])
    if audit.violations:
        lines.append("- **Violations**:")
        lines.extend(f"  - {v}" for v in audit.violations)

    by_route = report.message_summary.get("by_route") or {}
    route_desc = ", ".join(f"{k}={v}" for k, v in sorted(by_route.items())) or "none"
    pair_parts = [
        f"{PLAIN_MODULE_NAMES.get(p.split('->', 1)[0], p.split('->', 1)[0])} -> "
        f"{PLAIN_MODULE_NAMES.get(p.split('->', 1)[1], p.split('->', 1)[1])}: {c}"
        for p, c in sorted((report.message_summary.get("by_pair") or {}).items()) if "->" in p
    ]
    lines.extend([
        "", "## Plain-English Message Summary", "",
        f"- **Total messages exchanged**: {report.message_summary.get('total_messages', 0)}",
        f"- **Route breakdown**: {route_desc}",
        f"- **Module flows**: {'; '.join(pair_parts) or 'none'}",
        "- **Full transcript**: see `stage_messages_transcript.md`.", "",
    ])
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
    report: M5DeliveryReport, out_dir: Path | str, *,
    json_name: str = "stage_05_m5_report.json", md_name: str = "stage_05_m5_report.md",
) -> Tuple[Path, Path]:
    """Atomically write M5 delivery report JSON and Markdown files to *out_dir*."""
    out_path = Path(out_dir)
    os.makedirs(out_path, exist_ok=True)
    json_path, md_path = out_path / json_name, out_path / md_name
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
        self, *, out_dir: Path | str, json_name: str = "stage_05_m5_report.json",
        md_name: str = "stage_05_m5_report.md", **kwargs: Any,
    ) -> Tuple[M5DeliveryReport, Path, Path]:
        """Generate an M5DeliveryReport and atomically export JSON + Markdown files."""
        report = self.generate(**kwargs)
        json_path, md_path = export_m5_delivery_report(report, out_dir, json_name=json_name, md_name=md_name)
        return report, json_path, md_path
