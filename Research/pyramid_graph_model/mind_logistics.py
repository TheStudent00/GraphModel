"""Inter-module logistics bus, ETA filter, and MindsEye proposal ledger."""

from __future__ import annotations

import copy
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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

MODULE_M1 = "input_analysis"
MODULE_M2 = "operations_coordinating"
MODULE_M3 = "code_builder"
MODULE_M4 = "laboratory"
MODULE_M5 = "final_delivery"
MODULE_MINDSEYE = "mindseye"

_MODULE_ALIASES: Dict[str, str] = {
    "m1": MODULE_M1,
    "input_analysis": MODULE_M1,
    "input_module": MODULE_M1,
    "m2": MODULE_M2,
    "operations_coordinating": MODULE_M2,
    "logistics_module": MODULE_M2,
    "operations_planning": MODULE_M2,
    "m3": MODULE_M3,
    "m3a": MODULE_M3,
    "m3b": MODULE_M3,
    "code_builder": MODULE_M3,
    "coder_module": MODULE_M3,
    "worker_module": MODULE_M3,
    "builder": MODULE_M3,
    "m4": MODULE_M4,
    "laboratory": MODULE_M4,
    "lab_module": MODULE_M4,
    "verifier": MODULE_M4,
    "testing_lab": MODULE_M4,
    "m5": MODULE_M5,
    "final_delivery": MODULE_M5,
    "output_module": MODULE_M5,
    "delivery": MODULE_M5,
    "mindseye": MODULE_MINDSEYE,
    "shared_memory_custodian": MODULE_MINDSEYE,
}

PLAIN_MODULE_NAMES: Dict[str, str] = {
    MODULE_M1: "Input Module (M1)",
    MODULE_M2: "Coordinator (M2)",
    MODULE_M3: "Builder (M3)",
    MODULE_M4: "Testing Lab (M4)",
    MODULE_M5: "Final Delivery (M5)",
    MODULE_MINDSEYE: "Shared Memory Custodian (MindsEye)",
}

DEFAULT_CONTACTS: Dict[str, Tuple[str, ...]] = {
    MODULE_M1: (MODULE_M2,),
    MODULE_M2: (MODULE_M1, MODULE_M3, MODULE_M4, MODULE_M5),
    MODULE_M3: (MODULE_M4, MODULE_M2),
    MODULE_M4: (MODULE_M3, MODULE_M5, MODULE_M2),
    MODULE_M5: (MODULE_M2,),
}

_ETA_TEXT_MARKER_RE = re.compile(
    r"(?:eta_build|eta_debug|eta_ticks|buffer_ticks|INITIAL_ETA|ETA:|budget_buffer|turn_budget|hidden_budget)",
    re.IGNORECASE,
)
_ETA_PHRASE_RE = re.compile(
    r"(?i)(?:\b(?:eta_build|eta_debug|eta_ticks|buffer_ticks|initial_eta|budget_buffer|turn_budget|hidden_budget)\b[^;\n,|]*|\bETA\s*:[^;\n,|]*)"
)
_ETA_KEY_RE = re.compile(
    r"(?:^|_)(?:eta|buffer|budget_ledger|turns_remaining|chronology_gate)(?:$|_)|(?:eta_build|eta_debug|eta_ticks|buffer_ticks|budget_buffer|turn_budget|hidden_budget)",
    re.IGNORECASE,
)

_OWNER_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    MODULE_M1: ("input", "spec", "overview", "concept", "glossary", "certainty", "requirement", "@rcg/input_analysis"),
    MODULE_M2: ("coordinate", "triage", "liaison", "work_order", "dispatch", "escalat", "plan", "@rcg/operations"),
    MODULE_M3: ("build", "code", "implement", "patch", "function", "class", "module", "fix", "@rcg/code"),
    MODULE_M4: ("test", "lab", "verify", "assert", "rung0", "counterexample", "check", "fail", "@rcg/lab"),
    MODULE_M5: ("deliver", "final", "summary", "output", "report", "package", "release", "@rcg/delivery"),
    MODULE_MINDSEYE: ("mindseye", "global", "propose", "adjudicate", "custodian", "telemetry", "@rcg/self"),
}


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def normalize_module_id(module_id: str) -> str:
    """Normalize a module alias into its canonical module identifier."""
    key = str(module_id or "").strip().lower()
    if key in _MODULE_ALIASES:
        return _MODULE_ALIASES[key]
    raise ValueError(f"Unknown module identifier: {module_id!r}")


def strip_eta_from_text(text: str) -> Tuple[str, int]:
    """Strip ETA and hidden-budget lines or phrases from text, returning (cleaned, removed_count)."""
    if not text:
        return "", 0
    removed = 0
    kept_lines: List[str] = []
    for line in str(text).splitlines():
        if _ETA_TEXT_MARKER_RE.search(line):
            if ";" in line or "|" in line:
                sep = ";" if ";" in line else "|"
                parts = [p.strip() for p in line.split(sep)]
                clean_parts: List[str] = []
                for part in parts:
                    if _ETA_TEXT_MARKER_RE.search(part):
                        removed += 1
                    elif part:
                        clean_parts.append(part)
                if clean_parts:
                    kept_lines.append(f" {sep} ".join(clean_parts))
            else:
                removed += 1
            continue
        cleaned_line, n_sub = _ETA_PHRASE_RE.subn("", line)
        if n_sub:
            removed += n_sub
            cleaned_line = re.sub(r"\s{2,}", " ", cleaned_line).strip(" ,;|")
        kept_lines.append(cleaned_line)
    cleaned_text = "\n".join(ln for ln in kept_lines if ln.strip() or len(kept_lines) == 1).strip()
    return cleaned_text, removed


def _strip_eta_value(value: Any) -> Tuple[Any, int]:
    if isinstance(value, str):
        return strip_eta_from_text(value)
    if isinstance(value, dict):
        return strip_eta_from_payload(value)
    if isinstance(value, list):
        out_list: List[Any] = []
        removed = 0
        for item in value:
            clean_item, n_rem = _strip_eta_value(item)
            removed += n_rem
            out_list.append(clean_item)
        return out_list, removed
    if isinstance(value, tuple):
        out_items, removed = _strip_eta_value(list(value))
        return tuple(out_items), removed
    return value, 0


def strip_eta_from_payload(payload: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
    """Recursively drop ETA/budget keys and strip ETA strings inside nested payload values."""
    if not isinstance(payload, dict):
        return {}, 0
    cleaned: Dict[str, Any] = {}
    removed = 0
    for key, val in payload.items():
        if _ETA_KEY_RE.search(str(key)):
            removed += 1
            continue
        clean_val, n_rem = _strip_eta_value(val)
        removed += n_rem
        cleaned[key] = clean_val
    return cleaned, removed


@dataclass
class Message:
    """Single routed inter-module message on the MindLogisticsBus."""

    msg_id: str
    sender: str
    receiver: str
    kind: str
    rcg_links: List[str]
    payload: Dict[str, Any]
    tick: int
    urgency_llm: float
    owner_score: float
    urgency_fused: float
    threshold_tau: float
    routed_via: str
    eta_stripped: bool
    plain_summary: str
    liaison: Optional[str] = None
    eta_items_removed: int = 0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CompositeMessage:
    """Aggregated turn bundle combining requests, responses, and shared fund state."""

    sender: str
    tick: int
    requests: List[Dict[str, Any]]
    responses: List[Dict[str, Any]]
    fund: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MindsEyeProposal:
    """Proposal submitted to MindsEye for global RCG state updates or clearance."""

    proposal_id: str
    proposer: str
    target_aor: str
    target_node_id: str
    action: str
    payload: Dict[str, Any]
    evidence_links: List[str]
    status: str = "pending"
    adjudicator_note: str = ""
    tick: int = 0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MindLogisticsBus:
    """Deterministic inter-module routing bus with urgency gating and M3 ETA firewall."""

    def __init__(
        self,
        contacts: Optional[Dict[str, Sequence[str]]] = None,
        base_tau: float = 0.45,
        learned_tau_delta: float = 0.0,
        owner_scorer: Optional[Callable[[str, str, Sequence[str]], float]] = None,
        min_chronology_runs: int = 8,
    ) -> None:
        self.base_tau = float(base_tau)
        self.learned_tau_delta = float(learned_tau_delta)
        self.owner_scorer = owner_scorer
        self.routing_gate = rcg_ee.ChronologyInertGate(
            name="logistics_urgency_tau",
            min_runs=max(1, int(min_chronology_runs)),
        )
        self.contacts: Dict[str, Tuple[str, ...]] = {}
        raw_contacts = contacts if contacts is not None else DEFAULT_CONTACTS
        for mod, peers in raw_contacts.items():
            c_mod = normalize_module_id(mod)
            norm_peers: List[str] = [normalize_module_id(p) for p in peers]
            if MODULE_M2 not in norm_peers:
                norm_peers.append(MODULE_M2)
            self.contacts[c_mod] = tuple(dict.fromkeys(norm_peers))

        self.messages: List[Message] = []
        self.inboxes: Dict[str, List[Message]] = {}
        self.proposals: List[MindsEyeProposal] = []
        self._proposal_index: Dict[str, MindsEyeProposal] = {}
        self._tick = 0

    def get_contacts(self, sender: str) -> List[str]:
        """Return reachable contacts for *sender*, always guaranteeing Coordinator (M2)."""
        c_sender = normalize_module_id(sender)
        peers = list(self.contacts.get(c_sender, DEFAULT_CONTACTS.get(c_sender, (MODULE_M2,))))
        if MODULE_M2 not in peers:
            peers.append(MODULE_M2)
        return list(dict.fromkeys(peers))

    def current_tau(self) -> float:
        """Compute active urgency routing threshold gated by ChronologyInertGate."""
        return float(self.routing_gate.apply(self.base_tau, self.learned_tau_delta))

    def compute_owner_score(
        self,
        candidate: str,
        section_text: str,
        rcg_links: Sequence[str] = (),
    ) -> float:
        """Score candidate ownership in [0.0, 1.0] via custom scorer or deterministic heuristics."""
        cand = normalize_module_id(candidate)
        if self.owner_scorer is not None:
            return _clamp01(float(self.owner_scorer(cand, section_text, rcg_links)))
        haystack = f"{section_text or ''} {' '.join(str(x) for x in rcg_links)}".lower()
        keywords = _OWNER_KEYWORDS.get(cand, ())
        hits = sum(1 for kw in keywords if kw in haystack)
        kw_score = min(1.0, hits / max(1, min(4, len(keywords)))) if keywords else 0.25
        link_bonus = 0.2 if rcg_links else 0.0
        return round(_clamp01(0.2 + 0.6 * kw_score + link_bonus), 4)

    def route_and_send(
        self,
        sender: str,
        candidate_receiver: str,
        *,
        payload: Dict[str, Any],
        plain_summary: str,
        rcg_links: Sequence[str] = (),
        urgency_llm: float = 0.8,
        owner_score: Optional[float] = None,
        section_text: str = "",
        kind: str = "service",
        liaison: Optional[str] = None,
        force_direct: bool = False,
    ) -> Message:
        """Route a message via M2 liaison, direct contact, or M2 fallback with M3 ETA stripping."""
        sender_norm = normalize_module_id(sender)
        cand_norm = normalize_module_id(candidate_receiver)
        owner_s = (
            _clamp01(float(owner_score))
            if owner_score is not None
            else self.compute_owner_score(cand_norm, section_text or plain_summary, rcg_links)
        )
        u_llm = _clamp01(urgency_llm)
        u_fused = round(0.75 * u_llm + 0.25 * owner_s, 4)
        tau = round(self.current_tau(), 4)

        out_payload = copy.deepcopy(dict(payload or {}))
        if sender_norm == MODULE_M2 and liaison:
            receiver = cand_norm
            routed_via = f"m2_liaison:{liaison}"
        elif cand_norm in self.get_contacts(sender_norm) and (u_fused >= tau or force_direct):
            receiver = cand_norm
            routed_via = "direct_contact"
        else:
            receiver = MODULE_M2
            routed_via = "fallback_m2"
            out_payload["original_candidate"] = cand_norm

        eta_stripped = False
        eta_removed = 0
        out_summary = str(plain_summary or "")
        if receiver == MODULE_M3:
            out_payload, p_rem = strip_eta_from_payload(out_payload)
            out_summary, s_rem = strip_eta_from_text(out_summary)
            eta_stripped = True
            eta_removed = p_rem + s_rem

        self._tick += 1
        msg = Message(
            msg_id=f"msg_{self._tick:04d}_{sender_norm}_to_{receiver}",
            sender=sender_norm,
            receiver=receiver,
            kind=str(kind),
            rcg_links=[str(x) for x in rcg_links],
            payload=out_payload,
            tick=self._tick,
            urgency_llm=round(u_llm, 4),
            owner_score=round(owner_s, 4),
            urgency_fused=u_fused,
            threshold_tau=tau,
            routed_via=routed_via,
            eta_stripped=eta_stripped,
            plain_summary=out_summary,
            liaison=liaison,
            eta_items_removed=eta_removed,
        )
        self.messages.append(msg)
        self.inboxes.setdefault(receiver, []).append(msg)
        return msg

    def send(
        self,
        msg_or_sender: Any = None,
        candidate_receiver: Optional[str] = None,
        *,
        sender: Optional[str] = None,
        receiver: Optional[str] = None,
        msg_type: Optional[str] = None,
        kind: str = "service",
        payload: Optional[Dict[str, Any]] = None,
        plain_summary: str = "",
        rcg_links: Sequence[str] = (),
        urgency_llm: float = 0.85,
        owner_score: Optional[float] = None,
        section_text: str = "",
        liaison: Optional[str] = None,
        force_direct: bool = False,
    ) -> Message:
        """Duck-type compatible `send`/`route_message` wrapper forwarding through `route_and_send`."""
        if isinstance(msg_or_sender, dict):
            msg_dict = dict(msg_or_sender)
            src = str(msg_dict.get("sender") or sender or MODULE_M4)
            dst = str(msg_dict.get("receiver") or receiver or candidate_receiver or MODULE_M2)
            m_kind = str(msg_dict.get("msg_type") or msg_dict.get("kind") or msg_type or kind)
            nid = str(msg_dict.get("node_id") or "")
            sym = str(msg_dict.get("symbol_name") or "")
            ev = str(msg_dict.get("evidence") or "")
            links = list(rcg_links) or ([f"@rcg/{nid}"] if nid else [])
            summary = plain_summary or f"{m_kind} for {sym or nid}: {ev[:160]}".strip(": ")
            return self.route_and_send(
                src,
                dst,
                payload=msg_dict,
                plain_summary=summary,
                rcg_links=links,
                urgency_llm=urgency_llm,
                owner_score=owner_score,
                section_text=section_text or ev,
                kind=m_kind,
                liaison=liaison,
                force_direct=force_direct,
            )

        src = str(sender or msg_or_sender or MODULE_M4)
        dst = str(receiver or candidate_receiver or MODULE_M2)
        m_kind = str(msg_type or kind)
        p_dict = dict(payload or {})
        nid = str(p_dict.get("node_id") or "")
        sym = str(p_dict.get("symbol_name") or "")
        ev = str(p_dict.get("evidence") or "")
        links = list(rcg_links) or ([f"@rcg/{nid}"] if nid else [])
        summary = plain_summary or f"{m_kind} for {sym or nid}: {ev[:160]}".strip(": ")
        return self.route_and_send(
            src,
            dst,
            payload=p_dict,
            plain_summary=summary,
            rcg_links=links,
            urgency_llm=urgency_llm,
            owner_score=owner_score,
            section_text=section_text or ev,
            kind=m_kind,
            liaison=liaison,
            force_direct=force_direct,
        )

    def route_message(self, *args: Any, **kwargs: Any) -> Message:
        """Alias for `send(...)` preserving `route_and_send` invariants."""
        return self.send(*args, **kwargs)

    def drain_inbox(self, receiver: str) -> List[Message]:
        """Pop and return all queued messages for *receiver*."""
        rec_norm = normalize_module_id(receiver)
        items = list(self.inboxes.get(rec_norm, []))
        self.inboxes[rec_norm] = []
        return items

    def peek_inbox(self, receiver: str) -> List[Message]:
        """Return a shallow copy of queued messages for *receiver* without removing them."""
        rec_norm = normalize_module_id(receiver)
        return list(self.inboxes.get(rec_norm, []))

    def propose_global(
        self,
        proposer: Any,
        target_aor: Optional[str] = None,
        target_node_id: Optional[str] = None,
        action: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
        *,
        evidence_links: Sequence[str] = (),
        auto_adjudicate: bool = False,
        adjudicator: Optional[Callable[[MindsEyeProposal], Tuple[bool, str]]] = None,
    ) -> MindsEyeProposal:
        """Submit a global RCG state proposal to MindsEye with asymmetric clearance guard."""
        if isinstance(proposer, dict) and target_aor is None:
            raw_prop = dict(proposer)
            proposer_val = str(raw_prop.get("source_module") or raw_prop.get("proposer") or MODULE_M4)
            target_aor_val = str(raw_prop.get("target_aor") or "rcg_global")
            target_nid_val = str(raw_prop.get("node_id") or raw_prop.get("target_node_id") or "")
            action_val = str(
                raw_prop.get("action")
                or ("verify_and_clear" if bool(raw_prop.get("verified")) else "record_lab_verdict")
            )
            payload_val = raw_prop
            ev_list = [str(x) for x in evidence_links] or ([f"@rcg/{target_nid_val}"] if target_nid_val else [])
        else:
            proposer_val = str(proposer)
            target_aor_val = str(target_aor or "rcg_global")
            target_nid_val = str(target_node_id or "")
            action_val = str(action or "record_lab_verdict")
            payload_val = dict(payload or {})
            ev_list = [str(x) for x in evidence_links]

        proposer_norm = normalize_module_id(proposer_val)
        self._tick += 1
        pid = f"prop_{self._tick:04d}_{proposer_norm}"
        status = "pending"
        note = ""

        if action_val == "verify_and_clear" and proposer_norm not in (MODULE_M4, MODULE_MINDSEYE):
            status = "rejected"
            note = (
                f"Asymmetric clearance rejected: action 'verify_and_clear' requires "
                f"{MODULE_M4} or {MODULE_MINDSEYE}, not {proposer_norm}."
            )
        elif auto_adjudicate:
            tmp = MindsEyeProposal(
                proposal_id=pid,
                proposer=proposer_norm,
                target_aor=target_aor_val,
                target_node_id=target_nid_val,
                action=action_val,
                payload=copy.deepcopy(payload_val),
                evidence_links=ev_list,
                tick=self._tick,
            )
            if adjudicator is not None:
                approved, note = adjudicator(tmp)
            else:
                approved, note = True, "Auto-approved by Shared Memory Custodian."
            status = "approved" if approved else "rejected"

        proposal = MindsEyeProposal(
            proposal_id=pid,
            proposer=proposer_norm,
            target_aor=target_aor_val,
            target_node_id=target_nid_val,
            action=action_val,
            payload=copy.deepcopy(payload_val),
            evidence_links=ev_list,
            status=status,
            adjudicator_note=note,
            tick=self._tick,
        )
        self.proposals.append(proposal)
        self._proposal_index[pid] = proposal

        msg = Message(
            msg_id=f"msg_{self._tick:04d}_{proposer_norm}_to_{MODULE_MINDSEYE}",
            sender=proposer_norm,
            receiver=MODULE_MINDSEYE,
            kind="mindseye_proposal",
            rcg_links=ev_list,
            payload={
                "proposal_id": pid,
                "target_aor": proposal.target_aor,
                "target_node_id": proposal.target_node_id,
                "action": proposal.action,
                "status": proposal.status,
                "adjudicator_note": proposal.adjudicator_note,
            },
            tick=self._tick,
            urgency_llm=0.9,
            owner_score=1.0,
            urgency_fused=0.925,
            threshold_tau=round(self.current_tau(), 4),
            routed_via="mindseye_proposal",
            eta_stripped=False,
            plain_summary=(
                f"Global proposal {pid} ({proposal.action}) on {proposal.target_node_id} "
                f"status={proposal.status}"
            ),
        )
        self.messages.append(msg)
        self.inboxes.setdefault(MODULE_MINDSEYE, []).append(msg)
        return proposal

    def adjudicate_proposal(
        self,
        proposal_id: str,
        *,
        approved: bool,
        note: str = "",
    ) -> MindsEyeProposal:
        """Approve or reject an existing MindsEye proposal while preserving clearance rules."""
        if proposal_id not in self._proposal_index:
            raise KeyError(f"Unknown MindsEye proposal: {proposal_id!r}")
        prop = self._proposal_index[proposal_id]
        if approved and prop.action == "verify_and_clear" and prop.proposer not in (MODULE_M4, MODULE_MINDSEYE):
            prop.status = "rejected"
            prop.adjudicator_note = (
                note or f"Clearance denied: {prop.proposer} cannot verify_and_clear."
            )
            return prop
        prop.status = "approved" if approved else "rejected"
        if note:
            prop.adjudicator_note = str(note)
        return prop

    @staticmethod
    def _explain_route(msg: Message) -> str:
        if msg.routed_via.startswith("m2_liaison:"):
            return f"Coordinator dispatched work order through {msg.liaison}."
        if msg.routed_via == "direct_contact":
            return (
                f"Direct contact allowed (fused urgency {msg.urgency_fused:.2f} "
                f">= threshold {msg.threshold_tau:.2f})."
            )
        if msg.routed_via == "fallback_m2":
            orig = msg.payload.get("original_candidate", "requested receiver")
            return (
                f"Redirected to Coordinator (M2) instead of {orig} "
                f"(fused urgency {msg.urgency_fused:.2f} < {msg.threshold_tau:.2f} or not in contacts)."
            )
        if msg.routed_via == "mindseye_proposal":
            return "Submitted directly to Shared Memory Custodian (MindsEye) for adjudication."
        return f"Routed via {msg.routed_via}."

    def export_messages(self) -> Dict[str, Any]:
        """Return structured JSON-serializable log of all routed messages and proposals."""
        return {
            "total_messages": len(self.messages),
            "total_proposals": len(self.proposals),
            "current_tau": round(self.current_tau(), 4),
            "messages": [m.to_dict() for m in self.messages],
            "proposals": [p.to_dict() for p in self.proposals],
        }

    def render_plain_transcript(self) -> str:
        """Render a plain-English Markdown transcript of all messages and proposals."""
        lines: List[str] = [
            "# Inter-Module Communication Transcript",
            "",
            f"- Total messages: {len(self.messages)}",
            f"- Total Shared Memory Custodian proposals: {len(self.proposals)}",
            f"- Active urgency threshold (tau): {self.current_tau():.4f}",
            "",
            "## Messages",
            "",
        ]
        if not self.messages:
            lines.append("*(No messages recorded.)*")
            lines.append("")
        for m in self.messages:
            s_label = PLAIN_MODULE_NAMES.get(m.sender, m.sender)
            r_label = PLAIN_MODULE_NAMES.get(m.receiver, m.receiver)
            ptrs = ", ".join(m.rcg_links) if m.rcg_links else "(none)"
            lines.append(f"### Tick {m.tick}: {s_label} -> {r_label}")
            lines.append(f"- **Message ID**: `{m.msg_id}` (`{m.kind}`)")
            lines.append(f"- **Why chosen**: {self._explain_route(m)}")
            lines.append(f"- **Knowledge pointers**: {ptrs}")
            if m.receiver == MODULE_M3:
                lines.append(
                    f"- **ETA protection check**: verified ETA-free for Builder "
                    f"(filter_active={m.eta_stripped}, items_removed={m.eta_items_removed})"
                )
            lines.append(f"- **Plain summary**: {m.plain_summary}")
            lines.append("")

        lines.extend(["## Shared Memory Custodian (MindsEye) Proposals", ""])
        if not self.proposals:
            lines.append("*(No custodian proposals recorded.)*")
            lines.append("")
        for p in self.proposals:
            p_label = PLAIN_MODULE_NAMES.get(p.proposer, p.proposer)
            ev = ", ".join(p.evidence_links) if p.evidence_links else "(none)"
            lines.append(f"### {p.proposal_id} ({p.status.upper()})")
            lines.append(f"- **Proposer**: {p_label}")
            lines.append(f"- **Target**: `{p.target_aor}` / `{p.target_node_id}` (`{p.action}`)")
            lines.append(f"- **Evidence pointers**: {ev}")
            lines.append(f"- **Adjudicator note**: {p.adjudicator_note or '(pending review)'}")
            lines.append("")

        return "\n".join(lines)

    def write_transcript(self, md_path: Path | str) -> Path:
        """Write plain-English Markdown transcript directly to *md_path*."""
        out_file = Path(md_path)
        os.makedirs(out_file.parent, exist_ok=True)
        out_file.write_text(self.render_plain_transcript(), encoding="utf-8")
        return out_file

    def export_transcript(
        self,
        out_dir: Path | str,
        *,
        json_name: str = "stage_messages.json",
        md_name: str = "stage_messages_transcript.md",
    ) -> Tuple[Path, Path]:
        """Write structured JSON and plain-English Markdown transcripts to *out_dir*."""
        out_path = Path(out_dir)
        os.makedirs(out_path, exist_ok=True)
        json_path = out_path / json_name
        md_path = out_path / md_name

        payload = self.export_messages()
        json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        md_path.write_text(self.render_plain_transcript(), encoding="utf-8")
        return json_path, md_path
