"""Teacher Escalation Hook & Distinguishing Witness Synthesis for Proto-GraphModel v0.1.

Provides a clean, pluggable handoff channel when local 14B + mechanical solvers cannot
disambiguate competing candidate programs or synthesize domain examples on their own:
  - `find_distinguishing_witness`: finds the smallest concrete input separating two
    surviving candidate implementations.
  - `FileQueueHumanBackend`: non-blocking JSON + plain-English prompt queue for `@dee`.
  - `FlagshipCallbackBackend`: pluggable callback / HTTP hook for flagship models like
    Hydrogen, automatically validating synthesized examples through the Input Quality Gate.
  - `OracleTestTeacherBackend`: deterministic backend for minimal-query benchmark simulation.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_RESEARCH_DIR = _THIS_DIR.parent
if str(_RESEARCH_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_RESEARCH_DIR.parent))
if str(_RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(_RESEARCH_DIR))

try:
    from Research.functional_v1.abundant_verifier import (
        OnDemandRNGGenerator,
        _call_local_with_timeout,
        canon_input_key,
        decode_value,
        encode_value,
        values_equal,
    )
except ImportError:
    from functional_v1.abundant_verifier import (  # type: ignore[no-redef]
        OnDemandRNGGenerator,
        _call_local_with_timeout,
        canon_input_key,
        decode_value,
        encode_value,
        values_equal,
    )

try:
    from Research.proto_graph_model.dual_mode_lab import (
        _compile_candidate_namespace,
        audit_generated_pool,
    )
except ImportError:
    from dual_mode_lab import (  # type: ignore[no-redef]
        _compile_candidate_namespace,
        audit_generated_pool,
    )


@dataclass
class EscalationRequest:
    """Structured escalation request sent to a human (`@dee`) or flagship teacher (`Hydrogen`)."""

    request_id: str
    node_id: str
    kind: str  # "distinguishing_witness" | "example_synthesis" | "contract_clarification"
    signature: str
    prompt_summary: str
    witness_input: Optional[Dict[str, Any]] = None
    candidate_outputs: Dict[str, Any] = field(default_factory=dict)
    existing_rung0_examples: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "node_id": self.node_id,
            "kind": self.kind,
            "signature": self.signature,
            "prompt_summary": self.prompt_summary,
            "witness_input": self.witness_input,
            "candidate_outputs": dict(self.candidate_outputs),
            "existing_rung0_examples": list(self.existing_rung0_examples),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "EscalationRequest":
        return cls(
            request_id=str(raw["request_id"]),
            node_id=str(raw["node_id"]),
            kind=str(raw["kind"]),
            signature=str(raw.get("signature", "")),
            prompt_summary=str(raw.get("prompt_summary", "")),
            witness_input=raw.get("witness_input"),
            candidate_outputs=dict(raw.get("candidate_outputs") or {}),
            existing_rung0_examples=list(raw.get("existing_rung0_examples") or []),
            metadata=dict(raw.get("metadata") or {}),
        )


@dataclass
class EscalationResponse:
    """Structured teacher response resolving a witness query or returning validated examples."""

    request_id: str
    resolved: bool
    selected_output: Any = None
    synthesized_examples: List[Dict[str, Any]] = field(default_factory=list)
    notes: str = ""
    source: str = "deferred"  # "human_dee" | "flagship_hydrogen" | "oracle_mock" | "deferred"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "resolved": self.resolved,
            "selected_output": self.selected_output,
            "synthesized_examples": list(self.synthesized_examples),
            "notes": self.notes,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "EscalationResponse":
        return cls(
            request_id=str(raw["request_id"]),
            resolved=bool(raw.get("resolved", False)),
            selected_output=raw.get("selected_output"),
            synthesized_examples=list(raw.get("synthesized_examples") or []),
            notes=str(raw.get("notes", "")),
            source=str(raw.get("source", "deferred")),
        )


@dataclass
class DistinguishingWitness:
    """Smallest concrete input separating two candidate implementations."""

    found: bool
    witness_input: Optional[Dict[str, Any]] = None
    output_a: Any = None
    output_b: Any = None
    error_a: str = ""
    error_b: str = ""
    candidates_tested: int = 0
    complexity_score: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "found": self.found,
            "witness_input": self.witness_input,
            "output_a": self.output_a,
            "output_b": self.output_b,
            "error_a": self.error_a,
            "error_b": self.error_b,
            "candidates_tested": self.candidates_tested,
            "complexity_score": self.complexity_score,
        }


def _input_complexity_score(enc_inp: Dict[str, Any]) -> int:
    """Prefer tiny, readable distinguishing inputs over huge nested structures."""
    text = json.dumps(enc_inp, sort_keys=True, default=str)
    return len(text)


def generate_witness_candidates(
    seed_io: Sequence[Dict[str, Any]],
    *,
    signature: str = "",
    count: int = 120,
    rng_seed: int = 20269,
    exclude_inputs: Sequence[Dict[str, Any]] = (),
) -> List[Dict[str, Any]]:
    """Generate clean domain-faithful witness candidate inputs from existing Rung 0 seeds."""
    rng_gen = OnDemandRNGGenerator(seed=rng_seed)
    return rng_gen.generate_on_demand_inputs(
        seed_io=list(seed_io),
        exclude_inputs=list(exclude_inputs),
        target_count=int(count),
        signature=signature,
    )


def find_distinguishing_witness(
    cand_a_code: str,
    cand_b_code: str,
    fn_name: str,
    input_candidates: Sequence[Dict[str, Any]],
    *,
    helper_env: str = "",
    case_timeout_s: float = 0.35,
    exclude_inputs: Sequence[Dict[str, Any]] = (),
) -> DistinguishingWitness:
    """Return the smallest concrete input where cand_a and cand_b disagree (or differ in crash status)."""
    fn_a, _ns_a, err_a = _compile_candidate_namespace(cand_a_code, fn_name, one_hop_context=helper_env)
    fn_b, _ns_b, err_b = _compile_candidate_namespace(cand_b_code, fn_name, one_hop_context=helper_env)
    if fn_a is None or fn_b is None:
        return DistinguishingWitness(
            found=False,
            error_a=err_a,
            error_b=err_b,
            candidates_tested=0,
        )

    excluded = {
        canon_input_key(dict(x.get("inputs") if isinstance(x, dict) and "inputs" in x else x))
        for x in exclude_inputs
    }
    best: Optional[DistinguishingWitness] = None
    tested = 0

    for item in input_candidates:
        raw_inp = dict(item.get("inputs") if isinstance(item, dict) and "inputs" in item else item)
        key = canon_input_key(raw_inp)
        if key in excluded:
            continue
        tested += 1
        dec_inp = {k: decode_value(v) for k, v in raw_inp.items()}

        ok_a, out_a, e_a = _call_local_with_timeout(fn_a, copy.deepcopy(dec_inp), timeout_s=case_timeout_s)
        ok_b, out_b, e_b = _call_local_with_timeout(fn_b, copy.deepcopy(dec_inp), timeout_s=case_timeout_s)

        disagrees = False
        if ok_a != ok_b:
            disagrees = True
        elif ok_a and ok_b and not values_equal(out_a, out_b):
            disagrees = True

        if disagrees:
            score = _input_complexity_score(raw_inp)
            witness = DistinguishingWitness(
                found=True,
                witness_input=raw_inp,
                output_a=encode_value(out_a) if ok_a else None,
                output_b=encode_value(out_b) if ok_b else None,
                error_a="" if ok_a else e_a,
                error_b="" if ok_b else e_b,
                candidates_tested=tested,
                complexity_score=score,
            )
            if best is None or witness.complexity_score < best.complexity_score:
                best = witness

    if best is not None:
        best.candidates_tested = tested
        return best
    return DistinguishingWitness(found=False, candidates_tested=tested)


class BaseTeacherBackend:
    """Abstract interface for human, flagship-model, or oracle escalation backends."""

    def handle(self, request: EscalationRequest) -> EscalationResponse:
        raise NotImplementedError


class FileQueueHumanBackend(BaseTeacherBackend):
    """Non-blocking file queue writing structured JSON + readable Markdown prompts for `@dee`."""

    def __init__(self, queue_dir: str | Path) -> None:
        self.queue_dir = Path(queue_dir)
        self.queue_dir.mkdir(parents=True, exist_ok=True)

    def _req_json_path(self, request_id: str) -> Path:
        return self.queue_dir / f"{request_id}.request.json"

    def _req_md_path(self, request_id: str) -> Path:
        return self.queue_dir / f"{request_id}.prompt.md"

    def _resp_json_path(self, request_id: str) -> Path:
        return self.queue_dir / f"{request_id}.response.json"

    def _atomic_write_text(self, path: Path, content: str) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)

    def handle(self, request: EscalationRequest) -> EscalationResponse:
        resp_path = self._resp_json_path(request.request_id)
        if resp_path.exists():
            raw = json.loads(resp_path.read_text(encoding="utf-8"))
            resp = EscalationResponse.from_dict(raw)
            if not resp.source or resp.source == "deferred":
                resp.source = "human_dee"
            return resp

        # Persist request atomically for human inspection
        self._atomic_write_text(
            self._req_json_path(request.request_id),
            json.dumps(request.to_dict(), indent=2, sort_keys=True),
        )
        md_lines = [
            f"# Escalation Request: `{request.request_id}`",
            "",
            f"- **Node:** `{request.node_id}`",
            f"- **Kind:** `{request.kind}`",
            f"- **Signature:** `{request.signature}`",
            "",
            "## Question",
            request.prompt_summary,
            "",
        ]
        if request.witness_input is not None:
            md_lines.extend(
                [
                    "## Distinguishing Input",
                    "```json",
                    json.dumps(request.witness_input, indent=2, sort_keys=True),
                    "```",
                    "",
                    "## Candidate Outputs",
                    "```json",
                    json.dumps(request.candidate_outputs, indent=2, sort_keys=True),
                    "```",
                ]
            )
        self._atomic_write_text(self._req_md_path(request.request_id), "\n".join(md_lines) + "\n")
        return EscalationResponse(
            request_id=request.request_id,
            resolved=False,
            notes=f"Queued for human review at {self._req_md_path(request.request_id)}",
            source="deferred",
        )

    def write_human_response(self, request_id: str, response: EscalationResponse) -> Path:
        """Persist a human answer cleanly so the next poll/handle call picks it up."""
        payload = response.to_dict()
        payload["request_id"] = request_id
        payload["source"] = "human_dee"
        path = self._resp_json_path(request_id)
        self._atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True))
        return path


class FlagshipCallbackBackend(BaseTeacherBackend):
    """Pluggable bridge for flagship models (e.g., Hydrogen) with automated Input Quality Gate validation."""

    def __init__(
        self,
        *,
        callback_fn: Optional[Callable[[EscalationRequest], EscalationResponse | Dict[str, Any]]] = None,
        http_url: str = "",
        api_token: str = "",
        timeout_s: float = 30.0,
        quality_gate_check: bool = True,
        heldout_io: Sequence[Dict[str, Any]] = (),
    ) -> None:
        self.callback_fn = callback_fn
        self.http_url = http_url
        self.api_token = api_token
        self.timeout_s = float(timeout_s)
        self.quality_gate_check = bool(quality_gate_check)
        self.heldout_io = list(heldout_io)
        self.last_quality_report: Optional[Dict[str, Any]] = None

    def handle(self, request: EscalationRequest) -> EscalationResponse:
        raw_resp: Any
        if self.callback_fn is not None:
            raw_resp = self.callback_fn(request)
        elif self.http_url:
            headers = {"Content-Type": "application/json"}
            if self.api_token:
                headers["Authorization"] = f"Bearer {self.api_token}"
            req = urllib.request.Request(
                self.http_url,
                data=json.dumps(request.to_dict()).encode("utf-8"),
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8"))
        else:
            return EscalationResponse(
                request_id=request.request_id,
                resolved=False,
                notes="No callback_fn or http_url configured for FlagshipCallbackBackend",
                source="deferred",
            )

        parsed = (
            raw_resp
            if isinstance(raw_resp, EscalationResponse)
            else EscalationResponse.from_dict(dict(raw_resp))
        )
        if not parsed.source or parsed.source == "deferred":
            parsed.source = "flagship_hydrogen"

        # Automatically gate any synthesized examples before promotion!
        if self.quality_gate_check and parsed.synthesized_examples and request.existing_rung0_examples:
            q_rep = audit_generated_pool(
                parsed.synthesized_examples,
                train_seeds=request.existing_rung0_examples,
                heldout_io=self.heldout_io,
                signature=request.signature,
            )
            self.last_quality_report = q_rep.to_dict()
            if not q_rep.passed:
                return EscalationResponse(
                    request_id=request.request_id,
                    resolved=False,
                    selected_output=None,
                    synthesized_examples=[],
                    notes=f"QualityGateRejected: {'; '.join(q_rep.alerts)}",
                    source="flagship_hydrogen",
                )
        return parsed


class OracleTestTeacherBackend(BaseTeacherBackend):
    """Deterministic reference-backed teacher for automated tests & minimal-query simulation."""

    def __init__(self, reference_fn: Callable[..., Any], *, case_timeout_s: float = 0.5) -> None:
        self.reference_fn = reference_fn
        self.case_timeout_s = float(case_timeout_s)
        self.queries_used: int = 0

    def handle(self, request: EscalationRequest) -> EscalationResponse:
        if request.kind != "distinguishing_witness" or not isinstance(request.witness_input, dict):
            return EscalationResponse(
                request_id=request.request_id,
                resolved=False,
                notes="OracleTestTeacherBackend only resolves distinguishing_witness requests",
                source="oracle_mock",
            )
        self.queries_used += 1
        dec_inp = {k: decode_value(v) for k, v in request.witness_input.items()}
        ok, out, err = _call_local_with_timeout(
            self.reference_fn, copy.deepcopy(dec_inp), timeout_s=self.case_timeout_s
        )
        if not ok:
            return EscalationResponse(
                request_id=request.request_id,
                resolved=True,
                selected_output={"__exception__": err},
                notes=f"Reference raised: {err}",
                source="oracle_mock",
            )
        enc_out = encode_value(out)
        return EscalationResponse(
            request_id=request.request_id,
            resolved=True,
            selected_output=enc_out,
            synthesized_examples=[
                {
                    "inputs": dict(request.witness_input),
                    "output": enc_out,
                    "origin": "teacher_witness",
                }
            ],
            notes="Resolved via OracleTestTeacherBackend",
            source="oracle_mock",
        )


def _make_request_id(node_id: str, kind: str, payload: Any) -> str:
    raw = json.dumps({"node_id": node_id, "kind": kind, "payload": payload}, sort_keys=True, default=str)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    safe_node = "".join(c if c.isalnum() or c in "-_" else "_" for c in node_id)[:32]
    return f"esc_{safe_node}_{kind[:8]}_{digest}"


class TeacherEscalationHook:
    """Coordinator wrapping any teacher backend with distinguishing-witness disambiguation & logging."""

    def __init__(self, backend: BaseTeacherBackend) -> None:
        self.backend = backend
        self.queries_sent: int = 0
        self.queries_resolved: int = 0
        self.history: List[Dict[str, Any]] = []

    def disambiguate_candidates(
        self,
        *,
        node_id: str,
        signature: str,
        fn_name: str,
        cand_a_code: str,
        cand_b_code: str,
        rung0_examples: Sequence[Dict[str, Any]],
        input_candidates: Optional[Sequence[Dict[str, Any]]] = None,
        helper_env: str = "",
        exclude_inputs: Sequence[Dict[str, Any]] = (),
        case_timeout_s: float = 0.35,
    ) -> Tuple[DistinguishingWitness, Optional[EscalationRequest], Optional[EscalationResponse], Optional[str]]:
        """Find a distinguishing witness, query the backend, and return the winning candidate label ('cand_a'|'cand_b'|None)."""
        candidates = (
            list(input_candidates)
            if input_candidates is not None
            else generate_witness_candidates(
                rung0_examples,
                signature=signature,
                count=120,
                exclude_inputs=exclude_inputs,
            )
        )
        witness = find_distinguishing_witness(
            cand_a_code=cand_a_code,
            cand_b_code=cand_b_code,
            fn_name=fn_name,
            input_candidates=candidates,
            helper_env=helper_env,
            case_timeout_s=case_timeout_s,
            exclude_inputs=exclude_inputs,
        )
        if not witness.found or witness.witness_input is None:
            return witness, None, None, None

        cand_outputs = {
            "cand_a": witness.output_a if not witness.error_a else {"__exception__": witness.error_a},
            "cand_b": witness.output_b if not witness.error_b else {"__exception__": witness.error_b},
        }
        req_id = _make_request_id(node_id, "distinguishing_witness", witness.witness_input)
        req = EscalationRequest(
            request_id=req_id,
            node_id=node_id,
            kind="distinguishing_witness",
            signature=signature,
            prompt_summary=(
                f"Two candidate implementations of `{fn_name}` both pass all known Rung 0 examples, "
                f"but disagree on input {json.dumps(witness.witness_input, sort_keys=True)}. "
                f"Candidate A produces {json.dumps(cand_outputs['cand_a'], sort_keys=True)} while "
                f"Candidate B produces {json.dumps(cand_outputs['cand_b'], sort_keys=True)}. "
                "Which output is correct?"
            ),
            witness_input=witness.witness_input,
            candidate_outputs=cand_outputs,
            existing_rung0_examples=list(rung0_examples),
            metadata={"complexity_score": witness.complexity_score, "candidates_tested": witness.candidates_tested},
        )
        self.queries_sent += 1
        resp = self.backend.handle(req)
        winner: Optional[str] = None
        if resp.resolved:
            self.queries_resolved += 1
            sel_dec = decode_value(resp.selected_output)
            if not witness.error_a and values_equal(decode_value(witness.output_a), sel_dec):
                winner = "cand_a"
            elif not witness.error_b and values_equal(decode_value(witness.output_b), sel_dec):
                winner = "cand_b"
        self.history.append(
            {
                "ts": time.time(),
                "request": req.to_dict(),
                "response": resp.to_dict(),
                "winner": winner,
            }
        )
        return witness, req, resp, winner

    def request_example_synthesis(
        self,
        *,
        node_id: str,
        signature: str,
        prompt_summary: str,
        existing_rung0_examples: Sequence[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[EscalationRequest, EscalationResponse]:
        """Request domain examples from human or flagship teacher when local solvers lack coverage."""
        req_id = _make_request_id(node_id, "example_synthesis", prompt_summary)
        req = EscalationRequest(
            request_id=req_id,
            node_id=node_id,
            kind="example_synthesis",
            signature=signature,
            prompt_summary=prompt_summary,
            existing_rung0_examples=list(existing_rung0_examples),
            metadata=dict(metadata or {}),
        )
        self.queries_sent += 1
        resp = self.backend.handle(req)
        if resp.resolved:
            self.queries_resolved += 1
        self.history.append({"ts": time.time(), "request": req.to_dict(), "response": resp.to_dict()})
        return req, resp
