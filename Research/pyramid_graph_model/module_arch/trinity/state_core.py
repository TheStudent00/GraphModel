"""Mutable working-state Trinity core (`StateCore`) backed by `@rcg/ops/<module>/state`."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_MODULE_ARCH_DIR = _THIS_DIR.parent
_PKG_DIR = _MODULE_ARCH_DIR.parent
_RESEARCH_DIR = _PKG_DIR.parent
_REPO_ROOT = _RESEARCH_DIR.parent
_DEFAULT_DEPS = Path(
    os.environ.get("GRAPHMODEL_DEPS_DIR", "").strip()
    or str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs")
)
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_PKG_DIR), str(_DEFAULT_DEPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import rcg_epistemic_engine as rcg_ee  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - standalone fallback
    rcg_ee = None  # type: ignore[assignment]

try:
    from Research.pyramid_graph_model.protocol.reference_envelope import normalize_rcg_uri
except ImportError:  # pragma: no cover - local package root fallback
    from protocol.reference_envelope import normalize_rcg_uri  # type: ignore[import-not-found]

from ..core import LosslessCore
from ..pyramid import LosslessPyramidResult

_MONOTONIC_COUNTERS: Tuple[str, ...] = ("step_count", "retry_count", "gpu_calls_used")
_FALLBACK_FORBIDDEN_RE = re.compile(
    r"\b(parent|parents|child|children|sibling|siblings|ancestor|ancestors|"
    r"descendant|descendants|cousin|cousins|family|families|orphan|orphans|"
    r"dead|die|dies|died|kill|kills|killed)\b",
    re.IGNORECASE,
)


def _assert_lexical_purity(text: str, context_label: str) -> None:
    """Validate strict PlanPlan lexical purity using `rcg_epistemic_engine` or fallback."""
    if rcg_ee is not None:
        rcg_ee.assert_lexical_purity(text, context_label=context_label)
        return
    match = _FALLBACK_FORBIDDEN_RE.search(str(text or ""))
    if match:
        raise ValueError(
            f"Lexical purity violation in {context_label}: forbidden term {match.group(0)!r}"
        )


def _persist_bridge_node(bridge: Any, node_id: str, record: Dict[str, Any]) -> None:
    """Persist a node record into a duck-typed `TwoRCGBridge` or compatible stub."""
    if bridge is None:
        return
    payload = dict(record)
    for method_name in (
        "register_rcg_node",
        "register_ops_node",
        "register_node",
        "upsert_node",
        "put_node",
    ):
        method = getattr(bridge, method_name, None)
        if callable(method):
            try:
                method(node_id, payload)
            except TypeError:
                method(node_id=node_id, record=payload)
            return
    nodes_map = getattr(bridge, "nodes", None)
    if isinstance(nodes_map, dict):
        nodes_map[node_id] = payload
        return
    raise RuntimeError(
        f"Bound bridge {type(bridge).__name__} exposes no node registration method or nodes dict"
    )


def _bind_circuit_edge(
    circuit: Any,
    src_ref: str,
    dst_ref: str,
    relation_type: str,
    weight: float = 1.0,
) -> None:
    """Bind a typed edge in `ActiveRCGCircuit` or a compatible stub without duplicates."""
    if circuit is None:
        return
    register_edge = getattr(circuit, "register_edge", None)
    if callable(register_edge):
        try:
            register_edge(src_ref, dst_ref, relation_type, weight)
        except TypeError:
            register_edge(src_ref, dst_ref, relation_type)
        return
    add_edge = getattr(circuit, "add_edge", None)
    if callable(add_edge):
        try:
            add_edge(src_ref, dst_ref, relation_type, weight)
        except (KeyError, ValueError):
            # Legacy ActiveRCGCircuit restricts edge_type to 5 structural slugs.
            pass
        return
    edges_list = getattr(circuit, "edges", None)
    if isinstance(edges_list, list):
        for existing in edges_list:
            if isinstance(existing, dict) and (
                existing.get("src_id") == src_ref
                and existing.get("dst_id") == dst_ref
                and existing.get("edge_type") == relation_type
            ):
                return
        edges_list.append(
            {
                "src_id": src_ref,
                "dst_id": dst_ref,
                "edge_type": relation_type,
                "weight": float(weight),
            }
        )


def _validate_ref_sequence(refs: Sequence[str], field_name: str) -> List[str]:
    """Validate and normalize a sequence of strict `@rcg/...` URIs."""
    if isinstance(refs, (str, bytes, dict)):
        raise ValueError(f"{field_name} must be a sequence of @rcg/... URIs, not {type(refs).__name__}")
    normalized: List[str] = []
    for raw_ref in refs:
        if not isinstance(raw_ref, str) or not raw_ref.strip().startswith("@rcg/"):
            raise ValueError(f"Invalid @rcg/... reference in {field_name}: {raw_ref!r}")
        normalized.append(normalize_rcg_uri(raw_ref, field_name=field_name))
    return normalized


def _append_unique_ordered(existing: Sequence[str], additions: Sequence[str]) -> List[str]:
    """Append unique items to `existing` while preserving insertion order."""
    out = list(existing)
    seen = set(out)
    for item in additions:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


class StateCore(LosslessCore):
    """Mutable working-state subclass of `LosslessCore` (`local_depth=0`, `pyramid_basis='2d'`)."""

    def __init__(
        self,
        module_name: str,
        section_size: int = 480,
        overlap_ratio: float = 0.5,
        recurrent_steps: int = 4,
        bridge: Any = None,
        circuit: Any = None,
        allow_llm: bool = True,
    ) -> None:
        super().__init__(
            module_name=module_name,
            core_role="state",
            section_size=max(320, int(section_size)),
            local_depth=0,
            overlap_ratio=overlap_ratio,
            pyramid_basis="2d",
            recurrent_steps=recurrent_steps,
            bridge=bridge,
            circuit=circuit,
            allow_llm=allow_llm,
        )
        self.state_node_id: str = f"@rcg/ops/{self.module_name}/state"
        self.active_node_refs: List[str] = []
        self.open_work_refs: List[str] = []
        self.open_conflict_refs: List[str] = []
        self.budget_counters: Dict[str, int] = {
            "step_count": 0,
            "retry_count": 0,
            "max_retries": 3,
            "gpu_calls_used": 0,
        }
        self.status_note: str = ""

    def update_working_state(
        self,
        *,
        add_active_refs: Sequence[str] = (),
        add_open_work_refs: Sequence[str] = (),
        close_work_refs: Sequence[str] = (),
        add_conflict_refs: Sequence[str] = (),
        resolve_conflict_refs: Sequence[str] = (),
        budget_deltas: Optional[Dict[str, int]] = None,
        status_note: str = "",
    ) -> str:
        """Validate all deltas transactionally, commit `@rcg/ops/<module>/state`, and return its URI."""
        # 1. Transactional validation BEFORE any state mutation.
        norm_add_active = _validate_ref_sequence(add_active_refs, "add_active_refs")
        norm_add_work = _validate_ref_sequence(add_open_work_refs, "add_open_work_refs")
        norm_close_work = _validate_ref_sequence(close_work_refs, "close_work_refs")
        norm_add_conflict = _validate_ref_sequence(add_conflict_refs, "add_conflict_refs")
        norm_resolve_conflict = _validate_ref_sequence(resolve_conflict_refs, "resolve_conflict_refs")

        validated_deltas: Dict[str, int] = {}
        if budget_deltas is not None:
            if not isinstance(budget_deltas, dict):
                raise ValueError("budget_deltas must be a dict mapping counter names to ints")
            for key, raw_delta in budget_deltas.items():
                if isinstance(raw_delta, bool) or not isinstance(raw_delta, int):
                    raise ValueError(f"Budget delta for {key!r} must be an integer, got {raw_delta!r}")
                if key in _MONOTONIC_COUNTERS and raw_delta < 0:
                    raise ValueError(
                        f"Negative decrement {raw_delta} forbidden on monotonic counter {key!r}"
                    )
                validated_deltas[str(key)] = int(raw_delta)

        if not isinstance(status_note, str):
            raise ValueError(f"status_note must be a string, got {type(status_note).__name__}")
        if len(status_note) > 240:
            raise ValueError(f"status_note exceeds 240-char limit ({len(status_note)} chars)")
        _assert_lexical_purity(status_note, context_label="StateCore.status_note")

        # 2. Deterministic set/order deltas and budget updates.
        close_work_set = set(norm_close_work)
        resolve_conflict_set = set(norm_resolve_conflict)

        next_active = _append_unique_ordered(self.active_node_refs, norm_add_active)
        next_open_work = [
            ref
            for ref in _append_unique_ordered(self.open_work_refs, norm_add_work)
            if ref not in close_work_set
        ]
        next_open_conflicts = [
            ref
            for ref in _append_unique_ordered(self.open_conflict_refs, norm_add_conflict)
            if ref not in resolve_conflict_set
        ]
        next_counters = dict(self.budget_counters)
        for key, delta in validated_deltas.items():
            next_counters[key] = int(next_counters.get(key, 0)) + delta

        next_note = status_note if status_note else self.status_note

        self.active_node_refs = next_active
        self.open_work_refs = next_open_work
        self.open_conflict_refs = next_open_conflicts
        self.budget_counters = next_counters
        self.status_note = next_note

        # 3. Write-Before-Send persistence into TwoRCGBridge and ActiveRCGCircuit.
        snapshot: Dict[str, Any] = {
            "node_id": self.state_node_id,
            "kind": "ops_state",
            "module_name": self.module_name,
            "active_node_refs": list(self.active_node_refs),
            "open_work_refs": list(self.open_work_refs),
            "open_conflict_refs": list(self.open_conflict_refs),
            "budget_counters": dict(self.budget_counters),
            "status_note": self.status_note,
        }
        _persist_bridge_node(self.bridge, self.state_node_id, snapshot)
        if self.circuit is not None:
            for ref in self.active_node_refs:
                _bind_circuit_edge(self.circuit, self.state_node_id, ref, "tracks_state", 1.0)

        return self.state_node_id

    def _render_structured_state_text(self) -> str:
        """Deterministically format working-state collections into compact plain-English lines."""
        has_non_zero_counter = any(
            int(self.budget_counters.get(k, 0)) > 0 for k in _MONOTONIC_COUNTERS
        )
        if (
            not self.active_node_refs
            and not self.open_work_refs
            and not self.open_conflict_refs
            and not self.status_note.strip()
            and not has_non_zero_counter
        ):
            return "State: ready."

        lines: List[str] = [f"State module: {self.module_name}"]
        if self.active_node_refs:
            lines.append("Active node refs: " + ", ".join(self.active_node_refs))
        if self.open_work_refs:
            lines.append("Open work refs: " + ", ".join(self.open_work_refs))
        if self.open_conflict_refs:
            lines.append("Open conflict refs: " + ", ".join(self.open_conflict_refs))
        counters_str = ", ".join(
            f"{k}={v}" for k, v in self.budget_counters.items()
        )
        lines.append(f"Budgets: {counters_str}")
        if self.status_note.strip():
            lines.append(f"Status: {self.status_note.strip()}")
        return "\n".join(lines)

    def digest_state_handles(
        self,
        backend: Any,
        *,
        state_text: str = "",
        prior_rcg_summary: str = "",
        prior_latent_ids: Sequence[str] = (),
    ) -> Optional[LosslessPyramidResult]:
        """Digest state brief through the `local_depth=0` `2D` pyramid, or return `None` if zero-LLM."""
        if not self.allow_llm or backend is None:
            return None
        eff_text = state_text if str(state_text or "").strip() else self._render_structured_state_text()
        res = self.pyramid.forward(
            eff_text,
            backend,
            prior_rcg_summary=prior_rcg_summary,
            prior_latent_ids=prior_latent_ids,
            bridge=None,
        )
        self.budget_counters["gpu_calls_used"] = int(self.budget_counters.get("gpu_calls_used", 0)) + sum(
            int(v) for v in res.call_counts.values()
        )
        return res


__all__ = ["StateCore"]
