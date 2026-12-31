"""M2 Operations Coordinator Module (`[0_5_4_1_0]`).

Coordinates bottom-up execution waves (`schedule_bottom_up_waves`),
Write-Before-Send `@rcg/ops/*` state persistence (`update_ops_rcg_state`),
budget-overrun escalation (`check_and_escalate_if_overrun`), and the three
dedicated `local_depth=0` reference-only liaisons (`implementation_liaison`,
`laboratory_liaison`, `delivery_liaison`).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_THIS_FILE = os.path.abspath(__file__)
_M2_DIR = Path(os.path.dirname(_THIS_FILE))
_MIND_DIR = Path(os.path.dirname(str(_M2_DIR)))
_PKG_DIR = Path(os.path.dirname(str(_MIND_DIR)))
_RESEARCH_DIR = Path(os.path.dirname(str(_PKG_DIR)))
_REPO_ROOT = Path(os.path.dirname(str(_RESEARCH_DIR)))
_DEFAULT_DEPS = Path(
    os.environ.get("GRAPHMODEL_DEPS_DIR", "").strip()
    or str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs")
)
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_PKG_DIR), str(_DEFAULT_DEPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if (__package__ or "").startswith("Research."):
    from ...protocol import (  # noqa: E402
        CANONICAL_MODULES,
        ReferenceOnlyViolationError,
        UNREGISTERED_RCG_REF,
        strip_eta_from_payload,
    )
else:
    try:
        from protocol import (  # type: ignore[no-redef] # noqa: E402
            CANONICAL_MODULES,
            ReferenceOnlyViolationError,
            UNREGISTERED_RCG_REF,
            strip_eta_from_payload,
        )
    except ImportError:
        from ...protocol import (  # noqa: E402
            CANONICAL_MODULES,
            ReferenceOnlyViolationError,
            UNREGISTERED_RCG_REF,
            strip_eta_from_payload,
        )
from .delivery_liaison import DeliveryLiaison  # noqa: E402
from .implementation_liaison import ImplementationLiaison  # noqa: E402
from .laboratory_liaison import LaboratoryLiaison  # noqa: E402

try:  # noqa: E402
    import rcg_epistemic_engine as rcg_ee
except ImportError:  # pragma: no cover - standalone stub fallback
    rcg_ee = None  # type: ignore[assignment]

try:  # noqa: E402
    from ...module_arch import LosslessMultiBasisPyramid
except ImportError:
    try:
        from Research.pyramid_graph_model.module_arch import LosslessMultiBasisPyramid  # type: ignore[no-redef]
    except ImportError:
        try:
            from module_arch import LosslessMultiBasisPyramid  # type: ignore[import-not-found,no-redef]
        except ImportError:
            try:
                from Research.pyramid_graph_model.lossless_trinity_pyramid import (  # type: ignore[no-redef]
                    LosslessMultiBasisPyramid,
                )
            except ImportError:
                try:
                    from lossless_trinity_pyramid import LosslessMultiBasisPyramid  # type: ignore[no-redef]
                except ImportError:  # pragma: no cover - standalone fallback
                    LosslessMultiBasisPyramid = None  # type: ignore[assignment,misc]

try:  # noqa: E402
    from ...rcg.connector import RCGConnector
except ImportError:
    try:
        from Research.pyramid_graph_model.rcg.connector import RCGConnector  # type: ignore[no-redef]
    except ImportError:
        try:
            from rcg.connector import RCGConnector  # type: ignore[import-not-found,no-redef]
        except ImportError:
            try:
                from Research.pyramid_graph_model.rcg_connectors import RCGConnector  # type: ignore[no-redef]
            except ImportError:
                try:
                    from rcg_connectors import RCGConnector  # type: ignore[no-redef]
                except ImportError:  # pragma: no cover - standalone fallback
                    RCGConnector = None  # type: ignore[assignment,misc]

try:  # noqa: E402
    from ...rcg.node import PlanPlanNodeSpec
except ImportError:
    try:
        from Research.pyramid_graph_model.rcg.node import PlanPlanNodeSpec  # type: ignore[no-redef]
    except ImportError:
        try:
            from rcg.node import PlanPlanNodeSpec  # type: ignore[import-not-found,no-redef]
        except ImportError:
            try:
                from Research.pyramid_graph_model.two_rcg_bridge import PlanPlanNodeSpec  # type: ignore[no-redef]
            except ImportError:
                try:
                    from two_rcg_bridge import PlanPlanNodeSpec  # type: ignore[no-redef]
                except ImportError:  # pragma: no cover - standalone fallback
                    PlanPlanNodeSpec = None  # type: ignore[assignment,misc]


if rcg_ee is not None and hasattr(rcg_ee, "ChronologyInertGate"):
    _M2ChronologyGate = rcg_ee.ChronologyInertGate
else:  # pragma: no cover - standalone fallback matching rcg_epistemic_engine

    @dataclass
    class _M2ChronologyGate:  # type: ignore[no-redef]
        name: str
        min_runs: int = 8
        min_snr: float = 0.25
        recorded_runs: int = 0
        cumulative_snr: float = 0.0
        gate: float = 0.0

        def observe_run(self, snr_delta: float) -> float:
            self.recorded_runs += 1
            self.cumulative_snr = 0.8 * self.cumulative_snr + 0.2 * float(snr_delta)
            mean_snr = self.cumulative_snr
            if self.recorded_runs >= self.min_runs and mean_snr >= self.min_snr:
                raw = (mean_snr - self.min_snr) / max(0.25, 1.0 - self.min_snr)
                self.gate = max(0.0, min(1.0, raw))
            elif mean_snr < 0.0:
                self.gate = 0.0
            return self.gate

        def apply(self, base_value: float, learned_delta: float) -> float:
            return float(base_value) + float(self.gate) * float(learned_delta)


# ---------------------------------------------------------------------------
# Duck-Typed Bridge / Circuit Inspection & Commit Helpers
# ---------------------------------------------------------------------------


def _deref_node(bridge: Any, uri: str) -> Optional[Dict[str, Any]]:
    if hasattr(bridge, "dereference_rcg_refs") and callable(bridge.dereference_rcg_refs):
        res = bridge.dereference_rcg_refs((uri,))
        rec = res.get(uri)
        if rec is not None:
            return dict(rec) if isinstance(rec, dict) else {"value": rec}
    circuit = getattr(bridge, "circuit", None)
    headers = getattr(circuit, "headers", None)
    if isinstance(headers, dict) and uri in headers:
        hdr = headers[uri]
        if isinstance(hdr, dict):
            return dict(hdr)
        return {
            "node_id": getattr(hdr, "node_id", uri),
            "designation": getattr(hdr, "designation", "node"),
            "certainty": float(getattr(hdr, "certainty", 0.5)),
            "status": getattr(hdr, "status", "pending"),
            "is_sacred_rung0": bool(getattr(hdr, "is_sacred_rung0", False)),
            "metadata": dict(getattr(hdr, "metadata", {}) or {}),
        }
    vault = getattr(bridge, "vault", None)
    v_headers = getattr(vault, "headers", None)
    if isinstance(v_headers, dict) and uri in v_headers:
        vh = v_headers[uri]
        return {
            "node_id": uri,
            "designation": getattr(vh, "designation", "node"),
            "certainty_u": float(getattr(vh, "certainty_u", 0.5)),
            "verified_rung0": bool(getattr(vh, "verified_rung0", False)),
            "status": "solved" if getattr(vh, "verified_rung0", False) else "pending",
        }
    nodes = getattr(bridge, "nodes", None)
    if isinstance(nodes, dict) and uri in nodes:
        rec = nodes[uri]
        return dict(rec) if isinstance(rec, dict) else {"value": rec}
    return None


def _collect_all_node_records(bridge: Any) -> Dict[str, Dict[str, Any]]:
    records: Dict[str, Dict[str, Any]] = {}
    nodes = getattr(bridge, "nodes", None)
    if isinstance(nodes, dict):
        for uri, rec in nodes.items():
            records[str(uri)] = dict(rec) if isinstance(rec, dict) else {"value": rec}

    vault = getattr(bridge, "vault", None)
    v_headers = getattr(vault, "headers", None)
    if isinstance(v_headers, dict):
        for uri, vh in v_headers.items():
            records.setdefault(
                str(uri),
                {
                    "node_id": str(uri),
                    "designation": getattr(vh, "designation", "node"),
                    "certainty": float(getattr(vh, "certainty_u", 0.5)),
                    "verified_rung0": bool(getattr(vh, "verified_rung0", False)),
                    "status": "solved" if getattr(vh, "verified_rung0", False) else "pending",
                },
            )

    circuit = getattr(bridge, "circuit", None)
    headers = getattr(circuit, "headers", None)
    if isinstance(headers, dict):
        for uri, hdr in headers.items():
            u_str = str(uri)
            if isinstance(hdr, dict):
                records[u_str] = {**records.get(u_str, {}), **hdr}
            else:
                meta = dict(getattr(hdr, "metadata", {}) or {})
                records[u_str] = {
                    **records.get(u_str, {}),
                    "node_id": u_str,
                    "designation": getattr(hdr, "designation", "node"),
                    "certainty": float(getattr(hdr, "certainty", 0.5)),
                    "status": getattr(hdr, "status", "pending"),
                    "is_sacred_rung0": bool(getattr(hdr, "is_sacred_rung0", False)),
                    "verified_rung0": bool(meta.get("verified_rung0", False)),
                    "metadata": meta,
                }
    return records


def _collect_edges(bridge: Any) -> List[Tuple[str, str, str]]:
    """Collect normalized `(relation_or_slug, src_uri, dst_uri)` edges."""
    out: List[Tuple[str, str, str]] = []
    seen: Set[Tuple[str, str, str]] = set()

    def _add(rel: str, src: str, dst: str) -> None:
        if not src or not dst:
            return
        r = str(rel).strip()
        if r.startswith("@rcg/connector/"):
            r = r[len("@rcg/connector/") :]
        key = (r, str(src), str(dst))
        if key not in seen:
            seen.add(key)
            out.append(key)

    circuit = getattr(bridge, "circuit", None)
    for e in getattr(circuit, "edges", ()) or ():
        if isinstance(e, dict):
            _add(
                str(e.get("edge_type") or e.get("relation") or "calls"),
                str(e.get("src_id") or e.get("source") or ""),
                str(e.get("dst_id") or e.get("target") or ""),
            )
        else:
            _add(
                str(getattr(e, "edge_type", "calls")),
                str(getattr(e, "src_id", "")),
                str(getattr(e, "dst_id", "")),
            )

    reg = getattr(bridge, "connector_registry", None)
    if reg is not None:
        bindings = getattr(reg, "bindings", None)
        if isinstance(bindings, list):
            for b in bindings:
                _add(
                    str(getattr(b, "connector_id", "")),
                    str(getattr(b, "src_node_id", "")),
                    str(getattr(b, "dst_node_id", "")),
                )
        elif isinstance(reg, dict):
            for edges in reg.values():
                if not isinstance(edges, (list, tuple)):
                    continue
                for e in edges:
                    if isinstance(e, dict):
                        _add(
                            str(e.get("relation") or e.get("archetype_slug") or e.get("edge_type") or ""),
                            str(e.get("source") or e.get("src_node_id") or e.get("from_ref") or ""),
                            str(e.get("target") or e.get("dst_node_id") or e.get("to_ref") or ""),
                        )
        elif isinstance(reg, (list, tuple)):
            for e in reg:
                if isinstance(e, dict):
                    _add(
                        str(e.get("relation") or e.get("archetype_slug") or e.get("edge_type") or ""),
                        str(e.get("source") or e.get("src_node_id") or e.get("from_ref") or ""),
                        str(e.get("target") or e.get("dst_node_id") or e.get("to_ref") or ""),
                    )

    return out


def _ensure_connector_archetype(registry: Any, slug: str, circuit_edge_type: str) -> None:
    if RCGConnector is None or registry is None:
        return
    if not (hasattr(registry, "connectors") and hasattr(registry, "register_connector")):
        return
    cid = f"@rcg/connector/{slug}"
    if cid not in registry.connectors:
        registry.register_connector(
            RCGConnector(
                connector_id=cid,
                archetype_slug=slug,
                circuit_edge_type=circuit_edge_type,
                semantic_rule=f"Typed {slug} connector linking operational RCG endpoints.",
                transformation_contract=f"{slug}_src -> {slug}_dst",
                default_source_kind="spec_axiom",
            )
        )


def _bind_ops_edge(
    bridge: Any,
    slug: str,
    src: str,
    dst: str,
    *,
    circuit_edge_type: str = "sub_node_of",
) -> None:
    reg = getattr(bridge, "connector_registry", None)
    commit_epoch = str(getattr(bridge, "current_commit_sha", "") or "")
    if reg is not None and hasattr(reg, "bind"):
        _ensure_connector_archetype(reg, slug, circuit_edge_type=circuit_edge_type)
        reg.bind(slug, src, dst, commit_epoch=commit_epoch)
    elif isinstance(reg, dict):
        reg.setdefault(dst, []).append({"relation": slug, "source": src, "target": dst})
        reg.setdefault(src, []).append({"relation": slug, "source": src, "target": dst})
    elif hasattr(bridge, "add_connector") and callable(bridge.add_connector):
        bridge.add_connector(dst, {"relation": slug, "source": src, "target": dst})

    circuit = getattr(bridge, "circuit", None)
    headers = getattr(circuit, "headers", None)
    if (
        circuit is not None
        and hasattr(circuit, "add_edge")
        and isinstance(headers, dict)
        and src in headers
        and dst in headers
    ):
        circuit.add_edge(src, dst, circuit_edge_type)


def _commit_ops_node(
    bridge: Any,
    uri: str,
    payload: Dict[str, Any],
    *,
    backend: Any = None,
    encode_rcg2: bool = False,
) -> None:
    """Write-Before-Send commit for `@rcg/ops/*` nodes across stub and real TwoRCGBridge."""
    if hasattr(bridge, "register_ops_node") and callable(bridge.register_ops_node):
        bridge.register_ops_node(uri, dict(payload))
    elif hasattr(bridge, "register_node") and callable(bridge.register_node):
        bridge.register_node(uri, dict(payload))

    vault = getattr(bridge, "vault", None)
    if vault is not None and hasattr(vault, "register_node"):
        vault.register_node(
            uri,
            designation="co_node",
            super_node_id="@rcg/ops/root" if uri != "@rcg/ops/root" else None,
            anchor_summary=json.dumps(payload, sort_keys=True, default=str)[:160],
            certainty_u=0.90,
            rung_band=0,
        )

    circuit = getattr(bridge, "circuit", None)
    if circuit is not None and hasattr(circuit, "register_node"):
        circuit.register_node(
            uri,
            designation="super_node" if uri == "@rcg/ops/root" else "co_node",
            text_for_sig=json.dumps(payload, sort_keys=True, default=str),
            certainty=0.90,
            status="solved",
            metadata=dict(payload),
        )

    if (
        encode_rcg2
        and backend is not None
        and PlanPlanNodeSpec is not None
        and hasattr(bridge, "translate_node_to_rcg2")
        and callable(bridge.translate_node_to_rcg2)
    ):
        safe_name = uri.rsplit("/", 1)[-1]
        spec = PlanPlanNodeSpec(
            node_id=uri,
            name=safe_name,
            level=0 if uri == "@rcg/ops/root" else 1,
            designation="grouping" if uri == "@rcg/ops/root" else "co-node",
            super_node_id=None if uri == "@rcg/ops/root" else "@rcg/ops/root",
            definition=json.dumps(payload, sort_keys=True, default=str),
            certainty_u=0.90,
            verified_rung0=True,
        )
        bridge.translate_node_to_rcg2(spec, backend)


def _is_node_shielded(
    uri: str,
    rec: Dict[str, Any],
    *,
    include_verified: bool,
) -> bool:
    if include_verified:
        return False
    meta = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
    status = str(rec.get("status") or "").strip()
    if status in ("falsified", "CONFLICT_FLAGGED_M3B_VS_M3C"):
        return False
    has_traced_err = bool(
        rec.get("traced_error_frames")
        or rec.get("has_traced_error")
        or meta.get("traced_error_frames")
        or meta.get("has_traced_error")
    )
    if has_traced_err:
        return False
    certainty = float(rec.get("certainty", rec.get("certainty_u", 0.0)))
    is_sacred = bool(
        rec.get("is_sacred_rung0")
        or rec.get("verified_rung0")
        or meta.get("verified_rung0")
        or (status == "solved" and certainty >= 0.99)
    )
    return is_sacred


def _is_node_conflicted(
    uri: str,
    rec: Dict[str, Any],
    incident_edges: Sequence[Tuple[str, str, str]],
) -> bool:
    status = str(rec.get("status") or "")
    if "CONFLICT_FLAGGED_M3B_VS_M3C" in status:
        return True
    meta = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
    if "CONFLICT_FLAGGED_M3B_VS_M3C" in json.dumps(rec, default=str):
        return True
    if meta.get("conflict_flagged"):
        return True
    for rel, src, dst in incident_edges:
        if (src == uri or dst == uri) and (
            "CONFLICT_FLAGGED_M3B_VS_M3C" in rel
            or rel in ("conflict", "shadows_reachability_of")
        ):
            return True
    return False


# ---------------------------------------------------------------------------
# M2 Operations Coordinating Module (`[0_5_4_1_0_0]`)
# ---------------------------------------------------------------------------


class M2OperationsCoordinatingModule:
    """M2 Operations Coordinator: wave scheduling, `@rcg/ops/*`, chronology gate, and liaisons."""

    LIAISON_NAMES: Tuple[str, ...] = (
        "implementation_liaison",
        "laboratory_liaison",
        "delivery_liaison",
    )
    LIAISON_TARGET_MAP: Dict[str, str] = {
        "implementation_liaison": "code_builder",
        "laboratory_liaison": "laboratory",
        "delivery_liaison": "final_delivery",
        "coder_liaison": "code_builder",
        "lab_liaison": "laboratory",
        "output_liaison": "final_delivery",
    }
    _LIAISON_TARGETS: Dict[str, str] = LIAISON_TARGET_MAP
    _LIAISON_ALIASES: Dict[str, str] = {
        "implementation_liaison": "implementation_liaison",
        "coder_liaison": "implementation_liaison",
        "laboratory_liaison": "laboratory_liaison",
        "lab_liaison": "laboratory_liaison",
        "delivery_liaison": "delivery_liaison",
        "output_liaison": "delivery_liaison",
    }

    def __init__(
        self,
        liaison_local_depth: int = 0,
        allow_single_local_layer: bool = False,
        min_chronology_runs: int = 8,
    ) -> None:
        max_allowed = 1 if allow_single_local_layer else 0
        if liaison_local_depth < 0 or liaison_local_depth > max_allowed:
            raise ValueError(
                f"M2 liaisons must run Global-Up/Down only (local_depth <= {max_allowed}), "
                f"got {liaison_local_depth}"
            )
        self.chronology_gate = _M2ChronologyGate(
            name="m2_eta_chronology",
            min_runs=max(1, int(min_chronology_runs)),
        )
        self._last_base_build = 4.0
        self._last_base_debug = 2.0
        self._hidden_budget_ledger: Dict[str, Any] = {
            "eta_build": 0.0,
            "eta_debug": 0.0,
            "buffer": 0.0,
            "gate_g": 0.0,
            "turns_elapsed": 0,
            "overrun_escalated": False,
        }

        self.implementation_liaison = ImplementationLiaison(local_depth=0)
        self.laboratory_liaison = LaboratoryLiaison(local_depth=0)
        self.delivery_liaison = DeliveryLiaison(local_depth=0)

        # Dedicated local_depth=0 pyramids (preserving optional local_depth=1 ablation when explicitly enabled)
        if int(liaison_local_depth) == 0:
            self.liaisons: Dict[str, Any] = {
                "implementation_liaison": self.implementation_liaison.pyramid,
                "laboratory_liaison": self.laboratory_liaison.pyramid,
                "delivery_liaison": self.delivery_liaison.pyramid,
                "coder_liaison": self.implementation_liaison.pyramid,
                "lab_liaison": self.laboratory_liaison.pyramid,
                "output_liaison": self.delivery_liaison.pyramid,
            }
        elif LosslessMultiBasisPyramid is not None:
            self.liaisons = {}
            for cname, ident in (
                ("implementation_liaison", "operations_coordinating.coder_liaison"),
                ("laboratory_liaison", "operations_coordinating.lab_liaison"),
                ("delivery_liaison", "operations_coordinating.output_liaison"),
            ):
                pyr = LosslessMultiBasisPyramid(
                    section_size=480,
                    local_depth=int(liaison_local_depth),
                    pyramid_basis="2d",
                    module_identity=ident,
                    recurrent_steps=2,
                    tag_prefix=ident,
                )
                self.liaisons[cname] = pyr
            self.liaisons["coder_liaison"] = self.liaisons["implementation_liaison"]
            self.liaisons["lab_liaison"] = self.liaisons["laboratory_liaison"]
            self.liaisons["output_liaison"] = self.liaisons["delivery_liaison"]
        else:  # pragma: no cover - standalone fallback
            self.liaisons = {
                "implementation_liaison": self.implementation_liaison.pyramid,
                "laboratory_liaison": self.laboratory_liaison.pyramid,
                "delivery_liaison": self.delivery_liaison.pyramid,
                "coder_liaison": self.implementation_liaison.pyramid,
                "lab_liaison": self.laboratory_liaison.pyramid,
                "output_liaison": self.delivery_liaison.pyramid,
            }

    @classmethod
    def resolve_liaison_target(cls, liaison_name: str) -> str:
        """Map canonical or compat liaison name deterministically to target canonical module."""
        key = str(liaison_name or "").strip().lower()
        if key not in cls.LIAISON_TARGET_MAP:
            raise ValueError(
                f"Unknown M2 liaison {liaison_name!r}; expected one of {tuple(cls.LIAISON_TARGET_MAP.keys())}"
            )
        target = cls.LIAISON_TARGET_MAP[key]
        assert target in CANONICAL_MODULES
        return target

    def get_hidden_budget_snapshot(self) -> Dict[str, Any]:
        """Return a read-only copy of hidden ETA telemetry for M2/M5/MindsEye (never M3)."""
        return dict(self._hidden_budget_ledger)

    def update_hidden_eta(
        self,
        base_build: float,
        base_debug: float,
        learned_delta: float = 1.5,
    ) -> None:
        """Compute hidden `(eta_build, eta_debug, buffer)` via `ChronologyInertGate`."""
        self._last_base_build = float(base_build)
        self._last_base_debug = float(base_debug)
        g = float(self.chronology_gate.gate)
        eta_build = float(self.chronology_gate.apply(base_build, learned_delta))
        eta_debug = float(self.chronology_gate.apply(base_debug, learned_delta * 0.5))
        self._hidden_budget_ledger = {
            "eta_build": round(eta_build, 4),
            "eta_debug": round(eta_debug, 4),
            "buffer": round(0.15 * (eta_build + eta_debug), 4),
            "gate_g": round(g, 6),
            "turns_elapsed": int(self._hidden_budget_ledger.get("turns_elapsed", 0)),
            "overrun_escalated": bool(
                self._hidden_budget_ledger.get("overrun_escalated", False)
            ),
        }

    def record_cycle_telemetry(
        self,
        *,
        turns_elapsed: int,
        snr_delta: float = 0.0,
        base_build: Optional[float] = None,
        base_debug: Optional[float] = None,
        learned_delta: float = 1.5,
    ) -> Dict[str, Any]:
        """Advance chronology gate telemetry and recompute hidden budget overrun status."""
        self.chronology_gate.observe_run(snr_delta)
        b_build = float(base_build) if base_build is not None else self._last_base_build
        b_debug = float(base_debug) if base_debug is not None else self._last_base_debug
        self.update_hidden_eta(b_build, b_debug, learned_delta=learned_delta)
        self._hidden_budget_ledger["turns_elapsed"] = int(turns_elapsed)
        total_budget = (
            self._hidden_budget_ledger["eta_build"]
            + self._hidden_budget_ledger["eta_debug"]
            + self._hidden_budget_ledger["buffer"]
        )
        overrun = int(turns_elapsed) > total_budget
        return {
            "recorded_runs": self.chronology_gate.recorded_runs,
            "gate_g": self.chronology_gate.gate,
            "turns_elapsed": int(turns_elapsed),
            "total_budget": round(total_budget, 4),
            "overrun": overrun,
        }

    def schedule_bottom_up_waves(
        self,
        bridge: Any,
        target_ref: str,
        *,
        include_verified: bool = False,
    ) -> Dict[str, Any]:
        """Compute topological bottom-up waves with blame priority and verified shields."""
        root_rec = _deref_node(bridge, target_ref)
        if root_rec is None:
            raise ValueError(f"target_ref {target_ref!r} is absent from ActiveRCGCircuit")

        all_records = _collect_all_node_records(bridge)
        all_records.setdefault(target_ref, root_rec)
        all_edges = _collect_edges(bridge)

        # 1. Subgraph discovery rooted at target_ref
        adjacency: Dict[str, List[str]] = {}
        for rel, src, dst in all_edges:
            if rel in ("sub_node_of", "depends_on", "produces_input_for_conode", "defines_to_uses_var", "calls"):
                adjacency.setdefault(src, []).append(dst)
                adjacency.setdefault(dst, []).append(src)
            elif rel == "blames_sub_node":
                adjacency.setdefault(src, []).append(dst)

        sub_nodes: Set[str] = {target_ref}
        queue: List[str] = [target_ref]
        while queue:
            cur = queue.pop(0)
            rec = all_records.get(cur) or {}
            for inline_cid in rec.get("sub_node_ids") or ():
                if inline_cid in all_records and inline_cid not in sub_nodes:
                    sub_nodes.add(inline_cid)
                    queue.append(inline_cid)
            for dep in rec.get("depends_on") or rec.get("dependencies") or ():
                if dep in all_records and dep not in sub_nodes:
                    sub_nodes.add(dep)
                    queue.append(dep)
            for nb in adjacency.get(cur, ()):
                if nb in all_records and nb not in sub_nodes:
                    sub_nodes.add(nb)
                    queue.append(nb)

        # 2. Build structural predecessors (`preds[nid]` must precede `nid`)
        preds: Dict[str, Set[str]] = {nid: set() for nid in sub_nodes}
        blame_edges: List[Tuple[str, str]] = []
        callers_of: Dict[str, Set[str]] = {nid: set() for nid in sub_nodes}

        for rel, src, dst in all_edges:
            if rel == "blames_sub_node" and dst in sub_nodes:
                blame_edges.append((src, dst))
                continue
            if src not in sub_nodes or dst not in sub_nodes or src == dst:
                continue
            if rel in ("sub_node_of", "produces_input_for_conode", "defines_to_uses_var"):
                # src is sub_node/producer of dst -> src precedes dst
                preds[dst].add(src)
                callers_of[src].add(dst)
            elif rel == "depends_on":
                # src depends on dst -> dst (callee) precedes src (caller)
                preds[src].add(dst)
                callers_of[dst].add(src)

        for nid in sub_nodes:
            rec = all_records.get(nid) or {}
            for dep in rec.get("depends_on") or rec.get("dependencies") or ():
                if dep in sub_nodes and dep != nid:
                    preds[nid].add(dep)
                    callers_of[dep].add(nid)
            for cid in rec.get("sub_node_ids") or ():
                if cid in sub_nodes and cid != nid:
                    preds[nid].add(cid)
                    callers_of[cid].add(nid)

        # Exception definitions precede non-exception leaves without creating cycles
        exc_nodes = [
            nid
            for nid in sub_nodes
            if (
                str((all_records.get(nid) or {}).get("kind", "")).lower() == "exception"
                or nid.rsplit("/", 1)[-1].endswith(("Error", "Exception"))
            )
        ]

        # 3. Shield & blame partitioning
        base_shielded: Set[str] = set()
        for nid in sub_nodes:
            rec = all_records.get(nid) or {}
            if _is_node_shielded(nid, rec, include_verified=include_verified):
                base_shielded.add(nid)

        blame_priority_set: Set[str] = set()
        blame_priority_refs: List[str] = []

        def _add_blame_priority(uri: str) -> None:
            if uri in sub_nodes and uri not in blame_priority_set:
                blame_priority_set.add(uri)
                blame_priority_refs.append(uri)

        for src_blame, blamed_ref in blame_edges:
            if blamed_ref not in base_shielded:
                _add_blame_priority(blamed_ref)
            else:
                # Blamed leaf is Rung-0 shielded without traced failure frames:
                # keep leaf shielded and escalate blame up to faulting caller(s).
                escalated = False
                for caller_uri in sorted(callers_of.get(blamed_ref, ())):
                    if caller_uri not in base_shielded:
                        _add_blame_priority(caller_uri)
                        escalated = True
                if not escalated and src_blame in sub_nodes and src_blame not in base_shielded:
                    _add_blame_priority(src_blame)

        # Collect open conflicts (conflicted nodes are never shielded)
        open_conflict_refs: List[str] = []
        open_conflict_set: Set[str] = set()
        for nid in sorted(sub_nodes):
            rec = all_records.get(nid) or {}
            if _is_node_conflicted(nid, rec, all_edges):
                open_conflict_set.add(nid)
                open_conflict_refs.append(nid)
                base_shielded.discard(nid)

        # Unshielded blamed nodes are never shielded
        for b_ref in blame_priority_refs:
            base_shielded.discard(b_ref)

        shielded_refs = sorted(base_shielded)
        pending_set = sub_nodes - base_shielded

        # Add exception-first ordering among non-conflicting pending leaves
        for eid in exc_nodes:
            if eid in pending_set:
                for nid in pending_set:
                    if nid != eid and eid not in preds[nid] and nid not in preds[eid]:
                        # Only add if nid does not already transitively precede eid
                        if not callers_of.get(nid) or eid not in callers_of.get(nid, set()):
                            if (all_records.get(nid) or {}).get("designation") not in ("grouping", "super_node"):
                                preds[nid].add(eid)

        # 4. Longest-path topological layering with strict cycle detection
        layer: Dict[str, int] = {nid: 0 for nid in sub_nodes}
        n_nodes = len(sub_nodes)
        for _ in range(n_nodes + 1):
            updated = False
            for nid in sorted(sub_nodes):
                pset = preds.get(nid)
                if not pset:
                    continue
                cand = 1 + max(layer[p] for p in pset)
                if cand > n_nodes:
                    raise ValueError(f"Cyclic RCG dependency detected involving {nid}")
                if cand > layer[nid]:
                    layer[nid] = cand
                    updated = True
            if not updated:
                break
        else:
            raise ValueError("Cyclic RCG dependency detected during topological wave layering")

        # Verify no direct cycle remains where layer[p] >= layer[nid]
        for nid, pset in preds.items():
            for p in pset:
                if layer[p] >= layer[nid]:
                    raise ValueError(f"Cyclic RCG dependency detected between {p} and {nid}")

        # 5. Wave packing (blamed nodes first, then open conflicts, then remaining)
        waves_by_layer: Dict[int, List[str]] = {}
        for nid in pending_set:
            waves_by_layer.setdefault(layer[nid], []).append(nid)

        def _wave_sort_key(nid: str) -> Tuple[int, str]:
            if nid in blame_priority_set:
                return (0, nid)
            if nid in open_conflict_set:
                return (1, nid)
            return (2, nid)

        waves: List[List[str]] = []
        pending_refs: List[str] = []
        for l_idx in sorted(waves_by_layer.keys()):
            ordered_wave = sorted(waves_by_layer[l_idx], key=_wave_sort_key)
            waves.append(ordered_wave)
            pending_refs.extend(ordered_wave)

        return {
            "waves": waves,
            "blame_priority_refs": blame_priority_refs,
            "shielded_refs": shielded_refs,
            "open_conflict_refs": open_conflict_refs,
            "pending_refs": pending_refs,
        }

    def update_ops_rcg_state(
        self,
        bridge: Any,
        *,
        base_build: float = 4.0,
        base_debug: float = 2.0,
        learned_delta: float = 1.5,
        turns_elapsed: int = 0,
        snr_delta: Optional[float] = None,
        wave_plan: Optional[Dict[str, Any]] = None,
        open_conflicts: Sequence[str] = (),
        backend: Any = None,
    ) -> Dict[str, str]:
        """Advance chronology gate and commit Write-Before-Send `@rcg/ops/*` state."""
        if snr_delta is not None:
            self.chronology_gate.observe_run(snr_delta)

        self.update_hidden_eta(base_build, base_debug, learned_delta=learned_delta)
        self._hidden_budget_ledger["turns_elapsed"] = int(turns_elapsed)
        total_budget = round(
            self._hidden_budget_ledger["eta_build"]
            + self._hidden_budget_ledger["eta_debug"]
            + self._hidden_budget_ledger["buffer"],
            4,
        )
        overrun_flag = int(turns_elapsed) > total_budget

        ops_root_ref = "@rcg/ops/root"
        budget_ref = "@rcg/ops/budget"
        wave_queue_ref = "@rcg/ops/wave_queue"
        conflict_queue_ref = "@rcg/ops/conflicts"
        chronology_ref = "@rcg/ops/chronology"

        budget_payload = {
            "kind": "ops_budget",
            "eta_restricted": True,
            "eta_build": self._hidden_budget_ledger["eta_build"],
            "eta_debug": self._hidden_budget_ledger["eta_debug"],
            "buffer": self._hidden_budget_ledger["buffer"],
            "total_budget": total_budget,
            "turns_elapsed": int(turns_elapsed),
            "overrun_flag": overrun_flag,
            "overrun_escalated": bool(self._hidden_budget_ledger["overrun_escalated"]),
        }
        chronology_payload = {
            "kind": "ops_chronology",
            "eta_restricted": True,
            "recorded_runs": int(self.chronology_gate.recorded_runs),
            "min_runs": int(self.chronology_gate.min_runs),
            "cumulative_snr": round(float(self.chronology_gate.cumulative_snr), 6),
            "gate_g": round(float(self.chronology_gate.gate), 6),
        }

        raw_wave = dict(wave_plan or {})
        sanitized_wave = strip_eta_from_payload(
            {
                "kind": "ops_wave_queue",
                "waves": list(raw_wave.get("waves") or []),
                "blame_priority_refs": list(raw_wave.get("blame_priority_refs") or []),
                "shielded_refs": list(raw_wave.get("shielded_refs") or []),
                "open_conflict_refs": list(raw_wave.get("open_conflict_refs") or []),
                "pending_refs": list(raw_wave.get("pending_refs") or []),
            }
        )
        conflicts_list = list(dict.fromkeys(str(c) for c in open_conflicts if c))
        conflicts_payload = {
            "kind": "ops_conflicts",
            "open_conflict_refs": conflicts_list,
            "conflict_count": len(conflicts_list),
        }

        _commit_ops_node(
            bridge,
            ops_root_ref,
            {"kind": "ops_root", "status": "active"},
            backend=backend,
            encode_rcg2=True,
        )
        _commit_ops_node(
            bridge,
            budget_ref,
            budget_payload,
            backend=None,
            encode_rcg2=False,
        )
        _commit_ops_node(
            bridge,
            chronology_ref,
            chronology_payload,
            backend=None,
            encode_rcg2=False,
        )
        _commit_ops_node(
            bridge,
            wave_queue_ref,
            sanitized_wave,
            backend=backend,
            encode_rcg2=True,
        )
        _commit_ops_node(
            bridge,
            conflict_queue_ref,
            conflicts_payload,
            backend=backend,
            encode_rcg2=True,
        )

        for leaf_uri in (budget_ref, chronology_ref, wave_queue_ref, conflict_queue_ref):
            _bind_ops_edge(bridge, "sub_node_of", leaf_uri, ops_root_ref, circuit_edge_type="sub_node_of")

        for c_uri in conflicts_list:
            _bind_ops_edge(
                bridge,
                "guards_reachability_of",
                conflict_queue_ref,
                c_uri,
                circuit_edge_type="calls",
            )

        if hasattr(bridge, "persist_connector_registry") and callable(
            bridge.persist_connector_registry
        ):
            bridge.persist_connector_registry()

        return {
            "budget_ref": budget_ref,
            "wave_queue_ref": wave_queue_ref,
            "conflict_queue_ref": conflict_queue_ref,
            "chronology_ref": chronology_ref,
        }

    def check_and_escalate_if_overrun(
        self,
        bridge: Any,
        backend: Any,
        *,
        turns_elapsed: int,
        solved_node_refs: Sequence[str],
        open_node_refs: Sequence[str],
        target_ref: str = "@rcg/input_analysis/overview",
        delivery_liaison: Optional[DeliveryLiaison] = None,
        logistics_bus: Any = None,
        reason: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Escalate solved-vs-open refs to M5 via DeliveryLiaison when turns_elapsed > total_budget."""
        budget_rec = _deref_node(bridge, "@rcg/ops/budget") if bridge is not None else None
        if isinstance(budget_rec, dict) and "eta_build" in budget_rec:
            eta_build = float(budget_rec.get("eta_build", 0.0))
            eta_debug = float(budget_rec.get("eta_debug", 0.0))
            buffer = float(budget_rec.get("buffer", 0.0))
        else:
            eta_build = float(self._hidden_budget_ledger.get("eta_build", 0.0))
            eta_debug = float(self._hidden_budget_ledger.get("eta_debug", 0.0))
            buffer = float(self._hidden_budget_ledger.get("buffer", 0.0))

        self._hidden_budget_ledger["turns_elapsed"] = int(turns_elapsed)
        total_budget = round(eta_build + eta_debug + buffer, 4)

        if int(turns_elapsed) <= total_budget:
            return None

        # Partition solved vs open deterministically: open/conflicted wins on overlap
        all_records = _collect_all_node_records(bridge) if bridge is not None else {}
        all_edges = _collect_edges(bridge) if bridge is not None else []

        open_set = set(str(r) for r in open_node_refs if r)
        final_open: List[str] = list(dict.fromkeys(str(r) for r in open_node_refs if r))
        final_solved: List[str] = []
        for s_ref in dict.fromkeys(str(r) for r in solved_node_refs if r):
            rec = all_records.get(s_ref)
            if rec is None and bridge is not None:
                rec = _deref_node(bridge, s_ref)
            if rec is None and bridge is not None:
                raise ReferenceOnlyViolationError(
                    f"Unregistered solved_node_ref in Hub: {s_ref}",
                    violation_code=UNREGISTERED_RCG_REF,
                    offending_field="solved_node_refs",
                    offending_value_preview=s_ref,
                    sender_module="operations_coordinating",
                    receiver_module="final_delivery",
                )
            has_conflict = rec is not None and _is_node_conflicted(s_ref, rec, all_edges)
            if s_ref in open_set or has_conflict:
                if s_ref not in open_set:
                    open_set.add(s_ref)
                    final_open.append(s_ref)
            else:
                final_solved.append(s_ref)

        for o_ref in final_open:
            if bridge is not None and _deref_node(bridge, o_ref) is None:
                raise ReferenceOnlyViolationError(
                    f"Unregistered open_node_ref in Hub: {o_ref}",
                    violation_code=UNREGISTERED_RCG_REF,
                    offending_field="open_node_refs",
                    offending_value_preview=o_ref,
                    sender_module="operations_coordinating",
                    receiver_module="final_delivery",
                )

        self._hidden_budget_ledger["overrun_escalated"] = True
        eff_reason = reason.strip() or (
            f"Turn budget overrun ({turns_elapsed} > {total_budget:.2f}); "
            f"solved={len(final_solved)}, open={len(final_open)}."
        )

        # Write-Before-Send: update @rcg/ops/budget and commit @rcg/ops/escalation
        budget_update = {
            "kind": "ops_budget",
            "eta_restricted": True,
            "eta_build": eta_build,
            "eta_debug": eta_debug,
            "buffer": buffer,
            "total_budget": total_budget,
            "turns_elapsed": int(turns_elapsed),
            "overrun_flag": True,
            "overrun_escalated": True,
        }
        _commit_ops_node(bridge, "@rcg/ops/budget", budget_update, backend=None, encode_rcg2=False)

        escalation_ref = "@rcg/ops/escalation"
        escalation_payload = {
            "kind": "ops_escalation",
            "turns_elapsed": int(turns_elapsed),
            "total_budget": total_budget,
            "solved_node_refs": final_solved,
            "open_node_refs": final_open,
            "reason": eff_reason,
        }
        _commit_ops_node(
            bridge,
            escalation_ref,
            escalation_payload,
            backend=backend,
            encode_rcg2=True,
        )

        for o_ref in final_open:
            _bind_ops_edge(
                bridge,
                "guards_reachability_of",
                escalation_ref,
                o_ref,
                circuit_edge_type="calls",
            )
        for s_ref in final_solved:
            _bind_ops_edge(
                bridge,
                "verifies_contract",
                escalation_ref,
                s_ref,
                circuit_edge_type="verifies",
            )

        if hasattr(bridge, "persist_connector_registry") and callable(
            bridge.persist_connector_registry
        ):
            bridge.persist_connector_registry()

        eff_liaison = delivery_liaison if delivery_liaison is not None else self.delivery_liaison
        dispatched = eff_liaison.dispatch_m5_reference_envelope(
            bridge=bridge,
            backend=backend,
            target_ref=target_ref,
            settled_refs=final_solved,
            open_refs=final_open,
            control_ref=escalation_ref,
            logistics_bus=logistics_bus,
            intent="assemble_delivery",
        )

        return {
            "overrun_escalated": True,
            "turns_elapsed": int(turns_elapsed),
            "total_budget": float(total_budget),
            "solved_node_refs": final_solved,
            "open_node_refs": final_open,
            "escalation_ref": escalation_ref,
            "envelope": dispatched["envelope"],
            "dispatched": dispatched,
        }


__all__ = ["M2OperationsCoordinatingModule"]
