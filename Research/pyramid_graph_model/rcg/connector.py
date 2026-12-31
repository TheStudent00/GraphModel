"""Shared Reflective Call Graph (RCG) connector archetypes, compact bindings, and operator hooks.

Implements `reflective_call_graph.connector` (`[0_5_0_1]`):
- Separates shared `@rcg/connector/<archetype_slug>` `RCGConnector` specifications
  (semantic rule, transformation contract, 7-axis certainty profile, and
  `ConnectorOperatorHook`) from ultra-compact `__slots__` `ConnectorBinding` records
  so large Line-Node and multi-module Reflective Call Graph circuits avoid O(|E|)
  metadata duplication.
- Bridges `ConnectorOperatorHook` to `[0_0_0]` learned latent translators and `[0_2_0]`
  sparse online plasticity with exact inert-identity (`x + g * delta(x)`) and
  zero-parameter `scalar_gain` / `residual_blend` fallbacks when unattached.
- Provides `RCGConnectorRegistry` with O(1) adjacency indexing, Pillar 1 incident-edge
  duck-type lookups (`get_incident_edges`, `lookup_bindings_for_uri`, `get_edges`,
  `edges_for`), 2D/3D Pyramid establishment, `[0_5_0_3]` 7-axis mechanical certainty
  evaluation, `ActiveRCGCircuit` projection/import, and deterministic `RCG 1` JSON persistence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .certainty import (
    MultiAxisInputCertainty,
    certainty_to_attention_gain,
    evaluate_multi_axis_input_certainty,
)

if TYPE_CHECKING:
    from .active_circuit import ActiveRCGCircuit
    from Research.pyramid_graph_model.rcg_line_relational_graph import RCGLineRelationalGraph
else:
    try:
        from .active_circuit import ActiveRCGCircuit
    except ImportError:  # pragma: no cover - compat fallback
        try:
            from Research.proto_graph_model.active_rcg_circuit import ActiveRCGCircuit
        except ImportError:  # pragma: no cover - standalone fallback
            ActiveRCGCircuit = Any  # type: ignore[misc, assignment]

    try:
        from Research.pyramid_graph_model.rcg_line_relational_graph import (
            RCGLineRelationalGraph,
        )
    except ImportError:  # pragma: no cover - compat fallback
        try:
            from rcg_line_relational_graph import (  # type: ignore[import-not-found]
                RCGLineRelationalGraph,
            )
        except ImportError:  # pragma: no cover - standalone fallback
            RCGLineRelationalGraph = Any  # type: ignore[misc, assignment]


VALID_EDGE_TYPES: Tuple[str, ...] = (
    "calls",
    "sub_node_of",
    "co_node_of",
    "verifies",
    "falsifies",
)

__all__ = [
    "VALID_EDGE_TYPES",
    "_cosine_similarity",
    "ConnectorOperatorHook",
    "RCGConnector",
    "ConnectorBinding",
    "_build_default_archetypes",
    "RCGConnectorRegistry",
]


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors safely."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(float(a) * float(a) for a in vec_a))
    norm_b = math.sqrt(sum(float(b) * float(b) for b in vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass
class ConnectorOperatorHook:
    """Serialization-safe operator slot supporting zero-param gain, inert-identity, or learned operators.

    Bridges `[0_0_0]` learned latent translators and `[0_2_0]` online plasticity updates
    onto a shared `RCGConnector` archetype. When unattached (`_custom_fn is None`),
    `inert_identity` / `residual_delta` modes preserve exact `x + g * 0 = x` identity,
    `residual_blend` interpolates `d + clamp(g) * (s - d)`, and `scalar_gain` scales by
    `default_gain * binding_weight * attention_gain`.
    """

    mode: str = "scalar_gain"
    default_gain: float = 1.0
    rank: int = 0
    weight_ref: str = ""
    _custom_fn: Optional[Callable[..., List[float]]] = field(
        default=None, repr=False, compare=False
    )

    def attach_learned_operator(
        self,
        fn: Callable[..., List[float]],
        weight_ref: str = "",
        rank: int = 8,
    ) -> None:
        """Attach a runtime learned relational operator shared across all archetype bindings."""
        self._custom_fn = fn
        self.weight_ref = str(weight_ref)
        self.rank = int(rank)
        if self.mode == "scalar_gain":
            self.mode = "learned_operator"

    def detach_learned_operator(self) -> None:
        """Detach any runtime callable while preserving serializable provenance metadata."""
        self._custom_fn = None
        if self.mode == "learned_operator":
            self.mode = "scalar_gain"

    def forward_latent(
        self,
        src_vec: Sequence[float],
        dst_vec: Optional[Sequence[float]] = None,
        *,
        binding_weight: float = 1.0,
        attention_gain: float = 1.0,
    ) -> List[float]:
        """Transport a source latent vector through the shared connector operator."""
        eff_gain = float(self.default_gain) * float(binding_weight) * float(attention_gain)

        if self._custom_fn is not None:
            result = self._custom_fn(src_vec, dst_vec, binding_weight, attention_gain)
            if self.mode == "residual_delta":
                return [
                    round(float(x) + eff_gain * float(dx), 6)
                    for x, dx in zip(src_vec, result)
                ]
            return [round(float(v), 6) for v in result]

        if self.mode in ("inert_identity", "residual_delta"):
            # Unattached residual hook: delta(x) == 0 -> exact x + g * 0 = x identity.
            return [round(float(s), 6) for s in src_vec]

        if self.mode == "residual_blend" and dst_vec is not None:
            blend = max(0.0, min(1.0, eff_gain))
            return [
                round((1.0 - blend) * float(d) + blend * float(s), 6)
                for s, d in zip(src_vec, dst_vec)
            ]

        return [round(eff_gain * float(s), 6) for s in src_vec]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize operator metadata without leaking runtime callables."""
        return {
            "mode": str(self.mode),
            "default_gain": float(self.default_gain),
            "rank": int(self.rank),
            "weight_ref": str(self.weight_ref),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConnectorOperatorHook":
        """Restore operator metadata from a serialized dictionary."""
        return cls(
            mode=str(data.get("mode", "scalar_gain")),
            default_gain=float(data.get("default_gain", 1.0)),
            rank=int(data.get("rank", 0)),
            weight_ref=str(data.get("weight_ref", "")),
        )


@dataclass
class RCGConnector:
    """First-class shared relational archetype stored once per connector kind."""

    connector_id: str
    archetype_slug: str
    circuit_edge_type: str
    semantic_rule: str
    transformation_contract: str
    default_source_kind: str
    base_certainty_profile: Dict[str, Any] = field(default_factory=dict)
    operator_slot: ConnectorOperatorHook = field(default_factory=ConnectorOperatorHook)

    def __post_init__(self) -> None:
        if self.circuit_edge_type not in VALID_EDGE_TYPES:
            raise ValueError(
                f"Invalid circuit_edge_type={self.circuit_edge_type!r}; "
                f"expected one of {VALID_EDGE_TYPES}"
            )
        expected_prefix = "@rcg/connector/"
        if not self.connector_id.startswith(expected_prefix):
            self.connector_id = f"{expected_prefix}{self.archetype_slug}"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize full archetype definition once for registry storage."""
        return {
            "connector_id": self.connector_id,
            "archetype_slug": self.archetype_slug,
            "circuit_edge_type": self.circuit_edge_type,
            "semantic_rule": self.semantic_rule,
            "transformation_contract": self.transformation_contract,
            "default_source_kind": self.default_source_kind,
            "base_certainty_profile": dict(self.base_certainty_profile),
            "operator_slot": self.operator_slot.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RCGConnector":
        """Reconstruct a shared RCGConnector archetype from a JSON dictionary."""
        return cls(
            connector_id=str(data["connector_id"]),
            archetype_slug=str(data["archetype_slug"]),
            circuit_edge_type=str(data["circuit_edge_type"]),
            semantic_rule=str(data["semantic_rule"]),
            transformation_contract=str(data["transformation_contract"]),
            default_source_kind=str(data["default_source_kind"]),
            base_certainty_profile=dict(data.get("base_certainty_profile") or {}),
            operator_slot=ConnectorOperatorHook.from_dict(
                dict(data.get("operator_slot") or {})
            ),
        )


class ConnectorBinding:
    """Ultra-compact `__slots__` endpoint binding referencing a shared RCGConnector by ID."""

    __slots__ = (
        "connector_id",
        "src_node_id",
        "dst_node_id",
        "pyramid_weight",
        "commit_epoch",
        "instance_payload_ref",
    )

    def __init__(
        self,
        connector_id: str,
        src_node_id: str,
        dst_node_id: str,
        pyramid_weight: float = 1.0,
        commit_epoch: str = "",
        instance_payload_ref: str = "",
    ) -> None:
        self.connector_id = str(connector_id)
        self.src_node_id = str(src_node_id)
        self.dst_node_id = str(dst_node_id)
        self.pyramid_weight = round(float(pyramid_weight), 6)
        self.commit_epoch = str(commit_epoch)
        self.instance_payload_ref = str(instance_payload_ref)

    def key(self) -> Tuple[str, str, str]:
        """Return deduplication key `(connector_id, src_node_id, dst_node_id)`."""
        return (self.connector_id, self.src_node_id, self.dst_node_id)

    def to_compact_row(
        self,
        connector_to_idx: Dict[str, int],
        node_to_idx: Dict[str, int],
    ) -> List[Any]:
        """Encode binding as a compact interned row without duplicated strings."""
        row: List[Any] = [
            connector_to_idx[self.connector_id],
            node_to_idx[self.src_node_id],
            node_to_idx[self.dst_node_id],
            round(self.pyramid_weight, 6),
        ]
        if self.commit_epoch or self.instance_payload_ref:
            row.append(self.commit_epoch)
        if self.instance_payload_ref:
            row.append(self.instance_payload_ref)
        return row

    def to_dict(self) -> Dict[str, Any]:
        """Serialize binding as a lightweight dictionary."""
        return {
            "connector_id": self.connector_id,
            "src_node_id": self.src_node_id,
            "dst_node_id": self.dst_node_id,
            "pyramid_weight": self.pyramid_weight,
            "commit_epoch": self.commit_epoch,
            "instance_payload_ref": self.instance_payload_ref,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConnectorBinding":
        """Deserialize a ConnectorBinding from dictionary form."""
        return cls(
            connector_id=str(data["connector_id"]),
            src_node_id=str(data["src_node_id"]),
            dst_node_id=str(data["dst_node_id"]),
            pyramid_weight=float(data.get("pyramid_weight", 1.0)),
            commit_epoch=str(data.get("commit_epoch", "")),
            instance_payload_ref=str(data.get("instance_payload_ref", "")),
        )

    def __repr__(self) -> str:
        return (
            f"ConnectorBinding(connector_id={self.connector_id!r}, "
            f"src_node_id={self.src_node_id!r}, dst_node_id={self.dst_node_id!r}, "
            f"pyramid_weight={self.pyramid_weight!r})"
        )


def _build_default_archetypes() -> List[RCGConnector]:
    """Build the canonical built-in RCGConnector archetypes for the Reflective Call Graph."""
    specs: List[Tuple[str, str, str, str, str, Dict[str, Any], float]] = [
        (
            "guards_reachability_of",
            "calls",
            "Enclosing guard predicate controls whether downstream block execution can reach target node or line.",
            "premise_guard -> gated_block_reachability",
            "spec_axiom",
            {
                "direct_u": 0.95,
                "assoc_hop_decay": 0.90,
                "scope_mode": "VERIFIED_LOCAL_SCOPE",
                "polarity_tier": "CONSTRUCTIVE_PRESCRIPTION",
                "is_spec_locked": True,
            },
            1.0,
        ),
        (
            "shadows_reachability_of",
            "falsifies",
            "Broad upstream branch predicate intercepts inputs intended for downstream guarded branch, creating dead-code shadow conflict.",
            "overbroad_guard -> shadowed_branch_veto",
            "negative_constraint",
            {
                "direct_u": 0.98,
                "assoc_hop_decay": 0.95,
                "scope_mode": "VERIFIED_LOCAL_SCOPE",
                "polarity_tier": "HARD_VETO_ONLY",
                "solver_refuted": True,
            },
            1.0,
        ),
        (
            "defines_to_uses_var",
            "calls",
            "Producer statement binds a named value or symbol consumed by downstream expression or call site.",
            "producer_def_symbol -> consumer_use_site",
            "conode_contract",
            {
                "direct_u": 0.85,
                "assoc_hop_decay": 0.88,
                "scope_mode": "COMPATIBLE_NEIGHBOR_SCOPE",
                "polarity_tier": "CONSTRUCTIVE_PRESCRIPTION",
            },
            1.0,
        ),
        (
            "produces_input_for_conode",
            "co_node_of",
            "Upstream co-node supplies structured outputs, type invariants, and preconditions consumed by downstream co-node.",
            "producer_output_shape -> consumer_input_contract",
            "conode_contract",
            {
                "direct_u": 0.82,
                "assoc_hop_decay": 0.86,
                "scope_mode": "COMPATIBLE_NEIGHBOR_SCOPE",
                "polarity_tier": "CONSTRUCTIVE_PRESCRIPTION",
            },
            1.0,
        ),
        (
            "overrides_local_scope_of",
            "falsifies",
            "Local node contract explicitly excludes or overrides a general prior rule for this focal node scope.",
            "local_node_axiom -> overrides_general_prior",
            "negative_constraint",
            {
                "direct_u": 0.95,
                "assoc_hop_decay": 0.92,
                "scope_mode": "LOCAL_CONTRACT_OVERRIDDEN",
                "polarity_tier": "HARD_VETO_ONLY",
            },
            0.25,
        ),
        (
            "missing_delegation_to",
            "calls",
            "Control path terminates or returns without invoking a required 1-hop helper sub_node contract.",
            "early_return_site -> missing_required_subnode_call",
            "lab_counterexample",
            {
                "direct_u": 1.0,
                "assoc_hop_decay": 0.95,
                "scope_mode": "VERIFIED_LOCAL_SCOPE",
                "polarity_tier": "FALSIFYING_COUNTEREXAMPLE_VETO",
                "verified_rung0": True,
            },
            1.0,
        ),
        (
            "falsifies_candidate",
            "falsifies",
            "Refuting witness or solver veto invalidates candidate implementation structure at target node.",
            "refuting_witness -> candidate_falsification_veto",
            "negative_constraint",
            {
                "direct_u": 0.98,
                "assoc_hop_decay": 0.95,
                "scope_mode": "VERIFIED_LOCAL_SCOPE",
                "polarity_tier": "HARD_VETO_ONLY",
                "solver_refuted": True,
            },
            1.0,
        ),
        (
            "verifies_contract",
            "verifies",
            "Deterministic solver proof or Rung-0 lab check establishes constructive contract compliance for target node.",
            "verified_evidence -> constructive_contract_promotion",
            "solver_proven_solution",
            {
                "direct_u": 1.0,
                "assoc_hop_decay": 0.95,
                "scope_mode": "VERIFIED_LOCAL_SCOPE",
                "polarity_tier": "CONSTRUCTIVE_PRESCRIPTION",
                "is_solver_proven": True,
                "is_exhaustive_proof": True,
            },
            1.2,
        ),
        (
            "sub_node_of",
            "sub_node_of",
            "Structural decomposition linking an atomic line or sub_node unit into its enclosing super_node scope.",
            "atomic_sub_node -> enclosing_super_node_frame",
            "partial_sub_node",
            {
                "direct_u": 0.78,
                "assoc_hop_decay": 0.92,
                "scope_mode": "VERIFIED_LOCAL_SCOPE",
                "polarity_tier": "ADVISORY_HYPOTHESIS",
            },
            1.0,
        ),
        (
            "fault_converges_on",
            "falsifies",
            "Dynamic trace divergence and static structural witnesses converge on target culprit line or node.",
            "trace_and_static_witnesses -> culprit_localization",
            "lab_counterexample",
            {
                "direct_u": 1.0,
                "assoc_hop_decay": 0.95,
                "scope_mode": "VERIFIED_LOCAL_SCOPE",
                "polarity_tier": "FALSIFYING_COUNTEREXAMPLE_VETO",
                "verified_rung0": True,
            },
            1.1,
        ),
        (
            "co_node_of",
            "co_node_of",
            "Peer sibling relationship linking co-nodes that collaborate under the same enclosing super_node boundary.",
            "peer_co_node -> sibling_co_node_scope",
            "conode_contract",
            {
                "direct_u": 0.82,
                "assoc_hop_decay": 0.88,
                "scope_mode": "COMPATIBLE_NEIGHBOR_SCOPE",
                "polarity_tier": "CONSTRUCTIVE_PRESCRIPTION",
            },
            1.0,
        ),
        (
            "specifies",
            "verifies",
            "Locked specification or analysis node prescribes structural and behavioral invariants for target node.",
            "spec_node_contract -> target_node_invariant",
            "spec_axiom",
            {
                "direct_u": 0.95,
                "assoc_hop_decay": 0.92,
                "scope_mode": "VERIFIED_LOCAL_SCOPE",
                "polarity_tier": "CONSTRUCTIVE_PRESCRIPTION",
                "is_spec_locked": True,
            },
            1.0,
        ),
        (
            "data_for",
            "calls",
            "Source data node or worked example provides typed inputs and oracle shapes consumed by target node.",
            "source_data_shape -> target_node_consumption",
            "conode_contract",
            {
                "direct_u": 0.85,
                "assoc_hop_decay": 0.88,
                "scope_mode": "COMPATIBLE_NEIGHBOR_SCOPE",
                "polarity_tier": "CONSTRUCTIVE_PRESCRIPTION",
            },
            1.0,
        ),
        (
            "depends_on",
            "calls",
            "Source node requires target callee or prerequisite interface contract during execution or ontology settlement.",
            "dependent_node -> prerequisite_interface",
            "conode_contract",
            {
                "direct_u": 0.85,
                "assoc_hop_decay": 0.88,
                "scope_mode": "COMPATIBLE_NEIGHBOR_SCOPE",
                "polarity_tier": "CONSTRUCTIVE_PRESCRIPTION",
            },
            1.0,
        ),
        (
            "shared_interface",
            "co_node_of",
            "Co-nodes share an explicit producer/consumer type and signature contract agreed during ontology settlement.",
            "producer_interface -> consumer_interface",
            "conode_contract",
            {
                "direct_u": 0.86,
                "assoc_hop_decay": 0.90,
                "scope_mode": "COMPATIBLE_NEIGHBOR_SCOPE",
                "polarity_tier": "CONSTRUCTIVE_PRESCRIPTION",
            },
            1.0,
        ),
        (
            "m3b_vs_m3c_conflict",
            "falsifies",
            "First-class epistemic conflict linking a candidate implementation node and test node on a non-crashing discrepancy.",
            "candidate_behavior -> disputed_test_expectation",
            "lab_counterexample",
            {
                "direct_u": 0.92,
                "assoc_hop_decay": 0.94,
                "scope_mode": "VERIFIED_LOCAL_SCOPE",
                "polarity_tier": "FALSIFYING_COUNTEREXAMPLE_VETO",
            },
            1.0,
        ),
        (
            "conflict_m3b_vs_m3c",
            "falsifies",
            "First-class epistemic conflict linking a candidate implementation node and test node on a non-crashing discrepancy.",
            "candidate_behavior -> disputed_test_expectation",
            "lab_counterexample",
            {
                "direct_u": 0.92,
                "assoc_hop_decay": 0.94,
                "scope_mode": "VERIFIED_LOCAL_SCOPE",
                "polarity_tier": "FALSIFYING_COUNTEREXAMPLE_VETO",
            },
            1.0,
        ),
        (
            "blames_sub_node",
            "falsifies",
            "Deterministic laboratory verification attributes a failing witness or trace divergence to a culprit sub_node.",
            "failing_verification_witness -> culprit_sub_node",
            "lab_counterexample",
            {
                "direct_u": 1.0,
                "assoc_hop_decay": 0.95,
                "scope_mode": "VERIFIED_LOCAL_SCOPE",
                "polarity_tier": "FALSIFYING_COUNTEREXAMPLE_VETO",
                "verified_rung0": True,
            },
            1.1,
        ),
        (
            "falsified_by",
            "falsifies",
            "Marks a retracted or contradicted candidate node as refuted by an authoritative witness.",
            "refuted_candidate -> falsifying_witness_record",
            "negative_constraint",
            {
                "direct_u": 0.98,
                "assoc_hop_decay": 0.95,
                "scope_mode": "VERIFIED_LOCAL_SCOPE",
                "polarity_tier": "HARD_VETO_ONLY",
                "solver_refuted": True,
            },
            1.0,
        ),
        (
            "glosses",
            "co_node_of",
            "Links a glossary or explanatory note node to the target symbol or concept it clarifies without overriding specs.",
            "glossary_entry -> annotated_target_node",
            "partial_sub_node",
            {
                "direct_u": 0.78,
                "assoc_hop_decay": 0.85,
                "scope_mode": "COMPATIBLE_NEIGHBOR_SCOPE",
                "polarity_tier": "ADVISORY_HYPOTHESIS",
            },
            0.9,
        ),
        (
            "derived_from",
            "sub_node_of",
            "Records provenance lineage from a derived artifact or refined node back to its parent source node.",
            "derived_artifact -> parent_source_node",
            "conode_contract",
            {
                "direct_u": 0.84,
                "assoc_hop_decay": 0.90,
                "scope_mode": "COMPATIBLE_NEIGHBOR_SCOPE",
                "polarity_tier": "CONSTRUCTIVE_PRESCRIPTION",
            },
            1.0,
        ),
    ]
    return [
        RCGConnector(
            connector_id=f"@rcg/connector/{slug}",
            archetype_slug=slug,
            circuit_edge_type=edge_type,
            semantic_rule=semantic_rule,
            transformation_contract=contract,
            default_source_kind=source_kind,
            base_certainty_profile=profile,
            operator_slot=ConnectorOperatorHook(mode="scalar_gain", default_gain=gain),
        )
        for slug, edge_type, semantic_rule, contract, source_kind, profile, gain in specs
    ]


class RCGConnectorRegistry:
    """Registry storing shared RCGConnector archetypes once and compact bindings with O(1) indices."""

    def __init__(self) -> None:
        self.connectors: Dict[str, RCGConnector] = {}
        self.bindings: List[ConnectorBinding] = []
        self._binding_key_idx: Dict[Tuple[str, str, str], int] = {}
        self._out_idx: Dict[str, List[int]] = {}
        self._in_idx: Dict[str, List[int]] = {}

    @classmethod
    def with_default_archetypes(cls) -> "RCGConnectorRegistry":
        """Create a registry pre-populated with all canonical RCGConnector archetypes."""
        reg = cls()
        for conn in _build_default_archetypes():
            reg.register_connector(conn)
        return reg

    def register_connector(self, connector: RCGConnector) -> RCGConnector:
        """Register or update a shared RCGConnector archetype."""
        self.connectors[connector.connector_id] = connector
        return connector

    def resolve_connector_id(self, connector_id_or_slug: str) -> str:
        """Normalize a slug or full connector ID into `@rcg/connector/<slug>`."""
        raw = str(connector_id_or_slug).strip()
        if raw.startswith("@rcg/connector/"):
            return raw
        return f"@rcg/connector/{raw}"

    def get_connector(self, connector_id_or_slug: str) -> RCGConnector:
        """Retrieve a registered shared RCGConnector by ID or archetype slug."""
        cid = self.resolve_connector_id(connector_id_or_slug)
        if cid not in self.connectors:
            raise KeyError(f"Unknown RCGConnector archetype: {cid}")
        return self.connectors[cid]

    def bind(
        self,
        connector_id_or_slug: str,
        src_node_id: str,
        dst_node_id: str,
        *,
        pyramid_weight: float = 1.0,
        commit_epoch: str = "",
        instance_payload_ref: str = "",
    ) -> ConnectorBinding:
        """Create or update a deduplicated ConnectorBinding between two nodes."""
        cid = self.resolve_connector_id(connector_id_or_slug)
        if cid not in self.connectors:
            raise KeyError(f"Cannot bind unregistered RCGConnector archetype: {cid}")
        src = str(src_node_id)
        dst = str(dst_node_id)
        key = (cid, src, dst)
        existing_idx = self._binding_key_idx.get(key)
        if existing_idx is not None:
            b = self.bindings[existing_idx]
            b.pyramid_weight = round(float(pyramid_weight), 6)
            if commit_epoch:
                b.commit_epoch = str(commit_epoch)
            if instance_payload_ref:
                b.instance_payload_ref = str(instance_payload_ref)
            return b

        binding = ConnectorBinding(
            connector_id=cid,
            src_node_id=src,
            dst_node_id=dst,
            pyramid_weight=pyramid_weight,
            commit_epoch=commit_epoch,
            instance_payload_ref=instance_payload_ref,
        )
        idx = len(self.bindings)
        self.bindings.append(binding)
        self._binding_key_idx[key] = idx
        self._out_idx.setdefault(src, []).append(idx)
        self._in_idx.setdefault(dst, []).append(idx)
        return binding

    def outgoing(self, node_id: str) -> List[ConnectorBinding]:
        """Return all outgoing bindings from `node_id` in O(deg_out) time."""
        return [self.bindings[i] for i in self._out_idx.get(str(node_id), ())]

    def incoming(self, node_id: str) -> List[ConnectorBinding]:
        """Return all incoming bindings into `node_id` in O(deg_in) time."""
        return [self.bindings[i] for i in self._in_idx.get(str(node_id), ())]

    def _binding_to_edge_dict(self, binding: ConnectorBinding) -> Dict[str, Any]:
        """Project a ConnectorBinding into a Pillar 1 neighborhood edge dict."""
        conn = self.connectors.get(binding.connector_id)
        if conn is not None:
            relation = conn.archetype_slug
            edge_type = conn.circuit_edge_type
            prof = conn.base_certainty_profile
            base_u = float(prof.get("direct_u", 1.0))
        else:
            prefix = "@rcg/connector/"
            relation = (
                binding.connector_id[len(prefix) :]
                if binding.connector_id.startswith(prefix)
                else binding.connector_id
            )
            edge_type = ""
            prof = {}
            base_u = 1.0

        certainty_u = round(
            max(0.0, min(1.0, base_u * max(0.0, float(binding.pyramid_weight)))),
            6,
        )
        is_falsified = bool(prof.get("solver_refuted", False)) or edge_type == "falsifies"
        gain_pkt = certainty_to_attention_gain(
            certainty_u,
            direct_u=base_u,
            scope_tier=str(prof.get("scope_mode", "VERIFIED_LOCAL_SCOPE")),
            polarity_tier=str(prof.get("polarity_tier", "CONSTRUCTIVE_PRESCRIPTION")),
            falsified=is_falsified,
            refuted_prior=bool(prof.get("solver_refuted", False)),
            verified_rung0=bool(prof.get("verified_rung0", False)),
        )
        attention_gain = (
            float(gain_pkt.get("gain", 1.0))
            if isinstance(gain_pkt, dict)
            else float(gain_pkt)
        )
        return {
            "binding_id": f"{binding.connector_id}:{binding.src_node_id}->{binding.dst_node_id}",
            "connector_id": binding.connector_id,
            "relation": relation,
            "circuit_edge_type": edge_type,
            "source": binding.src_node_id,
            "target": binding.dst_node_id,
            "from_ref": binding.src_node_id,
            "to_ref": binding.dst_node_id,
            "certainty_u": certainty_u,
            "attention_gain": round(attention_gain, 6),
            "pyramid_weight": binding.pyramid_weight,
            "commit_epoch": binding.commit_epoch,
            "instance_payload_ref": binding.instance_payload_ref,
        }

    def get_incident_edges(self, uri: str) -> List[Dict[str, Any]]:
        """Return all incident edge dicts for `uri` (outgoing + incoming, deduplicated)."""
        target = str(uri)
        seen: Set[int] = set()
        edges: List[Dict[str, Any]] = []
        for idx in self._out_idx.get(target, ()):
            if idx not in seen:
                seen.add(idx)
                edges.append(self._binding_to_edge_dict(self.bindings[idx]))
        for idx in self._in_idx.get(target, ()):
            if idx not in seen:
                seen.add(idx)
                edges.append(self._binding_to_edge_dict(self.bindings[idx]))
        return edges

    def lookup_bindings_for_uri(self, uri: str) -> List[Dict[str, Any]]:
        """Pillar 1 duck-type alias returning incident edge dicts for `uri`."""
        return self.get_incident_edges(uri)

    def get_edges(self, uri: str) -> List[Dict[str, Any]]:
        """Pillar 1 duck-type alias returning incident edge dicts for `uri`."""
        return self.get_incident_edges(uri)

    def edges_for(self, uri: str) -> List[Dict[str, Any]]:
        """Pillar 1 duck-type alias returning incident edge dicts for `uri`."""
        return self.get_incident_edges(uri)

    def _to_shared_wire_payload(self) -> Dict[str, Any]:
        """Build deduplicated wire representation using shared archetype table and interned nodes."""
        used_connector_ids = sorted(
            set(self.connectors.keys()) | {b.connector_id for b in self.bindings}
        )
        connector_to_idx = {cid: idx for idx, cid in enumerate(used_connector_ids)}

        node_set: Set[str] = set()
        for b in self.bindings:
            node_set.add(b.src_node_id)
            node_set.add(b.dst_node_id)
        node_ids = sorted(node_set)
        node_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}

        return {
            "connectors": [
                self.connectors[cid].to_dict()
                for cid in used_connector_ids
                if cid in self.connectors
            ],
            "node_ids": node_ids,
            "bindings": [
                b.to_compact_row(connector_to_idx, node_to_idx)
                for b in self.bindings
            ],
        }

    def measure_space_efficiency(self) -> Dict[str, Any]:
        """Compare naive per-node embedded edge dicts against shared RCGConnector storage."""
        naive_per_node: Dict[str, List[Dict[str, Any]]] = {}
        for b in self.bindings:
            conn = self.connectors[b.connector_id]
            embedded_edge = {
                "connector_id": conn.connector_id,
                "archetype_slug": conn.archetype_slug,
                "circuit_edge_type": conn.circuit_edge_type,
                "semantic_rule": conn.semantic_rule,
                "transformation_contract": conn.transformation_contract,
                "default_source_kind": conn.default_source_kind,
                "base_certainty_profile": conn.base_certainty_profile,
                "operator_slot": conn.operator_slot.to_dict(),
                "src_node_id": b.src_node_id,
                "dst_node_id": b.dst_node_id,
                "pyramid_weight": b.pyramid_weight,
                "commit_epoch": b.commit_epoch,
                "instance_payload_ref": b.instance_payload_ref,
            }
            naive_per_node.setdefault(b.src_node_id, []).append(embedded_edge)

        naive_json = json.dumps(naive_per_node, separators=(",", ":"), sort_keys=True)
        shared_json = json.dumps(
            self._to_shared_wire_payload(), separators=(",", ":"), sort_keys=True
        )
        naive_bytes = len(naive_json.encode("utf-8"))
        shared_bytes = len(shared_json.encode("utf-8"))
        bytes_saved = max(0, naive_bytes - shared_bytes)
        ratio = round(bytes_saved / naive_bytes, 6) if naive_bytes > 0 else 0.0
        return {
            "naive_embedded_bytes": naive_bytes,
            "shared_connector_bytes": shared_bytes,
            "bytes_saved": bytes_saved,
            "reduction_ratio": ratio,
            "num_connectors": len(self.connectors),
            "num_bindings": len(self.bindings),
        }

    def establish_connectors_from_pyramid(
        self,
        pyramid_result_or_pairs: Any,
        *,
        src_node_ids: Sequence[str],
        dst_node_ids: Sequence[str],
        default_archetype: str = "produces_input_for_conode",
        commit_epoch: str = "",
        min_weight: float = 0.05,
    ) -> List[ConnectorBinding]:
        """Instantiate or update ConnectorBindings from 2D/3D Pyramid scores or grid handles."""
        created: List[ConnectorBinding] = []
        src_list = [str(s) for s in src_node_ids]
        dst_list = [str(d) for d in dst_node_ids]
        threshold = float(min_weight)

        # Case 1: Explicit (i, j, score[, archetype]) interaction pairs
        if isinstance(pyramid_result_or_pairs, (list, tuple)):
            for item in pyramid_result_or_pairs:
                if not isinstance(item, (list, tuple)) or len(item) < 3:
                    continue
                i_raw, j_raw, score_raw = item[0], item[1], float(item[2])
                src_id = src_list[int(i_raw)] if isinstance(i_raw, int) else str(i_raw)
                dst_id = dst_list[int(j_raw)] if isinstance(j_raw, int) else str(j_raw)
                arch = str(item[3]) if len(item) >= 4 else default_archetype
                if score_raw < threshold:
                    continue
                created.append(
                    self.bind(
                        arch,
                        src_id,
                        dst_id,
                        pyramid_weight=score_raw,
                        commit_epoch=commit_epoch,
                    )
                )
            return created

        # Case 2: LosslessPyramidResult-like object with z0_grid_handles / leaf_handles / relevance_gains
        handles_raw = getattr(pyramid_result_or_pairs, "z0_grid_handles", None)
        if handles_raw is None:
            handles_raw = getattr(pyramid_result_or_pairs, "leaf_handles", None) or []
        gains_raw = getattr(pyramid_result_or_pairs, "relevance_gains", None) or {}

        sig_by_node: Dict[str, Sequence[float]] = {}
        gain_by_node: Dict[str, float] = {}

        if isinstance(handles_raw, dict):
            for nid, h in handles_raw.items():
                sig = getattr(h, "sig64", None)
                if sig is None and isinstance(h, dict):
                    sig = h.get("sig64")
                if sig is not None:
                    sig_by_node[str(nid)] = sig
                att = getattr(h, "attention_gain", None)
                if att is None and isinstance(h, dict):
                    att = h.get("attention_gain")
                if att is not None:
                    gain_by_node[str(nid)] = float(att)
        else:
            for idx, h in enumerate(handles_raw):
                nid = str(
                    getattr(h, "node_id", None)
                    or (h.get("node_id") if isinstance(h, dict) else "")
                    or ""
                )
                sig = getattr(h, "sig64", None)
                if sig is None and isinstance(h, dict):
                    sig = h.get("sig64")
                att = getattr(h, "attention_gain", None)
                if att is None and isinstance(h, dict):
                    att = h.get("attention_gain")
                if not nid and idx < len(src_list):
                    nid = src_list[idx]
                if nid and sig is not None:
                    sig_by_node[nid] = sig
                if nid and att is not None:
                    gain_by_node[nid] = float(att)

        if isinstance(gains_raw, dict):
            for k, v in gains_raw.items():
                if isinstance(k, tuple) and len(k) == 2:
                    src_k = src_list[k[0]] if isinstance(k[0], int) else str(k[0])
                    dst_k = dst_list[k[1]] if isinstance(k[1], int) else str(k[1])
                    score = float(v)
                    if score >= threshold:
                        created.append(
                            self.bind(
                                default_archetype,
                                src_k,
                                dst_k,
                                pyramid_weight=score,
                                commit_epoch=commit_epoch,
                            )
                        )
                else:
                    gain_by_node[str(k)] = float(v)
            if created:
                return created

        for s_id in src_list:
            s_sig = sig_by_node.get(s_id)
            s_gain = gain_by_node.get(s_id, 1.0)
            for d_id in dst_list:
                if s_id == d_id:
                    continue
                d_sig = sig_by_node.get(d_id)
                d_gain = gain_by_node.get(d_id, 1.0)
                if s_sig is not None and d_sig is not None:
                    cos = max(0.0, _cosine_similarity(s_sig, d_sig))
                    score = cos * math.sqrt(max(0.0, s_gain) * max(0.0, d_gain))
                else:
                    score = s_gain * d_gain
                if score < threshold:
                    continue
                created.append(
                    self.bind(
                        default_archetype,
                        s_id,
                        d_id,
                        pyramid_weight=score,
                        commit_epoch=commit_epoch,
                    )
                )
        return created

    def evaluate_binding_7axis_certainty(
        self,
        binding: ConnectorBinding,
        *,
        circuit: Optional[ActiveRCGCircuit] = None,
        current_commit_sha: str = "",
        upstream_mutated: bool = False,
        local_contract_overrides: bool = False,
        passed_checks: int = 0,
        total_checks: int = 0,
        active_contract_text: str = "",
        statement_text: str = "",
    ) -> MultiAxisInputCertainty:
        """Evaluate full 7-axis certainty for a binding coupled with its archetype profile."""
        conn = self.get_connector(binding.connector_id)
        prof = conn.base_certainty_profile
        scope_conflict = bool(
            local_contract_overrides
            or prof.get("scope_mode") == "LOCAL_CONTRACT_OVERRIDDEN"
            or conn.archetype_slug == "overrides_local_scope_of"
        )
        certainty = evaluate_multi_axis_input_certainty(
            conn.default_source_kind,
            source_node_id=binding.src_node_id,
            focal_node_id=binding.dst_node_id,
            circuit=circuit,
            passed_checks=passed_checks,
            total_checks=total_checks,
            verified_rung0=bool(prof.get("verified_rung0", False)),
            solver_refuted=bool(prof.get("solver_refuted", False)),
            is_spec_locked=bool(prof.get("is_spec_locked", False)),
            is_solver_proven=bool(prof.get("is_solver_proven", False)),
            is_stdlib_fact=bool(prof.get("is_stdlib_fact", False)),
            statement_text=statement_text or conn.semantic_rule,
            active_contract_text=active_contract_text,
            scope_override_conflict=scope_conflict,
            is_exhaustive_proof=bool(prof.get("is_exhaustive_proof", False)),
            evidence_commit_sha=binding.commit_epoch,
            current_commit_sha=current_commit_sha,
            upstream_contract_changed=upstream_mutated,
        )
        weight = max(0.0, float(binding.pyramid_weight))
        if weight != 1.0:
            certainty.attention_gain = round(certainty.attention_gain * weight, 4)
        return certainty

    def ingest_line_relational_graph(
        self,
        line_graph: RCGLineRelationalGraph,
        *,
        commit_epoch: str = "",
    ) -> int:
        """Ingest all line nodes and relational edges from an RCGLineRelationalGraph."""
        count = 0
        fn_node = str(line_graph.node_id)
        rel_map = {
            "data_flow_to": "defines_to_uses_var",
            "guards_reachability_of": "guards_reachability_of",
            "shadows_reachability_of": "shadows_reachability_of",
            "missing_delegation_to": "missing_delegation_to",
            "fault_converges_on": "fault_converges_on",
        }

        for lineno in sorted(line_graph.line_nodes.keys()):
            line_node_id = f"@rcg/line/{fn_node}/L{int(lineno)}"
            self.bind(
                "sub_node_of",
                line_node_id,
                fn_node,
                pyramid_weight=1.0,
                commit_epoch=commit_epoch,
            )
            count += 1

        for edge in line_graph.edges:
            arch = rel_map.get(edge.relation)
            if arch is None:
                cid = self.resolve_connector_id(edge.relation)
                arch = cid if cid in self.connectors else "defines_to_uses_var"
            src_id = (
                str(edge.src_id)
                if getattr(edge, "src_id", "")
                else f"@rcg/line/{fn_node}/L{int(edge.src_lineno)}"
            )
            dst_id = (
                str(edge.dst_id)
                if getattr(edge, "dst_id", "")
                else f"@rcg/line/{fn_node}/L{int(edge.dst_lineno)}"
            )
            self.bind(
                arch,
                src_id,
                dst_id,
                pyramid_weight=float(getattr(edge, "weight", 1.0)),
                commit_epoch=commit_epoch,
                instance_payload_ref=str(getattr(edge, "reason", "") or ""),
            )
            count += 1
        return count

    def project_to_active_circuit(self, circuit: ActiveRCGCircuit) -> int:
        """Project all ConnectorBindings onto an ActiveRCGCircuit without duplicating rules."""
        projected = 0
        connect_fn = getattr(circuit, "connect", None) or circuit.add_edge
        for b in self.bindings:
            conn = self.get_connector(b.connector_id)
            if b.src_node_id not in circuit.headers:
                circuit.register_node(b.src_node_id, designation="sub_node")
            if b.dst_node_id not in circuit.headers:
                circuit.register_node(b.dst_node_id, designation="node")
            eff_edge_type = (
                conn.archetype_slug
                if conn.archetype_slug
                in (
                    "calls",
                    "sub_node_of",
                    "co_node_of",
                    "verifies",
                    "falsifies",
                    "depends_on",
                    "specifies",
                    "data_for",
                    "shared_interface",
                    "m3b_vs_m3c_conflict",
                    "blames_sub_node",
                    "falsified_by",
                )
                else conn.circuit_edge_type
            )
            connect_fn(
                b.src_node_id,
                b.dst_node_id,
                eff_edge_type,
                weight=b.pyramid_weight,
                metadata={
                    "connector_id": conn.connector_id,
                    "archetype_slug": conn.archetype_slug,
                    "commit_epoch": b.commit_epoch,
                    "instance_payload_ref": b.instance_payload_ref,
                },
            )
            projected += 1
        return projected

    def import_from_active_circuit(
        self,
        circuit: ActiveRCGCircuit,
        *,
        commit_epoch: str = "",
    ) -> int:
        """Import edges from an ActiveRCGCircuit into deduplicated ConnectorBindings."""
        edge_type_defaults = {
            "calls": "defines_to_uses_var",
            "sub_node_of": "sub_node_of",
            "co_node_of": "produces_input_for_conode",
            "verifies": "verifies_contract",
            "falsifies": "falsifies_candidate",
        }
        imported = 0
        for e in circuit.edges:
            meta = getattr(e, "metadata", None) or {}
            cid = meta.get("connector_id")
            if cid and self.resolve_connector_id(str(cid)) in self.connectors:
                arch = str(cid)
            else:
                arch = edge_type_defaults.get(e.edge_type, "defines_to_uses_var")
            self.bind(
                arch,
                e.src_id,
                e.dst_id,
                pyramid_weight=float(getattr(e, "weight", 1.0)),
                commit_epoch=str(meta.get("commit_epoch", "") or commit_epoch),
                instance_payload_ref=str(meta.get("instance_payload_ref", "")),
            )
            imported += 1
        return imported

    def to_dict(self) -> Dict[str, Any]:
        """Serialize registry to a deterministic JSON-ready dictionary."""
        return {
            "schema_version": "rcg_connectors_v1",
            "connectors": [
                self.connectors[cid].to_dict()
                for cid in sorted(self.connectors.keys())
            ],
            "bindings": [b.to_dict() for b in self.bindings],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RCGConnectorRegistry":
        """Reconstruct RCGConnectorRegistry from a serialized dictionary."""
        reg = cls()
        for c_data in data.get("connectors") or []:
            reg.register_connector(RCGConnector.from_dict(c_data))
        for b_data in data.get("bindings") or []:
            b = ConnectorBinding.from_dict(b_data)
            reg.bind(
                b.connector_id,
                b.src_node_id,
                b.dst_node_id,
                pyramid_weight=b.pyramid_weight,
                commit_epoch=b.commit_epoch,
                instance_payload_ref=b.instance_payload_ref,
            )
        return reg

    def save_connectors(self, path: Path) -> Path:
        """Persist shared connectors and bindings deterministically to disk."""
        target = Path(path)
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return target

    @classmethod
    def load_connectors(cls, path: Path) -> "RCGConnectorRegistry":
        """Load shared connectors and bindings deterministically from disk."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
