"""Active RCG Circuit: WarmHeaders, Pyramid Zoom, directional message passing, and 4D KV gain."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from Research.proto_graph_model.session_safe_vault import (
        SessionSafeNodeVault,
        VALID_DESIGNATIONS,
        deterministic_sig64,
    )
except ImportError:
    from session_safe_vault import (  # type: ignore
        SessionSafeNodeVault,
        VALID_DESIGNATIONS,
        deterministic_sig64,
    )

VALID_EDGE_TYPES = ("calls", "sub_node_of", "co_node_of", "verifies", "falsifies")
VALID_STATUSES = ("pending", "solved", "partial", "falsified")


def _l2_normalize(vec: Sequence[float], dim: int = 64) -> List[float]:
    raw = [float(vec[i]) if i < len(vec) else 0.0 for i in range(dim)]
    norm_sq = sum(v * v for v in raw)
    if norm_sq <= 1e-12:
        return [0.0] * dim
    inv = 1.0 / math.sqrt(norm_sq)
    return [round(v * inv, 6) for v in raw]


def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity over equal-length vectors."""
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    dot = sum(float(a[i]) * float(b[i]) for i in range(n))
    na = math.sqrt(sum(float(a[i]) * float(a[i]) for i in range(n)))
    nb = math.sqrt(sum(float(b[i]) * float(b[i]) for i in range(n)))
    return float(dot / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0


def compute_key_sig64(
    text: str,
    projection_matrix: Optional[Sequence[Sequence[float]]] = None,
) -> List[float]:
    """Compute a 64-dim signature with an optional updatable Slice-2 projection matrix."""
    base = deterministic_sig64(text)
    if projection_matrix is None:
        return base
    out: List[float] = []
    for row in projection_matrix[:64]:
        val = sum(float(row[j]) * base[j] for j in range(min(64, len(row))))
        out.append(val)
    return _l2_normalize(out, dim=64)


def stepping_certainty_continuum(u: float, alpha: float = 0.65, num_rungs: int = 4) -> float:
    """Smooth strictly monotonic continuum f(u) = u - (alpha / (2*pi*N)) * sin(2*pi*N*u)."""
    uc = max(0.0, min(1.0, float(u)))
    n = max(1, int(num_rungs))
    a = max(0.0, min(0.99, float(alpha)))
    val = uc - (a / (2.0 * math.pi * n)) * math.sin(2.0 * math.pi * n * uc)
    return max(0.0, min(1.0, val))


def continuum_derivative(u: float, alpha: float = 0.65, num_rungs: int = 4) -> float:
    """Strictly positive derivative f'(u) = 1 - alpha * cos(2*pi*N*u) >= 1 - alpha > 0."""
    uc = max(0.0, min(1.0, float(u)))
    n = max(1, int(num_rungs))
    a = max(0.0, min(0.99, float(alpha)))
    return float(1.0 - a * math.cos(2.0 * math.pi * n * uc))


def rung_band_from_certainty(u: float) -> int:
    """Human-readable priority band shorthand (Rung 0..3) over the continuous u in [0, 1]."""
    uc = max(0.0, min(1.0, float(u)))
    if uc >= 0.875:
        return 0
    if uc >= 0.625:
        return 1
    if uc >= 0.375:
        return 2
    return 3


def compute_rung_and_inertia(
    u: float,
    alpha: float = 0.65,
    num_rungs: int = 4,
) -> Dict[str, Any]:
    """Compute smooth tri-coupled certainty quantities (inertia, plasticity, KV gain)."""
    uc = max(0.0, min(1.0, float(u)))
    f_u = stepping_certainty_continuum(uc, alpha=alpha, num_rungs=num_rungs)
    deriv = continuum_derivative(uc, alpha=alpha, num_rungs=num_rungs)
    gain = 0.25 + 1.75 * f_u
    return {
        "certainty_u": uc,
        "certainty_f": f_u,
        "derivative": deriv,
        "rung_band": rung_band_from_certainty(uc),
        "inertia": f_u,
        "plasticity_multiplier": 1.0 - f_u,
        "gain": gain,
        "log_gain": math.log(gain),
    }


@dataclass
class WarmHeader:
    """Lightweight routing header for a node in the Active RCG Circuit."""

    node_id: str
    designation: str = "node"
    key_sig64: List[float] = field(default_factory=lambda: [0.0] * 64)
    certainty: float = 0.5
    mismatch_tension: float = 0.0
    archetype_ptr: str = "shared_code_archetype"
    status: str = "pending"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.designation not in VALID_DESIGNATIONS:
            raise ValueError(
                f"Invalid designation {self.designation!r}; expected one of {VALID_DESIGNATIONS}"
            )
        if self.status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid status {self.status!r}; expected one of {VALID_STATUSES}"
            )
        self.certainty = max(0.0, min(1.0, float(self.certainty)))
        self.mismatch_tension = max(0.0, min(1.0, float(self.mismatch_tension)))
        if len(self.key_sig64) != 64:
            self.key_sig64 = _l2_normalize(self.key_sig64, dim=64)

    @property
    def is_sacred_rung0(self) -> bool:
        return bool(self.metadata.get("verified_rung0")) or self.certainty >= 0.95

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EdgeRecord:
    """Typed directed relational connector between two RCG nodes."""

    src_id: str
    dst_id: str
    edge_type: str
    weight: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.edge_type not in VALID_EDGE_TYPES:
            raise ValueError(
                f"Invalid edge_type {self.edge_type!r}; expected one of {VALID_EDGE_TYPES}"
            )
        self.weight = max(0.0, float(self.weight))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_kv_attention_gains(
    headers: Sequence[WarmHeader],
    alpha: float = 0.65,
    num_rungs: int = 4,
) -> Dict[str, Dict[str, float]]:
    """Map WarmHeader continuous certainty to Colab attention_gain_v1 gains and 4D log-gains."""
    gains: Dict[str, Dict[str, float]] = {}
    for hdr in headers:
        tri = compute_rung_and_inertia(hdr.certainty, alpha=alpha, num_rungs=num_rungs)
        gains[hdr.node_id] = {
            "certainty_u": round(float(tri["certainty_u"]), 6),
            "certainty_f": round(float(tri["certainty_f"]), 6),
            "derivative": round(float(tri["derivative"]), 6),
            "rung_band": float(tri["rung_band"]),
            "gain": round(float(tri["gain"]), 6),
            "log_gain": round(float(tri["log_gain"]), 6),
            "plasticity_multiplier": round(float(tri["plasticity_multiplier"]), 6),
        }
    return gains


class ActiveRCGCircuit:
    """Active RCG subgraph circuit with Pyramid Zoom and directional message passing."""

    def __init__(
        self,
        vault: Optional[SessionSafeNodeVault] = None,
        alpha: float = 0.65,
        num_rungs: int = 4,
        differentiate_tension_threshold: float = 0.65,
        projection_matrix: Optional[Sequence[Sequence[float]]] = None,
    ) -> None:
        self.vault = vault
        self.alpha = float(alpha)
        self.num_rungs = int(num_rungs)
        self.differentiate_tension_threshold = float(differentiate_tension_threshold)
        self.projection_matrix = projection_matrix

        self.headers: Dict[str, WarmHeader] = {}
        self.edges: List[EdgeRecord] = []
        self._in_memory_deep: Dict[str, List[Dict[str, Any]]] = {}
        self.received_context: Dict[str, Dict[str, Any]] = {}
        self._deep_loads_total: int = 0

    def register_node(
        self,
        node_id: str,
        designation: str = "node",
        text_for_sig: str = "",
        key_sig64: Optional[Sequence[float]] = None,
        certainty: float = 0.5,
        mismatch_tension: float = 0.0,
        archetype_ptr: str = "shared_code_archetype",
        status: str = "pending",
        metadata: Optional[Dict[str, Any]] = None,
        deep_payload: Optional[Dict[str, Any]] = None,
    ) -> WarmHeader:
        """Register or update a WarmHeader and optionally attach a deep payload."""
        sig = (
            _l2_normalize(key_sig64, dim=64)
            if key_sig64 is not None
            else compute_key_sig64(text_for_sig or node_id, self.projection_matrix)
        )
        hdr = WarmHeader(
            node_id=node_id,
            designation=designation,
            key_sig64=sig,
            certainty=certainty,
            mismatch_tension=mismatch_tension,
            archetype_ptr=archetype_ptr,
            status=status,
            metadata=dict(metadata or {}),
        )
        self.headers[node_id] = hdr
        if deep_payload is not None:
            self.attach_deep_payload(node_id, deep_payload)
        return hdr

    def attach_deep_payload(self, node_id: str, payload: Dict[str, Any]) -> None:
        """Attach a heavy deep payload (persisted to SessionSafeNodeVault when attached)."""
        hdr = self.headers.get(node_id)
        if hdr is None:
            raise KeyError(f"Unknown node_id in ActiveRCGCircuit: {node_id}")
        if self.vault is not None:
            canonical = str(payload.get("canonical_text") or payload.get("text") or payload)
            self.vault.put_node(
                node_id=node_id,
                designation=hdr.designation,
                anchor_summary=str(hdr.metadata.get("summary", node_id)),
                canonical_text=canonical,
                entry_kind=str(payload.get("entry_kind", "context")),
                certainty_u=hdr.certainty,
                rung_band=rung_band_from_certainty(hdr.certainty),
                verified_rung0=hdr.is_sacred_rung0,
                latent_id=str(payload.get("latent_id", "")),
                sig64=hdr.key_sig64,
            )
        else:
            self._in_memory_deep.setdefault(node_id, []).append(dict(payload))

    def _load_deep_for_node(self, node_id: str) -> List[Dict[str, Any]]:
        self._deep_loads_total += 1
        if self.vault is not None:
            return self.vault.load_deep_payload(node_id)
        return [dict(item) for item in self._in_memory_deep.get(node_id, [])]

    def add_edge(
        self,
        src_id: str,
        dst_id: str,
        edge_type: str,
        weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> EdgeRecord:
        """Add a typed directed edge between two registered nodes."""
        if src_id not in self.headers or dst_id not in self.headers:
            raise KeyError(f"Both endpoints must be registered before adding edge: {src_id} -> {dst_id}")
        for existing in self.edges:
            if (
                existing.src_id == src_id
                and existing.dst_id == dst_id
                and existing.edge_type == edge_type
            ):
                existing.weight = max(existing.weight, float(weight))
                if metadata:
                    existing.metadata.update(metadata)
                return existing
        rec = EdgeRecord(
            src_id=src_id,
            dst_id=dst_id,
            edge_type=edge_type,
            weight=weight,
            metadata=dict(metadata or {}),
        )
        self.edges.append(rec)
        return rec

    def _hop_distances(self, seed_node_ids: Sequence[str], max_hops: int) -> Dict[str, int]:
        """Undirected BFS hop distances from seed_node_ids over the circuit."""
        adj: Dict[str, Set[str]] = {nid: set() for nid in self.headers}
        for e in self.edges:
            adj.setdefault(e.src_id, set()).add(e.dst_id)
            adj.setdefault(e.dst_id, set()).add(e.src_id)
        dist: Dict[str, int] = {}
        frontier = [nid for nid in seed_node_ids if nid in self.headers]
        for nid in frontier:
            dist[nid] = 0
        for hop in range(1, max(0, int(max_hops)) + 1):
            nxt: List[str] = []
            for nid in frontier:
                for nb in adj.get(nid, ()):
                    if nb not in dist:
                        dist[nb] = hop
                        nxt.append(nb)
            frontier = nxt
            if not frontier:
                break
        return dist

    def pyramid_zoom(
        self,
        query_text_or_sig: str | Sequence[float],
        seed_node_ids: Sequence[str],
        beam_k: int = 6,
        max_hops: int = 2,
    ) -> Tuple[List[WarmHeader], Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
        """Scan lightweight WarmHeaders first; load heavy deep payloads ONLY for survivors + Rung 0 bypass."""
        if isinstance(query_text_or_sig, str):
            q_sig = compute_key_sig64(query_text_or_sig, self.projection_matrix)
        else:
            q_sig = _l2_normalize(query_text_or_sig, dim=64)

        hop_dist = self._hop_distances(seed_node_ids, max_hops=max_hops)
        seed_set = set(seed_node_ids)
        direct_neighbors: Set[str] = set()
        for e in self.edges:
            if e.src_id in seed_set:
                direct_neighbors.add(e.dst_id)
            if e.dst_id in seed_set:
                direct_neighbors.add(e.src_id)

        scored: List[Tuple[float, str]] = []
        bypass_ids: List[str] = []
        headers_scanned = 0

        for nid, hdr in self.headers.items():
            headers_scanned += 1
            if hdr.status == "falsified" and not hdr.is_sacred_rung0:
                continue
            sim = cosine_sim(q_sig, hdr.key_sig64)
            h_d = hop_dist.get(nid)
            edge_bonus = (1.0 / (1.0 + float(h_d))) if h_d is not None else 0.0
            score = (
                sim
                + 0.35 * float(hdr.mismatch_tension)
                + 0.25 * edge_bonus
                + 0.20 * float(hdr.certainty)
            )
            scored.append((round(score, 6), nid))

            # Exact-detail bypass: sacred Rung 0 observation/counterexample co_nodes linked to seeds
            # always survive regardless of cosine similarity.
            if hdr.is_sacred_rung0 and (nid in seed_set or (hdr.designation == "co_node" and nid in direct_neighbors)):
                bypass_ids.append(nid)

        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        surviving_ids: List[str] = [nid for _, nid in scored[: max(1, int(beam_k))]]
        for bid in sorted(set(bypass_ids)):
            if bid not in surviving_ids:
                surviving_ids.append(bid)

        beam_headers = [self.headers[nid] for nid in surviving_ids]
        loaded_deep_payloads: Dict[str, List[Dict[str, Any]]] = {
            nid: self._load_deep_for_node(nid) for nid in surviving_ids
        }
        deep_loaded = len(surviving_ids)
        savings_pct = (
            round(100.0 * max(0, headers_scanned - deep_loaded) / headers_scanned, 2)
            if headers_scanned > 0
            else 0.0
        )
        zoom_stats = {
            "headers_scanned": headers_scanned,
            "deep_loaded": deep_loaded,
            "beam_k": int(beam_k),
            "bypass_ids": sorted(set(bypass_ids)),
            "bypass_count": len(set(bypass_ids)),
            "surviving_ids": surviving_ids,
            "load_savings_pct": savings_pct,
        }
        return beam_headers, loaded_deep_payloads, zoom_stats

    def _ensure_ctx(self, node_id: str) -> Dict[str, Any]:
        return self.received_context.setdefault(
            node_id,
            {
                "inherited_callable_profiles": [],
                "inherited_negatives": [],
                "inherited_contracts": [],
                "inherited_partials": [],
                "tension_delta": 0.0,
                "source_nodes": [],
            },
        )

    @staticmethod
    def _append_unique(target: List[Any], items: Iterable[Any]) -> int:
        added = 0
        for item in items:
            if item not in target:
                target.append(item)
                added += 1
        return added

    def propagate_messages(
        self,
        rounds: int = 2,
        active_seed_ids: Optional[Sequence[str]] = None,
        max_hops: int = 2,
    ) -> Dict[str, Any]:
        """Run multi-step directional & relational message passing across typed edges."""
        if active_seed_ids is not None:
            active_nodes = set(self._hop_distances(active_seed_ids, max_hops=max_hops).keys())
        else:
            active_nodes = set(self.headers.keys())

        messages_delivered = 0
        for _ in range(max(1, int(rounds))):
            round_deltas: Dict[str, float] = {}
            for edge in self.edges:
                if edge.src_id not in active_nodes or edge.dst_id not in active_nodes:
                    continue
                src = self.headers[edge.src_id]
                dst = self.headers[edge.dst_id]

                # 1. Upward (sub_node -> super_node via sub_node_of, or callee -> caller via calls)
                if edge.edge_type == "sub_node_of":
                    up_src, up_dst = src, dst
                elif edge.edge_type == "calls":
                    # caller (src) --calls--> callee (dst), so callee facts flow upward to caller
                    up_src, up_dst = dst, src
                else:
                    up_src, up_dst = None, None

                if up_src is not None and up_dst is not None:
                    # Upward flow: verified callable profiles, signatures, partials, confidence boost
                    dst_ctx = self._ensure_ctx(up_dst.node_id)
                    src_ctx = self._ensure_ctx(up_src.node_id)
                    profiles = list(up_src.metadata.get("callable_profiles", [])) + list(
                        src_ctx["inherited_callable_profiles"]
                    )
                    if up_src.status == "solved" and up_src.metadata.get("verified_signature"):
                        sig_prof = {
                            "node_id": up_src.node_id,
                            "signature": up_src.metadata["verified_signature"],
                            "certainty": up_src.certainty,
                        }
                        profiles.append(sig_prof)
                    partials = list(up_src.metadata.get("partial_sub_nodes", [])) + list(
                        src_ctx["inherited_partials"]
                    )
                    added = 0
                    added += self._append_unique(dst_ctx["inherited_callable_profiles"], profiles)
                    added += self._append_unique(dst_ctx["inherited_partials"], partials)
                    if added > 0:
                        self._append_unique(dst_ctx["source_nodes"], [up_src.node_id])
                        messages_delivered += 1
                    if up_src.status == "solved" and up_dst.status != "falsified":
                        boost = min(0.05, 0.04 * float(edge.weight) * float(up_src.certainty))
                        up_dst.certainty = min(0.94, round(up_dst.certainty + boost, 6))

                    # Downward flow: calling contracts & unresolved mismatch tension from caller -> helper
                    contracts = list(up_dst.metadata.get("contracts", [])) + list(
                        dst_ctx["inherited_contracts"]
                    )
                    c_added = self._append_unique(src_ctx["inherited_contracts"], contracts)
                    if up_dst.mismatch_tension > 0.15:
                        delta_t = round(0.25 * float(edge.weight) * float(up_dst.mismatch_tension), 6)
                        round_deltas[up_src.node_id] = max(round_deltas.get(up_src.node_id, 0.0), delta_t)
                        c_added += 1
                    if c_added > 0:
                        self._append_unique(src_ctx["source_nodes"], [up_dst.node_id])
                        messages_delivered += 1

                # 2. Lateral co_node <-> co_node and falsifies edges: negative constraints & peer hints
                elif edge.edge_type in ("co_node_of", "falsifies"):
                    for a_hdr, b_hdr in ((src, dst), (dst, src)):
                        if edge.edge_type == "falsifies" and a_hdr is dst:
                            continue
                        a_ctx = self._ensure_ctx(a_hdr.node_id)
                        b_ctx = self._ensure_ctx(b_hdr.node_id)
                        negs = list(a_hdr.metadata.get("negative_constraints", [])) + list(
                            a_ctx["inherited_negatives"]
                        )
                        if edge.edge_type == "falsifies":
                            negs.append(
                                {
                                    "kind": "falsifies_edge",
                                    "source_node": a_hdr.node_id,
                                    "reason": edge.metadata.get("reason", "conflict"),
                                }
                            )
                        n_added = self._append_unique(b_ctx["inherited_negatives"], negs)
                        if n_added > 0:
                            self._append_unique(b_ctx["source_nodes"], [a_hdr.node_id])
                            messages_delivered += 1
                        if edge.edge_type == "falsifies":
                            round_deltas[b_hdr.node_id] = max(
                                round_deltas.get(b_hdr.node_id, 0.0),
                                round(0.30 * float(edge.weight), 6),
                            )

                # 3. Verifies edge: certainty promotion
                elif edge.edge_type == "verifies":
                    if src.certainty >= 0.8 and dst.status != "falsified":
                        dst.certainty = min(0.95, round(max(dst.certainty, 0.85 * src.certainty), 6))
                        messages_delivered += 1

            for nid, dt in round_deltas.items():
                hdr = self.headers[nid]
                if not hdr.is_sacred_rung0:
                    hdr.mismatch_tension = min(1.0, round(hdr.mismatch_tension + dt, 6))
                    ctx = self._ensure_ctx(nid)
                    ctx["tension_delta"] = round(float(ctx["tension_delta"]) + dt, 6)
                    self.maybe_differentiate(nid)

        return {
            "rounds": int(rounds),
            "active_nodes": sorted(active_nodes),
            "messages_delivered": messages_delivered,
            "per_node_counts": {
                nid: {
                    "profiles": len(ctx["inherited_callable_profiles"]),
                    "negatives": len(ctx["inherited_negatives"]),
                    "contracts": len(ctx["inherited_contracts"]),
                    "partials": len(ctx["inherited_partials"]),
                    "tension_delta": ctx["tension_delta"],
                }
                for nid, ctx in self.received_context.items()
            },
        }

    def maybe_differentiate(self, node_id: str) -> bool:
        """Copy-on-Write differentiation when mismatch tension crosses threshold."""
        hdr = self.headers.get(node_id)
        if hdr is None or hdr.archetype_ptr.startswith("private_adapter::"):
            return False
        if hdr.mismatch_tension >= self.differentiate_tension_threshold:
            hdr.archetype_ptr = f"private_adapter::{node_id}"
            hdr.metadata["differentiated"] = True
            return True
        return False

    def compute_kv_attention_gains(
        self,
        node_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, Dict[str, float]]:
        """Compute smooth certainty-driven 4D KV attention gains for selected or all nodes."""
        selected = (
            [self.headers[nid] for nid in node_ids if nid in self.headers]
            if node_ids is not None
            else list(self.headers.values())
        )
        return compute_kv_attention_gains(selected, alpha=self.alpha, num_rungs=self.num_rungs)

    def apply_maxsat_revision(self, revision_result: Any) -> Dict[str, Any]:
        """Apply Stratified MaxSAT retractions back onto WarmHeaders (falsify + tension + CoW)."""
        retracted_nodes: List[str] = []
        differentiated_nodes: List[str] = []
        retracted_map = getattr(revision_result, "retracted_node_ids", None) or []
        for nid in retracted_map:
            hdr = self.headers.get(nid)
            if hdr is None or hdr.is_sacred_rung0:
                continue
            hdr.status = "falsified"
            hdr.mismatch_tension = min(1.0, round(hdr.mismatch_tension + 0.50, 6))
            retracted_nodes.append(nid)
            if self.maybe_differentiate(nid):
                differentiated_nodes.append(nid)
        return {
            "retracted_nodes": retracted_nodes,
            "differentiated_nodes": differentiated_nodes,
        }
