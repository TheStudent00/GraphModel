"""Active Reflective Call Graph (RCG) Circuit: WarmHeaders, Pyramid Zoom, message passing, and 4D KV gain.

Implements `graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit` (`[0_5_0_2]`):
- `WarmHeader`, `EdgeRecord`, and `ActiveRCGCircuit` (`register_node`, `attach_deep_payload`,
  `_load_deep_for_node`, `add_edge`, `register_node_and_edge`, `pyramid_zoom`, `propagate_messages`,
  `compute_kv_attention_gains`, `apply_maxsat_revision`, `maybe_differentiate`)
- `project_to_active_circuit` and `import_from_active_circuit` bidirectional connector sync
- `build_active_rcg2_context` latent-only 4D KV gain + propagated `received_context` builder

Strict Reflective Call Graph lexical purity: uses only `super_node`, `node`, `sub_node`, `co_node`
(`co-node`), `upstream_premises`, and `downstream_dependents`.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

if TYPE_CHECKING:
    from . import belief_revision as _belief_revision_mod  # noqa: F401
    from . import certainty as _certainty_mod  # noqa: F401
    from . import connector as _connector_mod  # noqa: F401

VALID_DESIGNATIONS: Tuple[str, ...] = ("super_node", "node", "sub_node", "co_node")
VALID_EDGE_TYPES: Tuple[str, ...] = ("calls", "sub_node_of", "co_node_of", "verifies", "falsifies")
EXTENDED_EDGE_TYPES: Tuple[str, ...] = VALID_EDGE_TYPES + (
    "depends_on",
    "specifies",
    "data_for",
    "shared_interface",
    "m3b_vs_m3c_conflict",
    "blames_sub_node",
    "falsified_by",
    "conflict",
    "blame",
    "upstream_to_downstream",
)
_ALL_EDGE_TYPES = frozenset(EXTENDED_EDGE_TYPES)
VALID_STATUSES: Tuple[str, ...] = ("pending", "solved", "partial", "falsified")

_STRICT_RCG_URI_RE = re.compile(r"^@rcg(?:/[A-Za-z0-9_.-]+)+$")
_URI_CHAR_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_.-]+")


# ---------------------------------------------------------------------------
# Lazy Cross-Module Resolvers (Zero Circular Imports)
# ---------------------------------------------------------------------------


def _get_certainty_module() -> Any:
    """Lazily import `.certainty` (or legacy compat) without top-level cycles."""
    try:
        from . import certainty as mod

        return mod
    except ImportError:
        try:
            from Research.pyramid_graph_model import rcg_input_certainty as mod  # type: ignore

            return mod
        except ImportError:
            return None


def _get_connector_module() -> Any:
    """Lazily import `.connector` (or legacy compat) without top-level cycles."""
    try:
        from . import connector as mod

        return mod
    except ImportError:
        try:
            from Research.pyramid_graph_model import rcg_connectors as mod  # type: ignore

            return mod
        except ImportError:
            return None


def _get_belief_revision_module() -> Any:
    """Lazily import `.belief_revision` (or legacy compat) without top-level cycles."""
    try:
        from . import belief_revision as mod

        return mod
    except ImportError:
        try:
            from Research.proto_graph_model import stratified_maxsat as mod  # type: ignore

            return mod
        except ImportError:
            return None


# ---------------------------------------------------------------------------
# Canonical URI & Vector Signature Helpers
# ---------------------------------------------------------------------------


def canonical_rcg_uri(
    node_id: str,
    metadata: Optional[Mapping[str, Any]] = None,
) -> str:
    """Normalize a node identifier (or explicit metadata URI) into a strict `@rcg/...` URI."""
    if metadata:
        for key in ("rcg_uri", "canonical_uri", "uri"):
            cand = metadata.get(key)
            if isinstance(cand, str) and _STRICT_RCG_URI_RE.match(cand.strip()):
                return cand.strip()
    raw = str(node_id or "").strip()
    if _STRICT_RCG_URI_RE.match(raw):
        return raw
    cleaned = raw.replace("::", "/")
    if cleaned.startswith("@rcg/"):
        cleaned = cleaned[len("@rcg/") :]
    elif cleaned == "@rcg":
        cleaned = "root"
    segments = [
        _URI_CHAR_SANITIZE_RE.sub("_", seg).strip("_")
        for seg in cleaned.split("/")
        if seg and seg.strip()
    ]
    segments = [seg for seg in segments if seg]
    if not segments:
        segments = ["node"]
    return "@rcg/" + "/".join(segments)


def _l2_normalize(vec: Sequence[float], dim: int = 64) -> List[float]:
    """Pad or truncate `vec` to `dim` dimensions and L2-normalize."""
    raw = [float(vec[i]) if i < len(vec) else 0.0 for i in range(dim)]
    norm_sq = sum(v * v for v in raw)
    if norm_sq <= 1e-12:
        return [0.0] * dim
    inv = 1.0 / math.sqrt(norm_sq)
    return [round(v * inv, 6) for v in raw]


def deterministic_sig64(text: str) -> List[float]:
    """Deterministic 64-dim L2-normalized token/trigram signature for text."""
    try:
        from Research.proto_graph_model.session_safe_vault import deterministic_sig64 as _vault_sig64

        return list(_vault_sig64(text))
    except ImportError:
        pass
    acc = [0.0] * 64
    cleaned = str(text or "").strip().lower()
    if not cleaned:
        return acc
    tokens = [tok for tok in cleaned.replace("\n", " ").split(" ") if tok]
    features: List[str] = list(tokens[:128])
    compact = " ".join(tokens[:64])
    for i in range(max(0, len(compact) - 2)):
        features.append(compact[i : i + 3])
    for feat in features:
        digest = hashlib.sha256(feat.encode("utf-8")).digest()
        idx = digest[0] & 63
        sign = 1.0 if (digest[1] & 1) == 0 else -1.0
        acc[idx] += sign
    return _l2_normalize(acc, dim=64)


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
    """Compute a 64-dim signature with an optional updatable projection matrix."""
    base = deterministic_sig64(text)
    if projection_matrix is None:
        return base
    out: List[float] = []
    for row in projection_matrix[:64]:
        val = sum(float(row[j]) * base[j] for j in range(min(64, len(row))))
        out.append(val)
    return _l2_normalize(out, dim=64)


# ---------------------------------------------------------------------------
# Smooth Stepping-Sine Certainty Continuum (Delegates to `.certainty` if present)
# ---------------------------------------------------------------------------


def stepping_certainty_continuum(u: float, alpha: float = 0.65, num_rungs: int = 4) -> float:
    """Smooth strictly monotonic continuum f(u) = u - (alpha / (2*pi*N)) * sin(2*pi*N*u)."""
    cert_mod = _get_certainty_module()
    if cert_mod is not None:
        fn = getattr(cert_mod, "compute_stepping_sine_continuum", None) or getattr(
            cert_mod, "stepping_certainty_continuum", None
        )
        if callable(fn):
            return float(fn(u, alpha=alpha, num_rungs=num_rungs))
    uc = max(0.0, min(1.0, float(u)))
    n = max(1, int(num_rungs))
    a = max(0.0, min(0.99, float(alpha)))
    val = uc - (a / (2.0 * math.pi * n)) * math.sin(2.0 * math.pi * n * uc)
    return max(0.0, min(1.0, val))


compute_stepping_sine_continuum = stepping_certainty_continuum


def continuum_derivative(u: float, alpha: float = 0.65, num_rungs: int = 4) -> float:
    """Strictly positive derivative f'(u) = 1 - alpha * cos(2*pi*N*u) >= 1 - alpha > 0."""
    cert_mod = _get_certainty_module()
    if cert_mod is not None:
        fn = getattr(cert_mod, "continuum_derivative", None)
        if callable(fn):
            return float(fn(u, alpha=alpha, num_rungs=num_rungs))
    uc = max(0.0, min(1.0, float(u)))
    n = max(1, int(num_rungs))
    a = max(0.0, min(0.99, float(alpha)))
    return float(1.0 - a * math.cos(2.0 * math.pi * n * uc))


def rung_band_from_certainty(u: float) -> int:
    """Human-readable priority band shorthand (Rung 0..3) over the continuous u in [0, 1]."""
    cert_mod = _get_certainty_module()
    if cert_mod is not None:
        fn = getattr(cert_mod, "rung_band_from_u", None) or getattr(
            cert_mod, "rung_band_from_certainty", None
        )
        if callable(fn):
            return int(fn(u))
    uc = max(0.0, min(1.0, float(u)))
    if uc >= 0.875:
        return 0
    if uc >= 0.625:
        return 1
    if uc >= 0.375:
        return 2
    return 3


rung_band_from_u = rung_band_from_certainty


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


# ---------------------------------------------------------------------------
# Core Circuit Dataclasses & Context Index
# ---------------------------------------------------------------------------


class _ContextIndexDict(dict):
    """`dict` keyed by canonical `@rcg/...` URIs with transparent raw `node_id` lookup."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._raw_to_uri: Dict[str, str] = {}

    def register_alias(self, raw_id: str, canonical_uri: str) -> None:
        raw_s = str(raw_id)
        uri_s = str(canonical_uri)
        if raw_s and raw_s != uri_s:
            self._raw_to_uri[raw_s] = uri_s

    def _resolve_key(self, key: Any) -> Any:
        if super().__contains__(key):
            return key
        if isinstance(key, str):
            mapped = self._raw_to_uri.get(key)
            if mapped is not None:
                return mapped
        return key

    def __contains__(self, key: object) -> bool:
        if super().__contains__(key):
            return True
        if isinstance(key, str):
            mapped = self._raw_to_uri.get(key)
            if mapped is not None:
                return super().__contains__(mapped)
        return False

    def __getitem__(self, key: Any) -> Any:
        return super().__getitem__(self._resolve_key(key))

    def get(self, key: Any, default: Any = None) -> Any:
        return super().get(self._resolve_key(key), default)

    def setdefault(self, key: Any, default: Any = None) -> Any:
        return super().setdefault(self._resolve_key(key), default)

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(self._resolve_key(key), value)

    def __delitem__(self, key: Any) -> None:
        super().__delitem__(self._resolve_key(key))

    def pop(self, key: Any, *args: Any) -> Any:
        return super().pop(self._resolve_key(key), *args)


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

    @property
    def canonical_uri(self) -> str:
        return canonical_rcg_uri(self.node_id, self.metadata)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EdgeRecord:
    """Typed directed relational connector between two Reflective Call Graph nodes."""

    src_id: str
    dst_id: str
    edge_type: str
    weight: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.edge_type not in _ALL_EDGE_TYPES:
            raise ValueError(
                f"Invalid edge_type {self.edge_type!r}; expected one of {EXTENDED_EDGE_TYPES}"
            )
        self.weight = max(0.0, float(self.weight))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_kv_attention_gains(
    headers: Sequence[WarmHeader],
    alpha: float = 0.65,
    num_rungs: int = 4,
) -> Dict[str, Dict[str, float]]:
    """Map WarmHeader continuous certainty to 4D KV attention_gain_v1 gains and log-gains.

    Falsified headers (`status == 'falsified'`) are hard-damped to `gain = 0.0` and
    non-positive `log_gain = -1e9` so zero falsified nodes leak positive attention gains.
    """
    gains: Dict[str, Dict[str, float]] = {}
    for hdr in headers:
        if hdr.status == "falsified":
            gains[hdr.node_id] = {
                "certainty_u": round(float(hdr.certainty), 6),
                "certainty_f": 0.0,
                "derivative": 0.0,
                "rung_band": float(rung_band_from_certainty(hdr.certainty)),
                "gain": 0.0,
                "log_gain": -1e9,
                "plasticity_multiplier": 0.0,
            }
            continue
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


# ---------------------------------------------------------------------------
# ActiveRCGCircuit
# ---------------------------------------------------------------------------


class ActiveRCGCircuit:
    """Living multi-hop Reflective Call Graph subgraph circuit with Pyramid Zoom and message passing."""

    def __init__(
        self,
        vault: Optional[Any] = None,
        alpha: float = 0.65,
        num_rungs: int = 4,
        differentiate_tension_threshold: float = 0.65,
        projection_matrix: Optional[Sequence[Sequence[float]]] = None,
        connector_registry: Optional[Any] = None,
    ) -> None:
        self.vault = vault
        self.alpha = float(alpha)
        self.num_rungs = int(num_rungs)
        self.differentiate_tension_threshold = float(differentiate_tension_threshold)
        self.projection_matrix = projection_matrix
        self.connector_registry = connector_registry

        self.headers: Dict[str, WarmHeader] = {}
        self.edges: List[EdgeRecord] = []
        self._in_memory_deep: Dict[str, List[Dict[str, Any]]] = {}
        self.received_context: _ContextIndexDict = _ContextIndexDict()
        self._node_to_uri: Dict[str, str] = {}
        self._uri_to_node: Dict[str, str] = {}
        self._deep_loads_total: int = 0

    def canonical_uri_for(self, node_id: str) -> str:
        """Return canonical `@rcg/...` URI for a registered or raw `node_id`."""
        if node_id in self._node_to_uri:
            return self._node_to_uri[node_id]
        hdr = self.headers.get(node_id)
        return canonical_rcg_uri(node_id, hdr.metadata if hdr is not None else None)

    def _resolve_node_id(self, node_or_uri: str) -> str:
        """Resolve either a raw `node_id` or a canonical `@rcg/...` URI to a registered header key."""
        if node_or_uri in self.headers:
            return node_or_uri
        if node_or_uri in self._uri_to_node:
            return self._uri_to_node[node_or_uri]
        return node_or_uri

    # -- 0_5_0_2_0_0: register_node_and_edge --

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
        meta_copy = dict(metadata or {})
        hdr = WarmHeader(
            node_id=node_id,
            designation=designation,
            key_sig64=sig,
            certainty=certainty,
            mismatch_tension=mismatch_tension,
            archetype_ptr=archetype_ptr,
            status=status,
            metadata=meta_copy,
        )
        self.headers[node_id] = hdr
        canon_uri = canonical_rcg_uri(node_id, meta_copy)
        self._node_to_uri[node_id] = canon_uri
        self._uri_to_node[canon_uri] = node_id
        self.received_context.register_alias(node_id, canon_uri)
        if deep_payload is not None:
            self.attach_deep_payload(node_id, deep_payload)
        return hdr

    def attach_deep_payload(self, node_id: str, payload: Dict[str, Any]) -> None:
        """Attach a heavy deep payload (persisted to SessionSafeNodeVault when attached)."""
        hdr = self.headers.get(node_id)
        if hdr is None:
            raise KeyError(f"Unknown node_id in ActiveRCGCircuit: {node_id}")
        if self.vault is not None and hasattr(self.vault, "put_node"):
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
        if self.vault is not None and hasattr(self.vault, "load_deep_payload"):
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
        """Add a deduplicated typed directed edge between two registered nodes."""
        if src_id not in self.headers or dst_id not in self.headers:
            raise KeyError(
                f"Both endpoints must be registered before adding edge: {src_id} -> {dst_id}"
            )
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

    def register_node_and_edge(
        self,
        src_id: str,
        dst_id: str,
        edge_type: str,
        *,
        src_kwargs: Optional[Dict[str, Any]] = None,
        dst_kwargs: Optional[Dict[str, Any]] = None,
        weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> EdgeRecord:
        """Ensure both endpoints are registered as WarmHeaders and add a deduplicated edge."""
        if src_id not in self.headers:
            self.register_node(src_id, **dict(src_kwargs or {}))
        if dst_id not in self.headers:
            self.register_node(dst_id, **dict(dst_kwargs or {}))
        return self.add_edge(src_id, dst_id, edge_type, weight=weight, metadata=metadata)

    # -- 0_5_0_2_0_1: pyramid_zoom --

    def _hop_distances(self, seed_node_ids: Sequence[str], max_hops: int) -> Dict[str, int]:
        """Undirected BFS hop distances from seed_node_ids over the circuit."""
        adj: Dict[str, Set[str]] = {nid: set() for nid in self.headers}
        for e in self.edges:
            adj.setdefault(e.src_id, set()).add(e.dst_id)
            adj.setdefault(e.dst_id, set()).add(e.src_id)
        dist: Dict[str, int] = {}
        frontier: List[str] = []
        for raw_seed in seed_node_ids:
            nid = self._resolve_node_id(raw_seed)
            if nid in self.headers and nid not in dist:
                dist[nid] = 0
                frontier.append(nid)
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

        resolved_seeds = [self._resolve_node_id(s) for s in seed_node_ids]
        hop_dist = self._hop_distances(resolved_seeds, max_hops=max_hops)
        seed_set = set(resolved_seeds)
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

            if hdr.is_sacred_rung0 and (
                nid in seed_set or (hdr.designation == "co_node" and nid in direct_neighbors)
            ):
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

    # -- 0_5_0_2_0_2: propagate_messages --

    def _ensure_ctx(self, node_id: str) -> Dict[str, Any]:
        canon_uri = self.canonical_uri_for(node_id)
        self.received_context.register_alias(node_id, canon_uri)
        return self.received_context.setdefault(
            canon_uri,
            {
                "node_id": node_id,
                "canonical_uri": canon_uri,
                "inherited_callable_profiles": [],
                "inherited_negatives": [],
                "inherited_contracts": [],
                "inherited_partials": [],
                "tension_delta": 0.0,
                "source_nodes": [],
                "latent_messages": {},
                "certainty_weights": {},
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

    def _resolve_operator_hook(self, edge: EdgeRecord) -> Any:
        """Resolve a `ConnectorOperatorHook` from edge metadata or attached connector registry."""
        meta = edge.metadata or {}
        hook = meta.get("operator_hook") or meta.get("operator_slot")
        if hook is not None and hasattr(hook, "forward_latent"):
            return hook
        cid = meta.get("connector_id") or meta.get("archetype_slug")
        if cid and self.connector_registry is not None and hasattr(self.connector_registry, "get_connector"):
            try:
                conn = self.connector_registry.get_connector(str(cid))
                if getattr(conn, "operator_slot", None) is not None:
                    return conn.operator_slot
            except KeyError:
                pass
        conn_mod = _get_connector_module()
        hook_cls = getattr(conn_mod, "ConnectorOperatorHook", None) if conn_mod is not None else None
        if hook_cls is not None:
            return hook_cls(mode="scalar_gain", default_gain=1.0)
        return None

    def _transport_latent_edge(
        self,
        edge: EdgeRecord,
        sender: WarmHeader,
        receiver: WarmHeader,
        receiver_ctx: Dict[str, Any],
    ) -> None:
        """Transport sender's key_sig64 through `ConnectorOperatorHook.forward_latent` weighted by `.certainty`."""
        if sender.status == "falsified":
            return
        f_u = stepping_certainty_continuum(sender.certainty, alpha=self.alpha, num_rungs=self.num_rungs)
        att_gain = 0.25 + 1.75 * f_u
        sender_uri = self.canonical_uri_for(sender.node_id)
        hook = self._resolve_operator_hook(edge)
        if hook is not None and hasattr(hook, "forward_latent"):
            vec = hook.forward_latent(
                sender.key_sig64,
                receiver.key_sig64,
                binding_weight=edge.weight,
                attention_gain=att_gain,
            )
        else:
            eff = float(edge.weight) * float(att_gain)
            vec = [round(eff * float(v), 6) for v in sender.key_sig64]
        receiver_ctx["latent_messages"][sender_uri] = vec
        receiver_ctx["certainty_weights"][sender_uri] = round(float(f_u), 6)

    def propagate_messages(
        self,
        rounds: int = 2,
        active_seed_ids: Optional[Sequence[str]] = None,
        max_hops: int = 2,
    ) -> Dict[str, Any]:
        """Run multi-round directional & relational message passing across typed edges."""
        if active_seed_ids is not None:
            resolved_seeds = [self._resolve_node_id(s) for s in active_seed_ids]
            active_nodes = set(self._hop_distances(resolved_seeds, max_hops=max_hops).keys())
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

                # 1. Directional & Hierarchical Flows:
                #    - sub_node_of: sub_node (src) -> super_node (dst)
                #    - calls: callee (dst) -> caller (src)
                #    - depends_on: upstream_premise (dst) -> downstream_dependent (src)
                #    - specifies / data_for / upstream_to_downstream: upstream_premise (src) -> downstream_dependent (dst)
                forward_premise_flow = edge.edge_type in (
                    "specifies",
                    "data_for",
                    "upstream_to_downstream",
                )
                if edge.edge_type == "sub_node_of" or forward_premise_flow:
                    up_src, up_dst = src, dst
                elif edge.edge_type in ("calls", "depends_on"):
                    up_src, up_dst = dst, src
                else:
                    up_src, up_dst = None, None

                if up_src is not None and up_dst is not None:
                    dst_ctx = self._ensure_ctx(up_dst.node_id)
                    src_ctx = self._ensure_ctx(up_src.node_id)

                    # Positive-Belief Gate: falsified nodes never emit positive profiles or boosts
                    if up_src.status != "falsified":
                        profiles = list(up_src.metadata.get("callable_profiles", [])) + list(
                            src_ctx["inherited_callable_profiles"]
                        )
                        if up_src.status == "solved" and up_src.metadata.get("verified_signature"):
                            profiles.append(
                                {
                                    "node_id": up_src.node_id,
                                    "signature": up_src.metadata["verified_signature"],
                                    "certainty": up_src.certainty,
                                }
                            )
                        partials = list(up_src.metadata.get("partial_sub_nodes", [])) + list(
                            src_ctx["inherited_partials"]
                        )
                        added = 0
                        added += self._append_unique(dst_ctx["inherited_callable_profiles"], profiles)
                        added += self._append_unique(dst_ctx["inherited_partials"], partials)
                        if forward_premise_flow:
                            fwd_contracts = list(up_src.metadata.get("contracts", [])) + list(
                                src_ctx["inherited_contracts"]
                            )
                            added += self._append_unique(dst_ctx["inherited_contracts"], fwd_contracts)
                        self._transport_latent_edge(edge, up_src, up_dst, dst_ctx)
                        if added > 0:
                            self._append_unique(dst_ctx["source_nodes"], [up_src.node_id])
                            messages_delivered += 1
                        if up_src.status == "solved" and up_dst.status != "falsified":
                            f_u = stepping_certainty_continuum(
                                up_src.certainty, alpha=self.alpha, num_rungs=self.num_rungs
                            )
                            boost = min(0.05, 0.04 * float(edge.weight) * float(f_u))
                            up_dst.certainty = min(0.94, round(up_dst.certainty + boost, 6))

                    # Downward / back-pressure flow: contracts & unresolved mismatch tension
                    contracts = list(up_dst.metadata.get("contracts", [])) + list(
                        dst_ctx["inherited_contracts"]
                    )
                    c_added = self._append_unique(src_ctx["inherited_contracts"], contracts)
                    if up_dst.mismatch_tension > 0.15:
                        delta_t = round(0.25 * float(edge.weight) * float(up_dst.mismatch_tension), 6)
                        round_deltas[up_src.node_id] = max(round_deltas.get(up_src.node_id, 0.0), delta_t)
                        c_added += 1
                    if forward_premise_flow and up_src.mismatch_tension > 0.15:
                        delta_fwd = round(0.25 * float(edge.weight) * float(up_src.mismatch_tension), 6)
                        round_deltas[up_dst.node_id] = max(round_deltas.get(up_dst.node_id, 0.0), delta_fwd)
                        c_added += 1
                    if c_added > 0:
                        self._append_unique(src_ctx["source_nodes"], [up_dst.node_id])
                        messages_delivered += 1

                # 2. Lateral, Conflict, Falsification, and Blame Flows
                elif edge.edge_type in (
                    "co_node_of",
                    "shared_interface",
                    "falsifies",
                    "falsified_by",
                    "m3b_vs_m3c_conflict",
                    "conflict",
                    "blames_sub_node",
                    "blame",
                ):
                    if edge.edge_type in ("co_node_of", "shared_interface", "m3b_vs_m3c_conflict", "conflict"):
                        pairs: Tuple[Tuple[WarmHeader, WarmHeader], ...] = ((src, dst), (dst, src))
                    elif edge.edge_type == "falsified_by":
                        pairs = ((dst, src),)
                    else:
                        # falsifies, blames_sub_node, blame: strictly src -> dst
                        pairs = ((src, dst),)

                    is_conflict_or_blame = edge.edge_type in (
                        "falsifies",
                        "falsified_by",
                        "m3b_vs_m3c_conflict",
                        "conflict",
                        "blames_sub_node",
                        "blame",
                    )
                    neg_kind = "falsifies_edge" if edge.edge_type == "falsifies" else edge.edge_type
                    default_reason = "blame" if edge.edge_type in ("blames_sub_node", "blame") else "conflict"

                    for a_hdr, b_hdr in pairs:
                        a_ctx = self._ensure_ctx(a_hdr.node_id)
                        b_ctx = self._ensure_ctx(b_hdr.node_id)
                        negs = list(a_hdr.metadata.get("negative_constraints", [])) + list(
                            a_ctx["inherited_negatives"]
                        )
                        if is_conflict_or_blame:
                            negs.append(
                                {
                                    "kind": neg_kind,
                                    "source_node": a_hdr.node_id,
                                    "reason": edge.metadata.get("reason", default_reason),
                                }
                            )
                        n_added = self._append_unique(b_ctx["inherited_negatives"], negs)
                        latent_sent = False
                        if edge.edge_type == "shared_interface" and a_hdr.status != "falsified":
                            n_added += self._append_unique(
                                b_ctx["inherited_contracts"],
                                list(a_hdr.metadata.get("contracts", [])) + list(a_ctx["inherited_contracts"]),
                            )
                            n_added += self._append_unique(
                                b_ctx["inherited_callable_profiles"],
                                list(a_hdr.metadata.get("callable_profiles", []))
                                + list(a_ctx["inherited_callable_profiles"]),
                            )
                            self._transport_latent_edge(edge, a_hdr, b_hdr, b_ctx)
                            latent_sent = True
                        elif edge.edge_type == "co_node_of" and a_hdr.status != "falsified":
                            self._transport_latent_edge(edge, a_hdr, b_hdr, b_ctx)
                            latent_sent = True
                        if n_added > 0 or latent_sent:
                            self._append_unique(b_ctx["source_nodes"], [a_hdr.node_id])
                            messages_delivered += 1
                        if is_conflict_or_blame:
                            round_deltas[b_hdr.node_id] = max(
                                round_deltas.get(b_hdr.node_id, 0.0),
                                round(0.30 * float(edge.weight), 6),
                            )

                # 3. Verifies edge: certainty promotion (blocked if src is falsified)
                elif edge.edge_type == "verifies":
                    if src.status != "falsified" and src.certainty >= 0.8 and dst.status != "falsified":
                        dst.certainty = min(0.95, round(max(dst.certainty, 0.85 * src.certainty), 6))
                        dst_ctx = self._ensure_ctx(dst.node_id)
                        self._transport_latent_edge(edge, src, dst, dst_ctx)
                        self._append_unique(dst_ctx["source_nodes"], [src.node_id])
                        messages_delivered += 1

            for nid, dt in round_deltas.items():
                hdr = self.headers[nid]
                if not hdr.is_sacred_rung0:
                    hdr.mismatch_tension = min(1.0, round(hdr.mismatch_tension + dt, 6))
                    ctx = self._ensure_ctx(nid)
                    ctx["tension_delta"] = round(float(ctx["tension_delta"]) + dt, 6)
                    self.maybe_differentiate(nid)

        per_node_counts = _ContextIndexDict()
        per_node_counts._raw_to_uri = dict(self.received_context._raw_to_uri)
        for uri, ctx in self.received_context.items():
            per_node_counts[uri] = {
                "profiles": len(ctx.get("inherited_callable_profiles", ())),
                "negatives": len(ctx.get("inherited_negatives", ())),
                "contracts": len(ctx.get("inherited_contracts", ())),
                "partials": len(ctx.get("inherited_partials", ())),
                "tension_delta": float(ctx.get("tension_delta", 0.0)),
            }

        return {
            "rounds": int(rounds),
            "active_nodes": sorted(active_nodes),
            "active_uris": sorted(self.canonical_uri_for(nid) for nid in active_nodes),
            "messages_delivered": messages_delivered,
            "per_node_counts": per_node_counts,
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

    # -- 0_5_0_2_0_3: compute_kv_attention_gains --

    def compute_kv_attention_gains(
        self,
        node_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, Dict[str, float]]:
        """Compute smooth certainty-driven 4D KV attention gains for selected or all nodes."""
        if node_ids is not None:
            selected = [
                self.headers[self._resolve_node_id(nid)]
                for nid in node_ids
                if self._resolve_node_id(nid) in self.headers
            ]
        else:
            selected = list(self.headers.values())
        for hdr in selected:
            if hdr.mismatch_tension >= self.differentiate_tension_threshold:
                self.maybe_differentiate(hdr.node_id)
        return compute_kv_attention_gains(selected, alpha=self.alpha, num_rungs=self.num_rungs)

    # -- 0_5_0_2_0_4: apply_maxsat_revision --

    def apply_maxsat_revision(self, revision_result: Any) -> Dict[str, Any]:
        """Apply StratifiedMaxSAT retractions back onto WarmHeaders (falsify + tension + CoW)."""
        # Touch `.belief_revision` cleanly if available (for schema awareness without circularity)
        _ = _get_belief_revision_module()
        retracted_nodes: List[str] = []
        differentiated_nodes: List[str] = []
        retracted_map = getattr(revision_result, "retracted_node_ids", None) or []
        for raw_nid in retracted_map:
            nid = self._resolve_node_id(str(raw_nid))
            hdr = self.headers.get(nid)
            if hdr is None or hdr.is_sacred_rung0:
                continue
            hdr.status = "falsified"
            hdr.mismatch_tension = min(1.0, round(hdr.mismatch_tension + 0.50, 6))
            retracted_nodes.append(nid)
            if self.maybe_differentiate(nid):
                differentiated_nodes.append(nid)
            if nid in self.received_context:
                self.received_context[nid]["maxsat_retracted"] = True

        surviving_map = getattr(revision_result, "surviving_node_ids", None) or []
        for raw_nid in surviving_map:
            nid = self._resolve_node_id(str(raw_nid))
            hdr = self.headers.get(nid)
            if hdr is not None and hdr.status != "falsified":
                hdr.metadata["maxsat_survived"] = True

        return {
            "retracted_nodes": retracted_nodes,
            "differentiated_nodes": differentiated_nodes,
        }


# ---------------------------------------------------------------------------
# 0_5_0_2_1: Bidirectional Registry <-> Circuit Projection
# ---------------------------------------------------------------------------


def project_to_active_circuit(registry: Any, circuit: ActiveRCGCircuit) -> int:
    """Project all ConnectorBindings from `registry` onto `circuit` without duplicating edges."""
    if getattr(circuit, "connector_registry", None) is None:
        circuit.connector_registry = registry
    projected = 0
    connect_fn = getattr(circuit, "connect", None) or circuit.add_edge
    for b in registry.bindings:
        conn = registry.get_connector(b.connector_id)
        if b.src_node_id not in circuit.headers:
            circuit.register_node(b.src_node_id, designation="sub_node")
        if b.dst_node_id not in circuit.headers:
            circuit.register_node(b.dst_node_id, designation="node")
        eff_edge_type = (
            conn.archetype_slug
            if conn.archetype_slug in _ALL_EDGE_TYPES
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
                "operator_slot": getattr(conn, "operator_slot", None),
            },
        )
        projected += 1
    return projected


def import_from_active_circuit(
    registry: Any,
    circuit: ActiveRCGCircuit,
    *,
    commit_epoch: str = "",
) -> int:
    """Import edges from `circuit` into deduplicated ConnectorBindings on `registry`."""
    edge_type_defaults = {
        "calls": "defines_to_uses_var",
        "sub_node_of": "sub_node_of",
        "co_node_of": "produces_input_for_conode",
        "verifies": "verifies_contract",
        "falsifies": "falsifies_candidate",
        "depends_on": "depends_on",
        "specifies": "specifies",
        "data_for": "data_for",
        "shared_interface": "shared_interface",
        "m3b_vs_m3c_conflict": "m3b_vs_m3c_conflict",
        "blames_sub_node": "blames_sub_node",
        "falsified_by": "falsified_by",
    }
    imported = 0
    for e in circuit.edges:
        meta = getattr(e, "metadata", None) or {}
        cid = meta.get("connector_id")
        if cid and registry.resolve_connector_id(str(cid)) in registry.connectors:
            arch = str(cid)
        else:
            cand = edge_type_defaults.get(e.edge_type, "defines_to_uses_var")
            if registry.resolve_connector_id(cand) in registry.connectors:
                arch = cand
            else:
                arch = "defines_to_uses_var"
        registry.bind(
            arch,
            e.src_id,
            e.dst_id,
            pyramid_weight=float(getattr(e, "weight", 1.0)),
            commit_epoch=str(meta.get("commit_epoch", "") or commit_epoch),
            instance_payload_ref=str(meta.get("instance_payload_ref", "")),
        )
        imported += 1
    return imported


# ---------------------------------------------------------------------------
# 0_5_0_2_2: build_active_rcg2_context
# ---------------------------------------------------------------------------


def _default_is_handle_live(lid: str, backend: Any) -> bool:
    if not lid or backend is None:
        return False
    local_handles = getattr(backend, "local_handles", None)
    if isinstance(local_handles, Mapping):
        return lid in local_handles
    return True


def _resolve_circuit_node_id(circuit: Any, raw_nid: str) -> str:
    fn = getattr(circuit, "_resolve_node_id", None)
    if callable(fn):
        return str(fn(raw_nid))
    return str(raw_nid)


def build_active_rcg2_context(
    bridge_or_circuit: Any,
    focal_node_ids: Sequence[str],
    backend: Any,
    query_sig64: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Propagate RCG 2 circuit messages, run selective zoom, and emit latent-only 4D gain context."""
    if isinstance(bridge_or_circuit, ActiveRCGCircuit) or not hasattr(bridge_or_circuit, "circuit"):
        circuit: ActiveRCGCircuit = bridge_or_circuit
        vault = getattr(circuit, "vault", None)
        adapter = None
        node_latent_ids: Mapping[str, str] = {}
        is_handle_live = _default_is_handle_live
        alpha = float(getattr(circuit, "alpha", 0.65))
        num_rungs = int(getattr(circuit, "num_rungs", 4))
    else:
        circuit = bridge_or_circuit.circuit
        vault = getattr(bridge_or_circuit, "vault", None)
        adapter = getattr(bridge_or_circuit, "adapter", None)
        node_latent_ids = getattr(bridge_or_circuit, "_node_latent_ids", None) or {}
        is_handle_live = getattr(bridge_or_circuit, "_is_handle_live", None) or _default_is_handle_live
        alpha = float(getattr(bridge_or_circuit, "alpha", getattr(circuit, "alpha", 0.65)))
        num_rungs = int(getattr(bridge_or_circuit, "num_rungs", getattr(circuit, "num_rungs", 4)))

    seed_ids: List[str] = []
    for raw_nid in focal_node_ids:
        resolved = _resolve_circuit_node_id(circuit, raw_nid)
        if resolved in circuit.headers and resolved not in seed_ids:
            seed_ids.append(resolved)
    if seed_ids:
        circuit.propagate_messages(rounds=2, active_seed_ids=seed_ids)
        if getattr(circuit, "vault", None) is None and len(circuit.headers) > 0:
            query_arg: str | Sequence[float] = (
                query_sig64 if query_sig64 is not None else " ".join(seed_ids)
            )
            circuit.pyramid_zoom(
                query_arg,
                seed_ids,
                beam_k=max(6, len(seed_ids)),
                max_hops=2,
            )

    latent_gains: Dict[str, float] = {}
    latent_ids: List[str] = []
    if adapter is not None and vault is not None and hasattr(adapter, "build_certainty_gated_kv_plan"):
        plan = adapter.build_certainty_gated_kv_plan(
            vault,
            focal_node_ids,
            native_server_gain_supported=True,
        )
        latent_gains = dict(plan.get("per_handle_gains", {}))
        latent_ids = list(plan.get("ordered_latent_ids", []))
    else:
        gain_map = circuit.compute_kv_attention_gains(focal_node_ids)
        for fid in focal_node_ids:
            rfid = _resolve_circuit_node_id(circuit, fid)
            lid = node_latent_ids.get(fid) or node_latent_ids.get(rfid) or ""
            if lid and is_handle_live(lid, backend) and rfid in gain_map and gain_map[rfid]["gain"] > 0.0:
                latent_ids.append(lid)
                latent_gains[lid] = gain_map[rfid]["gain"]

    vault_headers = getattr(vault, "headers", {}) if vault is not None else {}
    vault_cache = getattr(vault, "content_cache", {}) if vault is not None else {}

    for fid in focal_node_ids:
        rfid = _resolve_circuit_node_id(circuit, fid)
        lid = node_latent_ids.get(fid) or node_latent_ids.get(rfid)
        if lid and lid not in latent_gains and is_handle_live(lid, backend):
            vhdr = vault_headers.get(fid) or vault_headers.get(rfid)
            chdr = circuit.headers.get(rfid)
            if chdr is not None and chdr.status == "falsified":
                continue
            u = float(vhdr.certainty_u) if vhdr is not None else (
                float(chdr.certainty) if chdr is not None else 0.65
            )
            f_u = stepping_certainty_continuum(u, alpha=alpha, num_rungs=num_rungs)
            latent_ids.append(lid)
            latent_gains[lid] = round(0.25 + 1.75 * f_u, 6)

    if query_sig64 is not None:
        for fid in focal_node_ids:
            rfid = _resolve_circuit_node_id(circuit, fid)
            hdr_obj = vault_headers.get(fid) or vault_headers.get(rfid) or circuit.headers.get(rfid)
            if hdr_obj is None:
                continue
            sim = max(0.0, cosine_sim(query_sig64, hdr_obj.key_sig64))
            modulated_any = False
            for h_hash in getattr(hdr_obj, "stack_entry_hashes", ()):
                ent = vault_cache.get(h_hash)
                if ent and ent.latent_id in latent_gains:
                    latent_gains[ent.latent_id] = round(
                        latent_gains[ent.latent_id] * (1.0 + 0.35 * sim), 6
                    )
                    modulated_any = True
            if not modulated_any:
                lid = node_latent_ids.get(fid) or node_latent_ids.get(rfid)
                if lid and lid in latent_gains:
                    latent_gains[lid] = round(latent_gains[lid] * (1.0 + 0.35 * sim), 6)

    cert_mod = _get_certainty_module()
    eval_fn = getattr(cert_mod, "evaluate_multi_axis_input_certainty", None) if cert_mod is not None else None

    headers_meta: List[Dict[str, Any]] = []
    for nid in focal_node_ids:
        rnid = _resolve_circuit_node_id(circuit, nid)
        if nid in vault_headers or rnid in vault_headers:
            vhdr = vault_headers.get(nid) or vault_headers[rnid]
            chdr = circuit.headers.get(rnid)
            u_val = float(getattr(vhdr, "certainty_u", 0.5))
            r_band = int(getattr(vhdr, "rung_band", rung_band_from_certainty(u_val)))
            desig = str(getattr(vhdr, "designation", "node"))
            v_rung0 = bool(
                getattr(vhdr, "verified_rung0", False)
                or u_val >= 0.95
                or r_band == 0
                or (chdr is not None and chdr.is_sacred_rung0)
            )
        elif rnid in circuit.headers:
            chdr = circuit.headers[rnid]
            u_val = float(chdr.certainty)
            r_band = rung_band_from_certainty(u_val)
            desig = chdr.designation
            v_rung0 = chdr.is_sacred_rung0
        else:
            continue

        if callable(eval_fn):
            ma_cert = eval_fn(
                "callable_profile" if v_rung0 else "partial_sub_node",
                source_node_id=nid,
                focal_node_id=nid,
                circuit=circuit,
                verified_rung0=v_rung0,
            )
            ma_dict = asdict(ma_cert)
        else:
            ma_dict = {
                "source_kind": "callable_profile" if v_rung0 else "partial_sub_node",
                "composite_u": round(u_val, 4),
                "certainty_f": round(stepping_certainty_continuum(u_val, alpha=alpha, num_rungs=num_rungs), 4),
                "rung_band": r_band,
            }
        headers_meta.append(
            {
                "node_id": nid,
                "designation": desig,
                "certainty_u": u_val,
                "rung_band": r_band,
                "multi_axis_certainty": ma_dict,
            }
        )

    received_context: Dict[str, Any] = {
        nid: dict(circuit.received_context[nid])
        for nid in focal_node_ids
        if nid in circuit.received_context
    }

    return {
        "latent_ids": latent_ids,
        "latent_gains": latent_gains,
        "headers": headers_meta,
        "received_context": received_context,
        "prose_leaked": False,
    }


__all__ = [
    "VALID_DESIGNATIONS",
    "VALID_EDGE_TYPES",
    "EXTENDED_EDGE_TYPES",
    "VALID_STATUSES",
    "WarmHeader",
    "EdgeRecord",
    "ActiveRCGCircuit",
    "canonical_rcg_uri",
    "deterministic_sig64",
    "cosine_sim",
    "compute_key_sig64",
    "stepping_certainty_continuum",
    "compute_stepping_sine_continuum",
    "continuum_derivative",
    "rung_band_from_certainty",
    "rung_band_from_u",
    "compute_rung_and_inertia",
    "compute_kv_attention_gains",
    "project_to_active_circuit",
    "import_from_active_circuit",
    "build_active_rcg2_context",
]
