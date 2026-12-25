"""Two-tier persistent latent vault: warm routing headers + deep KV stack."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


def _l2_normalize_64(vec: Sequence[float]) -> List[float]:
    raw = [float(vec[i]) if i < len(vec) else 0.0 for i in range(64)]
    norm_sq = sum(v * v for v in raw)
    if norm_sq <= 1e-12:
        return [0.0] * 64
    inv = 1.0 / math.sqrt(norm_sq)
    return [round(v * inv, 6) for v in raw]


def _cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b:
        return 0.0
    n = min(len(a), len(b))
    dot = sum(float(a[i]) * float(b[i]) for i in range(n))
    na = math.sqrt(sum(float(a[i]) * float(a[i]) for i in range(n)))
    nb = math.sqrt(sum(float(b[i]) * float(b[i]) for i in range(n)))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(dot / (na * nb))


@dataclass
class WarmHeader:
    """Compact RAM/JSON routing header for an RCG node."""

    node_id: str
    designation: str = "node"
    super_node_id: Optional[str] = None
    sub_node_ids: List[str] = field(default_factory=list)
    co_node_ids: List[str] = field(default_factory=list)
    distant_link_ids: List[str] = field(default_factory=list)
    tool_node_ids: List[str] = field(default_factory=list)
    key_sig64: List[float] = field(default_factory=lambda: [0.0] * 64)
    certainty_u: float = 0.5
    certainty_f: float = 0.5
    rung_band: int = 2
    blast_radius: float = 0.0
    mismatch_tension: float = 0.0
    mismatch_count: int = 0
    translator_archetype: str = "shared_code_archetype"
    differentiated: bool = False
    stack_entry_hashes: List[str] = field(default_factory=list)
    anchor_summary: str = ""
    needs_active_disambiguation: bool = False
    falsified: bool = False


@dataclass
class DeepStackEntry:
    """Append-only deep latent payload linked to a node's warm header."""

    content_hash: str
    node_id: str
    entry_kind: str
    model_id: str
    canonical_text: str
    certainty_u: float
    rung_band: int
    latent_id: str
    kv_layers: int
    kv_seq_len: int
    sig64: List[float]
    top_tokens: List[str]
    created_at: float
    verified_rung0: bool = False
    falsified: bool = False


class TwoTierLatentVault:
    """Disk-backed warm-header index + deep KV-latent stack with SHA-256 cache."""

    def __init__(self, vault_dir: str | Path, model_id: str = "Qwen/Qwen2.5-Coder-14B-Instruct") -> None:
        self.vault_dir = Path(vault_dir)
        self.model_id = str(model_id)
        self.snapshots_dir = self.vault_dir / "kv_snapshots"
        self.headers_path = self.vault_dir / "headers.json"
        self.cache_path = self.vault_dir / "content_cache.json"
        self.stack_path = self.vault_dir / "stack_entries.jsonl"
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        self.headers: Dict[str, WarmHeader] = {}
        self.content_cache: Dict[str, DeepStackEntry] = {}
        self.stack_entries: List[DeepStackEntry] = []
        self._load()

    def _load(self) -> None:
        if self.headers_path.exists():
            raw = json.loads(self.headers_path.read_text(encoding="utf-8"))
            for nid, item in raw.items():
                self.headers[nid] = WarmHeader(**item)
        if self.cache_path.exists():
            raw_c = json.loads(self.cache_path.read_text(encoding="utf-8"))
            for chash, item in raw_c.items():
                self.content_cache[chash] = DeepStackEntry(**item)
        if self.stack_path.exists():
            for ln in self.stack_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    self.stack_entries.append(DeepStackEntry(**json.loads(ln)))

    def persist(self) -> None:
        self.headers_path.write_text(
            json.dumps({k: asdict(v) for k, v in self.headers.items()}, indent=2),
            encoding="utf-8",
        )
        self.cache_path.write_text(
            json.dumps({k: asdict(v) for k, v in self.content_cache.items()}, indent=2),
            encoding="utf-8",
        )
        with self.stack_path.open("w", encoding="utf-8") as fh:
            for entry in self.stack_entries:
                fh.write(json.dumps(asdict(entry)) + "\n")

    def content_key(self, node_id: str, entry_kind: str, canonical_text: str) -> str:
        payload = f"{self.model_id}\n{node_id}\n{entry_kind}\n{canonical_text}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def register_node(
        self,
        node_id: str,
        designation: str = "node",
        super_node_id: Optional[str] = None,
        anchor_summary: str = "",
        certainty_u: float = 0.5,
        certainty_f: float = 0.5,
        rung_band: int = 2,
        translator_archetype: str = "shared_code_archetype",
    ) -> WarmHeader:
        hdr = self.headers.get(node_id)
        if hdr is None:
            hdr = WarmHeader(
                node_id=node_id,
                designation=designation,
                super_node_id=super_node_id,
                anchor_summary=anchor_summary,
                certainty_u=float(certainty_u),
                certainty_f=float(certainty_f),
                rung_band=int(rung_band),
                translator_archetype=translator_archetype,
            )
            self.headers[node_id] = hdr
        else:
            if super_node_id and hdr.super_node_id is None:
                hdr.super_node_id = super_node_id
            if anchor_summary:
                hdr.anchor_summary = anchor_summary
            if designation:
                hdr.designation = designation
        if super_node_id and super_node_id in self.headers:
            sup = self.headers[super_node_id]
            if node_id not in sup.sub_node_ids:
                sup.sub_node_ids.append(node_id)
        self.persist()
        return hdr

    def link_nodes(self, src_id: str, dst_id: str, link_kind: str = "co_node") -> None:
        if src_id not in self.headers or dst_id not in self.headers or src_id == dst_id:
            return
        src, dst = self.headers[src_id], self.headers[dst_id]
        if link_kind == "co_node":
            if dst_id not in src.co_node_ids:
                src.co_node_ids.append(dst_id)
            if src_id not in dst.co_node_ids:
                dst.co_node_ids.append(src_id)
        elif link_kind == "distant":
            if dst_id not in src.distant_link_ids:
                src.distant_link_ids.append(dst_id)
            if src_id not in dst.distant_link_ids:
                dst.distant_link_ids.append(src_id)
        elif link_kind == "tool":
            if dst_id not in src.tool_node_ids:
                src.tool_node_ids.append(dst_id)
        self.persist()

    def recompute_key_sig64(self, node_id: str, rollup_super_node: bool = False) -> None:
        hdr = self.headers.get(node_id)
        if hdr is None:
            return
        acc = [0.0] * 64
        total_w = 0.0
        for h_hash in hdr.stack_entry_hashes:
            ent = self.content_cache.get(h_hash)
            if ent is None or ent.falsified or not ent.sig64:
                continue
            w = max(0.05, float(ent.certainty_u)) * (2.0 if ent.verified_rung0 else 1.0)
            for i in range(min(64, len(ent.sig64))):
                acc[i] += w * float(ent.sig64[i])
            total_w += w
        if total_w <= 0.0 and hdr.sub_node_ids:
            for sid in hdr.sub_node_ids:
                sh = self.headers.get(sid)
                if sh is None or sh.falsified:
                    continue
                w = max(0.05, float(sh.certainty_u))
                for i in range(64):
                    acc[i] += w * float(sh.key_sig64[i])
                total_w += w
        if total_w > 0.0:
            hdr.key_sig64 = _l2_normalize_64(acc)
        if rollup_super_node and hdr.super_node_id:
            self.recompute_key_sig64(hdr.super_node_id, rollup_super_node=True)

    def encode_and_append(
        self,
        node_id: str,
        entry_kind: str,
        canonical_text: str,
        backend: Any,
        certainty_u: float = 0.5,
        rung_band: int = 2,
        verified_rung0: bool = False,
        export_snapshot: bool = False,
        rollup_super_node: bool = False,
    ) -> Tuple[DeepStackEntry, bool]:
        if node_id not in self.headers:
            self.register_node(node_id, certainty_u=certainty_u, rung_band=rung_band)
        chash = self.content_key(node_id, entry_kind, canonical_text)
        cached = self.content_cache.get(chash)
        if cached is not None:
            local_handles = getattr(backend, "local_handles", {}) or {}
            if export_snapshot and cached.latent_id not in local_handles:
                snap_file = self.snapshots_dir / f"{chash}.json"
                if snap_file.exists() and hasattr(backend, "import_handles_snapshot"):
                    backend.import_handles_snapshot(json.loads(snap_file.read_text(encoding="utf-8")))
            return cached, True

        handles = backend.encode_batch(
            [{"text": canonical_text, "tag": f"{node_id}.{entry_kind}"}],
            max_vecs=0,
        )
        h = handles[0]
        sig64 = _l2_normalize_64(getattr(h, "sig64", []))
        entry = DeepStackEntry(
            content_hash=chash,
            node_id=node_id,
            entry_kind=entry_kind,
            model_id=self.model_id,
            canonical_text=canonical_text,
            certainty_u=float(certainty_u),
            rung_band=int(rung_band),
            latent_id=str(h.latent_id),
            kv_layers=int(getattr(h, "kv_layers", 0)),
            kv_seq_len=int(getattr(h, "kv_seq_len", 0)),
            sig64=sig64,
            top_tokens=[str(t) for t in getattr(h, "top_tokens", [])],
            created_at=time.time(),
            verified_rung0=bool(verified_rung0),
            falsified=False,
        )
        if export_snapshot and hasattr(backend, "export_handles_snapshot"):
            snap = backend.export_handles_snapshot([entry.latent_id])
            (self.snapshots_dir / f"{chash}.json").write_text(json.dumps(snap), encoding="utf-8")

        self.content_cache[chash] = entry
        self.stack_entries.append(entry)
        hdr = self.headers[node_id]
        if chash not in hdr.stack_entry_hashes:
            hdr.stack_entry_hashes.append(chash)
        self.recompute_key_sig64(node_id, rollup_super_node=rollup_super_node)
        self.persist()
        return entry, False

    def ingest_python_module_ast(
        self,
        module_name: str,
        source_code: str,
        backend: Any,
        export_snapshot: bool = False,
    ) -> Dict[str, Any]:
        """Build a single-super_node AST tree + typed co-node call edges."""
        super_id = f"mod::{module_name}"
        self.register_node(super_id, designation="super_node", anchor_summary=f"Module {module_name}")
        tree = ast.parse(source_code)
        sym_sources: Dict[str, str] = {}
        ast_map: Dict[str, ast.AST] = {}
        for item in tree.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                sym_sources[item.name] = ast.unparse(item)
                ast_map[item.name] = item
                if isinstance(item, ast.ClassDef):
                    for sub in item.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            qn = f"{item.name}.{sub.name}"
                            sym_sources[qn] = ast.unparse(sub)
                            ast_map[qn] = sub

        node_ids: List[str] = []
        for sym, src in sym_sources.items():
            nid = f"{super_id}::{sym}"
            desig = "sub_node" if "." in sym else "node"
            sup = f"{super_id}::{sym.split('.', 1)[0]}" if "." in sym else super_id
            self.register_node(nid, designation=desig, super_node_id=sup, anchor_summary=sym)
            self.encode_and_append(nid, "ast_symbol", src, backend, certainty_u=0.65, rung_band=1, export_snapshot=export_snapshot, rollup_super_node=True)
            node_ids.append(nid)

        top_names = set(sym_sources.keys())
        edges: List[Tuple[str, str]] = []
        for sym, anode in ast_map.items():
            src_id = f"{super_id}::{sym}"
            refs = {n.id for n in ast.walk(anode) if isinstance(n, ast.Name) and n.id in top_names and n.id != sym}
            for ref in sorted(refs):
                dst_id = f"{super_id}::{ref}"
                self.link_nodes(src_id, dst_id, link_kind="co_node")
                edges.append((src_id, dst_id))
        return {"super_node_id": super_id, "node_ids": node_ids, "co_node_edges": edges}

    def coarse_to_fine_pyramid_zoom(
        self,
        query_sig64: Sequence[float],
        root_node_ids: Sequence[str],
        top_k: int = 3,
        max_depth: int = 3,
        tension_weight: float = 0.25,
        edge_bonus: float = 0.15,
        focal_node_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Coarse-to-fine beam traversal over warm headers, loading deep entries only for survivors."""
        q64 = _l2_normalize_64(query_sig64)
        frontier = [nid for nid in root_node_ids if nid in self.headers]
        selected_all: List[str] = []
        levels: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        focal_neighbors: Set[str] = set()
        if focal_node_id and focal_node_id in self.headers:
            fh = self.headers[focal_node_id]
            focal_neighbors.update([focal_node_id] + fh.co_node_ids + fh.tool_node_ids + ([fh.super_node_id] if fh.super_node_id else []))

        for depth in range(max_depth):
            if not frontier:
                break
            scored: List[Tuple[float, str]] = []
            for nid in frontier:
                if nid in seen:
                    continue
                seen.add(nid)
                hdr = self.headers[nid]
                sim = _cosine_sim(q64, hdr.key_sig64)
                bonus = edge_bonus if (nid in focal_neighbors or any(nid in self.headers[s].co_node_ids for s in selected_all if s in self.headers)) else 0.0
                score = sim + tension_weight * float(hdr.mismatch_tension) + bonus
                scored.append((round(score, 6), nid))
            scored.sort(key=lambda x: (-x[0], x[1]))
            kept = [nid for _, nid in scored[:top_k]]
            pruned = [nid for _, nid in scored[top_k:]]
            levels.append({"depth": depth, "scored": [{"node_id": n, "score": s} for s, n in scored], "selected": kept, "pruned": pruned})
            for nid in kept:
                if nid not in selected_all:
                    selected_all.append(nid)
            next_frontier: List[str] = []
            for nid in kept:
                hdr = self.headers[nid]
                for nxt in hdr.sub_node_ids + hdr.co_node_ids:
                    if nxt in self.headers and nxt not in seen and nxt not in next_frontier:
                        next_frontier.append(nxt)
            frontier = next_frontier

        loaded: Dict[str, List[Dict[str, Any]]] = {}
        for nid in selected_all:
            hdr = self.headers[nid]
            entries = [asdict(self.content_cache[h]) for h in hdr.stack_entry_hashes if h in self.content_cache]
            loaded[nid] = entries
        return {"levels": levels, "selected_nodes": selected_all, "loaded_deep_entries": loaded}
