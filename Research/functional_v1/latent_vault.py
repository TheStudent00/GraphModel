"""Two-tier persistent latent vault: warm routing headers + deep KV stack."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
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
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    dot = sum(float(a[i]) * float(b[i]) for i in range(n))
    na = math.sqrt(sum(float(a[i]) * float(a[i]) for i in range(n)))
    nb = math.sqrt(sum(float(b[i]) * float(b[i]) for i in range(n)))
    return float(dot / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0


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
        self.vault_dir, self.model_id = Path(vault_dir), str(model_id)
        self.snapshots_dir = self.vault_dir / "kv_snapshots"
        self.headers_path = self.vault_dir / "headers.json"
        self.cache_path = self.vault_dir / "content_cache.json"
        self.stack_path = self.vault_dir / "stack_entries.jsonl"
        os.makedirs(self.snapshots_dir, exist_ok=True)
        self.headers: Dict[str, WarmHeader] = {}
        self.content_cache: Dict[str, DeepStackEntry] = {}
        self.stack_entries: List[DeepStackEntry] = []
        self._load()

    def _load(self) -> None:
        if self.headers_path.exists():
            self.headers = {k: WarmHeader(**v) for k, v in json.loads(self.headers_path.read_text("utf-8")).items()}
        if self.cache_path.exists():
            self.content_cache = {k: DeepStackEntry(**v) for k, v in json.loads(self.cache_path.read_text("utf-8")).items()}
        if self.stack_path.exists():
            self.stack_entries = [DeepStackEntry(**json.loads(ln)) for ln in self.stack_path.read_text("utf-8").splitlines() if ln.strip()]

    def persist(self) -> None:
        self.headers_path.write_text(json.dumps({k: asdict(v) for k, v in self.headers.items()}, indent=2), "utf-8")
        self.cache_path.write_text(json.dumps({k: asdict(v) for k, v in self.content_cache.items()}, indent=2), "utf-8")
        self.stack_path.write_text("".join(json.dumps(asdict(e)) + "\n" for e in self.stack_entries), "utf-8")

    def content_key(self, node_id: str, entry_kind: str, canonical_text: str) -> str:
        return hashlib.sha256(f"{self.model_id}\n{node_id}\n{entry_kind}\n{canonical_text}".encode("utf-8")).hexdigest()

    def register_node(
        self, node_id: str, designation: str = "node", super_node_id: Optional[str] = None,
        anchor_summary: str = "", certainty_u: float = 0.5, certainty_f: float = 0.5,
        rung_band: int = 2, translator_archetype: str = "shared_code_archetype",
    ) -> WarmHeader:
        hdr = self.headers.get(node_id)
        if hdr is None:
            hdr = WarmHeader(
                node_id=node_id, designation=designation, super_node_id=super_node_id,
                anchor_summary=anchor_summary, certainty_u=float(certainty_u),
                certainty_f=float(certainty_f), rung_band=int(rung_band), translator_archetype=translator_archetype,
            )
            self.headers[node_id] = hdr
        else:
            hdr.super_node_id = hdr.super_node_id or super_node_id
            hdr.anchor_summary = anchor_summary or hdr.anchor_summary
            hdr.designation = designation or hdr.designation
        if super_node_id and super_node_id in self.headers and node_id not in self.headers[super_node_id].sub_node_ids:
            self.headers[super_node_id].sub_node_ids.append(node_id)
        self.persist()
        return hdr

    def link_nodes(self, src_id: str, dst_id: str, link_kind: str = "co_node") -> None:
        if src_id not in self.headers or dst_id not in self.headers or src_id == dst_id:
            return
        src, dst = self.headers[src_id], self.headers[dst_id]
        if link_kind in ("co_node", "distant"):
            s_attr = src.co_node_ids if link_kind == "co_node" else src.distant_link_ids
            d_attr = dst.co_node_ids if link_kind == "co_node" else dst.distant_link_ids
            if dst_id not in s_attr:
                s_attr.append(dst_id)
            if src_id not in d_attr:
                d_attr.append(src_id)
        elif link_kind == "tool" and dst_id not in src.tool_node_ids:
            src.tool_node_ids.append(dst_id)
        self.persist()

    def recompute_key_sig64(self, node_id: str, rollup_super_node: bool = False) -> None:
        hdr = self.headers.get(node_id)
        if hdr is None:
            return
        acc, total_w = [0.0] * 64, 0.0
        for h_hash in hdr.stack_entry_hashes:
            ent = self.content_cache.get(h_hash)
            if ent is None or ent.falsified or not ent.sig64:
                continue
            w = max(0.05, float(ent.certainty_u)) * (2.0 if ent.verified_rung0 else 1.0)
            for i in range(min(64, len(ent.sig64))):
                acc[i] += w * float(ent.sig64[i])
            total_w += w
        if total_w <= 0.0:
            for sid in hdr.sub_node_ids:
                sh = self.headers.get(sid)
                if sh is not None and not sh.falsified:
                    w = max(0.05, float(sh.certainty_u))
                    for i in range(64):
                        acc[i] += w * float(sh.key_sig64[i])
                    total_w += w
        if total_w > 0.0:
            hdr.key_sig64 = _l2_normalize_64(acc)
        if rollup_super_node and hdr.super_node_id:
            self.recompute_key_sig64(hdr.super_node_id, rollup_super_node=True)

    def encode_and_append(
        self, node_id: str, entry_kind: str, canonical_text: str, backend: Any,
        certainty_u: float = 0.5, rung_band: int = 2, verified_rung0: bool = False,
        export_snapshot: bool = False, rollup_super_node: bool = False,
    ) -> Tuple[DeepStackEntry, bool]:
        if node_id not in self.headers:
            self.register_node(node_id, certainty_u=certainty_u, rung_band=rung_band)
        chash = self.content_key(node_id, entry_kind, canonical_text)
        cached = self.content_cache.get(chash)
        if cached is not None:
            local_handles = getattr(backend, "local_handles", {}) or {}
            snap_file = self.snapshots_dir / f"{chash}.json"
            if export_snapshot and cached.latent_id not in local_handles and snap_file.exists() and hasattr(backend, "import_handles_snapshot"):
                backend.import_handles_snapshot(json.loads(snap_file.read_text("utf-8")))
            return cached, True

        h = backend.encode_batch([{"text": canonical_text, "tag": f"{node_id}.{entry_kind}"}], max_vecs=0)[0]
        entry = DeepStackEntry(
            content_hash=chash, node_id=node_id, entry_kind=entry_kind, model_id=self.model_id,
            canonical_text=canonical_text, certainty_u=float(certainty_u), rung_band=int(rung_band),
            latent_id=str(h.latent_id), kv_layers=int(getattr(h, "kv_layers", 0)),
            kv_seq_len=int(getattr(h, "kv_seq_len", 0)), sig64=_l2_normalize_64(getattr(h, "sig64", [])),
            top_tokens=[str(t) for t in getattr(h, "top_tokens", [])], created_at=time.time(),
            verified_rung0=bool(verified_rung0), falsified=False,
        )
        if export_snapshot and hasattr(backend, "export_handles_snapshot"):
            (self.snapshots_dir / f"{chash}.json").write_text(json.dumps(backend.export_handles_snapshot([entry.latent_id])), "utf-8")
        self.content_cache[chash] = entry
        self.stack_entries.append(entry)
        hdr = self.headers[node_id]
        if chash not in hdr.stack_entry_hashes:
            hdr.stack_entry_hashes.append(chash)
        self.recompute_key_sig64(node_id, rollup_super_node=rollup_super_node)
        self.persist()
        return entry, False

    def ingest_python_module_ast(self, module_name: str, source_code: str, backend: Any, export_snapshot: bool = False) -> Dict[str, Any]:
        """Build a single-super_node AST tree + typed co-node call edges."""
        super_id = f"mod::{module_name}"
        self.register_node(super_id, designation="super_node", anchor_summary=f"Module {module_name}")
        sym_sources: Dict[str, str] = {}
        ast_map: Dict[str, ast.AST] = {}
        for item in ast.parse(source_code).body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                sym_sources[item.name], ast_map[item.name] = ast.unparse(item), item
                if isinstance(item, ast.ClassDef):
                    for sub in item.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            qn = f"{item.name}.{sub.name}"
                            sym_sources[qn], ast_map[qn] = ast.unparse(sub), sub
        node_ids: List[str] = []
        for sym, src in sym_sources.items():
            nid = f"{super_id}::{sym}"
            sup = f"{super_id}::{sym.split('.', 1)[0]}" if "." in sym else super_id
            self.register_node(nid, designation="sub_node" if "." in sym else "node", super_node_id=sup, anchor_summary=sym)
            self.encode_and_append(nid, "ast_symbol", src, backend, certainty_u=0.65, rung_band=1, export_snapshot=export_snapshot, rollup_super_node=True)
            node_ids.append(nid)
        edges: List[Tuple[str, str]] = []
        for sym, anode in ast_map.items():
            src_id = f"{super_id}::{sym}"
            for ref in sorted({n.id for n in ast.walk(anode) if isinstance(n, ast.Name) and n.id in sym_sources and n.id != sym}):
                dst_id = f"{super_id}::{ref}"
                self.link_nodes(src_id, dst_id, link_kind="co_node")
                edges.append((src_id, dst_id))
        return {"super_node_id": super_id, "node_ids": node_ids, "co_node_edges": edges}

    def coarse_to_fine_pyramid_zoom(
        self, query_sig64: Sequence[float], root_node_ids: Sequence[str], top_k: int = 3,
        max_depth: int = 3, tension_weight: float = 0.25, edge_bonus: float = 0.15, focal_node_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Coarse-to-fine beam traversal over warm headers, loading deep entries only for survivors."""
        q64 = _l2_normalize_64(query_sig64)
        frontier = [nid for nid in root_node_ids if nid in self.headers]
        selected_all, levels, seen, focal_neighbors = [], [], set(), set()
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
                bonus = edge_bonus if (nid in focal_neighbors or any(nid in self.headers[s].co_node_ids for s in selected_all if s in self.headers)) else 0.0
                scored.append((round(_cosine_sim(q64, hdr.key_sig64) + tension_weight * float(hdr.mismatch_tension) + bonus, 6), nid))
            scored.sort(key=lambda x: (-x[0], x[1]))
            kept, pruned = [n for _, n in scored[:top_k]], [n for _, n in scored[top_k:]]
            levels.append({"depth": depth, "scored": [{"node_id": n, "score": s} for s, n in scored], "selected": kept, "pruned": pruned})
            selected_all.extend(n for n in kept if n not in selected_all)
            frontier = [nxt for n in kept for nxt in (self.headers[n].sub_node_ids + self.headers[n].co_node_ids) if nxt in self.headers and nxt not in seen]
        loaded = {nid: [asdict(self.content_cache[h]) for h in self.headers[nid].stack_entry_hashes if h in self.content_cache] for nid in selected_all}
        return {"levels": levels, "selected_nodes": selected_all, "loaded_deep_entries": loaded}
