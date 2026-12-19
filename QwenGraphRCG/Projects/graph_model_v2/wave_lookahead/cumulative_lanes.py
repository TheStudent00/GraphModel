"""4-Lane Progressive Cumulative Lookahead Extensions over `graph_model_v2` (non-mutating)."""

from __future__ import annotations

import json
import math
import re
import sys
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

PARENT_DIR = Path(__file__).resolve().parent.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

import graph_model_v2 as gm2


VALID_KINDS = ("state", "context", "service")


@dataclass
class Request:
    """Typed Request carried inside a CompositeMessage (C2)."""

    kind: str  # "state" | "context" | "service"
    rows: List[str] = field(default_factory=list)
    priority: float = 1.0
    eta: int = 1
    response_recipients: List[str] = field(default_factory=list)
    fund: float = 1000.0
    req_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    def to_plain(self) -> str:
        recips = ",".join(self.response_recipients) if self.response_recipients else "none"
        body = "\n".join(self.rows)
        return (
            f"REQUEST[id={self.req_id} | kind={self.kind} | priority={self.priority} | "
            f"eta={self.eta} | fund={self.fund:.2f} | respond_to={recips}]\n{body}"
        )


@dataclass
class Response:
    """Typed Response carried inside a CompositeMessage (C2)."""

    kind: str  # "state" | "context" | "service"
    rows: List[str] = field(default_factory=list)
    in_reply_to: str = ""

    def to_plain(self) -> str:
        body = "\n".join(self.rows)
        return f"RESPONSE[kind={self.kind} | in_reply_to={self.in_reply_to or 'none'}]\n{body}"


class CompositeMessage(gm2.Message):
    """Backward-compatible Message carrying typed `requests` and `responses` lists (C2)."""

    def __init__(
        self,
        sender: str,
        receiver: str,
        kind: str = "service",
        response_recipients: Optional[List[str]] = None,
        payload: str = "",
        tick: int = 0,
        priority: float = 1.0,
        eta_ticks: int = 1,
        fund_share: float = 1.0,
        suggested_contacts: Optional[List[str]] = None,
        doc_form: str = "",
        requests: Optional[List[Request]] = None,
        responses: Optional[List[Response]] = None,
        fund: float = 1000.0,
        raw_uncompressed_chars: int = 0,
        wire_compressed_chars: int = 0,
    ) -> None:
        recips = list(response_recipients or [])
        reqs = list(requests) if requests is not None else []
        resps = list(responses) if responses is not None else []
        if not reqs and payload:
            reqs.append(
                Request(
                    kind=kind if kind in VALID_KINDS else "service",
                    rows=[payload],
                    priority=priority,
                    eta=eta_ticks,
                    response_recipients=recips,
                    fund=fund * max(0.0, fund_share),
                )
            )
        if not payload and reqs:
            svc_reqs = [r for r in reqs if r.kind == "service"]
            chosen = svc_reqs[0] if svc_reqs else reqs[0]
            payload = "\n".join(chosen.rows)
        super().__init__(
            sender=sender,
            receiver=receiver,
            kind=kind,
            response_recipients=recips,
            payload=payload,
            tick=tick,
            priority=priority,
            eta_ticks=eta_ticks,
            fund_share=fund_share,
            suggested_contacts=list(suggested_contacts or []),
            doc_form=doc_form,
        )
        self.requests: List[Request] = reqs
        self.responses: List[Response] = resps
        self.fund: float = float(fund)
        self.raw_uncompressed_chars: int = int(raw_uncompressed_chars or len(payload))
        self.wire_compressed_chars: int = int(wire_compressed_chars or len(payload))

    def to_plain(self) -> str:
        base = super().to_plain()
        if not self.requests and not self.responses:
            return base
        env_lines = ["=== COMPOSITE_ENVELOPE ==="]
        for req in self.requests:
            env_lines.append("<<REQ_START>>")
            env_lines.append(req.to_plain())
            env_lines.append("<<REQ_END>>")
        for resp in self.responses:
            env_lines.append("<<RESP_START>>")
            env_lines.append(resp.to_plain())
            env_lines.append("<<RESP_END>>")
        return base + "\n\n" + "\n".join(env_lines)

    @classmethod
    def parse_composite_envelope(cls, plain_text: str) -> Tuple[List[Request], List[Response]]:
        reqs: List[Request] = []
        resps: List[Response] = []
        for blk in re.findall(r"<<REQ_START>>\n(.*?)\n<<REQ_END>>", plain_text, flags=re.DOTALL):
            m = re.match(
                r"REQUEST\[id=([^\s|]+)\s*\|\s*kind=([^\s|]+)\s*\|\s*priority=([0-9.\-]+)\s*\|\s*"
                r"eta=(-?\d+)\s*\|\s*fund=([0-9.\-]+)\s*\|\s*respond_to=([^\]]+)\]\n?(.*)",
                blk,
                flags=re.DOTALL,
            )
            if m:
                recips = [] if m.group(6).strip() == "none" else [x.strip() for x in m.group(6).split(",") if x.strip()]
                reqs.append(
                    Request(
                        req_id=m.group(1),
                        kind=m.group(2),
                        priority=float(m.group(3)),
                        eta=int(m.group(4)),
                        fund=float(m.group(5)),
                        response_recipients=recips,
                        rows=m.group(7).splitlines() if m.group(7) else [],
                    )
                )
        for blk in re.findall(r"<<RESP_START>>\n(.*?)\n<<RESP_END>>", plain_text, flags=re.DOTALL):
            m = re.match(
                r"RESPONSE\[kind=([^\s|]+)\s*\|\s*in_reply_to=([^\]]+)\]\n?(.*)",
                blk,
                flags=re.DOTALL,
            )
            if m:
                irt = "" if m.group(2).strip() == "none" else m.group(2).strip()
                resps.append(
                    Response(
                        kind=m.group(1),
                        in_reply_to=irt,
                        rows=m.group(3).splitlines() if m.group(3) else [],
                    )
                )
        return reqs, resps


class FundTrackingBackend:
    """Thread-safe LLMBackend wrapper tracking Complexity Fund credits and call counts (C1)."""

    def __init__(self, inner: Any, initial_fund: float = 1000.0) -> None:
        self.inner = inner
        self.initial_fund = float(initial_fund)
        self.remaining_fund = float(initial_fund)
        self.calls = 0
        self.batch_calls = 0
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def deduct(self, n_calls: int) -> float:
        with self._lock:
            self.calls += n_calls
            self.remaining_fund = max(0.0, self.remaining_fund - float(n_calls))
            return self.remaining_fund

    def complete(self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 512) -> str:
        out = self.inner.complete(role, system_prompt, user_prompt, max_new_tokens=max_new_tokens)
        self.deduct(1)
        return out

    def complete_batch(self, items: List[Tuple[str, str, str, int]]) -> List[str]:
        if hasattr(self.inner, "complete_batch"):
            outs = self.inner.complete_batch(items)
        else:
            outs = [self.inner.complete(r, s, u, max_new_tokens=m) for (r, s, u, m) in items]
        with self._lock:
            self.batch_calls += 1
        self.deduct(len(items))
        return outs


class GlobalRCGStore:
    """Persistent on-disk Global RCG working memory and Proto-RCG branch store (C4)."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.json_path = self.root_dir / "global_rcg.json"
        self.md_path = self.root_dir / "global_rcg.md"
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.reads = 0
        self.writes = 0
        self._lock = threading.Lock()
        if self.json_path.exists():
            self.load()

    def load(self) -> None:
        with self._lock:
            data = json.loads(self.json_path.read_text(encoding="utf-8"))
            self.nodes = data.get("nodes", {})

    def save(self) -> None:
        with self._lock:
            payload = {"nodes": self.nodes}
            self.json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            md_lines = ["# Global RCG Store", ""]
            for coord in sorted(self.nodes.keys()):
                n = self.nodes[coord]
                md_lines.append(
                    f"- **{coord}** (`status={n.get('status')}`, `parent={n.get('parent')}`, "
                    f"`co_nodes={n.get('co_nodes', [])}`, `symbols={n.get('symbols', [])}`)"
                )
                for f_line in n.get("factoids", [])[:3]:
                    md_lines.append(f"  - {f_line[:160]}")
            self.md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    def upsert_node(
        self,
        coord: str,
        parent: str,
        co_nodes: List[str],
        factoids: List[str],
        status: str = "proto",
        symbols: Optional[List[str]] = None,
        tick: int = 0,
    ) -> None:
        with self._lock:
            self.writes += 1
            self.nodes[coord] = {
                "coord": coord,
                "parent": parent,
                "co_nodes": list(dict.fromkeys(co_nodes)),
                "factoids": list(factoids),
                "status": status,
                "symbols": list(symbols or []),
                "updated_tick": tick,
            }
        self.save()

    def get_node(self, coord: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            self.reads += 1
            return self.nodes.get(coord)

    def get_branch_nodes(self, branch_prefix: str) -> List[Dict[str, Any]]:
        with self._lock:
            self.reads += 1
            return [n for k, n in sorted(self.nodes.items()) if k.startswith(branch_prefix)]

    def promote_branch_to_settled(self, branch_prefix: str, tick: int) -> int:
        changed = 0
        with self._lock:
            for k, n in self.nodes.items():
                if k.startswith(branch_prefix) and n.get("status") != "settled":
                    n["status"] = "settled"
                    n["updated_tick"] = tick
                    changed += 1
            if changed:
                self.writes += changed
        if changed:
            self.save()
        return changed

    def ingest_proto_leaves(
        self,
        branch: str,
        leaves: List[str],
        tick: int = 0,
        status: str = "proto",
    ) -> List[str]:
        """Persist `Proto-RCG` nodes with co_node dependency edges from shared identifiers."""
        prefix = f"@rcg://proto/{branch}"
        root_coord = f"{prefix}/root"
        token_re = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]{2,}\b")
        stop = {"the", "and", "for", "with", "from", "into", "must", "else", "true", "false", "dict", "str"}
        leaf_syms: List[List[str]] = []
        for leaf in leaves:
            syms = sorted({t for t in token_re.findall(leaf) if t.lower() not in stop})[:16]
            leaf_syms.append(syms)

        coords: List[str] = []
        self.upsert_node(
            coord=root_coord,
            parent="@rcg://global/root",
            co_nodes=[f"{prefix}/node_{i}" for i in range(len(leaves))],
            factoids=[f"Branch {branch} with {len(leaves)} leaf nodes"],
            status=status,
            symbols=sorted({s for syms in leaf_syms for s in syms})[:24],
            tick=tick,
        )
        for i, leaf in enumerate(leaves):
            coord = f"{prefix}/node_{i}"
            coords.append(coord)
            co_nodes: List[str] = []
            my_set = set(leaf_syms[i])
            for j, other_syms in enumerate(leaf_syms):
                if i == j:
                    continue
                if my_set & set(other_syms):
                    co_nodes.append(f"{prefix}/node_{j}")
            self.upsert_node(
                coord=coord,
                parent=root_coord,
                co_nodes=co_nodes,
                factoids=[leaf],
                status=status,
                symbols=leaf_syms[i],
                tick=tick,
            )
        return coords

    def render_branch_summary(self, branch_prefix: str, max_chars: int = 1600) -> str:
        nodes = self.get_branch_nodes(branch_prefix)
        if not nodes:
            return ""
        lines = [f"=== GLOBAL_RCG ({branch_prefix}, nodes={len(nodes)}) ==="]
        for n in nodes:
            fact_preview = " ".join(n.get("factoids", []))[:180].replace("\n", " ")
            lines.append(
                f"{n['coord']} [{n.get('status')}] co={n.get('co_nodes', [])[:3]} | {fact_preview}"
            )
        out = "\n".join(lines)
        return out[:max_chars]


def order_by_rcg_clustering_distance(
    items: List[str],
    rcg_store: Optional[GlobalRCGStore],
    branch_prefix: str,
) -> Tuple[List[str], List[int], List[int]]:
    """Order leaves/items by greedy shortest RCG distance (`tree_LCA_dist - co_node_bonus`), returning (ordered, perm, inv_perm)."""
    n = len(items)
    if n <= 2 or rcg_store is None:
        ident = list(range(n))
        return list(items), ident, ident

    nodes = [
        nd for nd in rcg_store.get_branch_nodes(branch_prefix)
        if not nd["coord"].endswith("/root")
    ]
    node_map: Dict[int, Dict[str, Any]] = {}
    for idx in range(n):
        if idx < len(nodes):
            node_map[idx] = nodes[idx]

    token_re = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]{2,}\b")
    item_tokens = [set(token_re.findall(it)) for it in items]

    def _dist(i: int, j: int) -> float:
        if i == j:
            return 0.0
        ni = node_map.get(i)
        nj = node_map.get(j)
        # Tree LCA distance (2 if sharing same parent, 4 if different parents)
        if ni and nj:
            lca_dist = 2.0 if ni.get("parent") == nj.get("parent") else 4.0
            co_bonus = 1.5 if nj["coord"] in ni.get("co_nodes", []) else 0.0
        else:
            lca_dist = 3.0
            co_bonus = 0.0
        shared = len(item_tokens[i] & item_tokens[j])
        return max(0.1, lca_dist - co_bonus - 0.1 * min(10, shared))

    visited = [False] * n
    # Start from highest-degree node
    degrees = [sum(1 for j in range(n) if j != i and _dist(i, j) < 2.0) for i in range(n)]
    cur = max(range(n), key=lambda idx: (degrees[idx], -idx))
    perm: List[int] = [cur]
    visited[cur] = True
    while len(perm) < n:
        nxt = min(
            (j for j in range(n) if not visited[j]),
            key=lambda j: (_dist(cur, j), j),
        )
        perm.append(nxt)
        visited[nxt] = True
        cur = nxt

    inv_perm = [0] * n
    for pos, orig_idx in enumerate(perm):
        inv_perm[orig_idx] = pos
    ordered = [items[i] for i in perm]
    return ordered, perm, inv_perm


def _marginal_zoom_cost(stack: List[str], current_zoom: int, base_section_size: int) -> int:
    total_chars = max(1, sum(len(x) for x in stack))
    next_sec = max(120, int(base_section_size) // (2 ** (current_zoom + 1)))
    return 4 * max(1, math.ceil(total_chars / next_sec))


def _parse_zoom_directive(text: str) -> str:
    m = re.search(r"(?im)^\s*ZOOM\s*:\s*(IN|HOLD|OUT)\b", text or "")
    return m.group(1).upper() if m else "HOLD"


class CumulativeTrinity(gm2.Trinity):
    """Progressive cumulative Trinity supporting C1..C6 feature flags."""

    def __init__(
        self,
        *args: Any,
        enable_c2: bool = True,
        enable_c3: bool = False,
        enable_c4: bool = False,
        enable_c5_c6: bool = False,
        rcg_store: Optional[GlobalRCGStore] = None,
        rcg_branch: str = "micro_kv_parser",
        metrics_ref: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.enable_c2 = enable_c2
        self.enable_c3 = enable_c3
        self.enable_c4 = enable_c4
        self.enable_c5_c6 = enable_c5_c6
        self.rcg_store = rcg_store
        self.rcg_branch = rcg_branch
        self.metrics_ref = metrics_ref if metrics_ref is not None else {}

    def set_unbounded_zoom(self, target_zoom: int) -> Dict[str, int]:
        """Set zoom level without any arbitrary `min(3, ...)` cap (C1)."""
        z = max(0, int(target_zoom))
        for core in self.cores():
            if z == 0:
                core.settle_zoom()
            else:
                core.set_zoom(z, base_section_size=core.base_section_size)
        return {core.name: core.zoom_level for core in self.cores()}

    def _apply_role_zoom_decision(
        self,
        ctx_out: str,
        remaining_fund: float,
        marginal_cost: int,
        verdict_pass: bool,
        tick: int,
    ) -> Dict[str, int]:
        cur_zoom = max(c.zoom_level for c in self.cores())
        directive = _parse_zoom_directive(ctx_out)
        new_zoom = cur_zoom
        reason = f"directive={directive}"
        if verdict_pass:
            new_zoom = 0
            reason = "verdict_pass_settle"
        elif directive == "IN":
            if remaining_fund >= marginal_cost:
                new_zoom = cur_zoom + 1
                reason = "role_zoom_in_funded"
            else:
                reason = "role_zoom_in_insufficient_fund"
        elif directive == "OUT":
            new_zoom = max(0, cur_zoom - 1)
            reason = "role_zoom_out"
        if new_zoom != cur_zoom:
            res = self.set_unbounded_zoom(new_zoom)
            self.metrics_ref.setdefault("zoom_transitions", []).append(
                {
                    "tick": tick,
                    "module": self.module_name,
                    "from_zoom": cur_zoom,
                    "to_zoom": new_zoom,
                    "reason": reason,
                    "marginal_cost": marginal_cost,
                    "remaining_fund": round(remaining_fund, 2),
                }
            )
            return res
        return {core.name: core.zoom_level for core in self.cores()}

    def _dereference_rcg_payload(self, text: str) -> str:
        """Expand `[RCG_REFS: ...]` coordinates from `GlobalRCGStore` when C6 is active."""
        if not (self.enable_c5_c6 and self.rcg_store is not None):
            return text
        m = re.search(r"\[RCG_REFS:\s*([^\]]+)\]", text)
        if not m:
            return text
        coords = [c.strip() for c in m.group(1).split(",") if c.strip()]
        deref_blocks: List[str] = []
        for idx, coord in enumerate(coords):
            node = self.rcg_store.get_node(coord)
            if node and node.get("factoids"):
                deref_blocks.append(f"Leaf {idx + 1} ({coord}):\n" + "\n".join(node["factoids"]))
        if not deref_blocks:
            return text
        expanded = gm2._PROJECTED_LEAVES_MARKER + "\n" + "\n".join(deref_blocks)
        return re.sub(r"\[RCG_REFS:\s*[^\]]+\]", lambda _m: expanded, text, count=1)

    def _compress_payload_with_rcg(self, payload: str, coords: List[str]) -> Tuple[str, int, int]:
        """Replace bulky projected leaves with compact RCG coordinate list (C6)."""
        raw_len = len(payload)
        if not (self.enable_c5_c6 and coords):
            return payload, raw_len, raw_len
        leaves_blk = gm2._extract_projected_leaves(payload)
        if not leaves_blk:
            return payload, raw_len, raw_len
        ref_line = "[RCG_REFS: " + ", ".join(coords) + "]"
        compressed = payload.replace(leaves_blk, ref_line, 1)
        return compressed, raw_len, len(compressed)

    def step(
        self,
        role_brief: str,
        inbox: List[gm2.Message],
        backend: Any,
        tick: int,
        tool_hook: Optional[Callable[[str, List[gm2.Message]], Tuple[bool, str]]] = None,
    ) -> Tuple[List[gm2.Message], Optional[gm2.PyramidResult]]:
        if not self.enable_c3:
            return self._step_c1_c2(role_brief, inbox, backend, tick, tool_hook=tool_hook)
        return self._step_c3_canonical(role_brief, inbox, backend, tick, tool_hook=tool_hook)

    def _build_service_input(self, svc_msgs: List[gm2.Message], tick: int = 0) -> Tuple[str, str, str, str]:
        expanded_parts: List[str] = []
        for m in svc_msgs:
            body = self._dereference_rcg_payload(m.payload)
            expanded_parts.append(f"[From {m.sender} | respond_to={m.response_recipients}]\n{body}")
        combined_payload = "\n\n".join(expanded_parts)
        canon_mod = gm2._normalize_module_name(self.module_name)
        extracted_leaves = gm2._extract_projected_leaves(combined_payload)
        if extracted_leaves and not (
            canon_mod == "coder_module"
            and self._active_projected_leaves.startswith(gm2._PROJECTED_LEAVES_MARKER)
            and extracted_leaves.startswith(gm2._TRIAGE_PARCELS_MARKER)
        ):
            self._active_projected_leaves = extracted_leaves
        extracted_canvas = gm2._extract_answer_canvas(combined_payload)
        if extracted_canvas and not (
            canon_mod == "coder_module"
            and self._active_answer_canvas
            and len(self._active_answer_canvas) > len(extracted_canvas)
        ):
            self._active_answer_canvas = extracted_canvas
        active_leaves = (
            self._active_projected_leaves
            if (canon_mod == "coder_module" and self._active_projected_leaves.startswith(gm2._PROJECTED_LEAVES_MARKER))
            else (extracted_leaves or self._active_projected_leaves)
        )
        active_canvas = self._active_answer_canvas or extracted_canvas
        if self.commons_shelf is not None and self._active_projected_leaves:
            self.commons_shelf["projected_leaves"] = self._active_projected_leaves

        if canon_mod == "input_module":
            pyramid_input = combined_payload
        else:
            stripped_payload = gm2._strip_projected_blocks(combined_payload)
            if canon_mod == "logistics_module" and extracted_leaves and len(stripped_payload) < 2500:
                compact_leaves = gm2._compact_projected_leaves_for_triage(extracted_leaves, per_leaf_chars=180)
                pyramid_parts = [p for p in (stripped_payload, compact_leaves, active_canvas) if p]
                pyramid_input = "\n\n".join(pyramid_parts) or combined_payload
            elif canon_mod.endswith("_cluster_liaison"):
                pyramid_parts = [p for p in (stripped_payload, extracted_canvas or active_canvas) if p]
                pyramid_input = "\n\n".join(pyramid_parts) or combined_payload
            else:
                if canon_mod in ("coder_module", "lab_module", "output_module"):
                    # Keep pyramid_input concise; full code/failures are supplied in extra_parts and tool_hook.
                    pyramid_input = (stripped_payload or combined_payload)[:700]
                else:
                    pyramid_input = stripped_payload or combined_payload

        # C5: reorder multi-leaf/section input by RCG Clustering Distance before Pyramid slicing
        if self.enable_c5_c6 and self.rcg_store is not None and canon_mod != "input_module":
            leaf_chunks: List[str] = []
            if extracted_leaves:
                leaf_chunks = re.split(r"(?m)^(?:Leaf|Parcel)\s+\d+[^:\n]*:\s*\n", extracted_leaves)
                leaf_chunks = [c.strip() for c in leaf_chunks if c.strip() and not c.strip().startswith("===")]
            if len(leaf_chunks) <= 2:
                proto_nodes = [
                    nd for nd in self.rcg_store.get_branch_nodes(f"@rcg://proto/{self.rcg_branch}")
                    if not nd["coord"].endswith("/root")
                ]
                if len(proto_nodes) >= 3:
                    leaf_chunks = ["\n".join(nd.get("factoids", [])) for nd in proto_nodes if nd.get("factoids")]
            if len(leaf_chunks) >= 3:
                ordered, perm, inv_perm = order_by_rcg_clustering_distance(
                    leaf_chunks, self.rcg_store, f"@rcg://proto/{self.rcg_branch}"
                )
                self.metrics_ref.setdefault("c5_cluster_reorders", []).append(
                    {"tick": tick, "module": self.module_name, "perm": perm, "inv_perm": inv_perm}
                )
                reordered_blk = "\n".join(f"Leaf {i + 1}:\n{blk}" for i, blk in enumerate(ordered))
                if extracted_leaves and extracted_leaves in pyramid_input:
                    pyramid_input = pyramid_input.replace(extracted_leaves, reordered_blk, 1)
                elif canon_mod == "logistics_module":
                    pyramid_input = f"{stripped_payload}\n\n{reordered_blk[:900]}"

        return combined_payload, pyramid_input, active_leaves, active_canvas

    def _micro_action_line(self, canon_mod: str, role_brief: str, combined_payload: str) -> str:
        if canon_mod == "input_module":
            return (
                "As G-2 Intelligence, emit standardized `[INTSUM]` preserving ALL 5 specification sections "
                "for `parse_kv_config(text: str) -> dict` plus `NEXT_RECEIVER: logistics_module` and `SUGGESTED_CONTACTS: coder_module, lab_module`."
            )
        if canon_mod.endswith("_cluster_liaison"):
            return (
                f"As internal software liaison `{self.module_name}` (AOR: {self.aor or role_brief}), "
                "emit a concise `[STAFF_REPORT]` anchored strictly to `parse_kv_config(text: str) -> dict`, edge cases, "
                "and `ETA_TICKS: 1 | FUND_SHARE: 0.5 | PRIORITY: 1.0`."
            )
        if canon_mod == "logistics_module":
            return (
                "As Operations HQ, synthesize a concise `[OPORD]` (or `[FRAGO]` if VERDICT: FAIL) for `parse_kv_config(text: str) -> dict`. "
                "End with:\nNEXT_RECEIVER: coder_module\nRESPOND_TO: lab_module, output_module\nETA_TICKS: 1\nPRIORITY: 1.0\nFUND_SHARE: 0.5\nSUGGESTED_CONTACTS: coder_module, lab_module, output_module"
            )
        if canon_mod == "coder_module":
            return (
                "Emit a 2-line `[SITREP]` and IMMEDIATELY one complete pure-stdlib Python module inside a single ```python ... ``` fenced block "
                "implementing `parse_kv_config(text: str) -> dict` (handling blank/`#` lines, `[section]` prefixes, `[]` -> ValueError, missing `=` -> ValueError, "
                "\"...\" quote unescaping keeping inner `#`, inline `#` stripping, true/false bool, `^-?\\d+$` int, and `${other.key}` interpolation raising KeyError if missing). "
                "Fix every failure if VERDICT: FAIL is present. End with NEXT_RECEIVER: lab_module."
            )
        if canon_mod == "lab_module":
            return (
                "Emit standardized `[TESTREP]` reporting exact `VERDICT: PASS` or `VERDICT: FAIL` and test counts from Tool Execution Result. "
                "Route PASS to `output_module` and FAIL to `coder_module`."
            )
        if canon_mod == "output_module":
            return (
                "Emit standardized `[DISPATCH]` containing the exact test verdict summary (including '6/6 tests passed' if present) "
                "and the verified ```python ... ``` module verbatim, followed by NEXT_RECEIVER: none."
            )
        return f"Emit concise structured response for AOR: {self.aor or role_brief}."

    def _wrap_composite_outbound(
        self,
        raw_msgs: List[gm2.Message],
        tick: int,
        remaining_fund: float,
        responses: Optional[List[Response]] = None,
        extra_requests: Optional[List[Request]] = None,
    ) -> List[gm2.Message]:
        sender = gm2._normalize_module_name(self.module_name)
        out: List[gm2.Message] = []
        coords = list(self.metrics_ref.get("proto_coords", []))
        for m in raw_msgs:
            payload = m.payload
            raw_chars = len(payload)
            wire_chars = raw_chars
            if self.enable_c5_c6 and sender in ("input_module", "logistics_module") and coords:
                payload, raw_chars, wire_chars = self._compress_payload_with_rcg(payload, coords)
                self.metrics_ref["raw_uncompressed_chars"] = self.metrics_ref.get("raw_uncompressed_chars", 0) + raw_chars
                self.metrics_ref["wire_compressed_chars"] = self.metrics_ref.get("wire_compressed_chars", 0) + wire_chars

            reqs: List[Request] = []
            if self.enable_c2:
                if extra_requests:
                    reqs.extend(extra_requests)
                reqs.append(
                    Request(
                        kind="service",
                        rows=[payload],
                        priority=m.priority,
                        eta=m.eta_ticks,
                        response_recipients=list(m.response_recipients),
                        fund=remaining_fund * max(0.0, m.fund_share),
                    )
                )
                if sender == "logistics_module":
                    reqs.append(
                        Request(
                            kind="context",
                            rows=[f"Verify invariants and zoom budget for {m.receiver} (tick={tick})."],
                            priority=0.8,
                            eta=1,
                            response_recipients=[sender],
                            fund=remaining_fund * 0.1,
                        )
                    )
                elif sender == "coder_module":
                    reqs.append(
                        Request(
                            kind="state",
                            rows=["Confirm symbol coverage `parse_kv_config` and active RCG state."],
                            priority=0.8,
                            eta=1,
                            response_recipients=[sender],
                            fund=remaining_fund * 0.1,
                        )
                    )

            cm = CompositeMessage(
                sender=m.sender,
                receiver=m.receiver,
                kind=m.kind,
                response_recipients=list(m.response_recipients),
                payload=payload,
                tick=m.tick,
                priority=m.priority,
                eta_ticks=m.eta_ticks,
                fund_share=m.fund_share,
                suggested_contacts=list(m.suggested_contacts),
                doc_form=m.doc_form,
                requests=reqs,
                responses=list(responses or []),
                fund=remaining_fund,
                raw_uncompressed_chars=raw_chars,
                wire_compressed_chars=wire_chars,
            )
            if self.enable_c2:
                # Verify round-trip serialization integrity
                parsed_reqs, parsed_resps = CompositeMessage.parse_composite_envelope(cm.to_plain())
                ok = (len(parsed_reqs) == len(reqs)) and (len(parsed_resps) == len(cm.responses))
                self.metrics_ref["composite_roundtrip_ok"] = self.metrics_ref.get("composite_roundtrip_ok", True) and ok
            out.append(cm)
        return out

    def _step_c1_c2(
        self,
        role_brief: str,
        inbox: List[gm2.Message],
        backend: Any,
        tick: int,
        tool_hook: Optional[Callable[[str, List[gm2.Message]], Tuple[bool, str]]] = None,
    ) -> Tuple[List[gm2.Message], Optional[gm2.PyramidResult]]:
        state_msgs = [m.to_plain() for m in inbox if m.kind == "state"]
        ctx_msgs = [m.to_plain() for m in inbox if m.kind == "context"]
        svc_msgs = [m for m in inbox if m.kind == "service"]
        rem_fund = float(getattr(backend, "remaining_fund", 1000.0))

        state_pyr = self.state.digest_stack("private", backend)
        prev_state = state_pyr.overview if state_pyr.overview else "\n".join(self.state.private_stack[-2:])
        prev_svc = self.service.public_stack[-1] if self.service.public_stack else ""
        id_prefix = f"Module Identity: {self.module_identity}\n" if self.module_identity else ""
        new_state = backend.complete(
            f"{self.telemetry_name}.state",
            f"{id_prefix}You maintain a module's RCG and active state in 3 crisp lines.",
            f"Module: {self.module_name} (tick {tick})\nRole: {role_brief}\nPrev State:\n{prev_state}\nPrev Svc:\n{prev_svc[:300]}\nState Msgs:\n{chr(10).join(state_msgs) or 'none'}",
            max_new_tokens=160,
        ).strip()
        self.state.private_stack.append(new_state)
        self.state.public_stack.append(new_state)

        ctx_pyr = self.context.digest_stack("private", backend)
        prev_ctx = ctx_pyr.overview if ctx_pyr.overview else (self.context.private_stack[-1] if self.context.private_stack else "")
        cur_zoom = max(c.zoom_level for c in self.cores())
        marg_cost = _marginal_zoom_cost(self.service.private_stack, cur_zoom, self.service.base_section_size)
        rem_fund = float(getattr(backend, "remaining_fund", rem_fund))
        latest_diag = "VERDICT: PASS" if any("VERDICT: PASS" in m.payload for m in svc_msgs) else (
            "VERDICT: FAIL" if any("VERDICT: FAIL" in m.payload for m in svc_msgs) else "none"
        )
        ctx_prompt = (
            f"Module: {self.module_name} (tick {tick})\n"
            f"ActiveZoomLevel: {cur_zoom} | MarginalNextZoomCost: {marg_cost} | RemainingFund: {rem_fund:.1f} | LatestDiagnostic: {latest_diag}\n"
            f"State Summary:\n{new_state}\nPrevious Context:\n{prev_ctx}\nIncoming Context:\n{chr(10).join(ctx_msgs) or 'none'}\n"
            "State invariants in 2-3 lines and end with exact line `ZOOM: IN` or `ZOOM: HOLD` or `ZOOM: OUT`."
        )
        new_ctx = backend.complete(
            f"{self.telemetry_name}.context",
            f"{id_prefix}You govern context invariants and role-based zoom.",
            ctx_prompt,
            max_new_tokens=160,
        ).strip()
        self.context.private_stack.append(new_ctx)
        self.context.public_stack.append(new_ctx)
        self._apply_role_zoom_decision(new_ctx, rem_fund, marg_cost, verdict_pass=("VERDICT: PASS" in latest_diag), tick=tick)

        if not svc_msgs:
            self.last_core_pyramids = {"state": state_pyr, "context": ctx_pyr, "service": None}
            return [], None

        combined_payload, pyramid_input, active_leaves, active_canvas = self._build_service_input(svc_msgs, tick=tick)
        pyr_res = self.service.pyramid.forward(pyramid_input, backend, task_directive="")
        self.last_core_pyramids = {"state": state_pyr, "context": ctx_pyr, "service": pyr_res}

        tool_passed = None
        tool_report = ""
        if tool_hook is not None:
            tool_passed, tool_report = tool_hook(combined_payload, svc_msgs)
            self._last_tool_passed = bool(tool_passed)

        canon_mod = gm2._normalize_module_name(self.module_name)
        leaves = pyr_res.local_down[0] if pyr_res.local_down else []
        infused = "\n\n".join(f"[{i}] {lf[:900]}" for i, lf in enumerate(leaves)) if leaves else ""
        extra_parts: List[str] = []
        if canon_mod == "coder_module":
            if "VERDICT: FAIL" in combined_payload:
                extra_parts.append(f"Latest Lab Failure & Previous Candidate:\n{gm2._strip_projected_blocks(combined_payload)}")
            if active_leaves:
                extra_parts.append(active_leaves)
            if active_canvas:
                extra_parts.append(active_canvas)
        elif canon_mod == "logistics_module":
            sub_reports = getattr(self, "_active_sub_reports", "")
            if sub_reports:
                extra_parts.append(sub_reports)
            if active_canvas:
                extra_parts.append(active_canvas)
        elif canon_mod == "output_module":
            extra_parts.append(gm2._strip_projected_blocks(combined_payload))
            if active_canvas:
                extra_parts.append(active_canvas)

        action_line = self._micro_action_line(canon_mod, role_brief, combined_payload)
        svc_max_tok = 900 if canon_mod.endswith("_cluster_liaison") else (1600 if canon_mod in ("coder_module", "output_module") else 1200)
        svc_prompt = (
            f"Module: {self.module_name} (tick {tick})\nRole: {role_brief}\n"
            f"State RCG:\n{new_state}\nContext Invariants:\n{new_ctx}\n"
            f"Pyramid Overview:\n{pyr_res.overview}\n"
            + (f"Infused Sections (count={len(leaves)}):\n{infused}\n" if infused else "")
            + (f"Tool Execution Result (passed={tool_passed}):\n{tool_report}\n" if tool_hook is not None else "")
            + ("\n\n" + "\n\n".join(extra_parts) + "\n" if extra_parts else "")
            + f"\n{action_line}"
        )
        svc_out = backend.complete(
            f"{self.telemetry_name}.service",
            f"{id_prefix}You execute the Service Core of a 5-Module Mind.",
            svc_prompt,
            max_new_tokens=svc_max_tok,
        ).strip()
        self.service.private_stack.append(svc_out)
        self.service.public_stack.append(svc_out)

        raw_out = self._route_outbound(svc_out, svc_msgs, tick, tool_passed, tool_report, pyr_res=pyr_res)
        rem_after = float(getattr(backend, "remaining_fund", rem_fund))
        resps = [Response(kind="service", rows=[svc_out[:400]], in_reply_to="svc")] if self.enable_c2 else []
        return self._wrap_composite_outbound(raw_out, tick, rem_after, responses=resps), pyr_res

    def _step_c3_canonical(
        self,
        role_brief: str,
        inbox: List[gm2.Message],
        backend: Any,
        tick: int,
        tool_hook: Optional[Callable[[str, List[gm2.Message]], Tuple[bool, str]]] = None,
    ) -> Tuple[List[gm2.Message], Optional[gm2.PyramidResult]]:
        """Canonical Block 2 4-phase trinity_step (`SUPPORT_settled_structure.md` §2)."""
        canon_mod = gm2._normalize_module_name(self.module_name)
        id_prefix = f"Module Identity: {self.module_identity}\n" if self.module_identity else ""
        rem_fund = float(getattr(backend, "remaining_fund", 1000.0))

        # Collect incoming Requests & Responses from CompositeMessage(s)
        incoming_reqs: List[Request] = []
        incoming_resps: List[Response] = []
        svc_msgs: List[gm2.Message] = []
        for m in inbox:
            if isinstance(m, CompositeMessage):
                incoming_reqs.extend(m.requests)
                incoming_resps.extend(m.responses)
            if m.kind == "service" or any(r.kind == "service" for r in getattr(m, "requests", [])):
                svc_msgs.append(m)

        # C4: Read persistent Global RCG context before stepping
        rcg_ctx = ""
        if self.enable_c4 and self.rcg_store is not None:
            rcg_ctx = self.rcg_store.render_branch_summary(f"@rcg://proto/{self.rcg_branch}")

        # --- Phase 1: Overview first (#97) ---
        if not svc_msgs:
            return [], None
        combined_payload, pyramid_input, active_leaves, active_canvas = self._build_service_input(svc_msgs, tick=tick)
        pyr_res = self.service.pyramid.forward(pyramid_input, backend, task_directive="")
        overview_t = pyr_res.overview
        leaves = pyr_res.local_down[0] if pyr_res.local_down else []

        # C4: input_module builds Proto-RCG branch on disk with co_node dependency edges
        if self.enable_c4 and self.rcg_store is not None and canon_mod == "input_module" and leaves:
            coords = self.rcg_store.ingest_proto_leaves(self.rcg_branch, leaves, tick=tick, status="proto")
            self.metrics_ref["proto_coords"] = coords
            rcg_ctx = self.rcg_store.render_branch_summary(f"@rcg://proto/{self.rcg_branch}")

        # --- Phase 2: Simultaneous 3 private[t] updates from [t-1] snapshots (#95) ---
        state_priv_tm1 = self.state.private_stack[-1] if self.state.private_stack else ""
        ctx_priv_tm1 = self.context.private_stack[-1] if self.context.private_stack else ""
        svc_priv_tm1 = self.service.private_stack[-1] if self.service.private_stack else ""
        state_pub_tm1 = self.state.public_stack[-1] if self.state.public_stack else ""
        ctx_pub_tm1 = self.context.public_stack[-1] if self.context.public_stack else ""
        svc_pub_tm1 = self.service.public_stack[-1] if self.service.public_stack else ""

        resp_text = "\n".join(r.to_plain()[:240] for r in incoming_resps) or "none"
        req_summary = "\n".join(f"- {r.kind}: {' '.join(r.rows)[:160]}" for r in incoming_reqs) or "none"
        cur_zoom = max(c.zoom_level for c in self.cores())
        marg_cost = _marginal_zoom_cost(self.service.private_stack, cur_zoom, self.service.base_section_size)
        rem_fund = float(getattr(backend, "remaining_fund", rem_fund))
        latest_diag = "VERDICT: PASS" if "VERDICT: PASS" in combined_payload else (
            "VERDICT: FAIL" if "VERDICT: FAIL" in combined_payload else "none"
        )

        batch_items = [
            (
                f"{self.telemetry_name}.state",
                f"{id_prefix}Update private State RCG from [t-1] snapshots only (independent of sibling [t] cores).",
                (
                    f"Module: {self.module_name} (tick {tick}) | Role: {role_brief}\n"
                    f"state.private[t-1]:\n{state_priv_tm1[:350]}\nstate.public[t-1]:\n{state_pub_tm1[:250]}\n"
                    f"overview[t]:\n{overview_t[:450]}\n"
                    + (f"Global RCG:\n{rcg_ctx[:500]}\n" if rcg_ctx else "")
                    + f"Incoming Responses:\n{resp_text}\nSummarize private state RCG in 3 crisp lines."
                ),
                160,
            ),
            (
                f"{self.telemetry_name}.context",
                f"{id_prefix}Update private Context invariants & ZOOM decision from [t-1] snapshots only.",
                (
                    f"Module: {self.module_name} (tick {tick})\n"
                    f"ActiveZoomLevel: {cur_zoom} | MarginalNextZoomCost: {marg_cost} | RemainingFund: {rem_fund:.1f} | LatestDiagnostic: {latest_diag}\n"
                    f"context.private[t-1]:\n{ctx_priv_tm1[:350]}\nstate.public[t-1]:\n{state_pub_tm1[:250]}\n"
                    f"overview[t]:\n{overview_t[:450]}\nIncoming Requests:\n{req_summary}\n"
                    "State invariants in 2-3 lines and end with `ZOOM: IN` or `ZOOM: HOLD` or `ZOOM: OUT`."
                ),
                160,
            ),
            (
                f"{self.telemetry_name}.service_private",
                f"{id_prefix}Update private Service working plan from [t-1] snapshots + overview[t].",
                (
                    f"Module: {self.module_name} (tick {tick}) | Role: {role_brief}\n"
                    f"service.private[t-1]:\n{svc_priv_tm1[:350]}\nservice.public[t-1]:\n{svc_pub_tm1[:250]}\n"
                    f"overview[t]:\n{overview_t[:500]}\n"
                    "Summarize private service execution strategy in 3 crisp lines."
                ),
                160,
            ),
        ]
        state_priv_t, ctx_priv_t, svc_priv_t = gm2._run_batch(backend, batch_items)
        self.state.private_stack.append(state_priv_t.strip())
        self.context.private_stack.append(ctx_priv_t.strip())
        self.service.private_stack.append(svc_priv_t.strip())

        rem_fund = float(getattr(backend, "remaining_fund", rem_fund))
        self._apply_role_zoom_decision(ctx_priv_t, rem_fund, marg_cost, verdict_pass=("VERDICT: PASS" in latest_diag), tick=tick)

        # --- Phase 3: Worked payload (#98) ---
        tool_passed = None
        tool_report = ""
        if tool_hook is not None:
            tool_passed, tool_report = tool_hook(combined_payload, svc_msgs)
            self._last_tool_passed = bool(tool_passed)
            if self.enable_c4 and self.rcg_store is not None and tool_passed is True:
                self.rcg_store.promote_branch_to_settled(f"@rcg://proto/{self.rcg_branch}", tick=tick)

        infused = "\n\n".join(f"[{i}] {lf[:900]}" for i, lf in enumerate(leaves)) if leaves else ""
        extra_parts: List[str] = []
        if rcg_ctx and canon_mod in ("logistics_module", "coder_module", "lab_module"):
            extra_parts.append(rcg_ctx)
        if canon_mod == "coder_module":
            if "VERDICT: FAIL" in combined_payload:
                extra_parts.append(f"Latest Lab Failure & Previous Candidate:\n{gm2._strip_projected_blocks(combined_payload)}")
            if active_leaves:
                extra_parts.append(active_leaves)
            if active_canvas:
                extra_parts.append(active_canvas)
        elif canon_mod == "logistics_module":
            sub_reports = getattr(self, "_active_sub_reports", "")
            if sub_reports:
                extra_parts.append(sub_reports)
            if active_canvas:
                extra_parts.append(active_canvas)
        elif canon_mod == "output_module":
            extra_parts.append(gm2._strip_projected_blocks(combined_payload))
            if active_canvas:
                extra_parts.append(active_canvas)

        action_line = self._micro_action_line(canon_mod, role_brief, combined_payload)
        svc_max_tok = 900 if canon_mod.endswith("_cluster_liaison") else (1600 if canon_mod in ("coder_module", "output_module") else 1200)
        worked_prompt = (
            f"Module: {self.module_name} (tick {tick})\nRole: {role_brief}\n"
            f"state.private[t]:\n{state_priv_t}\ncontext.private[t]:\n{ctx_priv_t}\nservice.private[t]:\n{svc_priv_t}\n"
            f"overview[t]:\n{overview_t}\n"
            + (f"local_down[0] (count={len(leaves)}):\n{infused}\n" if infused else "")
            + (f"Tool Execution Result (passed={tool_passed}):\n{tool_report}\n" if tool_hook is not None else "")
            + ("\n\n" + "\n\n".join(extra_parts) + "\n" if extra_parts else "")
            + f"\n{action_line}"
        )
        worked_t = backend.complete(
            f"{self.telemetry_name}.service",
            f"{id_prefix}Execute Service Core Phase 3 worked[t] reading all 3 private[t] cores + local_down[0].",
            worked_prompt,
            max_new_tokens=svc_max_tok,
        ).strip()
        if len(worked_t) > max(1200, self.service.section_size * 3) and canon_mod not in ("coder_module", "output_module") and not canon_mod.endswith("_cluster_liaison"):
            worked_pyr = self.service.public_pyramid.forward(worked_t, backend, task_directive="")
            worked_overview_t = worked_pyr.overview
        else:
            worked_overview_t = worked_t[:450]
        self.last_core_pyramids = {"state": None, "context": None, "service": pyr_res}

        # --- Phase 4: 3 public[t] stacks answer incoming Requests by kind (#61, #62) ---
        state_reqs = [r for r in incoming_reqs if r.kind == "state"]
        ctx_reqs = [r for r in incoming_reqs if r.kind == "context"]

        pub_batch: List[Tuple[str, str, str, int]] = []
        pub_tags: List[str] = []
        if state_reqs:
            pub_tags.append("state")
            pub_batch.append(
                (
                    f"{self.telemetry_name}.state_public",
                    f"{id_prefix}Answer incoming state Requests using state.private[t] and worked_overview[t].",
                    f"state.private[t]:\n{state_priv_t}\nworked_overview[t]:\n{worked_overview_t}\nRequests:\n"
                    + "\n".join(r.to_plain()[:240] for r in state_reqs),
                    140,
                )
            )
        if ctx_reqs:
            pub_tags.append("context")
            pub_batch.append(
                (
                    f"{self.telemetry_name}.context_public",
                    f"{id_prefix}Answer incoming context Requests using context.private[t] and emit ZOOM: IN|HOLD|OUT.",
                    f"context.private[t]:\n{ctx_priv_t}\nworked_overview[t]:\n{worked_overview_t}\nRequests:\n"
                    + "\n".join(r.to_plain()[:240] for r in ctx_reqs)
                    + "\nEnd with `ZOOM: IN` or `ZOOM: HOLD` or `ZOOM: OUT`.",
                    140,
                )
            )

        responses: List[Response] = []
        if pub_batch:
            pub_outs = gm2._run_batch(backend, pub_batch)
            for tag, out_txt in zip(pub_tags, pub_outs):
                if tag == "state":
                    self.state.public_stack.append(out_txt.strip())
                    for r in state_reqs:
                        responses.append(Response(kind="state", rows=[out_txt.strip()], in_reply_to=r.req_id))
                elif tag == "context":
                    self.context.public_stack.append(out_txt.strip())
                    for r in ctx_reqs:
                        responses.append(Response(kind="context", rows=[out_txt.strip()], in_reply_to=r.req_id))
                    self._apply_role_zoom_decision(
                        out_txt,
                        float(getattr(backend, "remaining_fund", rem_fund)),
                        marg_cost,
                        verdict_pass=(tool_passed is True),
                        tick=tick,
                    )
        else:
            self.state.public_stack.append(state_priv_t)
            self.context.public_stack.append(ctx_priv_t)

        # service_public[t] answers service Requests with worked[t]
        self.service.public_stack.append(worked_t)
        for r in incoming_reqs:
            if r.kind == "service":
                responses.append(Response(kind="service", rows=[worked_overview_t], in_reply_to=r.req_id))

        raw_out = self._route_outbound(worked_t, svc_msgs, tick, tool_passed, tool_report, pyr_res=pyr_res)
        rem_after = float(getattr(backend, "remaining_fund", rem_fund))
        return self._wrap_composite_outbound(raw_out, tick, rem_after, responses=responses), pyr_res


class CumulativeFiveModuleMind(gm2.FiveModuleMind):
    """5-Module Mind configured for one of the 4 cumulative lookahead lanes."""

    def __init__(
        self,
        lane_id: str,
        enable_c2: bool = True,
        enable_c3: bool = False,
        enable_c4: bool = False,
        enable_c5_c6: bool = False,
        rcg_dir: Optional[Path] = None,
        lab_tool_hook: Optional[Callable[[str, List[gm2.Message]], Tuple[bool, str]]] = None,
        answer_canvas: Optional[gm2.AnswerCanvas] = None,
        section_size: int = 480,
    ) -> None:
        super().__init__(
            lab_tool_hook=lab_tool_hook,
            input_section_size=section_size,
            coder_section_size=max(480, section_size),
            input_local_depth=1,
            logistics_section_size=max(480, section_size),
            logistics_local_depth=0,
            answer_canvas=answer_canvas,
        )
        self.lane_id = lane_id
        self.rcg_store = GlobalRCGStore(rcg_dir) if (enable_c4 and rcg_dir is not None) else None
        self.lane_metrics: Dict[str, Any] = {
            "lane_id": lane_id,
            "zoom_transitions": [],
            "composite_roundtrip_ok": True,
            "raw_uncompressed_chars": 0,
            "wire_compressed_chars": 0,
        }
        all_mods: List[gm2.Module] = list(self.modules.values()) + list(self.logistics_module.sub_modules.values())
        for mod in all_mods:
            old = mod.trinity
            eff_sec = max(480, mod.section_size)
            mod.trinity = CumulativeTrinity(
                old.module_name,
                section_size=eff_sec,
                local_depth=(1 if mod.name == 'input_module' else 0),
                module_identity=old.module_identity,
                pyramid_mode=old.pyramid_mode,
                commons_shelf=old.commons_shelf,
                aor=old.aor,
                parent_module=old.parent_module,
                doc_form=old.doc_form,
                pyramid_basis=old.active_pyramid_basis,
                block_count=old.service.block_count,
                enable_c2=enable_c2,
                enable_c3=enable_c3,
                enable_c4=enable_c4,
                enable_c5_c6=enable_c5_c6,
                rcg_store=self.rcg_store,
                rcg_branch="micro_kv_parser",
                metrics_ref=self.lane_metrics,
            )


def build_lane_mind(
    lane_id: str,
    lab_tool_hook: Callable[[str, List[gm2.Message]], Tuple[bool, str]],
    answer_canvas: gm2.AnswerCanvas,
    rcg_dir: Optional[Path] = None,
    section_size: int = 480,
) -> CumulativeFiveModuleMind:
    configs = {
        "lane1_c1_c2": dict(enable_c2=True, enable_c3=False, enable_c4=False, enable_c5_c6=False),
        "lane2_c1_c3": dict(enable_c2=True, enable_c3=True, enable_c4=False, enable_c5_c6=False),
        "lane3_c1_c4": dict(enable_c2=True, enable_c3=True, enable_c4=True, enable_c5_c6=False),
        "lane4_c1_c6": dict(enable_c2=True, enable_c3=True, enable_c4=True, enable_c5_c6=True),
    }
    if lane_id not in configs:
        raise ValueError(f"Unknown lane_id: {lane_id}")
    return CumulativeFiveModuleMind(
        lane_id=lane_id,
        rcg_dir=rcg_dir,
        lab_tool_hook=lab_tool_hook,
        answer_canvas=answer_canvas,
        section_size=section_size,
        **configs[lane_id],
    )
