"""Human-Knowledge Skeleton (Wikipedia Titles + TOC + Cross-Links) + On-Demand Latent RCG Hydration.

Stores compact prior knowledge skeletons in `GlobalRCGStore` under `@rcg://prior/<domain>/<page>#<section>`:
  - Initially projects ONLY English Titles + TOC headings directly into continuous latent space via `encode_batch`.
  - Attaches task `Proto-RCG` latent nodes to top-k matching skeleton nodes by `sig64` cosine similarity.
  - Lazily hydrates ONLY the touched prior sections into `status="hydrated_latent"` cached latent handles.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from latent_engine import LatentHandle, cosine_sim_sig64


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip()).strip("_")
    return cleaned or "root"


@dataclass
class KnowledgeSkeletonNode:
    """One Wikipedia-style Title or Table-of-Contents entry in `@rcg://prior/...`."""

    coord: str
    title: str
    toc_path: List[str]
    level: int
    parent: str
    wikilinks: List[str] = field(default_factory=list)
    status: str = "skeleton"  # "skeleton" | "hydrated_latent"
    latent_id: str = ""
    sig64: List[float] = field(default_factory=list)
    top_tokens: List[str] = field(default_factory=list)
    hydration_prose: str = ""

    def heading_prompt(self) -> str:
        trail = " > ".join(self.toc_path) if self.toc_path else self.title
        links = ", ".join(self.wikilinks[:6])
        return f"TITLE: {self.title} | TOC: {trail}" + (f" | LINKS: {links}" if links else "")


# Built-in CS / Math / Pure-Stdlib Software Engineering Wikipedia-style TOC Skeleton
_BUILTIN_CS_MATH_PAGES: List[Dict[str, Any]] = [
    {
        "domain": "cs_parsing",
        "page": "Config_and_Lexical_Parsing",
        "title": "Config and Lexical Parsing",
        "wikilinks": ["Escape_Sequences_and_Quoting", "Type_Conversion_and_Interpolation", "Python_Stdlib_Error_Contracts"],
        "sections": [
            ("Line Filtering and Comments", 1, "Ignore blank/whitespace-only lines and full-line comments starting with '#' after leading whitespace stripping."),
            ("INI Section Prefixes", 1, "Track active '[section]' header to namespace keys as '<section>.<key>'; top-level has no prefix; strip inner section name 'line[1:-1].strip()'; if empty (e.g. '[]' or '[  ]'), raise ValueError."),
            ("First-Equals Splitting", 1, "Require '=' on active assignment lines (else raise ValueError); split strictly on first '=' and strip key (non-empty) and value."),
        ],
    },
    {
        "domain": "cs_parsing",
        "page": "Escape_Sequences_and_Quoting",
        "title": "Escape Sequences and Quoting",
        "wikilinks": ["Config_and_Lexical_Parsing", "Type_Conversion_and_Interpolation"],
        "sections": [
            ("Double-Quoted Literals", 1, "Detect is_quoted = len(val) >= 2 and val.startswith('\"') and val.endswith('\"') FIRST before any '#' stripping; unescape '\\\"' -> '\"' and '\\\\' -> '\\' in a single pass, preserve inner '#' and '=', expand '${ref}' variables inside the string (raising KeyError if missing), and return str without bool/int casting."),
            ("Backslash Unescaping", 1, "Inside double-quoted strings, scan escapes in one pass so '\\\"' becomes '\"' and '\\\\' becomes '\\' without double-unescaping."),
            ("Unquoted Inline Comments", 1, "ONLY when not is_quoted, strip trailing '#...' inline comments (val.split('#', 1)[0].strip()) BEFORE expanding '${ref}' variables and BEFORE casting bool ('true'/'false') or signed int ('^-?\\d+$')."),
        ],
    },
    {
        "domain": "cs_parsing",
        "page": "Type_Conversion_and_Interpolation",
        "title": "Type Conversion and Interpolation",
        "wikilinks": ["Config_and_Lexical_Parsing", "Escape_Sequences_and_Quoting", "Python_Stdlib_Error_Contracts"],
        "sections": [
            ("Boolean and Integer Scalar Casting", 1, "Cast unquoted 'true'/'false' (case-insensitive) to bool, and signed integer strings matching '^-?\\d+$' (including negative ints) to int."),
            ("Variable Interpolation Semantics", 1, "Expand '${other.key}' references against already-defined keys in result; raise KeyError if target key is missing."),
            ("Safe String Coercion on Substitution", 1, "Already-parsed int or bool entries in result MUST be coerced with str(result[ref]) during substitution to prevent TypeError."),
        ],
    },
    {
        "domain": "cs_algorithms",
        "page": "Rolling_Hashes_and_Chunking",
        "title": "Rolling Hashes and Content-Defined Chunking",
        "wikilinks": ["Bitwise_and_Tree_Search", "Python_Stdlib_Error_Contracts"],
        "sections": [
            ("Gear 64-Bit Rolling Hash Table", 1, "Construct deterministic 256-entry 64-bit Gear table using MASK64=(1<<64)-1 and GEAR_SEED=0x9E3779B97F4A7C15."),
            ("Fixed vs Content-Defined Streams", 1, "Support fixed-size chunk slicing and content-defined boundaries guarded by min_size, max_size, and avg_size bitmasks."),
            ("Deterministic Piece Naming", 1, "Produce content-addressed piece names and streaming file/directory iterators using READ_BLOCK=1<<20."),
        ],
    },
    {
        "domain": "cs_finance",
        "page": "Fixed_Point_Ledger_Pricing",
        "title": "Fixed-Point Ledger Pricing and Batch Validation",
        "wikilinks": ["Python_Stdlib_Error_Contracts", "Type_Conversion_and_Interpolation"],
        "sections": [
            ("Integer Cents Arithmetic", 1, "Perform all currency and discount pricing in exact integer cents without floating-point rounding drift."),
            ("Tiered Thresholds and Caps", 1, "Apply quantity tiers, coupon percentages, minimum floors, and per-account/global batch caps with exact boundary comparisons."),
            ("Record Rejection and Flagging", 1, "Validate record schemas cleanly, accumulating accepted, rejected, total_cents, and sorted flagged_ids."),
        ],
    },
    {
        "domain": "cs_algorithms",
        "page": "Bitwise_and_Tree_Search",
        "title": "Bitwise Representations and Pruned Tree Search",
        "wikilinks": ["Rolling_Hashes_and_Chunking"],
        "sections": [
            ("Bitmask State Encoding", 1, "Represent compact finite sets and transition tables using 64-bit unsigned masks and shift operators."),
            ("Branch-and-Bound Pruning", 1, "Prune search trees early using admissible lower/upper bound invariants without mutating shared sibling state."),
        ],
    },
    {
        "domain": "cs_python",
        "page": "Python_Stdlib_Error_Contracts",
        "title": "Python Stdlib Error Contracts",
        "wikilinks": ["Config_and_Lexical_Parsing", "Type_Conversion_and_Interpolation", "Fixed_Point_Ledger_Pricing"],
        "sections": [
            ("ValueError on Malformed Syntax", 1, "Raise explicit ValueError on empty '[]' section headers, missing '=', or empty assignment keys."),
            ("KeyError on Missing References", 1, "Raise explicit KeyError when '${ref}' interpolation targets a key absent from prior parsed dictionary entries."),
            ("Zero External Dependencies", 1, "Keep generated modules pure Python standard library with deterministic behavior across edge cases."),
        ],
    },
]


class KnowledgeRCGScaffold:
    """Manages Wikipedia-style Title + TOC + Cross-Link skeletons and lazy latent hydration in `GlobalRCGStore`."""

    def __init__(self, rcg_store: Any, latent_backend: Any) -> None:
        self.rcg_store = rcg_store
        self.latent_backend = latent_backend
        self.skeleton_nodes: Dict[str, KnowledgeSkeletonNode] = {}
        self.hydrated_count: int = 0

    def _register_and_encode_nodes(self, new_nodes: List[KnowledgeSkeletonNode]) -> List[str]:
        if not new_nodes:
            return []
        items = [{"text": n.heading_prompt(), "tag": f"prior:{n.title}"} for n in new_nodes]
        handles: List[LatentHandle] = self.latent_backend.encode_batch(items, max_vecs=64)

        coords: List[str] = []
        for node, h in zip(new_nodes, handles):
            node.latent_id = h.latent_id
            node.sig64 = list(h.sig64)
            node.top_tokens = list(h.top_tokens)
            self.skeleton_nodes[node.coord] = node
            coords.append(node.coord)
            self._sync_node_to_store(node)
        return coords

    def _sync_node_to_store(self, node: KnowledgeSkeletonNode) -> None:
        if self.rcg_store is None:
            return
        co_nodes = list(node.wikilinks)
        factoids = [node.heading_prompt()]
        if node.status == "hydrated_latent" and node.hydration_prose:
            factoids.append(node.hydration_prose)
        self.rcg_store.upsert_node(
            coord=node.coord,
            parent=node.parent,
            co_nodes=co_nodes,
            factoids=factoids,
            status=node.status,
            symbols=list(node.top_tokens or []),
            tick=0,
            latent_id=node.latent_id,
            sig64=list(node.sig64),
            top_tokens=list(node.top_tokens),
        )

    def seed_builtin_cs_math_skeleton(self) -> List[str]:
        """Populate built-in multi-page CS/math Wikipedia-style TOC skeleton and project titles into latent space."""
        new_nodes: List[KnowledgeSkeletonNode] = []
        page_coords: Dict[str, str] = {
            p["page"]: f"@rcg://prior/{p['domain']}/{p['page']}#root"
            for p in _BUILTIN_CS_MATH_PAGES
        }
        for page_spec in _BUILTIN_CS_MATH_PAGES:
            domain = page_spec["domain"]
            page = page_spec["page"]
            title = page_spec["title"]
            root_coord = page_coords[page]
            link_coords = [page_coords[lk] for lk in page_spec.get("wikilinks", []) if lk in page_coords]
            sec_coords = [f"@rcg://prior/{domain}/{page}#{_slug(sec_title)}" for (sec_title, _, _) in page_spec["sections"]]

            new_nodes.append(
                KnowledgeSkeletonNode(
                    coord=root_coord,
                    title=title,
                    toc_path=[title],
                    level=0,
                    parent="@rcg://prior/root",
                    wikilinks=link_coords + sec_coords,
                    status="skeleton",
                    hydration_prose=f"Overview page for {title} linking {', '.join(page_spec.get('wikilinks', []))}.",
                )
            )
            for sec_title, lvl, contract_prose in page_spec["sections"]:
                sec_coord = f"@rcg://prior/{domain}/{page}#{_slug(sec_title)}"
                new_nodes.append(
                    KnowledgeSkeletonNode(
                        coord=sec_coord,
                        title=sec_title,
                        toc_path=[title, sec_title],
                        level=int(lvl),
                        parent=root_coord,
                        wikilinks=[root_coord] + link_coords[:2],
                        status="skeleton",
                        hydration_prose=contract_prose,
                    )
                )
        return self._register_and_encode_nodes(new_nodes)

    def ingest_wikipedia_skeleton(
        self,
        page_titles: Sequence[str],
        *,
        opener: Optional[Callable[[str], bytes]] = None,
        domain: str = "wikipedia",
        timeout_s: int = 12,
    ) -> List[str]:
        """Fetch ONLY Title + Table of Contents (`sections`) + internal `links` via MediaWiki API and encode to latent."""
        new_nodes: List[KnowledgeSkeletonNode] = []

        def _default_open(url: str) -> bytes:
            req = urllib.request.Request(url, headers={"User-Agent": "QwenGraphRCG/1.0 (knowledge skeleton)"})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return resp.read()

        fetch = opener or _default_open
        for raw_title in page_titles:
            q_title = urllib.parse.quote(raw_title.replace(" ", "_"))
            url = (
                "https://en.wikipedia.org/w/api.php"
                f"?action=parse&page={q_title}&prop=sections|links&format=json"
            )
            raw_bytes = fetch(url)
            payload = json.loads(raw_bytes.decode("utf-8"))
            parse_obj = payload.get("parse", {})
            title = str(parse_obj.get("title") or raw_title)
            page_slug = _slug(title)
            root_coord = f"@rcg://prior/{domain}/{page_slug}#root"

            links_raw = parse_obj.get("links", []) or []
            wikilink_coords = [
                f"@rcg://prior/{domain}/{_slug(str(lk.get('*', '')))}#root"
                for lk in links_raw[:16]
                if lk.get("*")
            ]
            sections_raw = parse_obj.get("sections", []) or []
            sec_coords: List[str] = []

            stack: List[Tuple[int, str, str]] = [(0, root_coord, title)]
            sec_nodes: List[KnowledgeSkeletonNode] = []
            for sec in sections_raw:
                line = str(sec.get("line") or sec.get("anchor") or "").strip()
                if not line:
                    continue
                line_clean = re.sub(r"<[^>]+>", "", line).strip()
                toc_lvl = int(sec.get("toclevel") or sec.get("level") or 1)
                while len(stack) > 1 and stack[-1][0] >= toc_lvl:
                    stack.pop()
                parent_coord = stack[-1][1]
                toc_path = [item[2] for item in stack] + [line_clean]
                sec_coord = f"@rcg://prior/{domain}/{page_slug}#{_slug(line_clean)}"
                sec_coords.append(sec_coord)
                sec_nodes.append(
                    KnowledgeSkeletonNode(
                        coord=sec_coord,
                        title=line_clean,
                        toc_path=toc_path,
                        level=toc_lvl,
                        parent=parent_coord,
                        wikilinks=[root_coord] + wikilink_coords[:3],
                        status="skeleton",
                        hydration_prose=(
                            f"Wikipedia TOC contract anchor for '{title} :: {' > '.join(toc_path)}'. "
                            f"Related cross-links: {', '.join(str(lk.get('*', '')) for lk in links_raw[:6] if lk.get('*'))}."
                        ),
                    )
                )
                stack.append((toc_lvl, sec_coord, line_clean))

            new_nodes.append(
                KnowledgeSkeletonNode(
                    coord=root_coord,
                    title=title,
                    toc_path=[title],
                    level=0,
                    parent="@rcg://prior/root",
                    wikilinks=wikilink_coords + sec_coords[:8],
                    status="skeleton",
                    hydration_prose=f"Wikipedia skeleton page '{title}' with {len(sec_nodes)} TOC headings.",
                )
            )
            new_nodes.extend(sec_nodes)

        return self._register_and_encode_nodes(new_nodes)

    @staticmethod
    def _extract_domain_tokens(text: str, extra_tokens: Optional[Sequence[str]] = None) -> set[str]:
        stop = {
            "the", "and", "for", "with", "from", "that", "this", "when", "into", "else",
            "title", "toc", "links", "verdict", "fail", "pass", "expected", "got", "error",
            "assertionerror", "none", "true", "false", "dict",
        }
        toks: set[str] = set()
        raw_words = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text or "")
        for et in extra_tokens or ():
            raw_words.extend(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", str(et)))
        for raw_w in raw_words:
            for sub in raw_w.split("_"):
                low = sub.lower()
                if len(low) < 3 or low in stop:
                    continue
                toks.add(low)
                if len(low) >= 5:
                    toks.add(low[:5])
        return toks

    def match_task_latents(
        self,
        task_latents: Sequence[LatentHandle],
        *,
        top_k: int = 2,
        min_sim: float = -1.0,
        exclude_coords: Optional[Sequence[str]] = None,
        seed_coords: Optional[Sequence[str]] = None,
    ) -> Dict[int, List[Tuple[str, float]]]:
        """Rank prior skeleton nodes via mean-centered `sig64` cosine + lexical + wikilink proximity."""
        matches: Dict[int, List[Tuple[str, float]]] = {}
        excluded = set(exclude_coords or ())
        candidates = [n for n in self.skeleton_nodes.values() if n.coord not in excluded]
        sec_candidates = [n for n in candidates if n.level >= 1]
        if sec_candidates:
            candidates = sec_candidates
        elif not candidates:
            if min_sim < 0:
                all_secs = [n for n in self.skeleton_nodes.values() if n.level >= 1]
                candidates = all_secs or list(self.skeleton_nodes.values())
            else:
                return {idx: [] for idx in range(len(task_latents))}

        # Isotropic mean-centering removes the shared embedding mean direction across skeleton nodes
        all_vecs = [n.sig64 for n in self.skeleton_nodes.values() if n.sig64]
        dim = len(all_vecs[0]) if all_vecs else 0
        mean_sig64 = (
            [sum(v[d] for v in all_vecs) / float(len(all_vecs)) for d in range(dim)]
            if dim > 0
            else []
        )

        # Wikilink + parent graph neighborhood around already-touched seed_coords
        seed_set = set(seed_coords or ())
        seed_parents: set[str] = set()
        seed_neighbors: set[str] = set()
        for sc in seed_set:
            snode = self.skeleton_nodes.get(sc)
            if snode is None:
                continue
            if snode.parent:
                seed_parents.add(snode.parent)
            for lk in snode.wikilinks:
                seed_neighbors.add(lk)

        for idx, h in enumerate(task_latents):
            q_centered = (
                [float(h.sig64[d]) - mean_sig64[d] for d in range(dim)]
                if dim > 0 and len(h.sig64) == dim
                else list(h.sig64)
            )
            q_tokens = self._extract_domain_tokens(getattr(h, "source_text", ""), getattr(h, "top_tokens", None))
            scored: List[Tuple[float, int, str]] = []
            for node in candidates:
                n_centered = (
                    [float(node.sig64[d]) - mean_sig64[d] for d in range(dim)]
                    if dim > 0 and len(node.sig64) == dim
                    else list(node.sig64)
                )
                sim = cosine_sim_sig64(q_centered, n_centered)
                node_tokens = self._extract_domain_tokens(
                    f"{node.title} {' '.join(node.toc_path)} {node.hydration_prose}",
                    node.top_tokens,
                )
                lex_bonus = 0.18 * min(5, len(q_tokens & node_tokens))
                in_graph = (
                    node.coord in seed_neighbors
                    or (bool(node.parent) and (node.parent in seed_parents or node.parent in seed_neighbors))
                    or any(lk in seed_set or lk in seed_parents for lk in node.wikilinks)
                )
                graph_bonus = 0.25 if in_graph else 0.0
                total_score = 0.45 * sim + lex_bonus + graph_bonus
                if total_score >= min_sim:
                    scored.append((total_score, node.level, node.coord))
            scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
            matches[idx] = [(coord, round(sc, 4)) for (sc, _, coord) in scored[: max(1, int(top_k))]]
        return matches

    def hydrate_node_on_demand(
        self,
        coord: str,
        *,
        prose_provider: Optional[Callable[[KnowledgeSkeletonNode], str]] = None,
    ) -> KnowledgeSkeletonNode:
        """Lazily hydrate a single touched skeleton node into `status='hydrated_latent'` cached in `GlobalRCGStore`."""
        node = self.skeleton_nodes[coord]
        if node.status == "hydrated_latent":
            return node
        prose = (
            prose_provider(node)
            if prose_provider is not None
            else (node.hydration_prose or node.heading_prompt())
        )
        node.hydration_prose = prose
        handles = self.latent_backend.encode_batch(
            [{"text": f"{node.heading_prompt()}\nCONTRACT: {prose}", "tag": f"hydrate:{node.title}"}],
            max_vecs=96,
        )
        h = handles[0]
        node.latent_id = h.latent_id
        node.sig64 = list(h.sig64)
        node.top_tokens = list(h.top_tokens)
        node.status = "hydrated_latent"
        self.hydrated_count += 1
        self._sync_node_to_store(node)
        return node

    def attach_and_hydrate_on_demand(
        self,
        task_latents: Sequence[LatentHandle],
        *,
        task_branch: str = "task",
        top_k: int = 2,
        min_sim: float = -1.0,
        hydrate: bool = True,
        prose_provider: Optional[Callable[[KnowledgeSkeletonNode], str]] = None,
        exclude_coords: Optional[Sequence[str]] = None,
        seed_coords: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Attach `@rcg://proto/<task_branch>/node_i` to top-k prior skeleton nodes and lazily hydrate them."""
        ranked = self.match_task_latents(
            task_latents,
            top_k=top_k,
            min_sim=min_sim,
            exclude_coords=exclude_coords,
            seed_coords=seed_coords,
        )
        attached_edges: List[Tuple[str, str, float]] = []
        touched_coords: List[str] = []
        hydrated_handles: List[LatentHandle] = []

        for idx, pairs in ranked.items():
            proto_coord = f"@rcg://proto/{task_branch}/node_{idx}"
            prior_coords: List[str] = []
            for prior_coord, sim in pairs:
                prior_coords.append(prior_coord)
                attached_edges.append((proto_coord, prior_coord, sim))
                if prior_coord not in touched_coords:
                    touched_coords.append(prior_coord)
                if hydrate:
                    h_node = self.hydrate_node_on_demand(prior_coord, prose_provider=prose_provider)
                    if proto_coord not in h_node.wikilinks:
                        h_node.wikilinks.append(proto_coord)
                        self._sync_node_to_store(h_node)
                    hydrated_handles.append(
                        LatentHandle(
                            latent_id=h_node.latent_id,
                            shape=(64, 3584),
                            sig64=list(h_node.sig64),
                            top_tokens=list(h_node.top_tokens),
                            role=f"prior:{h_node.title}",
                            source_text=h_node.hydration_prose,
                        )
                    )
                elif self.rcg_store is not None:
                    node = self.skeleton_nodes[prior_coord]
                    if proto_coord not in node.wikilinks:
                        node.wikilinks.append(proto_coord)
                        self._sync_node_to_store(node)

            if self.rcg_store is not None:
                proto_node = self.rcg_store.get_node(proto_coord)
                if proto_node is not None:
                    merged_co = list(dict.fromkeys(list(proto_node.get("co_nodes", [])) + prior_coords))
                    self.rcg_store.upsert_node(
                        coord=proto_coord,
                        parent=proto_node.get("parent", f"@rcg://proto/{task_branch}/root"),
                        co_nodes=merged_co,
                        factoids=list(proto_node.get("factoids", [])),
                        status=str(proto_node.get("status", "proto")),
                        symbols=list(proto_node.get("symbols", [])),
                        tick=int(proto_node.get("updated_tick", 0)),
                        latent_id=str(proto_node.get("latent_id", "")),
                        sig64=list(proto_node.get("sig64", [])),
                        top_tokens=list(proto_node.get("top_tokens", [])),
                    )

        return {
            "attached_edges": attached_edges,
            "touched_prior_coords": touched_coords,
            "hydrated_handles": hydrated_handles,
            "skeleton_total": len(self.skeleton_nodes),
            "hydrated_total": sum(1 for n in self.skeleton_nodes.values() if n.status == "hydrated_latent"),
        }
