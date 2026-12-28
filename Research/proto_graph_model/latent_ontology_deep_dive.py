"""Pure Continuous Latent-ese Recursive PlanPlan Ontology Deep-Dive Engine.

Implements `@dee`'s recursive PlanPlan ontology deep-diving inside Coder M3 while strictly
preserving the M3 Coder vs. M4 Lab separation:
  1. Pure Continuous Latent-ese Internal Reasoning (`LosslessKVLatentServerEngine.mix_batch`):
     - Every downward zoom and node-level reasoning step runs Coconut-style recurrent hidden-state
       steps (`recurrent_steps >= 1`, `text == ""`) over live GPU `LatentHandle`s (`super_node` +
       `co_node` + Pyramid context handles) with ZERO prose descriptions passed downward.
     - External token decoding happens ONLY at the minimal structured 5-field PlanPlan boundary
       (for emitting valid `CORE_*.md` files on disk and registering `WarmHeader`s + typed edges
       on `ActiveRCGCircuit`) and at final leaf AST code readout.
  2. Unbounded / Generous Recursive Depth (Decoupled from Debug Cycles):
     - Default `max_depth=None` (no artificial shallow cap; bounded only by generous safety guards
       `safety_max_depth=32`, `safety_max_nodes=256`, and branch cycle/duplicate detection).
     - Tracks `OntologyExpansionStats` completely independently of `max_debug_cycles`
       (`debug_cycles_consumed == 0` during ontology expansion).
  3. Bottom-Up Leaf Execution & Direct Leaf-Level M4 Mechanical Solver Dispatch:
     - Walks bottom-up waves (atomic `in_file: true` leaves first -> intermediate nodes -> root).
     - Dispatches concrete worked examples directly to `M4LabToolset.run_mechanical_solver_tool`
       at the atomic leaf level (zero mechanical solvers inside M3 Coder!), propagating verified
       `CallableProfile`s, `PartialSubNode`s, and `NegativeConstraint`s upward via `ActiveRCGCircuit`.

Strictly upholds PlanPlan lexical purity (`super_node`, `node`, `sub_node`, `co-node` / `co_node`
only; `in_file: true` strictly on atomic leaf nodes, omitted on folder-backed non-leaf nodes) and
`ToDo` terminology.
"""

from __future__ import annotations

import ast
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_RESEARCH_DIR = _THIS_DIR.parent
_REPO_ROOT = _RESEARCH_DIR.parent
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from Research.proto_graph_model.active_rcg_circuit import (
        ActiveRCGCircuit,
        compute_key_sig64,
    )
except ImportError:
    from active_rcg_circuit import (  # type: ignore[no-redef]
        ActiveRCGCircuit,
        compute_key_sig64,
    )

FORBIDDEN_LEXICON_RE = re.compile(
    r"\b(parent|parents|child|children|sibling|siblings|cousin|cousins|"
    r"ancestor|ancestors|descendant|descendants|orphan|orphans)\b",
    re.I,
)

_LEAF_DEFAULT_KINDS = {
    "variable",
    "constant",
    "attribute",
    "field",
    "check",
    "branch",
    "exception",
    "helper",
    "leaf",
}
_NON_LEAF_KINDS = {
    "package",
    "module",
    "subsystem",
    "component",
    "architecture",
    "engine",
    "pipeline",
    "class",
    "group",
}

LATENT_BOUNDARY_FORM_SYS = (
    "You are the `node_design` boundary serializer inside Coder M3. "
    "You are already conditioned on continuous GPU latent thought states (`mix_batch`). "
    "Emit ONLY a minimal structured YAML PlanPlan boundary form (no prose outside YAML, no `<think>`). "
    "Use ONLY PlanPlan lexicon (`super_node`, `node`, `sub_node`, `co-node`). "
    "Set `in_file: true` ONLY for small atomic leaf nodes (single short function, helper, constant, "
    "or exception) that do not need further decomposition; omit `in_file` for any multi-part node "
    "that should be deep-dived further into `sub_nodes`."
)

LATENT_BOUNDARY_FORM_PROMPT = (
    "Serialize the PlanPlan boundary form from your active continuous latent state for:\n"
    "- node_name: {node_name}\n"
    "- node_kind: {node_kind}\n"
    "- node_addr: {node_addr}\n"
    "- level: {level}\n"
    "- required_symbols_in_scope: {required_symbols}\n\n"
    "Guidelines:\n"
    "- Stay strictly grounded to the active task's latent specification: ONLY list `sub_nodes` directly needed to implement `{node_name}` (never invent unrelated generic utilities or speculative sub-layers).\n"
    "- Decompose a multi-stage component or function (e.g., parser, tokenizer, evaluator, state machine, multi-step algorithm) into 2-5 cohesive single-responsibility `sub_nodes`; for any single focused helper (~10-30 lines with one clear job), set `in_file: true` and `sub_nodes: []`.\n"
    "- Keep all `required_symbols_in_scope` explicitly represented as named nodes/sub_nodes with exact signatures.\n\n"
    "Emit ONLY YAML:\n"
    "name: {node_name}\n"
    "kind: {node_kind}\n"
    "in_file: <true ONLY if this node is already an atomic leaf, else omit>\n"
    "signature: <Python def signature if atomic leaf function/method, else omit>\n"
    "summary: <concise boundary label for CORE_*.md disk record>\n"
    "inputs: <argument types or state read>\n"
    "outputs: <return value or state produced>\n"
    "sub_nodes:\n"
    "  - name: <exact_sub_node_name>\n"
    "    kind: <subsystem | component | module | class | function | method | helper | constant | exception>\n"
    "    in_file: <true ONLY if atomic leaf, else omit>\n"
    "    signature: <optional Python def signature>\n"
    "    inputs: <sub_node inputs>\n"
    "    outputs: <sub_node outputs>\n"
    "    dependencies: <comma-separated co-node/sub_node names this piece calls, or none>\n"
)


def _slugify(raw: str, fallback: str = "node") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw or "").strip()).strip("_")
    return cleaned or fallback


def _clean_scalar(val: str) -> str:
    s = str(val or "").strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    return re.sub(r"\s+", " ", s).strip()


def _parse_bool_true(val: str) -> bool:
    return _clean_scalar(val).lower() in ("true", "yes", "1")


def _extract_handle_fields(handle_obj: Any) -> Tuple[str, List[float], int, str]:
    """Normalize either a `LatentHandle` object or a `mix_batch` dict into `(lid, sig64, k_lat, text)`."""
    if isinstance(handle_obj, dict):
        lid = str(handle_obj.get("latent_id") or "")
        sig64 = [float(x) for x in (handle_obj.get("sig64") or [])]
        k_lat = int(handle_obj.get("recurrent_steps", 0) or 0)
        txt = str(handle_obj.get("text", "") or "")
        return lid, sig64, k_lat, txt
    lid = str(getattr(handle_obj, "latent_id", "") or "")
    sig64 = [float(x) for x in (getattr(handle_obj, "sig64", None) or [])]
    k_lat = int(getattr(handle_obj, "recurrent_steps", 0) or 0)
    txt = str(getattr(handle_obj, "text", "") or "")
    return lid, sig64, k_lat, txt


def _sanitize_planplan_text(text: str) -> str:
    """Replace any accidental socio-familial term with strict PlanPlan lexicon."""
    repl = {
        "parents": "super_nodes",
        "parent": "super_node",
        "children": "sub_nodes",
        "child": "sub_node",
        "siblings": "co-nodes",
        "sibling": "co-node",
        "ancestors": "upstream_premises",
        "ancestor": "upstream_premise",
        "descendants": "downstream_dependents",
        "descendant": "downstream_dependent",
        "orphans": "unlinked_nodes",
        "orphan": "unlinked_node",
        "cousins": "co-nodes",
        "cousin": "co-node",
    }
    return FORBIDDEN_LEXICON_RE.sub(lambda m: repl.get(m.group(0).lower(), "node"), str(text or ""))


def parse_boundary_form(
    raw_text: str,
    *,
    default_name: str,
    default_kind: str = "module",
) -> Dict[str, Any]:
    """Parse the minimal YAML PlanPlan boundary form returned at the external node boundary."""
    txt = str(raw_text or "").strip()
    fenced = re.findall(r"```(?:yaml|yml|planplan|text)?\s*\n(.*?)```", txt, flags=re.S | re.I)
    body = max(fenced, key=len).strip() if fenced else txt

    form: Dict[str, Any] = {
        "name": _slugify(default_name, "node"),
        "kind": str(default_kind or "module").lower(),
        "in_file": False,
        "in_file_explicit": False,
        "signature": "",
        "summary": f"{default_kind} `{default_name}`",
        "inputs": "",
        "outputs": "",
        "sub_nodes": [],
    }

    in_sub = False
    cur_sub: Optional[Dict[str, Any]] = None
    for raw_ln in body.splitlines():
        if not raw_ln.strip() or raw_ln.lstrip().startswith("#"):
            continue
        indent = len(raw_ln) - len(raw_ln.lstrip(" "))
        ln = raw_ln.strip()
        if indent == 0 and re.match(r"^sub_nodes\s*:", ln, flags=re.I):
            in_sub = True
            rest = ln.split(":", 1)[1].strip()
            if rest == "[]":
                in_sub = False
            continue
        if not in_sub and indent == 0 and ":" in ln:
            k, v = ln.split(":", 1)
            kl = k.strip().lower()
            vc = _clean_scalar(v)
            if kl == "name" and vc and not vc.startswith("<"):
                form["name"] = _slugify(vc, form["name"])
            elif kl == "kind" and vc and not vc.startswith("<"):
                form["kind"] = vc.lower().split()[0].strip("|,")
            elif kl == "in_file" and vc and not vc.startswith("<"):
                form["in_file"] = _parse_bool_true(vc)
                form["in_file_explicit"] = True
            elif kl == "signature" and vc and not vc.startswith("<"):
                form["signature"] = vc
            elif kl in ("summary", "purpose", "definition") and vc and not vc.startswith("<"):
                form["summary"] = _sanitize_planplan_text(vc)
            elif kl == "inputs" and vc and not vc.startswith("<"):
                form["inputs"] = _sanitize_planplan_text(vc)
            elif kl == "outputs" and vc and not vc.startswith("<"):
                form["outputs"] = _sanitize_planplan_text(vc)
            continue

        if in_sub:
            if ln.startswith("- "):
                if cur_sub and cur_sub.get("name"):
                    form["sub_nodes"].append(cur_sub)
                cur_sub = {
                    "name": "",
                    "kind": "function",
                    "in_file": False,
                    "in_file_explicit": False,
                    "signature": "",
                    "summary": "",
                    "inputs": "",
                    "outputs": "",
                    "dependencies": [],
                }
                ln = ln[2:].strip()
            if cur_sub is not None and ":" in ln:
                k, v = ln.split(":", 1)
                kl = k.strip().lower()
                vc = _clean_scalar(v)
                if kl == "name" and vc and not vc.startswith("<"):
                    cur_sub["name"] = _slugify(vc, "sub_part")
                elif kl == "kind" and vc and not vc.startswith("<"):
                    cur_sub["kind"] = vc.lower().split()[0].strip("|,")
                elif kl == "in_file" and vc and not vc.startswith("<"):
                    cur_sub["in_file"] = _parse_bool_true(vc)
                    cur_sub["in_file_explicit"] = True
                elif kl == "signature" and vc and not vc.startswith("<"):
                    cur_sub["signature"] = vc
                elif kl in ("summary", "purpose", "definition") and vc and not vc.startswith("<"):
                    cur_sub["summary"] = _sanitize_planplan_text(vc)
                elif kl == "inputs" and vc and not vc.startswith("<"):
                    cur_sub["inputs"] = _sanitize_planplan_text(vc)
                elif kl == "outputs" and vc and not vc.startswith("<"):
                    cur_sub["outputs"] = _sanitize_planplan_text(vc)
                elif kl in ("dependencies", "deps", "calls") and vc and vc.lower() not in ("none", "[]", "null"):
                    raw_deps = vc.strip("[]")
                    cur_sub["dependencies"] = [
                        _slugify(tok, "") for tok in re.split(r"[,\s]+", raw_deps) if _slugify(tok, "")
                    ]

    if cur_sub and cur_sub.get("name"):
        form["sub_nodes"].append(cur_sub)

    for sn in form["sub_nodes"]:
        if not sn.get("summary"):
            sn["summary"] = f"{sn.get('kind', 'node')} `{sn['name']}` inside `{form['name']}`"
        if not sn["in_file_explicit"] and sn["kind"] in _LEAF_DEFAULT_KINDS:
            sn["in_file"] = True
    return form


@dataclass
class LatentBoundaryNode:
    """Single node in the recursively deep-dived PlanPlan ontology tree."""

    node_id: str
    addr: str
    name: str
    kind: str = "module"
    level: int = 0
    super_node_id: Optional[str] = None
    in_file: bool = False
    latent_id: str = ""
    sig64: List[float] = field(default_factory=lambda: [0.0] * 64)
    recurrent_steps: int = 0
    summary: str = ""
    signature: str = ""
    inputs: str = ""
    outputs: str = ""
    sub_node_ids: List[str] = field(default_factory=list)
    co_node_ids: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    status: str = "pending"
    solved_code: str = ""
    solved_by: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OntologyExpansionStats:
    """Expansion telemetry tracked strictly independently of `max_debug_cycles`."""

    levels_reached: int = 0
    total_nodes: int = 0
    leaf_nodes: int = 0
    non_leaf_nodes: int = 0
    latent_mix_calls: int = 0
    external_boundary_decodes: int = 0
    internal_prose_handoffs: int = 0
    debug_cycles_consumed: int = 0
    cycle_guard_hits: int = 0
    stopped_reason: str = "all_leaves_reached"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OntologyDeepDiveResult:
    """Full output of a recursive continuous Latent-ese PlanPlan ontology deep-dive."""

    root_id: str
    nodes: Dict[str, LatentBoundaryNode]
    stats: OntologyExpansionStats
    planplan_dir: Optional[str] = None
    core_files: List[str] = field(default_factory=list)
    waves_bottom_up: List[List[str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "root_id": self.root_id,
            "nodes": {k: v.to_dict() for k, v in self.nodes.items()},
            "stats": self.stats.to_dict(),
            "planplan_dir": self.planplan_dir,
            "core_files": list(self.core_files),
            "waves_bottom_up": [list(w) for w in self.waves_bottom_up],
        }


def compute_bottom_up_waves(nodes: Dict[str, LatentBoundaryNode]) -> List[List[str]]:
    """Order ontology nodes bottom-up: atomic leaves first, calling `super_node`s after all dependencies."""
    if not nodes:
        return []
    name_to_ids: Dict[str, List[str]] = {}
    for nid, nd in nodes.items():
        name_to_ids.setdefault(nd.name, []).append(nid)

    deps: Dict[str, Set[str]] = {}
    for nid, nd in nodes.items():
        dset: Set[str] = set()
        for sid in nd.sub_node_ids:
            if sid in nodes and sid != nid:
                dset.add(sid)
        for dep_name in nd.dependencies:
            if dep_name in nodes and dep_name != nid:
                dset.add(dep_name)
            else:
                for cand_id in name_to_ids.get(dep_name, []):
                    if cand_id != nid and cand_id != nd.super_node_id:
                        dset.add(cand_id)
        deps[nid] = dset

    remaining = set(nodes.keys())
    completed: Set[str] = set()
    waves: List[List[str]] = []
    while remaining:
        ready = sorted(
            [nid for nid in remaining if deps[nid].issubset(completed)],
            key=lambda x: (-nodes[x].level, nodes[x].addr, x),
        )
        if not ready:
            # Break any lateral co-node tie cleanly by deepest level first
            max_lvl = max(nodes[nid].level for nid in remaining)
            ready = sorted(
                [nid for nid in remaining if nodes[nid].level == max_lvl],
                key=lambda x: (nodes[x].addr, x),
            )
        waves.append(ready)
        completed.update(ready)
        remaining.difference_update(ready)
    return waves


def compile_recursive_planplan_tree(
    nodes: Dict[str, LatentBoundaryNode],
    root_id: str,
    out_dir: Path,
) -> List[str]:
    """Emit a valid recursive PlanPlan `CORE_*.md` hierarchy (`in_file: true` strictly on atomic leaves)."""
    plan_root = Path(out_dir) / "PlanPlan"
    plan_root.mkdir(parents=True, exist_ok=True)
    emitted: List[str] = []

    def _emit_folder_node(nid: str, folder: Path, rel_prefix: str, super_rel_path: Optional[str]) -> None:
        nd = nodes[nid]
        core_fname = "CORE_0.md" if nd.level == 0 else f"CORE_{nd.addr}_{nd.name}.md"
        core_path = folder / core_fname
        rel_self = f"{rel_prefix}/{core_fname}" if rel_prefix else core_fname
        full_plan_path = f"PlanPlan/{rel_self}"

        fm_sub_lines: List[str] = []
        md_sub_lines: List[str] = []
        folder_sub_jobs: List[Tuple[str, Path, str, str]] = []

        for sid in nd.sub_node_ids:
            sn = nodes[sid]
            sn_summary = _sanitize_planplan_text(sn.summary or f"{sn.kind} `{sn.name}`")
            if sn.in_file:
                fm_sub_lines.extend(
                    [
                        f"    - name: {sn.name}",
                        "      in_file: true",
                        f"      designation: code ({sn.kind})",
                    ]
                )
                sig_note = f" `{sn.signature}`" if sn.signature else ""
                md_sub_lines.append(f"- `{sn.name}`{sig_note} *(in_file, code ({sn.kind}))* — {sn_summary}")
            else:
                sub_folder_name = f"node_{sn.addr}_{sn.name}"
                sub_core_name = f"CORE_{sn.addr}_{sn.name}.md"
                rel_child = f"{sub_folder_name}/{sub_core_name}"
                fm_sub_lines.extend(
                    [
                        f"    - name: {sn.name}",
                        f"      path: {rel_child}",
                    ]
                )
                md_sub_lines.append(f"- [{sn.name}]({rel_child}) — {sn_summary}")
                sub_dir = folder / sub_folder_name
                sub_dir.mkdir(parents=True, exist_ok=True)
                sub_prefix = f"{rel_prefix}/{sub_folder_name}" if rel_prefix else sub_folder_name
                folder_sub_jobs.append((sid, sub_dir, sub_prefix, f"../{core_fname}"))

        super_yaml = (
            "super_node: null\n"
            if super_rel_path is None
            else (
                "super_node:\n"
                f"    name: {nodes[nd.super_node_id].name}\n"
                f"    path: {super_rel_path}\n"
            )
        )
        super_md = (
            "*(none — tree root)*"
            if super_rel_path is None
            else f"- [{nodes[nd.super_node_id].name}]({super_rel_path})"
        )
        sub_yaml = "sub_nodes: []\n" if not fm_sub_lines else "sub_nodes:\n" + "\n".join(fm_sub_lines) + "\n"
        sub_md = "*(none — leaf code node)*" if not md_sub_lines else "\n".join(md_sub_lines)
        clean_summary = _sanitize_planplan_text(nd.summary or f"{nd.kind} `{nd.name}`")
        clean_inputs = _sanitize_planplan_text(nd.inputs or "Scoped inputs from latent context")
        clean_outputs = _sanitize_planplan_text(nd.outputs or "Scoped outputs and invariants")

        content = (
            "---\n"
            f"id: {nd.node_id}\n"
            f"level: {nd.level}\n"
            "status: settled\n"
            "settled_by: node_design\n"
            f"designation: code ({nd.kind})\n"
            "node:\n"
            f"    name: {nd.name}\n"
            f"    path: {full_plan_path}\n"
            f"{super_yaml}"
            f"{sub_yaml}"
            "---\n\n"
            f"# CORE {nd.addr} — {nd.name}\n\n"
            "## metadata\n\n"
            f"- **id:** {nd.node_id}\n"
            f"- **level:** {nd.level}\n"
            "- **status:** settled\n"
            f"- **designation:** code ({nd.kind})\n"
            f"- **latent_id:** {nd.latent_id}\n\n"
            "## super_node\n\n"
            f"{super_md}\n\n"
            "## sub_nodes\n\n"
            f"{sub_md}\n\n"
            "## definition\n\n"
            f"{clean_summary}\n\n"
            "## contracts\n\n"
            f"- **inputs:** {clean_inputs}\n"
            f"- **outputs:** {clean_outputs}\n"
        )
        if FORBIDDEN_LEXICON_RE.search(content):
            content = _sanitize_planplan_text(content)
        core_path.write_text(content, encoding="utf-8")
        emitted.append(str(core_path))

        for sid, sub_dir, sub_prefix, parent_rel in folder_sub_jobs:
            _emit_folder_node(sid, sub_dir, sub_prefix, parent_rel)

    _emit_folder_node(root_id, plan_root, "", None)
    return emitted


class OntologyDeepDiver:
    """Recursive PlanPlan ontology deep-diver operating internally in pure continuous Latent-ese."""

    def __init__(
        self,
        latent_be: Any,
        *,
        circuit: Optional[ActiveRCGCircuit] = None,
        recurrent_steps: int = 4,
        max_depth: Optional[int] = None,
        safety_max_depth: int = 32,
        safety_max_nodes: int = 256,
        max_debug_cycles: int = 8,
    ) -> None:
        self.latent_be = latent_be
        self.circuit = circuit if circuit is not None else ActiveRCGCircuit()
        self.recurrent_steps = max(1, int(recurrent_steps))
        self.max_depth = max_depth
        self.safety_max_depth = max(1, int(safety_max_depth))
        self.safety_max_nodes = max(4, int(safety_max_nodes))
        self.max_debug_cycles = max(0, int(max_debug_cycles))
        self.debug_cycles_remaining = self.max_debug_cycles

    def _run_latent_mix_zoom(
        self,
        *,
        role: str,
        instruction: str,
        anchor_id: str,
        context_ids: Sequence[str],
    ) -> Tuple[str, List[float], int]:
        """Run one pure continuous Coconut `mix_batch` step (`text == ""`, zero text decoding)."""
        ordered: List[str] = []
        for lid in [anchor_id, *context_ids]:
            if lid and lid not in ordered:
                ordered.append(lid)
        res_list = self.latent_be.mix_batch(
            [
                {
                    "role": role,
                    "instruction": instruction,
                    "inputs": ordered,
                    "anchor_id": anchor_id,
                    "recurrent_steps": self.recurrent_steps,
                }
            ]
        )
        if not res_list:
            raise RuntimeError(f"mix_batch returned empty result for role={role!r}")
        lid, sig64, k_lat, txt = _extract_handle_fields(res_list[0])
        if txt.strip():
            raise RuntimeError(
                f"Internal latent mix_batch step unexpectedly decoded text ({len(txt)} chars) for {role!r}"
            )
        if not lid:
            raise RuntimeError(f"mix_batch returned empty latent_id for role={role!r}")
        if len(sig64) != 64:
            sig64 = compute_key_sig64(f"{role}:{lid}")
        return lid, sig64, max(1, k_lat)

    def _decode_boundary_form(
        self,
        *,
        node_name: str,
        node_kind: str,
        node_addr: str,
        level: int,
        node_latent_id: str,
        required_symbols: Sequence[str],
        grounding_latent_ids: Sequence[str] = (),
    ) -> Dict[str, Any]:
        """Decode ONLY the compact structured 5-field PlanPlan boundary form from `node_latent_id` + M1 Pyramid grounding latents."""
        prompt = LATENT_BOUNDARY_FORM_PROMPT.format(
            node_name=node_name,
            node_kind=node_kind,
            node_addr=node_addr,
            level=level,
            required_symbols=", ".join(required_symbols) if required_symbols else "(derive from latent state)",
        )
        eff_lids = [lid for lid in dict.fromkeys([*grounding_latent_ids, node_latent_id]) if lid]
        gen_kw: Dict[str, Any] = {
            "system": LATENT_BOUNDARY_FORM_SYS,
            "latent_ids": eff_lids,
            "prompt": prompt,
            "max_tokens": 512,
        }
        try:
            import inspect as _inspect

            sig_params = _inspect.signature(self.latent_be.generate).parameters
            if "ast_grammar_mode" in sig_params or any(
                p.kind == _inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
            ):
                gen_kw["ast_grammar_mode"] = False
        except Exception:
            pass
        gen = self.latent_be.generate(**gen_kw)
        raw_text = str(gen.get("text", "") if isinstance(gen, dict) else gen)
        return parse_boundary_form(raw_text, default_name=node_name, default_kind=node_kind)

    def _register_on_circuit(self, nd: LatentBoundaryNode) -> None:
        designation = "super_node" if nd.level == 0 else ("sub_node" if nd.in_file else "node")
        self.circuit.register_node(
            node_id=nd.node_id,
            designation=designation,
            key_sig64=nd.sig64,
            certainty=0.65 if nd.in_file else 0.60,
            status="pending",
            metadata={
                "name": nd.name,
                "addr": nd.addr,
                "kind": nd.kind,
                "level": nd.level,
                "in_file": nd.in_file,
                "latent_id": nd.latent_id,
                "signature": nd.signature,
                "inputs": nd.inputs,
                "outputs": nd.outputs,
            },
            deep_payload={
                "canonical_text": f"{nd.kind} {nd.name}: {nd.summary}",
                "latent_id": nd.latent_id,
                "entry_kind": "planplan_boundary_node",
            },
        )
        if nd.super_node_id and nd.super_node_id in self.circuit.headers:
            self.circuit.add_edge(nd.node_id, nd.super_node_id, "sub_node_of")

    def deep_dive(
        self,
        *,
        root_name: str,
        root_latent_id: str,
        root_kind: str = "module",
        pyramid_context_ids: Sequence[str] = (),
        required_symbols: Sequence[str] = (),
        out_dir: Optional[Path] = None,
    ) -> OntologyDeepDiveResult:
        """Recursively deep-dive from `root_latent_id` down to atomic `in_file: true` leaves."""
        effective_max_depth = self.max_depth if self.max_depth is not None else self.safety_max_depth
        stats = OntologyExpansionStats(debug_cycles_consumed=0, internal_prose_handoffs=0)
        nodes: Dict[str, LatentBoundaryNode] = {}

        root_slug = _slugify(root_name, "root_module")
        root_id = f"0_{root_slug}"

        def _visit(
            *,
            node_id: str,
            addr: str,
            name: str,
            kind: str,
            level: int,
            super_node_id: Optional[str],
            super_latent_id: str,
            co_node_latent_ids: Sequence[str],
            branch_seen: Set[Tuple[str, str]],
            declared_in_file: bool,
            declared_sig: str,
            declared_deps: Sequence[str],
            declared_inputs: str,
            declared_outputs: str,
            declared_summary: str,
        ) -> LatentBoundaryNode:
            # 1. Pure continuous Latent-ese internal zoom step (`text == ""`, zero prose passed down!)
            # Always keep `root_latent_id` + `pyramid_context_ids` in context so deep levels stay grounded
            # to the real M1 Pyramid KV cache without multi-hop semantic drift.
            node_lid, node_sig64, k_lat = self._run_latent_mix_zoom(
                role=f"node_design_L{level}_{name}",
                instruction=f"latent_zoom:{addr}:{name}:{kind}",
                anchor_id=super_latent_id,
                context_ids=[root_latent_id, *co_node_latent_ids[-3:], *pyramid_context_ids[:2]],
            )
            stats.latent_mix_calls += 1
            stats.levels_reached = max(stats.levels_reached, level)

            # Fast atomic leaf path when enclosing boundary already settled this leaf
            if declared_in_file:
                leaf = LatentBoundaryNode(
                    node_id=node_id,
                    addr=addr,
                    name=name,
                    kind=kind,
                    level=level,
                    super_node_id=super_node_id,
                    in_file=True,
                    latent_id=node_lid,
                    sig64=node_sig64,
                    recurrent_steps=k_lat,
                    summary=declared_summary or f"{kind} `{name}`",
                    signature=declared_sig,
                    inputs=declared_inputs,
                    outputs=declared_outputs,
                    dependencies=list(declared_deps),
                )
                nodes[node_id] = leaf
                self._register_on_circuit(leaf)
                return leaf

            # 2. External boundary decode ONLY (minimal 5-field YAML form, grounded on M1 Pyramid + `node_lid`)
            form = self._decode_boundary_form(
                node_name=name,
                node_kind=kind,
                node_addr=addr,
                level=level,
                node_latent_id=node_lid,
                required_symbols=required_symbols if level == 0 else (),
                grounding_latent_ids=[root_latent_id, *pyramid_context_ids[:2]],
            )
            stats.external_boundary_decodes += 1

            raw_subs: List[Dict[str, Any]] = list(form.get("sub_nodes") or [])
            is_atomic_leaf = bool(form.get("in_file", False)) or (len(raw_subs) == 0)

            # Guard against safety ceilings without ever consuming debug cycles
            if not is_atomic_leaf and level >= effective_max_depth:
                stats.stopped_reason = "safety_ceiling"
                is_atomic_leaf = True
                raw_subs = []

            nd = LatentBoundaryNode(
                node_id=node_id,
                addr=addr,
                name=name,
                kind=str(form.get("kind") or kind),
                level=level,
                super_node_id=super_node_id,
                in_file=is_atomic_leaf,
                latent_id=node_lid,
                sig64=node_sig64,
                recurrent_steps=k_lat,
                summary=str(form.get("summary") or declared_summary or f"{kind} `{name}`"),
                signature=str(form.get("signature") or declared_sig or ""),
                inputs=str(form.get("inputs") or declared_inputs or ""),
                outputs=str(form.get("outputs") or declared_outputs or ""),
                dependencies=list(declared_deps),
            )
            nodes[node_id] = nd
            self._register_on_circuit(nd)

            if is_atomic_leaf:
                return nd

            next_branch_seen = set(branch_seen) | {(name.lower(), nd.kind.lower())}
            created_co_ids: List[str] = []
            created_co_lids: List[str] = []

            for idx, sn in enumerate(raw_subs):
                if len(nodes) >= self.safety_max_nodes:
                    stats.stopped_reason = "safety_ceiling"
                    break
                sn_name = _slugify(str(sn.get("name") or f"part_{idx}"), f"part_{idx}")
                sn_kind = str(sn.get("kind") or "function").lower()
                sn_addr = f"{addr}_{idx}"
                sn_id = f"{sn_addr}_{sn_name}"
                sn_sig_key = (sn_name.lower(), sn_kind)

                # Cycle / duplicate-split guard on the current branch
                is_cycle_dup = (sn_sig_key in next_branch_seen) or (sn_name.lower() == name.lower())
                if is_cycle_dup:
                    stats.cycle_guard_hits += 1
                    stats.stopped_reason = "cycle_guard"
                    continue

                sn_in_file = bool(sn.get("in_file", False))
                if not sn.get("in_file_explicit") and sn_kind in _LEAF_DEFAULT_KINDS:
                    sn_in_file = True
                if sn_kind in _NON_LEAF_KINDS and not sn.get("in_file_explicit"):
                    sn_in_file = False
                # At Level 0, always let non-trivial callable/class/component nodes run their own
                # zoomed continuous Latent-ese boundary check at Level 1 so complex functions
                # (parsers, tokenizers, evaluators) decompose into atomic Level-2+ sub_nodes
                # instead of being prematurely flattened by the root.
                if level == 0 and sn_kind not in _LEAF_DEFAULT_KINDS:
                    sn_in_file = False

                child_nd = _visit(
                    node_id=sn_id,
                    addr=sn_addr,
                    name=sn_name,
                    kind=sn_kind,
                    level=level + 1,
                    super_node_id=node_id,
                    super_latent_id=node_lid,
                    co_node_latent_ids=created_co_lids,
                    branch_seen=next_branch_seen,
                    declared_in_file=sn_in_file,
                    declared_sig=str(sn.get("signature") or ""),
                    declared_deps=list(sn.get("dependencies") or []),
                    declared_inputs=str(sn.get("inputs") or ""),
                    declared_outputs=str(sn.get("outputs") or ""),
                    declared_summary=str(sn.get("summary") or ""),
                )
                nd.sub_node_ids.append(child_nd.node_id)
                created_co_ids.append(child_nd.node_id)
                created_co_lids.append(child_nd.latent_id)

            # If cycle guard filtered every proposed sub_node, settle this node cleanly as a leaf
            if not nd.sub_node_ids:
                nd.in_file = True
                if node_id in self.circuit.headers:
                    self.circuit.headers[node_id].metadata["in_file"] = True

            # Wire lateral co_node_of edges and explicit `calls` edges between immediate sub_nodes
            sub_by_name = {nodes[cid].name: cid for cid in created_co_ids}
            for cid in created_co_ids:
                c_nd = nodes[cid]
                c_nd.co_node_ids = [oid for oid in created_co_ids if oid != cid]
                for oid in c_nd.co_node_ids:
                    self.circuit.add_edge(cid, oid, "co_node_of", weight=0.6)
                for dep_nm in c_nd.dependencies:
                    dep_id = sub_by_name.get(dep_nm)
                    if dep_id and dep_id != cid:
                        self.circuit.add_edge(cid, dep_id, "calls", weight=1.0)
            return nd

        _visit(
            node_id=root_id,
            addr="0",
            name=root_slug,
            kind=root_kind,
            level=0,
            super_node_id=None,
            super_latent_id=root_latent_id,
            co_node_latent_ids=(),
            branch_seen=set(),
            declared_in_file=False,
            declared_sig="",
            declared_deps=(),
            declared_inputs="",
            declared_outputs="",
            declared_summary="",
        )

        # Populate stats (strictly decoupled from debug cycles!)
        stats.total_nodes = len(nodes)
        stats.leaf_nodes = sum(1 for n in nodes.values() if n.in_file)
        stats.non_leaf_nodes = stats.total_nodes - stats.leaf_nodes
        stats.debug_cycles_consumed = 0
        stats.internal_prose_handoffs = 0

        core_files: List[str] = []
        plan_dir_str: Optional[str] = None
        if out_dir is not None:
            core_files = compile_recursive_planplan_tree(nodes, root_id, Path(out_dir))
            plan_dir_str = str(Path(out_dir) / "PlanPlan")

        waves = compute_bottom_up_waves(nodes)
        return OntologyDeepDiveResult(
            root_id=root_id,
            nodes=nodes,
            stats=stats,
            planplan_dir=plan_dir_str,
            core_files=core_files,
            waves_bottom_up=waves,
        )


def _strip_shadowed_defs(code: str, protected_names: Sequence[str]) -> str:
    """Remove any top-level `def`/`async def`/`class` in `code` whose name is already protected."""
    if not code or not code.strip() or not protected_names:
        return code
    prot = {str(n) for n in protected_names if n}
    if not prot:
        return code
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    kept_body: List[ast.stmt] = []
    removed_any = False
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and stmt.name in prot:
            removed_any = True
            continue
        kept_body.append(stmt)
    if not removed_any:
        return code
    if not kept_body:
        return ""
    tree.body = kept_body
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


def _assemble_dedup_python(code_blocks: Sequence[str]) -> str:
    """Assemble bottom-up solved code blocks cleanly with hoisted `__future__` imports."""
    future_lines: List[str] = []
    other_imports: List[str] = []
    bodies: List[str] = []
    seen_imp: Set[str] = set()
    for blk in code_blocks:
        if not blk or not blk.strip():
            continue
        body_lines: List[str] = []
        for ln in blk.splitlines():
            s = ln.strip()
            if s.startswith("from __future__ import "):
                if s not in seen_imp:
                    seen_imp.add(s)
                    future_lines.append(s)
            elif s.startswith(("import ", "from ")) and not ln.startswith((" ", "\t")):
                if s not in seen_imp:
                    seen_imp.add(s)
                    other_imports.append(s)
            else:
                body_lines.append(ln)
        cleaned = "\n".join(body_lines).strip()
        if cleaned:
            bodies.append(cleaned)
    parts: List[str] = []
    if future_lines:
        parts.append("\n".join(future_lines))
    if other_imports:
        parts.append("\n".join(other_imports))
    parts.extend(bodies)
    return "\n\n".join(parts).strip() + ("\n" if parts else "")


def solve_leaf_with_m3_and_m4(
    leaf_node: LatentBoundaryNode,
    *,
    m3_coder_fn: Callable[..., str],
    m4_lab_toolset: Any,
    worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
    one_hop_context: str = "",
    use_tower: bool = False,
    total_timeout_s: float = 10.0,
) -> Dict[str, Any]:
    """Solve one atomic leaf node cleanly enforcing M3 Coder vs. M4 Lab separation.

    - When M4 Lab has concrete worked `(input -> expected)` examples for this leaf, M4 Lab's
      5-solver Mechanical Solver Tool runs directly at the leaf level first (zero mechanical
      solvers inside M3 Coder!).
    - If M4 solves the leaf cleanly, M3 Coder is not even needed: the verified `CallableProfile`
      and code are written onto `ActiveRCGCircuit` and propagated upward immediately.
    - Otherwise, M4's partial terms / profiles / negative constraints propagate onto
      `ActiveRCGCircuit`, and pure neural/latent `m3_coder_fn` completes the leaf `ToDo`.
    """
    circuit: Optional[ActiveRCGCircuit] = getattr(m4_lab_toolset, "circuit", None)
    m4_out: Optional[Dict[str, Any]] = None

    if worked_examples and m4_lab_toolset is not None and hasattr(m4_lab_toolset, "run_mechanical_solver_tool"):
        sig = leaf_node.signature or f"def {leaf_node.name}(x):"
        m4_out = m4_lab_toolset.run_mechanical_solver_tool(
            fn_name=leaf_node.name,
            signature=sig,
            worked_examples=list(worked_examples),
            one_hop_context=one_hop_context,
            use_tower=use_tower,
            total_timeout_s=total_timeout_s,
            max_cycles=2,
        )
        if m4_out.get("solved_full_pool") and str(m4_out.get("final_code") or "").strip():
            code = str(m4_out["final_code"]).strip()
            leaf_node.solved_code = code
            leaf_node.solved_by = "m4_mechanical_solver"
            leaf_node.status = "solved"
            if circuit is not None:
                if leaf_node.node_id not in circuit.headers:
                    circuit.register_node(
                        node_id=leaf_node.node_id,
                        designation="sub_node",
                        key_sig64=leaf_node.sig64,
                        certainty=0.95,
                        status="solved",
                    )
                hdr = circuit.headers[leaf_node.node_id]
                hdr.status = "solved"
                hdr.certainty = max(hdr.certainty, 0.95)
                hdr.metadata["verified_rung0"] = True
                hdr.metadata["solved_by"] = "m4_mechanical_solver"
                hdr.metadata["winning_solver"] = str(m4_out.get("winning_solver") or "")
                hdr.metadata.setdefault("callable_profiles", []).append(
                    {
                        "callable_name": leaf_node.name,
                        "signature": sig,
                        "verified": True,
                        "solved_by": str(m4_out.get("winning_solver") or "m4_mechanical_solver"),
                        "pool_passed": int(m4_out.get("pool_passed", len(worked_examples))),
                        "pool_total": int(m4_out.get("pool_total", len(worked_examples))),
                    }
                )
                circuit.propagate_messages(rounds=2, active_seed_ids=[leaf_node.node_id])
            return {
                "node_id": leaf_node.node_id,
                "name": leaf_node.name,
                "solved": True,
                "solved_by": "m4_mechanical_solver",
                "winning_solver": str(m4_out.get("winning_solver") or ""),
                "m3_calls": 0,
                "m4_mechanical_invoked": True,
                "code": code,
                "m4_result": m4_out,
            }

    # Pure neural/latent M3 Coder fallback (receives propagated RCG evidence + leaf latent handle)
    rcg_ctx: Dict[str, Any] = {}
    if circuit is not None:
        circuit.propagate_messages(rounds=2, active_seed_ids=[leaf_node.node_id])
        rcg_ctx = dict(circuit.received_context.get(leaf_node.node_id, {}))

    m3_code = str(
        m3_coder_fn(
            leaf_node,
            latent_id=leaf_node.latent_id,
            rcg_context=rcg_ctx,
            one_hop_context=one_hop_context,
        )
        or ""
    ).strip()
    leaf_node.solved_code = m3_code
    leaf_node.solved_by = "m3_neural_todo"
    leaf_node.status = "solved" if m3_code else "partial"
    if circuit is not None and leaf_node.node_id in circuit.headers:
        hdr = circuit.headers[leaf_node.node_id]
        hdr.status = leaf_node.status
        if m3_code:
            hdr.certainty = max(hdr.certainty, 0.80)
            hdr.metadata.setdefault("callable_profiles", []).append(
                {
                    "callable_name": leaf_node.name,
                    "signature": leaf_node.signature or f"def {leaf_node.name}(...):",
                    "verified": True,
                    "solved_by": "m3_neural_todo",
                }
            )
        circuit.propagate_messages(rounds=2, active_seed_ids=[leaf_node.node_id])
    return {
        "node_id": leaf_node.node_id,
        "name": leaf_node.name,
        "solved": bool(m3_code),
        "solved_by": "m3_neural_todo",
        "winning_solver": "",
        "m3_calls": 1,
        "m4_mechanical_invoked": m4_out is not None,
        "code": m3_code,
        "m4_result": m4_out,
    }


def _extract_callable_sigs(code: str) -> Dict[str, str]:
    """Return `{name: 'def name(...):'}` for top-level functions/classes in `code`."""
    sigs: Dict[str, str] = {}
    if not code or not code.strip():
        return sigs
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return sigs
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sigs[stmt.name] = f"def {stmt.name}({ast.unparse(stmt.args)}):"
        elif isinstance(stmt, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in stmt.bases)
            sigs[stmt.name] = f"class {stmt.name}({bases}):" if bases else f"class {stmt.name}:"
    return sigs


def _find_called_sub_nodes(code: str, direct_sub_names: Sequence[str]) -> List[str]:
    """Inspect `code` AST and return which direct `sub_node` names are actually called/referenced."""
    wanted = {str(n) for n in direct_sub_names if n}
    if not wanted or not code or not code.strip():
        return []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    called: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in wanted and node.func.id not in called:
                called.append(node.func.id)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in wanted and node.id not in called:
            called.append(node.id)
    return called


def execute_leaves_bottom_up(
    deep_dive_result: OntologyDeepDiveResult,
    *,
    m3_coder_fn: Callable[..., str],
    m4_lab_toolset: Any,
    worked_examples_by_node: Optional[Dict[str, Sequence[Dict[str, Any]]]] = None,
    use_tower: bool = False,
    total_timeout_s: float = 10.0,
) -> Dict[str, Any]:
    """Execute bottom-up waves from atomic leaves up to `super_node`, assembling one Python module."""
    ex_map = dict(worked_examples_by_node or {})
    circuit: Optional[ActiveRCGCircuit] = getattr(m4_lab_toolset, "circuit", None)
    solved_blocks: List[str] = []
    protected_def_names: Set[str] = set()
    solved_sigs_by_name: Dict[str, str] = {}
    node_outcomes: Dict[str, Dict[str, Any]] = {}
    m4_leaf_solves = 0
    m3_node_calls = 0
    delegation_checks: List[Dict[str, Any]] = []

    for wave in deep_dive_result.waves_bottom_up:
        for nid in wave:
            nd = deep_dive_result.nodes[nid]
            one_hop_ctx = _assemble_dedup_python(solved_blocks)
            worked = ex_map.get(nid) or ex_map.get(nd.name)
            if nd.in_file:
                res = solve_leaf_with_m3_and_m4(
                    nd,
                    m3_coder_fn=m3_coder_fn,
                    m4_lab_toolset=m4_lab_toolset,
                    worked_examples=worked,
                    one_hop_context=one_hop_ctx,
                    use_tower=use_tower,
                    total_timeout_s=total_timeout_s,
                )
                if res["solved_by"] == "m4_mechanical_solver":
                    m4_leaf_solves += 1
                m3_node_calls += int(res.get("m3_calls", 0))
            else:
                # Non-leaf composer node: surface exact direct solved sub_node signatures & enforce delegation
                direct_subs: List[Dict[str, str]] = []
                for sid in nd.sub_node_ids:
                    sn = deep_dive_result.nodes.get(sid)
                    if sn is None or not sn.solved_code:
                        continue
                    sn_sig = solved_sigs_by_name.get(sn.name) or sn.signature or f"def {sn.name}(...):"
                    direct_subs.append(
                        {
                            "name": sn.name,
                            "kind": sn.kind,
                            "signature": sn_sig,
                            "summary": sn.summary,
                        }
                    )
                rcg_ctx: Dict[str, Any] = {}
                if circuit is not None:
                    circuit.propagate_messages(rounds=2, active_seed_ids=[nid])
                    rcg_ctx = dict(circuit.received_context.get(nid, {}))
                rcg_ctx["direct_sub_nodes"] = direct_subs

                # If M4 Lab has concrete worked examples for this non-leaf callable, let M4 mechanical tool assist too
                m4_nonleaf_out: Optional[Dict[str, Any]] = None
                if (
                    worked
                    and len(worked) >= 2
                    and nd.level > 0
                    and m4_lab_toolset is not None
                    and hasattr(m4_lab_toolset, "run_mechanical_solver_tool")
                ):
                    sig_nl = nd.signature or f"def {nd.name}(x):"
                    try:
                        m4_nonleaf_out = m4_lab_toolset.run_mechanical_solver_tool(
                            fn_name=nd.name,
                            signature=sig_nl,
                            worked_examples=list(worked),
                            one_hop_context=one_hop_ctx[:3500],
                            use_tower=use_tower,
                            total_timeout_s=total_timeout_s,
                            max_cycles=1,
                        )
                        if circuit is not None:
                            circuit.propagate_messages(rounds=1, active_seed_ids=[nid])
                            rcg_ctx = dict(circuit.received_context.get(nid, {}))
                            rcg_ctx["direct_sub_nodes"] = direct_subs
                    except Exception:
                        m4_nonleaf_out = None

                if m4_nonleaf_out and m4_nonleaf_out.get("solved_full_pool") and str(m4_nonleaf_out.get("final_code") or "").strip():
                    code = str(m4_nonleaf_out["final_code"]).strip()
                    nd.solved_code = code
                    nd.solved_by = "m4_mechanical_solver"
                    nd.status = "solved"
                    m4_leaf_solves += 1
                    res = {
                        "node_id": nid,
                        "name": nd.name,
                        "solved": True,
                        "solved_by": "m4_mechanical_solver",
                        "winning_solver": str(m4_nonleaf_out.get("winning_solver") or ""),
                        "m3_calls": 0,
                        "m4_mechanical_invoked": True,
                        "code": code,
                        "m4_result": m4_nonleaf_out,
                    }
                else:
                    code = str(
                        m3_coder_fn(
                            nd,
                            latent_id=nd.latent_id,
                            rcg_context=rcg_ctx,
                            one_hop_context=one_hop_ctx,
                        )
                        or ""
                    ).strip()
                    calls_used = 1 if code else 0
                    direct_fn_names = [
                        d["name"]
                        for d in direct_subs
                        if d["name"] in protected_def_names and d.get("kind") != "exception"
                    ]
                    delegated = _find_called_sub_nodes(code, direct_fn_names)
                    # Enforce delegation: if a non-root callable composer bypassed ALL solved direct sub_nodes, retry once!
                    if code and nd.level > 0 and direct_fn_names and not delegated:
                        retry_ctx = dict(rcg_ctx)
                        retry_ctx["delegation_retry_required"] = True
                        retry_ctx["missing_direct_sub_nodes"] = list(direct_fn_names)
                        retry_code = str(
                            m3_coder_fn(
                                nd,
                                latent_id=nd.latent_id,
                                rcg_context=retry_ctx,
                                one_hop_context=one_hop_ctx,
                            )
                            or ""
                        ).strip()
                        if retry_code:
                            calls_used += 1
                            retry_delegated = _find_called_sub_nodes(retry_code, direct_fn_names)
                            if retry_delegated:
                                code = retry_code
                                delegated = retry_delegated

                    if nd.level > 0 and direct_fn_names:
                        delegation_checks.append(
                            {
                                "node_id": nid,
                                "name": nd.name,
                                "direct_sub_nodes": direct_fn_names,
                                "delegated_sub_nodes": delegated,
                                "delegated_any": bool(delegated),
                            }
                        )

                    nd.solved_code = code
                    nd.solved_by = "m3_neural_todo" if code else ""
                    nd.status = "solved" if code else "partial"
                    if code:
                        m3_node_calls += calls_used
                        if circuit is not None and nid in circuit.headers:
                            circuit.headers[nid].status = "solved"
                            circuit.headers[nid].certainty = max(circuit.headers[nid].certainty, 0.82)
                            circuit.propagate_messages(rounds=2, active_seed_ids=[nid])
                    res = {
                        "node_id": nid,
                        "name": nd.name,
                        "solved": bool(code),
                        "solved_by": nd.solved_by,
                        "winning_solver": "",
                        "m3_calls": calls_used,
                        "m4_mechanical_invoked": m4_nonleaf_out is not None,
                        "delegated_sub_nodes": delegated,
                        "code": code,
                        "m4_result": m4_nonleaf_out,
                    }
            node_outcomes[nid] = res
            if res.get("code"):
                # Strip any duplicate/shadowed top-level defs before syntax check & assembly
                cleaned_blk = _strip_shadowed_defs(str(res["code"]), sorted(protected_def_names))
                if cleaned_blk.strip():
                    try:
                        parsed_blk = ast.parse(cleaned_blk)
                        solved_blocks.append(cleaned_blk)
                        solved_sigs_by_name.update(_extract_callable_sigs(cleaned_blk))
                        for stmt in parsed_blk.body:
                            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                                protected_def_names.add(stmt.name)
                    except SyntaxError:
                        pass

    assembled = _assemble_dedup_python(solved_blocks)
    return {
        "root_id": deep_dive_result.root_id,
        "waves_executed": len(deep_dive_result.waves_bottom_up),
        "m4_leaf_solves": m4_leaf_solves,
        "m3_node_calls": m3_node_calls,
        "caller_delegation_checks": delegation_checks,
        "node_outcomes": node_outcomes,
        "assembled_code": assembled,
    }
