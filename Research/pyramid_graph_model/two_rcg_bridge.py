"""Two-RCG Bridge: Permanent PlanPlan Disk Archive (RCG 1) <-> 48-Layer Latent-ese Graph (RCG 2)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
_RESEARCH_DIR = Path(os.path.dirname(str(_THIS_DIR)))
_REPO_ROOT = Path(os.path.dirname(str(_RESEARCH_DIR)))
_DEFAULT_DEPS = Path(
    os.environ.get("GRAPHMODEL_DEPS_DIR", "").strip()
    or str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs")
)
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_THIS_DIR), str(_DEFAULT_DEPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rcg_epistemic_engine as rcg_ee  # noqa: E402
from Research.functional_v1.epistemic_rcg_adapter import (  # noqa: E402
    EpistemicRCGAdapter,
    stepping_certainty_continuum,
    tri_coupled_certainty,
)
from Research.functional_v1.latent_vault import TwoTierLatentVault  # noqa: E402
from Research.proto_graph_model.active_rcg_circuit import (  # noqa: E402
    ActiveRCGCircuit,
    compute_key_sig64,
    cosine_sim,
)
from Research.pyramid_graph_model.rcg_input_certainty import (  # noqa: E402
    MultiAxisInputCertainty,
    evaluate_multi_axis_input_certainty,
    infer_and_annotate_context_item,
)
from Research.pyramid_graph_model.rcg_git_mindseye_telemetry import (  # noqa: E402
    MindsEyeMetaLedger,
    RCGGitTimeAxis,
    register_self_mind_nodes_in_rcg,
)
from Research.pyramid_graph_model.rcg_connectors import (  # noqa: E402
    ConnectorBinding,
    ConnectorOperatorHook,
    RCGConnector,
    RCGConnectorRegistry,
)

_ID_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_RCG_REF_RE = re.compile(r"@rcg(?:/[A-Za-z0-9_.-]+)+")
_SCANNER_STOP_LABELS: Set[str] = {
    "goal", "section", "note", "notes", "example", "examples", "input", "output",
    "inputs", "outputs", "instruction", "instructions", "rule", "rules",
    "prior notes", "defined terms", "target", "purpose", "signature",
    "module identity", "relation to prior notes", "needs verification",
    "conflict", "error", "warning", "status", "result", "results",
    "return", "returns", "args", "arguments", "parameters", "params",
    "http", "https", "url", "uri", "todo", "summary", "description",
    "context", "state", "service", "step", "wave", "pass", "phase",
    "format", "kind", "name", "type", "value", "key", "path", "file",
    "line", "lines", "code", "test", "tests", "case", "cases", "check",
    "checks", "reason", "detail", "details", "requirement", "requirements",
    "constraint", "constraints", "contract", "contracts", "interface",
    "interfaces", "definition", "definitions", "term", "terms", "scope",
    "source", "ref", "refs", "hint", "tip", "important", "caution",
    "true", "false", "none", "target specification", "related items",
    "function interface", "broader context", "section to update",
    "prior working notes", "worked examples",
}
_PAT_SCOPED_OVERRIDE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:For|In|Under)\s+([@A-Za-z0-9_./ -]{2,48}?)(?:\s+mode|\s+scope)?\s*,\s*"
    r"`?([A-Za-z_][A-Za-z0-9_.-]{1,40})`?\s*(?:means|is defined as|:)\s*(.+?)\s*$",
    re.IGNORECASE,
)
_PAT_DEFINE_EXPLICIT = re.compile(
    r"^\s*(?:[-*]\s*)?DEFINE\s+`?([A-Za-z_][A-Za-z0-9_.-]{1,40})`?\s*(?::|as)\s*(.+?)\s*$",
    re.IGNORECASE,
)
_PAT_WALRUS_DEF = re.compile(
    r"^\s*(?:[-*]\s*)?`?([A-Za-z_][A-Za-z0-9_.-]{1,40})`?\s*:=\s*(.+?)\s*$"
)
_PAT_BOLD_COLON = re.compile(
    r"^\s*(?:[-*]\s*)?\*\*([A-Za-z_][A-Za-z0-9_ .-]{1,40}?)\*\*\s*:\s*(.+?)\s*$"
)
_PAT_BACKTICK_DEF = re.compile(
    r"^\s*(?:[-*]\s*)?`([A-Za-z_][A-Za-z0-9_.-]{1,40})`\s*(?::|=)\s*(.+?)\s*$"
)
_PAT_NL_DEF = re.compile(
    r"^\s*(?:[-*]\s*)?`?([A-Za-z_][A-Za-z0-9_.-]{1,40})`?\s+(?:is defined as|means)\s+(.+?)\s*$",
    re.IGNORECASE,
)
_PAT_IDENT_COLON = re.compile(
    r"^\s*(?:[-*]\s*)?([A-Z][A-Za-z0-9_.-]{1,40}|[a-z][a-z0-9_]*_[a-z0-9_]+)\s*:\s*(.+?)\s*$"
)
_PAT_PY_SIG = re.compile(
    r"^\s*(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]{1,40})(\([^)]*\)(?:\s*->\s*[^:\n]+)?)\s*:\s*(?:#\s*(.+))?$"
)


def _strip_prior_notes_header(raw_text: str) -> str:
    """Remove any leading or embedded Prior Notes & Definitions block so the scanner never re-ingests its own output."""
    text = str(raw_text or "")
    if "--- PRIOR NOTES & DEFINITIONS ---" not in text and "Prior Notes & Definitions:" not in text:
        return text
    out_lines: List[str] = []
    in_prior_block = False
    for line in text.splitlines():
        stripped = line.strip()
        if not in_prior_block:
            if stripped == "--- PRIOR NOTES & DEFINITIONS ---" or stripped.startswith("Prior Notes & Definitions:"):
                in_prior_block = True
                continue
            out_lines.append(line)
        else:
            if stripped == "--- Section Text ---":
                in_prior_block = False
                out_lines.append(line)
                continue
            if not stripped:
                in_prior_block = False
                continue
            if (
                stripped.startswith("Treat the notes below")
                or stripped.startswith("(Prior working knowledge")
                or stripped in ("Defined Terms:", "Prior Notes:", "Prior Notes")
                or stripped.startswith("- ")
                or stripped.startswith("* ")
            ):
                continue
            in_prior_block = False
            out_lines.append(line)
    return "\n".join(out_lines).strip()


_VALID_PLANPLAN_DESIGNATIONS: Set[str] = {
    "grouping",
    "code (package)",
    "code (module)",
    "code (class)",
    "code (function)",
    "code (method)",
    "code (instance)",
    "co-node",
}
_PLANPLAN_TO_CIRCUIT_DESIG: Dict[str, str] = {
    "grouping": "super_node",
    "code (package)": "super_node",
    "code (module)": "super_node",
    "code (class)": "node",
    "code (function)": "node",
    "code (method)": "sub_node",
    "code (instance)": "sub_node",
    "co-node": "co_node",
}


@dataclass
class PlanPlanNodeSpec:
    """Model-agnostic PlanPlan node record persisted in RCG 1 and translated to RCG 2."""

    node_id: str
    name: str
    level: int
    designation: str = "grouping"
    status: str = "draft"
    settled_by: str = "project-lead"
    in_file: bool = False
    super_node_id: Optional[str] = None
    sub_node_ids: List[str] = field(default_factory=list)
    co_node_ids: List[str] = field(default_factory=list)
    definition: str = ""
    contract_signature: str = ""
    certainty_u: float = 0.65
    verified_rung0: bool = False
    callable_profiles: List[Dict[str, Any]] = field(default_factory=list)
    partial_sub_nodes: List[Dict[str, Any]] = field(default_factory=list)
    negative_constraints: List[Dict[str, Any]] = field(default_factory=list)
    diagnoses: List[Dict[str, Any]] = field(default_factory=list)
    lab_verdicts: List[Dict[str, Any]] = field(default_factory=list)


def _find_git_repo_info(start_dir: Path, explicit_remote: str = "") -> Tuple[Optional[Path], str, str]:
    """Locate enclosing git root, repo name, and origin remote if present."""
    cur = start_dir.resolve()
    repo_root: Optional[Path] = None
    cands = [cur]
    while str(cands[-1]) != os.path.dirname(str(cands[-1])):
        cands.append(Path(os.path.dirname(str(cands[-1]))))
    for cand in cands:
        if (cand / ".git").exists():
            repo_root = cand
            break
    if repo_root is None:
        return None, "", explicit_remote.strip()
    remote = explicit_remote.strip()
    if not remote:
        try:
            proc = subprocess.run(
                ["git", "config", "--get", "remote.origin.url"],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0:
                remote = proc.stdout.strip()
        except Exception:
            remote = ""
    return repo_root, repo_root.name, remote


def _parse_simple_frontmatter(raw_text: str) -> Tuple[Dict[str, Any], str]:
    """Parse minimal PlanPlan YAML frontmatter without external PyYAML dependency."""
    lines = raw_text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw_text
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return {}, raw_text

    fm_lines = lines[1:end_idx]
    body = "\n".join(lines[end_idx + 1 :])
    fields: Dict[str, Any] = {}
    i = 0
    while i < len(fm_lines):
        line = fm_lines[i]
        if not line.strip() or line.lstrip().startswith("#"):
            i += 1
            continue
        if ":" not in line or line.startswith(" "):
            i += 1
            continue
        key, _, rest = line.partition(":")
        key = key.strip()
        val = rest.strip()
        if val == "[]":
            fields[key] = []
            i += 1
        elif val == "null":
            fields[key] = None
            i += 1
        elif val:
            if val.isdigit():
                fields[key] = int(val)
            elif val in ("true", "false"):
                fields[key] = val == "true"
            else:
                fields[key] = val.strip('"\"')
            i += 1
        else:
            # Nested dict or list of dicts
            sub_items: List[Dict[str, Any]] = []
            sub_dict: Dict[str, Any] = {}
            is_list = False
            i += 1
            while i < len(fm_lines) and (fm_lines[i].startswith("  ") or not fm_lines[i].strip()):
                sl = fm_lines[i].strip()
                if not sl:
                    i += 1
                    continue
                if sl.startswith("- "):
                    is_list = True
                    sub_items.append({})
                    sl = sl[2:].strip()
                    if ":" in sl:
                        sk, _, sv = sl.partition(":")
                        sub_items[-1][sk.strip()] = True if sv.strip() == "true" else (False if sv.strip() == "false" else sv.strip())
                elif ":" in sl:
                    sk, _, sv = sl.partition(":")
                    pv: Any = True if sv.strip() == "true" else (False if sv.strip() == "false" else sv.strip())
                    if is_list and sub_items:
                        sub_items[-1][sk.strip()] = pv
                    else:
                        sub_dict[sk.strip()] = pv
                i += 1
            fields[key] = sub_items if is_list else sub_dict
    return fields, body


class TwoRCGBridge:
    """Bridges model-agnostic RCG 1 PlanPlan archives and model-native 48-layer RCG 2 graphs."""

    def __init__(
        self,
        archive_root: Path | str,
        vault_dir: Path | str,
        model_id: str = "Qwen/Qwen2.5-Coder-14B-Instruct",
        session_epoch: str = "s1",
        alpha: float = 0.65,
        num_rungs: int = 4,
        remote_url: str = "",
    ) -> None:
        self.archive_root = Path(archive_root)
        self.vault_dir = Path(vault_dir)
        self.model_id = str(model_id)
        self.session_epoch = str(session_epoch)
        self.alpha = float(alpha)
        self.num_rungs = int(num_rungs)
        self.remote_url = str(remote_url or "")

        os.makedirs(self.archive_root, exist_ok=True)
        self.vault = TwoTierLatentVault(self.vault_dir, model_id=self.model_id)
        self.adapter = EpistemicRCGAdapter(alpha=self.alpha, num_rungs=self.num_rungs)
        self.circuit = ActiveRCGCircuit(alpha=self.alpha, num_rungs=self.num_rungs)
        self.epistemic = rcg_ee.RCGEpistemicEngine()
        self._rcg2_cache: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        self._scoped_glossary: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._glossary_latent_cache: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        self._glossary_latents: Dict[str, Dict[str, Any]] = {}
        self._node_latent_ids: Dict[str, str] = {}
        self._data_artifact_symbols: Dict[str, Set[str]] = {}
        self.git_axis = RCGGitTimeAxis(self.archive_root)
        self.current_commit_sha: str = self.git_axis.ensure_git_repo()
        self.meta_ledger = MindsEyeMetaLedger(self.archive_root)
        self._self_mind_registry: Dict[str, Any] = {}
        conn_path = self.archive_root / ".rcg_connectors.json"
        if conn_path.exists():
            self.connector_registry = RCGConnectorRegistry.load_connectors(conn_path)
        else:
            self.connector_registry = RCGConnectorRegistry.with_default_archetypes()

    @property
    def plan_root(self) -> Path:
        return self.archive_root

    @staticmethod
    def _check_spec_purity(spec: PlanPlanNodeSpec) -> None:
        chunks = [
            spec.node_id,
            spec.name,
            spec.designation,
            spec.definition,
            spec.contract_signature,
            json.dumps(spec.callable_profiles, sort_keys=True),
            json.dumps(spec.negative_constraints, sort_keys=True),
            json.dumps(spec.diagnoses, sort_keys=True),
        ]
        rcg_ee.assert_lexical_purity(" ".join(chunks), context_label=f"PlanPlanNodeSpec({spec.node_id})")

    def _sidecar_path(self, plan_subdir: str) -> Path:
        return self.archive_root / f".rcg1_{plan_subdir}_sidecar.json"

    def write_rcg1_planplan_tree(
        self,
        nodes: Sequence[PlanPlanNodeSpec],
        plan_subdir: str = "Planning",
    ) -> Path:
        """Persist a strict PlanPlan-compliant RCG 1 archive plus epistemic sidecar."""
        by_id: Dict[str, PlanPlanNodeSpec] = {n.node_id: n for n in nodes}
        roots = [n for n in nodes if n.level == 0 and n.super_node_id is None]
        if len(roots) != 1:
            raise ValueError(f"Expected exactly 1 root (level=0, super_node_id=None), got {len(roots)}")
        root_spec = roots[0]

        for n in nodes:
            self._check_spec_purity(n)
            if n.in_file and n.sub_node_ids:
                raise ValueError(f"in_file=True only allowed on atomic leaves; {n.node_id} has sub_node_ids")
            if n.designation not in _VALID_PLANPLAN_DESIGNATIONS:
                raise ValueError(f"Invalid PlanPlan designation {n.designation!r} on {n.node_id}")

        plan_dir = (self.archive_root / plan_subdir).resolve()
        real_repo_planning = (_REPO_ROOT / "Planning").resolve()
        if plan_dir == real_repo_planning and os.environ.get("GRAPHMODEL_ALLOW_REAL_PLANNING_WRITE") != "1":
            raise PermissionError(
                f"Refusing to overwrite repository root Planning directory {plan_dir}; "
                "use an isolated RCG archive_root / plan_subdir."
            )
        os.makedirs(plan_dir, exist_ok=True)
        repo_root, repo_name, remote = _find_git_repo_info(plan_dir, self.remote_url)

        # Assign deterministic PlanPlan addresses ("0", "0_0", "0_1", ...).
        addr_map: Dict[str, str] = {root_spec.node_id: "0"}
        folder_map: Dict[str, Path] = {root_spec.node_id: plan_dir}
        core_map: Dict[str, Path] = {root_spec.node_id: plan_dir / "CORE_0.md"}

        def _assign(super_id: str) -> None:
            p_spec = by_id[super_id]
            p_addr = addr_map[super_id]
            p_dir = folder_map[super_id]
            for idx, sid in enumerate(p_spec.sub_node_ids):
                s_spec = by_id[sid]
                s_addr = f"{p_addr}_{idx}"
                addr_map[sid] = s_addr
                if not s_spec.in_file:
                    s_dir = p_dir / f"node_{s_addr}_{s_spec.name}"
                    folder_map[sid] = s_dir
                    core_map[sid] = s_dir / f"CORE_{s_addr}_{s_spec.name}.md"
                    _assign(sid)

        _assign(root_spec.node_id)

        def _rel_path(from_dir: Path, target_file: Path) -> str:
            return os.path.relpath(str(target_file), str(from_dir)).replace("\\", "/")

        for nid, spec in by_id.items():
            if spec.in_file:
                continue
            ndir = folder_map[nid]
            os.makedirs(ndir, exist_ok=True)
            cpath = core_map[nid]
            addr = addr_map[nid]
            node_rel = (
                os.path.relpath(str(cpath.resolve()), str(repo_root.resolve())).replace("\\", "/")
                if repo_root is not None
                else cpath.name
            )

            fm: List[str] = [
                "---",
                f"id: {spec.node_id}",
                f"level: {spec.level}",
                f"status: {spec.status}",
                f"settled_by: {spec.settled_by}",
                f"designation: {spec.designation}",
                "node:",
                f"  name: {spec.name}",
                f"  path: {node_rel}",
            ]
            if spec.level == 0:
                eff_repo = repo_name or self.archive_root.name
                eff_remote = remote or self.remote_url or "local://archive"
                fm.append(f"  repo: {eff_repo}")
                fm.append(f"  remote: {eff_remote}")
            if spec.super_node_id is None:
                fm.append("super_node: null")
            else:
                sup = by_id[spec.super_node_id]
                fm.append("super_node:")
                fm.append(f"  name: {sup.name}")
                fm.append(f"  path: {_rel_path(ndir, core_map[sup.node_id])}")

            if not spec.sub_node_ids:
                fm.append("sub_nodes: []")
            else:
                fm.append("sub_nodes:")
                for sid in spec.sub_node_ids:
                    sub = by_id[sid]
                    fm.append(f"  - name: {sub.name}")
                    if sub.in_file:
                        fm.append(f"    designation: {sub.designation}")
                        fm.append("    in_file: true")
                    else:
                        fm.append(f"    path: {_rel_path(ndir, core_map[sid])}")
            fm.append("---")

            proj_lines = ["## sub_nodes", ""]
            if not spec.sub_node_ids:
                proj_lines.append("*(none — leaf node)*")
            else:
                for sid in spec.sub_node_ids:
                    sub = by_id[sid]
                    if sub.in_file:
                        proj_lines.append(f"- {sub.name} — {sub.designation} *(in_file: true)*")
                    else:
                        one_line = (sub.definition or sub.name).strip().splitlines()[0]
                        proj_lines.append(f"- [{sub.name}]({_rel_path(ndir, core_map[sid])}) — {one_line}")

            body_parts = [f"# CORE {addr} — {spec.name}", "", *proj_lines, ""]
            if spec.super_node_id is not None:
                sup = by_id[spec.super_node_id]
                body_parts.extend([
                    "## super_node",
                    "",
                    f"- [{sup.name}]({_rel_path(ndir, core_map[sup.node_id])})",
                    "",
                ])
            body_parts.extend([
                "## definition",
                "",
                spec.definition.strip() or f"{spec.name} ({spec.designation}).",
                "",
            ])
            folder_subs = [by_id[sid] for sid in spec.sub_node_ids if not by_id[sid].in_file]
            inline_subs = [by_id[sid] for sid in spec.sub_node_ids if by_id[sid].in_file]
            design_yaml: List[str] = ["## design", "", "```yaml"]
            if folder_subs:
                design_yaml.append("sub_nodes:")
                for sub in folder_subs:
                    design_yaml.append(f"  - {sub.name}")
            if inline_subs:
                design_yaml.append("inline:")
                for sub in inline_subs:
                    sub_desc = (sub.definition or f"{sub.name} ({sub.designation})").strip().splitlines()[0]
                    design_yaml.append(f"  {sub.name}:")
                    design_yaml.append(f"    designation: {json.dumps(sub.designation)}")
                    design_yaml.append(f"    description: {json.dumps(sub_desc)}")
            if not folder_subs and not inline_subs:
                design_yaml.append("outputs:")
                design_yaml.append(f"  name: {spec.name}")
                design_yaml.append(f"  type: {json.dumps(spec.designation)}")
                design_yaml.append(f"  description: {json.dumps((spec.definition.strip() or spec.name).splitlines()[0])}")
            design_yaml.extend(["```", ""])
            body_parts.extend(design_yaml)
            if spec.contract_signature.strip():
                body_parts.extend(["## contract", "", f"`{spec.contract_signature.strip()}`", ""])

            core_text = "\n".join(fm + [""] + body_parts)
            rcg_ee.assert_lexical_purity(core_text, context_label=f"CORE({spec.node_id})")
            cpath.write_text(core_text, encoding="utf-8")

            chk_name = "CHECK_0.md" if addr == "0" else f"CHECK_{addr}_{spec.name}.md"
            chk_text = "\n".join([
                "---",
                f"id: {spec.node_id}.check",
                "---",
                "",
                f"# CHECK {addr} — {spec.name}",
                "",
                f"- Verify `{spec.node_id}` matches its definition and contract.",
                "",
            ])
            rcg_ee.assert_lexical_purity(chk_text, context_label=f"CHECK({spec.node_id})")
            (ndir / chk_name).write_text(chk_text, encoding="utf-8")

            prog_text = "\n".join([
                "---",
                f"id: {spec.node_id}.progress",
                "status: living",
                "---",
                "",
                f"# PROGRESS — {spec.name}",
                "",
                f"- planned: Initialized `{spec.node_id}` in RCG 1 archive.",
                "",
            ])
            rcg_ee.assert_lexical_purity(prog_text, context_label=f"PROGRESS({spec.node_id})")
            (ndir / "PROGRESS.md").write_text(prog_text, encoding="utf-8")

        # Generate deterministic DASHBOARD.md files using PlanPlan generator when available, else fallback.
        dash_script = Path.home() / "VMs" / "vm_manager" / "mailbox" / "agent_memory_framework" / "framework" / "generate_dashboards.py"
        if dash_script.exists():
            subprocess.run([sys.executable, str(dash_script), str(plan_dir)], check=False, capture_output=True)
        for nid, ndir in folder_map.items():
            dpath = ndir / "DASHBOARD.md"
            if not dpath.exists():
                dpath.write_text(f"# DASHBOARD — {by_id[nid].name}\n\n- node_id: `{nid}`\n", encoding="utf-8")

        sidecar = {
            "plan_subdir": plan_subdir,
            "nodes": {
                n.node_id: {
                    "in_file": n.in_file,
                    "super_node_id": n.super_node_id,
                    "sub_node_ids": list(n.sub_node_ids),
                    "co_node_ids": list(n.co_node_ids),
                    "definition": n.definition,
                    "contract_signature": n.contract_signature,
                    "certainty_u": n.certainty_u,
                    "verified_rung0": n.verified_rung0,
                    "callable_profiles": list(n.callable_profiles),
                    "partial_sub_nodes": list(n.partial_sub_nodes),
                    "negative_constraints": list(n.negative_constraints),
                    "diagnoses": list(n.diagnoses),
                    "lab_verdicts": list(n.lab_verdicts),
                }
                for n in nodes
            },
        }
        self._sidecar_path(plan_subdir).write_text(json.dumps(sidecar, indent=2, sort_keys=True), encoding="utf-8")
        self.current_commit_sha = self.git_axis.commit_stage_transition(
            "rcg1_planplan_write",
            {"plan_subdir": plan_subdir, "node_count": len(nodes)},
        )
        return plan_dir

    def load_rcg1_planplan_tree(self, plan_subdir: str = "Planning") -> Dict[str, PlanPlanNodeSpec]:
        """Load PlanPlan CORE files and structured sidecar metadata back into PlanPlanNodeSpec objects."""
        plan_dir = self.archive_root / plan_subdir
        sidecar_raw = json.loads(self._sidecar_path(plan_subdir).read_text(encoding="utf-8")) if self._sidecar_path(plan_subdir).exists() else {}
        sc_nodes: Dict[str, Dict[str, Any]] = dict(sidecar_raw.get("nodes") or {})

        loaded: Dict[str, PlanPlanNodeSpec] = {}
        in_file_entries: List[Tuple[str, Dict[str, Any]]] = []

        for core_path in sorted(plan_dir.rglob("CORE_*.md")):
            fields, body = _parse_simple_frontmatter(core_path.read_text(encoding="utf-8"))
            nid = str(fields.get("id", "")).strip()
            if not nid:
                continue
            sc = sc_nodes.get(nid, {})
            defn_match = re.search(r"(?ms)^## definition\s+(.+?)(?:\n## |\Z)", body)
            defn_txt = sc.get("definition") or (defn_match.group(1).strip() if defn_match else "")
            node_meta = fields.get("node") if isinstance(fields.get("node"), dict) else {}
            name = str(node_meta.get("name") or nid.split(".")[-1])
            sub_entries = fields.get("sub_nodes") if isinstance(fields.get("sub_nodes"), list) else []
            sub_ids: List[str] = list(sc.get("sub_node_ids") or [])
            if not sub_ids:
                for ent in sub_entries:
                    sname = str(ent.get("name", "")).strip()
                    if sname:
                        cand_id = f"{nid}.{sname}"
                        sub_ids.append(cand_id)
                        if ent.get("in_file") is True:
                            in_file_entries.append((cand_id, {"super_id": nid, "name": sname, "level": int(fields.get("level", 0)) + 1, "designation": str(ent.get("designation", "code (function)"))}))
            else:
                for sid in sub_ids:
                    if sc_nodes.get(sid, {}).get("in_file"):
                        in_file_entries.append((sid, {"super_id": nid, "name": sid.split(".")[-1], "level": int(fields.get("level", 0)) + 1, "designation": sc_nodes[sid].get("designation", "code (function)")}))

            loaded[nid] = PlanPlanNodeSpec(
                node_id=nid,
                name=name,
                level=int(fields.get("level", 0)),
                designation=str(fields.get("designation", "grouping")),
                status=str(fields.get("status", "draft")),
                settled_by=str(fields.get("settled_by", "project-lead")),
                in_file=False,
                super_node_id=sc.get("super_node_id"),
                sub_node_ids=sub_ids,
                co_node_ids=list(sc.get("co_node_ids") or []),
                definition=defn_txt,
                contract_signature=str(sc.get("contract_signature") or ""),
                certainty_u=float(sc.get("certainty_u", 0.65)),
                verified_rung0=bool(sc.get("verified_rung0", False)),
                callable_profiles=list(sc.get("callable_profiles") or []),
                partial_sub_nodes=list(sc.get("partial_sub_nodes") or []),
                negative_constraints=list(sc.get("negative_constraints") or []),
                diagnoses=list(sc.get("diagnoses") or []),
                lab_verdicts=list(sc.get("lab_verdicts") or []),
            )

        for sid, info in in_file_entries:
            if sid in loaded:
                continue
            sc = sc_nodes.get(sid, {})
            loaded[sid] = PlanPlanNodeSpec(
                node_id=sid,
                name=info["name"],
                level=info["level"],
                designation=info["designation"],
                status=loaded[info["super_id"]].status if info["super_id"] in loaded else "draft",
                settled_by="project-lead",
                in_file=True,
                super_node_id=sc.get("super_node_id", info["super_id"]),
                sub_node_ids=[],
                co_node_ids=list(sc.get("co_node_ids") or []),
                definition=str(sc.get("definition") or ""),
                contract_signature=str(sc.get("contract_signature") or ""),
                certainty_u=float(sc.get("certainty_u", 0.65)),
                verified_rung0=bool(sc.get("verified_rung0", False)),
                callable_profiles=list(sc.get("callable_profiles") or []),
                partial_sub_nodes=list(sc.get("partial_sub_nodes") or []),
                negative_constraints=list(sc.get("negative_constraints") or []),
                diagnoses=list(sc.get("diagnoses") or []),
                lab_verdicts=list(sc.get("lab_verdicts") or []),
            )
        return loaded

    def _is_handle_live(self, latent_id: str, backend: Any) -> bool:
        if not latent_id or backend is None:
            return False
        local_h = getattr(backend, "local_handles", None) or {}
        store = getattr(backend, "latent_store", None) or {}
        return latent_id in local_h or latent_id in store

    def translate_node_to_rcg2(
        self,
        spec: PlanPlanNodeSpec,
        backend: Any,
        force_reencode: bool = False,
    ) -> Dict[str, Any]:
        """Translate an RCG 1 node into a 48-layer RCG 2 latent handle + tri-coupled gain metadata."""
        self._check_spec_purity(spec)
        canonical_payload = {
            "node_id": spec.node_id,
            "name": spec.name,
            "designation": spec.designation,
            "contract_signature": spec.contract_signature,
            "definition": spec.definition,
            "callable_profiles": spec.callable_profiles,
            "negative_constraints": spec.negative_constraints,
            "diagnoses": spec.diagnoses,
        }
        canonical_text = json.dumps(canonical_payload, sort_keys=True)
        content_sha = hashlib.sha256(canonical_text.encode("utf-8")).hexdigest()
        cache_key = (self.model_id, self.session_epoch, content_sha)

        cached = self._rcg2_cache.get(cache_key)
        if not force_reencode and cached is not None and self._is_handle_live(cached["latent_id"], backend):
            return {**cached, "cache_hit": True}

        tri = tri_coupled_certainty(spec.certainty_u, alpha=self.alpha, num_rungs=self.num_rungs)
        circuit_desig = _PLANPLAN_TO_CIRCUIT_DESIG.get(spec.designation, "node")
        self.vault.register_node(
            spec.node_id,
            designation=circuit_desig,
            super_node_id=spec.super_node_id,
            anchor_summary=(spec.definition or spec.name)[:160],
            certainty_u=tri.certainty_u,
            certainty_f=tri.certainty_f,
            rung_band=tri.rung_band,
        )
        entry, vault_hit = self.vault.encode_and_append(
            spec.node_id,
            "rcg2_contract",
            canonical_text,
            backend,
            certainty_u=tri.certainty_u,
            rung_band=tri.rung_band,
            verified_rung0=spec.verified_rung0,
            export_snapshot=True,
            rollup_super_node=True,
        )
        latent_id = entry.latent_id
        kv_layers = entry.kv_layers
        sig64 = list(entry.sig64)

        if (not vault_hit or not self._is_handle_live(latent_id, backend)) and hasattr(backend, "mix_batch"):
            mixed = backend.mix_batch([{
                "role": "rcg2_project",
                "instruction": (
                    "Your core responsibility is to abstract the provided component contract into one dense "
                    "higher-level technical brief. State exact rules, cross-section couplings, constants, "
                    "operators, and signatures directly—never waste characters on meta-openers or historical "
                    "filler, and do not write solution code."
                ),
                "inputs": [latent_id],
                "anchor_id": latent_id,
                "max_vecs": 0,
                "recurrent_steps": 2,
            }])[0]
            latent_id = str(mixed.latent_id)
            kv_layers = int(getattr(mixed, "kv_layers", kv_layers))
            sig64 = list(getattr(mixed, "sig64", sig64))

        self.circuit.register_node(
            spec.node_id,
            designation=circuit_desig if circuit_desig in ("super_node", "node", "sub_node", "co_node") else "node",
            text_for_sig=canonical_text,
            key_sig64=sig64,
            certainty=tri.certainty_u,
            status="solved" if spec.verified_rung0 else "pending",
            metadata={
                "verified_rung0": spec.verified_rung0,
                "verified_signature": spec.contract_signature,
                "callable_profiles": list(spec.callable_profiles),
                "partial_sub_nodes": list(spec.partial_sub_nodes),
                "latent_id": latent_id,
            },
        )
        if spec.super_node_id and spec.super_node_id in self.circuit.headers:
            self.circuit.add_edge(spec.node_id, spec.super_node_id, "sub_node_of")
            self.connector_registry.bind(
                "sub_node_of",
                spec.node_id,
                spec.super_node_id,
                commit_epoch=self.current_commit_sha,
            )
        for cid in spec.co_node_ids:
            self.vault.link_nodes(spec.node_id, cid, link_kind="co_node")
            if cid in self.circuit.headers:
                self.circuit.add_edge(spec.node_id, cid, "co_node_of")
            self.connector_registry.bind(
                "produces_input_for_conode",
                spec.node_id,
                cid,
                commit_epoch=self.current_commit_sha,
            )

        neg_ids: List[str] = []
        for idx, neg in enumerate(spec.negative_constraints):
            neg_nid = f"neg::{spec.node_id}::{idx}"
            neg_txt = str(neg.get("constraint") or neg.get("text") or json.dumps(neg, sort_keys=True))
            rcg_ee.assert_lexical_purity(neg_txt, context_label=f"NegativeConstraint({neg_nid})")
            neg_res = self.adapter.record_negative_constraint_co_node(
                self.vault,
                spec.node_id,
                spec.super_node_id or spec.node_id,
                neg_nid,
                neg_txt,
                backend,
                certainty_u=max(0.88, float(neg.get("certainty_u", 0.88))),
            )
            neg_ids.append(str(neg_res["latent_id"]))
            self.connector_registry.bind(
                "falsifies_candidate",
                neg_nid,
                spec.node_id,
                commit_epoch=self.current_commit_sha,
                instance_payload_ref=neg_txt[:120],
            )

        self._node_latent_ids[spec.node_id] = latent_id
        packet = {
            "node_id": spec.node_id,
            "latent_id": latent_id,
            "kv_layers": kv_layers,
            "sig64": sig64,
            "attention_gain": round(tri.attention_gain, 6),
            "inertia": round(tri.inertia, 6),
            "plasticity_shield": round(tri.plasticity_shield, 6),
            "neg_latent_ids": neg_ids,
            "cache_hit": False,
        }
        self._rcg2_cache[cache_key] = packet
        return dict(packet)

    def persist_connector_registry(self) -> Path:
        """Persist shared RCGConnector archetypes and bindings to `.rcg_connectors.json`."""
        return self.connector_registry.save_connectors(self.archive_root / ".rcg_connectors.json")

    def save_connectors_to_rcg1(self) -> Path:
        """Alias for `persist_connector_registry`."""
        return self.persist_connector_registry()

    def ingest_line_graph_connectors(self, line_graph: Any) -> int:
        """Ingest line-level relational bindings from *line_graph* into `connector_registry`."""
        return self.connector_registry.ingest_line_relational_graph(
            line_graph,
            commit_epoch=self.current_commit_sha,
        )

    def project_connectors_to_circuit(self) -> int:
        """Project `connector_registry` bindings onto `self.circuit`."""
        return self.connector_registry.project_to_active_circuit(self.circuit)

    def register_self_mind_subgraph(
        self,
        backend: Any = None,
        custom_variants: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Register Mind organs under `@rcg/self/mind/*` with source hashes."""
        reg = register_self_mind_nodes_in_rcg(
            self,
            backend=backend,
            active_clones_or_variants=custom_variants,
            current_commit_sha=self.current_commit_sha,
        )
        self._self_mind_registry = reg
        return reg

    def record_mindseye_run_telemetry(
        self,
        *,
        run_id: str,
        projected_ledger: Dict[str, Any],
        actual_nodes_built: int,
        actual_repair_rounds: int,
        copy_inertia_strikes: int = 0,
        false_pass_reworks: int = 0,
        repeated_node_failures: int = 0,
        wall_time_s: float = 0.0,
        pass_rate: float = 1.0,
        repair_efficiency: float = 1.0,
        changed_components: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Evaluate ETA vs inefficiency and record upgrade comparison in `.mindseye/meta_runs.jsonl`."""
        eta_eval = self.meta_ledger.evaluate_eta_and_efficiency(
            projected_ledger,
            actual_nodes_built=actual_nodes_built,
            actual_repair_rounds=actual_repair_rounds,
            copy_inertia_strikes=copy_inertia_strikes,
            false_pass_reworks=false_pass_reworks,
            repeated_node_failures=repeated_node_failures,
            wall_time_s=wall_time_s,
        )
        comp_vers = dict(self._self_mind_registry.get("component_versions", {}))
        return self.meta_ledger.record_run_and_compare_upgrades(
            run_id=run_id,
            rcg_commit_sha=self.current_commit_sha,
            component_versions=comp_vers,
            pass_rate=pass_rate,
            repair_efficiency=repair_efficiency,
            eta_eval=eta_eval,
            changed_components=changed_components,
        )

    def annotate_rcg_statement(
        self,
        raw_item: str,
        focal_node_id: str,
        *,
        active_contract_text: str = "",
    ) -> Tuple[str, MultiAxisInputCertainty]:
        """Frame a raw RCG/solver statement with deterministic 7-axis input certainty."""
        return infer_and_annotate_context_item(
            raw_item,
            focal_node_id=focal_node_id,
            circuit=self.circuit,
            active_contract_text=active_contract_text,
            current_commit_sha=self.current_commit_sha,
        )

    def build_active_rcg2_context(
        self,
        focal_node_ids: Sequence[str],
        backend: Any,
        query_sig64: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Propagate RCG 2 circuit messages and emit strictly latent-only 4D gain context."""
        if any(nid in self.circuit.headers for nid in focal_node_ids):
            self.circuit.propagate_messages(rounds=2, active_seed_ids=[nid for nid in focal_node_ids if nid in self.circuit.headers])
        plan = self.adapter.build_certainty_gated_kv_plan(
            self.vault,
            focal_node_ids,
            native_server_gain_supported=True,
        )
        latent_gains: Dict[str, float] = dict(plan["per_handle_gains"])
        latent_ids: List[str] = list(plan["ordered_latent_ids"])

        for fid in focal_node_ids:
            lid = self._node_latent_ids.get(fid)
            if lid and lid not in latent_gains and self._is_handle_live(lid, backend):
                hdr = self.vault.headers.get(fid)
                u = hdr.certainty_u if hdr is not None else 0.65
                latent_ids.append(lid)
                latent_gains[lid] = round(tri_coupled_certainty(u, self.alpha, self.num_rungs).attention_gain, 6)

        if query_sig64 is not None:
            for fid in focal_node_ids:
                hdr = self.vault.headers.get(fid)
                if hdr is None:
                    continue
                sim = max(0.0, cosine_sim(query_sig64, hdr.key_sig64))
                for h_hash in hdr.stack_entry_hashes:
                    ent = self.vault.content_cache.get(h_hash)
                    if ent and ent.latent_id in latent_gains:
                        latent_gains[ent.latent_id] = round(latent_gains[ent.latent_id] * (1.0 + 0.35 * sim), 6)

        headers_meta = []
        for nid in focal_node_ids:
            if nid not in self.vault.headers:
                continue
            vhdr = self.vault.headers[nid]
            chdr = self.circuit.headers.get(nid)
            v_rung0 = bool(
                getattr(vhdr, "verified_rung0", False)
                or float(getattr(vhdr, "certainty_u", 0.0)) >= 0.95
                or getattr(vhdr, "rung_band", 3) == 0
                or (chdr is not None and chdr.is_sacred_rung0)
            )
            ma_cert = evaluate_multi_axis_input_certainty(
                "callable_profile" if v_rung0 else "partial_sub_node",
                source_node_id=nid,
                focal_node_id=nid,
                circuit=self.circuit,
                verified_rung0=v_rung0,
            )
            headers_meta.append(
                {
                    "node_id": nid,
                    "designation": vhdr.designation,
                    "certainty_u": vhdr.certainty_u,
                    "rung_band": vhdr.rung_band,
                    "multi_axis_certainty": asdict(ma_cert),
                }
            )
        return {
            "latent_ids": latent_ids,
            "latent_gains": latent_gains,
            "headers": headers_meta,
            "prose_leaked": False,
        }

    def register_glossary_term(
        self,
        term: str,
        definition: str,
        backend: Any = None,
        scope_node_id: str = "@rcg/global",
        source_node_id: str = "@rcg/input_analysis",
    ) -> Dict[str, Any]:
        """Store a scoped @rcg/glossary term and optionally encode its deduplicated RCG 2 latent handle."""
        term_clean = term.strip()
        defn_clean = definition.strip()
        if not term_clean or not defn_clean:
            raise ValueError("Glossary term and definition must be non-empty.")
        scope_clean = (scope_node_id or "@rcg/global").strip() or "@rcg/global"
        src_clean = (source_node_id or "@rcg/input_analysis").strip() or "@rcg/input_analysis"
        rcg_ee.assert_lexical_purity(f"{term_clean} {defn_clean}", context_label="register_glossary_term")

        term_key = term_clean.lower()
        if scope_clean == "@rcg/global":
            self.epistemic.upsert_glossary_term(
                term_clean,
                defn_clean,
                scope_node_id="@rcg/global",
                source_node_id=src_clean,
            )

        ckey = (term_key, scope_clean, defn_clean)
        cached = self._glossary_latent_cache.get(ckey)
        latent_id: Optional[str] = None
        sig64: List[float] = []
        if cached is not None and (
            backend is None
            or (cached.get("latent_id") and self._is_handle_live(str(cached["latent_id"]), backend))
        ):
            latent_id = cached.get("latent_id")
            sig64 = list(cached.get("sig64") or [])
        elif backend is not None:
            scope_suffix = f" (scope: {scope_clean})" if scope_clean != "@rcg/global" else ""
            h = backend.encode_batch(
                [{"text": f"Definition of {term_clean}{scope_suffix}: {defn_clean}", "tag": f"glossary.{term_clean}"}],
                max_vecs=0,
            )[0]
            latent_id = str(getattr(h, "latent_id", None) if not isinstance(h, dict) else h.get("latent_id"))
            sig64 = list(getattr(h, "sig64", []) if not isinstance(h, dict) else (h.get("sig64") or []))

        rec: Dict[str, Any] = {
            "term": term_clean,
            "definition": defn_clean,
            "scope": scope_clean,
            "source": src_clean,
            "latent_id": latent_id,
            "sig64": sig64,
        }
        self._scoped_glossary.setdefault(scope_clean, {})[term_key] = rec
        self._glossary_latent_cache[ckey] = rec
        if scope_clean == "@rcg/global":
            self._glossary_latents[term_key] = rec
        return rec

    def extract_and_register_glossary_definitions(
        self,
        raw_text: str,
        *,
        scope_node_id: str = "@rcg/global",
        source_node_id: str = "@rcg/scanner",
        backend: Any = None,
    ) -> List[Dict[str, Any]]:
        """Deterministically extract and register explicit/NL/signature definitions in <1ms without LLM calls."""
        default_scope = (scope_node_id or "@rcg/global").strip() or "@rcg/global"
        src_clean = (source_node_id or "@rcg/scanner").strip() or "@rcg/scanner"
        stripped_text = _strip_prior_notes_header(raw_text)
        if not stripped_text.strip():
            return []

        ingested: List[Dict[str, Any]] = []
        for line in stripped_text.splitlines():
            if not line.strip():
                continue
            extracted: Optional[Tuple[str, str, str, bool]] = None

            m1 = _PAT_SCOPED_OVERRIDE.match(line)
            if m1:
                raw_scope = m1.group(1).strip()
                if raw_scope.startswith("@rcg/"):
                    eff_scope = raw_scope
                else:
                    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_scope).strip("_").lower()
                    eff_scope = f"@rcg/scope/{slug}" if slug else default_scope
                extracted = (m1.group(2), m1.group(3), eff_scope, False)
            else:
                for pat in (_PAT_DEFINE_EXPLICIT, _PAT_WALRUS_DEF, _PAT_BOLD_COLON, _PAT_BACKTICK_DEF):
                    m2 = pat.match(line)
                    if m2:
                        extracted = (m2.group(1), m2.group(2), default_scope, False)
                        break

            if extracted is None:
                m3 = _PAT_NL_DEF.match(line)
                if m3:
                    extracted = (m3.group(1), m3.group(2), default_scope, False)

            if extracted is None:
                m4 = _PAT_IDENT_COLON.match(line)
                if m4:
                    extracted = (m4.group(1), m4.group(2), default_scope, False)

            if extracted is None:
                m5 = _PAT_PY_SIG.match(line)
                if m5:
                    sym = m5.group(1).strip()
                    sig = m5.group(2).strip()
                    cmt = (m5.group(3) or "").strip()
                    sig_defn = f"{sym}{sig}" + (f" — {cmt}" if cmt else "")
                    extracted = (sym, sig_defn, default_scope, True)

            if extracted is None:
                continue

            raw_term, raw_defn, eff_scope, is_sig = extracted
            term_clean = raw_term.strip().strip("`*")
            defn_clean = raw_defn.strip()
            tkey = term_clean.lower()
            if (
                not term_clean
                or not defn_clean
                or tkey in _SCANNER_STOP_LABELS
                or len(term_clean) < 2
                or len(defn_clean) < 3
                or term_clean.startswith("@rcg")
                or tkey.startswith("http")
                or defn_clean.startswith("//")
            ):
                continue

            existing = self._scoped_glossary.get(eff_scope, {}).get(tkey)
            if existing is None and eff_scope == "@rcg/global":
                existing = self.epistemic.glossary_terms.get(tkey)
            if is_sig and existing is not None and len(str(existing.get("definition", ""))) >= len(defn_clean):
                continue

            if (
                existing is not None
                and str(existing.get("definition", "")) == defn_clean
                and (backend is None or (existing.get("latent_id") and self._is_handle_live(str(existing["latent_id"]), backend)))
            ):
                continue

            try:
                rec = self.register_glossary_term(
                    term_clean,
                    defn_clean,
                    backend=backend,
                    scope_node_id=eff_scope,
                    source_node_id=src_clean,
                )
            except ValueError:
                continue
            ingested.append(rec)
        return ingested

    def register_data_artifact(
        self,
        artifact: Dict[str, Any],
        backend: Any = None,
    ) -> Dict[str, Any]:
        """Register an isolated verbatim data/example artifact in RCG 1/2 and glossary."""
        slug = str(artifact.get("name") or "artifact").strip() or "artifact"
        node_id = str(artifact.get("node_id") or f"@rcg/input_analysis/data/{slug}")
        fmt = str(artifact.get("format") or "json")
        kind = str(artifact.get("kind") or "inline_data")
        row_count = int(artifact.get("row_count") or 0)
        file_path = artifact.get("file_path")
        desc = str(artifact.get("description") or f"{kind} ({fmt}, rows={row_count})").strip()
        sym_map = dict(artifact.get("worked_examples_by_symbol") or {})
        syms = sorted(sym_map.keys())
        anchor_text = desc + (f" symbols={','.join(syms)}" if syms else "")
        try:
            rcg_ee.assert_lexical_purity(f"{node_id} {anchor_text}", context_label="register_data_artifact")
        except ValueError:
            anchor_text = rcg_ee._sanitize_for_rcg(anchor_text)

        tri = tri_coupled_certainty(0.95, alpha=self.alpha, num_rungs=self.num_rungs)
        hdr = self.vault.register_node(
            node_id,
            designation="co_node",
            super_node_id="@rcg/input_analysis/overview",
            anchor_summary=anchor_text[:160],
            certainty_u=tri.certainty_u,
            certainty_f=tri.certainty_f,
            rung_band=tri.rung_band,
        )
        if not hdr.key_sig64:
            hdr.key_sig64 = compute_key_sig64(f"{node_id} {anchor_text}")
            self.vault.persist()

        latent_id: Optional[str] = None
        if backend is not None:
            canonical_payload = {
                "node_id": node_id,
                "kind": kind,
                "format": fmt,
                "description": desc,
                "file_path": file_path,
                "row_count": row_count,
                "symbols": syms,
            }
            entry, _ = self.vault.encode_and_append(
                node_id,
                "rcg2_data_artifact",
                json.dumps(canonical_payload, sort_keys=True),
                backend,
                certainty_u=tri.certainty_u,
                rung_band=tri.rung_band,
                verified_rung0=True,
                export_snapshot=False,
                rollup_super_node=False,
            )
            latent_id = entry.latent_id
            self._node_latent_ids[node_id] = latent_id

        g_term = slug if re.match(r"^[A-Za-z_][A-Za-z0-9_.-]{1,40}$", slug) else f"data_{abs(hash(node_id)) % 100000}"
        g_defn = anchor_text[:200]
        try:
            g_rec = self.register_glossary_term(g_term, g_defn, backend=backend)
        except ValueError:
            g_rec = {"term": g_term, "definition": rcg_ee._sanitize_for_rcg(g_defn), "latent_id": None}
        if syms:
            self._data_artifact_symbols[node_id] = set(syms)

        artifact_path: Optional[str] = None
        if self.archive_root.is_dir():
            data_dir = self.archive_root / "data_artifacts"
            os.makedirs(data_dir, exist_ok=True)
            safe_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", slug).strip("_") or "artifact"
            out_path = data_dir / f"{safe_slug}.json"
            disk_payload = {
                "node_id": node_id,
                "name": slug,
                "kind": kind,
                "format": fmt,
                "description": desc,
                "file_path": file_path,
                "row_count": row_count,
                "raw_text": artifact.get("raw_text", ""),
                "worked_examples_by_symbol": sym_map,
            }
            out_path.write_text(json.dumps(disk_payload, indent=2, sort_keys=True), encoding="utf-8")
            artifact_path = str(out_path)

        return {
            "node_id": node_id,
            "name": slug,
            "latent_id": latent_id,
            "glossary_term": g_rec.get("term"),
            "artifact_path": artifact_path,
        }

    def scan_input_glossary_and_rcg_matches(
        self,
        raw_text: str,
        backend: Any = None,
        top_k: int = 6,
        scope_node_id: str = "@rcg/global",
    ) -> Dict[str, Any]:
        """Read-only scope-aware M1 scanner matching @rcg/* refs, glossary terms, and WarmHeader nodes."""
        text = raw_text or ""
        eff_scope = (scope_node_id or "@rcg/global").strip() or "@rcg/global"
        rcg_refs = sorted(set(_RCG_REF_RE.findall(text)))
        cap = max(1, int(top_k))

        # Collect eligible glossary terms: @rcg/global base, overlaid by matching narrower scopes only.
        eligible: Dict[str, Dict[str, Any]] = {}
        for tkey, rec in self.epistemic.glossary_terms.items():
            eligible[tkey] = {
                "term": rec["term"],
                "definition": rec["definition"],
                "scope": "@rcg/global",
                "is_scoped_override": False,
            }
        for tkey, rec in self._scoped_glossary.get("@rcg/global", {}).items():
            eligible[tkey] = {
                "term": rec["term"],
                "definition": rec["definition"],
                "scope": "@rcg/global",
                "is_scoped_override": False,
            }
        if eff_scope != "@rcg/global":
            matching_scopes = [
                sc
                for sc in self._scoped_glossary
                if sc != "@rcg/global" and (sc == eff_scope or eff_scope.startswith(sc.rstrip("/") + "/"))
            ]
            matching_scopes.sort(key=len)
            for sc in matching_scopes:
                for tkey, rec in self._scoped_glossary[sc].items():
                    eligible[tkey] = {
                        "term": rec["term"],
                        "definition": rec["definition"],
                        "scope": sc,
                        "is_scoped_override": True,
                    }

        glossary_matches: List[Dict[str, Any]] = []
        if text and eligible:
            for item in eligible.values():
                term = str(item["term"])
                pat = rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])"
                if re.search(pat, text, re.IGNORECASE):
                    glossary_matches.append(dict(item))
                    if len(glossary_matches) >= cap:
                        break

        q_sig64 = compute_key_sig64(text or "empty")
        q_tokens = set(_ID_TOKEN_RE.findall(text))

        scored_nodes: List[Tuple[float, str]] = []
        for nid, hdr in self.vault.headers.items():
            if hdr.falsified:
                continue
            sim = cosine_sim(q_sig64, hdr.key_sig64)
            n_tokens = set(_ID_TOKEN_RE.findall(f"{nid} {hdr.anchor_summary}"))
            overlap = len(q_tokens & n_tokens) / max(1, len(n_tokens)) if n_tokens else 0.0
            ref_bonus = 0.5 if any(ref.endswith(nid) or nid in ref for ref in rcg_refs) else 0.0
            data_syms = self._data_artifact_symbols.get(nid)
            sym_bonus = 0.35 if (data_syms and (q_tokens & data_syms)) else 0.0
            score = 0.55 * sim + 0.45 * overlap + ref_bonus + sym_bonus
            if score > 0.12 or ref_bonus > 0.0 or sym_bonus > 0.0:
                scored_nodes.append((score, nid))
        scored_nodes.sort(key=lambda x: (-x[0], x[1]))
        matched_node_ids = [nid for _, nid in scored_nodes[:cap]]

        latent_ids: List[str] = []
        latent_gains: Dict[str, float] = {}
        if backend is not None:
            for gm in glossary_matches:
                tkey = str(gm["term"]).strip().lower()
                sc = str(gm["scope"])
                grec = self._scoped_glossary.get(sc, {}).get(tkey)
                if grec is None and sc == "@rcg/global":
                    grec = self._glossary_latents.get(tkey)
                if grec and grec.get("latent_id") and self._is_handle_live(str(grec["latent_id"]), backend):
                    lid = str(grec["latent_id"])
                    if lid not in latent_gains:
                        latent_ids.append(lid)
                        latent_gains[lid] = 1.25
            if matched_node_ids:
                ctx = self.build_active_rcg2_context(matched_node_ids, backend, query_sig64=q_sig64)
                for lid in ctx["latent_ids"]:
                    if lid not in latent_gains:
                        latent_ids.append(lid)
                        latent_gains[lid] = ctx["latent_gains"][lid]

        return {
            "rcg_refs": rcg_refs,
            "glossary_matches": glossary_matches,
            "matched_node_ids": matched_node_ids,
            "latent_ids": latent_ids,
            "latent_gains": latent_gains,
        }

    def attach_core_front_door_context(
        self,
        prompt_text: str,
        backend: Any = None,
        top_k: int = 6,
        exclude_node_ids: Sequence[str] = (),
        ingest_definitions: bool = True,
        scope_node_id: str = "@rcg/global",
        source_node_id: str = "@rcg/scanner",
    ) -> Dict[str, Any]:
        """Scan prompt text in <1ms, auto-ingest definitions, and prepend canonical E4b prior notes."""
        raw_prompt = str(prompt_text or "")
        already_prefixed = (
            raw_prompt.lstrip().startswith("--- PRIOR NOTES & DEFINITIONS ---")
            or raw_prompt.lstrip().startswith("Prior Notes & Definitions:")
        )
        body_for_scan = _strip_prior_notes_header(raw_prompt)
        if ingest_definitions:
            ingested = self.extract_and_register_glossary_definitions(
                body_for_scan,
                scope_node_id=scope_node_id,
                source_node_id=source_node_id,
                backend=backend,
            )
        else:
            ingested = []

        excluded = {str(x) for x in (exclude_node_ids or ()) if x}
        scan = self.scan_input_glossary_and_rcg_matches(
            body_for_scan or raw_prompt,
            backend=backend,
            top_k=top_k,
            scope_node_id=scope_node_id,
        )

        matched_node_ids: List[str] = []
        seen_nids: Set[str] = set()
        for nid in scan.get("matched_node_ids", []):
            nid_s = str(nid)
            if nid_s and nid_s not in excluded and nid_s not in seen_nids:
                seen_nids.add(nid_s)
                matched_node_ids.append(nid_s)

        cap = max(1, int(top_k))
        for ref in scan.get("rcg_refs", []):
            ref_s = str(ref)
            for nid, hdr in self.vault.headers.items():
                nid_s = str(nid)
                if getattr(hdr, "falsified", False) or nid_s in excluded or nid_s in seen_nids:
                    continue
                if ref_s == nid_s or ref_s.endswith("/" + nid_s) or nid_s.endswith(ref_s) or ref_s in nid_s:
                    if len(matched_node_ids) < cap:
                        seen_nids.add(nid_s)
                        matched_node_ids.append(nid_s)

        lines: List[str] = []
        glossary_lines: List[str] = []
        for g in scan.get("glossary_matches", []):
            t = str(g.get("term", "")).strip()
            d = str(g.get("definition", "")).strip()
            if t and d:
                scope_tag = f" [scope: {g['scope']}]" if g.get("is_scoped_override") else ""
                glossary_lines.append(f"- {t}{scope_tag}: {d}")
        if glossary_lines:
            lines.append("Defined Terms:")
            lines.extend(glossary_lines)

        note_lines: List[str] = []
        for nid in matched_node_ids:
            hdr = self.vault.headers.get(nid)
            ep_st = self.epistemic.nodes.get(nid)
            summary = str(getattr(hdr, "anchor_summary", "") or "").strip() if hdr is not None else ""
            if not summary and ep_st is not None:
                summary = str(getattr(ep_st, "summary", "") or "").strip()
            if not summary:
                continue
            cert_raw = getattr(ep_st, "effective_certainty", None) if ep_st is not None else getattr(hdr, "certainty_u", 0.5)
            cert = float(0.5 if cert_raw is None else cert_raw)
            role_lbl = (
                "foundational"
                if (cert >= 0.80 or (ep_st is not None and ep_st.blast_radius >= 0.55))
                else ("unverified draft" if cert < 0.50 else "working note")
            )
            is_disputed = bool(
                (ep_st is not None and getattr(ep_st, "needs_reevaluation", False))
                or (hdr is not None and (getattr(hdr, "disputed", False) or getattr(hdr, "needs_verification", False)))
            )
            if is_disputed:
                reason = ""
                if ep_st is not None and isinstance(getattr(ep_st, "flags", None), dict):
                    reason = str(ep_st.flags.get("needs_reevaluation") or "").strip()
                if not reason and hdr is not None:
                    reason = str(getattr(hdr, "dispute_reason", "") or "").strip()
                disp_lbl = f", disputed — needs verification: {reason}" if reason else ", disputed — needs verification"
            else:
                disp_lbl = ""
            clean_id = re.sub(r"^@?rcg/+", "", nid).strip("/") or nid
            note_lines.append(f"- [{clean_id}] (confidence: {cert:.2f}, {role_lbl}{disp_lbl}): {summary}")
        if note_lines:
            lines.append("Prior Notes:")
            lines.extend(note_lines)

        if not lines:
            prior_notes_block = ""
            enriched_text = raw_prompt
        else:
            prior_notes_block = "--- PRIOR NOTES & DEFINITIONS ---\n" + "\n".join(lines)
            try:
                rcg_ee.assert_lexical_purity(prior_notes_block, context_label="attach_core_front_door_context")
            except ValueError:
                prior_notes_block = rcg_ee._sanitize_for_rcg(prior_notes_block)
            if already_prefixed:
                enriched_text = raw_prompt
            elif raw_prompt:
                enriched_text = f"{prior_notes_block}\n\n{raw_prompt}"
            else:
                enriched_text = prior_notes_block

        return {
            "enriched_text": enriched_text,
            "prior_notes_block": prior_notes_block,
            "matched_glossary": list(scan.get("glossary_matches", [])),
            "matched_rcg_refs": list(scan.get("rcg_refs", [])),
            "matched_node_ids": matched_node_ids,
            "latent_ids": list(scan.get("latent_ids", [])),
            "latent_gains": dict(scan.get("latent_gains", {})),
            "ingested_glossary": ingested,
            "scope_node_id": scope_node_id,
        }
