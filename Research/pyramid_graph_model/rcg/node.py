"""Two-RCG Bridge (`Reflective Call Graph`): RCG 1 PlanPlan Archive <-> 48-Layer RCG 2 Graph.

Implements `[0_5_0_0]` (`Research/pyramid_graph_model/rcg/node.py`):
- `PlanPlanNodeSpec`: 19-field model-agnostic PlanPlan node dataclass (enforcing Phase B `has_core=True`)
- `TwoRCGBridge`: synchronizes permanent git-backed `RCG 1` archives with live 48-layer `RCG 2` KV graphs,
  executes `<1 ms` front-door context scanning (`G3` scoped isolation + deduplicated handles + `E4b` formatting),
  performs `O(1)` in-memory `dereference_rcg_refs`, and records MindsEye introspection telemetry.
- `_strip_prior_notes_header`: deterministic idempotency guard for front-door scanning.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import InitVar, asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
_PKG_DIR = Path(os.path.dirname(str(_THIS_DIR)))
_RESEARCH_DIR = Path(os.path.dirname(str(_PKG_DIR)))
_REPO_ROOT = Path(os.path.dirname(str(_RESEARCH_DIR)))
_DEFAULT_DEPS = Path(
    os.environ.get("GRAPHMODEL_DEPS_DIR", "").strip()
    or str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs")
)
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_PKG_DIR), str(_DEFAULT_DEPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rcg_epistemic_engine as rcg_ee  # noqa: E402
from Research.functional_v1.epistemic_rcg_adapter import (  # noqa: E402
    EpistemicRCGAdapter,
    stepping_certainty_continuum,
    tri_coupled_certainty,
)
from Research.functional_v1.latent_vault import TwoTierLatentVault  # noqa: E402
from Research.pyramid_graph_model.rcg_git_mindseye_telemetry import (  # noqa: E402
    MindsEyeMetaLedger,
    RCGGitTimeAxis,
    register_self_mind_nodes_in_rcg,
)

try:
    from .active_circuit import (  # noqa: E402
        ActiveRCGCircuit,
        compute_key_sig64,
        cosine_sim,
    )
except ImportError:
    from Research.proto_graph_model.active_rcg_circuit import (  # noqa: E402
        ActiveRCGCircuit,
        compute_key_sig64,
        cosine_sim,
    )

try:
    from .certainty import (  # noqa: E402
        MultiAxisInputCertainty,
        evaluate_multi_axis_input_certainty,
        infer_and_annotate_context_item,
    )
except ImportError:
    from Research.pyramid_graph_model.rcg_input_certainty import (  # noqa: E402
        MultiAxisInputCertainty,
        evaluate_multi_axis_input_certainty,
        infer_and_annotate_context_item,
    )

try:
    from .connector import (  # noqa: E402
        ConnectorBinding,
        ConnectorOperatorHook,
        RCGConnector,
        RCGConnectorRegistry,
    )
except ImportError:
    from Research.pyramid_graph_model.rcg_connectors import (  # noqa: E402
        ConnectorBinding,
        ConnectorOperatorHook,
        RCGConnector,
        RCGConnectorRegistry,
    )


__all__ = [
    "PlanPlanNodeSpec",
    "TwoRCGBridge",
    "_strip_prior_notes_header",
    "_VALID_PLANPLAN_DESIGNATIONS",
    "_PLANPLAN_TO_CIRCUIT_DESIG",
    "_SCANNER_STOP_LABELS",
    "_find_git_repo_info",
    "_parse_simple_frontmatter",
]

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
    "run_id", "task_id", "elapsed_ms", "wall_time_s", "model_id",
    "session_epoch", "archive_root", "vault_dir", "pass_rate",
    "repair_efficiency", "commit_sha", "timestamp_utc", "started_at",
    "finished_at", "exit_code", "stdout", "stderr",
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

_PHASE_B_BAN_MSG = (
    "Temporary Phase B ban: PlanPlanNodeSpec requires has_core=True (folder-backed nodes only)."
)

_CANONICAL_RECORD_KEYS: Set[str] = {
    "uri",
    "kv_handle",
    "certainty_u",
    "certainty",
    "attention_gain",
    "text",
    "kind",
    "metadata",
    "connectors",
    "received_context",
}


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
    has_core: bool = True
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
    in_file: InitVar[Optional[bool]] = None

    def __post_init__(self, in_file: Optional[bool] = None) -> None:
        if in_file is True or self.has_core is False:
            raise ValueError(_PHASE_B_BAN_MSG)
        if in_file is False:
            self.has_core = True


PlanPlanNodeSpec.in_file = property(lambda self: not bool(self.has_core))  # type: ignore[method-assign]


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
                        sub_items[-1][sk.strip()] = (
                            True if sv.strip() == "true" else (False if sv.strip() == "false" else sv.strip())
                        )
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


def _match_definition_line(line: str, default_scope: str) -> Optional[Tuple[str, str, str, bool]]:
    """Match a single line against the 8 prioritized glossary definition patterns."""
    m1 = _PAT_SCOPED_OVERRIDE.match(line)
    if m1:
        raw_scope = m1.group(1).strip()
        if raw_scope.startswith("@rcg/"):
            eff_scope = raw_scope
        else:
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_scope).strip("_").lower()
            eff_scope = f"@rcg/scope/{slug}" if slug else default_scope
        return (m1.group(2), m1.group(3), eff_scope, False)

    for pat in (_PAT_DEFINE_EXPLICIT, _PAT_WALRUS_DEF, _PAT_BOLD_COLON, _PAT_BACKTICK_DEF):
        m2 = pat.match(line)
        if m2:
            return (m2.group(1), m2.group(2), default_scope, False)

    m3 = _PAT_NL_DEF.match(line)
    if m3:
        return (m3.group(1), m3.group(2), default_scope, False)

    m4 = _PAT_IDENT_COLON.match(line)
    if m4:
        return (m4.group(1), m4.group(2), default_scope, False)

    m5 = _PAT_PY_SIG.match(line)
    if m5:
        sym = m5.group(1).strip()
        sig = m5.group(2).strip()
        cmt = (m5.group(3) or "").strip()
        sig_defn = f"{sym}{sig}" + (f" — {cmt}" if cmt else "")
        return (sym, sig_defn, default_scope, True)

    return None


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
        self._registered_nodes: Dict[str, Dict[str, Any]] = {}
        self.git_axis = RCGGitTimeAxis(self.archive_root)
        self.current_commit_sha: str = self.git_axis.ensure_git_repo()
        self.meta_ledger = MindsEyeMetaLedger(self.archive_root)
        self._self_mind_registry: Dict[str, Any] = {}
        conn_path = self.archive_root / ".rcg_connectors.json"
        if conn_path.exists():
            self.connector_registry: RCGConnectorRegistry = RCGConnectorRegistry.load_connectors(conn_path)
        else:
            self.connector_registry = RCGConnectorRegistry.with_default_archetypes()
        self._ensure_default_extended_archetypes()

    def _ensure_default_extended_archetypes(self) -> None:
        """Ensure Phase B connector archetypes such as `data_for` are registered."""
        cid = "@rcg/connector/data_for"
        if cid not in self.connector_registry.connectors:
            self.connector_registry.register_connector(
                RCGConnector(
                    connector_id=cid,
                    archetype_slug="data_for",
                    circuit_edge_type="co_node_of",
                    semantic_rule="Isolated verbatim data or worked-example artifact bound to target specification nodes.",
                    transformation_contract="data_artifact -> target_spec_context",
                    default_source_kind="spec_axiom",
                    base_certainty_profile={
                        "direct_u": 0.95,
                        "assoc_hop_decay": 0.90,
                        "scope_mode": "VERIFIED_LOCAL_SCOPE",
                        "polarity_tier": "CONSTRUCTIVE_PRESCRIPTION",
                        "is_spec_locked": True,
                    },
                    operator_slot=ConnectorOperatorHook(mode="scalar_gain", default_gain=1.0),
                )
            )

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

    def certainty_to_attention_gain(self, certainty_u: float) -> float:
        """Map certainty_u in [0, 1] to calibrated 4D attention_gain_v1 scalar via `.certainty`."""
        uc = max(0.0, min(1.0, float(certainty_u)))
        try:
            from .certainty import certainty_to_attention_gain as _cert_to_gain

            try:
                from .certainty import compute_stepping_sine_continuum as _continuum

                f_u = float(_continuum(uc, alpha=self.alpha, num_rungs=self.num_rungs))
            except ImportError:
                f_u = stepping_certainty_continuum(uc, alpha=self.alpha, num_rungs=self.num_rungs)
            res = _cert_to_gain(f_u)
            if isinstance(res, dict):
                return float(res.get("gain", 0.25 + 1.75 * f_u))
            return float(res)
        except ImportError:
            return float(tri_coupled_certainty(uc, alpha=self.alpha, num_rungs=self.num_rungs).attention_gain)

    def has_rcg_ref(self, uri: str) -> bool:
        """O(1) Write-Before-Send registration check for an `@rcg/...` URI."""
        if not isinstance(uri, str):
            return False
        ref = uri.strip()
        if not ref:
            return False
        if (
            ref in self._registered_nodes
            or ref in self.vault.headers
            or ref in self.circuit.headers
            or ref in self.epistemic.nodes
            or ref in self._node_latent_ids
        ):
            return True
        if ref.startswith("@rcg/glossary/"):
            tkey = ref[len("@rcg/glossary/") :].strip().lower()
            if tkey and (tkey in self._glossary_latents or tkey in self.epistemic.glossary_terms):
                return True
        return False

    def register_node(
        self,
        uri: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """General Write-Before-Send registration for any `@rcg/...` URI in the Reflective Call Graph."""
        uri_clean = str(uri or "").strip()
        if not uri_clean:
            raise ValueError("RCG node URI must be non-empty.")
        meta = dict(metadata or {})

        kind = str(meta.get("kind") or ("ops" if uri_clean.startswith("@rcg/ops/") else "node"))
        raw_cert = meta.get("certainty_u", meta.get("certainty", 0.65))
        cert_u = max(0.0, min(1.0, float(0.65 if raw_cert is None else raw_cert)))
        kv_handle = meta.get("kv_handle") or meta.get("kv_handle_id") or meta.get("latent_id") or self._node_latent_ids.get(uri_clean)
        text = str(
            meta.get("text")
            or meta.get("summary")
            or meta.get("anchor_summary")
            or meta.get("definition")
            or meta.get("rcg1_spec")
            or ""
        )
        falsified = bool(meta.get("falsified", False))
        verified_rung0 = bool(meta.get("verified_rung0", False) or cert_u >= 0.95)
        raw_desig = str(meta.get("designation") or "node")
        circuit_desig = (
            raw_desig
            if raw_desig in ("super_node", "node", "sub_node", "co_node")
            else _PLANPLAN_TO_CIRCUIT_DESIG.get(raw_desig, "node")
        )

        tri = tri_coupled_certainty(cert_u, alpha=self.alpha, num_rungs=self.num_rungs)
        vhdr = self.vault.register_node(
            uri_clean,
            designation=circuit_desig,
            super_node_id=meta.get("super_node_id"),
            anchor_summary=(text or uri_clean)[:160],
            certainty_u=tri.certainty_u,
            certainty_f=tri.certainty_f,
            rung_band=tri.rung_band,
        )
        if falsified:
            vhdr.falsified = True
            self.vault.persist()

        circuit_meta = dict(meta)
        if kv_handle is not None:
            circuit_meta["latent_id"] = str(kv_handle)
            self._node_latent_ids[uri_clean] = str(kv_handle)

        self.circuit.register_node(
            uri_clean,
            designation=circuit_desig,
            text_for_sig=text or uri_clean,
            certainty=tri.certainty_u,
            status="falsified" if falsified else ("solved" if verified_rung0 else "pending"),
            metadata=circuit_meta,
        )
        if isinstance(meta.get("received_context"), dict):
            self.circuit.received_context[uri_clean] = dict(meta["received_context"])

        stored = {
            "uri": uri_clean,
            "kv_handle": str(kv_handle) if kv_handle is not None else None,
            "certainty_u": cert_u,
            "certainty": cert_u,
            "attention_gain": round(self.certainty_to_attention_gain(cert_u), 6),
            "text": text,
            "kind": kind,
            "metadata": dict(meta),
            "falsified": falsified,
        }
        self._registered_nodes[uri_clean] = stored
        return dict(stored)

    def register_ops_node(
        self,
        uri: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Write-Before-Send registration for `@rcg/ops/*` control or reroute nodes."""
        meta = dict(metadata or {})
        meta.setdefault("kind", "ops")
        return self.register_node(uri, meta)

    def register_ops_reroute_node(
        self,
        uri: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Alias for `register_ops_node` supporting MindLogisticsBus reroute registration."""
        return self.register_ops_node(uri, metadata)

    def write_rcg1_planplan_tree(
        self,
        nodes: Sequence[PlanPlanNodeSpec],
        plan_subdir: str = "Planning",
    ) -> Path:
        """Persist a strict folder-backed PlanPlan-compliant RCG 1 archive plus epistemic sidecar."""
        by_id: Dict[str, PlanPlanNodeSpec] = {n.node_id: n for n in nodes}
        roots = [n for n in nodes if n.level == 0 and n.super_node_id is None]
        if len(roots) != 1:
            raise ValueError(f"Expected exactly 1 root (level=0, super_node_id=None), got {len(roots)}")
        root_spec = roots[0]

        for n in nodes:
            self._check_spec_purity(n)
            if not getattr(n, "has_core", True) or getattr(n, "in_file", False):
                raise ValueError(_PHASE_B_BAN_MSG)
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
                s_dir = p_dir / f"node_{s_addr}_{s_spec.name}"
                folder_map[sid] = s_dir
                core_map[sid] = s_dir / f"CORE_{s_addr}_{s_spec.name}.md"
                _assign(sid)

        _assign(root_spec.node_id)

        def _rel_path(from_dir: Path, target_file: Path) -> str:
            return os.path.relpath(str(target_file), str(from_dir)).replace("\\", "/")

        for nid, spec in by_id.items():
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
                    fm.append(f"    path: {_rel_path(ndir, core_map[sid])}")
            fm.append("---")

            proj_lines = ["## sub_nodes", ""]
            if not spec.sub_node_ids:
                proj_lines.append("*(none — leaf node)*")
            else:
                for sid in spec.sub_node_ids:
                    sub = by_id[sid]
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
            design_yaml: List[str] = ["## design", "", "```yaml"]
            if spec.sub_node_ids:
                design_yaml.append("sub_nodes:")
                for sid in spec.sub_node_ids:
                    design_yaml.append(f"  - {by_id[sid].name}")
            else:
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

        dash_script = (
            Path.home()
            / "VMs"
            / "vm_manager"
            / "mailbox"
            / "agent_memory_framework"
            / "framework"
            / "generate_dashboards.py"
        )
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
                    "has_core": bool(n.has_core),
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
        sidecar_raw = (
            json.loads(self._sidecar_path(plan_subdir).read_text(encoding="utf-8"))
            if self._sidecar_path(plan_subdir).exists()
            else {}
        )
        sc_nodes: Dict[str, Dict[str, Any]] = dict(sidecar_raw.get("nodes") or {})

        loaded: Dict[str, PlanPlanNodeSpec] = {}
        legacy_entries: List[Tuple[str, Dict[str, Any]]] = []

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
                            legacy_entries.append((
                                cand_id,
                                {
                                    "super_id": nid,
                                    "name": sname,
                                    "level": int(fields.get("level", 0)) + 1,
                                    "designation": str(ent.get("designation", "code (function)")),
                                },
                            ))
            else:
                for sid in sub_ids:
                    if sc_nodes.get(sid, {}).get("in_file"):
                        legacy_entries.append((
                            sid,
                            {
                                "super_id": nid,
                                "name": sid.split(".")[-1],
                                "level": int(fields.get("level", 0)) + 1,
                                "designation": sc_nodes[sid].get("designation", "code (function)"),
                            },
                        ))

            loaded[nid] = PlanPlanNodeSpec(
                node_id=nid,
                name=name,
                level=int(fields.get("level", 0)),
                designation=str(fields.get("designation", "grouping")),
                status=str(fields.get("status", "draft")),
                settled_by=str(fields.get("settled_by", "project-lead")),
                has_core=True,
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

        for sid, info in legacy_entries:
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
                has_core=True,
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

    def rcg2_project(
        self,
        spec: PlanPlanNodeSpec,
        backend: Any,
        force_reencode: bool = False,
    ) -> Dict[str, Any]:
        """Project an RCG 1 node into a 48-layer RCG 2 latent handle + tri-coupled gain metadata."""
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
        self._registered_nodes[spec.node_id] = {
            "uri": spec.node_id,
            "kv_handle": latent_id,
            "certainty_u": tri.certainty_u,
            "certainty": tri.certainty_u,
            "attention_gain": round(tri.attention_gain, 6),
            "text": spec.definition or spec.name,
            "kind": spec.designation,
            "metadata": {
                "name": spec.name,
                "level": spec.level,
                "designation": spec.designation,
                "contract_signature": spec.contract_signature,
                "verified_rung0": spec.verified_rung0,
                "kv_layers": kv_layers,
                "neg_latent_ids": list(neg_ids),
            },
            "falsified": False,
        }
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

    def translate_node_to_rcg2(
        self,
        spec: PlanPlanNodeSpec,
        backend: Any,
        force_reencode: bool = False,
    ) -> Dict[str, Any]:
        """Compat alias for `rcg2_project`."""
        return self.rcg2_project(spec, backend, force_reencode=force_reencode)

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
            self.circuit.propagate_messages(
                rounds=2,
                active_seed_ids=[nid for nid in focal_node_ids if nid in self.circuit.headers],
            )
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

        lines = stripped_text.splitlines()
        extracted_items: List[Tuple[str, str, str, bool]] = []
        idx = 0
        while idx < len(lines):
            line = lines[idx]
            idx += 1
            if not line.strip():
                continue
            matched = _match_definition_line(line, default_scope)
            if matched is None:
                continue
            raw_term, raw_defn, eff_scope, is_sig = matched
            defn_parts = [raw_defn.strip()]
            if not is_sig:
                while idx < len(lines):
                    nxt = lines[idx]
                    nxt_s = nxt.strip()
                    if not nxt_s:
                        break
                    if not nxt.startswith(("  ", "\t")):
                        break
                    if nxt_s.startswith(("- ", "* ", "#", "//", "def ", "class ", "return ")):
                        break
                    if _match_definition_line(nxt, default_scope) is not None:
                        break
                    defn_parts.append(nxt_s)
                    idx += 1
            extracted_items.append((raw_term, " ".join(defn_parts), eff_scope, is_sig))

        ingested: List[Dict[str, Any]] = []
        for raw_term, raw_defn, eff_scope, is_sig in extracted_items:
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
        """Register an isolated verbatim data/example artifact in RCG 1/2, connectors, and glossary."""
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

        self.circuit.register_node(
            node_id,
            designation="co_node",
            text_for_sig=f"{node_id} {anchor_text}",
            key_sig64=hdr.key_sig64,
            certainty=tri.certainty_u,
            status="solved",
            metadata={
                "kind": kind,
                "format": fmt,
                "row_count": row_count,
                "symbols": syms,
                **({"latent_id": latent_id} if latent_id else {}),
            },
        )
        overview_id = "@rcg/input_analysis/overview"
        if overview_id not in self.circuit.headers:
            self.circuit.register_node(
                overview_id,
                designation="super_node",
                text_for_sig=overview_id,
                certainty=0.95,
                status="solved",
            )
        self._ensure_default_extended_archetypes()
        self.connector_registry.bind(
            "data_for",
            node_id,
            overview_id,
            commit_epoch=self.current_commit_sha,
            instance_payload_ref=slug,
        )
        self.circuit.add_edge(
            node_id,
            overview_id,
            "co_node_of",
            metadata={"connector_id": "@rcg/connector/data_for", "archetype_slug": "data_for"},
        )
        for sym in syms:
            for cand_dst in (sym, f"@rcg/symbol/{sym}"):
                if cand_dst in self.circuit.headers and cand_dst != node_id:
                    self.connector_registry.bind(
                        "data_for",
                        node_id,
                        cand_dst,
                        commit_epoch=self.current_commit_sha,
                        instance_payload_ref=sym,
                    )
                    self.circuit.add_edge(
                        node_id,
                        cand_dst,
                        "co_node_of",
                        metadata={"connector_id": "@rcg/connector/data_for", "archetype_slug": "data_for"},
                    )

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

        self._registered_nodes[node_id] = {
            "uri": node_id,
            "kv_handle": latent_id,
            "certainty_u": tri.certainty_u,
            "certainty": tri.certainty_u,
            "attention_gain": round(tri.attention_gain, 6),
            "text": anchor_text,
            "kind": kind,
            "metadata": {
                "name": slug,
                "format": fmt,
                "row_count": row_count,
                "file_path": file_path,
                "symbols": syms,
                "artifact_path": artifact_path,
            },
            "falsified": False,
        }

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
            anchor_txt = str(getattr(hdr, "anchor_summary", "") or "").strip() if hdr is not None else ""
            if not anchor_txt and ep_st is not None:
                anchor_txt = str(getattr(ep_st, "summary", "") or "").strip()
            if not anchor_txt:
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
            note_lines.append(f"- [{clean_id}] (confidence: {cert:.2f}, {role_lbl}{disp_lbl}): {anchor_txt}")

        # Surface propagated circuit.received_context for focal scope/matched nodes when populated.
        ctx_targets = [scope_node_id, *matched_node_ids]
        seen_ctx: Set[str] = set()
        for ctx_nid in ctx_targets:
            if not ctx_nid or ctx_nid in excluded or ctx_nid in seen_ctx:
                continue
            seen_ctx.add(ctx_nid)
            rc_entry = self.circuit.received_context.get(ctx_nid)
            if not isinstance(rc_entry, dict):
                continue
            contracts = rc_entry.get("inherited_contracts") or []
            negatives = rc_entry.get("inherited_negatives") or []
            if not contracts and not negatives:
                continue
            clean_ctx_id = re.sub(r"^@?rcg/+", "", ctx_nid).strip("/") or ctx_nid
            for c_item in contracts[:2]:
                note_lines.append(f"- [{clean_ctx_id}] (confidence: 0.80, foundational): {c_item}")
            for neg_item in negatives[:2]:
                neg_txt = neg_item.get("reason") if isinstance(neg_item, dict) else str(neg_item)
                if neg_txt:
                    note_lines.append(
                        f"- [{clean_ctx_id}] (confidence: 0.90, foundational, disputed — needs verification: {neg_txt}): Avoid broken pattern."
                    )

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

    def _collect_incident_connectors(self, uri: str) -> List[Dict[str, Any]]:
        """Collect 1-hop incident connectors for `uri` from connector_registry and active circuit."""
        seen: Set[Tuple[str, str, str]] = set()
        edges: List[Dict[str, Any]] = []
        for binding in (*self.connector_registry.outgoing(uri), *self.connector_registry.incoming(uri)):
            key = (binding.connector_id, binding.src_node_id, binding.dst_node_id)
            if key in seen:
                continue
            seen.add(key)
            slug = binding.connector_id.rsplit("/", 1)[-1]
            edges.append(
                {
                    "connector_id": binding.connector_id,
                    "relation": slug,
                    "source": binding.src_node_id,
                    "target": binding.dst_node_id,
                    "src_node_id": binding.src_node_id,
                    "dst_node_id": binding.dst_node_id,
                    "pyramid_weight": binding.pyramid_weight,
                    "commit_epoch": binding.commit_epoch,
                    "instance_payload_ref": binding.instance_payload_ref,
                }
            )
        for c_edge in self.circuit.edges:
            if c_edge.src_id != uri and c_edge.dst_id != uri:
                continue
            cid = str((c_edge.metadata or {}).get("connector_id") or f"@rcg/connector/{c_edge.edge_type}")
            key = (cid, c_edge.src_id, c_edge.dst_id)
            if key in seen:
                continue
            seen.add(key)
            edges.append(
                {
                    "connector_id": cid,
                    "relation": c_edge.edge_type,
                    "source": c_edge.src_id,
                    "target": c_edge.dst_id,
                    "src_node_id": c_edge.src_id,
                    "dst_node_id": c_edge.dst_id,
                    "pyramid_weight": float(c_edge.weight),
                    "commit_epoch": str((c_edge.metadata or {}).get("commit_epoch", "")),
                    "instance_payload_ref": str((c_edge.metadata or {}).get("instance_payload_ref", "")),
                }
            )
        return edges

    def _resolve_single_ref_o1(
        self,
        uri: str,
        backend: Any = None,
        *,
        include_1hop_neighbors: bool = True,
        include_falsified: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], bool]:
        """Resolve one `@rcg/...` URI strictly in O(1) memory with 0 GPU encode calls."""
        reg_rec = self._registered_nodes.get(uri)
        vhdr = self.vault.headers.get(uri)
        chdr = self.circuit.headers.get(uri)
        ep_st = self.epistemic.nodes.get(uri)
        direct_lid = self._node_latent_ids.get(uri)

        gloss_rec: Optional[Dict[str, Any]] = None
        if uri.startswith("@rcg/glossary/"):
            tkey = uri[len("@rcg/glossary/") :].strip().lower()
            gloss_rec = self._glossary_latents.get(tkey) or self.epistemic.glossary_terms.get(tkey)

        if (
            reg_rec is None
            and vhdr is None
            and chdr is None
            and ep_st is None
            and direct_lid is None
            and gloss_rec is None
        ):
            return None, False

        is_falsified = bool(
            (reg_rec is not None and reg_rec.get("falsified", False))
            or (vhdr is not None and getattr(vhdr, "falsified", False))
            or (chdr is not None and getattr(chdr, "status", "") == "falsified")
        )
        if is_falsified and not include_falsified:
            return (
                {
                    "uri": uri,
                    "falsified": True,
                    "kind": (reg_rec or {}).get("kind") or getattr(vhdr, "designation", "node"),
                    "text": (reg_rec or {}).get("text") or getattr(vhdr, "anchor_summary", ""),
                },
                True,
            )

        # Resolve live KV handle in O(1) with 0 GPU encode calls.
        kv_handle: Optional[str] = None
        candidate_handles: List[str] = []
        if direct_lid:
            candidate_handles.append(str(direct_lid))
        if reg_rec and reg_rec.get("kv_handle"):
            candidate_handles.append(str(reg_rec["kv_handle"]))
        if chdr is not None and isinstance(chdr.metadata, dict) and chdr.metadata.get("latent_id"):
            candidate_handles.append(str(chdr.metadata["latent_id"]))
        if vhdr is not None:
            for h_hash in reversed(vhdr.stack_entry_hashes):
                ent = self.vault.content_cache.get(h_hash)
                if ent is not None and not ent.falsified and ent.latent_id:
                    candidate_handles.append(str(ent.latent_id))
                    break
        if gloss_rec is not None and gloss_rec.get("latent_id"):
            candidate_handles.append(str(gloss_rec["latent_id"]))

        for cand in candidate_handles:
            if backend is None or self._is_handle_live(cand, backend):
                kv_handle = cand
                break
        if kv_handle is None and candidate_handles and backend is None:
            kv_handle = candidate_handles[0]

        cert_val: float
        if reg_rec is not None and reg_rec.get("certainty_u") is not None:
            cert_val = float(reg_rec["certainty_u"])
        elif ep_st is not None and getattr(ep_st, "effective_certainty", None) is not None:
            cert_val = float(ep_st.effective_certainty)
        elif vhdr is not None:
            cert_val = float(vhdr.certainty_u)
        elif chdr is not None:
            cert_val = float(chdr.certainty)
        elif gloss_rec is not None:
            cert_val = 0.90
        else:
            cert_val = 0.65
        cert_val = max(0.0, min(1.0, cert_val))

        gain = self.certainty_to_attention_gain(cert_val)
        if is_falsified:
            gain = min(gain, 1.0)

        text_val = ""
        if reg_rec is not None and reg_rec.get("text"):
            text_val = str(reg_rec["text"])
        elif vhdr is not None and vhdr.anchor_summary:
            text_val = str(vhdr.anchor_summary)
        elif ep_st is not None and ep_st.summary:
            text_val = str(ep_st.summary)
        elif gloss_rec is not None:
            text_val = str(gloss_rec.get("definition") or "")

        kind_val = "node"
        if reg_rec is not None and reg_rec.get("kind"):
            kind_val = str(reg_rec["kind"])
        elif gloss_rec is not None:
            kind_val = "glossary"
        elif vhdr is not None and vhdr.designation:
            kind_val = str(vhdr.designation)
        elif chdr is not None and chdr.designation:
            kind_val = str(chdr.designation)

        merged_meta: Dict[str, Any] = {}
        if chdr is not None and isinstance(chdr.metadata, dict):
            merged_meta.update(chdr.metadata)
        if reg_rec is not None and isinstance(reg_rec.get("metadata"), dict):
            merged_meta.update(reg_rec["metadata"])
        if vhdr is not None:
            merged_meta.setdefault("super_node_id", vhdr.super_node_id)
            merged_meta.setdefault("sub_node_ids", list(vhdr.sub_node_ids))
            merged_meta.setdefault("co_node_ids", list(vhdr.co_node_ids))
            merged_meta.setdefault("rung_band", vhdr.rung_band)
        if gloss_rec is not None:
            merged_meta.setdefault("term", gloss_rec.get("term"))
            merged_meta.setdefault("scope", gloss_rec.get("scope", "@rcg/global"))
        if is_falsified:
            merged_meta["falsified"] = True

        connectors = self._collect_incident_connectors(uri) if include_1hop_neighbors else []
        raw_rc = self.circuit.received_context.get(uri)
        received_ctx = dict(raw_rc) if isinstance(raw_rc, dict) else {}

        record: Dict[str, Any] = {
            "uri": uri,
            "kv_handle": kv_handle,
            "certainty_u": round(cert_val, 6),
            "certainty": round(cert_val, 6),
            "attention_gain": round(gain, 6),
            "text": text_val,
            "kind": kind_val,
            "metadata": merged_meta,
            "connectors": connectors,
            "received_context": received_ctx,
        }
        # Surface non-colliding custom fields from registered metadata (e.g., kv_handle_id, wave, nested)
        # so Pillar-1 `dereference_envelope_bundle` & `strip_eta_from_payload` operate uniformly.
        for mk, mv in merged_meta.items():
            if mk not in _CANONICAL_RECORD_KEYS:
                record[mk] = mv
        return record, is_falsified

    def dereference_rcg_refs(
        self,
        envelope_or_refs: Any,
        backend: Any = None,
        *,
        include_1hop_neighbors: bool = True,
        include_falsified: bool = False,
    ) -> Dict[str, Any]:
        """O(1) in-memory dereference returning per-URI dict records (or full slice for an RCGReferenceEnvelope)."""
        is_envelope = (
            not isinstance(envelope_or_refs, (str, bytes, list, tuple, set, frozenset))
            and hasattr(envelope_or_refs, "target_ref")
            and hasattr(envelope_or_refs, "ref_ids")
        )

        if is_envelope:
            if hasattr(envelope_or_refs, "all_refs") and callable(envelope_or_refs.all_refs):
                raw_refs = list(envelope_or_refs.all_refs(include_control=True, include_endpoints=False))
            else:
                raw_refs = [envelope_or_refs.target_ref, *list(envelope_or_refs.ref_ids or ())]
                ctrl = getattr(envelope_or_refs, "control_ref", None)
                if ctrl:
                    raw_refs.append(ctrl)
        elif isinstance(envelope_or_refs, (str, bytes)):
            raw_refs = [str(envelope_or_refs)]
        else:
            raw_refs = [str(r) for r in (envelope_or_refs or ())]

        ordered_refs: List[str] = []
        seen_refs: Set[str] = set()
        for ref in raw_refs:
            r_clean = str(ref).strip()
            if r_clean and r_clean not in seen_refs:
                seen_refs.add(r_clean)
                ordered_refs.append(r_clean)

        resolved_per_uri: Dict[str, Dict[str, Any]] = {}
        missing_refs: List[str] = []
        falsified_refs: Dict[str, Dict[str, Any]] = {}
        latent_ids: List[str] = []
        latent_gains: Dict[str, float] = {}
        neighborhoods: Dict[str, Dict[str, Any]] = {}
        received_ctx_map: Dict[str, Dict[str, Any]] = {}
        certainty_profiles: Dict[str, Dict[str, Any]] = {}

        for uri in ordered_refs:
            rec, is_falsified = self._resolve_single_ref_o1(
                uri,
                backend=backend,
                include_1hop_neighbors=include_1hop_neighbors,
                include_falsified=include_falsified,
            )
            if rec is None:
                missing_refs.append(uri)
                continue
            if is_falsified:
                falsified_refs[uri] = dict(rec)
                if not include_falsified:
                    continue
            resolved_per_uri[uri] = rec

            if is_envelope:
                lid = rec.get("kv_handle")
                if lid and not is_falsified:
                    lid_s = str(lid)
                    if lid_s not in latent_gains:
                        latent_ids.append(lid_s)
                    latent_gains[lid_s] = float(rec["attention_gain"])
                vhdr = self.vault.headers.get(uri)
                neighborhoods[uri] = {
                    "super_node_id": getattr(vhdr, "super_node_id", None) if vhdr is not None else None,
                    "sub_node_ids": list(getattr(vhdr, "sub_node_ids", ())) if vhdr is not None else [],
                    "co_node_ids": list(getattr(vhdr, "co_node_ids", ())) if vhdr is not None else [],
                    "connectors": list(rec.get("connectors") or []),
                }
                if rec.get("received_context"):
                    received_ctx_map[uri] = dict(rec["received_context"])
                certainty_profiles[uri] = {
                    "certainty_u": rec["certainty_u"],
                    "attention_gain": rec["attention_gain"],
                    "falsified": is_falsified,
                }

        if is_envelope:
            return {
                "resolved_refs": resolved_per_uri,
                "missing_refs": missing_refs,
                "falsified_refs": falsified_refs,
                "latent_ids": latent_ids,
                "latent_gains": latent_gains,
                "neighborhoods": neighborhoods,
                "received_context": received_ctx_map,
                "certainty_profiles": certainty_profiles,
                "gpu_encodes_used": 0,
            }

        return resolved_per_uri
