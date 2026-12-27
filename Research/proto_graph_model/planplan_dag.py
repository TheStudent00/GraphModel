"""PlanPlan Node-Tree Parser & Bottom-Up Dependency Scheduler for Proto-GraphModel v0.1.

Strictly upholds PlanPlan lexical purity (`super_node`, `node`, `sub_node`, `co_node` only)
and `in_file: true` leaf grammar (`PROTOCOL.md` §1).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

VALID_DESIGNATIONS: Tuple[str, ...] = ("super_node", "node", "sub_node", "co_node")
_DESIGNATION_ALIASES: Dict[str, str] = {
    "grouping": "super_node",
    "code (package)": "super_node",
    "code (module)": "super_node",
    "code (class)": "node",
    "code (function)": "node",
    "code (method)": "sub_node",
    "code (instance)": "sub_node",
    "co-node": "co_node",
}


class PlanPlanCycleError(ValueError):
    """Raised when a PlanPlan dependency graph contains a directed cycle."""


class PlanPlanValidationError(ValueError):
    """Raised when a PlanPlan DAG fails structural or lexical validation."""


def normalize_designation(raw: str) -> str:
    """Normalize a PlanPlan designation string into strict lexical terms."""
    val = str(raw or "node").strip().lower()
    if val in VALID_DESIGNATIONS:
        return val
    if val in _DESIGNATION_ALIASES:
        return _DESIGNATION_ALIASES[val]
    raise PlanPlanValidationError(
        f"Invalid PlanPlan designation {raw!r}; expected one of {VALID_DESIGNATIONS}"
    )


@dataclass
class PlanNodeSpec:
    """Specification of a single PlanPlan node in a multi-function synthesis DAG."""

    node_id: str
    name: str
    designation: str = "node"
    signature: str = ""
    docstring: str = ""
    dependencies: List[str] = field(default_factory=list)
    train_seeds: List[Dict[str, Any]] = field(default_factory=list)
    properties: List[Dict[str, Any]] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)
    in_file: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.node_id = str(self.node_id).strip()
        self.name = str(self.name).strip()
        if not self.node_id or not self.name:
            raise PlanPlanValidationError("PlanNodeSpec requires non-empty node_id and name")
        self.designation = normalize_designation(self.designation)
        self.dependencies = [str(d).strip() for d in self.dependencies if str(d).strip()]
        self.imports = [str(i).strip() for i in self.imports if str(i).strip()]
        self.in_file = bool(self.in_file)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "name": self.name,
            "designation": self.designation,
            "signature": self.signature,
            "docstring": self.docstring,
            "dependencies": list(self.dependencies),
            "train_seeds": list(self.train_seeds),
            "properties": list(self.properties),
            "imports": list(self.imports),
            "in_file": bool(self.in_file),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PlanNodeSpec":
        return cls(
            node_id=str(data["node_id"]),
            name=str(data.get("name") or data["node_id"]),
            designation=str(data.get("designation") or "node"),
            signature=str(data.get("signature") or ""),
            docstring=str(data.get("docstring") or ""),
            dependencies=list(data.get("dependencies") or []),
            train_seeds=list(data.get("train_seeds") or []),
            properties=list(data.get("properties") or []),
            imports=list(data.get("imports") or []),
            in_file=bool(data.get("in_file", False)),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class PlanPlanDAG:
    """Executable dependency DAG parsed from a PlanPlan tree or structured cluster spec."""

    dag_id: str
    title: str = ""
    nodes: Dict[str, PlanNodeSpec] = field(default_factory=dict)
    root_node_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_node(self, spec: PlanNodeSpec) -> None:
        self.nodes[spec.node_id] = spec
        if self.root_node_id is None and spec.designation == "super_node":
            self.root_node_id = spec.node_id

    def validate(self) -> None:
        """Validate all node designations, dependency references, and acyclicity."""
        if not self.nodes:
            raise PlanPlanValidationError(f"PlanPlanDAG {self.dag_id!r} contains no nodes")
        for nid, spec in self.nodes.items():
            if spec.designation not in VALID_DESIGNATIONS:
                raise PlanPlanValidationError(
                    f"Node {nid!r} has invalid designation {spec.designation!r}"
                )
            for dep in spec.dependencies:
                if dep == nid:
                    raise PlanPlanCycleError(f"Self-dependency cycle on node {nid!r}")
                if dep not in self.nodes:
                    raise PlanPlanValidationError(
                        f"Node {nid!r} depends on unknown node {dep!r}"
                    )
        if self.root_node_id is not None and self.root_node_id not in self.nodes:
            raise PlanPlanValidationError(
                f"root_node_id {self.root_node_id!r} not found in DAG {self.dag_id!r}"
            )
        # Validate acyclicity via toposort
        self.toposort_bottom_up()

    def toposort_bottom_up(self) -> List[List[str]]:
        """Return bottom-up execution waves (leaf `sub_node`s first, callers after deps).

        Raises `PlanPlanCycleError` if any directed dependency cycle exists.
        """
        in_degree: Dict[str, int] = {}
        dependents: Dict[str, List[str]] = {nid: [] for nid in self.nodes}
        for nid, spec in self.nodes.items():
            uniq_deps = sorted(set(spec.dependencies))
            for dep in uniq_deps:
                if dep not in self.nodes:
                    raise PlanPlanValidationError(
                        f"Node {nid!r} references missing dependency {dep!r}"
                    )
                dependents[dep].append(nid)
            in_degree[nid] = len(uniq_deps)

        waves: List[List[str]] = []
        ready = sorted(nid for nid, deg in in_degree.items() if deg == 0)
        visited = 0

        while ready:
            wave = list(ready)
            waves.append(wave)
            visited += len(wave)
            next_ready: List[str] = []
            for nid in wave:
                for caller in sorted(dependents[nid]):
                    in_degree[caller] -= 1
                    if in_degree[caller] == 0:
                        next_ready.append(caller)
            ready = sorted(next_ready)

        if visited != len(self.nodes):
            remaining = sorted(nid for nid, deg in in_degree.items() if deg > 0)
            raise PlanPlanCycleError(
                f"Dependency cycle detected in PlanPlanDAG {self.dag_id!r} involving: {remaining}"
            )
        return waves

    def flat_bottom_up_order(self) -> List[str]:
        return [nid for wave in self.toposort_bottom_up() for nid in wave]

    def edges(self) -> List[Tuple[str, str, str]]:
        """Return typed directed edges `(edge_type, src_id, dst_id)` for ActiveRCGCircuit."""
        out: List[Tuple[str, str, str]] = []
        for nid, spec in sorted(self.nodes.items()):
            for dep in sorted(set(spec.dependencies)):
                out.append(("calls", nid, dep))
                out.append(("sub_node_of", dep, nid))
        # Add peer co_node edges between nodes that share the exact same caller super_node
        callers_by_dep: Dict[str, List[str]] = {}
        for nid, spec in sorted(self.nodes.items()):
            for dep in sorted(set(spec.dependencies)):
                callers_by_dep.setdefault(nid, []).append(dep)
        for _caller, deps in sorted(callers_by_dep.items()):
            if len(deps) >= 2:
                for i in range(len(deps)):
                    for j in range(i + 1, len(deps)):
                        out.append(("co_node_of", deps[i], deps[j]))
                        out.append(("co_node_of", deps[j], deps[i]))
        return out

    def subgraph(self, root_id: str) -> "PlanPlanDAG":
        """Extract the closed dependency subgraph rooted at `root_id`."""
        if root_id not in self.nodes:
            raise PlanPlanValidationError(f"Unknown root_id {root_id!r}")
        keep: Set[str] = set()
        stack = [root_id]
        while stack:
            cur = stack.pop()
            if cur in keep:
                continue
            keep.add(cur)
            for dep in self.nodes[cur].dependencies:
                if dep not in keep:
                    stack.append(dep)
        sub = PlanPlanDAG(
            dag_id=f"{self.dag_id}::{root_id}",
            title=self.title,
            nodes={nid: self.nodes[nid] for nid in sorted(keep)},
            root_node_id=root_id,
            metadata=dict(self.metadata),
        )
        sub.validate()
        return sub

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dag_id": self.dag_id,
            "title": self.title,
            "root_node_id": self.root_node_id,
            "nodes": [self.nodes[nid].to_dict() for nid in sorted(self.nodes)],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PlanPlanDAG":
        dag = cls(
            dag_id=str(data.get("dag_id") or "planplan_dag"),
            title=str(data.get("title") or ""),
            root_node_id=data.get("root_node_id"),
            metadata=dict(data.get("metadata") or {}),
        )
        raw_nodes = data.get("nodes") or []
        if isinstance(raw_nodes, dict):
            for nid, nd in raw_nodes.items():
                nd_copy = dict(nd)
                nd_copy.setdefault("node_id", nid)
                dag.add_node(PlanNodeSpec.from_dict(nd_copy))
        else:
            for nd in raw_nodes:
                dag.add_node(PlanNodeSpec.from_dict(nd))
        if dag.root_node_id is None and dag.nodes:
            # Prefer an explicit super_node; otherwise pick the top wave if acyclic
            supers = [nid for nid, sp in dag.nodes.items() if sp.designation == "super_node"]
            if supers:
                dag.root_node_id = sorted(supers)[0]
            else:
                try:
                    waves = dag.toposort_bottom_up()
                    if waves and waves[-1]:
                        dag.root_node_id = waves[-1][0]
                except PlanPlanCycleError:
                    dag.root_node_id = sorted(dag.nodes)[0]
        return dag

    @classmethod
    def from_planplan_tree(cls, core_md_path: str | Path) -> "PlanPlanDAG":
        """Parse a real PlanPlan `CORE_*.md` hierarchy (including `in_file: true` leaf entries)."""
        root_path = Path(core_md_path).resolve()
        if not root_path.exists():
            raise FileNotFoundError(f"PlanPlan CORE file not found: {root_path}")

        dag_nodes: Dict[str, PlanNodeSpec] = {}
        root_id_holder: List[str] = []

        def _visit(md_path: Path, is_root: bool = False) -> str:
            text = md_path.read_text(encoding="utf-8")
            fm, body = _split_frontmatter(text)
            node_id = str(fm.get("id") or md_path.stem).strip()
            node_meta = fm.get("node") if isinstance(fm.get("node"), dict) else {}
            name = str(node_meta.get("name") or node_id.rsplit(".", 1)[-1]).strip()
            raw_desig = str(fm.get("designation") or ("super_node" if is_root else "node"))
            designation = "super_node" if is_root else normalize_designation(raw_desig)

            sections = _parse_markdown_sections(body)
            signature = _extract_inline_or_code(sections.get("signature", ""))
            docstring = sections.get("definition", "").strip() or sections.get("docstring", "").strip()
            imports = _extract_list_items(sections.get("imports", ""))
            train_seeds = _extract_json_block(sections.get("train_seeds", ""), default=[])
            properties = _extract_json_block(sections.get("properties", ""), default=[])
            explicit_deps = _extract_list_items(sections.get("dependencies", ""))

            deps: List[str] = list(explicit_deps)
            sub_nodes = fm.get("sub_nodes") or []
            if isinstance(sub_nodes, list):
                for entry in sub_nodes:
                    if not isinstance(entry, dict):
                        continue
                    sub_name = str(entry.get("name") or "").strip()
                    if not sub_name:
                        continue
                    if bool(entry.get("in_file", False)):
                        leaf_id = str(entry.get("id") or f"{node_id}.{sub_name}").strip()
                        leaf_sig = str(entry.get("signature") or "").strip()
                        leaf_doc = str(entry.get("summary") or entry.get("docstring") or "").strip()
                        leaf_deps = [str(d).strip() for d in (entry.get("dependencies") or []) if str(d).strip()]
                        leaf_seeds = list(entry.get("train_seeds") or [])
                        leaf_props = list(entry.get("properties") or [])
                        leaf_imports = [str(i).strip() for i in (entry.get("imports") or []) if str(i).strip()]
                        # Also pick up optional ## leaf:<sub_name> section in the same CORE file
                        leaf_sec = sections.get(f"leaf:{sub_name}", "") or sections.get(sub_name.lower(), "")
                        if leaf_sec and not leaf_sig:
                            sig_m = re.search(r"(?:signature|def)\s*:?\s*`?([^\n`]+)`?", leaf_sec)
                            if sig_m:
                                leaf_sig = sig_m.group(1).strip()
                        if leaf_sec and not leaf_doc:
                            leaf_doc = leaf_sec.strip()
                        dag_nodes[leaf_id] = PlanNodeSpec(
                            node_id=leaf_id,
                            name=sub_name,
                            designation="sub_node",
                            signature=leaf_sig,
                            docstring=leaf_doc,
                            dependencies=leaf_deps,
                            train_seeds=leaf_seeds,
                            properties=leaf_props,
                            imports=leaf_imports,
                            in_file=True,
                            metadata={"source_core": str(md_path)},
                        )
                        if leaf_id not in deps:
                            deps.append(leaf_id)
                    else:
                        rel_path = str(entry.get("path") or "").strip()
                        if rel_path:
                            sub_node_path = (md_path.parent / rel_path).resolve()
                            if sub_node_path.exists():
                                sub_id = _visit(sub_node_path, is_root=False)
                                if sub_id not in deps:
                                    deps.append(sub_id)

            dag_nodes[node_id] = PlanNodeSpec(
                node_id=node_id,
                name=name,
                designation=designation,
                signature=signature,
                docstring=docstring,
                dependencies=deps,
                train_seeds=train_seeds if isinstance(train_seeds, list) else [],
                properties=properties if isinstance(properties, list) else [],
                imports=imports,
                in_file=False,
                metadata={"source_core": str(md_path)},
            )
            if is_root:
                root_id_holder.append(node_id)
            return node_id

        root_id = _visit(root_path, is_root=True)
        dag = cls(
            dag_id=root_id,
            title=dag_nodes[root_id].name,
            nodes=dag_nodes,
            root_node_id=root_id,
            metadata={"source_core": str(root_path)},
        )
        dag.validate()
        return dag


# ---------------------------------------------------------------------------
# Lightweight YAML frontmatter & Markdown section parsers (zero extra deps)
# ---------------------------------------------------------------------------

def _split_frontmatter(text: str) -> Tuple[Dict[str, Any], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, text
    fm_text = "\n".join(lines[1:end_idx])
    body = "\n".join(lines[end_idx + 1 :])
    try:
        import yaml  # type: ignore

        parsed = yaml.safe_load(fm_text)
        return (parsed if isinstance(parsed, dict) else {}), body
    except Exception:
        return _parse_simple_yaml(fm_text), body


def _parse_scalar(val: str) -> Any:
    s = val.strip()
    if not s or s in ("null", "None", "~"):
        return None
    if s == "true":
        return True
    if s == "false":
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s.startswith("[") or s.startswith("{"):
        try:
            return json.loads(s)
        except Exception:
            return s
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def _parse_simple_yaml(text: str) -> Dict[str, Any]:
    """Minimal fallback parser for PlanPlan CORE_*.md YAML frontmatter when PyYAML is absent."""
    root: Dict[str, Any] = {}
    cur_key: Optional[str] = None
    cur_item: Optional[Dict[str, Any]] = None
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        stripped = raw.strip()
        if indent == 0 and ":" in stripped:
            k, v = stripped.split(":", 1)
            k = k.strip()
            v = v.strip()
            cur_key = k
            cur_item = None
            if v:
                root[k] = _parse_scalar(v)
            else:
                root[k] = [] if k == "sub_nodes" else {}
        elif indent > 0 and cur_key is not None:
            if stripped.startswith("- "):
                if not isinstance(root.get(cur_key), list):
                    root[cur_key] = []
                rest = stripped[2:].strip()
                if ":" in rest:
                    ek, ev = rest.split(":", 1)
                    cur_item = {ek.strip(): _parse_scalar(ev)}
                    root[cur_key].append(cur_item)
                else:
                    cur_item = None
                    root[cur_key].append(_parse_scalar(rest))
            elif ":" in stripped:
                ek, ev = stripped.split(":", 1)
                if cur_item is not None and isinstance(root.get(cur_key), list):
                    cur_item[ek.strip()] = _parse_scalar(ev)
                elif isinstance(root.get(cur_key), dict):
                    root[cur_key][ek.strip()] = _parse_scalar(ev)
    return root


def _parse_markdown_sections(body: str) -> Dict[str, str]:
    sections: Dict[str, List[str]] = {}
    current = "_preamble"
    sections[current] = []
    for line in body.splitlines():
        m = re.match(r"^##\s+(.+?)\s*$", line)
        if m:
            current = m.group(1).strip().lower()
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def _extract_inline_or_code(section_text: str) -> str:
    if not section_text:
        return ""
    m = re.search(r"```(?:python)?\s*\n(.*?)```", section_text, re.DOTALL)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"`([^`]+)`", section_text)
    if m2:
        return m2.group(1).strip()
    return section_text.splitlines()[0].strip()


def _extract_list_items(section_text: str) -> List[str]:
    if not section_text:
        return []
    out: List[str] = []
    for line in section_text.splitlines():
        s = line.strip()
        if s.startswith(("- ", "* ")):
            item = s[2:].strip().strip("`")
            if item:
                out.append(item)
    return out


def _extract_json_block(section_text: str, default: Any) -> Any:
    if not section_text:
        return default
    m = re.search(r"```(?:json)?\s*\n(.*?)```", section_text, re.DOTALL)
    raw = m.group(1).strip() if m else section_text.strip()
    try:
        return json.loads(raw)
    except Exception:
        return default
