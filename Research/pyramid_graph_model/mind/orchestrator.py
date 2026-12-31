"""Top-level M1..M5 Five-Module Pyramid Mind Star/Hub Orchestrator.

Implements `[0_5_4_5]` (`orchestrator`):
- `FiveModulePyramidMind`:
  - `run_five_module_pipeline` (compat alias `run`): star/hub orchestration routing
    every internal stage handoff (`M1 -> M2 -> M3A/M3B/M3C -> M4 -> M5`) through
    `MindLogisticsBus` + strict `RCGReferenceEnvelope` + `assert_reference_only_envelope`
    with outer doors strictly at `M1` input (`m1_entry`) and `M5` output (`m5_exit`)
  - `checkpoint_and_resume_stage`: atomic JSON + KV handle checkpointing/resumption
    (`stage_01_m1`, `stage_02_m2`, `stage_03a_m3a_pass1`, `stage_03b_m3a_pass2`,
    `stage_04_wave_*`, `stage_05_m5`) with `spec_sha256` isolation
  - `audit_stage_intermediate_artifacts`: raw-artifact & envelope-transcript auditor
    across `M1..M5`, active connectors, `received_context`, honest tiering, and
    zero-leak / zero-LLM invariants
- `grade_post_hoc_held_out`: strictly post-M5 isolated held-out grading bridge
  returning standard 6-column scoreboard metrics (`passed`, `total`, `pass_rate`,
  `full`, `part`, `zero`) and locked Markdown scoreboard table.

Strict PlanPlan lexical purity: uses ONLY `super_node`, `node`, `sub_node`, `co-node`.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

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

if (__package__ or "").startswith("Research."):
    from ..protocol import (  # noqa: E402
        MindLogisticsBus,
        RCGReferenceEnvelope,
        assert_reference_only_envelope,
        audit_envelope_transcript,
        build_reference_envelope,
        strip_eta_from_payload,
        strip_eta_from_text,
    )
else:
    try:
        from protocol import (  # type: ignore[no-redef] # noqa: E402
            MindLogisticsBus,
            RCGReferenceEnvelope,
            assert_reference_only_envelope,
            audit_envelope_transcript,
            build_reference_envelope,
            strip_eta_from_payload,
            strip_eta_from_text,
        )
    except ImportError:
        from ..protocol import (  # noqa: E402
            MindLogisticsBus,
            RCGReferenceEnvelope,
            assert_reference_only_envelope,
            audit_envelope_transcript,
            build_reference_envelope,
            strip_eta_from_payload,
            strip_eta_from_text,
        )

from .m3.m3a_architecture_planning import (  # noqa: E402
    OntologyNodeSpec,
    TwoPassExpansionStats,
    TwoPassOntologyResult,
    _atomic_write_json,
    _slugify,
    rehydrate_ontology_result,
    sanitize_planplan_text,
)
from .m3.m3b_code_building_and_repair import (  # noqa: E402
    MAX_ISOLATED_NODE_LINES,
    _extract_defined_names,
    _prune_redefined_dependencies,
)

def _import_localize_failing_symbols():
    for loader in (
        lambda: __import__(f"{__package__.rsplit('.', 1)[0]}.laboratory.blame_and_verdict", fromlist=["localize_failing_symbols"])
        if __package__ and "." in __package__
        else None,
        lambda: __import__("Research.pyramid_graph_model.laboratory.blame_and_verdict", fromlist=["localize_failing_symbols"]),
        lambda: __import__("laboratory.blame_and_verdict", fromlist=["localize_failing_symbols"]),
        lambda: __import__("Research.proto_graph_model.m4_lab_toolset", fromlist=["M4LabToolset", "localize_failing_symbols"]),
    ):
        try:
            mod = loader()
            if mod is not None:
                return getattr(mod, "M4LabToolset", None), mod.localize_failing_symbols
        except Exception:
            continue
    raise ImportError("No blame_and_verdict or m4_lab_toolset available")


try:  # noqa: E402
    M4LabToolset, localize_failing_symbols = _import_localize_failing_symbols()
except ImportError:
    M4LabToolset = None  # type: ignore[assignment,misc]

    def localize_failing_symbols(  # type: ignore[no-redef]
        code_str: str, failure_report: str, candidate_symbols: Sequence[str]
    ) -> List[str]:
        del code_str
        rep = str(failure_report or "")
        return [
            str(s)
            for s in candidate_symbols
            if str(s) and (f"in {s}" in rep or f"{s}(" in rep or re.search(rf"\b{re.escape(str(s))}\b", rep))
        ]


def _import_certainty_annotator():
    for loader in (
        lambda: __import__(f"{__package__.rsplit('.', 1)[0]}.rcg.certainty", fromlist=["infer_and_annotate_context_item"])
        if __package__ and "." in __package__
        else None,
        lambda: __import__("Research.pyramid_graph_model.rcg.certainty", fromlist=["infer_and_annotate_context_item"]),
        lambda: __import__("rcg.certainty", fromlist=["infer_and_annotate_context_item"]),
        lambda: __import__("Research.pyramid_graph_model.rcg_input_certainty", fromlist=["infer_and_annotate_context_item"]),
    ):
        try:
            mod = loader()
            if mod is not None:
                return mod.infer_and_annotate_context_item
        except Exception:
            continue
    raise ImportError("No certainty annotator available")


try:  # noqa: E402
    infer_and_annotate_context_item = _import_certainty_annotator()
except ImportError:
    from .m3.m3b_code_building_and_repair import (  # type: ignore[no-redef] # noqa: E402
        infer_and_annotate_context_item,
    )

def _import_assert_zero_task_leaks():
    for loader in (
        lambda: __import__(f"{__package__.rsplit('.', 1)[0]}.test_zero_task_leaks", fromlist=["assert_zero_task_leaks"])
        if __package__ and "." in __package__
        else None,
        lambda: __import__("Research.pyramid_graph_model.test_zero_task_leaks", fromlist=["assert_zero_task_leaks"]),
        lambda: __import__("test_zero_task_leaks", fromlist=["assert_zero_task_leaks"]),
    ):
        try:
            mod = loader()
            if mod is not None:
                return mod.assert_zero_task_leaks
        except Exception:
            continue
    raise ImportError("No test_zero_task_leaks available")


try:  # noqa: E402
    assert_zero_task_leaks = _import_assert_zero_task_leaks()
except ImportError:
    _FALLBACK_TASK_LEAK_PATTERNS: Tuple[str, ...] = (
        "mini_" + "query_dsl",
        "Query" + "SyntaxError",
        "Query" + "EvalError",
        "tokenize_" + "query",
        "evaluate_" + "query",
        "handle_" + "comparison",
        "field_value_" + "resolver",
        "recursive_expression_" + "evaluator",
    )

    def assert_zero_task_leaks(engine_dir: Optional[Path] = None) -> None:  # type: ignore[no-redef]
        scan_root = Path(engine_dir) if engine_dir is not None else _THIS_DIR
        if not scan_root.is_dir():
            return
        violations: List[str] = []
        for path in sorted(scan_root.rglob("*.py")):
            if path.name.startswith("test_"):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), 1):
                for pat in _FALLBACK_TASK_LEAK_PATTERNS:
                    if pat in line:
                        violations.append(f"{path.name}:{lineno}: {pat}")
        if violations:
            raise RuntimeError("Detected task leak(s):\n" + "\n".join(violations[:25]))

from .m4_laboratory_verification import (  # noqa: E402
    M4LaboratoryVerificationModule,
    NodeVerificationOutcome,
    _check_composer_ast_delegation,
    select_repair_target_respecting_shield,
)
from .m5_final_delivery import (  # noqa: E402
    M5DeliveryPackage,
    M5DeliveryReport,
    M5FinalDeliveryModule,
    audit_delivery_boundaries,
    compile_rcg1_planplan_tree,
)


@dataclass
class FiveModuleMindResult:
    """End-to-end execution result of `FiveModulePyramidMind.run_five_module_pipeline`."""

    m1_result: Dict[str, Any]
    m2_dispatch: Dict[str, Any]
    ontology_result: Any
    node_outcomes: Dict[str, NodeVerificationOutcome]
    assembled_code: str
    root_verified: bool
    monolithic_debug_calls: int
    m5_package: Optional[M5DeliveryPackage]
    m2_output_dispatch: Dict[str, Any] = field(default_factory=dict)
    mindseye_telemetry: Dict[str, Any] = field(default_factory=dict)
    logistics_bus: Optional[MindLogisticsBus] = None
    messages_count: int = 0
    m5_delivered: bool = False
    delivery_mode: str = ""
    m5_delivery_status: str = ""
    m5_report_json_path: Optional[str] = None
    m5_report_md_path: Optional[str] = None
    m5_boundary_audit: Dict[str, Any] = field(default_factory=dict)
    general_lab_summary: Dict[str, Any] = field(default_factory=dict)
    conflict_reports: List[Dict[str, Any]] = field(default_factory=list)
    stage_audit: Dict[str, Any] = field(default_factory=dict)
    envelope_refs: List[str] = field(default_factory=list)


class _HubBridgeAdapter:
    """Thin adapter ensuring legacy `TwoRCGBridge` supports Pillar 1 `has_rcg_ref`/`dereference_rcg_refs`."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        if not hasattr(inner, "_rcg_ref_store") or not isinstance(getattr(inner, "_rcg_ref_store"), dict):
            try:
                setattr(inner, "_rcg_ref_store", {})
            except Exception:
                pass
        self._fallback_store: Dict[str, Dict[str, Any]] = (
            getattr(inner, "_rcg_ref_store", None) if isinstance(getattr(inner, "_rcg_ref_store", None), dict) else {}
        )

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)

    def register_node(self, uri: str, record: Dict[str, Any]) -> None:
        if hasattr(self._inner, "register_node") and callable(self._inner.register_node):
            self._inner.register_node(uri, record)
            return
        self._fallback_store[uri] = dict(record)
        circuit = getattr(self._inner, "circuit", None)
        if circuit is not None and hasattr(circuit, "register_node") and callable(circuit.register_node):
            cert = float(record.get("certainty_u", 0.65))
            status = str(record.get("status", "pending") or "pending")
            if status not in ("pending", "solved", "falsified"):
                status = "pending"
            desig = str(record.get("circuit_designation", "co_node") or "co_node")
            if desig not in ("super_node", "node", "sub_node", "co_node"):
                desig = "co_node"
            circuit.register_node(uri, designation=desig, certainty=cert, status=status, metadata=dict(record))

    def register_ops_node(self, uri: str, record: Dict[str, Any]) -> None:
        if hasattr(self._inner, "register_ops_node") and callable(self._inner.register_ops_node):
            self._inner.register_ops_node(uri, record)
            return
        self.register_node(uri, {"kind": "ops", **record})

    def has_rcg_ref(self, uri: str) -> bool:
        if hasattr(self._inner, "has_rcg_ref") and callable(self._inner.has_rcg_ref):
            return bool(self._inner.has_rcg_ref(uri))
        if uri in self._fallback_store:
            return True
        vault = getattr(self._inner, "vault", None)
        if vault is not None and uri in (getattr(vault, "headers", None) or {}):
            return True
        circuit = getattr(self._inner, "circuit", None)
        if circuit is not None and uri in (getattr(circuit, "headers", None) or {}):
            return True
        return False

    def dereference_rcg_refs(self, uris: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        if hasattr(self._inner, "dereference_rcg_refs") and callable(self._inner.dereference_rcg_refs):
            return dict(self._inner.dereference_rcg_refs(uris))
        out: Dict[str, Dict[str, Any]] = {}
        vault = getattr(self._inner, "vault", None)
        circuit = getattr(self._inner, "circuit", None)
        for uri in uris:
            if uri in self._fallback_store:
                out[uri] = dict(self._fallback_store[uri])
                continue
            if circuit is not None and uri in (getattr(circuit, "headers", None) or {}):
                hdr = circuit.headers[uri]
                out[uri] = {
                    "node_id": uri,
                    "certainty_u": float(getattr(hdr, "certainty", 0.65)),
                    "status": str(getattr(hdr, "status", "pending")),
                    **dict(getattr(hdr, "metadata", None) or {}),
                }
                continue
            if vault is not None and uri in (getattr(vault, "headers", None) or {}):
                vhdr = vault.headers[uri]
                out[uri] = {
                    "node_id": uri,
                    "certainty_u": float(getattr(vhdr, "certainty_u", 0.65)),
                    "anchor_summary": str(getattr(vhdr, "anchor_summary", "")),
                }
        return out


def _as_hub_bridge(bridge: Any) -> Any:
    if hasattr(bridge, "has_rcg_ref") and hasattr(bridge, "dereference_rcg_refs") and hasattr(bridge, "register_node"):
        return bridge
    return _HubBridgeAdapter(bridge)


def _slugify_uri(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(raw or "").strip()).strip("_.")
    return cleaned or "node"


def _code_sha(code: str) -> str:
    norm = "\n".join(ln.rstrip() for ln in str(code or "").strip().splitlines())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _latent_id_of(handle: Any) -> str:
    if isinstance(handle, dict):
        return str(handle.get("latent_id") or handle.get("id") or "")
    return str(getattr(handle, "latent_id", None) or getattr(handle, "id", None) or "")


def _extract_ast_signature_stubs(code_str: str) -> Dict[str, str]:
    stubs: Dict[str, str] = {}
    try:
        tree = ast.parse(code_str)
    except SyntaxError:
        return stubs
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            ret = f" -> {ast.unparse(stmt.returns)}" if stmt.returns is not None else ""
            stubs[stmt.name] = f"def {stmt.name}({ast.unparse(stmt.args)}){ret}:"
        elif isinstance(stmt, ast.AsyncFunctionDef):
            ret = f" -> {ast.unparse(stmt.returns)}" if stmt.returns is not None else ""
            stubs[stmt.name] = f"async def {stmt.name}({ast.unparse(stmt.args)}){ret}:"
        elif isinstance(stmt, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in stmt.bases)
            stubs[stmt.name] = f"class {stmt.name}({bases}): pass" if bases else f"class {stmt.name}: pass"
    return stubs


def _assemble_bottom_up_code(
    wave_order_ids: Sequence[str],
    code_by_id: Dict[str, str],
    nodes_by_id: Optional[Dict[str, Any]] = None,
) -> str:
    """Combine verified bottom-up node implementations with OOP class-method folding and AST dedup."""
    if nodes_by_id is None:
        seen_defs: Set[str] = set()
        kept_blocks: List[str] = []
        for nid in wave_order_ids:
            blk = (code_by_id.get(nid) or "").strip()
            if not blk:
                continue
            if seen_defs:
                blk = _prune_redefined_dependencies(blk, "", seen_defs).strip()
            if not blk:
                continue
            try:
                tree = ast.parse(blk)
                blk_defs = {
                    n.name
                    for n in tree.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                }
            except SyntaxError:
                blk_defs = set()
            if blk_defs and blk_defs.issubset(seen_defs):
                continue
            seen_defs.update(blk_defs)
            kept_blocks.append(blk)
        if not kept_blocks:
            return ""
        joined = "\n\n".join(kept_blocks).strip()
        future_lines: List[str] = []
        body_lines: List[str] = []
        for ln in joined.splitlines():
            st = ln.strip()
            if st.startswith("from __future__ import "):
                if st not in future_lines:
                    future_lines.append(st)
            else:
                body_lines.append(ln)
        return "\n".join(future_lines + body_lines).strip() + "\n"

    def _split_imports_and_body(blk_src: str) -> Tuple[List[str], List[str], str]:
        futs: List[str] = []
        imps: List[str] = []
        try:
            tree = ast.parse(blk_src)
        except SyntaxError:
            rem: List[str] = []
            for ln in blk_src.splitlines():
                st = ln.strip()
                if st.startswith("from __future__ import "):
                    futs.append(st)
                else:
                    rem.append(ln)
            return futs, imps, "\n".join(rem).strip()
        lines = blk_src.splitlines()
        drop_ranges: List[Tuple[int, int]] = []
        for stmt in tree.body:
            if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
                s_ln = int(stmt.lineno)
                e_ln = int(getattr(stmt, "end_lineno", stmt.lineno))
                futs.append("\n".join(lines[s_ln - 1 : e_ln]).strip())
                drop_ranges.append((s_ln, e_ln))
            elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                s_ln = int(stmt.lineno)
                e_ln = int(getattr(stmt, "end_lineno", stmt.lineno))
                imps.append("\n".join(lines[s_ln - 1 : e_ln]).strip())
                drop_ranges.append((s_ln, e_ln))
        kept = [
            ln
            for idx, ln in enumerate(lines, start=1)
            if not any(s <= idx <= e for s, e in drop_ranges)
        ]
        return futs, imps, "\n".join(kept).strip()

    def _ensure_method_block(body_src: str, method_name: str, owner_cls: str) -> Optional[str]:
        if not body_src.strip():
            return None
        try:
            tree = ast.parse(body_src)
        except SyntaxError:
            return textwrap.dedent(body_src).strip()
        lines = body_src.splitlines()
        target_fn: Optional[ast.FunctionDef | ast.AsyncFunctionDef] = None
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if stmt.name == method_name:
                    target_fn = stmt
                    break
                if target_fn is None:
                    target_fn = stmt
        if target_fn is None:
            for stmt in tree.body:
                if isinstance(stmt, ast.ClassDef) and stmt.name == owner_cls:
                    for c_stmt in stmt.body:
                        if isinstance(c_stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            if c_stmt.name == method_name:
                                target_fn = c_stmt
                                break
                            if target_fn is None:
                                target_fn = c_stmt
                    if target_fn is not None:
                        break
        if target_fn is None:
            return None
        s_ln = int(target_fn.lineno)
        decs = getattr(target_fn, "decorator_list", None) or []
        if decs:
            s_ln = min(s_ln, *(int(d.lineno) for d in decs))
        e_ln = int(getattr(target_fn, "end_lineno", target_fn.lineno))
        dedented = textwrap.dedent("\n".join(lines[s_ln - 1 : e_ln])).strip()
        try:
            m_tree = ast.parse(dedented)
            m_fn = m_tree.body[0]
            if isinstance(m_fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                pos_args = m_fn.args.posonlyargs
                reg_args = m_fn.args.args
                has_self = (bool(pos_args) and pos_args[0].arg == "self") or (
                    not pos_args and bool(reg_args) and reg_args[0].arg == "self"
                )
                if m_fn.name != method_name or not has_self:
                    m_fn.name = method_name
                    if not has_self:
                        self_arg = ast.arg(arg="self", annotation=None)
                        if pos_args:
                            pos_args.insert(0, self_arg)
                        else:
                            reg_args.insert(0, self_arg)
                    m_lines = dedented.splitlines()
                    hdr_mod = ast.Module(
                        body=[
                            type(m_fn)(
                                name=m_fn.name,
                                args=m_fn.args,
                                body=[ast.Pass()],
                                decorator_list=[],
                                returns=m_fn.returns,
                            )
                        ],
                        type_ignores=[],
                    )
                    ast.fix_missing_locations(hdr_mod)
                    new_hdr = ast.unparse(hdr_mod).splitlines()[0]
                    fn_def_rel = int(m_fn.lineno) - 1
                    body_rel = (int(m_fn.body[0].lineno) - 1) if m_fn.body else (fn_def_rel + 1)
                    dedented = "\n".join(m_lines[:fn_def_rel] + [new_hdr] + m_lines[body_rel:]).strip()
        except SyntaxError:
            pass
        return dedented

    future_lines_oop: List[str] = []
    import_lines: List[str] = []
    exc_dc_items: List[str] = []
    class_order: List[str] = []
    methods_by_class: Dict[str, List[Tuple[str, Any, str]]] = {}
    other_items: List[str] = []

    for nid in wave_order_ids:
        raw_blk = (code_by_id.get(nid) or "").strip()
        if not raw_blk:
            continue
        futs, imps, body_src = _split_imports_and_body(raw_blk)
        for ft in futs:
            if ft and ft not in future_lines_oop:
                future_lines_oop.append(ft)
        for im in imps:
            if im and im not in import_lines:
                import_lines.append(im)
        if not body_src:
            continue
        spec = nodes_by_id.get(nid)
        meta = (getattr(spec, "metadata", None) or {}) if spec is not None else {}
        if not isinstance(meta, dict):
            meta = {}
        kind_l = str(getattr(spec, "kind", "") or "").strip().lower()
        oop_role = str(meta.get("oop_role") or "").strip()
        owner_cls = str(meta.get("oop_owner_class") or "").strip()
        if oop_role == "method" and owner_cls:
            if owner_cls not in methods_by_class:
                class_order.append(owner_cls)
                methods_by_class[owner_cls] = []
            methods_by_class[owner_cls].append((nid, spec, body_src))
        elif oop_role == "component_class":
            cls_name = str(getattr(spec, "name", "") or "").strip()
            if cls_name and cls_name not in methods_by_class:
                class_order.append(cls_name)
                methods_by_class[cls_name] = []
        elif kind_l in ("exception", "dataclass", "class") or oop_role in ("shared_dataclass", "shared_class"):
            exc_dc_items.append(body_src)
        else:
            other_items.append(body_src)

    seen_top_defs: Set[str] = set()
    emitted_sections: List[str] = []

    def _emit_deduped_top_blocks(blocks: Sequence[str]) -> None:
        for blk in blocks:
            cand = _prune_redefined_dependencies(blk, "", seen_top_defs).strip() if seen_top_defs else blk
            if not cand:
                continue
            try:
                tree = ast.parse(cand)
                blk_defs = {
                    n.name
                    for n in tree.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                }
            except SyntaxError:
                blk_defs = set()
            if blk_defs and blk_defs.issubset(seen_top_defs):
                continue
            seen_top_defs.update(blk_defs)
            emitted_sections.append(cand)

    _emit_deduped_top_blocks(exc_dc_items)

    for cls_name in class_order:
        if cls_name in seen_top_defs:
            continue
        seen_top_defs.add(cls_name)
        seen_methods_in_cls: Set[str] = set()
        indented_methods: List[str] = []
        for nid, spec, body_src in methods_by_class[cls_name]:
            meta = (getattr(spec, "metadata", None) or {}) if spec is not None else {}
            m_name = str(meta.get("oop_method_name") or getattr(spec, "name", "") or nid).strip()
            if m_name in seen_methods_in_cls:
                continue
            method_src = _ensure_method_block(body_src, m_name, cls_name)
            if not method_src:
                continue
            seen_methods_in_cls.add(m_name)
            indented_methods.append(textwrap.indent(method_src, "    "))
        if indented_methods:
            emitted_sections.append(f"class {cls_name}:\n" + "\n\n".join(indented_methods))
        else:
            emitted_sections.append(f"class {cls_name}:\n    pass")

    _emit_deduped_top_blocks(other_items)

    header_parts: List[str] = []
    if future_lines_oop:
        header_parts.append("\n".join(future_lines_oop))
    if import_lines:
        header_parts.append("\n".join(import_lines))
    all_parts = header_parts + emitted_sections
    if not all_parts:
        return ""
    assembled = "\n\n".join(p.strip() for p in all_parts if p.strip()).strip() + "\n"
    try:
        ast.parse(assembled)
        return assembled
    except SyntaxError:
        return _assemble_bottom_up_code(wave_order_ids, code_by_id, nodes_by_id=None)


def _defined_top_level(code_str: str) -> Set[str]:
    try:
        tree = ast.parse(code_str or "")
    except SyntaxError:
        return set()
    return {
        n.name
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }


def _parse_check_progress(ok: bool, report: str) -> Tuple[int, int, int]:
    rep = str(report or "")
    m = re.search(r"(\d+)\s*/\s*(\d+)\s*PASS", rep)
    pass_count = int(m.group(1)) if m else (1 if ok else 0)
    penalty = 0
    if any(err in rep for err in ("SyntaxError", "NameError", "TypeError", "IndentationError")):
        penalty += 1
    if "ConcreteLabAssertionFailure" in rep:
        penalty += 3
    return (1 if ok else 0, pass_count, -penalty)


# ---------------------------------------------------------------------------
# Lazy Subsystem Factories
# ---------------------------------------------------------------------------


def _default_m1() -> Any:
    try:
        from .m1_input_analysis import M1InputAnalysisModule

        return M1InputAnalysisModule(section_size=360, local_depth=1, recurrent_steps=2)
    except ImportError:
        from Research.pyramid_graph_model.lossless_trinity_pyramid import M1InputAnalysisModule

        return M1InputAnalysisModule(section_size=360, local_depth=1, recurrent_steps=2)


def _default_m2() -> Any:
    try:
        from .m2 import M2OperationsCoordinatingModule

        return M2OperationsCoordinatingModule(liaison_local_depth=0)
    except ImportError:
        from Research.pyramid_graph_model.lossless_trinity_pyramid import M2OperationsCoordinatingModule

        return M2OperationsCoordinatingModule(liaison_local_depth=0)


def _default_m3a(backend: Any, bridge: Any) -> Any:
    circuit = getattr(bridge, "circuit", None)
    try:
        from .m3 import M3ATwoPassOntologyPyramid

        return M3ATwoPassOntologyPyramid(backend, rcg_circuit=circuit, rcg_bridge=bridge, recurrent_steps=2)
    except ImportError:
        from Research.pyramid_graph_model.m3a_two_pass_ontology_pyramid import M3ATwoPassOntologyPyramid

        return M3ATwoPassOntologyPyramid(backend, rcg_circuit=circuit, rcg_bridge=bridge, recurrent_steps=2)


def _default_m3b() -> Any:
    try:
        from .m3 import M3BTodoDepthPyramid

        return M3BTodoDepthPyramid(recurrent_steps=2)
    except ImportError:
        from Research.pyramid_graph_model.m3b_todo_depth_pyramid import M3BTodoDepthPyramid

        return M3BTodoDepthPyramid(recurrent_steps=2)


def _default_m3c() -> Any:
    try:
        from .m3 import M3CTestAuthorPyramid

        return M3CTestAuthorPyramid(recurrent_steps=2)
    except ImportError:
        from Research.pyramid_graph_model.m3c_test_author_pyramid import M3CTestAuthorPyramid

        return M3CTestAuthorPyramid(recurrent_steps=2)


# ---------------------------------------------------------------------------
# FiveModulePyramidMind
# ---------------------------------------------------------------------------


class FiveModulePyramidMind:
    """Unified 5-Module Cognitive Architecture (`M1 -> M2 -> M3A -> [M3B/M3C/M4] -> M5`)."""

    def __init__(
        self,
        *,
        backend: Any,
        bridge: Any,
        m1: Optional[Any] = None,
        m2: Optional[Any] = None,
        m3a: Optional[Any] = None,
        m3b: Optional[Any] = None,
        m3c: Optional[Any] = None,
        m4_lab: Optional[Any] = None,
        verifier: Optional[Any] = None,
        m4: Optional[Any] = None,
        m5: Optional[Any] = None,
        circuit: Optional[Any] = None,
        bus: Optional[MindLogisticsBus] = None,
    ) -> None:
        self.backend = backend
        self.raw_bridge = bridge
        self.bridge = _as_hub_bridge(bridge)
        self.circuit = circuit if circuit is not None else getattr(self.bridge, "circuit", None)
        self.m1 = m1 if m1 is not None else _default_m1()
        self.m2 = m2 if m2 is not None else _default_m2()
        self.m3a = m3a if m3a is not None else _default_m3a(backend, self.bridge)
        self.m3b = m3b if m3b is not None else _default_m3b()
        self.m3c = m3c if m3c is not None else _default_m3c()
        self.m4_lab = (
            m4_lab
            if m4_lab is not None
            else (M4LabToolset(circuit=self.circuit) if M4LabToolset is not None else None)
        )
        resolved_m4 = m4 if m4 is not None else verifier
        self.verifier = resolved_m4 if resolved_m4 is not None else M4LaboratoryVerificationModule()
        self.m4 = self.verifier
        self.m5 = m5 if m5 is not None else M5FinalDeliveryModule(
            archive_root=getattr(self.bridge, "archive_root", None)
        )
        self.bus = bus
        self.logistics_bus: Optional[MindLogisticsBus] = bus
        self._proposals: List[Dict[str, Any]] = []

    def _route_envelope(
        self,
        bus: MindLogisticsBus,
        *,
        sender_module: str,
        receiver_module: str,
        target_ref: str,
        ref_ids: Sequence[str] = (),
        relation: str,
        intent: str,
        control_ref: Optional[str] = None,
        liaison: Optional[str] = None,
        sender_ref: Optional[str] = None,
        receiver_ref: Optional[str] = None,
        urgency_llm: float = 0.85,
        force_direct: bool = False,
    ) -> RCGReferenceEnvelope:
        env = build_reference_envelope(
            sender_module=sender_module,
            receiver_module=receiver_module,
            target_ref=target_ref,
            ref_ids=tuple(ref_ids),
            relation=relation,
            intent=intent,
            control_ref=control_ref,
            liaison=liaison,
            sender_ref=sender_ref,
            receiver_ref=receiver_ref,
            bridge=self.bridge,
            verify_registered=True,
            scrub_eta_control_for_m3=(receiver_module == "code_builder"),
        )
        return bus.route_logistics_envelope(
            env,
            bridge=self.bridge,
            urgency_llm=urgency_llm,
            force_direct=force_direct,
        )

    def _adjudicate_and_apply_proposals(self, updates: Sequence[Dict[str, Any]]) -> None:
        for upd in updates or ():
            nid = str(upd.get("node_id") or "").strip()
            proposer = str(upd.get("source_module") or "laboratory")
            prop_rec = {
                "node_id": nid,
                "source_module": proposer,
                "target_aor": str(upd.get("target_aor") or "rcg_global"),
                "status": "approved" if proposer in ("laboratory", "mindseye") else "rejected",
                "payload": dict(upd),
            }
            self._proposals.append(prop_rec)
            if prop_rec["status"] != "approved":
                continue
            if not nid:
                continue
            apply_fn = getattr(self.m3a, "apply_verdict_proposal", None)
            has_node_fn = getattr(self.m3a, "get_node", None)
            if callable(apply_fn) and (not callable(has_node_fn) or has_node_fn(nid) is not None):
                verified_flag = bool(upd.get("verified", False))
                apply_fn(
                    {
                        "node_id": nid,
                        "status": "solved" if verified_flag else "falsified",
                        "certainty": float(upd.get("certainty_u", 0.5)),
                        "verified_rung0": verified_flag and not bool(upd.get("structural_only", False)),
                        "callable_profiles": list(upd.get("callable_profiles") or ()),
                        "negative_constraints": list(upd.get("negative_constraints") or ()),
                        "diagnoses": list(upd.get("diagnoses") or ()),
                        "failure_witnesses": list(upd.get("failure_witnesses") or ()),
                        "solver_proven_solution": bool(upd.get("solver_proven", False)),
                        "winning_solver": str(upd.get("winning_solver") or ""),
                        "pool_passed": int(upd.get("pool_passed", 0)),
                        "pool_total": int(upd.get("pool_total", 0)),
                        "approved_by": "mindseye",
                    }
                )

    def checkpoint_and_resume_stage(
        self,
        *,
        stages_dir: Path | str,
        stage_name: str,
        spec_sha256: str,
        mode: str = "save",
        payload: Optional[Dict[str, Any]] = None,
        latent_ids: Sequence[str] = (),
    ) -> Optional[Dict[str, Any]]:
        """Persist or resume atomic stage JSON + RCG 2 KV snapshot manifests."""
        allowed_prefixes = (
            "stage_01_m1",
            "stage_02_m2",
            "stage_03a_m3a_pass1",
            "stage_03b_m3a_pass2",
            "stage_04_wave_",
            "stage_05_m5",
        )
        if not any(stage_name == p or stage_name.startswith(p) for p in allowed_prefixes):
            raise ValueError(f"Unsupported checkpoint stage_name={stage_name!r}")
        if mode not in ("save", "resume"):
            raise ValueError(f"Unsupported checkpoint mode={mode!r}; expected 'save' or 'resume'")

        s_dir = Path(stages_dir)
        os.makedirs(s_dir, exist_ok=True)
        ckpt_path = s_dir / f"{stage_name}.json"
        kv_path = s_dir / f"{stage_name}_kv.json"

        if mode == "save":
            data = dict(payload or {})
            data["spec_sha256"] = str(spec_sha256)
            _atomic_write_json(ckpt_path, data)
            lids = [str(lid) for lid in latent_ids if str(lid).strip()]
            if lids and hasattr(self.backend, "export_handles_snapshot") and callable(
                self.backend.export_handles_snapshot
            ):
                try:
                    snap = self.backend.export_handles_snapshot(lids)
                    _atomic_write_json(kv_path, snap)
                except Exception:
                    pass
            vault = getattr(self.bridge, "vault", None)
            if vault is not None and hasattr(vault, "persist") and callable(vault.persist):
                try:
                    vault.persist()
                except Exception:
                    pass
            return data

        if not ckpt_path.is_file():
            return None
        try:
            saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(saved, dict) or str(saved.get("spec_sha256", "")) != str(spec_sha256):
            return None

        saved_sigs = {
            str(k): [float(v) for v in vs]
            for k, vs in (saved.get("handle_sigs") or {}).items()
            if isinstance(vs, list)
        }
        primary_lids: List[str] = []
        if saved.get("apex_latent_id"):
            primary_lids.append(str(saved["apex_latent_id"]))
        for lid in saved.get("section_latent_ids") or ():
            if lid:
                primary_lids.append(str(lid))
        for lid in saved.get("leaf_latent_ids") or ():
            if lid:
                primary_lids.append(str(lid))

        def _is_live(lid: str) -> bool:
            if not lid:
                return False
            local_h = getattr(self.backend, "local_handles", None)
            store = getattr(self.backend, "latent_store", None)
            if (isinstance(local_h, dict) and lid in local_h) or (isinstance(store, dict) and lid in store):
                return True
            if hasattr(self.backend, "inspect") and callable(self.backend.inspect):
                try:
                    info = self.backend.inspect(lid, max_tokens=16)
                    return isinstance(info, dict) and info.get("latent_id") == lid
                except Exception:
                    return False
            return False

        if primary_lids and not _is_live(primary_lids[0]) and kv_path.is_file():
            if hasattr(self.backend, "import_handles_snapshot") and callable(
                self.backend.import_handles_snapshot
            ):
                try:
                    self.backend.import_handles_snapshot(json.loads(kv_path.read_text(encoding="utf-8")))
                except Exception:
                    pass

        local_h = getattr(self.backend, "local_handles", None)
        if isinstance(local_h, dict):
            for lid in primary_lids:
                if lid and lid not in local_h:
                    sig = saved_sigs.get(lid) or [0.0] * 64
                    local_h[lid] = SimpleNamespace(
                        latent_id=lid,
                        shape=(1, 1),
                        sig64=list(sig),
                        top_tokens=[],
                        elapsed_ms=0.0,
                        role="stage_ckpt_stub",
                        source_text="",
                    )
        return saved

    def audit_stage_intermediate_artifacts(
        self,
        run_dir: Path | str,
        *,
        bridge: Optional[Any] = None,
        stage: str = "all",
    ) -> Dict[str, Any]:
        """Audit raw stage artifacts, active connectors, received_context, and envelope transcripts."""
        r_dir = Path(run_dir)
        eff_bridge = _as_hub_bridge(bridge) if bridge is not None else self.bridge
        valid_stages = {"all", "m1", "m2", "m3a", "m3b", "m3c", "m4", "m5"}
        if stage not in valid_stages:
            raise ValueError(f"Unsupported stage filter={stage!r}")

        violations: List[str] = []
        per_stage: Dict[str, Dict[str, Any]] = {}

        # 1. Envelope transcript audit (mandatory across all stages)
        msg_json = r_dir / "stage_messages.json"
        msg_md = r_dir / "stage_messages_transcript.md"
        if msg_json.is_file():
            env_audit = audit_envelope_transcript(
                msg_json,
                md_path=msg_md if msg_md.is_file() else None,
                bridge=eff_bridge,
                strict=False,
            )
            if not env_audit.get("passed", False):
                for v in env_audit.get("violations") or ():
                    violations.append(f"envelope: {v.get('message', v) if isinstance(v, dict) else v}")
        else:
            env_audit = {
                "passed": False,
                "total_envelopes": 0,
                "violation_count": 1,
                "violations": [{"violation_code": "TRANSCRIPT_LEAK", "message": "Missing stage_messages.json"}],
                "eta_leak_count": 0,
                "held_out_leak_count": 0,
                "outer_door_events": 0,
            }
            violations.append("Missing stage_messages.json in run_dir")

        def _want(s: str) -> bool:
            return stage in ("all", s)

        # 2. M1 check
        if _want("m1"):
            m1_path = r_dir / "stage_01_m1_overview.json"
            m1_ok = True
            m1_notes: List[str] = []
            if m1_path.is_file():
                m1_doc = json.loads(m1_path.read_text(encoding="utf-8"))
                glossary_scan = dict(m1_doc.get("scan") or {})
                for gm in glossary_scan.get("glossary_matches") or ():
                    term = str(gm.get("term") or "").strip().lower()
                    if term in ("run_id", "checkpoint", "timeout", "seed"):
                        m1_ok = False
                        msg = f"M1 glossary pollution: {term!r}"
                        m1_notes.append(msg)
                        violations.append(msg)
            else:
                m1_ok = False
                m1_notes.append("Missing stage_01_m1_overview.json")
                violations.append("M1: missing stage_01_m1_overview.json")
            per_stage["m1"] = {"passed": m1_ok, "notes": m1_notes}

        # 3. M2 check
        if _want("m2"):
            m2_ok = True
            m2_notes: List[str] = []
            circuit = getattr(eff_bridge, "circuit", None)
            if circuit is not None:
                edges = getattr(circuit, "edges", None) or getattr(circuit, "adj", None)
                if edges is not None and len(edges) == 0:
                    m2_notes.append("No ActiveRCGCircuit edges recorded")
            per_stage["m2"] = {"passed": m2_ok, "notes": m2_notes}

        # 4. M3A check
        if _want("m3a"):
            p_path = r_dir / "stage_03_m3a_plan.json"
            m3a_ok = True
            m3a_notes: List[str] = []
            if p_path.is_file():
                p_doc = json.loads(p_path.read_text(encoding="utf-8"))
                total_n = int(p_doc.get("total_nodes_count", 0) or 0)
                non_blank = int(p_doc.get("non_blank_contracts_count", 0) or 0)
                if total_n > 0 and non_blank == 0:
                    m3a_ok = False
                    msg = "M3A blank contract signatures in stage_03_m3a_plan.json"
                    m3a_notes.append(msg)
                    violations.append(msg)
            per_stage["m3a"] = {"passed": m3a_ok, "notes": m3a_notes}

        # 5. M3B / M4 wave files check
        wave_files = sorted(r_dir.glob("stage_04_wave_*.json"))
        if not wave_files and (r_dir / "stages").is_dir():
            wave_files = sorted((r_dir / "stages").glob("stage_04_wave_*.json"))

        if _want("m3b"):
            m3b_ok = True
            m3b_notes: List[str] = []
            for wf in wave_files:
                wdoc = json.loads(wf.read_text(encoding="utf-8"))
                code_txt = str(wdoc.get("code") or "")
                od = dict(wdoc.get("outcome_dict") or {})
                rounds = int(od.get("repair_rounds_used", 0) or 0)
                if rounds == 0 and re.search(r"\b(?:_step_\d+|_cond_\d+)\b", code_txt):
                    m3b_ok = False
                    msg = f"M3B Round-0 synthetic _step_k/_cond_k artifact in {wf.name}"
                    m3b_notes.append(msg)
                    violations.append(msg)
                if "from __future__ import " in code_txt:
                    m3b_ok = False
                    msg = f"M3B isolated node contains forbidden future import in {wf.name}"
                    m3b_notes.append(msg)
                    violations.append(msg)
            per_stage["m3b"] = {"passed": m3b_ok, "notes": m3b_notes}

        if _want("m3c"):
            per_stage["m3c"] = {"passed": True, "notes": []}

        if _want("m4"):
            m4_ok = True
            m4_notes: List[str] = []
            for wf in wave_files:
                wdoc = json.loads(wf.read_text(encoding="utf-8"))
                od = dict(wdoc.get("outcome_dict") or {})
                if int(od.get("m4_llm_calls", 0) or 0) != 0:
                    m4_ok = False
                    msg = f"M4 non-zero LLM calls in {wf.name}"
                    m4_notes.append(msg)
                    violations.append(msg)
                if bool(od.get("structural_only", False)) and float(od.get("certainty_u", 0.0) or 0.0) >= 0.70:
                    if str(od.get("certainty_tier") or "") != "exception_structural_pass":
                        m4_ok = False
                        msg = f"M4 rubber-stamped structural_only node >=0.70 in {wf.name}"
                        m4_notes.append(msg)
                        violations.append(msg)
            per_stage["m4"] = {"passed": m4_ok, "notes": m4_notes}

        if _want("m5"):
            m5_ok = True
            m5_notes: List[str] = []
            m5_path = r_dir / "stage_05_m5_report.json"
            if m5_path.is_file():
                m5_doc = json.loads(m5_path.read_text(encoding="utf-8"))
                if int(m5_doc.get("m5_llm_calls", 0) or 0) != 0:
                    m5_ok = False
                    msg = "M5 non-zero LLM calls in stage_05_m5_report.json"
                    m5_notes.append(msg)
                    violations.append(msg)
                ba = dict(m5_doc.get("boundary_audit") or {})
                if ba and not bool(ba.get("all_boundaries_held", False)):
                    m5_ok = False
                    for bv in ba.get("violations") or ():
                        m5_notes.append(str(bv))
                        violations.append(f"m5_boundary: {bv}")
            per_stage["m5"] = {"passed": m5_ok, "notes": m5_notes}

        return {
            "passed": len(violations) == 0 and bool(env_audit.get("passed", False)),
            "stage": stage,
            "envelope_audit": env_audit,
            "per_stage_checks": per_stage,
            "violations": violations,
        }

    def run_five_module_pipeline(
        self,
        task_spec: str,
        *,
        root_name: str,
        required_symbols: Sequence[str],
        node_checks_map: Optional[Dict[str, Callable[..., Any]]] = None,
        root_checks_fn: Optional[Callable[..., Any]] = None,
        worked_examples_by_symbol: Optional[Dict[str, Sequence[Dict[str, Any]]]] = None,
        planplan_out_dir: Optional[str | Path] = None,
        progress_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        allow_partial_delivery: bool = False,
        stage_checkpoint_dir: Optional[str | Path] = None,
        resume_from_stage: Optional[str] = None,
        reuse_saved_failed_waves: bool = False,
        leaf_probe_runner: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
        stop_after: str = "full",
        run_dir: Optional[str | Path] = None,
    ) -> FiveModuleMindResult:
        """Execute full `M1 -> M2 -> M3A -> [M3B/M3C/M4] -> M5` star/hub pipeline with RCGReferenceEnvelopes."""
        assert_zero_task_leaks()
        run_t0 = time.monotonic()
        if hasattr(self.bridge, "register_self_mind_subgraph"):
            self.bridge.register_self_mind_subgraph(backend=self.backend)

        valid_stages = {None, "m1_input", "m2_coord", "m3a_pass1", "m3a_pass2", "waves"}
        if resume_from_stage not in valid_stages:
            raise ValueError(f"Unsupported resume_from_stage={resume_from_stage!r}")
        valid_stop_after = {"m1_input", "m2_coord", "m3a", "full"}
        if stop_after not in valid_stop_after:
            raise ValueError(f"Unsupported stop_after={stop_after!r}")

        checks_map = dict(node_checks_map or {})
        examples_map = dict(worked_examples_by_symbol or {})
        spec_sha256 = hashlib.sha256(str(task_spec or "").encode("utf-8")).hexdigest()
        envelope_refs: List[str] = []

        stages_dir: Optional[Path] = None
        if stage_checkpoint_dir is not None:
            stages_dir = Path(stage_checkpoint_dir)
        else:
            vault_dir = getattr(getattr(self.bridge, "vault", None), "vault_dir", None)
            if vault_dir is not None:
                stages_dir = Path(vault_dir).parent / "stages"

        eff_run_dir: Optional[Path] = None
        if run_dir is not None:
            eff_run_dir = Path(run_dir)
        elif stages_dir is not None:
            eff_run_dir = stages_dir.parent
        elif planplan_out_dir is not None:
            eff_run_dir = Path(planplan_out_dir).parent

        bus = self.bus if self.bus is not None else MindLogisticsBus()
        self.logistics_bus = bus
        self._proposals = []

        def _emit(stage_lbl: str, payload: Dict[str, Any]) -> None:
            if progress_callback is not None:
                progress_callback(stage_lbl, payload)

        def _empty_ont() -> TwoPassOntologyResult:
            return TwoPassOntologyResult(
                root_id="",
                pass1_draft_nodes={},
                nodes={},
                stats=TwoPassExpansionStats(),
                planplan_dir=str(planplan_out_dir) if planplan_out_dir is not None else None,
                core_files=[],
                check_files=[],
                waves_bottom_up=[],
                conode_alignments={},
            )

        def _export_artifacts(
            *,
            m1_data: Optional[Dict[str, Any]] = None,
            ont_data: Optional[Any] = None,
        ) -> None:
            if eff_run_dir is None:
                return
            eff_run_dir.mkdir(parents=True, exist_ok=True)
            bus.export_messages(eff_run_dir / "stage_messages.json")
            bus.export_transcript(eff_run_dir / "stage_messages_transcript.md")
            if m1_data is not None:
                svc_d = (m1_data.get("core_results") or {}).get("service")
                overview_doc = {
                    "task_spec_chars": int(m1_data.get("task_spec_chars") or len(str(task_spec or ""))),
                    "task_spec_sha256": spec_sha256,
                    "cache_hit": bool(m1_data.get("cache_hit", False)),
                    "sections_count": len(getattr(svc_d, "sections", None) or []),
                    "overview": dict(m1_data.get("overview") or {}),
                    "concept_nodes": list(m1_data.get("concept_nodes") or ()),
                    "input_certainty": dict(m1_data.get("input_certainty") or {}),
                    "scan": dict(m1_data.get("scan") or {}),
                    "rcg1_plan_path": m1_data.get("rcg1_plan_path"),
                    "worked_examples_by_symbol": dict(m1_data.get("worked_examples_by_symbol") or {}),
                    "data_artifacts": list(m1_data.get("data_artifacts") or ()),
                }
                _atomic_write_json(eff_run_dir / "stage_01_m1_overview.json", overview_doc)
            if ont_data is not None:
                planned_nodes = [
                    {
                        "node_id": nid,
                        "name": n.name,
                        "kind": n.kind,
                        "level": n.level,
                        "in_file": n.in_file,
                        "signature": n.signature,
                        "inputs": list(n.inputs or ()),
                        "outputs": list(n.outputs or ()),
                        "dependencies": list(n.dependencies or ()),
                        "co_node_contracts": dict(n.co_node_contracts or {}),
                        "summary": n.summary,
                        "sub_node_ids": list(n.sub_node_ids or ()),
                    }
                    for nid, n in ont_data.nodes.items()
                ]
                non_blank = sum(
                    1
                    for item in planned_nodes
                    if (
                        bool(str(item["signature"]).strip())
                        or bool(item["co_node_contracts"])
                        or (bool(item["inputs"]) and bool(item["outputs"]))
                    )
                )
                _atomic_write_json(
                    eff_run_dir / "stage_03_m3a_plan.json",
                    {
                        "root_id": ont_data.root_id,
                        "total_nodes_count": len(planned_nodes),
                        "non_blank_contracts_count": non_blank,
                        "nodes": planned_nodes,
                    },
                )

        # ------------------------------------------------------------------
        # Stage 1: M1 Input Analysis (Outer Door: m1_entry)
        # ------------------------------------------------------------------
        bus.record_outer_door_event("m1_entry", "@rcg/input_analysis/overview", tick=0)
        m1_res: Optional[Dict[str, Any]] = None
        svc_pyr: Any = None
        if resume_from_stage is not None and stages_dir is not None:
            m1_saved = self.checkpoint_and_resume_stage(
                stages_dir=stages_dir,
                stage_name="stage_01_m1",
                spec_sha256=spec_sha256,
                mode="resume",
            )
            if m1_saved is not None:
                apex_lid = str(m1_saved.get("apex_latent_id") or "")
                saved_sigs = dict(m1_saved.get("handle_sigs") or {})

                def _stub(lid: str) -> Any:
                    return SimpleNamespace(latent_id=lid, sig64=saved_sigs.get(lid, [0.0] * 64))

                svc_pyr = SimpleNamespace(
                    sections=list(m1_saved.get("sections") or ()),
                    templated_sections=list(m1_saved.get("templated_sections") or m1_saved.get("sections") or ()),
                    basis=str(m1_saved.get("basis") or "2d"),
                    local_depth_used=int(m1_saved.get("local_depth_used", 1)),
                    global_depth_used=int(m1_saved.get("global_depth_used", 0)),
                    section_handles=[_stub(lid) for lid in (m1_saved.get("section_latent_ids") or ())],
                    local_up_layers=[],
                    global_up_layers=[[_stub(lid) for lid in t] for t in (m1_saved.get("global_up_latent_ids") or ())],
                    global_down_layers=[[_stub(lid) for lid in t] for t in (m1_saved.get("global_down_latent_ids") or ())],
                    local_down_layers=[],
                    apex_handle=_stub(apex_lid),
                    leaf_handles=[_stub(lid) for lid in (m1_saved.get("leaf_latent_ids") or ())],
                )
                m1_res = {
                    "cache_hit": True,
                    "scan": dict(m1_saved.get("scan") or {}),
                    "apex_handle": svc_pyr.apex_handle,
                    "leaf_handles": list(svc_pyr.leaf_handles),
                    "core_results": {"service": svc_pyr},
                    "task_spec_full": str(task_spec or ""),
                    "task_spec_chars": len(str(task_spec or "")),
                    "overview": dict(m1_saved.get("overview") or {}),
                    "concept_nodes": list(m1_saved.get("concept_nodes") or ()),
                    "input_certainty": dict(m1_saved.get("input_certainty") or {}),
                    "worked_examples_by_symbol": dict(m1_saved.get("worked_examples_by_symbol") or {}),
                    "data_artifacts": list(m1_saved.get("data_artifacts") or ()),
                }

        if m1_res is None:
            if hasattr(self.m1, "ingest_outer_door_input") and callable(self.m1.ingest_outer_door_input):
                m1_res = self.m1.ingest_outer_door_input(
                    task_spec,
                    self.backend,
                    self.bridge,
                    logistics_bus=None,
                )
            else:
                m1_res = self.m1.analyze(
                    task_spec,
                    self.backend,
                    self.bridge,
                    logistics_bus=None,
                )
            svc_pyr = (m1_res.get("core_results") or {}).get("service")

        self.bridge.register_node(
            "@rcg/input_analysis/overview",
            {
                "kind": "overview",
                "task_name": root_name,
                "name": root_name,
                "required_symbols": list(required_symbols),
                "spec_text": str(m1_res.get("task_spec_full") or task_spec or ""),
                "m1_pyramid_input": svc_pyr,
                "overview": dict(m1_res.get("overview") or {}),
                "certainty_u": 0.9,
            },
        )
        m1_data_refs: List[str] = []
        for idx, art in enumerate(m1_res.get("data_artifacts") or ()):
            d_ref = str(art.get("node_id") or f"@rcg/input_analysis/data/item_{idx}")
            self.bridge.register_node(d_ref, {"kind": "data", **dict(art)})
            m1_data_refs.append(d_ref)

        m1_to_m2_env = self._route_envelope(
            bus,
            sender_module="input_analysis",
            receiver_module="operations_coordinating",
            target_ref="@rcg/input_analysis/overview",
            ref_ids=m1_data_refs,
            relation="supplies_context",
            intent="ingest_complete",
            urgency_llm=0.85,
        )
        envelope_refs.append(m1_to_m2_env.envelope_id)

        if stages_dir is not None:
            all_lids = [_latent_id_of(getattr(svc_pyr, "apex_handle", None))]
            all_lids.extend(_latent_id_of(h) for h in (getattr(svc_pyr, "leaf_handles", None) or ()))
            all_lids.extend(_latent_id_of(h) for h in (getattr(svc_pyr, "section_handles", None) or ()))
            all_lids = [lid for lid in dict.fromkeys(all_lids) if lid]
            handle_sigs = {
                _latent_id_of(h): [float(x) for x in getattr(h, "sig64", ())]
                for h in [
                    getattr(svc_pyr, "apex_handle", None),
                    *(getattr(svc_pyr, "leaf_handles", None) or ()),
                    *(getattr(svc_pyr, "section_handles", None) or ()),
                ]
                if _latent_id_of(h) and getattr(h, "sig64", None)
            }
            self.checkpoint_and_resume_stage(
                stages_dir=stages_dir,
                stage_name="stage_01_m1",
                spec_sha256=spec_sha256,
                mode="save",
                payload={
                    "task_spec_chars": len(str(task_spec or "")),
                    "apex_latent_id": _latent_id_of(getattr(svc_pyr, "apex_handle", None)),
                    "leaf_latent_ids": [
                        _latent_id_of(lh) for lh in (getattr(svc_pyr, "leaf_handles", None) or ()) if _latent_id_of(lh)
                    ],
                    "section_latent_ids": [
                        _latent_id_of(sh) for sh in (getattr(svc_pyr, "section_handles", None) or ()) if _latent_id_of(sh)
                    ],
                    "sections": list(getattr(svc_pyr, "sections", None) or ()),
                    "templated_sections": list(getattr(svc_pyr, "templated_sections", None) or ()),
                    "basis": str(getattr(svc_pyr, "basis", "2d")),
                    "local_depth_used": int(getattr(svc_pyr, "local_depth_used", 1)),
                    "global_depth_used": int(getattr(svc_pyr, "global_depth_used", 0)),
                    "handle_sigs": handle_sigs,
                    "scan": dict(m1_res.get("scan") or {}),
                    "overview": dict(m1_res.get("overview") or {}),
                    "concept_nodes": list(m1_res.get("concept_nodes") or ()),
                    "input_certainty": dict(m1_res.get("input_certainty") or {}),
                    "worked_examples_by_symbol": dict(m1_res.get("worked_examples_by_symbol") or {}),
                    "data_artifacts": list(m1_res.get("data_artifacts") or ()),
                },
                latent_ids=all_lids,
            )

        m1_apex_id = _latent_id_of(getattr(svc_pyr, "apex_handle", None))
        m1_leaf_ids = [
            _latent_id_of(lh) for lh in (getattr(svc_pyr, "leaf_handles", None) or ()) if _latent_id_of(lh)
        ]
        grounding_latent_ids = [lid for lid in [m1_apex_id, *m1_leaf_ids[:2]] if lid]
        task_spec_full = str(m1_res.get("task_spec_full") or task_spec or "")
        for sym_k, ex_list in (m1_res.get("worked_examples_by_symbol") or {}).items():
            sym_s = str(sym_k or "").strip()
            if sym_s and ex_list and not examples_map.get(sym_s):
                examples_map[sym_s] = list(ex_list)

        _emit(
            "m1_done",
            {
                "apex_latent_id": m1_apex_id,
                "leaf_count": len(m1_leaf_ids),
                "task_spec_chars": len(str(task_spec or "")),
            },
        )
        _export_artifacts(m1_data=m1_res)
        if stop_after == "m1_input":
            return FiveModuleMindResult(
                m1_result=m1_res,
                m2_dispatch={},
                ontology_result=_empty_ont(),
                node_outcomes={},
                assembled_code="",
                root_verified=False,
                monolithic_debug_calls=0,
                m5_package=None,
                logistics_bus=bus,
                messages_count=len(bus.envelopes),
                m5_delivered=False,
                delivery_mode="stopped_after:m1_input",
                envelope_refs=envelope_refs,
            )

        # ------------------------------------------------------------------
        # Stage 2: M2 Operations Coordination (ETA-scrubbed M3 dispatch)
        # ------------------------------------------------------------------
        m2_dispatch: Optional[Dict[str, Any]] = None
        if resume_from_stage in ("m2_coord", "m3a_pass1", "m3a_pass2", "waves") and stages_dir is not None:
            m2_dispatch = self.checkpoint_and_resume_stage(
                stages_dir=stages_dir,
                stage_name="stage_02_m2",
                spec_sha256=spec_sha256,
                mode="resume",
            )
        if m2_dispatch is None:
            if hasattr(self.m2, "plan_and_dispatch") and callable(self.m2.plan_and_dispatch):
                m2_dispatch = self.m2.plan_and_dispatch(
                    m1_res,
                    ["implementation_liaison", "laboratory_liaison"],
                    self.backend,
                    logistics_bus=None,
                    bridge=self.bridge,
                )
            else:
                m2_dispatch = {"chronology_gate_g": 0.0, "work_orders": {}}
            if stages_dir is not None:
                self.checkpoint_and_resume_stage(
                    stages_dir=stages_dir,
                    stage_name="stage_02_m2",
                    spec_sha256=spec_sha256,
                    mode="save",
                    payload=m2_dispatch,
                )

        self.bridge.register_ops_node("@rcg/ops/wave_queue", {"kind": "ops", "root_name": root_name, "wave": 0})
        self.bridge.register_ops_node(
            "@rcg/ops/budget",
            {"kind": "ops", **dict(getattr(self.m2, "_hidden_budget_ledger", {}) or {})},
        )
        m2_to_m3a_env = self._route_envelope(
            bus,
            sender_module="operations_coordinating",
            receiver_module="code_builder",
            target_ref="@rcg/input_analysis/overview",
            ref_ids=m1_data_refs,
            relation="dispatches",
            intent="plan_architecture",
            control_ref="@rcg/ops/wave_queue",
            liaison="implementation_liaison",
            urgency_llm=0.90,
        )
        envelope_refs.append(m2_to_m3a_env.envelope_id)

        raw_coder_order = dict((m2_dispatch.get("work_orders") or {}).get("implementation_liaison") or (m2_dispatch.get("work_orders") or {}).get("coder_liaison") or {})
        clean_coder_order = strip_eta_from_payload(raw_coder_order)
        if isinstance(clean_coder_order, tuple):
            clean_coder_order = clean_coder_order[0]
        m2_coder_context = strip_eta_from_text(
            sanitize_planplan_text(
                f"Implementation Work Order for {clean_coder_order.get('title', root_name)}: "
                f"goal={clean_coder_order.get('objective', '')}; "
                f"entrypoints={clean_coder_order.get('entrypoints', [])}; "
                f"requirements={clean_coder_order.get('requirements', [])}"
            )
        ).strip()

        _emit("m2_done", {"chronology_gate_g": m2_dispatch.get("chronology_gate_g"), "messages_count": len(bus.envelopes)})
        _export_artifacts(m1_data=m1_res)
        if stop_after == "m2_coord":
            return FiveModuleMindResult(
                m1_result=m1_res,
                m2_dispatch=m2_dispatch,
                ontology_result=_empty_ont(),
                node_outcomes={},
                assembled_code="",
                root_verified=False,
                monolithic_debug_calls=0,
                m5_package=None,
                logistics_bus=bus,
                messages_count=len(bus.envelopes),
                m5_delivered=False,
                delivery_mode="stopped_after:m2_coord",
                envelope_refs=envelope_refs,
            )

        # ------------------------------------------------------------------
        # Stage 3: M3A Two-Pass Ontology Pyramid
        # ------------------------------------------------------------------
        p2_ckpt_path = (stages_dir / "stage_03b_m3a_pass2.json") if stages_dir is not None else None
        if resume_from_stage in ("m3a_pass2", "waves") and p2_ckpt_path is not None and p2_ckpt_path.is_file():
            ont_res = rehydrate_ontology_result(json.loads(p2_ckpt_path.read_text(encoding="utf-8")))
            if hasattr(self.m3a, "restore_ontology_state"):
                self.m3a.restore_ontology_state(ont_res, register_rcg2=True)
        else:
            if hasattr(self.m3a, "run_two_pass_planning") and callable(self.m3a.run_two_pass_planning):
                try:
                    self.m3a.run_two_pass_planning(
                        m2_to_m3a_env,
                        planplan_dir=planplan_out_dir,
                        stage_checkpoint_dir=stages_dir,
                        resume_from_pass1=(resume_from_stage == "m3a_pass1"),
                    )
                    ont_res = getattr(self.m3a, "last_result", None) or _empty_ont()
                except Exception:
                    ont_res = self.m3a.run(
                        task_name=root_name,
                        spec_text=task_spec,
                        required_symbols=required_symbols,
                        m1_pyramid_input=svc_pyr,
                        planplan_dir=planplan_out_dir,
                        stage_checkpoint_dir=stages_dir,
                        resume_from_pass1=(resume_from_stage == "m3a_pass1"),
                    )
            else:
                ont_res = self.m3a.run(
                    task_name=root_name,
                    spec_text=task_spec,
                    required_symbols=required_symbols,
                    m1_pyramid_input=svc_pyr,
                    planplan_dir=planplan_out_dir,
                    stage_checkpoint_dir=stages_dir,
                    resume_from_pass1=(resume_from_stage == "m3a_pass1"),
                )

        if stages_dir is not None and hasattr(self.backend, "export_handles_snapshot"):
            node_lids = [str(n.latent_id) for n in ont_res.nodes.values() if getattr(n, "latent_id", "")]
            if node_lids:
                try:
                    _atomic_write_json(
                        stages_dir / "stage_03b_m3a_pass2_kv.json",
                        self.backend.export_handles_snapshot(node_lids),
                    )
                except Exception:
                    pass

        for nid, nspec in ont_res.nodes.items():
            self.bridge.register_node(
                f"@rcg/plan/{_slugify_uri(nid)}",
                {
                    "kind": "plan",
                    "node_id": nid,
                    "node_spec": nspec,
                    "name": nspec.name,
                    "kind_name": nspec.kind,
                    "signature": nspec.signature,
                    "inputs": list(nspec.inputs),
                    "outputs": list(nspec.outputs),
                    "summary": nspec.summary,
                    "dependencies": list(nspec.dependencies),
                    "metadata": dict(nspec.metadata or {}),
                    "certainty_u": 0.8,
                },
            )
        plan_ref = f"@rcg/m3a/plan/{_slugify_uri(ont_res.root_id or root_name)}"
        self.bridge.register_node(plan_ref, {"kind": "plan_root", "root_id": ont_res.root_id, "certainty_u": 0.85})
        m3a_to_m2_env = self._route_envelope(
            bus,
            sender_module="code_builder",
            receiver_module="operations_coordinating",
            target_ref=plan_ref,
            ref_ids=[f"@rcg/plan/{_slugify_uri(nid)}" for nid in ont_res.nodes],
            relation="supplies_context",
            intent="plan_architecture",
            urgency_llm=0.88,
        )
        envelope_refs.append(m3a_to_m2_env.envelope_id)

        _emit(
            "m3a_done",
            {
                "final_total_nodes": ont_res.stats.final_total_nodes,
                "final_leaf_nodes": ont_res.stats.final_leaf_nodes,
                "waves": len(ont_res.waves_bottom_up),
            },
        )
        _export_artifacts(m1_data=m1_res, ont_data=ont_res)
        if stop_after == "m3a":
            return FiveModuleMindResult(
                m1_result=m1_res,
                m2_dispatch=m2_dispatch,
                ontology_result=ont_res,
                node_outcomes={},
                assembled_code="",
                root_verified=False,
                monolithic_debug_calls=0,
                m5_package=None,
                logistics_bus=bus,
                messages_count=len(bus.envelopes),
                m5_delivered=False,
                delivery_mode="stopped_after:m3a",
                envelope_refs=envelope_refs,
            )

        # ------------------------------------------------------------------
        # Stage 4: Bottom-Up Waves (M3B + M3C + Zero-LLM M4)
        # ------------------------------------------------------------------
        node_outcomes: Dict[str, NodeVerificationOutcome] = {}
        verified_code_by_id: Dict[str, str] = {}
        ordered_ids: List[str] = []
        resplit_done_nids: Set[str] = set()
        monolithic_debug_calls = 0
        turns_elapsed = 0
        overrun_escalation: Optional[Dict[str, Any]] = None

        def _extract_aligned_spec_excerpts(
            target_n: OntologyNodeSpec,
            nodes_map: Optional[Dict[str, OntologyNodeSpec]] = None,
            max_sections: int = 2,
        ) -> List[str]:
            raw_spec = str(task_spec or "").strip()
            if not raw_spec:
                return []
            chunks = [
                c.strip()
                for c in re.split(r"(?m)(?=^(?:\d+\.\s+|Section\s+\d+|DEFINE\s+))", raw_spec)
                if len(c.strip()) >= 32
            ]
            if not chunks:
                chunks = [c.strip() for c in raw_spec.split("\n\n") if len(c.strip()) >= 32]
            if not chunks:
                return []
            nodes_lookup = nodes_map or {}
            sup_name = (
                nodes_lookup[target_n.super_node_id].name
                if target_n.super_node_id and target_n.super_node_id in nodes_lookup
                else ""
            )
            q_terms = {
                tok
                for tok in re.findall(
                    r"[a-z0-9_]+",
                    " ".join([target_n.name, sup_name, str(target_n.summary or ""), str(target_n.signature or "")]).lower(),
                )
                if len(tok) >= 3
            }
            scored: List[Tuple[int, int, str]] = []
            for idx, ch in enumerate(chunks):
                ch_l = ch.lower()
                score = (4 if target_n.name.lower() in ch_l else 0) + sum(1 for tok in q_terms if tok in ch_l)
                scored.append((score, -idx, f"SpecSection {idx + 1}:\n{ch[:2400]}"))
            scored.sort(reverse=True)
            return [item[2] for item in scored[:max_sections]]

        def _collect_one_hop_stubs(exclude_nid: str) -> List[str]:
            stubs: List[str] = []
            seen_s: Set[str] = set()
            live_nodes = (self.m3a.list_nodes() if hasattr(self.m3a, "list_nodes") else None) or dict(ont_res.nodes)
            for prior_id in ordered_ids:
                if prior_id == exclude_nid:
                    continue
                prior_code = verified_code_by_id.get(prior_id, "")
                if not prior_code:
                    continue
                p_node = live_nodes.get(prior_id) or ont_res.nodes.get(prior_id)
                p_meta = dict(getattr(p_node, "metadata", None) or {}) if p_node is not None else {}
                has_ratified = bool(p_meta.get("ratified_from_m3b")) and bool(
                    p_meta.get("oop_owner_class")
                    or p_meta.get("init_signature")
                    or p_meta.get("self_fields")
                    or p_meta.get("return_shape")
                )
                for sig_line in _extract_ast_signature_stubs(prior_code).values():
                    out_line = sig_line
                    if has_ratified and sig_line.startswith("class ") and sig_line.endswith(": pass"):
                        cls_hdr = sig_line[: -len(" pass")].rstrip()
                        r_parts: List[str] = []
                        if p_meta.get("init_signature"):
                            r_parts.append(str(p_meta["init_signature"]))
                        if p_meta.get("self_fields"):
                            r_parts.append(f"self_fields=({', '.join(str(x) for x in p_meta['self_fields'])})")
                        if isinstance(p_meta.get("method_signatures"), dict) and p_meta["method_signatures"]:
                            m_sigs = [
                                str(msig)
                                for mname, msig in sorted(p_meta["method_signatures"].items())
                                if mname != "__init__"
                            ]
                            if m_sigs:
                                r_parts.append(f"methods=[{'; '.join(m_sigs)}]")
                        if p_meta.get("return_shape"):
                            r_parts.append(f"returns={p_meta['return_shape']}")
                        if r_parts:
                            out_line = f"{cls_hdr} # ratified: {', '.join(r_parts)}"
                    if out_line not in seen_s:
                        seen_s.add(out_line)
                        stubs.append(out_line)
            return stubs

        def _compute_forbidden_unbuilt_upstream(target_n: OntologyNodeSpec) -> List[str]:
            nodes_map = (self.m3a.list_nodes() if hasattr(self.m3a, "list_nodes") else None) or dict(ont_res.nodes)
            dep_set = {str(d).strip() for d in (getattr(target_n, "dependencies", None) or ()) if str(d).strip()}
            forbidden: List[str] = []
            seen_f: Set[str] = {target_n.name}
            for nid, n in nodes_map.items():
                if nid == target_n.node_id or nid in verified_code_by_id:
                    continue
                n_kind = str(getattr(n, "kind", "") or "").strip().lower()
                if n_kind in ("package", "module", "root", "exception", "dataclass"):
                    continue
                is_non_leaf = (not getattr(n, "in_file", True)) or bool(getattr(n, "sub_node_ids", None))
                if is_non_leaf and n.name and n.name not in dep_set and nid not in dep_set and n.name not in seen_f:
                    seen_f.add(n.name)
                    forbidden.append(n.name)
            return forbidden

        def _collect_co_node_specs(target_n: OntologyNodeSpec) -> List[OntologyNodeSpec]:
            live_nodes = (self.m3a.list_nodes() if hasattr(self.m3a, "list_nodes") else None) or dict(ont_res.nodes)
            by_name = {n.name: n for n in live_nodes.values() if getattr(n, "name", "")}
            cand_keys = (
                list(getattr(target_n, "co_node_ids", None) or ())
                + list((getattr(target_n, "co_node_contracts", None) or {}).keys())
                + list(getattr(target_n, "dependencies", None) or ())
                + list(getattr(target_n, "sub_node_ids", None) or ())
            )
            co_specs: List[OntologyNodeSpec] = []
            seen_co: Set[str] = {target_n.node_id}
            for key in cand_keys:
                k_str = str(key or "").strip()
                if not k_str:
                    continue
                hit = live_nodes.get(k_str) or by_name.get(k_str) or ont_res.nodes.get(k_str)
                if hit is not None and hit.node_id not in seen_co:
                    seen_co.add(hit.node_id)
                    co_specs.append(hit)
            return co_specs

        def _author_node_tests_ref(
            target_n: OntologyNodeSpec,
            target_nid: str,
            code_ref: str,
            *,
            plan_node_ref: Optional[str] = None,
        ) -> Tuple[Optional[str], Optional[str], str]:
            test_ref = f"@rcg/tests/{_slugify_uri(target_n.name)}"
            if checks_map.get(target_n.name) is not None:
                return None, None, ""
            if examples_map.get(target_n.name):
                return None, None, ""
            is_exc = target_n.kind == "exception" or target_n.name.endswith(("Error", "Exception"))
            if is_exc:
                return None, None, ""
            if self.m3c is None:
                return None, None, ""

            eff_plan_ref = plan_node_ref or f"@rcg/plan/{_slugify_uri(target_nid)}"
            m3a_to_m3c = self._route_envelope(
                bus,
                sender_module="m3a",
                sender_ref="@rcg/module/m3a",
                receiver_module="m3c",
                receiver_ref="@rcg/module/m3c",
                target_ref=eff_plan_ref,
                ref_ids=[code_ref, *m1_data_refs],
                relation="requests_test_authoring",
                intent="author_tests",
                force_direct=True,
            )
            envelope_refs.append(m3a_to_m3c.envelope_id)

            test_code = ""
            if hasattr(self.m3c, "author_node_io_cases") and callable(self.m3c.author_node_io_cases):
                try:
                    t_env = self.m3c.author_node_io_cases(m3a_to_m3c, bridge=self.bridge, backend=self.backend)
                    if isinstance(t_env, RCGReferenceEnvelope):
                        deref = self.bridge.dereference_rcg_refs((t_env.target_ref,))
                        t_rec = deref.get(t_env.target_ref) or {}
                        test_code = str(t_rec.get("test_code") or "")
                        test_ref = t_env.target_ref
                except Exception:
                    test_code = ""
            if not test_code and hasattr(self.m3c, "author_tests_for_node") and callable(self.m3c.author_tests_for_node):
                art = self.m3c.author_tests_for_node(
                    task_spec_full,
                    target_n,
                    backend=self.backend,
                    bridge=self.bridge,
                    co_node_specs=_collect_co_node_specs(target_n),
                    grounding_latent_ids=grounding_latent_ids,
                )
                test_code = str(getattr(art, "test_code", "") or "")
            if test_code:
                self.bridge.register_node(
                    test_ref,
                    {"kind": "test", "node_id": target_nid, "test_code": test_code, "test_source": "m3c", "certainty_u": 0.9},
                )
                return test_ref, test_code, "m3c"
            return None, None, ""

        def _verify_one_node_via_envelope(
            target_n: OntologyNodeSpec,
            target_nid: str,
            cand_code: str,
            deps_code: str,
            *,
            round_idx: int = 0,
            test_ref: Optional[str] = None,
            test_code: Optional[str] = None,
            test_source: str = "",
            verified_shield: bool = False,
        ) -> Tuple[Any, RCGReferenceEnvelope]:
            node_slug = _slugify_uri(target_nid)
            code_ref = f"@rcg/code/node/{node_slug}"
            deps_ref = f"@rcg/code/deps/{node_slug}"
            direct_subs = [ont_res.nodes[cid] for cid in target_n.sub_node_ids if cid in ont_res.nodes]
            co_specs = _collect_co_node_specs(target_n)
            self.bridge.register_node(
                code_ref,
                {
                    "kind": "code",
                    "node_id": target_nid,
                    "symbol_name": target_n.name,
                    "node_spec": target_n,
                    "code": cand_code,
                    "direct_sub_nodes": direct_subs,
                    "co_node_specs": co_specs,
                    "worked_examples": examples_map.get(target_n.name),
                    "node_checks_fn": checks_map.get(target_n.name),
                    "test_code": test_code,
                    "test_source": test_source,
                    "node_outcomes": dict(node_outcomes),
                    "certainty_u": 0.75,
                },
            )
            self.bridge.register_node(deps_ref, {"kind": "dependency_code", "code": deps_code, "certainty_u": 0.9})
            ref_ids = [deps_ref, *m1_data_refs]
            if test_ref is not None:
                ref_ids.append(test_ref)

            m3_to_m4_env = self._route_envelope(
                bus,
                sender_module="code_builder",
                receiver_module="laboratory",
                target_ref=code_ref,
                ref_ids=ref_ids,
                relation="submits_for_verification",
                intent="verify_node",
                urgency_llm=0.90,
                force_direct=True,
            )
            envelope_refs.append(m3_to_m4_env.envelope_id)

            verdict_env = self.verifier.verify_node_bottom_up(
                m3_to_m4_env,
                bridge=self.bridge,
                m4_lab_toolset=self.m4_lab,
                round_idx=round_idx,
                leaf_probe_runner=leaf_probe_runner,
                verified_shield=verified_shield,
            )
            assert_reference_only_envelope(verdict_env, bridge=self.bridge, verify_registered=True)
            bus.route_logistics_envelope(verdict_env, bridge=self.bridge, urgency_llm=0.90, force_direct=True)
            envelope_refs.append(verdict_env.envelope_id)
            verdict_obj = getattr(self.verifier, "last_verdict", None)
            if verdict_obj is not None:
                self._adjudicate_and_apply_proposals(getattr(verdict_obj, "propose_global_updates", ()))
            return verdict_obj, verdict_env

        def _run_node_synth_and_verify(target_nid: str) -> NodeVerificationOutcome:
            nonlocal turns_elapsed, overrun_escalation
            live_nodes = (self.m3a.list_nodes() if hasattr(self.m3a, "list_nodes") else None) or dict(ont_res.nodes)
            target_n = live_nodes.get(target_nid) or ont_res.nodes[target_nid]
            deps_code = _assemble_bottom_up_code(
                [x for x in ordered_ids if x != target_nid],
                verified_code_by_id,
                nodes_by_id=live_nodes,
            )
            direct_subs = [live_nodes.get(cid) or ont_res.nodes[cid] for cid in target_n.sub_node_ids if (cid in live_nodes or cid in ont_res.nodes)]
            one_hop_stubs = _collect_one_hop_stubs(target_nid)
            node_examples = examples_map.get(target_n.name)
            spec_excerpts = _extract_aligned_spec_excerpts(target_n, live_nodes, max_sections=2)
            if m2_coder_context:
                spec_excerpts = [m2_coder_context, *spec_excerpts]
            all_other_syms = [n.name for n in live_nodes.values() if n.name != target_n.name] + [
                str(s) for s in required_symbols if str(s) != target_n.name
            ]
            forbidden_upstream = _compute_forbidden_unbuilt_upstream(target_n)

            # Dispatch M2 -> M3B build order via reference-only envelope
            plan_node_ref = f"@rcg/plan/{_slugify_uri(target_nid)}"
            if hasattr(self.bridge, "has_rcg_ref") and not self.bridge.has_rcg_ref(plan_node_ref):
                self.bridge.register_node(
                    plan_node_ref,
                    {
                        "kind": "plan",
                        "node_id": target_nid,
                        "node_spec": target_n,
                        "name": target_n.name,
                        "kind_name": target_n.kind,
                        "signature": target_n.signature,
                        "inputs": list(target_n.inputs),
                        "outputs": list(target_n.outputs),
                        "summary": target_n.summary,
                        "dependencies": list(target_n.dependencies),
                        "metadata": dict(target_n.metadata or {}),
                        "certainty_u": 0.8,
                    },
                )
            m2_to_m3b_env = self._route_envelope(
                bus,
                sender_module="operations_coordinating",
                receiver_module="code_builder",
                target_ref=plan_node_ref,
                ref_ids=m1_data_refs,
                relation="requests_build",
                intent="implement_node",
                control_ref="@rcg/ops/wave_queue",
                liaison="implementation_liaison",
                urgency_llm=0.90,
            )
            envelope_refs.append(m2_to_m3b_env.envelope_id)

            syn_res = self.m3b.synthesize_node(
                target_n,
                self.backend,
                self.bridge,
                m4_lab_toolset=self.m4_lab,
                worked_examples=node_examples,
                direct_sub_nodes=direct_subs,
                one_hop_stubs=one_hop_stubs,
                extra_context_sections=spec_excerpts,
                grounding_latent_ids=grounding_latent_ids,
                extra_forbidden_symbols=all_other_syms,
                ontology_nodes=live_nodes,
                forbidden_unbuilt_ancestors=forbidden_upstream,
            )
            current_code = (getattr(syn_res, "code", "") or "").strip()
            if len(current_code.splitlines()) > self.verifier.max_isolated_lines:
                try:
                    compact_syn = ast.unparse(ast.parse(current_code)).strip()
                    if len(compact_syn.splitlines()) <= self.verifier.max_isolated_lines:
                        current_code = compact_syn
                except Exception:
                    pass
            if len(current_code.splitlines()) > self.verifier.max_isolated_lines:
                can_resplit = (
                    target_n.in_file
                    and target_n.kind != "exception"
                    and not target_n.name.endswith(("Error", "Exception"))
                    and len(target_n.sub_node_ids) == 0
                    and target_nid not in resplit_done_nids
                )
                stub_fallback = (
                    f"{target_n.signature or f'def {target_n.name}(*args, **kwargs):'}\n"
                    f"    \"\"\"ToDo: keep {target_n.name} concise (<={self.verifier.max_isolated_lines} lines) delegating to sub_nodes\"\"\"\n"
                )
                if can_resplit:
                    out_over = NodeVerificationOutcome(
                        node_id=target_nid,
                        symbol_name=target_n.name,
                        passed=False,
                        code=stub_fallback,
                        repair_rounds_used=0,
                        resplit_requested=True,
                        report=f"Oversized leaf synthesis ({len(current_code.splitlines())} > {self.verifier.max_isolated_lines} lines); requesting M3A sub-pyramid resplit.",
                        certainty_u=0.25,
                    )
                    node_outcomes[target_nid] = out_over
                    verified_code_by_id[target_nid] = out_over.code
                    return out_over
                current_code = stub_fallback.strip()

            code_ref = f"@rcg/code/node/{_slugify_uri(target_nid)}"
            self.bridge.register_node(
                code_ref,
                {
                    "kind": "code",
                    "node_id": target_nid,
                    "symbol_name": target_n.name,
                    "name": target_n.name,
                    "code": current_code,
                },
            )
            m3b_to_m3a_env = self._route_envelope(
                bus,
                sender_module="m3b",
                sender_ref="@rcg/module/m3b",
                receiver_module="m3a",
                receiver_ref="@rcg/module/m3a",
                target_ref=code_ref,
                ref_ids=[plan_node_ref],
                relation="supplies_context",
                intent="plan_architecture",
                force_direct=True,
            )
            envelope_refs.append(m3b_to_m3a_env.envelope_id)
            if hasattr(self.m3a, "ratify_plan_node_from_code_ref"):
                self.m3a.ratify_plan_node_from_code_ref(m3b_to_m3a_env, bridge=self.bridge)
            test_ref, test_code, test_source = _author_node_tests_ref(
                target_n,
                target_nid,
                code_ref,
                plan_node_ref=plan_node_ref,
            )

            seen_shas = [_code_sha(current_code)]
            repair_rounds_used = 0
            focal_3d_escalations = 0
            copy_inertia_strikes = 0
            diagnoses_list: List[Dict[str, Any]] = []
            last_verdict = None
            last_env: Optional[RCGReferenceEnvelope] = None

            for round_idx in range(3):
                verdict, v_env = _verify_one_node_via_envelope(
                    target_n,
                    target_nid,
                    current_code,
                    deps_code,
                    round_idx=round_idx,
                    test_ref=test_ref,
                    test_code=test_code,
                    test_source=test_source,
                )
                last_verdict = verdict
                last_env = v_env
                if verdict is not None and verdict.passed:
                    final_code = verdict.mechanical_solution_code or current_code
                    out_ok = NodeVerificationOutcome(
                        node_id=target_nid,
                        symbol_name=target_n.name,
                        passed=True,
                        code=final_code,
                        repair_rounds_used=repair_rounds_used,
                        focal_3d_escalations=focal_3d_escalations,
                        copy_inertia_strikes=copy_inertia_strikes,
                        callable_profiles=list(verdict.callable_profiles),
                        negative_constraints=list(verdict.negative_constraints),
                        diagnoses=diagnoses_list,
                        belief_revision=dict(verdict.belief_revision),
                        report=verdict.report,
                        certainty_u=float(verdict.certainty_u),
                        structural_only=bool(verdict.structural_only),
                        certainty_tier=str(verdict.certainty_tier),
                        direct_weight=float(verdict.direct_weight),
                        propose_global_updates=list(verdict.propose_global_updates),
                        observation_ref=str(verdict.verdict_rcg_ref),
                        proposal_ref=str(verdict.proposal_ref),
                        blame_refs=list(verdict.blame_refs),
                        conflict_refs=list(verdict.conflict_refs),
                        verdict_envelope=v_env,
                    )
                    turns_elapsed += 1 + repair_rounds_used
                    node_outcomes[target_nid] = out_ok
                    verified_code_by_id[target_nid] = final_code
                    return out_ok

                if round_idx >= 2:
                    break

                repair_rounds_used += 1
                ce_trace = getattr(verdict, "counterexample_trace", "") or ""
                bounded_rep = "\n".join(str(getattr(verdict, "report", "") or "").splitlines()[:60])
                diag = None
                if self.m3a is not None and hasattr(self.m3a, "diagnose_node_failure_pyramid"):
                    try:
                        diag = self.m3a.diagnose_node_failure_pyramid(
                            failing_node_id=target_nid,
                            failure_report=bounded_rep,
                            counterexample_trace=ce_trace,
                            round_idx=repair_rounds_used,
                            raw_source_dump="\n".join(current_code.splitlines()[:55]),
                        )
                    except (KeyError, ValueError):
                        diag = None
                if diag is not None:
                    diagnoses_list.append(
                        {
                            "round_idx": diag.round_idx,
                            "root_cause": diag.root_cause,
                            "co_node_contract_alignment": diag.co_node_contract_alignment,
                            "negative_constraint_id": diag.negative_constraint_id,
                        }
                    )

                repair_env = self._route_envelope(
                    bus,
                    sender_module="operations_coordinating",
                    receiver_module="code_builder",
                    target_ref=code_ref,
                    ref_ids=[v_env.target_ref],
                    relation="requests_repair",
                    intent="repair_node",
                    control_ref="@rcg/ops/wave_queue",
                    liaison="implementation_liaison",
                    urgency_llm=0.92,
                )
                envelope_refs.append(repair_env.envelope_id)

                hit_copy_inertia = len(seen_shas) >= 2 and seen_shas[-1] == seen_shas[-2]
                if repair_rounds_used == 1 and not hit_copy_inertia:
                    rep_syn = self.m3b.synthesize_node(
                        target_n,
                        self.backend,
                        self.bridge,
                        m4_lab_toolset=self.m4_lab,
                        worked_examples=node_examples,
                        direct_sub_nodes=direct_subs,
                        one_hop_stubs=one_hop_stubs,
                        extra_context_sections=spec_excerpts,
                        failure_witnesses=[ce_trace],
                        grounding_latent_ids=grounding_latent_ids,
                        extra_forbidden_symbols=all_other_syms,
                    )
                    cand_code = str(getattr(rep_syn, "code", "") or "").strip()
                    if cand_code and len(cand_code.splitlines()) <= self.verifier.max_isolated_lines:
                        if _code_sha(cand_code) == seen_shas[-1]:
                            copy_inertia_strikes += 1
                            hit_copy_inertia = True
                        else:
                            current_code = cand_code
                            seen_shas.append(_code_sha(current_code))
                    else:
                        copy_inertia_strikes += 1
                        hit_copy_inertia = True

                if repair_rounds_used >= 2 or hit_copy_inertia:
                    raw_ev = [getattr(verdict, "concrete_evidence", "") or ce_trace or bounded_rep]
                    if diag is not None:
                        raw_ev.append(f"M3ADiagnosis: {diag.root_cause}; {diag.co_node_contract_alignment}")
                    annotated = [
                        infer_and_annotate_context_item(
                            item,
                            focal_node_id=target_nid,
                            circuit=self.circuit,
                            active_contract_text=f"{target_n.signature}\n{target_n.summary}",
                            current_commit_sha=str(getattr(self.bridge, "current_commit_sha", "") or ""),
                        )
                        for item in raw_ev
                    ]
                    annotated.sort(key=lambda pair: (-pair[1].composite_u, -pair[1].attention_gain))
                    ev_items = [pair[0] for pair in annotated]
                    focal_res = self.m3b.run_focal_line_3d_debug_pyramid(
                        target_n,
                        current_code,
                        ev_items,
                        self.backend,
                        self.bridge,
                        grounding_latent_ids=grounding_latent_ids,
                        extra_known_globals=_extract_defined_names(deps_code),
                        required_sub_nodes=[s.name for s in direct_subs],
                        failure_report=bounded_rep,
                    )
                    focal_3d_escalations += 1
                    rep_focal = str(getattr(focal_res, "repaired_code", "") or "").strip()
                    if rep_focal and len(rep_focal.splitlines()) <= self.verifier.max_isolated_lines:
                        current_code = rep_focal
                        seen_shas.append(_code_sha(current_code))

            turns_elapsed += 1 + repair_rounds_used
            if hasattr(self.m2, "record_cycle_telemetry"):
                self.m2.record_cycle_telemetry(turns_elapsed=turns_elapsed, snr_delta=-0.25)
            if overrun_escalation is None and hasattr(self.m2, "check_and_escalate_if_overrun"):
                import inspect as _inspect

                sig = _inspect.signature(self.m2.check_and_escalate_if_overrun)
                if "solved_node_refs" in sig.parameters:
                    solved_refs = [
                        o.observation_ref
                        for o in node_outcomes.values()
                        if o.passed and getattr(o, "observation_ref", "")
                    ]
                    open_refs = [
                        o.observation_ref
                        for o in node_outcomes.values()
                        if (not o.passed) and getattr(o, "observation_ref", "")
                    ]
                    cur_plan_ref = f"@rcg/plan/{_slugify_uri(target_nid)}"
                    if self.bridge.has_rcg_ref(cur_plan_ref) and cur_plan_ref not in open_refs:
                        open_refs.append(cur_plan_ref)
                    overrun_escalation = self.m2.check_and_escalate_if_overrun(
                        self.bridge,
                        self.backend,
                        turns_elapsed=turns_elapsed,
                        solved_node_refs=solved_refs,
                        open_node_refs=open_refs,
                        logistics_bus=None,
                    )
                else:
                    solved_now = [o.symbol_name for o in node_outcomes.values() if o.passed]
                    open_now = [o.symbol_name for o in node_outcomes.values() if not o.passed] + [target_n.name]
                    overrun_escalation = self.m2.check_and_escalate_if_overrun(
                        m1_res,
                        self.backend,
                        turns_elapsed=turns_elapsed,
                        solved_nodes=solved_now,
                        open_nodes=open_now,
                        logistics_bus=None,
                    )

            out_fail = NodeVerificationOutcome(
                node_id=target_nid,
                symbol_name=target_n.name,
                passed=False,
                code=current_code,
                repair_rounds_used=repair_rounds_used,
                focal_3d_escalations=focal_3d_escalations,
                copy_inertia_strikes=copy_inertia_strikes,
                callable_profiles=list(getattr(last_verdict, "callable_profiles", ())),
                negative_constraints=list(getattr(last_verdict, "negative_constraints", ())),
                diagnoses=diagnoses_list,
                belief_revision=dict(getattr(last_verdict, "belief_revision", {}) or {}),
                report=str(getattr(last_verdict, "report", "") or ""),
                certainty_u=float(getattr(last_verdict, "certainty_u", 0.25)),
                structural_only=False,
                certainty_tier="behavioral_failed",
                direct_weight=1.00,
                is_non_crashing_value_mismatch=bool(
                    getattr(last_verdict, "is_non_crashing_value_mismatch", False)
                ),
                conflict_reports=list(getattr(last_verdict, "conflict_reports", ())),
                propose_global_updates=list(getattr(last_verdict, "propose_global_updates", ())),
                observation_ref=str(getattr(last_verdict, "verdict_rcg_ref", "")),
                proposal_ref=str(getattr(last_verdict, "proposal_ref", "")),
                blame_refs=list(getattr(last_verdict, "blame_refs", ())),
                conflict_refs=list(getattr(last_verdict, "conflict_refs", ())),
                verdict_envelope=last_env,
            )
            node_outcomes[target_nid] = out_fail
            verified_code_by_id[target_nid] = current_code
            return out_fail

        # Hoist atomic exception nodes to wave 0.
        exc_first_wave: List[str] = []
        for wave in ont_res.waves_bottom_up:
            for nid in wave:
                n = ont_res.nodes[nid]
                if n.in_file and (n.kind == "exception" or n.name.endswith(("Error", "Exception"))):
                    exc_first_wave.append(nid)
        effective_waves = (
            list(ont_res.waves_bottom_up)
            if (not exc_first_wave or (ont_res.waves_bottom_up and set(ont_res.waves_bottom_up[0]) == set(exc_first_wave)))
            else ([exc_first_wave] + list(ont_res.waves_bottom_up))
        )

        seen_wave_nids: Set[str] = set()
        for w_idx, wave in enumerate(effective_waves):
            for nid in wave:
                if nid in seen_wave_nids:
                    continue
                node = ont_res.nodes[nid]
                is_pkg = (
                    node.kind == "package"
                    and not node.signature
                    and node.name not in required_symbols
                    and nid == ont_res.root_id
                )
                if is_pkg:
                    continue
                seen_wave_nids.add(nid)
                ordered_ids.append(nid)

                resumed_out: Optional[NodeVerificationOutcome] = None
                if resume_from_stage == "waves" and stages_dir is not None:
                    w_saved = self.checkpoint_and_resume_stage(
                        stages_dir=stages_dir,
                        stage_name=f"stage_04_wave_{w_idx}_{_slugify(node.name)}",
                        spec_sha256=spec_sha256,
                        mode="resume",
                    )
                    if w_saved is not None:
                        od = dict(w_saved.get("outcome_dict") or {})
                        if od.get("passed") is True or reuse_saved_failed_waves:
                            od.pop("verdict_envelope", None)
                            resumed_out = NodeVerificationOutcome(**od)

                if resumed_out is not None:
                    outcome = resumed_out
                    node_outcomes[nid] = outcome
                    verified_code_by_id[nid] = outcome.code
                else:
                    outcome = _run_node_synth_and_verify(nid)
                    if stages_dir is not None:
                        od_dump = asdict(outcome)
                        od_dump.pop("verdict_envelope", None)
                        self.checkpoint_and_resume_stage(
                            stages_dir=stages_dir,
                            stage_name=f"stage_04_wave_{w_idx}_{_slugify(outcome.symbol_name)}",
                            spec_sha256=spec_sha256,
                            mode="save",
                            payload={
                                "wave_index": int(w_idx),
                                "node_id": nid,
                                "symbol_name": outcome.symbol_name,
                                "outcome_dict": od_dump,
                                "code": outcome.code,
                            },
                        )
                    _export_artifacts()

                if (
                    not outcome.passed
                    and outcome.resplit_requested
                    and node.in_file
                    and node.kind != "exception"
                    and not node.name.endswith(("Error", "Exception"))
                    and len(node.sub_node_ids) == 0
                    and nid not in resplit_done_nids
                    and hasattr(self.m3a, "expand_node_subpyramid_in_place")
                ):
                    resplit_done_nids.add(nid)
                    new_sub_ids = self.m3a.expand_node_subpyramid_in_place(
                        ont_res,
                        nid,
                        m1_pyramid_input=svc_pyr,
                        spec_text=task_spec,
                        required_symbols=required_symbols,
                    )
                    if new_sub_ids:
                        ordered_ids.remove(nid)
                        for sub_id in new_sub_ids:
                            if sub_id not in ordered_ids:
                                ordered_ids.append(sub_id)
                            seen_wave_nids.add(sub_id)
                            _run_node_synth_and_verify(sub_id)
                        ordered_ids.append(nid)
                        outcome = _run_node_synth_and_verify(nid)

        assembled_code = _assemble_bottom_up_code(ordered_ids, verified_code_by_id, nodes_by_id=ont_res.nodes)
        non_root_nodes = [ont_res.nodes[nid] for nid in ordered_ids if nid in ont_res.nodes]
        flat_worked_examples = [ex for exs in examples_map.values() for ex in (exs or ())] or None

        # ------------------------------------------------------------------
        # Stage 5: Assembled Verification (Zero-LLM M4) & Delivery (Zero-LLM M5)
        # ------------------------------------------------------------------
        assembled_ref = f"@rcg/code/assembled/{_slugify_uri(root_name)}"
        self.bridge.register_node(
            assembled_ref,
            {
                "kind": "assembled_code",
                "root_name": root_name,
                "assembled_code": assembled_code,
                "nodes": non_root_nodes,
                "worked_examples": flat_worked_examples,
                "certainty_u": 0.85,
            },
        )

        assembled_conflicts: List[Dict[str, Any]] = []
        r_report = ""
        all_nodes_passed = all(o.passed for o in node_outcomes.values())
        root_verified = all_nodes_passed

        if root_checks_fn is not None:
            if all_nodes_passed or allow_partial_delivery:
                r_ok, r_report = root_checks_fn(assembled_code)
                root_verified = bool(r_ok and all_nodes_passed)
        elif non_root_nodes and (all_nodes_passed or allow_partial_delivery):
            m3_to_m4_asm = self._route_envelope(
                bus,
                sender_module="code_builder",
                receiver_module="laboratory",
                target_ref=assembled_ref,
                ref_ids=m1_data_refs,
                relation="submits_for_verification",
                intent="verify_node",
                urgency_llm=0.92,
                force_direct=True,
            )
            envelope_refs.append(m3_to_m4_asm.envelope_id)
            asm_env = self.verifier.verify_assembled_module(
                m3_to_m4_asm,
                bridge=self.bridge,
                m4_lab_toolset=self.m4_lab,
                leaf_probe_runner=leaf_probe_runner,
            )
            bus.route_logistics_envelope(asm_env, bridge=self.bridge, urgency_llm=0.92, force_direct=True)
            envelope_refs.append(asm_env.envelope_id)
            asm_verdict = getattr(self.verifier, "last_verdict", None)
            if asm_verdict is not None:
                self._adjudicate_and_apply_proposals(getattr(asm_verdict, "propose_global_updates", ()))
                r_report = str(asm_verdict.report or "")
                assembled_conflicts = list(asm_verdict.conflict_reports or ())
                root_verified = bool(asm_verdict.passed and all_nodes_passed and not assembled_conflicts)

        if root_verified and required_symbols:
            asm_defs = _defined_top_level(assembled_code)
            missing_req = [str(s) for s in required_symbols if str(s) not in asm_defs]
            if missing_req:
                root_verified = False
                r_report = f"{r_report}\nMissing required symbol(s): {missing_req}".strip()

        all_conflicts: List[Dict[str, Any]] = []
        seen_ck: Set[str] = set()
        for item in [*(c for o in node_outcomes.values() for c in (o.conflict_reports or ())), *assembled_conflicts]:
            cd = item.to_dict() if hasattr(item, "to_dict") else (dict(item) if isinstance(item, dict) else {})
            if not cd:
                continue
            ck = json.dumps(
                [cd.get("node_id"), cd.get("node_name"), cd.get("test_name"), cd.get("error_type")],
                sort_keys=True,
                default=str,
            )
            if ck not in seen_ck:
                seen_ck.add(ck)
                all_conflicts.append(cd)
        if all_conflicts:
            root_verified = False

        esc_reason = ""
        if not root_verified:
            esc_reason = str(r_report or "").strip() or (
                f"Flagged {len(all_conflicts)} Code Implementation vs. Test Author value conflict(s)."
                if all_conflicts
                else (
                    overrun_escalation.get("escalation_reason", "")
                    if overrun_escalation
                    else "Root verification incomplete."
                )
            )

        m2_out_dispatch: Dict[str, Any] = {}
        if hasattr(self.m2, "plan_and_dispatch") and callable(self.m2.plan_and_dispatch):
            m2_out_dispatch = self.m2.plan_and_dispatch(
                m1_res,
                ["delivery_liaison"],
                self.backend,
                logistics_bus=None,
                turns_elapsed=turns_elapsed,
                escalation_reason=esc_reason,
                bridge=self.bridge,
            )

        delivery_target_ref = f"@rcg/delivery/bundle/{_slugify_uri(root_name)}"
        settled_refs: List[str] = []
        open_refs: List[str] = []
        for o_nid, o in node_outcomes.items():
            if o.observation_ref:
                (settled_refs if o.passed else open_refs).append(o.observation_ref)

        self.bridge.register_node(
            delivery_target_ref,
            {
                "kind": "delivery_bundle",
                "root_name": root_name,
                "assembled_code": assembled_code,
                "root_verified": root_verified,
                "node_outcomes": node_outcomes,
                "required_symbols": list(required_symbols),
                "conflict_reports": all_conflicts,
                "escalation_reason": esc_reason,
                "m2_output_dispatch": m2_out_dispatch,
                "certainty_u": 1.0 if root_verified else 0.4,
            },
        )

        m2_to_m5_env = self._route_envelope(
            bus,
            sender_module="operations_coordinating",
            receiver_module="final_delivery",
            target_ref=delivery_target_ref,
            ref_ids=[*settled_refs, *open_refs],
            relation="delivers_settled" if root_verified else "dispatches",
            intent="assemble_delivery",
            control_ref="@rcg/ops/budget",
            liaison="delivery_liaison",
            urgency_llm=0.95,
        )
        envelope_refs.append(m2_to_m5_env.envelope_id)

        _export_artifacts(m1_data=m1_res, ont_data=ont_res)
        m5_report = self.m5.assemble_delivery_report(
            m2_to_m5_env,
            bridge=self.bridge,
            out_dir=eff_run_dir,
            required_symbols=required_symbols,
            logistics_records=bus,
            monolithic_debug_calls=monolithic_debug_calls,
        )
        delivery_mode = (
            "verified_full"
            if m5_report.delivery_status == "VERIFIED_DELIVERED"
            else "solved_vs_open_escalation"
        )
        m5_pkg = M5DeliveryPackage(
            root_name=root_name,
            assembled_code=assembled_code,
            verified_symbols=[e.symbol_name for e in m5_report.verified_nodes],
            summary_apex_latent_id=m1_apex_id,
            telemetry={
                "delivery_mode": delivery_mode,
                "delivery_status": m5_report.delivery_status,
                "m5_llm_calls": 0,
                "conflict_reports": all_conflicts,
            },
        )

        n_outcomes = max(1, len(node_outcomes))
        passed_nodes = sum(1 for o in node_outcomes.values() if o.passed)
        repairs_total = sum(int(o.repair_rounds_used) for o in node_outcomes.values())
        inertia_total = sum(int(o.copy_inertia_strikes) for o in node_outcomes.values())
        repeat_fails = sum(1 for o in node_outcomes.values() if not o.passed and o.repair_rounds_used > 1)
        pass_rate = (passed_nodes / len(node_outcomes)) if node_outcomes else (1.0 if root_verified else 0.0)
        repair_eff = 1.0 / (1.0 + (repairs_total / n_outcomes))

        tel_env = self.m5.record_mindseye_telemetry(
            bridge=self.bridge,
            run_id=f"{root_name}:{spec_sha256[:10]}",
            projected_ledger=dict(getattr(self.m2, "_hidden_budget_ledger", {}) or {}),
            actual_nodes_built=len(node_outcomes),
            actual_repair_rounds=repairs_total,
            copy_inertia_strikes=inertia_total,
            repeated_node_failures=repeat_fails,
            wall_time_s=time.monotonic() - run_t0,
            pass_rate=pass_rate,
            repair_efficiency=repair_eff,
        )
        assert_reference_only_envelope(tel_env, bridge=self.bridge, verify_registered=True)
        bus.route_logistics_envelope(tel_env, bridge=self.bridge, urgency_llm=0.90, force_direct=True)
        envelope_refs.append(tel_env.envelope_id)
        mindseye_telemetry = dict(getattr(self.m5, "last_telemetry", None) or {})

        _export_artifacts(m1_data=m1_res, ont_data=ont_res)
        stage_audit = (
            self.audit_stage_intermediate_artifacts(eff_run_dir, bridge=self.bridge)
            if eff_run_dir is not None
            else {"passed": True, "stage": "all", "violations": []}
        )

        m5_json_path = str(eff_run_dir / "stage_05_m5_report.json") if eff_run_dir is not None else None
        m5_md_path = str(eff_run_dir / "stage_05_m5_report.md") if eff_run_dir is not None else None

        if stages_dir is not None:
            self.checkpoint_and_resume_stage(
                stages_dir=stages_dir,
                stage_name="stage_05_m5",
                spec_sha256=spec_sha256,
                mode="save",
                payload={
                    "root_name": root_name,
                    "root_verified": m5_report.root_verified,
                    "delivery_status": m5_report.delivery_status,
                    "m5_llm_calls": 0,
                },
            )

        _emit(
            "m5_done",
            {
                "root_verified": m5_report.root_verified,
                "delivered": True,
                "delivery_mode": delivery_mode,
                "m5_delivery_status": m5_report.delivery_status,
                "messages_count": len(bus.envelopes),
            },
        )

        general_lab_summary: Dict[str, Any] = {
            "assembled_mode": "root_checks_fn" if root_checks_fn is not None else "m4_laboratory_verification",
            "assembled_passed": bool(m5_report.root_verified),
            "assembled_report": str(r_report or "")[:800],
            "total_nodes": len(node_outcomes),
            "passed_nodes": passed_nodes,
            "open_nodes": len(node_outcomes) - passed_nodes,
            "m4_llm_calls": 0,
            "m5_llm_calls": 0,
            "conflict_reports": all_conflicts,
        }

        return FiveModuleMindResult(
            m1_result=m1_res,
            m2_dispatch=m2_dispatch,
            ontology_result=ont_res,
            node_outcomes=node_outcomes,
            assembled_code=assembled_code,
            root_verified=bool(m5_report.root_verified),
            monolithic_debug_calls=monolithic_debug_calls,
            m5_package=m5_pkg,
            m2_output_dispatch=m2_out_dispatch,
            mindseye_telemetry=mindseye_telemetry,
            logistics_bus=bus,
            messages_count=len(bus.envelopes),
            m5_delivered=True,
            delivery_mode=delivery_mode,
            m5_delivery_status=m5_report.delivery_status,
            m5_report_json_path=m5_json_path,
            m5_report_md_path=m5_md_path,
            m5_boundary_audit=m5_report.boundary_audit.to_dict(),
            general_lab_summary=general_lab_summary,
            conflict_reports=all_conflicts,
            stage_audit=stage_audit,
            envelope_refs=envelope_refs,
        )

    run = run_five_module_pipeline


# ---------------------------------------------------------------------------
# Strictly Post-Hoc Held-Out Grading Bridge
# ---------------------------------------------------------------------------


def _run_held_out_subprocess(assembled_code: str, held_out_suite_ref: str) -> Dict[str, Any]:
    """Execute held-out benchmark script against delivered code in an isolated subprocess."""
    suite_path = Path(held_out_suite_ref)
    if not suite_path.is_file():
        return {"tests_passed": 0, "tests_total": 1, "error": f"Held-out suite not found: {held_out_suite_ref}"}
    with tempfile.TemporaryDirectory(prefix="post_hoc_grade_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        mod_file = tmp_path / "delivered_module.py"
        mod_file.write_text(str(assembled_code or ""), encoding="utf-8")
        runner = tmp_path / "run_grade.py"
        runner.write_text(
            "\n".join(
                [
                    "import json, runpy, sys",
                    f"sys.path.insert(0, {json.dumps(str(tmp_path))})",
                    "import delivered_module",
                    f"ns = runpy.run_path({json.dumps(str(suite_path))}, init_globals={{'delivered_module': delivered_module}})",
                    "if 'GRADE_RESULT' in ns:",
                    "    print('GRADE_JSON:' + json.dumps(ns['GRADE_RESULT']))",
                    "else:",
                    "    tests = [v for k, v in sorted(ns.items()) if k.startswith('test_') and callable(v)]",
                    "    passed = 0",
                    "    for fn in tests:",
                    "        try:",
                    "            fn(delivered_module)",
                    "            passed += 1",
                    "        except TypeError:",
                    "            fn()",
                    "            passed += 1",
                    "        except Exception:",
                    "            pass",
                    "    print('GRADE_JSON:' + json.dumps({'tests_passed': passed, 'tests_total': max(1, len(tests))}))",
                ]
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, str(runner)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        for ln in reversed(proc.stdout.splitlines()):
            if "GRADE_JSON:" in ln:
                return json.loads(ln.split("GRADE_JSON:", 1)[1].strip())
        return {"tests_passed": 0, "tests_total": 1, "error": proc.stderr[-300:] or f"rc={proc.returncode}"}


def grade_post_hoc_held_out(
    delivery_results: Sequence[Dict[str, Any]],
    *,
    held_out_suite_ref: str,
    run_label: str,
    gpu_model: str,
    precision_mode: str,
    tower_submit_fn: Optional[Callable[[str, str], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Grade finalized M5 deliverables strictly post-hoc and return locked 6-column scoreboard metrics."""
    if not str(gpu_model or "").strip():
        raise ValueError("gpu_model must be a non-empty hardware descriptor")
    if not str(precision_mode or "").strip():
        raise ValueError("precision_mode must be a non-empty precision descriptor")

    items = list(delivery_results or ())
    for idx, item in enumerate(items):
        if not bool(item.get("m5_delivered", False)):
            raise RuntimeError(
                f"grade_post_hoc_held_out blocked on item #{idx}: m5_delivered is False (must run strictly after M5 exit)."
            )

    full = 0
    part = 0
    zero = 0
    total_tests_passed = 0
    total_tests_count = 0
    per_task: List[Dict[str, Any]] = []

    for item in items:
        task_id = str(item.get("task_id") or f"task_{len(per_task)}")
        code = str(item.get("assembled_code") or "")
        if not code.strip():
            res = {"tests_passed": 0, "tests_total": 1}
        else:
            try:
                ast.parse(code)
                res = (
                    tower_submit_fn(code, held_out_suite_ref)
                    if tower_submit_fn is not None
                    else _run_held_out_subprocess(code, held_out_suite_ref)
                )
            except SyntaxError:
                res = {"tests_passed": 0, "tests_total": 1}

        t_passed = max(0, int(res.get("tests_passed", 0) or 0))
        t_total = max(1, int(res.get("tests_total", 1) or 1))
        t_passed = min(t_passed, t_total)
        total_tests_passed += t_passed
        total_tests_count += t_total

        if t_passed == t_total:
            bucket = "Full"
            full += 1
        elif t_passed > 0:
            bucket = "Part"
            part += 1
        else:
            bucket = "Zero"
            zero += 1

        per_task.append(
            {
                "task_id": task_id,
                "tests_passed": t_passed,
                "tests_total": t_total,
                "bucket": bucket,
            }
        )

    n = len(items)
    pass_pct = round(100.0 * full / max(1, n), 2)
    pass_rate = round(total_tests_passed / max(1, total_tests_count), 4)
    markdown_table = "\n".join(
        [
            f"- **Hardware**: `{gpu_model}` | **Precision**: `{precision_mode}`",
            "",
            "| Run | N | Pass % | Full | Part | Zero |",
            "| --- | --- | --- | --- | --- | --- |",
            f"| {run_label} | {n} | {pass_pct:.2f}% | {full} | {part} | {zero} |",
        ]
    )

    return {
        "run_label": run_label,
        "n": n,
        "passed": total_tests_passed,
        "total": total_tests_count,
        "pass_rate": pass_rate,
        "pass_pct": pass_pct,
        "full": full,
        "part": part,
        "zero": zero,
        "gpu_model": gpu_model,
        "precision_mode": precision_mode,
        "markdown_table": markdown_table,
        "per_task": per_task,
    }


__all__ = [
    "FiveModuleMindResult",
    "FiveModulePyramidMind",
    "grade_post_hoc_held_out",
]
