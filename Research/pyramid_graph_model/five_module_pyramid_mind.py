"""Phase 4 Five-Module Pyramid Mind (`M5FinalDeliveryModule` + `FiveModulePyramidMind`).

Orchestrates:
  1. `M1InputAnalysisModule.analyze` (`@rcg/glossary` scan + templated 5-stage Trinity Pyramid)
  2. `M2OperationsCoordinatingModule.plan_and_dispatch` (`coder_liaison` + `lab_liaison`,
     hidden ETA gated at `g=0.0`)
  3. `M3ATwoPassOntologyPyramid.run` (Pass 1 coarse-to-fine + dense sub-pyramids ->
     Pass 2 collapse + `co-node` contract lock -> RCG 1 PlanPlan tree + RCG 2 handles)
  4. Bottom-up waves: for each `20-40`-line node from atomic `in_file: true` leaves through
     intermediate `super_node` composers up to root, synthesize via `M3BTodoDepthPyramid`
     and immediately verify/repair via `PerNodeLabVerifier` (`monolithic_debug_calls == 0`)
  5. Root-gated `M5FinalDeliveryModule`: wakes `M2` `output_liaison`, runs `LosslessTrinity`
     Global-Up/Down summary, and packages the final verified bottom-up module.

Strict PlanPlan lexical purity: uses ONLY `super_node`, `node`, `sub_node`, `co-node`.
"""

from __future__ import annotations

import ast
import json
import os
import re
import sys
import textwrap
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
_RESEARCH_DIR = Path(os.path.dirname(str(_THIS_DIR)))
_REPO_ROOT = Path(os.path.dirname(str(_RESEARCH_DIR)))
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Research.proto_graph_model.m4_lab_toolset import M4LabToolset, localize_failing_symbols
from Research.pyramid_graph_model.lossless_trinity_pyramid import (
    LosslessTrinity,
    M1InputAnalysisModule,
    M2OperationsCoordinatingModule,
)
from Research.pyramid_graph_model.mind_logistics import (
    MODULE_M1,
    MODULE_M2,
    MODULE_M3,
    MODULE_M4,
    MODULE_M5,
    MODULE_MINDSEYE,
    MindLogisticsBus,
    strip_eta_from_payload,
    strip_eta_from_text,
)
from Research.pyramid_graph_model.m3a_two_pass_ontology_pyramid import (
    M3ATwoPassOntologyPyramid,
    OntologyNodeSpec,
    TwoPassExpansionStats,
    TwoPassOntologyResult,
    _atomic_write_json,
    _slugify,
    rehydrate_ontology_result,
    sanitize_planplan_text,
)
from Research.pyramid_graph_model.m3b_todo_depth_pyramid import (
    MAX_ISOLATED_NODE_LINES,
    M3BTodoDepthPyramid,
    _prune_redefined_dependencies,
)
from Research.pyramid_graph_model.m3c_test_author_pyramid import M3CTestAuthorPyramid
from Research.pyramid_graph_model.m5_delivery_report import M5DeliveryReportGenerator
from Research.pyramid_graph_model.per_node_lab_verifier import (
    NodeVerificationOutcome,
    PerNodeLabVerifier,
    _invoke_node_checks,
    _parse_check_progress,
    select_repair_target_respecting_shield,
    synthesize_spec_driven_leaf_check,
)
from Research.pyramid_graph_model.rcg_input_certainty import (
    MultiAxisInputCertainty,
    format_certainty_annotated_statement,
)
from Research.pyramid_graph_model.test_zero_task_leaks import assert_zero_task_leaks
from Research.pyramid_graph_model.two_rcg_bridge import TwoRCGBridge


@dataclass
class M5DeliveryPackage:
    """Root-gated final packaged deliverable produced by `M5FinalDeliveryModule`."""

    root_name: str
    assembled_code: str
    verified_symbols: List[str]
    summary_apex_latent_id: str
    telemetry: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FiveModuleMindResult:
    """End-to-end execution result of `FiveModulePyramidMind.run`."""

    m1_result: Dict[str, Any]
    m2_dispatch: Dict[str, Any]
    ontology_result: TwoPassOntologyResult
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


def _extract_ast_signature_stubs(code_str: str) -> Dict[str, str]:
    """Extract exact verified `def`/`class` signature headers from an AST-valid code block."""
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


def _latent_id_of(handle: Any) -> str:
    if isinstance(handle, dict):
        return str(handle.get("latent_id") or handle.get("id") or "")
    return str(getattr(handle, "latent_id", None) or getattr(handle, "id", None) or "")


def _resolve_node_m3c_sections(
    target_node: Any,
    nodes_by_id: Dict[str, Any],
    *,
    m1_apex_id: str = "",
) -> Tuple[List[str], List[str]]:
    """Resolve node-scoped M3C section latent handles and summaries without raw M1 chunk fan-out."""
    sub_lids: List[str] = []
    sub_summaries: List[str] = []
    seen_lids: Set[str] = set()
    for cid in getattr(target_node, "sub_node_ids", None) or ():
        sub = nodes_by_id.get(cid)
        if sub is None:
            continue
        sub_kind = str(getattr(sub, "kind", "") or "").strip().lower()
        sub_meta = getattr(sub, "metadata", None)
        sub_oop_role = (
            str(sub_meta.get("oop_role") or "").strip().lower()
            if isinstance(sub_meta, dict)
            else ""
        )
        if sub_kind == "exception" or sub_oop_role == "component_class":
            continue
        sub_lid = str(getattr(sub, "latent_id", "") or "").strip()
        if not sub_lid or sub_lid in seen_lids:
            continue
        seen_lids.add(sub_lid)
        sub_lids.append(sub_lid)
        sub_name = str(getattr(sub, "name", "") or "").strip()
        sub_desc = str(
            getattr(sub, "summary", "") or getattr(sub, "definition", "") or ""
        ).strip()
        sub_summaries.append(f"{sub_name}: {sub_desc}".strip(": "))
    if len(sub_lids) >= 2:
        return sub_lids, sub_summaries
    target_lid = str(getattr(target_node, "latent_id", "") or "").strip()
    if target_lid:
        return [target_lid], []
    apex = str(m1_apex_id or "").strip()
    return ([apex], []) if apex else ([], [])


def _assemble_bottom_up_code(
    wave_order_ids: Sequence[str],
    code_by_id: Dict[str, str],
    nodes_by_id: Optional[Dict[str, Any]] = None,
) -> str:
    """Combine verified bottom-up node implementations without duplicate top-level defs."""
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

    future_lines: List[str] = []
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
            if ft and ft not in future_lines:
                future_lines.append(ft)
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
    if future_lines:
        header_parts.append("\n".join(future_lines))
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


class M5FinalDeliveryModule:
    """Root-gated M5 Final Delivery packager using Global-Up/Down `LosslessTrinity`."""

    def __init__(self, section_size: int = 480, recurrent_steps: int = 2) -> None:
        self.trinity = LosslessTrinity(
            "final_delivery",
            section_size=section_size,
            local_depth=0,
            pyramid_basis="2d",
            recurrent_steps=recurrent_steps,
        )

    def deliver(
        self,
        *,
        root_name: str,
        assembled_code: str,
        required_symbols: Sequence[str],
        root_verified: bool,
        monolithic_debug_calls: int,
        backend: Any,
        node_outcomes: Dict[str, NodeVerificationOutcome],
        bridge: Optional[TwoRCGBridge] = None,
        conflict_reports: Sequence[Dict[str, Any]] = (),
    ) -> M5DeliveryPackage:
        """Package final verified module ONLY when root verification passed with zero monolithic debug."""
        if not root_verified:
            raise RuntimeError(
                f"M5FinalDeliveryModule blocked: root {root_name!r} has not passed verification."
            )
        if monolithic_debug_calls > 0:
            raise RuntimeError(
                f"M5FinalDeliveryModule blocked: monolithic_debug_calls={monolithic_debug_calls} > 0."
            )
        try:
            tree = ast.parse(assembled_code)
        except SyntaxError as exc:
            raise RuntimeError(f"M5FinalDeliveryModule blocked: SyntaxError in assembled code: {exc}") from exc

        defined = {
            n.name
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        missing = [s for s in required_symbols if s not in defined]
        if missing:
            raise RuntimeError(f"M5FinalDeliveryModule blocked: missing required symbols {missing}")

        conflict_list = [
            c.to_dict() if hasattr(c, "to_dict") else dict(c)
            for c in (conflict_reports or ())
        ]
        summary_txt = sanitize_planplan_text(
            f"Final verified delivery for {root_name}: symbols={sorted(defined)}, "
            f"components={len(node_outcomes)}, repairs={sum(o.repair_rounds_used for o in node_outcomes.values())}"
        )
        context_txt = sanitize_planplan_text(
            f"Final verified delivery for {root_name} with {len(defined)} verified symbol(s)."
        )
        trinity_out = self.trinity.step(
            assembled_code,
            backend,
            state_text=summary_txt,
            context_text=context_txt,
            bridge=bridge,
        )
        apex = trinity_out["apex_handle"]
        apex_lid = str(apex.get("latent_id") if isinstance(apex, dict) else getattr(apex, "latent_id", ""))
        return M5DeliveryPackage(
            root_name=root_name,
            assembled_code=assembled_code,
            verified_symbols=sorted(defined),
            summary_apex_latent_id=apex_lid,
            telemetry={
                "delivery_mode": "verified_full",
                "total_nodes_verified": len(node_outcomes),
                "total_repairs": sum(o.repair_rounds_used for o in node_outcomes.values()),
                "focal_3d_escalations": sum(o.focal_3d_escalations for o in node_outcomes.values()),
                "monolithic_debug_calls": monolithic_debug_calls,
                "conflict_reports": conflict_list,
            },
        )

    def deliver_solved_vs_open(
        self,
        *,
        root_name: str,
        assembled_code: str,
        required_symbols: Sequence[str],
        backend: Any,
        node_outcomes: Dict[str, NodeVerificationOutcome],
        escalation_reason: str = "",
        bridge: Optional[TwoRCGBridge] = None,
        conflict_reports: Sequence[Dict[str, Any]] = (),
    ) -> M5DeliveryPackage:
        """Package a transparent Solved-vs-Open escalation report when full root verification is not yet achieved."""
        solved_symbols = sorted(o.symbol_name for o in node_outcomes.values() if o.passed)
        open_symbols = sorted(o.symbol_name for o in node_outcomes.values() if not o.passed)
        for req in required_symbols:
            if req not in solved_symbols and req not in open_symbols:
                open_symbols.append(str(req))
        open_symbols = sorted(dict.fromkeys(open_symbols))

        open_reports = {
            o.symbol_name: str(o.report or "")[:240]
            for o in node_outcomes.values()
            if not o.passed
        }
        conflict_list = [
            c.to_dict() if hasattr(c, "to_dict") else dict(c)
            for c in (conflict_reports or ())
        ]
        summary_txt = sanitize_planplan_text(
            f"Solved-vs-Open escalation report for {root_name}: "
            f"solved={solved_symbols}, open={open_symbols}, reason={escalation_reason[:160]}"
        )
        context_txt = sanitize_planplan_text(
            f"Escalation report for {root_name}: {len(solved_symbols)} verified, {len(open_symbols)} still open."
        )
        step_text = assembled_code.strip() or summary_txt
        trinity_out = self.trinity.step(
            step_text,
            backend,
            state_text=summary_txt,
            context_text=context_txt,
            bridge=bridge,
        )
        apex = trinity_out["apex_handle"]
        apex_lid = str(apex.get("latent_id") if isinstance(apex, dict) else getattr(apex, "latent_id", ""))
        return M5DeliveryPackage(
            root_name=root_name,
            assembled_code=assembled_code,
            verified_symbols=solved_symbols,
            summary_apex_latent_id=apex_lid,
            telemetry={
                "delivery_mode": "solved_vs_open_escalation",
                "solved_symbols": solved_symbols,
                "open_symbols": open_symbols,
                "open_reports": open_reports,
                "escalation_reason": escalation_reason,
                "total_nodes_verified": len(solved_symbols),
                "total_nodes_open": len(open_symbols),
                "total_repairs": sum(o.repair_rounds_used for o in node_outcomes.values()),
                "focal_3d_escalations": sum(o.focal_3d_escalations for o in node_outcomes.values()),
                "conflict_reports": conflict_list,
            },
        )


class FiveModulePyramidMind:
    """Unified 5-Module Cognitive Architecture (`M1 -> M2 -> M3A -> [M3B <-> M4] -> M5`)."""

    def __init__(
        self,
        *,
        backend: Any,
        bridge: TwoRCGBridge,
        m1: Optional[M1InputAnalysisModule] = None,
        m2: Optional[M2OperationsCoordinatingModule] = None,
        m3a: Optional[M3ATwoPassOntologyPyramid] = None,
        m3b: Optional[M3BTodoDepthPyramid] = None,
        m3c: Optional[M3CTestAuthorPyramid] = None,
        m4_lab: Optional[M4LabToolset] = None,
        verifier: Optional[PerNodeLabVerifier] = None,
        m5: Optional[M5FinalDeliveryModule] = None,
    ) -> None:
        self.backend = backend
        self.bridge = bridge
        self.m1 = m1 if m1 is not None else M1InputAnalysisModule(section_size=360, local_depth=1, recurrent_steps=2)
        self.m2 = m2 if m2 is not None else M2OperationsCoordinatingModule(liaison_local_depth=0)
        self.m3a = (
            m3a
            if m3a is not None
            else M3ATwoPassOntologyPyramid(backend, rcg_circuit=bridge.circuit, rcg_bridge=bridge, recurrent_steps=2)
        )
        self.m3b = m3b if m3b is not None else M3BTodoDepthPyramid(recurrent_steps=2)
        self.m3c = m3c if m3c is not None else M3CTestAuthorPyramid(recurrent_steps=2)
        self.m4_lab = m4_lab if m4_lab is not None else M4LabToolset(circuit=bridge.circuit)
        self.verifier = verifier if verifier is not None else PerNodeLabVerifier(m3c_author=self.m3c)
        self.m5 = m5 if m5 is not None else M5FinalDeliveryModule()
        self.logistics_bus: Optional[MindLogisticsBus] = None

    def run(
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
        """Execute full `M1 -> M2 -> M3A -> [M3B <-> M4 bottom-up waves] -> M5` pipeline with stage checkpoints."""
        import hashlib
        from types import SimpleNamespace
        from Research.pyramid_graph_model.lossless_trinity_pyramid import LosslessPyramidResult

        import time
        assert_zero_task_leaks()
        run_t0 = time.monotonic()
        if hasattr(self.bridge, "register_self_mind_subgraph"):
            self.bridge.register_self_mind_subgraph(backend=self.backend)
        checks_map = dict(node_checks_map or {})
        examples_map = dict(worked_examples_by_symbol or {})
        spec_sha256 = hashlib.sha256(str(task_spec or "").encode("utf-8")).hexdigest()

        stages_dir: Optional[Path] = None
        if stage_checkpoint_dir is not None:
            stages_dir = Path(stage_checkpoint_dir)
        else:
            vault_dir = getattr(getattr(self.bridge, "vault", None), "vault_dir", None)
            if vault_dir is not None:
                stages_dir = Path(vault_dir).parent / "stages"

        valid_stages = {None, "m1_input", "m2_coord", "m3a_pass1", "m3a_pass2", "waves"}
        if resume_from_stage not in valid_stages:
            raise ValueError(f"Unsupported resume_from_stage={resume_from_stage!r}")
        valid_stop_after = {"m1_input", "m2_coord", "m3a", "full"}
        if stop_after not in valid_stop_after:
            raise ValueError(f"Unsupported stop_after={stop_after!r}; expected one of {sorted(valid_stop_after)}")

        self.logistics_bus = MindLogisticsBus()
        eff_run_dir: Optional[Path] = None
        if run_dir is not None:
            eff_run_dir = Path(run_dir)
        elif stages_dir is not None:
            eff_run_dir = stages_dir.parent
        elif planplan_out_dir is not None:
            eff_run_dir = Path(planplan_out_dir).parent

        def _empty_ontology_result() -> TwoPassOntologyResult:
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

        def _export_stage_artifacts(
            *,
            m1_data: Optional[Dict[str, Any]] = None,
            ont_data: Optional[TwoPassOntologyResult] = None,
        ) -> None:
            if eff_run_dir is None or self.logistics_bus is None:
                return
            eff_run_dir.mkdir(parents=True, exist_ok=True)
            self.logistics_bus.export_transcript(eff_run_dir)
            if m1_data is not None:
                svc_d = (m1_data.get("core_results") or {}).get("service")
                overview_doc = {
                    "task_spec_chars": int(m1_data.get("task_spec_chars") or len(str(task_spec or ""))),
                    "task_spec_sha256": spec_sha256,
                    "cache_hit": bool(m1_data.get("cache_hit", False)),
                    "sections_count": len(getattr(svc_d, "sections", None) or []),
                    "overview": dict(m1_data.get("overview") or {}),
                    "concept_nodes": list(m1_data.get("concept_nodes") or []),
                    "input_certainty": dict(m1_data.get("input_certainty") or {}),
                    "scan": dict(m1_data.get("scan") or {}),
                    "rcg1_plan_path": m1_data.get("rcg1_plan_path"),
                    "worked_examples_by_symbol": dict(m1_data.get("worked_examples_by_symbol") or {}),
                    "data_artifacts": list(m1_data.get("data_artifacts") or []),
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
                        "inputs": list(n.inputs or []),
                        "outputs": list(n.outputs or []),
                        "dependencies": list(n.dependencies or []),
                        "co_node_contracts": dict(n.co_node_contracts or {}),
                        "summary": n.summary,
                        "sub_node_ids": list(n.sub_node_ids or []),
                    }
                    for nid, n in ont_data.nodes.items()
                ]
                non_blank_contracts = sum(
                    1
                    for item in planned_nodes
                    if (
                        bool(str(item["signature"]).strip())
                        or bool(item["co_node_contracts"])
                        or (bool(item["inputs"]) and bool(item["outputs"]))
                    )
                )
                plan_doc = {
                    "root_id": ont_data.root_id,
                    "total_nodes_count": len(planned_nodes),
                    "non_blank_contracts_count": non_blank_contracts,
                    "nodes": planned_nodes,
                }
                _atomic_write_json(eff_run_dir / "stage_03_m3a_plan.json", plan_doc)

        def _adjudicate_and_apply_proposals(updates: Sequence[Dict[str, Any]]) -> None:
            for prop in list(self.logistics_bus.proposals):
                if prop.status != "pending":
                    continue
                if prop.action == "verify_and_clear" and prop.proposer not in (MODULE_M4, MODULE_MINDSEYE):
                    self.logistics_bus.adjudicate_proposal(
                        prop.proposal_id,
                        approved=False,
                        note=f"Rejected unauthorized verify_and_clear from {prop.proposer}.",
                    )
                else:
                    self.logistics_bus.adjudicate_proposal(
                        prop.proposal_id,
                        approved=True,
                        note="Approved by Shared Memory Custodian (MindsEye).",
                    )
            for upd in updates:
                nid = str(upd.get("node_id") or "").strip()
                if not nid or self.m3a.get_node(nid) is None:
                    continue
                verified_flag = bool(upd.get("verified", False))
                self.m3a.apply_verdict_proposal(
                    {
                        "node_id": nid,
                        "status": "solved" if verified_flag else "falsified",
                        "certainty": float(upd.get("certainty_u", 0.5)),
                        "verified_rung0": verified_flag,
                        "callable_profiles": list(upd.get("callable_profiles") or []),
                        "negative_constraints": list(upd.get("negative_constraints") or []),
                        "diagnoses": list(upd.get("diagnoses") or []),
                        "failure_witnesses": list(upd.get("failure_witnesses") or []),
                        "solver_proven_solution": bool(upd.get("solver_proven", False)),
                        "winning_solver": str(upd.get("winning_solver") or ""),
                        "pool_passed": int(upd.get("pool_passed", 0)),
                        "pool_total": int(upd.get("pool_total", 0)),
                        "approved_by": MODULE_MINDSEYE,
                    }
                )

        def _emit(stage: str, payload: Dict[str, Any]) -> None:
            if progress_callback is not None:
                progress_callback(stage, payload)

        def _register_handle_stubs(lids: Sequence[str], handle_sigs: Dict[str, List[float]]) -> None:
            local_h = getattr(self.backend, "local_handles", None)
            if not isinstance(local_h, dict):
                return
            for lid in lids:
                if not lid or lid in local_h:
                    continue
                sig = [float(x) for x in (handle_sigs.get(lid) or [0.0] * 64)]
                local_h[lid] = SimpleNamespace(
                    latent_id=lid,
                    shape=(1, 1),
                    sig64=sig,
                    top_tokens=[],
                    elapsed_ms=0.0,
                    role="stage_ckpt_stub",
                    source_text="",
                    to_dict=lambda _lid=lid, _sig=sig: {
                        "latent_id": _lid,
                        "shape": [1, 1],
                        "sig64": list(_sig),
                        "top_tokens": [],
                        "elapsed_ms": 0.0,
                        "role": "stage_ckpt_stub",
                    },
                )

        verified_live_lids: Set[str] = set()
        _is_remote_backend = any(
            hasattr(obj, "api_url") or hasattr(obj, "_client")
            for obj in (self.backend, getattr(self.backend, "_inner", None))
            if obj is not None
        )

        def _is_handle_live_on_backend(lid: str) -> bool:
            if not lid:
                return False
            if lid in verified_live_lids:
                return True
            if not _is_remote_backend:
                local_h = getattr(self.backend, "local_handles", None)
                store = getattr(self.backend, "latent_store", None)
                if (isinstance(local_h, dict) and lid in local_h) or (isinstance(store, dict) and lid in store):
                    return True
            if hasattr(self.backend, "inspect"):
                try:
                    info = self.backend.inspect(lid, max_tokens=16)
                    if isinstance(info, dict) and info.get("latent_id") == lid:
                        verified_live_lids.add(lid)
                        return True
                except Exception:
                    return False
            return False

        # 1. M1 Input Analysis (checkpoint + mid-flow resume)
        m1_ckpt_path = (stages_dir / "stage_01_m1.json") if stages_dir is not None else None
        m1_kv_path = (stages_dir / "stage_01_m1_kv.json") if stages_dir is not None else None
        p2_ckpt_path = (stages_dir / "stage_03b_m3a_pass2.json") if stages_dir is not None else None
        p2_kv_path = (stages_dir / "stage_03b_m3a_pass2_kv.json") if stages_dir is not None else None
        m1_res: Optional[Dict[str, Any]] = None
        svc_pyr: Any = None
        if (
            resume_from_stage in ("m1_input", "m2_coord", "m3a_pass1", "m3a_pass2", "waves")
            and m1_ckpt_path is not None
            and m1_ckpt_path.is_file()
        ):
            m1_saved = json.loads(m1_ckpt_path.read_text(encoding="utf-8"))
            if str(m1_saved.get("spec_sha256", "")) == spec_sha256:
                apex_lid = str(m1_saved.get("apex_latent_id") or "")
                all_saved_lids = [apex_lid] + list(m1_saved.get("leaf_latent_ids") or []) + list(m1_saved.get("section_latent_ids") or [])
                for tier in (m1_saved.get("global_up_latent_ids") or []):
                    all_saved_lids.extend(tier)
                for tier in (m1_saved.get("global_down_latent_ids") or []):
                    all_saved_lids.extend(tier)
                sec_saved_lids = list(m1_saved.get("section_latent_ids") or [])
                live_ok = _is_handle_live_on_backend(apex_lid)
                if not live_ok and m1_kv_path is not None and m1_kv_path.is_file() and hasattr(self.backend, "import_handles_snapshot"):
                    try:
                        imp = self.backend.import_handles_snapshot(json.loads(m1_kv_path.read_text(encoding="utf-8")))
                        if imp and not _is_remote_backend:
                            live_ok = True
                        elif imp:
                            live_ok = _is_handle_live_on_backend(apex_lid)
                    except Exception:
                        live_ok = False
                if live_ok and sec_saved_lids and resume_from_stage in ("m3a_pass2", "waves"):
                    live_ok = all(_is_handle_live_on_backend(slid) for slid in sec_saved_lids[:3])
                if live_ok:
                    saved_sigs = {
                        str(k): [float(v) for v in vs]
                        for k, vs in (m1_saved.get("handle_sigs") or {}).items()
                    }
                    _register_handle_stubs(all_saved_lids, saved_sigs)

                    def _stub_obj(lid: str) -> Any:
                        sig = saved_sigs.get(lid, [0.0] * 64)
                        return SimpleNamespace(latent_id=lid, sig64=sig)

                    svc_pyr = LosslessPyramidResult(
                        sections=list(m1_saved.get("sections") or []),
                        templated_sections=list(m1_saved.get("templated_sections") or m1_saved.get("sections") or []),
                        basis=str(m1_saved.get("basis") or "2d"),
                        local_depth_used=int(m1_saved.get("local_depth_used", 1)),
                        global_depth_used=int(m1_saved.get("global_depth_used", 0)),
                        section_handles=[_stub_obj(lid) for lid in (m1_saved.get("section_latent_ids") or [])],
                        local_up_layers=[],
                        global_up_layers=[[_stub_obj(lid) for lid in t] for t in (m1_saved.get("global_up_latent_ids") or [])],
                        global_down_layers=[[_stub_obj(lid) for lid in t] for t in (m1_saved.get("global_down_latent_ids") or [])],
                        local_down_layers=[],
                        apex_handle=_stub_obj(apex_lid),
                        leaf_handles=[_stub_obj(lid) for lid in (m1_saved.get("leaf_latent_ids") or [])],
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
                        "concept_nodes": list(m1_saved.get("concept_nodes") or []),
                        "input_certainty": dict(m1_saved.get("input_certainty") or {}),
                        "worked_examples_by_symbol": dict(m1_saved.get("worked_examples_by_symbol") or {}),
                        "data_artifacts": list(m1_saved.get("data_artifacts") or []),
                    }
                elif (
                    resume_from_stage in ("m3a_pass2", "waves")
                    and p2_ckpt_path is not None
                    and p2_ckpt_path.is_file()
                ):
                    sections_saved = list(m1_saved.get("sections") or [])
                    rehydrate_texts = [str(task_spec or "")] + [
                        str(sec.get("text", "") if isinstance(sec, dict) else sec)
                        for sec in sections_saved
                    ]
                    rehydrate_items = [
                        {
                            "text": txt,
                            "tag": "m1.rehydrate.apex" if idx == 0 else f"m1.rehydrate.leaf_{idx - 1}",
                        }
                        for idx, txt in enumerate(rehydrate_texts)
                        if txt or idx == 0
                    ]
                    try:
                        enc_handles = list(self.backend.encode_batch(rehydrate_items, max_vecs=0))
                    except TypeError:
                        enc_handles = list(self.backend.encode_batch(rehydrate_items))

                    def _to_handle_obj(h: Any) -> Any:
                        if not isinstance(h, dict):
                            return h
                        return SimpleNamespace(
                            latent_id=str(h.get("latent_id") or h.get("id") or ""),
                            sig64=[float(x) for x in (h.get("sig64") or [0.0] * 64)],
                        )

                    enc_objs = [_to_handle_obj(h) for h in enc_handles]
                    for _eo in enc_objs:
                        _elid = _latent_id_of(_eo)
                        if _elid:
                            verified_live_lids.add(_elid)
                    apex_h = enc_objs[0]
                    leaf_hs = enc_objs[1:]
                    svc_pyr = LosslessPyramidResult(
                        sections=sections_saved,
                        templated_sections=list(m1_saved.get("templated_sections") or sections_saved),
                        basis=str(m1_saved.get("basis") or "2d"),
                        local_depth_used=int(m1_saved.get("local_depth_used", 1)),
                        global_depth_used=int(m1_saved.get("global_depth_used", 0)),
                        section_handles=list(leaf_hs),
                        local_up_layers=[],
                        global_up_layers=[],
                        global_down_layers=[],
                        local_down_layers=[],
                        apex_handle=apex_h,
                        leaf_handles=list(leaf_hs),
                    )
                    m1_res = {
                        "cache_hit": True,
                        "rehydrated_grounding_only": True,
                        "scan": dict(m1_saved.get("scan") or {}),
                        "apex_handle": svc_pyr.apex_handle,
                        "leaf_handles": list(svc_pyr.leaf_handles),
                        "core_results": {"service": svc_pyr},
                        "task_spec_full": str(task_spec or ""),
                        "task_spec_chars": len(str(task_spec or "")),
                        "overview": dict(m1_saved.get("overview") or {}),
                        "concept_nodes": list(m1_saved.get("concept_nodes") or []),
                        "input_certainty": dict(m1_saved.get("input_certainty") or {}),
                        "worked_examples_by_symbol": dict(m1_saved.get("worked_examples_by_symbol") or {}),
                        "data_artifacts": list(m1_saved.get("data_artifacts") or []),
                    }
                    rehydrated_lids = [lid for lid in [_latent_id_of(apex_h), *[_latent_id_of(lh) for lh in leaf_hs]] if lid]
                    if m1_kv_path is not None and rehydrated_lids and hasattr(self.backend, "export_handles_snapshot"):
                        try:
                            snap = self.backend.export_handles_snapshot(rehydrated_lids)
                            _atomic_write_json(m1_kv_path, snap)
                        except Exception:
                            pass

        if m1_res is None:
            m1_res = self.m1.analyze(task_spec, self.backend, self.bridge, logistics_bus=self.logistics_bus)
            svc_pyr = m1_res["core_results"]["service"]
            if m1_ckpt_path is not None:
                m1_handle_sigs: Dict[str, List[float]] = {}
                all_objs = [getattr(svc_pyr, "apex_handle", None)] + list(getattr(svc_pyr, "leaf_handles", None) or []) + list(getattr(svc_pyr, "section_handles", None) or [])
                for tier in (getattr(svc_pyr, "global_up_layers", None) or []):
                    all_objs.extend(tier)
                for tier in (getattr(svc_pyr, "global_down_layers", None) or []):
                    all_objs.extend(tier)
                all_lids_seen: List[str] = []
                for hobj in all_objs:
                    lid = _latent_id_of(hobj)
                    if lid:
                        if lid not in all_lids_seen:
                            all_lids_seen.append(lid)
                        sig_v = getattr(hobj, "sig64", None)
                        if sig_v:
                            m1_handle_sigs[lid] = [float(x) for x in sig_v]
                _atomic_write_json(
                    m1_ckpt_path,
                    {
                        "spec_sha256": spec_sha256,
                        "task_spec_chars": len(str(task_spec or "")),
                        "apex_latent_id": _latent_id_of(getattr(svc_pyr, "apex_handle", None)),
                        "leaf_latent_ids": [_latent_id_of(lh) for lh in (getattr(svc_pyr, "leaf_handles", None) or []) if _latent_id_of(lh)],
                        "section_latent_ids": [_latent_id_of(sh) for sh in (getattr(svc_pyr, "section_handles", None) or []) if _latent_id_of(sh)],
                        "global_up_latent_ids": [[_latent_id_of(h) for h in t if _latent_id_of(h)] for t in (getattr(svc_pyr, "global_up_layers", None) or [])],
                        "global_down_latent_ids": [[_latent_id_of(h) for h in t if _latent_id_of(h)] for t in (getattr(svc_pyr, "global_down_layers", None) or [])],
                        "sections": list(getattr(svc_pyr, "sections", None) or []),
                        "templated_sections": list(getattr(svc_pyr, "templated_sections", None) or []),
                        "basis": str(getattr(svc_pyr, "basis", "2d")),
                        "local_depth_used": int(getattr(svc_pyr, "local_depth_used", 1)),
                        "global_depth_used": int(getattr(svc_pyr, "global_depth_used", 0)),
                        "handle_sigs": m1_handle_sigs,
                        "scan": m1_res.get("scan", {}),
                        "overview": dict(m1_res.get("overview") or {}),
                        "concept_nodes": list(m1_res.get("concept_nodes") or []),
                        "input_certainty": dict(m1_res.get("input_certainty") or {}),
                        "worked_examples_by_symbol": dict(m1_res.get("worked_examples_by_symbol") or {}),
                        "data_artifacts": list(m1_res.get("data_artifacts") or []),
                    },
                )
                if m1_kv_path is not None and all_lids_seen and hasattr(self.backend, "export_handles_snapshot"):
                    try:
                        snap = self.backend.export_handles_snapshot(all_lids_seen)
                        _atomic_write_json(m1_kv_path, snap)
                    except Exception:
                        pass
        elif not m1_res.get("handoff_message"):
            m1_handoff = self.logistics_bus.route_and_send(
                sender=MODULE_M1,
                candidate_receiver=MODULE_M2,
                kind="m1_handoff",
                rcg_links=["@rcg/input_analysis/overview"],
                payload={
                    "overview": dict(m1_res.get("overview") or {}),
                    "task_spec_chars": len(str(task_spec or "")),
                    "resumed": True,
                },
                plain_summary=(
                    f"Input analysis resumed for {root_name} "
                    f"({len(str(task_spec or ''))} chars preserved)."
                ),
                urgency_llm=0.85,
                section_text=task_spec,
            )
            m1_res["handoff_message"] = m1_handoff.to_dict()

        m1_apex_id = _latent_id_of(getattr(svc_pyr, "apex_handle", None))
        m1_leaf_ids = [
            _latent_id_of(lh)
            for lh in (getattr(svc_pyr, "leaf_handles", None) or [])
            if _latent_id_of(lh)
        ]
        m1_svc = m1_res.get("service_pyramid") or svc_pyr
        m1_section_handles = (
            getattr(m1_svc, "section_handles", None)
            or getattr(m1_svc, "leaf_handles", None)
            or []
        )
        m1_section_latent_ids = [_latent_id_of(sh) for sh in m1_section_handles if _latent_id_of(sh)]
        if not m1_section_latent_ids and m1_apex_id:
            m1_section_latent_ids = [m1_apex_id]
        m1_spec_sections = [
            str(sec.get("text", "") if isinstance(sec, dict) else sec)
            for sec in (getattr(m1_svc, "sections", None) or ())
            if str(sec.get("text", "") if isinstance(sec, dict) else sec).strip()
        ]
        grounding_latent_ids = [lid for lid in [m1_apex_id, *m1_leaf_ids[:2]] if lid]
        task_spec_full = str(m1_res.get("task_spec_full") or task_spec or "")
        m1_worked_examples = m1_res.get("worked_examples_by_symbol") or {}
        if isinstance(m1_worked_examples, dict):
            for sym_k, ex_list in m1_worked_examples.items():
                sym_name = str(sym_k or "").strip()
                if not sym_name or not ex_list:
                    continue
                if not examples_map.get(sym_name):
                    examples_map[sym_name] = list(ex_list)
        m1_data_artifacts = list(m1_res.get("data_artifacts") or ())
        _emit(
            "m1_done",
            {
                "apex_latent_id": m1_apex_id,
                "leaf_count": len(m1_leaf_ids),
                "resumed": bool(m1_res.get("cache_hit")),
                "task_spec_chars": len(str(task_spec or "")),
                "worked_examples_symbols": sorted(examples_map.keys()),
                "data_artifacts_count": len(m1_data_artifacts),
            },
        )
        _export_stage_artifacts(m1_data=m1_res)
        if stop_after == "m1_input":
            return FiveModuleMindResult(
                m1_result=m1_res,
                m2_dispatch={},
                ontology_result=_empty_ontology_result(),
                node_outcomes={},
                assembled_code="",
                root_verified=False,
                monolithic_debug_calls=0,
                m5_package=None,
                logistics_bus=self.logistics_bus,
                messages_count=len(self.logistics_bus.messages),
                m5_delivered=False,
                delivery_mode="stopped_after:m1_input",
            )

        # 2. M2 Operations Coordinator (coder_liaison + lab_liaison, hidden ETA gated)
        m2_ckpt_path = (stages_dir / "stage_02_m2.json") if stages_dir is not None else None
        if (
            resume_from_stage in ("m2_coord", "m3a_pass1", "m3a_pass2", "waves")
            and m2_ckpt_path is not None
            and m2_ckpt_path.is_file()
        ):
            m2_dispatch = json.loads(m2_ckpt_path.read_text(encoding="utf-8"))
            saved_orders = dict(m2_dispatch.get("work_orders") or {})
            for liaison_name, target_mod in (("coder_liaison", MODULE_M3), ("lab_liaison", MODULE_M4)):
                raw_wo = dict(saved_orders.get(liaison_name) or {"target": target_mod, "title": root_name})
                self.logistics_bus.route_and_send(
                    sender=MODULE_M2,
                    candidate_receiver=target_mod,
                    liaison=liaison_name,
                    kind="work_order",
                    payload=raw_wo,
                    rcg_links=list(raw_wo.get("rcg_handles") or ["@rcg/input_analysis/overview"]),
                    plain_summary=f"Resumed {liaison_name} work order for {root_name}.",
                    urgency_llm=0.9,
                )
        else:
            m2_dispatch = self.m2.plan_and_dispatch(
                m1_res,
                ["coder_liaison", "lab_liaison"],
                self.backend,
                logistics_bus=self.logistics_bus,
                bridge=self.bridge,
            )
            if m2_ckpt_path is not None:
                _atomic_write_json(m2_ckpt_path, m2_dispatch)

        raw_coder_order = dict((m2_dispatch.get("work_orders") or {}).get("coder_liaison") or {})
        clean_coder_order, _ = strip_eta_from_payload(raw_coder_order)
        clean_coder_ctx_raw, _ = strip_eta_from_text(
            sanitize_planplan_text(
                f"Implementation Work Order for {clean_coder_order.get('title', root_name)}: "
                f"goal={clean_coder_order.get('objective', '')}; "
                f"entrypoints={clean_coder_order.get('entrypoints', [])}; "
                f"requirements={clean_coder_order.get('requirements', [])}"
            )
        )
        m2_coder_context = clean_coder_ctx_raw.strip()
        m2_lab_order = dict((m2_dispatch.get("work_orders") or {}).get("lab_liaison") or {})

        _emit(
            "m2_done",
            {
                "chronology_gate_g": m2_dispatch.get("chronology_gate_g"),
                "coder_work_order_keys": sorted(clean_coder_order.keys()),
                "lab_work_order_keys": sorted(m2_lab_order.keys()),
                "messages_count": len(self.logistics_bus.messages),
            },
        )
        _export_stage_artifacts(m1_data=m1_res)
        if stop_after == "m2_coord":
            return FiveModuleMindResult(
                m1_result=m1_res,
                m2_dispatch=m2_dispatch,
                ontology_result=_empty_ontology_result(),
                node_outcomes={},
                assembled_code="",
                root_verified=False,
                monolithic_debug_calls=0,
                m5_package=None,
                logistics_bus=self.logistics_bus,
                messages_count=len(self.logistics_bus.messages),
                m5_delivered=False,
                delivery_mode="stopped_after:m2_coord",
            )

        def _extract_aligned_spec_excerpts(
            target_n: OntologyNodeSpec,
            nodes_map: Optional[Dict[str, OntologyNodeSpec]] = None,
            max_sections: int = 2,
        ) -> List[str]:
            raw_spec = str(task_spec or "").strip()
            if not raw_spec:
                return []
            # Split ONLY on top-level unindented section headers (`DEFINE ...`, `1. ...`, `Section 1`)
            # so nested sub-lists (`   1. OR:`, `   2. AND:`, `   3. NOT:`, `   4. primary:`) stay together!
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
            expanded_text = " ".join(
                [
                    target_n.name.replace("_", " "),
                    sup_name.replace("_", " "),
                    str(target_n.summary or "").replace("_", " "),
                    str(target_n.signature or ""),
                    " ".join(str(x).replace("_", " ") for x in (getattr(target_n, "pass1_origin_ids", None) or [])),
                ]
            ).lower()
            query_terms = {
                tok
                for tok in re.findall(r"[a-z0-9_]+", expanded_text)
                if len(tok) >= 3
            }
            aligned_idxs = set()
            for sid in getattr(target_n, "aligned_section_ids", []) or []:
                m_idx = re.search(r"(\d+)$", str(sid))
                if m_idx:
                    aligned_idxs.add(int(m_idx.group(1)))
            scored: List[Tuple[int, int, str]] = []
            for idx, ch in enumerate(chunks):
                ch_l = ch.lower()
                is_define_line = ch.lstrip().startswith("DEFINE ")
                score = 4 if (target_n.name.lower() in ch_l and not is_define_line) else 0
                score += sum(1 for tok in query_terms if tok in ch_l)
                if not is_define_line and len(ch) >= 240:
                    score += 3
                if idx in aligned_idxs and not is_define_line:
                    score += 2
                scored.append((score, -idx, f"SpecSection {idx + 1}:\n{ch[:2400]}"))
            scored.sort(reverse=True)
            return [item[2] for item in scored[:max_sections]]

        # 3. M3A Two-Pass Ontology Pyramid
        if (
            resume_from_stage in ("m3a_pass2", "waves")
            and p2_ckpt_path is not None
            and p2_ckpt_path.is_file()
        ):
            ont_res = rehydrate_ontology_result(json.loads(p2_ckpt_path.read_text(encoding="utf-8")))
            if (
                p2_kv_path is not None
                and p2_kv_path.is_file()
                and hasattr(self.backend, "import_handles_snapshot")
                and any(
                    not _is_handle_live_on_backend(str(getattr(n, "latent_id", "") or ""))
                    for n in ont_res.nodes.values()
                )
            ):
                try:
                    self.backend.import_handles_snapshot(json.loads(p2_kv_path.read_text(encoding="utf-8")))
                    _register_handle_stubs(
                        [str(n.latent_id) for n in ont_res.nodes.values() if getattr(n, "latent_id", "")],
                        {
                            str(n.latent_id): [float(x) for x in n.sig64]
                            for n in ont_res.nodes.values()
                            if getattr(n, "latent_id", "") and getattr(n, "sig64", None)
                        },
                    )
                except Exception:
                    pass
            stale_nodes = [
                n
                for n in ont_res.nodes.values()
                if not _is_handle_live_on_backend(str(getattr(n, "latent_id", "") or ""))
            ]
            if stale_nodes:
                rehydrate_node_items = []
                for n in stale_nodes:
                    excerpts = _extract_aligned_spec_excerpts(n, ont_res.nodes, max_sections=1)
                    excerpt_txt = excerpts[0][:800] if excerpts else ""
                    rehydrate_node_items.append(
                        {
                            "text": sanitize_planplan_text(
                                f"Component {n.node_id} ({n.kind})\n"
                                f"signature: {n.signature}\n"
                                f"inputs: {json.dumps(n.inputs)}\n"
                                f"outputs: {json.dumps(n.outputs)}\n"
                                f"summary: {n.summary}\n"
                                f"related_contracts: {json.dumps(n.co_node_contracts, sort_keys=True)}\n"
                                f"spec_excerpt: {excerpt_txt}"
                            ),
                            "tag": f"rehydrate:{n.node_id}",
                        }
                    )
                try:
                    rehydrated_handles = list(self.backend.encode_batch(rehydrate_node_items, max_vecs=0))
                except TypeError:
                    rehydrated_handles = list(self.backend.encode_batch(rehydrate_node_items))
                rehydrated_sigs: Dict[str, List[float]] = {}
                rehydrated_node_lids: List[str] = []
                for n, h in zip(stale_nodes, rehydrated_handles):
                    new_lid = _latent_id_of(h)
                    if new_lid:
                        n.latent_id = new_lid
                        verified_live_lids.add(new_lid)
                        rehydrated_node_lids.append(new_lid)
                    new_sig = h.get("sig64") if isinstance(h, dict) else getattr(h, "sig64", None)
                    if new_sig:
                        n.sig64 = [float(x) for x in new_sig]
                        if new_lid:
                            rehydrated_sigs[new_lid] = list(n.sig64)
                _register_handle_stubs(rehydrated_node_lids, rehydrated_sigs)
                if p2_kv_path is not None and hasattr(self.backend, "export_handles_snapshot"):
                    all_node_lids = [str(n.latent_id) for n in ont_res.nodes.values() if getattr(n, "latent_id", "")]
                    if all_node_lids:
                        try:
                            _atomic_write_json(p2_kv_path, self.backend.export_handles_snapshot(all_node_lids))
                        except Exception:
                            pass
            _register_handle_stubs(
                [str(n.latent_id) for n in ont_res.nodes.values() if getattr(n, "latent_id", "")],
                {
                    str(n.latent_id): [float(x) for x in n.sig64]
                    for n in ont_res.nodes.values()
                    if getattr(n, "latent_id", "") and getattr(n, "sig64", None)
                },
            )
            self.m3a.restore_ontology_state(ont_res, register_rcg2=True)
            for n in ont_res.nodes.values():
                if getattr(n, "latent_id", ""):
                    lid_prop = self.logistics_bus.propose_global(
                        proposer=MODULE_MINDSEYE,
                        target_aor="rcg_global",
                        target_node_id=n.node_id,
                        action="sync_latent_id",
                        payload={"node_id": n.node_id, "latent_id": n.latent_id},
                        evidence_links=[f"@rcg/{n.node_id}"],
                        auto_adjudicate=True,
                    )
                    if lid_prop.status == "approved":
                        self.m3a.apply_verdict_proposal(
                            {
                                "node_id": n.node_id,
                                "latent_id": n.latent_id,
                                "approved_by": MODULE_MINDSEYE,
                            }
                        )
                assert getattr(n, "latent_id", ""), f"Node {n.node_id} missing latent_id after rehydration"
                if hasattr(self.backend, "inspect"):
                    assert _is_handle_live_on_backend(n.latent_id), (
                        f"Node {n.node_id} latent_id {n.latent_id} not live on backend"
                    )
                elif isinstance(getattr(self.backend, "local_handles", None), dict):
                    assert n.latent_id in self.backend.local_handles, (
                        f"Node {n.node_id} latent_id {n.latent_id} missing from local_handles"
                    )
            if planplan_out_dir is not None:
                pp_dir = Path(planplan_out_dir)
                expected_non_leaf_dirs = {
                    f"node_{n.addr}_{_slugify(n.name)}"
                    for n in ont_res.nodes.values()
                    if not n.in_file and n.level >= 1
                }
                existing_sub_dirs = {
                    p.name for p in pp_dir.iterdir() if p.is_dir() and p.name.startswith("node_")
                } if pp_dir.is_dir() else set()
                if not pp_dir.exists() or not (pp_dir / "CORE_0.md").is_file() or existing_sub_dirs != expected_non_leaf_dirs:
                    if pp_dir.exists():
                        import shutil
                        for stale_sub in pp_dir.iterdir():
                            if stale_sub.is_dir() and stale_sub.name.startswith("node_"):
                                shutil.rmtree(stale_sub)
                    core_files, check_files = self.m3a._emit_planplan_tree(pp_dir, ont_res.root_id, ont_res.nodes)
                    ont_res.planplan_dir = str(pp_dir)
                    ont_res.core_files = core_files
                    ont_res.check_files = check_files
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
            if p2_kv_path is not None and hasattr(self.backend, "export_handles_snapshot"):
                node_lids = [str(n.latent_id) for n in ont_res.nodes.values() if getattr(n, "latent_id", "")]
                if node_lids:
                    try:
                        _atomic_write_json(p2_kv_path, self.backend.export_handles_snapshot(node_lids))
                    except Exception:
                        pass
        if hasattr(self.bridge, "git_axis"):
            self.bridge.current_commit_sha = self.bridge.git_axis.commit_stage_transition(
                "m3a_done",
                {"root_name": root_name, "final_total_nodes": ont_res.stats.final_total_nodes},
            )
        _emit(
            "m3a_done",
            {
                "final_total_nodes": ont_res.stats.final_total_nodes,
                "final_leaf_nodes": ont_res.stats.final_leaf_nodes,
                "waves": len(ont_res.waves_bottom_up),
            },
        )
        _export_stage_artifacts(m1_data=m1_res, ont_data=ont_res)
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
                logistics_bus=self.logistics_bus,
                messages_count=len(self.logistics_bus.messages),
                m5_delivered=False,
                delivery_mode="stopped_after:m3a",
            )

        # 4. Bottom-Up Wave Synthesis (`M3B`) & Per-Node Verification (`PerNodeLabVerifier`)
        node_outcomes: Dict[str, NodeVerificationOutcome] = {}
        verified_code_by_id: Dict[str, str] = {}
        ordered_ids: List[str] = []
        resplit_done_nids: Set[str] = set()
        child_repair_done_nids: Set[str] = set()
        monolithic_debug_calls = 0
        turns_elapsed = 0
        overrun_escalation: Optional[Dict[str, Any]] = None

        def _collect_one_hop_stubs(
            exclude_nid: str,
            target_node: Optional[OntologyNodeSpec] = None,
        ) -> List[str]:
            stubs: List[str] = []
            seen_s: Set[str] = set()
            live_nodes = self.m3a.list_nodes() or dict(ont_res.nodes)
            t_meta = (getattr(target_node, "metadata", None) or {}) if target_node is not None else {}
            t_role = str(t_meta.get("oop_role") or "").strip() if isinstance(t_meta, dict) else ""
            t_owner = str(t_meta.get("oop_owner_class") or "").strip() if isinstance(t_meta, dict) else ""
            t_comp = str(t_meta.get("oop_component_class") or "").strip() if isinstance(t_meta, dict) else ""
            for prior_id in ordered_ids:
                if prior_id == exclude_nid:
                    continue
                prior_code = verified_code_by_id.get(prior_id, "")
                if not prior_code:
                    continue
                sig_map = _extract_ast_signature_stubs(prior_code)
                prior_spec = live_nodes.get(prior_id) or ont_res.nodes.get(prior_id)
                p_meta = (getattr(prior_spec, "metadata", None) or {}) if prior_spec is not None else {}
                p_role = str(p_meta.get("oop_role") or "").strip() if isinstance(p_meta, dict) else ""
                p_owner = str(p_meta.get("oop_owner_class") or "").strip() if isinstance(p_meta, dict) else ""
                p_mname = str(p_meta.get("oop_method_name") or "").strip() if isinstance(p_meta, dict) else ""
                if p_role == "method" and p_owner:
                    m_key = p_mname or getattr(prior_spec, "name", "")
                    sig_line = sig_map.get(m_key) or next(iter(sig_map.values()), "")
                    if sig_line:
                        if t_role == "method" and t_owner == p_owner:
                            formatted = f"# method of {p_owner} (call via self.{m_key}(...)): {sig_line}"
                        elif t_role == "thin_wrapper" and t_comp == p_owner:
                            formatted = f"# method of {p_owner} (call via comp.{m_key}(...) / {p_owner}.{m_key}(...)): {sig_line}"
                        else:
                            formatted = f"# method of {p_owner}: {sig_line}"
                        if formatted not in seen_s:
                            seen_s.add(formatted)
                            stubs.append(formatted)
                else:
                    for sig_line in sig_map.values():
                        if sig_line not in seen_s:
                            seen_s.add(sig_line)
                            stubs.append(sig_line)
            return stubs

        def _compute_forbidden_unbuilt_ancestors(target_n: OntologyNodeSpec) -> List[str]:
            nodes_map = self.m3a.list_nodes() or dict(ont_res.nodes)
            dep_set = {str(d).strip() for d in (getattr(target_n, "dependencies", None) or []) if str(d).strip()}
            forbidden: List[str] = []
            seen_f: Set[str] = {target_n.name}
            cur_sup_id = getattr(target_n, "super_node_id", None)
            visited_ids: Set[str] = {target_n.node_id}
            while cur_sup_id and cur_sup_id not in visited_ids:
                visited_ids.add(cur_sup_id)
                sup = nodes_map.get(cur_sup_id) or ont_res.nodes.get(cur_sup_id)
                if sup is None:
                    break
                sup_kind = str(getattr(sup, "kind", "") or "").strip().lower()
                if sup_kind not in ("package", "module", "root") and getattr(sup, "super_node_id", None) is not None:
                    if sup.name and sup.name not in seen_f:
                        seen_f.add(sup.name)
                        forbidden.append(sup.name)
                cur_sup_id = getattr(sup, "super_node_id", None)
            for nid, n in nodes_map.items():
                if nid == target_n.node_id or nid in verified_code_by_id:
                    continue
                n_kind = str(getattr(n, "kind", "") or "").strip().lower()
                if n_kind in ("package", "module", "root", "exception", "dataclass"):
                    continue
                n_meta = getattr(n, "metadata", None) or {}
                n_role = str(n_meta.get("oop_role") or "") if isinstance(n_meta, dict) else ""
                is_non_leaf_or_entry = (
                    (not getattr(n, "in_file", True))
                    or bool(getattr(n, "sub_node_ids", None))
                    or n_role == "thin_wrapper"
                )
                if is_non_leaf_or_entry and n.name and n.name not in dep_set and nid not in dep_set and n.name not in seen_f:
                    seen_f.add(n.name)
                    forbidden.append(n.name)
            return forbidden

        def _collect_co_node_specs(target_n: OntologyNodeSpec) -> List[OntologyNodeSpec]:
            live_nodes = self.m3a.list_nodes() or dict(ont_res.nodes)
            by_name = {n.name: n for n in live_nodes.values() if getattr(n, "name", "")}
            cand_keys = (
                list(getattr(target_n, "co_node_ids", None) or [])
                + list((getattr(target_n, "co_node_contracts", None) or {}).keys())
                + list(getattr(target_n, "dependencies", None) or [])
                + list(getattr(target_n, "sub_node_ids", None) or [])
            )
            co_specs: List[OntologyNodeSpec] = []
            seen_co: Set[str] = {target_n.node_id}
            for key in cand_keys:
                k_str = str(key or "").strip()
                if not k_str:
                    continue
                spec_hit = live_nodes.get(k_str) or by_name.get(k_str) or ont_res.nodes.get(k_str)
                if spec_hit is not None and spec_hit.node_id not in seen_co:
                    seen_co.add(spec_hit.node_id)
                    co_specs.append(spec_hit)
            return co_specs

        def _collect_oop_self_scope(
            target_n: OntologyNodeSpec,
            nodes_map: Optional[Dict[str, OntologyNodeSpec]] = None,
        ) -> Tuple[List[str], Optional[str]]:
            meta = getattr(target_n, "metadata", None)
            if not isinstance(meta, dict):
                meta = {}
            owner_cls = str(meta.get("oop_owner_class") or getattr(target_n, "owner_class", "") or "").strip()
            if not owner_cls:
                return [], None
            target_m = str(meta.get("oop_method_name") or getattr(target_n, "name", "") or "").strip() or None
            allowed: List[str] = []
            seen_m: Set[str] = set()
            if target_m:
                seen_m.add(target_m)
                allowed.append(target_m)
            source_nodes = nodes_map if nodes_map is not None else (self.m3a.list_nodes() or dict(ont_res.nodes))
            for n in source_nodes.values():
                n_meta = getattr(n, "metadata", None)
                if not isinstance(n_meta, dict):
                    n_meta = {}
                n_owner = str(n_meta.get("oop_owner_class") or getattr(n, "owner_class", "") or "").strip()
                if n_owner == owner_cls:
                    m_nm = str(n_meta.get("oop_method_name") or getattr(n, "name", "") or "").strip()
                    if m_nm and m_nm not in seen_m:
                        seen_m.add(m_nm)
                        allowed.append(m_nm)
            return allowed, target_m

        def _resolve_check_fn(target_n: OntologyNodeSpec, target_nid: str) -> Optional[Callable[..., Tuple[bool, str]]]:
            cfn = checks_map.get(target_n.name)
            if cfn is None and (target_n.name == root_name or target_nid == ont_res.root_id):
                cfn = root_checks_fn
            if cfn is None and not str(task_spec_full or "").strip() and not examples_map.get(target_n.name):
                allowed_self, target_method = _collect_oop_self_scope(target_n)
                cfn = synthesize_spec_driven_leaf_check(
                    target_n,
                    task_spec_full,
                    run_probe_fn=leaf_probe_runner,
                    allowed_self_methods=allowed_self,
                    target_method_name=target_method,
                )
            return cfn

        def _run_node_synth_and_verify(target_nid: str) -> NodeVerificationOutcome:
            nonlocal turns_elapsed, overrun_escalation
            live_ontology_nodes = self.m3a.list_nodes() or dict(ont_res.nodes)
            target_n: OntologyNodeSpec = live_ontology_nodes.get(target_nid) or ont_res.nodes[target_nid]
            deps_code = _assemble_bottom_up_code(
                [x for x in ordered_ids if x != target_nid],
                verified_code_by_id,
                nodes_by_id=live_ontology_nodes,
            )
            sub_id_candidates: List[str] = list(target_n.sub_node_ids)
            t_meta = getattr(target_n, "metadata", None) or {}
            if isinstance(t_meta, dict) and str(t_meta.get("oop_role") or "").strip() == "thin_wrapper":
                comp_nid = str(t_meta.get("oop_component_class_node_id") or "").strip()
                comp_node = (
                    (live_ontology_nodes.get(comp_nid) or ont_res.nodes.get(comp_nid))
                    if comp_nid
                    else None
                )
                if comp_node is not None:
                    for m_cid in comp_node.sub_node_ids:
                        if m_cid not in sub_id_candidates:
                            sub_id_candidates.append(m_cid)
            direct_subs: List[OntologyNodeSpec] = []
            for cid in sub_id_candidates:
                cnode = live_ontology_nodes.get(cid) or ont_res.nodes.get(cid)
                if cnode is not None:
                    if cid in verified_code_by_id:
                        c_stubs = _extract_ast_signature_stubs(verified_code_by_id[cid])
                        c_meta = getattr(cnode, "metadata", None) or {}
                        c_key = str(c_meta.get("oop_method_name") or cnode.name) if isinstance(c_meta, dict) else cnode.name
                        if c_key in c_stubs:
                            cnode.signature = c_stubs[c_key]
                    direct_subs.append(cnode)
            one_hop_stubs = _collect_one_hop_stubs(target_nid, target_node=target_n)
            co_node_specs = _collect_co_node_specs(target_n)
            synthesized_by_name: Dict[str, str] = {}
            for prior_id in ordered_ids:
                if prior_id == target_nid:
                    continue
                prior_code = verified_code_by_id.get(prior_id, "")
                if not prior_code:
                    continue
                synthesized_by_name[prior_id] = prior_code
                prior_node = live_ontology_nodes.get(prior_id) or ont_res.nodes.get(prior_id)
                if prior_node is not None and prior_node.name:
                    synthesized_by_name[prior_node.name] = prior_code
            node_examples = examples_map.get(target_n.name)
            spec_excerpts = _extract_aligned_spec_excerpts(target_n, live_ontology_nodes, max_sections=2)
            if m2_coder_context:
                spec_excerpts = [m2_coder_context, *spec_excerpts]
            all_other_syms = [
                n.name for n in live_ontology_nodes.values() if n.name != target_n.name
            ] + [str(s) for s in required_symbols if str(s) != target_n.name]
            forbidden_ancestors = _compute_forbidden_unbuilt_ancestors(target_n)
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
                ontology_nodes=live_ontology_nodes,
                synthesized_code=dict(synthesized_by_name),
                forbidden_unbuilt_ancestors=forbidden_ancestors,
            )
            syn_code_clean = (syn_res.code or "").strip()
            if len(syn_code_clean.splitlines()) > self.verifier.max_isolated_lines:
                try:
                    compact_syn = ast.unparse(ast.parse(syn_code_clean)).strip()
                    if len(compact_syn.splitlines()) <= self.verifier.max_isolated_lines:
                        syn_code_clean = compact_syn
                except Exception:
                    pass
            if len(syn_code_clean.splitlines()) > self.verifier.max_isolated_lines:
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
                        report=f"Oversized leaf synthesis ({len(syn_code_clean.splitlines())} > {self.verifier.max_isolated_lines} lines); requesting M3A sub-pyramid resplit.",
                        certainty_u=0.25,
                    )
                    node_outcomes[target_nid] = out_over
                    verified_code_by_id[target_nid] = out_over.code
                    return out_over
                syn_code_clean = stub_fallback.strip()
            check_fn = _resolve_check_fn(target_n, target_nid)
            allowed_self_methods, target_method_name = _collect_oop_self_scope(
                target_n, live_ontology_nodes
            )
            self.logistics_bus.route_and_send(
                sender=MODULE_M3,
                candidate_receiver=MODULE_M4,
                kind="code_handoff",
                rcg_links=[target_nid],
                payload={
                    "node_id": target_nid,
                    "symbol_name": target_n.name,
                    "lines": len(syn_code_clean.splitlines()),
                    "lab_scope": dict(m2_lab_order),
                },
                plain_summary=(
                    f"Builder submitted {target_n.name} ({len(syn_code_clean.splitlines())} lines) "
                    f"to Testing Lab for verification."
                ),
                urgency_llm=0.9,
            )
            node_sec_ids, node_sec_texts = _resolve_node_m3c_sections(
                target_n,
                live_ontology_nodes,
                m1_apex_id=m1_apex_id,
            )
            out = self.verifier.verify_and_repair_node(
                target_n,
                syn_code_clean,
                deps_code,
                check_fn,
                backend=self.backend,
                bridge=self.bridge,
                m3a_engine=self.m3a,
                m3b_engine=self.m3b,
                m4_lab_toolset=self.m4_lab,
                worked_examples=node_examples,
                direct_sub_nodes=direct_subs,
                one_hop_stubs=one_hop_stubs,
                extra_context_sections=spec_excerpts,
                grounding_latent_ids=grounding_latent_ids,
                extra_forbidden_symbols=all_other_syms,
                leaf_probe_runner=leaf_probe_runner,
                task_spec=task_spec_full,
                logistics_bus=self.logistics_bus,
                co_node_specs=co_node_specs,
                m3c_author=self.m3c,
                section_latent_ids=node_sec_ids,
                spec_sections=node_sec_texts,
                forbidden_ancestors=forbidden_ancestors,
                allowed_self_methods=allowed_self_methods,
                target_method_name=target_method_name,
            )
            _adjudicate_and_apply_proposals(out.propose_global_updates)
            turns_elapsed += 1 + int(out.repair_rounds_used)
            self.m2.record_cycle_telemetry(
                turns_elapsed=turns_elapsed,
                snr_delta=1.0 if out.passed else -0.25,
            )
            if not out.passed and overrun_escalation is None:
                solved_now = [o.symbol_name for o in node_outcomes.values() if o.passed]
                open_now = [o.symbol_name for o in node_outcomes.values() if not o.passed] + [target_n.name]
                overrun_escalation = self.m2.check_and_escalate_if_overrun(
                    m1_res,
                    self.backend,
                    turns_elapsed=turns_elapsed,
                    solved_nodes=solved_now,
                    open_nodes=open_now,
                    logistics_bus=self.logistics_bus,
                )
            node_outcomes[target_nid] = out
            verified_code_by_id[target_nid] = out.code
            _emit(
                f"node_verified:{target_n.name}",
                {
                    "node_id": target_nid,
                    "passed": out.passed,
                    "repair_rounds_used": out.repair_rounds_used,
                    "focal_3d_escalations": out.focal_3d_escalations,
                    "lines": len(out.code.splitlines()),
                },
            )
            return out

        resumed_wave_outcomes: Dict[str, NodeVerificationOutcome] = {}
        resumed_wave_files: Dict[str, Path] = {}
        if resume_from_stage == "waves" and stages_dir is not None and stages_dir.is_dir():
            for w_file in sorted(stages_dir.glob("stage_04_wave_*.json")):
                try:
                    w_data = json.loads(w_file.read_text(encoding="utf-8"))
                    od = dict(w_data.get("outcome_dict") or {})
                    if od.get("passed") is not True and not reuse_saved_failed_waves:
                        w_file.unlink(missing_ok=True)
                    elif od.get("node_id"):
                        nid_str = str(od["node_id"])
                        resumed_wave_outcomes[nid_str] = NodeVerificationOutcome(**od)
                        resumed_wave_files[nid_str] = w_file
                except Exception:
                    continue

        def _save_wave_checkpoint(w_idx: int, nid: str, outcome: NodeVerificationOutcome) -> None:
            if stages_dir is None:
                return
            _atomic_write_json(
                stages_dir / f"stage_04_wave_{w_idx}_{_slugify(outcome.symbol_name)}.json",
                {
                    "wave_index": int(w_idx),
                    "node_id": nid,
                    "symbol_name": outcome.symbol_name,
                    "outcome_dict": asdict(outcome),
                    "code": outcome.code,
                },
            )

        def _update_existing_wave_checkpoint(fallback_w_idx: int, nid: str, outcome: NodeVerificationOutcome) -> None:
            if stages_dir is None:
                return
            slug = _slugify(outcome.symbol_name)
            existing = sorted(stages_dir.glob(f"stage_04_wave_*_{slug}.json"))
            for wf in existing:
                try:
                    w_data = json.loads(wf.read_text(encoding="utf-8"))
                    if str(w_data.get("node_id") or "") == nid:
                        _atomic_write_json(
                            wf,
                            {
                                "wave_index": int(w_data.get("wave_index", fallback_w_idx)),
                                "node_id": nid,
                                "symbol_name": outcome.symbol_name,
                                "outcome_dict": asdict(outcome),
                                "code": outcome.code,
                            },
                        )
                        return
                except Exception:
                    continue
            _save_wave_checkpoint(fallback_w_idx, nid, outcome)

        def _attempt_surgical_child_repairs(
            w_idx: int,
            parent_nid: str,
            parent_outcome: NodeVerificationOutcome,
        ) -> NodeVerificationOutcome:
            nonlocal turns_elapsed
            if parent_nid in child_repair_done_nids:
                return parent_outcome
            repairs_map = getattr(parent_outcome, "implicated_child_repairs", None) or {}
            if not repairs_map:
                return parent_outcome
            has_updated_child_code = any(
                isinstance(info, dict) and bool(str(info.get("updated_code") or "").strip())
                for info in repairs_map.values()
            )
            if parent_outcome.passed and not has_updated_child_code:
                return parent_outcome

            child_repair_done_nids.add(parent_nid)
            live_nodes = self.m3a.list_nodes() or dict(ont_res.nodes)
            parent_node = live_nodes.get(parent_nid) or ont_res.nodes[parent_nid]
            any_child_updated = False
            updated_child_names: Set[str] = set()
            caller_evidence = (
                f"Caller `{parent_node.name}` verification report:\n"
                f"{str(parent_outcome.report or '')[:1200]}"
            ).strip()

            for child_nid, info in repairs_map.items():
                if child_nid == parent_nid or child_nid not in verified_code_by_id:
                    continue
                child_node = live_nodes.get(child_nid) or ont_res.nodes.get(child_nid)
                if child_node is None:
                    continue
                if (
                    child_node.kind == "exception"
                    or child_node.name.endswith(("Error", "Exception"))
                    or (
                        isinstance(getattr(child_node, "metadata", None), dict)
                        and str(child_node.metadata.get("oop_role") or "").strip() == "component_class"
                    )
                ):
                    continue

                info_dict = info if isinstance(info, dict) else {}
                child_method_name = str(info_dict.get("method_name") or child_node.name).strip()
                cand_updated = str(info_dict.get("updated_code") or "").strip()
                if cand_updated and not cand_updated.endswith("\n"):
                    cand_updated += "\n"

                child_deps_ids = [x for x in ordered_ids if x != child_nid and x != parent_nid]
                child_deps_code = _assemble_bottom_up_code(
                    child_deps_ids,
                    verified_code_by_id,
                    nodes_by_id=live_nodes,
                )
                child_check_fn = _resolve_check_fn(child_node, child_nid)
                child_allowed_self, child_target_method = _collect_oop_self_scope(child_node, live_nodes)
                child_subs = [live_nodes[scid] for scid in child_node.sub_node_ids if scid in live_nodes]
                child_co_specs = _collect_co_node_specs(child_node)
                child_forbidden_anc = _compute_forbidden_unbuilt_ancestors(child_node)
                child_sec_ids, child_sec_texts = _resolve_node_m3c_sections(
                    child_node,
                    live_nodes,
                    m1_apex_id=m1_apex_id,
                )
                child_spec_excerpts = _extract_aligned_spec_excerpts(child_node, live_nodes, max_sections=2)
                if m2_coder_context:
                    child_spec_excerpts = [m2_coder_context, *child_spec_excerpts]

                promoted_child_out: Optional[NodeVerificationOutcome] = None
                if cand_updated and len(cand_updated.splitlines()) <= self.verifier.max_isolated_lines:
                    c_verdict = self.verifier.verify_node(
                        child_node,
                        cand_updated,
                        child_deps_code,
                        child_check_fn,
                        m4_lab_toolset=self.m4_lab,
                        bridge=self.bridge,
                        worked_examples=examples_map.get(child_node.name),
                        direct_sub_nodes=child_subs,
                        task_spec=task_spec_full,
                        backend=self.backend,
                        co_node_specs=child_co_specs,
                        grounding_latent_ids=grounding_latent_ids,
                        leaf_probe_runner=leaf_probe_runner,
                        logistics_bus=self.logistics_bus,
                        m3c_author=self.m3c,
                        section_latent_ids=child_sec_ids,
                        spec_sections=child_sec_texts,
                        forbidden_ancestors=child_forbidden_anc,
                        allowed_self_methods=child_allowed_self,
                        target_method_name=child_target_method,
                    )
                    _adjudicate_and_apply_proposals(c_verdict.propose_global_updates)
                    turns_elapsed += 1
                    if c_verdict.passed:
                        prior_c = node_outcomes.get(child_nid)
                        promoted_child_out = NodeVerificationOutcome(
                            node_id=child_nid,
                            symbol_name=child_node.name,
                            passed=True,
                            code=cand_updated,
                            repair_rounds_used=(prior_c.repair_rounds_used if prior_c is not None else 0) + 1,
                            focal_3d_escalations=prior_c.focal_3d_escalations if prior_c is not None else 0,
                            copy_inertia_strikes=prior_c.copy_inertia_strikes if prior_c is not None else 0,
                            callable_profiles=list(c_verdict.callable_profiles),
                            negative_constraints=list(c_verdict.negative_constraints),
                            belief_revision=dict(c_verdict.belief_revision),
                            report=c_verdict.report,
                            certainty_u=c_verdict.certainty_u,
                            propose_global_updates=list(c_verdict.propose_global_updates),
                            outbound_messages=[c_verdict.outbound_message] if c_verdict.outbound_message else [],
                        )

                if promoted_child_out is None:
                    child_rep_out = self.verifier.verify_and_repair_node(
                        child_node,
                        verified_code_by_id[child_nid],
                        child_deps_code,
                        child_check_fn,
                        backend=self.backend,
                        bridge=self.bridge,
                        m3a_engine=self.m3a,
                        m3b_engine=self.m3b,
                        m4_lab_toolset=self.m4_lab,
                        worked_examples=examples_map.get(child_node.name),
                        direct_sub_nodes=child_subs,
                        one_hop_stubs=_collect_one_hop_stubs(child_nid, target_node=child_node),
                        extra_context_sections=[caller_evidence, *child_spec_excerpts],
                        grounding_latent_ids=grounding_latent_ids,
                        extra_forbidden_symbols=[
                            n.name for n in live_nodes.values() if n.name != child_node.name
                        ],
                        max_repair_rounds=1,
                        leaf_probe_runner=leaf_probe_runner,
                        task_spec=task_spec_full,
                        logistics_bus=self.logistics_bus,
                        prior_passed=False,
                        prior_certainty_u=0.0,
                        incoming_failure_report=caller_evidence,
                        co_node_specs=child_co_specs,
                        m3c_author=self.m3c,
                        section_latent_ids=child_sec_ids,
                        spec_sections=child_sec_texts,
                        forbidden_ancestors=child_forbidden_anc,
                        allowed_self_methods=child_allowed_self,
                        target_method_name=child_target_method,
                    )
                    _adjudicate_and_apply_proposals(child_rep_out.propose_global_updates)
                    turns_elapsed += 1 + int(child_rep_out.repair_rounds_used)
                    if child_rep_out.passed:
                        promoted_child_out = child_rep_out

                if promoted_child_out is not None and promoted_child_out.passed:
                    verified_code_by_id[child_nid] = promoted_child_out.code
                    node_outcomes[child_nid] = promoted_child_out
                    _update_existing_wave_checkpoint(w_idx, child_nid, promoted_child_out)
                    any_child_updated = True
                    updated_child_names.add(child_method_name)
                    if child_node.name:
                        updated_child_names.add(child_node.name)

            if not any_child_updated:
                return parent_outcome

            live_nodes = self.m3a.list_nodes() or dict(ont_res.nodes)
            parent_allowed_self, parent_target_method = _collect_oop_self_scope(parent_node, live_nodes)
            parent_eff_name = parent_target_method or parent_node.name
            cleaned_parent_code = _prune_redefined_dependencies(
                parent_outcome.code,
                parent_eff_name,
                updated_child_names - {parent_eff_name, parent_node.name},
            )
            new_deps_code = _assemble_bottom_up_code(
                [x for x in ordered_ids if x != parent_nid],
                verified_code_by_id,
                nodes_by_id=live_nodes,
            )
            parent_subs = [live_nodes[cid] for cid in parent_node.sub_node_ids if cid in live_nodes]
            parent_co_specs = _collect_co_node_specs(parent_node)
            parent_spec_excerpts = _extract_aligned_spec_excerpts(parent_node, live_nodes, max_sections=2)
            if m2_coder_context:
                parent_spec_excerpts = [m2_coder_context, *parent_spec_excerpts]
            parent_sec_ids, parent_sec_texts = _resolve_node_m3c_sections(
                parent_node,
                live_nodes,
                m1_apex_id=m1_apex_id,
            )
            re_out = self.verifier.verify_and_repair_node(
                parent_node,
                cleaned_parent_code,
                new_deps_code,
                _resolve_check_fn(parent_node, parent_nid),
                backend=self.backend,
                bridge=self.bridge,
                m3a_engine=self.m3a,
                m3b_engine=self.m3b,
                m4_lab_toolset=self.m4_lab,
                worked_examples=examples_map.get(parent_node.name),
                direct_sub_nodes=parent_subs,
                one_hop_stubs=_collect_one_hop_stubs(parent_nid, target_node=parent_node),
                extra_context_sections=parent_spec_excerpts,
                grounding_latent_ids=grounding_latent_ids,
                extra_forbidden_symbols=[
                    n.name for n in live_nodes.values() if n.name != parent_node.name
                ],
                max_repair_rounds=1,
                leaf_probe_runner=leaf_probe_runner,
                task_spec=task_spec_full,
                logistics_bus=self.logistics_bus,
                prior_passed=False,
                prior_certainty_u=0.0,
                co_node_specs=parent_co_specs,
                m3c_author=self.m3c,
                section_latent_ids=parent_sec_ids,
                spec_sections=parent_sec_texts,
                forbidden_ancestors=_compute_forbidden_unbuilt_ancestors(parent_node),
                allowed_self_methods=parent_allowed_self,
                target_method_name=parent_target_method,
            )
            _adjudicate_and_apply_proposals(re_out.propose_global_updates)
            turns_elapsed += 1 + int(re_out.repair_rounds_used)
            re_out.repair_rounds_used += parent_outcome.repair_rounds_used
            re_out.focal_3d_escalations += parent_outcome.focal_3d_escalations
            re_out.copy_inertia_strikes += parent_outcome.copy_inertia_strikes
            node_outcomes[parent_nid] = re_out
            verified_code_by_id[parent_nid] = re_out.code
            _save_wave_checkpoint(w_idx, parent_nid, re_out)
            _emit(
                f"node_child_repaired:{parent_node.name}",
                {
                    "node_id": parent_nid,
                    "repaired_children": sorted(updated_child_names),
                    "passed": re_out.passed,
                },
            )
            return re_out

        # Ensure atomic exception nodes run first so downstream leaves never shadow them.
        exc_first_wave: List[str] = []
        for wave in ont_res.waves_bottom_up:
            for nid in wave:
                n = ont_res.nodes[nid]
                if n.in_file and (n.kind == "exception" or n.name.endswith(("Error", "Exception"))):
                    exc_first_wave.append(nid)
        already_exc_first = bool(
            exc_first_wave
            and ont_res.waves_bottom_up
            and set(ont_res.waves_bottom_up[0]) == set(exc_first_wave)
        )
        effective_waves: List[List[str]] = (
            list(ont_res.waves_bottom_up)
            if (already_exc_first or not exc_first_wave)
            else ([exc_first_wave] + list(ont_res.waves_bottom_up))
        )
        seen_wave_nids: Set[str] = set()

        for w_idx, wave in enumerate(effective_waves):
            for nid in wave:
                if nid in seen_wave_nids:
                    continue
                node: OntologyNodeSpec = ont_res.nodes[nid]
                is_package_container = (
                    node.kind == "package"
                    and not node.signature
                    and node.name not in required_symbols
                    and nid == ont_res.root_id
                )
                if is_package_container:
                    continue
                seen_wave_nids.add(nid)
                ordered_ids.append(nid)
                if nid in resumed_wave_outcomes:
                    outcome = resumed_wave_outcomes[nid]
                    check_fn = _resolve_check_fn(node, nid)
                    resumed_live_nodes = self.m3a.list_nodes() or dict(ont_res.nodes)
                    resumed_allowed_self, resumed_target_method = _collect_oop_self_scope(
                        node, resumed_live_nodes
                    )
                    if check_fn is None and not reuse_saved_failed_waves:
                        check_fn = synthesize_spec_driven_leaf_check(
                            node,
                            task_spec_full,
                            run_probe_fn=leaf_probe_runner,
                            backend=self.backend if str(task_spec_full or "").strip() else None,
                            general_verifier=self.verifier.general_verifier,
                            co_node_specs=_collect_co_node_specs(node),
                            allowed_self_methods=resumed_allowed_self,
                            target_method_name=resumed_target_method,
                        )
                    recheck_ok = True
                    if check_fn is not None and not reuse_saved_failed_waves:
                        deps_code = _assemble_bottom_up_code(
                            [x for x in ordered_ids if x != nid],
                            verified_code_by_id,
                            nodes_by_id=(self.m3a.list_nodes() or ont_res.nodes),
                        )
                        eval_code = (
                            f"{deps_code.rstrip()}\n\n{outcome.code}"
                            if str(deps_code or "").strip()
                            else outcome.code
                        )
                        recheck_ok, _ = _invoke_node_checks(check_fn, eval_code, outcome.code)
                    if not recheck_ok:
                        if nid in resumed_wave_files:
                            resumed_wave_files[nid].unlink(missing_ok=True)
                        resumed_wave_outcomes.pop(nid, None)
                        outcome = _run_node_synth_and_verify(nid)
                        _save_wave_checkpoint(w_idx, nid, outcome)
                    else:
                        node_outcomes[nid] = outcome
                        verified_code_by_id[nid] = outcome.code
                        _emit(
                            f"node_verified:{node.name}",
                            {
                                "node_id": nid,
                                "passed": outcome.passed,
                                "repair_rounds_used": outcome.repair_rounds_used,
                                "focal_3d_escalations": outcome.focal_3d_escalations,
                                "lines": len(outcome.code.splitlines()),
                                "resumed": True,
                            },
                        )
                else:
                    outcome = _run_node_synth_and_verify(nid)
                    _save_wave_checkpoint(w_idx, nid, outcome)
                outcome = _attempt_surgical_child_repairs(w_idx, nid, outcome)
                if (
                    not outcome.passed
                    and outcome.resplit_requested
                    and node.in_file
                    and node.kind != "exception"
                    and not node.name.endswith(("Error", "Exception"))
                    and len(node.sub_node_ids) == 0
                    and nid not in resplit_done_nids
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
                            sub_out = _run_node_synth_and_verify(sub_id)
                            _save_wave_checkpoint(w_idx, sub_id, sub_out)
                        ordered_ids.append(nid)
                        outcome = _run_node_synth_and_verify(nid)
                        _save_wave_checkpoint(w_idx, nid, outcome)
                        _emit(
                            f"node_resplit:{node.name}",
                            {"node_id": nid, "sub_node_ids": list(new_sub_ids), "passed": outcome.passed},
                        )

        assembled_code = _assemble_bottom_up_code(
            ordered_ids,
            verified_code_by_id,
            nodes_by_id=(self.m3a.list_nodes() or ont_res.nodes),
        )

        non_root_nodes = [ont_res.nodes[nid] for nid in ordered_ids if nid in ont_res.nodes]
        flat_worked_examples = [
            ex for exs in examples_map.values() for ex in (exs or ())
        ] or None

        assembled_conflicts: List[Dict[str, Any]] = []

        def _run_assembled_verification(cand_code: str, *, emit_bus: bool = True) -> Tuple[bool, str, Optional[Any]]:
            if root_checks_fn is not None:
                ok_v, rep_v = root_checks_fn(cand_code)
                return bool(ok_v), str(rep_v or ""), None
            module_logical_section_ids: List[str] = []
            seen_mod_lids: Set[str] = set()
            for nr in non_root_nodes:
                nr_kind = str(getattr(nr, "kind", "") or "").strip().lower()
                nr_meta = getattr(nr, "metadata", None)
                nr_role = (
                    str(nr_meta.get("oop_role") or "").strip().lower()
                    if isinstance(nr_meta, dict)
                    else ""
                )
                if nr_kind == "exception" or nr_role == "component_class":
                    continue
                nr_lid = str(getattr(nr, "latent_id", "") or "").strip()
                if nr_lid and nr_lid not in seen_mod_lids:
                    seen_mod_lids.add(nr_lid)
                    module_logical_section_ids.append(nr_lid)
            if not module_logical_section_ids and m1_apex_id:
                module_logical_section_ids = [m1_apex_id]
            v_res = self.verifier.verify_assembled_module(
                non_root_nodes,
                cand_code,
                task_spec=task_spec_full,
                backend=self.backend,
                bridge=self.bridge,
                m4_lab_toolset=self.m4_lab if emit_bus else None,
                worked_examples=flat_worked_examples,
                grounding_latent_ids=grounding_latent_ids,
                leaf_probe_runner=None,
                logistics_bus=self.logistics_bus if emit_bus else None,
                m3c_author=self.m3c,
                section_latent_ids=module_logical_section_ids,
                spec_sections=[],
            )
            if emit_bus:
                _adjudicate_and_apply_proposals(v_res.propose_global_updates)
            return bool(v_res.passed), str(v_res.report or ""), v_res

        all_nodes_passed = all(o.passed for o in node_outcomes.values())
        root_verified = all_nodes_passed
        r_report = ""
        assembled_round_reports: List[Dict[str, Any]] = []
        if root_checks_fn is not None:
            if all_nodes_passed or allow_partial_delivery:
                r_ok, r_report, _ = _run_assembled_verification(assembled_code, emit_bus=True)
                root_verified = bool(r_ok)
        elif non_root_nodes and (all_nodes_passed or allow_partial_delivery):
            r_ok, r_report, r_verdict = _run_assembled_verification(assembled_code, emit_bus=True)
            if r_verdict is not None and getattr(r_verdict, "conflict_reports", None):
                assembled_conflicts = [
                    c.to_dict() if hasattr(c, "to_dict") else dict(c)
                    for c in r_verdict.conflict_reports
                ]
            root_verified = bool(r_ok and all_nodes_passed and not assembled_conflicts)
        assembled_round_reports.append(
            {"round": 0, "passed": bool(root_verified), "report": str(r_report)[:800]}
        )
        _emit("root_check", {"root_verified": bool(root_verified), "round": 0, "report": str(r_report)[:400]})

        # Localized surgical per-node repair loop (<= 3 rounds, strictly isolated 20-40 line nodes).
        if not root_verified and ordered_ids and (root_checks_fn is not None or non_root_nodes):
            repaired_nids_seen: List[str] = []
            prev_root_progress = _parse_check_progress(root_verified, r_report)
            for loc_round in range(1, 4):
                cand_names = [ont_res.nodes[x].name for x in ordered_ids]
                implicated = localize_failing_symbols(
                    assembled_code,
                    r_report,
                    candidate_symbols=cand_names,
                    worked_examples_map=examples_map or None,
                )

                def _traced_exception_frame(sym_name: str, report_txt: str) -> bool:
                    return (
                        f"in {sym_name}" in report_txt
                        or f"{sym_name}(" in report_txt
                    )

                def _is_eligible_target(cand_nid: str, sym_name: str) -> bool:
                    prior_out = node_outcomes.get(cand_nid)
                    if prior_out is not None and prior_out.passed:
                        if float(getattr(prior_out, "certainty_u", 0.0)) >= 0.99:
                            return False
                        return _traced_exception_frame(sym_name, str(r_report or ""))
                    return True

                def _is_non_exception_node(cand_nid: str) -> bool:
                    cn = ont_res.nodes[cand_nid]
                    return cn.kind != "exception" and not cn.name.endswith(("Error", "Exception"))

                def _is_clean_delegating_composer(cand_nid: str) -> bool:
                    cn = ont_res.nodes[cand_nid]
                    if cn.in_file or len(cn.sub_node_ids) < 2:
                        return False
                    cn_subs = [ont_res.nodes[cid] for cid in cn.sub_node_ids if cid in ont_res.nodes]
                    cn_deps = _assemble_bottom_up_code(
                        [x for x in ordered_ids if x != cand_nid],
                        verified_code_by_id,
                        nodes_by_id=(self.m3a.list_nodes() or ont_res.nodes),
                    )
                    try:
                        from .per_node_lab_verifier import _check_composer_ast_delegation
                    except ImportError:
                        from per_node_lab_verifier import _check_composer_ast_delegation
                    return (
                        _check_composer_ast_delegation(verified_code_by_id.get(cand_nid, ""), cn, cn_subs, cn_deps)
                        is None
                    )

                clean_composer_ids = [x for x in ordered_ids if _is_clean_delegating_composer(x)]
                selected_nid = select_repair_target_respecting_shield(
                    ordered_ids=ordered_ids,
                    nodes_by_id=ont_res.nodes,
                    node_outcomes=node_outcomes,
                    implicated_symbols=implicated,
                    failure_report=str(r_report or ""),
                    repaired_nids_seen=repaired_nids_seen,
                    clean_composer_ids=clean_composer_ids,
                )
                if not selected_nid:
                    break
                target_nid = selected_nid
                repaired_nids_seen.append(target_nid)

                target_node = ont_res.nodes[target_nid]
                target_code = verified_code_by_id.get(target_nid, "")
                assert len(target_code.splitlines()) <= MAX_ISOLATED_NODE_LINES + 15, (
                    f"Localized repair refused: {target_node.name} has {len(target_code.splitlines())} lines"
                )
                other_ids = [x for x in ordered_ids if x != target_nid]
                rep_nodes_map = self.m3a.list_nodes() or ont_res.nodes
                other_deps_code = _assemble_bottom_up_code(other_ids, verified_code_by_id, nodes_by_id=rep_nodes_map)
                target_subs = [rep_nodes_map[cid] for cid in target_node.sub_node_ids if cid in rep_nodes_map]
                target_stubs = _collect_one_hop_stubs(target_nid, target_node=target_node)
                target_co_specs = _collect_co_node_specs(target_node)
                target_forbidden_anc = _compute_forbidden_unbuilt_ancestors(target_node)

                def _localized_node_check(_eval_code: str, cand_isolated_code: str) -> Any:
                    patched = {**verified_code_by_id, target_nid: cand_isolated_code}
                    spliced_full = _assemble_bottom_up_code(ordered_ids, patched, nodes_by_id=rep_nodes_map)
                    ok_v, rep_v, _ = _run_assembled_verification(spliced_full, emit_bus=False)
                    return ok_v, rep_v

                prior = node_outcomes.get(target_nid)
                self.logistics_bus.route_and_send(
                    sender=MODULE_M3,
                    candidate_receiver=MODULE_M4,
                    kind="localized_repair_handoff",
                    rcg_links=[target_nid],
                    payload={
                        "node_id": target_nid,
                        "symbol_name": target_node.name,
                        "round": loc_round,
                        "lines": len(target_code.splitlines()),
                    },
                    plain_summary=(
                        f"Builder submitted localized repair candidate for {target_node.name} "
                        f"(round {loc_round}) to Testing Lab."
                    ),
                    urgency_llm=0.92,
                )
                loc_extra_ctx = _extract_aligned_spec_excerpts(target_node, ont_res.nodes, max_sections=2)
                if m2_coder_context:
                    loc_extra_ctx = [m2_coder_context, *loc_extra_ctx]
                loc_allowed_self, loc_target_method = _collect_oop_self_scope(
                    target_node, rep_nodes_map
                )
                loc_sec_ids, loc_sec_texts = _resolve_node_m3c_sections(
                    target_node,
                    rep_nodes_map,
                    m1_apex_id=m1_apex_id,
                )
                loc_outcome = self.verifier.verify_and_repair_node(
                    target_node,
                    target_code,
                    other_deps_code,
                    _localized_node_check,
                    backend=self.backend,
                    bridge=self.bridge,
                    m3a_engine=self.m3a,
                    m3b_engine=self.m3b,
                    m4_lab_toolset=self.m4_lab,
                    worked_examples=examples_map.get(target_node.name),
                    direct_sub_nodes=target_subs,
                    one_hop_stubs=target_stubs,
                    extra_context_sections=loc_extra_ctx,
                    grounding_latent_ids=grounding_latent_ids,
                    max_repair_rounds=2,
                    leaf_probe_runner=leaf_probe_runner,
                    task_spec=task_spec_full,
                    logistics_bus=self.logistics_bus,
                    prior_passed=bool(prior and prior.passed),
                    prior_certainty_u=float(prior.certainty_u) if prior is not None else 0.0,
                    incoming_failure_report=str(r_report or ""),
                    co_node_specs=target_co_specs,
                    m3c_author=self.m3c,
                    section_latent_ids=loc_sec_ids,
                    spec_sections=loc_sec_texts,
                    forbidden_ancestors=target_forbidden_anc,
                    allowed_self_methods=loc_allowed_self,
                    target_method_name=loc_target_method,
                )
                _adjudicate_and_apply_proposals(loc_outcome.propose_global_updates)
                turns_elapsed += 1 + int(loc_outcome.repair_rounds_used)
                self.m2.record_cycle_telemetry(
                    turns_elapsed=turns_elapsed,
                    snr_delta=1.0 if loc_outcome.passed else -0.25,
                )
                if prior is not None:
                    loc_outcome.repair_rounds_used += prior.repair_rounds_used
                    loc_outcome.focal_3d_escalations += prior.focal_3d_escalations
                    loc_outcome.copy_inertia_strikes += prior.copy_inertia_strikes

                own_check = checks_map.get(target_node.name)
                own_ok = True
                if own_check is not None and own_check is not root_checks_fn:
                    prior_ids = ordered_ids[: ordered_ids.index(target_nid)]
                    prior_deps = _assemble_bottom_up_code(prior_ids, verified_code_by_id, nodes_by_id=rep_nodes_map)
                    own_eval = f"{prior_deps.rstrip()}\n\n{loc_outcome.code}" if prior_deps.strip() else loc_outcome.code
                    own_ok, _ = _invoke_node_checks(own_check, own_eval, loc_outcome.code)
                elif own_check is None and root_checks_fn is None and self.m3c is not None:
                    import hashlib as _hl
                    _sd = _hl.sha256(str(task_spec_full or "").encode("utf-8")).hexdigest()[:16]
                    _cached_m3c = getattr(self.m3c, "_node_suite_cache", {}).get(f"{_sd}::{target_node.name}")
                    if _cached_m3c is not None and getattr(_cached_m3c, "test_code", ""):
                        prior_ids = ordered_ids[: ordered_ids.index(target_nid)]
                        prior_deps = _assemble_bottom_up_code(prior_ids, verified_code_by_id, nodes_by_id=rep_nodes_map)
                        own_eval = f"{prior_deps.rstrip()}\n\n{loc_outcome.code}" if prior_deps.strip() else loc_outcome.code
                        own_res = self.verifier.general_verifier.verify_node(
                            target_node,
                            own_eval,
                            test_code_override=_cached_m3c.test_code,
                            test_source="m3c",
                        )
                        own_ok = bool(own_res.passed)

                cand_assembled = _assemble_bottom_up_code(
                    ordered_ids,
                    {**verified_code_by_id, target_nid: loc_outcome.code},
                    nodes_by_id=rep_nodes_map,
                )
                cand_r_ok, cand_r_report, cand_r_verdict = _run_assembled_verification(cand_assembled, emit_bus=True)
                cand_conflicts = [
                    c.to_dict() if hasattr(c, "to_dict") else dict(c)
                    for c in (getattr(cand_r_verdict, "conflict_reports", ()) or ())
                ] if cand_r_verdict is not None else []
                cand_root_progress = _parse_check_progress(bool(cand_r_ok), cand_r_report)
                cand_all_nodes_passed = all(
                    o.passed for o in {**node_outcomes, target_nid: loc_outcome}.values()
                )
                cand_root_verified = (
                    bool(cand_r_ok)
                    if root_checks_fn is not None
                    else bool(cand_r_ok and cand_all_nodes_passed and not cand_conflicts)
                )
                if own_ok and (cand_root_verified or cand_root_progress >= prev_root_progress):
                    node_outcomes[target_nid] = loc_outcome
                    verified_code_by_id[target_nid] = loc_outcome.code
                    assembled_code = cand_assembled
                    r_report = cand_r_report
                    assembled_conflicts = cand_conflicts
                    root_verified = cand_root_verified
                    prev_root_progress = cand_root_progress
                if (not loc_outcome.passed or not root_verified) and overrun_escalation is None:
                    solved_now = [o.symbol_name for o in node_outcomes.values() if o.passed]
                    open_now = [o.symbol_name for o in node_outcomes.values() if not o.passed]
                    overrun_escalation = self.m2.check_and_escalate_if_overrun(
                        m1_res,
                        self.backend,
                        turns_elapsed=turns_elapsed,
                        solved_nodes=solved_now,
                        open_nodes=open_now,
                        logistics_bus=self.logistics_bus,
                    )
                assembled_round_reports.append(
                    {
                        "round": loc_round,
                        "repaired_node": target_node.name,
                        "passed": bool(root_verified),
                        "report": str(r_report)[:800],
                    }
                )
                _emit(
                    "root_check",
                    {
                        "root_verified": bool(root_verified),
                        "round": loc_round,
                        "repaired_node": target_node.name,
                        "report": str(r_report)[:400],
                    },
                )
                if root_verified:
                    break

        # 5. M5 Final Delivery (M4 -> M5 direct on PASS; M2 output_liaison -> M5 Solved-vs-Open on FAIL)
        if root_verified and required_symbols:
            try:
                _asm_tree = ast.parse(assembled_code)
                _asm_defs = {
                    n.name
                    for n in _asm_tree.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                }
            except SyntaxError:
                _asm_defs = set()
            _missing_req = [str(s) for s in required_symbols if str(s) not in _asm_defs]
            if _missing_req:
                root_verified = False
                r_report = (
                    f"{r_report}\nMissing required symbol(s): {_missing_req}".strip()
                )

        all_conflicts: List[Dict[str, Any]] = []
        seen_conflict_keys: Set[str] = set()
        raw_conflict_items: List[Any] = []
        for _out in node_outcomes.values():
            raw_conflict_items.extend(getattr(_out, "conflict_reports", ()) or ())
        raw_conflict_items.extend(assembled_conflicts)
        for _rc in raw_conflict_items:
            _cd = _rc.to_dict() if hasattr(_rc, "to_dict") else (dict(_rc) if isinstance(_rc, dict) else {})
            if not _cd:
                continue
            _ck = json.dumps(
                [
                    _cd.get("node_id"),
                    _cd.get("node_name"),
                    _cd.get("test_name"),
                    _cd.get("error_type"),
                    _cd.get("m3b_actual"),
                    _cd.get("m3c_expected"),
                ],
                sort_keys=True,
                default=str,
            )
            if _ck not in seen_conflict_keys:
                seen_conflict_keys.add(_ck)
                all_conflicts.append(_cd)
        if all_conflicts:
            root_verified = False

        esc_reason = ""
        if root_verified:
            self.logistics_bus.route_and_send(
                sender=MODULE_M4,
                candidate_receiver=MODULE_M5,
                kind="root_verified_handoff",
                rcg_links=[ont_res.root_id] if ont_res.root_id else [],
                payload={
                    "root_name": root_name,
                    "root_verified": True,
                    "verified_nodes": len(node_outcomes),
                },
                plain_summary=(
                    f"Testing Lab verified all {len(node_outcomes)} nodes for {root_name}; "
                    f"routing directly to Final Delivery (M5)."
                ),
                urgency_llm=0.95,
            )
            m2_out_dispatch = self.m2.plan_and_dispatch(
                m1_res,
                ["output_liaison"],
                self.backend,
                logistics_bus=self.logistics_bus,
                turns_elapsed=turns_elapsed,
                bridge=self.bridge,
            )
            m5_pkg = self.m5.deliver(
                root_name=root_name,
                assembled_code=assembled_code,
                required_symbols=required_symbols,
                root_verified=root_verified,
                monolithic_debug_calls=monolithic_debug_calls,
                backend=self.backend,
                node_outcomes=node_outcomes,
                bridge=self.bridge,
                conflict_reports=all_conflicts,
            )
            m5_delivered = True
            delivery_mode = "verified_full"
        else:
            esc_reason = str(r_report or "").strip() or (
                f"Flagged {len(all_conflicts)} Builder vs. Test Author value conflict(s)."
                if all_conflicts
                else (
                    overrun_escalation.get("escalation_reason", "")
                    if overrun_escalation
                    else "Root verification incomplete."
                )
            )
            m2_out_dispatch = self.m2.plan_and_dispatch(
                m1_res,
                ["output_liaison"],
                self.backend,
                logistics_bus=self.logistics_bus,
                turns_elapsed=turns_elapsed,
                escalation_reason=esc_reason,
                bridge=self.bridge,
            )
            m5_pkg = self.m5.deliver_solved_vs_open(
                root_name=root_name,
                assembled_code=assembled_code,
                required_symbols=required_symbols,
                backend=self.backend,
                node_outcomes=node_outcomes,
                escalation_reason=esc_reason,
                bridge=self.bridge,
                conflict_reports=all_conflicts,
            )
            m5_delivered = True
            delivery_mode = "solved_vs_open_escalation"

        if hasattr(self.bridge, "git_axis"):
            self.bridge.current_commit_sha = self.bridge.git_axis.commit_stage_transition(
                "m5_done",
                {"root_name": root_name, "root_verified": bool(root_verified), "delivery_mode": delivery_mode},
            )
        mindseye_telemetry: Dict[str, Any] = {}
        if hasattr(self.bridge, "record_mindseye_run_telemetry"):
            n_outcomes = max(1, len(node_outcomes))
            passed_nodes = sum(1 for o in node_outcomes.values() if o.passed)
            repairs_total = sum(int(o.repair_rounds_used) for o in node_outcomes.values())
            inertia_total = sum(int(o.copy_inertia_strikes) for o in node_outcomes.values())
            repeat_fails = sum(1 for o in node_outcomes.values() if not o.passed and o.repair_rounds_used > 1)
            pass_rate = (passed_nodes / len(node_outcomes)) if node_outcomes else (1.0 if root_verified else 0.0)
            repair_eff = 1.0 / (1.0 + (repairs_total / n_outcomes))
            mindseye_telemetry = self.bridge.record_mindseye_run_telemetry(
                run_id=f"{root_name}:{spec_sha256[:10]}",
                projected_ledger=dict(getattr(self.m2, "_hidden_budget_ledger", {})),
                actual_nodes_built=len(node_outcomes),
                actual_repair_rounds=repairs_total,
                copy_inertia_strikes=inertia_total,
                repeated_node_failures=repeat_fails,
                wall_time_s=time.monotonic() - run_t0,
                pass_rate=pass_rate,
                repair_efficiency=repair_eff,
            )
        m5_reporter = M5DeliveryReportGenerator()
        m5_json_path_str: Optional[str] = None
        m5_md_path_str: Optional[str] = None
        m5_report_kwargs = {
            "root_name": root_name,
            "root_verified": root_verified,
            "node_outcomes": node_outcomes,
            "required_symbols": required_symbols,
            "assembled_code": assembled_code,
            "logistics_bus": self.logistics_bus,
            "escalation_reason": "" if root_verified else esc_reason,
            "m2_output_dispatch": m2_out_dispatch,
            "conflict_reports": all_conflicts,
        }
        if eff_run_dir is not None:
            m5_report_obj, m5_json_p, m5_md_p = m5_reporter.generate_and_export(
                out_dir=eff_run_dir,
                **m5_report_kwargs,
            )
            m5_json_path_str = str(m5_json_p)
            m5_md_path_str = str(m5_md_p)
        else:
            m5_report_obj = m5_reporter.generate(**m5_report_kwargs)

        general_lab_summary: Dict[str, Any] = {
            "assembled_mode": "root_checks_fn" if root_checks_fn is not None else "general_lab_verifier",
            "assembled_passed": bool(root_verified),
            "assembled_report": str(r_report or "")[:800],
            "assembled_round_reports": assembled_round_reports,
            "total_nodes": len(node_outcomes),
            "passed_nodes": sum(1 for o in node_outcomes.values() if o.passed),
            "open_nodes": sum(1 for o in node_outcomes.values() if not o.passed),
            "m4_llm_calls": 0,
            "conflict_reports": all_conflicts,
            "per_node": {
                nid: {
                    "symbol_name": o.symbol_name,
                    "passed": bool(o.passed),
                    "repair_rounds_used": int(o.repair_rounds_used),
                    "focal_3d_escalations": int(o.focal_3d_escalations),
                    "certainty_u": float(o.certainty_u),
                }
                for nid, o in node_outcomes.items()
            },
        }
        m5_boundary_audit_dict = m5_report_obj.boundary_audit.to_dict()

        _export_stage_artifacts(m1_data=m1_res, ont_data=ont_res)
        _emit(
            "m5_done",
            {
                "root_verified": bool(root_verified),
                "delivered": m5_delivered,
                "delivery_mode": delivery_mode,
                "m5_delivery_status": m5_report_obj.delivery_status,
                "all_boundaries_held": bool(m5_boundary_audit_dict.get("all_boundaries_held")),
                "messages_count": len(self.logistics_bus.messages),
                "conflict_count": len(all_conflicts),
            },
        )

        return FiveModuleMindResult(
            m1_result=m1_res,
            m2_dispatch=m2_dispatch,
            ontology_result=ont_res,
            node_outcomes=node_outcomes,
            assembled_code=assembled_code,
            root_verified=root_verified,
            monolithic_debug_calls=monolithic_debug_calls,
            m5_package=m5_pkg,
            m2_output_dispatch=m2_out_dispatch,
            mindseye_telemetry=mindseye_telemetry,
            logistics_bus=self.logistics_bus,
            messages_count=len(self.logistics_bus.messages),
            m5_delivered=m5_delivered,
            delivery_mode=delivery_mode,
            m5_delivery_status=m5_report_obj.delivery_status,
            m5_report_json_path=m5_json_path_str,
            m5_report_md_path=m5_md_path_str,
            m5_boundary_audit=m5_boundary_audit_dict,
            general_lab_summary=general_lab_summary,
            conflict_reports=all_conflicts,
        )
