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
import os
import re
import sys
from dataclasses import dataclass, field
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
from Research.pyramid_graph_model.m3a_two_pass_ontology_pyramid import (
    M3ATwoPassOntologyPyramid,
    OntologyNodeSpec,
    TwoPassOntologyResult,
    sanitize_planplan_text,
)
from Research.pyramid_graph_model.m3b_todo_depth_pyramid import (
    MAX_ISOLATED_NODE_LINES,
    M3BTodoDepthPyramid,
)
from Research.pyramid_graph_model.per_node_lab_verifier import (
    NodeVerificationOutcome,
    PerNodeLabVerifier,
    _invoke_node_checks,
    _parse_check_progress,
)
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


def _assemble_bottom_up_code(
    wave_order_ids: Sequence[str],
    code_by_id: Dict[str, str],
) -> str:
    """Combine verified bottom-up node implementations without duplicate top-level defs."""
    seen_defs: Set[str] = set()
    kept_blocks: List[str] = []
    for nid in wave_order_ids:
        blk = (code_by_id.get(nid) or "").strip()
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

        summary_txt = sanitize_planplan_text(
            f"Final verified delivery for {root_name}: symbols={sorted(defined)}, "
            f"nodes={len(node_outcomes)}, repairs={sum(o.repair_rounds_used for o in node_outcomes.values())}"
        )
        trinity_out = self.trinity.step(
            assembled_code,
            backend,
            state_text=summary_txt,
            context_text=f"root={root_name} verified=True",
        )
        apex = trinity_out["apex_handle"]
        apex_lid = str(apex.get("latent_id") if isinstance(apex, dict) else getattr(apex, "latent_id", ""))
        return M5DeliveryPackage(
            root_name=root_name,
            assembled_code=assembled_code,
            verified_symbols=sorted(defined),
            summary_apex_latent_id=apex_lid,
            telemetry={
                "total_nodes_verified": len(node_outcomes),
                "total_repairs": sum(o.repair_rounds_used for o in node_outcomes.values()),
                "focal_3d_escalations": sum(o.focal_3d_escalations for o in node_outcomes.values()),
                "monolithic_debug_calls": monolithic_debug_calls,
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
        self.m4_lab = m4_lab if m4_lab is not None else M4LabToolset(circuit=bridge.circuit)
        self.verifier = verifier if verifier is not None else PerNodeLabVerifier()
        self.m5 = m5 if m5 is not None else M5FinalDeliveryModule()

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
    ) -> FiveModuleMindResult:
        """Execute full `M1 -> M2 -> M3A -> [M3B <-> M4 bottom-up waves] -> M5` pipeline."""
        checks_map = dict(node_checks_map or {})
        examples_map = dict(worked_examples_by_symbol or {})

        def _emit(stage: str, payload: Dict[str, Any]) -> None:
            if progress_callback is not None:
                progress_callback(stage, payload)

        # 1. M1 Input Analysis
        m1_res = self.m1.analyze(task_spec, self.backend, self.bridge)
        svc_pyr = m1_res["core_results"]["service"]
        m1_apex_id = _latent_id_of(getattr(svc_pyr, "apex_handle", None))
        m1_leaf_ids = [
            _latent_id_of(lh)
            for lh in (getattr(svc_pyr, "leaf_handles", None) or [])
            if _latent_id_of(lh)
        ]
        grounding_latent_ids = [lid for lid in [m1_apex_id, *m1_leaf_ids[:2]] if lid]
        _emit("m1_done", {"apex_latent_id": m1_apex_id, "leaf_count": len(m1_leaf_ids)})

        # 2. M2 Operations Coordinator (coder_liaison + lab_liaison, hidden ETA gated)
        m2_dispatch = self.m2.plan_and_dispatch(m1_res, ["coder_liaison", "lab_liaison"], self.backend)
        _emit("m2_done", {"chronology_gate_g": m2_dispatch.get("chronology_gate_g")})

        # 3. M3A Two-Pass Ontology Pyramid
        ont_res = self.m3a.run(
            task_name=root_name,
            spec_text=task_spec,
            required_symbols=required_symbols,
            m1_pyramid_input=svc_pyr,
            planplan_dir=planplan_out_dir,
        )
        _emit(
            "m3a_done",
            {
                "final_total_nodes": ont_res.stats.final_total_nodes,
                "final_leaf_nodes": ont_res.stats.final_leaf_nodes,
                "waves": len(ont_res.waves_bottom_up),
            },
        )

        # 4. Bottom-Up Wave Synthesis (`M3B`) & Per-Node Verification (`PerNodeLabVerifier`)
        node_outcomes: Dict[str, NodeVerificationOutcome] = {}
        verified_code_by_id: Dict[str, str] = {}
        ordered_ids: List[str] = []
        resplit_done_nids: Set[str] = set()
        monolithic_debug_calls = 0

        def _collect_one_hop_stubs(exclude_nid: str) -> List[str]:
            stubs: List[str] = []
            seen_s: Set[str] = set()
            for prior_id in ordered_ids:
                if prior_id == exclude_nid:
                    continue
                for sig_line in _extract_ast_signature_stubs(verified_code_by_id.get(prior_id, "")).values():
                    if sig_line not in seen_s:
                        seen_s.add(sig_line)
                        stubs.append(sig_line)
            return stubs

        def _extract_aligned_spec_excerpts(target_n: OntologyNodeSpec, max_sections: int = 2) -> List[str]:
            raw_spec = str(task_spec or "").strip()
            if not raw_spec:
                return []
            chunks = [
                c.strip()
                for c in re.split(r"(?m)(?=^\s*(?:\d+\.\s+|Section\s+\d+|DEFINE\s+))", raw_spec)
                if len(c.strip()) >= 32
            ]
            if not chunks:
                chunks = [c.strip() for c in raw_spec.split("\n\n") if len(c.strip()) >= 32]
            if not chunks:
                return []
            sup_name = (
                ont_res.nodes[target_n.super_node_id].name
                if target_n.super_node_id and target_n.super_node_id in ont_res.nodes
                else ""
            )
            query_terms = {
                tok
                for tok in re.findall(
                    r"[a-z0-9_]+",
                    f"{target_n.name} {sup_name} {target_n.summary} {target_n.signature}".lower(),
                )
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
                score = sum(3 if target_n.name.lower() in ch_l else 0 for _ in (0,))
                score += sum(1 for tok in query_terms if tok in ch_l)
                if idx in aligned_idxs:
                    score += 2
                scored.append((score, -idx, f"SpecSection {idx + 1}:\n{ch[:1200]}"))
            scored.sort(reverse=True)
            return [item[2] for item in scored[:max_sections]]

        def _run_node_synth_and_verify(target_nid: str) -> NodeVerificationOutcome:
            target_n: OntologyNodeSpec = ont_res.nodes[target_nid]
            deps_code = _assemble_bottom_up_code([x for x in ordered_ids if x != target_nid], verified_code_by_id)
            direct_subs: List[OntologyNodeSpec] = []
            for cid in target_n.sub_node_ids:
                if cid in ont_res.nodes:
                    cnode = ont_res.nodes[cid]
                    if cid in verified_code_by_id:
                        c_stubs = _extract_ast_signature_stubs(verified_code_by_id[cid])
                        if cnode.name in c_stubs:
                            cnode.signature = c_stubs[cnode.name]
                    direct_subs.append(cnode)
            one_hop_stubs = _collect_one_hop_stubs(target_nid)
            node_examples = examples_map.get(target_n.name)
            spec_excerpts = _extract_aligned_spec_excerpts(target_n, max_sections=2)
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
            )
            check_fn = checks_map.get(target_n.name)
            if check_fn is None and (target_n.name == root_name or target_nid == ont_res.root_id):
                check_fn = root_checks_fn
            out = self.verifier.verify_and_repair_node(
                target_n,
                syn_res.code,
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

        for wave in ont_res.waves_bottom_up:
            for nid in wave:
                node: OntologyNodeSpec = ont_res.nodes[nid]
                is_package_container = (
                    node.kind == "package"
                    and not node.signature
                    and node.name not in required_symbols
                    and nid == ont_res.root_id
                )
                if is_package_container:
                    continue

                ordered_ids.append(nid)
                outcome = _run_node_synth_and_verify(nid)
                if (
                    not outcome.passed
                    and outcome.resplit_requested
                    and node.in_file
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
                            _run_node_synth_and_verify(sub_id)
                        ordered_ids.append(nid)
                        outcome = _run_node_synth_and_verify(nid)
                        _emit(
                            f"node_resplit:{node.name}",
                            {"node_id": nid, "sub_node_ids": list(new_sub_ids), "passed": outcome.passed},
                        )

        assembled_code = _assemble_bottom_up_code(ordered_ids, verified_code_by_id)

        root_verified = all(o.passed for o in node_outcomes.values())
        r_report = ""
        if root_checks_fn is not None and (root_verified or allow_partial_delivery):
            r_ok, r_report = root_checks_fn(assembled_code)
            root_verified = bool(r_ok)
        _emit("root_check", {"root_verified": bool(root_verified), "round": 0, "report": str(r_report)[:400]})

        # Localized surgical per-node repair loop (<= 3 rounds, strictly isolated 20-40 line nodes).
        if root_checks_fn is not None and not root_verified and ordered_ids:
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
                        return _traced_exception_frame(sym_name, str(r_report or ""))
                    return True

                target_nid = ""
                for sym in implicated:
                    matched = [x for x in ordered_ids if ont_res.nodes[x].name == sym and _is_eligible_target(x, sym)]
                    if matched and matched[0] not in repaired_nids_seen:
                        target_nid = matched[0]
                        break
                if not target_nid and implicated:
                    matched = [
                        x for x in ordered_ids
                        if ont_res.nodes[x].name == implicated[0] and _is_eligible_target(x, implicated[0])
                    ]
                    if matched:
                        target_nid = matched[0]
                if not target_nid:
                    failing_ids = [
                        x for x in reversed(ordered_ids)
                        if node_outcomes.get(x) is not None and not node_outcomes[x].passed
                    ]
                    target_nid = failing_ids[0] if failing_ids else ordered_ids[-1]
                repaired_nids_seen.append(target_nid)

                target_node = ont_res.nodes[target_nid]
                target_code = verified_code_by_id.get(target_nid, "")
                assert len(target_code.splitlines()) <= MAX_ISOLATED_NODE_LINES, (
                    f"Localized repair refused: {target_node.name} has {len(target_code.splitlines())} lines"
                )
                other_ids = [x for x in ordered_ids if x != target_nid]
                other_deps_code = _assemble_bottom_up_code(other_ids, verified_code_by_id)
                target_subs = [ont_res.nodes[cid] for cid in target_node.sub_node_ids if cid in ont_res.nodes]
                target_stubs = _collect_one_hop_stubs(target_nid)

                def _localized_node_check(_eval_code: str, cand_isolated_code: str) -> Any:
                    patched = {**verified_code_by_id, target_nid: cand_isolated_code}
                    spliced_full = _assemble_bottom_up_code(ordered_ids, patched)
                    return root_checks_fn(spliced_full)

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
                    grounding_latent_ids=grounding_latent_ids,
                    max_repair_rounds=2,
                )
                prior = node_outcomes.get(target_nid)
                if prior is not None:
                    loc_outcome.repair_rounds_used += prior.repair_rounds_used
                    loc_outcome.focal_3d_escalations += prior.focal_3d_escalations
                    loc_outcome.copy_inertia_strikes += prior.copy_inertia_strikes

                own_check = checks_map.get(target_node.name)
                own_ok = True
                if own_check is not None and own_check is not root_checks_fn:
                    prior_ids = ordered_ids[: ordered_ids.index(target_nid)]
                    prior_deps = _assemble_bottom_up_code(prior_ids, verified_code_by_id)
                    own_eval = f"{prior_deps.rstrip()}\n\n{loc_outcome.code}" if prior_deps.strip() else loc_outcome.code
                    own_ok, _ = _invoke_node_checks(own_check, own_eval, loc_outcome.code)

                cand_assembled = _assemble_bottom_up_code(
                    ordered_ids, {**verified_code_by_id, target_nid: loc_outcome.code}
                )
                cand_r_ok, cand_r_report = root_checks_fn(cand_assembled)
                cand_root_progress = _parse_check_progress(bool(cand_r_ok), cand_r_report)
                if own_ok and (cand_r_ok or cand_root_progress >= prev_root_progress):
                    node_outcomes[target_nid] = loc_outcome
                    verified_code_by_id[target_nid] = loc_outcome.code
                    assembled_code = cand_assembled
                    r_report = cand_r_report
                    root_verified = bool(cand_r_ok)
                    prev_root_progress = cand_root_progress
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

        # 5. Root-Gated M5 Final Delivery (plus M2 output_liaison wake)
        m2_out_dispatch = self.m2.plan_and_dispatch(m1_res, ["output_liaison"], self.backend) if root_verified else {}
        if not root_verified and allow_partial_delivery:
            m5_pkg = None
        else:
            m5_pkg = self.m5.deliver(
                root_name=root_name,
                assembled_code=assembled_code,
                required_symbols=required_symbols,
                root_verified=root_verified,
                monolithic_debug_calls=monolithic_debug_calls,
                backend=self.backend,
                node_outcomes=node_outcomes,
            )
        _emit("m5_done", {"root_verified": bool(root_verified), "delivered": m5_pkg is not None})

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
        )
