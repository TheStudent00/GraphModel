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
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
_RESEARCH_DIR = Path(os.path.dirname(str(_THIS_DIR)))
_REPO_ROOT = Path(os.path.dirname(str(_RESEARCH_DIR)))
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Research.proto_graph_model.m4_lab_toolset import M4LabToolset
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
from Research.pyramid_graph_model.m3b_todo_depth_pyramid import M3BTodoDepthPyramid
from Research.pyramid_graph_model.per_node_lab_verifier import (
    NodeVerificationOutcome,
    PerNodeLabVerifier,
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
    m5_package: M5DeliveryPackage
    m2_output_dispatch: Dict[str, Any] = field(default_factory=dict)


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
    return ("\n\n".join(kept_blocks).strip() + "\n") if kept_blocks else ""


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
    ) -> FiveModuleMindResult:
        """Execute full `M1 -> M2 -> M3A -> [M3B <-> M4 bottom-up waves] -> M5` pipeline."""
        checks_map = dict(node_checks_map or {})
        examples_map = dict(worked_examples_by_symbol or {})

        # 1. M1 Input Analysis
        m1_res = self.m1.analyze(task_spec, self.backend, self.bridge)

        # 2. M2 Operations Coordinator (coder_liaison + lab_liaison, hidden ETA gated)
        m2_dispatch = self.m2.plan_and_dispatch(m1_res, ["coder_liaison", "lab_liaison"], self.backend)

        # 3. M3A Two-Pass Ontology Pyramid
        svc_pyr = m1_res["core_results"]["service"]
        ont_res = self.m3a.run(
            task_name=root_name,
            spec_text=task_spec,
            required_symbols=required_symbols,
            m1_pyramid_input=svc_pyr,
            planplan_dir=planplan_out_dir,
        )

        # 4. Bottom-Up Wave Synthesis (`M3B`) & Per-Node Verification (`PerNodeLabVerifier`)
        node_outcomes: Dict[str, NodeVerificationOutcome] = {}
        verified_code_by_id: Dict[str, str] = {}
        ordered_ids: List[str] = []
        monolithic_debug_calls = 0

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
                deps_code = _assemble_bottom_up_code(ordered_ids[:-1], verified_code_by_id)
                direct_subs = [ont_res.nodes[cid] for cid in node.sub_node_ids if cid in ont_res.nodes]
                node_examples = examples_map.get(node.name)

                syn_res = self.m3b.synthesize_node(
                    node,
                    self.backend,
                    self.bridge,
                    m4_lab_toolset=self.m4_lab,
                    worked_examples=node_examples,
                    direct_sub_nodes=direct_subs,
                )

                check_fn = checks_map.get(node.name)
                if check_fn is None and (node.name == root_name or nid == ont_res.root_id):
                    check_fn = root_checks_fn

                outcome = self.verifier.verify_and_repair_node(
                    node,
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
                )
                node_outcomes[nid] = outcome
                verified_code_by_id[nid] = outcome.code

        assembled_code = _assemble_bottom_up_code(ordered_ids, verified_code_by_id)

        root_verified = all(o.passed for o in node_outcomes.values())
        if root_checks_fn is not None and root_verified:
            r_ok, _ = root_checks_fn(assembled_code)
            root_verified = bool(r_ok)

        # 5. Root-Gated M5 Final Delivery (plus M2 output_liaison wake)
        m2_out_dispatch = self.m2.plan_and_dispatch(m1_res, ["output_liaison"], self.backend) if root_verified else {}
        m5_pkg = self.m5.deliver(
            root_name=root_name,
            assembled_code=assembled_code,
            required_symbols=required_symbols,
            root_verified=root_verified,
            monolithic_debug_calls=monolithic_debug_calls,
            backend=self.backend,
            node_outcomes=node_outcomes,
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
        )
