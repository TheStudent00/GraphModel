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
from Research.pyramid_graph_model.m3a_two_pass_ontology_pyramid import (
    M3ATwoPassOntologyPyramid,
    OntologyNodeSpec,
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
from Research.pyramid_graph_model.per_node_lab_verifier import (
    NodeVerificationOutcome,
    PerNodeLabVerifier,
    _invoke_node_checks,
    _parse_check_progress,
    synthesize_spec_driven_leaf_check,
)
from Research.pyramid_graph_model.rcg_input_certainty import (
    MultiAxisInputCertainty,
    format_certainty_annotated_statement,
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
    mindseye_telemetry: Dict[str, Any] = field(default_factory=dict)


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
        stage_checkpoint_dir: Optional[str | Path] = None,
        resume_from_stage: Optional[str] = None,
        reuse_saved_failed_waves: bool = False,
        leaf_probe_runner: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
    ) -> FiveModuleMindResult:
        """Execute full `M1 -> M2 -> M3A -> [M3B <-> M4 bottom-up waves] -> M5` pipeline with stage checkpoints."""
        import hashlib
        from types import SimpleNamespace
        from Research.pyramid_graph_model.lossless_trinity_pyramid import LosslessPyramidResult

        import time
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
                    }
                elif (
                    resume_from_stage in ("m3a_pass2", "waves")
                    and p2_ckpt_path is not None
                    and p2_ckpt_path.is_file()
                ):
                    sections_saved = list(m1_saved.get("sections") or [])
                    rehydrate_texts = [str(task_spec or "")[:1600]] + [
                        str(sec.get("text", "") if isinstance(sec, dict) else sec)[:900]
                        for sec in sections_saved[:2]
                    ]
                    rehydrate_items = [
                        {
                            "text": txt,
                            "tag": "m1.rehydrate.apex" if idx == 0 else f"m1.rehydrate.leaf_{idx - 1}",
                        }
                        for idx, txt in enumerate(rehydrate_texts[:3])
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
                    leaf_hs = enc_objs[1:3]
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
                    }
                    rehydrated_lids = [lid for lid in [_latent_id_of(apex_h), *[_latent_id_of(lh) for lh in leaf_hs]] if lid]
                    if m1_kv_path is not None and rehydrated_lids and hasattr(self.backend, "export_handles_snapshot"):
                        try:
                            snap = self.backend.export_handles_snapshot(rehydrated_lids)
                            _atomic_write_json(m1_kv_path, snap)
                        except Exception:
                            pass

        if m1_res is None:
            m1_res = self.m1.analyze(task_spec, self.backend, self.bridge)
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
                    },
                )
                if m1_kv_path is not None and all_lids_seen and hasattr(self.backend, "export_handles_snapshot"):
                    try:
                        snap = self.backend.export_handles_snapshot(all_lids_seen)
                        _atomic_write_json(m1_kv_path, snap)
                    except Exception:
                        pass

        m1_apex_id = _latent_id_of(getattr(svc_pyr, "apex_handle", None))
        m1_leaf_ids = [
            _latent_id_of(lh)
            for lh in (getattr(svc_pyr, "leaf_handles", None) or [])
            if _latent_id_of(lh)
        ]
        grounding_latent_ids = [lid for lid in [m1_apex_id, *m1_leaf_ids[:2]] if lid]
        _emit("m1_done", {"apex_latent_id": m1_apex_id, "leaf_count": len(m1_leaf_ids), "resumed": bool(m1_res.get("cache_hit"))})

        # 2. M2 Operations Coordinator (coder_liaison + lab_liaison, hidden ETA gated)
        m2_ckpt_path = (stages_dir / "stage_02_m2.json") if stages_dir is not None else None
        if (
            resume_from_stage in ("m2_coord", "m3a_pass1", "m3a_pass2", "waves")
            and m2_ckpt_path is not None
            and m2_ckpt_path.is_file()
        ):
            m2_dispatch = json.loads(m2_ckpt_path.read_text(encoding="utf-8"))
        else:
            m2_dispatch = self.m2.plan_and_dispatch(m1_res, ["coder_liaison", "lab_liaison"], self.backend)
            if m2_ckpt_path is not None:
                _atomic_write_json(m2_ckpt_path, m2_dispatch)
        _emit("m2_done", {"chronology_gate_g": m2_dispatch.get("chronology_gate_g")})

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
                score += sum(2 if (tok in ("expression", "precedence", "logical", "recursive", "token", "lexical", "field", "lookup", "comparison") and tok in ch_l) else (1 if tok in ch_l else 0) for tok in query_terms)
                if not is_define_line and len(ch) >= 240:
                    score += 3
                if idx in aligned_idxs and not is_define_line:
                    score += 2
                scored.append((score, -idx, f"SpecSection {idx + 1}:\n{ch[:2400]}"))
            scored.sort(reverse=True)
            return [item[2] for item in scored[:max_sections]]

        def _sync_bridge_node_lid(node_obj: OntologyNodeSpec) -> None:
            for circ in (getattr(self.bridge, "circuit", None), getattr(self.m3a, "rcg_circuit", None)):
                headers = getattr(circ, "headers", None)
                if isinstance(headers, dict) and node_obj.node_id in headers:
                    headers[node_obj.node_id].metadata["latent_id"] = node_obj.latent_id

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
                            "text": (
                                f"PlanPlanNode {n.node_id} ({n.kind})\n"
                                f"signature: {n.signature}\n"
                                f"inputs: {json.dumps(n.inputs)}\n"
                                f"outputs: {json.dumps(n.outputs)}\n"
                                f"summary: {n.summary}\n"
                                f"co_node_contracts: {json.dumps(n.co_node_contracts, sort_keys=True)}\n"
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
            self.m3a._nodes = dict(ont_res.nodes)
            self.m3a._last_root_id = ont_res.root_id
            self.m3a._register_rcg2(ont_res.nodes)
            for n in ont_res.nodes.values():
                _sync_bridge_node_lid(n)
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

        # 4. Bottom-Up Wave Synthesis (`M3B`) & Per-Node Verification (`PerNodeLabVerifier`)
        node_outcomes: Dict[str, NodeVerificationOutcome] = {}
        verified_code_by_id: Dict[str, str] = {}
        ordered_ids: List[str] = []
        resplit_done_nids: Set[str] = set()
        monolithic_debug_calls = 0
        producer_sample_sections: Dict[str, List[str]] = {}
        _CANONICAL_PRODUCER_QUERIES = (
            "active == true",
            "user.age >= -5 AND tier IN ['gold', 'silver']",
            "NOT false AND (score < 80 OR status != 'idle')",
        )

        def _is_producer_lexer_node(n_obj: OntologyNodeSpec) -> bool:
            if not n_obj.in_file:
                return False
            nm_l = str(n_obj.name or "").lower()
            sig_l = str(n_obj.signature or "").lower()
            return any(k in nm_l for k in ("token", "lex")) or "-> list[tuple" in sig_l

        def _harvest_live_producer_samples(prod_nid: str, prod_node: OntologyNodeSpec, deps_plus_prod_code: str) -> None:
            if not _is_producer_lexer_node(prod_node):
                return
            sample_script = f"""import json
CODE = json.loads({json.dumps(json.dumps(deps_plus_prod_code))})
SYM = {json.dumps(prod_node.name)}
QUERIES = json.loads({json.dumps(json.dumps(list(_CANONICAL_PRODUCER_QUERIES)))})
ns = {{}}
exec(compile(CODE, "<producer_sample_harvest>", "exec"), ns)
fn = ns.get(SYM)
samples = []
if callable(fn):
    for q in QUERIES:
        try:
            out = fn(q)
            samples.append({{"query": q, "tokens_repr": repr(out)}})
        except Exception as exc:
            samples.append({{"query": q, "error": f"{{type(exc).__name__}}: {{exc}}"}})
print("PRODUCER_SAMPLES_JSON:" + json.dumps({{"samples": samples}}))
"""
            samples_list: List[Dict[str, str]] = []
            if leaf_probe_runner is not None:
                try:
                    _rc, out_s, err_s = leaf_probe_runner(sample_script, f"prod-samples-{prod_node.name}")
                    for ln in reversed((out_s + "\n" + err_s).splitlines()):
                        if "PRODUCER_SAMPLES_JSON:" in ln:
                            samples_list = list(json.loads(ln.split("PRODUCER_SAMPLES_JSON:", 1)[1].strip()).get("samples") or [])
                            break
                except Exception:
                    samples_list = []
            else:
                import io
                from contextlib import redirect_stdout
                buf = io.StringIO()
                try:
                    with redirect_stdout(buf):
                        exec(compile(sample_script, "<producer_sample_harvest>", "exec"), {})
                    for ln in reversed(buf.getvalue().splitlines()):
                        if "PRODUCER_SAMPLES_JSON:" in ln:
                            samples_list = list(json.loads(ln.split("PRODUCER_SAMPLES_JSON:", 1)[1].strip()).get("samples") or [])
                            break
                except Exception:
                    samples_list = []
            if not samples_list:
                return
            lines = [f"VerifiedLiveProducerSamples ({prod_node.name} -> exact Python tuple outputs):"]
            for sm in samples_list:
                if "tokens_repr" in sm:
                    lines.append(f"  {prod_node.name}({sm['query']!r}) == {sm['tokens_repr']}")
            cert = MultiAxisInputCertainty(
                source_kind="callable_profile",
                source_node_id=prod_nid,
                direct_u=1.00,
                direct_tier="PROVEN_OBSERVATION",
                assoc_u=0.95,
                assoc_tier="1-HOP_VERIFIED_PREMISE",
                axiom_u=1.00,
                axiom_tier="LOCKED_SPEC_AXIOM",
                composite_u=0.99,
                certainty_f=0.99,
                attention_gain=2.40,
                rung_band=0,
                action_directive="Verified live producer outputs -- consumer MUST match these exact (tag, value) tuples",
                scope_u=1.0,
                scope_tier="VERIFIED_LOCAL_SCOPE",
                coverage_u=1.0,
                coverage_tier="EXACT_WITNESS_BOUNDARY",
                polarity_val=1.0,
                polarity_tier="CONSTRUCTIVE_PRESCRIPTION",
                freshness_u=1.0,
                freshness_tier="FRESH_CURRENT_EPOCH",
            )
            producer_sample_sections[prod_nid] = [format_certainty_annotated_statement("\n".join(lines), cert)]

        def _consumer_producer_sections(target_n: OntologyNodeSpec) -> List[str]:
            if not producer_sample_sections:
                return []
            nm_l = str(target_n.name or "").lower()
            sig_l = str(target_n.signature or "").lower()
            needs_tokens = (
                not target_n.in_file
                or any(k in nm_l for k in ("eval", "parse"))
                or any(k in sig_l for k in ("expr", "tokens", "list"))
            )
            if not needs_tokens:
                return []
            out_secs: List[str] = [
                (
                    "upstream_token_stream_contract: Your first parameter receives a flat "
                    "`list[tuple[str, object]]` of `(token_tag, token_value)` 2-tuples directly from the "
                    "verified upstream lexer (NOT pre-parsed nested AST lists or bare strings). Consume tokens "
                    "via an index cursor `pos` over `(tag, val) = tokens[pos]` (raising `QuerySyntaxError` on "
                    "unconsumed trailing tokens or unmatched parentheses)."
                )
            ]
            for secs in producer_sample_sections.values():
                out_secs.extend(secs)
            return out_secs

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

        def _resolve_check_fn(target_n: OntologyNodeSpec, target_nid: str) -> Optional[Callable[..., Tuple[bool, str]]]:
            cfn = checks_map.get(target_n.name)
            if cfn is None and (target_n.name == root_name or target_nid == ont_res.root_id):
                cfn = root_checks_fn
            if cfn is None:
                cfn = synthesize_spec_driven_leaf_check(
                    target_n, task_spec, run_probe_fn=leaf_probe_runner
                )
            return cfn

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
            spec_excerpts = _consumer_producer_sections(target_n) + _extract_aligned_spec_excerpts(target_n, ont_res.nodes, max_sections=2)
            all_other_syms = [
                n.name for n in ont_res.nodes.values() if n.name != target_n.name
            ] + [str(s) for s in required_symbols if str(s) != target_n.name]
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
                task_spec=task_spec,
            )
            node_outcomes[target_nid] = out
            verified_code_by_id[target_nid] = out.code
            if out.passed:
                full_prod_code = f"{deps_code.rstrip()}\n\n{out.code}" if deps_code.strip() else out.code
                _harvest_live_producer_samples(target_nid, target_n, full_prod_code)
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
                    recheck_ok = True
                    if check_fn is not None and not reuse_saved_failed_waves:
                        deps_code = _assemble_bottom_up_code([x for x in ordered_ids if x != nid], verified_code_by_id)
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
                        if outcome.passed:
                            deps_code_res = _assemble_bottom_up_code([x for x in ordered_ids if x != nid], verified_code_by_id)
                            full_res_code = f"{deps_code_res.rstrip()}\n\n{outcome.code}" if deps_code_res.strip() else outcome.code
                            _harvest_live_producer_samples(nid, node, full_res_code)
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

                def _is_non_exception_node(cand_nid: str) -> bool:
                    cn = ont_res.nodes[cand_nid]
                    return cn.kind != "exception" and not cn.name.endswith(("Error", "Exception"))

                def _is_clean_delegating_composer(cand_nid: str) -> bool:
                    cn = ont_res.nodes[cand_nid]
                    if cn.in_file or len(cn.sub_node_ids) < 2:
                        return False
                    cn_subs = [ont_res.nodes[cid] for cid in cn.sub_node_ids if cid in ont_res.nodes]
                    cn_deps = _assemble_bottom_up_code([x for x in ordered_ids if x != cand_nid], verified_code_by_id)
                    try:
                        from .per_node_lab_verifier import _check_composer_ast_delegation
                    except ImportError:
                        from per_node_lab_verifier import _check_composer_ast_delegation
                    return (
                        _check_composer_ast_delegation(verified_code_by_id.get(cand_nid, ""), cn, cn_subs, cn_deps)
                        is None
                    )

                untried_workers = [
                    x for x in reversed(ordered_ids)
                    if x not in repaired_nids_seen
                    and _is_non_exception_node(x)
                    and not _is_clean_delegating_composer(x)
                ]
                target_nid = ""
                for sym in implicated:
                    matched = [
                        x for x in ordered_ids
                        if ont_res.nodes[x].name == sym
                        and _is_eligible_target(x, sym)
                        and not _is_clean_delegating_composer(x)
                        and x not in repaired_nids_seen
                    ]
                    if matched:
                        target_nid = matched[0]
                        break
                if not target_nid and untried_workers:
                    failing_untried = [
                        x for x in untried_workers
                        if node_outcomes.get(x) is not None and not node_outcomes[x].passed
                    ]
                    target_nid = failing_untried[0] if failing_untried else untried_workers[0]
                if not target_nid and implicated:
                    matched = [
                        x for x in ordered_ids
                        if ont_res.nodes[x].name == implicated[0]
                        and _is_eligible_target(x, implicated[0])
                        and (not _is_clean_delegating_composer(x) or not untried_workers)
                    ]
                    if matched:
                        target_nid = matched[0]
                if not target_nid:
                    failing_ids = [
                        x for x in reversed(ordered_ids)
                        if node_outcomes.get(x) is not None
                        and not node_outcomes[x].passed
                        and (not _is_clean_delegating_composer(x) or not untried_workers)
                    ]
                    target_nid = failing_ids[0] if failing_ids else ordered_ids[-1]
                repaired_nids_seen.append(target_nid)

                target_node = ont_res.nodes[target_nid]
                target_code = verified_code_by_id.get(target_nid, "")
                assert len(target_code.splitlines()) <= MAX_ISOLATED_NODE_LINES + 15, (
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
                    extra_context_sections=_consumer_producer_sections(target_node) + _extract_aligned_spec_excerpts(target_node, ont_res.nodes, max_sections=2),
                    grounding_latent_ids=grounding_latent_ids,
                    max_repair_rounds=2,
                    leaf_probe_runner=leaf_probe_runner,
                    task_spec=task_spec,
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
        if hasattr(self.bridge, "git_axis"):
            self.bridge.current_commit_sha = self.bridge.git_axis.commit_stage_transition(
                "m5_done",
                {"root_name": root_name, "root_verified": bool(root_verified)},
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
            mindseye_telemetry=mindseye_telemetry,
        )
