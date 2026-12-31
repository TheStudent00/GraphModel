"""End-to-End 5-Pillar Real Integration Test (Phase B Wave 2).

Wires ALL 5 real Phase B packages (`rcg`, `protocol`, `module_arch`, `laboratory`, `mind`)
together against a deterministic fake 48-layer KV server backend with zero mocks for any
of the 5 cognitive pillars.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_PGM_DIR = _TESTS_DIR.parent
_RESEARCH_DIR = _PGM_DIR.parent
_REPO_ROOT = _RESEARCH_DIR.parent
_DEFAULT_DEPS = Path(
    os.environ.get("GRAPHMODEL_DEPS_DIR", "").strip()
    or str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs")
)
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_PGM_DIR), str(_DEFAULT_DEPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import Research.pyramid_graph_model as pgm  # noqa: E402
from Research.pyramid_graph_model.laboratory import (  # noqa: E402
    IsolatedCodeRunner,
    LeafWitness,
    MechanicalSolverBoard,
    VerdictAndBlameRouter,
    build_hole_spec_from_witnesses,
)
from Research.pyramid_graph_model.mind import (  # noqa: E402
    STATUS_ESCALATED_SOLVED_VS_OPEN,
    STATUS_VERIFIED_DELIVERED,
    FiveModulePyramidMind,
    M1InputAnalysisModule,
    M2OperationsCoordinatingModule,
    M3ATwoPassOntologyPyramid,
    M3BTodoDepthPyramid,
    M3CTestAuthorPyramid,
    M4LaboratoryVerificationModule,
    M5FinalDeliveryModule,
    compile_rcg1_planplan_tree,
    detect_missing_symbol_short_circuit,
    group_target_body_ast_blocks,
)
from Research.pyramid_graph_model.mind.m3.m3a_architecture_planning import (  # noqa: E402
    M1FallbackPyramid,
    OntologyNodeSpec,
    TwoPassExpansionStats,
)
from Research.pyramid_graph_model.module_arch import (  # noqa: E402
    LosslessMultiBasisPyramid,
    LosslessTrinity,
)
from Research.pyramid_graph_model.protocol import (  # noqa: E402
    MindLogisticsBus,
    RCGReferenceEnvelope,
    assert_reference_only_envelope,
    audit_envelope_transcript,
    build_reference_envelope,
)
from Research.pyramid_graph_model.rcg import (  # noqa: E402
    ActiveRCGCircuit,
    PlanPlanNodeSpec,
    RCGConnectorRegistry,
    TwoRCGBridge,
)


class FakeKVServerBackend:
    """Deterministic fake 48-layer KV server backend (mirrors Colab relay API cleanly)."""

    def __init__(
        self,
        generate_handler: Optional[Callable[[str, str, Sequence[str]], str]] = None,
    ) -> None:
        self.generate_handler = generate_handler
        self._counter = 0
        self.local_handles: Dict[str, SimpleNamespace] = {}
        self.latent_store: Dict[str, Dict[str, Any]] = {}
        self.encode_calls: List[List[Dict[str, Any]]] = []
        self.mix_calls: List[List[Dict[str, Any]]] = []
        self.generate_calls: List[Dict[str, Any]] = []

    def _alloc(self, text: str, role: str) -> SimpleNamespace:
        self._counter += 1
        lid = f"lat_kv_{self._counter:04d}"
        digest = hashlib.sha256(f"{lid}:{text}".encode("utf-8")).digest()
        sig64 = [round((digest[i % len(digest)] / 255.0) * 2.0 - 1.0, 4) for i in range(64)]
        handle = SimpleNamespace(
            latent_id=lid,
            shape=(1, 48, 8),
            sig64=sig64,
            top_tokens=[],
            elapsed_ms=0.1,
            role=role,
            source_text=text,
        )
        self.local_handles[lid] = handle
        self.latent_store[lid] = {"latent_id": lid, "text": text, "role": role, "sig64": sig64}
        return handle

    def encode_batch(self, items: Sequence[Dict[str, Any]], max_vecs: int = 0) -> List[SimpleNamespace]:
        del max_vecs
        batch = list(items)
        self.encode_calls.append(batch)
        return [
            self._alloc(str(it.get("text", "")), str(it.get("tag", it.get("role", "encode"))))
            for it in batch
        ]

    def mix_batch(self, ops: Sequence[Dict[str, Any]], **kwargs: Any) -> List[SimpleNamespace]:
        del kwargs
        batch = list(ops)
        self.mix_calls.append(batch)
        return [
            self._alloc(str(op.get("instruction", "")), str(op.get("role", "mix")))
            for op in batch
        ]

    def generate(
        self,
        *,
        system: str = "",
        latent_ids: Sequence[str] = (),
        prompt: str = "",
        max_tokens: int = 512,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        self.generate_calls.append(
            {
                "system": system,
                "latent_ids": list(latent_ids),
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
                **kwargs,
            }
        )
        txt = self.generate_handler(system, prompt, latent_ids) if self.generate_handler else ""
        return {"text": txt}

    def inspect(self, latent_id: str, max_tokens: int = 16) -> Optional[Dict[str, Any]]:
        del max_tokens
        rec = self.latent_store.get(str(latent_id))
        return dict(rec) if rec is not None else None

    def export_handles_snapshot(self, latent_ids: Sequence[str]) -> Dict[str, Any]:
        return {
            "handles": {
                lid: dict(self.latent_store[lid])
                for lid in latent_ids
                if lid in self.latent_store
            }
        }

    def import_handles_snapshot(self, snapshot: Dict[str, Any]) -> None:
        for lid, rec in (snapshot.get("handles") or {}).items():
            self.latent_store[lid] = dict(rec)
            self.local_handles[lid] = SimpleNamespace(
                latent_id=lid,
                shape=(1, 48, 8),
                sig64=list(rec.get("sig64") or [0.0] * 64),
                top_tokens=[],
                elapsed_ms=0.0,
                role=str(rec.get("role", "restored")),
                source_text=str(rec.get("text", "")),
            )


def test_package_top_level_phase_b_exports_and_wiring() -> None:
    assert pgm.rcg is not None
    assert pgm.protocol is not None
    assert pgm.module_arch is not None
    assert pgm.laboratory is not None
    assert pgm.mind is not None
    assert pgm.PhaseBTwoRCGBridge is TwoRCGBridge
    assert pgm.PhaseBFiveModulePyramidMind is FiveModulePyramidMind
    assert pgm.RCGReferenceEnvelope is RCGReferenceEnvelope
    assert pgm.assert_reference_only_envelope is assert_reference_only_envelope

    m4 = M4LaboratoryVerificationModule()
    assert isinstance(m4.general_verifier, IsolatedCodeRunner)


def test_five_pillar_end_to_end_pipeline_zero_violations_and_zero_llm_m4_m5(
    tmp_path: Path,
) -> None:
    archive_dir = tmp_path / "rcg1_archive"
    run_dir = tmp_path / "run_out"
    plan_dir = tmp_path / "rcg1_planning"
    stages_dir = run_dir / "stages"

    bridge = TwoRCGBridge(archive_root=archive_dir, vault_dir=tmp_path / "bridge_vault")
    assert isinstance(bridge.circuit, ActiveRCGCircuit)
    assert isinstance(bridge.connector_registry, RCGConnectorRegistry)

    def _gen(system: str, prompt: str, _lids: Sequence[str]) -> str:
        if "Emit ONLY compact YAML" in system and "module: math_clamp_mod" in prompt:
            return """
needs_subparts: true
description: Bounded integer clamping utility exposing clamp_nonneg.
parts:
  - name: clamp_nonneg
    kind: function
    needs_subparts: false
    estimated_lines: 6
    description: Return x if x >= 0 else 0.
    signature: "def clamp_nonneg(x: int) -> int:"
    inputs:
      - name: x
        type: int
        description: input integer
    outputs:
      - name: clamped
        type: int
        description: non-negative integer
"""
        if "Emit ONLY compact YAML" in system and "parts" in prompt:
            return """
needs_subparts: false
description: Return x if x >= 0 else 0.
signature: "def clamp_nonneg(x: int) -> int:"
inputs:
  - name: x
    type: int
    description: input integer
outputs:
  - name: clamped
    type: int
    description: non-negative integer
"""
        if "planned_functions:" in prompt:
            return "merge_groups: []\nshared_interfaces: []\n"
        if "Define IO_CASES" in system:
            return (
                "```python\n"
                "IO_CASES = [\n"
                "    {'fn': 'clamp_nonneg', 'args': [7], 'kwargs': {}, 'expected': 7},\n"
                "    {'fn': 'clamp_nonneg', 'args': [-3], 'kwargs': {}, 'expected': 0},\n"
                "]\n"
                "```"
            )
        return "```python\ndef clamp_nonneg(x: int) -> int:\n    return x if x >= 0 else 0\n```"

    backend = FakeKVServerBackend(_gen)
    mind = FiveModulePyramidMind(backend=backend, bridge=bridge)
    assert isinstance(mind.m1, M1InputAnalysisModule)
    assert isinstance(mind.m2, M2OperationsCoordinatingModule)
    assert isinstance(mind.m3a, M3ATwoPassOntologyPyramid)
    assert isinstance(mind.m3b, M3BTodoDepthPyramid)
    assert isinstance(mind.m3c, M3CTestAuthorPyramid)
    assert isinstance(mind.m4, M4LaboratoryVerificationModule)
    assert isinstance(mind.m4.general_verifier, IsolatedCodeRunner)
    assert isinstance(mind.m5, M5FinalDeliveryModule)

    spec = """# Bounded Math Utility
DEFINE clamp_nonneg: clamp_nonneg(x: int) -> int
Rule: clamp_nonneg returns x when x >= 0, otherwise returns 0.

```json
[{"fn": "clamp_nonneg", "args": [-5], "expected": 0}]
```
"""
    res = mind.run(
        spec,
        root_name="math_clamp_mod",
        required_symbols=["clamp_nonneg"],
        planplan_out_dir=plan_dir,
        stage_checkpoint_dir=stages_dir,
        run_dir=run_dir,
    )

    # (a) Pipeline completion & 0 raw-payload envelope violations
    assert res.m5_delivered is True
    assert res.root_verified is True
    assert res.m5_delivery_status == STATUS_VERIFIED_DELIVERED
    assert res.stage_audit["passed"] is True
    assert res.m5_boundary_audit["all_boundaries_held"] is True
    assert res.logistics_bus is not None
    exported = res.logistics_bus.export_messages()
    assert exported["protocol_version"] == "rcg_reference_only_v1"
    assert exported["total_envelopes"] >= 6

    audit = audit_envelope_transcript(
        run_dir / "stage_messages.json",
        md_path=run_dir / "stage_messages_transcript.md",
        bridge=bridge,
        strict=True,
    )
    assert audit["passed"] is True
    assert audit["violation_count"] == 0
    assert audit["eta_leak_count"] == 0

    # (b) Zero LLM calls in M4 and M5
    assert mind.m4.m4_llm_calls == 0
    assert mind.m5.m5_llm_calls == 0
    assert res.general_lab_summary["m4_llm_calls"] == 0
    assert res.general_lab_summary["m5_llm_calls"] == 0
    assert res.m5_package is not None
    assert res.m5_package.telemetry["m5_llm_calls"] == 0
    assert res.mindseye_telemetry.get("m5_llm_calls") == 0

    # (f) Folder-backed RCG 1 PlanPlan (0 has_core: false) + MindsEye telemetry (@rcg/self/mind/*)
    root_plan_spec = PlanPlanNodeSpec(
        node_id=res.ontology_result.root_id or "math_clamp_mod",
        name="math_clamp_mod",
        level=0,
        designation="grouping",
        super_node_id=None,
        sub_node_ids=["math_clamp_mod.clamp_nonneg"],
        definition="Root grouping for math_clamp_mod.",
        certainty_u=0.95,
        verified_rung0=True,
    )
    leaf_plan_spec = PlanPlanNodeSpec(
        node_id="math_clamp_mod.clamp_nonneg",
        name="clamp_nonneg",
        level=1,
        designation="code (function)",
        super_node_id=root_plan_spec.node_id,
        definition="Return x if x >= 0 else 0.",
        contract_signature="def clamp_nonneg(x: int) -> int:",
        certainty_u=0.96,
        verified_rung0=True,
    )
    compiled = compile_rcg1_planplan_tree(
        [root_plan_spec, leaf_plan_spec],
        bridge=bridge,
        plan_subdir="RCG1_M5_Plan",
        run_strict_gate=False,
    )
    m5_plan_dir = compiled["plan_dir"]
    md_files = list(m5_plan_dir.rglob("*.md"))
    assert len(md_files) >= 6
    for mf in md_files:
        txt = mf.read_text(encoding="utf-8")
        assert "has_core: false" not in txt
        assert "has_core: true" not in txt
        assert "\ninline:" not in txt
    assert bridge.has_rcg_ref("@rcg/self/mind")
    assert bridge.has_rcg_ref("@rcg/self/mind/orchestrator")
    assert bridge.has_rcg_ref("@rcg/self/mind/telemetry")
    assert (bridge.archive_root / ".mindseye" / "meta_runs.jsonl").is_file()


def test_five_pillar_turn10_m3a_bug1_and_m3b_bug2_real_wiring(tmp_path: Path) -> None:
    bridge = TwoRCGBridge(archive_root=tmp_path / "arch", vault_dir=tmp_path / "vault")
    circuit = bridge.circuit

    # (c) Turn-10 M3A Bug #1: duplicate sibling sub_node dropped & replaced with typed depends_on connector
    def _m3a_gen(system: str, prompt: str, _lids: Sequence[str]) -> str:
        if "Emit ONLY compact YAML" in system:
            return """
needs_subparts: true
description: Pipeline using validate_record and format_record.
parts:
  - name: validate_record
    kind: function
    needs_subparts: false
    estimated_lines: 6
    description: Validate record dictionary.
    signature: "def validate_record(data: dict) -> dict:"
    inputs:
      - name: data
        type: dict
        description: raw input
    outputs:
      - name: valid
        type: dict
        description: validated input
  - name: format_record
    kind: function
    needs_subparts: false
    estimated_lines: 6
    description: Format validated record string.
    signature: "def format_record(data: dict) -> str:"
    inputs:
      - name: data
        type: dict
        description: validated input
    outputs:
      - name: text
        type: str
        description: formatted output
"""
        return "merge_groups: []\nshared_interfaces: []\n"

    backend = FakeKVServerBackend(_m3a_gen)
    m3a = M3ATwoPassOntologyPyramid(backend, rcg_circuit=circuit, rcg_bridge=bridge, recurrent_steps=1)

    root_n = OntologyNodeSpec(
        node_id="pkg",
        name="pkg",
        kind="package",
        level=0,
        addr="0",
        in_file=False,
        sub_node_ids=["pkg.validate_record", "pkg.compose_record"],
    )
    val_n = OntologyNodeSpec(
        node_id="pkg.validate_record",
        name="validate_record",
        kind="function",
        level=1,
        addr="0_0",
        in_file=True,
        super_node_id="pkg",
        signature="def validate_record(data: dict) -> dict:",
        latent_id=backend.encode_batch([{"text": "validate_record"}])[0].latent_id,
    )
    comp_n = OntologyNodeSpec(
        node_id="pkg.compose_record",
        name="compose_record",
        kind="function",
        level=1,
        addr="0_1",
        in_file=False,
        super_node_id="pkg",
        signature="def compose_record(data: dict) -> str:",
        latent_id=backend.encode_batch([{"text": "compose_record"}])[0].latent_id,
    )
    draft_nodes = {"pkg": root_n, "pkg.validate_record": val_n, "pkg.compose_record": comp_n}
    sec_h = backend.encode_batch([{"text": "sec"}])[0].latent_id
    apex_h = backend.encode_batch([{"text": "apex"}])[0].latent_id
    m1_view = M1FallbackPyramid(
        apex_handle=apex_h,
        overview_handle=apex_h,
        global_up_tiers=[[sec_h], [apex_h]],
        global_down_tiers=[[apex_h], [sec_h]],
        section_handles=[sec_h],
        sections=[{"section_id": "sec_0", "text": "validate_record and compose_record", "latent_id": sec_h}],
    )
    stats = TwoPassExpansionStats()
    subs = m3a._expand_branch_pass1(comp_n, draft_nodes, m1_view, stats, is_subpyramid=False)
    sub_names = [s["name"] for s in subs]
    assert "validate_record" not in sub_names
    assert "compose_record_validate_record" not in sub_names
    assert "format_record" in sub_names
    assert stats.depends_on_deduplicated == 1
    assert "validate_record" in comp_n.dependencies
    assert any(
        e.src_id == "pkg.compose_record" and e.dst_id == "pkg.validate_record" and e.edge_type == "depends_on"
        for e in circuit.edges
    )

    # (d) Turn-10 M3B Bug #2:
    # 1. Missing-symbol fast short-circuit BEFORE 3D escalation (0 LLM/mix calls)
    m3b = M3BTodoDepthPyramid()
    buggy_math = "def hyp(a: float, b: float) -> float:\n    return math.hypot(a, b)\n"
    sc = detect_missing_symbol_short_circuit(
        buggy_math,
        failure_report="NameError: name 'math' is not defined",
        target_fn_name="hyp",
    )
    assert sc is not None and "import math" in sc["patched_code"]

    gen_calls_before = len(backend.generate_calls)
    mix_calls_before = len(backend.mix_calls)
    hyp_node = OntologyNodeSpec(
        node_id="pkg.hyp",
        name="hyp",
        kind="function",
        level=1,
        addr="0_2",
        signature="def hyp(a: float, b: float) -> float:",
    )
    rep_txt, rep_ctx = m3b.run_repair_report_3d_pyramid(
        hyp_node,
        buggy_math,
        ["NameError: name 'math' is not defined"],
        backend,
        bridge,
    )
    assert rep_ctx["short_circuited"] is True
    assert "import math" in rep_ctx["short_circuit_fix"]
    assert len(backend.generate_calls) == gen_calls_before
    assert len(backend.mix_calls) == mix_calls_before

    # 2. simplify_compound_lines_on_escalation dormant on passing Round 0, active on escalated dense line
    clean_r0 = "def add_pair(a: int, b: int) -> int:\n    total = a + b\n    return total\n"
    out_r0, mod_r0, lines_r0 = m3b.simplify_compound_lines_on_escalation(
        clean_r0, backend, target_fn_name="add_pair", round_idx=0, prior_failure_present=False
    )
    assert not mod_r0 and lines_r0 == [] and out_r0 == clean_r0

    dense_code = "def dense_op(a: int, b: int) -> int:\n    return outer(inner(abs(a)), helper(max(a, b)))\n"
    out_esc, mod_esc, lines_esc = m3b.simplify_compound_lines_on_escalation(
        dense_code, backend, target_fn_name="dense_op", round_idx=1, prior_failure_present=True
    )
    assert mod_esc and len(lines_esc) >= 1 and "_step_" not in out_esc and "_cond_" not in out_esc
    ast.parse(out_esc)

    # 3. group_target_body_ast_blocks scopes strictly to target body with 100% line coverage
    combo = (
        "class PreambleErr(ValueError):\n"
        "    pass\n\n"
        "def target_sum(items: list) -> int:\n"
        "    \"\"\"Docstring excluded.\"\"\"\n"
        "    acc = 0\n"
        "    for item in items:\n"
        "        acc += item\n"
        "    return acc\n"
    )
    blocks = group_target_body_ast_blocks(combo, "target_sum")
    assert len(blocks) >= 2
    covered = {ln for b in blocks for ln in b["line_numbers"]}
    assert 1 not in covered and 2 not in covered
    assert {6, 7, 8, 9}.issubset(covered)


def test_five_pillar_m3c_circuit_conflict_m4_blame_and_mechanical_board(tmp_path: Path) -> None:
    bridge = TwoRCGBridge(archive_root=tmp_path / "arch_conflict", vault_dir=tmp_path / "vault_conflict")
    bus = MindLogisticsBus()

    def _m3c_gen(_sys: str, _prompt: str, _lids: Sequence[str]) -> str:
        return (
            "```python\n"
            "IO_CASES = [\n"
            "    {'fn': 'normalize_tag', 'args': [' Alpha '], 'kwargs': {}, 'expected': 'alpha'},\n"
            "    {'fn': 'normalize_tag', 'args': ['Beta'], 'kwargs': {}, 'expected': 'beta'},\n"
            "]\n"
            "```"
        )

    backend = FakeKVServerBackend(_m3c_gen)

    # Register worked-example data node & buggy M3B candidate (returns uppercase instead of lowercase)
    bridge.register_node(
        "@rcg/input_analysis/data/tag_cases",
        {
            "kind": "data",
            "worked_examples_by_symbol": {
                "normalize_tag": [{"fn": "normalize_tag", "args": [" Tag "], "kwargs": {}, "expected": "tag"}]
            },
            "description": "Verbatim data examples for normalize_tag",
        },
    )
    bridge.register_node(
        "@rcg/code/node/normalize_tag",
        {
            "kind": "code",
            "node_id": "mod.normalize_tag",
            "name": "normalize_tag",
            "node_kind": "helper",
            "signature": "def normalize_tag(tag: str) -> str:",
            "description": "Normalize tag to lowercase stripped string.",
            "code": "def normalize_tag(tag: str) -> str:\n    return tag.strip().upper()\n",
        },
    )
    bridge.circuit.received_context["mod.normalize_tag"] = {
        "inherited_contracts": ["normalize_tag must always return lowercase text."]
    }

    m3c = M3CTestAuthorPyramid()
    req_env = build_reference_envelope(
        sender_module="operations_coordinating",
        receiver_module="code_builder",
        target_ref="@rcg/code/node/normalize_tag",
        ref_ids=("@rcg/input_analysis/data/tag_cases",),
        relation="requests_test_authoring",
        intent="author_tests",
        bridge=bridge,
    )
    bus.route_logistics_envelope(req_env, bridge=bridge)

    # (e) M3C direct ActiveRCGCircuit querying + CONFLICT_FLAGGED_M3B_VS_M3C conflict node & edge
    out_env = m3c.author_node_io_cases(req_env, bridge=bridge, backend=backend)
    assert_reference_only_envelope(out_env, bridge=bridge, verify_registered=True)
    assert out_env.relation == "flags_conflict"
    assert any(r.startswith("@rcg/conflict/") for r in out_env.ref_ids)
    assert any(e.edge_type == "m3b_vs_m3c_conflict" for e in bridge.circuit.edges)
    bus.route_logistics_envelope(out_env, bridge=bridge, force_direct=True)

    # Verify M4 with real IsolatedCodeRunner + MechanicalSolverBoard solves normalize_tag mechanically (0 LLM calls)
    test_rec = bridge.dereference_rcg_refs([out_env.target_ref])[out_env.target_ref]
    bridge.register_node(
        "@rcg/code/node/normalize_tag",
        {
            "kind": "code",
            "node_id": "mod.normalize_tag",
            "symbol_name": "normalize_tag",
            "code": "def normalize_tag(tag: str) -> str:\n    return tag.strip().upper()\n",
            "test_code": test_rec["test_code"],
            "test_source": "m3c",
        },
    )
    m4_req = build_reference_envelope(
        sender_module="code_builder",
        receiver_module="laboratory",
        target_ref="@rcg/code/node/normalize_tag",
        ref_ids=(out_env.target_ref,),
        relation="submits_for_verification",
        intent="verify_node",
        bridge=bridge,
    )
    bus.route_logistics_envelope(m4_req, bridge=bridge, force_direct=True)

    m4_mech = M4LaboratoryVerificationModule()
    mech_verdict_env = m4_mech.verify_node_bottom_up(m4_req, bridge=bridge)
    assert m4_mech.m4_llm_calls == 0
    assert_reference_only_envelope(mech_verdict_env, bridge=bridge, verify_registered=True)
    assert mech_verdict_env.relation == "reports_verdict"
    assert m4_mech.last_verdict is not None
    assert m4_mech.last_verdict.passed is True
    assert m4_mech.last_verdict.mechanical_solver_name != ""
    bus.route_logistics_envelope(mech_verdict_env, bridge=bridge, force_direct=True)

    # Verify M4 with enable_mechanical_leaf_solver=False preserves blame + CONFLICT_FLAGGED_M3B_VS_M3C
    sub_spec = {"node_id": "mod.helper_mul", "name": "helper_mul", "kind": "function"}
    bridge.register_node(
        "@rcg/code/node/calc_composed",
        {
            "kind": "code",
            "node_id": "mod.calc_composed",
            "symbol_name": "calc_composed",
            "code": "def calc_composed(x: int) -> int:\n    return helper_mul(x)\n",
            "assembled_deps_code": "def helper_mul(x: int) -> int:\n    return x + 1\n",
            "direct_sub_nodes": [sub_spec],
            "test_code": "IO_CASES = [{'fn': 'calc_composed', 'args': [3], 'kwargs': {}, 'expected': 9}]\n",
            "test_source": "m3c",
            "repair_report": "Root cause in helper_mul: returned x + 1 instead of x * 3.",
        },
    )
    m4_conflict_req = build_reference_envelope(
        sender_module="code_builder",
        receiver_module="laboratory",
        target_ref="@rcg/code/node/calc_composed",
        relation="submits_for_verification",
        intent="verify_node",
        bridge=bridge,
    )
    bus.route_logistics_envelope(m4_conflict_req, bridge=bridge, force_direct=True)

    m4 = M4LaboratoryVerificationModule(enable_mechanical_leaf_solver=False)
    verdict_env = m4.verify_node_bottom_up(m4_conflict_req, bridge=bridge)
    assert m4.m4_llm_calls == 0
    assert_reference_only_envelope(verdict_env, bridge=bridge, verify_registered=True)
    assert verdict_env.relation == "routes_blame"
    assert any(r.startswith("@rcg/lab/blame/") for r in verdict_env.ref_ids)
    assert any(r.startswith("@rcg/lab/conflict/") for r in verdict_env.ref_ids)
    assert m4.last_verdict is not None
    assert m4.last_verdict.passed is False
    assert m4.last_verdict.is_non_crashing_value_mismatch is True
    assert any(
        c.get("status") == "CONFLICT_FLAGGED_M3B_VS_M3C"
        for c in m4.last_verdict.conflict_reports
    )
    bus.route_logistics_envelope(verdict_env, bridge=bridge, force_direct=True)

    # Also verify MechanicalSolverBoard + VerdictAndBlameRouter from Pillar 3 against real ActiveRCGCircuit
    board = MechanicalSolverBoard(circuit=bridge.circuit)
    hole = build_hole_spec_from_witnesses(
        hole_id="mod.inc::leaf",
        super_node_id="mod.inc",
        fn_name="inc",
        param_names=["x"],
        signature="def inc(x: int) -> int:",
        witnesses=[
            LeafWitness(fn_name="inc", param_names=("x",), args=(1,), expected=2),
            LeafWitness(fn_name="inc", param_names=("x",), args=(4,), expected=5),
        ],
    )
    mech_res = board.dispatch_shared_solver_board(hole, node_id="@rcg/code/node/inc")
    assert mech_res.m4_llm_calls == 0
    assert mech_res.m3_calls == 0

    router = VerdictAndBlameRouter(circuit=bridge.circuit, connector_registry=bridge.connector_registry)
    assert router is not None

    msg_json = tmp_path / "conflict_stage_messages.json"
    msg_md = tmp_path / "conflict_stage_messages.md"
    bus.export_messages(msg_json)
    bus.export_transcript(msg_md)
    audit = audit_envelope_transcript(msg_json, md_path=msg_md, bridge=bridge, strict=True)
    assert audit["passed"] is True
    assert audit["violation_count"] == 0


def test_multi_wave_oop_single_source_deps_and_no_round0_atomic_lines(tmp_path: Path) -> None:
    """Turn-10 regression gate: multi-wave single-source deps, zero Round-0 _step_k, OOP method folding, live wave flush."""
    from Research.pyramid_graph_model.mind.orchestrator import _assemble_bottom_up_code

    bridge = TwoRCGBridge(archive_root=tmp_path / "arch_mw", vault_dir=tmp_path / "vault_mw")
    bus = MindLogisticsBus()
    m4 = M4LaboratoryVerificationModule(enable_mechanical_leaf_solver=False)

    # Wave 0: two exception classes; node 1 gets node 0 as dependency via @rcg/code/deps/*
    # AND intentionally also passes redundant legacy assembled_deps_code to prove M4 deduplicates safely.
    exc0_code = "class CustomSyntaxError(ValueError):\n    pass\n"
    exc1_code = "class CustomEvalError(ValueError):\n    pass\n"
    exc0_spec = OntologyNodeSpec(
        node_id="mini.customsyntaxerror",
        name="CustomSyntaxError",
        kind="exception",
        level=1,
        addr="0_0",
        signature="class CustomSyntaxError(ValueError):",
    )
    exc1_spec = OntologyNodeSpec(
        node_id="mini.customevalerror",
        name="CustomEvalError",
        kind="exception",
        level=1,
        addr="0_1",
        signature="class CustomEvalError(ValueError):",
    )
    bridge.register_node(
        "@rcg/code/node/mini.customevalerror",
        {
            "kind": "code",
            "node_id": "mini.customevalerror",
            "symbol_name": "CustomEvalError",
            "node_spec": exc1_spec,
            "code": exc1_code,
            "assembled_deps_code": exc0_code,  # legacy duplicate must be deduplicated against deps ref
        },
    )
    bridge.register_node(
        "@rcg/code/deps/mini.customevalerror",
        {"kind": "dependency_code", "code": exc0_code},
    )
    env_exc1 = build_reference_envelope(
        sender_module="code_builder",
        receiver_module="laboratory",
        target_ref="@rcg/code/node/mini.customevalerror",
        ref_ids=("@rcg/code/deps/mini.customevalerror",),
        relation="submits_for_verification",
        intent="verify_node",
        bridge=bridge,
    )
    bus.route_logistics_envelope(env_exc1, bridge=bridge, force_direct=True)
    v_exc1 = m4.verify_node_bottom_up(env_exc1, bridge=bridge)
    assert m4.m4_llm_calls == 0
    assert m4.last_verdict is not None
    assert m4.last_verdict.passed is True
    assert "Duplicate top-level definition" not in m4.last_verdict.report
    bus.route_logistics_envelope(v_exc1, bridge=bridge, force_direct=True)

    # Wave 1: OOP method helper with dense expression — verify NO Round-0 normalize_to_atomic_lines (_step_k)
    # and zero Duplicate top-level definition across 2+ prior wave nodes.
    parse_spec = OntologyNodeSpec(
        node_id="mini.run_mini.parse_tok",
        name="parse_tok",
        kind="function",
        level=2,
        addr="0_2_0",
        signature="def parse_tok(self, text: str) -> str:",
        metadata={"oop_role": "method", "oop_owner_class": "_MiniComp", "oop_method_name": "parse_tok"},
    )
    eval_spec = OntologyNodeSpec(
        node_id="mini.run_mini.eval_tok",
        name="eval_tok",
        kind="function",
        level=2,
        addr="0_2_1",
        signature="def eval_tok(self, tok: str) -> int:",
        metadata={"oop_role": "method", "oop_owner_class": "_MiniComp", "oop_method_name": "eval_tok"},
    )
    comp_spec = OntologyNodeSpec(
        node_id="mini.run_mini__component_class",
        name="_MiniComp",
        kind="class",
        level=1,
        addr="0_3",
        signature="class _MiniComp:",
        metadata={"oop_role": "component_class"},
    )
    entry_spec = OntologyNodeSpec(
        node_id="mini.run_mini",
        name="run_mini",
        kind="function",
        level=1,
        addr="0_4",
        signature="def run_mini(text: str) -> int:",
    )

    parse_code = (
        "def parse_tok(self, text: str) -> str:\n"
        "    if not isinstance(text, str) or not text.strip():\n"
        "        raise CustomSyntaxError('empty')\n"
        "    return text.strip().lower()\n"
    )
    eval_code = (
        "def eval_tok(self, tok: str) -> int:\n"
        "    if not tok.isdigit():\n"
        "        raise CustomEvalError('not_int')\n"
        "    return int(tok) * 2\n"
    )
    entry_code = (
        "def run_mini(text: str) -> int:\n"
        "    comp = _MiniComp()\n"
        "    tok = comp.parse_tok(text)\n"
        "    return comp.eval_tok(tok)\n"
    )

    # Verify parse_tok under M4 with deps passed strictly via @rcg/code/deps/*
    deps_w1 = f"{exc0_code}\n{exc1_code}"
    bridge.register_node(
        "@rcg/code/node/mini.run_mini.parse_tok",
        {
            "kind": "code",
            "node_id": parse_spec.node_id,
            "symbol_name": "parse_tok",
            "node_spec": parse_spec,
            "code": parse_code,
            "test_code": "IO_CASES = [{'fn': 'parse_tok', 'args': [' 42 '], 'kwargs': {}, 'expected': '42'}]\n",
            "test_source": "m3c",
        },
    )
    bridge.register_node("@rcg/code/deps/mini.run_mini.parse_tok", {"kind": "dependency_code", "code": deps_w1})
    env_p = build_reference_envelope(
        sender_module="code_builder",
        receiver_module="laboratory",
        target_ref="@rcg/code/node/mini.run_mini.parse_tok",
        ref_ids=("@rcg/code/deps/mini.run_mini.parse_tok",),
        relation="submits_for_verification",
        intent="verify_node",
        bridge=bridge,
    )
    bus.route_logistics_envelope(env_p, bridge=bridge, force_direct=True)
    v_p = m4.verify_node_bottom_up(env_p, bridge=bridge)
    assert m4.m4_llm_calls == 0
    assert m4.last_verdict is not None
    assert m4.last_verdict.passed is True
    assert "Duplicate top-level definition" not in m4.last_verdict.report
    obs_rec = bridge.dereference_rcg_refs([v_p.target_ref])[v_p.target_ref]
    code_rec_after = bridge.dereference_rcg_refs(["@rcg/code/node/mini.run_mini.parse_tok"])[
        "@rcg/code/node/mini.run_mini.parse_tok"
    ]
    stored_src = str(code_rec_after.get("code") or "")
    assert "_step_" not in stored_src and "_cond_" not in stored_src
    assert "text.strip().lower()" in stored_src
    assert obs_rec.get("passed") is True
    # Static AST check: verify_node_bottom_up must NOT call retired Round-0 normalize_to_atomic_lines
    import inspect as _inspect_m4
    vbu_src = _inspect_m4.getsource(M4LaboratoryVerificationModule.verify_node_bottom_up)
    assert "normalize_to_atomic_lines" not in vbu_src
    bus.route_logistics_envelope(v_p, bridge=bridge, force_direct=True)

    # Wave 2: OOP-aware _assemble_bottom_up_code folds parse_tok & eval_tok inside class _MiniComp
    nodes_by_id = {
        exc0_spec.node_id: exc0_spec,
        exc1_spec.node_id: exc1_spec,
        parse_spec.node_id: parse_spec,
        eval_spec.node_id: eval_spec,
        comp_spec.node_id: comp_spec,
        entry_spec.node_id: entry_spec,
    }
    code_by_id = {
        exc0_spec.node_id: exc0_code,
        exc1_spec.node_id: exc1_code,
        parse_spec.node_id: parse_code,
        eval_spec.node_id: eval_code,
        comp_spec.node_id: "class _MiniComp:\n    pass\n",
        entry_spec.node_id: entry_code,
    }
    ordered = [
        exc0_spec.node_id,
        exc1_spec.node_id,
        parse_spec.node_id,
        eval_spec.node_id,
        comp_spec.node_id,
        entry_spec.node_id,
    ]
    assembled = _assemble_bottom_up_code(ordered, code_by_id, nodes_by_id=nodes_by_id)
    ast_tree = ast.parse(assembled)
    top_names = [n.name for n in ast_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    assert len(top_names) == len(set(top_names)), f"Duplicate top-level defs: {top_names}"
    assert "_MiniComp" in top_names
    assert "parse_tok" not in top_names and "eval_tok" not in top_names
    comp_cls = next(n for n in ast_tree.body if isinstance(n, ast.ClassDef) and n.name == "_MiniComp")
    cls_methods = {m.name for m in comp_cls.body if isinstance(m, ast.FunctionDef)}
    assert {"parse_tok", "eval_tok"}.issubset(cls_methods)

    # Execute assembled module to verify end-to-end OOP delegation works at runtime
    ns: Dict[str, Any] = {}
    exec(compile(assembled, "<multi_wave_oop>", "exec"), ns)
    assert ns["run_mini"](" 21 ") == 42

    # Verify M4 accepts assembled Wave 2 entrypoint with OOP component deps and zero LLM calls
    deps_w2 = _assemble_bottom_up_code(ordered[:-1], code_by_id, nodes_by_id=nodes_by_id)
    bridge.register_node(
        "@rcg/code/node/mini.run_mini",
        {
            "kind": "code",
            "node_id": entry_spec.node_id,
            "symbol_name": "run_mini",
            "node_spec": entry_spec,
            "code": entry_code,
            "test_code": "IO_CASES = [{'fn': 'run_mini', 'args': [' 21 '], 'kwargs': {}, 'expected': 42}]\n",
            "test_source": "m3c",
        },
    )
    bridge.register_node("@rcg/code/deps/mini.run_mini", {"kind": "dependency_code", "code": deps_w2})
    env_e = build_reference_envelope(
        sender_module="code_builder",
        receiver_module="laboratory",
        target_ref="@rcg/code/node/mini.run_mini",
        ref_ids=("@rcg/code/deps/mini.run_mini",),
        relation="submits_for_verification",
        intent="verify_node",
        bridge=bridge,
    )
    bus.route_logistics_envelope(env_e, bridge=bridge, force_direct=True)
    v_e = m4.verify_node_bottom_up(env_e, bridge=bridge)
    assert m4.m4_llm_calls == 0
    assert m4.last_verdict is not None
    assert m4.last_verdict.passed is True
    bus.route_logistics_envelope(v_e, bridge=bridge, force_direct=True)

    # Audit full multi-wave envelope transcript
    mw_json = tmp_path / "mw_stage_messages.json"
    mw_md = tmp_path / "mw_stage_messages.md"
    bus.export_messages(mw_json)
    bus.export_transcript(mw_md)
    mw_audit = audit_envelope_transcript(mw_json, md_path=mw_md, bridge=bridge, strict=True)
    assert mw_audit["passed"] is True
    assert mw_audit["violation_count"] == 0
    assert mw_audit["total_envelopes"] == 6
