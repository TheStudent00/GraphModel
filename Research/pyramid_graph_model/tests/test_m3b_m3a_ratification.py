"""Focused regression tests for M3B -> M3A (PlanPlan node update via strict RCGReferenceEnvelope) -> M3C -> M4 ratification.

Verifies:
  (a) Strict reference-only RCGReferenceEnvelope flow M3B -> M3A -> M3C with zero raw-payload leaks
      and in-place PlanPlan node update at @rcg/plan/<nid>.
  (b) Stateful class with __init__ + self.<field> built by M3B, ratified into @rcg/plan/<nid> by M3A,
      tested via explicit class instantiation in M3C, and passed cleanly in M4 (zero AttributeError, zero M4 LLM calls).
  (c) Shared method name across two classes explicitly routed to declared oop_owner_class in M4
      (and prefix-stripped oop_method_name resolved without MissingSymbolError).
  (d) Lower-round M3B form ratified into @rcg/plan/<nid> surfaces to higher-round M3B callers
      (eliminating empty 'class X: pass' stub blindness) and __init__ schedules ahead of instance methods.
  (e) Explicitly prompt-locked entry-point signature is protected during M3A ratification.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from Research.pyramid_graph_model.laboratory.code_runner import (
    IsolatedCodeRunner,
    build_isolated_runner_script,
)
from Research.pyramid_graph_model.mind.m3.m3a_architecture_planning import (
    M3ATwoPassOntologyPyramid,
    OntologyNodeSpec,
    compute_bottom_up_waves,
    extract_ast_object_form,
)
from Research.pyramid_graph_model.mind.m3.m3b_code_building_and_repair import (
    M3BTodoDepthPyramid,
)
from Research.pyramid_graph_model.mind.m3.m3c_test_authoring import (
    M3CTestAuthorPyramid,
    build_emit_prompt,
    validate_emitted_io_cases,
)
from Research.pyramid_graph_model.mind.m4_laboratory_verification import (
    M4LaboratoryVerificationModule,
)
from Research.pyramid_graph_model.protocol import (
    MindLogisticsBus,
    assert_reference_only_envelope,
    audit_envelope_transcript,
    build_reference_envelope,
)
from Research.pyramid_graph_model.rcg import ActiveRCGCircuit, TwoRCGBridge


def _make_bridge(tmp_path: Path) -> TwoRCGBridge:
    return TwoRCGBridge(archive_root=tmp_path / "arch", vault_dir=tmp_path / "vault")


def test_m3b_to_m3a_to_m3c_strict_envelope_and_stateful_class_end_to_end(tmp_path: Path) -> None:
    """(a) + (b): Stateful class with __init__ + self.<field> flows M3B -> M3A -> M3C -> M4
    strictly via RCGReferenceEnvelope with PlanPlan node updated in place and zero AttributeError."""
    bridge = _make_bridge(tmp_path)
    bus = MindLogisticsBus()

    node_id = "0_1_0_step_counter"
    plan_ref = "@rcg/plan/0_1_0_step_counter"
    code_ref = "@rcg/code/node/0_1_0_step_counter"

    node_spec = OntologyNodeSpec(
        node_id=node_id,
        addr="0_1_0",
        name="advance",
        kind="method",
        level=2,
        summary="Increment internal total by delta and return updated total.",
        signature="def advance(delta: int) -> int",
        inputs=[{"name": "delta", "type": "int"}],
        outputs=[{"name": "total", "type": "int"}],
        metadata={},
    )
    bridge.register_node(
        plan_ref,
        {
            "kind": "plan",
            "node_id": node_id,
            "node_spec": node_spec,
            "name": node_spec.name,
            "signature": node_spec.signature,
            "inputs": list(node_spec.inputs),
            "outputs": list(node_spec.outputs),
            "summary": node_spec.summary,
            "dependencies": list(node_spec.dependencies),
            "metadata": dict(node_spec.metadata),
            "certainty_u": 0.8,
        },
    )

    m3b_code = (
        "class StepAccumulator:\n"
        "    def __init__(self, base: int, scale: int = 1):\n"
        "        self.total = base\n"
        "        self.scale = scale\n"
        "\n"
        "    def advance(self, delta: int) -> int:\n"
        "        self.total += delta * self.scale\n"
        "        return self.total\n"
    )
    bridge.register_node(code_ref, {"kind": "code", "node_id": node_id, "code": m3b_code})

    # 1. Strict M3B -> M3A envelope carrying @rcg/code/node/... and @rcg/plan/...
    m3b_to_m3a = build_reference_envelope(
        sender_module="m3b",
        sender_ref="@rcg/module/m3b",
        receiver_module="m3a",
        receiver_ref="@rcg/module/m3a",
        target_ref=code_ref,
        ref_ids=(plan_ref,),
        relation="supplies_context",
        intent="plan_architecture",
        tick=1,
        bridge=bridge,
        verify_registered=True,
    )
    assert_reference_only_envelope(m3b_to_m3a)
    bus.route_logistics_envelope(m3b_to_m3a, bridge=bridge, force_direct=True)

    # 2. M3A ratifies the PlanPlan node in place in the RCG
    m3a = M3ATwoPassOntologyPyramid(latent_backend=None, rcg_bridge=bridge, rcg_circuit=bridge.circuit)
    m3a._nodes[node_id] = node_spec
    rat_res = m3a.ratify_plan_node_from_code_ref(m3b_to_m3a, bridge=bridge)

    assert rat_res["ratified"] is True
    assert rat_res["locked_violation"] is False
    assert rat_res["calling_form"] == "class_method"
    assert rat_res["oop_owner_class"] == "StepAccumulator"
    assert rat_res["oop_method_name"] == "advance"
    assert "base" in rat_res["init_params"]
    assert "scale" in rat_res["init_params"]
    assert set(rat_res["self_fields"]) == {"scale", "total"}
    assert rat_res["return_shape"] == "int"

    # Verify @rcg/plan/<nid> in Hub reflects updated PlanPlan node
    updated_plan_rec = bridge.dereference_rcg_refs([plan_ref])[plan_ref]
    assert updated_plan_rec["metadata"]["ratified_from_m3b"] is True
    assert updated_plan_rec["metadata"]["oop_owner_class"] == "StepAccumulator"
    assert updated_plan_rec["metadata"]["oop_method_name"] == "advance"
    assert "total" in updated_plan_rec["metadata"]["self_fields"]

    # 3. Strict M3A -> M3C envelope carrying updated @rcg/plan/<nid>
    m3a_to_m3c = build_reference_envelope(
        sender_module="m3a",
        sender_ref="@rcg/module/m3a",
        receiver_module="m3c",
        receiver_ref="@rcg/module/m3c",
        target_ref=plan_ref,
        ref_ids=(code_ref,),
        relation="requests_test_authoring",
        intent="author_tests",
        tick=2,
        bridge=bridge,
        verify_registered=True,
    )
    assert_reference_only_envelope(m3a_to_m3c)
    bus.route_logistics_envelope(m3a_to_m3c, bridge=bridge, force_direct=True)

    # Confirm M3C prompt renders ratified class interface WITHOUT leaking M3B raw body
    emit_prompt = build_emit_prompt(
        "Increment internal total by delta * scale and return total.",
        updated_plan_rec,
        [],
    )
    assert "StepAccumulator" in emit_prompt
    assert "self.total +=" not in emit_prompt  # M3B body is never leaked into M3C test prompt
    assert "owner_class" in emit_prompt

    # Simulate M3C backend emitting stateful IO_CASES + def test_* using the ratified class
    emitted_tests = (
        "```python\n"
        "IO_CASES = [\n"
        "    {'owner_class': 'StepAccumulator', 'init_args': [10, 2], 'fn': 'advance', 'args': [3], 'expected': 16},\n"
        "    {'owner_class': 'StepAccumulator', 'init_args': [0], 'init_kwargs': {'scale': 5}, 'fn': 'advance', 'args': [4], 'expected': 20},\n"
        "]\n"
        "\n"
        "def test_stateful_sequence():\n"
        "    acc = StepAccumulator(1, scale=3)\n"
        "    assert acc.advance(2) == 7\n"
        "    assert acc.advance(1) == 10\n"
        "```\n"
    )
    val = validate_emitted_io_cases(
        emitted_tests,
        target_name="advance",
        oop_owner_class="StepAccumulator",
        oop_method_name="advance",
    )
    assert val["valid"] is True, f"M3C validation rejected stateful class tests: {val}"

    class _StubBackend:
        def generate(self, prompt: str, **kwargs):
            assert "self.total +=" not in prompt
            return emitted_tests

    m3c = M3CTestAuthorPyramid()
    m3c_out_env = m3c.author_node_io_cases(
        m3a_to_m3c,
        bridge=bridge,
        backend=_StubBackend(),
        force_regenerate=True,
    )
    assert_reference_only_envelope(m3c_out_env)
    test_ref = m3c_out_env.target_ref
    test_rec = bridge.dereference_rcg_refs([test_ref])[test_ref]
    test_code = test_rec["test_code"]
    assert "StepAccumulator" in test_code

    # 4. M4 Laboratory verifies the stateful class cleanly with ZERO LLM calls
    bridge.register_node(
        code_ref,
        {
            "kind": "code",
            "node_id": node_id,
            "node_spec": node_spec,
            "code": m3b_code,
            "test_code": test_code,
            "test_source": "m3c",
        },
    )
    m3_to_m4 = build_reference_envelope(
        sender_module="code_builder",
        receiver_module="laboratory",
        target_ref=code_ref,
        ref_ids=(plan_ref, test_ref),
        relation="submits_for_verification",
        intent="verify_node",
        tick=3,
        bridge=bridge,
        verify_registered=True,
    )
    assert_reference_only_envelope(m3_to_m4)
    bus.route_logistics_envelope(m3_to_m4, bridge=bridge, force_direct=True)

    m4 = M4LaboratoryVerificationModule(enable_mechanical_leaf_solver=False)
    verdict_env = m4.verify_node_bottom_up(m3_to_m4, bridge=bridge)
    assert m4.m4_llm_calls == 0
    assert_reference_only_envelope(verdict_env, bridge=bridge, verify_registered=True)
    assert verdict_env.relation == "reports_verdict"
    assert m4.last_verdict is not None
    assert m4.last_verdict.passed is True, f"M4 failed stateful class verification: {m4.last_verdict}"

    # Transcript audit confirms zero raw-payload leaks across all hops
    transcript = {
        "protocol_version": "rcg_reference_only_v1",
        "envelopes": [
            m3b_to_m3a.to_audit_dict(),
            m3a_to_m3c.to_audit_dict(),
            m3_to_m4.to_audit_dict(),
            verdict_env.to_audit_dict(),
        ],
    }
    transcript_path = tmp_path / "stage_messages.json"
    transcript_path.write_text(json.dumps(transcript, indent=2), encoding="utf-8")
    audit_report = audit_envelope_transcript(transcript_path, bridge=bridge, strict=True)
    assert audit_report["passed"] is True
    assert audit_report["violation_count"] == 0
    assert audit_report["total_envelopes"] == 4


def test_m4_shared_method_name_routes_to_declared_owner_class_and_stripped_method() -> None:
    """(c): Two classes share method name `compute`; M4 must invoke the declared oop_owner_class
    explicitly rather than the first class in namespace order, and resolve prefix-stripped oop_method_name."""
    cand_code = (
        "class AlphaWorker:\n"
        "    def helper(self, x: int) -> int:\n"
        "        return x + 100\n"
        "    def compute(self, x: int) -> int:\n"
        "        return self.helper(x)\n"
        "\n"
        "class BetaWorker:\n"
        "    def __init__(self, offset: int = 10):\n"
        "        self.offset = offset\n"
        "    def helper(self, x: int) -> int:\n"
        "        return x * 2\n"
        "    def compute(self, x: int) -> int:\n"
        "        return self.helper(x) + self.offset\n"
    )
    test_code = (
        "IO_CASES = [\n"
        "    {'fn': 'beta_compute', 'args': [5], 'expected': 20},\n"
        "    {'owner_class': 'BetaWorker', 'init_args': [7], 'fn': 'compute', 'args': [5], 'expected': 17},\n"
        "]\n"
    )
    runner = IsolatedCodeRunner()
    res = runner.execute_behavioral_cases(
        cand_code,
        test_code,
        ["beta_compute"],
        oop_owner_class="BetaWorker",
        oop_method_name="compute",
    )
    assert res.passed is True, f"Shared-method routing failed: {res}"
    assert res.passed_tests == 2
    assert res.total_tests == 2


def test_lower_round_ratified_plan_surfaces_to_m3b_and_init_schedules_first(tmp_path: Path) -> None:
    """(d): Lower-round M3B form ratified into @rcg/plan/<nid> is visible to higher-round M3B callers,
    and __init__ nodes schedule in an earlier wave than instance methods on the same class."""
    bridge = _make_bridge(tmp_path)

    init_node = OntologyNodeSpec(
        node_id="0_1_0_init",
        addr="0_1_0",
        name="Widget.__init__",
        kind="method",
        level=2,
        signature="def __init__(self, seed: int)",
        metadata={"oop_role": "method", "oop_owner_class": "Widget", "oop_method_name": "__init__"},
    )
    method_node = OntologyNodeSpec(
        node_id="0_1_1_transform",
        addr="0_1_1",
        name="transform",
        kind="method",
        level=2,
        signature="def transform(self, x: int) -> tuple[str, int]",
        metadata={"oop_role": "method", "oop_owner_class": "Widget", "oop_method_name": "transform"},
    )
    caller_node = OntologyNodeSpec(
        node_id="0_1_2_pipeline",
        addr="0_1_2",
        name="run_pipeline",
        kind="function",
        level=1,
        signature="def run_pipeline(x: int) -> tuple[str, int]",
        dependencies=["0_1_1_transform"],
    )

    nodes = {
        init_node.node_id: init_node,
        method_node.node_id: method_node,
        caller_node.node_id: caller_node,
    }
    waves = compute_bottom_up_waves(nodes)
    wave_idx = {nid: idx for idx, w in enumerate(waves) for nid in w}
    assert wave_idx["0_1_0_init"] < wave_idx["0_1_1_transform"], f"__init__ not before method: {waves}"
    assert wave_idx["0_1_1_transform"] < wave_idx["0_1_2_pipeline"], f"method not before caller: {waves}"

    # Ratify method_node via M3A and confirm M3B dependency harvest renders ratified class/init/fields/return_shape
    plan_ref = "@rcg/plan/0_1_1_transform"
    code_ref = "@rcg/code/node/0_1_1_transform"
    bridge.register_node(
        plan_ref,
        {"kind": "plan", "node_id": method_node.node_id, "node_spec": method_node, "metadata": dict(method_node.metadata)},
    )
    bridge.register_node(
        code_ref,
        {
            "kind": "code",
            "node_id": method_node.node_id,
            "code": (
                "class Widget:\n"
                "    def __init__(self, seed: int):\n"
                "        self.seed = seed\n"
                "    def transform(self, x: int) -> tuple[str, int]:\n"
                "        return ('ok', self.seed + x)\n"
            ),
        },
    )
    env = build_reference_envelope(
        sender_module="m3b",
        sender_ref="@rcg/module/m3b",
        receiver_module="m3a",
        receiver_ref="@rcg/module/m3a",
        target_ref=code_ref,
        ref_ids=(plan_ref,),
        relation="supplies_context",
        intent="plan_architecture",
        tick=1,
        bridge=bridge,
        verify_registered=True,
    )
    m3a = M3ATwoPassOntologyPyramid(latent_backend=None, rcg_bridge=bridge, rcg_circuit=bridge.circuit)
    m3a._nodes.update(nodes)
    m3a.ratify_plan_node_from_code_ref(env, bridge=bridge)

    m3b = M3BTodoDepthPyramid()
    dep_line = m3b._harvest_dependency_line(
        "0_1_1_transform",
        ontology_nodes=nodes,
        synthesized_code={},
        stub_map={},
        bridge=bridge,
    )
    assert "Widget" in dep_line
    assert "seed" in dep_line
    assert "tuple[str, int]" in dep_line


def test_m3a_ratification_protects_explicit_prompt_locked_signature(tmp_path: Path) -> None:
    """(e): M3A rejects M3B signature drift on explicitly prompt-locked entrypoints,
    while allowing compatible extra defaulted optional parameters."""
    bridge = _make_bridge(tmp_path)
    node_id = "0_0_entry"
    plan_ref = "@rcg/plan/0_0_entry"
    code_ref = "@rcg/code/node/0_0_entry"

    locked_sig = "def solve_items(items: list, limit: int) -> list"
    entry_node = OntologyNodeSpec(
        node_id=node_id,
        addr="0_0",
        name="solve_items",
        kind="function",
        level=1,
        signature=locked_sig,
        metadata={"prompt_locked_signature": locked_sig},
    )
    bridge.register_node(
        plan_ref,
        {"kind": "plan", "node_id": node_id, "node_spec": entry_node, "signature": locked_sig, "metadata": dict(entry_node.metadata)},
    )

    m3a = M3ATwoPassOntologyPyramid(latent_backend=None, rcg_bridge=bridge, rcg_circuit=bridge.circuit)
    m3a._nodes[node_id] = entry_node

    # Case 1: M3B drops a required parameter -> must reject and preserve locked_sig
    bridge.register_node(
        code_ref,
        {"kind": "code", "node_id": node_id, "code": "def solve_items(items: list) -> list:\n    return items\n"},
    )
    env_bad = build_reference_envelope(
        sender_module="m3b",
        sender_ref="@rcg/module/m3b",
        receiver_module="m3a",
        receiver_ref="@rcg/module/m3a",
        target_ref=code_ref,
        ref_ids=(plan_ref,),
        relation="supplies_context",
        intent="plan_architecture",
        tick=1,
        bridge=bridge,
        verify_registered=True,
    )
    res_bad = m3a.ratify_plan_node_from_code_ref(env_bad, bridge=bridge)
    assert res_bad["locked_violation"] is True
    assert res_bad["ratified"] is False
    assert entry_node.signature == locked_sig

    # Case 2: M3B keeps required params and adds a defaulted optional param -> accepted
    bridge.register_node(
        code_ref,
        {
            "kind": "code",
            "node_id": node_id,
            "code": "def solve_items(items: list, limit: int, reverse: bool = False) -> list:\n    return items[:limit]\n",
        },
    )
    env_ok = build_reference_envelope(
        sender_module="m3b",
        sender_ref="@rcg/module/m3b",
        receiver_module="m3a",
        receiver_ref="@rcg/module/m3a",
        target_ref=code_ref,
        ref_ids=(plan_ref,),
        relation="supplies_context",
        intent="plan_architecture",
        tick=2,
        bridge=bridge,
        verify_registered=True,
    )
    res_ok = m3a.ratify_plan_node_from_code_ref(env_ok, bridge=bridge)
    assert res_ok["locked_violation"] is False
    assert res_ok["ratified"] is True
    assert entry_node.metadata["ratified_from_m3b"] is True


def test_m4_oop_method_exception_propagates_and_witness_labels_align() -> None:
    """(f): _invoke_case_fn must propagate legitimate OOP method exceptions untouched to
    expected_exc handling (never swallowing into a second un-proxied call), and witness
    inputs must strip auto-bound `self` so argument labels align 1-to-1."""
    cand_code = (
        "class SyntaxErr(Exception):\n"
        "    pass\n"
        "\n"
        "def parse_piece(self, text: str, index: int):\n"
        "    if index < 0 or index >= len(text):\n"
        "        raise SyntaxErr('out of bounds')\n"
        "    return (index + 1, text[index])\n"
    )
    passing_tests = (
        "IO_CASES = [\n"
        "    {'fn': 'parse_piece', 'args': ['hello', 1], 'expected': (2, 'e')},\n"
        "    {'fn': 'parse_piece', 'args': ['hello', 9], 'expected_exc': 'SyntaxErr'},\n"
        "    {'fn': 'parse_piece', 'args': ['hello', -1], 'expected_exc': 'SyntaxErr'},\n"
        "]\n"
    )
    runner = IsolatedCodeRunner()
    res_pass = runner.execute_behavioral_cases(cand_code, passing_tests, ["parse_piece"])
    assert res_pass.passed is True, f"OOP exception propagation failed: {res_pass}"
    assert res_pass.passed_tests == 3
    assert res_pass.total_tests == 3

    failing_tests = (
        "IO_CASES = [\n"
        "    {'fn': 'parse_piece', 'args': ['hello', 1], 'expected': (99, 'z')},\n"
        "]\n"
    )
    res_fail = runner.execute_behavioral_cases(cand_code, failing_tests, ["parse_piece"])
    assert res_fail.passed is False
    assert len(res_fail.extracted_witnesses) == 1
    w = res_fail.extracted_witnesses[0]
    assert w.param_names == ("text", "index")
    w_dict = w.to_witness_dict()
    assert w_dict["inputs"] == {"text": "hello", "index": 1}
