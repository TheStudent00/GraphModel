"""Standalone pytest suite for Pillar 3 (`laboratory`: `[0_5_3]`).

Verifies all 29 Pillar 3 PlanPlan `CHECK_*.md` acceptance gates across:
- `[0_5_3_0]` `code_runner` (`TestCaseFailure`, `BehavioralVerificationResult`,
  `run_structural_gates`, `run_oop_safety_gate`, `check_composer_ast_delegation`,
  `build_isolated_runner_script`, `capture_execution_traceback`, `IsolatedCodeRunner`)
- `[0_5_3_1]` `mechanical_solvers` (`LeafWitness`, `BranchHoleSpec`,
  `MechanicalLeafSolveResult`, `extract_worked_examples_for_board`,
  `lower_exception_sentinels_to_raises`, `AutoDataSynthesizer`, `MechanicalSolverBoard`)
- `[0_5_3_2]` `blame_and_verdict` (`LabVerdict`, `exclude_exception_class_symbols`,
  `classify_structural_vs_behavioral_tier`, `localize_failing_symbols`,
  `select_repair_target_respecting_shield`, `VerdictAndBlameRouter`)
- End-to-End Pillar 3 pipeline (`IsolatedCodeRunner` -> `extract_worked_examples_for_board`
  -> `MechanicalSolverBoard` -> `VerdictAndBlameRouter` -> `assert_reference_only_envelope`)
  plus static AST zero-LLM, zero-task-leak, and canonical `Reflective Call Graph` gates.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import re
import sys
from dataclasses import FrozenInstanceError, fields, is_dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest

_PKG_ROOT = str(Path(__file__).resolve().parents[1])
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from laboratory import (  # noqa: E402
    CERTAINTY_TIERS,
    DEFAULT_SOLVER_ORDER,
    EXCEPTION_SENTINEL_PREFIX,
    AutoDataSynthesizer,
    BehavioralVerificationResult,
    BranchHoleSpec,
    IsolatedCodeRunner,
    LabVerdict,
    LeafWitness,
    MechanicalLeafSolveResult,
    MechanicalSolverBoard,
    ModuleConflictReport,
    ProposeGlobalUpdate,
    TestCaseFailure as LabTestCaseFailure,
    VerdictAndBlameRouter,
    build_conflict_reports,
    build_hole_spec_from_witnesses,
    build_isolated_runner_script,
    capture_execution_traceback,
    check_composer_ast_delegation,
    classify_structural_vs_behavioral_tier,
    compute_stepping_sine_continuum,
    decode_exception_sentinel,
    encode_exception_sentinel,
    exclude_exception_class_symbols,
    extract_worked_examples_for_board,
    format_structured_witness_report,
    is_dispatch_eligible,
    is_exception_class_symbol,
    localize_failing_symbols,
    lower_exception_sentinels_to_raises,
    parse_structured_witness_report,
    probe_callable_against_witnesses,
    run_oop_safety_gate,
    run_structural_gates,
    select_repair_target_respecting_shield,
)
from laboratory.mechanical_solvers import (  # noqa: E402
    _decode_typed_json,
    _encode_typed_json,
    _strict_values_equal,
)
from protocol import (  # noqa: E402
    RCGReferenceEnvelope,
    ReferenceOnlyViolationError,
    assert_reference_only_envelope,
    build_reference_envelope,
)


# ---------------------------------------------------------------------------
# Isolated In-Memory Stubs (Zero Legacy Imports)
# ---------------------------------------------------------------------------


class StubHeader:
    """In-memory WarmHeader double supporting sacred Rung 0 and metadata updates."""

    def __init__(
        self,
        node_id: str,
        *,
        designation: str = "node",
        certainty: float = 0.5,
        mismatch_tension: float = 0.0,
        status: str = "pending",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.node_id = node_id
        self.designation = designation
        self.certainty = float(certainty)
        self.mismatch_tension = float(mismatch_tension)
        self.status = status
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self.verified_body: str = ""

    @property
    def is_sacred_rung0(self) -> bool:
        return bool(self.metadata.get("verified_rung0")) or self.certainty >= 0.95


class StubActiveRCGCircuit:
    """In-memory ActiveRCGCircuit double tracking nodes, edges, and MaxSAT revision."""

    def __init__(self, *, alpha: float = 0.35, num_rungs: int = 4) -> None:
        self.alpha = float(alpha)
        self.num_rungs = int(num_rungs)
        self.headers: Dict[str, StubHeader] = {}
        self.edges: List[Dict[str, Any]] = []
        self.received_context: Dict[str, Dict[str, Any]] = {}
        self.deep_payloads: Dict[str, List[Dict[str, Any]]] = {}

    def register_node(
        self,
        node_id: str,
        designation: str = "node",
        text_for_sig: str = "",
        key_sig64: Optional[Sequence[float]] = None,
        certainty: float = 0.5,
        mismatch_tension: float = 0.0,
        archetype_ptr: str = "shared_code_archetype",
        status: str = "pending",
        metadata: Optional[Dict[str, Any]] = None,
        deep_payload: Optional[Dict[str, Any]] = None,
        rung: Optional[int] = None,
        sacred: Optional[bool] = None,
    ) -> StubHeader:
        del text_for_sig, key_sig64, archetype_ptr
        meta = dict(metadata or {})
        if rung is not None:
            meta.setdefault("rung", rung)
        if sacred is not None:
            meta.setdefault("sacred", sacred)
        hdr = StubHeader(
            node_id=node_id,
            designation=designation,
            certainty=max(0.0, min(1.0, float(certainty))),
            mismatch_tension=max(0.0, min(1.0, float(mismatch_tension))),
            status=status,
            metadata=meta,
        )
        self.headers[node_id] = hdr
        if deep_payload is not None:
            self.deep_payloads.setdefault(node_id, []).append(dict(deep_payload))
        return hdr

    def add_edge(
        self,
        src_id: str,
        dst_id: str,
        edge_type: str,
        weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if src_id not in self.headers or dst_id not in self.headers:
            raise KeyError(f"Unregistered endpoints: {src_id} -> {dst_id}")
        rec = {
            "src_id": src_id,
            "dst_id": dst_id,
            "edge_type": edge_type,
            "weight": float(weight),
            "metadata": dict(metadata or {}),
        }
        self.edges.append(rec)
        return rec

    def apply_maxsat_revision(self, revision_result: Any) -> Dict[str, Any]:
        retracted: List[str] = []
        for nid in getattr(revision_result, "retracted_node_ids", None) or ():
            hdr = self.headers.get(nid)
            if hdr is None or hdr.is_sacred_rung0:
                continue
            hdr.status = "falsified"
            hdr.mismatch_tension = min(1.0, round(hdr.mismatch_tension + 0.50, 6))
            retracted.append(nid)
        return {"retracted_nodes": retracted, "differentiated_nodes": []}


class StubConnectorRegistry:
    """In-memory RCGConnectorRegistry double recording archetypes and bindings."""

    def __init__(self) -> None:
        self.connectors: Dict[str, Any] = {}
        self.bindings: List[Dict[str, Any]] = []

    def register_connector(self, connector: Any) -> None:
        cid = getattr(connector, "connector_id", str(connector))
        self.connectors[cid] = connector

    def bind(
        self,
        archetype_slug: str,
        src_id: str,
        dst_id: str,
        *,
        pyramid_weight: float = 1.0,
        instance_payload_ref: str = "",
    ) -> Dict[str, Any]:
        rec = {
            "archetype_slug": archetype_slug,
            "src_id": src_id,
            "dst_id": dst_id,
            "pyramid_weight": float(pyramid_weight),
            "instance_payload_ref": instance_payload_ref,
        }
        self.bindings.append(rec)
        return rec


class StubRCGBridge:
    """In-memory TwoRCGBridge double with Write-Before-Send node registry."""

    def __init__(
        self,
        *,
        circuit: Optional[StubActiveRCGCircuit] = None,
        connector_registry: Optional[Any] = None,
    ) -> None:
        self.alpha: float = 0.35
        self.num_rungs: int = 4
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.circuit = circuit if circuit is not None else StubActiveRCGCircuit()
        self.connector_registry = (
            connector_registry if connector_registry is not None else StubConnectorRegistry()
        )

    def register_node(self, uri: str, record: Dict[str, Any]) -> None:
        self.nodes[uri] = dict(record)

    def has_rcg_ref(self, uri: str) -> bool:
        return uri in self.nodes

    def dereference_rcg_refs(self, uris: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        return {uri: dict(self.nodes[uri]) for uri in uris if uri in self.nodes}


# ---------------------------------------------------------------------------
# A. Pillar 3.0 — code_runner ([0_5_3_0] .. [0_5_3_0_7_2])
# ---------------------------------------------------------------------------


def test_testcase_failure_dataclass_and_to_dict() -> None:
    """CHECK [0_5_3_0_0]: TestCaseFailure fields, isolated defaults, and serialization."""
    assert is_dataclass(LabTestCaseFailure)
    expected_fields = {
        "test_name",
        "target_symbol",
        "error_type",
        "message",
        "traceback",
        "args",
        "kwargs",
        "expected",
        "expected_exc",
        "observed",
        "observed_exc",
    }
    assert {f.name for f in fields(LabTestCaseFailure)} == expected_fields

    f1 = LabTestCaseFailure("t1", "add_one", "AssertionError", "mismatch")
    f2 = LabTestCaseFailure("t2", "add_one", "ExpectedExceptionMissing", "missing exc")
    f1.args.append(99)
    f1.kwargs["flag"] = True
    assert f2.args == []
    assert f2.kwargs == {}

    f_assert = LabTestCaseFailure(
        test_name="IO_CASES[0]:add_one",
        target_symbol="add_one",
        error_type="AssertionError",
        message="Expected 2, observed 1",
        traceback="Traceback...",
        args=[1],
        kwargs={"delta": 1},
        expected=2,
        observed=1,
    )
    d_assert = f_assert.to_dict()
    assert d_assert["expected"] == 2
    assert d_assert["observed"] == 1
    assert d_assert["args"] == [1]
    assert d_assert["kwargs"] == {"delta": 1}
    assert d_assert["traceback"] == "Traceback..."

    f_exc = LabTestCaseFailure(
        test_name="IO_CASES[1]:parse_pos",
        target_symbol="parse_pos",
        error_type="ExpectedExceptionMissing",
        message="Expected exception ValueError, got -1",
        args=[-1],
        expected_exc="ValueError",
        observed=-1,
        observed_exc=None,
    )
    d_exc = f_exc.to_dict()
    assert d_exc["expected_exc"] == "ValueError"
    assert d_exc["observed"] == -1
    assert d_exc["observed_exc"] is None


def test_behavioral_verification_result_dataclass_and_to_dict() -> None:
    """CHECK [0_5_3_0_1]: BehavioralVerificationResult 17 fields, defaults, and serialization."""
    assert is_dataclass(BehavioralVerificationResult)
    expected_fields = {
        "passed",
        "stage_reached",
        "passed_tests",
        "total_tests",
        "structural_ok",
        "structural_errors",
        "failures",
        "extracted_witnesses",
        "witness_report_block",
        "synthesized_test_code",
        "raw_stdout",
        "raw_stderr",
        "report",
        "llm_calls",
        "is_non_crashing_value_mismatch",
        "conflict_reports",
        "structural_only",
    }
    assert {f.name for f in fields(BehavioralVerificationResult)} == expected_fields

    r1 = BehavioralVerificationResult(passed=True, stage_reached="STRUCTURAL_OOP_PASS")
    r2 = BehavioralVerificationResult(passed=False, stage_reached="behavioral_suite")
    assert r1.llm_calls == 0
    assert r1.structural_only is False
    r1.structural_errors.append("err")
    assert r2.structural_errors == []

    witness = LeafWitness(
        fn_name="double_val",
        param_names=("x",),
        args=(3,),
        expected=6,
        observed=6,
        passed=True,
    )
    conflict = ModuleConflictReport(
        node_id="node::double_val",
        node_name="double_val",
        spec_summary="double input",
        m3b_actual=5,
        m3c_expected=6,
        m3c_test_excerpt="assert double_val(3) == 6",
        m4_raw_trace="AssertionError",
    )
    res = BehavioralVerificationResult(
        passed=False,
        stage_reached="behavioral_suite",
        passed_tests=1,
        total_tests=2,
        extracted_witnesses=[witness],
        conflict_reports=[conflict],  # type: ignore[list-item]
        structural_only=False,
    )
    payload = res.to_dict()
    assert payload["llm_calls"] == 0
    assert payload["structural_only"] is False
    assert payload["extracted_witnesses"] == [witness.to_witness_dict()]
    assert isinstance(payload["conflict_reports"], list)
    assert payload["conflict_reports"][0]["status"] == "CONFLICT_FLAGGED_M3B_VS_M3C"


def test_run_structural_gates_all_stages() -> None:
    """CHECK [0_5_3_0_2]: Reject syntax, unbound, stub, arity, OOP, delegation; pass keeps structural_only=True."""
    spec = {"name": "compute_total", "signature": "def compute_total(a, b):", "in_file": True}

    ok, stage, errs = run_structural_gates("def compute_total(a, b)\n    return a + b", [spec])
    assert ok is False and stage == "syntax_error" and errs

    ok, stage, errs = run_structural_gates("def compute_total(a, b):\n    return a + unknown_var", [spec])
    assert ok is False and stage == "unbound_name_gate" and "unknown_var" in errs[0]

    # extra_known_globals resolves intentionally external symbol
    ok, stage, _ = run_structural_gates(
        "def compute_total(a, b):\n    return helper_fn(a, b)",
        [spec],
        extra_known_globals=("helper_fn",),
    )
    assert ok is True and stage == "STRUCTURAL_OOP_PASS"

    for stub_body in ("pass", "...", "raise NotImplementedError('todo')", "return None"):
        ok, stage, errs = run_structural_gates(f"def compute_total(a, b):\n    {stub_body}", [spec])
        assert ok is False and stage == "structural_gate"

    ok, stage, errs = run_structural_gates("def compute_total(a):\n    return a", [spec])
    assert ok is False and stage == "structural_gate" and "arity mismatch" in errs[0]

    ok, stage, errs = run_structural_gates(
        "def compute_total(a, b):\n    return a + b\ndef compute_total(a, b):\n    return a * b",
        [spec],
    )
    assert ok is False and stage == "oop_safety_gate"

    composer_spec = {"name": "compute_total", "signature": "def compute_total(a, b):", "in_file": False}
    ok, stage, errs = run_structural_gates(
        "def compute_total(a, b):\n    return a + b",
        [composer_spec],
        node=composer_spec,
        direct_sub_nodes=[{"name": "validate_pair"}],
    )
    assert ok is False and stage == "composer_delegation_gate" and "validate_pair" in errs[0]

    ok, stage, errs = run_structural_gates("def compute_total(a, b):\n    return a + b", [spec])
    assert (ok, stage, errs) == (True, "STRUCTURAL_OOP_PASS", [])

    # Passing structural gates with no behavioral tests must keep structural_only=True
    runner = IsolatedCodeRunner()
    no_test_res = runner.verify_node(spec, "def compute_total(a, b):\n    return a + b")
    assert no_test_res.passed is True
    assert no_test_res.structural_only is True
    assert no_test_res.llm_calls == 0


def test_run_oop_safety_gate_rules_and_exemptions() -> None:
    """CHECK [0_5_3_0_3]: Duplicate defs, self.<method>(), forbidden_super_nodes, safe bases, exemptions."""
    dup_code = "def f(x):\n    return x\ndef f(x):\n    return x + 1\n"
    ok, errs = run_oop_safety_gate(dup_code)
    assert ok is False and any("Duplicate top-level" in e for e in errs)

    bad_self = (
        "class Engine(Exception):\n"
        "    pass\n"
        "class Runner(object):\n"
        "    def step(self):\n"
        "        return self.missing_helper()\n"
    )
    ok, errs = run_oop_safety_gate(bad_self)
    assert ok is False and any("Unresolved self.missing_helper()" in e for e in errs)

    # allowed_self_methods, skip_class_names, target_method_name, and __getattr__ exemptions
    ok_allowed, _ = run_oop_safety_gate(bad_self, allowed_self_methods=("missing_helper",))
    assert ok_allowed is True

    ok_skip, _ = run_oop_safety_gate(bad_self, skip_class_names=("Runner",))
    assert ok_skip is True

    ok_target, _ = run_oop_safety_gate(
        bad_self + "    def clean(self):\n        return 1\n",
        target_method_name="clean",
    )
    assert ok_target is True

    dyn_cls = (
        "class Proxy:\n"
        "    def __getattr__(self, name):\n"
        "        return lambda: name\n"
        "    def invoke(self):\n"
        "        return self.dynamic_call()\n"
    )
    ok_dyn, _ = run_oop_safety_gate(dyn_cls)
    assert ok_dyn is True

    circ_code = "def leaf(x):\n    return compose_all(x)\n"
    ok_circ, errs_circ = run_oop_safety_gate(circ_code, forbidden_super_nodes=("compose_all",))
    assert ok_circ is False and any("compose_all" in e for e in errs_circ)


def test_check_composer_ast_delegation() -> None:
    """CHECK [0_5_3_0_4]: Non-leaf delegation vs in_file leaves, exceptions, and transitive stage workers."""
    node = {"name": "run_pipeline", "in_file": False}
    subs = [{"name": "parse_input"}, {"name": "eval_ast"}]

    # Constant return bypasses sub_node
    diag_const = check_composer_ast_delegation("def run_pipeline(x):\n    return 42\n", node, subs)
    assert diag_const is not None and "parse_input" in diag_const

    # Inline bypass without calling stage worker
    diag_inline = check_composer_ast_delegation("def run_pipeline(x):\n    return x + 1\n", node, subs)
    assert diag_inline is not None

    # Leaf exemption (in_file=True) and exception exemption
    assert check_composer_ast_delegation("def run_pipeline(x):\n    return 1\n", {"name": "run_pipeline", "in_file": True}, subs) is None
    assert check_composer_ast_delegation("class PipeError(Exception):\n    pass\n", {"name": "PipeError", "in_file": False}, subs) is None

    # Transitive stage worker: eval_ast calls parse_input in assembled_deps_code, composer calls eval_ast
    deps = "def parse_input(x):\n    return x\ndef eval_ast(x):\n    return parse_input(x)\n"
    assert (
        check_composer_ast_delegation(
            "def run_pipeline(x):\n    return eval_ast(x)\n",
            node,
            subs,
            assembled_deps_code=deps,
        )
        is None
    )


def test_build_isolated_runner_script_and_subprocess_execution(tmp_path: Path) -> None:
    """CHECK [0_5_3_0_5]: __future__ hoisting, typed JSON (bool/int/tuple/set/NaN/Inf/sentinel), zero host mutation."""
    cand_code = (
        "from __future__ import annotations\n"
        "def classify_val(x):\n"
        "    if x == 'bad':\n"
        "        raise ValueError('bad_tag')\n"
        "    if x == 'nan':\n"
        "        return float('nan')\n"
        "    if x == 'inf':\n"
        "        return float('inf')\n"
        "    if x == 'tup':\n"
        "        return (True, 1, {2, 3})\n"
        "    return True\n"
    )
    test_code = (
        "from __future__ import annotations\n"
        "IO_CASES = [\n"
        "    {'fn': 'classify_val', 'args': ['ok'], 'expected': True},\n"
        "    {'fn': 'classify_val', 'args': ['tup'], 'expected': (True, 1, {2, 3})},\n"
        "    {'fn': 'classify_val', 'args': ['nan'], 'expected': float('nan')},\n"
        "    {'fn': 'classify_val', 'args': ['inf'], 'expected': float('inf')},\n"
        "    {'fn': 'classify_val', 'args': ['bad'], 'expected': '__RCG_RAISE__:ValueError:bad_tag'},\n"
        "]\n"
    )
    script = build_isolated_runner_script(cand_code, test_code, ["classify_val"])
    ast.parse(script)
    assert "from __future__ import annotations" in script

    runner = IsolatedCodeRunner(timeout_s=10.0)
    res = runner.execute_behavioral_cases(cand_code, test_code, ["classify_val"])
    assert res.passed is True
    assert res.passed_tests == 5
    assert res.total_tests == 5
    assert res.structural_only is False
    assert res.llm_calls == 0
    assert "GENERAL_LAB_JSON:" in res.raw_stdout
    assert "WITNESS_TABLE_JSON:" in res.raw_stdout
    assert len(res.extracted_witnesses) == 5
    assert type(res.extracted_witnesses[0].observed) is bool
    assert res.extracted_witnesses[1].observed == (True, 1, {2, 3})
    assert math.isnan(res.extracted_witnesses[2].observed)
    assert math.isinf(res.extracted_witnesses[3].observed)
    assert res.extracted_witnesses[4].observed_exc == "ValueError"

    # Confirm bool vs int separation in real python -I -B execution
    bool_vs_int_fail = runner.execute_behavioral_cases(
        "def ret_one():\n    return 1\n",
        "IO_CASES = [{'fn': 'ret_one', 'args': [], 'expected': True}]\n",
        ["ret_one"],
    )
    assert bool_vs_int_fail.passed is False
    assert bool_vs_int_fail.is_non_crashing_value_mismatch is True
    assert len(list(tmp_path.iterdir())) == 0


def test_capture_execution_traceback_frames_timeout_and_crash() -> None:
    """CHECK [0_5_3_0_6]: TimeoutExpired, RunnerError, and frame extraction filtering t<NN>_*/test_*."""
    fails_to, syms_to, trace_to = capture_execution_traceback(
        -1,
        "",
        "-> in helper_leaf line 7\n-> in t01_smoke line 2",
        primary_symbol="compose_main",
        timed_out=True,
        timeout_s=5.0,
    )
    assert len(fails_to) == 1 and fails_to[0].error_type == "TimeoutExpired"
    assert syms_to == ["helper_leaf", "compose_main"]
    assert "helper_leaf" in trace_to

    fails_cr, syms_cr, _ = capture_execution_traceback(
        2,
        "partial stdout",
        'File "mod.py", line 12, in test_wrapper\nFile "mod.py", line 4, in parse_tok\nZeroDivisionError: div0',
        primary_symbol="compose_main",
    )
    assert len(fails_cr) == 1 and fails_cr[0].error_type == "RunnerError"
    assert syms_cr == ["parse_tok", "compose_main"]

    tb_str = (
        'Traceback (most recent call last):\n'
        '  File "<lab_tests>", line 3, in t02_edge\n'
        '  File "<candidate>", line 9, in outer_fn\n'
        '  File "<candidate>", line 4, in inner_leaf\n'
        'ValueError: bad\n'
    )
    payload = {
        "passed": False,
        "failures": [
            {
                "test_name": "t02_edge",
                "target_symbol": "outer_fn",
                "error_type": "ValueError",
                "message": "bad",
                "traceback": tb_str,
            }
        ],
    }
    fails, syms, bounded = capture_execution_traceback(
        0,
        f"GENERAL_LAB_JSON:{json.dumps(payload)}\n",
        "-> in extra_leaf line 15\n",
        primary_symbol="outer_fn",
    )
    assert len(fails) == 1
    assert syms == ["inner_leaf", "outer_fn", "extra_leaf"]
    assert "t02_edge" not in syms
    assert len(bounded) <= 1200


def test_isolated_code_runner_worked_examples_deref_and_probes() -> None:
    """CHECK [0_5_3_0_7], [0_5_3_0_7_0], [0_5_3_0_7_1]: @rcg deref, M1 worked examples, probe_fn & M3C conflicts."""
    bridge = StubRCGBridge()
    cand_ref = "@rcg/code/safe_div"
    data_ref = "@rcg/input_analysis/data/safe_div_examples"
    bridge.register_node(
        cand_ref,
        {"code": "def safe_div(a, b):\n    if b == 0:\n        return -1\n    return a // b\n"},
    )
    bridge.register_node(
        data_ref,
        {
            "worked_examples": [
                {"fn": "safe_div", "args": [10, 2], "expected": 5},
                {"fn": "safe_div", "args": [7, 0], "expected": "__RCG_RAISE__:ZeroDivisionError:div0"},
            ]
        },
    )

    runner = IsolatedCodeRunner(timeout_s=15.0, bridge=bridge)
    assert runner.llm_calls == 0

    # Empty & exception nodes return ""
    assert runner.build_worked_example_tests({"name": "safe_div"}, []) == ""
    assert runner.build_worked_example_tests({"name": "BadDivError", "kind": "exception"}, [data_ref]) == ""

    suite = runner.build_worked_example_tests({"name": "safe_div"}, [data_ref])
    ast.parse(suite)
    assert "IO_CASES" in suite and "ZeroDivisionError" in suite

    # Execute via verify_node with M3C test_source -> non-crashing ExpectedExceptionMissing + conflict report
    res = runner.verify_node(
        {"name": "safe_div", "node_id": "node::safe_div", "signature": "def safe_div(a, b):"},
        cand_ref,
        worked_examples=[data_ref],
        test_source="m3c",
    )
    assert res.passed is False
    assert res.structural_only is False
    assert res.llm_calls == 0
    assert res.passed_tests == 1 and res.total_tests == 2
    assert res.is_non_crashing_value_mismatch is True
    assert len(res.conflict_reports) == 1
    assert res.conflict_reports[0]["status"] == "CONFLICT_FLAGGED_M3B_VS_M3C"

    # Injected run_probe_fn: total_tests == 0 marks structural_only=True; crash marks runner_crash
    empty_probe = runner.execute_behavioral_cases(
        "def f(x):\n    return x\n",
        "",
        ["f"],
        run_probe_fn=lambda _s, _j: (
            0,
            'GENERAL_LAB_JSON:{"passed": true, "passed_tests": 0, "total_tests": 0, "failures": [], "io_witness_rows": []}\n',
            "",
        ),
    )
    assert empty_probe.structural_only is True and empty_probe.passed is False

    crash_probe = runner.execute_behavioral_cases(
        "def f(x):\n    return x\n",
        "assert f(1) == 1",
        ["f"],
        run_probe_fn=lambda _s, _j: (1, "", "Segmentation fault"),
    )
    assert crash_probe.stage_reached == "runner_crash" and crash_probe.failures[0].error_type == "RunnerError"


def test_isolated_code_runner_verify_exception_and_component_fast() -> None:
    """CHECK [0_5_3_0_7_2]: Exception and component_class fast gates keep structural_only=True and llm_calls==0."""
    runner = IsolatedCodeRunner()

    exc_ok = runner.verify_exception_and_component_fast(
        "CustomParseError",
        "class CustomParseError(ValueError):\n    pass\n",
        node_kind="exception",
    )
    assert exc_ok.passed is True
    assert exc_ok.structural_only is True
    assert exc_ok.llm_calls == 0
    assert exc_ok.stage_reached == "exception_fast_gate"

    exc_bad = runner.verify_exception_and_component_fast(
        "NotAnExc",
        "class NotAnExc:\n    pass\n",
        node_kind="exception",
    )
    assert exc_bad.passed is False and exc_bad.structural_only is True and exc_bad.llm_calls == 0

    comp_ok = runner.verify_exception_and_component_fast(
        "Ledger",
        "class Ledger:\n    def __init__(self):\n        self.items = []\n    def count(self):\n        return len(self.items)\n",
        node_kind="component_class",
    )
    assert comp_ok.passed is True
    assert comp_ok.structural_only is True
    assert comp_ok.llm_calls == 0
    assert comp_ok.stage_reached == "component_class_fast_gate"

    comp_bad = runner.verify_exception_and_component_fast(
        "Ledger",
        "class Ledger:\n    def run(self):\n        return self.nope()\n",
        node_kind="component_class",
    )
    assert comp_bad.passed is False and comp_bad.structural_only is True and comp_bad.llm_calls == 0


# ---------------------------------------------------------------------------
# B. Pillar 3.1 — mechanical_solvers ([0_5_3_1] .. [0_5_3_1_4_1])
# ---------------------------------------------------------------------------


def test_leaf_witness_sentinels_equality_and_typed_json_roundtrip() -> None:
    """CHECK [0_5_3_1_0]: LeafWitness fields/methods, sentinels, strict eq, lossless typed JSON."""
    expected_fields = {
        "fn_name",
        "param_names",
        "args",
        "kwargs",
        "expected",
        "expected_exc",
        "exc_tag",
        "observed",
        "observed_exc",
        "passed",
        "origin",
    }
    assert {f.name for f in fields(LeafWitness)} == expected_fields

    sent = encode_exception_sentinel("ValueError", "neg_input")
    assert sent == f"{EXCEPTION_SENTINEL_PREFIX}ValueError:neg_input"
    assert decode_exception_sentinel(sent) == ("ValueError", "neg_input")
    assert decode_exception_sentinel("normal") is None

    assert _strict_values_equal(True, 1) is False
    assert _strict_values_equal(False, 0) is False
    assert _strict_values_equal((1, 2), [1, 2]) is False
    assert _strict_values_equal(1.0, 1.0 + 5e-7) is True
    assert _strict_values_equal(float("nan"), float("nan")) is True
    assert _strict_values_equal(float("inf"), float("inf")) is True
    assert _strict_values_equal(float("inf"), float("-inf")) is False

    # Typed JSON round-trip for non-string-keyed dict, bool vs int, tuple, NaN, Inf
    complex_val = {True: (1, 2.5, float("nan")), 2: [False, float("inf")]}
    decoded = _decode_typed_json(json.loads(json.dumps(_encode_typed_json(complex_val))))
    assert _strict_values_equal(decoded, complex_val)

    w_pos = LeafWitness(
        fn_name="f",
        param_names=("x",),
        args=((True, 1),),
        kwargs={"m": {True: "yes", 2: "num"}},
        expected=float("nan"),
        origin="spec_seed",
    )
    w_exc = LeafWitness(
        fn_name="f",
        param_names=("x",),
        args=(-1,),
        expected_exc="ValueError",
        exc_tag="neg",
        origin="spec_seed",
    )
    assert w_pos.is_exception_witness() is False
    assert w_exc.is_exception_witness() is True
    assert w_pos.bound_inputs()["x"] == (True, 1)
    assert w_exc.to_shared_board_row()["output"] == "__RCG_RAISE__:ValueError:neg"
    assert w_exc.to_abundant_verifier_row()["output"]["__type__"] == "exception"

    rep = format_structured_witness_report("f", [w_pos, w_exc])
    assert "WITNESS_TABLE_JSON:" in rep
    parsed = parse_structured_witness_report(rep)
    assert len(parsed) == 2
    assert type(parsed[0].args[0][0]) is bool
    assert type(parsed[0].args[0][1]) is int
    assert math.isnan(parsed[0].expected)
    assert parsed[0].kwargs["m"][True] == "yes" and parsed[0].kwargs["m"][2] == "num"
    assert all(type(k) in (bool, int) for k in parsed[0].kwargs["m"].keys())
    assert parsed[1].expected_exc == "ValueError" and parsed[1].exc_tag == "neg"


def test_branch_hole_spec_and_builder() -> None:
    """CHECK [0_5_3_1_1]: BranchHoleSpec 13 fields, default boundary_categories=5, builder defaults."""
    expected_fields = {
        "hole_id",
        "super_node_id",
        "fn_name",
        "param_names",
        "signature",
        "seed_witnesses",
        "abundant_pool",
        "one_hop_context",
        "preamble_code",
        "board_predicates",
        "board_partial_terms",
        "extra_constants",
        "boundary_categories",
    }
    assert {f.name for f in fields(BranchHoleSpec)} == expected_fields

    w1 = LeafWitness("clamp", ("x", "lo"), (5, 0), expected=5)
    spec = build_hole_spec_from_witnesses(
        "@rcg/hole/clamp",
        "@rcg/plan/clamp_super",
        "clamp",
        ["x", "lo"],
        "   ",
        [w1],
    )
    assert spec.hole_id == "@rcg/hole/clamp"
    assert spec.super_node_id == "@rcg/plan/clamp_super"
    assert spec.param_names == ("x", "lo")
    assert spec.signature == "def clamp(x, lo):"
    assert spec.abundant_pool == [w1]
    assert spec.boundary_categories == 5


def test_extract_worked_examples_for_board_and_dispatch_gate() -> None:
    """CHECK [0_5_3_1_3]: AST-safe extraction from IO_CASES, M1 records, WITNESS_TABLE_JSON; >=2 gate."""
    w_rep = LeafWitness("scale", ("x", "factor"), (4,), kwargs={"factor": 2}, expected=8)
    raw_report = format_structured_witness_report("scale", [w_rep])
    m1_records = {
        "scale": [
            {"inputs": {"x": 3}, "output": 3},  # uses default factor=1
        ]
    }
    test_src = (
        "IO_CASES = [{'fn': 'scale', 'args': [5], 'kwargs': {'factor': 3}, 'expected': 15}]\n"
        "def test_scale():\n"
        "    assert scale(0, 10) == 0\n"
        "    # Dangerous non-literal expression must be ignored without eval()\n"
        "    assert scale(__import__('os').getpid()) == 1\n"
        "    with pytest.raises(ValueError, match='neg'):\n"
        "        scale(-1, 2)\n"
    )
    extracted = extract_worked_examples_for_board(
        test_source=test_src,
        target_symbols=["scale", "only_one"],
        raw_report=raw_report,
        m1_data_records=m1_records,
        signatures_by_symbol={"scale": "def scale(x: int, factor: int = 1) -> int:"},
        max_per_symbol=24,
    )
    scale_ws = extracted["scale"]
    assert len(scale_ws) == 5
    assert is_dispatch_eligible(scale_ws) is True
    assert is_dispatch_eligible(scale_ws[:1]) is False
    # Check default factor=1 bound for M1 record
    m1_w = next(w for w in scale_ws if w.origin == "m1_data")
    assert m1_w.bound_inputs() == {"x": 3, "factor": 1}
    assert any(w.expected_exc == "ValueError" and w.exc_tag == "neg" for w in scale_ws)

    # Deduplication and max_per_symbol cap
    many_cases = "\n".join(f"assert f({i}) == {i * 2}" for i in range(40)) + "\nassert f(0) == 0\n"
    capped = extract_worked_examples_for_board(many_cases, ["f"], max_per_symbol=24)
    assert len(capped["f"]) == 24


def test_lower_exception_sentinels_to_raises() -> None:
    """CHECK [0_5_3_1_2]: Clean raise lowering without _step_k/_cond_k and disallowed exc rejection."""
    raw = (
        "def check_pos(x):\n"
        "    return '__RCG_RAISE__:ValueError:must_be_pos' if x < 0 else x * 2\n"
    )
    lowered = lower_exception_sentinels_to_raises(raw, allowed_exceptions=("ValueError",))
    assert "raise ValueError('must_be_pos')" in lowered
    assert "_step_" not in lowered
    assert "_cond_" not in lowered

    ns: Dict[str, Any] = {}
    exec(compile(lowered, "<lowered>", "exec"), ns)
    assert ns["check_pos"](4) == 8
    with pytest.raises(ValueError, match="must_be_pos"):
        ns["check_pos"](-1)

    with pytest.raises(ValueError, match="Disallowed exception sentinel"):
        lower_exception_sentinels_to_raises(raw, allowed_exceptions=("TypeError",))


def test_auto_data_synthesizer_deterministic_boundaries() -> None:
    """CHECK [0_5_3_1_4]: Deterministic boundary probing across numeric, string, and collection types."""
    synth1 = AutoDataSynthesizer(seed=42)
    synth2 = AutoDataSynthesizer(seed=42)
    seeds = [
        LeafWitness("fn", ("n", "s", "xs"), (5, "Hello", [1, 2]), expected=1),
    ]
    p1 = synth1.synthesize_boundary_inputs(["n", "s", "xs"], seed_witnesses=seeds, max_probes=48)
    p2 = synth2.synthesize_boundary_inputs(["n", "s", "xs"], seed_witnesses=seeds, max_probes=48)
    assert p1 == p2
    assert 0 < len(p1) <= 48
    assert any(row["n"] == 0 for row in p1)
    assert any(row["s"] == "" for row in p1)
    assert any(row["xs"] == [] for row in p1)


def test_mechanical_solver_board_dispatch_cegis_tower_and_dedup() -> None:
    """CHECK [0_5_3_1_2], [0_5_3_1_4], [0_5_3_1_4_0]: <2 gate, SHA dedup, CEGIS, Tower, Rung 0 commit."""
    assert DEFAULT_SOLVER_ORDER == ("eusolver", "sypet", "hoogle_plus", "frame_solver")

    # 1. < 2 gate skips coordinator/solver_runner completely
    calls_under_gate = 0

    def _never_called(**_kw: Any) -> Dict[str, Any]:
        nonlocal calls_under_gate
        calls_under_gate += 1
        return {}

    circuit = StubActiveRCGCircuit()
    reg = StubConnectorRegistry()
    board_under = MechanicalSolverBoard(circuit=circuit, connector_registry=reg, solver_runner=_never_called)
    w1 = LeafWitness("abs_pos", ("x",), (3,), expected=3)
    spec_1 = build_hole_spec_from_witnesses("@rcg/hole/abs_pos", "@rcg/plan/abs_pos", "abs_pos", ("x",), "", [w1])
    res_1 = board_under.dispatch_shared_solver_board(spec_1, node_id="@rcg/code/abs_pos")
    assert res_1.solved is False
    assert calls_under_gate == 0
    assert res_1.m3_calls == 0 and res_1.m4_llm_calls == 0

    # 2. CEGIS multi-round feedback + clean sentinel lowering + Rung 0 commits
    w2 = LeafWitness("abs_pos", ("x",), (0,), expected=0)
    w3 = LeafWitness("abs_pos", ("x",), (-2,), expected_exc="ValueError", exc_tag="neg")
    pool = [w1, w2, w3]
    spec_cegis = build_hole_spec_from_witnesses(
        "@rcg/hole/abs_pos",
        "@rcg/plan/abs_pos",
        "abs_pos",
        ("x",),
        "def abs_pos(x):",
        [w1, w2],
        abundant_pool=pool,
    )

    rounds_seen: List[int] = []

    def _cegis_runner(
        *,
        board: Any,
        hole_spec: BranchHoleSpec,
        abundant_pool: List[Dict[str, Any]],
        solver_order: Tuple[str, ...],
        cegis_round: int,
        timeout_s: float,
    ) -> Dict[str, Any]:
        del abundant_pool, timeout_s
        assert solver_order == DEFAULT_SOLVER_ORDER
        rounds_seen.append(cegis_round)
        if cegis_round == 1:
            return {
                "final_code": "def abs_pos(x):\n    return x\n",
                "winning_solver": "eusolver",
                "handoff_events_count": 1,
                "tree_trimming_history": [{"solver": "eusolver", "cycle": 1, "trim_rate_pct": 50}],
                "board": {
                    "partial_terms": [{"term_id": "t1", "expr_python": "x", "solved_count": 2, "total_examples": 3}],
                    "callable_profiles": [{"callable_name": "abs_pos", "arity": 1}],
                    "negative_constraints": [{"constraint_id": "nc1", "kind": "missing_raise", "detail": "x<0"}],
                },
            }
        # Round 2 should have received the CEGIS counterexample on the board
        assert len(board.verified_examples) >= 3
        return {
            "final_code": "def abs_pos(x):\n    return '__RCG_RAISE__:ValueError:neg' if x < 0 else x\n",
            "winning_solver": "mfs",
            "handoff_events_count": 2,
            "tree_trimming_history": [{"solver": "frame_solver", "cycle": 2, "trim_rate_pct": 85}],
            "board": board.to_dict(),
        }

    mech_board = MechanicalSolverBoard(circuit=circuit, connector_registry=reg, solver_runner=_cegis_runner)
    res_cegis = mech_board.dispatch_shared_solver_board(spec_cegis, node_id="@rcg/code/abs_pos", max_cegis_rounds=4)
    assert rounds_seen == [1, 2]
    assert res_cegis.solved is True
    assert res_cegis.winning_solver == "frame_solver"
    assert res_cegis.seed_passed == res_cegis.seed_total == 2
    assert res_cegis.pool_passed == res_cegis.pool_total == 3
    assert res_cegis.cegis_rounds == 2
    assert "raise ValueError('neg')" in res_cegis.lowered_code
    assert "_step_" not in res_cegis.lowered_code
    assert res_cegis.m3_calls == 0 and res_cegis.m4_llm_calls == 0
    assert res_cegis.certainty.composite_u >= 0.98
    assert res_cegis.witness_rcg_refs and all(r.startswith("@rcg/lab/witness/") for r in res_cegis.witness_rcg_refs)
    for wref in res_cegis.witness_rcg_refs:
        assert wref in circuit.headers
        assert circuit.headers[wref].is_sacred_rung0
    assert circuit.headers["@rcg/code/abs_pos"].verified_body == res_cegis.lowered_code

    # 3. SHA deduplication skips identical witness set
    res_dup = mech_board.dispatch_shared_solver_board(spec_cegis, node_id="@rcg/code/abs_pos")
    assert res_dup.solved is False
    assert rounds_seen == [1, 2]

    # 4. Cloud Tower offload (`use_tower=True` via tower_submit_fn)
    tower_calls: List[Dict[str, Any]] = []

    def _mock_tower(req: Dict[str, Any]) -> Dict[str, Any]:
        tower_calls.append(req)
        return {
            "final_code": "def abs_pos(x):\n    return '__RCG_RAISE__:ValueError:neg' if x < 0 else x\n",
            "winning_solver": "sypet",
            "handoff_events_count": 1,
            "tree_trimming_history": [{"solver": "sypet", "cycle": 1, "trim_rate_pct": 90}],
            "board": {
                "callable_profiles": [{"callable_name": "abs_pos", "arity": 1}],
                "negative_constraints": [],
                "partial_terms": [],
            },
        }

    circuit_tower = StubActiveRCGCircuit()
    tower_board = MechanicalSolverBoard(
        circuit=circuit_tower,
        use_tower=True,
        tower_submit_fn=_mock_tower,
    )
    res_tower = tower_board.dispatch_shared_solver_board(spec_cegis, node_id="@rcg/code/abs_tower")
    assert len(tower_calls) == 1
    assert res_tower.solved is True
    assert res_tower.winning_solver == "sypet"
    assert res_tower.m3_calls == 0 and res_tower.m4_llm_calls == 0
    assert any(k.startswith("co::prof::abs_pos") for k in circuit_tower.headers)
    assert any(k.startswith("co::trim::abs_pos") for k in circuit_tower.headers)


def test_emit_distinguishing_witness_rung0_and_write_before_send() -> None:
    """CHECK [0_5_3_1_4_1]: Fail loudly if circuit is None; commit Rung 0 nodes & evidence_for edges."""
    no_circuit_board = MechanicalSolverBoard(circuit=None)
    with pytest.raises(RuntimeError, match="Write-Before-Send"):
        no_circuit_board.emit_distinguishing_witness("@rcg/code/inc", "inc", "def inc(x):\n    return x + 1\n")

    circuit = StubActiveRCGCircuit()
    reg = StubConnectorRegistry()
    board = MechanicalSolverBoard(circuit=circuit, connector_registry=reg)
    refs = board.emit_distinguishing_witness(
        "@rcg/code/inc",
        "inc",
        "def inc(x: int):\n    return x\n",
        seed_witnesses=[LeafWitness("inc", ("x",), (2,), expected=3)],
        reference_fn=lambda x: (x + 1) if isinstance(x, int) and not isinstance(x, bool) else x,
    )
    assert refs
    for ref in refs:
        assert ref.startswith("@rcg/lab/witness/")
        assert ref in circuit.headers
        hdr = circuit.headers[ref]
        assert hdr.is_sacred_rung0
        assert hdr.metadata["m4_llm_calls"] == 0
        assert hdr.metadata["m3_calls"] == 0
    assert any(
        e["src_id"] == refs[0] and e["dst_id"] == "@rcg/code/inc" and e["edge_type"] in ("evidence_for", "verifies")
        for e in circuit.edges
    )
    assert any(b["src_id"] == refs[0] and b["dst_id"] == "@rcg/code/inc" for b in reg.bindings)


# ---------------------------------------------------------------------------
# C. Pillar 3.2 — blame_and_verdict ([0_5_3_2] .. [0_5_3_2_4_1])
# ---------------------------------------------------------------------------


def test_lab_verdict_immutability_invariants_and_serialization() -> None:
    """CHECK [0_5_3_2_0]: LabVerdict 21 fields, frozen, zero-LLM, <0.70 structural guard, Write-Before-Send."""
    assert is_dataclass(LabVerdict)
    expected_fields = {
        "node_id",
        "symbol_name",
        "passed",
        "structural_only",
        "certainty_tier",
        "certainty_u",
        "direct_weight",
        "report",
        "counterexample_trace",
        "concrete_evidence",
        "callable_profiles",
        "negative_constraints",
        "belief_revision",
        "mechanical_solution_code",
        "mechanical_solver_name",
        "is_non_crashing_value_mismatch",
        "conflict_reports",
        "implicated_subnode_refs",
        "m4_llm_calls",
        "verdict_rcg_ref",
        "outbound_envelope",
    }
    assert {f.name for f in fields(LabVerdict)} == expected_fields

    with pytest.raises(ValueError, match="zero-LLM"):
        LabVerdict(
            node_id="n1",
            symbol_name="fn",
            passed=True,
            structural_only=False,
            certainty_tier="behavioral_proven",
            certainty_u=0.95,
            direct_weight=1.0,
            report="ok",
            m4_llm_calls=1,
        )

    with pytest.raises(ValueError, match="Anti-rubber-stamp"):
        LabVerdict(
            node_id="n1",
            symbol_name="fn",
            passed=True,
            structural_only=True,
            certainty_tier="structural_only",
            certainty_u=0.70,
            direct_weight=0.5,
            report="ok",
        )

    with pytest.raises(ValueError):
        LabVerdict(
            node_id="n1",
            symbol_name="fn",
            passed=True,
            structural_only=False,
            certainty_tier="behavioral_proven",
            certainty_u=0.95,
            direct_weight=1.0,
            report="ok",
            verdict_rcg_ref="not_rcg_uri",
        )

    with pytest.raises(ValueError):
        LabVerdict(
            node_id="n1",
            symbol_name="fn",
            passed=True,
            structural_only=False,
            certainty_tier="behavioral_proven",
            certainty_u=0.95,
            direct_weight=1.0,
            report="ok",
            implicated_subnode_refs=["bad_sub_ref"],
        )

    env = build_reference_envelope(
        "laboratory",
        "operations_coordinating",
        "@rcg/lab/observation/n1/r0",
        relation="reports_verdict",
        intent="verify_node",
        verify_registered=False,
    )
    verdict = LabVerdict(
        node_id="n1",
        symbol_name="fn",
        passed=True,
        structural_only=False,
        certainty_tier="behavioral_proven",
        certainty_u=0.96,
        direct_weight=1.0,
        report="3/3 PASS",
        verdict_rcg_ref="@rcg/lab/observation/n1/r0",
        implicated_subnode_refs=["@rcg/lab/blame/n1/sub1"],
        outbound_envelope=env,  # type: ignore[arg-type]
    )
    with pytest.raises(FrozenInstanceError):
        verdict.passed = False  # type: ignore[misc]

    d = verdict.to_dict()
    assert json.loads(json.dumps(d))["m4_llm_calls"] == 0
    assert d["outbound_envelope"]["target_ref"] == "@rcg/lab/observation/n1/r0"


def test_exclude_exception_class_symbols_ast_and_fallback() -> None:
    """CHECK [0_5_3_2_1]: Base classes, dotted Attribute, empty *Error classes, functions, SyntaxError fallback."""
    code = (
        "import mod\n"
        "class ParseError(ValueError):\n"
        "    pass\n"
        "class NetException(mod.CustomError):\n"
        "    '''doc only'''\n"
        "class BareTimeoutError:\n"
        "    '''doc only'''\n"
        "    pass\n"
        "class HelperService:\n"
        "    def run(self):\n"
        "        return 1\n"
        "def parse_error_helper():\n"
        "    return 2\n"
        "async def async_Error():\n"
        "    return 3\n"
    )
    assert is_exception_class_symbol(code, "ParseError") is True
    assert is_exception_class_symbol(code, "NetException") is True
    assert is_exception_class_symbol(code, "BareTimeoutError") is True
    assert is_exception_class_symbol(code, "HelperService") is False
    assert is_exception_class_symbol(code, "parse_error_helper") is False
    assert is_exception_class_symbol(code, "async_Error") is False

    # SyntaxError degrades gracefully to PascalCase *Error / *Exception heuristic
    assert is_exception_class_symbol("def broken(:", "SyntaxFallbackError") is True
    assert is_exception_class_symbol("def broken(:", "regular_fn") is False

    beh, exc = exclude_exception_class_symbols(
        code,
        ["ParseError", "HelperService", "NetException", "parse_error_helper", "HelperService", "BareTimeoutError"],
    )
    assert beh == ["HelperService", "parse_error_helper"]
    assert exc == {"ParseError", "NetException", "BareTimeoutError"}


def test_classify_structural_vs_behavioral_tier_all_branches() -> None:
    """CHECK [0_5_3_2_2]: All 4 tiers, anti-rubber-stamp <0.70, negative count clamping."""
    assert CERTAINTY_TIERS == {
        "behavioral_proven",
        "structural_only",
        "behavioral_failed",
        "exception_structural_pass",
    }

    t_beh = classify_structural_vs_behavioral_tier(
        passed=True,
        behavioral_cases_executed=4,
        u_cont=0.80,
    )
    assert t_beh["certainty_tier"] == "behavioral_proven"
    assert t_beh["structural_only"] is False
    assert t_beh["certainty_u"] >= 0.92
    assert t_beh["direct_weight"] == 1.00

    t_solver = classify_structural_vs_behavioral_tier(
        passed=True,
        behavioral_cases_executed=0,
        u_cont=0.50,
        solver_proven=True,
    )
    assert t_solver["certainty_tier"] == "behavioral_proven" and t_solver["certainty_u"] == 1.0

    t_shield = classify_structural_vs_behavioral_tier(
        passed=True,
        behavioral_cases_executed=2,
        u_cont=0.70,
        verified_shield_active=True,
    )
    assert t_shield["certainty_u"] == 1.0

    t_struct = classify_structural_vs_behavioral_tier(
        passed=True,
        behavioral_cases_executed=0,
        u_cont=0.98,
        solver_proven=False,
        is_exception_class=False,
    )
    assert t_struct["certainty_tier"] == "structural_only"
    assert t_struct["structural_only"] is True
    assert 0.45 <= t_struct["certainty_u"] <= 0.65
    assert t_struct["certainty_u"] < 0.70
    assert t_struct["direct_weight"] == 0.50
    assert t_struct["behavioral_verification_pending_at_super_node"] is True

    t_neg = classify_structural_vs_behavioral_tier(
        passed=True,
        behavioral_cases_executed=-5,
        u_cont=0.95,
    )
    assert t_neg["certainty_tier"] == "structural_only"
    assert t_neg["behavioral_cases_executed"] == 0

    t_exc = classify_structural_vs_behavioral_tier(
        passed=True,
        behavioral_cases_executed=0,
        u_cont=0.90,
        is_exception_class=True,
    )
    assert t_exc["certainty_tier"] == "exception_structural_pass"
    assert t_exc["structural_only"] is True
    assert t_exc["certainty_u"] == 0.80
    assert t_exc["exclude_from_repair_queue"] is True

    t_fail = classify_structural_vs_behavioral_tier(
        passed=False,
        behavioral_cases_executed=3,
        u_cont=0.90,
        is_exception_class=True,
    )
    assert t_fail["certainty_tier"] == "behavioral_failed"
    assert t_fail["structural_only"] is False
    assert t_fail["certainty_u"] <= 0.45
    assert t_fail["direct_weight"] == 1.00
    assert t_fail["needs_blame_and_revision"] is True


def test_localize_failing_symbols_and_verified_shield() -> None:
    """CHECK [0_5_3_2_3]: 5 upstream-first tiers, exception exclusion, verified shield, SyntaxError."""
    code = (
        "class BadInputError(ValueError):\n"
        "    pass\n"
        "def parse_header(s):\n"
        "    return s\n"
        "def downstream_frame(s):\n"
        "    return parse_header(s)\n"
        "def report_mention():\n"
        "    return 0\n"
        "def worked_only():\n"
        "    return 0\n"
        "def leftover_fn():\n"
        "    return 0\n"
    )
    report = (
        "FAIL t01_parse_header_case: mismatch\n"
        "-> in downstream_frame line 6\n"
        '  File "mod.py", line 2, in t01_parse_header_case\n'
        '  File "mod.py", line 6, in downstream_frame\n'
        "Mentioned: report_mention and BadInputError\n"
    )
    ranked = localize_failing_symbols(
        code,
        report,
        ["BadInputError", "leftover_fn", "worked_only", "report_mention", "downstream_frame", "parse_header"],
        worked_examples_map={"worked_only": [{"args": [], "expected": 1}]},
    )
    assert "BadInputError" not in ranked
    assert "t01_parse_header_case" not in ranked
    assert ranked == ["parse_header", "downstream_frame", "report_mention", "worked_only", "leftover_fn"]

    # Verified-node shield blocks certainty >= 0.99 OR unmentioned passing nodes
    outcomes = {
        "n_parse": {"passed": True, "certainty_u": 0.99, "symbol_name": "parse_header"},
        "n_down": {"passed": True, "certainty_u": 0.85, "symbol_name": "downstream_frame"},
        "n_left": {"passed": True, "certainty_u": 0.85, "symbol_name": "leftover_fn"},
    }
    nodes_by_id = {
        "n_parse": {"node_id": "n_parse", "name": "parse_header"},
        "n_down": {"node_id": "n_down", "name": "downstream_frame"},
        "n_left": {"node_id": "n_left", "name": "leftover_fn"},
        "n_exc": {"node_id": "n_exc", "name": "BadInputError", "kind": "exception"},
    }
    # downstream_frame is unshielded only if "in downstream_frame" or "downstream_frame(" is in report
    target = select_repair_target_respecting_shield(
        ["n_parse", "n_exc", "n_down", "n_left"],
        nodes_by_id,
        outcomes,
        ["parse_header", "downstream_frame"],
        report,
    )
    assert target == "n_down"

    # When all candidates are shielded or exceptions, returns None
    target_none = select_repair_target_respecting_shield(
        ["n_parse", "n_exc", "n_left"],
        nodes_by_id,
        outcomes,
        ["parse_header", "BadInputError"],
        "FAIL without symbol call",
    )
    assert target_none is None

    # SyntaxError degrades cleanly
    syntax_ranked = localize_failing_symbols(
        "def broken(:",
        "FAIL t01_alpha_step: err",
        ["CustomError", "alpha_step", "beta_step"],
    )
    assert syntax_ranked == ["alpha_step", "beta_step"]


def test_verdict_and_blame_router_stamp_rung0_and_belief_revision() -> None:
    """CHECK [0_5_3_2_4], [0_5_3_2_4_0]: Rung 0 weight=1.00 vs structural=0.50, MaxSAT/fallback, fallback init."""
    circuit = StubActiveRCGCircuit()
    circuit.register_node("node::calc", designation="node", certainty=0.80, status="pending")
    bridge = StubRCGBridge(circuit=circuit)
    router = VerdictAndBlameRouter(bridge=bridge)
    assert router.m4_llm_calls == 0

    # Structural-only pass -> direct_weight=0.50, certainty_u < 0.70, status='partial'
    out_struct = router.stamp_rung0_observation(
        node_id="node::calc",
        symbol_name="calc",
        passed=True,
        round_idx=0,
        report="STRUCTURAL_OOP_PASS",
        behavioral_cases_executed=0,
    )
    assert out_struct["tier"]["direct_weight"] == 0.50
    assert out_struct["tier"]["certainty_u"] < 0.70
    assert out_struct["observation_ref"] in circuit.headers
    assert out_struct["proposal_ref"] in circuit.headers
    assert circuit.headers[out_struct["observation_ref"]].metadata["advisory_source"] is False
    assert circuit.headers["node::calc"].status == "partial"

    # Empirical refutation -> direct_weight=1.00, Rung 0 un-retracted, prior peeled
    out_fail = router.stamp_rung0_observation(
        node_id="node::calc",
        symbol_name="calc",
        passed=False,
        round_idx=1,
        report="0/2 PASS: calc(1) -> 0 != 2",
        behavioral_cases_executed=2,
        witnesses=[{"inputs": {"x": 1}, "observed": 0, "expected": 2}],
    )
    obs_ref = out_fail["observation_ref"]
    prop_ref = out_fail["proposal_ref"]
    assert out_fail["tier"]["direct_weight"] == 1.00
    assert out_fail["m4_llm_calls"] == 0
    assert circuit.headers[obs_ref].is_sacred_rung0
    assert circuit.headers[obs_ref].status == "falsified"
    assert prop_ref in circuit.headers
    rev = out_fail["belief_revision"]["revision_result"]
    assert any("rung0_refutation" in bid for bid in rev["surviving_belief_ids"])
    assert out_fail["propose_global_update"]["target_aor"] == "rcg_global"

    # Fallback resolution when circuit/connector_registry/bridge are all omitted
    bare_router = VerdictAndBlameRouter()
    out_bare = bare_router.stamp_rung0_observation(
        node_id="node::solo",
        symbol_name="solo",
        passed=True,
        round_idx=0,
        report="2/2 PASS",
        behavioral_cases_executed=2,
    )
    assert out_bare["observation_ref"] in bare_router.circuit.headers


def test_verdict_and_blame_router_blame_conflicts_and_write_before_send() -> None:
    """CHECK [0_5_3_2_4], [0_5_3_2_4_1]: blames_sub_node, depends_on, conflicts_with, shield, envelope."""
    circuit = StubActiveRCGCircuit()
    reg = StubConnectorRegistry()
    bridge = StubRCGBridge(circuit=circuit, connector_registry=reg)
    router = VerdictAndBlameRouter(bridge=bridge, circuit=circuit, connector_registry=reg)

    code = (
        "class ParseError(ValueError):\n"
        "    pass\n"
        "def bad_helper(x):\n"
        "    return x\n"
        "def shielded_helper(x):\n"
        "    return x * 2\n"
        "def compose_op(x):\n"
        "    return bad_helper(x) + shielded_helper(x)\n"
    )
    sub_nodes = [
        {"node_id": "sub::exc", "name": "ParseError", "kind": "exception"},
        {"node_id": "sub::shielded", "name": "shielded_helper"},
        {"node_id": "sub::bad", "name": "bad_helper"},
    ]
    node_outcomes = {
        "sub::shielded": {"passed": True, "certainty_u": 0.99, "symbol_name": "shielded_helper"},
    }
    fail_report = (
        "FAIL t01_compose_op_case: expected 6, got 5\n"
        '  File "<candidate>", line 4, in bad_helper\n'
        "  shielded_helper(2) ran fine\n"
    )
    conflicts = [
        ModuleConflictReport(
            node_id="super::compose_op",
            node_name="compose_op",
            spec_summary="compose helpers",
            m3b_actual=5,
            m3c_expected=6,
            m3c_test_excerpt="assert compose_op(2) == 6",
            m4_raw_trace=fail_report,
        ).to_dict()
    ]

    blamed = router.route_implicated_subnode_blame(
        super_node_id="super::compose_op",
        super_symbol_name="compose_op",
        code=code,
        failure_report=fail_report,
        sub_nodes=sub_nodes,
        node_outcomes=node_outcomes,
        is_non_crashing_value_mismatch=True,
        test_source="m3c",
        conflict_reports=conflicts,
        round_idx=0,
    )
    assert blamed["m4_llm_calls"] == 0
    assert blamed["implicated_subnode_ids"] == ["sub::bad"]
    assert blamed["blame_refs"] == ["@rcg/lab/blame/super_compose_op/sub_bad"]
    assert blamed["conflict_refs"] == ["@rcg/lab/conflict/super_compose_op/0"]

    blame_ref = blamed["blame_refs"][0]
    conflict_ref = blamed["conflict_refs"][0]
    assert blame_ref in circuit.headers and bridge.has_rcg_ref(blame_ref)
    assert conflict_ref in circuit.headers and bridge.has_rcg_ref(conflict_ref)
    assert circuit.headers[conflict_ref].metadata["status"] == "CONFLICT_FLAGGED_M3B_VS_M3C"

    bound_slugs = {(b["archetype_slug"], b["src_id"], b["dst_id"]) for b in reg.bindings}
    assert ("blames_sub_node", blame_ref, "sub::bad") in bound_slugs
    assert ("depends_on", "super::compose_op", "sub::bad") in bound_slugs
    assert ("conflicts_with", "super::compose_op", "@rcg/test/super_compose_op/m3c") in bound_slugs

    env = blamed["outbound_envelope"]
    assert isinstance(env, RCGReferenceEnvelope)
    validated = assert_reference_only_envelope(env, bridge=bridge, verify_registered=True)
    for ref in validated.all_refs(include_control=True, include_endpoints=False):
        assert ref.startswith("@rcg/")
        assert bridge.has_rcg_ref(ref)
        assert ref in circuit.headers


# ---------------------------------------------------------------------------
# D. End-to-End Pillar 3 Pipeline & Static Hygiene Gates ([0_5_3])
# ---------------------------------------------------------------------------


def test_end_to_end_pillar3_pipeline_runner_board_router_and_envelope() -> None:
    """E2E: IsolatedCodeRunner -> extract_worked_examples_for_board -> MechanicalSolverBoard -> VerdictAndBlameRouter."""
    circuit = StubActiveRCGCircuit()
    reg = StubConnectorRegistry()
    bridge = StubRCGBridge(circuit=circuit, connector_registry=reg)

    buggy_code = (
        "def leaf_inc(x):\n"
        "    return x\n"
        "def compose_double_inc(x):\n"
        "    return leaf_inc(x) * 2\n"
    )
    m3c_tests = (
        "IO_CASES = [\n"
        "    {'fn': 'compose_double_inc', 'args': [2], 'expected': 6},\n"
        "    {'fn': 'compose_double_inc', 'args': [0], 'expected': 2},\n"
        "]\n"
    )
    m1_records = {
        "leaf_inc": [
            {"inputs": {"x": 2}, "output": 3},
            {"inputs": {"x": 0}, "output": 1},
        ]
    }
    super_node = {"node_id": "super::compose_double_inc", "name": "compose_double_inc", "in_file": False}
    sub_node = {"node_id": "sub::leaf_inc", "name": "leaf_inc", "in_file": True}

    # 1. CodeRunner detects behavioral failure on M3C IO_CASES
    runner = IsolatedCodeRunner(timeout_s=10.0, bridge=bridge)
    run_res = runner.verify_node(
        super_node,
        buggy_code,
        test_code=m3c_tests,
        test_source="m3c",
        direct_sub_nodes=[sub_node],
    )
    assert run_res.passed is False
    assert run_res.structural_only is False
    assert run_res.llm_calls == 0
    assert run_res.is_non_crashing_value_mismatch is True
    assert len(run_res.conflict_reports) == 2

    # 2. Extract worked examples & dispatch MechanicalSolverBoard for leaf_inc
    examples_by_sym = extract_worked_examples_for_board(
        test_source=m3c_tests,
        target_symbols=["leaf_inc", "compose_double_inc"],
        raw_report=run_res.report,
        m1_data_records=m1_records,
        signatures_by_symbol={"leaf_inc": "def leaf_inc(x):"},
    )
    leaf_examples = examples_by_sym["leaf_inc"]
    assert is_dispatch_eligible(leaf_examples) is True

    hole_spec = build_hole_spec_from_witnesses(
        "@rcg/hole/leaf_inc",
        "super::compose_double_inc",
        "leaf_inc",
        ("x",),
        "def leaf_inc(x):",
        leaf_examples,
    )
    board = MechanicalSolverBoard(
        circuit=circuit,
        connector_registry=reg,
        solver_runner=lambda **_kw: {
            "final_code": "def leaf_inc(x):\n    return x + 1\n",
            "winning_solver": "eusolver",
            "tree_trimming_history": [{"solver": "eusolver", "cycle": 1, "trim_rate_pct": 80}],
            "board": {"callable_profiles": [{"callable_name": "leaf_inc", "arity": 1}]},
        },
    )
    solve_res = board.dispatch_shared_solver_board(hole_spec, node_id="sub::leaf_inc")
    assert solve_res.solved is True
    assert solve_res.m3_calls == 0 and solve_res.m4_llm_calls == 0

    dist_refs = board.emit_distinguishing_witness(
        "sub::leaf_inc",
        "leaf_inc",
        buggy_code,
        seed_witnesses=leaf_examples,
        reference_fn=lambda x: x + 1 if isinstance(x, int) and not isinstance(x, bool) else x,
    )
    assert dist_refs and all(r.startswith("@rcg/lab/witness/") for r in dist_refs)

    # 3. VerdictAndBlameRouter stamps Rung 0 observation + routes blame + emits validated envelope
    router = VerdictAndBlameRouter(bridge=bridge, circuit=circuit, connector_registry=reg)
    obs_out = router.stamp_rung0_observation(
        node_id="super::compose_double_inc",
        symbol_name="compose_double_inc",
        passed=False,
        round_idx=0,
        report=run_res.report,
        behavioral_cases_executed=run_res.total_tests,
        witnesses=[w.to_witness_dict() for w in run_res.extracted_witnesses],
    )
    blame_out = router.route_implicated_subnode_blame(
        super_node_id="super::compose_double_inc",
        super_symbol_name="compose_double_inc",
        code=buggy_code,
        failure_report=run_res.report,
        sub_nodes=[sub_node],
        is_non_crashing_value_mismatch=run_res.is_non_crashing_value_mismatch,
        test_source="m3c",
        conflict_reports=run_res.conflict_reports,
        round_idx=0,
    )
    assert obs_out["m4_llm_calls"] == 0 and blame_out["m4_llm_calls"] == 0
    env = assert_reference_only_envelope(
        blame_out["outbound_envelope"],
        bridge=bridge,
        verify_registered=True,
    )
    verdict = LabVerdict(
        node_id="super::compose_double_inc",
        symbol_name="compose_double_inc",
        passed=False,
        structural_only=False,
        certainty_tier=obs_out["tier"]["certainty_tier"],
        certainty_u=obs_out["tier"]["certainty_u"],
        direct_weight=obs_out["tier"]["direct_weight"],
        report="0/2 PASS",
        mechanical_solution_code=solve_res.lowered_code,
        mechanical_solver_name=solve_res.winning_solver,
        is_non_crashing_value_mismatch=True,
        conflict_reports=run_res.conflict_reports,
        implicated_subnode_refs=blame_out["blame_refs"],
        verdict_rcg_ref=env.target_ref,
        outbound_envelope=env,  # type: ignore[arg-type]
    )
    assert verdict.m4_llm_calls == 0
    assert verdict.certainty_tier == "behavioral_failed"
    assert verdict.direct_weight == 1.00


def test_static_ast_zero_llm_zero_task_leaks_and_canonical_rcg() -> None:
    """Static AST + regex gate across all 4 laboratory/*.py files."""
    lab_dir = Path(_PKG_ROOT) / "laboratory"
    expected_files = (
        lab_dir / "__init__.py",
        lab_dir / "code_runner.py",
        lab_dir / "mechanical_solvers.py",
        lab_dir / "blame_and_verdict.py",
    )

    banned_task_patterns = (
        "mini_query_dsl",
        "mini_query",
        "QuerySyntaxError",
        "QueryEvalError",
        "handle_comparison",
        "tokenize_query",
        "field_value_resolver",
        "recursive_expression_evaluator",
        "evaluate_query",
        "user.age",
        "incompatible_types",
        "invalid_in_target",
        "unknown_operator",
        "tier IN",
        "_ref_handle_comparison",
        "_ref_classify_operator_prefix",
        "_COMPARISON_PREAMBLE",
        "_TOKENIZER_PREFIX_PREAMBLE",
        "build_handle_comparison_hole_spec",
        "_splice_proven_operator_subhole_into_lexer",
        "classify_operator_prefix",
        "bad_char",
        "trailing_tokens",
        "unterminated_string",
        "upstream_token_stream_contract",
        "_CANONICAL_PRODUCER_QUERIES",
        "LPAREN",
        "LBRACKET",
        "RBRACKET",
        "RPAREN",
        "CL_01_tabulate_align_header",
        "CL_02_tabulate_pipe_line",
        "CL_03_bottle_parse_auth",
        "CL_04_bottle_html_quote",
        "CL_05_more_itertools_is_prime",
        "CL_06_posixpath_dirname",
        "def _ref_",
        'endswith("EvalError")',
        "endswith('EvalError')",
        "recursive-descent tiers",
        "class Token",
        "replace tuple with Token",
    )
    drifted_rcg_names = (
        "Relational " + "Context Graph",
        "Relational " + "Concept Graph",
        "Research " + "Context Graph",
        "Recursive " + "Call Graph",
    )

    saw_canonical_rcg = False
    for path in expected_files:
        assert path.is_file(), f"Missing laboratory module: {path}"
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text)

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in ("generate", "mix_batch"), (
                        f"Forbidden LLM call {node.func.id}() in {path.name}"
                    )
                elif isinstance(node.func, ast.Attribute):
                    assert node.func.attr not in ("generate", "mix_batch"), (
                        f"Forbidden LLM call .{node.func.attr}() in {path.name}"
                    )

        for pat in banned_task_patterns:
            assert pat not in text, f"Task leak pattern {pat!r} found in {path.name}"

        for drifted in drifted_rcg_names:
            assert drifted.lower() not in text.lower(), (
                f"Drifted RCG name {drifted!r} found in {path.name}"
            )

        if "Reflective Call Graph" in text:
            saw_canonical_rcg = True

    assert saw_canonical_rcg, "Canonical 'Reflective Call Graph' term must appear in laboratory/"
