"""Architectural plan-conformance test suite for `Research/pyramid_graph_model/` (zero LLM calls)."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
_RESEARCH_DIR = Path(os.path.dirname(str(_THIS_DIR)))
_REPO_ROOT = Path(os.path.dirname(str(_RESEARCH_DIR)))
_DEPS_DIR = Path(
    os.environ.get(
        "GRAPHMODEL_DEPS_DIR",
        str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs"),
    )
)
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_DEPS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import latent_engine_lossless as lel  # type: ignore[import-not-found]
from Research.pyramid_graph_model.five_module_pyramid_mind import FiveModulePyramidMind
from Research.pyramid_graph_model.general_lab_verifier import (
    GeneralLabVerifier,
    _extract_fenced_python,
    _salvage_truncated_test_suite,
    run_oop_safety_gate,
    run_structural_contract_gate,
)
from Research.pyramid_graph_model.lossless_trinity_pyramid import M1InputAnalysisModule
from Research.pyramid_graph_model.m3a_two_pass_ontology_pyramid import (
    M3ATwoPassOntologyPyramid,
    OntologyNodeSpec,
    TwoPassExpansionStats,
    _stages_compatible_for_merge,
    compute_bottom_up_waves,
)
from Research.pyramid_graph_model.m3b_todo_depth_pyramid import M3BTodoDepthPyramid
from Research.pyramid_graph_model.m3c_test_author_pyramid import M3CTestAuthorPyramid
from Research.pyramid_graph_model.m5_delivery_report import (
    M5DeliveryReportGenerator,
    STATUS_ESCALATED_SOLVED_VS_OPEN,
    STATUS_VERIFIED_DELIVERED,
    TERMINAL_CONTACT_DIRECTIVE,
    TRIGGER_M2_OUTPUT_LIAISON_ESCALATION,
    TRIGGER_M4_VERIFIED_PASS,
)
from Research.pyramid_graph_model.mind_logistics import (
    MODULE_M1,
    MODULE_M2,
    MODULE_M3,
    MODULE_M4,
    MODULE_M5,
    MODULE_MINDSEYE,
    MindLogisticsBus,
)
from Research.pyramid_graph_model.per_node_lab_verifier import (
    NodeVerificationOutcome,
    PerNodeLabVerifier,
    select_repair_target_respecting_shield,
    synthesize_spec_driven_leaf_check,
)
from Research.pyramid_graph_model.two_rcg_bridge import TwoRCGBridge


def _attr_chain(node: ast.AST) -> str:
    parts: List[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    return ".".join(reversed(parts))


def _find_forbidden_mutations(py_path: Path) -> List[str]:
    """Return AST violations if `py_path` directly writes `._nodes` or `.*circuit.headers`."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    violations: List[str] = []

    def _check_target(tgt: ast.AST, lineno: int) -> None:
        base = tgt
        while isinstance(base, ast.Subscript):
            base = base.value
        chain = _attr_chain(base)
        if "._nodes" in chain or chain.endswith("_nodes"):
            if "._nodes" in chain:
                violations.append(f"{py_path.name}:{lineno}: forbidden write to {chain}")
        if ".rcg_circuit.headers" in chain or ".circuit.headers" in chain:
            violations.append(f"{py_path.name}:{lineno}: forbidden write to {chain}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                _check_target(t, node.lineno)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            _check_target(node.target, node.lineno)
        elif isinstance(node, ast.Delete):
            for t in node.targets:
                _check_target(t, node.lineno)
    return violations


class _ConformanceFakeBackend(lel.MockLosslessLatentBackend):
    """Deterministic zero-LLM backend for Stop-After and full-pipeline conformance tests."""

    def generate(
        self,
        system: str,
        latent_ids: List[str],
        prompt: str,
        max_tokens: int = 3200,
        ast_grammar_mode: bool = False,
        required_symbols: Any = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del latent_ids, max_tokens, ast_grammar_mode, required_symbols, temperature, kwargs
        if (
            "Pass-2 ontology cleanup" in system
            or "reviewing the planned module architecture" in system
        ):
            return {"text": "```yaml\nmerge_groups: []\nconode_contracts: []\n```"}
        if "level: 0" in prompt:
            return {
                "text": (
                    "```yaml\n"
                    "name: mini_calc\n"
                    "kind: package\n"
                    "in_file: false\n"
                    "summary: Tiny calculator package orchestrating add_one and double_add.\n"
                    "sub_nodes:\n"
                    "  - name: add_one\n"
                    "    kind: function\n"
                    "    in_file: true\n"
                    "    estimated_lines: 12\n"
                    "    summary: Increment integer input by exactly one unit.\n"
                    "    signature: 'def add_one(x: int) -> int:'\n"
                    "    inputs:\n"
                    "      - name: x\n"
                    "        type: int\n"
                    "        description: Input integer\n"
                    "    outputs:\n"
                    "      - name: value\n"
                    "        type: int\n"
                    "        description: Incremented integer\n"
                    "    dependencies: []\n"
                    "    co_node_contracts:\n"
                    "      double_add: 'Provides incremented integer consumed by double_add'\n"
                    "    sub_nodes: []\n"
                    "  - name: double_add\n"
                    "    kind: function\n"
                    "    in_file: true\n"
                    "    estimated_lines: 16\n"
                    "    summary: Double add_one(x) to produce 2 * (x + 1).\n"
                    "    signature: 'def double_add(x: int) -> int:'\n"
                    "    inputs:\n"
                    "      - name: x\n"
                    "        type: int\n"
                    "        description: Input integer\n"
                    "    outputs:\n"
                    "      - name: result\n"
                    "        type: int\n"
                    "        description: Doubled result\n"
                    "    dependencies:\n"
                    "      - add_one\n"
                    "    co_node_contracts:\n"
                    "      add_one: 'Calls add_one(x) and doubles the output'\n"
                    "    sub_nodes: []\n"
                    "```"
                )
            }
        return {"text": "```yaml\nin_file: true\nsub_nodes: []\n```"}


class TestPlanConformance(unittest.TestCase):
    """Enforces every Stage 1 + Stage 2 architectural invariant deterministically."""

    def test_01_ast_zero_direct_m3_or_rcg_header_mutations(self) -> None:
        for fname in ("per_node_lab_verifier.py", "five_module_pyramid_mind.py"):
            fpath = _THIS_DIR / fname
            self.assertTrue(fpath.is_file(), f"Missing {fpath}")
            violations = _find_forbidden_mutations(fpath)
            self.assertEqual(violations, [], f"AST boundary violations in {fname}:\n" + "\n".join(violations))

    def test_02_mind_logistics_routing_eta_firewall_clearance_and_transcript(self) -> None:
        bus = MindLogisticsBus(base_tau=0.45)

        # 1. Direct contact routing when in S.contacts and U(r) >= tau
        direct_msg = bus.route_and_send(
            MODULE_M4,
            MODULE_M5,
            payload={"root_verified": True},
            plain_summary="Testing Lab verified final deliverable.",
            rcg_links=["@rcg/root"],
            urgency_llm=0.95,
            owner_score=0.9,
        )
        self.assertEqual(direct_msg.receiver, MODULE_M5)
        self.assertEqual(direct_msg.routed_via, "direct_contact")
        self.assertGreaterEqual(direct_msg.urgency_fused, direct_msg.threshold_tau)

        # 2. M2 fallback when U(r) < tau (or receiver not in contacts)
        low_u_msg = bus.route_and_send(
            MODULE_M4,
            MODULE_M5,
            payload={"note": "uncertain"},
            plain_summary="Low-urgency check.",
            urgency_llm=0.1,
            owner_score=0.1,
        )
        self.assertEqual(low_u_msg.receiver, MODULE_M2)
        self.assertEqual(low_u_msg.routed_via, "fallback_m2")
        self.assertEqual(low_u_msg.payload.get("original_candidate"), MODULE_M5)

        # 3. Mandatory ETA stripping before M3 (including duck-typed send/route_message)
        m3_msg = bus.send(
            sender=MODULE_M2,
            receiver=MODULE_M3,
            msg_type="work_order",
            payload={
                "objective": "Implement parser",
                "eta_build": 4.0,
                "eta_debug": 2.0,
                "buffer_ticks": 1.0,
                "notes": "Keep clean; eta_ticks=9; ETA: 5 turns",
            },
            plain_summary="Work order for builder; eta_build=4.0; ETA: 5 turns",
            liaison="coder_liaison",
        )
        self.assertEqual(m3_msg.receiver, MODULE_M3)
        self.assertTrue(m3_msg.eta_stripped)
        self.assertGreater(m3_msg.eta_items_removed, 0)
        dumped_m3 = json.dumps(m3_msg.to_dict()).lower()
        for tok in ("eta_build", "eta_debug", "eta_ticks", "buffer_ticks", "eta:"):
            self.assertNotIn(tok, dumped_m3)

        # 4. Asymmetric verify_and_clear clearance on PROPOSE_GLOBAL
        m3_cheat = bus.propose_global(
            MODULE_M3, "rcg_global", "node_1", "verify_and_clear", {"verified": True}, auto_adjudicate=True
        )
        self.assertEqual(m3_cheat.status, "rejected")
        m3_cheat_override = bus.adjudicate_proposal(m3_cheat.proposal_id, approved=True)
        self.assertEqual(m3_cheat_override.status, "rejected")

        # Duck-typed proposal dict from M4 (PerNodeLabVerifier style)
        m4_prop = bus.propose_global(
            {
                "source_module": "laboratory",
                "target_aor": "rcg_global",
                "node_id": "node_1",
                "symbol_name": "add_one",
                "verified": True,
                "certainty_u": 0.99,
            }
        )
        self.assertEqual(m4_prop.proposer, MODULE_M4)
        self.assertEqual(m4_prop.action, "verify_and_clear")
        approved_m4 = bus.adjudicate_proposal(m4_prop.proposal_id, approved=True, note="Lab verified.")
        self.assertEqual(approved_m4.status, "approved")

        # 5. Plain-English transcript generation
        with tempfile.TemporaryDirectory() as tmp:
            j_path, md_path = bus.export_transcript(tmp)
            self.assertTrue(j_path.is_file())
            self.assertTrue(md_path.is_file())
            md_txt = md_path.read_text(encoding="utf-8")
            self.assertIn("Builder (M3)", md_txt)
            self.assertIn("Testing Lab (M4)", md_txt)
            self.assertIn("ETA protection check", md_txt)
            self.assertIn("Shared Memory Custodian (MindsEye) Proposals", md_txt)

    def test_03_m1_preserves_long_prompt_and_emits_7axis_and_rcg1(self) -> None:
        long_prompt = (
            "DEFINE add_one: Pure integer incrementer add_one(x: int) -> int.\n"
            "DEFINE double_add: Compose double_add(x: int) -> int via add_one.\n\n"
            + "\n".join(
                f"{i}. Requirement block {i}: preserve deterministic edge case handling for value {i * 17}."
                for i in range(1, 55)
            )
        )
        self.assertGreater(len(long_prompt), 2500)
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            backend = _ConformanceFakeBackend()
            m1 = M1InputAnalysisModule(section_size=360, local_depth=1, recurrent_steps=2)
            bus = MindLogisticsBus()
            res = m1.analyze(long_prompt, backend, bridge, logistics_bus=bus, write_rcg1=True)
            self.assertEqual(res["task_spec_chars"], len(long_prompt))
            self.assertEqual(res["task_spec_full"], long_prompt)
            self.assertIn("input_certainty", res)
            self.assertIn("mean_composite_u", res["input_certainty"])
            self.assertIn("overview", res["input_certainty"])
            self.assertTrue(bool(res["overview"].get("title")))
            self.assertGreaterEqual(len(res["concept_nodes"]), 2)
            rcg1_dir = Path(res["rcg1_plan_path"])
            self.assertTrue(rcg1_dir.is_dir())
            self.assertTrue(any(rcg1_dir.rglob("*.md")))

    def test_04_m3a_refuses_blank_merges_and_parses_explicit_contracts(self) -> None:
        # 1. Refuses to merge blank specs
        blank_a = OntologyNodeSpec(
            node_id="n_a",
            name="helper_a",
            kind="function",
            addr="0.1",
            level=1,
            in_file=True,
            estimated_lines=22,
            summary="Step A",
            signature="",
            inputs=[],
            outputs=[],
            super_node_id="root",
        )
        blank_b = OntologyNodeSpec(
            node_id="n_b",
            name="helper_b",
            kind="function",
            addr="0.2",
            level=1,
            in_file=True,
            estimated_lines=22,
            summary="Step B",
            signature="",
            inputs=[],
            outputs=[],
            super_node_id="root",
        )
        self.assertFalse(_stages_compatible_for_merge(blank_a, blank_b))
        self.assertFalse(_stages_compatible_for_merge(blank_a, blank_b, allow_micro_fold=True))

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            be = _ConformanceFakeBackend()
            m3a = M3ATwoPassOntologyPyramid(be, rcg_circuit=bridge.circuit, rcg_bridge=bridge, recurrent_steps=2)
            stats = TwoPassExpansionStats()
            nodes = {"n_a": blank_a, "n_b": blank_b}
            m3a._apply_merge_group(nodes, ["helper_a", "helper_b"], "merged_blank", 30, set(), stats)
            self.assertEqual(stats.pass2_collapsed_merges, 0)
            self.assertEqual(len(nodes), 2)

            # 2. Parses explicit inputs/outputs/dependencies/co_node_contracts
            res = m3a.run(
                task_name="mini_calc",
                spec_text="DEFINE add_one: add_one(x: int) -> int.\nDEFINE double_add: double_add(x: int) -> int.",
                required_symbols=["add_one", "double_add"],
                planplan_dir=tpath / "PlanPlan",
            )
            by_name = {n.name: n for n in res.nodes.values()}
            self.assertEqual(by_name["add_one"].inputs[0]["name"], "x")
            self.assertEqual(by_name["add_one"].inputs[0]["type"], "int")
            self.assertEqual(by_name["add_one"].outputs[0]["type"], "int")
            self.assertIn("double_add", by_name["add_one"].co_node_contracts)
            self.assertEqual(by_name["double_add"].dependencies, ["add_one"])

    def test_05_m4_rejects_empty_stubs_and_enforces_verified_shield(self) -> None:
        node = OntologyNodeSpec(
            node_id="n_f",
            name="f",
            kind="function",
            addr="0.1",
            level=1,
            in_file=True,
            estimated_lines=10,
            summary="Compute f(x) cleanly.",
            signature="def f(x: int) -> int:",
            inputs=[{"name": "x", "type": "int"}],
            outputs=[{"name": "out", "type": "int"}],
        )
        chk = synthesize_spec_driven_leaf_check(node, "DEFINE f: f(x: int) -> int")
        for stub_code in (
            "def f(x):\n    pass\n",
            "def f(x):\n    return None\n",
            "def f(x):\n    raise NotImplementedError\n",
        ):
            ok, rep = chk(stub_code, stub_code)
            self.assertFalse(ok, f"Stub should be rejected: {stub_code!r} (got {rep})")

        ok_real, rep_real = chk("def f(x: int) -> int:\n    return x + 1\n", "def f(x: int) -> int:\n    return x + 1\n")
        self.assertTrue(ok_real, rep_real)

        # Verified-node shield: passing nodes without traced error frames or with certainty >= 0.99 must NOT be selected
        n_ok = OntologyNodeSpec(
            node_id="n_ok", name="add_one", kind="function", addr="0.1", level=1, in_file=True, summary="ok"
        )
        n_ok2 = OntologyNodeSpec(
            node_id="n_ok2", name="double_add", kind="function", addr="0.2", level=1, in_file=True, summary="ok2"
        )
        outcomes = {
            "n_ok": NodeVerificationOutcome(
                node_id="n_ok", symbol_name="add_one", passed=True, code="def add_one(x): return x+1",
                repair_rounds_used=0, certainty_u=0.99,
            ),
            "n_ok2": NodeVerificationOutcome(
                node_id="n_ok2", symbol_name="double_add", passed=True, code="def double_add(x): return 2*(x+1)",
                repair_rounds_used=0, certainty_u=0.95,
            ),
        }
        selected = select_repair_target_respecting_shield(
            ordered_ids=["n_ok", "n_ok2"],
            nodes_by_id={"n_ok": n_ok, "n_ok2": n_ok2},
            node_outcomes=outcomes,
            implicated_symbols=["add_one", "double_add"],
            failure_report="AssertionError: expected 10 got 8",
        )
        self.assertIsNone(selected)

    def test_06_stop_after_m3a_and_full_pass_vs_escalation_m5(self) -> None:
        spec = (
            "DEFINE add_one: Increment x by 1: def add_one(x: int) -> int:\n"
            "DEFINE double_add: Return 2 * add_one(x): def double_add(x: int) -> int:\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            run_dir = tpath / "run_stop"
            bridge = TwoRCGBridge(archive_root=run_dir / "rcg1", vault_dir=run_dir / "vault")
            backend = _ConformanceFakeBackend()
            mind = FiveModulePyramidMind(backend=backend, bridge=bridge)

            res_ckpt = mind.run(
                spec,
                root_name="mini_calc",
                required_symbols=["add_one", "double_add"],
                planplan_out_dir=run_dir / "rcg1" / "planplan",
                stage_checkpoint_dir=run_dir / "stages",
                stop_after="m3a",
                run_dir=run_dir,
            )
            self.assertFalse(res_ckpt.m5_delivered)
            self.assertEqual(res_ckpt.delivery_mode, "stopped_after:m3a")
            self.assertIsNotNone(res_ckpt.logistics_bus)
            self.assertGreater(res_ckpt.messages_count, 0)

            for artifact in (
                "stage_messages.json",
                "stage_messages_transcript.md",
                "stage_01_m1_overview.json",
                "stage_03_m3a_plan.json",
            ):
                p = run_dir / artifact
                self.assertTrue(p.is_file(), f"Missing {p}")
                self.assertGreater(p.stat().st_size, 0, f"Empty {p}")

            msg_doc = json.loads((run_dir / "stage_messages.json").read_text(encoding="utf-8"))
            m3_msgs = [m for m in msg_doc["messages"] if m["receiver"] == MODULE_M3]
            self.assertGreater(len(m3_msgs), 0)
            for m in m3_msgs:
                self.assertTrue(m["eta_stripped"])
                serialized = json.dumps(m).lower()
                for leak in ("eta_build", "eta_debug", "eta_ticks", "buffer_ticks", "hidden_budget"):
                    self.assertNotIn(leak, serialized)

        # Full run PASS -> M4 -> M5 direct delivery
        with tempfile.TemporaryDirectory() as tmp2:
            tpath2 = Path(tmp2)
            bridge2 = TwoRCGBridge(archive_root=tpath2 / "rcg1", vault_dir=tpath2 / "vault")
            backend2 = _ConformanceFakeBackend()
            m3b2 = M3BTodoDepthPyramid(
                code_generator_hook=lambda stage, node, **kw: (
                    "def add_one(x: int) -> int:\n    return x + 1\n"
                    if node.name == "add_one"
                    else "def double_add(x: int) -> int:\n    return 2 * add_one(x)\n"
                )
            )
            mind2 = FiveModulePyramidMind(backend=backend2, bridge=bridge2, m3b=m3b2)
            res_pass = mind2.run(
                spec,
                root_name="mini_calc",
                required_symbols=["add_one", "double_add"],
                node_checks_map={
                    "add_one": lambda c: (exec(c, ns := {}) or ns["add_one"](3) == 4, "1/1 PASS"),
                    "double_add": lambda c: (exec(c, ns := {}) or ns["double_add"](3) == 8, "1/1 PASS"),
                },
                root_checks_fn=lambda c: (exec(c, ns := {}) or ns["double_add"](4) == 10, "1/1 PASS"),
                planplan_out_dir=tpath2 / "PlanPlan",
                run_dir=tpath2,
            )
            self.assertTrue(res_pass.root_verified)
            self.assertTrue(res_pass.m5_delivered)
            self.assertEqual(res_pass.delivery_mode, "verified_full")
            self.assertTrue(
                any(
                    m.sender == MODULE_M4 and m.receiver == MODULE_M5
                    for m in res_pass.logistics_bus.messages
                )
            )

        # Full run FAIL -> M2 output_liaison -> M5 Solved-vs-Open escalation report
        with tempfile.TemporaryDirectory() as tmp3:
            tpath3 = Path(tmp3)
            bridge3 = TwoRCGBridge(archive_root=tpath3 / "rcg1", vault_dir=tpath3 / "vault")
            backend3 = _ConformanceFakeBackend()
            m3b3 = M3BTodoDepthPyramid(
                code_generator_hook=lambda stage, node, **kw: (
                    "def add_one(x: int) -> int:\n    return x + 1\n"
                    if node.name == "add_one"
                    else "def double_add(x: int) -> int:\n    return 0\n"
                )
            )
            mind3 = FiveModulePyramidMind(backend=backend3, bridge=bridge3, m3b=m3b3)
            res_fail = mind3.run(
                spec,
                root_name="mini_calc",
                required_symbols=["add_one", "double_add"],
                node_checks_map={
                    "add_one": lambda c: (exec(c, ns := {}) or ns["add_one"](3) == 4, "1/1 PASS"),
                    "double_add": lambda c: (exec(c, ns := {}) or ns["double_add"](3) == 8, "0/1 FAIL: got 0"),
                },
                root_checks_fn=lambda c: (exec(c, ns := {}) or ns["double_add"](4) == 10, "0/1 FAIL"),
                planplan_out_dir=tpath3 / "PlanPlan",
                run_dir=tpath3,
            )
            self.assertFalse(res_fail.root_verified)
            self.assertTrue(res_fail.m5_delivered)
            self.assertEqual(res_fail.delivery_mode, "solved_vs_open_escalation")
            self.assertIsNotNone(res_fail.m5_package)
            self.assertEqual(res_fail.m5_package.telemetry.get("delivery_mode"), "solved_vs_open_escalation")
            self.assertIn("add_one", res_fail.m5_package.telemetry.get("solved_symbols", []))
            self.assertIn("double_add", res_fail.m5_package.telemetry.get("open_symbols", []))
            self.assertTrue(
                any(
                    m.sender == MODULE_M2 and m.receiver == MODULE_M5 and m.liaison == "output_liaison"
                    for m in res_fail.logistics_bus.messages
                )
            )

    def test_07_m3a_helper_disambiguation_and_exception_contracts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            be = _ConformanceFakeBackend()
            m3a = M3ATwoPassOntologyPyramid(be, rcg_circuit=bridge.circuit, rcg_bridge=bridge, recurrent_steps=1)

            root_n = OntologyNodeSpec(
                node_id="pkg",
                name="mini_calc",
                kind="package",
                addr="0",
                level=0,
                in_file=False,
                sub_node_ids=["n_parse", "n_total"],
            )
            parse_n = OntologyNodeSpec(
                node_id="n_parse",
                name="parse_items",
                kind="function",
                addr="0.1",
                level=1,
                in_file=True,
                super_node_id="pkg",
                signature="def parse_items(raw: str) -> list:",
                inputs=[{"name": "raw", "type": "str", "description": "Raw input string"}],
                outputs=[{"name": "items", "type": "list", "description": "Parsed items"}],
                dependencies=["validate_input", "CalcFormatError"],
                sub_node_ids=["n_val_a", "n_exc"],
            )
            total_n = OntologyNodeSpec(
                node_id="n_total",
                name="compute_total",
                kind="function",
                addr="0.2",
                level=1,
                in_file=True,
                super_node_id="pkg",
                signature="def compute_total(items: list) -> int:",
                inputs=[{"name": "items", "type": "list", "description": "Parsed items"}],
                outputs=[{"name": "total", "type": "int", "description": "Integer total"}],
                dependencies=["validate_input"],
                sub_node_ids=["n_val_b"],
            )
            val_a = OntologyNodeSpec(
                node_id="n_val_a",
                name="validate_input",
                kind="helper",
                addr="0.1.1",
                level=2,
                in_file=True,
                super_node_id="n_parse",
                signature="def validate_input(raw: str) -> str:",
                inputs=[{"name": "raw", "type": "str", "description": "Raw text"}],
                outputs=[{"name": "cleaned", "type": "str", "description": "Cleaned text"}],
            )
            val_b = OntologyNodeSpec(
                node_id="n_val_b",
                name="validate_input",
                kind="helper",
                addr="0.2.1",
                level=2,
                in_file=True,
                super_node_id="n_total",
                signature="def validate_input(items: list) -> list:",
                inputs=[{"name": "items", "type": "list", "description": "Input list"}],
                outputs=[{"name": "valid_items", "type": "list", "description": "Validated list"}],
            )
            exc_n = OntologyNodeSpec(
                node_id="n_exc",
                name="CalcFormatError",
                kind="exception",
                addr="0.1.2",
                level=2,
                in_file=True,
                super_node_id="n_parse",
                signature="class CalcFormatError(ValueError):",
                summary="Raised when raw input format is invalid.",
                outputs=[{"name": "err", "type": "str", "description": "Accidental synthetic output"}],
                co_node_ids=["n_parse"],
            )
            nodes = {
                "pkg": root_n,
                "n_parse": parse_n,
                "n_total": total_n,
                "n_val_a": val_a,
                "n_val_b": val_b,
                "n_exc": exc_n,
            }
            renames = m3a._disambiguate_colliding_helper_names(
                nodes,
                required_symbols=["parse_items", "compute_total", "CalcFormatError"],
            )
            self.assertEqual(len(renames), 2)
            self.assertNotEqual(val_a.name, val_b.name)
            self.assertEqual(val_a.name, "parse_items_validate_input")
            self.assertEqual(val_b.name, "compute_total_validate_input")
            self.assertIn("def parse_items_validate_input", val_a.signature)
            self.assertIn("def compute_total_validate_input", val_b.signature)
            self.assertIn("parse_items_validate_input", parse_n.dependencies)
            self.assertIn("compute_total_validate_input", total_n.dependencies)

            aligned = m3a._align_conode_contracts(nodes, [], TwoPassExpansionStats())
            self.assertIsInstance(aligned, dict)
            self.assertGreater(len(aligned), 0)
            self.assertEqual(exc_n.outputs, [])
            exc_contract = parse_n.co_node_contracts.get("n_exc")
            self.assertIsInstance(exc_contract, dict)
            self.assertEqual(exc_contract.get("contract_type"), "raises_exception")
            self.assertEqual(exc_contract.get("exception_class"), "CalcFormatError")

    def test_08_general_lab_verifier_and_5solver_witness_integration(self) -> None:
        from Research.proto_graph_model.m4_lab_toolset import M4LabToolset

        gv = GeneralLabVerifier(timeout_s=10.0)
        node = OntologyNodeSpec(
            node_id="n_dpo",
            name="double_plus_one",
            kind="function",
            addr="0.1",
            level=1,
            in_file=True,
            estimated_lines=10,
            summary="Return 2 * x + 1 for integer x.",
            signature="def double_plus_one(x: int) -> int:",
            inputs=[{"name": "x", "type": "int"}],
            outputs=[{"name": "y", "type": "int"}],
        )
        suite_code = (
            "IO_CASES = [\n"
            '    {"fn": "double_plus_one", "args": [0], "kwargs": {}, "expected": 1, "expected_exc": None},\n'
            '    {"fn": "double_plus_one", "args": [1], "kwargs": {}, "expected": 3, "expected_exc": None},\n'
            '    {"fn": "double_plus_one", "args": [2], "kwargs": {}, "expected": 5, "expected_exc": None},\n'
            '    {"fn": "double_plus_one", "args": [5], "kwargs": {}, "expected": 11, "expected_exc": None},\n'
            '    {"fn": "double_plus_one", "args": [-3], "kwargs": {}, "expected": -5, "expected_exc": None},\n'
            "]\n"
            "def test_double_plus_one_behavior():\n"
            "    assert double_plus_one(4) == 9\n"
        )

        # 1. Stub rejection at Stage 1 structural gate
        res_stub = gv.verify_node(
            node,
            "def double_plus_one(x: int) -> int:\n    pass\n",
            test_code_override=suite_code,
        )
        self.assertFalse(res_stub.passed)
        self.assertEqual(res_stub.stage_reached, "structural_gate")

        # 2. Real broken code FAIL with traceback + WITNESS_TABLE_JSON:
        broken_code = "def double_plus_one(x: int) -> int:\n    return 2 * x\n"
        res_fail = gv.verify_node(node, broken_code, test_code_override=suite_code)
        self.assertFalse(res_fail.passed)
        self.assertIn("WITNESS_TABLE_JSON:", res_fail.report)
        self.assertTrue(any(f.traceback for f in res_fail.failures))

        # 3. Passing code PASS
        good_code = "def double_plus_one(x: int) -> int:\n    return 2 * x + 1\n"
        res_pass = gv.verify_node(node, good_code, test_code_override=suite_code)
        self.assertTrue(res_pass.passed, res_pass.report)
        self.assertGreaterEqual(res_pass.passed_tests, 5)

        # 4. PerNodeLabVerifier feeds GeneralLabVerifier WITNESS_TABLE_JSON into 5-solver board
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            be = _ConformanceFakeBackend()
            m3a = M3ATwoPassOntologyPyramid(be, rcg_circuit=bridge.circuit, rcg_bridge=bridge, recurrent_steps=1)
            m3b = M3BTodoDepthPyramid(
                code_generator_hook=lambda **kw: (_ for _ in ()).throw(AssertionError("M3B should not run when 5-solver solves"))
            )
            m4_lab = M4LabToolset(circuit=bridge.circuit)
            bus = MindLogisticsBus()
            verifier = PerNodeLabVerifier(enable_mechanical_leaf_solver=True)
            outcome = verifier.verify_and_repair_node(
                node,
                broken_code,
                "",
                None,
                backend=be,
                bridge=bridge,
                m3a_engine=m3a,
                m3b_engine=m3b,
                m4_lab_toolset=m4_lab,
                max_repair_rounds=1,
                task_spec="DEFINE double_plus_one: Return 2 * x + 1.",
                logistics_bus=bus,
                test_code_override=suite_code,
            )
            self.assertTrue(outcome.passed, outcome.report)
            self.assertEqual(outcome.repair_rounds_used, 0)
            self.assertIn("5-solver", outcome.propose_global_updates[-1]["verdict_note"])

    def test_09_m5_delivery_report_generator_pass_and_escalation(self) -> None:
        bus_pass = MindLogisticsBus()
        bus_pass.send(
            sender=MODULE_M2,
            receiver=MODULE_M3,
            msg_type="work_order",
            payload={"objective": "Implement add_one", "eta_build": 3.0},
            plain_summary="Coder order",
            liaison="coder_liaison",
        )
        bus_pass.route_and_send(
            sender=MODULE_M3,
            candidate_receiver=MODULE_M4,
            kind="code_handoff",
            rcg_links=["n_add"],
            payload={"node_id": "n_add"},
            plain_summary="Builder submitted add_one",
            urgency_llm=0.95,
        )
        bus_pass.route_and_send(
            sender=MODULE_M4,
            candidate_receiver=MODULE_M5,
            kind="root_verified_handoff",
            rcg_links=["root"],
            payload={"root_verified": True},
            plain_summary="Lab verified root",
            urgency_llm=0.95,
        )

        outcomes_pass = {
            "n_add": NodeVerificationOutcome(
                node_id="n_add",
                symbol_name="add_one",
                passed=True,
                code="def add_one(x: int) -> int:\n    return x + 1\n",
                repair_rounds_used=0,
                report="3/3 PASS",
                certainty_u=0.98,
            )
        }
        reporter = M5DeliveryReportGenerator()
        with tempfile.TemporaryDirectory() as tmp:
            rep_pass, jp, mp = reporter.generate_and_export(
                out_dir=Path(tmp),
                root_name="mini_calc",
                root_verified=True,
                node_outcomes=outcomes_pass,
                required_symbols=["add_one"],
                assembled_code="def add_one(x: int) -> int:\n    return x + 1\n",
                logistics_bus=bus_pass,
            )
            self.assertEqual(rep_pass.delivery_status, STATUS_VERIFIED_DELIVERED)
            self.assertEqual(rep_pass.delivery_trigger, TRIGGER_M4_VERIFIED_PASS)
            self.assertEqual(rep_pass.contact_directive, TERMINAL_CONTACT_DIRECTIVE)
            self.assertTrue(rep_pass.boundary_audit.all_boundaries_held)
            self.assertTrue(jp.is_file() and mp.is_file())
            md_txt = mp.read_text(encoding="utf-8")
            self.assertIn(STATUS_VERIFIED_DELIVERED, md_txt)
            self.assertIn(TERMINAL_CONTACT_DIRECTIVE, md_txt)

        bus_fail = MindLogisticsBus()
        bus_fail.send(
            sender=MODULE_M2,
            receiver=MODULE_M5,
            msg_type="work_order",
            payload={"escalation_reason": "Node double_add failed checks."},
            plain_summary="Output liaison escalation",
            liaison="output_liaison",
        )
        outcomes_fail = {
            **outcomes_pass,
            "n_dbl": NodeVerificationOutcome(
                node_id="n_dbl",
                symbol_name="double_add",
                passed=False,
                code="def double_add(x: int) -> int:\n    return 0\n",
                repair_rounds_used=2,
                report="0/2 PASS\nFAIL test_double: AssertionError: expected 8 got 0",
                certainty_u=0.25,
            ),
        }
        rep_fail = reporter.generate(
            root_name="mini_calc",
            root_verified=False,
            node_outcomes=outcomes_fail,
            required_symbols=["add_one", "double_add"],
            assembled_code="def add_one(x: int) -> int:\n    return x + 1\n\ndef double_add(x: int) -> int:\n    return 0\n",
            logistics_bus=bus_fail,
            escalation_reason="double_add failed checks",
            m2_output_dispatch={"woken_liaisons": ["output_liaison"]},
        )
        self.assertEqual(rep_fail.delivery_status, STATUS_ESCALATED_SOLVED_VS_OPEN)
        self.assertEqual(rep_fail.delivery_trigger, TRIGGER_M2_OUTPUT_LIAISON_ESCALATION)
        self.assertEqual(rep_fail.contact_directive, TERMINAL_CONTACT_DIRECTIVE)
        self.assertTrue(rep_fail.boundary_audit.all_boundaries_held)
        self.assertEqual([e.symbol_name for e in rep_fail.verified_nodes], ["add_one"])
        self.assertEqual([e.symbol_name for e in rep_fail.open_nodes], ["double_add"])

    def test_10_end_to_end_zero_leak_mode_writes_m5_and_transcript(self) -> None:
        class _ZeroLeakBehavioralBackend(_ConformanceFakeBackend):
            def generate(
                self,
                system: str,
                latent_ids: List[str],
                prompt: str,
                max_tokens: int = 3200,
                ast_grammar_mode: bool = False,
                required_symbols: Any = None,
                temperature: float = 0.0,
                **kwargs: Any,
            ) -> Dict[str, Any]:
                if "IO_CASES" in system or "SPECIFICATION:" in prompt:
                    target_block = prompt.split("TARGET:", 1)[-1].split("RELATED ITEMS:", 1)[0]
                    if '"name": "add_one"' in target_block:
                        return {
                            "text": (
                                "```python\n"
                                "IO_CASES = [\n"
                                '    {"fn": "add_one", "args": [0], "kwargs": {}, "expected": 1, "expected_exc": None},\n'
                                '    {"fn": "add_one", "args": [3], "kwargs": {}, "expected": 4, "expected_exc": None},\n'
                                "]\n"
                                "def test_add_one_contract():\n"
                                "    assert add_one(5) == 6\n"
                                "```\n"
                            )
                        }
                    return {
                        "text": (
                            "```python\n"
                            "IO_CASES = [\n"
                            '    {"fn": "double_add", "args": [0], "kwargs": {}, "expected": 2, "expected_exc": None},\n'
                            '    {"fn": "double_add", "args": [3], "kwargs": {}, "expected": 8, "expected_exc": None},\n'
                            "]\n"
                            "def test_double_add_contract():\n"
                            "    assert double_add(4) == 10\n"
                            "```\n"
                        )
                    }
                return super().generate(
                    system,
                    latent_ids,
                    prompt,
                    max_tokens=max_tokens,
                    ast_grammar_mode=ast_grammar_mode,
                    required_symbols=required_symbols,
                    temperature=temperature,
                    **kwargs,
                )

        spec = (
            "DEFINE add_one: Increment x by 1: def add_one(x: int) -> int:\n"
            "DEFINE double_add: Return 2 * add_one(x): def double_add(x: int) -> int:\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_zero_leak_pass"
            bridge = TwoRCGBridge(archive_root=run_dir / "rcg1", vault_dir=run_dir / "vault")
            backend = _ZeroLeakBehavioralBackend()
            m3b = M3BTodoDepthPyramid(
                code_generator_hook=lambda stage, node, **kw: (
                    "def add_one(x: int) -> int:\n    return x + 1\n"
                    if node.name == "add_one"
                    else "def double_add(x: int) -> int:\n    return 2 * add_one(x)\n"
                )
            )
            mind = FiveModulePyramidMind(backend=backend, bridge=bridge, m3b=m3b)
            res = mind.run(
                spec,
                root_name="mini_calc",
                required_symbols=["add_one", "double_add"],
                node_checks_map={},
                root_checks_fn=None,
                planplan_out_dir=run_dir / "PlanPlan",
                stop_after="full",
                run_dir=run_dir,
            )
            self.assertTrue(res.root_verified)
            self.assertTrue(res.m5_delivered)
            self.assertEqual(res.m5_delivery_status, STATUS_VERIFIED_DELIVERED)
            self.assertTrue(res.m5_boundary_audit.get("all_boundaries_held"))
            report_md = run_dir / "stage_05_m5_report.md"
            report_json = run_dir / "stage_05_m5_report.json"
            transcript_md = run_dir / "stage_messages_transcript.md"
            self.assertTrue(report_md.is_file() and report_json.is_file())
            self.assertTrue(transcript_md.is_file())
            md_txt = report_md.read_text(encoding="utf-8")
            self.assertIn(STATUS_VERIFIED_DELIVERED, md_txt)
            self.assertIn(TERMINAL_CONTACT_DIRECTIVE, md_txt)
            self.assertIn("Final Delivery (M5)", transcript_md.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp2:
            run_dir2 = Path(tmp2) / "run_zero_leak_fail"
            bridge2 = TwoRCGBridge(archive_root=run_dir2 / "rcg1", vault_dir=run_dir2 / "vault")
            backend2 = _ZeroLeakBehavioralBackend()
            m3b2 = M3BTodoDepthPyramid(
                code_generator_hook=lambda stage, node, **kw: (
                    "def add_one(x: int) -> int:\n    return x + 1\n"
                    if node.name == "add_one"
                    else "def double_add(x: int) -> int:\n    return 0\n"
                )
            )
            mind2 = FiveModulePyramidMind(
                backend=backend2,
                bridge=bridge2,
                m3b=m3b2,
                verifier=PerNodeLabVerifier(enable_mechanical_leaf_solver=False),
            )
            res2 = mind2.run(
                spec,
                root_name="mini_calc",
                required_symbols=["add_one", "double_add"],
                node_checks_map={},
                root_checks_fn=None,
                planplan_out_dir=run_dir2 / "PlanPlan",
                stop_after="full",
                run_dir=run_dir2,
            )
            self.assertFalse(res2.root_verified)
            self.assertTrue(res2.m5_delivered)
            self.assertEqual(res2.m5_delivery_status, STATUS_ESCALATED_SOLVED_VS_OPEN)
            self.assertTrue(res2.m5_boundary_audit.get("all_boundaries_held"))
            md_txt2 = (run_dir2 / "stage_05_m5_report.md").read_text(encoding="utf-8")
            self.assertIn(STATUS_ESCALATED_SOLVED_VS_OPEN, md_txt2)
            self.assertIn(TERMINAL_CONTACT_DIRECTIVE, md_txt2)

    def test_11_oop_ast_safety_gate_catches_violations_and_passes_clean_oop(self) -> None:
        # (a) Unresolved self.missing_step() inside a class
        bad_self_code = (
            "class PipelineWorker:\n"
            "    def __init__(self, scale: int) -> None:\n"
            "        self.scale = scale\n\n"
            "    def run(self, x: int) -> int:\n"
            "        return self.missing_step(x) * self.scale\n"
        )
        ok_a, errs_a = run_oop_safety_gate(bad_self_code)
        self.assertFalse(ok_a)
        self.assertTrue(any("missing_step" in e for e in errs_a), errs_a)

        # (b) Duplicate top-level def helper_a
        dup_code = (
            "def helper_a(x: int) -> int:\n"
            "    return x + 1\n\n"
            "def helper_a(x: int) -> int:\n"
            "    return x + 2\n"
        )
        ok_b, errs_b = run_oop_safety_gate(dup_code)
        self.assertFalse(ok_b)
        self.assertTrue(any("Duplicate top-level definition `helper_a`" in e for e in errs_b), errs_b)

        # (c) Circular call to forbidden unbuilt super_node main_entry()
        circ_code = (
            "def leaf_step(x: int) -> int:\n"
            "    if x < 0:\n"
            "        return main_entry(0)\n"
            "    return x + 1\n"
        )
        ok_c, errs_c = run_oop_safety_gate(circ_code, forbidden_ancestors=["main_entry"])
        self.assertFalse(ok_c)
        self.assertTrue(any("main_entry()" in e for e in errs_c), errs_c)

        # (d) Clean OOP component classes with identically-named methods + thin wrappers
        clean_oop_code = (
            "class ParserComponent:\n"
            "    def __init__(self) -> None:\n"
            "        self.strip_ws = True\n\n"
            "    def _normalize(self, text: str) -> str:\n"
            "        return text.strip() if self.strip_ws else text\n\n"
            "    def validate(self, text: str) -> bool:\n"
            "        return bool(self._normalize(text))\n\n"
            "class EvaluatorComponent:\n"
            "    def validate(self, value: int) -> bool:\n"
            "        return value >= 0\n\n"
            "def parse(text: str) -> bool:\n"
            "    return ParserComponent().validate(text)\n\n"
            "def evaluate(value: int) -> bool:\n"
            "    return EvaluatorComponent().validate(value)\n"
        )
        ok_d, errs_d = run_oop_safety_gate(clean_oop_code)
        self.assertTrue(ok_d, errs_d)

        method_spec = SimpleNamespace(
            name="validate",
            kind="method",
            owner_class="ParserComponent",
            level=2,
            signature="def validate(self, text: str) -> bool:",
            inputs=[{"name": "text", "type": "str"}],
        )
        ok_struct, errs_struct = run_structural_contract_gate(clean_oop_code, [method_spec])
        self.assertTrue(ok_struct, errs_struct)

    def test_12_fast_zero_llm_exception_verification(self) -> None:
        from Research.proto_graph_model.m4_lab_toolset import M4LabToolset

        class _NoLLMAllowedBackend(_ConformanceFakeBackend):
            def generate(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
                raise AssertionError("must not call LLM for exception")

        exc_node = OntologyNodeSpec(
            node_id="n_fmt_err",
            name="CustomFormatError",
            kind="exception",
            addr="0.1",
            level=1,
            in_file=True,
            signature="class CustomFormatError(ValueError):",
            summary="Raised on malformed input.",
        )
        valid_exc_code = "class CustomFormatError(ValueError):\n    pass\n"
        invalid_exc_code = "class CustomFormatError:\n    pass\n"

        gv = GeneralLabVerifier(timeout_s=5.0)
        spy_be = _NoLLMAllowedBackend()

        t0 = time.monotonic()
        res_ok = gv.verify_node(exc_node, valid_exc_code, task_spec="DEFINE CustomFormatError", backend=spy_be)
        elapsed_gv = time.monotonic() - t0
        self.assertTrue(res_ok.passed, res_ok.report)
        self.assertEqual(res_ok.stage_reached, "exception_fast_gate")
        self.assertLess(elapsed_gv, 0.5)

        res_bad = gv.verify_node(exc_node, invalid_exc_code, task_spec="DEFINE CustomFormatError", backend=spy_be)
        self.assertFalse(res_bad.passed)
        self.assertEqual(res_bad.stage_reached, "exception_fast_gate")

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            m4_lab = M4LabToolset(circuit=bridge.circuit)
            pnv = PerNodeLabVerifier(enable_mechanical_leaf_solver=False, general_verifier=gv)

            t1 = time.monotonic()
            v_ok = pnv.verify_node(
                exc_node,
                valid_exc_code,
                "",
                None,
                m4_lab_toolset=m4_lab,
                bridge=bridge,
                task_spec="DEFINE CustomFormatError",
                backend=spy_be,
            )
            elapsed_pnv = time.monotonic() - t1
            self.assertTrue(v_ok.passed, v_ok.report)
            self.assertLess(elapsed_pnv, 0.5)

            v_bad = pnv.verify_node(
                exc_node,
                invalid_exc_code,
                "",
                None,
                m4_lab_toolset=m4_lab,
                bridge=bridge,
                task_spec="DEFINE CustomFormatError",
                backend=spy_be,
            )
            self.assertFalse(v_bad.passed)

    def test_13_helper_scoped_m4_avoids_unbuilt_parent_nameerror(self) -> None:
        from Research.proto_graph_model.m4_lab_toolset import M4LabToolset

        class _SpySynthesisBackend(_ConformanceFakeBackend):
            def __init__(self) -> None:
                super().__init__()
                self.generate_calls: List[Dict[str, Any]] = []

            def generate(
                self,
                system: str,
                latent_ids: List[str],
                prompt: str,
                max_tokens: int = 3200,
                ast_grammar_mode: bool = False,
                required_symbols: Any = None,
                temperature: float = 0.0,
                **kwargs: Any,
            ) -> Dict[str, Any]:
                self.generate_calls.append({"system": system, "prompt": prompt})
                if (
                    "HELPER NODE CONTRACT:" in prompt
                    or "FUNCTION INTERFACE & RELATED CONTRACTS:" in prompt
                ):
                    raise AssertionError("Helper node must not trigger LLM synthesis by default")
                return {
                    "text": (
                        "```python\n"
                        "IO_CASES = [\n"
                        '    {"fn": "public_entry", "args": ["  AbC  "], "kwargs": {}, "expected": "abc", "expected_exc": None},\n'
                        "]\n"
                        "def test_public_entry_smoke():\n"
                        "    assert public_entry('  XYZ ') == 'xyz'\n"
                        "```\n"
                    )
                }

        long_task_spec = (
            "DEFINE main_pipeline_fn: Top-level orchestrator calling internal helpers.\n"
            "DEFINE public_entry: Public entrypoint normalizing input text.\n"
            + ("Long requirement detail referencing main_pipeline_fn(raw_input).\n" * 90)
        )
        self.assertGreater(len(long_task_spec), 4500)

        gv = GeneralLabVerifier(timeout_s=10.0)
        spy = _SpySynthesisBackend()

        # (a) level=2 internal helper + kind="method" node pass Stage 1 structural+OOP gate with 0 LLM calls
        helper_node = OntologyNodeSpec(
            node_id="n_helper_norm",
            name="normalize_token",
            kind="helper",
            addr="0.1.1",
            level=2,
            in_file=True,
            super_node_id="n_main",
            signature="def normalize_token(raw: str) -> str:",
            inputs=[{"name": "raw", "type": "str"}],
            outputs=[{"name": "norm", "type": "str"}],
        )
        helper_code = "def normalize_token(raw: str) -> str:\n    return raw.strip().lower()\n"
        res_helper = gv.verify_node(
            helper_node,
            helper_code,
            task_spec=long_task_spec,
            backend=spy,
            forbidden_ancestors=["main_pipeline_fn"],
        )
        self.assertTrue(res_helper.passed, res_helper.report)
        self.assertEqual(res_helper.stage_reached, "helper_structural_oop_gate")
        self.assertEqual(len(spy.generate_calls), 0)

        method_node = SimpleNamespace(
            node_id="n_method_val",
            name="validate",
            kind="method",
            owner_class="TokenNormalizer",
            level=2,
            in_file=True,
            signature="def validate(self, token: str) -> bool:",
            inputs=[{"name": "token", "type": "str"}],
        )
        method_code = (
            "class TokenNormalizer:\n"
            "    def validate(self, token: str) -> bool:\n"
            "        return bool(token.strip())\n"
        )
        res_method = gv.verify_node(
            method_node,
            method_code,
            task_spec=long_task_spec,
            backend=spy,
            forbidden_ancestors=["main_pipeline_fn"],
        )
        self.assertTrue(res_method.passed, res_method.report)
        self.assertEqual(res_method.stage_reached, "helper_structural_oop_gate")
        self.assertEqual(len(spy.generate_calls), 0)

        # Helper-scoped M3C prompt omits full top-level SPECIFICATION and lists forbidden later-stage functions
        scoped_prompt = M3CTestAuthorPyramid._build_emit_prompt(
            long_task_spec,
            helper_node,
            [],
            forbidden_symbols=["main_pipeline_fn"],
        )
        self.assertNotIn("SPECIFICATION:", scoped_prompt)
        self.assertIn("later-stage functions", scoped_prompt)
        self.assertIn("main_pipeline_fn", scoped_prompt)
        self.assertLess(len(scoped_prompt), 2000)

        # (b) Helper calling unbuilt super_node main_pipeline_fn() fails anti-circularity gate with 0 LLM calls
        circular_helper_code = (
            "def normalize_token(raw: str) -> str:\n"
            "    return main_pipeline_fn(raw)\n"
        )
        res_circ = gv.verify_node(
            helper_node,
            circular_helper_code,
            task_spec=long_task_spec,
            backend=spy,
            forbidden_ancestors=["main_pipeline_fn"],
        )
        self.assertFalse(res_circ.passed)
        self.assertEqual(res_circ.stage_reached, "oop_safety_gate")
        self.assertTrue(any("main_pipeline_fn" in e for e in res_circ.structural_errors), res_circ.structural_errors)
        self.assertEqual(len(spy.generate_calls), 0)

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            m4_lab = M4LabToolset(circuit=bridge.circuit)
            pnv = PerNodeLabVerifier(enable_mechanical_leaf_solver=False, general_verifier=gv)
            helper_with_sup = SimpleNamespace(
                node_id="n_helper_sup",
                name="normalize_token",
                kind="helper",
                level=2,
                super_node="main_pipeline_fn",
                signature="def normalize_token(raw: str) -> str:",
                inputs=[{"name": "raw", "type": "str"}],
            )
            v_circ = pnv.verify_node(
                helper_with_sup,
                circular_helper_code,
                "",
                None,
                m4_lab_toolset=m4_lab,
                bridge=bridge,
                task_spec=long_task_spec,
                backend=spy,
            )
            self.assertFalse(v_circ.passed)
            self.assertEqual(len(spy.generate_calls), 0)

        # (c) level=1 public entrypoint authors tests via M3C (1 generate call), then M4 verifies with 0 LLM calls
        pub_node = OntologyNodeSpec(
            node_id="n_pub",
            name="public_entry",
            kind="function",
            addr="0.1",
            level=1,
            in_file=True,
            super_node_id="root",
            signature="def public_entry(raw: str) -> str:",
            inputs=[{"name": "raw", "type": "str"}],
            outputs=[{"name": "out", "type": "str"}],
        )
        pub_code = "def public_entry(raw: str) -> str:\n    return raw.strip().lower()\n"
        m3c_pub = M3CTestAuthorPyramid(max_retries=0, recurrent_steps=1)
        art_pub = m3c_pub.author_tests_for_node(
            long_task_spec,
            pub_node,
            backend=spy,
            forbidden_symbols=["main_pipeline_fn"],
        )
        self.assertEqual(len(spy.generate_calls), 1)
        res_pub = gv.verify_node(
            pub_node,
            pub_code,
            task_spec=long_task_spec,
            backend=spy,
            test_code_override=art_pub.test_code,
            test_source="m3c",
        )
        self.assertTrue(res_pub.passed, res_pub.report)
        self.assertEqual(res_pub.stage_reached, "behavioral_suite")
        self.assertEqual(len(spy.generate_calls), 1)
        self.assertEqual(res_pub.llm_calls, 0)
        self.assertGreaterEqual(res_pub.passed_tests, 2)

    def test_14_end_to_end_oop_encapsulation_assembly_safety_and_bounds(self) -> None:
        from Research.pyramid_graph_model.five_module_pyramid_mind import _assemble_bottom_up_code
        from Research.pyramid_graph_model.m3b_todo_depth_pyramid import M3BTodoDepthPyramid

        class _CountingZeroCheckBackend(_ConformanceFakeBackend):
            def __init__(self) -> None:
                super().__init__()
                self.encode_calls = 0
                self.mix_calls = 0
                self.generate_calls = 0

            def encode_batch(self, items: List[Dict[str, Any]]) -> List[str]:
                self.encode_calls += 1
                return super().encode_batch(items)

            def mix_batch(self, *args: Any, **kwargs: Any) -> Any:
                self.mix_calls += 1
                return super().mix_batch(*args, **kwargs)

            def generate(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
                self.generate_calls += 1
                return super().generate(*args, **kwargs)

        # (1) M3A _apply_oop_class_encapsulation isolates colliding helper names into component classes
        nodes: Dict[str, OntologyNodeSpec] = {
            "root": OntologyNodeSpec(
                node_id="root",
                name="pkg_root",
                kind="package",
                addr="0",
                level=0,
                in_file=False,
                super_node_id=None,
                sub_node_ids=["n_exc", "n_alpha", "n_beta"],
            ),
            "n_exc": OntologyNodeSpec(
                node_id="n_exc",
                name="FormatError",
                kind="exception",
                addr="0.1",
                level=1,
                in_file=True,
                super_node_id="root",
                signature="class FormatError(ValueError):",
                summary="Raised when an input item violates formatting rules.",
            ),
            "n_alpha": OntologyNodeSpec(
                node_id="n_alpha",
                name="parse_alpha",
                kind="function",
                addr="0.2",
                level=1,
                in_file=True,
                super_node_id="root",
                sub_node_ids=["n_a_split", "n_a_val"],
                signature="def parse_alpha(raw: str) -> list[str]:",
                inputs=[{"name": "raw", "type": "str"}],
                outputs=[{"name": "items", "type": "list[str]"}],
                dependencies=["n_a_split", "n_a_val"],
                summary="Splits and validates raw text into normalized pieces.",
            ),
            "n_a_split": OntologyNodeSpec(
                node_id="n_a_split",
                name="split_items",
                kind="function",
                addr="0.2.1",
                level=2,
                in_file=True,
                super_node_id="n_alpha",
                signature="def split_items(raw: str) -> list[str]:",
                inputs=[{"name": "raw", "type": "str"}],
                outputs=[{"name": "parts", "type": "list[str]"}],
                summary="Splits input string on whitespace boundaries cleanly.",
            ),
            "n_a_val": OntologyNodeSpec(
                node_id="n_a_val",
                name="validate_tokens",
                kind="function",
                addr="0.2.2",
                level=2,
                in_file=True,
                super_node_id="n_alpha",
                signature="def validate_tokens(parts: list[str]) -> list[str]:",
                inputs=[{"name": "parts", "type": "list[str]"}],
                outputs=[{"name": "clean", "type": "list[str]"}],
                summary="Validates and tags string parts produced by parse_alpha.",
            ),
            "n_beta": OntologyNodeSpec(
                node_id="n_beta",
                name="eval_beta",
                kind="function",
                addr="0.3",
                level=1,
                in_file=True,
                super_node_id="root",
                sub_node_ids=["n_b_val", "n_b_score"],
                signature="def eval_beta(nums: list[int]) -> int:",
                inputs=[{"name": "nums", "type": "list[int]"}],
                outputs=[{"name": "total", "type": "int"}],
                dependencies=["n_b_val", "n_b_score"],
                summary="Validates integer sequence and computes weighted score.",
            ),
            "n_b_val": OntologyNodeSpec(
                node_id="n_b_val",
                name="validate_tokens",
                kind="function",
                addr="0.3.1",
                level=2,
                in_file=True,
                super_node_id="n_beta",
                signature="def validate_tokens(nums: list[int]) -> list[int]:",
                inputs=[{"name": "nums", "type": "list[int]"}],
                outputs=[{"name": "valid_nums", "type": "list[int]"}],
                summary="Ensures all numeric items are non-negative integers.",
            ),
            "n_b_score": OntologyNodeSpec(
                node_id="n_b_score",
                name="score_items",
                kind="function",
                addr="0.3.2",
                level=2,
                in_file=True,
                super_node_id="n_beta",
                signature="def score_items(nums: list[int]) -> int:",
                inputs=[{"name": "nums", "type": "list[int]"}],
                outputs=[{"name": "total", "type": "int"}],
                summary="Computes doubled sum across validated numbers.",
            ),
        }

        be = _CountingZeroCheckBackend()
        m3a = M3ATwoPassOntologyPyramid(
            latent_backend=be,
            max_resplit_children=3,
            max_resplit_depth=1,
            max_total_resplit_nodes=6,
        )
        m3a._apply_oop_class_encapsulation(
            "root",
            nodes,
            required_symbols=("FormatError", "parse_alpha", "eval_beta"),
        )

        self.assertEqual(nodes["n_alpha"].metadata.get("oop_role"), "thin_wrapper")
        self.assertEqual(nodes["n_alpha"].metadata.get("oop_component_class"), "_ParseAlphaComponent")
        self.assertEqual(nodes["n_beta"].metadata.get("oop_role"), "thin_wrapper")
        self.assertEqual(nodes["n_beta"].metadata.get("oop_component_class"), "_EvalBetaComponent")

        for nid, expected_cls in (
            ("n_a_split", "_ParseAlphaComponent"),
            ("n_a_val", "_ParseAlphaComponent"),
            ("n_b_val", "_EvalBetaComponent"),
            ("n_b_score", "_EvalBetaComponent"),
        ):
            self.assertEqual(nodes[nid].kind, "method")
            self.assertEqual(nodes[nid].metadata.get("oop_owner_class"), expected_cls)
            self.assertIn("(self", nodes[nid].signature)
        self.assertEqual(nodes["n_a_val"].metadata.get("oop_method_name"), "validate_tokens")
        self.assertEqual(nodes["n_b_val"].metadata.get("oop_method_name"), "validate_tokens")

        # (2) Zero-LLM fast path on exception nodes in both M3B and M4
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            m3b = M3BTodoDepthPyramid()
            exc_res = m3b.synthesize_node(nodes["n_exc"], be, bridge)
            self.assertEqual(be.encode_calls, 0)
            self.assertEqual(be.mix_calls, 0)
            self.assertEqual(be.generate_calls, 0)
            self.assertIn("class FormatError(ValueError):", exc_res.code)

            gv = GeneralLabVerifier(timeout_s=10.0)
            exc_verdict = gv.verify_node(nodes["n_exc"], exc_res.code, task_spec="Define FormatError", backend=be)
            self.assertTrue(exc_verdict.passed, exc_verdict.report)
            self.assertEqual(exc_verdict.stage_reached, "exception_fast_gate")
            self.assertEqual(be.generate_calls, 0)

        # (3) _assemble_bottom_up_code renders indented class blocks + thin wrappers with zero shadowing
        code_by_id = {
            "n_exc": exc_res.code,
            "n_a_split": (
                "def split_items(self, raw: str) -> list[str]:\n"
                "    return [p for p in raw.strip().split() if p]\n"
            ),
            "n_a_val": (
                "def validate_tokens(self, parts: list[str]) -> list[str]:\n"
                "    if not parts:\n"
                "        raise FormatError('empty alpha')\n"
                "    return [f'ALPHA:{p.upper()}' for p in parts]\n"
            ),
            "n_alpha": (
                "def parse_alpha(raw: str) -> list[str]:\n"
                "    comp = _ParseAlphaComponent()\n"
                "    parts = comp.split_items(raw)\n"
                "    return comp.validate_tokens(parts)\n"
            ),
            "n_b_val": (
                "def validate_tokens(self, nums: list[int]) -> list[int]:\n"
                "    if any(n < 0 for n in nums):\n"
                "        raise FormatError('negative beta')\n"
                "    return list(nums)\n"
            ),
            "n_b_score": (
                "def score_items(self, nums: list[int]) -> int:\n"
                "    return sum(n * 2 for n in nums)\n"
            ),
            "n_beta": (
                "def eval_beta(nums: list[int]) -> int:\n"
                "    comp = _EvalBetaComponent()\n"
                "    checked = comp.validate_tokens(nums)\n"
                "    return comp.score_items(checked)\n"
            ),
        }
        wave_order = ["n_exc", "n_a_split", "n_a_val", "n_b_val", "n_b_score", "n_alpha", "n_beta"]
        assembled = _assemble_bottom_up_code(wave_order, code_by_id, nodes_by_id=nodes)

        self.assertIn("class _ParseAlphaComponent:", assembled)
        self.assertIn("class _EvalBetaComponent:", assembled)
        self.assertNotIn("\ndef validate_tokens(", assembled)

        # (4) M4 OOP AST safety gate passes assembled OOP module with 0 violations
        oop_ok, oop_errs = run_oop_safety_gate(assembled, check_duplicate_top_level=True)
        self.assertTrue(oop_ok, f"Expected 0 OOP violations, got: {oop_errs}\n{assembled}")
        self.assertEqual(oop_errs, [])

        # Execute assembled module and confirm both identical method names coexist with zero shadowing
        ns: Dict[str, Any] = {}
        exec(compile(assembled, "<assembled_oop_e2e>", "exec"), ns)
        self.assertEqual(ns["parse_alpha"]("hi world"), ["ALPHA:HI", "ALPHA:WORLD"])
        self.assertEqual(ns["eval_beta"]([2, 5]), 14)
        with self.assertRaises(ns["FormatError"]):
            ns["parse_alpha"]("   ")
        with self.assertRaises(ns["FormatError"]):
            ns["eval_beta"]([-1])

        # (5) Bounded resplits enforce max_total_resplit_nodes=6 and max_resplit_depth=1 before LLM calls
        ont_stub = SimpleNamespace(nodes=dict(nodes), wave_order=list(wave_order))
        m3a._resplit_nodes_added = 6
        added_at_cap = m3a.expand_node_subpyramid_in_place(
            ont_stub,
            "n_a_split",
            spec_text="Split text",
        )
        self.assertEqual(added_at_cap, [])
        self.assertEqual(be.generate_calls, 0)

        m3a._resplit_nodes_added = 0
        ont_stub.nodes["n_a_split"].metadata["resplit_depth"] = 1
        added_at_depth = m3a.expand_node_subpyramid_in_place(
            ont_stub,
            "n_a_split",
            spec_text="Split text",
        )
        self.assertEqual(added_at_depth, [])
        self.assertEqual(be.generate_calls, 0)

    def test_15_oop_gate_catches_hallucinated_self_method_on_standalone_method_and_scopes_blame(self) -> None:
        # (a) Standalone method calling nonexistent self._resolve_identifier() is immediately rejected
        bad_standalone = (
            "def resolve_operands(self, tokens, record):\n"
            "    out = []\n"
            "    for kind, val in tokens:\n"
            "        if kind == 'IDENT':\n"
            "            out.append(('VAL', self._resolve_identifier(val, record)))\n"
            "        else:\n"
            "            out.append((kind, val))\n"
            "    return out\n"
        )
        ok_bad, errs_bad = run_oop_safety_gate(
            bad_standalone,
            allowed_self_methods=["validate_tokens", "resolve_operands"],
        )
        self.assertFalse(ok_bad)
        self.assertTrue(
            any("Unresolved self._resolve_identifier() call inside method `resolve_operands`" in e for e in errs_bad),
            errs_bad,
        )

        # (b) Standalone method calling planned co-node method via self.validate_tokens() passes
        good_standalone = (
            "def resolve_operands(self, tokens, record):\n"
            "    self.validate_tokens(tokens)\n"
            "    return [(k, record.get(v, v) if k == 'IDENT' else v) for k, v in tokens]\n"
        )
        ok_good, errs_good = run_oop_safety_gate(
            good_standalone,
            allowed_self_methods=["validate_tokens", "resolve_operands"],
        )
        self.assertTrue(ok_good, errs_good)

        # (c) Scoped target_method_name='apply_comparison' does not falsely blame apply_comparison
        #     for an unresolved self call inside another assembled method of the same class
        assembled_with_poisoned_conode = (
            "class _EvalComponent:\n"
            "    def resolve_operands(self, tokens, record):\n"
            "        return self._resolve_identifier(tokens, record)\n\n"
            "def apply_comparison(self, left, op, right):\n"
            "    if op == '==':\n"
            "        return left == right\n"
            "    return False\n"
        )
        ok_scoped, errs_scoped = run_oop_safety_gate(
            assembled_with_poisoned_conode,
            allowed_self_methods=["validate_tokens", "resolve_operands", "apply_comparison"],
            target_method_name="apply_comparison",
        )
        self.assertTrue(ok_scoped, errs_scoped)

        # Full-module check (target_method_name=None) still catches the unresolved call in resolve_operands
        ok_full, errs_full = run_oop_safety_gate(
            assembled_with_poisoned_conode,
            allowed_self_methods=["validate_tokens", "resolve_operands", "apply_comparison"],
            target_method_name=None,
        )
        self.assertFalse(ok_full)
        self.assertTrue(any("self._resolve_identifier()" in e for e in errs_full), errs_full)

    def test_16_general_lab_executes_unittest_testcase_and_bare_asserts(self) -> None:
        from Research.proto_graph_model.m4_lab_toolset import M4LabToolset

        class _FormatSelectingBackend(_ConformanceFakeBackend):
            def __init__(self, suite_text: str) -> None:
                super().__init__()
                self.suite_text = suite_text
                self.generate_calls: List[Dict[str, Any]] = []

            def generate(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
                self.generate_calls.append({"args": args, "kwargs": kwargs})
                return {"text": self.suite_text}

        pub_node = OntologyNodeSpec(
            node_id="n_norm_entry",
            name="normalize_entry",
            kind="function",
            addr="0.1",
            level=1,
            in_file=True,
            super_node_id="root",
            signature="def normalize_entry(raw: str) -> list[str]:",
            inputs=[{"name": "raw", "type": "str"}],
            outputs=[{"name": "parts", "type": "list[str]"}],
        )
        good_code = "def normalize_entry(raw: str) -> list[str]:\n    return [p for p in raw.strip().lower().split() if p]\n"
        broken_code = "def normalize_entry(raw: str) -> list[str]:\n    return [raw]\n"
        spec = "DEFINE normalize_entry: split lowercase non-empty whitespace tokens."

        # (a) unittest.TestCase subclass authored by M3C, executed with 0 LLM calls by M4
        tc_suite = (
            "```python\n"
            "import unittest\n\n"
            "class TestNormalizeEntry(unittest.TestCase):\n"
            "    def test_basic(self):\n"
            "        self.assertEqual(normalize_entry('  Hello   WORLD '), ['hello', 'world'])\n\n"
            "    def test_empty(self):\n"
            "        self.assertEqual(normalize_entry('   '), [])\n"
            "```\n"
        )
        gv_tc = GeneralLabVerifier(timeout_s=10.0)
        be_tc = _FormatSelectingBackend(tc_suite)
        m3c_tc = M3CTestAuthorPyramid(max_retries=0, recurrent_steps=1)
        art_tc = m3c_tc.author_tests_for_node(spec, pub_node, backend=be_tc)
        self.assertEqual(len(be_tc.generate_calls), 1)
        res_tc_bad = gv_tc.verify_node(
            pub_node, broken_code, task_spec=spec, backend=be_tc, test_code_override=art_tc.test_code, test_source="m3c"
        )
        self.assertFalse(res_tc_bad.passed)
        self.assertEqual(res_tc_bad.stage_reached, "behavioral_suite")
        self.assertEqual(res_tc_bad.total_tests, 2)
        self.assertEqual(res_tc_bad.passed_tests, 0)
        self.assertTrue(any("TestNormalizeEntry.test_basic" in f.test_name for f in res_tc_bad.failures))
        self.assertEqual(len(be_tc.generate_calls), 1)

        res_tc_good = gv_tc.verify_node(
            pub_node, good_code, task_spec=spec, backend=be_tc, test_code_override=art_tc.test_code, test_source="m3c"
        )
        self.assertTrue(res_tc_good.passed, res_tc_good.report)
        self.assertEqual(res_tc_good.stage_reached, "behavioral_suite")
        self.assertEqual(res_tc_good.passed_tests, 2)
        self.assertEqual(res_tc_good.total_tests, 2)
        self.assertEqual(len(be_tc.generate_calls), 1)

        # (b) Bare top-level assert statements authored by M3C, executed with 0 LLM calls by M4
        bare_assert_suite = (
            "```python\n"
            "assert normalize_entry('  Alpha BETA ') == ['alpha', 'beta']\n"
            "assert normalize_entry('') == []\n"
            "```\n"
        )
        gv_ba = GeneralLabVerifier(timeout_s=10.0)
        be_ba = _FormatSelectingBackend(bare_assert_suite)
        m3c_ba = M3CTestAuthorPyramid(max_retries=0, recurrent_steps=1)
        art_ba = m3c_ba.author_tests_for_node(spec, pub_node, backend=be_ba)
        self.assertEqual(len(be_ba.generate_calls), 1)
        res_ba_bad = gv_ba.verify_node(
            pub_node, broken_code, task_spec=spec, backend=be_ba, test_code_override=art_ba.test_code, test_source="m3c"
        )
        self.assertFalse(res_ba_bad.passed)
        self.assertEqual(res_ba_bad.stage_reached, "behavioral_suite")
        self.assertEqual(res_ba_bad.total_tests, 1)
        self.assertEqual(res_ba_bad.passed_tests, 0)
        self.assertTrue(any(f.test_name == "test_top_level_asserts" for f in res_ba_bad.failures))
        self.assertEqual(len(be_ba.generate_calls), 1)

        res_ba_good = gv_ba.verify_node(
            pub_node, good_code, task_spec=spec, backend=be_ba, test_code_override=art_ba.test_code, test_source="m3c"
        )
        self.assertTrue(res_ba_good.passed, res_ba_good.report)
        self.assertEqual(res_ba_good.stage_reached, "behavioral_suite")
        self.assertEqual(res_ba_good.passed_tests, 1)
        self.assertEqual(res_ba_good.total_tests, 1)
        self.assertEqual(len(be_ba.generate_calls), 1)

        # (c) M3C suite is forwarded into GeneralLabVerifier & PerNodeLabVerifier with 0 LLM calls inside M4
        chk = synthesize_spec_driven_leaf_check(
            pub_node, spec, test_code_override=art_tc.test_code, test_source="m3c"
        )
        self.assertIsNotNone(chk)
        assert chk is not None
        chk_ok, chk_rep = chk(good_code, good_code)
        self.assertTrue(chk_ok, chk_rep)
        self.assertIn("2/2 PASS", chk_rep)

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            m4_lab = M4LabToolset(circuit=bridge.circuit)
            be_fwd2 = _FormatSelectingBackend(bare_assert_suite)
            m3c_fwd2 = M3CTestAuthorPyramid(max_retries=0, recurrent_steps=1)
            pnv = PerNodeLabVerifier(enable_mechanical_leaf_solver=False, m3c_author=m3c_fwd2)
            m3a_dummy = M3ATwoPassOntologyPyramid(be_fwd2, rcg_circuit=bridge.circuit, rcg_bridge=bridge, recurrent_steps=1)
            m3b_dummy = M3BTodoDepthPyramid(code_generator_hook=lambda **kw: good_code)
            v_ok = pnv.verify_and_repair_node(
                pub_node,
                good_code,
                "",
                None,
                backend=be_fwd2,
                bridge=bridge,
                m3a_engine=m3a_dummy,
                m3b_engine=m3b_dummy,
                m4_lab_toolset=m4_lab,
                task_spec=spec,
            )
            self.assertTrue(v_ok.passed, v_ok.report)
            self.assertEqual(v_ok.m4_llm_calls, 0)
            self.assertEqual(len(be_fwd2.generate_calls), 1)
            self.assertIn("1/1 PASS", v_ok.report)

    def test_17_first_class_planplan_class_node_in_tree_and_rcg1(self) -> None:
        from Research.pyramid_graph_model.five_module_pyramid_mind import _assemble_bottom_up_code

        class _CountingZeroBackend(_ConformanceFakeBackend):
            def __init__(self) -> None:
                super().__init__()
                self.encode_calls = 0
                self.mix_calls = 0
                self.generate_calls = 0

            def encode_batch(self, items: List[Dict[str, Any]]) -> List[str]:
                self.encode_calls += 1
                return super().encode_batch(items)

            def mix_batch(self, *args: Any, **kwargs: Any) -> Any:
                self.mix_calls += 1
                return super().mix_batch(*args, **kwargs)

            def generate(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
                self.generate_calls += 1
                return super().generate(*args, **kwargs)

        nodes: Dict[str, OntologyNodeSpec] = {
            "root": OntologyNodeSpec(
                node_id="root",
                name="pkg_root",
                kind="package",
                addr="0",
                level=0,
                in_file=False,
                super_node_id=None,
                sub_node_ids=["n_exc", "n_alpha", "n_beta"],
            ),
            "n_exc": OntologyNodeSpec(
                node_id="n_exc",
                name="FormatError",
                kind="exception",
                addr="0_0",
                level=1,
                in_file=True,
                super_node_id="root",
                signature="class FormatError(ValueError):",
                summary="Raised when an input item violates formatting rules.",
            ),
            "n_alpha": OntologyNodeSpec(
                node_id="n_alpha",
                name="parse_alpha",
                kind="function",
                addr="0_1",
                level=1,
                in_file=False,
                super_node_id="root",
                sub_node_ids=["n_a_split", "n_a_val"],
                signature="def parse_alpha(raw: str) -> list[str]:",
                inputs=[{"name": "raw", "type": "str"}],
                outputs=[{"name": "items", "type": "list[str]"}],
                dependencies=["n_a_split", "n_a_val"],
                summary="Splits and validates raw text into normalized pieces.",
            ),
            "n_a_split": OntologyNodeSpec(
                node_id="n_a_split",
                name="split_items",
                kind="function",
                addr="0_1_0",
                level=2,
                in_file=True,
                super_node_id="n_alpha",
                signature="def split_items(raw: str) -> list[str]:",
                inputs=[{"name": "raw", "type": "str"}],
                outputs=[{"name": "parts", "type": "list[str]"}],
                summary="Splits input string on whitespace boundaries cleanly.",
            ),
            "n_a_val": OntologyNodeSpec(
                node_id="n_a_val",
                name="validate_tokens",
                kind="function",
                addr="0_1_1",
                level=2,
                in_file=True,
                super_node_id="n_alpha",
                signature="def validate_tokens(parts: list[str]) -> list[str]:",
                inputs=[{"name": "parts", "type": "list[str]"}],
                outputs=[{"name": "clean", "type": "list[str]"}],
                dependencies=["FormatError"],
                summary="Validates and tags string parts produced by parse_alpha.",
            ),
            "n_beta": OntologyNodeSpec(
                node_id="n_beta",
                name="eval_beta",
                kind="function",
                addr="0_2",
                level=1,
                in_file=False,
                super_node_id="root",
                sub_node_ids=["n_b_val", "n_b_score"],
                signature="def eval_beta(nums: list[int]) -> int:",
                inputs=[{"name": "nums", "type": "list[int]"}],
                outputs=[{"name": "total", "type": "int"}],
                dependencies=["n_b_val", "n_b_score"],
                summary="Validates integer sequence and computes weighted score.",
            ),
            "n_b_val": OntologyNodeSpec(
                node_id="n_b_val",
                name="validate_tokens",
                kind="function",
                addr="0_2_0",
                level=2,
                in_file=True,
                super_node_id="n_beta",
                signature="def validate_tokens(nums: list[int]) -> list[int]:",
                inputs=[{"name": "nums", "type": "list[int]"}],
                outputs=[{"name": "valid_nums", "type": "list[int]"}],
                dependencies=["FormatError"],
                summary="Ensures all numeric items are non-negative integers.",
            ),
            "n_b_score": OntologyNodeSpec(
                node_id="n_b_score",
                name="score_items",
                kind="function",
                addr="0_2_1",
                level=2,
                in_file=True,
                super_node_id="n_beta",
                signature="def score_items(nums: list[int]) -> int:",
                inputs=[{"name": "nums", "type": "list[int]"}],
                outputs=[{"name": "total", "type": "int"}],
                summary="Computes doubled sum across validated numbers.",
            ),
        }

        be = _CountingZeroBackend()
        m3a = M3ATwoPassOntologyPyramid(latent_backend=be)
        encapsulated = m3a._apply_oop_class_encapsulation(
            "root",
            nodes,
            required_symbols=("FormatError", "parse_alpha", "eval_beta"),
        )

        # (a) Component class exists as real first-class OntologyNodeSpec
        self.assertIn("n_alpha__component_class", nodes)
        self.assertIn("n_beta__component_class", nodes)
        cls_alpha = nodes["n_alpha__component_class"]
        cls_beta = nodes["n_beta__component_class"]
        self.assertEqual(cls_alpha.name, "_ParseAlphaComponent")
        self.assertEqual(cls_alpha.kind, "class")
        self.assertEqual(cls_alpha.metadata.get("oop_role"), "component_class")
        self.assertEqual(cls_alpha.super_node_id, "root")
        self.assertFalse(cls_alpha.in_file)
        self.assertIn(cls_alpha.node_id, nodes["root"].sub_node_ids)
        self.assertEqual(encapsulated["_ParseAlphaComponent"].get("class_node_id"), cls_alpha.node_id)
        self.assertIn("FormatError", cls_alpha.dependencies)

        self.assertEqual(cls_beta.name, "_EvalBetaComponent")
        self.assertEqual(cls_beta.kind, "class")
        self.assertEqual(cls_beta.metadata.get("oop_role"), "component_class")
        self.assertEqual(cls_beta.super_node_id, "root")
        self.assertFalse(cls_beta.in_file)
        self.assertIn(cls_beta.node_id, nodes["root"].sub_node_ids)
        self.assertEqual(encapsulated["_EvalBetaComponent"].get("class_node_id"), cls_beta.node_id)

        # (b) Method sub-nodes hang under cls_node.node_id and cls_node.sub_node_ids lists them
        self.assertEqual(cls_alpha.sub_node_ids, ["n_a_split", "n_a_val"])
        self.assertEqual(cls_beta.sub_node_ids, ["n_b_val", "n_b_score"])
        for mid, expected_cls_id in (
            ("n_a_split", cls_alpha.node_id),
            ("n_a_val", cls_alpha.node_id),
            ("n_b_val", cls_beta.node_id),
            ("n_b_score", cls_beta.node_id),
        ):
            self.assertEqual(nodes[mid].super_node_id, expected_cls_id)
            self.assertEqual(nodes[mid].kind, "method")
            self.assertTrue(nodes[mid].in_file)

        # (c) thin_wrapper top-level functions hang under root, depend on component class, and have 0 direct method sub_nodes
        for fn_id, expected_cls_name in (
            ("n_alpha", "_ParseAlphaComponent"),
            ("n_beta", "_EvalBetaComponent"),
        ):
            fn_node = nodes[fn_id]
            self.assertEqual(fn_node.super_node_id, "root")
            self.assertEqual(fn_node.sub_node_ids, [])
            self.assertTrue(fn_node.in_file)
            self.assertEqual(fn_node.metadata.get("oop_role"), "thin_wrapper")
            self.assertIn(expected_cls_name, fn_node.dependencies)

        # (d) Topological waves order methods -> component_class -> thin_wrapper; 0-LLM M3B & M4 gates; clean assembly
        waves = compute_bottom_up_waves(nodes)
        wave_order = [nid for w in waves for nid in w]
        pos = {nid: idx for idx, nid in enumerate(wave_order)}
        self.assertLess(pos["n_a_split"], pos[cls_alpha.node_id])
        self.assertLess(pos["n_a_val"], pos[cls_alpha.node_id])
        self.assertLess(pos[cls_alpha.node_id], pos["n_alpha"])
        self.assertLess(pos["n_b_val"], pos[cls_beta.node_id])
        self.assertLess(pos["n_b_score"], pos[cls_beta.node_id])
        self.assertLess(pos[cls_beta.node_id], pos["n_beta"])

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            m3b = M3BTodoDepthPyramid()
            gv = GeneralLabVerifier(timeout_s=10.0)

            exc_res = m3b.synthesize_node(nodes["n_exc"], be, bridge)
            cls_alpha_res = m3b.synthesize_node(cls_alpha, be, bridge)
            cls_beta_res = m3b.synthesize_node(cls_beta, be, bridge)
            self.assertEqual(be.encode_calls, 0)
            self.assertEqual(be.mix_calls, 0)
            self.assertEqual(be.generate_calls, 0)
            self.assertIn("class _ParseAlphaComponent:", cls_alpha_res.code)
            self.assertIn("class _EvalBetaComponent:", cls_beta_res.code)

            t0 = time.perf_counter()
            v_alpha = gv.verify_node(cls_alpha, cls_alpha_res.code, task_spec="Verify _ParseAlphaComponent", backend=be)
            v_beta = gv.verify_node(cls_beta, cls_beta_res.code, task_spec="Verify _EvalBetaComponent", backend=be)
            dt = time.perf_counter() - t0
            self.assertTrue(v_alpha.passed, v_alpha.report)
            self.assertTrue(v_beta.passed, v_beta.report)
            self.assertEqual(v_alpha.stage_reached, "component_class_fast_gate")
            self.assertEqual(v_beta.stage_reached, "component_class_fast_gate")
            self.assertEqual(be.generate_calls, 0)
            self.assertLess(dt, 0.5)

            code_by_id = {
                "n_exc": exc_res.code,
                "n_a_split": (
                    "def split_items(self, raw: str) -> list[str]:\n"
                    "    return [p for p in raw.strip().split() if p]\n"
                ),
                "n_a_val": (
                    "def validate_tokens(self, parts: list[str]) -> list[str]:\n"
                    "    if not parts:\n"
                    "        raise FormatError('empty alpha')\n"
                    "    return [f'ALPHA:{p.upper()}' for p in parts]\n"
                ),
                cls_alpha.node_id: cls_alpha_res.code,
                "n_alpha": (
                    "def parse_alpha(raw: str) -> list[str]:\n"
                    "    comp = _ParseAlphaComponent()\n"
                    "    parts = comp.split_items(raw)\n"
                    "    return comp.validate_tokens(parts)\n"
                ),
                "n_b_val": (
                    "def validate_tokens(self, nums: list[int]) -> list[int]:\n"
                    "    if any(n < 0 for n in nums):\n"
                    "        raise FormatError('negative beta')\n"
                    "    return list(nums)\n"
                ),
                "n_b_score": (
                    "def score_items(self, nums: list[int]) -> int:\n"
                    "    return sum(n * 2 for n in nums)\n"
                ),
                cls_beta.node_id: cls_beta_res.code,
                "n_beta": (
                    "def eval_beta(nums: list[int]) -> int:\n"
                    "    comp = _EvalBetaComponent()\n"
                    "    checked = comp.validate_tokens(nums)\n"
                    "    return comp.score_items(checked)\n"
                ),
            }
            assembled = _assemble_bottom_up_code(wave_order, code_by_id, nodes_by_id=nodes)
            self.assertEqual(assembled.count("class _ParseAlphaComponent:"), 1, assembled)
            self.assertEqual(assembled.count("class _EvalBetaComponent:"), 1, assembled)
            self.assertIn("    def split_items(self", assembled)
            self.assertIn("    def validate_tokens(self", assembled)
            self.assertIn("    def score_items(self", assembled)

            # Fast gate also verifies combined deps_code + candidate_code cleanly
            v_alpha_deps = gv.verify_node(
                cls_alpha,
                cls_alpha_res.code,
                deps_code=assembled,
                task_spec="Verify assembled _ParseAlphaComponent",
                backend=be,
            )
            self.assertTrue(v_alpha_deps.passed, v_alpha_deps.report)
            self.assertEqual(v_alpha_deps.stage_reached, "component_class_fast_gate")
            self.assertEqual(be.generate_calls, 0)

            oop_ok, oop_errs = run_oop_safety_gate(assembled, check_duplicate_top_level=True)
            self.assertTrue(oop_ok, f"Expected 0 OOP violations, got: {oop_errs}\n{assembled}")
            self.assertEqual(oop_errs, [])

            ns: Dict[str, Any] = {}
            exec(compile(assembled, "<assembled_first_class_oop>", "exec"), ns)
            self.assertEqual(ns["parse_alpha"]("hi world"), ["ALPHA:HI", "ALPHA:WORLD"])
            self.assertEqual(ns["eval_beta"]([2, 5]), 14)
            with self.assertRaises(ns["FormatError"]):
                ns["parse_alpha"]("   ")
            with self.assertRaises(ns["FormatError"]):
                ns["eval_beta"]([-1])

            # (e) Real PlanPlan folder/CORE on disk + strict plan.sh check & hygiene pass with 0 errors/warnings
            plan_dir = tpath / "PlanPlan"
            core_files, check_files = m3a._emit_planplan_tree(plan_dir, "root", nodes)
            self.assertTrue(core_files)
            self.assertTrue(check_files)

            alpha_cls_dir = plan_dir / f"node_{cls_alpha.addr}_parsealphacomponent"
            alpha_cls_core = alpha_cls_dir / f"CORE_{cls_alpha.addr}_parsealphacomponent.md"
            beta_cls_dir = plan_dir / f"node_{cls_beta.addr}_evalbetacomponent"
            beta_cls_core = beta_cls_dir / f"CORE_{cls_beta.addr}_evalbetacomponent.md"
            self.assertTrue(alpha_cls_core.is_file(), f"Missing {alpha_cls_core}")
            self.assertTrue(beta_cls_core.is_file(), f"Missing {beta_cls_core}")
            alpha_core_txt = alpha_cls_core.read_text(encoding="utf-8")
            self.assertIn("designation: code (class)", alpha_core_txt)
            self.assertIn("designation: code (method)", alpha_core_txt)

            plan_sh = Path.home() / "VMs" / "vm_manager" / "mailbox" / "agent_memory_framework" / "plan.sh"
            self.assertTrue(plan_sh.is_file(), f"Missing plan.sh at {plan_sh}")
            chk = subprocess.run(
                ["bash", str(plan_sh), "check", str(plan_dir), "--strict"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(chk.returncode, 0, f"plan.sh check --strict failed:\n{chk.stdout}\n{chk.stderr}")
            self.assertIn("0 error(s), 0 warning(s)", chk.stdout)

            hyg = subprocess.run(
                ["bash", str(plan_sh), "hygiene", str(plan_dir), "--strict"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(hyg.returncode, 0, f"plan.sh hygiene --strict failed:\n{hyg.stdout}\n{hyg.stderr}")
            self.assertIn("0 error(s), 0 warning(s)", hyg.stdout)

    def test_18_exact_symbol_and_resplit_method_name_enforcement(self) -> None:
        # (a) Structural gate rejects renamed method and reports found defined symbol(s)
        expected_method_node = OntologyNodeSpec(
            node_id="n_resplit_val",
            name="resolve_operands_validate_tokens",
            kind="method",
            addr="0.1.1",
            level=2,
            in_file=True,
            super_node_id="n_cls",
            signature="def resolve_operands_validate_tokens(self, parts: list[str]) -> list[str]:",
            inputs=[{"name": "parts", "type": "list[str]"}],
            outputs=[{"name": "clean", "type": "list[str]"}],
            metadata={
                "oop_role": "method",
                "oop_owner_class": "_ExprComponent",
                "oop_method_name": "resolve_operands_validate_tokens",
            },
        )
        renamed_code = (
            "class _ExprComponent:\n"
            "    def validate_tokens_2(self, parts: list[str]) -> list[str]:\n"
            "        return [p.strip() for p in parts]\n"
        )
        ok_renamed, errs_renamed = run_structural_contract_gate(renamed_code, [expected_method_node])
        self.assertFalse(ok_renamed)
        self.assertTrue(
            any(
                "Missing symbol `_ExprComponent.resolve_operands_validate_tokens`" in e
                and "found defined:" in e
                and "validate_tokens_2" in e
                and "must define exact planned symbol `resolve_operands_validate_tokens`" in e
                for e in errs_renamed
            ),
            errs_renamed,
        )

        # (b) Structural gate rejects method missing self/cls (unless @staticmethod)
        no_self_code = (
            "class _ExprComponent:\n"
            "    def resolve_operands_validate_tokens(parts: list[str]) -> list[str]:\n"
            "        return [p.strip() for p in parts]\n"
        )
        ok_noself, errs_noself = run_structural_contract_gate(no_self_code, [expected_method_node])
        self.assertFalse(ok_noself)
        self.assertTrue(
            any("Method `resolve_operands_validate_tokens` must accept `self` or `cls` as its first parameter" in e for e in errs_noself),
            errs_noself,
        )
        static_code = (
            "class _ExprComponent:\n"
            "    @staticmethod\n"
            "    def resolve_operands_validate_tokens(parts: list[str]) -> list[str]:\n"
            "        return [p.strip() for p in parts]\n"
        )
        ok_static, errs_static = run_structural_contract_gate(static_code, [expected_method_node])
        self.assertTrue(ok_static, errs_static)

        # (c) M3A resplit preserves disambiguated `resolve_operands_validate_tokens` instead of colliding into `validate_tokens_2`
        class _ResplitYamlBackend(_ConformanceFakeBackend):
            def generate(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
                return {
                    "text": (
                        "sub_nodes:\n"
                        "  - name: validate_tokens\n"
                        "    kind: function\n"
                        "    in_file: true\n"
                        "    summary: Validate operand tokens before resolving values.\n"
                        "    signature: \"def validate_tokens(tokens: list[str]) -> list[str]:\"\n"
                        "    inputs: [{name: tokens, type: \"list[str]\", description: Raw tokens}]\n"
                        "    outputs: [{name: clean, type: \"list[str]\", description: Validated tokens}]\n"
                        "    dependencies: []\n"
                        "    co_node_contracts: {}\n"
                    )
                }

        be = _ResplitYamlBackend()
        m3a = M3ATwoPassOntologyPyramid(latent_backend=be, max_resplit_children=2, max_resplit_depth=2)
        nodes: Dict[str, OntologyNodeSpec] = {
            "root": OntologyNodeSpec(
                node_id="root",
                name="expr_pkg",
                kind="package",
                addr="0",
                level=0,
                in_file=False,
                super_node_id=None,
                sub_node_ids=["n_cls"],
            ),
            "n_cls": OntologyNodeSpec(
                node_id="n_cls",
                name="_ExprComponent",
                kind="class",
                addr="0_0",
                level=1,
                in_file=False,
                super_node_id="root",
                sub_node_ids=["n_existing_val", "n_resolve"],
                signature="class _ExprComponent:",
                metadata={"oop_role": "component_class", "oop_component_class": "_ExprComponent"},
            ),
            "n_existing_val": OntologyNodeSpec(
                node_id="n_existing_val",
                name="validate_tokens",
                kind="method",
                addr="0_0_0",
                level=2,
                in_file=True,
                super_node_id="n_cls",
                signature="def validate_tokens(self, tokens: list[str]) -> list[str]:",
                metadata={
                    "oop_role": "method",
                    "oop_owner_class": "_ExprComponent",
                    "oop_method_name": "validate_tokens",
                },
            ),
            "n_resolve": OntologyNodeSpec(
                node_id="n_resolve",
                name="resolve_operands",
                kind="method",
                addr="0_0_1",
                level=2,
                in_file=True,
                super_node_id="n_cls",
                signature="def resolve_operands(self, tokens: list[str]) -> list[str]:",
                summary="Validate and resolve operand tokens cleanly.",
                metadata={
                    "oop_role": "method",
                    "oop_owner_class": "_ExprComponent",
                    "oop_method_name": "resolve_operands",
                },
            ),
        }
        ont_res = SimpleNamespace(
            root_id="root",
            nodes=nodes,
            stats=TwoPassExpansionStats(),
            conode_alignments={},
            waves_bottom_up=[],
            planplan_dir=None,
            core_files=[],
            check_files=[],
        )
        added_ids = m3a.expand_node_subpyramid_in_place(
            ont_res,
            "n_resolve",
            spec_text="Validate and resolve operand tokens cleanly.",
            required_symbols=("run_expr",),
        )
        self.assertEqual(len(added_ids), 1)
        new_sub = nodes[added_ids[0]]
        self.assertEqual(new_sub.name, "resolve_operands_validate_tokens")
        self.assertEqual(new_sub.metadata.get("oop_method_name"), "resolve_operands_validate_tokens")
        self.assertIn("def resolve_operands_validate_tokens(self,", new_sub.signature)

    def test_19_component_class_zero_repair_and_thin_wrapper_blame_scoping(self) -> None:
        from Research.proto_graph_model.m4_lab_toolset import M4LabToolset

        class _CountingZeroBackend(_ConformanceFakeBackend):
            def __init__(self) -> None:
                super().__init__()
                self.generate_calls = 0

            def generate(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
                self.generate_calls += 1
                return super().generate(*args, **kwargs)

        class _CountingM3ADiagStub:
            def __init__(self) -> None:
                self.diagnose_calls = 0

            def has_node(self, _node_id: str) -> bool:
                return True

            def diagnose_node_failure_pyramid(self, **kwargs: Any) -> Any:
                self.diagnose_calls += 1
                raise AssertionError("diagnose_node_failure_pyramid must not be called for component_class")

        cls_node = OntologyNodeSpec(
            node_id="n_comp_cls",
            name="_PipelineComponent",
            kind="class",
            addr="0_1",
            level=1,
            in_file=False,
            super_node_id="root",
            sub_node_ids=["n_step_ok", "n_step_bad"],
            signature="class _PipelineComponent:",
            metadata={"oop_role": "component_class", "oop_component_class": "_PipelineComponent"},
        )
        wrapper_node = OntologyNodeSpec(
            node_id="n_wrapper",
            name="run_pipeline",
            kind="function",
            addr="0_2",
            level=1,
            in_file=True,
            super_node_id="root",
            signature="def run_pipeline(items: list[int]) -> list[int]:",
            inputs=[{"name": "items", "type": "list[int]"}],
            outputs=[{"name": "out", "type": "list[int]"}],
            dependencies=["_PipelineComponent"],
            metadata={"oop_role": "thin_wrapper", "oop_component_class": "_PipelineComponent"},
        )

        broken_deps_code = (
            "class _PipelineComponent:\n"
            "    def ok_step(self, items: list[int]) -> list[int]:\n"
            "        return [x + 1 for x in items]\n\n"
            "    def broken_step(self, items: list[int]) -> list[int]:\n"
            "        return self.nonexistent_helper(items)\n"
        )
        cls_stub_code = "class _PipelineComponent:\n    pass\n"

        # (a) verify_and_repair_node on component_class fails in Round 0 with 0 repairs and 0 LLM/diagnose calls
        be = _CountingZeroBackend()
        m3a_diag = _CountingM3ADiagStub()
        m3b = M3BTodoDepthPyramid()
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            m4_lab = M4LabToolset(circuit=bridge.circuit)
            pnv = PerNodeLabVerifier(enable_mechanical_leaf_solver=False)
            outcome = pnv.verify_and_repair_node(
                cls_node,
                cls_stub_code,
                broken_deps_code,
                None,
                backend=be,
                bridge=bridge,
                m3a_engine=m3a_diag,  # type: ignore[arg-type]
                m3b_engine=m3b,
                m4_lab_toolset=m4_lab,
                max_repair_rounds=3,
                task_spec="Run pipeline over integers.",
            )
            self.assertFalse(outcome.passed)
            self.assertEqual(outcome.repair_rounds_used, 0)
            self.assertEqual(be.generate_calls, 0)
            self.assertEqual(m3a_diag.diagnose_calls, 0)
            self.assertIn("Unresolved self.nonexistent_helper() call inside class `_PipelineComponent` method `broken_step`", outcome.report)

        # (b) verify_node and build_node_check_fn on valid thin_wrapper do not blame thin_wrapper for broken deps class
        wrapper_iso = (
            "def run_pipeline(items: list[int]) -> list[int]:\n"
            "    comp = _PipelineComponent()\n"
            "    return comp.ok_step(items)\n"
        )
        wrapper_eval = f"{broken_deps_code}\n{wrapper_iso}"
        gv = GeneralLabVerifier(timeout_s=10.0)
        wrapper_suite = "IO_CASES = [{'fn': 'run_pipeline', 'args': [[1, 2]], 'kwargs': {}, 'expected': [2, 3]}]\n"
        chk = gv.build_node_check_fn(wrapper_node, test_code_override=wrapper_suite)
        chk_ok, chk_rep = chk(wrapper_eval, wrapper_iso)
        self.assertTrue(chk_ok, chk_rep)
        v_wrap = gv.verify_node(wrapper_node, wrapper_eval, test_code_override=wrapper_suite)
        self.assertTrue(v_wrap.passed, v_wrap.report)

        # While verify_module STILL catches the broken method inside _PipelineComponent
        v_mod = gv.verify_module([cls_node, wrapper_node], wrapper_eval, test_code_override=wrapper_suite)
        self.assertFalse(v_mod.passed)
        self.assertEqual(v_mod.stage_reached, "oop_safety_gate")
        self.assertIn("method `broken_step`", v_mod.report)

    def test_20_truncated_io_cases_and_unclosed_fence_salvage(self) -> None:
        # (a) _extract_fenced_python strips unclosed fences and trailing incomplete ticks
        unclosed_py = "Here is the suite:\n```python\nIO_CASES = [\n    {'fn': 'f', 'args': [1], 'kwargs': {}, 'expected': 2}\n]\n```"
        # First verify closed still works; now remove closing fence
        unclosed_py = "Here is the suite:\n```python\nIO_CASES = [\n    {'fn': 'f', 'args': [1], 'kwargs': {}, 'expected': 2}\n]\n``"
        extracted = _extract_fenced_python(unclosed_py)
        self.assertFalse(extracted.startswith("Here is"))
        self.assertFalse(extracted.startswith("```"))
        self.assertFalse(extracted.endswith("``"))
        self.assertIn("IO_CASES = [", extracted)

        # (b) _salvage_truncated_test_suite recovers complete leading IO_CASES from ~5KB truncated output
        filler_text = "x" * 1300
        truncated_io = (
            "IO_CASES = [\n"
            "    {'fn': 'double_pos', 'args': [3], 'kwargs': {}, 'expected': 6},\n"
            "    {'fn': 'double_pos', 'args': [0], 'kwargs': {}, 'expected': 0},\n"
            "    {'fn': 'double_pos', 'args': [-2], 'kwargs': {}, 'expected_exc': 'ValueError'},\n"
            f"    {{'fn': 'double_pos', 'args': [\"nested {{braces}} \\\"q\\\" and [list]\", {filler_text!r}], 'kwargs': {{}}, 'expected': 0}},\n"
            f"    {{'fn': 'double_pos', 'args': [\"more {filler_text}\", {filler_text!r}], 'kwargs': {{}}, 'expected': 0}},\n"
            f"    {{'fn': 'double_pos', 'args': [\"cut_mid_dict_{filler_text}"
        )
        self.assertGreater(len(truncated_io), 5000)
        salvaged_io = _salvage_truncated_test_suite(truncated_io)
        self.assertTrue(salvaged_io, "Expected salvaged IO_CASES")
        ns_io: Dict[str, Any] = {}
        exec(compile(salvaged_io, "<salvaged_io>", "exec"), ns_io)
        self.assertEqual(len(ns_io["IO_CASES"]), 5)
        self.assertEqual(ns_io["IO_CASES"][0]["expected"], 6)
        self.assertEqual(ns_io["IO_CASES"][2]["expected_exc"], "ValueError")

        # Also recovers complete leading def test_* when a trailing test is cut off
        truncated_defs = (
            "def test_first_ok():\n"
            "    assert double_pos(4) == 8\n\n"
            "def test_cut_off():\n"
            "    assert double_pos(5) == ("
        )
        salvaged_defs = _salvage_truncated_test_suite(truncated_defs)
        self.assertIn("def test_first_ok():", salvaged_defs)
        self.assertNotIn("def test_cut_off():", salvaged_defs)

        # (c) M3C authors and salvages truncated suite (1 generate call); M4 executes with 0 LLM calls
        class _TruncatedSuiteBackend(_ConformanceFakeBackend):
            def __init__(self, text: str) -> None:
                super().__init__()
                self.text = text
                self.generate_calls = 0

            def generate(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
                self.generate_calls += 1
                return {"text": self.text}

        fn_node = OntologyNodeSpec(
            node_id="n_dpos",
            name="double_pos",
            kind="function",
            addr="0_1",
            level=1,
            in_file=True,
            super_node_id="root",
            signature="def double_pos(n: int) -> int:",
            inputs=[{"name": "n", "type": "int"}],
            outputs=[{"name": "out", "type": "int"}],
        )
        raw_truncated_llm = (
            "```python\n"
            "IO_CASES = [\n"
            "    {'fn': 'double_pos', 'args': [3], 'kwargs': {}, 'expected': 6},\n"
            "    {'fn': 'double_pos', 'args': [-1], 'kwargs': {}, 'expected_exc': 'ValueError'},\n"
            "    {'fn': 'double_pos', 'args': ['unterminated_str\n"
        )
        be_trunc = _TruncatedSuiteBackend(raw_truncated_llm)
        m3c_trunc = M3CTestAuthorPyramid(max_retries=0, recurrent_steps=1)
        art_trunc = m3c_trunc.author_tests_for_node(
            "Double positive int; raise ValueError on negative.", fn_node, backend=be_trunc
        )
        self.assertIn("IO_CASES", art_trunc.test_code)
        self.assertEqual(be_trunc.generate_calls, 1)

        gv = GeneralLabVerifier(timeout_s=10.0)
        buggy_code = "def double_pos(n: int) -> int:\n    return n * 3\n"
        fixed_code = (
            "def double_pos(n: int) -> int:\n"
            "    if n < 0:\n"
            "        raise ValueError('negative')\n"
            "    return n * 2\n"
        )
        res_buggy = gv.verify_node(
            fn_node, buggy_code, backend=be_trunc, test_code_override=art_trunc.test_code, test_source="m3c"
        )
        self.assertFalse(res_buggy.passed)
        self.assertEqual(res_buggy.stage_reached, "behavioral_suite")

        res_fixed = gv.verify_node(
            fn_node, fixed_code, backend=be_trunc, test_code_override=art_trunc.test_code, test_source="m3c"
        )
        self.assertTrue(res_fixed.passed, res_fixed.report)
        self.assertEqual(res_fixed.stage_reached, "behavioral_suite")
        self.assertEqual(res_fixed.passed_tests, 2)
        self.assertEqual(be_trunc.generate_calls, 1)

    def test_21_io_cases_callable_exc_instance_dedup_and_json_safety(self) -> None:
        """Turn 6 Fix 1: callable `fn`, exception instance/class `expected_exc`, deduplication, and `default=str` JSON safety."""
        from general_lab_verifier import GeneralLabVerifier
        from m3a_two_pass_ontology_pyramid import OntologyNodeSpec

        class _StaticSuiteBackend(_ConformanceFakeBackend):
            def __init__(self, text: str) -> None:
                super().__init__()
                self.text = text

            def generate(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
                return {"text": self.text}

        fn_node = OntologyNodeSpec(
            node_id="n_dpos_t21",
            name="double_pos",
            kind="function",
            addr="0_1",
            level=1,
            in_file=True,
            super_node_id="root",
            signature="def double_pos(n: int) -> int:",
            inputs=[{"name": "n", "type": "int"}],
            outputs=[{"name": "out", "type": "int"}],
        )
        # Deliberately pass raw callable `double_pos`, exception INSTANCE `ValueError('bad')`,
        # exception CLASS `ValueError`, and duplicate entries (Turn 5 crash reproduction).
        raw_suite = (
            "```python\n"
            "IO_CASES = [\n"
            "    {'fn': double_pos, 'args': [4], 'kwargs': {}, 'expected': 8},\n"
            "    {'fn': 'double_pos', 'args': [4], 'kwargs': {}, 'expected': 8},\n"
            "    {'fn': double_pos, 'args': [-2], 'kwargs': {}, 'expected_exc': ValueError('negative')},\n"
            "    {'fn': 'double_pos', 'args': [-2], 'kwargs': {}, 'expected_exc': ValueError},\n"
            "    {'fn': double_pos, 'args': [-5], 'kwargs': {}, 'expected_exc': ValueError},\n"
            "]\n"
            "```\n"
        )
        from Research.pyramid_graph_model import m3c_test_author_pyramid as m3c_mod

        gv = GeneralLabVerifier(timeout_s=10.0)
        self.assertIn("string 'fn'", m3c_mod._EMIT_SYSTEM)
        self.assertIn("string 'expected_exc'", m3c_mod._EMIT_SYSTEM)

        be = _StaticSuiteBackend(raw_suite)
        m3c = M3CTestAuthorPyramid(max_retries=0, recurrent_steps=1)
        art = m3c.author_tests_for_node("Double positive int", fn_node, backend=be)
        fixed_code = (
            "def double_pos(n: int) -> int:\n"
            "    if n < 0:\n"
            "        raise ValueError('negative')\n"
            "    return n * 2\n"
        )
        res_ok = gv.verify_node(
            fn_node, fixed_code, backend=be, test_code_override=art.test_code, test_source="m3c"
        )
        self.assertTrue(res_ok.passed, res_ok.report)
        self.assertEqual(res_ok.stage_reached, "behavioral_suite")
        # 5 raw entries -> 2 duplicates collapsed -> 3 unique cases
        self.assertEqual(res_ok.total_tests, 3)
        self.assertEqual(res_ok.passed_tests, 3)

        # Buggy implementation that fails to raise ValueError must report ExpectedExceptionMissing cleanly (no JSON crash)
        buggy_code = "def double_pos(n: int) -> int:\n    return n * 2\n"
        res_bad = gv.verify_node(
            fn_node, buggy_code, backend=be, test_code_override=art.test_code, test_source="m3c"
        )
        self.assertFalse(res_bad.passed)
        self.assertEqual(res_bad.stage_reached, "behavioral_suite")
        self.assertEqual(res_bad.passed_tests, 1)
        self.assertEqual(res_bad.total_tests, 3)
        self.assertTrue(any(getattr(f, "error_type", None) == "ExpectedExceptionMissing" for f in res_bad.failures))

    def test_22_mix_batch_adaptive_chunk_halving_on_http_524(self) -> None:
        """Turn 6 Fix 2: Cloudflare-safe default chunk size (<= 3) + adaptive halving (8 -> 4 -> 2 -> 1) on HTTP 524."""
        import inspect
        import urllib.error
        import m3b_todo_depth_pyramid as m3b_mod
        import m3a_two_pass_ontology_pyramid as m3a_mod
        from lossless_trinity_pyramid import LosslessMultiBasisPyramid

        # Default max_chunk_ops must be <= 3 across all three chunked mix_batch helpers
        self.assertLessEqual(inspect.signature(m3b_mod._call_mix_batch).parameters["max_chunk_ops"].default, 3)
        self.assertLessEqual(inspect.signature(LosslessMultiBasisPyramid._chunked_mix_batch).parameters["max_chunk_ops"].default, 3)
        self.assertLessEqual(inspect.signature(m3a_mod._call_mix_batch).parameters["max_chunk_ops"].default, 3)

        class _Gateway524Backend:
            def __init__(self, fail_above: int = 1) -> None:
                self.fail_above = fail_above
                self.seen_sizes: List[int] = []

            def mix_batch(self, ops: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
                self.seen_sizes.append(len(ops))
                if len(ops) > self.fail_above:
                    raise urllib.error.HTTPError(
                        url="http://127.0.0.1:18771/mix_batch",
                        code=524,
                        msg="A Timeout Occurred",
                        hdrs=None,
                        fp=None,
                    )
                return [{"latent_id": f"h_{op['role']}", "text": ""} for op in ops]

        ops = [{"role": f"op_{i}", "inputs": ["a", "b"]} for i in range(8)]

        # 1) m3b._call_mix_batch with explicit max_chunk_ops=8 halves 8 -> 4 -> 2 -> 1 cleanly in order
        be_m3b = _Gateway524Backend(fail_above=1)
        res_m3b = m3b_mod._call_mix_batch(be_m3b, ops, max_chunk_ops=8)
        self.assertEqual([r["latent_id"] for r in res_m3b], [f"h_op_{i}" for i in range(8)])
        self.assertEqual(be_m3b.seen_sizes.count(8), 1)  # Never retried the failing 8-op chunk!
        self.assertIn(4, be_m3b.seen_sizes)
        self.assertIn(2, be_m3b.seen_sizes)
        self.assertEqual(be_m3b.seen_sizes.count(1), 8)

        # 2) LosslessMultiBasisPyramid._chunked_mix_batch halves 8 -> 4 -> 2 cleanly when fail_above=2
        be_trinity = _Gateway524Backend(fail_above=2)
        res_trinity = LosslessMultiBasisPyramid._chunked_mix_batch(be_trinity, ops, max_chunk_ops=8)
        self.assertEqual([r["latent_id"] for r in res_trinity], [f"h_op_{i}" for i in range(8)])
        self.assertEqual(be_trinity.seen_sizes.count(8), 1)
        self.assertEqual(be_trinity.seen_sizes.count(2), 4)

        # 3) m3a._call_mix_batch halves 4 -> 2 -> 1 and preserves strict Coconut Latent-ese text == '' check
        be_m3a = _Gateway524Backend(fail_above=1)
        res_m3a = m3a_mod._call_mix_batch(be_m3a, ops[:4], max_chunk_ops=4)
        self.assertEqual([r["latent_id"] for r in res_m3a], [f"h_op_{i}" for i in range(4)])
        self.assertEqual(be_m3a.seen_sizes.count(4), 1)

    def test_23_plain_english_prompt_purity_across_all_modules(self) -> None:
        """Pillar 1: outgoing prompt templates & rendered strings across all 7 modules use plain English only."""
        import rcg_epistemic_engine as rcg_ee
        from Research.pyramid_graph_model import m3c_test_author_pyramid as m3c_mod
        from Research.pyramid_graph_model.lossless_trinity_pyramid import (
            LosslessMultiBasisPyramid,
            format_templated_leaf_section,
            unified_down_instruction,
            unified_up_instruction,
        )
        from Research.pyramid_graph_model.m3b_todo_depth_pyramid import find_open_todo_slots
        from Research.pyramid_graph_model.rcg_input_certainty import (
            evaluate_multi_axis_input_certainty,
            format_certainty_annotated_statement,
        )

        banned_tokens = (
            "[ROLE:UP]",
            "48-layer KV",
            "Latent-ese",
            "FORBIDDEN_UNBUILT_ANCESTORS",
            "continuous latent reasoning module",
            "LATENT_CONTEXT:",
            "[CERTAINTY | DIRECT=",
        )
        captured_texts: List[Tuple[str, str]] = []

        def _check_clean(label: str, text: str) -> None:
            for tok in banned_tokens:
                self.assertNotIn(tok, text, f"Found banned prompt token {tok!r} in {label}:\n{text[:400]}")
            rcg_ee.assert_lexical_purity(text, context_label=label)

        class _PromptCaptureBackend(_ConformanceFakeBackend):
            def encode_batch(self, items: List[Dict[str, Any]], **kwargs: Any) -> List[Any]:
                for idx, it in enumerate(items):
                    captured_texts.append((f"encode_batch[{idx}]", str(it.get("text", ""))))
                return super().encode_batch(items)

            def mix_batch(self, ops: List[Dict[str, Any]], **kwargs: Any) -> List[Dict[str, Any]]:
                for idx, op in enumerate(ops):
                    captured_texts.append((f"mix_batch[{idx}]:{op.get('role', '')}", str(op.get("instruction", ""))))
                return super().mix_batch(ops)

            def generate(
                self,
                system: str,
                latent_ids: List[str],
                prompt: str,
                max_tokens: int = 3200,
                ast_grammar_mode: bool = False,
                required_symbols: Any = None,
                temperature: float = 0.0,
                **kwargs: Any,
            ) -> Dict[str, Any]:
                captured_texts.append(("generate.system", str(system or "")))
                captured_texts.append(("generate.prompt", str(prompt or "")))
                if "diagnosing a failing Python function" in system:
                    return {"text": "Root cause: returns x instead of x + 1.\nFix: return x + 1."}
                if "rewriting the Python function" in system:
                    return {"text": "```python\ndef add_one(x: int) -> int:\n    return x + 1\n```"}
                if "single function or method" in system:
                    if '"name": "add_one"' in prompt or "add_one" in prompt:
                        return {"text": "def add_one(x: int) -> int:\n    return x + 1\n"}
                    return {"text": "def double_add(x: int) -> int:\n    return 2 * add_one(x)\n"}
                if "IO_CASES" in system:
                    return {
                        "text": (
                            "```python\n"
                            "IO_CASES = [\n"
                            '    {"fn": "add_one", "args": [1], "kwargs": {}, "expected": 2, "expected_exc": None},\n'
                            '    {"fn": "add_one", "args": [4], "kwargs": {}, "expected": 5, "expected_exc": None},\n'
                            "]\n"
                            "```\n"
                        )
                    }
                if (
                    "failure diagnoser" in system
                    or "Phase-4 surgical" in system
                    or "diagnosing why a target Python function failed" in system
                ):
                    return {
                        "text": (
                            "```yaml\n"
                            "root_cause: wrong return\n"
                            "co_node_contract_alignment: ok\n"
                            "implicated_nodes: [add_one]\n"
                            "requires_structural_resplit: false\n"
                            "```"
                        )
                    }
                return super().generate(
                    system, latent_ids, prompt, max_tokens=max_tokens, ast_grammar_mode=ast_grammar_mode,
                    required_symbols=required_symbols, temperature=temperature, **kwargs,
                )

        # 1. latent_engine_lossless.py chat formatter & module prompt templates
        be = _PromptCaptureBackend()
        if hasattr(be, "_apply_chat_ids"):
            ids_chk = be._apply_chat_ids("Clean system prompt.", "Clean user prompt.")
            self.assertIsInstance(ids_chk, list)
        captured_texts.extend(
            [
                ("trinity.up_instruction", unified_up_instruction("m1", "stage")),
                ("trinity.down_instruction", unified_down_instruction("m1", "stage")),
                ("trinity.leaf_template", format_templated_leaf_section("def add_one(x: int) -> int:\n    return x + 1", 0, 1, "m1")),
                ("m3c.up_instruction", m3c_mod._UP_INSTRUCTION),
                ("m3c.down_instruction", m3c_mod._DOWN_INSTRUCTION),
                ("m3c.emit_system", m3c_mod._EMIT_SYSTEM),
                ("m3c.retry_dup", m3c_mod._RETRY_DUPLICATE_NOTE),
                ("m3c.retry_syn", m3c_mod._RETRY_SYNTAX_NOTE),
            ]
        )

        # 2. rcg_input_certainty.py rendered statement annotations
        for kind in ("spec_axiom", "lab_verified", "partial_sub_node", "hypothesis"):
            cert = evaluate_multi_axis_input_certainty(kind, source_node_id="n1", focal_node_id="n0", statement_text="Keep non-negative.")
            rendered = format_certainty_annotated_statement("Keep non-negative.", cert)
            captured_texts.append((f"rcg_input_certainty.{kind}", rendered))

        # 3. Full FiveModulePyramidMind (M1 -> M2 -> M3A -> M3B -> M3C -> M5) + M3B Focal-3D + M3A diagnosis
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            mind = FiveModulePyramidMind(backend=be, bridge=bridge)
            spec = (
                "DEFINE add_one: Increment x by 1: def add_one(x: int) -> int:\n"
                "DEFINE double_add: Return 2 * add_one(x): def double_add(x: int) -> int:\n"
            )
            res = mind.run(
                spec,
                root_name="mini_calc",
                required_symbols=["add_one", "double_add"],
                run_dir=tpath,
            )
            self.assertTrue(res.root_verified, res.general_lab_summary)
            mind.m3a.diagnose_node_failure_pyramid(
                failing_node_id=res.ontology_result.waves_bottom_up[0][0],
                failure_report="Expected 2 got 0",
                counterexample_trace="add_one(1) == 0",
                round_idx=1,
            )
            sample_node = next(iter(res.ontology_result.nodes.values()))
            mind.m3b.run_focal_line_3d_debug_pyramid(
                sample_node,
                "def add_one(x: int) -> int:\n    return x\n",
                ["Expected 2 for x=1"],
                be,
                bridge,
            )
            mind.m3c.author_tests_for_node(
                spec,
                sample_node,
                backend=be,
                bridge=bridge,
                section_latent_ids=["sec_0", "sec_1"],
                spec_sections=["Part 1: add_one", "Part 2: double_add"],
                force_regenerate=True,
            )
            self.assertEqual(find_open_todo_slots("def f():\n    return 1\n"), [])

        self.assertGreater(len(captured_texts), 20)
        for lbl, txt in captured_texts:
            _check_clean(lbl, txt)

    def test_24_universal_front_door_glossary_and_rcg_scanner(self) -> None:
        """Pillar 2: TwoRCGBridge.attach_core_front_door_context expands glossary, @rcg refs, & WarmHeaders across all modules."""
        import rcg_epistemic_engine as rcg_ee
        from Research.pyramid_graph_model.five_module_pyramid_mind import M5FinalDeliveryModule
        from Research.pyramid_graph_model.lossless_trinity_pyramid import (
            LosslessTrinity,
            M1InputAnalysisModule,
            M2OperationsCoordinatingModule,
        )
        from Research.pyramid_graph_model.two_rcg_bridge import PlanPlanNodeSpec

        class _FrontDoorSpyBackend(_ConformanceFakeBackend):
            def __init__(self) -> None:
                super().__init__()
                self.encode_texts: List[str] = []
                self.generate_prompts: List[Tuple[str, List[str]]] = []

            def encode_batch(self, items: List[Dict[str, Any]], **kwargs: Any) -> List[Any]:
                for it in items:
                    self.encode_texts.append(str(it.get("text", "")))
                return super().encode_batch(items)

            def generate(
                self,
                system: str,
                latent_ids: List[str],
                prompt: str,
                max_tokens: int = 3200,
                ast_grammar_mode: bool = False,
                required_symbols: Any = None,
                temperature: float = 0.0,
                **kwargs: Any,
            ) -> Dict[str, Any]:
                self.generate_prompts.append((str(prompt or ""), list(latent_ids or ())))
                if "IO_CASES" in system:
                    return {
                        "text": (
                            "```python\n"
                            "IO_CASES = [\n"
                            '    {"fn": "token_guard", "args": ["ok"], "kwargs": {}, "expected": "ok", "expected_exc": None},\n'
                            '    {"fn": "token_guard", "args": [""], "kwargs": {}, "expected_exc": "ValueError"},\n'
                            "]\n"
                            "```\n"
                        )
                    }
                if "single function or method" in system:
                    return {"text": "def token_guard(raw: str) -> str:\n    if not raw.strip():\n        raise ValueError('empty')\n    return raw.strip()\n"}
                return super().generate(
                    system, latent_ids, prompt, max_tokens=max_tokens, ast_grammar_mode=ast_grammar_mode,
                    required_symbols=required_symbols, temperature=temperature, **kwargs,
                )

        be = _FrontDoorSpyBackend()
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            bridge.register_glossary_term(
                "StrictTokenRule",
                "Reject empty or whitespace-only tokens with ValueError.",
                backend=be,
            )
            warm_spec = PlanPlanNodeSpec(
                node_id="token_guard",
                name="token_guard",
                level=1,
                designation="code (function)",
                definition="Enforce StrictTokenRule via @rcg/token_guard.",
                contract_signature="def token_guard(raw: str) -> str:",
                verified_rung0=True,
                certainty_u=0.95,
            )
            bridge.translate_node_to_rcg2(warm_spec, be)

            fd_calls: List[Dict[str, Any]] = []
            orig_attach = bridge.attach_core_front_door_context

            def _tracked_attach(prompt_text: str, backend: Any = None, top_k: int = 6, exclude_node_ids: Sequence[str] = ()) -> Dict[str, Any]:
                out = orig_attach(prompt_text, backend=backend, top_k=top_k, exclude_node_ids=exclude_node_ids)
                fd_calls.append({"prompt_preview": str(prompt_text)[:120], **out})
                return out

            bridge.attach_core_front_door_context = _tracked_attach  # type: ignore[method-assign]

            # Direct check on glossary, @rcg/... link, WarmHeader, and RCG 2 KV handles
            direct_fd = bridge.attach_core_front_door_context(
                "Enforce StrictTokenRule and @rcg/token_guard cleanly.", backend=be
            )
            self.assertIn("--- PRIOR NOTES & DEFINITIONS ---", direct_fd["prior_notes_block"])
            self.assertIn("StrictTokenRule", direct_fd["prior_notes_block"])
            self.assertIn("token_guard", direct_fd["matched_node_ids"])
            self.assertIn("@rcg/token_guard", direct_fd["matched_rcg_refs"])
            self.assertTrue(direct_fd["latent_ids"])
            rcg_ee.assert_lexical_purity(direct_fd["prior_notes_block"], context_label="fd_direct")

            # 1. LosslessTrinity (state / context / service)
            fd_calls.clear()
            trinity = LosslessTrinity("front_door_test", section_size=240, local_depth=0, recurrent_steps=1)
            trinity.step(
                "Implement @rcg/token_guard honoring StrictTokenRule.",
                be,
                state_text="State check for StrictTokenRule.",
                context_text="Context check for @rcg/token_guard.",
                bridge=bridge,
            )
            self.assertGreaterEqual(len(fd_calls), 3)
            self.assertTrue(any("--- PRIOR NOTES & DEFINITIONS ---" in t for t in be.encode_texts[-6:]))

            # 2. M1 Input Analysis
            fd_calls.clear()
            m1 = M1InputAnalysisModule(section_size=240, local_depth=1, recurrent_steps=1)
            m1_res = m1.analyze(
                "DEFINE token_guard: Enforce StrictTokenRule via @rcg/token_guard: def token_guard(raw: str) -> str:",
                be,
                bridge,
            )
            self.assertGreaterEqual(len(fd_calls), 3)

            # 3. M2 Operations Coordinator
            fd_calls.clear()
            m2 = M2OperationsCoordinatingModule(liaison_local_depth=0)
            m1_res_titled = {**m1_res, "overview": {**m1_res["overview"], "title": "StrictTokenRule @rcg/token_guard"}}
            m2.plan_and_dispatch(m1_res_titled, ["coder_liaison"], be, bridge=bridge)
            self.assertGreaterEqual(len(fd_calls), 1)

            # 4. M3A Two-Pass Ontology Pyramid
            fd_calls.clear()
            m3a = M3ATwoPassOntologyPyramid(be, rcg_circuit=bridge.circuit, rcg_bridge=bridge, recurrent_steps=1)
            ont = m3a.run(
                task_name="StrictTokenRule",
                spec_text="DEFINE token_guard: Enforce StrictTokenRule via @rcg/token_guard.",
                required_symbols=["token_guard"],
                m1_pyramid_input=m1_res["core_results"]["service"],
            )
            self.assertGreaterEqual(len(fd_calls), 1)

            # 5. M3B ToDo-Depth Pyramid
            fd_calls.clear()
            node_tg = OntologyNodeSpec(
                node_id="n_tg",
                name="token_guard",
                kind="function",
                addr="0_1",
                level=1,
                in_file=True,
                super_node_id=ont.root_id,
                summary="Enforce StrictTokenRule via @rcg/token_guard.",
                signature="def token_guard(raw: str) -> str:",
            )
            m3b = M3BTodoDepthPyramid(recurrent_steps=1)
            m3b.synthesize_node(node_tg, be, bridge)
            self.assertGreaterEqual(len(fd_calls), 1)
            self.assertTrue(any("--- PRIOR NOTES & DEFINITIONS ---" in p for p, _ in be.generate_prompts))

            # 6. M3C Test Author Pyramid
            fd_calls.clear()
            m3c = M3CTestAuthorPyramid(max_retries=0, recurrent_steps=1)
            art = m3c.author_tests_for_node(
                "Enforce StrictTokenRule via @rcg/token_guard.",
                node_tg,
                backend=be,
                bridge=bridge,
            )
            self.assertGreaterEqual(len(fd_calls), 1)
            self.assertIn("StrictTokenRule", art.front_door_glossary_hits)
            self.assertTrue(any(lid in art.latent_ids_used for lid in direct_fd["latent_ids"]))

            # 7. M5 Final Delivery
            fd_calls.clear()
            m5 = M5FinalDeliveryModule(section_size=240, recurrent_steps=1)
            good_tg = "def token_guard(raw: str) -> str:\n    if not raw.strip():\n        raise ValueError('empty')\n    return raw.strip()\n"
            m5.deliver(
                root_name="StrictTokenRule",
                assembled_code=good_tg,
                required_symbols=["token_guard"],
                root_verified=True,
                monolithic_debug_calls=0,
                backend=be,
                node_outcomes={
                    "n_tg": NodeVerificationOutcome(
                        node_id="n_tg", symbol_name="token_guard", passed=True, code=good_tg, repair_rounds_used=0
                    )
                },
                bridge=bridge,
            )
            self.assertGreaterEqual(len(fd_calls), 1)

    def test_25_zero_llm_m4_m3c_pyramid_and_conflict_flagging(self) -> None:
        """Pillar 3: M4 strictly 0-LLM, M3C Service Core Pyramid (0 reprojection), and non-crashing M3B-vs-M3C conflict flagging."""
        from Research.proto_graph_model.m4_lab_toolset import M4LabToolset
        from Research.pyramid_graph_model.general_lab_verifier import (
            GeneralLabVerifier,
            _deduplicate_io_cases_code,
            _io_cases_diversity_stats,
        )
        from Research.pyramid_graph_model.lossless_trinity_pyramid import LosslessTrinity
        from Research.pyramid_graph_model.m5_delivery_report import (
            M5DeliveryReportGenerator,
            STATUS_ESCALATED_SOLVED_VS_OPEN,
        )

        # (a) AST audit + trap backend proving 0 LLM/backend calls in M4 modules and absence of oracle audit
        for m4_fname in ("general_lab_verifier.py", "per_node_lab_verifier.py"):
            src = (_THIS_DIR / m4_fname).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=m4_fname)
            forbidden_calls = [
                f"{m4_fname}:{n.lineno}:{n.func.attr}"
                for n in ast.walk(tree)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr in ("generate", "encode_batch", "mix_batch")
            ]
            self.assertEqual(forbidden_calls, [], f"Forbidden backend calls in {m4_fname}: {forbidden_calls}")

        self.assertFalse(hasattr(GeneralLabVerifier, "synthesize_behavioral_tests"))
        self.assertFalse(hasattr(GeneralLabVerifier, "audit_contradictory_io_cases"))
        self.assertFalse(hasattr(GeneralLabVerifier, "_build_synthesis_prompt"))

        class _TrapM4Backend:
            def generate(self, *args: Any, **kwargs: Any) -> Any:
                raise AssertionError("M4 must never call backend.generate")

            def encode_batch(self, *args: Any, **kwargs: Any) -> Any:
                raise AssertionError("M4 must never call backend.encode_batch")

            def mix_batch(self, *args: Any, **kwargs: Any) -> Any:
                raise AssertionError("M4 must never call backend.mix_batch")

        trap_be = _TrapM4Backend()
        node_clamp = OntologyNodeSpec(
            node_id="n_clamp",
            name="clamp_pos",
            kind="function",
            addr="0_1",
            level=1,
            in_file=True,
            super_node_id="root",
            summary="Clamp negative integers to 0; return non-negative integers unchanged.",
            signature="def clamp_pos(x: int) -> int:",
            inputs=[{"name": "x", "type": "int"}],
            outputs=[{"name": "out", "type": "int"}],
        )
        clamp_ok = "def clamp_pos(x: int) -> int:\n    return x if x > 0 else 0\n"
        clamp_suite = (
            "IO_CASES = [\n"
            "    {'fn': 'clamp_pos', 'args': [-3], 'kwargs': {}, 'expected': 0},\n"
            "    {'fn': 'clamp_pos', 'args': [7], 'kwargs': {}, 'expected': 7},\n"
            "]\n"
        )
        gv = GeneralLabVerifier(timeout_s=10.0)
        gv_res = gv.verify_node(node_clamp, clamp_ok, task_spec="Clamp negatives.", backend=trap_be, test_code_override=clamp_suite, test_source="m3c")
        self.assertTrue(gv_res.passed)
        self.assertEqual(gv_res.llm_calls, 0)
        mod_res = gv.verify_module([node_clamp], clamp_ok, task_spec="Clamp negatives.", backend=trap_be, test_code_override=clamp_suite, test_source="m3c")
        self.assertTrue(mod_res.passed)
        self.assertEqual(mod_res.llm_calls, 0)

        with tempfile.TemporaryDirectory() as tmp_m4:
            br_m4 = TwoRCGBridge(archive_root=Path(tmp_m4) / "rcg1", vault_dir=Path(tmp_m4) / "vault")
            m4_lab = M4LabToolset(circuit=br_m4.circuit)
            pnv_trap = PerNodeLabVerifier(enable_mechanical_leaf_solver=False, m3c_author=None)
            pnv_res = pnv_trap.verify_node(
                node_clamp, clamp_ok, "", None, m4_lab_toolset=m4_lab, bridge=br_m4,
                backend=trap_be, test_code_override=clamp_suite, test_source="m3c",
            )
            self.assertTrue(pnv_res.passed)
            self.assertEqual(pnv_res.m4_llm_calls, 0)
            asm_res = pnv_trap.verify_assembled_module(
                [node_clamp], clamp_ok, backend=trap_be, bridge=br_m4, m4_lab_toolset=m4_lab,
                test_code_override=clamp_suite, test_source="m3c",
            )
            self.assertTrue(asm_res.passed)
            self.assertEqual(asm_res.m4_llm_calls, 0)

        # (b) M3C Test Author Pyramid: Trinity State/Context cores, 0 raw reprojection, single & multi-section UP->DOWN->emit, dedup retry
        dup_suite = (
            "IO_CASES = [\n"
            "    {'fn': 'clamp_pos', 'args': [5], 'kwargs': {}, 'expected': 5},\n"
            "    {'fn': clamp_pos, 'args': [5], 'kwargs': {}, 'expected': 999},\n"
            "    {'fn': 'clamp_pos', 'args': [-1], 'kwargs': {}, 'expected': 0},\n"
            "]\n"
        )
        self.assertEqual(_io_cases_diversity_stats(dup_suite), (3, 2, False))
        self.assertNotIn("999", _deduplicate_io_cases_code(dup_suite))

        class _M3CSpyBackend(_ConformanceFakeBackend):
            def __init__(self) -> None:
                super().__init__()
                self.mix_ops: List[Dict[str, Any]] = []
                self.gen_calls: List[Dict[str, Any]] = []
                self.dup_once = True

            def mix_batch(self, ops: List[Dict[str, Any]], **kwargs: Any) -> List[Dict[str, Any]]:
                self.mix_ops.extend(ops)
                return super().mix_batch(ops)

            def generate(
                self, system: str, latent_ids: List[str], prompt: str, **kwargs: Any
            ) -> Dict[str, Any]:
                self.gen_calls.append({"system": system, "latent_ids": list(latent_ids), "prompt": prompt})
                if self.dup_once and "SECTION FOCUS" not in prompt:
                    self.dup_once = False
                    return {
                        "text": (
                            "```python\nIO_CASES = [\n"
                            "    {'fn': 'clamp_pos', 'args': [3], 'kwargs': {}, 'expected': 3},\n"
                            "    {'fn': 'clamp_pos', 'args': [3], 'kwargs': {}, 'expected': 3},\n"
                            "    {'fn': 'clamp_pos', 'args': [3], 'kwargs': {}, 'expected': 3},\n"
                            "    {'fn': 'clamp_pos', 'args': [3], 'kwargs': {}, 'expected': 3},\n"
                            "]\n```\n"
                        )
                    }
                return {
                    "text": (
                        "```python\nIO_CASES = [\n"
                        "    {'fn': 'clamp_pos', 'args': [3], 'kwargs': {}, 'expected': 3},\n"
                        "    {'fn': 'clamp_pos', 'args': [-2], 'kwargs': {}, 'expected': 0},\n"
                        "    {'fn': 'clamp_pos', 'args': [0], 'kwargs': {}, 'expected': 0},\n"
                        "]\n```\n"
                    )
                }

        be_m3c = _M3CSpyBackend()
        m3c = M3CTestAuthorPyramid(max_retries=1, recurrent_steps=1)
        self.assertIsInstance(m3c.trinity, LosslessTrinity)
        live_hs = be_m3c.encode_batch(
            [{"text": "Sec 0", "role": "sec"}, {"text": "Sec 1", "role": "sec"}, {"text": "Sec 2", "role": "sec"}]
        )
        sec_ids = [h["latent_id"] if isinstance(h, dict) else h.latent_id for h in live_hs]

        # Single-section direct (with duplicate retry exercised)
        art_single = m3c.author_tests_for_node(
            "Clamp negative ints to 0.", node_clamp, backend=be_m3c,
            section_latent_ids=[sec_ids[0]], spec_sections=(), force_regenerate=True,
        )
        self.assertEqual(art_single.reprojected_raw_sections, 0)
        self.assertFalse(art_single.used_pyramid)
        self.assertEqual(art_single.upward_levels, 0)
        self.assertEqual(art_single.slice_count, 1)
        self.assertEqual(len(be_m3c.gen_calls), 2)

        # Multi-section UP -> DOWN -> slice emit
        be_m3c.mix_ops.clear()
        be_m3c.gen_calls.clear()
        art_pyr = m3c.author_tests_for_node(
            "Clamp negative ints to 0.", node_clamp, backend=be_m3c,
            section_latent_ids=sec_ids, spec_sections=["Sec 0", "Sec 1", "Sec 2"], force_regenerate=True,
        )
        self.assertEqual(art_pyr.reprojected_raw_sections, 0)
        self.assertTrue(art_pyr.used_pyramid)
        self.assertGreaterEqual(art_pyr.upward_levels, 1)
        self.assertEqual(art_pyr.slice_count, 3)
        self.assertEqual(art_pyr.source, "m3c_pyramid")
        self.assertTrue(any(op.get("role") == "up" for op in be_m3c.mix_ops))
        self.assertTrue(any(op.get("role") == "down" for op in be_m3c.mix_ops))
        self.assertEqual(len(be_m3c.gen_calls), 3)

        # (c) Persistent non-crashing M3B-vs-M3C value mismatch -> CONFLICT_FLAGGED_M3B_VS_M3C (never dropped!)
        class _ConflictMindBackend(_ConformanceFakeBackend):
            def generate(
                self, system: str, latent_ids: List[str], prompt: str, **kwargs: Any
            ) -> Dict[str, Any]:
                if (
                    "Pass-2 ontology cleanup" in system
                    or "reviewing the planned module architecture" in system
                ):
                    return {"text": "```yaml\nmerge_groups: []\nconode_contracts: []\n```"}
                if "level: 0" in prompt:
                    return {
                        "text": (
                            "```yaml\nname: clamp_pkg\nkind: package\nin_file: false\nsummary: Clamp pkg.\n"
                            "sub_nodes:\n  - name: clamp_pos\n    kind: function\n    in_file: true\n"
                            "    estimated_lines: 8\n    summary: Clamp negative ints to 0.\n"
                            "    signature: 'def clamp_pos(x: int) -> int:'\n    sub_nodes: []\n```"
                        )
                    }
                if "IO_CASES" in system:
                    return {
                        "text": (
                            "```python\nIO_CASES = [\n"
                            "    {'fn': 'clamp_pos', 'args': [-3], 'kwargs': {}, 'expected': 0},\n"
                            "    {'fn': 'clamp_pos', 'args': [7], 'kwargs': {}, 'expected': 7},\n"
                            "]\n```\n"
                        )
                    }
                if (
                    "Phase-4 surgical" in system
                    or "failure diagnoser" in system
                    or "diagnosing why a target Python function failed" in system
                ):
                    return {
                        "text": (
                            "```yaml\nroot_cause: M3B returned negative input directly\n"
                            "co_node_contract_alignment: ok\nimplicated_nodes: [clamp_pos]\n"
                            "requires_structural_resplit: false\n```"
                        )
                    }
                return {"text": ""}

        with tempfile.TemporaryDirectory() as tmp_c:
            run_dir_c = Path(tmp_c) / "conflict_run"
            br_c = TwoRCGBridge(archive_root=run_dir_c / "rcg1", vault_dir=run_dir_c / "vault")
            be_c = _ConflictMindBackend()
            # M3B always returns non-crashing wrong value `x` (-3 != 0)
            m3b_c = M3BTodoDepthPyramid(
                code_generator_hook=lambda stage, node, **kw: "def clamp_pos(x: int) -> int:\n    return x\n"
            )
            mind_c = FiveModulePyramidMind(
                backend=be_c,
                bridge=br_c,
                m3b=m3b_c,
                m3c=M3CTestAuthorPyramid(max_retries=0, recurrent_steps=1),
                verifier=PerNodeLabVerifier(enable_mechanical_leaf_solver=False),
            )
            res_c = mind_c.run(
                "DEFINE clamp_pos: Clamp negative ints to 0: def clamp_pos(x: int) -> int:",
                root_name="clamp_pkg",
                required_symbols=["clamp_pos"],
                run_dir=run_dir_c,
            )
            self.assertFalse(res_c.root_verified)
            self.assertEqual(res_c.m5_delivery_status, STATUS_ESCALATED_SOLVED_VS_OPEN)
            self.assertEqual(res_c.general_lab_summary.get("m4_llm_calls"), 0)
            self.assertGreaterEqual(len(res_c.conflict_reports), 1)
            self.assertGreaterEqual(len(res_c.general_lab_summary.get("conflict_reports", [])), 1)
            self.assertIsNotNone(res_c.m5_package)
            self.assertGreaterEqual(len(res_c.m5_package.telemetry.get("conflict_reports", [])), 1)
            c_rep = res_c.conflict_reports[0]
            self.assertEqual(c_rep["status"], "CONFLICT_FLAGGED_M3B_VS_M3C")
            self.assertEqual(c_rep["m3b_actual"], -3)
            self.assertEqual(c_rep["m3c_expected"], 0)
            # Node outcome preserved failed with conflict_reports (test NOT dropped!)
            clamp_out = next(iter(res_c.node_outcomes.values()))
            self.assertFalse(clamp_out.passed)
            self.assertTrue(clamp_out.is_non_crashing_value_mismatch)
            self.assertIn("CONFLICT_FLAGGED_M3B_VS_M3C", clamp_out.report)

            rep_json = json.loads((run_dir_c / "stage_05_m5_report.json").read_text(encoding="utf-8"))
            rep_md = (run_dir_c / "stage_05_m5_report.md").read_text(encoding="utf-8")
            self.assertEqual(rep_json["delivery_status"], STATUS_ESCALATED_SOLVED_VS_OPEN)
            self.assertGreaterEqual(len(rep_json["conflict_reports"]), 1)
            self.assertIn("## Flagged Builder vs. Test Author Conflicts", rep_md)
            self.assertIn("CONFLICT_FLAGGED_M3B_VS_M3C", rep_md)

            # Even if root_verified=True is passed directly to M5DeliveryReportGenerator, conflicts force escalation
            gen_rep = M5DeliveryReportGenerator().generate(
                root_name="clamp_pkg",
                root_verified=True,
                node_outcomes=res_c.node_outcomes,
                required_symbols=["clamp_pos"],
                assembled_code=res_c.assembled_code,
            )
            self.assertEqual(gen_rep.delivery_status, STATUS_ESCALATED_SOLVED_VS_OPEN)
            self.assertFalse(gen_rep.root_verified)

    def test_26_m3b_repair_report_3d_pyramid_up_down_whole_rewrite(self) -> None:
        """Pillar 4: Repair Report 3D Pyramid has zero magic caps, real UP+DOWN handles consumed, and coherent multi-line rewrite."""
        import inspect
        from Research.pyramid_graph_model.m3b_todo_depth_pyramid import _sanitize_focal_replace_line

        # (a) Signature defaults have zero magic caps
        sig_params = inspect.signature(M3BTodoDepthPyramid.run_focal_line_3d_debug_pyramid).parameters
        self.assertIsNone(sig_params["max_focal_lines"].default)
        self.assertIsNone(sig_params["max_evidence_items"].default)

        # (b) Keep line-sanitizer regression checks
        self.assertEqual(
            _sanitize_focal_replace_line("REPLACE_LINE:\n```python\n    x = 1\n```\nWITH:\n```python\n        x = 2\n```", "    x = 1"),
            "    x = 2",
        )
        self.assertIsNone(_sanitize_focal_replace_line("Here is prose only.", "    x = 1"))

        # (c) >6 lines and >3 evidence items -> full-code + explicit-line headers, O(log N) UP + DOWN handles consumed by generate, whole rewrite
        buggy_12_lines = "\n".join(
            [
                "def score_items(items: list[int], cutoff: int) -> tuple[int, int]:",
                "    low_sum = 0",
                "    high_sum = 0",
                "    low_count = 0",
                "    high_count = 0",
                "    for val in items:",
                "        if val < cutoff:",
                "            low_sum += val",
                "            low_count += 1",
                "        elif val > cutoff + 1:",
                "            high_sum += val",
                "            high_count += 1",
                "    return (low_sum, high_sum)",
            ]
        ) + "\n"
        ev_5 = [
            f"Check {i}: val == cutoff should go to low_sum and val == cutoff + 1 should go to high_sum."
            for i in range(5)
        ]

        class _Focal3DSpyBackend(_ConformanceFakeBackend):
            def __init__(self) -> None:
                super().__init__()
                self.encode_calls: List[List[Dict[str, Any]]] = []
                self.mix_ops: List[Dict[str, Any]] = []
                self.generate_calls: List[Dict[str, Any]] = []

            def encode_batch(self, items: List[Dict[str, Any]], **kwargs: Any) -> List[Any]:
                self.encode_calls.append(list(items))
                return super().encode_batch(items)

            def mix_batch(self, ops: List[Dict[str, Any]], **kwargs: Any) -> List[Any]:
                self.mix_ops.extend(ops)
                res = super().mix_batch(ops)
                # Ensure handle ids stay traceable by role name
                out: List[Any] = []
                for idx, (op, r) in enumerate(zip(ops, res)):
                    role = str(op.get("role") or f"op_{idx}")
                    lid = f"lat_{role}_{idx}"
                    sig64 = r.get("sig64", [0.0] * 64) if isinstance(r, dict) else getattr(r, "sig64", [0.0] * 64)
                    if not isinstance(r, dict) and hasattr(r, "latent_id"):
                        r.latent_id = lid
                        self.local_handles[lid] = r
                        out.append(r)
                    else:
                        d = {**(r if isinstance(r, dict) else {}), "latent_id": lid, "sig64": sig64, "text": ""}
                        self.local_handles[lid] = d
                        out.append(d)
                return out

            def generate(
                self, system: str, latent_ids: List[str], prompt: str, **kwargs: Any
            ) -> Dict[str, Any]:
                self.generate_calls.append({"system": system, "latent_ids": list(latent_ids), "prompt": prompt})
                if "diagnosing a failing Python function" in system:
                    return {
                        "text": (
                            "1. Root cause: line 7 uses strict `<` instead of `<=`, and line 10 uses `> cutoff + 1` instead of `else`.\n"
                            "2. Coordinated changes: change line 7 to `if val <= cutoff:` and line 10 to `else:`."
                        )
                    }
                if "rewriting the Python function" in system:
                    return {
                        "text": (
                            "```python\n"
                            "def score_items(items: list[int], cutoff: int) -> tuple[int, int]:\n"
                            "    low_sum = 0\n"
                            "    high_sum = 0\n"
                            "    low_count = 0\n"
                            "    high_count = 0\n"
                            "    for val in items:\n"
                            "        if val <= cutoff:\n"
                            "            low_sum += val\n"
                            "            low_count += 1\n"
                            "        else:\n"
                            "            high_sum += val\n"
                            "            high_count += 1\n"
                            "    return (low_sum, high_sum)\n"
                            "```"
                        )
                    }
                return super().generate(system, latent_ids, prompt, **kwargs)

        node = OntologyNodeSpec(
            node_id="n_score",
            name="score_items",
            kind="function",
            addr="0_1",
            level=1,
            in_file=True,
            super_node_id="root",
            signature="def score_items(items: list[int], cutoff: int) -> tuple[int, int]:",
        )
        be_f = _Focal3DSpyBackend()
        with tempfile.TemporaryDirectory() as tmp:
            bridge = TwoRCGBridge(archive_root=Path(tmp) / "rcg1", vault_dir=Path(tmp) / "vault")
            m3b = M3BTodoDepthPyramid(enable_atomic_normalizer=False)
            res = m3b.run_focal_line_3d_debug_pyramid(
                node,
                buggy_12_lines,
                ev_5,
                be_f,
                bridge,
                failure_report="Cutoff boundary failed on cutoff and cutoff + 1",
            )
            self.assertTrue(res.ast_valid)
            self.assertGreater(res.focal_clone_count, 6)
            self.assertGreater(res.grid_pair_count, 30)  # > 6 * 5 = 30 (zero 6x3 magic cap!)
            self.assertGreaterEqual(res.upward_levels, 1)
            self.assertTrue(res.downward_used)
            self.assertTrue(bool(res.repair_report.strip()))
            self.assertGreaterEqual(len(res.changed_line_numbers), 2)

            # Row headers contain full-function focus + explicit line number
            row_enc = [it for batch in be_f.encode_calls for it in batch if str(it.get("tag", "")).startswith("focal3d.L")]
            self.assertEqual(len(row_enc), res.focal_clone_count)
            self.assertTrue(all("Review the full function with special attention to line " in it["text"] for it in row_enc))

            # Upward + Downward mix_batch executed and downward handles consumed by BOTH generate calls
            up_ops = [op for op in be_f.mix_ops if str(op.get("role", "")).startswith("focal3d_up_lvl")]
            down_ops = [op for op in be_f.mix_ops if str(op.get("role", "")).startswith("focal3d_down_L")]
            self.assertGreaterEqual(len(up_ops), 1)
            self.assertGreaterEqual(len(down_ops), 1)
            self.assertEqual(len(be_f.generate_calls), 2)
            for gc in be_f.generate_calls:
                self.assertTrue(any("lat_focal3d_down_L" in lid for lid in gc["latent_ids"]), gc["latent_ids"])

            ns: Dict[str, Any] = {}
            exec(res.repaired_code, ns)
            self.assertEqual(ns["score_items"]([1, 5, 6, 10], 5), (6, 16))

    def test_27_m3c_node_scoped_sections_never_fanout_over_raw_m1_chunks(self) -> None:
        """M3C section scoping uses node/sub-node logical sections (1 handle on leaf/thin_wrapper, never 38 raw M1 chunks)."""
        import rcg_epistemic_engine as rcg_ee
        from Research.pyramid_graph_model.five_module_pyramid_mind import _resolve_node_m3c_sections

        m1_apex_id = "lat_m1_apex"
        raw_m1_chunk_ids = [f"lat_m1_chunk_{i}" for i in range(38)]
        nodes_by_id: Dict[str, Any] = {
            f"chunk_{i}": OntologyNodeSpec(
                node_id=f"chunk_{i}",
                name=f"chunk_{i}",
                kind="function",
                addr=f"0.{i + 10}",
                level=1,
                in_file=True,
                super_node_id="root",
                latent_id=raw_m1_chunk_ids[i],
            )
            for i in range(38)
        }

        leaf_node = OntologyNodeSpec(
            node_id="n_leaf",
            name="parse_token",
            kind="function",
            addr="0.1",
            level=1,
            in_file=True,
            super_node_id="root",
            latent_id="lat_leaf_parse_token",
            signature="def parse_token(raw: str) -> str:",
            summary="Parse one token cleanly.",
        )
        nodes_by_id["n_leaf"] = leaf_node

        thin_wrapper = OntologyNodeSpec(
            node_id="n_wrapper",
            name="normalize_entry",
            kind="function",
            addr="0.2",
            level=1,
            in_file=True,
            super_node_id="root",
            sub_node_ids=["n_comp_cls"],
            latent_id="lat_thin_wrapper",
            signature="def normalize_entry(raw: str) -> str:",
            metadata={"oop_role": "thin_wrapper"},
        )
        comp_cls = OntologyNodeSpec(
            node_id="n_comp_cls",
            name="NormalizerComponent",
            kind="class",
            addr="0.2.1",
            level=2,
            in_file=False,
            super_node_id="n_wrapper",
            latent_id="lat_comp_cls",
            metadata={"oop_role": "component_class"},
        )
        nodes_by_id["n_wrapper"] = thin_wrapper
        nodes_by_id["n_comp_cls"] = comp_cls

        sub1 = OntologyNodeSpec(
            node_id="n_sub1",
            name="split_parts",
            kind="helper",
            addr="0.3.1",
            level=2,
            in_file=True,
            super_node_id="n_comp",
            latent_id="lat_sub_1",
            summary="Split raw text into parts.",
        )
        sub2 = OntologyNodeSpec(
            node_id="n_sub2",
            name="join_parts",
            kind="helper",
            addr="0.3.2",
            level=2,
            in_file=True,
            super_node_id="n_comp",
            latent_id="lat_sub_2",
            summary="Join validated parts.",
        )
        sub_exc = OntologyNodeSpec(
            node_id="n_sub_exc",
            name="BadPartError",
            kind="exception",
            addr="0.3.3",
            level=2,
            in_file=True,
            super_node_id="n_comp",
            latent_id="lat_sub_exc",
            summary="Raised on bad part.",
        )
        composite_node = OntologyNodeSpec(
            node_id="n_comp",
            name="transform_parts",
            kind="function",
            addr="0.3",
            level=1,
            in_file=True,
            super_node_id="root",
            sub_node_ids=["n_sub1", "n_sub2", "n_sub_exc"],
            latent_id="lat_composite",
            signature="def transform_parts(raw: str) -> str:",
        )
        nodes_by_id.update({"n_sub1": sub1, "n_sub2": sub2, "n_sub_exc": sub_exc, "n_comp": composite_node})

        leaf_lids, leaf_secs = _resolve_node_m3c_sections(leaf_node, nodes_by_id, m1_apex_id=m1_apex_id)
        self.assertEqual(leaf_lids, ["lat_leaf_parse_token"])
        self.assertEqual(leaf_secs, [])

        wrap_lids, wrap_secs = _resolve_node_m3c_sections(thin_wrapper, nodes_by_id, m1_apex_id=m1_apex_id)
        self.assertEqual(wrap_lids, ["lat_thin_wrapper"])
        self.assertEqual(wrap_secs, [])

        comp_lids, comp_secs = _resolve_node_m3c_sections(composite_node, nodes_by_id, m1_apex_id=m1_apex_id)
        self.assertEqual(comp_lids, ["lat_sub_1", "lat_sub_2"])
        self.assertEqual(
            comp_secs,
            ["split_parts: Split raw text into parts.", "join_parts: Join validated parts."],
        )

        class _M3CSpyBackend(_ConformanceFakeBackend):
            def __init__(self) -> None:
                super().__init__()
                self.generate_calls: List[Dict[str, Any]] = []
                self.local_handles[m1_apex_id] = {"latent_id": m1_apex_id}
                self.local_handles["lat_leaf_parse_token"] = {"latent_id": "lat_leaf_parse_token"}
                for cid in raw_m1_chunk_ids:
                    self.local_handles[cid] = {"latent_id": cid}

            def generate(
                self,
                system: str,
                latent_ids: List[str],
                prompt: str,
                **kwargs: Any,
            ) -> Dict[str, Any]:
                self.generate_calls.append({"system": system, "latent_ids": list(latent_ids), "prompt": prompt})
                return {
                    "text": (
                        "```python\n"
                        "IO_CASES = [\n"
                        '    {"fn": "parse_token", "args": [" abc "], "kwargs": {}, "expected": "abc", "expected_exc": None},\n'
                        "]\n"
                        "def test_parse_token_smoke():\n"
                        "    assert parse_token(' xyz ') == 'xyz'\n"
                        "```"
                    )
                }

        spy_be = _M3CSpyBackend()
        m3c = M3CTestAuthorPyramid(max_retries=0, recurrent_steps=1)
        art = m3c.author_tests_for_node(
            "DEFINE parse_token: Strip surrounding whitespace from a token.",
            leaf_node,
            backend=spy_be,
            section_latent_ids=leaf_lids,
            spec_sections=leaf_secs,
            grounding_latent_ids=[m1_apex_id],
        )
        self.assertEqual(len(spy_be.generate_calls), 1)
        self.assertFalse(art.used_pyramid)
        self.assertEqual(art.slice_count, 1)
        gc = spy_be.generate_calls[0]
        self.assertIn("lat_leaf_parse_token", gc["latent_ids"])
        self.assertIn(m1_apex_id, gc["latent_ids"])
        self.assertIn("Write Python unit tests ONLY for parse_token (def parse_token(raw: str) -> str:)", gc["prompt"])
        self.assertIn("every test must target parse_token directly and never test a different function name.", gc["prompt"])
        rcg_ee.assert_lexical_purity(gc["prompt"], context_label="test_27_m3c_prompt")

        # author_tests_for_module also scopes uncached node to its own latent_id instead of 38 raw M1 chunks
        spy_be_mod = _M3CSpyBackend()
        m3c_mod = M3CTestAuthorPyramid(max_retries=0, recurrent_steps=1)
        mod_art = m3c_mod.author_tests_for_module(
            "DEFINE parse_token: Strip surrounding whitespace from a token.",
            [leaf_node],
            backend=spy_be_mod,
            section_latent_ids=raw_m1_chunk_ids,
            spec_sections=[f"raw chunk {i}" for i in range(38)],
            grounding_latent_ids=[m1_apex_id],
        )
        self.assertEqual(len(spy_be_mod.generate_calls), 1)
        self.assertEqual(mod_art.slice_count, 1)

    def test_28_m3a_disambiguates_child_colliding_with_required_symbol(self) -> None:
        """M3A disambiguates a deeper sub_node whose name collides with a required top-level symbol."""
        with tempfile.TemporaryDirectory() as tmp:
            bridge = TwoRCGBridge(archive_root=Path(tmp) / "rcg1", vault_dir=Path(tmp) / "vault")
            m3a = M3ATwoPassOntologyPyramid(
                rcg_circuit=bridge.circuit,
                rcg_bridge=bridge,
                latent_backend=_ConformanceFakeBackend(),
            )
            root_n = OntologyNodeSpec(
                node_id="mini_query_dsl",
                name="mini_query_dsl",
                kind="package",
                addr="0",
                level=0,
                in_file=False,
                super_node_id=None,
                sub_node_ids=["mini_query_dsl.tokenize_query"],
            )
            parent_n = OntologyNodeSpec(
                node_id="mini_query_dsl.tokenize_query",
                name="tokenize_query",
                kind="function",
                addr="0_1",
                level=1,
                in_file=False,
                super_node_id="mini_query_dsl",
                signature="def tokenize_query(query: str) -> list[str]:",
                dependencies=["tokenize_query"],
                sub_node_ids=["mini_query_dsl.tokenize_query.tokenize_identifiers"],
            )
            child_n = OntologyNodeSpec(
                node_id="mini_query_dsl.tokenize_query.tokenize_identifiers",
                name="tokenize_query",
                kind="helper",
                addr="0_1_0",
                level=2,
                in_file=True,
                super_node_id="mini_query_dsl.tokenize_query",
                signature="def tokenize_query(text: str, pos: int) -> tuple[str, int]:",
            )
            nodes = {
                root_n.node_id: root_n,
                parent_n.node_id: parent_n,
                child_n.node_id: child_n,
            }
            renames = m3a._disambiguate_colliding_helper_names(
                nodes,
                required_symbols=["tokenize_query"],
            )
            self.assertEqual(parent_n.name, "tokenize_query")
            self.assertIn("def tokenize_query(", parent_n.signature)
            self.assertEqual(child_n.name, "tokenize_identifiers")
            self.assertRegex(child_n.name, r"^[A-Za-z_][A-Za-z0-9_]*$")
            self.assertIn("def tokenize_identifiers(", child_n.signature)
            self.assertNotEqual(parent_n.name, child_n.name)
            self.assertEqual(renames, {"mini_query_dsl.tokenize_query.tokenize_identifiers": "tokenize_identifiers"})
            self.assertIn("tokenize_identifiers", parent_n.dependencies)
            self.assertNotIn("tokenize_query", parent_n.dependencies)


if __name__ == "__main__":
    unittest.main(verbosity=2)
