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
        if "Pass-2 ontology cleanup" in system:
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
                if "HELPER NODE CONTRACT:" in prompt:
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

    def test_23_io_cases_input_dedup_and_oracle_spec_audit_quarantine(self) -> None:
        """Turn 7 Fix 1: input-level IO_CASES dedup, degenerate retry, and non-crashing oracle spec audit."""
        from Research.pyramid_graph_model.general_lab_verifier import (
            GeneralLabVerifier,
            _deduplicate_io_cases_code,
            _drop_io_cases_indices,
            _io_cases_diversity_stats,
        )

        # (a) AST diversity stats, source dedup, and runner input-level dedup (even when expected differs!)
        dup_suite = (
            "IO_CASES = [\n"
            "    {'fn': 'clamp_pos', 'args': [5], 'kwargs': {}, 'expected': 5},\n"
            "    {'fn': clamp_pos, 'args': [5], 'kwargs': {}, 'expected': 999},\n"
            "    {'fn': 'clamp_pos', 'args': [5], 'kwargs': {}, 'expected': 5},\n"
            "    {'fn': 'clamp_pos', 'args': [-1], 'kwargs': {}, 'expected': 0},\n"
            "]\n"
        )
        raw_n, uniq_n, has_other = _io_cases_diversity_stats(dup_suite)
        self.assertEqual((raw_n, uniq_n, has_other), (4, 2, False))
        deduped = _deduplicate_io_cases_code(dup_suite)
        self.assertEqual(_io_cases_diversity_stats(deduped), (2, 2, False))
        self.assertNotIn("999", deduped)

        # Runner itself also deduplicates by (fn, args, kwargs) keeping first entry
        gv_runner = GeneralLabVerifier(timeout_s=10.0, enable_oracle_audit=False)
        node_clamp = OntologyNodeSpec(
            node_id="n_clamp",
            name="clamp_pos",
            kind="function",
            addr="0_1",
            level=1,
            in_file=True,
            super_node_id="root",
            signature="def clamp_pos(x: int) -> int:",
            inputs=[{"name": "x", "type": "int"}],
            outputs=[{"name": "out", "type": "int"}],
        )
        clamp_code = "def clamp_pos(x: int) -> int:\n    return x if x > 0 else 0\n"
        res_dedup_runner = gv_runner.execute_behavioral_suite(clamp_code, dup_suite, ["clamp_pos"])
        self.assertTrue(res_dedup_runner.passed, res_dedup_runner.report)
        self.assertEqual(res_dedup_runner.total_tests, 2)
        self.assertEqual(res_dedup_runner.passed_tests, 2)

        # _drop_io_cases_indices returns "" when all tests are dropped
        self.assertEqual(_drop_io_cases_indices(deduped, [0, 1]), "")

        # (b) High-duplication degenerate synthesis triggers 1 clean retry
        class _DegenerateThenDiverseBackend(_ConformanceFakeBackend):
            def __init__(self) -> None:
                super().__init__()
                self.prompts: List[str] = []

            def generate(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
                prompt = str(kwargs.get("prompt") if "prompt" in kwargs else args[2])
                self.prompts.append(prompt)
                if len(self.prompts) == 1:
                    return {
                        "text": (
                            "```python\n"
                            "IO_CASES = [\n"
                            "    {'fn': 'clamp_pos', 'args': [3], 'kwargs': {}, 'expected': 3},\n"
                            "    {'fn': 'clamp_pos', 'args': [3], 'kwargs': {}, 'expected': 3},\n"
                            "    {'fn': 'clamp_pos', 'args': [3], 'kwargs': {}, 'expected': 3},\n"
                            "    {'fn': 'clamp_pos', 'args': [3], 'kwargs': {}, 'expected': 3},\n"
                            "]\n"
                            "```\n"
                        )
                    }
                return {
                    "text": (
                        "```python\n"
                        "IO_CASES = [\n"
                        "    {'fn': 'clamp_pos', 'args': [3], 'kwargs': {}, 'expected': 3},\n"
                        "    {'fn': 'clamp_pos', 'args': [0], 'kwargs': {}, 'expected': 0},\n"
                        "    {'fn': 'clamp_pos', 'args': [-2], 'kwargs': {}, 'expected': 0},\n"
                        "    {'fn': 'clamp_pos', 'args': [10], 'kwargs': {}, 'expected': 10},\n"
                        "]\n"
                        "```\n"
                    )
                }

        be_retry = _DegenerateThenDiverseBackend()
        gv_retry = GeneralLabVerifier(timeout_s=10.0, max_synthesis_retries=1)
        syn_retry = gv_retry.synthesize_behavioral_tests("Clamp negative ints to 0.", node_clamp, backend=be_retry)
        self.assertEqual(len(be_retry.prompts), 2)
        self.assertIn("DISTINCT test inputs", be_retry.prompts[1])
        self.assertEqual(_io_cases_diversity_stats(syn_retry), (4, 4, False))

        # (c) Oracle spec audit quarantines contradictory IO_CASES index, keeps valid case,
        #     never bypasses real candidate bugs or TypeError crashes
        class _OracleAuditSpyBackend(_ConformanceFakeBackend):
            def __init__(self, audit_json: str, init_suite: str = "", regen_suite: str = "") -> None:
                super().__init__()
                self.audit_json = audit_json
                self.init_suite = init_suite
                self.regen_suite = regen_suite
                self.synth_calls = 0
                self.audit_calls = 0

            def generate(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
                system = str(kwargs.get("system") if "system" in kwargs else args[0])
                if "Oracle Auditor" in system:
                    self.audit_calls += 1
                    return {"text": self.audit_json}
                self.synth_calls += 1
                if self.synth_calls >= 2 and self.regen_suite:
                    return {"text": self.regen_suite}
                if self.init_suite:
                    return {"text": self.init_suite}
                return {
                    "text": (
                        "```python\n"
                        "IO_CASES = [\n"
                        "    {'fn': 'clamp_pos', 'args': [-3], 'kwargs': {}, 'expected': -3},\n"
                        "    {'fn': 'clamp_pos', 'args': [7], 'kwargs': {}, 'expected': 7},\n"
                        "]\n"
                        "```\n"
                    )
                }

        be_audit = _OracleAuditSpyBackend(
            audit_json='{"contradictory_indices": [0], "reasons": {"0": "spec clamps negatives to 0"}}'
        )
        gv_audit = GeneralLabVerifier(timeout_s=10.0)
        res_good = gv_audit.verify_node(
            node_clamp,
            clamp_code,
            task_spec="Clamp negative integers to 0; return non-negative integers unchanged.",
            backend=be_audit,
        )
        self.assertTrue(res_good.passed, res_good.report)
        self.assertEqual(res_good.total_tests, 1)
        self.assertEqual(res_good.passed_tests, 1)
        self.assertEqual(be_audit.audit_calls, 1)
        self.assertIn("quarantined 1 contradictory IO_CASES index(es): [0]", res_good.report)

        # Candidate failing the remaining valid non-contradictory test MUST NOT pass or re-audit
        buggy_clamp = "def clamp_pos(x: int) -> int:\n    return 0\n"
        res_bug = gv_audit.verify_node(
            node_clamp,
            buggy_clamp,
            task_spec="Clamp negative integers to 0; return non-negative integers unchanged.",
            backend=be_audit,
        )
        self.assertFalse(res_bug.passed)
        self.assertEqual(be_audit.audit_calls, 1)

        # Candidate crashing with TypeError MUST NOT trigger oracle audit
        be_crash = _OracleAuditSpyBackend(
            audit_json='{"contradictory_indices": [0, 1], "reasons": {}}'
        )
        gv_crash = GeneralLabVerifier(timeout_s=10.0)
        crash_code = "def clamp_pos(x: int) -> int:\n    return x + 'bad'\n"
        res_crash = gv_crash.verify_node(
            node_clamp,
            crash_code,
            task_spec="Clamp negative integers to 0.",
            backend=be_crash,
        )
        self.assertFalse(res_crash.passed)
        self.assertEqual(be_crash.audit_calls, 0)
        self.assertTrue(any(f.error_type == "TypeError" for f in res_crash.failures))

        # Total quarantine triggers 1 regeneration with audit_hint instead of passing with 0 tests
        be_regen = _OracleAuditSpyBackend(
            audit_json='{"contradictory_indices": [0, 1], "reasons": {"0": "wrong", "1": "wrong"}}',
            init_suite=(
                "```python\n"
                "IO_CASES = [\n"
                "    {'fn': 'clamp_pos', 'args': [-3], 'kwargs': {}, 'expected': -3},\n"
                "    {'fn': 'clamp_pos', 'args': [7], 'kwargs': {}, 'expected': 999},\n"
                "]\n"
                "```\n"
            ),
            regen_suite=(
                "```python\n"
                "IO_CASES = [\n"
                "    {'fn': 'clamp_pos', 'args': [-3], 'kwargs': {}, 'expected': 0},\n"
                "    {'fn': 'clamp_pos', 'args': [7], 'kwargs': {}, 'expected': 7},\n"
                "]\n"
                "```\n"
            ),
        )
        gv_regen = GeneralLabVerifier(timeout_s=10.0)
        res_regen = gv_regen.verify_node(
            node_clamp,
            clamp_code,
            task_spec="Clamp negative integers to 0; return non-negative integers unchanged.",
            backend=be_regen,
        )
        self.assertTrue(res_regen.passed, res_regen.report)
        self.assertEqual(res_regen.total_tests, 2)
        self.assertEqual(be_regen.audit_calls, 1)
        self.assertEqual(be_regen.synth_calls, 2)
        self.assertIn("regenerated suite after quarantining all 2 contradictory case(s)", res_regen.report)

    def test_24_focal3d_bounded_grid_and_replace_line_sanitizer(self) -> None:
        """Turn 7 Fix 2: bounded N x M Focal-3D grid (<= 6 x 3 = 18) and clean REPLACE_LINE sanitizer."""
        from Research.pyramid_graph_model.m3b_todo_depth_pyramid import _sanitize_focal_replace_line

        # (a) _sanitize_focal_replace_line handles Turn-6 real failure modes cleanly
        orig_indented = "    x = 1"
        case_fenced_with = "REPLACE_LINE:\n```python\n    x = 1\n```\nWITH:\n```python\n        x = 2\n```"
        self.assertEqual(_sanitize_focal_replace_line(case_fenced_with, orig_indented), "    x = 2")

        case_inline_with = "REPLACE_LINE: x = 1\nwith: x = 2"
        self.assertEqual(_sanitize_focal_replace_line(case_inline_with, orig_indented), "    x = 2")

        case_line_prefix = "Line 4: x = 2"
        self.assertEqual(_sanitize_focal_replace_line(case_line_prefix, orig_indented), "    x = 2")

        case_markdown_fence = "```python\n`x = 2`\n```"
        self.assertEqual(_sanitize_focal_replace_line(case_markdown_fence, "x = 1"), "x = 2")

        # Rejects raw prose and identical no-op lines without corrupting AST
        self.assertIsNone(
            _sanitize_focal_replace_line(
                "Here is the fixed line:\nYou should change the assignment to two.",
                orig_indented,
            )
        )
        self.assertIsNone(_sanitize_focal_replace_line("REPLACE_LINE: x = 1", orig_indented))

        # (b) 30-line function + 8 evidence items -> bounded grid (focal_clone_count <= 6, grid_pair_count <= 18)
        body_lines = ["def compute_total(items: list[int]) -> int:", "    acc = 0"]
        for idx in range(1, 27):
            if idx == 15:
                body_lines.append("    acc += 999  # buggy line 17")
            else:
                body_lines.append(f"    acc += items[{idx % 3}] if len(items) > {idx % 3} else {idx}")
        body_lines.append("    if acc < 0:")
        body_lines.append("        return 0")
        body_lines.append("    return acc")
        code_30 = "\n".join(body_lines) + "\n"
        self.assertGreaterEqual(len(code_30.splitlines()), 30)

        ev_8 = [f"ConcreteLabAssertionFailure: case_{i} expected different output on line 17" for i in range(8)]
        node = OntologyNodeSpec(
            node_id="n_total",
            name="compute_total",
            kind="function",
            addr="0_1",
            level=1,
            in_file=True,
            super_node_id="root",
            signature="def compute_total(items: list[int]) -> int:",
        )
        seen_hooks: List[int] = []

        def _hook(*, lineno: int, line_src: str, evidence_items: List[str], **kw: Any) -> str:
            seen_hooks.append(lineno)
            self.assertLessEqual(len(evidence_items), 3)
            if "999" in line_src:
                return "REPLACE_LINE:\n```python\n    acc += 999\n```\nWITH:\n```python\n    acc += 1\n```"
            if lineno == 2:
                return "This is pure unparseable prose that must not corrupt the AST."
            return "NO_OP"

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            backend = lel.MockLosslessLatentBackend()
            m3b = M3BTodoDepthPyramid(enable_atomic_normalizer=False)
            res = m3b.run_focal_line_3d_debug_pyramid(
                node,
                code_30,
                ev_8,
                backend,
                bridge,
                line_delta_hook=_hook,
                failure_report="AssertionError near line 17",
            )
            self.assertTrue(res.ast_valid)
            self.assertLessEqual(res.focal_clone_count, 6)
            self.assertLessEqual(res.grid_pair_count, 18)
            self.assertIn(17, seen_hooks)
            self.assertIn("    acc += 1\n", res.repaired_code)
            self.assertNotIn("pure unparseable prose", res.repaired_code)


if __name__ == "__main__":
    unittest.main(verbosity=2)
