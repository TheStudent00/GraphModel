"""Tests for Git-Backed RCG 1 Time Axis, Self-Referential Mind Subgraph & MindsEye Meta-Ledger."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
_RESEARCH_DIR = Path(os.path.dirname(str(_THIS_DIR)))
_REPO_ROOT = Path(os.path.dirname(str(_RESEARCH_DIR)))
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rcg_epistemic_engine as rcg_ee  # noqa: E402
from Research.pyramid_graph_model.five_module_pyramid_mind import FiveModulePyramidMind  # noqa: E402
from Research.pyramid_graph_model.m3b_todo_depth_pyramid import M3BTodoDepthPyramid  # noqa: E402
from Research.pyramid_graph_model.rcg_git_mindseye_telemetry import (  # noqa: E402
    MindsEyeMetaLedger,
    commit_stage_transition,
    ensure_git_repo,
    list_git_timeline,
    register_self_mind_nodes_in_rcg,
)
from Research.pyramid_graph_model.test_phase3_phase4_pyramid_mind import (  # noqa: E402
    _ScriptedPyramidBackend,
)
from Research.pyramid_graph_model.two_rcg_bridge import PlanPlanNodeSpec, TwoRCGBridge  # noqa: E402


class TestRCGGitMindsEyeTelemetry(unittest.TestCase):
    """Verify git timeline commits, `@rcg/self/mind/*` nodes, ETA attribution & upgrade ledger."""

    def test_01_git_timeline_and_planplan_lexical_purity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rcg_archive"
            sha0 = ensure_git_repo(root)
            self.assertEqual(len(sha0), 40)

            bridge = TwoRCGBridge(root, Path(tmp) / "vault")
            specs = [
                PlanPlanNodeSpec(
                    node_id="node::root",
                    name="calc_root",
                    designation="grouping",
                    level=0,
                    super_node_id=None,
                    sub_node_ids=["node::leaf"],
                    definition="Root super_node delegating to leaf sub_node.",
                    contract_signature="def calc_root(x: int) -> int:",
                    in_file=False,
                    certainty_u=0.95,
                ),
                PlanPlanNodeSpec(
                    node_id="node::leaf",
                    name="leaf_helper",
                    designation="code (function)",
                    level=1,
                    super_node_id="node::root",
                    sub_node_ids=[],
                    definition="Atomic leaf sub_node helper.",
                    contract_signature="def leaf_helper(x: int) -> int:",
                    in_file=True,
                    certainty_u=0.95,
                ),
            ]
            bridge.write_rcg1_planplan_tree(specs, plan_subdir="Planning")
            sha_m3a = commit_stage_transition(root, "m3a_done", {"waves": 1})
            self.assertEqual(len(sha_m3a), 40)

            timeline = list_git_timeline(root, limit=10)
            subjects = [row["subject"] for row in timeline]
            self.assertTrue(any("rcg-stage: rcg1_planplan_write" in s for s in subjects))
            self.assertTrue(any("rcg-stage: m3a_done" in s for s in subjects))

            git_log = subprocess.run(
                ["git", "log", "--oneline"],
                cwd=str(root),
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            rcg_ee.assert_lexical_purity(git_log, context_label="git_log")

    def test_02_self_mind_subgraph_deterministic_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bridge = TwoRCGBridge(Path(tmp) / "rcg", Path(tmp) / "vault")
            reg1 = register_self_mind_nodes_in_rcg(
                bridge,
                active_clones_or_variants={"clone_alpha": "v1.2"},
            )
            reg2 = register_self_mind_nodes_in_rcg(
                bridge,
                active_clones_or_variants={"clone_alpha": "v1.2"},
            )
            self.assertEqual(reg1["root_id"], "@rcg/self/mind")
            self.assertIn("@rcg/self/mind/m1_input_analysis", reg1["node_ids"])
            self.assertIn("@rcg/self/mind/rcg_input_certainty", reg1["node_ids"])
            self.assertIn("@rcg/self/mind/variant/clone_alpha", reg1["node_ids"])
            self.assertEqual(reg1["component_versions"], reg2["component_versions"])
            self.assertIn("@rcg/self/mind/m4_per_node_verifier", bridge.circuit.headers)
            # Also verify emitted PlanPlanNodeSpecs serialize cleanly to RCG 1
            plan_dir = bridge.write_rcg1_planplan_tree(reg1["specs"], plan_subdir="SelfMind")
            self.assertTrue((plan_dir / "CORE_0.md").exists())

    def test_03_mindseye_eta_attribution_and_upgrade_verdicts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = MindsEyeMetaLedger(Path(tmp) / "rcg")
            proj = {"eta_build": 3.0, "eta_debug": 1.0, "buffer": 0.6}

            ev_on = ledger.evaluate_eta_and_efficiency(proj, actual_nodes_built=3, actual_repair_rounds=1)
            self.assertEqual(ev_on["classification"], "ON_TARGET")

            ev_mis = ledger.evaluate_eta_and_efficiency(proj, actual_nodes_built=6, actual_repair_rounds=1)
            self.assertEqual(ev_mis["classification"], "ETA_MISCALIBRATION")

            ev_ineff = ledger.evaluate_eta_and_efficiency(
                proj,
                actual_nodes_built=3,
                actual_repair_rounds=3,
                copy_inertia_strikes=2,
            )
            self.assertEqual(ev_ineff["classification"], "EXECUTION_INEFFICIENCY")

            r1 = ledger.record_run_and_compare_upgrades(
                run_id="r1",
                rcg_commit_sha="c1",
                component_versions={"m3b": "h1"},
                pass_rate=0.75,
                repair_efficiency=0.50,
                eta_eval=ev_ineff,
            )
            self.assertEqual(r1["upgrade_verdict"], "BASELINE_ESTABLISHED")

            r2 = ledger.record_run_and_compare_upgrades(
                run_id="r2",
                rcg_commit_sha="c2",
                component_versions={"m3b": "h2"},
                pass_rate=1.00,
                repair_efficiency=0.90,
                eta_eval=ev_on,
            )
            self.assertEqual(r2["upgrade_verdict"], "IMPROVED")
            self.assertIn("m3b", r2["changed_components"])

            r3 = ledger.record_run_and_compare_upgrades(
                run_id="r3",
                rcg_commit_sha="c3",
                component_versions={"m3b": "h3"},
                pass_rate=0.50,
                repair_efficiency=0.40,
                eta_eval=ev_ineff,
            )
            self.assertEqual(r3["upgrade_verdict"], "REGRESSED")

    def test_04_end_to_end_five_module_mind_mindseye_telemetry(self) -> None:
        forms = {
            "double_suite": (
                "name: double_suite\nkind: package\nin_file: false\nestimated_lines: 0\n"
                "summary: Double increment suite.\nsub_nodes:\n"
                "  - name: add_one\n    kind: function\n    in_file: true\n"
                "    estimated_lines: 6\n    summary: Return x + 1.\n"
                "    signature: 'def add_one(x: int) -> int:'\n"
                "    sub_nodes: []\n"
                "  - name: double_next\n    kind: function\n    in_file: false\n"
                "    estimated_lines: 6\n    summary: Return add_one(x) * 2.\n"
                "    signature: 'def double_next(x: int) -> int:'\n"
                "    dependencies: [add_one]\n    sub_nodes: []\n"
            ),
        }
        backend = _ScriptedPyramidBackend(boundary_forms=forms)

        def _gen_hook(stage: str, node: Any, **kw: Any) -> str:
            if stage == "depth_1_frame":
                if node.name == "add_one":
                    return 'def add_one(x: int) -> int:\n    """ToDo: return x + 1"""\n'
                return 'def double_next(x: int) -> int:\n    """ToDo: return add_one(x) * 2"""\n'
            if stage == "todo_slot":
                c = kw["slot"].contract
                if "x + 1" in c:
                    return "return x + 1"
                return "return add_one(x) * 2"
            return ""

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(tpath / "rcg", tpath / "vault")
            m3b = M3BTodoDepthPyramid(code_generator_hook=_gen_hook)
            mind = FiveModulePyramidMind(backend=backend, bridge=bridge, m3b=m3b)

            res = mind.run(
                "Build double_suite with add_one(x) returning x + 1 and double_next(x) returning add_one(x) * 2.",
                root_name="double_suite",
                required_symbols=["add_one", "double_next"],
                node_checks_map={
                    "add_one": lambda c: (exec(c, ns := {}) or ns["add_one"](4) == 5, "ok"),
                    "double_next": lambda c: (exec(c, ns := {}) or ns["double_next"](4) == 10, "ok"),
                },
                root_checks_fn=lambda c: (exec(c, ns := {}) or ns["double_next"](4) == 10, "root ok"),
                planplan_out_dir=tpath / "Planning",
            )
            self.assertTrue(res.root_verified)
            self.assertTrue(res.mindseye_telemetry)
            self.assertEqual(res.mindseye_telemetry["upgrade_verdict"], "BASELINE_ESTABLISHED")
            self.assertIn("eta_eval", res.mindseye_telemetry)
            self.assertIn("@rcg/self/mind/rcg_input_certainty", bridge.circuit.headers)
            timeline = list_git_timeline(bridge.archive_root, limit=15)
            subjects = [row["subject"] for row in timeline]
            self.assertTrue(any("m3a_done" in s for s in subjects))
            self.assertTrue(any("m5_done" in s for s in subjects))


if __name__ == "__main__":
    unittest.main()
