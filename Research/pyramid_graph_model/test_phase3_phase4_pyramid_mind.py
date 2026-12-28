"""Phase 3 + Phase 4 Verification Suite for Pyramid-Unified Five-Module Mind.

Tests:
  1. `M3BTodoDepthPyramid` Way UP (`anchor_3d` RCG `CallableProfile` + `NegativeConstraint`
     amplification vs distractor damping) & Way DOWN (`ToDo` depth unfolding via
     `splice_isolated_todo_slot` + `M4` mechanical solver leaf solve).
  2. `Focal-Line 3D Pyramid` breaking copy-inertia on a 22-line function with a coupled
     2-line bug while preserving 100% of `NO_OP` innocent lines byte-identical and rejecting
     `>80`-line monolithic inputs with `ValueError`.
  3. `PerNodeLabVerifier` across both an `in_file: true` leaf and an intermediate non-leaf
     `super_node` composer (enforcing direct `sub_node` delegation + isolated composer repair).
  4. End-to-end `FiveModulePyramidMind` (`M1 -> M2 -> M3A -> [M3B <-> M4] -> M5`), verifying
     `monolithic_debug_calls == 0`, root-gated `M5` delivery, `prose_leaked == False`, and
     `plan.sh check --strict` + `hygiene --strict` = 0 errors, 0 warnings.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
RESEARCH_DIR = Path(os.path.dirname(str(THIS_DIR)))
REPO_ROOT = Path(os.path.dirname(str(RESEARCH_DIR)))
DEPS_DIR = Path(
    os.environ.get(
        "GRAPHMODEL_DEPS_DIR",
        str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs"),
    )
)
for _p in (str(REPO_ROOT), str(RESEARCH_DIR), str(DEPS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import latent_engine_lossless as lel  # type: ignore[import-not-found]
from Research.proto_graph_model.m4_lab_toolset import M4LabToolset
from Research.pyramid_graph_model import (
    FiveModulePyramidMind,
    M3ATwoPassOntologyPyramid,
    M3BTodoDepthPyramid,
    M5FinalDeliveryModule,
    PerNodeLabVerifier,
    TwoRCGBridge,
)
from Research.pyramid_graph_model.m3a_two_pass_ontology_pyramid import (
    OntologyNodeSpec,
    validate_planplan_lexicon,
)
from Research.pyramid_graph_model.m3b_todo_depth_pyramid import find_open_todo_slots


class _ScriptedPyramidBackend(lel.MockLosslessLatentBackend):
    """48-layer mock backend supporting `LosslessMultiBasisPyramid`, `M3A`, and `M3B`."""

    def __init__(
        self,
        boundary_forms: Optional[Dict[str, str]] = None,
        pass2_yaml: str = "",
        diag_yaml: str = "",
    ) -> None:
        super().__init__()
        self.boundary_forms = dict(boundary_forms or {})
        self.pass2_yaml = pass2_yaml
        self.diag_yaml = diag_yaml
        self.generate_calls: List[Dict[str, Any]] = []

    def generate(
        self,
        system: str,
        latent_ids: List[str],
        prompt: str,
        max_tokens: int = 1024,
        latent_gains: Any = None,
        ast_grammar_mode: bool = False,
        required_symbols: Any = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del max_tokens, required_symbols, temperature, kwargs
        self.generate_calls.append(
            {
                "system": system,
                "latent_ids": list(latent_ids),
                "latent_gains": dict(latent_gains or {}),
                "ast_grammar_mode": ast_grammar_mode,
                "prompt": prompt,
            }
        )
        assert latent_ids, "Every generate call must condition on live latent handles"
        if "Phase-4 surgical node failure" in system:
            txt = self.diag_yaml or (
                "root_cause: Boundary threshold uses < instead of <= and coupled unpack order\n"
                "co_node_contract_alignment: Keep direct sub_node signatures intact\n"
                "implicated_nodes:\n  - target_node\n"
                "requires_structural_resplit: false\n"
            )
            return {"text": f"```yaml\n{txt}\n```"}
        if "Pass-2 ontology cleanup" in system:
            return {"text": f"```yaml\n{self.pass2_yaml}\n```"}
        node_name = "unknown"
        for ln in prompt.splitlines():
            if ln.startswith("node_name:"):
                node_name = ln.split(":", 1)[1].strip()
                break
        form = self.boundary_forms.get(
            node_name,
            f"name: {node_name}\nkind: function\nin_file: true\nestimated_lines: 24\nsummary: Leaf {node_name}\nsub_nodes: []\n",
        )
        return {"text": f"```yaml\n{form}\n```"}


class TestPhase3Phase4PyramidMind(unittest.TestCase):
    def test_1_m3b_upward_rcg_profile_relevance_and_downward_todo_splicing(self) -> None:
        backend = _ScriptedPyramidBackend()
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            m4_lab = M4LabToolset(circuit=bridge.circuit)

            # Seed relevant RCG CallableProfile + NegativeConstraint telemetry on circuit.
            bridge.circuit.register_node(
                node_id="pkg.classify_band",
                designation="node",
                text_for_sig="classify_band score threshold return int",
                certainty=0.65,
                metadata={
                    "callable_profiles": [
                        {
                            "symbol": "classify_band",
                            "domain": "int score",
                            "range": "str",
                            "constraint": "threshold <= 10 returns low",
                        }
                    ],
                    "negative_constraints": [
                        {
                            "id": "neg::classify_band::strict_lt",
                            "constraint": "classify_band must not use score < 10; use score <= 10",
                        }
                    ],
                },
            )
            node = OntologyNodeSpec(
                node_id="pkg.classify_band",
                addr="0.1",
                name="classify_band",
                kind="function",
                level=1,
                in_file=True,
                estimated_lines=22,
                summary="Classify integer score into low or high band using inclusive threshold 10.",
                signature="def classify_band(score: int) -> str:",
                co_node_ids=["pkg.format_band"],
                co_node_contracts={"pkg.format_band": {"shared_type": "str"}},
            )

            def _hook(stage: str, **kw: Any) -> str:
                if stage == "depth_1_frame":
                    return (
                        "def classify_band(score: int) -> str:\n"
                        "    if score <= 10:\n"
                        "        \"\"\"ToDo: return the low band label\"\"\"\n"
                        "    else:\n"
                        "        \"\"\"ToDo: return the high band label\"\"\"\n"
                    )
                if stage == "todo_slot":
                    slot = kw["slot"]
                    if "low band" in slot.contract:
                        return "return 'low'"
                    return "return 'high'"
                raise AssertionError(f"Unexpected stage {stage}")

            m3b = M3BTodoDepthPyramid(code_generator_hook=_hook, distractor_sim_threshold=0.12)
            res = m3b.synthesize_node(
                node,
                backend,
                bridge,
                one_hop_stubs=["def format_band(label: str) -> str: return label.upper()"],
                extra_context_sections=[
                    "zzzz_unrelated_audio_fft_windowing_helper_9991",
                    "qqqq_unrelated_matrix_svd_eigenvalue_cache_8882",
                ],
            )
            self.assertTrue(res.ast_valid)
            self.assertEqual(res.open_slots_remaining, 0)
            self.assertEqual(res.todo_rounds_used, 1)
            self.assertEqual(len(res.downward_slot_latent_ids), 2)
            self.assertTrue(any("CallableProfile" in s for s in res.amplified_sections))
            self.assertTrue(any("NegativeConstraint" in s for s in res.amplified_sections))
            self.assertTrue(any("unrelated_audio_fft" in s for s in res.damped_sections))
            self.assertGreaterEqual(len(res.damped_sections), 2)

            ns: Dict[str, Any] = {}
            exec(res.code, ns)
            self.assertEqual(ns["classify_band"](10), "low")
            self.assertEqual(ns["classify_band"](11), "high")

            # Also verify M4 mechanical solver leaf path when worked_examples (>=2) are provided.
            leaf_node = OntologyNodeSpec(
                node_id="pkg.double_plus_one",
                addr="0.2",
                name="double_plus_one",
                kind="function",
                level=1,
                in_file=True,
                estimated_lines=10,
                summary="Return 2 * x + 1 for integer x.",
                signature="def double_plus_one(x: int) -> int:",
            )

            def _leaf_hook(stage: str, **kw: Any) -> str:
                if stage == "depth_1_frame":
                    return (
                        "def double_plus_one(x: int) -> int:\n"
                        "    \"\"\"ToDo: compute 2 * x + 1\"\"\"\n"
                    )
                return "return (2 * x) + 1"

            m3b_mech = M3BTodoDepthPyramid(code_generator_hook=_leaf_hook)
            mech_res = m3b_mech.synthesize_node(
                leaf_node,
                backend,
                bridge,
                m4_lab_toolset=m4_lab,
                worked_examples=[
                    {"inputs": {"x": 0}, "output": 1},
                    {"inputs": {"x": 2}, "output": 5},
                    {"inputs": {"x": 5}, "output": 11},
                ],
            )
            self.assertTrue(mech_res.ast_valid)
            self.assertEqual(mech_res.open_slots_remaining, 0)
            self.assertTrue(mech_res.mechanical_solved_slots)
            ns2: Dict[str, Any] = {}
            exec(mech_res.code, ns2)
            self.assertEqual(ns2["double_plus_one"](7), 15)

    def test_2_focal_line_3d_pyramid_breaks_copy_inertia_preserving_innocent_lines(self) -> None:
        backend = _ScriptedPyramidBackend()
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            m3a = M3ATwoPassOntologyPyramid(backend, rcg_circuit=bridge.circuit, rcg_bridge=bridge)
            m4_lab = M4LabToolset(circuit=bridge.circuit)
            verifier = PerNodeLabVerifier()

            # 22-line function with a subtle 2-line coupled bug (lines 11 and 15).
            buggy_22_lines = "\n".join(
                [
                    "def partition_pairs(pairs: list, cutoff: int) -> tuple:",
                    "    \"\"\"Split (label, value) pairs at inclusive cutoff and return sorted sums.\"\"\"",
                    "    low_sum = 0",
                    "    high_sum = 0",
                    "    low_tags = []",
                    "    high_tags = []",
                    "    for item in pairs:",
                    "        if not isinstance(item, tuple):",
                    "            raise TypeError('Expected tuple pair')",
                    "        tag = item[0]",
                    "        val = item[1]",
                    "        if val < cutoff:",  # BUG 1 (line 12): strict < misses exact cutoff boundary
                    "            low_sum += val",
                    "            low_tags.append(tag)",
                    "        elif val > cutoff + 1:",  # BUG 2 (line 15): skips cutoff + 1
                    "            high_sum += val",
                    "            high_tags.append(tag)",
                    "    low_count = len(low_tags)",
                    "    high_count = len(high_tags)",
                    "    total = low_sum + high_sum",
                    "    return (low_sum, high_sum, low_count, high_count, total)",
                    "# end partition_pairs",
                ]
            )
            self.assertEqual(len(buggy_22_lines.splitlines()), 22)

            node = OntologyNodeSpec(
                node_id="pkg.partition_pairs",
                addr="0.1",
                name="partition_pairs",
                kind="function",
                level=1,
                in_file=True,
                estimated_lines=22,
                summary="Partition (tag, val) pairs at inclusive cutoff: val <= cutoff -> low, else high.",
                signature="def partition_pairs(pairs: list, cutoff: int) -> tuple:",
            )
            m3a._nodes[node.node_id] = node
            bridge.translate_node_to_rcg2(
                bridge._node_latent_ids and None or __import__(
                    "Research.pyramid_graph_model.two_rcg_bridge", fromlist=["PlanPlanNodeSpec"]
                ).PlanPlanNodeSpec(
                    node_id=node.node_id,
                    name=node.name,
                    level=1,
                    designation="code (module)",
                    in_file=True,
                    definition=node.summary,
                    contract_signature=node.signature,
                ),
                backend,
            )

            # Round-1 standard M3B hook suffers autoregressive copy-inertia (returns identical code).
            def _inertia_hook(stage: str, **kw: Any) -> str:
                return buggy_22_lines

            def _focal_hook(*, lineno: int, line_src: str, **kw: Any) -> str:
                if lineno == 12 and "val < cutoff" in line_src:
                    return "REPLACE_LINE: if val <= cutoff:"
                if lineno == 15 and "elif val > cutoff + 1:" in line_src:
                    return "REPLACE_LINE: else:"
                return "NO_OP"

            m3b = M3BTodoDepthPyramid(code_generator_hook=_inertia_hook, line_delta_hook=_focal_hook)

            # Verify >80-line monolithic guard raises ValueError in Focal-Line 3D Pyramid.
            monolith = "\n".join(f"x_{i} = {i}" for i in range(85))
            with self.assertRaises(ValueError):
                m3b.run_focal_line_3d_debug_pyramid(node, monolith, ["err"], backend, bridge)

            def _checks(code_str: str) -> Tuple[bool, str]:
                ns: Dict[str, Any] = {}
                exec(code_str, ns)
                got = ns["partition_pairs"]([("a", 5), ("b", 6)], 5)
                if got != (5, 6, 1, 1, 11):
                    return False, f"expected_io(partition_pairs): got={got} != (5, 6, 1, 1, 11)"
                return True, "ok"

            outcome = verifier.verify_and_repair_node(
                node,
                buggy_22_lines,
                "",
                _checks,
                backend=backend,
                bridge=bridge,
                m3a_engine=m3a,
                m3b_engine=m3b,
                m4_lab_toolset=m4_lab,
            )
            self.assertTrue(outcome.passed)
            self.assertGreaterEqual(outcome.copy_inertia_strikes, 1)
            self.assertEqual(outcome.focal_3d_escalations, 1)

            orig_ls = buggy_22_lines.splitlines()
            rep_ls = outcome.code.splitlines()
            changed = [i + 1 for i, (a, b) in enumerate(zip(orig_ls, rep_ls)) if a != b]
            self.assertEqual(changed, [12, 15])
            innocent_preserved = sum(
                1 for i, (a, b) in enumerate(zip(orig_ls, rep_ls), start=1) if i not in (12, 15) and a == b
            )
            self.assertEqual(innocent_preserved, 20)

    def test_3_per_node_verifier_across_leaf_and_intermediate_composer(self) -> None:
        backend = _ScriptedPyramidBackend()
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            m3a = M3ATwoPassOntologyPyramid(backend, rcg_circuit=bridge.circuit, rcg_bridge=bridge)
            m4_lab = M4LabToolset(circuit=bridge.circuit)
            verifier = PerNodeLabVerifier()

            leaf = OntologyNodeSpec(
                node_id="pkg.scale_val",
                addr="0.1.1",
                name="scale_val",
                kind="function",
                level=2,
                in_file=True,
                estimated_lines=8,
                summary="Multiply value by 2.",
                signature="def scale_val(x: int) -> int:",
            )
            composer = OntologyNodeSpec(
                node_id="pkg.score_pipeline",
                addr="0.1",
                name="score_pipeline",
                kind="function",
                level=1,
                in_file=False,
                estimated_lines=16,
                summary="Call scale_val on each item and sum results.",
                signature="def score_pipeline(items: list) -> int:",
                sub_node_ids=[leaf.node_id],
            )
            m3a._nodes[leaf.node_id] = leaf
            m3a._nodes[composer.node_id] = composer

            leaf_code = "def scale_val(x: int) -> int:\n    return x * 2\n"
            leaf_out = verifier.verify_and_repair_node(
                leaf,
                leaf_code,
                "",
                lambda c: (exec(c, ns := {}) or ns["scale_val"](4) == 8, "leaf ok"),
                backend=backend,
                bridge=bridge,
                m3a_engine=m3a,
                m3b_engine=m3b_dummy if False else M3BTodoDepthPyramid(),
                m4_lab_toolset=m4_lab,
            )
            self.assertTrue(leaf_out.passed)
            self.assertEqual(leaf_out.repair_rounds_used, 0)

            # Intermediate composer initially bypasses `scale_val` AND has a +1 contract bug.
            def _composer_gen(stage: str, **kw: Any) -> str:
                if stage == "depth_1_frame":
                    return (
                        "def score_pipeline(items: list) -> int:\n"
                        "    \"\"\"ToDo: compute doubled sum\"\"\"\n"
                    )
                if stage == "todo_slot":
                    return "return sum(x * 2 for x in items)"
                if stage == "delegation_repair":
                    return (
                        "def score_pipeline(items: list) -> int:\n"
                        "    return sum(scale_val(x) for x in items) + 1\n"
                    )
                return ""

            def _composer_focal(*, lineno: int, line_src: str, **kw: Any) -> str:
                if "+ 1" in line_src:
                    return "REPLACE_LINE: return sum(scale_val(x) for x in items)"
                return "NO_OP"

            m3b = M3BTodoDepthPyramid(code_generator_hook=_composer_gen, line_delta_hook=_composer_focal)
            syn = m3b.synthesize_node(composer, backend, bridge, direct_sub_nodes=[leaf])
            self.assertEqual(syn.delegated_sub_nodes, ["scale_val"])
            self.assertEqual(syn.bypassed_sub_nodes, [])

            def _comp_check(eval_code: str) -> Tuple[bool, str]:
                ns: Dict[str, Any] = {}
                exec(eval_code, ns)
                got = ns["score_pipeline"]([1, 2, 3])
                if got != 12:
                    return False, f"expected_io(score_pipeline): got={got} != 12"
                return True, "composer ok"

            comp_out = verifier.verify_and_repair_node(
                composer,
                syn.code,
                leaf_out.code,
                _comp_check,
                backend=backend,
                bridge=bridge,
                m3a_engine=m3a,
                m3b_engine=m3b,
                m4_lab_toolset=m4_lab,
                direct_sub_nodes=[leaf],
            )
            self.assertTrue(comp_out.passed)
            self.assertGreaterEqual(comp_out.repair_rounds_used, 1)
            self.assertIn("scale_val", comp_out.code)

    def test_4_end_to_end_five_module_pyramid_mind(self) -> None:
        forms = {
            "score_suite": (
                "name: score_suite\nkind: package\nin_file: false\nestimated_lines: 0\n"
                "summary: Score transformation package.\nsub_nodes:\n"
                "  - name: normalize_item\n    kind: function\n    in_file: true\n"
                "    estimated_lines: 12\n    summary: Clamp negative item to zero.\n"
                "    signature: 'def normalize_item(x: int) -> int:'\n"
                "    sub_nodes: []\n"
                "  - name: aggregate_scores\n    kind: function\n    in_file: false\n"
                "    estimated_lines: 16\n    summary: Sum normalized scores using normalize_item.\n"
                "    signature: 'def aggregate_scores(xs: list) -> int:'\n"
                "    dependencies: [normalize_item]\n    sub_nodes: []\n"
            ),
        }
        backend = _ScriptedPyramidBackend(boundary_forms=forms)
        plan_sh = Path.home() / "VMs" / "vm_manager" / "mailbox" / "agent_memory_framework" / "plan.sh"

        def _gen_hook(stage: str, node: Any, **kw: Any) -> str:
            if stage == "depth_1_frame":
                if node.name == "normalize_item":
                    return (
                        "def normalize_item(x: int) -> int:\n"
                        "    if x < 0:\n"
                        "        \"\"\"ToDo: clamp negative input to zero\"\"\"\n"
                        "    \"\"\"ToDo: return non-negative x\"\"\"\n"
                    )
                return (
                    "def aggregate_scores(xs: list) -> int:\n"
                    "    \"\"\"ToDo: aggregate normalize_item(x) over xs\"\"\"\n"
                )
            if stage == "todo_slot":
                c = kw["slot"].contract
                if "clamp negative" in c:
                    return "return 0"
                if "non-negative" in c:
                    return "return x"
                return "return sum(normalize_item(x) for x in xs)"
            return ""

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            m3b = M3BTodoDepthPyramid(code_generator_hook=_gen_hook)
            mind = FiveModulePyramidMind(backend=backend, bridge=bridge, m3b=m3b)

            # Verify M5 gate blocks unverified delivery.
            with self.assertRaises(RuntimeError):
                M5FinalDeliveryModule().deliver(
                    root_name="score_suite",
                    assembled_code="def normalize_item(x):\n    return x\n",
                    required_symbols=["normalize_item", "aggregate_scores"],
                    root_verified=False,
                    monolithic_debug_calls=0,
                    backend=backend,
                    node_outcomes={},
                )

            plan_dir = tpath / "PlanPlan"
            res = mind.run(
                "Build score_suite with normalize_item(x) clamping negatives and aggregate_scores(xs) summing normalized items.",
                root_name="score_suite",
                required_symbols=["normalize_item", "aggregate_scores"],
                node_checks_map={
                    "normalize_item": lambda c: (exec(c, ns := {}) or (ns["normalize_item"](-3) == 0 and ns["normalize_item"](4) == 4), "ok"),
                    "aggregate_scores": lambda c: (exec(c, ns := {}) or ns["aggregate_scores"]([-2, 3, 5]) == 8, "ok"),
                },
                root_checks_fn=lambda c: (exec(c, ns := {}) or ns["aggregate_scores"]([-5, 10]) == 10, "root ok"),
                planplan_out_dir=plan_dir,
            )
            self.assertTrue(res.root_verified)
            self.assertEqual(res.monolithic_debug_calls, 0)
            self.assertEqual(res.m2_dispatch["chronology_gate_g"], 0.0)
            self.assertEqual(set(res.m5_package.verified_symbols), {"aggregate_scores", "normalize_item"})

            ctx = bridge.build_active_rcg2_context(list(res.ontology_result.nodes.keys()), backend)
            self.assertFalse(ctx["prose_leaked"])

            for cf in res.ontology_result.core_files + res.ontology_result.check_files:
                self.assertEqual(validate_planplan_lexicon(Path(cf).read_text(encoding="utf-8")), [])
            if plan_sh.is_file():
                chk = subprocess.run(["bash", str(plan_sh), "check", str(plan_dir), "--strict"], capture_output=True, text=True)
                hyg = subprocess.run(["bash", str(plan_sh), "hygiene", str(plan_dir), "--strict"], capture_output=True, text=True)
                self.assertEqual(chk.returncode, 0, chk.stdout + chk.stderr)
                self.assertEqual(hyg.returncode, 0, hyg.stdout + hyg.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
