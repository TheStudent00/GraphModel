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
import json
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
from Research.pyramid_graph_model.m3b_todo_depth_pyramid import (
    MAX_ISOLATED_NODE_LINES,
    find_open_todo_slots,
    is_unimplemented_stub_function,
)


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
        if (
            "Phase-4 surgical node failure" in system
            or "diagnosing why a target Python function failed" in system
        ):
            txt = self.diag_yaml or (
                "root_cause: Boundary threshold uses < instead of <= and coupled unpack order\n"
                "co_node_contract_alignment: Keep direct sub_node signatures intact\n"
                "implicated_nodes:\n  - target_node\n"
                "requires_structural_resplit: false\n"
            )
            return {"text": f"```yaml\n{txt}\n```"}
        if (
            "Pass-2 ontology cleanup" in system
            or "reviewing the planned module architecture" in system
        ):
            return {"text": f"```yaml\n{self.pass2_yaml}\n```"}
        node_name = "unknown"
        for ln in prompt.splitlines():
            if ln.startswith(("node_name:", "module:", "component:")):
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
                if "val < cutoff" in line_src:
                    return "REPLACE_LINE: if val <= cutoff:"
                if "elif val > cutoff + 1:" in line_src or "val > cutoff + 1" in line_src:
                    return "REPLACE_LINE: else:"
                return "NO_OP"

            m3b = M3BTodoDepthPyramid(code_generator_hook=_inertia_hook, line_delta_hook=_focal_hook)

            # Verify >MAX_ISOLATED_NODE_LINES monolithic guard raises ValueError in Focal-Line 3D Pyramid.
            monolith = "\n".join(f"x_{i} = {i}" for i in range(MAX_ISOLATED_NODE_LINES + 5))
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

            from Research.pyramid_graph_model import normalize_to_atomic_lines

            orig_ls = normalize_to_atomic_lines(buggy_22_lines).splitlines()
            rep_ls = outcome.code.splitlines()
            self.assertEqual(len(orig_ls), len(rep_ls))
            changed = [i + 1 for i, (a, b) in enumerate(zip(orig_ls, rep_ls)) if a != b]
            self.assertEqual(len(changed), 2)
            innocent_preserved = sum(
                1 for i, (a, b) in enumerate(zip(orig_ls, rep_ls), start=1) if i not in changed and a == b
            )
            self.assertEqual(innocent_preserved, len(orig_ls) - 2)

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

    def test_5_sole_docstring_todo_slot_unfold_and_anti_stub_guard(self) -> None:
        class _EmptyFenceThenSolveBackend(lel.MockLosslessLatentBackend):
            def __init__(self) -> None:
                super().__init__()
                self.slot_calls = 0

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
                del latent_ids, max_tokens, required_symbols, temperature, kwargs
                if "single function or method" in system:
                    return {"text": "def evaluate_query(query: str, record: dict) -> bool:\n    pass\n"}
                if "missing branch" in system or "self-contained Python code for `evaluate_query`" in system:
                    self.slot_calls += 1
                    if ast_grammar_mode:
                        return {"text": "```"}
                    return {
                        "text": (
                            "# INSTRUCTION: Module Identity: code_implementation.m3b_up\n"
                            "def evaluate_query(query: str, record: dict) -> bool:\n"
                            "    return bool(query) and isinstance(record, dict)\n"
                        )
                    }
                return {"text": ""}

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            be = _EmptyFenceThenSolveBackend()
            node = OntologyNodeSpec(
                node_id="pkg.eval",
                addr="0_0",
                name="evaluate_query",
                kind="function",
                level=1,
                super_node_id="pkg",
                in_file=True,
                summary="Evaluate query on record",
                signature="def evaluate_query(query: str, record: dict) -> bool:",
            )
            m3b = M3BTodoDepthPyramid(recurrent_steps=1)
            syn = m3b.synthesize_node(node, be, bridge)
            self.assertEqual(be.slot_calls, 2)
            self.assertFalse(is_unimplemented_stub_function(syn.code, "evaluate_query"))
            self.assertNotIn("# INSTRUCTION:", syn.code)
            ns: Dict[str, Any] = {}
            exec(syn.code, ns)
            self.assertTrue(ns["evaluate_query"]("x == 1", {"x": 1}))

    def test_6_focal3d_unbound_return_shape_and_monotonic_verifier(self) -> None:
        class _BadFocalBackend(lel.MockLosslessLatentBackend):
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
                if "Focal-Line 3D Inspector" in system:
                    if "return tokens" in prompt:
                        return {"text": "REPLACE_LINE: return tokens, errors"}
                    return {"text": "NO_OP"}
                if (
                    "Phase-4 surgical node failure diagnoser" in system
                    or "diagnosing why a target Python function failed" in system
                ):
                    return {
                        "text": (
                            "```yaml\n"
                            "root_cause: Minor edge case\n"
                            "co_node_contract_alignment: ok\n"
                            "implicated_nodes: [tokenize_query]\n"
                            "requires_structural_resplit: false\n"
                            "```"
                        )
                    }
                if "single function or method" in system or "missing branch" in system or "self-contained Python code for `tokenize_query`" in system:
                    return {"text": 'def tokenize_query(query: str) -> list:\n    """ToDo: broken stub"""\n'}
                return {"text": ""}

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            be = _BadFocalBackend()
            m3a = M3ATwoPassOntologyPyramid(be, rcg_circuit=bridge.circuit, rcg_bridge=bridge, recurrent_steps=1)
            m3b = M3BTodoDepthPyramid(recurrent_steps=1)
            m4_lab = M4LabToolset()
            verifier = PerNodeLabVerifier()

            node = OntologyNodeSpec(
                node_id="pkg.tok",
                addr="0_0",
                name="tokenize_query",
                kind="function",
                level=1,
                super_node_id="pkg",
                in_file=True,
                summary="Tokenize query",
                signature="def tokenize_query(query: str) -> list:",
            )
            initial_ok_3_of_4 = (
                "def tokenize_query(query: str) -> list:\n"
                "    tokens = [('IDENT', query.strip())]\n"
                "    return tokens\n"
            )
            focal_res = m3b.run_focal_line_3d_debug_pyramid(
                node,
                initial_ok_3_of_4,
                ["expected_io(tokenize_query): 3/4 PASS"],
                be,
                bridge,
            )
            self.assertEqual(focal_res.changed_line_numbers, [])
            self.assertEqual(focal_res.repaired_code, initial_ok_3_of_4)

            def _partial_check(eval_code: str) -> Tuple[bool, str]:
                ns: Dict[str, Any] = {}
                exec(eval_code, ns)
                out = ns["tokenize_query"]("a")
                if out == [("IDENT", "a")]:
                    return False, "3/4 PASS: edge case pending"
                return False, "0/4 PASS"

            outcome = verifier.verify_and_repair_node(
                node,
                initial_ok_3_of_4,
                "",
                _partial_check,
                backend=be,
                bridge=bridge,
                m3a_engine=m3a,
                m3b_engine=m3b,
                m4_lab_toolset=m4_lab,
                max_repair_rounds=2,
            )
            self.assertFalse(outcome.passed)
            self.assertFalse(is_unimplemented_stub_function(outcome.code, "tokenize_query"))
            from Research.pyramid_graph_model import normalize_to_atomic_lines
            self.assertEqual(outcome.code.strip(), normalize_to_atomic_lines(initial_ok_3_of_4).strip())

    def test_7_five_module_mind_in_run_resplit_execution(self) -> None:
        forms = {
            "expr_pkg": (
                "name: expr_pkg\nkind: package\nin_file: false\nestimated_lines: 0\n"
                "summary: Simple expression evaluator.\nsub_nodes:\n"
                "  - name: eval_expr\n    kind: function\n    in_file: true\n"
                "    estimated_lines: 18\n    summary: Evaluate expression.\n"
                "    signature: 'def eval_expr(x: int) -> int:'\n    sub_nodes: []\n"
            ),
            "eval_expr": (
                "in_file: false\n"
                "sub_nodes:\n"
                "  - name: double_x\n    kind: function\n    in_file: true\n"
                "    estimated_lines: 12\n    summary: Double input integer.\n"
                "    signature: 'def double_x(x: int) -> int:'\n"
                "  - name: add_one\n    kind: function\n    in_file: true\n"
                "    estimated_lines: 12\n    summary: Add one to integer.\n"
                "    signature: 'def add_one(v: int) -> int:'\n"
            ),
        }

        class _ResplitMindBackend(_ScriptedPyramidBackend):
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
                if (
                    "Phase-4 surgical node failure diagnoser" in system
                    or "diagnosing why a target Python function failed" in system
                ):
                    return {
                        "text": (
                            "```yaml\n"
                            "root_cause: eval_expr should be split into helper sub_nodes.\n"
                            "co_node_contract_alignment: double_x -> add_one -> eval_expr\n"
                            "implicated_nodes: [eval_expr]\n"
                            "requires_structural_resplit: true\n"
                            "```"
                        )
                    }
                return super().generate(
                    system, latent_ids, prompt, max_tokens=max_tokens,
                    ast_grammar_mode=ast_grammar_mode, required_symbols=required_symbols,
                    temperature=temperature, **kwargs
                )

        backend = _ResplitMindBackend(boundary_forms=forms)

        def _gen_hook(stage: str, node: Any, **kw: Any) -> str:
            if stage == "depth_1_frame":
                if node.name == "eval_expr":
                    if getattr(node, "in_file", True):
                        return "def eval_expr(x: int) -> int:\n    return x\n"
                    return "def eval_expr(x: int) -> int:\n    \"\"\"ToDo: compose double_x and add_one\"\"\"\n"
                if node.name == "double_x":
                    return "def double_x(x: int) -> int:\n    return x * 2\n"
                if node.name == "add_one":
                    return "def add_one(v: int) -> int:\n    return v + 1\n"
            if stage == "todo_slot":
                return "return add_one(double_x(x))"
            return ""

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            m3b = M3BTodoDepthPyramid(code_generator_hook=_gen_hook)
            mind = FiveModulePyramidMind(backend=backend, bridge=bridge, m3b=m3b)
            res = mind.run(
                "Build expr_pkg with eval_expr(x) returning 2*x + 1.",
                root_name="expr_pkg",
                required_symbols=["eval_expr"],
                node_checks_map={
                    "eval_expr": lambda c: (exec(c, ns := {}) or ns["eval_expr"](3) == 7, "expected 7"),
                },
                root_checks_fn=lambda c: (exec(c, ns := {}) or ns["eval_expr"](4) == 9, "expected 9"),
                planplan_out_dir=tpath / "PlanPlan",
            )
            self.assertTrue(res.root_verified)
            self.assertIn("double_x", res.assembled_code)
            self.assertIn("add_one", res.assembled_code)

    def test_8_stage_checkpoint_resume_pass2_stage_preservation_sig_defaults_and_leaf_probe(self) -> None:
        from Research.pyramid_graph_model.m3a_two_pass_ontology_pyramid import (
            OntologyNodeSpec,
            _classify_pipeline_stage,
            rehydrate_ontology_result,
        )
        from Research.pyramid_graph_model.m3b_todo_depth_pyramid import _signature_matches_locked
        from Research.pyramid_graph_model.per_node_lab_verifier import synthesize_spec_driven_leaf_check

        # 1. Default-value AST signature lock check (strict: bool = True vs False)
        ok_false, hdr_locked = _signature_matches_locked(
            "def evaluate_query(query: str, record: dict, strict: bool = False) -> bool:\n    return True\n",
            "evaluate_query",
            "def evaluate_query(query: str, record: dict, strict: bool = True) -> bool:",
        )
        self.assertFalse(ok_false)
        self.assertIn("strict: bool = True", hdr_locked)
        ok_true, _ = _signature_matches_locked(
            "def evaluate_query(query: str, record: dict, strict: bool = True) -> bool:\n    return True\n",
            "evaluate_query",
            "def evaluate_query(query: str, record: dict, strict: bool = True) -> bool:",
        )
        self.assertTrue(ok_true)

        # 2. Pass-2 pipeline stage preservation across distinct stages
        lookup_n = OntologyNodeSpec(
            node_id="pkg.process_item.lookup_entry",
            addr="0_3_0",
            name="lookup_entry",
            kind="helper",
            level=2,
            super_node_id="pkg.process_item",
            in_file=True,
            estimated_lines=10,
            signature="def lookup_entry(store: dict, key: str) -> object:",
        )
        eval_n = OntologyNodeSpec(
            node_id="pkg.process_item.evaluate_score",
            addr="0_3_1",
            name="evaluate_score",
            kind="helper",
            level=2,
            super_node_id="pkg.process_item",
            in_file=True,
            estimated_lines=10,
            signature="def evaluate_score(items: list, weights: dict) -> float:",
        )
        cmp_n = OntologyNodeSpec(
            node_id="pkg.process_item.compare_values",
            addr="0_3_2",
            name="compare_values",
            kind="helper",
            level=2,
            super_node_id="pkg.process_item",
            in_file=True,
            estimated_lines=10,
            signature="def compare_values(left: object, op: str, right: object) -> bool:",
        )
        self.assertEqual(_classify_pipeline_stage(lookup_n), "lookup")
        self.assertEqual(_classify_pipeline_stage(eval_n), "eval")
        self.assertEqual(_classify_pipeline_stage(cmp_n), "compare")

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            be = lel.MockLosslessLatentBackend()
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            m3a = M3ATwoPassOntologyPyramid(be, rcg_circuit=bridge.circuit, rcg_bridge=bridge, recurrent_steps=1)
            root_n = OntologyNodeSpec(
                node_id="pkg", addr="0", name="pkg", kind="package", level=0,
                sub_node_ids=["pkg.process_item"],
            )
            sup_eval = OntologyNodeSpec(
                node_id="pkg.process_item", addr="0_3", name="process_item", kind="function", level=1,
                super_node_id="pkg",
                sub_node_ids=[lookup_n.node_id, eval_n.node_id, cmp_n.node_id],
            )
            test_nodes = {
                "pkg": root_n,
                "pkg.process_item": sup_eval,
                lookup_n.node_id: lookup_n,
                eval_n.node_id: eval_n,
                cmp_n.node_id: cmp_n,
            }
            stats = m3a.run("pkg", "spec", required_symbols=["process_item"]).stats
            m3a._apply_merge_group(
                test_nodes,
                ["lookup_entry", "evaluate_score", "compare_values"],
                "",
                28,
                {"process_item"},
                stats,
            )
            self.assertIn(lookup_n.node_id, test_nodes)
            self.assertIn(eval_n.node_id, test_nodes)
            self.assertIn(cmp_n.node_id, test_nodes)

            # 4. Stage checkpoint persistence & zero-call M1/M2/M3A/Wave resume
            stages_dir = tpath / "stages"
            forms = {
                "demo_pkg": (
                    "name: demo_pkg\nkind: package\nin_file: false\nestimated_lines: 0\n"
                    "summary: Demo package.\nsub_nodes:\n"
                    "  - name: add_two\n    kind: function\n    in_file: true\n"
                    "    estimated_lines: 10\n    summary: Add two.\n"
                    "    signature: 'def add_two(x: int) -> int:'\n    sub_nodes: []\n"
                ),
            }
            b1 = _ScriptedPyramidBackend(boundary_forms=forms)
            m3b1 = M3BTodoDepthPyramid(
                code_generator_hook=lambda stage, node, **kw: "def add_two(x: int) -> int:\n    return x + 2\n"
                if stage == "depth_1_frame"
                else ""
            )
            mind1 = FiveModulePyramidMind(backend=b1, bridge=bridge, m3b=m3b1)
            res1 = mind1.run(
                "Define add_two(x: int) -> int returning x + 2.",
                root_name="demo_pkg",
                required_symbols=["add_two"],
                node_checks_map={"add_two": lambda c: (exec(c, ns := {}) or ns["add_two"](3) == 5, "ok")},
                root_checks_fn=lambda c: (exec(c, ns := {}) or ns["add_two"](4) == 6, "ok"),
                stage_checkpoint_dir=stages_dir,
            )
            self.assertTrue(res1.root_verified)
            self.assertTrue((stages_dir / "stage_01_m1.json").is_file())
            self.assertTrue((stages_dir / "stage_02_m2.json").is_file())
            self.assertTrue((stages_dir / "stage_03a_m3a_pass1.json").is_file())
            self.assertTrue((stages_dir / "stage_03b_m3a_pass2.json").is_file())
            wave_files = list(stages_dir.glob("stage_04_wave_*.json"))
            self.assertTrue(len(wave_files) >= 1)

            rehydrated = rehydrate_ontology_result(json.loads((stages_dir / "stage_03b_m3a_pass2.json").read_text()))
            self.assertEqual(rehydrated.root_id, "demo_pkg")

            # Resume at `waves` level with a fresh backend holding M1 handles stubbed via live check
            b2 = _ScriptedPyramidBackend(boundary_forms=forms)
            b2.local_handles.update(b1.local_handles)
            m3b2 = M3BTodoDepthPyramid(
                code_generator_hook=lambda **kw: (_ for _ in ()).throw(AssertionError("M3B must not run on wave resume"))
            )
            mind2 = FiveModulePyramidMind(backend=b2, bridge=bridge, m3b=m3b2)
            res2 = mind2.run(
                "Define add_two(x: int) -> int returning x + 2.",
                root_name="demo_pkg",
                required_symbols=["add_two"],
                node_checks_map={"add_two": lambda c: (exec(c, ns := {}) or ns["add_two"](3) == 5, "ok")},
                root_checks_fn=lambda c: (exec(c, ns := {}) or ns["add_two"](4) == 6, "ok"),
                stage_checkpoint_dir=stages_dir,
                resume_from_stage="waves",
            )
            self.assertTrue(res2.root_verified)
            self.assertEqual(len(b2.generate_calls), 0)

        # 4. General structural smoke check catches missing / non-callable symbol and passes valid callable
        gen_spec = "Define parse_items(text: str) -> list and CustomParseError(ValueError)."
        fn_leaf = OntologyNodeSpec(
            node_id="pkg.parse_items",
            addr="0_0_0",
            name="parse_items",
            kind="function",
            level=2,
            in_file=True,
            signature="def parse_items(text: str) -> list:",
        )
        leaf_chk = synthesize_spec_driven_leaf_check(fn_leaf, gen_spec)
        self.assertIsNotNone(leaf_chk)
        assert leaf_chk is not None
        ok_bad, _ = leaf_chk("parse_items = 123\n", "parse_items = 123\n")
        self.assertFalse(ok_bad)
        ok_good, _ = leaf_chk("def parse_items(text: str):\n    return [text]\n", None)
        self.assertTrue(ok_good)

        exc_leaf = OntologyNodeSpec(
            node_id="pkg.CustomParseError",
            addr="0_0_1",
            name="CustomParseError",
            kind="exception",
            level=1,
            in_file=True,
        )
        exc_chk = synthesize_spec_driven_leaf_check(exc_leaf, gen_spec)
        self.assertIsNotNone(exc_chk)
        assert exc_chk is not None
        ok_exc_bad, _ = exc_chk("class CustomParseError:\n    pass\n", None)
        self.assertFalse(ok_exc_bad)
        ok_exc_good, _ = exc_chk("class CustomParseError(ValueError):\n    pass\n", None)
        self.assertTrue(ok_exc_good)

    def test_5_cross_session_waves_resume_rehydrates_stale_latent_ids(self) -> None:
        class _StrictSessionRestartBackend(_ScriptedPyramidBackend):
            def __init__(self, boundary_forms: Optional[Dict[str, str]] = None) -> None:
                super().__init__(boundary_forms=boundary_forms)
                self.encode_batch_calls: List[List[Dict[str, Any]]] = []
                self.mix_batch_calls: List[List[Dict[str, Any]]] = []

            def encode_batch(self, items: List[Dict[str, Any]], **kwargs: Any) -> Any:
                self.encode_batch_calls.append(list(items))
                return super().encode_batch(items)

            def mix_batch(self, ops: List[Dict[str, Any]], **kwargs: Any) -> Any:
                for op in ops:
                    for key in ("a", "b", "latent_id"):
                        lid = str(op.get(key) or "")
                        if lid and lid not in self.local_handles:
                            raise KeyError(f"Unknown latent_id: {lid}")
                    for seq_key in ("latent_ids", "inputs"):
                        for lid in (op.get(seq_key) or []):
                            lid_s = str(lid or "")
                            if lid_s and lid_s not in self.local_handles:
                                raise KeyError(f"Unknown latent_id: {lid_s}")
                self.mix_batch_calls.append(list(ops))
                return super().mix_batch(ops)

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
                for lid in latent_ids:
                    if str(lid) not in self.local_handles:
                        raise KeyError(f"Unknown latent_id: {lid}")
                return super().generate(
                    system=system,
                    latent_ids=latent_ids,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    latent_gains=latent_gains,
                    ast_grammar_mode=ast_grammar_mode,
                    required_symbols=required_symbols,
                    temperature=temperature,
                    **kwargs,
                )

        forms = {
            "demo_pkg": (
                "name: demo_pkg\nkind: package\nin_file: false\nestimated_lines: 0\n"
                "summary: Demo package.\nsub_nodes:\n"
                "  - name: add_two\n    kind: function\n    in_file: true\n"
                "    estimated_lines: 10\n    summary: Add two.\n"
                "    signature: 'def add_two(x: int) -> int:'\n    sub_nodes: []\n"
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            stages_dir = tpath / "stages"
            plan_dir = tpath / "PlanPlan"
            bridge1 = TwoRCGBridge(archive_root=tpath / "rcg1_a", vault_dir=tpath / "vault_a")
            b1 = _StrictSessionRestartBackend(boundary_forms=forms)
            m3b1 = M3BTodoDepthPyramid(
                code_generator_hook=lambda stage, node, **kw: "def add_two(x: int) -> int:\n    return x + 2\n"
                if stage == "depth_1_frame"
                else ""
            )
            mind1 = FiveModulePyramidMind(backend=b1, bridge=bridge1, m3b=m3b1)
            res1 = mind1.run(
                "Define add_two(x: int) -> int returning x + 2.",
                root_name="demo_pkg",
                required_symbols=["add_two"],
                node_checks_map={"add_two": lambda c: (exec(c, ns := {}) or ns["add_two"](3) == 5, "ok")},
                root_checks_fn=lambda c: (exec(c, ns := {}) or ns["add_two"](4) == 6, "ok"),
                planplan_out_dir=plan_dir,
                stage_checkpoint_dir=stages_dir,
            )
            self.assertTrue(res1.root_verified)
            self.assertTrue((stages_dir / "stage_01_m1.json").is_file())
            self.assertTrue((stages_dir / "stage_02_m2.json").is_file())
            self.assertTrue((stages_dir / "stage_03b_m3a_pass2.json").is_file())

            # Simulate a restarted server mid-flow before waves: no M1 KV snapshot, no wave ckpts, empty backend.
            m1_kv_file = stages_dir / "stage_01_m1_kv.json"
            if m1_kv_file.is_file():
                m1_kv_file.unlink()
            for wf in stages_dir.glob("stage_04_wave_*.json"):
                wf.unlink()
            if plan_dir.exists():
                import shutil
                shutil.rmtree(plan_dir)

            b2 = _StrictSessionRestartBackend(boundary_forms=forms)
            self.assertEqual(len(b2.local_handles), 0)
            bridge2 = TwoRCGBridge(archive_root=tpath / "rcg1_b", vault_dir=tpath / "vault_b")
            m3b2 = M3BTodoDepthPyramid(
                code_generator_hook=lambda stage, node, **kw: "def add_two(x: int) -> int:\n    return x + 2\n"
                if stage == "depth_1_frame"
                else ""
            )
            mind2 = FiveModulePyramidMind(backend=b2, bridge=bridge2, m3b=m3b2)
            mix_at_m3a_done: List[int] = []

            def _progress(stage: str, payload: Dict[str, Any]) -> None:
                if stage == "m3a_done":
                    mix_at_m3a_done.append(len(b2.mix_batch_calls))

            res2 = mind2.run(
                "Define add_two(x: int) -> int returning x + 2.",
                root_name="demo_pkg",
                required_symbols=["add_two"],
                node_checks_map={"add_two": lambda c: (exec(c, ns := {}) or ns["add_two"](3) == 5, "ok")},
                root_checks_fn=lambda c: (exec(c, ns := {}) or ns["add_two"](4) == 6, "ok"),
                planplan_out_dir=plan_dir,
                progress_callback=_progress,
                stage_checkpoint_dir=stages_dir,
                resume_from_stage="waves",
            )
            self.assertTrue(res2.root_verified)
            self.assertEqual(mix_at_m3a_done, [0])
            self.assertTrue(bool(res2.m1_result.get("cache_hit")))
            self.assertTrue(bool(res2.m1_result.get("rehydrated_grounding_only")))
            self.assertTrue((plan_dir / "CORE_0.md").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
