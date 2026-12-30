"""Phase 1 verification suite for TwoRCGBridge and LosslessTrinityPyramid."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
_RESEARCH_DIR = Path(os.path.dirname(str(_THIS_DIR)))
_REPO_ROOT = Path(os.path.dirname(str(_RESEARCH_DIR)))
_DEFAULT_DEPS = Path(
    os.environ.get("GRAPHMODEL_DEPS_DIR", "").strip()
    or str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs")
)
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_THIS_DIR), str(_DEFAULT_DEPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import latent_engine_lossless as lel  # noqa: E402
import rcg_epistemic_engine as rcg_ee  # noqa: E402
from Research.pyramid_graph_model.lossless_trinity_pyramid import (  # noqa: E402
    LosslessMultiBasisPyramid,
    LosslessTrinity,
    M1InputAnalysisModule,
    M2OperationsCoordinatingModule,
    slice_half_lapped_sections,
    unified_down_instruction,
    unified_up_instruction,
)
from Research.pyramid_graph_model.two_rcg_bridge import (  # noqa: E402
    PlanPlanNodeSpec,
    TwoRCGBridge,
)


def _check_colab_health(url: str) -> Dict[str, Any]:
    import json
    import urllib.request

    req = urllib.request.Request(f"{url.rstrip('/')}/health", method="GET")
    with urllib.request.urlopen(req, timeout=4) as resp:
        return json.loads(resp.read().decode("utf-8"))


class Phase1TrinityPyramidTests(unittest.TestCase):
    """Deterministic unit + live Colab 48-layer KV verification for Phase 1."""

    def test_2d_five_stage_pyramid_and_templated_leaves(self) -> None:
        backend = lel.MockLosslessLatentBackend()
        # 5 half-lapped sections at section_size=100 -> half_size=50, 6 half_blocks -> 5 sections.
        lines = [f"RULE_{i}: val_{i}={100 + i}\n" for i in range(12)]
        text = "".join(lines)
        sections = slice_half_lapped_sections(text, section_size=100, overlap_ratio=0.5)
        self.assertEqual(len(sections), 5)

        pyr = LosslessMultiBasisPyramid(
            section_size=100,
            local_depth=1,
            overlap_ratio=0.5,
            pyramid_basis="2d",
            module_identity="unit_test.service",
            recurrent_steps=2,
        )
        res = pyr.forward(text, backend)

        self.assertEqual(len(res.section_handles), 5)
        self.assertEqual([len(layer) for layer in res.local_up_layers], [5, 4])
        self.assertEqual([len(layer) for layer in res.global_up_layers], [4, 2, 1])
        self.assertEqual([len(layer) for layer in res.global_down_layers], [1, 2, 4])
        self.assertEqual([len(layer) for layer in res.local_down_layers], [4, 5])
        self.assertEqual(len(res.leaf_handles), 5)
        self.assertGreater(res.call_counts["global_down"], 0)
        self.assertEqual(res.apex_handle.latent_id, res.global_up_layers[-1][0].latent_id)

        for idx, tmpl in enumerate(res.templated_sections):
            self.assertIn(f"Section {idx + 1} of 5", tmpl)
            self.assertIn("Goal: Capture every exact rule, constant, operator, error condition, and function signature in this section.", tmpl)
            self.assertIn("--- Section Text ---", tmpl)
            rcg_ee.assert_lexical_purity(tmpl, context_label=f"tmpl[{idx}]")
            self.assertEqual(res.section_handles[idx].source_text, tmpl)

    def test_3d_pairwise_and_anchor_distractor_damping(self) -> None:
        backend = lel.MockLosslessLatentBackend()
        sec0 = "def tokenize_query(query: str) -> list[tuple[str, str]]: raise QuerySyntaxError\n"
        sec1 = "LPAREN = '('; RPAREN = ')'; tokenize_query emits QuerySyntaxError on bad quote.\n"
        sec2 = "Boil salted water, add pasta, stir olive oil and fresh basil leaves.\n"
        text = sec0 + sec1 + sec2

        # anchor_3d mode (T[0 <- j])
        anchor_pyr = LosslessMultiBasisPyramid(
            section_size=140,
            local_depth=1,
            overlap_ratio=0.0,
            pyramid_basis="anchor_3d",
            module_identity="anchor_3d.service",
            recurrent_steps=2,
            distractor_sim_threshold=0.18,
        )
        ares = anchor_pyr.forward(text, backend)
        self.assertEqual(len(ares.sections), 3)
        self.assertIn((0, 1), ares.pairwise_grid_handles)
        self.assertIn((0, 2), ares.pairwise_grid_handles)
        self.assertGreaterEqual(ares.relevance_gains["0<-1"], 1.0)
        self.assertLessEqual(ares.relevance_gains["0<-2"], 0.05)
        self.assertEqual(len(ares.leaf_handles), 3)

        # block_3d (N x M) grid mode
        recorded_ops = []
        orig_mix = backend.mix_batch

        def _spy_mix(ops):
            recorded_ops.extend(ops)
            return orig_mix(ops)

        backend.mix_batch = _spy_mix  # type: ignore[method-assign]
        block_pyr = LosslessMultiBasisPyramid(
            section_size=140,
            local_depth=0,
            overlap_ratio=0.0,
            pyramid_basis="block_3d",
            module_identity="block_3d.service",
            recurrent_steps=2,
            distractor_sim_threshold=0.18,
        )
        bres = block_pyr.forward(sec0, backend, evidence_sections=[sec1, sec2])
        self.assertIn((0, 0), bres.pairwise_grid_handles)
        self.assertIn((0, 1), bres.pairwise_grid_handles)
        self.assertGreaterEqual(bres.relevance_gains["0<-0"], 1.0)
        self.assertLessEqual(bres.relevance_gains["0<-1"], 0.05)
        # Verify ResNet z=0 skip keeps L0[0] as anchor and input in final local_down step
        self.assertGreater(len(recorded_ops), 0)
        final_op = recorded_ops[-1]
        self.assertEqual(final_op["role"], "local_down")
        self.assertEqual(final_op["anchor_id"], bres.section_handles[0].latent_id)
        self.assertIn(bres.section_handles[0].latent_id, final_op["inputs"])

    def test_two_rcg_planplan_strict_and_rcg2_boundary(self) -> None:
        backend = lel.MockLosslessLatentBackend()
        with tempfile.TemporaryDirectory() as tmp:
            root_dir = Path(tmp)
            bridge = TwoRCGBridge(archive_root=root_dir / "archive", vault_dir=root_dir / "vault")
            nodes = [
                PlanPlanNodeSpec(
                    node_id="mini_dsl",
                    name="mini_dsl",
                    level=0,
                    designation="grouping",
                    status="draft",
                    sub_node_ids=["mini_dsl.tokenizer", "mini_dsl.constants"],
                    definition="Mini query DSL module.",
                ),
                PlanPlanNodeSpec(
                    node_id="mini_dsl.tokenizer",
                    name="tokenizer",
                    level=1,
                    designation="code (module)",
                    status="draft",
                    in_file=False,
                    super_node_id="mini_dsl",
                    sub_node_ids=["mini_dsl.tokenizer.tokenize_query"],
                    co_node_ids=["mini_dsl.constants"],
                    definition="Tokenizer sub_node producing typed token pairs.",
                    contract_signature="def tokenize_query(query: str) -> list[tuple[str, str]]:",
                    callable_profiles=[{"name": "tokenize_query", "returns": "list[tuple[str, str]]"}],
                    negative_constraints=[{"constraint": "Never drop unbalanced parentheses."}],
                ),
                PlanPlanNodeSpec(
                    node_id="mini_dsl.tokenizer.tokenize_query",
                    name="tokenize_query",
                    level=2,
                    designation="code (function)",
                    status="settled",
                    in_file=True,
                    super_node_id="mini_dsl.tokenizer",
                    definition="Atomic leaf tokenizer function.",
                    contract_signature="def tokenize_query(query: str) -> list[tuple[str, str]]:",
                    certainty_u=0.92,
                    verified_rung0=True,
                ),
                PlanPlanNodeSpec(
                    node_id="mini_dsl.constants",
                    name="constants",
                    level=1,
                    designation="code (function)",
                    status="settled",
                    in_file=True,
                    super_node_id="mini_dsl",
                    co_node_ids=["mini_dsl.tokenizer"],
                    definition="Token tag constants.",
                    certainty_u=0.90,
                ),
            ]
            plan_dir = bridge.write_rcg1_planplan_tree(nodes, plan_subdir="Planning")
            self.assertTrue((plan_dir / "CORE_0.md").exists())
            self.assertTrue((plan_dir / "node_0_0_tokenizer" / "CORE_0_0_tokenizer.md").exists())
            self.assertFalse((plan_dir / "node_0_1_constants").exists())

            plan_sh = Path.home() / "VMs" / "vm_manager" / "mailbox" / "agent_memory_framework" / "plan.sh"
            if plan_sh.exists():
                chk = subprocess.run(["bash", str(plan_sh), "check", str(plan_dir), "--strict"], capture_output=True, text=True, check=False)
                self.assertEqual(chk.returncode, 0, msg=chk.stdout + chk.stderr)

            reloaded = bridge.load_rcg1_planplan_tree("Planning")
            self.assertEqual(set(reloaded.keys()), {n.node_id for n in nodes})
            self.assertTrue(reloaded["mini_dsl.tokenizer.tokenize_query"].in_file)
            self.assertEqual(reloaded["mini_dsl.tokenizer"].negative_constraints[0]["constraint"], "Never drop unbalanced parentheses.")

            p1 = bridge.translate_node_to_rcg2(reloaded["mini_dsl.tokenizer"], backend)
            p2 = bridge.translate_node_to_rcg2(reloaded["mini_dsl.tokenizer"], backend)
            self.assertFalse(p1["cache_hit"])
            self.assertTrue(p2["cache_hit"])
            self.assertEqual(p1["latent_id"], p2["latent_id"])
            self.assertGreater(len(p1["neg_latent_ids"]), 0)

            ctx = bridge.build_active_rcg2_context(["mini_dsl.tokenizer"], backend)
            self.assertFalse(ctx["prose_leaked"])
            self.assertIn(p1["latent_id"], ctx["latent_ids"])
            self.assertIn(p1["latent_id"], ctx["latent_gains"])

    def test_m1_zero_call_replay_and_m2_liaisons_and_hidden_eta(self) -> None:
        backend = lel.MockLosslessLatentBackend()
        with tempfile.TemporaryDirectory() as tmp:
            bridge = TwoRCGBridge(archive_root=Path(tmp) / "arch", vault_dir=Path(tmp) / "vault")
            bridge.register_glossary_term("QuerySyntaxError", "Raised on invalid lexical token or unmatched paren.", backend=backend)

            m1 = M1InputAnalysisModule(section_size=120, local_depth=1, pyramid_basis="2d", recurrent_steps=2)
            spec = "Use @rcg/glossary QuerySyntaxError when tokenize_query encounters bad input.\nLine 2 rules."
            r1 = m1.analyze(spec, backend, bridge)
            self.assertFalse(r1["cache_hit"])
            self.assertTrue(any(m["term"] == "QuerySyntaxError" for m in r1["scan"]["glossary_matches"]))

            enc_before = backend.counts["encode_batches"]
            mix_before = backend.counts["mix_batches"]
            r2 = m1.analyze(spec, backend, bridge)
            self.assertTrue(r2["cache_hit"])
            self.assertEqual(backend.counts["encode_batches"], enc_before)
            self.assertEqual(backend.counts["mix_batches"], mix_before)

            with self.assertRaises(ValueError):
                M2OperationsCoordinatingModule(liaison_local_depth=2)

            m2 = M2OperationsCoordinatingModule(liaison_local_depth=0)
            self.assertEqual(m2.chronology_gate.gate, 0.0)
            m2_out = m2.plan_and_dispatch(r1, ["coder_liaison", "lab_liaison"], backend)
            self.assertEqual(m2_out["chronology_gate_g"], 0.0)
            self.assertEqual(m2_out["dormant_liaisons"], ["output_liaison"])
            self.assertEqual(m2_out["dispatched"]["coder_liaison"]["local_depth_used"], 0)
            serialized = str(m2_out)
            self.assertNotIn("eta_build", serialized)
            self.assertNotIn("eta_debug", serialized)

    def test_universal_front_door_scanner_across_trinity_cores(self) -> None:
        backend = lel.MockLosslessLatentBackend()
        with tempfile.TemporaryDirectory() as tmp:
            bridge = TwoRCGBridge(archive_root=Path(tmp) / "arch", vault_dir=Path(tmp) / "vault")
            bridge.register_glossary_term(
                "BoundGuard",
                "Reject negative indices with IndexError before slicing.",
                backend=backend,
            )
            node_spec = PlanPlanNodeSpec(
                node_id="slice_guard",
                name="slice_guard",
                level=1,
                designation="code (function)",
                definition="Validate inclusive bounds via BoundGuard.",
                contract_signature="def slice_guard(lo: int, hi: int) -> tuple[int, int]:",
                verified_rung0=True,
                certainty_u=0.95,
            )
            bridge.translate_node_to_rcg2(node_spec, backend)

            t0 = time.perf_counter()
            fd = bridge.attach_core_front_door_context(
                "Apply @rcg/slice_guard with BoundGuard checks.",
                backend=backend,
            )
            scan_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(scan_ms, 10.0)
            self.assertIn("--- PRIOR NOTES & DEFINITIONS ---", fd["prior_notes_block"])
            self.assertIn("Defined Terms:", fd["prior_notes_block"])
            self.assertIn("- BoundGuard:", fd["prior_notes_block"])
            self.assertIn("[slice_guard]", fd["prior_notes_block"])
            self.assertIn("confidence:", fd["prior_notes_block"])
            self.assertIn("foundational", fd["prior_notes_block"])
            self.assertIn("slice_guard", fd["matched_node_ids"])
            self.assertIn("@rcg/slice_guard", fd["matched_rcg_refs"])
            rcg_ee.assert_lexical_purity(fd["prior_notes_block"], context_label="front_door_block")

            # Verify exclude_node_ids filters excluded nodes
            fd_excl = bridge.attach_core_front_door_context(
                "Apply @rcg/slice_guard with BoundGuard checks.",
                backend=backend,
                exclude_node_ids=("slice_guard",),
            )
            self.assertNotIn("slice_guard", fd_excl["matched_node_ids"])

            # Verify LosslessTrinity.step wires front-door scanner across State, Context, and Service Cores
            trinity = LosslessTrinity("front_door_unit", section_size=240, local_depth=0, recurrent_steps=2)
            t1 = time.perf_counter()
            step_out = trinity.step(
                "Service checks @rcg/slice_guard using BoundGuard.",
                backend,
                state_text="State references BoundGuard.",
                context_text="Context links @rcg/slice_guard.",
                bridge=bridge,
            )
            step_fd_ms = (time.perf_counter() - t1) * 1000.0
            self.assertLess(step_fd_ms, 100.0)
            self.assertIn("front_door_scans", step_out)
            for core_name in ("state", "context", "service"):
                self.assertIn(core_name, step_out["front_door_scans"])
                tmpl0 = step_out["core_results"][core_name].templated_sections[0]
                self.assertIn("--- PRIOR NOTES & DEFINITIONS ---", tmpl0)
                rcg_ee.assert_lexical_purity(tmpl0, context_label=f"trinity.{core_name}.tmpl0")

            up_s = unified_up_instruction("front_door_unit", "UP")
            down_s = unified_down_instruction("front_door_unit", "DOWN")
            rcg_ee.assert_lexical_purity(up_s, context_label="up_plain")
            rcg_ee.assert_lexical_purity(down_s, context_label="down_plain")
            self.assertNotIn("super_node", up_s)
            self.assertNotIn("sub_node", down_s)

    def test_live_colab_48kv_smoke_if_available(self) -> None:
        relay_url = os.environ.get("COLAB_RELAY_URL", "http://127.0.0.1:18771")
        try:
            health = _check_colab_health(relay_url)
        except Exception as exc:
            if hasattr(exc, "close"):
                exc.close()
            if os.environ.get("COLAB_LIVE_SMOKE") == "1":
                self.skipTest(f"Colab relay unreachable at {relay_url}: {exc}")
            self.skipTest("Colab relay not active")
        if health.get("status") != "ok":
            self.skipTest(f"Colab relay not ready: {health}")

        client = lel.ColabLosslessLatentClient(api_url=relay_url, model_name=str(health.get("model", "Qwen/Qwen2.5-Coder-14B-Instruct")))
        text = (
            "Section 0: def tokenize_query(query: str) -> list[tuple[str, str]]: raise QuerySyntaxError\n"
            "Section 1: LPAREN = '('; RPAREN = ')'; tokenize_query validates matching parens.\n"
            "Section 2: Boil pasta in salted water with basil and olive oil.\n"
        )
        pyr2d = LosslessMultiBasisPyramid(section_size=95, local_depth=1, overlap_ratio=0.0, pyramid_basis="2d", module_identity="live.2d", recurrent_steps=2)
        res2d = pyr2d.forward(text, client)
        self.assertEqual(res2d.apex_handle.kv_layers, 48)
        self.assertEqual(len(res2d.leaf_handles), 3)

        pyr3d = LosslessMultiBasisPyramid(section_size=95, local_depth=0, overlap_ratio=0.0, pyramid_basis="anchor_3d", module_identity="live.3d", recurrent_steps=2)
        res3d = pyr3d.forward(text, client)
        self.assertEqual(res3d.apex_handle.kv_layers, 48)

        with tempfile.TemporaryDirectory() as tmp:
            bridge = TwoRCGBridge(archive_root=Path(tmp) / "arch", vault_dir=Path(tmp) / "vault")
            node = PlanPlanNodeSpec(node_id="live.smoke", name="smoke", level=0, designation="grouping", definition="Live 48-layer smoke.")
            pkt = bridge.translate_node_to_rcg2(node, client)
            ctx = bridge.build_active_rcg2_context(["live.smoke"], client)
            gen = client.generate(
                system="Respond concisely.",
                latent_ids=ctx["latent_ids"],
                prompt="Confirm smoke readiness in 3 words.",
                max_tokens=16,
                latent_gains=ctx["latent_gains"],
            )
            self.assertIn("text", gen)
            self.assertEqual(pkt["kv_layers"], 48)


if __name__ == "__main__":
    unittest.main()
