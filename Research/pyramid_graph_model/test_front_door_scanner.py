"""Unit tests for the Front-Door Scanner & Automatic Glossary Ingestion upgrade."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
from Research.pyramid_graph_model.lossless_trinity_pyramid import M1InputAnalysisModule  # noqa: E402
from Research.pyramid_graph_model.m3a_two_pass_ontology_pyramid import OntologyNodeSpec  # noqa: E402
from Research.pyramid_graph_model.m3b_todo_depth_pyramid import M3BTodoDepthPyramid  # noqa: E402
from Research.pyramid_graph_model.m3c_test_author_pyramid import M3CTestAuthorPyramid  # noqa: E402
from Research.pyramid_graph_model.two_rcg_bridge import PlanPlanNodeSpec, TwoRCGBridge  # noqa: E402


class _SpyMockBackend(lel.MockLosslessLatentBackend):
    """MockLosslessLatentBackend extended with generate() prompt spy for M3B/M3C."""

    def __init__(self) -> None:
        super().__init__()
        self.generate_prompts: List[Tuple[str, List[str]]] = []

    def generate(
        self,
        system: str = "",
        latent_ids: Any = None,
        prompt: str = "",
        max_tokens: int = 1600,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del max_tokens, kwargs
        lids = list(latent_ids or ())
        self.generate_prompts.append((str(prompt or ""), lids))
        if "IO_CASES" in system:
            return {
                "text": (
                    "```python\n"
                    "IO_CASES = [\n"
                    '    {"fn": "clamp_rate", "args": [5], "kwargs": {}, "expected": 5, "expected_exc": None},\n'
                    "]\n"
                    "```\n"
                )
            }
        return {"text": "def clamp_rate(x: int) -> int:\n    return max(0, min(100, x))\n"}


class FrontDoorScannerTests(unittest.TestCase):
    """Verify auto-ingestion, scope isolation, latent caching, E4b labels, idempotency, and M1->M3 propagation."""

    def test_auto_ingestion_formats_and_cross_call_propagation(self) -> None:
        backend = lel.MockLosslessLatentBackend()
        with tempfile.TemporaryDirectory() as tmp:
            bridge = TwoRCGBridge(archive_root=Path(tmp) / "arch", vault_dir=Path(tmp) / "vault")
            seed_prompt = "\n".join([
                "ClampRule: Reject values outside [0, 100].",
                "DEFINE QuotaCap as Maximum tokens permitted per request.",
                "WindowSpan := Sliding 60-second bucket interval.",
                "RetryBudget means at most three exponential backoff attempts.",
                "Deadband is defined as the neutral zero-torque tolerance zone.",
                "def clamp_rate(x: int) -> int:  # Clamp integer into [0, 100].",
            ])
            first = bridge.attach_core_front_door_context(seed_prompt, backend=backend)
            ingested_terms = {rec["term"] for rec in first["ingested_glossary"]}
            self.assertEqual(
                ingested_terms,
                {"ClampRule", "QuotaCap", "WindowSpan", "RetryBudget", "Deadband", "clamp_rate"},
            )

            follow_up = bridge.attach_core_front_door_context(
                "Apply ClampRule, QuotaCap, WindowSpan, RetryBudget, Deadband, and clamp_rate.",
                backend=backend,
                top_k=10,
            )
            matched_terms = {m["term"] for m in follow_up["matched_glossary"]}
            self.assertTrue(ingested_terms.issubset(matched_terms))
            self.assertIn("--- PRIOR NOTES & DEFINITIONS ---", follow_up["prior_notes_block"])
            self.assertIn("Defined Terms:", follow_up["prior_notes_block"])
            self.assertIn("- ClampRule:", follow_up["prior_notes_block"])

    def test_scoped_override_isolation_and_explicit_parsing(self) -> None:
        backend = lel.MockLosslessLatentBackend()
        with tempfile.TemporaryDirectory() as tmp:
            bridge = TwoRCGBridge(archive_root=Path(tmp) / "arch", vault_dir=Path(tmp) / "vault")
            bridge.register_glossary_term("Rate", "Global base rate per second.", backend=backend, scope_node_id="@rcg/global")
            bridge.register_glossary_term("Rate", "Mod-A burst multiplier.", backend=backend, scope_node_id="@rcg/mod_a")

            q_mod_a = bridge.attach_core_front_door_context("Compute Rate.", backend=backend, scope_node_id="@rcg/mod_a")
            q_mod_b = bridge.attach_core_front_door_context("Compute Rate.", backend=backend, scope_node_id="@rcg/mod_b")
            self.assertIn("Mod-A burst multiplier", q_mod_a["prior_notes_block"])
            self.assertIn("[scope: @rcg/mod_a]", q_mod_a["prior_notes_block"])
            self.assertIn("Global base rate per second", q_mod_b["prior_notes_block"])
            self.assertNotIn("Mod-A burst multiplier", q_mod_b["prior_notes_block"])
            self.assertEqual(bridge.epistemic.glossary_terms["rate"]["definition"], "Global base rate per second.")

            parsed = bridge.attach_core_front_door_context(
                "For billing_mode, Rate means 15 percent tax surcharge.",
                backend=backend,
                scope_node_id="@rcg/global",
            )
            self.assertTrue(any(r["scope"] == "@rcg/scope/billing_mode" and r["term"] == "Rate" for r in parsed["ingested_glossary"]))
            q_billing = bridge.attach_core_front_door_context("Use Rate.", backend=backend, scope_node_id="@rcg/scope/billing_mode")
            q_global = bridge.attach_core_front_door_context("Use Rate.", backend=backend, scope_node_id="@rcg/global")
            self.assertIn("15 percent tax surcharge", q_billing["prior_notes_block"])
            self.assertNotIn("15 percent tax surcharge", q_global["prior_notes_block"])

    def test_live_latent_handle_dedup_cache(self) -> None:
        backend = lel.MockLosslessLatentBackend()
        with tempfile.TemporaryDirectory() as tmp:
            bridge = TwoRCGBridge(archive_root=Path(tmp) / "arch", vault_dir=Path(tmp) / "vault")
            r1 = bridge.attach_core_front_door_context(
                "DEFINE CacheGuard: Enforce monotonic sequence IDs.",
                backend=backend,
            )
            self.assertTrue(r1["latent_ids"])
            enc_after_first = backend.counts["encode_batches"]

            r2 = bridge.attach_core_front_door_context(
                "DEFINE CacheGuard: Enforce monotonic sequence IDs.",
                backend=backend,
            )
            r3 = bridge.register_glossary_term(
                "CacheGuard",
                "Enforce monotonic sequence IDs.",
                backend=backend,
            )
            self.assertEqual(backend.counts["encode_batches"], enc_after_first)
            self.assertEqual(r2["latent_ids"], r1["latent_ids"])
            self.assertIn(r3["latent_id"], r1["latent_ids"])

    def test_canonical_e4b_certainty_and_dispute_labels(self) -> None:
        backend = lel.MockLosslessLatentBackend()
        with tempfile.TemporaryDirectory() as tmp:
            bridge = TwoRCGBridge(archive_root=Path(tmp) / "arch", vault_dir=Path(tmp) / "vault")
            specs = [
                ("node_found", "Foundational invariant for node_found.", 0.90, ""),
                ("node_work", "Working heuristic for node_work.", 0.65, ""),
                ("node_draft", "Draft guess for node_draft.", 0.35, "mismatch in boundary check"),
            ]
            for nid, defn, cert, dispute_reason in specs:
                bridge.translate_node_to_rcg2(
                    PlanPlanNodeSpec(
                        node_id=nid,
                        name=nid,
                        level=1,
                        designation="code (function)",
                        definition=defn,
                        certainty_u=cert,
                        verified_rung0=(cert >= 0.80),
                    ),
                    backend,
                )
                ep = bridge.epistemic.add_node(
                    node_id=nid,
                    title=nid,
                    summary=defn,
                    designation="node",
                    source_kind="lab_verified" if cert >= 0.80 else ("task_spec" if cert >= 0.50 else "hypothesis"),
                )
                ep.effective_certainty = cert
                if dispute_reason:
                    ep.flags["needs_reevaluation"] = dispute_reason

            fd = bridge.attach_core_front_door_context(
                "Inspect @rcg/node_found @rcg/node_work and @rcg/node_draft.",
                backend=backend,
                top_k=6,
            )
            blk = fd["prior_notes_block"]
            self.assertIn("- [node_found] (confidence: 0.90, foundational):", blk)
            self.assertIn("- [node_work] (confidence: 0.65, working note):", blk)
            self.assertIn(
                "- [node_draft] (confidence: 0.35, unverified draft, disputed — needs verification: mismatch in boundary check):",
                blk,
            )

    def test_idempotency_and_anti_pollution_stop_labels(self) -> None:
        backend = lel.MockLosslessLatentBackend()
        with tempfile.TemporaryDirectory() as tmp:
            bridge = TwoRCGBridge(archive_root=Path(tmp) / "arch", vault_dir=Path(tmp) / "vault")
            noisy = "\n".join([
                "Goal: Should not be ingested.",
                "Section: Should not be ingested.",
                "Example: Should not be ingested.",
                "URL: https://example.com/spec",
                "Defined Terms: Should not be ingested.",
                "Prior Notes: Should not be ingested.",
                "SafeGuard: Always validate non-empty payload.",
            ])
            fd1 = bridge.attach_core_front_door_context(noisy, backend=backend)
            self.assertEqual([r["term"] for r in fd1["ingested_glossary"]], ["SafeGuard"])

            fd2 = bridge.attach_core_front_door_context(fd1["enriched_text"], backend=backend)
            self.assertEqual(fd2["enriched_text"], fd1["enriched_text"])
            self.assertEqual(fd2["ingested_glossary"], [])
            self.assertEqual(fd2["enriched_text"].count("--- PRIOR NOTES & DEFINITIONS ---"), 1)
            for banned in ("goal", "section", "example", "url", "defined terms", "prior notes"):
                self.assertNotIn(banned, bridge.epistemic.glossary_terms)

    def test_end_to_end_m1_to_m3b_and_m3c_propagation(self) -> None:
        backend = _SpyMockBackend()
        with tempfile.TemporaryDirectory() as tmp:
            bridge = TwoRCGBridge(archive_root=Path(tmp) / "arch", vault_dir=Path(tmp) / "vault")
            m1 = M1InputAnalysisModule(section_size=240, local_depth=1, recurrent_steps=1)
            spec = (
                "DEFINE ClampPolicy: Clamp integer inputs cleanly into [0, 100].\n"
                "def clamp_rate(x: int) -> int:  # Apply ClampPolicy."
            )
            m1_res = m1.analyze(spec, backend, bridge)
            self.assertTrue(any(r["term"] == "ClampPolicy" and r.get("latent_id") for r in m1_res["registered_glossary_terms"]))

            node = OntologyNodeSpec(
                node_id="n_clamp",
                name="clamp_rate",
                kind="function",
                addr="0_1",
                level=1,
                in_file=True,
                super_node_id="root_0",
                summary="Apply ClampPolicy to clamp integer inputs.",
                signature="def clamp_rate(x: int) -> int:",
            )
            M3BTodoDepthPyramid(recurrent_steps=1).synthesize_node(node, backend, bridge)
            self.assertTrue(any("ClampPolicy" in p for p, _ in backend.generate_prompts))
            self.assertTrue(any("--- PRIOR NOTES & DEFINITIONS ---" in p for p, _ in backend.generate_prompts))

            art = M3CTestAuthorPyramid(max_retries=0, recurrent_steps=1).author_tests_for_node(
                "Author tests honoring ClampPolicy for clamp_rate.",
                node,
                backend=backend,
                bridge=bridge,
            )
            self.assertIn("ClampPolicy", art.front_door_glossary_hits)
            rcg_ee.assert_lexical_purity(art.test_code or "", context_label="m3c_tests")


if __name__ == "__main__":
    unittest.main()
