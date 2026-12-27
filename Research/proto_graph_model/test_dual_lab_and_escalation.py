"""Colab unit & integration tests for Proto-GraphModel v0.1 Track 1B:
  - DualModeLab (oracle_differential + Automated Input Quality Gate + oracle_free Property-Based Testing)
  - CallGraphHarvester (top-down multi-function trace harvesting + held-out exclusion + restoration)
  - TeacherEscalationHook (distinguishing witness + Oracle, FileQueueHuman, and FlagshipCallback backends)

Always resolves files relative to Path(__file__).resolve().parent for Colab tower-submit compatibility.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

_THIS_DIR = Path(__file__).resolve().parent
_RESEARCH_DIR = _THIS_DIR.parent
for _p in (str(_RESEARCH_DIR.parent), str(_RESEARCH_DIR), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dual_mode_lab import DualModeLab, PropertySpec, audit_generated_pool  # noqa: E402
from call_graph_harvester import CallGraphHarvester  # noqa: E402
from teacher_escalation import (  # noqa: E402
    EscalationRequest,
    EscalationResponse,
    FileQueueHumanBackend,
    FlagshipCallbackBackend,
    OracleTestTeacherBackend,
    TeacherEscalationHook,
    find_distinguishing_witness,
)


class TestDualLabAndEscalation(unittest.TestCase):
    def test_1_automated_input_quality_gate(self) -> None:
        train_seeds = [
            {"inputs": {"cols": ["a", "b"], "colwidth": 4, "spacing": 2}, "output": " a    b  ", "origin": "train_seed"},
            {"inputs": {"cols": ["xx", "yy"], "colwidth": 6, "spacing": 1}, "output": "  xx    yy  ", "origin": "train_seed"},
        ]
        heldout_io = [
            {"inputs": {"cols": ["leak"], "colwidth": 5, "spacing": 2}, "output": "leak "},
        ]
        # Polluted pool simulating type-junk, empty flood, and a held-out leak
        polluted_pool = list(train_seeds) + [
            {"inputs": {"cols": {}, "colwidth": None, "spacing": False}, "output": "", "origin": "generated"},
            {"inputs": {"cols": {"__type__": "set", "items": []}, "colwidth": {}, "spacing": 0}, "output": "", "origin": "generated"},
            {"inputs": {"cols": "not_a_list", "colwidth": -1, "spacing": 1}, "output": "", "origin": "generated"},
            {"inputs": {"cols": ["leak"], "colwidth": 5, "spacing": 2}, "output": "leak ", "origin": "generated"},
        ]
        bad_report = audit_generated_pool(
            polluted_pool,
            train_seeds=train_seeds,
            heldout_io=heldout_io,
            signature="def formatstring(cols, colwidth=20, spacing=6):",
        )
        self.assertFalse(bad_report.passed)
        self.assertFalse(bad_report.disjoint_from_heldout)
        self.assertEqual(bad_report.heldout_overlap_count, 1)
        self.assertGreater(bad_report.type_mismatch_pct, 50.0)
        self.assertGreater(bad_report.empty_out_pct, 50.0)
        alert_str = " | ".join(bad_report.alerts)
        self.assertIn("heldout_leakage", alert_str)
        self.assertIn("type_mismatch_exceeded", alert_str)
        self.assertIn("empty_output_flooding", alert_str)

        # Clean domain-faithful pool
        clean_pool = list(train_seeds) + [
            {"inputs": {"cols": ["hi", "ok"], "colwidth": 4, "spacing": 2}, "output": " hi    ok ", "origin": "generated"},
            {"inputs": {"cols": ["cat", "dog"], "colwidth": 5, "spacing": 3}, "output": " cat    dog ", "origin": "generated"},
            {"inputs": {"cols": ["1", "2", "3"], "colwidth": 3, "spacing": 1}, "output": " 1   2   3 ", "origin": "generated"},
        ]
        good_report = audit_generated_pool(
            clean_pool,
            train_seeds=train_seeds,
            heldout_io=heldout_io,
            signature="def formatstring(cols, colwidth=20, spacing=6):",
        )
        self.assertTrue(good_report.passed, f"Expected clean pool to pass, got alerts={good_report.alerts}")
        self.assertEqual(good_report.alerts, [])
        self.assertTrue(good_report.disjoint_from_heldout)

        # DualModeLab oracle_differential enforces hard rejection on held-out leakage
        lab = DualModeLab()
        good_code = "def formatstring(cols, colwidth=20, spacing=6):\n    return (' ' * spacing).join(c.center(colwidth) for c in cols)\n"
        with self.assertRaises(ValueError):
            lab.verify_oracle_differential(
                code=good_code,
                fn_name="formatstring",
                pool_cases=polluted_pool,
                train_seeds=train_seeds,
                heldout_io=heldout_io,
                signature="def formatstring(cols, colwidth=20, spacing=6):",
                enforce_quality_gate=True,
            )

    def test_2_dual_mode_lab_oracle_free_property_based(self) -> None:
        # 4 user seeds where all input items are already unique and lowercase
        rung0_anchors = [
            {"inputs": {"items": ["b", "a"]}, "output": ["a", "b"], "origin": "train_seed"},
            {"inputs": {"items": ["z", "m", "c"]}, "output": ["c", "m", "z"], "origin": "train_seed"},
            {"inputs": {"items": ["delta"]}, "output": ["delta"], "origin": "train_seed"},
            {"inputs": {"items": ["x", "y"]}, "output": ["x", "y"], "origin": "train_seed"},
        ]
        # Executable properties checked with ZERO reference implementation:
        # 1. Output is a sorted list of lowercase strings with no duplicates
        # 2. Every stripped non-empty lowercase input appears in output
        props = [
            PropertySpec(
                name="sorted_unique_lowercase",
                check_fn_code=(
                    "def check(inputs, output):\n"
                    "    if not isinstance(output, list):\n"
                    "        return False\n"
                    "    return output == sorted(set(output)) and all(isinstance(s, str) and s == s.strip().lower() and s != '' for s in output)\n"
                ),
                certainty_rung=1,
            ),
            PropertySpec(
                name="preserves_normalized_members",
                check_fn_code=(
                    "def check(inputs, output):\n"
                    "    expected_set = {s.strip().lower() for s in inputs['items'] if s.strip()}\n"
                    "    return set(output) == expected_set\n"
                ),
                certainty_rung=1,
            ),
        ]

        # Subtle buggy candidate: passes all 4 Rung 0 seeds, but forgets strip/lower/dedup!
        buggy_code = "def normalize_tags(items):\n    return sorted(items)\n"
        # Clean correct implementation
        correct_code = (
            "def normalize_tags(items):\n"
            "    return sorted({s.strip().lower() for s in items if s.strip()})\n"
        )

        lab = DualModeLab()
        buggy_res = lab.verify_oracle_free(
            code=buggy_code,
            fn_name="normalize_tags",
            rung0_anchors=rung0_anchors,
            properties=props,
            signature="def normalize_tags(items: list[str]) -> list[str]:",
            num_generated_inputs=100,
            rng_seed=42,
        )
        # All 4 anchors pass, yet property-based testing over 100 generated inputs catches the bug!
        self.assertEqual(buggy_res.anchor_failures, [])
        self.assertFalse(buggy_res.full_pass)
        self.assertGreater(len(buggy_res.property_failures), 0)
        self.assertEqual(buggy_res.mode, "oracle_free")

        # Correct implementation passes 100% of anchors, properties, and integration snippets!
        clean_res = lab.verify_oracle_free(
            code=correct_code,
            fn_name="normalize_tags",
            rung0_anchors=rung0_anchors,
            properties=props,
            signature="def normalize_tags(items: list[str]) -> list[str]:",
            num_generated_inputs=100,
            rng_seed=42,
            integration_snippets=[
                "assert normalize_tags(['  Alpha ', 'alpha', '', 'Beta']) == ['alpha', 'beta']",
            ],
        )
        self.assertTrue(clean_res.full_pass, f"Expected full pass, failures={clean_res.sample_failures}")
        self.assertEqual(clean_res.crash_rate, 0.0)
        self.assertEqual(clean_res.property_failures, [])
        self.assertEqual(clean_res.integration_failures, [])

    def test_3_call_graph_harvester_three_function_cluster(self) -> None:
        cluster_src = (
            "def clean_label(text):\n"
            "    return ' '.join(text.strip().split()).lower()\n\n"
            "def pad_column(text, width=8):\n"
            "    cleaned = clean_label(text)\n"
            "    return cleaned.ljust(width)\n\n"
            "def format_report(headers, width=8):\n"
            "    prefix = clean_label('REPORT')\n"
            "    cells = [pad_column(h, width) for h in headers]\n"
            "    return prefix + ': ' + ' | '.join(cells)\n"
        )
        ns: Dict[str, Any] = {"__builtins__": __builtins__}
        exec(compile(cluster_src, "<cluster>", "exec"), ns, ns)
        orig_clean = ns["clean_label"]
        orig_pad = ns["pad_column"]

        super_inputs = [
            {"headers": ["  Alpha  ", "Beta"], "width": 8},
            {"headers": ["  Alpha  ", "Gamma  Delta"], "width": 10},
            {"headers": ["HeldOutSecret", "Item"], "width": 8},
            {"headers": ["One", "Two", "Three"], "width": 6},
        ]
        # Exclude a held-out sub-node input explicitly to prove zero leakage
        exclude_by_node = {
            "clean_label": [{"text": "HeldOutSecret"}],
            "pad_column": [{"text": "HeldOutSecret", "width": 8}],
        }

        harvester = CallGraphHarvester()
        res = harvester.harvest_from_namespace(
            ns,
            super_node_name="format_report",
            sub_node_names=["clean_label", "pad_column"],
            super_inputs=super_inputs,
            exclude_keys_by_node=exclude_by_node,
        )

        # Guarantee original namespace callables were cleanly restored in finally!
        self.assertIs(ns["clean_label"], orig_clean)
        self.assertIs(ns["pad_column"], orig_pad)
        self.assertEqual(res.super_errors, 0)
        self.assertEqual(res.super_inputs_run, 4)

        # Verify exact call edges (including nested pad_column -> clean_label!)
        self.assertEqual(res.call_edges.get("format_report->clean_label"), 4)
        self.assertEqual(res.call_edges.get("format_report->pad_column"), 9)
        self.assertEqual(res.call_edges.get("pad_column->clean_label"), 9)
        self.assertEqual(len(res.call_edge_records), 3)

        # Verify deduplication and strict held-out exclusion
        clean_pool = res.sub_node_pools["clean_label"]
        pad_pool = res.sub_node_pools["pad_column"]
        self.assertEqual(clean_pool.excluded_heldout_hits, 1)
        self.assertEqual(pad_pool.excluded_heldout_hits, 1)
        self.assertFalse(any(t["inputs"].get("text") == "HeldOutSecret" for t in clean_pool.traces))
        self.assertFalse(any(t["inputs"].get("text") == "HeldOutSecret" for t in pad_pool.traces))
        # Verify deduplication ("  Alpha  " appeared twice with same clean_label input!)
        self.assertLess(clean_pool.deduped_count, clean_pool.total_calls_observed)
        self.assertGreaterEqual(pad_pool.deduped_count, 5)

    def test_4_distinguishing_witness_and_teacher_backends(self) -> None:
        # Both candidates pass all 4 positive seeds, but disagree on negative/boundary inputs!
        rung0_seeds = [
            {"inputs": {"x": 2, "limit": 10}, "output": 2, "origin": "train_seed"},
            {"inputs": {"x": 5, "limit": 10}, "output": 5, "origin": "train_seed"},
            {"inputs": {"x": 12, "limit": 10}, "output": 10, "origin": "train_seed"},
            {"inputs": {"x": 0, "limit": 5}, "output": 0, "origin": "train_seed"},
        ]
        # True behavior: clamp to [0, limit]
        cand_a = "def clamp_nonneg(x, limit):\n    return max(0, min(x, limit))\n"
        # Buggy rival: forgets lower bound at 0!
        cand_b = "def clamp_nonneg(x, limit):\n    return min(x, limit)\n"

        def true_ref(x: int, limit: int) -> int:
            return max(0, min(x, limit))

        # 4A. Distinguishing witness + OracleTestTeacherBackend resolves in 1 query!
        oracle_backend = OracleTestTeacherBackend(true_ref)
        hook = TeacherEscalationHook(oracle_backend)
        witness, req, resp, winner = hook.disambiguate_candidates(
            node_id="node::clamp_nonneg",
            signature="def clamp_nonneg(x: int, limit: int) -> int:",
            fn_name="clamp_nonneg",
            cand_a_code=cand_a,
            cand_b_code=cand_b,
            rung0_examples=rung0_seeds,
            input_candidates=[
                {"x": 3, "limit": 10},
                {"x": -5, "limit": 10},
                {"x": -99999, "limit": 100000},
            ],
        )
        self.assertTrue(witness.found)
        self.assertEqual(witness.witness_input, {"x": -5, "limit": 10})  # picked smallest witness!
        self.assertIsNotNone(req)
        self.assertIsNotNone(resp)
        assert resp is not None
        self.assertTrue(resp.resolved)
        self.assertEqual(oracle_backend.queries_used, 1)
        self.assertEqual(winner, "cand_a")

        # 4B. FileQueueHumanBackend persistence & round-trip
        with tempfile.TemporaryDirectory() as tmpdir:
            human_backend = FileQueueHumanBackend(tmpdir)
            human_hook = TeacherEscalationHook(human_backend)
            w2, req2, resp_pending, win_pending = human_hook.disambiguate_candidates(
                node_id="node::clamp_nonneg",
                signature="def clamp_nonneg(x: int, limit: int) -> int:",
                fn_name="clamp_nonneg",
                cand_a_code=cand_a,
                cand_b_code=cand_b,
                rung0_examples=rung0_seeds,
                input_candidates=[{"x": -1, "limit": 5}],
            )
            self.assertTrue(w2.found)
            assert req2 is not None and resp_pending is not None
            self.assertFalse(resp_pending.resolved)
            self.assertEqual(resp_pending.source, "deferred")
            self.assertIsNone(win_pending)
            self.assertTrue((Path(tmpdir) / f"{req2.request_id}.request.json").exists())
            self.assertTrue((Path(tmpdir) / f"{req2.request_id}.prompt.md").exists())

            # Human (@dee) writes answer -> next handle resolves cleanly!
            human_backend.write_human_response(
                req2.request_id,
                EscalationResponse(
                    request_id=req2.request_id,
                    resolved=True,
                    selected_output=0,
                    notes="Clamp negatives to 0",
                    source="human_dee",
                ),
            )
            resp_done = human_backend.handle(req2)
            self.assertTrue(resp_done.resolved)
            self.assertEqual(resp_done.source, "human_dee")
            self.assertEqual(resp_done.selected_output, 0)

        # 4C. FlagshipCallbackBackend automatically gates synthesized examples via Input Quality Gate
        def good_flagship(r: EscalationRequest) -> EscalationResponse:
            return EscalationResponse(
                request_id=r.request_id,
                resolved=True,
                synthesized_examples=[
                    {"inputs": {"x": -3, "limit": 7}, "output": 0, "origin": "flagship"},
                    {"inputs": {"x": 8, "limit": 5}, "output": 5, "origin": "flagship"},
                ],
                source="flagship_hydrogen",
            )

        def bad_flagship(r: EscalationRequest) -> EscalationResponse:
            return EscalationResponse(
                request_id=r.request_id,
                resolved=True,
                synthesized_examples=[
                    {"inputs": {"x": "not_an_int", "limit": False}, "output": None, "origin": "flagship"},
                ],
                source="flagship_hydrogen",
            )

        good_hook = TeacherEscalationHook(FlagshipCallbackBackend(callback_fn=good_flagship))
        _, r_ok = good_hook.request_example_synthesis(
            node_id="node::clamp_nonneg",
            signature="def clamp_nonneg(x: int, limit: int) -> int:",
            prompt_summary="Need negative boundary examples",
            existing_rung0_examples=rung0_seeds,
        )
        self.assertTrue(r_ok.resolved)
        self.assertEqual(len(r_ok.synthesized_examples), 2)

        bad_hook = TeacherEscalationHook(FlagshipCallbackBackend(callback_fn=bad_flagship))
        _, r_bad = bad_hook.request_example_synthesis(
            node_id="node::clamp_nonneg",
            signature="def clamp_nonneg(x: int, limit: int) -> int:",
            prompt_summary="Need negative boundary examples",
            existing_rung0_examples=rung0_seeds,
        )
        self.assertFalse(r_bad.resolved)
        self.assertIn("QualityGateRejected", r_bad.notes)


if __name__ == "__main__":
    unittest.main(verbosity=2)
