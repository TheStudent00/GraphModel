"""Unit and integration test suite for 3-Axis Mechanical Input Certainty (`rcg_input_certainty.py`)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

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
from Research.proto_graph_model.active_rcg_circuit import ActiveRCGCircuit  # noqa: E402
from Research.pyramid_graph_model.m3b_todo_depth_pyramid import M3BTodoDepthPyramid  # noqa: E402
from Research.pyramid_graph_model.per_node_lab_verifier import PerNodeLabVerifier  # noqa: E402
from Research.pyramid_graph_model.rcg_input_certainty import (
    compute_coverage_completeness_axis,
    compute_polarity_axis,
    compute_scope_applicability_axis,
    compute_temporal_freshness_axis,  # noqa: E402
    MultiAxisInputCertainty,
    compute_direct_empirical_axis,
    compute_directional_association_axis,
    compute_external_axiom_axis,
    evaluate_multi_axis_input_certainty,
    format_certainty_annotated_statement,
    infer_and_annotate_context_item,
    strip_certainty_header,
)
from Research.pyramid_graph_model.two_rcg_bridge import (  # noqa: E402
    PlanPlanNodeSpec,
    TwoRCGBridge,
)


class _FakeM4LabToolset:
    """Minimal deterministic M4 lab toolset for PerNodeLabVerifier integration tests."""

    def evaluate_and_enrich(
        self,
        code: str,
        *,
        base_tool_hook: Any,
        required_symbols: List[str],
        cycle_idx: int,
        target_symbols: List[str],
        worked_examples_by_symbol: Any = None,
    ) -> tuple[bool, str, Dict[str, Any]]:
        del required_symbols, target_symbols, worked_examples_by_symbol
        ok, report = base_tool_hook(code, [])
        return ok, report, {"mechanical_runs": [{"cycle": cycle_idx, "callable_profiles": [], "negative_constraints": []}]}

    def revise_beliefs(self, atoms: List[Any]) -> Dict[str, Any]:
        return {"selected": [getattr(a, "belief_id", "") for a in atoms]}


class RCGInputCertaintyTests(unittest.TestCase):
    """Verify deterministic 3-axis input certainty computation and pipeline wiring."""

    def test_01_direct_empirical_axis_tiers(self) -> None:
        self.assertEqual(compute_direct_empirical_axis("lab_counterexample"), (1.00, "PROVEN_OBSERVATION"))
        self.assertEqual(compute_direct_empirical_axis("failure_witness"), (1.00, "PROVEN_OBSERVATION"))
        self.assertEqual(compute_direct_empirical_axis("solver_refutation"), (1.00, "SOLVER_REFUTED"))
        self.assertEqual(compute_direct_empirical_axis("trimmed_tree_refutation"), (1.00, "SOLVER_REFUTED"))
        self.assertEqual(compute_direct_empirical_axis("solver_proven_solution"), (1.00, "PROVEN_OBSERVATION"))
        self.assertEqual(
            compute_direct_empirical_axis("callable_profile", passed_checks=4, total_checks=4),
            (0.96, "PROVEN_OBSERVATION"),
        )
        partial_u, partial_tier = compute_direct_empirical_axis("callable_profile", passed_checks=2, total_checks=4)
        self.assertEqual(partial_tier, "TESTED_PARTIAL")
        self.assertAlmostEqual(partial_u, 0.5, places=4)
        self.assertEqual(compute_direct_empirical_axis("negative_constraint"), (0.92, "SOLVER_REFUTED"))
        self.assertEqual(compute_direct_empirical_axis("m3a_diagnosis"), (0.30, "UNVERIFIED_HYPOTHESIS"))
        self.assertEqual(compute_direct_empirical_axis("unverified_context"), (0.28, "UNVERIFIED_HYPOTHESIS"))

    def test_02_directional_association_axis_1hop_2hop_and_falsified(self) -> None:
        circuit = ActiveRCGCircuit()
        circuit.register_node("focal", designation="node", certainty=0.5, status="pending")
        circuit.register_node("co_solved", designation="co_node", certainty=0.96, status="solved", metadata={"verified_rung0": True})
        circuit.register_node("mid", designation="node", certainty=0.55, status="pending")
        circuit.register_node("two_hop_solved", designation="node", certainty=0.95, status="solved")

        circuit.add_edge("focal", "co_solved", "co_node_of")
        u1, t1 = compute_directional_association_axis(circuit, "focal")
        self.assertEqual(t1, "1-HOP_VERIFIED_PREMISE")
        self.assertGreaterEqual(u1, 0.85)

        # 2-hop test without 1-hop solved neighbor
        circuit2 = ActiveRCGCircuit()
        circuit2.register_node("focal", designation="node", certainty=0.5, status="pending")
        circuit2.register_node("mid", designation="node", certainty=0.55, status="pending")
        circuit2.register_node("two_hop_solved", designation="node", certainty=0.95, status="solved")
        circuit2.add_edge("focal", "mid", "calls")
        circuit2.add_edge("mid", "two_hop_solved", "sub_node_of")
        u2, t2 = compute_directional_association_axis(circuit2, "focal")
        self.assertEqual(t2, "2-HOP_ANCHORED")
        self.assertLess(u2, u1)
        self.assertAlmostEqual(u2, round(0.95 * (0.82 ** 2), 4), places=4)

        # Falsified upstream drops sharply
        circuit2.register_node("bad_upstream", designation="node", certainty=0.2, status="falsified")
        circuit2.add_edge("bad_upstream", "focal", "falsifies")
        uf, tf = compute_directional_association_axis(circuit2, "focal")
        self.assertEqual(tf, "FALSIFIED_UPSTREAM")
        self.assertLessEqual(uf, 0.20)

        # Isolated unanchored
        u_iso, t_iso = compute_directional_association_axis(None, "focal")
        self.assertEqual((u_iso, t_iso), (0.20, "ISOLATED_UNANCHORED"))

    def test_03_external_axiom_axis_and_gain_separation(self) -> None:
        self.assertEqual(compute_external_axiom_axis("spec_axiom"), (1.00, "LOCKED_SPEC_AXIOM"))
        self.assertEqual(compute_external_axiom_axis("solver_proven_solution"), (1.00, "PROVABLE_SOLVER_SOLUTION"))
        self.assertEqual(compute_external_axiom_axis("stdlib_fact"), (0.98, "VERIFIED_STDLIB_FACT"))
        self.assertEqual(compute_external_axiom_axis("m3a_diagnosis"), (0.00, "NONE"))

        circuit = ActiveRCGCircuit()
        circuit.register_node("focal", designation="node", certainty=0.5, status="pending")
        circuit.register_node("co_ok", designation="co_node", certainty=0.96, status="solved", metadata={"verified_rung0": True})
        circuit.add_edge("focal", "co_ok", "co_node_of")

        c_lab = evaluate_multi_axis_input_certainty("lab_counterexample", focal_node_id="focal", circuit=circuit)
        c_ref = evaluate_multi_axis_input_certainty("solver_refutation", focal_node_id="focal", circuit=circuit)
        c_ax = evaluate_multi_axis_input_certainty("spec_axiom", focal_node_id="focal", circuit=circuit)
        c_co = evaluate_multi_axis_input_certainty("conode_contract", focal_node_id="focal", circuit=circuit)
        c_diag = evaluate_multi_axis_input_certainty("m3a_diagnosis", focal_node_id="focal", circuit=circuit)

        self.assertGreaterEqual(c_lab.attention_gain, 1.95)
        self.assertGreaterEqual(c_ref.attention_gain, 1.95)
        self.assertGreaterEqual(c_ax.attention_gain, 1.95)
        self.assertGreaterEqual(c_co.attention_gain, 1.35)
        self.assertLessEqual(c_co.attention_gain, 1.75)
        self.assertLessEqual(c_diag.attention_gain, 0.48)
        self.assertGreater(c_lab.attention_gain, c_co.attention_gain)
        self.assertGreater(c_co.attention_gain, c_diag.attention_gain)

    def test_04_zero_double_wrapping_strip_roundtrip_and_lexical_purity(self) -> None:
        raw = "ConcreteLabAssertionFailure: clamp(5, 0, 5) returned 0, expected 5"
        ann1, cert1 = infer_and_annotate_context_item(raw, focal_node_id="node::clamp")
        ann2, cert2 = infer_and_annotate_context_item(ann1, focal_node_id="node::clamp")
        self.assertEqual(ann1, ann2)
        self.assertEqual(ann1.count("[Verified failure (fix this bug — do not copy error output)]"), 1)
        self.assertNotIn("[CERTAINTY |", ann1)
        self.assertEqual(strip_certainty_header(ann1), raw)
        self.assertEqual(cert1.direct_tier, "PROVEN_OBSERVATION")
        self.assertEqual(cert2.direct_u, cert1.direct_u)
        rcg_ee.assert_lexical_purity(ann1, context_label="test_04_header")

        # Also verify format_certainty_annotated_statement strips prior header
        re_wrapped = format_certainty_annotated_statement(ann1, cert1)
        self.assertEqual(re_wrapped, ann1)

    def test_05_two_rcg_bridge_annotation_and_context_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bridge = TwoRCGBridge(Path(tmpdir) / "arch", Path(tmpdir) / "vault")
            backend = lel.MockLosslessLatentBackend()
            spec = PlanPlanNodeSpec(
                node_id="node::is_valid",
                name="is_valid",
                designation="code (function)",
                level=1,
                super_node_id="super::root",
                contract_signature="def is_valid(x: int) -> bool:",
                definition="Return True iff x > 0.",
                verified_rung0=True,
                certainty_u=0.98,
            )
            root = PlanPlanNodeSpec(
                node_id="super::root",
                name="root",
                designation="grouping",
                level=0,
                super_node_id=None,
                sub_node_ids=["node::is_valid"],
                in_file=False,
            )
            bridge.write_rcg1_planplan_tree([root, spec])
            bridge.translate_node_to_rcg2(root, backend)
            bridge.translate_node_to_rcg2(spec, backend)

            ann, cert = bridge.annotate_rcg_statement("M3ADiagnosis: guess x >= 0", "node::is_valid")
            self.assertIn("[Unverified note (rough hint only)]", ann)
            self.assertEqual(cert.direct_tier, "UNVERIFIED_HYPOTHESIS")
            self.assertAlmostEqual(cert.direct_u, 0.30)
            self.assertLessEqual(cert.attention_gain, 0.48)

            ctx = bridge.build_active_rcg2_context(["node::is_valid"], backend)
            self.assertFalse(ctx["prose_leaked"])
            self.assertEqual(len(ctx["headers"]), 1)
            self.assertIn("multi_axis_certainty", ctx["headers"][0])
            self.assertEqual(ctx["headers"][0]["multi_axis_certainty"]["direct_tier"], "PROVEN_OBSERVATION")

    def test_06_m3b_sections_synthesize_and_focal_3d_integration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bridge = TwoRCGBridge(Path(tmpdir) / "arch", Path(tmpdir) / "vault")
            backend = lel.MockLosslessLatentBackend()
            node = PlanPlanNodeSpec(
                node_id="node::in_range",
                name="in_range",
                designation="node",
                level=1,
                super_node_id=None,
                contract_signature="def in_range(val: int, lo: int, hi: int) -> bool:",
                definition="Return True iff lo <= val <= hi.",
                certainty_u=0.65,
            )
            bridge.circuit.register_node("node::in_range", designation="node", certainty=0.5)
            bridge.circuit.register_node(
                "node::helper", designation="co_node", certainty=0.96, status="solved", metadata={"verified_rung0": True}
            )
            bridge.circuit.add_edge("node::in_range", "node::helper", "co_node_of")

            m3b = M3BTodoDepthPyramid()
            _, sections = m3b.build_candidate_context_sections(
                node,
                bridge,
                extra_context_sections=["SPEC_AXIOM: bounds are inclusive (lo <= val <= hi)"],
                one_hop_conode_stubs=["def helper(x: int) -> int: ..."],
                failure_witnesses=["in_range(5, 0, 5) returned False, expected True"],
            )
            self.assertTrue(any("[Verified failure (fix this bug — do not copy error output)]" in s and "FailureWitness" in s for s in sections))
            self.assertTrue(any("[Verified test result]" in s and "SPEC_AXIOM" in s for s in sections))
            self.assertTrue(
                any("[Partially verified result]" in s and ("related_signature" in s or "co_node_stub" in s) for s in sections)
            )
            _, ax_cert = infer_and_annotate_context_item("SPEC_AXIOM: bounds are inclusive (lo <= val <= hi)", focal_node_id="node::in_range", circuit=bridge.circuit)
            self.assertEqual(ax_cert.axiom_tier, "LOCKED_SPEC_AXIOM")
            _, co_cert = infer_and_annotate_context_item("related_signature (in_range): def helper(x: int) -> int: ...", focal_node_id="node::in_range", circuit=bridge.circuit)
            self.assertEqual(co_cert.assoc_tier, "1-HOP_VERIFIED_PREMISE")

            # Verify synthesize_node respects strip_certainty_header for spec_ctx_items
            syn = m3b.synthesize_node(
                node,
                backend,
                bridge,
                extra_context_sections=["SPEC_AXIOM: bounds are inclusive (lo <= val <= hi)"],
                failure_witnesses=["in_range(5, 0, 5) returned False, expected True"],
            )
            self.assertIsNotNone(syn.code)

            # Verify run_focal_line_3d_debug_pyramid orders DIRECT=1.00 before DIRECT=0.30 M3ADiagnosis
            observed_evidence: List[List[str]] = []

            def _hook(**kwargs: Any) -> str:
                observed_evidence.append(list(kwargs["evidence_items"]))
                if "<" in kwargs["line_src"] and "lo" in kwargs["line_src"]:
                    return "REPLACE_LINE: return lo <= val <= hi"
                return "NO_OP"

            buggy = "def in_range(val: int, lo: int, hi: int) -> bool:\n    return lo < val < hi\n"
            res = m3b.run_focal_line_3d_debug_pyramid(
                node,
                buggy,
                [
                    "M3ADiagnosis: maybe check hi - 1",
                    "ConcreteLabAssertionFailure: in_range(5, 0, 5) returned False expected True",
                ],
                backend,
                bridge,
                line_delta_hook=_hook,
            )
            self.assertTrue(observed_evidence)
            first_ev = observed_evidence[0]
            self.assertIn("[Verified failure (fix this bug — do not copy error output)]", first_ev[0])
            self.assertIn("ConcreteLabAssertionFailure", first_ev[0])
            self.assertIn("[Contract from related helper]", first_ev[-1])
            self.assertIn("M3ADiagnosis", first_ev[-1])
            _, diag_cert = infer_and_annotate_context_item("M3ADiagnosis: maybe check hi - 1", focal_node_id="node::in_range", circuit=bridge.circuit)
            self.assertEqual(diag_cert.direct_tier, "UNVERIFIED_HYPOTHESIS")
            self.assertAlmostEqual(diag_cert.direct_u, 0.30)
            self.assertIn("lo <= val <= hi", res.repaired_code)

    def test_07_per_node_lab_verifier_separates_lab_mismatch_and_m3a_diagnosis(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bridge = TwoRCGBridge(Path(tmpdir) / "arch", Path(tmpdir) / "vault")
            backend = lel.MockLosslessLatentBackend()
            node = PlanPlanNodeSpec(
                node_id="node::clamp_hi",
                name="clamp_hi",
                designation="node",
                level=1,
                super_node_id=None,
                contract_signature="def clamp_hi(x: int, hi: int) -> int:",
                definition="Return x if x <= hi else hi.",
                certainty_u=0.5,
            )
            captured_ev: List[List[str]] = []

            class _SpyM3B(M3BTodoDepthPyramid):
                def synthesize_node(self, *args: Any, **kwargs: Any) -> Any:
                    res = super().synthesize_node(*args, **kwargs)
                    res.code = "def clamp_hi(x: int, hi: int) -> int:\n    return x if x < hi else 0\n"
                    return res

                def run_focal_line_3d_debug_pyramid(self, n: Any, buggy: str, ev_items: Any, *args: Any, **kwargs: Any) -> Any:
                    captured_ev.append(list(ev_items))
                    res = super().run_focal_line_3d_debug_pyramid(
                        n,
                        buggy,
                        ev_items,
                        *args,
                        line_delta_hook=lambda **kw: (
                            "REPLACE_LINE: _step_1 = hi"
                            if kw["line_src"].strip() == "_step_1 = 0"
                            else (
                                "REPLACE_LINE: return x if x <= hi else hi"
                                if "else 0" in kw["line_src"]
                                else "NO_OP"
                            )
                        ),
                        **kwargs,
                    )
                    return res

            class _FakeM3A:
                _nodes: Dict[str, Any] = {"node::clamp_hi": True}
                rcg_circuit: ActiveRCGCircuit = ActiveRCGCircuit()

                def diagnose_node_failure_pyramid(self, **kwargs: Any) -> Any:
                    del kwargs
                    class _Diag:
                        round_idx = 1
                        root_cause = "guessed wrong operator"
                        co_node_contract_alignment = "aligned"
                        negative_constraint_id = "neg::diag::clamp_hi::1"
                        requires_structural_resplit = False
                    return _Diag()

            def _checks(code_str: str) -> tuple[bool, str]:
                ns: Dict[str, Any] = {}
                exec(code_str, ns, ns)
                fn = ns["clamp_hi"]
                if fn(5, 5) != 5:
                    return False, "AssertionError: clamp_hi(5, 5) != 5"
                return True, "PASS 1/1"

            verifier = PerNodeLabVerifier()
            out = verifier.verify_and_repair_node(
                node,
                "def clamp_hi(x: int, hi: int) -> int:\n    return x if x < hi else 0\n",
                "",
                _checks,
                backend=backend,
                bridge=bridge,
                m3a_engine=_FakeM3A(),
                m3b_engine=_SpyM3B(),
                m4_lab_toolset=_FakeM4LabToolset(),
                max_repair_rounds=2,
            )
            self.assertTrue(out.passed)
            self.assertTrue(captured_ev)
            ev = captured_ev[0]
            # ConcreteLabAssertionFailure must carry Verified failure label and precede M3ADiagnosis Unverified note
            self.assertIn("[Verified failure (fix this bug — do not copy error output)]", ev[0])
            self.assertIn("ConcreteLabAssertionFailure", ev[0])
            diag_items = [s for s in ev if "M3ADiagnosis" in s]
            self.assertTrue(diag_items)
            self.assertTrue(all("[Unverified note (rough hint only)]" in s for s in diag_items))
            # LabMismatch NegativeConstraint should NOT contain M3ADiagnosis text
            lab_ncs = [s for s in ev if "NegativeConstraint: LabMismatch:" in s]
            self.assertTrue(lab_ncs)
            self.assertFalse(any("guessed wrong operator" in s for s in lab_ncs))


    def test_08_scope_applicability_override_damps_stdlib_attractor(self) -> None:
        s_u, s_tier = compute_scope_applicability_axis(
            "stdlib_fact",
            "isinstance(True, int) is True and True == 1",
            active_contract_text="def count_ints(xs): # local contract: bool distinct from int; True == 1 -> False; exclude_bool",
        )
        self.assertEqual(s_tier, "LOCAL_CONTRACT_OVERRIDDEN")
        self.assertAlmostEqual(s_u, 0.12)
        ann, cert = infer_and_annotate_context_item(
            "stdlib_fact: isinstance(True, int) is True and True == 1",
            focal_node_id="node::count_ints",
            default_source_kind="stdlib_fact",
            active_contract_text="bool distinct from int; True == 1 -> False; exclude_bool",
        )
        self.assertEqual(cert.scope_tier, "LOCAL_CONTRACT_OVERRIDDEN")
        self.assertLessEqual(cert.composite_u, 0.22)
        self.assertLessEqual(cert.attention_gain, 0.32)
        self.assertIn("[Note (overridden by local rule — do not apply here)]", ann)

    def test_09_coverage_completeness_collapsed_vs_consistent_sparse(self) -> None:
        c_hi, t_hi = compute_coverage_completeness_axis(
            "callable_profile",
            passed_checks=500,
            total_checks=500,
            pool_size=500,
            boundary_categories_covered=5,
        )
        c_lo, t_lo = compute_coverage_completeness_axis(
            "partial_sub_node",
            passed_checks=4,
            total_checks=4,
        )
        self.assertEqual(t_hi, "VERSION_SPACE_COLLAPSED")
        self.assertAlmostEqual(c_hi, 0.96)
        self.assertEqual(t_lo, "CONSISTENT_SPARSE")
        self.assertAlmostEqual(c_lo, 0.35)
        _, cert_hi = infer_and_annotate_context_item(
            'CallableProfile (f): {"pool_passed": 500, "pool_total": 500, "boundary_categories": 5}',
            focal_node_id="node::f",
        )
        _, cert_lo = infer_and_annotate_context_item(
            'PartialSubNode (f): {"passed": 4, "total": 4}',
            focal_node_id="node::f",
        )
        self.assertGreaterEqual(cert_hi.attention_gain, 1.95)
        self.assertLessEqual(cert_lo.attention_gain, 1.45)

    def test_10_polarity_hard_veto_and_error_token_guidance(self) -> None:
        p_veto, t_veto = compute_polarity_axis("solver_refutation", "SolverRefutation: bad x.upper()")
        p_pos, t_pos = compute_polarity_axis("spec_axiom", "SPEC_AXIOM: x.lower()")
        self.assertEqual(t_veto, "HARD_VETO_ONLY")
        self.assertEqual(p_veto, -1.0)
        self.assertEqual(t_pos, "CONSTRUCTIVE_PRESCRIPTION")
        self.assertEqual(p_pos, 1.0)
        ann, cert = infer_and_annotate_context_item(
            "SolverRefutation: x.upper() fails boundary",
            focal_node_id="node::norm",
        )
        self.assertEqual(cert.polarity_tier, "HARD_VETO_ONLY")
        self.assertIn("do not copy error tokens", cert.action_directive.lower())
        self.assertIn("[Verified failure (fix this bug — do not copy error output)]", ann)

    def test_11_temporal_freshness_git_commit_and_stale_conode(self) -> None:
        circ = ActiveRCGCircuit()
        circ.register_node("node::render", designation="node", certainty=0.5, status="pending")
        circ.register_node(
            "co::stale_fmt",
            designation="co_node",
            certainty=0.95,
            status="solved",
            metadata={"verified_commit_sha": "sha1", "contract_mutated_since_verify": True},
        )
        f_stale, t_stale = compute_temporal_freshness_axis(
            evidence_commit_sha="sha1",
            current_commit_sha="sha2",
            circuit=circ,
            source_node_id="co::stale_fmt",
        )
        f_prior, t_prior = compute_temporal_freshness_axis(
            evidence_commit_sha="sha1",
            current_commit_sha="sha2",
        )
        f_fresh, t_fresh = compute_temporal_freshness_axis(
            evidence_commit_sha="sha2",
            current_commit_sha="sha2",
        )
        self.assertEqual((f_stale, t_stale), (0.32, "STALE_UPSTREAM_CONTRACT_CHANGED"))
        self.assertEqual((f_prior, t_prior), (0.78, "PRIOR_COMMIT_UNMUTATED"))
        self.assertEqual((f_fresh, t_fresh), (1.00, "FRESH_CURRENT_EPOCH"))
        _, cert_stale = infer_and_annotate_context_item(
            'co_node_stub (render): [STALE_UPSTREAM] {"source_node_id": "co::stale_fmt", "verified_commit_sha": "sha1"}',
            focal_node_id="node::render",
            circuit=circ,
            current_commit_sha="sha2",
        )
        self.assertEqual(cert_stale.freshness_tier, "STALE_UPSTREAM_CONTRACT_CHANGED")
        self.assertIn("needs_reevaluation", cert_stale.action_directive)
        self.assertLessEqual(cert_stale.attention_gain, 0.55)

if __name__ == "__main__":
    unittest.main()
