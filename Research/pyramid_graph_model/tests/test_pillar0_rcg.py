"""Comprehensive unit, Turn-9, cross-pillar, and hygiene tests for Pillar 0 (`rcg`)."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pytest

_TESTS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
_PGM_DIR = _TESTS_DIR.parent
_RESEARCH_DIR = _PGM_DIR.parent
_REPO_ROOT = _RESEARCH_DIR.parent
_DEFAULT_DEPS = Path(
    os.environ.get("GRAPHMODEL_DEPS_DIR", "").strip()
    or str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs")
)
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_PGM_DIR), str(_DEFAULT_DEPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import latent_engine_lossless as lel  # noqa: E402
import rcg_epistemic_engine as rcg_ee  # noqa: E402
from Research.pyramid_graph_model import protocol, rcg  # noqa: E402
from Research.pyramid_graph_model.protocol import (  # noqa: E402
    ETA_FIREWALL_VIOLATION,
    UNREGISTERED_RCG_REF,
    MindLogisticsBus,
    ReferenceOnlyViolationError,
    assert_reference_only_envelope,
    audit_envelope_transcript,
    build_reference_envelope,
    dereference_envelope_bundle,
)
from Research.pyramid_graph_model.rcg import (  # noqa: E402
    EXTENDED_EDGE_TYPES,
    VALID_DESIGNATIONS,
    VALID_EDGE_TYPES,
    VALID_STATUSES,
    ActiveRCGCircuit,
    BeliefAtom,
    ConnectorBinding,
    ConnectorOperatorHook,
    EdgeRecord,
    MaxSATRevisionResult,
    ModuleConflictReport,
    MultiAxisInputCertainty,
    PlanPlanNodeSpec,
    RCGConnector,
    RCGConnectorRegistry,
    TriCoupledState,
    TwoRCGBridge,
    WarmHeader,
    annotate_slot_certainty_directive,
    archive_falsified_node,
    build_active_rcg2_context,
    build_conflict_reports,
    canonical_rcg_uri,
    certainty_to_attention_gain,
    compute_coverage_completeness_axis,
    compute_direct_empirical_axis,
    compute_directional_association_axis,
    compute_external_axiom_axis,
    compute_key_sig64,
    compute_kv_attention_gains,
    compute_polarity_axis,
    compute_rung_and_inertia,
    compute_scope_applicability_axis,
    compute_stepping_sine_continuum,
    compute_temporal_freshness_axis,
    continuum_derivative,
    continuous_stiffness_weight,
    cosine_sim,
    deterministic_sig64,
    escalate_rung1_premise_reevaluation,
    evaluate_multi_axis_input_certainty,
    format_certainty_annotated_statement,
    format_certainty_structured_header,
    import_from_active_circuit,
    infer_and_annotate_context_item,
    is_non_crashing_value_mismatch,
    plain_english_reliability_label,
    project_to_active_circuit,
    read_falsified_archive,
    record_m3b_vs_m3c_conflict,
    relax_rung2_structural_box,
    revise_stratified_beliefs,
    rung_band_from_certainty,
    rung_band_from_u,
    solve_with_stratified_assumptions,
    stepping_certainty_continuum,
    strip_certainty_header,
    tri_coupled_certainty,
)
from Research.pyramid_graph_model.rcg.node import _strip_prior_notes_header  # noqa: E402


# ---------------------------------------------------------------------------
# 48-Layer Mock KV Backend (Preserves encode/mix counts and live handles)
# ---------------------------------------------------------------------------


class Mock48LayerKVBackend(lel.MockLosslessLatentBackend):
    """48-layer mock KV backend wrapping MockLosslessLatentBackend with kv_layers=48."""

    def encode_batch(self, items: List[Dict[str, Any]], max_vecs: int = 0) -> List[Any]:
        handles = super().encode_batch(items, max_vecs=max_vecs)
        for h in handles:
            h.kv_layers = 48
        return handles

    def mix_batch(self, ops: List[Dict[str, Any]]) -> List[Any]:
        handles = super().mix_batch(ops)
        for h in handles:
            h.kv_layers = 48
        return handles


# ---------------------------------------------------------------------------
# 1. Packaging, Circular Imports, and Hygiene Tests
# ---------------------------------------------------------------------------


class TestPackageExportsAndHygiene:
    """Verify rcg/__init__.py exports, zero circular imports, and canonical RCG hygiene."""

    def test_rcg_init_exports_and_submodules(self) -> None:
        assert len(rcg.__all__) >= 50
        for sym in rcg.__all__:
            assert hasattr(rcg, sym), f"Missing exported symbol {sym!r} in rcg.__init__"
            assert not sym.startswith("_"), f"Private symbol {sym!r} leaked into rcg.__all__"

        # Ensure all 5 submodules are cleanly importable in any order without circular imports
        for submod in (
            "Research.pyramid_graph_model.rcg.certainty",
            "Research.pyramid_graph_model.rcg.belief_revision",
            "Research.pyramid_graph_model.rcg.active_circuit",
            "Research.pyramid_graph_model.rcg.connector",
            "Research.pyramid_graph_model.rcg.node",
        ):
            mod = importlib.import_module(submod)
            assert mod is not None

        # Fresh subprocess import check (strict zero-circular-import guarantee)
        env = dict(os.environ)
        env["GRAPHMODEL_DEPS_DIR"] = str(_DEFAULT_DEPS)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(_REPO_ROOT), str(_RESEARCH_DIR), str(_PGM_DIR), str(_DEFAULT_DEPS)]
        )
        proc = subprocess.run(
            [sys.executable, "-c", "import rcg; assert 'TwoRCGBridge' in rcg.__all__"],
            cwd=str(_PGM_DIR),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Fresh import failed: {proc.stderr}"

    def test_zero_drifted_rcg_names_and_canonical_name(self) -> None:
        rcg_dir = _PGM_DIR / "rcg"
        drifted_names = (
            "Relational Context Graph",
            "Relational Concept Graph",
            "Research Context Graph",
            "Recursive Call Graph",
        )
        py_files = sorted(rcg_dir.glob("*.py"))
        assert len(py_files) == 6  # __init__, active_circuit, belief_revision, certainty, connector, node
        canonical_hits = 0
        for path in py_files:
            text = path.read_text(encoding="utf-8")
            for drifted in drifted_names:
                assert drifted not in text, f"Drifted RCG name {drifted!r} found in {path.name}"
            if "Reflective Call Graph" in text:
                canonical_hits += 1
        assert canonical_hits == len(py_files)

    def test_zero_task_leaks_in_rcg_package(self) -> None:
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
            "CL_01_tabulate_align_header",
            "CL_02_tabulate_pipe_line",
            "CL_03_bottle_parse_auth",
            "CL_04_bottle_html_quote",
            "CL_05_more_itertools_is_prime",
            "CL_06_posixpath_dirname",
            "def _ref_",
        )
        rcg_dir = _PGM_DIR / "rcg"
        for path in sorted(rcg_dir.glob("*.py")):
            text = path.read_text(encoding="utf-8")
            for pat in banned_task_patterns:
                assert pat not in text, f"Banned task leak {pat!r} found in {path.name}"


# ---------------------------------------------------------------------------
# 2. 7-Axis Mechanical Certainty & 4D attention_gain_v1 Tests
# ---------------------------------------------------------------------------


class TestCertainty7Axes:
    """Verify all 7 orthogonal certainty axes, stepping continuum, 4D KV gain, and framing."""

    def test_axis_1_direct_empirical(self) -> None:
        assert compute_direct_empirical_axis("lab_counterexample") == (1.00, "PROVEN_OBSERVATION")
        assert compute_direct_empirical_axis("failure_witness") == (1.00, "PROVEN_OBSERVATION")
        assert compute_direct_empirical_axis("solver_refutation") == (1.00, "SOLVER_REFUTED")
        assert compute_direct_empirical_axis("trimmed_tree_refutation") == (1.00, "SOLVER_REFUTED")
        assert compute_direct_empirical_axis("solver_proven_solution") == (1.00, "PROVEN_OBSERVATION")
        assert compute_direct_empirical_axis("callable_profile", passed_checks=5, total_checks=5) == (
            0.96,
            "PROVEN_OBSERVATION",
        )
        part_u, part_t = compute_direct_empirical_axis("callable_profile", passed_checks=1, total_checks=3)
        assert part_t == "TESTED_PARTIAL"
        assert 0.40 <= part_u <= 0.60
        assert compute_direct_empirical_axis("unverified_context") == (0.28, "UNVERIFIED_HYPOTHESIS")

    def test_axis_2_directional_association(self) -> None:
        circuit = ActiveRCGCircuit()
        circuit.register_node("focal", designation="node", certainty=0.5, status="pending")
        circuit.register_node("mid", designation="node", certainty=0.55, status="pending")
        circuit.register_node("two_hop_ok", designation="node", certainty=0.95, status="solved")
        circuit.add_edge("focal", "mid", "calls")
        circuit.add_edge("mid", "two_hop_ok", "sub_node_of")

        u2, t2 = compute_directional_association_axis(circuit, "focal")
        assert t2 == "2-HOP_ANCHORED"
        assert math.isclose(u2, round(0.95 * (0.82**2), 4), rel_tol=1e-4)

        circuit.register_node(
            "one_hop_ok",
            designation="co_node",
            certainty=0.97,
            status="solved",
            metadata={"verified_rung0": True},
        )
        circuit.add_edge("focal", "one_hop_ok", "co_node_of")
        u1, t1 = compute_directional_association_axis(circuit, "focal")
        assert t1 == "1-HOP_VERIFIED_PREMISE"
        assert u1 > u2 and u1 >= 0.85

        circuit.register_node("bad_src", designation="node", certainty=0.2, status="falsified")
        circuit.add_edge("bad_src", "focal", "falsifies")
        uf, tf = compute_directional_association_axis(circuit, "focal")
        assert tf == "FALSIFIED_UPSTREAM"
        assert uf <= 0.25

        assert compute_directional_association_axis(None, "orphan")[1] == "ISOLATED_UNANCHORED"

    def test_axis_3_4_5_6_7_orthogonal_axes(self) -> None:
        # Axis 3: External Axiom
        assert compute_external_axiom_axis("spec_axiom") == (1.00, "LOCKED_SPEC_AXIOM")
        assert compute_external_axiom_axis("solver_proven_solution") == (1.00, "PROVABLE_SOLVER_SOLUTION")
        assert compute_external_axiom_axis("stdlib_fact") == (0.98, "VERIFIED_STDLIB_FACT")
        assert compute_external_axiom_axis("unverified_context") == (0.00, "NONE")

        # Axis 4: Scope Applicability (local contract overrides general stdlib bool==int)
        sc_u, sc_t = compute_scope_applicability_axis(
            "stdlib_fact",
            "In Python isinstance(True, int) is True.",
            active_contract_text="Reject bool inputs (exclude_bool, bool != int).",
        )
        assert sc_t == "LOCAL_CONTRACT_OVERRIDDEN"
        assert sc_u < 0.20

        assert compute_scope_applicability_axis("spec_axiom")[1] == "VERIFIED_LOCAL_SCOPE"
        assert compute_scope_applicability_axis("conode_contract")[1] == "COMPATIBLE_NEIGHBOR_SCOPE"
        assert compute_scope_applicability_axis("unverified_context")[1] == "GENERAL_UNSCOPED"

        # Axis 5: Coverage Completeness
        assert compute_coverage_completeness_axis("spec_axiom")[1] == "EXHAUSTIVE_PROVEN"
        assert compute_coverage_completeness_axis("lab_counterexample")[1] == "EXACT_WITNESS_BOUNDARY"
        assert compute_coverage_completeness_axis(
            "callable_profile", passed_checks=120, total_checks=120, pool_size=120, boundary_categories_covered=5
        )[1] == "VERSION_SPACE_COLLAPSED"
        assert compute_coverage_completeness_axis("callable_profile", passed_checks=20, total_checks=20)[1] == "MODERATE_BOUNDARY_PROBED"
        assert compute_coverage_completeness_axis("callable_profile", passed_checks=3, total_checks=3)[1] == "CONSISTENT_SPARSE"
        assert compute_coverage_completeness_axis("unverified_context")[1] == "UNTESTED_ZERO_COVERAGE"

        # Axis 6: Polarity
        assert compute_polarity_axis("solver_refutation") == (-1.00, "HARD_VETO_ONLY")
        assert compute_polarity_axis("lab_counterexample") == (-0.85, "FALSIFYING_COUNTEREXAMPLE_VETO")
        assert compute_polarity_axis("spec_axiom") == (1.00, "CONSTRUCTIVE_PRESCRIPTION")
        assert compute_polarity_axis("unverified_context") == (0.00, "ADVISORY_HYPOTHESIS")

        # Axis 7: Temporal Freshness
        assert compute_temporal_freshness_axis(evidence_commit_sha="aaa", current_commit_sha="aaa")[1] == "FRESH_CURRENT_EPOCH"
        assert compute_temporal_freshness_axis(evidence_commit_sha="aaa", current_commit_sha="bbb")[1] == "PRIOR_COMMIT_UNMUTATED"
        assert compute_temporal_freshness_axis(upstream_contract_changed=True)[1] == "STALE_UPSTREAM_CONTRACT_CHANGED"

    def test_stepping_continuum_4d_attention_gain_and_framing(self) -> None:
        # Stepping-sine continuum is strictly monotonic and has strictly positive derivative
        samples = [i / 40.0 for i in range(41)]
        vals = [compute_stepping_sine_continuum(u) for u in samples]
        assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))
        assert all(continuum_derivative(u) > 0.0 for u in samples)

        tri = tri_coupled_certainty(0.95)
        assert isinstance(tri, TriCoupledState)
        assert tri.rung_band == 0
        assert tri.attention_gain >= 1.9

        # 4D attention_gain_v1 checks
        g_spec = certainty_to_attention_gain(
            1.0,
            direct_u=1.0,
            axiom_u=1.0,
            scope_tier="VERIFIED_LOCAL_SCOPE",
            coverage_tier="EXHAUSTIVE_PROVEN",
            polarity_tier="CONSTRUCTIVE_PRESCRIPTION",
        )
        g_falsified = certainty_to_attention_gain(0.9, direct_u=0.9, falsified=True)
        g_overridden = certainty_to_attention_gain(
            0.95, axiom_u=0.98, scope_tier="LOCAL_CONTRACT_OVERRIDDEN"
        )
        g_stale = certainty_to_attention_gain(
            0.85, freshness_tier="STALE_UPSTREAM_CONTRACT_CHANGED"
        )
        assert g_spec["gain"] >= 2.45 and g_spec["log_gain"] > 0.0
        assert g_falsified["gain"] <= 1.0 and g_falsified["log_gain"] <= 0.0
        assert g_overridden["gain"] <= 0.32
        assert g_stale["gain"] <= 0.55

        # Full 7-axis evaluation + framing + stripping round-trip
        cert = evaluate_multi_axis_input_certainty(
            "callable_profile",
            focal_node_id="fn_a",
            passed_checks=100,
            total_checks=100,
            pool_size=100,
            boundary_categories_covered=4,
            statement_text="fn_a enforces non-negative bounds",
            active_contract_text="fn_a(x: int) -> int",
        )
        assert isinstance(cert, MultiAxisInputCertainty)
        assert cert.coverage_tier == "VERSION_SPACE_COLLAPSED"
        assert cert.composite_u >= 0.96
        assert cert.attention_gain >= 1.95

        struct_hdr = format_certainty_structured_header(cert)
        assert "DIRECT=" in struct_hdr and "FRESH=" in struct_hdr and "GAIN=" in struct_hdr

        framed = format_certainty_annotated_statement("fn_a passes all boundary checks", cert)
        assert framed.startswith(f"[{plain_english_reliability_label(cert)}]")
        assert strip_certainty_header(framed) == "fn_a passes all boundary checks"

        ann_stmt, ann_cert = annotate_slot_certainty_directive(
            "FailureWitness: clamp(-5) returned -5 instead of 0",
            focal_node_id="clamp",
        )
        assert ann_cert.polarity_tier == "FALSIFYING_COUNTEREXAMPLE_VETO"
        assert "Verified failure" in ann_stmt
        # Idempotent parsing of structured header
        re_framed, re_cert = infer_and_annotate_context_item(
            f"{struct_hdr}\nfn_a passes all boundary checks",
            focal_node_id="fn_a",
        )
        assert re_cert.coverage_tier == "VERSION_SPACE_COLLAPSED"
        assert re_framed.startswith("[CERTAINTY |")


# ---------------------------------------------------------------------------
# 3. Connector Archetypes, Bindings & ConnectorOperatorHook Tests
# ---------------------------------------------------------------------------


class TestConnectorRegistry:
    """Verify shared RCGConnector archetypes, compact bindings, and operator hooks."""

    def test_operator_hook_inert_identity_and_learned_residual(self) -> None:
        x = [1.0, -2.0, 0.5, 4.0]
        y = [0.2, 0.4, 0.6, 0.8]

        inert = ConnectorOperatorHook(mode="inert_identity", default_gain=0.75)
        assert inert.forward_latent(x, y, binding_weight=0.5, attention_gain=1.5) == x

        unattached_res = ConnectorOperatorHook(mode="residual_delta", default_gain=0.75)
        assert unattached_res.forward_latent(x, y, binding_weight=0.5, attention_gain=1.5) == x

        # Learned residual: x + g * delta(x), where g = default_gain * binding_weight * attention_gain
        hook = ConnectorOperatorHook(mode="residual_delta", default_gain=0.5)
        hook.attach_learned_operator(lambda src, _dst, _bw, _ag: [0.2 * v for v in src], weight_ref="lora://delta_v1", rank=8)
        out = hook.forward_latent(x, y, binding_weight=2.0, attention_gain=1.5)
        # eff_gain = 0.5 * 2.0 * 1.5 = 1.5; delta = 0.2 * x -> x + 0.3 * x = 1.3 * x
        expected = [round(1.3 * v, 6) for v in x]
        assert out == expected

        # Serialization strips runtime callable safely
        hook_dict = hook.to_dict()
        assert "_custom_fn" not in hook_dict and hook_dict["weight_ref"] == "lora://delta_v1"
        restored = ConnectorOperatorHook.from_dict(hook_dict)
        assert restored.forward_latent(x, y) == x  # unattached residual -> inert identity

    def test_registry_dedup_space_efficiency_and_lookup(self, tmp_path: Path) -> None:
        reg = RCGConnectorRegistry.with_default_archetypes()
        assert len(reg.connectors) >= 20
        assert "@rcg/connector/data_for" in reg.connectors
        assert "@rcg/connector/m3b_vs_m3c_conflict" in reg.connectors

        # Bind 60 edges to measure shared archetype deduplication & space savings
        for i in range(60):
            reg.bind(
                "defines_to_uses_var" if i % 2 == 0 else "produces_input_for_conode",
                f"@rcg/line/fn/L{i}",
                f"@rcg/line/fn/L{i + 1}",
                pyramid_weight=0.9,
                commit_epoch="sha_test_1",
            )
        # Re-binding same tuple updates in-place instead of duplicating
        before = len(reg.bindings)
        b_upd = reg.bind("defines_to_uses_var", "@rcg/line/fn/L0", "@rcg/line/fn/L1", pyramid_weight=0.42)
        assert len(reg.bindings) == before
        assert math.isclose(b_upd.pyramid_weight, 0.42, abs_tol=1e-6)

        # Pillar 1 duck-type lookups
        edges_1 = reg.lookup_bindings_for_uri("@rcg/line/fn/L1")
        assert len(edges_1) == 2
        assert edges_1 == reg.get_incident_edges("@rcg/line/fn/L1")
        assert edges_1 == reg.get_edges("@rcg/line/fn/L1")
        assert edges_1 == reg.edges_for("@rcg/line/fn/L1")

        stats = reg.measure_space_efficiency()
        assert stats["bytes_saved"] > 0
        assert stats["reduction_ratio"] >= 0.55

        # 7-axis certainty on binding + disk round-trip
        cert = reg.evaluate_binding_7axis_certainty(
            reg.bindings[0], current_commit_sha="sha_test_2"
        )
        assert cert.freshness_tier == "PRIOR_COMMIT_UNMUTATED"

        save_path = reg.save_connectors(tmp_path / "connectors.json")
        reloaded = RCGConnectorRegistry.load_connectors(save_path)
        assert len(reloaded.bindings) == len(reg.bindings)
        assert set(reloaded.connectors.keys()) == set(reg.connectors.keys())


# ---------------------------------------------------------------------------
# 4. Z3 Stratified MaxSAT, Falsification Archiving & M3B-vs-M3C Conflict Tests
# ---------------------------------------------------------------------------


class TestBeliefRevisionAndZ3:
    """Verify real Z3 StratifiedMaxSAT, Rung 0 protection, archiving, and conflict preservation."""

    def test_z3_stratified_maxsat_protects_sacred_rung0_and_updates_circuit(self) -> None:
        import z3

        assert z3.get_version_string()

        x = z3.Int("x")
        circuit = ActiveRCGCircuit()
        circuit.register_node("@rcg/axiom/pos", designation="co_node", certainty=1.0, status="solved", metadata={"verified_rung0": True})
        circuit.register_node("@rcg/cand/neg", designation="node", certainty=0.45, mismatch_tension=0.35, status="pending")
        circuit.register_node("@rcg/cand/bound", designation="node", certainty=0.75, status="pending")

        beliefs = [
            BeliefAtom("b_rung0", x > 0, certainty=1.0, sacred=True, node_id="@rcg/axiom/pos"),
            BeliefAtom("b_rung1", x <= 10, certainty=0.75, sacred=False, node_id="@rcg/cand/bound"),
            BeliefAtom("b_rung2_bad", x < 0, certainty=0.45, sacred=False, node_id="@rcg/cand/neg"),
        ]
        rev, c_rev = revise_stratified_beliefs(beliefs, circuit=circuit)
        assert rev.hard_consistent is True
        assert "b_rung0" in rev.surviving_belief_ids
        assert "b_rung1" in rev.surviving_belief_ids
        assert rev.retracted_belief_ids == ["b_rung2_bad"]
        assert rev.retracted_node_ids == ["@rcg/cand/neg"]
        assert "b_rung2_bad" in rev.unsat_cores
        assert "b_rung0" in rev.unsat_cores["b_rung2_bad"]
        assert circuit.headers["@rcg/cand/neg"].status == "falsified"
        assert circuit.headers["@rcg/axiom/pos"].status == "solved"
        assert "@rcg/cand/neg" in c_rev["retracted_nodes"]
        assert "@rcg/cand/neg" in c_rev["differentiated_nodes"]

        # Stiffness monotonicity & hard unsat core check
        assert continuous_stiffness_weight(0.9) > continuous_stiffness_weight(0.4)
        hard_bad = [
            BeliefAtom("h1", x > 5, certainty=1.0, sacred=True),
            BeliefAtom("h2", x < 2, certainty=1.0, sacred=True),
        ]
        hard_res = solve_with_stratified_assumptions(hard_bad)
        assert hard_res.hard_consistent is False
        assert set(hard_res.hard_unsat_core) == {"h1", "h2"}

        # Escalation & Rung-2 relaxation helpers
        esc = escalate_rung1_premise_reevaluation(
            [
                BeliefAtom("r0", x == 5, certainty=1.0, sacred=True),
                BeliefAtom("r1_bad", x == 9, certainty=0.72, node_id="@rcg/r1"),
            ]
        )
        assert esc["needs_rung1_reevaluation"] is True
        assert "r1_bad" in esc["implicated_rung1_belief_ids"]

        relaxed = relax_rung2_structural_box(beliefs, relax_factor=0.75)
        assert relaxed.hard_consistent is True
        assert "b_rung2_bad" in relaxed.retracted_belief_ids

    def test_archive_falsified_node_and_rung0_protection(self, tmp_path: Path) -> None:
        circuit = ActiveRCGCircuit()
        reg = RCGConnectorRegistry.with_default_archetypes()
        circuit.register_node("@rcg/sacred/oracle", designation="node", certainty=1.0, status="solved", metadata={"verified_rung0": True})
        circuit.register_node("@rcg/bad/hyp", designation="node", certainty=0.4, status="pending")

        # Sacred Rung 0 node must NEVER be falsified or archived
        prot = archive_falsified_node(
            "@rcg/sacred/oracle",
            "spurious witness",
            circuit=circuit,
            connector_registry=reg,
            archive_dir=tmp_path,
        )
        assert prot["rung0_protected"] is True
        assert prot["archived"] is False
        assert prot["attention_gain"] >= 1.95
        assert circuit.headers["@rcg/sacred/oracle"].status == "solved"

        # Non-Rung-0 candidate IS archived & clamped
        arch = archive_falsified_node(
            "@rcg/bad/hyp",
            "Counterexample input=-1 produced -1 instead of 0",
            falsifier_node_id="@rcg/lab/witness_1",
            circuit=circuit,
            connector_registry=reg,
            wrong_code_or_hypothesis="return x",
            knowably_isnt_violated="return >= 0",
            archive_dir=tmp_path,
            branch="main",
            code_sha="deadbeef",
        )
        assert arch["archived"] is True
        assert arch["rung0_protected"] is False
        assert arch["circuit_falsified"] is True
        assert arch["edge_bound"] is True
        assert arch["connector_bound"] is True
        assert arch["attention_gain"] <= 1.0
        assert arch["log_gain"] <= 0.0
        rows = read_falsified_archive(tmp_path, branch="main")
        assert len(rows) == 1 and rows[0]["node_id"] == "@rcg/bad/hyp"

    def test_record_m3b_vs_m3c_conflict_preservation(self) -> None:
        circuit = ActiveRCGCircuit()
        reg = RCGConnectorRegistry.with_default_archetypes()
        node_spec = {"node_id": "@rcg/fn/normalize", "name": "normalize", "signature": "def normalize(x: int) -> int"}
        failures = [
            {
                "test_name": "IO_CASES[0]: normalize(-3)",
                "error_type": "AssertionError",
                "observed": -3,
                "expected": 0,
                "target_symbol": "normalize",
                "traceback": "AssertionError: -3 != 0",
            }
        ]
        assert is_non_crashing_value_mismatch(failures) is True
        reports = build_conflict_reports(node_spec, failures, test_code="IO_CASES = [{'args': [-3], 'expected': 0}]")
        assert len(reports) == 1
        assert isinstance(reports[0], ModuleConflictReport)
        assert reports[0].status == "CONFLICT_FLAGGED_M3B_VS_M3C"

        recorded = record_m3b_vs_m3c_conflict(
            node_spec,
            failures,
            circuit=circuit,
            connector_registry=reg,
            test_code="IO_CASES = [{'args': [-3], 'expected': 0}]",
            test_source="m3c",
        )
        assert len(recorded) == 1
        assert recorded[0]["status"] == "CONFLICT_FLAGGED_M3B_VS_M3C"
        conflict_nid = "@rcg/conflict/rcg_fn_normalize"
        assert conflict_nid in circuit.headers
        assert circuit.headers[conflict_nid].metadata["conflict_status"] == "CONFLICT_FLAGGED_M3B_VS_M3C"
        assert len(reg.get_incident_edges(conflict_nid)) == 2

        # Non-m3c or crashing failures do not trigger conflict flagging
        assert record_m3b_vs_m3c_conflict(node_spec, failures, test_source="m4") == []
        assert is_non_crashing_value_mismatch([{"error_type": "ZeroDivisionError"}]) is False


# ---------------------------------------------------------------------------
# 5. Active RCG Circuit, 2-Round Message Passing & 4D KV Gain Tests
# ---------------------------------------------------------------------------


class TestActiveCircuit:
    """Verify ActiveRCGCircuit Zoom, 2-round message passing, operator transport, and 4D gains."""

    def test_two_round_propagation_with_learned_residual_and_zoom(self) -> None:
        reg = RCGConnectorRegistry.with_default_archetypes()
        specifies_conn = reg.get_connector("specifies")
        specifies_conn.operator_slot = ConnectorOperatorHook(mode="residual_delta", default_gain=0.25)
        specifies_conn.operator_slot.attach_learned_operator(
            lambda src, _dst, _bw, _ag: [0.1 * v for v in src],
            weight_ref="lora://specifies_v1",
            rank=4,
        )

        circuit = ActiveRCGCircuit(connector_registry=reg)
        circuit.register_node(
            "@rcg/spec/root",
            designation="super_node",
            certainty=0.96,
            status="solved",
            metadata={
                "verified_rung0": True,
                "contracts": ["input >= 0"],
                "verified_signature": "def clamp(x: int) -> int",
            },
            deep_payload={"canonical_text": "root spec deep payload", "latent_id": "lat_root"},
        )
        circuit.register_node(
            "@rcg/plan/mid",
            designation="node",
            certainty=0.75,
            status="pending",
            deep_payload={"canonical_text": "mid node payload"},
        )
        circuit.register_node(
            "@rcg/code/leaf",
            designation="sub_node",
            certainty=0.65,
            status="pending",
            deep_payload={"canonical_text": "leaf payload"},
        )
        for i in range(6):
            circuit.register_node(
                f"@rcg/distractor/d{i}",
                designation="node",
                certainty=0.30,
                status="pending",
                deep_payload={"canonical_text": f"distractor {i}"},
            )

        reg.bind("specifies", "@rcg/spec/root", "@rcg/plan/mid", pyramid_weight=1.0)
        reg.bind("sub_node_of", "@rcg/code/leaf", "@rcg/plan/mid", pyramid_weight=1.0)
        project_to_active_circuit(reg, circuit)

        # Pyramid zoom loads deep payloads ONLY for survivors + bypasses
        beam, deep, stats = circuit.pyramid_zoom("clamp non-negative", ["@rcg/plan/mid"], beam_k=2, max_hops=2)
        assert stats["headers_scanned"] == 9
        assert stats["deep_loaded"] < stats["headers_scanned"]
        assert stats["load_savings_pct"] > 50.0
        assert set(deep.keys()) == {h.node_id for h in beam}

        # 2-round message passing populates received_context & transports learned residual latent_messages
        prop = circuit.propagate_messages(rounds=2)
        assert prop["rounds"] == 2
        assert prop["messages_delivered"] > 0
        mid_ctx = circuit.received_context["@rcg/plan/mid"]
        assert "input >= 0" in mid_ctx["inherited_contracts"]
        assert "@rcg/spec/root" in mid_ctx["latent_messages"]

        # Verify residual_delta equation x + g * delta(x) was applied
        root_hdr = circuit.headers["@rcg/spec/root"]
        f_u = stepping_certainty_continuum(root_hdr.certainty)
        eff_gain = 0.25 * 1.0 * (0.25 + 1.75 * f_u)
        expected_vec = [round(v + eff_gain * (0.1 * v), 6) for v in root_hdr.key_sig64]
        assert mid_ctx["latent_messages"]["@rcg/spec/root"] == expected_vec

        # Bidirectional import back to registry
        fresh_reg = RCGConnectorRegistry.with_default_archetypes()
        imported = import_from_active_circuit(fresh_reg, circuit, commit_epoch="sha_imp")
        assert imported >= 2

        # 4D KV attention gains + build_active_rcg2_context
        circuit.register_node("@rcg/bad/retracted", designation="node", certainty=0.5, status="falsified")
        gains = circuit.compute_kv_attention_gains()
        assert gains["@rcg/spec/root"]["gain"] > 1.8
        assert gains["@rcg/bad/retracted"]["gain"] == 0.0
        assert gains["@rcg/bad/retracted"]["log_gain"] == -1e9

        ctx_bundle = build_active_rcg2_context(circuit, ["@rcg/plan/mid"], backend=None)
        assert ctx_bundle["prose_leaked"] is False
        assert "@rcg/plan/mid" in ctx_bundle["received_context"]


# ---------------------------------------------------------------------------
# 6. TwoRCGBridge Turn-9 Features, 48-Layer Cache, RCG 1 Tree & MindsEye
# ---------------------------------------------------------------------------


class TestTwoRCGBridgeTurn9:
    """Verify PlanPlanNodeSpec Phase B ban, RCG 1 folder tree, 48-layer caching, <1ms scanner, and telemetry."""

    def test_planplan_phase_b_ban_and_folder_backed_roundtrip(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Temporary Phase B ban"):
            PlanPlanNodeSpec(node_id="x.bad", name="bad", level=1, has_core=False)
        with pytest.raises(ValueError, match="Temporary Phase B ban"):
            PlanPlanNodeSpec(node_id="x.bad2", name="bad2", level=1, in_file=True)

        bridge = TwoRCGBridge(archive_root=tmp_path / "arch", vault_dir=tmp_path / "vault")
        root = PlanPlanNodeSpec(
            node_id="pkg",
            name="pkg",
            level=0,
            designation="grouping",
            super_node_id=None,
            sub_node_ids=["pkg.clamp"],
            definition="Root grouping for bounded math helpers.",
            certainty_u=0.95,
            verified_rung0=True,
        )
        leaf = PlanPlanNodeSpec(
            node_id="pkg.clamp",
            name="clamp",
            level=1,
            designation="code (function)",
            super_node_id="pkg",
            definition="Clamp integer into closed interval [lo, hi].",
            contract_signature="def clamp(x: int, lo: int, hi: int) -> int",
            certainty_u=0.90,
            verified_rung0=False,
        )
        plan_dir = bridge.write_rcg1_planplan_tree([root, leaf], plan_subdir="PlanStore")
        assert (plan_dir / "CORE_0.md").exists()
        assert (plan_dir / "CHECK_0.md").exists()
        assert (plan_dir / "PROGRESS.md").exists()
        assert (plan_dir / "DASHBOARD.md").exists()
        assert (plan_dir / "node_0_0_clamp" / "CORE_0_0_clamp.md").exists()

        reloaded = bridge.load_rcg1_planplan_tree(plan_subdir="PlanStore")
        assert set(reloaded.keys()) == {"pkg", "pkg.clamp"}
        assert reloaded["pkg.clamp"].has_core is True
        assert reloaded["pkg.clamp"].contract_signature == leaf.contract_signature

    def test_48_layer_kv_handle_caching_without_reencoding(self, tmp_path: Path) -> None:
        backend = Mock48LayerKVBackend()
        bridge = TwoRCGBridge(archive_root=tmp_path / "arch", vault_dir=tmp_path / "vault")
        spec = PlanPlanNodeSpec(
            node_id="@rcg/plan/bounded_sum",
            name="bounded_sum",
            level=1,
            designation="code (function)",
            definition="Compute bounded integer sum without overflow.",
            contract_signature="def bounded_sum(xs: list[int]) -> int",
            certainty_u=0.92,
            verified_rung0=True,
        )
        pkt1 = bridge.rcg2_project(spec, backend)
        assert pkt1["kv_layers"] == 48
        assert pkt1["cache_hit"] is False
        enc_after_1 = backend.counts["encode_batches"]
        mix_after_1 = backend.counts["mix_batches"]
        assert enc_after_1 == 1 and mix_after_1 == 1

        # Second projection of identical spec reuses live 48-layer KV handle with 0 re-encodes
        pkt2 = bridge.rcg2_project(spec, backend)
        assert pkt2["cache_hit"] is True
        assert pkt2["latent_id"] == pkt1["latent_id"]
        assert pkt2["kv_layers"] == 48
        assert backend.counts["encode_batches"] == enc_after_1
        assert backend.counts["mix_batches"] == mix_after_1

    def test_front_door_scanner_sub_ms_multiline_g3_scopes_and_data_artifacts(self, tmp_path: Path) -> None:
        backend = Mock48LayerKVBackend()
        bridge = TwoRCGBridge(archive_root=tmp_path / "arch", vault_dir=tmp_path / "vault")

        # Multi-line colon glossary extraction + G3 scoped override + explicit patterns
        seed_text = "\n".join([
            "QuotaCap: Maximum tokens permitted per request",
            "  enforced strictly across worker shards.",
            "For billing_mode, Rate means 15 percent tax surcharge.",
            "Rate := Global base rate per second.",
            "def clamp_rate(x: int) -> int:  # Clamp integer into [0, 100].",
        ])
        first = bridge.attach_core_front_door_context(seed_text, backend=backend)
        ingested = {(r["term"], r["scope"]): r["definition"] for r in first["ingested_glossary"]}
        assert ("QuotaCap", "@rcg/global") in ingested
        assert "enforced strictly across worker shards." in ingested[("QuotaCap", "@rcg/global")]
        assert ("Rate", "@rcg/scope/billing_mode") in ingested
        assert ("Rate", "@rcg/global") in ingested
        assert ("clamp_rate", "@rcg/global") in ingested

        # Isolated G3 scoped override: billing_mode sees tax surcharge, mod_other sees global
        billing_ctx = bridge.attach_core_front_door_context(
            "Apply Rate and QuotaCap.", backend=backend, scope_node_id="@rcg/scope/billing_mode"
        )
        other_ctx = bridge.attach_core_front_door_context(
            "Apply Rate and QuotaCap.", backend=backend, scope_node_id="@rcg/mod_other"
        )
        assert "15 percent tax surcharge" in billing_ctx["prior_notes_block"]
        assert "Global base rate per second" in other_ctx["prior_notes_block"]
        assert "15 percent tax surcharge" not in other_ctx["prior_notes_block"]

        # Idempotent re-scan does not double-wrap or re-encode live handles
        enc_before = backend.counts["encode_batches"]
        re_scan = bridge.attach_core_front_door_context(
            billing_ctx["enriched_text"],
            backend=backend,
            scope_node_id="@rcg/scope/billing_mode",
        )
        assert backend.counts["encode_batches"] == enc_before
        assert _strip_prior_notes_header(re_scan["enriched_text"]) == "Apply Rate and QuotaCap."

        # Isolated @rcg/input_analysis/data/* artifact + data_for binding
        bridge.register_node("@rcg/symbol/clamp_rate", {"kind": "code", "certainty_u": 0.9})
        data_res = bridge.register_data_artifact(
            {
                "name": "clamp_examples",
                "kind": "worked_examples",
                "format": "json",
                "row_count": 2,
                "description": "Worked boundary pairs for clamp_rate",
                "worked_examples_by_symbol": {"clamp_rate": [{"in": -5, "out": 0}]},
            },
            backend=backend,
        )
        assert data_res["node_id"] == "@rcg/input_analysis/data/clamp_examples"
        assert Path(data_res["artifact_path"]).exists()
        bindings = bridge.connector_registry.lookup_bindings_for_uri("@rcg/input_analysis/data/clamp_examples")
        assert any(
            b["relation"] == "data_for" and b["target"] == "@rcg/input_analysis/overview"
            for b in bindings
        )
        assert any(
            b["relation"] == "data_for" and b["target"] == "@rcg/symbol/clamp_rate"
            for b in bindings
        )

        # <1 ms front-door scan benchmark (median across 25 read-only scans)
        durations_ms: List[float] = []
        for _ in range(25):
            t0 = time.perf_counter()
            bridge.attach_core_front_door_context(
                "Compute Rate with QuotaCap using clamp_rate.",
                backend=backend,
                ingest_definitions=False,
                scope_node_id="@rcg/scope/billing_mode",
            )
            durations_ms.append((time.perf_counter() - t0) * 1000.0)
        durations_ms.sort()
        median_ms = durations_ms[len(durations_ms) // 2]
        assert median_ms < 1.0, f"Front-door scan median exceeded 1.0 ms: {median_ms:.3f} ms"

    def test_mindseye_run_telemetry_ledger(self, tmp_path: Path) -> None:
        bridge = TwoRCGBridge(archive_root=tmp_path / "arch", vault_dir=tmp_path / "vault")
        r1 = bridge.record_mindseye_run_telemetry(
            run_id="run_001",
            projected_ledger={"eta_build": 3, "eta_debug": 1, "buffer": 1},
            actual_nodes_built=3,
            actual_repair_rounds=1,
            wall_time_s=1.2,
            pass_rate=0.75,
            repair_efficiency=0.80,
        )
        assert r1["upgrade_verdict"] == "BASELINE_ESTABLISHED"
        assert r1["eta_eval"]["classification"] == "ON_TARGET"

        r2 = bridge.record_mindseye_run_telemetry(
            run_id="run_002",
            projected_ledger={"eta_build": 3, "eta_debug": 1, "buffer": 1},
            actual_nodes_built=3,
            actual_repair_rounds=2,
            copy_inertia_strikes=1,
            wall_time_s=1.5,
            pass_rate=1.0,
            repair_efficiency=0.95,
            changed_components=["rcg.certainty"],
        )
        assert r2["upgrade_verdict"] == "IMPROVED"
        assert r2["eta_eval"]["classification"] == "EXECUTION_INEFFICIENCY"
        assert Path(r2["ledger_path"]).exists()


# ---------------------------------------------------------------------------
# 7. End-to-End Cross-Pillar Integration: Pillar 0 (rcg) + Pillar 1 (protocol)
# ---------------------------------------------------------------------------


class TestCrossPillarProtocolIntegration:
    """Wire TwoRCGBridge directly into Pillar 1 protocol envelope, bus, dereference, and audit."""

    def test_end_to_end_bridge_protocol_bundle_reroute_and_audit(self, tmp_path: Path) -> None:
        backend = Mock48LayerKVBackend()
        bridge = TwoRCGBridge(archive_root=tmp_path / "arch", vault_dir=tmp_path / "vault")

        # 1. Project PlanPlan nodes onto 48-layer KV store & register data/ops URIs
        helper_spec = PlanPlanNodeSpec(
            node_id="@rcg/plan/helper_bounds",
            name="helper_bounds",
            level=1,
            designation="code (function)",
            definition="Validate bounds [0, 100].",
            contract_signature="def check_bounds(v: int) -> bool",
            certainty_u=0.96,
            verified_rung0=True,
        )
        target_spec = PlanPlanNodeSpec(
            node_id="@rcg/plan/node_alpha",
            name="node_alpha",
            level=1,
            designation="code (function)",
            definition="Normalize bounded input using check_bounds.",
            contract_signature="def alpha(v: int) -> int",
            certainty_u=0.85,
            verified_rung0=False,
        )
        bridge.rcg2_project(helper_spec, backend)
        bridge.rcg2_project(target_spec, backend)
        bridge.register_data_artifact(
            {
                "name": "alpha_cases",
                "kind": "worked_examples",
                "format": "json",
                "row_count": 1,
                "description": "Worked boundary example for node_alpha",
                "worked_examples_by_symbol": {"node_alpha": [{"v": 105, "out": 100}]},
            },
            backend=backend,
        )
        bridge.register_ops_node(
            "@rcg/ops/shared_state",
            {
                "kind": "ops",
                "wave": 2,
                "eta_build": 4,
                "turns_remaining": 3,
                "nested": {"hidden_budget": 12, "phase": "build"},
            },
        )
        bridge.register_ops_node("@rcg/ops/wave_1", {"kind": "ops", "wave": 1})

        # 2. Bind typed connectors and run 2-round ActiveRCGCircuit message passing
        bridge.connector_registry.bind(
            "produces_input_for_conode",
            "@rcg/plan/helper_bounds",
            "@rcg/plan/node_alpha",
            pyramid_weight=0.95,
            commit_epoch=bridge.current_commit_sha,
        )
        bridge.connector_registry.bind(
            "data_for",
            "@rcg/input_analysis/data/alpha_cases",
            "@rcg/plan/node_alpha",
            pyramid_weight=1.0,
            commit_epoch=bridge.current_commit_sha,
        )
        bridge.project_connectors_to_circuit()
        bridge.circuit.headers["@rcg/plan/helper_bounds"].metadata["contracts"] = [
            "check_bounds enforces 0 <= v <= 100"
        ]
        prop_res = bridge.circuit.propagate_messages(rounds=2)
        assert prop_res["messages_delivered"] > 0
        assert "@rcg/plan/node_alpha" in bridge.circuit.received_context

        # 3. Build reference-only envelope & dereference via Pillar 1
        env = build_reference_envelope(
            sender_module="operations_coordinating",
            receiver_module="code_builder",
            target_ref="@rcg/plan/node_alpha",
            ref_ids=("@rcg/plan/helper_bounds", "@rcg/input_analysis/data/alpha_cases"),
            relation="requests_build",
            intent="implement_node",
            control_ref="@rcg/ops/shared_state",
            liaison="implementation_liaison",
            tick=1,
            bridge=bridge,
            verify_registered=True,
        )
        assert_reference_only_envelope(env, bridge=bridge, verify_registered=True)

        bundle = dereference_envelope_bundle(env, bridge, verify_registered=True)
        assert bundle.target_record["uri"] == "@rcg/plan/node_alpha"
        assert bundle.target_record["kv_handle"] is not None
        assert len(bundle.neighborhood_edges) >= 2
        assert any(e["relation"] == "produces_input_for_conode" for e in bundle.neighborhood_edges)
        assert "@rcg/plan/node_alpha" in bundle.propagated_context
        assert (
            bundle.propagated_context["@rcg/plan/node_alpha"]
            == bridge.circuit.received_context["@rcg/plan/node_alpha"]
        )
        assert set(bundle.attention_gains.keys()) == {
            "@rcg/plan/node_alpha",
            "@rcg/plan/helper_bounds",
            "@rcg/input_analysis/data/alpha_cases",
        }
        assert all(g > 0.0 for g in bundle.attention_gains.values())

        # M3 ETA firewall scrubbed eta_build / turns_remaining / hidden_budget from control_state
        assert bundle.control_state is not None
        assert bundle.control_state["wave"] == 2
        assert "eta_build" not in bundle.control_state
        assert "turns_remaining" not in bundle.control_state
        assert "hidden_budget" not in bundle.control_state["nested"]
        assert bundle.control_state["nested"]["phase"] == "build"

        # Negative boundary checks: unregistered ref & ETA ref to code_builder
        with pytest.raises(ReferenceOnlyViolationError) as exc_unreg:
            build_reference_envelope(
                sender_module="operations_coordinating",
                receiver_module="code_builder",
                target_ref="@rcg/plan/missing_node",
                relation="requests_build",
                intent="implement_node",
                bridge=bridge,
                verify_registered=True,
            )
        assert exc_unreg.value.violation_code == UNREGISTERED_RCG_REF

        with pytest.raises(ReferenceOnlyViolationError) as exc_eta:
            build_reference_envelope(
                sender_module="operations_coordinating",
                receiver_module="code_builder",
                target_ref="@rcg/plan/node_alpha",
                relation="requests_build",
                intent="implement_node",
                control_ref="@rcg/ops/eta_build",
                bridge=bridge,
                verify_registered=False,
            )
        assert exc_eta.value.violation_code == ETA_FIREWALL_VIOLATION

        # 4. Route through MindLogisticsBus including fallback_m2 writing @rcg/ops/reroute/*
        bus = MindLogisticsBus()
        bus.record_outer_door_event("m1_entry", "@rcg/input_analysis/data/alpha_cases", tick=0)
        routed_direct = bus.route_logistics_envelope(env, bridge=bridge)
        assert routed_direct.receiver_module == "code_builder"

        # Unauthorized hop (code_builder -> final_delivery) triggers fallback_m2 reroute node in TwoRCGBridge
        unauthorized_env = build_reference_envelope(
            sender_module="code_builder",
            receiver_module="final_delivery",
            target_ref="@rcg/plan/node_alpha",
            relation="delivers_settled",
            intent="assemble_delivery",
            control_ref="@rcg/ops/wave_1",
            tick=2,
            bridge=bridge,
            verify_registered=True,
        )
        routed_fallback = bus.route_logistics_envelope(unauthorized_env, bridge=bridge)
        assert routed_fallback.receiver_module == "operations_coordinating"
        assert routed_fallback.control_ref is not None
        assert routed_fallback.control_ref.startswith("@rcg/ops/reroute/")
        assert bridge.has_rcg_ref(routed_fallback.control_ref)

        fallback_bundle = dereference_envelope_bundle(routed_fallback, bridge, verify_registered=True)
        assert fallback_bundle.control_state is not None
        assert fallback_bundle.control_state["intended_receiver"] == "final_delivery"

        # 5. Export and audit transcript with zero leaks
        json_path = tmp_path / "stage_messages.json"
        md_path = tmp_path / "stage_messages_transcript.md"
        bus.export_messages(json_path)
        bus.export_transcript(md_path)
        audit = audit_envelope_transcript(
            json_path,
            md_path=md_path,
            bridge=bridge,
            held_out_patterns=["return max(0, min(100, v))", "Traceback (most recent call last):"],
            strict=True,
        )
        assert audit["passed"] is True
        assert audit["violation_count"] == 0
        assert audit["eta_leak_count"] == 0
        assert audit["held_out_leak_count"] == 0
        assert audit["total_envelopes"] == 2
