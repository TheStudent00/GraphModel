"""Unit tests for first-class shared RCGConnector archetypes and bindings."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
import tempfile
import unittest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from rcg_connectors import (  # noqa: E402
    ConnectorBinding,
    RCGConnectorRegistry,
)
from rcg_line_relational_graph import build_rcg_line_relational_graph  # noqa: E402
from two_rcg_bridge import ActiveRCGCircuit  # noqa: E402


@dataclass
class _MockGridHandle:
    node_id: str
    sig64: list[float]
    attention_gain: float = 1.0


@dataclass
class _MockLosslessPyramidResult:
    z0_grid_handles: list[_MockGridHandle]
    relevance_gains: dict[str, float]


def _make_120_line_function() -> str:
    lines = ["def evaluate_pipeline_records(records, threshold=10, strict=True):"]
    lines.append("    acc = 0")
    lines.append("    flagged = []")
    for idx in range(1, 38):
        lines.append(f"    v_{idx} = records[{idx % 5}] + {idx}")
        lines.append(f"    if v_{idx} > threshold and strict:")
        lines.append(f"        acc += v_{idx}")
    lines.append("    if acc > 0:")
    lines.append("        return acc")
    lines.append("    elif acc > 100:")
    lines.append("        return acc + 1")
    lines.append("    return len(flagged)")
    while len(lines) < 122:
        lines.append(f"    # filler_line_{len(lines)}")
    return "\n".join(lines[:122])


class TestRCGConnectors(unittest.TestCase):
    """Verification suite for shared RCGConnector objects and registry."""

    def test_1_archetype_deduplication_and_120_line_space_efficiency(self) -> None:
        code = _make_120_line_function()
        line_graph = build_rcg_line_relational_graph(
            node_id="node_eval_120",
            fn_name="evaluate_pipeline_records",
            atomic_code=code,
            bridge=None,
            required_sub_nodes=["validate_record"],
        )
        self.assertGreaterEqual(len(line_graph.line_nodes), 110)

        reg = RCGConnectorRegistry.with_default_archetypes()
        ingested = reg.ingest_line_relational_graph(line_graph, commit_epoch="sha_120")
        self.assertGreater(ingested, 110)

        # Deduplication: re-binding an existing (connector, src, dst) updates instead of duplicating
        before_count = len(reg.bindings)
        first_b = reg.bindings[0]
        reg.bind(
            first_b.connector_id,
            first_b.src_node_id,
            first_b.dst_node_id,
            pyramid_weight=0.88,
            commit_epoch="sha_121",
        )
        self.assertEqual(len(reg.bindings), before_count)
        self.assertAlmostEqual(reg.bindings[0].pyramid_weight, 0.88, places=6)

        stats = reg.measure_space_efficiency()
        self.assertGreaterEqual(stats["reduction_ratio"], 0.65)
        self.assertEqual(stats["num_connectors"], 10)
        self.assertLess(stats["shared_connector_bytes"], stats["naive_embedded_bytes"])

    def test_2_pyramid_established_binding_weights(self) -> None:
        reg = RCGConnectorRegistry.with_default_archetypes()
        # Mock LosslessPyramidResult with aligned pair (s0, d0) vs orthogonal distractor d1
        vec_aligned = [1.0, 0.0, 0.0, 0.0]
        vec_distractor = [0.0, 1.0, 0.0, 0.0]
        mock_pyr = _MockLosslessPyramidResult(
            z0_grid_handles=[
                _MockGridHandle(node_id="co_a", sig64=vec_aligned, attention_gain=1.2),
                _MockGridHandle(node_id="co_b", sig64=vec_aligned, attention_gain=1.0),
                _MockGridHandle(node_id="distractor_c", sig64=vec_distractor, attention_gain=0.02),
            ],
            relevance_gains={"co_a": 1.2, "co_b": 1.0, "distractor_c": 0.02},
        )
        bound_pyr = reg.establish_connectors_from_pyramid(
            mock_pyr,
            src_node_ids=["co_a"],
            dst_node_ids=["co_b", "distractor_c"],
            default_archetype="produces_input_for_conode",
            commit_epoch="sha_pyr_1",
            min_weight=0.05,
        )
        self.assertEqual(len(bound_pyr), 1)
        self.assertEqual(bound_pyr[0].dst_node_id, "co_b")
        self.assertGreater(bound_pyr[0].pyramid_weight, 0.9)

        # Pairwise 3D grid interaction scores pruning below min_weight
        pairs = [
            (0, 0, 0.91, "guards_reachability_of"),
            (0, 1, 0.01, "defines_to_uses_var"),
        ]
        bound_pairs = reg.establish_connectors_from_pyramid(
            pairs,
            src_node_ids=["line_1"],
            dst_node_ids=["line_2", "line_99"],
            commit_epoch="sha_pyr_2",
            min_weight=0.05,
        )
        self.assertEqual(len(bound_pairs), 1)
        self.assertEqual(bound_pairs[0].dst_node_id, "line_2")
        self.assertEqual(bound_pairs[0].connector_id, "@rcg/connector/guards_reachability_of")

    def test_3_seven_axis_certainty_across_connector_archetypes(self) -> None:
        reg = RCGConnectorRegistry.with_default_archetypes()
        b_override = reg.bind(
            "overrides_local_scope_of",
            "general_int_prior",
            "local_node_x",
            commit_epoch="c1",
        )
        c_override = reg.evaluate_binding_7axis_certainty(b_override, current_commit_sha="c1")
        self.assertEqual(c_override.scope_tier, "LOCAL_CONTRACT_OVERRIDDEN")
        self.assertLessEqual(c_override.composite_u, 0.25)

        b_shadow = reg.bind(
            "shadows_reachability_of",
            "broad_guard_L4",
            "dead_branch_L7",
            commit_epoch="c1",
        )
        c_shadow = reg.evaluate_binding_7axis_certainty(b_shadow, current_commit_sha="c1")
        self.assertEqual(c_shadow.polarity_tier, "HARD_VETO_ONLY")

        b_verify = reg.bind(
            "verifies_contract",
            "solver_proof_1",
            "target_fn",
            commit_epoch="c1",
        )
        c_verify = reg.evaluate_binding_7axis_certainty(b_verify, current_commit_sha="c1")
        self.assertEqual(c_verify.polarity_tier, "CONSTRUCTIVE_PRESCRIPTION")
        self.assertGreaterEqual(c_verify.composite_u, 0.95)

        b_stale = reg.bind(
            "produces_input_for_conode",
            "co_node_old",
            "focal_node",
            commit_epoch="c_old",
        )
        c_stale = reg.evaluate_binding_7axis_certainty(
            b_stale,
            current_commit_sha="c_new",
            upstream_mutated=True,
        )
        self.assertEqual(c_stale.freshness_tier, "STALE_UPSTREAM_CONTRACT_CHANGED")

    def test_4_rcg1_disk_roundtrip_and_active_circuit_bridge(self) -> None:
        reg = RCGConnectorRegistry.with_default_archetypes()
        reg.bind("guards_reachability_of", "L3", "L4", pyramid_weight=0.95, commit_epoch="e1", instance_payload_ref="if_guard")
        reg.bind("verifies_contract", "proof_0", "fn_main", pyramid_weight=1.0, commit_epoch="e1")

        with tempfile.TemporaryDirectory() as tmpdir:
            disk_path = Path(tmpdir) / "rcg1_connectors.json"
            reg.save_connectors(disk_path)
            loaded = RCGConnectorRegistry.load_connectors(disk_path)

        self.assertEqual(len(loaded.connectors), len(reg.connectors))
        self.assertEqual(len(loaded.bindings), len(reg.bindings))
        self.assertEqual(loaded.bindings[0].instance_payload_ref, "if_guard")

        circuit = ActiveRCGCircuit()
        projected = loaded.project_to_active_circuit(circuit)
        self.assertEqual(projected, 2)
        self.assertEqual(len(circuit.edges), 2)

        reimported = RCGConnectorRegistry.with_default_archetypes()
        imported = reimported.import_from_active_circuit(circuit, commit_epoch="e1")
        self.assertEqual(imported, 2)
        self.assertEqual(reimported.bindings[0].connector_id, "@rcg/connector/guards_reachability_of")
        self.assertEqual(reimported.bindings[1].connector_id, "@rcg/connector/verifies_contract")

    def test_5_connector_operator_hook_neural_slot(self) -> None:
        reg = RCGConnectorRegistry.with_default_archetypes()
        b1 = reg.bind("defines_to_uses_var", "L1", "L2", pyramid_weight=0.5)
        b2 = reg.bind("defines_to_uses_var", "L3", "L4", pyramid_weight=1.0)
        conn = reg.get_connector("defines_to_uses_var")

        # Default zero-param scalar_gain transport
        y1 = conn.operator_slot.forward_latent([2.0, 4.0], binding_weight=b1.pyramid_weight, attention_gain=1.5)
        self.assertEqual(y1, [1.5, 3.0])

        # Attach shared rank-4 learned operator across all bindings of this archetype
        def _rank4_bilinear(src_vec, dst_vec, w, att):
            dst = dst_vec if dst_vec is not None else [0.0] * len(src_vec)
            scale = float(w) * float(att)
            return [round(scale * (0.5 * s + 0.25 * d), 6) for s, d in zip(src_vec, dst)]

        conn.operator_slot.attach_learned_operator(_rank4_bilinear, weight_ref="w_rel_rank4_v1", rank=4)
        self.assertEqual(conn.operator_slot.rank, 4)

        out_b1 = reg.get_connector(b1.connector_id).operator_slot.forward_latent(
            [2.0, 4.0], [4.0, 0.0], binding_weight=b1.pyramid_weight, attention_gain=1.0
        )
        out_b2 = reg.get_connector(b2.connector_id).operator_slot.forward_latent(
            [2.0, 4.0], [4.0, 0.0], binding_weight=b2.pyramid_weight, attention_gain=1.0
        )
        self.assertEqual(out_b1, [1.0, 1.0])
        self.assertEqual(out_b2, [2.0, 2.0])


if __name__ == "__main__":
    unittest.main()
