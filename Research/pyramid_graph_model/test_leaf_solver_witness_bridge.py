"""Unit tests for general `leaf_solver_witness_bridge` using synthetic fixtures."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List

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

from Research.ported_solvers.shared_board.cyclic_coordinator import DEFAULT_SOLVER_ORDER
from Research.proto_graph_model.m4_lab_toolset import extract_worked_examples_from_tests
from Research.pyramid_graph_model.leaf_solver_witness_bridge import (
    LeafWitness,
    build_hole_spec_from_witnesses,
    decode_exception_sentinel,
    encode_exception_sentinel,
    format_structured_witness_report,
    lower_exception_sentinels_to_raises,
    parse_structured_witness_report,
    probe_callable_against_witnesses,
    solve_leaf_or_branch_with_mechanical_board,
)


def _make_double_sum_witnesses() -> List[LeafWitness]:
    pnames = ("x", "y")
    pairs = [(1, 2), (3, 4), (-2, 5), (0, 0), (10, -3), (-4, -6), (7, 1)]
    return [
        LeafWitness(
            fn_name="double_sum",
            param_names=pnames,
            args=(x, y),
            expected=2 * (x + y),
            origin="synthetic_fixture",
        )
        for x, y in pairs
    ]


def _make_double_sum_abundant_pool() -> List[LeafWitness]:
    pnames = ("x", "y")
    pool: List[LeafWitness] = []
    for x in (-5, -2, 0, 1, 3, 7):
        for y in (-4, -1, 0, 2, 6, 9):
            pool.append(
                LeafWitness(
                    fn_name="double_sum",
                    param_names=pnames,
                    args=(x, y),
                    expected=2 * (x + y),
                    origin="synthetic_pool",
                )
            )
    return pool


def _make_strict_type_witnesses() -> List[LeafWitness]:
    pnames = ("flag", "num")
    return [
        LeafWitness(fn_name="strict_match", param_names=pnames, args=(True, 1), expected=False),
        LeafWitness(fn_name="strict_match", param_names=pnames, args=(False, 0), expected=False),
        LeafWitness(fn_name="strict_match", param_names=pnames, args=(1, 1), expected=True),
        LeafWitness(fn_name="strict_match", param_names=pnames, args=(True, True), expected=True),
        LeafWitness(
            fn_name="strict_match",
            param_names=pnames,
            args=("bad", 1),
            expected_exc="TypeError",
            exc_tag="bad_flag",
        ),
    ]


class TestLeafSolverWitnessBridge(unittest.TestCase):
    def test_01_structured_witness_roundtrip_and_m4_extraction(self) -> None:
        sent = encode_exception_sentinel("CustomBoundsError", "invalid_bounds")
        self.assertEqual(sent, "__RCG_RAISE__:CustomBoundsError:invalid_bounds")
        self.assertEqual(decode_exception_sentinel(sent), ("CustomBoundsError", "invalid_bounds"))
        self.assertIsNone(decode_exception_sentinel("normal"))

        witnesses = _make_strict_type_witnesses()

        def _buggy_strict_match(flag: Any, num: Any) -> bool:
            if isinstance(flag, str):
                raise ValueError("wrong_exc")
            return bool(flag == num)  # Bug: conflates True == 1

        probed = probe_callable_against_witnesses(_buggy_strict_match, witnesses)
        self.assertTrue(any(w.args == (True, 1) and w.observed is True and w.passed is False for w in probed))
        self.assertTrue(any(w.expected_exc == "TypeError" and w.passed is False for w in probed))

        report = format_structured_witness_report("strict_match", witnesses)
        roundtripped = parse_structured_witness_report(report)
        self.assertEqual(len(roundtripped), len(witnesses))
        self.assertIs(type(roundtripped[0].args[0]), bool)
        self.assertIs(type(roundtripped[0].args[1]), int)
        self.assertIs(roundtripped[0].expected, False)
        self.assertIs(type(roundtripped[2].args[0]), int)
        self.assertIs(roundtripped[2].expected, True)
        self.assertEqual(roundtripped[4].expected_exc, "TypeError")

        extracted = extract_worked_examples_from_tests(report, ["strict_match"], raw_report=report)
        exs = extracted.get("strict_match", [])
        self.assertGreaterEqual(len(exs), 4)

    def test_02_exception_sentinel_lowering_default_and_allowlist(self) -> None:
        src = (
            "def f(x):\n"
            "    return '__RCG_RAISE__:CustomRangeError:out_of_range' if x < 0 else x\n"
        )
        lowered = lower_exception_sentinels_to_raises(src)
        self.assertIn("raise CustomRangeError('out_of_range')", lowered)

        with self.assertRaises(ValueError):
            lower_exception_sentinels_to_raises(src, allowed_exceptions=("ValueError",))

        lowered_allowed = lower_exception_sentinels_to_raises(
            src, allowed_exceptions=("CustomRangeError",)
        )
        self.assertIn("raise CustomRangeError('out_of_range')", lowered_allowed)

    def test_03_build_hole_spec_from_witnesses_and_mechanical_solve(self) -> None:
        seeds = _make_double_sum_witnesses()
        pool = _make_double_sum_abundant_pool()
        spec = build_hole_spec_from_witnesses(
            hole_id="math::double_sum",
            super_node_id="math",
            fn_name="double_sum",
            param_names=("x", "y"),
            signature="def double_sum(x, y):",
            witnesses=seeds,
            abundant_pool=pool,
            one_hop_context="Synthetic affine sum helper returning 2 * (x + y).",
            boundary_categories=3,
        )
        self.assertEqual(spec.fn_name, "double_sum")
        self.assertGreaterEqual(len(spec.abundant_pool), 30)

        res = solve_leaf_or_branch_with_mechanical_board(
            spec,
            solver_order=DEFAULT_SOLVER_ORDER,
            max_cegis_rounds=2,
            timeout_s=20.0,
        )
        self.assertTrue(res.solved, f"Unsolved: pool={res.pool_passed}/{res.pool_total}")
        self.assertEqual(res.m3_calls, 0)
        self.assertEqual(res.pool_passed, res.pool_total)
        self.assertEqual(res.nested_call_count, 0)
        self.assertEqual(res.certainty.direct_u, 1.0)
        self.assertEqual(res.certainty.axiom_u, 1.0)

        ns: Dict[str, Any] = {}
        exec(compile(res.normalized_atomic_code, "<synthetic_double_sum>", "exec"), ns)
        fn = ns["double_sum"]
        self.assertEqual(fn(2, 3), 10)
        self.assertEqual(fn(-4, 1), -6)
        self.assertEqual(fn(0, 0), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
