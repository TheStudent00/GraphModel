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


def _make_clamp_witnesses() -> List[LeafWitness]:
    pnames = ("val", "lo", "hi")
    cases = [
        (5, 0, 10, 5, None, ""),
        (-3, 0, 10, 0, None, ""),
        (15, 0, 10, 10, None, ""),
        (0, 0, 10, 0, None, ""),
        (10, 0, 10, 10, None, ""),
        (-5, -10, -2, -5, None, ""),
        (-20, -10, -2, -10, None, ""),
        (0, -10, -2, -2, None, ""),
        (5, 5, 5, 5, None, ""),
        (1, 10, 2, None, "ValueError", "invalid_bounds"),
        (0, 5, -5, None, "ValueError", "invalid_bounds"),
    ]
    out: List[LeafWitness] = []
    for val, lo, hi, exp, exc_name, tag in cases:
        if exc_name:
            out.append(
                LeafWitness(
                    fn_name="clamp_or_raise",
                    param_names=pnames,
                    args=(val, lo, hi),
                    expected_exc=exc_name,
                    exc_tag=tag,
                    origin="synthetic_fixture",
                )
            )
        else:
            out.append(
                LeafWitness(
                    fn_name="clamp_or_raise",
                    param_names=pnames,
                    args=(val, lo, hi),
                    expected=exp,
                    origin="synthetic_fixture",
                )
            )
    return out


def _make_clamp_abundant_pool() -> List[LeafWitness]:
    pnames = ("val", "lo", "hi")
    pool: List[LeafWitness] = []
    for lo in (-5, 0, 4):
        for hi in (-6, 0, 4, 8):
            for val in (-10, -5, -1, 0, 2, 4, 6, 12):
                if lo > hi:
                    pool.append(
                        LeafWitness(
                            fn_name="clamp_or_raise",
                            param_names=pnames,
                            args=(val, lo, hi),
                            expected_exc="ValueError",
                            exc_tag="invalid_bounds",
                            origin="synthetic_pool",
                        )
                    )
                else:
                    exp = lo if val < lo else (hi if val > hi else val)
                    pool.append(
                        LeafWitness(
                            fn_name="clamp_or_raise",
                            param_names=pnames,
                            args=(val, lo, hi),
                            expected=exp,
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
        seeds = _make_clamp_witnesses()
        pool = _make_clamp_abundant_pool()
        spec = build_hole_spec_from_witnesses(
            hole_id="bounds::clamp_or_raise",
            super_node_id="bounds",
            fn_name="clamp_or_raise",
            param_names=("val", "lo", "hi"),
            signature="def clamp_or_raise(val, lo, hi):",
            witnesses=seeds,
            abundant_pool=pool,
            one_hop_context="Synthetic bounded clamp helper raising ValueError('invalid_bounds') when lo > hi.",
            board_predicates=["lo > hi", "val < lo", "val > hi"],
            board_partial_terms=["lo", "hi", "val", "'__RCG_RAISE__:ValueError:invalid_bounds'"],
            boundary_categories=4,
        )
        self.assertEqual(spec.fn_name, "clamp_or_raise")
        self.assertGreaterEqual(len(spec.abundant_pool), 80)

        res = solve_leaf_or_branch_with_mechanical_board(
            spec,
            solver_order=DEFAULT_SOLVER_ORDER,
            max_cegis_rounds=4,
            timeout_s=30.0,
        )
        self.assertTrue(res.solved, f"Unsolved: pool={res.pool_passed}/{res.pool_total}")
        self.assertEqual(res.m3_calls, 0)
        self.assertEqual(res.pool_passed, res.pool_total)
        self.assertEqual(res.nested_call_count, 0)
        self.assertEqual(res.certainty.direct_u, 1.0)
        self.assertEqual(res.certainty.axiom_u, 1.0)

        ns: Dict[str, Any] = {}
        exec(compile(res.normalized_atomic_code, "<synthetic_clamp>", "exec"), ns)
        fn = ns["clamp_or_raise"]
        self.assertEqual(fn(5, 0, 10), 5)
        self.assertEqual(fn(-2, 0, 10), 0)
        self.assertEqual(fn(99, 0, 10), 10)
        with self.assertRaises(ValueError):
            fn(5, 10, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
