"""Comprehensive unittest suite for Research.universal_solver (SyPet + TyGar + EUSolver + PseudoCoup Gate)."""

from __future__ import annotations

import datetime
import math
import sys
import tempfile
import unittest
import urllib.parse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Research.universal_solver import (  # noqa: E402
    CallableUniverse,
    EUSolverConfig,
    EUSolverDT,
    SyPetConfig,
    SyPetTyGarNet,
    UniversalMechanicalSolver,
    values_equal,
)
from Research.universal_solver.python_construct_gate import build_construct_cases  # noqa: E402
from Research.functional_v1.solver_bridge import SolverCoNodeBridge  # noqa: E402


class TestUniversalSolver(unittest.TestCase):
    def test_1_all_pseudocoup_python_construct_atlas_gates_pass(self) -> None:
        cases = build_construct_cases()
        self.assertGreaterEqual(len(cases), 12)
        failures = []
        for name, fn in cases:
            ok, detail = fn()
            if not ok:
                failures.append(f"{name}: {detail}")
        self.assertEqual(failures, [], f"Construct gate failures: {failures}")

    def test_2_sypet_petri_net_depth5_chain_with_clone_and_conflict_blocking(self) -> None:
        # Requires reusing an input twice (SyPet clone transition) AND chaining 5 transitions!
        class A:
            def __init__(self, v: int): self.v = v
        class B:
            def __init__(self, v: int): self.v = v
        class C:
            def __init__(self, v: int): self.v = v
        class D:
            def __init__(self, v: int): self.v = v
        class E:
            def __init__(self, v: int): self.v = v
            def __eq__(self, o): return isinstance(o, E) and self.v == o.v

        def step1(x: A) -> B: return B(x.v + 2)
        def step2(x: B) -> C: return C(x.v * 3)
        def step3_wrong(x: C) -> D: return D(x.v + 777)
        def step3(x: C) -> D: return D(x.v - 1)
        def step4(x: D, y: A) -> E: return E(x.v + y.v)

        traces = [
            {"inputs": {"x": A(2)}, "expected": step4(step3(step2(step1(A(2)))), A(2))},
            {"inputs": {"x": A(5)}, "expected": step4(step3(step2(step1(A(5)))), A(5))},
        ]
        u = CallableUniverse()
        for fn in (step1, step2, step3_wrong, step3, step4):
            u._wrap_python_callable(f"nom_{fn.__name__}", fn, fn.__name__, "nominated")
            u.namespace[fn.__name__] = fn
        net = SyPetTyGarNet(u, config=SyPetConfig(max_depth=6, max_sketches_per_depth=24, allow_clone_transitions=True))
        res = net.synthesize(["x"], traces)
        self.assertTrue(res.solved, f"Expected depth-5 clone+chain solve, got {res}")
        self.assertTrue(res.used_z3)
        self.assertGreaterEqual(res.max_depth_reached, 5)
        self.assertGreaterEqual(res.z3_conflict_clauses, 1)
        self.assertIn("step4(", res.best_expr or "")

    def test_3_tygar_refines_coarse_place_on_typeerror(self) -> None:
        # Depth-1 coarse transition raises TypeError on str; TyGar must split Text -> str, bytes, bytearray
        # and block the invalid edge so Round 1 solves via the 2-step concrete str->list->int chain!
        def bad_on_str(x):
            if not isinstance(x, bytes):
                raise TypeError("bytes required")
            return len(x) + 100

        def str_to_chars(x: str) -> list:
            if not isinstance(x, str):
                raise TypeError("str required")
            return list(x)

        def chars_score(xs: list) -> int:
            if not isinstance(xs, list):
                raise TypeError("list required")
            return len(xs) + 5

        traces = [
            {"inputs": {"x": "abc"}, "expected": 8},
            {"inputs": {"x": "hello"}, "expected": 10},
        ]
        u = CallableUniverse()
        u._wrap_python_callable("nom_bad_on_str", bad_on_str, "bad_on_str", "nominated")
        u._wrap_python_callable("nom_str_to_chars", str_to_chars, "str_to_chars", "nominated")
        u._wrap_python_callable("nom_chars_score", chars_score, "chars_score", "nominated")
        u.namespace.update({"bad_on_str": bad_on_str, "str_to_chars": str_to_chars, "chars_score": chars_score})
        net = SyPetTyGarNet(u, config=SyPetConfig(max_depth=3, max_sketches_per_depth=8, max_tygar_refinements=4, allow_clone_transitions=False))
        res = net.synthesize(["x"], traces)
        self.assertTrue(res.solved, f"Expected TyGar refined solve, got {res}")
        self.assertEqual(res.best_expr, "chars_score(str_to_chars(x))")
        self.assertGreaterEqual(res.tygar_refinements, 1)
        self.assertTrue(any("Text" in s for s in res.places_split), f"Expected Text split, got {res.places_split}")

    def test_4_eusolver_nested_three_way_decision_tree(self) -> None:
        # Three distinct branches requiring nested if / elif / else mechanically via ID3!
        traces = [
            {"inputs": {"x": -4}, "expected": 4},
            {"inputs": {"x": -1}, "expected": 1},
            {"inputs": {"x": 0}, "expected": 100},
            {"inputs": {"x": 3}, "expected": 6},
            {"inputs": {"x": 7}, "expected": 14},
        ]
        u = CallableUniverse()
        u.register_core_python_callables(sample_values=[-4, -1, 0, 3, 7, 100, 6, 14])
        eu = EUSolverDT(u, config=EUSolverConfig(max_term_depth=3, max_tree_depth=4))
        res = eu.synthesize("piecewise", ["x"], traces, extra_constants={"C2": 2, "C100": 100})
        self.assertTrue(res.solved, f"Expected 3-branch EUSolver solve: {res}")
        self.assertGreaterEqual(res.branch_count, 3)
        ns = {"C2": 2, "C100": 100}
        exec(compile(res.python_code or "", "<dt>", "exec"), ns)
        fn = ns["piecewise"]
        self.assertEqual(fn(-9), 9)
        self.assertEqual(fn(0), 100)
        self.assertEqual(fn(11), 22)

    def test_5_solver_bridge_integration_and_seven_arg_no_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bridge = SolverCoNodeBridge(Path(td) / "cache.json")
            ctx = "def sum7(a, b, c, d, e, f, g):\n    return a + b + c + d + e + f + g\n"
            train_io = [
                {"inputs": {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6, "g": 7}, "output": 28},
                {"inputs": {"a": 10, "b": 0, "c": 1, "d": 2, "e": 3, "f": 4, "g": 5}, "output": 25},
            ]
            # Verify extract_one_hop_helper_ops no longer drops 7-arg helpers!
            ops = bridge.extract_one_hop_helper_ops(ctx, sample_traces=train_io)
            self.assertTrue(any("sum7" in op.name for op in ops), f"7-arg helper dropped: {[o.name for o in ops]}")

            # Verify SolverCoNodeBridge delegates branching tasks to UniversalMechanicalSolver (EUSolver DT)!
            branch_io = [
                {"inputs": {"data": [1, 2]}, "output": [1, 2]},
                {"inputs": {"data": (3, 4)}, "output": [3, 4]},
                {"inputs": {"data": "hi"}, "output": ["hi"]},
                {"inputs": {"data": 9}, "output": [9]},
                {"inputs": {"data": ""}, "output": []},
                {"inputs": {"data": None}, "output": []},
            ]
            res = bridge.synthesize_universal_from_rung0(
                "makelist", ["data"], branch_io, use_tower=False
            )
            self.assertTrue(res.get("ok"), f"Bridge failed branching makelist: {res}")
            self.assertEqual(res.get("engine_used"), "EUSOLVER_DT")
            ns = {}
            exec(compile(res["composed_code"], "<bridge>", "exec"), ns)
            self.assertEqual(ns["makelist"](0), [])
            self.assertEqual(ns["makelist"](7), [7])
            self.assertEqual(ns["makelist"]((1, 2)), [1, 2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
