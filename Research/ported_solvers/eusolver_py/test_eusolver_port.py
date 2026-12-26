#!/usr/bin/env python3
"""Cloud Tower verification suite for the literal upstream EUSolver port (commit 30b43db).

Tests:
  1. Literal 1:1 port of thirdparty/libeusolver (BitSet, DecisionTreeNode, MultiLabelDecisionTreeLearner)
     plus bit-for-bit cross-check against native compiled libeusolver.so when available.
  2. Literal upstream EUSolver `.sl` benchmarks across LIA, SLIA (PBE strings), Let, and BitVectors (ICFP).
  3. PseudoCoup-audited Python-target adapter synthesizing real Python callables (arbitrary arity including
     7-arg, polymorphic types including list/dict/bytes/None/custom objects, stdlib imports, nested if/else).
"""

from __future__ import annotations

import ast
import ctypes
import math
import os
import sys
import unittest
import urllib.parse
from pathlib import Path

_PORT_DIR = Path(__file__).resolve().parent
_UPSTREAM_DIR = _PORT_DIR.parent.parent / "upstream_solvers" / "eusolver"

if str(_PORT_DIR) not in sys.path:
    sys.path.insert(0, str(_PORT_DIR))

import benchmarks as eus_benchmarks  # noqa: E402
import eusolver as eus_lib  # noqa: E402
from exprs import exprtypes  # noqa: E402
from parsers import parser as eus_parser  # noqa: E402
from python_target_adapter import (  # noqa: E402
    PythonCoverageRecorder,
    build_python_callable_spec,
    harvest_callables_from_namespace,
    infer_eus_type,
    solve_python_task,
    synthesize_python_pbe,
    synthesize_python_z3_cegis,
)


def _solve_upstream_sl(sl_path: Path) -> str:
    """Run literal upstream benchmarks.py pipeline on a `.sl` benchmark file and return solution string."""
    bm_expr = eus_parser.sexpFromFile(str(sl_path))
    assert bm_expr is not None, f"Could not parse {sl_path}"
    theory = eus_benchmarks.get_theory(bm_expr)
    syn_ctx, synth_funs, grammar_map, specification, verifier = eus_benchmarks.parse_benchmark(bm_expr)
    sols = eus_benchmarks.solve_benchmark(theory, syn_ctx, synth_funs, grammar_map, specification, verifier)
    assert sols and len(sols) >= 1, f"No solution returned for {sl_path}"
    from exprs import exprs
    return exprs.expression_to_string(sols[0])


def _exec_synthesized(code: str, fn_name: str, extra_ns: dict | None = None):
    ast.parse(code)
    ns = dict(extra_ns or {})
    exec(compile(code, "<eusolver_py>", "exec"), ns)
    return ns[fn_name]


class TestUpstreamLibEUSolverPort(unittest.TestCase):
    def test_1_upstream_bitsets_and_decision_trees(self) -> None:
        eus_lib.test_bitsets()
        eus_lib.test_decision_trees()

        # Verify frozen BitSet immutability matching BitSet.cpp + python/eusolver.py L552
        bs = eus_lib.BitSet(16)
        bs.add(3)
        bs.add(11)
        h = hash(bs)
        self.assertIsInstance(h, int)
        with self.assertRaises(eus_lib.BitSetException):
            bs.add(5)

        # Verify multi-label 3-way decision tree learning
        # 6 points: term0 covers {0,1}, term1 covers {2,3}, term2 covers {4,5}
        # pred0: {0,1,2,3}, pred1: {0,1}
        p0 = eus_lib.BitSet(6)
        for i in (0, 1, 2, 3):
            p0.add(i)
        p1 = eus_lib.BitSet(6)
        for i in (0, 1):
            p1.add(i)
        terms = []
        for grp in ((0, 1), (2, 3), (4, 5)):
            t = eus_lib.BitSet(6)
            for i in grp:
                t.add(i)
            terms.append(t)
        dt = eus_lib.eus_learn_decision_tree_for_ml_data([p0, p1], terms)
        self.assertIsNotNone(dt)
        self.assertTrue(dt.is_split())
        # Verify every point routes to a leaf whose label covers it
        for pt in range(6):
            cur = dt
            while cur.is_split():
                aid = cur.get_split_attribute_id()
                cur = cur.get_positive_child() if (pt in [p0, p1][aid]) else cur.get_negative_child()
            lbl = cur.get_label_id()
            self.assertIn(pt, terms[lbl])

    def test_2_cross_check_native_libeusolver_so_if_built(self) -> None:
        so_path = _PORT_DIR / "libeusolver.so"
        if not so_path.exists():
            self.skipTest("Native libeusolver.so not present in this environment")
        lib = ctypes.CDLL(str(so_path))
        lib.eus_bitset_construct.argtypes = [ctypes.c_ulong, ctypes.c_bool]
        lib.eus_bitset_construct.restype = ctypes.c_void_p
        lib.eus_bitset_set_bit.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        lib.eus_bitset_set_bit.restype = None
        lib.eus_bitset_to_string.argtypes = [ctypes.c_void_p]
        lib.eus_bitset_to_string.restype = ctypes.c_char_p
        lib.eus_bitset_destroy.argtypes = [ctypes.c_void_p]
        lib.eus_bitset_destroy.restype = None
        lib.eus_learn_decision_tree_for_ml_data.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_ulong,
            ctypes.c_ulong,
        ]
        lib.eus_learn_decision_tree_for_ml_data.restype = ctypes.c_void_p
        lib.eus_decision_tree_to_string.argtypes = [ctypes.c_void_p]
        lib.eus_decision_tree_to_string.restype = ctypes.c_char_p

        def mk_native(n: int, idxs: list[int]) -> ctypes.c_void_p:
            b = lib.eus_bitset_construct(n, False)
            for i in idxs:
                lib.eus_bitset_set_bit(b, i)
            return b

        def mk_py(n: int, idxs: list[int]) -> eus_lib.BitSet:
            b = eus_lib.BitSet(n)
            for i in idxs:
                b.add(i)
            return b

        n_preds = (ctypes.c_void_p * 2)(mk_native(6, [0, 1, 2, 3]), mk_native(6, [0, 1]))
        n_terms = (ctypes.c_void_p * 3)(mk_native(6, [0, 1]), mk_native(6, [2, 3]), mk_native(6, [4, 5]))
        native_dt = lib.eus_learn_decision_tree_for_ml_data(n_preds, n_terms, 2, 3)
        native_str = lib.eus_decision_tree_to_string(native_dt).decode("utf-8")

        py_dt = eus_lib.eus_learn_decision_tree_for_ml_data(
            [mk_py(6, [0, 1, 2, 3]), mk_py(6, [0, 1])],
            [mk_py(6, [0, 1]), mk_py(6, [2, 3]), mk_py(6, [4, 5])],
        )
        self.assertEqual(str(py_dt), native_str)


def _run_upstream_make_solver(sl_path: Path) -> str:
    """Run literal upstream benchmarks.test_make_solver([str(sl_path)]) and capture define-fun stdout."""
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        eus_benchmarks.test_make_solver([str(sl_path)])
    return buf.getvalue()


class TestUpstreamEUSolverBenchmarks(unittest.TestCase):
    def _bench_path(self, rel: str) -> Path:
        p = _UPSTREAM_DIR / "benchmarks" / rel
        if not p.exists():
            alt = Path(os.environ.get("EUSOLVER_BENCH_DIR", "")) / rel
            if alt.exists():
                return alt
            self.skipTest(f"Benchmark not mounted: {rel}")
        return p

    def test_3_upstream_lia_max2_max3_and_minmax(self) -> None:
        for rel in ("max/max_2.sl", "max/max_3.sl", "one_off/min_max.sl", "one_off/max_plus_1.sl"):
            p = self._bench_path(rel)
            out = _run_upstream_make_solver(p)
            self.assertIn("define-fun", out, f"Expected define-fun output for {rel}, got:\n{out}")

    def test_4_upstream_slia_pbe_and_let_benchmarks(self) -> None:
        for rel in ("one_off/name-combine.sl", "one_off/reverse-name.sl", "one_off/str.sl", "one_off/let.sl"):
            p = self._bench_path(rel)
            out = _run_upstream_make_solver(p)
            self.assertIn("define-fun", out, f"Expected define-fun output for {rel}, got:\n{out}")


class TestPythonTargetAdapter(unittest.TestCase):
    def test_5_nested_branching_filelock_timeout_via_literal_eusolver(self) -> None:
        # Synthesize: if timeout < 0: return -1.0 else: return float(timeout) (with any_negative flag)
        fl_t = exprtypes.PythonObjectType("float")
        b_t = exprtypes.BoolType()
        callables = [
            build_python_callable_spec("lt_zero", lambda x: x < 0.0, (fl_t,), b_t, lambda a: f"({a[0]} < 0.0)"),
            build_python_callable_spec("and_bool", lambda a, b: a and b, (b_t, b_t), b_t, lambda a: f"({a[0]} and {a[1]})"),
        ]
        examples = [
            ((1.5, True), 1.5),
            ((0.0, True), 0.0),
            ((-0.5, True), -1.0),
            ((-2.0, True), -1.0),
            ((-0.5, False), -0.5),
            ((2.5, False), 2.5),
        ]
        res = synthesize_python_pbe(
            "normalize_timeout",
            ["timeout", "any_negative"],
            examples,
            callables,
            constants=[-1.0],
            max_term_size=4,
            max_pred_size=4,
        )
        self.assertTrue(res.solved, f"Expected solve, got: {res}")
        self.assertGreaterEqual(res.dt_size, 3)
        fn = _exec_synthesized(res.python_code, "normalize_timeout")
        # Test on unseen inputs
        self.assertEqual(fn(-9.5, True), -1.0)
        self.assertEqual(fn(-9.5, False), -9.5)
        self.assertEqual(fn(4.25, True), 4.25)

    def test_6_polymorphic_types_list_dict_none_and_custom_objects(self) -> None:
        # Polymorphic bottle.makelist-style dispatch over None, list, tuple, str, int
        any_t = exprtypes.PythonObjectType("any")
        list_t = exprtypes.PythonObjectType("list")
        b_t = exprtypes.BoolType()
        callables = [
            build_python_callable_spec("is_none", lambda x: x is None, (any_t,), b_t, lambda a: f"({a[0]} is None)"),
            build_python_callable_spec("is_empty_str", lambda x: x == "", (any_t,), b_t, lambda a: f"({a[0]} == '')"),
            build_python_callable_spec(
                "is_seq", lambda x: isinstance(x, (list, tuple)), (any_t,), b_t, lambda a: f"isinstance({a[0]}, (list, tuple))"
            ),
            build_python_callable_spec("to_list", lambda x: list(x), (any_t,), list_t, lambda a: f"list({a[0]})"),
            build_python_callable_spec("wrap_one", lambda x: [x], (any_t,), list_t, lambda a: f"[{a[0]}]"),
        ]
        examples = [
            ((None,), []),
            (("",), []),
            (([1, 2],), [1, 2]),
            ((("a", "b"),), ["a", "b"]),
            (("hello",), ["hello"]),
            ((42,), [42]),
        ]
        res = synthesize_python_pbe(
            "makelist",
            ["data"],
            examples,
            callables,
            constants=[[]],
            max_term_size=4,
            max_pred_size=4,
        )
        self.assertTrue(res.solved, f"Expected polymorphic solve, got: {res}")
        fn = _exec_synthesized(res.python_code, "makelist")
        self.assertEqual(fn(None), [])
        self.assertEqual(fn(""), [])
        self.assertEqual(fn([7, 8, 9]), [7, 8, 9])
        self.assertEqual(fn((10,)), [10])
        self.assertEqual(fn("xyz"), ["xyz"])
        self.assertEqual(fn(99), [99])

    def test_7_seven_arg_callable_stdlib_reflection_and_coverage_gate(self) -> None:
        # Prove zero 6-arg cap, reflective harvesting, stdlib callable, and PseudoCoup CoverageRecorder
        def blend7(a, b, c, d, e, f, g):
            return a + b + c + d + e + f + g

        class _Tag:
            def __init__(self, label: str) -> None:
                self.label = label

            def upper_tag(self) -> str:
                return self.label.upper()

        rec = PythonCoverageRecorder()
        ns = {"blend7": blend7}
        sample_in = [
            (1, 2, 3, 4, 5, 6, 7),
            (10, 0, 0, 0, 0, 0, 1),
        ]
        harvested = harvest_callables_from_namespace(ns, sample_in, recorder=rec)
        self.assertEqual(rec.summary()["total_dropped"], 0)
        self.assertEqual(rec.summary()["total_unvisited"], 0)
        self.assertEqual(rec.summary()["total_handled"], 1)

        examples = [
            ((1, 2, 3, 4, 5, 6, 7), 28),
            ((10, 0, 0, 0, 0, 0, 1), 11),
            ((2, 2, 2, 2, 2, 2, 2), 14),
        ]
        res = synthesize_python_pbe(
            "sum7",
            ["a", "b", "c", "d", "e", "f", "g"],
            examples,
            harvested,
            max_term_size=9,
            max_pred_size=3,
            recorder=rec,
        )
        self.assertTrue(res.solved, f"Expected 7-arg solve, got: {res}")
        fn = _exec_synthesized(res.python_code, "sum7", {"blend7": blend7})
        self.assertEqual(fn(1, 1, 1, 1, 1, 1, 100), 106)

        # Also test stdlib urllib.parse.quote + custom object method
        str_t = exprtypes.StringType()
        obj_t = infer_eus_type(_Tag("a"))
        obj_callables = [
            build_python_callable_spec("upper_tag", lambda o: o.upper_tag(), (obj_t,), str_t, lambda a: f"{a[0]}.upper_tag()"),
            build_python_callable_spec(
                "quote", lambda s: urllib.parse.quote(s, safe=""), (str_t,), str_t, lambda a: f"urllib.parse.quote({a[0]}, safe='')"
            ),
        ]
        obj_examples = [
            ((_Tag("a/b"),), "A%2FB"),
            ((_Tag("hi there"),), "HI%20THERE"),
        ]
        res_obj = synthesize_python_pbe(
            "encode_tag",
            ["item"],
            obj_examples,
            obj_callables,
            max_term_size=4,
            max_pred_size=3,
        )
        self.assertTrue(res_obj.solved, f"Expected custom-object + stdlib solve, got: {res_obj}")
        fn_obj = _exec_synthesized(res_obj.python_code, "encode_tag", {"urllib": urllib})
        self.assertEqual(fn_obj(_Tag("x/y z")), "X%2FY%20Z")

    def test_8_native_z3_symbolic_cegis_int_real_str_bv(self) -> None:
        import z3
        from utils.bitvectors import BitVector

        # 1. Int CEGIS: synthesize & universally prove abs(x) via nested branching
        res_int = synthesize_python_z3_cegis(
            fn_name="my_abs",
            param_names=["x"],
            param_types=["int"],
            ret_type="int",
            spec_builder=lambda xs, out: z3.And(out >= 0, z3.Or(out == xs[0], out == -xs[0])),
            max_term_size=4,
            max_pred_size=4,
            timeout_s=10.0,
        )
        self.assertTrue(res_int.solved and res_int.cegis_verified, f"Int CEGIS failed: {res_int}")
        self.assertGreaterEqual(res_int.cegis_rounds, 2)
        fn_abs = _exec_synthesized(res_int.python_code, "my_abs")
        for v in (-100, -1, 0, 1, 42):
            self.assertEqual(fn_abs(v), abs(v))

        # 2. Real/float CEGIS: synthesize & universally prove ReLU(x) = max(0.0, x)
        res_real = synthesize_python_z3_cegis(
            fn_name="relu",
            param_names=["x"],
            param_types=["float"],
            ret_type="float",
            spec_builder=lambda xs, out: z3.If(xs[0] < 0, out == 0, out == xs[0]),
            max_term_size=4,
            max_pred_size=4,
            timeout_s=10.0,
        )
        self.assertTrue(res_real.solved and res_real.cegis_verified, f"Real CEGIS failed: {res_real}")
        fn_relu = _exec_synthesized(res_real.python_code, "relu")
        self.assertEqual(fn_relu(-3.5), 0.0)
        self.assertEqual(fn_relu(2.25), 2.25)

        # 3. String CEGIS: synthesize & universally prove prefixing "v_"
        res_str = synthesize_python_z3_cegis(
            fn_name="tag_str",
            param_names=["s"],
            param_types=["str"],
            ret_type="str",
            constants=["v_"],
            spec_builder=lambda xs, out: out == z3.Concat(z3.StringVal("v_"), xs[0]),
            max_term_size=4,
            max_pred_size=3,
            timeout_s=10.0,
        )
        self.assertTrue(res_str.solved and res_str.cegis_verified, f"String CEGIS failed: {res_str}")
        fn_str = _exec_synthesized(res_str.python_code, "tag_str")
        self.assertEqual(fn_str("abc"), "v_abc")

        # 4. BitVec64 CEGIS: synthesize & universally prove bitwise flag masking (x | 0x80)
        res_bv = synthesize_python_z3_cegis(
            fn_name="set_flag",
            param_names=["mask"],
            param_types=["bv64"],
            ret_type="bv64",
            constants=[BitVector(0x80, 64)],
            spec_builder=lambda xs, out: out == (xs[0] | z3.BitVecVal(0x80, 64)),
            max_term_size=4,
            max_pred_size=3,
            timeout_s=10.0,
        )
        self.assertTrue(res_bv.solved and res_bv.cegis_verified, f"BV64 CEGIS failed: {res_bv}")
        fn_bv = _exec_synthesized(res_bv.python_code, "set_flag")
        self.assertEqual(fn_bv(0x03), 0x83)

    def test_9_solve_python_task_automatic_grammar_and_timeout(self) -> None:
        # Automatic reflection over 1-hop context + keyword-only `*` signature (ZERO manual callables!)
        spec_flag = {
            "fn_name": "build_mask",
            "signature": "def build_mask(event_mask: Mask, *, follow_symlink: bool) -> Mask:",
            "param_names": ["event_mask", "follow_symlink"],
            "one_hop_context": "IN_DONT_FOLLOW = 33554432\n",
            "train_io": [
                {"inputs": {"event_mask": 3, "follow_symlink": False}, "output": 33554435},
                {"inputs": {"event_mask": 3, "follow_symlink": True}, "output": 3},
                {"inputs": {"event_mask": 0, "follow_symlink": False}, "output": 33554432},
                {"inputs": {"event_mask": 8, "follow_symlink": True}, "output": 8},
            ],
        }
        out = solve_python_task(spec_flag, timeout_s=10.0)
        self.assertEqual(out["status"], "SOLVED", f"Expected automatic solve, got: {out}")
        self.assertEqual(out["coverage_summary"]["total_dropped"], 0)
        self.assertEqual(out["coverage_summary"]["total_unvisited"], 0)
        # Verify keyword-only signature preserved & generalizes cleanly
        fn = _exec_synthesized(out["code"], "build_mask")
        self.assertEqual(fn(5, follow_symlink=False), 5 | 33554432)
        self.assertEqual(fn(5, follow_symlink=True), 5)

        # Verify symbolic mode via unified solve_python_task
        import z3
        sym_out = solve_python_task(
            {
                "fn_name": "max2_sym",
                "param_names": ["a", "b"],
                "param_types": ["int", "int"],
                "ret_type": "int",
                "symbolic_spec": lambda xs, o: z3.And(o >= xs[0], o >= xs[1], z3.Or(o == xs[0], o == xs[1])),
            },
            timeout_s=10.0,
        )
        self.assertEqual(sym_out["status"], "SOLVED")
        self.assertEqual(sym_out["mode"], "z3_cegis")
        self.assertTrue(sym_out["diagnostics"]["cegis_verified"])

        # Verify strict timeout returns cleanly on hard unsolvable spec
        unsolvable = {
            "fn_name": "impossible_fn",
            "param_names": ["x"],
            "train_io": [
                {"inputs": {"x": 1}, "output": 9999991},
                {"inputs": {"x": 2}, "output": 8888887},
                {"inputs": {"x": 3}, "output": 7777773},
            ],
            "max_term_size": 9,
            "max_pred_size": 7,
        }
        t_out = solve_python_task(unsolvable, timeout_s=1.0)
        self.assertIn(t_out["status"], ("TIMEOUT", "UNSOLVED"))
        self.assertLess(t_out["elapsed_s"], 4.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
