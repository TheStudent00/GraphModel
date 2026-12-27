"""Unit & integration tests for Functional v1.5 Abundant Verifier (loud errors, qualname resolution, cross-type, diverse slicing, output-balanced scoring)."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from functional_v1 import abundant_verifier as av


class TestAbundantVerifierV15(unittest.TestCase):
    def test_1_loud_error_on_batch_parse_failure_and_no_broken_cache_written(self) -> None:
        task = {
            "fn_id": "T_BROKEN_BATCH",
            "fn_name": "foo",
            "package": "nonexistent_pkg",
            "rel_file": "nonexistent_pkg/mod.py",
            "one_hop_context": "",
            "verified_train_io": [{"inputs": {"x": 1}, "output": 2}],
            "verified_heldout_io": [{"inputs": {"x": 99}, "output": 100}],
        }
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "cache"
            with mock.patch.object(av, "_run_tower_python", return_value="SSH timeout / garbage without frame"):
                with self.assertRaises(av.AbundantPoolBuildError):
                    av.build_abundant_verifier_pools_batch_on_tower([task], cache_dir=cdir, strict_fail=True)
            # Crucially: ZERO broken cache files written!
            self.assertEqual(list(cdir.glob("*.json")), [])

    def test_2_loud_error_on_gold_missing_and_stale_broken_cache_refused(self) -> None:
        task = {
            "fn_id": "T_MISSING_GOLD",
            "fn_name": "missing_fn",
            "package": "p",
            "rel_file": "p.py",
            "one_hop_context": "",
            "verified_train_io": [{"inputs": {"x": 1}, "output": 2}],
            "verified_heldout_io": [{"inputs": {"x": 9}, "output": 10}],
        }
        err_payload = {
            "ok": True,
            "results": {
                "T_MISSING_GOLD": {
                    "ok": False,
                    "cases": [],
                    "error": "NameError: Gold function 'missing_fn' not found",
                }
            },
        }
        import base64

        framed = "FV14_GOLD_B64_BEGIN:" + base64.b64encode(json.dumps(err_payload).encode()).decode() + ":FV14_GOLD_B64_END"
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "cache"
            with mock.patch.object(av, "_run_tower_python", return_value=framed):
                with self.assertRaises(av.AbundantPoolBuildError) as ctx:
                    av.build_abundant_verifier_pools_batch_on_tower([task], cache_dir=cdir, strict_fail=True)
            self.assertIn("missing_fn", str(ctx.exception))
            self.assertEqual(list(cdir.glob("*.json")), [])

    def test_3_resolve_gold_callable_handles_class_staticmethod_qualname(self) -> None:
        codec_ns: dict = {}
        exec(compile(av._TOWER_COMMON_CODEC, "<codec>", "exec"), codec_ns)
        resolve_fn = codec_ns["resolve_gold_callable"]

        class _DummyDistro:
            @staticmethod
            def _parse_release(line: str) -> dict:
                return {"name": line.strip()}

        class _DummyWatch:
            @staticmethod
            def build_event_mask(event_mask: int, *, follow_symlink: bool) -> int:
                return event_mask if follow_symlink else (event_mask | (1 << 25))

        ns = {"LinuxDistribution": _DummyDistro, "InotifyWatchGroup": _DummyWatch}
        f1 = resolve_fn(ns, "_parse_release", qualname="LinuxDistribution._parse_release")
        f2 = resolve_fn(ns, "build_event_mask", qualname="InotifyWatchGroup.build_event_mask")
        self.assertIsNotNone(f1)
        self.assertIsNotNone(f2)
        self.assertEqual(f1(" Ubuntu "), {"name": "Ubuntu"})
        self.assertEqual(f2(3, follow_symlink=False), 3 | (1 << 25))

    def test_4_cross_type_mutator_covers_polymorphic_and_special_floats(self) -> None:
        seeds = [{"inputs": {"data": "hello world"}, "output": ["hello world"]}]
        heldout = [{"data": "secret"}]
        mut = av.RecursiveValueMutator(seed=99)
        inps = mut.generate_inputs(seeds, heldout, target_count=400)
        types_seen = {type(av.decode_value(r["data"])).__name__ for r in inps}
        for expected_t in ("NoneType", "bool", "int", "float", "str", "bytes", "list", "tuple", "set", "dict"):
            self.assertIn(expected_t, types_seen, msg=f"Missing cross-type {expected_t} in {types_seen}")

        # Float seed covers nan/inf/-inf cleanly
        f_seeds = [{"inputs": {"timeout": 1.0, "any_negative": True}, "output": 1.0}]
        f_inps = av.RecursiveValueMutator(seed=101).generate_inputs(f_seeds, [], target_count=200)
        f_vals = [av.decode_value(r["timeout"]) for r in f_inps if isinstance(av.decode_value(r["timeout"]), float)]
        self.assertTrue(any(math.isnan(v) for v in f_vals))
        self.assertTrue(any(math.isinf(v) and v > 0 for v in f_vals))

    def test_5_select_diverse_pool_slice_and_output_balanced_score_defeat_lopsided_stub(self) -> None:
        # Build a lopsided pool: 90 positive cases returning x, 5 negative returning -1.0, 5 nan returning "nan"
        train_io = [{"inputs": {"x": float(i)}, "output": float(i)} for i in (1, 2, 3, 4)]
        pool = list(train_io)
        for i in range(5, 95):
            pool.append({"inputs": {"x": float(i)}, "output": float(i)})
        for i in range(1, 6):
            pool.append({"inputs": {"x": -float(i)}, "output": -1.0})
        for _ in range(5):
            pool.append({"inputs": {"x": av.encode_value(float("nan"))}, "output": "nan"})
        # Also test polymorphic input-type slice diversity
        poly_pool = [
            {"inputs": {"data": "a"}, "output": ["a"]},
            {"inputs": {"data": "b"}, "output": ["b"]},
            {"inputs": {"data": ""}, "output": []},
            {"inputs": {"data": 0}, "output": []},
            {"inputs": {"data": 3}, "output": [3]},
            {"inputs": {"data": None}, "output": []},
            {"inputs": {"data": [1, 2]}, "output": [1, 2]},
        ]
        sl = av.select_diverse_pool_slice(poly_pool, train_io=[poly_pool[0]], k=6, include_train=True)
        self.assertEqual(len(sl), 6)
        sl_types = {type(av.decode_value(c["inputs"]["data"])).__name__ for c in sl}
        self.assertGreaterEqual(len(sl_types), 4)

        # Output-balanced score on a 2-bucket lopsided pool (90 True, 10 False): constant True stub gets 0.50 not 0.90!
        lopsided = [{"inputs": {"n": i}, "output": True} for i in range(90)] + [
            {"inputs": {"n": -i - 1}, "output": False} for i in range(10)
        ]
        stub_res = av.verify_against_abundant_pool(
            "def is_pos(n):\n    return True\n",
            "is_pos",
            lopsided,
            use_tower=False,
            max_counterexamples=3,
        )
        self.assertTrue(stub_res["compile_ok"])
        self.assertEqual(stub_res["passed"], 90)
        self.assertAlmostEqual(stub_res["raw_pass_rate"], 0.9, places=4)
        self.assertAlmostEqual(stub_res["output_balanced_score"], 0.5, places=4)
        self.assertFalse(stub_res["all_passed"])
        self.assertGreaterEqual(len(stub_res["contrasting_counterexamples"]), 1)

        good_res = av.verify_against_abundant_pool(
            "def is_pos(n):\n    return n >= 0\n",
            "is_pos",
            lopsided,
            use_tower=False,
        )
        self.assertTrue(good_res["all_passed"])
        self.assertAlmostEqual(good_res["output_balanced_score"], 1.0, places=4)

    def test_6_on_demand_rng_preserves_many_to_one_branches_and_custom_constructors(self) -> None:
        # 1. Filelock-style many-to-one clamping: must keep abundant (timeout < 0, any_negative=True) cases!
        fl_seeds = [
            {"inputs": {"timeout": -1.0, "any_negative": True}, "output": -1.0},
            {"inputs": {"timeout": 0.0, "any_negative": True}, "output": 0.0},
            {"inputs": {"timeout": 0.5, "any_negative": True}, "output": 0.5},
        ]
        heldout = [{"timeout": -0.5, "any_negative": True}]
        gen = av.OnDemandRNGGenerator(seed=42)
        inps = gen.generate_on_demand_inputs(
            fl_seeds,
            heldout,
            target_count=1000,
            signature="def timeout_behavior(timeout: float, *, any_negative: bool) -> float | str:",
        )
        # Evaluate against exact filelock gold rule
        gold_cases = []
        for enc_i in inps:
            t_v = av.decode_value(enc_i["timeout"])
            flag = av.decode_value(enc_i["any_negative"])
            if not isinstance(t_v, (int, float)) or isinstance(t_v, bool) or not isinstance(flag, bool):
                continue
            out = "nan" if math.isnan(t_v) else (-1.0 if (t_v == math.inf or (flag and t_v < 0)) else t_v)
            gold_cases.append({"inputs": enc_i, "output": av.encode_value(out)})
        pool = av.select_balanced_and_rng_pool(gold_cases, fl_seeds, target_pool_size=600, rng_seed=42)
        neg_true = [
            c for c in pool
            if isinstance(av.decode_value(c["inputs"]["timeout"]), float)
            and not math.isinf(av.decode_value(c["inputs"]["timeout"]))
            and av.decode_value(c["inputs"]["timeout"]) < 0
            and av.decode_value(c["inputs"]["any_negative"]) is True
        ]
        self.assertGreaterEqual(len(neg_true), 30, msg=f"Many-to-one neg_true branch starved: only {len(neg_true)} cases")
        # Strictly disjoint from heldout!
        self.assertNotIn(av.canon_input_key(heldout[0]), {av.canon_input_key(c["inputs"]) for c in pool})

        # 2. Bottle makelist-style polymorphic falsy many-to-one [] bucket preserved!
        mk_seeds = [{"inputs": {"data": "hello"}, "output": ["hello"]}]
        mk_inps = av.OnDemandRNGGenerator(seed=77).generate_on_demand_inputs(
            mk_seeds, [], target_count=1000, signature="def makelist(data):"
        )
        mk_gold = []
        for enc_i in mk_inps:
            dv = av.decode_value(enc_i["data"])
            if isinstance(dv, (tuple, list, set, dict)):
                out = list(dv)
            elif dv:
                out = [dv]
            else:
                out = []
            mk_gold.append({"inputs": enc_i, "output": av.encode_value(out)})
        mk_pool = av.select_balanced_and_rng_pool(mk_gold, mk_seeds, target_pool_size=600, rng_seed=77)
        falsy_vals = {repr(av.decode_value(c["inputs"]["data"])) for c in mk_pool if c["output"] == []}
        self.assertIn("''", falsy_vals)
        self.assertIn("0", falsy_vals)
        self.assertIn("None", falsy_vals)

        # 3. Recursive custom class constructor instantiation + object_repr encode idempotency!
        class _Point:
            def __init__(self, x: int, y: float, label: str = "p") -> None:
                self.x = x
                self.y = y
                self.label = label

        pt = gen.generate_from_constructor(_Point)
        self.assertIsInstance(pt, _Point)
        self.assertIsInstance(pt.x, int)
        self.assertIsInstance(pt.y, float)
        obj_rep = {"__type__": "object_repr", "cls": "type", "repr": "<class 'int'>"}
        self.assertEqual(av.encode_value(obj_rep), obj_rep)

        # 4. Contrasting failure bucketing prioritizes falsy & neg-flag edges!
        fails = [
            {"case_idx": i, "inputs": {"data": f"word_{i}"}, "expected": [f"word_{i}"], "got": ["wrong"]}
            for i in range(10)
        ] + [
            {"case_idx": 11, "inputs": {"data": ""}, "expected": [], "got": [""]},
            {"case_idx": 12, "inputs": {"data": 0}, "expected": [], "got": [0]},
        ]
        cexs = av.select_contrasting_failures(fails, max_k=3)
        cex_vals = [c["inputs"]["data"] for c in cexs]
        self.assertIn("", cex_vals)
        self.assertIn(0, cex_vals)

    def test_7_memory_guard_survives_huge_allocation_calendar_and_tabulate(self) -> None:
        import calendar

        codec_ns: dict = {}
        exec(compile(av._TOWER_COMMON_CODEC, "<codec>", "exec"), codec_ns)
        guarded_call = codec_ns["call_fn_with_timeout"]

        # Huge spacing allocation in stdlib calendar.formatstring must raise MemoryError cleanly, NOT OOM-kill!
        with self.assertRaises((MemoryError, OverflowError)):
            guarded_call(
                calendar.formatstring,
                {"cols": ["Mon", "Tue"], "colwidth": 20, "spacing": 1 << 48},
                timeout_s=0.5,
                mem_headroom_mb=256,
            )

        # Tabulate-style huge '-' * width allocation must also raise MemoryError cleanly!
        def _huge_pipe(colwidths, colaligns):
            return "|" + "|".join("-" * w for w in colwidths) + "|"

        with self.assertRaises((MemoryError, OverflowError)):
            guarded_call(
                _huge_pipe,
                {"colwidths": [1 << 48], "colaligns": ["left"]},
                timeout_s=0.5,
                mem_headroom_mb=256,
            )

        # Verify RLIMIT_AS was cleanly restored: normal calls succeed right after!
        ok_res = guarded_call(
            calendar.formatstring,
            {"cols": ["Mon", "Tue"], "colwidth": 6, "spacing": 2},
            timeout_s=0.5,
            mem_headroom_mb=256,
        )
        self.assertEqual(ok_res, calendar.formatstring(["Mon", "Tue"], 6, 2))


if __name__ == "__main__":
    unittest.main()
