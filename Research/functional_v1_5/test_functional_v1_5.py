"""Unit and integration tests for Functional v1.5 RCG Hypothesis-Refutation Cycle (run on Colab tower-submit)."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

from Research.functional_v1.abundant_verifier import encode_value
from Research.functional_v1.epistemic_rcg_adapter import EpistemicRCGAdapter
from Research.functional_v1.latent_vault import TwoTierLatentVault
from Research.functional_v1_5.hypothesis_engine import (
    build_docstring_preserving_reframe,
    restore_reframed_code,
    run_evidence_sensitivity_probe,
)
from Research.functional_v1_5.rcg_board_bridge import (
    RCGBoardBridge,
    extract_one_hop_file_imports,
)
from Research.functional_v1_5.v1_5_orchestrator import FunctionalV15Orchestrator
from Research.ported_solvers.shared_board.board import SharedSolverBoard


class _FakeHandle:
    def __init__(self, latent_id: str, sig64: List[float], n_tokens: int) -> None:
        self.latent_id = latent_id
        self.sig64 = sig64
        self.kv_layers = 48
        self.kv_seq_len = n_tokens
        self.top_tokens = []


class _FakeLatentBackend:
    """Deterministic zero-network fake backend for unit/integration testing on Colab tower-submit."""

    native_server_gain_supported = False

    def __init__(self, responses: List[str]) -> None:
        self._responses = list(responses)
        self._idx = 0
        self.prompts_seen: List[str] = []
        self.encode_calls = 0

    def encode_batch(self, items: List[Dict[str, Any]], max_vecs: int = 0) -> List[_FakeHandle]:
        out: List[_FakeHandle] = []
        for it in items:
            self.encode_calls += 1
            text = str(it.get("text") or "")
            vec = [((hash((text, i)) % 997) / 997.0) - 0.5 for i in range(64)]
            out.append(_FakeHandle(f"lat_{self.encode_calls}", vec, max(1, len(text.split()))))
        return out

    def generate(self, **kwargs: Any) -> Dict[str, Any]:
        self.prompts_seen.append(str(kwargs.get("prompt") or ""))
        if self._idx < len(self._responses):
            txt = self._responses[self._idx]
            self._idx += 1
        else:
            txt = self._responses[-1] if self._responses else ""
        return {"text": txt, "code": txt, "ast_valid": True, "gen_cache_hit": False}


class TestFunctionalV15(unittest.TestCase):
    def test_1_one_hop_file_imports_extraction(self) -> None:
        ctx = "import math\nfrom urllib.parse import quote\nimport subprocess\nfrom .local import hidden\n"
        info = extract_one_hop_file_imports(ctx)
        self.assertIn("math", info["imported_names"])
        self.assertIn("quote", info["imported_names"])
        self.assertNotIn("subprocess", info["namespace"])
        self.assertIn("math", info["namespace"])
        self.assertTrue(callable(info["namespace"]["quote"]))

    def test_2_docstring_preserving_reframe_and_kwonly_ast_restore(self) -> None:
        sig = "def timeout_behavior(timeout: float, *, any_negative: bool) -> float:"
        doc = (
            "Create timeout_behavior for filelock. "
            ":param float timeout: duration value; negative values clamp to -1.0 when any_negative is True."
        )
        exs = [{"inputs": {"timeout": -0.5, "any_negative": True}, "output": -1.0}]
        spec, meta = build_docstring_preserving_reframe(
            fn_name="timeout_behavior",
            signature=sig,
            docstring=doc,
            param_names=["timeout", "any_negative"],
            examples=exs,
            package="filelock",
        )
        self.assertIn("*", spec["signature"])
        self.assertNotIn("timeout_behavior", spec["docstring"])
        self.assertNotIn("filelock", spec["docstring"].lower())
        # Behavioral rule preserved!
        self.assertIn("negative values clamp to -1.0", spec["docstring"])
        self.assertIn("arg_0", spec["docstring"])
        self.assertIn("arg_1", spec["docstring"])

        reframed_code = "def transform_record(arg_0, *, arg_1):\n    return -1.0 if (arg_1 and arg_0 < 0) else arg_0\n"
        restored = restore_reframed_code(reframed_code, meta)
        self.assertIn("def timeout_behavior(timeout, *, any_negative):", restored)
        ns: Dict[str, Any] = {}
        exec(compile(restored, "<test>", "exec"), ns)
        self.assertEqual(ns["timeout_behavior"](-2.0, any_negative=True), -1.0)
        self.assertEqual(ns["timeout_behavior"](3.5, any_negative=True), 3.5)

    def test_3_rcg_board_bridge_roundtrip_and_hypotheses(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vault = TwoTierLatentVault(td)
            adapter = EpistemicRCGAdapter()
            backend = _FakeLatentBackend([])
            pkg_id, task_id = "pkg::demo", "task::demo"
            vault.register_node(pkg_id, designation="super_node", super_node_id=None, anchor_summary="demo")
            vault.register_node(task_id, designation="node", super_node_id=pkg_id, anchor_summary="demo fn")

            board = SharedSolverBoard("f", ["x", "flag"], signature="def f(x, flag):")
            board.add_example({"x": -2, "flag": True}, -1.0, origin="seed", cycle=0, solver="init")
            board.add_example({"x": 3, "flag": True}, 3.0, origin="seed", cycle=0, solver="init")
            board.export_partial_term("x", "mfs", 1, full_code="def f(x, flag):\n    return x")
            board.export_negative_constraint("unsat_no_straight_line", "mfs", 1, "needs branch split")

            bridge = RCGBoardBridge(vault, adapter)
            hyps = {
                "branch_partitions": ["x < 0", "x == 99999"],
                "nominated_callables": ["math.isnan"],
                "seam_splits": ["handle negative clamp"],
                "hypothesis_note": "split negative vs non-negative",
            }
            applied = bridge.apply_llm_hypotheses_to_board(board, hyps, cycle=1)
            self.assertIn("x < 0", applied["added_predicates"])
            self.assertEqual(len(applied["rejected_predicates"]), 1)
            self.assertIn("math.isnan", applied["added_callables"])
            self.assertTrue(callable(board.live_namespace.get("isnan")))

            counts = bridge.sync_board_to_rcg(board, backend, task_id=task_id, pkg_id=pkg_id, cycle=1)
            self.assertEqual(counts["rung0_examples"], 2)
            self.assertEqual(counts["partial_sub_nodes"], 1)
            self.assertEqual(counts["neg_co_nodes"], 1)
            brief = bridge.render_rcg_prompt_brief(board, cycle=2)
            self.assertIn("Negative-Constraint Co-Nodes", brief)
            self.assertIn("needs branch split", brief)
            self.assertIn("Falsified earlier hypotheses", brief)

    def test_4_orchestrator_immediate_pool_cex_and_mechanical_branch_handoff(self) -> None:
        """Prove Cycle 1 LLM wrong draft -> immediate full-pool CEX (no cx=0 starvation) -> LLM branch hypothesis -> mechanical EUSolver solves 100% pool!"""
        with tempfile.TemporaryDirectory() as td:
            vault = TwoTierLatentVault(td)
            adapter = EpistemicRCGAdapter()
            # Cycle 1 Step A: buggy LLM draft (misses negative branch)
            # Cycle 1 Step B: LLM emits branch_partitions ["x < 0"] -> mechanical board solves 100%!
            bad_draft = "def clamp_neg(x):\n    return x\n"
            hyp_json = json.dumps({
                "branch_partitions": ["x < 0"],
                "nominated_callables": ["abs"],
                "seam_splits": ["return 0 when x < 0 else x"],
                "hypothesis_note": "negative values must clamp to 0",
            })
            backend = _FakeLatentBackend([bad_draft, hyp_json])
            orch = FunctionalV15Orchestrator(
                vault,
                adapter,
                backend,
                use_tower=False,
                max_cycles=2,
                mech_cycles_per_turn=2,
                mech_total_timeout_s=15.0,
                mech_per_step_timeout_s=4.0,
            )
            pool = [
                {"inputs": {"x": encode_value(v)}, "output": encode_value(0 if v < 0 else v)}
                for v in range(-10, 40)
            ]
            task = {
                "fn_id": "SYNTH_CLAMP_NEG",
                "fn_name": "clamp_neg",
                "package": "demo",
                "signature": "def clamp_neg(x: int) -> int:",
                "param_names": ["x"],
                "self_sufficient_todo_docstring": "Return 0 if x is negative, else x.",
                "one_hop_context": "",
                "verified_train_io": [
                    {"inputs": {"x": 1}, "output": 1},
                    {"inputs": {"x": 5}, "output": 5},
                ],
                "verified_heldout_io": [
                    {"inputs": {"x": -100}, "output": 0},
                    {"inputs": {"x": 99}, "output": 99},
                ],
            }
            res = orch.run_task(task, pool, evaluate_heldout_after=True)
            v = res["v1_5"]
            self.assertTrue(v["solved_full_pool"])
            self.assertEqual(v["pool_passed"], len(pool))
            self.assertEqual(v["heldout_passed"], 2)
            self.assertTrue(v["winning_source"].startswith("mech_"))
            # Verify Step A got immediate pool counterexamples (zero cx=0 starvation!)
            self.assertGreater(res["cycle_traces"][0]["step_a_llm"]["pool_cex_added"], 0)

    def test_5_evidence_sensitivity_probe_detects_lock(self) -> None:
        same_code = "def args_to_key(base, args):\n    return base + args\n"
        backend = _FakeLatentBackend([same_code, same_code])
        res = run_evidence_sensitivity_probe(
            backend,
            fn_name="args_to_key",
            signature="def args_to_key(base, args):",
            docstring="Build cache key.",
            examples=[{"inputs": {"base": ("f",), "args": (1,)}, "output": ("f", 1, None)}],
        )
        self.assertTrue(res["attractor_locked"])
        self.assertGreaterEqual(res["ast_similarity"], 0.99)

    def test_6_persistent_reframe_stays_active_in_cycle_2(self) -> None:
        """Once Cycle 1 evidence-sensitivity probe confirms an attractor lock, Cycle 2 stays reframed and AST-restores."""
        with tempfile.TemporaryDirectory() as td:
            vault = TwoTierLatentVault(td)
            adapter = EpistemicRCGAdapter()
            locked_bad = "def args_to_key(base, args):\n    return (base[0],)\n"
            reframe_c1_bad = "def transform_record(arg_0, arg_1):\n    return (arg_0[0], arg_1[0])\n"
            hyp_c1 = json.dumps({"branch_partitions": [], "nominated_callables": [], "seam_splits": [], "hypothesis_note": "append None"})
            reframe_c2_good = "def transform_record(arg_0, arg_1):\n    return (arg_0[0], arg_1[0], None)\n"
            # Call order: C1 StepA, Probe true, Probe alt, C1 Reframe, C1 StepB hyp, C2 StepA (must be reframed!)
            backend = _FakeLatentBackend([locked_bad, locked_bad, locked_bad, reframe_c1_bad, hyp_c1, reframe_c2_good])
            orch = FunctionalV15Orchestrator(
                vault,
                adapter,
                backend,
                use_tower=False,
                max_cycles=2,
                mech_cycles_per_turn=1,
                mech_total_timeout_s=4.0,
                mech_per_step_timeout_s=1.0,
            )
            pool = [
                {"inputs": {"base": encode_value(("fib",)), "args": encode_value((i,))}, "output": encode_value(("fib", i, None))}
                for i in range(1, 12)
            ]
            task = {
                "fn_id": "SYNTH_REFRAME_PERSIST",
                "fn_name": "args_to_key",
                "package": "diskcache",
                "signature": "def args_to_key(base, args):",
                "param_names": ["base", "args"],
                "self_sufficient_todo_docstring": "Build cache key tuple from base and args.",
                "one_hop_context": "",
                "verified_train_io": pool[:3],
                "verified_heldout_io": [
                    {"inputs": {"base": encode_value(("fib",)), "args": encode_value((99,))}, "output": encode_value(("fib", 99, None))}
                ],
            }
            res = orch.run_task(task, pool, evaluate_heldout_after=True)
            v = res["v1_5"]
            self.assertTrue(v["reframe_triggered"])
            self.assertTrue(v["solved_full_pool"])
            self.assertEqual(v["heldout_passed"], 1)
            self.assertIn("def args_to_key(base, args):", res["final_code"])
            # Verify Cycle 2 Step A prompt used reframed transform_record (not reverted to args_to_key!)
            self.assertIn("def transform_record(arg_0, arg_1):", backend.prompts_seen[-1])

    def test_7_callable_profiles_json_roundtrip_rcg_projection_and_prompt_brief(self) -> None:
        """Verify callable_profiles survive run_mech.py JSON serialization, project onto RCG co-nodes, and appear in Cycle 2 brief."""
        from Research.ported_solvers.shared_board.adapters import _profile_scope_callables

        with tempfile.TemporaryDirectory() as td:
            vault = TwoTierLatentVault(td)
            adapter = EpistemicRCGAdapter()
            backend = _FakeLatentBackend([])
            pkg_id, task_id = "pkg::click", "task::measure"
            vault.register_node(pkg_id, designation="super_node", super_node_id=None, anchor_summary="click")
            vault.register_node(task_id, designation="node", super_node_id=pkg_id, anchor_summary="measure")

            def _helper_len(x: str) -> int:
                return len(x)

            # Simulate Colab run_mech.py profiling + serializing to JSON
            mech_board = SharedSolverBoard(
                "demo_fn",
                ["s"],
                signature="def demo_fn(s):",
                extra_namespace={"helper_len": _helper_len},
            )
            mech_board.add_example({"s": "abc"}, 3, origin="seed", cycle=0, solver="init")
            mech_board.add_example({"s": "hello"}, 5, origin="seed", cycle=0, solver="init")
            _reused, newly = _profile_scope_callables(mech_board, "mech_init", cycle=1)
            self.assertGreaterEqual(newly, 1)

            wire_json = json.dumps(mech_board.to_dict())
            wire_dict = json.loads(wire_json)
            self.assertGreaterEqual(len(wire_dict.get("callable_profiles") or []), 1)

            # Simulate host board importing back from run_mech.py JSON -> syncing to RCG -> rendering Cycle 2 brief
            host_board = SharedSolverBoard("demo_fn", ["s"], signature="def demo_fn(s):")
            host_board.add_example({"s": "abc"}, 3, origin="seed", cycle=0, solver="init")
            for cp in wire_dict["callable_profiles"]:
                host_board.import_callable_profile(cp)
            self.assertGreaterEqual(len(host_board.callable_profiles), 1)

            bridge = RCGBoardBridge(vault, adapter)
            counts = bridge.sync_board_to_rcg(host_board, backend, task_id=task_id, pkg_id=pkg_id, cycle=1)
            self.assertGreater(counts["callable_profiles"], 0)
            self.assertTrue(any(nid.startswith("callable_co::demo_fn::") for nid in vault.headers))

            brief_c2 = bridge.render_rcg_prompt_brief(host_board, cycle=2)
            self.assertIn("1-Hop Callable Behavior Profiles", brief_c2)
            self.assertIn("helper_len", brief_c2)

    def test_8_reframe_preserves_required_one_hop_imports_timegm(self) -> None:
        """Verify AST restoration deterministically restores missing 1-hop imports (e.g. from calendar import timegm)."""
        sig = "def parse_date(ims):"
        doc = "Parse rfc1123 timestamps and return UTC epoch. Relevant helpers: parsedate_tz, timegm."
        exs = [{"inputs": {"ims": "Fri, 25 Dec 2026 15:58:59 GMT"}, "output": 1798214339}]
        _spec, meta = build_docstring_preserving_reframe(
            fn_name="parse_date",
            signature=sig,
            docstring=doc,
            param_names=["ims"],
            examples=exs,
            package="bottle",
        )
        reframed_missing_timegm = (
            "from __future__ import annotations\n"
            "from email.utils import parsedate_tz\n\n"
            "def transform_record(arg_0):\n"
            "    if not isinstance(arg_0, str):\n"
            "        return None\n"
            "    parsed = parsedate_tz(arg_0)\n"
            "    if parsed is None:\n"
            "        return None\n"
            "    return int(timegm(parsed))\n"
        )
        restored = restore_reframed_code(
            reframed_missing_timegm,
            meta,
            available_import_lines=["import calendar, email.utils, time", "from email.utils import parsedate_tz"],
        )
        self.assertIn("from calendar import timegm", restored)
        self.assertTrue(restored.startswith("from __future__ import annotations"))
        ns: Dict[str, Any] = {}
        exec(compile(restored, "<test_timegm>", "exec"), ns)
        self.assertEqual(ns["parse_date"]("Fri, 25 Dec 2026 15:58:59 GMT"), 1798214339)
        self.assertIsNone(ns["parse_date"]("not-a-date"))

    def test_9_error_shield_deterministic_symbol_resolver_monotonic_guard_and_crash_pin(self) -> None:
        """Test deterministic `from time import timegm` -> `from calendar import timegm`, NameError, 1-hop constant, monotonic guard, and Rung 1 crash_signature pinning."""
        from Research.functional_v1_5.error_shield import (
            deterministic_resolve_and_patch_symbols,
            inspect_verification_crashes,
            record_crash_signature_constraint,
            run_step_a_error_shield,
            should_accept_candidate,
        )

        # (a) Bad import: `from time import timegm` -> `from calendar import timegm`
        bad_timegm = (
            "from email.utils import parsedate_tz\n"
            "from time import timegm\n\n"
            "def parse_date(ims):\n"
            "    t = parsedate_tz(ims)\n"
            "    return int(timegm(t)) if t else None\n"
        )
        crash_imp = inspect_verification_crashes(
            {
                "compile_ok": False,
                "top_level_error": "ImportError: cannot import name 'timegm' from 'time' (unknown location)",
                "pool_passed": 0,
                "pool_total": 10,
                "balanced_pool_score": 0.0,
            }
        )
        self.assertTrue(crash_imp["needs_shield"])
        self.assertTrue(crash_imp["is_compile_crash"])
        patched = deterministic_resolve_and_patch_symbols(bad_timegm, crash_imp, fn_name="parse_date")
        self.assertTrue(patched["patched"])
        self.assertIn("from calendar import timegm", patched["code"])
        self.assertNotIn("from time import timegm", patched["code"])
        ns: Dict[str, Any] = {}
        exec(compile(patched["code"], "<shield_timegm>", "exec"), ns)
        self.assertEqual(ns["parse_date"]("Fri, 25 Dec 2026 15:58:59 GMT"), 1798214339)

        # (b) Missing stdlib symbol via NameError (`zip_longest`)
        missing_zl = "def pair_up(a, b):\n    return list(zip_longest(a, b, fillvalue=0))\n"
        crash_name = inspect_verification_crashes(
            {
                "compile_ok": True,
                "pool_passed": 0,
                "pool_total": 10,
                "balanced_pool_score": 0.0,
                "crash_count": 10,
                "crash_rate": 1.0,
                "failing_samples": [{"inputs": {"a": [1], "b": [2, 3]}, "expected": [(1, 2), (0, 3)], "error": "NameError: name 'zip_longest' is not defined"}],
            }
        )
        patched_zl = deterministic_resolve_and_patch_symbols(missing_zl, crash_name, fn_name="pair_up")
        self.assertTrue(patched_zl["patched"])
        self.assertIn("from itertools import zip_longest", patched_zl["code"])
        ns2: Dict[str, Any] = {}
        exec(compile(patched_zl["code"], "<shield_zl>", "exec"), ns2)
        self.assertEqual(ns2["pair_up"]([1], [2, 3]), [(1, 2), (0, 3)])

        # (c) Missing 1-hop constant via tight_one_hop_symbols
        missing_1hop = "def tag_val(x):\n    return (x, SENTINEL_TAG)\n"
        crash_1hop = inspect_verification_crashes(
            {
                "compile_ok": True,
                "pool_passed": 0,
                "pool_total": 5,
                "crash_count": 5,
                "crash_rate": 1.0,
                "failing_samples": [{"error": "NameError: name 'SENTINEL_TAG' is not defined"}],
            }
        )
        patched_1hop = deterministic_resolve_and_patch_symbols(
            missing_1hop,
            crash_1hop,
            tight_one_hop_symbols={"SENTINEL_TAG": {"kind": "constant", "type": "str", "repr": "'__ENOVAL__'"}},
            fn_name="tag_val",
        )
        self.assertTrue(patched_1hop["patched"])
        self.assertIn("SENTINEL_TAG = '__ENOVAL__'", patched_1hop["code"])

        # (d) Monotonic non-regression guard: crashing draft MUST NOT overwrite non-crashing baseline!
        crashing_vdoc = {"compile_ok": True, "pool_passed": 3, "pool_total": 10, "balanced_pool_score": 0.30, "crash_rate": 0.70}
        crashing_info = inspect_verification_crashes(crashing_vdoc)
        self.assertFalse(
            should_accept_candidate(
                crashing_vdoc,
                crashing_info,
                best_pool_passed=5,
                best_bal=0.50,
                best_crash_rate=0.0,
                best_is_compile_crash=False,
            )
        )
        # Compile crash cannot overwrite compiling draft even at 0 passes
        compile_crash_vdoc = {"compile_ok": False, "top_level_error": "SyntaxError: bad", "pool_passed": 0, "pool_total": 10, "balanced_pool_score": 0.0}
        self.assertFalse(
            should_accept_candidate(
                compile_crash_vdoc,
                inspect_verification_crashes(compile_crash_vdoc),
                best_pool_passed=0,
                best_bal=0.0,
                best_crash_rate=0.0,
                best_is_compile_crash=False,
            )
        )

        # (e) Rung 1 crash_signature pinning + end-to-end run_step_a_error_shield micro-repair
        board = SharedSolverBoard("sub_len", ["s", "n"], signature="def sub_len(s, n):")
        pinned = record_crash_signature_constraint(board, crash_imp, cycle=1, source="llm_step_a")
        self.assertIsNotNone(pinned)
        self.assertTrue(any(nc.kind == "crash_signature" for nc in board.negative_constraints.values()))

        # End-to-end micro-repair fixes TypeError inside Step A
        bad_type_code = "def sub_len(s, n):\n    return s - n\n"
        fixed_type_code = "def sub_len(s, n):\n    return len(s) - n\n"
        fake_backend = _FakeLatentBackend([fixed_type_code])
        pool = [
            {"inputs": {"s": encode_value("abcd"), "n": encode_value(1)}, "output": encode_value(3)},
            {"inputs": {"s": encode_value("hello"), "n": encode_value(2)}, "output": encode_value(3)},
        ]
        with tempfile.TemporaryDirectory() as td:
            orch = FunctionalV15Orchestrator(TwoTierLatentVault(td), EpistemicRCGAdapter(), fake_backend, use_tower=False)
            v0 = orch._verify_code_on_pool(
                code=bad_type_code,
                fn_name="sub_len",
                abundant_pool_encoded=pool,
                one_hop_context="",
                live_namespace={},
                job_tag="t9-init",
            )
            sh = run_step_a_error_shield(
                code=bad_type_code,
                vdoc=v0,
                fn_name="sub_len",
                signature="def sub_len(s, n):",
                board=board,
                backend=fake_backend,
                verify_fn=lambda c, sfx: orch._verify_code_on_pool(
                    code=c,
                    fn_name="sub_len",
                    abundant_pool_encoded=pool,
                    one_hop_context="",
                    live_namespace={},
                    job_tag=f"t9-{sfx}",
                ),
                cycle=1,
            )
            self.assertTrue(sh["shield_triggered"])
            self.assertTrue(sh["shield_saved"])
            self.assertEqual(sh["vdoc"]["pool_passed"], 2)
            self.assertEqual(sh["micro_repairs_run"], 1)
            self.assertTrue(any("TypeError" in s for s in sh["crash_signatures_pinned"]))

    def test_10_hypothesis_engine_loop_sketches_and_falsified_dedup(self) -> None:
        """Verify Step B parses/sanitizes loop_sketches JSON and skips previously falsified sketches."""
        from Research.functional_v1_5.hypothesis_engine import LLMHypothesisEngine, loop_sketch_fingerprint

        sk_valid = {
            "sketch_id": "sk_join_cols",
            "iterator_expr": "cols",
            "loop_var": "c",
            "accumulator_init": "[]",
            "combine_expr": "(' ' * spacing).join(acc)",
            "hole_description": "center each column to colwidth",
            "template_code": "(' ' * spacing).join(HOLE for c in cols)",
        }
        sk_bad = {
            "sketch_id": "sk_dead",
            "iterator_expr": "range(len(cols))",
            "loop_var": "i",
            "accumulator_init": "''",
            "combine_expr": "acc",
            "hole_description": "dead skeleton",
        }
        sk_syntax_err = {
            "sketch_id": "sk_broken",
            "iterator_expr": "for ??? in",
            "loop_var": "x",
        }
        hyp_payload = json.dumps(
            {
                "branch_partitions": ["spacing > 0"],
                "nominated_callables": ["str.center"],
                "seam_splits": ["format each column then join"],
                "loop_sketches": [sk_bad, sk_valid, sk_syntax_err],
                "hypothesis_note": "join columns with spacing",
            }
        )
        engine = LLMHypothesisEngine(_FakeLatentBackend([hyp_payload]))
        res = engine.emit_hypotheses(
            fn_name="formatstring",
            signature="def formatstring(cols, colwidth=20, spacing=6):",
            param_names=["cols", "colwidth", "spacing"],
            docstring="Format columns with spacing.",
            rcg_brief="RCG brief",
            last_code="",
            falsified_sketch_ids=["sk_dead"],
            falsified_sketch_fps=[loop_sketch_fingerprint(sk_bad)],
        )
        self.assertTrue(res["parse_ok"])
        self.assertEqual(len(res["loop_sketches"]), 1)
        self.assertEqual(res["loop_sketches"][0]["sketch_id"], "sk_join_cols")
        self.assertTrue(any(s["reason"] == "previously_falsified" for s in res["skipped_loop_sketches"]))

    def test_11_bridge_loop_sketches_metadata_and_tree_trimming_extraction(self) -> None:
        """Verify RCGBoardBridge passes loop_sketches into board.metadata (deduping falsified) and extracts tree_trimming_history cleanly."""
        from Research.functional_v1_5.rcg_board_bridge import (
            extract_tree_trimming_history,
            get_board_metadata,
        )

        with tempfile.TemporaryDirectory() as td:
            vault = TwoTierLatentVault(td)
            adapter = EpistemicRCGAdapter()
            bridge = RCGBoardBridge(vault, adapter)
            board = SharedSolverBoard("fmt", ["cols", "spacing"], signature="def fmt(cols, spacing):")
            board.add_example({"cols": ["a", "b"], "spacing": 2}, "a  b", origin="seed", cycle=0, solver="init")
            # Pre-seed a falsified loop sketch co-node
            board.export_negative_constraint(
                "falsified_loop_sketch",
                "loop_synthesizer",
                1,
                "sketch sk_old UNSAT",
                {"sketch_id": "sk_old", "iterator_expr": "cols", "loop_var": "c", "accumulator_init": "0", "combine_expr": "acc"},
            )
            hyps = {
                "branch_partitions": [],
                "nominated_callables": [],
                "seam_splits": [],
                "loop_sketches": [
                    {"sketch_id": "sk_old", "iterator_expr": "cols", "loop_var": "c", "accumulator_init": "0", "combine_expr": "acc"},
                    {"sketch_id": "sk_new", "iterator_expr": "cols", "loop_var": "c", "accumulator_init": "[]", "combine_expr": "(' ' * spacing).join(acc)", "hole_description": "c"},
                ],
                "hypothesis_note": "try join sketch",
            }
            applied = bridge.apply_llm_hypotheses_to_board(board, hyps, cycle=2)
            self.assertEqual(len(applied["added_loop_sketches"]), 1)
            self.assertEqual(applied["added_loop_sketches"][0]["sketch_id"], "sk_new")
            self.assertEqual(len(get_board_metadata(board)["loop_sketches"]), 1)
            self.assertEqual(get_board_metadata(board)["loop_sketches"][0]["sketch_id"], "sk_new")

            # Graceful empty extraction when tree_trimming_history absent
            self.assertEqual(extract_tree_trimming_history(board), [])
            # Normalized extraction from serialized board dict
            wire_board = {
                "tree_trimming_history": [
                    {
                        "solver": "loop_synthesizer",
                        "cycle": 1,
                        "initial_candidates": 200,
                        "pruned_by_board": 40,
                        "pruned_during_search": 120,
                        "surviving_frontier": 40,
                        "trim_rate_pct": 80.0,
                        "monotone_shrunk": True,
                    }
                ]
            }
            hist = extract_tree_trimming_history(wire_board)
            self.assertEqual(len(hist), 1)
            self.assertEqual(hist[0]["solver"], "loop_synthesizer")
            self.assertEqual(hist[0]["surviving_frontier"], 40)
            self.assertEqual(hist[0]["trim_rate_pct"], 80.0)
            self.assertTrue(hist[0]["monotone_shrunk"])

    def test_12_run_v1_5_2_incomplete_selector_exact_14_vs_16_and_table(self) -> None:
        """Verify run_v1_5_2_incomplete task selector strictly separates 16 solved vs 14 incomplete tasks (zero LLM calls)."""
        from Research.functional_v1_5.run_v1_5_2_incomplete import (
            render_tree_trimming_table,
            select_v1_5_2_tasks,
        )

        # Synthetic 30-task v1.5.1 summary with exact 16 full_pass + 14 incomplete
        synth_tasks = []
        for i in range(30):
            is_solved = i < 16
            synth_tasks.append(
                {
                    "fn_id": f"SS_{i:03d}_pkg_fn_{i}",
                    "v1_5": {
                        "full_pass": is_solved,
                        "heldout_passed": 10 if is_solved else 3,
                        "heldout_total": 10,
                        "cycles_run": 1 if is_solved else 6,
                        "total_initial_candidates": 250,
                        "total_surviving_frontier": 50,
                        "overall_trim_rate_pct": 80.0,
                        "loop_sketch_solved": False,
                        "loop_sketches_refuted": 1,
                        "error_shield_saves": 1,
                    },
                    "v1_5_1": {"heldout_passed": 3, "heldout_total": 10},
                }
            )
        solved, incomplete = select_v1_5_2_tasks({"tasks": synth_tasks})
        self.assertEqual(len(solved), 16)
        self.assertEqual(len(incomplete), 14)
        self.assertTrue(all(r["v1_5"]["full_pass"] for r in solved))
        self.assertTrue(all(not r["v1_5"]["full_pass"] for r in incomplete))

        tbl = render_tree_trimming_table(incomplete)
        self.assertIn("Tree Trim %", tbl)
        self.assertIn("Error Shield Saves", tbl)
        self.assertEqual(len([ln for ln in tbl.splitlines() if ln.startswith("| ")]), 16)  # header + sep + 14 rows

        # Also validate live v1.5.1 summary on disk if present in staged test tree
        repo_root = Path(__file__).resolve().parents[2]
        real_v151 = repo_root / "Research" / "functional_v1_5" / "runs" / "sweep_v1_5_1_30" / "sweep_summary.json"
        if real_v151.exists():
            real_doc = json.loads(real_v151.read_text(encoding="utf-8"))
            r_solved, r_inc = select_v1_5_2_tasks(real_doc)
            self.assertEqual(len(r_solved), 16)
            self.assertEqual(len(r_inc), 14)

    def test_13_refuted_sketch_renewal_prompt_flatline_early_stop_and_tasks_cli(self) -> None:
        """Verify: (a) Step B prompt explicitly surfaces refuted loop_sketches and asks for different outlines;
        (b) orchestrator early-stops cleanly (`frontier_flatlined`) after 2 flat cycles;
        (c) `--tasks` CSV selector filters strictly within the 14 incomplete IDs and table renders stop reason."""
        from Research.functional_v1_5.hypothesis_engine import LLMHypothesisEngine
        from Research.functional_v1_5.run_v1_5_2_incomplete import (
            render_tree_trimming_table,
            resolve_selected_task_ids,
        )

        # (a) Refuted loop_sketches renewal prompt
        fake_b = _FakeLatentBackend(
            [
                json.dumps(
                    {
                        "branch_partitions": [],
                        "nominated_callables": [],
                        "seam_splits": [],
                        "loop_sketches": [
                            {
                                "sketch_id": "fresh_sk_2",
                                "iterator_expr": "cols",
                                "loop_var": "c",
                                "accumulator_init": "[]",
                                "combine_expr": "(' ' * spacing).join(acc)",
                                "hole_description": "center each column",
                            }
                        ],
                        "hypothesis_note": "try spacing join instead of list return",
                    }
                )
            ]
        )
        eng = LLMHypothesisEngine(fake_b)
        h_res = eng.emit_hypotheses(
            fn_name="formatstring",
            signature="def formatstring(cols, colwidth, spacing):",
            param_names=["cols", "colwidth", "spacing"],
            docstring="Format columns.",
            rcg_brief="RCG",
            last_code="",
            falsified_sketch_ids=["old_bad_sk"],
            falsified_sketches=[
                {
                    "detail": "loop sketch old_bad_sk refuted across 40 bodies",
                    "payload": {
                        "sketch_id": "old_bad_sk",
                        "iterator_expr": "cols",
                        "combine_expr": "list",
                    },
                }
            ],
        )
        self.assertEqual(len(h_res["loop_sketches"]), 1)
        self.assertEqual(h_res["loop_sketches"][0]["sketch_id"], "fresh_sk_2")
        prompt_sent = fake_b.prompts_seen[0]
        self.assertIn("Previously REFUTED `loop_sketches`", prompt_sent)
        self.assertIn("old_bad_sk", prompt_sent)
        self.assertIn("GENUINELY DIFFERENT", prompt_sent)

        # (b) Stall-aware early stopping (`frontier_flatlined`) after 2 consecutive flat cycles (stops at Cycle 3 of 6!)
        with tempfile.TemporaryDirectory() as td:
            vault = TwoTierLatentVault(td)
            adapter = EpistemicRCGAdapter()
            # Unsolvable constant-wrong draft (never improves, zero new sketches/partials across cycles)
            stuck_code = "def weird_fn(a, b):\n    return {'const': 0}\n"
            empty_hyp = json.dumps(
                {
                    "branch_partitions": [],
                    "nominated_callables": [],
                    "seam_splits": [],
                    "loop_sketches": [],
                    "hypothesis_note": "stalled",
                }
            )
            # Provide plenty of responses for up to 6 cycles + probe if triggered
            backend_flat = _FakeLatentBackend([stuck_code, stuck_code, stuck_code, empty_hyp] * 8)
            orch = FunctionalV15Orchestrator(
                vault,
                adapter,
                backend_flat,
                use_tower=False,
                max_cycles=6,
                mech_cycles_per_turn=1,
                mech_total_timeout_s=2.0,
                mech_per_step_timeout_s=0.6,
                solver_order=("loop_synthesizer",),
            )
            pool = [
                {"inputs": {"a": encode_value(i), "b": encode_value(i + 1)}, "output": encode_value({"k": i * i + 17})}
                for i in range(1, 10)
            ]
            task = {
                "fn_id": "SYNTH_FLATLINE_TEST",
                "fn_name": "weird_fn",
                "package": "demo",
                "signature": "def weird_fn(a: int, b: int) -> dict:",
                "param_names": ["a", "b"],
                "self_sufficient_todo_docstring": "Return opaque dict.",
                "one_hop_context": "",
                "verified_train_io": pool[:3],
                "verified_heldout_io": [
                    {"inputs": {"a": encode_value(99), "b": encode_value(100)}, "output": encode_value({"k": 9818})}
                ],
            }
            res_flat = orch.run_task(task, pool, evaluate_heldout_after=True)
            v_flat = res_flat["v1_5"]
            self.assertEqual(v_flat["stop_reason"], "frontier_flatlined", f"Expected frontier_flatlined, got: {v_flat}")
            self.assertLess(v_flat["cycles_run"], 6, f"Expected early stop before max_cycles=6, ran {v_flat['cycles_run']}")
            self.assertEqual(v_flat["cycles_run"], 3)

        # (c) `--tasks` CSV selector + stop reason column in tree-trimming table
        inc_ids = [
            "SS_087_stdlib_calendar_formatstring",
            "SS_075_bottle_parse_date",
            "SS_050_tabulate__pipe_line_with_colons",
            "SS_004_diskcache_args_to_key",
        ]
        sel = resolve_selected_task_ids(
            inc_ids,
            tasks_csv="SS_087_stdlib_calendar_formatstring, SS_075_bottle_parse_date, SS_050_tabulate__pipe_line_with_colons",
        )
        self.assertEqual(
            sel,
            [
                "SS_087_stdlib_calendar_formatstring",
                "SS_075_bottle_parse_date",
                "SS_050_tabulate__pipe_line_with_colons",
            ],
        )
        with self.assertRaises(ValueError):
            resolve_selected_task_ids(inc_ids, tasks_csv="SS_999_not_incomplete")

        tbl = render_tree_trimming_table(
            [
                {
                    "fn_id": "SS_087_stdlib_calendar_formatstring",
                    "v1_5": {
                        "cycles_run": 3,
                        "stop_reason": "frontier_flatlined",
                        "total_initial_candidates": 400,
                        "total_surviving_frontier": 8,
                        "overall_trim_rate_pct": 98.0,
                        "loop_sketch_solved": False,
                        "loop_sketches_refuted": 2,
                        "error_shield_saves": 1,
                        "heldout_passed": 0,
                        "heldout_total": 11,
                    },
                    "v1_5_1": {"heldout_passed": 0, "heldout_total": 11},
                }
            ]
        )
        self.assertIn("Cycles / Stop", tbl)
        self.assertIn("3 (flatlined)", tbl)

    def test_14_error_shield_injects_one_hop_helper_signatures(self) -> None:
        """Verify error_shield extracts 1-hop callee signatures and includes them in micro-repair prompts."""
        from Research.functional_v1_5.error_shield import (
            _build_micro_repair_prompt,
            extract_one_hop_callee_signatures,
        )

        one_hop = (
            "def _pipe_segment_with_colons(align, colwidth):\n"
            "    return '-' * colwidth\n\n"
            "def _pipe_line_with_colons(colwidths, colaligns):\n"
            "    pass\n"
        )
        tight_syms = {
            "_helper_extra": {"kind": "function", "signature": "(x: int, y: str) -> str"},
        }
        sigs = extract_one_hop_callee_signatures(
            tight_one_hop_symbols=tight_syms,
            one_hop_context=one_hop,
            fn_name="_pipe_line_with_colons",
        )
        self.assertTrue(any("_pipe_segment_with_colons(align, colwidth)" in s for s in sigs), f"Missing AST helper sig: {sigs}")
        self.assertTrue(any("_helper_extra(x: int, y: str) -> str" in s for s in sigs), f"Missing tight symbol sig: {sigs}")
        self.assertFalse(any("_pipe_line_with_colons" in s for s in sigs), f"Must exclude target fn_name: {sigs}")

        prompt = _build_micro_repair_prompt(
            signature="def _pipe_line_with_colons(colwidths, colaligns):",
            best_code="def _pipe_line_with_colons(colwidths, colaligns):\n    return '|'.join(_pipe_segment_with_colons(w, a) for w, a in zip(colwidths, colaligns))",
            best_crash={
                "dominant_error": "TypeError: unsupported operand type(s) for -: 'str' and 'int'",
                "sample_failure": {"inputs": {"colwidths": [4], "colaligns": ["left"]}, "expected": "|:---|"},
            },
            one_hop_sigs=sigs,
        )
        self.assertIn("Available 1-hop helper signatures", prompt)
        self.assertIn("def _pipe_segment_with_colons(align, colwidth)", prompt)


if __name__ == "__main__":
    unittest.main()
