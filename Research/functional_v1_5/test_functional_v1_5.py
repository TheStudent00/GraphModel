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


if __name__ == "__main__":
    unittest.main()
