"""Tests for deterministic atomic-line normalization and RCG line-node relational graphs."""

from __future__ import annotations

import ast
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Sequence

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
_RESEARCH_DIR = Path(os.path.dirname(str(_THIS_DIR)))
_REPO_ROOT = Path(os.path.dirname(str(_RESEARCH_DIR)))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from Research.pyramid_graph_model import (
    M3BTodoDepthPyramid,
    PerNodeLabVerifier,
    TwoRCGBridge,
    build_rcg_line_relational_graph,
    count_nested_calls_in_expressions,
    normalize_to_atomic_lines,
)
from Research.pyramid_graph_model.five_module_pyramid_mind import FiveModulePyramidMind
from Research.pyramid_graph_model.m3a_two_pass_ontology_pyramid import (
    M3ATwoPassOntologyPyramid,
    OntologyNodeSpec,
    rehydrate_ontology_result,
)
from Research.pyramid_graph_model.per_node_lab_verifier import synthesize_spec_driven_leaf_check


class _DummyHandle:
    def __init__(self, latent_id: str, sig64: List[float] | None = None) -> None:
        self.latent_id = latent_id
        self.sig64 = sig64 or [0.0] * 64


class _MockBackend:
    """Minimal deterministic backend for unit-testing M3B Focal-3D & PerNodeLabVerifier."""

    def __init__(self) -> None:
        self._counter = 0
        self.last_prompts: List[str] = []

    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}_{self._counter}"

    def encode_batch(self, items: Sequence[Dict[str, Any]], max_vecs: int = 0) -> List[_DummyHandle]:
        return [_DummyHandle(self._next_id("enc")) for _ in items]

    def mix_batch(self, ops: Sequence[Dict[str, Any]]) -> List[_DummyHandle]:
        return [_DummyHandle(self._next_id("mix")) for _ in ops]

    def generate(self, **kwargs: Any) -> Dict[str, str]:
        prompt = str(kwargs.get("prompt", ""))
        self.last_prompts.append(prompt)
        return {"text": "NO_OP"}


class _MockM4Toolset:
    def evaluate_and_enrich(self, eval_code: str, base_tool_hook: Any = None, **kwargs: Any) -> tuple[bool, str, Dict[str, Any]]:
        ok, rep = (
            base_tool_hook(eval_code, [])
            if callable(base_tool_hook)
            else (False, "mock failure")
        )
        return (
            ok,
            rep,
            {
                "callable_profiles": [],
                "negative_constraints": [],
                "belief_revision": {"status": "solved" if ok else "falsified"},
            },
        )

    def revise_beliefs(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        return {"status": "falsified"}


class AtomicLineNormalizerTests(unittest.TestCase):
    def test_nested_calls_unfolding_and_idempotence(self) -> None:
        src = (
            "def compute(x, y, z):\n"
            "    res = f(g(x), h(y(z)))\n"
            "    return f(g(res))\n"
        )
        self.assertGreater(count_nested_calls_in_expressions(src), 0)
        norm1 = normalize_to_atomic_lines(src)
        norm2 = normalize_to_atomic_lines(norm1)
        self.assertEqual(norm1, norm2)
        self.assertEqual(count_nested_calls_in_expressions(norm1), 0)

        env = {
            "f": lambda a, b=1: a * 10 + b,
            "g": lambda a: a + 2,
            "h": lambda a: a + 3,
            "y": lambda a: a * 2,
        }
        ns1: Dict[str, Any] = dict(env)
        ns2: Dict[str, Any] = dict(env)
        exec(src, ns1)
        exec(norm1, ns2)
        self.assertEqual(ns1["compute"](3, env["y"], 4), ns2["compute"](3, env["y"], 4))

    def test_chained_inline_ternary_elimination(self) -> None:
        src = (
            "def classify_char(c: str) -> tuple:\n"
            "    return ('LPAREN', c) if c == '(' else (('RPAREN', c) if c == ')' else (('COMMA', c) if c == ',' else ('OP', c)))\n"
        )
        norm1 = normalize_to_atomic_lines(src)
        norm2 = normalize_to_atomic_lines(norm1)
        self.assertEqual(norm1, norm2)
        tree = ast.parse(norm1)
        self.assertFalse(any(isinstance(n, ast.IfExp) for n in ast.walk(tree)))

        ns1: Dict[str, Any] = {}
        ns2: Dict[str, Any] = {}
        exec(src, ns1)
        exec(norm1, ns2)
        for ch in ("(", ")", ",", "+", "x"):
            self.assertEqual(ns1["classify_char"](ch), ns2["classify_char"](ch))

    def test_short_circuit_index_guard(self) -> None:
        src = (
            "def has_eq_next(s: str, i: int) -> bool:\n"
            "    if i + 1 < len(s) and s[i + 1] == '=':\n"
            "        return True\n"
            "    return False\n"
        )
        norm1 = normalize_to_atomic_lines(src)
        norm2 = normalize_to_atomic_lines(norm1)
        self.assertEqual(norm1, norm2)
        self.assertFalse(any(isinstance(n, ast.BoolOp) for n in ast.walk(ast.parse(norm1))))

        ns: Dict[str, Any] = {}
        exec(norm1, ns)
        self.assertFalse(ns["has_eq_next"]("<", 0))
        self.assertTrue(ns["has_eq_next"]("<=", 0))

    def test_while_compound_condition_reevaluates(self) -> None:
        src = (
            "def scan_ident(query: str, start: int) -> int:\n"
            "    j = start\n"
            "    n = len(query)\n"
            "    while j < n and (query[j].isalnum() or query[j] in '_.'):\n"
            "        j += 1\n"
            "    return j\n"
        )
        norm1 = normalize_to_atomic_lines(src)
        norm2 = normalize_to_atomic_lines(norm1)
        self.assertEqual(norm1, norm2)
        ns1: Dict[str, Any] = {}
        ns2: Dict[str, Any] = {}
        exec(src, ns1)
        exec(norm1, ns2)
        for q in ("abc_1.x + 2", "foo", ""):
            self.assertEqual(ns1["scan_ident"](q, 0), ns2["scan_ident"](q, 0))


class RCGLineRelationalGraphTests(unittest.TestCase):
    def test_v12_tokenize_query_shadow_conflict_and_trace(self) -> None:
        raw_buggy = (
            "class QuerySyntaxError(Exception):\n"
            "    pass\n\n"
            "def tokenize_query(query: str) -> list:\n"
            "    tokens = []\n"
            "    i = 0\n"
            "    n = len(query)\n"
            "    while i < n:\n"
            "        char = query[i]\n"
            "        if char.isspace():\n"
            "            i += 1\n"
            "            continue\n"
            "        if char in '<>!=':\n"
            "            if i + 1 < n and query[i + 1] in '=<>' and query[i] != query[i + 1]:\n"
            "                tokens.append(('OP', query[i:i + 2]))\n"
            "                i += 2\n"
            "                continue\n"
            "            else:\n"
            "                raise QuerySyntaxError('invalid_operator')\n"
            "        if char in '<>':\n"
            "            tokens.append(('OP', char))\n"
            "            i += 1\n"
            "            continue\n"
            "        i += 1\n"
            "    return tokens\n"
        )
        atomic = normalize_to_atomic_lines(raw_buggy)
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            bridge.circuit.register_node("@node/tokenize_query", designation="node", text_for_sig="tokenize_query")

            rel = build_rcg_line_relational_graph(
                node_id="@node/tokenize_query",
                fn_name="tokenize_query",
                atomic_code=atomic,
                bridge=bridge,
                failure_report="QuerySyntaxError: invalid_operator on 'a < 1'",
                counterexample_call="tokenize_query('a < 1')",
                deps_code="class QuerySyntaxError(Exception):\n    pass\n",
            )
            self.assertEqual(len(rel.shadow_conflicts), 1)
            self.assertEqual(rel.shadow_conflicts[0]["certainty"], 1.0)
            self.assertTrue(any("DEAD_CODE_SHADOW_CONFLICT" in f for f in rel.relational_findings))

            culprit_sources = {rel.line_nodes[ln].source.strip() for ln in rel.convergent_culprit_lines}
            self.assertTrue(any("query[i] != query[i + 1]" in s for s in culprit_sources))
            self.assertTrue(any("raise QuerySyntaxError" in s for s in culprit_sources))
            self.assertTrue(any("char in '<>!=':" in s for s in culprit_sources))
            self.assertTrue(any("char in '<>':" in s for s in culprit_sources))
            self.assertTrue(any(rel.line_nodes[ln].stmt_kind == "raise" for ln in rel.trace_hits))

    def test_v12_evaluate_query_missing_required_sub_node(self) -> None:
        raw_eval = (
            "def evaluate_query(query: str, record: dict) -> bool:\n"
            "    tokens = tokenize_query(query)\n"
            "    return True\n"
        )
        atomic = normalize_to_atomic_lines(raw_eval)
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            bridge.circuit.register_node("@node/evaluate_query", designation="node", text_for_sig="evaluate_query")

            rel = build_rcg_line_relational_graph(
                node_id="@node/evaluate_query",
                fn_name="evaluate_query",
                atomic_code=atomic,
                bridge=bridge,
                required_sub_nodes=["tokenize_query", "recursive_expression_evaluator"],
                failure_report="evaluate_query returned True on mismatch",
            )
            self.assertEqual(len(rel.missing_sub_nodes), 1)
            self.assertEqual(rel.missing_sub_nodes[0]["sub_node"], "recursive_expression_evaluator")
            self.assertTrue(any("UNCALLED_REQUIRED_SUBNODE" in f for f in rel.relational_findings))
            culprit_sources = {rel.line_nodes[ln].source.strip() for ln in rel.convergent_culprit_lines}
            self.assertIn("return True", culprit_sources)

    def test_m3b_focal3d_and_per_node_verifier_integration(self) -> None:
        buggy_fn = (
            "def tokenize_op(query: str) -> list:\n"
            "    tokens = []\n"
            "    i = 0\n"
            "    n = len(query)\n"
            "    while i < n:\n"
            "        char = query[i]\n"
            "        if char in '<>!=':\n"
            "            if i + 1 < n and query[i + 1] in '=<>' and query[i] != query[i + 1]:\n"
            "                tokens.append(('OP', query[i:i + 2]))\n"
            "                i += 2\n"
            "                continue\n"
            "            else:\n"
            "                raise ValueError('invalid_operator')\n"
            "        if char in '<>':\n"
            "            tokens.append(('OP', char))\n"
            "            i += 1\n"
            "            continue\n"
            "        i += 1\n"
            "    return tokens\n"
        )
        node = OntologyNodeSpec(
            node_id="@node/tokenize_op",
            addr="0_0",
            name="tokenize_op",
            kind="function",
            level=1,
            super_node_id="pkg",
            in_file=True,
            summary="Tokenize single and two-char comparison operators.",
            signature="def tokenize_op(query: str) -> list:",
        )
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            bridge.circuit.register_node(node.node_id, designation="node", text_for_sig=node.name)
            backend = _MockBackend()
            m3b = M3BTodoDepthPyramid()

            seen_evidence: List[str] = []

            def _hook(**kwargs: Any) -> str:
                nonlocal seen_evidence
                if not seen_evidence:
                    seen_evidence = list(kwargs.get("evidence_items", []))
                line_src = str(kwargs.get("line_src", "")).strip()
                if "raise ValueError('invalid_operator')" in line_src:
                    return "REPLACE_LINE: pass"
                return "NO_OP"

            res = m3b.run_focal_line_3d_debug_pyramid(
                node,
                buggy_fn,
                ["ValueError on '<'"],
                backend,
                bridge,
                line_delta_hook=_hook,
                failure_report="ValueError: invalid_operator",
            )
            self.assertTrue(res.ast_valid)
            self.assertTrue(any("DEAD_CODE_SHADOW_CONFLICT" in ev for ev in seen_evidence))
            ns: Dict[str, Any] = {}
            exec(res.repaired_code, ns)
            self.assertEqual(ns["tokenize_op"]("<"), [("OP", "<")])

            # Verify PerNodeLabVerifier runs cleanly with atomic normalization + Focal-3D escalation.
            verifier = PerNodeLabVerifier()
            m3a = M3ATwoPassOntologyPyramid(backend, rcg_circuit=bridge.circuit, rcg_bridge=bridge, recurrent_steps=1)
            m3b_plain = M3BTodoDepthPyramid()

            def _checks(eval_code: str, isolated_code: str):
                return False, "mock check failed"

            outcome = verifier.verify_and_repair_node(
                node,
                "def tokenize_op(query: str) -> list:\n    return tokenize_op_helper(query) if query else []\n",
                "def tokenize_op_helper(q):\n    return []\n",
                _checks,
                backend=backend,
                bridge=bridge,
                m3a_engine=m3a,
                m3b_engine=m3b_plain,
                m4_lab_toolset=_MockM4Toolset(),
                direct_sub_nodes=[{"name": "missing_sub"}],
                max_repair_rounds=2,
            )
            self.assertGreaterEqual(outcome.focal_3d_escalations, 1)
            self.assertTrue(any("UNCALLED_REQUIRED_SUBNODE" in p for p in backend.last_prompts))

    def test_single_subnode_wrapper_collapse_and_planplan_strict(self) -> None:
        import subprocess
        data = {
            "root_id": "mini_query_dsl",
            "stats": {"levels_reached": 2, "final_total_nodes": 5},
            "nodes": {
                "mini_query_dsl": {
                    "node_id": "mini_query_dsl",
                    "addr": "0",
                    "name": "mini_query_dsl",
                    "kind": "package",
                    "level": 0,
                    "super_node_id": None,
                    "in_file": False,
                    "sub_node_ids": ["mini_query_dsl.querysyntaxerror", "mini_query_dsl.tokenize_query", "mini_query_dsl.evaluate_query"],
                    "summary": "Root package",
                },
                "mini_query_dsl.querysyntaxerror": {
                    "node_id": "mini_query_dsl.querysyntaxerror",
                    "addr": "0_0",
                    "name": "QuerySyntaxError",
                    "kind": "exception",
                    "level": 1,
                    "super_node_id": "mini_query_dsl",
                    "in_file": True,
                    "signature": "class QuerySyntaxError(ValueError):",
                },
                "mini_query_dsl.tokenize_query": {
                    "node_id": "mini_query_dsl.tokenize_query",
                    "addr": "0_1",
                    "name": "tokenize_query",
                    "kind": "function",
                    "level": 1,
                    "super_node_id": "mini_query_dsl",
                    "in_file": False,
                    "sub_node_ids": ["mini_query_dsl.tokenize_query.parse_tokens"],
                    "signature": "def tokenize_query(query: str) -> list[tuple[str, object]]:",
                    "summary": "Public lexer",
                },
                "mini_query_dsl.tokenize_query.parse_tokens": {
                    "node_id": "mini_query_dsl.tokenize_query.parse_tokens",
                    "addr": "0_1_0",
                    "name": "parse_tokens",
                    "kind": "function",
                    "level": 2,
                    "super_node_id": "mini_query_dsl.tokenize_query",
                    "in_file": True,
                    "sub_node_ids": [],
                    "summary": "Scan tokens",
                },
                "mini_query_dsl.evaluate_query": {
                    "node_id": "mini_query_dsl.evaluate_query",
                    "addr": "0_2",
                    "name": "evaluate_query",
                    "kind": "function",
                    "level": 1,
                    "super_node_id": "mini_query_dsl",
                    "in_file": False,
                    "sub_node_ids": ["mini_query_dsl.evaluate_query.recursive_expression_evaluator"],
                    "signature": "def evaluate_query(query: str, record: dict, strict: bool = True) -> bool:",
                },
                "mini_query_dsl.evaluate_query.recursive_expression_evaluator": {
                    "node_id": "mini_query_dsl.evaluate_query.recursive_expression_evaluator",
                    "addr": "0_2_0",
                    "name": "recursive_expression_evaluator",
                    "kind": "function",
                    "level": 2,
                    "super_node_id": "mini_query_dsl.evaluate_query",
                    "in_file": True,
                    "sub_node_ids": [],
                    "signature": "def recursive_expression_evaluator(expr: list, record: dict, strict: bool) -> bool:",
                },
            },
        }
        # Give evaluate_query 2 sub_nodes so it stays a composer while tokenize_query collapses.
        data["nodes"]["mini_query_dsl.evaluate_query"]["sub_node_ids"].append(
            "mini_query_dsl.evaluate_query.handle_comparison"
        )
        data["nodes"]["mini_query_dsl.evaluate_query.handle_comparison"] = {
            "node_id": "mini_query_dsl.evaluate_query.handle_comparison",
            "addr": "0_2_1",
            "name": "handle_comparison",
            "kind": "function",
            "level": 2,
            "super_node_id": "mini_query_dsl.evaluate_query",
            "in_file": True,
            "sub_node_ids": [],
            "signature": "def handle_comparison(left: Any, op: str, right: Any, strict: bool) -> bool:",
        }
        res = rehydrate_ontology_result(data)
        self.assertNotIn("mini_query_dsl.tokenize_query.parse_tokens", res.nodes)
        tok_node = res.nodes["mini_query_dsl.tokenize_query"]
        self.assertTrue(tok_node.in_file)
        self.assertEqual(tok_node.sub_node_ids, [])
        self.assertEqual(tok_node.signature, "def tokenize_query(query: str) -> list[tuple[str, object]]:")
        flat_order = [nid for w in res.waves_bottom_up for nid in w]
        self.assertLess(
            flat_order.index("mini_query_dsl.tokenize_query"),
            flat_order.index("mini_query_dsl.evaluate_query.recursive_expression_evaluator"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            m3a = M3ATwoPassOntologyPyramid(_MockBackend(), rcg_circuit=bridge.circuit, rcg_bridge=bridge, recurrent_steps=1)
            plan_dir = tpath / "PlanPlan"
            m3a._emit_planplan_tree(plan_dir, res.root_id, res.nodes)
            plan_sh = Path.home() / "VMs" / "vm_manager" / "mailbox" / "agent_memory_framework" / "plan.sh"
            if plan_sh.is_file():
                chk = subprocess.run(["bash", str(plan_sh), "check", str(plan_dir), "--strict"], capture_output=True, text=True)
                self.assertEqual(chk.returncode, 0, f"plan.sh check failed:\n{chk.stdout}\n{chk.stderr}")

    def test_live_producer_consumer_handoff_and_composer_ast_gate(self) -> None:
        spec_text = (
            "DEFINE QuerySyntaxError: ValueError.\n"
            "DEFINE QueryEvalError: ValueError.\n"
            "DEFINE tokenize_query(query: str) -> list[tuple[str, object]]: "
            'emit ("IDENT", name), ("BOOL", val), ("NUMBER", int(text)), ("STRING", s), ("OP", op), ("AND", "AND"), ("OR", "OR"), ("NOT", "NOT"), ("LPAREN", "("), ("RPAREN", ")").\n'
            "Dotted lookup on record with strict bool. bool must be distinct from int (true == 1 -> False, incompatible_types).\n"
        )
        eval_node = OntologyNodeSpec(
            node_id="mini_query_dsl.evaluate_query.recursive_expression_evaluator",
            addr="0_2_0",
            name="recursive_expression_evaluator",
            kind="function",
            level=2,
            in_file=True,
            signature="def recursive_expression_evaluator(expr: list, record: dict, strict: bool) -> bool:",
            summary="Evaluate token list against record.",
        )
        check_fn = synthesize_spec_driven_leaf_check(eval_node, spec_text)
        self.assertIsNotNone(check_fn)
        assert check_fn is not None

        tok_producer = (
            "class QuerySyntaxError(ValueError): pass\n"
            "class QueryEvalError(ValueError): pass\n"
            "def tokenize_query(query: str) -> list:\n"
            "    if query.strip() == 'true': return [('BOOL', True)]\n"
            "    if query.strip() == 'false': return [('BOOL', False)]\n"
            "    return [('IDENT', query.strip())]\n"
        )
        bad_raw_consumer = (
            "def recursive_expression_evaluator(expr: list, record: dict, strict: bool) -> bool:\n"
            "    if isinstance(expr[0], bool):\n"
            "        return expr[0]\n"
            "    raise QueryEvalError('non_boolean_atom')\n"
        )
        ok, rep = check_fn(f"{tok_producer}\n{bad_raw_consumer}", bad_raw_consumer)
        self.assertFalse(ok)
        self.assertIn("LiveProducerHandoff", rep)
        self.assertIn("('BOOL', True)", rep)

        # Verify composer AST delegation gate rejects constant stub and un-tokenized raw pass-through
        comp_node = OntologyNodeSpec(
            node_id="mini_query_dsl.evaluate_query",
            addr="0_2",
            name="evaluate_query",
            kind="function",
            level=1,
            in_file=False,
            sub_node_ids=["mini_query_dsl.evaluate_query.recursive_expression_evaluator"],
            signature="def evaluate_query(query: str, record: dict, strict: bool = True) -> bool:",
        )
        verifier = PerNodeLabVerifier()
        backend = _MockBackend()
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            m3a = M3ATwoPassOntologyPyramid(backend, rcg_circuit=bridge.circuit, rcg_bridge=bridge, recurrent_steps=1)
            m3b = M3BTodoDepthPyramid()
            out = verifier.verify_and_repair_node(
                comp_node,
                "def evaluate_query(query: str, record: dict, strict: bool = True) -> bool:\n    return True\n",
                tok_producer + "\ndef recursive_expression_evaluator(expr: list, record: dict, strict: bool) -> bool:\n    return True\n",
                lambda _e, _i: (True, "naive_check_passed"),
                backend=backend,
                bridge=bridge,
                m3a_engine=m3a,
                m3b_engine=m3b,
                m4_lab_toolset=_MockM4Toolset(),
                direct_sub_nodes=[eval_node],
                max_repair_rounds=0,
            )
            self.assertFalse(out.passed)
            self.assertIn("MUST call verified sub_node recursive_expression_evaluator", out.report)


if __name__ == "__main__":
    unittest.main()
