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
from Research.pyramid_graph_model.m3a_two_pass_ontology_pyramid import (
    M3ATwoPassOntologyPyramid,
    OntologyNodeSpec,
)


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
    def evaluate_and_enrich(self, *args: Any, **kwargs: Any) -> tuple[bool, str, Dict[str, Any]]:
        return (
            False,
            "mock failure",
            {
                "callable_profiles": [],
                "negative_constraints": [],
                "belief_revision": {"status": "falsified"},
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


if __name__ == "__main__":
    unittest.main()
