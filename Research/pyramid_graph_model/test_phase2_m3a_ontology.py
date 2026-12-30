"""Phase 2 Unit & Integration Tests for M3ATwoPassOntologyPyramid."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

THIS_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = THIS_DIR.parent
REPO_ROOT = RESEARCH_DIR.parent
for _p in (str(REPO_ROOT), str(RESEARCH_DIR), str(THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Research.proto_graph_model.active_rcg_circuit import compute_key_sig64
from Research.pyramid_graph_model.m3a_two_pass_ontology_pyramid import (
    M3ATwoPassOntologyPyramid,
    _extract_verbatim_spec_signatures,
    _infer_structural_density,
    _normalize_subnode_entries,
    validate_planplan_lexicon,
)

TASK2_SPEC = """
Module: mini_query_dsl
Required symbols: QuerySyntaxError, QueryEvalError, tokenize_query, evaluate_query

Implement a lightweight boolean/comparison query DSL evaluator over dict records:
1. QuerySyntaxError(ValueError): raised on empty input, bad tokens, or unmatched parentheses.
2. QueryEvalError(ValueError): raised on missing record fields or incompatible comparison operands.
3. tokenize_query(query: str) -> List[Tuple[str, Any]]: lexes identifiers, numbers, quoted strings,
   operators (=, !=, <, <=, >, >=, AND, OR, NOT, IN), commas, brackets, and parentheses.
4. evaluate_query(query: str, record: dict) -> bool: tokenizes query, parses AST respecting
   parentheses and operator precedence (NOT > AND > OR), and evaluates against record.
"""


class _Mock48LayerLatentBackend:
    """Deterministic 48-layer Latent-ese mock backend verifying pure `mix_batch` transport."""

    def __init__(
        self,
        boundary_forms: Dict[str, str],
        pass2_yaml: str = "",
        diag_yaml: str = "",
    ) -> None:
        self.boundary_forms = dict(boundary_forms)
        self.pass2_yaml = pass2_yaml
        self.diag_yaml = diag_yaml
        self._counter = 0
        self.encode_calls: List[Dict[str, Any]] = []
        self.mix_calls: List[Dict[str, Any]] = []
        self.generate_calls: List[Dict[str, Any]] = []
        self.store: Dict[str, Dict[str, Any]] = {}

    def encode_batch(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for it in items:
            self._counter += 1
            lid = f"lat_enc_{self._counter}"
            rec = {
                "latent_id": lid,
                "sig64": compute_key_sig64(str(it.get("text", lid))),
                "text": "",
                "meta": dict(it),
            }
            self.store[lid] = rec
            self.encode_calls.append(dict(it))
            out.append(rec)
        return out

    def mix_batch(self, ops: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for op in ops:
            self._counter += 1
            lid = f"lat_mix_{self._counter}"
            role = str(op.get("role", "mix"))
            instr = str(op.get("instruction", ""))
            rec = {
                "latent_id": lid,
                "sig64": compute_key_sig64(f"{role}:{instr}:{op.get('anchor_id')}"),
                "recurrent_steps": int(op.get("recurrent_steps", 4)),
                "text": "",  # Strict Coconut Latent-ese: ZERO prose output
                "role": role,
                "instruction": instr,
            }
            self.store[lid] = rec
            self.mix_calls.append(dict(op))
            out.append(rec)
        return out

    def generate(
        self,
        *,
        system: str,
        latent_ids: List[str],
        prompt: str,
        max_tokens: int = 512,
        latent_gains: Any = None,
        ast_grammar_mode: bool = False,
    ) -> Dict[str, Any]:
        self.generate_calls.append(
            {
                "system": system,
                "latent_ids": list(latent_ids),
                "prompt": prompt,
                "max_tokens": max_tokens,
                "latent_gains": latent_gains,
                "ast_grammar_mode": ast_grammar_mode,
            }
        )
        assert latent_ids, "Boundary decode must condition on live latent_ids"
        if (
            "Phase-4 surgical node failure" in system
            or "diagnosing why a target Python function failed" in system
        ):
            txt = self.diag_yaml or (
                "root_cause: Type mismatch on token pair tuple vs str\n"
                "co_node_contract_alignment: Lock tokenize_query->parse_query to List[Tuple[str, Any]]\n"
                "implicated_nodes:\n  - mini_query_dsl.evaluate_query.parse_query\n"
                "requires_structural_resplit: false\n"
            )
            return {"text": f"```yaml\n{txt}\n```"}
        if (
            "Pass-2 ontology cleanup" in system
            or "reviewing the planned module architecture" in system
        ):
            return {"text": f"```yaml\n{self.pass2_yaml}\n```"}

        node_name = "unknown"
        for ln in prompt.splitlines():
            if ln.startswith(("node_name:", "module:", "component:")):
                node_name = ln.split(":", 1)[1].strip()
                break
        yaml_txt = self.boundary_forms.get(
            node_name,
            f"name: {node_name}\nkind: function\nin_file: true\nestimated_lines: 24\nsummary: Atomic leaf {node_name}\nsub_nodes: []\n",
        )
        return {"text": f"```yaml\n{yaml_txt}\n```"}


def _default_forms() -> Dict[str, str]:
    return {
        "mini_query_dsl": """
name: mini_query_dsl
kind: package
summary: Lightweight boolean and comparison query DSL over dict records
sub_nodes:
  - name: QuerySyntaxError
    kind: exception
    in_file: true
    estimated_lines: 6
    summary: Raised on empty or malformed query syntax
  - name: QueryEvalError
    kind: exception
    in_file: true
    estimated_lines: 6
    summary: Raised on missing fields or invalid operand comparisons
  - name: tokenize_query
    kind: module
    is_dense: false
    estimated_lines: 34
    summary: Lexical scanner converting query text into typed tokens
    outputs:
      - name: tokens
        type: List[Tuple[str, Any]]
  - name: evaluate_query
    kind: subsystem
    is_dense: true
    estimated_lines: 72
    summary: Dense multi-stage parser and AST evaluator against dict records
    dependencies:
      - tokenize_query
""",
        "tokenize_query": """
name: tokenize_query
kind: module
summary: Lexical scanner stages for mini_query_dsl
sub_nodes:
  - name: validate_query_str
    kind: helper
    in_file: true
    estimated_lines: 6
    summary: Guard against empty query string
  - name: trim_query_whitespace
    kind: helper
    in_file: true
    estimated_lines: 6
    summary: Trim leading and trailing query whitespace
  - name: scan_query_tokens
    kind: function
    in_file: true
    estimated_lines: 26
    summary: Core token scanner producing typed token pairs
    outputs:
      - name: tokens
        type: List[Tuple[str, Any]]
""",
        "evaluate_query": """
name: evaluate_query
kind: subsystem
summary: Multi-stage parse and evaluate pipeline
sub_nodes:
  - name: parse_query
    kind: module
    is_dense: true
    estimated_lines: 48
    summary: Recursive descent parser with NOT > AND > OR precedence
    inputs:
      - name: tokens
        type: list[str]
    dependencies:
      - scan_query_tokens
  - name: evaluate_expression
    kind: function
    in_file: true
    estimated_lines: 32
    summary: Evaluates parsed AST node over a record dictionary
    dependencies:
      - parse_query
""",
        "parse_query": """
name: parse_query
kind: module
summary: Precedence-climbing parser stage
sub_nodes:
  - name: parse_or_expr
    kind: function
    in_file: true
    estimated_lines: 24
    summary: Parses OR precedence expressions
  - name: parse_and_not_primary
    kind: function
    in_file: true
    estimated_lines: 28
    summary: Parses AND, NOT, comparisons, and parenthesized groups
""",
    }


class TestPhase2M3AOntology(unittest.TestCase):
    def test_1_pass1_seeding_and_dense_subpyramid(self) -> None:
        backend = _Mock48LayerLatentBackend(_default_forms())
        engine = M3ATwoPassOntologyPyramid(backend)
        res = engine.run(
            task_name="mini_query_dsl",
            spec_text=TASK2_SPEC,
            required_symbols=["QuerySyntaxError", "QueryEvalError", "tokenize_query", "evaluate_query"],
        )
        self.assertEqual(res.stats.debug_cycles_consumed, 0)
        self.assertEqual(res.stats.internal_prose_handoffs, 0)
        self.assertGreaterEqual(res.stats.levels_reached, 3)
        self.assertGreaterEqual(res.stats.pass1_dense_subpyramids_spawned, 1)
        # All mix_batch outputs strictly empty text
        for call in backend.mix_calls:
            self.assertIn("role", call)
        for rec in backend.store.values():
            self.assertEqual(rec["text"], "")
        # Exceptions stay Level-1 leaves
        for exc_name in ("QuerySyntaxError", "QueryEvalError"):
            exc_node = next(n for n in res.nodes.values() if n.name == exc_name)
            self.assertEqual(exc_node.level, 1)
            self.assertTrue(exc_node.in_file)

    def test_2_pass2_collapse_and_conode_alignment(self) -> None:
        pass2_yaml = """
merge_groups:
  - target_name: scan_query_tokens
    sources:
      - validate_query_str
      - trim_query_whitespace
      - scan_query_tokens
    estimated_lines: 34
conode_contracts:
  - producer: scan_query_tokens
    consumer: parse_query
    shared_type: List[Tuple[str, Any]]
  - producer: parse_query
    consumer: evaluate_expression
    shared_type: Dict[str, Any]
"""
        backend = _Mock48LayerLatentBackend(_default_forms(), pass2_yaml=pass2_yaml)
        engine = M3ATwoPassOntologyPyramid(backend)
        res = engine.run(
            task_name="mini_query_dsl",
            spec_text=TASK2_SPEC,
            required_symbols=["QuerySyntaxError", "QueryEvalError", "tokenize_query", "evaluate_query"],
        )
        self.assertGreaterEqual(res.stats.pass2_collapsed_merges, 2)
        names = {n.name for n in res.nodes.values()}
        self.assertNotIn("validate_query_str", names)
        self.assertNotIn("trim_query_whitespace", names)
        self.assertIn("scan_query_tokens", names)
        for req in ("QuerySyntaxError", "QueryEvalError", "tokenize_query", "evaluate_query"):
            self.assertIn(req, names)

        scanner = next(n for n in res.nodes.values() if n.name == "scan_query_tokens")
        self.assertGreaterEqual(scanner.estimated_lines, 20)
        self.assertLessEqual(scanner.estimated_lines, 40)

        # Verify co-node contract type locked to List[Tuple[str, Any]]
        parser = next(n for n in res.nodes.values() if n.name == "parse_query")
        self.assertEqual(parser.inputs[0]["type"], "List[Tuple[str, Any]]")
        self.assertGreaterEqual(res.stats.pass2_conode_links_aligned, 2)

        edge_types = {e.edge_type for e in engine.rcg_circuit.edges}
        self.assertIn("sub_node_of", edge_types)
        self.assertIn("co_node_of", edge_types)
        self.assertIn("calls", edge_types)

    def test_3_rcg1_planplan_strict_check_and_hygiene(self) -> None:
        backend = _Mock48LayerLatentBackend(_default_forms())
        engine = M3ATwoPassOntologyPyramid(backend)
        plan_sh = Path.home() / "VMs" / "vm_manager" / "mailbox" / "agent_memory_framework" / "plan.sh"
        with tempfile.TemporaryDirectory() as tmp:
            plan_dir = Path(tmp) / "PlanPlan"
            res = engine.run(
                task_name="mini_query_dsl",
                spec_text=TASK2_SPEC,
                required_symbols=["QuerySyntaxError", "QueryEvalError", "tokenize_query", "evaluate_query"],
                planplan_dir=plan_dir,
            )
            self.assertTrue(res.core_files)
            self.assertTrue(res.check_files)
            for cf in res.core_files + res.check_files:
                txt = Path(cf).read_text(encoding="utf-8")
                self.assertEqual(validate_planplan_lexicon(txt), [], f"Lexicon violation in {cf}")
                self.assertNotIn("in_file: false", txt)

            for n in res.nodes.values():
                if n.sub_node_ids:
                    self.assertFalse(n.in_file)
                else:
                    self.assertTrue(n.in_file)

            if plan_sh.is_file():
                chk = subprocess.run(
                    ["bash", str(plan_sh), "check", str(plan_dir), "--strict"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(chk.returncode, 0, f"plan.sh check failed:\n{chk.stdout}\n{chk.stderr}")
                hyg = subprocess.run(
                    ["bash", str(plan_sh), "hygiene", str(plan_dir), "--strict"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(hyg.returncode, 0, f"plan.sh hygiene failed:\n{hyg.stdout}\n{hyg.stderr}")

    def test_4_surgical_diagnose_node_failure_pyramid(self) -> None:
        backend = _Mock48LayerLatentBackend(_default_forms())
        engine = M3ATwoPassOntologyPyramid(backend)
        res = engine.run(
            task_name="mini_query_dsl",
            spec_text=TASK2_SPEC,
            required_symbols=["QuerySyntaxError", "QueryEvalError", "tokenize_query", "evaluate_query"],
        )
        target_id = next(n.node_id for n in res.nodes.values() if n.name == "evaluate_expression")
        diag = engine.diagnose_node_failure_pyramid(
            failing_node_id=target_id,
            failure_report="TypeError: unsupported comparison between str and int",
            counterexample_trace="evaluate_query('age > 10', {'age': 'ten'})",
            round_idx=1,
        )
        self.assertTrue(diag.negative_constraint_id.startswith("neg::diag::"))
        self.assertIn(diag.negative_constraint_id, engine.rcg_circuit.headers)
        falsifies_edges = [
            e for e in engine.rcg_circuit.edges if e.edge_type == "falsifies" and e.dst_id == target_id
        ]
        self.assertTrue(falsifies_edges)
        self.assertTrue(diag.co_node_contract_alignment)

        # Reject monolithic whole-file dump
        monolithic = "\n".join(f"line_{i} = {i}" for i in range(120))
        with self.assertRaises(ValueError):
            engine.diagnose_node_failure_pyramid(
                failing_node_id=target_id,
                failure_report="Monolithic failure",
                raw_source_dump=monolithic,
            )

    def test_5_live_colab_14b_mini_query_dsl(self) -> None:
        health_url = "http://127.0.0.1:18771/health"
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                status_code = resp.status
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            exc.close()
            self.skipTest(f"Live Colab endpoint {health_url} offline: {exc}")
            return
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            self.skipTest(f"Live Colab endpoint {health_url} offline: {exc}")
            return
        if status_code != 200 or data.get("status") != "ok":
            self.skipTest(f"Live Colab endpoint unhealthy: {data}")
            return

        # Live backend adapter when tunnel is active
        class _HttpLatentBackend:
            def _post(self, path: str, payload: Dict[str, Any]) -> Any:
                req = urllib.request.Request(
                    f"http://127.0.0.1:18771{path}",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=90.0) as r:
                    return json.loads(r.read().decode("utf-8"))

            def encode_batch(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
                res = self._post("/v1/latent/encode_batch", {"items": items})
                return list(res.get("latents") or res.get("results") or [])

            def mix_batch(self, ops: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
                res = self._post("/v1/latent/mix_batch", {"ops": ops})
                return list(res.get("latents") or res.get("results") or [])

            def generate(self, **kwargs: Any) -> Dict[str, Any]:
                return self._post("/v1/latent/generate", kwargs)

        engine = M3ATwoPassOntologyPyramid(_HttpLatentBackend())
        plan_sh = Path.home() / "VMs" / "vm_manager" / "mailbox" / "agent_memory_framework" / "plan.sh"
        with tempfile.TemporaryDirectory() as tmp:
            plan_dir = Path(tmp) / "PlanPlan"
            res = engine.run(
                task_name="mini_query_dsl",
                spec_text=TASK2_SPEC,
                required_symbols=["QuerySyntaxError", "QueryEvalError", "tokenize_query", "evaluate_query"],
                planplan_dir=plan_dir,
            )
            names = {n.name for n in res.nodes.values()}
            for req in ("QuerySyntaxError", "QueryEvalError", "tokenize_query", "evaluate_query"):
                self.assertIn(req, names)
            joined = " ".join(names).lower()
            self.assertNotIn("stop_words", joined)
            self.assertNotIn("stemming", joined)
            if plan_sh.is_file():
                chk = subprocess.run(
                    ["bash", str(plan_sh), "check", str(plan_dir), "--strict"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(chk.returncode, 0, f"Live plan.sh check failed:\n{chk.stdout}\n{chk.stderr}")

    def test_6_phase1_lossless_trinity_pyramid_and_two_rcg_interop(self) -> None:
        """Verify seamless end-to-end interop with Phase 1 LosslessMultiBasisPyramid + TwoRCGBridge."""
        from Research.pyramid_graph_model.lossless_trinity_pyramid import M1InputAnalysisModule
        from Research.pyramid_graph_model.two_rcg_bridge import TwoRCGBridge

        deps_dir = str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs")
        if deps_dir not in sys.path:
            sys.path.insert(0, deps_dir)
        import latent_engine_lossless as lel  # type: ignore

        class _ScriptedMockLosslessBackend(lel.MockLosslessLatentBackend):
            def __init__(self, forms: Dict[str, str]) -> None:
                super().__init__()
                self._forms = forms

            def generate(
                self,
                system: str,
                latent_ids: List[str],
                prompt: str,
                max_tokens: int = 3200,
                ast_grammar_mode: bool = False,
                required_symbols: Any = None,
                temperature: float = 0.0,
                **kwargs: Any,
            ) -> Dict[str, Any]:
                del latent_ids, max_tokens, ast_grammar_mode, required_symbols, temperature, kwargs
                if (
                    "Pass-2 ontology cleanup" in system
                    or "reviewing the planned module architecture" in system
                ):
                    return {
                        "text": (
                            "```yaml\n"
                            "merge_groups:\n"
                            "  - target_name: scan_query_tokens\n"
                            "    sources: [validate_query_str, trim_query_whitespace, scan_query_tokens]\n"
                            "    estimated_lines: 32\n"
                            "conode_contracts:\n"
                            "  - producer: scan_query_tokens\n"
                            "    consumer: parse_query\n"
                            "    shared_type: List[Tuple[str, Any]]\n"
                            "```"
                        )
                    }
                node_name = "mini_query_dsl"
                for ln in prompt.splitlines():
                    if ln.startswith(("node_name:", "module:", "component:")):
                        node_name = ln.split(":", 1)[1].strip()
                        break
                txt = self._forms.get(
                    node_name,
                    f"name: {node_name}\nkind: function\nin_file: true\nestimated_lines: 24\nsummary: Leaf {node_name}\nsub_nodes: []\n",
                )
                return {"text": f"```yaml\n{txt}\n```"}

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            m1_mod = M1InputAnalysisModule(section_size=240, local_depth=1, recurrent_steps=2)
            be = _ScriptedMockLosslessBackend(_default_forms())
            m1_out = m1_mod.analyze(TASK2_SPEC, be, bridge=bridge)
            svc_pyr = m1_out["trinity"]["core_results"]["service"] if "trinity" in m1_out else m1_out.get("core_results", {}).get("service", m1_out)
            m3a = M3ATwoPassOntologyPyramid(be, rcg_circuit=bridge.circuit, rcg_bridge=bridge, recurrent_steps=2)
            res = m3a.run(
                task_name="mini_query_dsl",
                spec_text=TASK2_SPEC,
                required_symbols=["QuerySyntaxError", "QueryEvalError", "tokenize_query", "evaluate_query"],
                m1_pyramid_input=svc_pyr,
                planplan_dir=tpath / "PlanPlan",
            )
            self.assertEqual(res.stats.internal_prose_handoffs, 0)
            self.assertEqual(res.stats.debug_cycles_consumed, 0)
            self.assertGreaterEqual(res.stats.pass2_collapsed_merges, 2)
            self.assertIn("scan_query_tokens->parse_query", res.conode_alignments)

    def test_infer_structural_density_and_in_place_resplit(self) -> None:
        from Research.pyramid_graph_model.two_rcg_bridge import TwoRCGBridge
        from Research.pyramid_graph_model.lossless_trinity_pyramid import M1InputAnalysisModule

        deps_dir = str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs")
        if deps_dir not in sys.path:
            sys.path.insert(0, deps_dir)
        import latent_engine_lossless as lel  # type: ignore

        self.assertEqual(
            _infer_structural_density("QuerySyntaxError", "exception", "err", "class QuerySyntaxError(ValueError)", TASK2_SPEC),
            (False, 4),
        )
        dense_flag, est = _infer_structural_density(
            "evaluate_query", "function", "Evaluate DSL query", "def evaluate_query(query: str, record: dict) -> bool:", TASK2_SPEC
        )
        self.assertTrue(dense_flag)
        self.assertGreaterEqual(est, 48)

        class _ResplitMockBackend(lel.MockLosslessLatentBackend):
            def generate(
                self,
                system: str,
                latent_ids: List[str],
                prompt: str,
                max_tokens: int = 3200,
                ast_grammar_mode: bool = False,
                required_symbols: Any = None,
                temperature: float = 0.0,
                **kwargs: Any,
            ) -> Dict[str, Any]:
                del latent_ids, max_tokens, ast_grammar_mode, required_symbols, temperature, kwargs
                if (
                    "Phase-4 surgical node failure diagnoser" in system
                    or "diagnosing why a target Python function failed" in system
                ):
                    return {
                        "text": (
                            "```yaml\n"
                            "root_cause: evaluate_query combines field lookup and recursive boolean evaluation.\n"
                            "co_node_contract_alignment: Keep tokenize_query -> evaluate_query\n"
                            "implicated_nodes: [evaluate_query]\n"
                            "requires_structural_resplit: true\n"
                            "```"
                        )
                    }
                if (
                    "Pass-2 ontology cleanup" in system
                    or "reviewing the planned module architecture" in system
                ):
                    return {"text": "```yaml\nmerge_groups: []\nconode_contracts: []\n```"}
                if "level: 0" in prompt:
                    return {
                        "text": (
                            "```yaml\n"
                            "name: mini_query_dsl\nkind: package\nin_file: false\n"
                            "summary: Query DSL.\n"
                            "sub_nodes:\n"
                            "  - name: QuerySyntaxError\n    kind: exception\n    in_file: true\n    estimated_lines: 4\n"
                            "  - name: process_expr\n    kind: function\n    in_file: true\n    is_dense: false\n    estimated_lines: 18\n"
                            "```"
                        )
                    }
                if "node_name: process_expr" in prompt or "component: process_expr" in prompt:
                    return {
                        "text": (
                            "```yaml\n"
                            "in_file: false\n"
                            "sub_nodes:\n"
                            "  - name: resolve_field\n    kind: function\n    in_file: true\n    estimated_lines: 22\n"
                            "    signature: 'def resolve_field(ident: str, record: dict, strict: bool = True) -> Any:'\n"
                            "  - name: eval_ast\n    kind: function\n    in_file: true\n    estimated_lines: 30\n"
                            "    signature: 'def eval_ast(tokens: list, record: dict, strict: bool = True) -> bool:'\n"
                            "```"
                        )
                    }
                return {"text": "```yaml\nin_file: true\nsub_nodes: []\n```"}

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            be = _ResplitMockBackend()
            m1_out = M1InputAnalysisModule(section_size=240, local_depth=1, recurrent_steps=2).analyze(TASK2_SPEC, be, bridge=bridge)
            svc_pyr = m1_out["core_results"]["service"]
            m3a = M3ATwoPassOntologyPyramid(be, rcg_circuit=bridge.circuit, rcg_bridge=bridge, recurrent_steps=2)
            plan_dir = tpath / "PlanPlan"
            res = m3a.run(
                task_name="mini_query_dsl",
                spec_text="Simple helper spec for process_expr.",
                required_symbols=["QuerySyntaxError", "process_expr"],
                m1_pyramid_input=svc_pyr,
                planplan_dir=plan_dir,
            )
            target_nid = next(nid for nid, n in res.nodes.items() if n.name == "process_expr")
            self.assertTrue(res.nodes[target_nid].in_file)

            diag = m3a.diagnose_node_failure_pyramid(target_nid, "too complex for single leaf", "depth failure")
            self.assertTrue(diag.requires_structural_resplit)

            added = m3a.expand_node_subpyramid_in_place(
                res,
                target_nid,
                diagnosis=diag,
                m1_pyramid_input=svc_pyr,
                spec_text=TASK2_SPEC,
                required_symbols=["QuerySyntaxError", "process_expr"],
            )
            self.assertEqual(len(added), 2)
            self.assertFalse(res.nodes[target_nid].in_file)
            self.assertTrue(all(res.nodes[cid].in_file for cid in added))
            self.assertEqual({res.nodes[cid].name for cid in added}, {"resolve_field", "eval_ast"})
            for cf in res.core_files + res.check_files:
                self.assertEqual(validate_planplan_lexicon(Path(cf).read_text(encoding="utf-8")), [])
            plan_sh = Path.home() / "VMs" / "vm_manager" / "mailbox" / "agent_memory_framework" / "plan.sh"
            if plan_sh.is_file():
                chk = subprocess.run(["bash", str(plan_sh), "check", str(plan_dir), "--strict"], capture_output=True, text=True)
                self.assertEqual(chk.returncode, 0, chk.stdout + chk.stderr)

    def test_yaml_alias_normalization_and_verbatim_spec_signatures(self) -> None:
        from Research.pyramid_graph_model.two_rcg_bridge import TwoRCGBridge
        from Research.pyramid_graph_model.lossless_trinity_pyramid import M1InputAnalysisModule

        deps_dir = str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs")
        if deps_dir not in sys.path:
            sys.path.insert(0, deps_dir)
        import latent_engine_lossless as lel  # type: ignore

        norm = _normalize_subnode_entries(
            {
                "sub_node": [
                    {
                        "node_name": "field_value_resolver",
                        "node_kind": "helper",
                        "def_signature": "def field_value_resolver(record: dict, field_path: str) -> Any",
                        "description": "Resolve dotted fields.",
                    }
                ]
            }
        )
        self.assertEqual(len(norm), 1)
        self.assertEqual(norm[0]["name"], "field_value_resolver")
        self.assertEqual(norm[0]["kind"], "helper")
        self.assertEqual(norm[0]["signature"], "def field_value_resolver(record: dict, field_path: str) -> Any")

        dsl_spec = (
            "DEFINE QuerySyntaxError: Exception subclass of ValueError raised for bad tokens.\n"
            "DEFINE tokenize_query: Pure-stdlib function tokenize_query(query: str) -> list[tuple[str, object]].\n"
            "DEFINE evaluate_query: Pure-stdlib function evaluate_query(query: str, record: dict, strict: bool = True) -> bool.\n\n"
            "1. Lexical Grammar: tokens use LPAREN, OP, BOOL, NULL, IDENT.\n"
            "2. Expression Grammar: OR, AND, NOT precedence and short-circuit evaluation.\n"
        )
        sigs = _extract_verbatim_spec_signatures(dsl_spec, ["QuerySyntaxError", "tokenize_query", "evaluate_query"])
        self.assertEqual(sigs["QuerySyntaxError"], "class QuerySyntaxError(ValueError)")
        self.assertEqual(sigs["tokenize_query"], "def tokenize_query(query: str) -> list[tuple[str, object]]:")
        self.assertEqual(sigs["evaluate_query"], "def evaluate_query(query: str, record: dict, strict: bool = True) -> bool:")

        class _AliasSubnodeBackend(lel.MockLosslessLatentBackend):
            def generate(
                self,
                system: str,
                latent_ids: List[str],
                prompt: str,
                max_tokens: int = 3200,
                ast_grammar_mode: bool = False,
                required_symbols: Any = None,
                temperature: float = 0.0,
                **kwargs: Any,
            ) -> Dict[str, Any]:
                del latent_ids, max_tokens, ast_grammar_mode, required_symbols, temperature, kwargs
                if (
                    "Pass-2 ontology cleanup" in system
                    or "reviewing the planned module architecture" in system
                ):
                    return {"text": "```yaml\nmerge_groups: []\nconode_contracts: []\n```"}
                if "level: 0" in prompt:
                    return {
                        "text": (
                            "```yaml\n"
                            "name: mini_query_dsl\nkind: package\nin_file: false\n"
                            "sub_node:\n"
                            "  - node_name: QuerySyntaxError\n    node_kind: exception\n    in_file: true\n"
                            "  - node_name: tokenize_query\n    node_kind: function\n    def_signature: 'def tokenize_query(q: str) -> List[Token]'\n"
                            "  - node_name: evaluate_query\n    node_kind: function\n    def_signature: 'def evaluate_query(tokens: list, record: dict) -> bool'\n"
                            "```"
                        )
                    }
                if "node_name: evaluate_query" in prompt or "component: evaluate_query" in prompt:
                    return {
                        "text": (
                            "```yaml\n"
                            "sub_node:\n"
                            "  - node_name: field_value_resolver\n    node_kind: helper\n"
                            "    def_signature: 'def field_value_resolver(record: dict, field_path: str) -> Any:'\n"
                            "  - node_name: recursive_expression_evaluator\n    node_kind: helper\n"
                            "    def_signature: 'def recursive_expression_evaluator(tokens: list, record: dict, strict: bool = True) -> bool:'\n"
                            "```"
                        )
                    }
                return {"text": "```yaml\nin_file: true\nsub_nodes: []\n```"}

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bridge = TwoRCGBridge(archive_root=tpath / "rcg1", vault_dir=tpath / "vault")
            be = _AliasSubnodeBackend()
            m1_out = M1InputAnalysisModule(section_size=240, local_depth=1, recurrent_steps=2).analyze(dsl_spec, be, bridge=bridge)
            svc_pyr = m1_out["core_results"]["service"]
            m3a = M3ATwoPassOntologyPyramid(be, rcg_circuit=bridge.circuit, rcg_bridge=bridge, recurrent_steps=2)
            res = m3a.run(
                task_name="mini_query_dsl",
                spec_text=dsl_spec,
                required_symbols=["QuerySyntaxError", "tokenize_query", "evaluate_query"],
                m1_pyramid_input=svc_pyr,
                planplan_dir=tpath / "PlanPlan",
            )
            by_name = {n.name: n for n in res.nodes.values()}
            self.assertEqual(by_name["tokenize_query"].signature, "def tokenize_query(query: str) -> list[tuple[str, object]]:")
            self.assertEqual(by_name["evaluate_query"].signature, "def evaluate_query(query: str, record: dict, strict: bool = True) -> bool:")
            self.assertIn("field_value_resolver", by_name)
            self.assertIn("recursive_expression_evaluator", by_name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
