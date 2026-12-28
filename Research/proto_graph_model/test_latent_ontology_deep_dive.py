"""Colab verification suite for Pure Continuous Latent-ese Recursive PlanPlan Ontology Deep-Dive."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Sequence

HERE = Path(__file__).resolve().parent
RESEARCH_DIR = HERE.parent
REPO_ROOT = RESEARCH_DIR.parent
for _p in (str(REPO_ROOT), str(RESEARCH_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Research.proto_graph_model.active_rcg_circuit import ActiveRCGCircuit, compute_key_sig64
from Research.proto_graph_model.latent_ontology_deep_dive import (
    FORBIDDEN_LEXICON_RE,
    LatentBoundaryNode,
    OntologyDeepDiver,
    execute_leaves_bottom_up,
)
from Research.proto_graph_model.m4_lab_toolset import M4LabToolset


class _FakeContinuousLatentBackend:
    """Deterministic Coconut `mix_batch` + boundary-decode backend verifying pure Latent-ese transport."""

    def __init__(self, boundary_forms: Dict[str, str]) -> None:
        self.boundary_forms = dict(boundary_forms)
        self.mix_calls: List[Dict[str, Any]] = []
        self.generate_calls: List[Dict[str, Any]] = []
        self._counter = 0
        self.store: Dict[str, Dict[str, Any]] = {
            "lat_root_0": {
                "latent_id": "lat_root_0",
                "sig64": compute_key_sig64("root_system_latent"),
                "recurrent_steps": 4,
                "text": "",
                "node_name": "root_app",
            }
        }

    def mix_batch(self, ops: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for op in ops:
            self._counter += 1
            lid = f"lat_mix_{self._counter}"
            role = str(op.get("role", "mix"))
            instr = str(op.get("instruction", ""))
            # Extract node name from instruction `latent_zoom:<addr>:<name>:<kind>`
            parts = instr.split(":")
            node_name = parts[2] if len(parts) >= 3 else role
            rec = {
                "latent_id": lid,
                "sig64": compute_key_sig64(f"{role}:{instr}:{op.get('anchor_id')}"),
                "recurrent_steps": int(op.get("recurrent_steps", 4)),
                "text": "",  # Strict Coconut Latent-ese: ZERO internal text decode!
                "node_name": node_name,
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
        ast_grammar_mode: bool = False,
    ) -> Dict[str, Any]:
        self.generate_calls.append(
            {
                "system": system,
                "latent_ids": list(latent_ids),
                "prompt": prompt,
                "max_tokens": max_tokens,
                "ast_grammar_mode": ast_grammar_mode,
            }
        )
        assert latent_ids, "Boundary decode must condition on a live latent_id!"
        # Verify ZERO downward prose summaries were passed into the boundary prompt
        assert "concept_description" not in prompt.lower()
        lid = latent_ids[-1]
        node_name = self.store[lid]["node_name"]
        yaml_txt = self.boundary_forms.get(
            node_name,
            f"name: {node_name}\nkind: function\nin_file: true\nsummary: Atomic leaf {node_name}\nsub_nodes: []\n",
        )
        return {"text": f"```yaml\n{yaml_txt}\n```"}


class TestLatentOntologyDeepDive(unittest.TestCase):
    def test_1_five_level_unbounded_deep_dive_and_planplan_disk_emission(self) -> None:
        """Depth >= 5 recursive split with max_depth=None, pure Latent-ese mix_batch, and strict PlanPlan files."""
        forms = {
            "query_platform": """
name: query_platform
kind: package
summary: Top-level query platform package
sub_nodes:
  - name: execution_subsystem
    kind: subsystem
    summary: Query execution subsystem
""",
            "execution_subsystem": """
name: execution_subsystem
kind: subsystem
summary: Coordinates parsing and evaluation
sub_nodes:
  - name: eval_component
    kind: component
    summary: Expression evaluation component
""",
            "eval_component": """
name: eval_component
kind: component
summary: Evaluates AST expressions
sub_nodes:
  - name: numeric_module
    kind: module
    summary: Numeric helper module
""",
            "numeric_module": """
name: numeric_module
kind: module
summary: Numeric arithmetic operations
sub_nodes:
  - name: scaler_group
    kind: class
    summary: Linear scaling group
""",
            "scaler_group": """
name: scaler_group
kind: class
summary: Groups linear scaling helpers
sub_nodes:
  - name: scale_offset
    kind: function
    in_file: true
    signature: def scale_offset(x, k):
    summary: Compute linear scale plus offset
  - name: clamp_unit
    kind: function
    in_file: true
    signature: def clamp_unit(v):
    summary: Clamp numeric value to unit range
""",
        }
        be = _FakeContinuousLatentBackend(forms)
        circuit = ActiveRCGCircuit()
        diver = OntologyDeepDiver(
            be,
            circuit=circuit,
            recurrent_steps=4,
            max_depth=None,  # Unbounded (only safety ceiling 32!)
            max_debug_cycles=6,
        )

        with tempfile.TemporaryDirectory(prefix="planplan_deep5_") as td:
            res = diver.deep_dive(
                root_name="query_platform",
                root_latent_id="lat_root_0",
                root_kind="package",
                out_dir=Path(td),
            )

            # Verify >= 5 nested levels reached with ZERO artificial shallow cap
            self.assertGreaterEqual(res.stats.levels_reached, 5)
            self.assertEqual(res.stats.stopped_reason, "all_leaves_reached")
            self.assertEqual(res.stats.leaf_nodes, 2)
            self.assertEqual(res.stats.non_leaf_nodes, 5)
            self.assertEqual(res.stats.total_nodes, 7)

            # Pure Latent-ese invariant: every node got a real Coconut mix_batch call with text==""
            self.assertEqual(res.stats.latent_mix_calls, 7)
            self.assertEqual(res.stats.internal_prose_handoffs, 0)
            for call in be.mix_calls:
                self.assertEqual(call["recurrent_steps"], 4)
                self.assertTrue(call["anchor_id"])
            for lid, rec in be.store.items():
                self.assertEqual(rec["text"], "")

            # External boundary decodes only for non-leaf nodes (5 non-leaf nodes, 2 already-marked leaves skipped!)
            self.assertEqual(res.stats.external_boundary_decodes, 5)

            # Verify PlanPlan CORE_*.md files emitted cleanly on disk with strict lexical purity & in_file grammar
            self.assertEqual(len(res.core_files), 5)
            all_text = ""
            for cf in res.core_files:
                txt = Path(cf).read_text(encoding="utf-8")
                self.assertIsNone(FORBIDDEN_LEXICON_RE.search(txt), f"Forbidden lexicon in {cf}")
                self.assertNotIn("in_file: false", txt)
                all_text += txt
            self.assertIn("in_file: true", all_text)
            self.assertIn("scale_offset", all_text)
            self.assertIn("clamp_unit", all_text)

            # Verify ActiveRCGCircuit registered all 7 nodes with sub_node_of and co_node_of edges
            self.assertEqual(len(circuit.headers), 7)
            edge_types = {e.edge_type for e in circuit.edges}
            self.assertIn("sub_node_of", edge_types)
            self.assertIn("co_node_of", edge_types)

    def test_2_cycle_and_duplicate_split_guard(self) -> None:
        """Duplicate recursive self-splitting halts cleanly via cycle_guard without infinite loop."""
        forms = {
            "loopy_mod": """
name: loopy_mod
kind: module
summary: Tries to split into child_a
sub_nodes:
  - name: stage_a
    kind: component
    summary: Stage A component
""",
            "stage_a": """
name: stage_a
kind: component
summary: Tries to re-emit loopy_mod and stage_a infinitely
sub_nodes:
  - name: loopy_mod
    kind: module
    summary: Cycle back to root
  - name: stage_a
    kind: component
    summary: Duplicate self split
""",
        }
        be = _FakeContinuousLatentBackend(forms)
        diver = OntologyDeepDiver(be, max_depth=None, safety_max_depth=32)
        res = diver.deep_dive(root_name="loopy_mod", root_latent_id="lat_root_0", root_kind="module")

        self.assertGreaterEqual(res.stats.cycle_guard_hits, 2)
        self.assertEqual(res.stats.stopped_reason, "cycle_guard")
        self.assertEqual(res.stats.total_nodes, 2)
        # Demoted cleanly to leaf so bottom-up execution can still run
        stage_nodes = [n for n in res.nodes.values() if n.name == "stage_a"]
        self.assertEqual(len(stage_nodes), 1)
        self.assertTrue(stage_nodes[0].in_file)

    def test_3_expansion_budget_strictly_decoupled_from_debug_cycles(self) -> None:
        """Multi-level ontology expansion consumes ZERO debug cycles."""
        forms = {
            "deep_root": "name: deep_root\nkind: module\nsub_nodes:\n  - name: lvl1\n    kind: subsystem\n",
            "lvl1": "name: lvl1\nkind: subsystem\nsub_nodes:\n  - name: lvl2\n    kind: component\n",
            "lvl2": "name: lvl2\nkind: component\nsub_nodes:\n  - name: lvl3\n    kind: class\n",
            "lvl3": "name: lvl3\nkind: class\nsub_nodes:\n  - name: leaf_fn\n    kind: function\n    in_file: true\n",
        }
        be = _FakeContinuousLatentBackend(forms)
        diver = OntologyDeepDiver(be, max_depth=None, max_debug_cycles=5)
        res = diver.deep_dive(root_name="deep_root", root_latent_id="lat_root_0", root_kind="module")

        self.assertEqual(res.stats.levels_reached, 4)
        self.assertEqual(res.stats.debug_cycles_consumed, 0)
        self.assertEqual(diver.debug_cycles_remaining, 5)

    def test_4_direct_leaf_level_m4_mechanical_solver_and_upward_propagation(self) -> None:
        """M4 Lab's real 5-solver SharedSolverBoard solves an atomic leaf directly (0 LLM calls!) and propagates upward."""
        forms = {
            "formatter_mod": """
name: formatter_mod
kind: module
summary: Formats padded calendar rows using atomic helper
sub_nodes:
  - name: format_cols
    kind: function
    in_file: true
    signature: def format_cols(cols, colwidth, spacing):
    summary: Center each column to colwidth and join with spacing spaces
""",
        }
        be = _FakeContinuousLatentBackend(forms)
        circuit = ActiveRCGCircuit()
        m4_toolset = M4LabToolset(circuit=circuit)
        diver = OntologyDeepDiver(be, circuit=circuit, max_depth=None)

        dd = diver.deep_dive(root_name="formatter_mod", root_latent_id="lat_root_0", root_kind="module")
        self.assertEqual(dd.stats.leaf_nodes, 1)

        # Concrete worked examples for the atomic leaf `format_cols` -> M4 LoopSynthesizer solves with ZERO LLM!
        # Exact Python: (' ' * spacing).join(c.center(colwidth) for c in cols)
        worked_leaf = [
            {"inputs": {"cols": ["a", "bb"], "colwidth": 4, "spacing": 2}, "output": (" " * 2).join(c.center(4) for c in ["a", "bb"])},
            {"inputs": {"cols": ["x", "yy", "z"], "colwidth": 3, "spacing": 1}, "output": (" " * 1).join(c.center(3) for c in ["x", "yy", "z"])},
            {"inputs": {"cols": ["hi", "ok"], "colwidth": 5, "spacing": 3}, "output": (" " * 3).join(c.center(5) for c in ["hi", "ok"])},
            {"inputs": {"cols": [], "colwidth": 4, "spacing": 2}, "output": ""},
        ]

        m3_called_nodes: List[str] = []
        observed_super_rcg_profiles: List[Dict[str, Any]] = []

        def _pure_neural_m3_coder(
            nd: LatentBoundaryNode,
            *,
            latent_id: str,
            rcg_context: Dict[str, Any],
            one_hop_context: str,
        ) -> str:
            m3_called_nodes.append(nd.name)
            self.assertTrue(latent_id)
            if nd.name == "formatter_mod":
                observed_super_rcg_profiles.extend(rcg_context.get("inherited_callable_profiles") or [])
                self.assertIn("def format_cols", one_hop_context)
                return (
                    "def render_banner(cols, colwidth, spacing):\n"
                    "    return '[' + format_cols(cols, colwidth, spacing) + ']'\n"
                )
            raise AssertionError(f"M3 should NOT have been called on leaf {nd.name} solved by M4!")

        exec_res = execute_leaves_bottom_up(
            dd,
            m3_coder_fn=_pure_neural_m3_coder,
            m4_lab_toolset=m4_toolset,
            worked_examples_by_node={"format_cols": worked_leaf},
            use_tower=False,  # Test itself already runs INSIDE Colab sandbox!
            total_timeout_s=10.0,
        )

        # Verify M4 Lab solved `format_cols` directly at the leaf level with ZERO M3 calls on that leaf!
        self.assertEqual(exec_res["m4_leaf_solves"], 1)
        self.assertNotIn("format_cols", m3_called_nodes)
        self.assertIn("formatter_mod", m3_called_nodes)

        # Verify verified CallableProfile propagated upward on ActiveRCGCircuit to super_node!
        prof_names = [p.get("callable_name") for p in observed_super_rcg_profiles]
        self.assertIn("format_cols", prof_names)

        # Verify assembled bottom-up Python module executes end-to-end calling the M4-synthesized leaf!
        ns: Dict[str, Any] = {}
        exec(compile(exec_res["assembled_code"], "<assembled_ontology>", "exec"), ns)
        expected_ab = (" " * 2).join(c.center(4) for c in ["a", "bb"])
        self.assertEqual(ns["format_cols"](["a", "bb"], 4, 2), expected_ab)
        self.assertEqual(ns["render_banner"](["a", "bb"], 4, 2), f"[{expected_ab}]")


if __name__ == "__main__":
    unittest.main(verbosity=2)
