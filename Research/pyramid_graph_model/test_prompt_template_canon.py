"""Canonical prompt template and zero-LLM-in-M4/M5 verification tests."""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List

_ENGINE_DIR = Path(__file__).resolve().parent
_RESEARCH_DIR = _ENGINE_DIR.parent
_REPO_ROOT = _RESEARCH_DIR.parent
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_ENGINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Research.pyramid_graph_model.lossless_trinity_pyramid import (
    CANONICAL_MODULE_IDENTITIES, format_templated_leaf_section, unified_down_instruction, unified_up_instruction,
)
from Research.pyramid_graph_model import m3a_two_pass_ontology_pyramid as m3a_mod
from Research.pyramid_graph_model.m3b_todo_depth_pyramid import M3BTodoDepthPyramid
from Research.pyramid_graph_model import m3c_test_author_pyramid as m3c_mod

_BANNED_JARGON = (
    "super_node", "sub_node", "co-node", "co_node", "in_file", "is_dense",
    "Phase-4", "Pass-2", "requires_structural_resplit", "LATENT_CONTEXT", "from __future__",
)
_BANNED_M3B_PROMPTS = ("from __future__", "NODE CONTRACT & CO-NODE", "co_node_contracts", "required_direct_sub_nodes")

def _str_literals(node: ast.AST) -> str:
    return " ".join(n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str))

def _dict_str_kv(node: ast.Dict) -> Dict[str, ast.AST]:
    return {k.value: v for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant) and isinstance(k.value, str)}


class _Spy3DBackend:
    def __init__(self) -> None:
        self._n = 0
        self.mix_ops: List[Dict[str, Any]] = []
        self.gen_calls: List[Dict[str, Any]] = []

    def encode_batch(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        self._n += len(items)
        return [{"latent_id": f"e_{self._n - len(items) + i + 1}", "sig64": [0.1] * 64} for i in range(len(items))]

    def mix_batch(self, ops: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        self.mix_ops.extend(ops)
        self._n += len(ops)
        return [{"latent_id": f"m_{self._n - len(ops) + i + 1}", "sig64": [0.1] * 64} for i in range(len(ops))]

    def generate(self, system: str = "", latent_ids: Any = None, prompt: str = "", **kw: Any) -> Dict[str, Any]:
        del latent_ids, kw
        self.gen_calls.append({"system": system, "prompt": prompt})
        if "diagnosing a failing Python function" in system:
            return {"text": "1. Root cause: wrong offset.\n2. Coordinated changes: return x + 1."}
        return {"text": "```python\ndef add_one(x: int) -> int:\n    return x + 1\n```"}


class TestPromptTemplateCanon(unittest.TestCase):
    """Enforce V6/B3/E4b prompt canon, lexical purity, and zero LLM calls in M4/M5."""

    def test_trinity_v6_b3_leaf_and_module_identities(self) -> None:
        up = unified_up_instruction("input_analysis", "UP")
        for clause in (
            "abstract the provided sections into one dense higher-level technical brief",
            "State exact rules, cross-section couplings, constants, operators, and signatures directly",
            "PRIOR NOTES & DEFINITIONS",
            "Relation to Prior Notes:",
            "Needs Verification:",
        ):
            self.assertIn(clause, up)
        self.assertNotIn("summary", up.lower())
        self.assertNotIn("summarize", up.lower())

        down = unified_down_instruction("code_implementation", "DOWN")
        for clause in (
            "update the technical brief for SECTION TO UPDATE",
            "BROADER CONTEXT",
            "apply to, clarify, connect to, reprioritize, or conflict with",
            "leaving out details about unrelated components",
            "Conflict:",
            "PRIOR NOTES & DEFINITIONS",
            "Relation to Prior Notes:",
        ):
            self.assertIn(clause, down)
        self.assertNotIn("summary", down.lower())
        self.assertNotIn("summarize", down.lower())

        leaf = format_templated_leaf_section("def inc(x: int) -> int:\n    return x + 1", 0, 1, "input_analysis", "prior fact")
        self.assertIn("--- PRIOR NOTES & DEFINITIONS ---", leaf)
        self.assertIn("never silently overwrite", leaf)
        self.assertIn("Conflict:", leaf)

        _org = "in a modular engineering organization."
        for key, phrase in (
            ("input_analysis", "lead input analyst"),
            ("operations_coordinating", "lead operations coordinator"),
            ("code_implementation", "lead implementation engineer"),
            ("laboratory", "lead verification and research analyst"),
            ("final_delivery", "lead delivery reviewer"),
            ("code_implementation_liaison", "code implementation liaison coordinator"),
            ("coder_liaison", "code implementation liaison coordinator"),
            ("laboratory_liaison", "laboratory verification liaison coordinator"),
            ("lab_liaison", "laboratory verification liaison coordinator"),
            ("final_delivery_liaison", "final delivery liaison coordinator"),
            ("output_liaison", "final delivery liaison coordinator"),
        ):
            self.assertEqual(CANONICAL_MODULE_IDENTITIES.get(key), f"You are the {phrase} {_org}")

    def test_m3a_prompts_zero_summary_and_zero_jargon(self) -> None:
        samples = {
            "_PASS1_BOUNDARY_SYS": m3a_mod._PASS1_BOUNDARY_SYS, "_PASS2_SETTLE_SYS": m3a_mod._PASS2_SETTLE_SYS,
            "_DIAG_SYS": m3a_mod._DIAG_SYS, "_m3a_up_instruction": m3a_mod._m3a_up_instruction(),
            "_m3a_down_instruction": m3a_mod._m3a_down_instruction(),
        }
        for label, text in samples.items():
            for word in ("summary", "summarize", "summaries"):
                self.assertNotIn(word, text.lower(), f"{label} leaked {word!r}")
            for jargon in _BANNED_JARGON:
                self.assertNotIn(jargon, text, f"{label} leaked {jargon!r}")

    def test_m3b_prompts_and_3d_repair_mix_instructions(self) -> None:
        tree = ast.parse((_ENGINE_DIR / "m3b_todo_depth_pyramid.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            txt = ""
            if isinstance(node, ast.Call):
                txt = " ".join(_str_literals(kw.value) for kw in node.keywords if kw.arg == "system")
            elif isinstance(node, ast.Dict):
                kv = _dict_str_kv(node)
                if "instruction" in kv:
                    txt = _str_literals(kv["instruction"])
            for bad in _BANNED_M3B_PROMPTS:
                self.assertNotIn(bad, txt)

        sample_node = m3a_mod.OntologyNodeSpec(
            node_id="n_add", name="add_one", kind="function", addr="0_1", level=1, in_file=True,
            signature="def add_one(x: int) -> int:", summary="Return x + 1.",
            inputs=[{"name": "x", "type": "int", "description": "Input integer"}],
            outputs=[{"name": "result", "type": "int", "description": "Incremented integer"}],
            co_node_contracts={"other_fn": "Consumes incremented int"},
        )
        block = M3BTodoDepthPyramid._build_node_contract_alignment_block(
            sample_node, node_sig=sample_node.signature, node_kind="function",
        )
        self.assertIn("FUNCTION INTERFACE & RELATED CONTRACTS:", block)
        self.assertIn("related_contracts:", block)
        for bad in _BANNED_M3B_PROMPTS:
            self.assertNotIn(bad, block)

        be = _Spy3DBackend()
        res = M3BTodoDepthPyramid(recurrent_steps=1).run_focal_line_3d_debug_pyramid(
            sample_node, "def add_one(x: int) -> int:\n    return x\n", ["add_one(1) == 2"], be, bridge=None,
        )
        self.assertTrue(res.ast_valid and len(be.mix_ops) > 0)
        for op in be.mix_ops:
            role, instr = str(op.get("role", "")), str(op.get("instruction", ""))
            self.assertIn("Conflict:", instr, f"{role} missing Conflict:")
            if any(role.startswith(p) for p in ("focal3d_pair_", "focal3d_row_", "focal3d_up_", "focal3d_down_")):
                self.assertIn("PRIOR NOTES & DEFINITIONS", instr, f"{role} missing PRIOR NOTES & DEFINITIONS")
            self.assertTrue("Abstract" in instr or "Update" in instr, f"{role} missing V6/B3 verb")
        for gc in be.gen_calls:
            for bad in _BANNED_M3B_PROMPTS:
                self.assertNotIn(bad, gc["system"] + "\n" + gc["prompt"])

    def test_m3c_prompts_and_bridge_rcg2_project(self) -> None:
        sample_node = m3a_mod.OntologyNodeSpec(
            node_id="n_add", name="add_one", kind="function", addr="0_1", level=1, in_file=True,
            signature="def add_one(x: int) -> int:", summary="Return x + 1.",
        )
        emit_prompt = m3c_mod.M3CTestAuthorPyramid._build_emit_prompt("Return x + 1.", sample_node, [])
        for label, txt in (("_UP_INSTRUCTION", m3c_mod._UP_INSTRUCTION), ("_DOWN_INSTRUCTION", m3c_mod._DOWN_INSTRUCTION),
                           ("_EMIT_SYSTEM", m3c_mod._EMIT_SYSTEM), ("_build_emit_prompt", emit_prompt)):
            self.assertNotIn("summary", txt.lower(), label)
            self.assertNotIn("summarize", txt.lower(), label)
            for jargon in _BANNED_JARGON:
                self.assertNotIn(jargon, txt, f"{label} leaked {jargon!r}")
        for instr in (m3c_mod._UP_INSTRUCTION, m3c_mod._DOWN_INSTRUCTION):
            self.assertIn("Conflict:", instr)
            self.assertIn("PRIOR NOTES & DEFINITIONS", instr)
        self.assertIn("Abstract the provided specification sections into one dense higher-level testing brief", m3c_mod._UP_INSTRUCTION)
        self.assertIn("Update the testing brief for SECTION TO UPDATE using BROADER CONTEXT", m3c_mod._DOWN_INSTRUCTION)

        bridge_tree = ast.parse((_ENGINE_DIR / "two_rcg_bridge.py").read_text(encoding="utf-8"))
        found_proj = False
        for node in ast.walk(bridge_tree):
            if isinstance(node, ast.Dict):
                kv = _dict_str_kv(node)
                if "role" in kv and _str_literals(kv["role"]) == "rcg2_project":
                    found_proj = True
                    instr = _str_literals(kv["instruction"])
                    self.assertNotIn("summary", instr.lower())
                    self.assertNotIn("summarize", instr.lower())
        self.assertTrue(found_proj)

    def test_m4_and_m5_zero_llm_calls_ast(self) -> None:
        for fname in ("per_node_lab_verifier.py", "general_lab_verifier.py", "m5_delivery_report.py", "mind_logistics.py"):
            tree = ast.parse((_ENGINE_DIR / fname).read_text(encoding="utf-8"))
            llm_calls: List[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute) and node.func.attr in ("generate", "mix_batch", "encode_batch"):
                        is_self_m5_gen = (
                            fname == "m5_delivery_report.py" and node.func.attr == "generate"
                            and isinstance(node.func.value, ast.Name) and node.func.value.id == "self"
                        )
                        if not is_self_m5_gen:
                            llm_calls.append(f"{fname}:{node.lineno}:{node.func.attr}")
                    elif isinstance(node.func, ast.Name) and node.func.id in ("_call_generate", "_call_mix_batch", "_call_encode_batch"):
                        llm_calls.append(f"{fname}:{node.lineno}:{node.func.id}")
            self.assertEqual(llm_calls, [], f"Unexpected LLM call(s) in {fname}: {llm_calls}")


if __name__ == "__main__":
    unittest.main()
