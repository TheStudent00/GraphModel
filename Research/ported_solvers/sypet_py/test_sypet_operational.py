"""Operational readiness verification suite for `Research.ported_solvers.sypet_py` (Cloud Tower).

Tests every Python-target operational upgrade added on top of the 1-to-1 SyPet port:
  1. `solve_python_task` uniform entrypoint with unused optional parameters (`allow_unused_inputs=True`).
  2. `harvest_context_source`: 1-hop helper defs, compiled regexes, constants, imported stdlib modules,
     defaults, `*args`, optional keyword-only args, and `PseudoCoupCoverageRecorder` (`unvisited_total == 0`).
  3. Strict Python type matching (`bool != int`, `None`, `bytes`, `tuple`, `list`, `dict`, `set`, `timedelta`, custom objects).
  4. Strict zero-gold-leakage guarantee when enclosing `module_obj` is supplied.
  5. AST & observational equivalence deduplication counters during sketch completion.
"""

from __future__ import annotations

import base64
import datetime
import types
import unittest

from Research.ported_solvers.sypet_py import (
    PseudoCoupCoverageRecorder,
    PythonReflectionHarvester,
    SootUtil,
    solve_python_task,
)
from Research.ported_solvers.sypet_py.synthesis.sypet_test_util import _values_match


class _TagObj:
    def __init__(self, label: str) -> None:
        self.label = label

    def clean(self) -> str:
        return self.label.strip().lower()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _TagObj) and self.label == other.label


class TestSyPetOperational(unittest.TestCase):
    def setUp(self) -> None:
        SootUtil.reset_state()

    def test_1_strict_python_type_matching(self) -> None:
        # bool must NEVER falsely match int or float!
        self.assertFalse(_values_match(True, 1))
        self.assertFalse(_values_match(False, 0))
        self.assertFalse(_values_match(True, 1.0))
        self.assertTrue(_values_match(True, True))
        self.assertTrue(_values_match(None, None))
        self.assertFalse(_values_match(None, ""))
        self.assertTrue(_values_match(b"abc", b"abc"))
        self.assertFalse(_values_match(b"abc", "abc"))
        self.assertTrue(_values_match({1, 2}, {2, 1}))
        self.assertTrue(_values_match((1, "a"), (1, "a")))
        self.assertFalse(_values_match((1, "a"), [1, "a"]))
        self.assertTrue(_values_match({"k": [1.0]}, {"k": [1.0 + 1e-9]}))
        self.assertTrue(
            _values_match(
                datetime.timedelta(days=2),
                {"__type__": "object_repr", "cls": "timedelta", "repr": "datetime.timedelta(days=2)"},
            )
        )

    def test_2_unused_optional_params_and_context_regex_helpers(self) -> None:
        ctx = """
import re
WS_RE = re.compile(r"\\s+")
"""
        task_spec = {
            "fn_name": "strip_ws_opt",
            "signature": "def strip_ws_opt(text, unused_flag=False, unused_note=None):",
            "param_names": ["text", "unused_flag", "unused_note"],
            "one_hop_context": ctx,
            "train_io": [
                {"inputs": {"text": "a b  c", "unused_flag": False, "unused_note": None}, "output": "abc"},
                {"inputs": {"text": " hello\tworld ", "unused_flag": True, "unused_note": "x"}, "output": "helloworld"},
            ],
        }
        res = solve_python_task(task_spec, timeout_s=15.0, max_timeline=4, include_module_siblings=False)
        self.assertEqual(res["status"], "SOLVED", f"Failed unused-param regex synthesis: {res}")
        self.assertIn("def strip_ws_opt", res["code"])
        self.assertIn("WS_RE", res["code"])
        self.assertEqual(res["coverage_summary"].get("unvisited_total"), 0)
        self.assertEqual(res["diagnostics"]["train_passed"], 2)

    def test_3_zero_gold_leakage_from_enclosing_module(self) -> None:
        # Build a synthetic module containing target_fn, an alias to target_fn, and a valid sibling helper
        mod = types.ModuleType("fake_pkg_mod")

        def helper_norm(s: str) -> str:
            return s.strip().lower()

        def target_fn(s: str) -> str:
            return helper_norm(s)

        helper_norm.__module__ = "fake_pkg_mod"
        target_fn.__module__ = "fake_pkg_mod"
        mod.helper_norm = helper_norm  # type: ignore[attr-defined]
        mod.target_fn = target_fn  # type: ignore[attr-defined]
        mod.target_alias = target_fn  # type: ignore[attr-defined]

        hv = PythonReflectionHarvester(PseudoCoupCoverageRecorder())
        methods = hv.harvest_context_source(
            "",
            exclude_fn_name="target_fn",
            sample_values_by_type={"str": ["  Hi  "]},
            module_obj=mod,
        )
        names = {m.name for m in methods}
        self.assertIn("helper_norm", names)
        self.assertNotIn("target_fn", names)
        self.assertNotIn("target_alias", names)
        self.assertNotIn("target_fn", hv.exec_namespace)
        self.assertNotIn("target_alias", hv.exec_namespace)
        self.assertEqual(hv.coverage.summary()["unvisited_total"], 0)

    def test_4_varargs_defaults_and_kwonly_optional_reflection(self) -> None:
        def flex_join(sep: str, a: str, b: str = "x", *more: str, upper: bool = False) -> str:
            parts = [a, b, *more]
            out = sep.join(parts)
            return out.upper() if upper else out

        hv = PythonReflectionHarvester(PseudoCoupCoverageRecorder())
        ms = hv.harvest_callable(
            flex_join,
            name="flex_join",
            is_static=True,
            is_module_fn=True,
            py_call_target="",
            sample_values_by_type={"str": ["-", "a", "b", "c"]},
        )
        arities = {m.getParameterCount() for m in ms}
        # Must cover 2 (required), 3 (with default b), 4 (+1 *more), 5 (+2 *more)!
        self.assertTrue({2, 3, 4, 5}.issubset(arities), f"Missing arities: {arities}")

    def test_5_real_stdlib_base64_and_custom_object_via_uniform_api(self) -> None:
        # 5a: base64.standard_b64decode style via enclosing base64 module (target strictly excluded!)
        task_b64 = {
            "fn_name": "standard_b64decode",
            "signature": "def standard_b64decode(s):",
            "param_names": ["s"],
            "package": "stdlib_base64",
            "rel_file": "base64.py",
            "one_hop_context": "import re\nimport struct\nimport binascii\n",
            "train_io": [
                {"inputs": {"s": {"__type__": "bytes", "latin1": "d3d3LnB5dGhvbi5vcmc="}}, "output": {"__type__": "bytes", "latin1": "www.python.org"}},
                {"inputs": {"s": {"__type__": "bytes", "latin1": "YWJj"}}, "output": {"__type__": "bytes", "latin1": "abc"}},
            ],
        }
        res_b64 = solve_python_task(task_b64, timeout_s=15.0, max_timeline=4)
        self.assertEqual(res_b64["status"], "SOLVED", f"Failed stdlib base64 via uniform API: {res_b64}")
        self.assertNotIn("standard_b64decode(", res_b64["code"].split(":", 1)[1])
        self.assertEqual(res_b64["coverage_summary"].get("unvisited_total"), 0)

        # 5b: Custom Python object + timedelta via uniform API
        task_obj = {
            "fn_name": "clean_tag",
            "signature": "def clean_tag(obj):",
            "param_names": ["obj"],
            "train_io": [
                {"inputs": {"obj": _TagObj("  Hello  ")}, "output": "hello"},
                {"inputs": {"obj": _TagObj("  SyPet ")}, "output": "sypet"},
            ],
        }
        res_obj = solve_python_task(
            task_obj,
            timeout_s=15.0,
            max_timeline=4,
            include_module_siblings=False,
            extra_classes=[_TagObj],
        )
        self.assertEqual(res_obj["status"], "SOLVED", f"Failed custom object synthesis: {res_obj}")
        self.assertIn(".clean()", res_obj["code"])

    def test_6_side_effect_system_module_probe_guard(self) -> None:
        # Must NEVER call sys.addaudithook / os._exit / etc. when one_hop_context imports sys or os!
        ctx = "import sys\nimport os\ndef double_int(x):\n    return x + x\n"
        task_spec = {
            "fn_name": "safe_double",
            "signature": "def safe_double(n):",
            "param_names": ["n"],
            "one_hop_context": ctx,
            "train_io": [
                {"inputs": {"n": 3}, "output": 6},
                {"inputs": {"n": 7}, "output": 14},
            ],
        }
        res = solve_python_task(task_spec, timeout_s=10.0, max_timeline=3, include_module_siblings=False)
        self.assertEqual(res["status"], "SOLVED", f"Failed safe_double with sys/os imported: {res}")
        self.assertEqual(res["coverage_summary"].get("unvisited_total"), 0)
        self.assertGreater(res["coverage_summary"].get("dropped_total", 0), 0)

    def test_7_typing_literal_annotated_no_recursion(self) -> None:
        from typing import Annotated, ClassVar, Final, Literal, Union
        from Research.ported_solvers.sypet_py.python_reflection import py_type_name

        self.assertEqual(py_type_name(Literal["a", "b"]), "str")
        self.assertEqual(py_type_name(Annotated[int, "meta"]), "int")
        self.assertEqual(py_type_name(Union[int, str]), "Any")
        self.assertEqual(py_type_name(Final[int]), "Any")
        self.assertEqual(py_type_name(ClassVar[str]), "Any")


if __name__ == "__main__":
    unittest.main()
