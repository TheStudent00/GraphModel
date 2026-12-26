"""Unit tests for report_table.py and neutralizer/AST-restoration logic (Cloud Tower runnable)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
_RESEARCH_DIR = Path(os.path.dirname(os.path.abspath(_THIS_DIR)))
if str(_RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(_RESEARCH_DIR))

from functional_v1.report_table import (  # noqa: E402
    LOCKED_HEADERS,
    check_run_integrity,
    render_progress_table,
    row_from_task_results,
)
from functional_v1.run_attractor_probe import (  # noqa: E402
    ast_code_similarity,
    neutralize_task_record,
    perturb_seed_io,
    restore_neutralized_code,
)


class TestReportTable(unittest.TestCase):
    def test_locked_six_column_rendering_and_midrun_format(self) -> None:
        tasks = [
            {"fn_id": "t1", "v1_4": {"heldout_passed": 10, "heldout_total": 10}},
            {"fn_id": "t2", "v1_4": {"heldout_passed": 5, "heldout_total": 10}},
            {"fn_id": "t3", "v1_4": {"heldout_passed": 0, "heldout_total": 10}},
        ]
        row_done = row_from_task_results("Functional v1.4", tasks, result_key="v1_4")
        self.assertEqual(row_done["n"], "3")
        self.assertEqual(row_done["pass_pct"], "50.0%")
        self.assertEqual((row_done["full"], row_done["part"], row_done["zero"]), (1, 1, 1))

        row_mid = row_from_task_results("Functional v1.5", tasks, result_key="v1_4", target_total=30)
        self.assertEqual(row_mid["n"], "3 of 30")

        md = render_progress_table([row_done, row_mid])
        lines = md.splitlines()
        self.assertEqual(len(lines), 4)
        for h in LOCKED_HEADERS:
            self.assertIn(h, lines[0])
        self.assertIn("| Functional v1.4 | 3 | 50.0% | 1 | 1 | 1 |", lines[2])
        self.assertIn("| Functional v1.5 | 3 of 30 | 50.0% | 1 | 1 | 1 |", lines[3])
        self.assertNotIn("WARNING:", md)

    def test_out_of_table_integrity_and_pool_alerts(self) -> None:
        clean = {
            "all_verifier_pools_disjoint_from_heldout": True,
            "all_reload_encode_calls_zero": True,
            "tasks": [{"fn_id": "a", "v1_4": {"verifier_pool_size": 300}}],
        }
        self.assertEqual(check_run_integrity(clean, result_key="v1_4", require_healthy_pools=True), [])

        dirty = {
            "all_verifier_pools_disjoint_from_heldout": False,
            "all_reload_encode_calls_zero": False,
            "tasks": [{"fn_id": "bad_pool", "v1_4": {"verifier_pool_size": 4}}],
        }
        alerts = check_run_integrity(dirty, result_key="v1_4", require_healthy_pools=True)
        self.assertEqual(len(alerts), 3)
        md = render_progress_table(
            [{"run": "X", "n": "1", "pass_pct": "0.0%", "full": 0, "part": 0, "zero": 1}],
            alerts=alerts,
        )
        self.assertIn("WARNING: INTEGRITY ALERT:", md)
        self.assertIn("WARNING: POOL ALERT:", md)


class TestNeutralizerAndAstRestore(unittest.TestCase):
    def test_neutralize_and_restore_roundtrip_with_nonliteral_defaults(self) -> None:
        sample = {
            "fn_id": "SS_087_stdlib_calendar_formatstring",
            "package": "stdlib_calendar",
            "fn_name": "formatstring",
            "signature": "def formatstring(cols, colwidth=_colwidth, spacing=_spacing):",
            "self_sufficient_todo_docstring": "ToDo: Implement `formatstring(cols, colwidth, spacing)` (cols: list, colwidth: int, spacing: int -> str) in a single section. Specification: Calendar columns.",
            "one_hop_context": "import sys\nc = TextCalendar()",
            "verified_train_io": [
                {"inputs": {"cols": ["a", "b"], "colwidth": 10, "spacing": 4}, "output": "    a         b    "},
            ],
        }
        ntask, meta = neutralize_task_record(sample, idx=3)
        self.assertEqual(ntask["fn_name"], "fn_target")
        self.assertEqual(ntask["package"], "neutral_pkg")
        self.assertNotIn("formatstring", ntask["self_sufficient_todo_docstring"])
        self.assertNotIn("Calendar", ntask["self_sufficient_todo_docstring"])
        self.assertEqual(list(ntask["verified_train_io"][0]["inputs"].keys()), ["p0", "p1", "p2"])

        gen_code = "def fn_target(p0, p1=10, p2=4):\n    return (' ' * p2).join(x.center(p1) for x in p0)\n"
        restored = restore_neutralized_code(gen_code, meta)
        self.assertIn("def formatstring(cols, colwidth=10, spacing=4):", restored)
        self.assertNotIn("fn_target", restored)
        self.assertNotIn("p0", restored)
        ns: dict = {}
        exec(restored, ns)
        self.assertEqual(ns["formatstring"](["a", "b"], 4, 2), " a     b  ")

    def test_perturb_seed_io_changes_outputs(self) -> None:
        io_list = [
            {"inputs": {"r": 0.0, "g": 0.0, "b": 0.2}, "output": {"__type__": "tuple", "items": [0.022, -0.06434, 0.06242]}},
            {"inputs": {"r": 0.0, "g": 0.0, "b": 0.0}, "output": {"__type__": "tuple", "items": [0.0, 0.0, 0.0]}},
        ]
        pert = perturb_seed_io(io_list)
        self.assertNotEqual(pert[0]["output"], io_list[0]["output"])
        self.assertEqual(pert[0]["inputs"], io_list[0]["inputs"])

    def test_ast_similarity_ignores_renaming(self) -> None:
        c1 = "def rgb_to_yiq(r, g, b):\n    y = 0.299 * r + 0.587 * g + 0.114 * b\n    return (y, 0.0, 0.0)"
        c2 = "def fn_target(p0, p1, p2):\n    v0 = 0.299 * p0 + 0.587 * p1 + 0.114 * p2\n    return (v0, 0.0, 0.0)"
        c3 = "def fn_target(p0, p1, p2):\n    return (p2 + 1.0, p1 - 2.0, p0 * 3.0)"
        self.assertGreater(ast_code_similarity(c1, c2), 0.95)
        self.assertLess(ast_code_similarity(c1, c3), 0.70)


if __name__ == "__main__":
    unittest.main()
