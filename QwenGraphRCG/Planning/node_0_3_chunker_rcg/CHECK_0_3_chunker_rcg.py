"""---
id: qwen_graph_rcg.chunker_rcg.check
---

Deterministic check running all 9 tests from GitSpaceTime/tests/test_chunker.py
against Projects/chunker_engine/chunker.py plus an AST stdlib-only import check.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CHUNKER_PY = REPO_ROOT / "Projects" / "chunker_engine" / "chunker.py"
TEST_CHUNKER_PY = Path("~/DevboxMount/Programming/PRIVATE/GitSpaceTime/tests/test_chunker.py")


def assert_stdlib_only(source: str) -> None:
    tree = ast.parse(source, filename=str(CHUNKER_PY))
    stdlib = sys.stdlib_module_names
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in stdlib, f"Non-stdlib import {alias.name!r} in chunker.py"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                top = node.module.split(".")[0]
                assert top in stdlib, f"Non-stdlib import-from {node.module!r} in chunker.py"


def load_chunker_module():
    assert CHUNKER_PY.is_file(), f"Missing synthesized module: {CHUNKER_PY}"
    src = CHUNKER_PY.read_text(encoding="utf-8")
    assert_stdlib_only(src)
    sys.modules.pop("chunker", None)
    spec = importlib.util.spec_from_file_location("chunker", CHUNKER_PY)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules["chunker"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_test_suite():
    assert TEST_CHUNKER_PY.is_file(), f"Missing test suite: {TEST_CHUNKER_PY}"
    spec = importlib.util.spec_from_file_location("test_chunker_suite", TEST_CHUNKER_PY)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def run_checks() -> None:
    load_chunker_module()
    suite = load_test_suite()
    tests = [
        ("test_gear_table_is_the_same_every_time", lambda: suite.test_gear_table_is_the_same_every_time()),
        ("test_fixed_pieces_reassemble_exactly", lambda: suite.test_fixed_pieces_reassemble_exactly()),
        ("test_content_defined_pieces_reassemble_exactly", lambda: suite.test_content_defined_pieces_reassemble_exactly()),
        ("test_content_defined_is_deterministic", lambda: suite.test_content_defined_is_deterministic()),
        ("test_overwrite_in_place_disturbs_few_pieces_under_fixed_cutting", lambda: suite.test_overwrite_in_place_disturbs_few_pieces_under_fixed_cutting()),
        ("test_insertion_shifts_every_later_piece_under_fixed_cutting", lambda: suite.test_insertion_shifts_every_later_piece_under_fixed_cutting()),
        ("test_insertion_disturbs_few_pieces_under_content_defined_cutting", lambda: suite.test_insertion_disturbs_few_pieces_under_content_defined_cutting()),
        ("test_piece_name_depends_only_on_content", lambda: suite.test_piece_name_depends_only_on_content()),
        ("test_benchmark_reports_a_rate", None),
    ]
    passed_count = 0
    for name, fn in tests:
        if name == "test_benchmark_reports_a_rate":
            with tempfile.TemporaryDirectory() as td:
                suite.test_benchmark_reports_a_rate(Path(td))
        else:
            fn()
        passed_count += 1
        print(f"  [PASS] {name}")
    print(f"PASS: CHECK_0_3_chunker_rcg (stdlib-only, {passed_count}/9 test_chunker.py tests passed)")


if __name__ == "__main__":
    run_checks()
