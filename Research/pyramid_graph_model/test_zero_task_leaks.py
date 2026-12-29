"""Automated zero-task-leak checker for `Research/pyramid_graph_model/`."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import List, Optional, Tuple

_ENGINE_DIR = Path(__file__).resolve().parent

_SKIP_FILES = frozenset(
    {
        "run_gate_b_mini_query_dsl.py",
        "calibrate_midflow_v1_2.py",
        "verify_live_atomic_line_rcg_repair.py",
        "study_input_certainty_decision_shift.py",
    }
)

_BANNED_PATTERNS: Tuple[str, ...] = (
    # mini_query_dsl strings and symbols
    "mini_query_dsl",
    "mini_query",
    "QuerySyntaxError",
    "QueryEvalError",
    "handle_comparison",
    "tokenize_query",
    "field_value_resolver",
    "recursive_expression_evaluator",
    "evaluate_query",
    "user.age",
    "incompatible_types",
    "invalid_in_target",
    "unknown_operator",
    "tier IN",
    "_ref_handle_comparison",
    "_ref_classify_operator_prefix",
    "_COMPARISON_PREAMBLE",
    "_TOKENIZER_PREFIX_PREAMBLE",
    "build_handle_comparison_hole_spec",
    "_splice_proven_operator_subhole_into_lexer",
    "classify_operator_prefix",
    "bad_char",
    "trailing_tokens",
    "unterminated_string",
    "upstream_token_stream_contract",
    "_CANONICAL_PRODUCER_QUERIES",
    "LPAREN",
    "LBRACKET",
    "RBRACKET",
    "RPAREN",
    # 6 OSS cluster IDs
    "CL_01_tabulate_align_header",
    "CL_02_tabulate_pipe_line",
    "CL_03_bottle_parse_auth",
    "CL_04_bottle_html_quote",
    "CL_05_more_itertools_is_prime",
    "CL_06_posixpath_dirname",
    # Anti-cheat patterns
    "def _ref_",
    'endswith("EvalError")',
    "endswith('EvalError')",
)


def _iter_engine_python_files(engine_dir: Optional[Path] = None) -> List[Path]:
    root = Path(engine_dir) if engine_dir is not None else _ENGINE_DIR
    files: List[Path] = []
    for path in sorted(root.glob("*.py")):
        if path.name.startswith("test_") or path.name in _SKIP_FILES:
            continue
        files.append(path)
    return files


def scan_engine_for_task_leaks(engine_dir: Optional[Path] = None) -> List[str]:
    """Scan all non-test, non-runner `.py` files in `engine_dir` for banned task leaks."""
    violations: List[str] = []
    for path in _iter_engine_python_files(engine_dir):
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            for pat in _BANNED_PATTERNS:
                if pat in line:
                    violations.append(f"{path.name}:{lineno}: {pat}")
    return violations


def assert_zero_task_leaks(engine_dir: Optional[Path] = None) -> None:
    """Raise `RuntimeError` if any banned task leak is found in the engine files."""
    violations = scan_engine_for_task_leaks(engine_dir)
    if violations:
        preview = "\n".join(violations[:25])
        raise RuntimeError(f"Detected {len(violations)} task leak(s):\n{preview}")


class TestZeroTaskLeaks(unittest.TestCase):
    """Enforce zero task-specific leaks across all engine modules."""

    def test_zero_task_leaks_in_engine(self) -> None:
        files = _iter_engine_python_files()
        self.assertGreater(len(files), 0)
        violations = scan_engine_for_task_leaks()
        self.assertEqual(violations, [], f"Task leaks detected:\n" + "\n".join(violations))


def main() -> int:
    files = _iter_engine_python_files()
    violations = scan_engine_for_task_leaks()
    if violations:
        for item in violations:
            print(item)
        print(f"FAIL: {len(violations)} task leak(s) across {len(files)} engine files")
        return 1
    print(f"PASS: 0 task leaks across {len(files)} engine files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
